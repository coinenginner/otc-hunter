"""
OTC Pre-Breakout Hunter - Faz 1 (bagimsiz proje)

Kullanim:
  python hunter.py backtest
  python hunter.py scan
  (test icin: --limit 300)

Veri kaynaklari ve SINIRLAR (dürüstlük notu):
- Fiyat/hacim: Yahoo Finance (yfinance). OTC icin eksik/gecikmeli olabilir, bid/ask YOK.
- Evren: SEC'e rapor veren sirketler - Nasdaq/NYSE'de listeli olanlar. SEC'e rapor VERMEYEN
  pink sheet hisseleri otomatik girmez; elle eklemek icin repoya extra_tickers.txt koy.
- Seyrelme riski: SEC EDGAR basvurulari (S-1/S-3/424B, 8-K madde 3.02, NT, delisting, reverse split).
- Piyasa degeri, float, OTC segmenti (QX/QB/Pink), haber/katalizor, sosyal medya: VERI YOK.
"""
import argparse
import io
import json
import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests


# ---------------- AYARLAR ----------------
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "BURAYA-KENDI-GIZLI-KONUN")
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "PennyBot ornek@eposta.com")
TOP_N = 10
NAMES = {}
_CIK = {}


def rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def write_json(name, obj):
    os.makedirs("docs", exist_ok=True)

    def clean(x):
        if isinstance(x, float) and x != x:
            return None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x

    with open(os.path.join("docs", name), "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, ensure_ascii=False)


def page_url():
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    if "/" in repo:
        owner, name = repo.split("/", 1)
        return f"https://{owner.lower()}.github.io/{name}/"
    return None


def notify(title, message):
    if NTFY_TOPIC.startswith("BURAYA"):
        print("[ntfy ayarlanmamis] ", title, "\n", message)
        return
    headers = {"Title": title, "Priority": "high"}
    url = page_url()
    if url:
        headers["Click"] = url  # bildirime dokununca sayfa acilir
    requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=message.encode("utf-8"),
                  headers=headers, timeout=15)


def _sec_get(url):
    time.sleep(0.15)  # SEC siniri: saniyede ~10 istek
    return requests.get(url, headers={"User-Agent": SEC_USER_AGENT}, timeout=30)


def load_universe(limit=None):
    urls = {
        "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt": "Symbol",
        "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt": "ACT Symbol",
    }
    syms = []
    for url, col in urls.items():
        txt = requests.get(url, timeout=30).text
        df = pd.read_csv(io.StringIO(txt), sep="|")
        df = df[df[col].astype(str).str.isalpha()]
        df = df[(df["ETF"] == "N") & (df["Test Issue"] == "N")]
        syms += df[col].tolist()
        for sym, nm in zip(df[col], df["Security Name"]):
            NAMES[sym] = str(nm).split(" - ")[0]
    syms = sorted(set(syms))
    return syms[:limit] if limit else syms


def download(tickers, period="2y", batch=150):
    import yfinance as yf

    out = {}
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        raw = yf.download(chunk, period=period, group_by="ticker", auto_adjust=False,
                          threads=True, progress=False)
        for t in chunk:
            try:
                df = raw[t].dropna(subset=["Close"]) if len(chunk) > 1 else raw.dropna(subset=["Close"])
                if len(df):
                    out[t] = df[["Open", "High", "Low", "Close", "Volume"]]
            except Exception:
                pass
        print(f"  indirildi: {min(i + batch, len(tickers))}/{len(tickers)}")
    return out



OTC_PRICE_MIN, OTC_PRICE_MAX = 0.01, 10.0
OTC_MIN_DV = 20_000        # 20 gunluk ort. gunluk dolar hacmi alt siniri
ALERT_SCORE = 70           # alarm icin minimum skor (0-100)
DILUTION_MAX = 70          # bu seviye ve ustu seyrelme riski: ana listeden cikar
OTC_COST = 0.05            # backtest: gidis-donus spread+kayma varsayimi (%5, bid/ask verisi yok)
AVAIL_LIVE = 80            # canli skorda hesaplanabilen puan (katalizor 15 + sosyal 5 yok)
AVAIL_BT = 70              # backtest'te ayrica SEC/finansal kalite (10) de yok
RS_BENCH = "IWM"
SPREAD_ASSUME = 0.04


def fl(x, d=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if x != x else round(x, d)


# ---------------- EVREN ----------------
def universe(limit=None):
    listed = set(load_universe())
    js = _sec_get("https://www.sec.gov/files/company_tickers.json").json()
    out = []
    for row in js.values():
        t = row["ticker"].upper()
        _CIK[t] = str(row["cik_str"]).zfill(10)
        if t.isalpha() and len(t) <= 5 and t not in listed:
            out.append(t)
            NAMES.setdefault(t, row["title"].title())
    if os.path.exists("extra_tickers.txt"):
        out += [x.strip().upper() for x in open("extra_tickers.txt") if x.strip()]
    out = sorted(set(out))
    return out[:limit] if limit else out


def prefilter(tickers):
    q = download(tickers, period="5d")
    return [t for t, df in q.items()
            if OTC_PRICE_MIN <= df["Close"].iloc[-1] <= OTC_PRICE_MAX and df["Volume"].sum() > 0]


# ---------------- OZELLIKLER + PUANLAMA ----------------
def feats(df, bench=None):
    c, h, l, o, v = (df[k].astype(float) for k in ("Close", "High", "Low", "Open", "Volume"))
    d = pd.DataFrame(index=df.index)
    d["close"], d["open"], d["high"], d["low"] = c, o, h, l
    v20, v50 = v.rolling(20).mean().shift(1), v.rolling(50).mean().shift(1)
    d["rvol20"], d["rvol50"] = v / v20.replace(0, np.nan), v / v50.replace(0, np.nan)
    d["vol_trend"] = v.rolling(5).mean() / v.rolling(20).mean().replace(0, np.nan)
    d["dollar_vol"] = (c * v).rolling(20).mean()
    d["ret5"], d["ret10"], d["ret20"] = c / c.shift(5) - 1, c / c.shift(10) - 1, c / c.shift(20) - 1
    sma20 = c.rolling(20).mean()
    d["bw_pct"] = (4 * c.rolling(20).std() / sma20).rolling(60).rank(pct=True)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    d["atr"], d["atr_pct"] = atr, (atr / c).rolling(60).rank(pct=True)
    low5 = l.rolling(5).min()
    d["higher_lows"] = low5 > low5.shift(5)
    d["rsi"] = rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    d["obv_up"] = (obv > obv.shift(20)) & (obv > obv.rolling(20).mean())
    clv = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    d["cmf"] = (clv.fillna(0) * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    ad = (clv.fillna(0) * v).cumsum()
    d["ad_up"] = ad > ad.shift(20)
    d["support"] = l.rolling(20).min()
    hi40 = h.rolling(40).max().shift(1)
    d["near_res"] = (c >= 0.92 * hi40) & (c <= hi40)
    d["sma20_up"], d["above20"] = sma20 > sma20.shift(5), c > sma20
    d["rs20"] = d["ret20"] - bench.pct_change(20).reindex(df.index).ffill() if bench is not None else np.nan
    d["flat"] = d["ret10"].abs() <= 0.08
    d["macd_imp"] = d["macd_hist"] > d["macd_hist"].shift(3)

    g = lambda k: d[k].to_numpy()
    d["pA"] = (np.select([g("rvol20") >= 3, g("rvol20") >= 2, g("rvol20") >= 1.5], [6, 4, 3], 0)
               + (d.rvol50 >= 2) * 2 + (d.vol_trend >= 1.3) * 2 + d.obv_up * 4 + (d.cmf > 0.05) * 4 + d.ad_up * 2)
    d["pB"] = d.flat * 5 + (d.bw_pct <= 0.25) * 4 + (d.atr_pct <= 0.3) * 3 + d.higher_lows * 3
    d["pC"] = d.above20 * 4 + d.sma20_up * 3 + d.near_res * 5 + (d.rs20 > 0) * 3
    d["pD"] = ((d.rsi >= 45) & (d.rsi <= 65) & (d.rsi > d.rsi.shift(3))) * 5 + d.macd_imp * 5
    d["pG"] = np.select([g("dollar_vol") >= 500_000, g("dollar_vol") >= 150_000, g("dollar_vol") >= 50_000], [10, 7, 4], 0)
    d["raw"] = d.pA + d.pB + d.pC + d.pD + d.pG
    d["overext5"], d["flag10"] = d.ret5 > 0.15, d.ret10 > 0.25
    d["quiet_core"] = ((d.rvol20 >= 1.5) & d.flat & ~d.overext5 & (d.obv_up | (d.cmf > 0.05)) & (d.bw_pct <= 0.5))
    d["eligible"] = d.close.between(OTC_PRICE_MIN, OTC_PRICE_MAX) & (d.dollar_vol >= OTC_MIN_DV)
    return d


def klass(s):
    return ("Ozel inceleme (85+)" if s >= 85 else "Guclu aday (70-84)" if s >= 70 else
            "Erken birikim adayi (55-69)" if s >= 55 else "Ilk izleme (40-54)" if s >= 40 else "Belirgin kurulum yok")


# ---------------- SEC: SEYRELME RISKI ----------------
def reverse_split_recent(t):
    try:
        import yfinance as yf
        sp = yf.Ticker(t).splits
        if len(sp) == 0:
            return False
        idx = sp.index.tz_localize(None) if sp.index.tz is not None else sp.index
        return bool(((sp.values < 1) & (idx >= pd.Timestamp(datetime.utcnow() - timedelta(days=365)))).any())
    except Exception:
        return False


def edgar_profile(t, price):
    """None = SEC verisi yok. Aksi halde seyrelme riski (0-100), notlar, finansal kalite puani (0-10)."""
    cik = _CIK.get(t)
    if not cik:
        return None
    try:
        rec = _sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()["filings"]["recent"]
    except Exception as e:
        print(f"  EDGAR okunamadi ({t}): {e}")
        return None
    cut = (datetime.utcnow() - timedelta(days=365)).strftime("%Y-%m-%d")
    s1 = s3 = i302 = nt = 0
    delist = False
    items = rec.get("items") or [""] * len(rec["form"])
    for form, date, it in zip(rec["form"], rec["filingDate"], items):
        if date < cut:
            break
        if form.startswith("S-1"):
            s1 += 1
        elif form.startswith("S-3") or form.startswith("424B"):
            s3 += 1
        elif form.startswith("NT 10"):
            nt += 1
        elif form.startswith("8-K"):
            i302 += "3.02" in (it or "")
            delist = delist or "3.01" in (it or "")
    rs = reverse_split_recent(t)
    notes = []
    dil = min(30, 15 * s1) + min(24, 8 * s3) + min(30, 10 * i302) + min(20, 10 * nt)
    if s1: notes.append(f"{s1} adet S-1 (yeni hisse ihraci kaydi)")
    if s3: notes.append(f"{s3} adet S-3/424B (raf/ihrac)")
    if i302: notes.append(f"{i302} adet 8-K madde 3.02 (kayitsiz hisse satisi)")
    if nt: notes.append(f"{nt} gec rapor bildirimi (NT)")
    if delist: dil += 15; notes.append("Listeleme/delisting bildirimi (8-K 3.01)")
    if rs: dil += 20; notes.append("Son 1 yilda reverse split")
    if price < 0.05: dil += 10; notes.append("Fiyat $0.05 alti")
    f = max(0, 10 - (5 if nt >= 1 else 0) - (5 if nt >= 2 else 0) - (3 if delist else 0))
    if not notes:
        notes.append("Son 1 yilda belirgin seyrelme basvurusu bulunamadi (guvenli oldugu anlamina GELMEZ)")
    return dict(dilution=min(100, dil), notes=notes, F=f)


# ---------------- CANLI TARAMA ----------------
def scan(limit=None):
    tk = prefilter(universe(limit))
    print(f"OTC evreni (fiyat/hacim filtresinden gecen): {len(tk)}")
    data = download(tk + [RS_BENCH], period="9mo")
    bm = data.pop(RS_BENCH, None)
    bench = bm["Close"] if bm is not None else None
    cands = []
    for t, df in data.items():
        if len(df) < 70:
            continue
        f = feats(df, bench)
        r = f.iloc[-1]
        if not bool(r["eligible"]):
            continue
        nsig = int(sum([r.rvol20 >= 1.5, bool(r.obv_up), r.cmf > 0.05, r.bw_pct <= 0.25,
                        bool(r.higher_lows), bool(r.near_res), bool(r.macd_imp)]))
        cands.append(dict(
            ticker=t, name=NAMES.get(t, ""), price=fl(r.close), raw=float(r.raw),
            rvol20=fl(r.rvol20, 2), rvol50=fl(r.rvol50, 2), dollar_vol=fl(r.dollar_vol, 0),
            ret5=fl(r.ret5 * 100, 1), ret10=fl(r.ret10 * 100, 1), rsi=fl(r.rsi, 1), cmf=fl(r.cmf, 2),
            bw_pct=fl(r.bw_pct, 2), atr=fl(r.atr), support=fl(r.support), obv_up=bool(r.obv_up),
            near_res=bool(r.near_res), overext5=bool(r.overext5), flag10=bool(r.flag10),
            quiet_core=bool(r.quiet_core), nsig=nsig, spark=[fl(x, 3) for x in df["Close"].tail(30)],
            breakdown=dict(A=int(r.pA), B=int(r.pB), C=int(r.pC), D=int(r.pD), G=int(r.pG))))
    cands.sort(key=lambda x: -x["raw"])
    scanned = len(cands)
    cands = cands[:60]
    for c in cands:  # SEC bilgisi sadece en iyi adaylar icin cekilir
        prof = edgar_profile(c["ticker"], c["price"] or 1)
        c["dilution"] = prof["dilution"] if prof else None
        c["dilution_notes"] = prof["notes"] if prof else ["SEC verisi yok: seyrelme riski HESAPLANAMADI"]
        c["breakdown"]["F"] = prof["F"] if prof else 0
        c["sec"] = bool(prof)
        c["score"] = round((c["raw"] + c["breakdown"]["F"]) / AVAIL_LIVE * 100)
        c["class"] = klass(c["score"])
        dil_ok = c["dilution"] is not None and c["dilution"] < DILUTION_MAX
        c["quiet"] = bool(c["quiet_core"] and c["score"] >= 55 and dil_ok)
        c["alert"] = bool(c["quiet"] and c["score"] >= ALERT_SCORE)
        fl_ = []
        if c["overext5"]: fl_.append(f"Son 5 gunde %{c['ret5']} yukselmis: asiri uzamis, erken listeden cikarildi")
        elif c["flag10"]: fl_.append(f"Son 10 gunde %{c['ret10']} yukselmis: uzamis olabilir")
        if c["dilution"] is not None and c["dilution"] >= DILUTION_MAX: fl_.append("Yuksek seyrelme riski")
        if c["dilution"] is None: fl_.append("SEC raporlamiyor/veri yok: bilgi yetersiz")
        if (c["dollar_vol"] or 0) < 100_000: fl_.append("Dusuk likidite (gunluk dolar hacmi $100K alti)")
        if (c["price"] or 1) < 0.05: fl_.append("Fiyat $0.05 alti")
        c["flags"] = fl_
        c["confidence"] = "Orta" if (c["sec"] and c["nsig"] >= 5) else "Dusuk"
    cands.sort(key=lambda x: -x["score"])
    alerts = [c for c in cands if c["alert"]][:TOP_N]

    try:
        with open(os.path.join("docs", "otc_history.json"), encoding="utf-8") as fh:
            hist = json.load(fh)
    except Exception:
        hist = []
    today = datetime.utcnow().strftime("%Y-%m-%d")
    seen = {(h["date"], h["ticker"]) for h in hist}
    for c in alerts:
        if (today, c["ticker"]) not in seen:  # ayni gun ayni hisse icin tekrar alarm yok
            hist.append(dict(date=today, ticker=c["ticker"], name=c["name"], price=c["price"], score=c["score"]))
    cutoff = (datetime.utcnow() - timedelta(days=60)).strftime("%Y-%m-%d")
    hist = [h for h in hist if h["date"] >= cutoff][-300:]
    write_json("otc_history.json", hist)
    hist_out = []
    for h in hist:
        now = fl(data[h["ticker"]]["Close"].iloc[-1]) if h["ticker"] in data and len(data[h["ticker"]]) else None
        hist_out.append({**h, "now": now, "ret": round((now / h["price"] - 1) * 100, 1) if now and h["price"] else None})
    rv = [c["rvol20"] for c in cands if c["rvol20"]]
    write_json("otc_data.json", dict(
        generated_at=datetime.utcnow().isoformat() + "Z", universe=len(tk), scanned=scanned,
        quiet=sum(c["quiet"] for c in cands), alerts=len(alerts),
        high_dilution=sum((c["dilution"] or 0) >= DILUTION_MAX for c in cands),
        avg_rvol=round(sum(rv) / len(rv), 2) if rv else None, items=cands[:30], history=hist_out))
    if not alerts:
        print("Alarm esigini gecen OTC hissesi yok.")
        return
    lines = []
    for n, c in enumerate(alerts, 1):
        lines.append(f"{n}) {c['ticker']} - {c['name'][:32]}\n   ${c['price']} | Skor {c['score']} ({c['class']}) | Seyrelme riski {c['dilution']}\n"
                     f"   Hacim x{c['rvol20']} | Gunluk $ hacim ${c['dollar_vol']:,.0f} | 5g %{c['ret5']}\n"
                     f"   Sinyaller: {'OBV artiyor, ' if c['obv_up'] else ''}CMF {c['cmf']}, volatilite sikismis\n"
                     f"   Riskler: {'; '.join(c['flags']) or 'belirgin bayrak yok'}")
    msg = "\n\n".join(lines)
    print(msg)
    notify("OTC Erken Birikim", msg + "\n\nBu bir guc gostergesi, basari olasiligi degildir. Likit olmayan hissede market emri verme.")


# ---------------- BACKTEST ----------------
def thin(mask, gap=10):
    out, last = np.zeros(len(mask), bool), -gap
    for i, m in enumerate(mask.to_numpy()):
        if m and i - last >= gap:
            out[i], last = True, i
    return out


def stats(s, name):
    if len(s) < 20:
        return dict(name=name, n=int(len(s)))
    p = lambda x: round(float(x.mean() * 100), 2)
    return dict(name=name, n=int(len(s)), win10=round(float((s.r10 > 0).mean() * 100), 1), r1=p(s.r1), r3=p(s.r3),
                r5=p(s.r5), r10=p(s.r10), r20=p(s.r20), mfe10=round(float((s.mfe10 >= 0.10).mean() * 100), 1),
                mfe20=round(float((s.mfe10 >= 0.20).mean() * 100), 1), mfe50=round(float((s.mfe10 >= 0.50).mean() * 100), 1),
                mae=round(float(s.mae10.mean() * 100), 1))


def backtest(data):
    bm = data.pop(RS_BENCH, None)
    bench = bm["Close"] if bm is not None else None
    frames = []
    for t, df in data.items():
        if len(df) < 150:
            continue
        f = feats(df, bench)
        entry = f["open"].shift(-1)
        for h in (1, 3, 5, 10, 20):
            f[f"r{h}"] = f["close"].shift(-h) / entry - 1 - OTC_COST
        f["mfe10"] = f["high"][::-1].rolling(10).max()[::-1].shift(-1) / entry - 1
        f["mae10"] = f["low"][::-1].rolling(10).min()[::-1].shift(-1) / entry - 1
        sc = f.raw / AVAIL_BT * 100
        base_ok = f.eligible & ~f.overext5
        f["s1"] = thin(base_ok & (sc >= 55))
        f["s2"] = thin(base_ok & (sc >= 70))
        f["s3"] = thin(base_ok & f.quiet_core & (sc >= 55))
        f["ticker"] = t
        frames.append(f)
    if not frames:
        print("Yeterli veri yok.")
        return
    a = pd.concat(frames)
    a = a[a.eligible & a.r10.notna() & a.mfe10.notna()]
    rows = [stats(a, "Taban: uygun tum gunler")]
    for k, nm in (("s1", "Skor 55+ (asiri uzamamis)"), ("s2", "Skor 70+ (asiri uzamamis)"), ("s3", "SESSIZ BIRIKIM listesi (55+)")):
        rows.append(stats(a[a[k]], nm))
    mid = a.index.sort_values()[len(a) // 2]
    halves = {}
    for k in ("s2", "s3"):
        sub = a[a[k]]
        halves[k] = [stats(sub[sub.index <= mid], "ilk"), stats(sub[sub.index > mid], "ikinci")]
    print(f"\nIncelenen gun-hisse: {len(a):,} | maliyet varsayimi %{OTC_COST*100:.0f} (r* sutunlarinda dusuldu)")
    print(f"{'Strateji':<32}{'N':>6}{'Kaz10%':>7}{'r1':>6}{'r5':>6}{'r10':>6}{'r20':>6}{'MFE20%':>8}{'MFE50%':>8}{'MAE':>6}")
    for r in rows:
        if "win10" in r:
            print(f"{r['name']:<32}{r['n']:>6}{r['win10']:>7}{r['r1']:>6}{r['r5']:>6}{r['r10']:>6}{r['r20']:>6}{r['mfe20']:>8}{r['mfe50']:>8}{r['mae']:>6}")
        else:
            print(f"{r['name']:<32}{r['n']:>6}  (yetersiz sinyal)")
    for k, hv in halves.items():
        print(f"Yari-donem testi {k}: ilk r10={hv[0].get('r10')} | ikinci r10={hv[1].get('r10')}")
    write_json("otc_backtest.json", dict(generated_at=datetime.utcnow().isoformat() + "Z", days=int(len(a)), cost=OTC_COST,
                                            rows=rows, halves=halves))
    print("\nNot: evren bugun listede kalan hisselerden olusur (survivorship bias): sonuclar iyimsertir.")
    print("Not: MFE/MAE maliyetsizdir; r* sutunlari maliyet dusulmus getirilerdir. Seyrelme filtresi ve SEC puani backtest'te YOK.")


def run_backtest(limit=None):
    tk = prefilter(universe(limit))
    print(f"Backtest evreni: {len(tk)} hisse")
    backtest(download(tk + [RS_BENCH], period="2y"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "backtest"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    scan(a.limit) if a.mode == "scan" else run_backtest(a.limit)


if __name__ == "__main__":
    main()
