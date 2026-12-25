"""v15 - every NSE equity, every session since Jan 2006, from NSE's own end-of-day archive.

    SANKET_STORE=<dir> python3 studies/v15_ranks/fetch.py [start YYYY-MM-DD] [end YYYY-MM-DD]

Survivorship-free by construction: the file lists every EQ-series stock that traded that day, including the ones that
later delisted. One slim parquet per session in $SANKET_STORE/eq; a session with no file (a holiday, 404) leaves a .none
marker so it is not asked for again; a download that failed leaves nothing, so the next run asks again.
Every calendar day is asked for: NSE holds sessions on some weekends (Muhurat, Budget days, disaster-recovery drills),
and the next session's PREVCLOSE is that day's close, so a skipped one loses its return for good.

    to 5 Jul 2024   cm bhavcopy   OHLC, PREVCLOSE (NSE adjusts it for splits, bonuses and rights on the ex-date), qty,
                                  value, trades, ISIN (ISIN from about 2011)
    from 8 Jul 2024 UDiFF CM      the same fields
    every session   MTO           delivered quantity and its share of traded quantity

Every file is checked against its own trade date: on a holiday NSE can serve another session's file.
"""
import io, os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import requests

STORE = os.path.join(os.environ.get("SANKET_STORE", os.path.expanduser("~/.sanket_store")), "eq")
os.makedirs(STORE, exist_ok=True)
H = {"User-Agent": "sanket/10 (end-of-day research)"}
CM = "https://nsearchives.nseindia.com/content/historical/EQUITIES/{d:%Y}/{mon}/cm{d:%d}{mon}{d:%Y}bhav.csv.zip"
UDIFF = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
MTO = "https://nsearchives.nseindia.com/archives/equities/mto/MTO_{d:%d%m%Y}.DAT"
UDIFF_FROM = date(2024, 7, 8)


class Failed(Exception):
    """NSE did not answer: not the same as a holiday."""


def _get(url, s):
    for k in range(4):
        try:
            r = s.get(url, headers=H, timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    raise Failed(url)


def _unzip(raw):
    z = zipfile.ZipFile(io.BytesIO(raw))
    return pd.read_csv(z.open(z.namelist()[0]), skipinitialspace=True)


def bhav(d: date, s) -> pd.DataFrame | None:
    if d < UDIFF_FROM:
        raw = _get(CM.format(d=d, mon=d.strftime("%b").upper()), s)
        if not raw or raw[:2] != b"PK":
            return None
        x = _unzip(raw)
        x.columns = [c.strip() for c in x.columns]
        ts = x["TIMESTAMP"].astype(str).str.strip()
        when = pd.to_datetime(ts, format="%d-%b-%Y", errors="coerce")
        when = when.fillna(pd.to_datetime(ts, format="%d-%b-%y", errors="coerce"))   # 13 Jul 2020's file: "13-Jul-20"
        if (when.dt.date != d).any():
            return None
        x = x[x["SERIES"].astype(str).str.strip() == "EQ"]
        return pd.DataFrame({"symbol": x.SYMBOL.astype(str).str.strip(), "isin": x["ISIN"].astype(str).str.strip() if "ISIN" in x else None,
                             "open": x.OPEN, "high": x.HIGH, "low": x.LOW, "close": x.CLOSE, "prev_close": x.PREVCLOSE,
                             "qty": x.TOTTRDQTY, "value": x.TOTTRDVAL, "trades": x["TOTALTRADES"] if "TOTALTRADES" in x else None})
    raw = _get(UDIFF.format(d=d), s)
    if not raw or raw[:2] != b"PK":
        return None
    x = _unzip(raw)
    if (pd.to_datetime(x["TradDt"], errors="coerce").dt.date != d).any():
        return None
    x = x[x["SctySrs"].astype(str).str.strip() == "EQ"]
    return pd.DataFrame({"symbol": x.TckrSymb.astype(str).str.strip(), "isin": x.ISIN.astype(str).str.strip(), "open": x.OpnPric,
                         "high": x.HghPric, "low": x.LwPric, "close": x.ClsPric, "prev_close": x.PrvsClsgPric,
                         "qty": x.TtlTradgVol, "value": x.TtlTrfVal, "trades": x.TtlNbOfTxsExctd})


def delivery(d: date, s) -> pd.DataFrame | None:
    raw = _get(MTO.format(d=d), s)
    if not raw or b"Security Wise Delivery" not in raw[:200]:
        return None
    lines = raw.decode("latin-1").splitlines()
    if f"<{d:%d-%b-%Y}>".upper() not in lines[2].upper():
        return None
    rows = [l.split(",") for l in lines if l.startswith("20,")]
    x = pd.DataFrame([r[2:7] for r in rows if len(r) >= 7], columns=["symbol", "series", "qty_mto", "deliv_qty", "deliv_pct"])
    x = x[x.series.str.strip() == "EQ"]
    return pd.DataFrame({"symbol": x.symbol.str.strip(), "deliv_qty": pd.to_numeric(x.deliv_qty, errors="coerce"),
                         "deliv_pct": pd.to_numeric(x.deliv_pct, errors="coerce")})


def one(d: date) -> str:
    p = os.path.join(STORE, f"{d:%Y%m%d}.parquet")
    if os.path.exists(p) or os.path.exists(p[:-8] + ".none"):
        return "have"
    s = requests.Session()
    try:
        b = bhav(d, s)
        m = delivery(d, s) if b is not None else None
    except Failed:
        return "failed"
    if b is None:
        open(p[:-8] + ".none", "w").close()
        return "none"
    if m is not None:
        b = b.merge(m, on="symbol", how="left")
    b.insert(0, "date", pd.Timestamp(d))
    for c in ("open", "high", "low", "close", "prev_close", "qty", "value", "trades"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
    b.to_parquet(p, index=False)
    return "ok"


if __name__ == "__main__":
    start = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2006, 1, 2)
    end = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date.today()
    days = [d.date() for d in pd.date_range(start, end)]
    n = {"ok": 0, "none": 0, "have": 0, "failed": 0}
    with ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(one, days)):
            n[r] += 1
            if i % 250 == 0:
                print(i, days[i], n, flush=True)
    print("DONE", n, flush=True)
