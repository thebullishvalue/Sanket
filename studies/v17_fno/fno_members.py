"""v17 - the F&O universe, point in time: the stocks with a stock future on each month's last session.

    SANKET_STORE=<dir> VAAYDO_DATA=<dir> python3 studies/v17_fno/fno_members.py <Vaaydo checkout>

to Jun 2019        NSE's legacy F&O bhavcopy for the month's last session (FUTSTK), fetched here
Jul 2019 – Jul 2024 the legacy daily archive already fetched for v14 ($VAAYDO_DATA/bhav_legacy, STF)
after              VAAYDO's bundled futures (data/futures.parquet)
A symbol is mapped to its stock as panel.py maps it: the ISIN on that day's equity file, else the first ISIN the
symbol carried, else SYM:<symbol>. Writes $SANKET_STORE/fno_members.parquet (date, id, symbol).
"""
import glob, io, os, sys, time, zipfile
import pandas as pd, requests

VA = os.path.abspath(sys.argv[1])
STORE = os.environ["SANKET_STORE"]
LEG = os.path.join(os.environ["VAAYDO_DATA"], "bhav_legacy")
H = {"User-Agent": "sanket/10 (end-of-day research)"}
URL = "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"

eqf = sorted(glob.glob(os.path.join(STORE, "eq", "*.parquet")))
sessions = pd.DatetimeIndex([pd.Timestamp(os.path.basename(f)[:8]) for f in eqf])
month_end = pd.Series(sessions, index=sessions).groupby([sessions.year, sessions.month]).max()
allsym = pd.concat([pd.read_parquet(f, columns=["date", "symbol", "isin"]) for f in eqf], ignore_index=True)
allsym["isin"] = allsym["isin"].astype(str).where(allsym["isin"].astype(str).str.startswith("INE"))
first_isin = allsym.dropna(subset=["isin"]).sort_values("date").groupby("symbol")["isin"].first()
fut = pd.read_parquet(os.path.join(VA, "data", "futures.parquet"), columns=["date", "symbol"])
fut["date"] = pd.to_datetime(fut["date"])


def stf(d: pd.Timestamp) -> set:
    if d < pd.Timestamp("2019-07-01"):
        for k in range(4):
            try:
                r = requests.get(URL.format(d=d, mon=d.strftime("%b").upper()), headers=H, timeout=60)
                if r.status_code == 200 and r.content[:2] == b"PK":
                    x = pd.read_csv(zipfile.ZipFile(io.BytesIO(r.content)).open(0) if False else
                                    zipfile.ZipFile(io.BytesIO(r.content)).open(zipfile.ZipFile(io.BytesIO(r.content)).namelist()[0]))
                    return set(x.loc[x["INSTRUMENT"].astype(str).str.strip() == "FUTSTK", "SYMBOL"].astype(str).str.strip())
                if r.status_code == 404:
                    return set()
            except requests.RequestException:
                pass
            time.sleep(2 ** k)
        return set()
    p = os.path.join(LEG, f"{d:%Y%m%d}.parquet")
    if d <= pd.Timestamp("2024-07-05") and os.path.exists(p):
        x = pd.read_parquet(p, columns=["inst", "symbol"])
        return set(x.loc[x["inst"].astype(str) == "STF", "symbol"].astype(str))
    return set(fut.loc[fut["date"] == d, "symbol"].astype(str))


rows = []
for d in month_end:
    syms = stf(d)
    day = pd.read_parquet(os.path.join(STORE, "eq", f"{d:%Y%m%d}.parquet"), columns=["symbol", "isin"])
    day["isin"] = day["isin"].astype(str).where(day["isin"].astype(str).str.startswith("INE"))
    m = day.set_index("symbol")["isin"]
    for s in syms:
        i = m.get(s)
        i = i if isinstance(i, str) else first_isin.get(s, f"SYM:{s}")
        rows.append((d, i, s))
    print(f"{d:%Y-%m-%d} {len(syms):4d}", flush=True) if d.month == 12 else None
out = pd.DataFrame(rows, columns=["date", "id", "symbol"])
out.to_parquet(os.path.join(STORE, "fno_members.parquet"), index=False)
print("months", out["date"].nunique(), "· members a month: median", int(out.groupby("date").size().median()),
      "· min", int(out.groupby("date").size().min()), "· max", int(out.groupby("date").size().max()))
