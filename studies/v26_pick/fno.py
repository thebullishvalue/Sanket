"""v26 - the F&O universe, point in time, from NSE's archive alone: the stocks with a stock future on each month's last
session.

    SANKET_STORE=<dir> python3 studies/v26_pick/fno.py

to 5 Jul 2024   legacy F&O bhavcopy (INSTRUMENT FUTSTK)
after           UDiFF F&O bhavcopy (FinInstrmTp STF)
A symbol is mapped to its stock as v15's panel maps it: the ISIN on that day's equity file, else the first ISIN the
symbol carried, else SYM:<symbol> (v17's rule). Writes $SANKET_STORE/fno_members.parquet (date, id, symbol).
"""
import glob, io, os, time, zipfile
import pandas as pd, requests

STORE = os.environ["SANKET_STORE"]
H = {"User-Agent": "sanket/10 (end-of-day research)"}
LEG = "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"
UDI = "https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
UDIFF_FROM = pd.Timestamp("2024-07-08")


def get(url):
    for k in range(5):
        try:
            r = requests.get(url, headers=H, timeout=60)
            if r.status_code == 200 and r.content[:2] == b"PK":
                z = zipfile.ZipFile(io.BytesIO(r.content))
                return pd.read_csv(z.open(z.namelist()[0]), skipinitialspace=True, low_memory=False)
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    return None


def stf(d):
    if d < UDIFF_FROM:
        x = get(LEG.format(d=d, mon=d.strftime("%b").upper()))
        if x is None:
            return None
        x.columns = [c.strip() for c in x.columns]
        return set(x.loc[x["INSTRUMENT"].astype(str).str.strip() == "FUTSTK", "SYMBOL"].astype(str).str.strip())
    x = get(UDI.format(d=d))
    if x is None:
        return None
    return set(x.loc[x["FinInstrmTp"].astype(str).str.strip() == "STF", "TckrSymb"].astype(str).str.strip())


eqf = sorted(glob.glob(os.path.join(STORE, "eq", "*.parquet")))
sessions = pd.DatetimeIndex([pd.Timestamp(os.path.basename(f)[:8]) for f in eqf])
month_end = pd.Series(sessions, index=sessions).groupby([sessions.year, sessions.month]).max()
allsym = pd.concat([pd.read_parquet(f, columns=["date", "symbol", "isin"]) for f in eqf], ignore_index=True)
allsym["isin"] = allsym["isin"].astype(str).where(allsym["isin"].astype(str).str.startswith("INE"))
first_isin = allsym.dropna(subset=["isin"]).sort_values("date").groupby("symbol")["isin"].first()

rows, missing = [], []
for d in month_end:
    syms = stf(d)
    if syms is None:
        missing.append(d)
        continue
    day = pd.read_parquet(os.path.join(STORE, "eq", f"{d:%Y%m%d}.parquet"), columns=["symbol", "isin"])
    day["isin"] = day["isin"].astype(str).where(day["isin"].astype(str).str.startswith("INE"))
    m = day.set_index("symbol")["isin"]
    for s in syms:
        i = m.get(s)
        i = i if isinstance(i, str) else first_isin.get(s, f"SYM:{s}")
        rows.append((d, i, s))
    if d.month == 12:
        print(f"{d:%Y-%m-%d} {len(syms):4d}", flush=True)
out = pd.DataFrame(rows, columns=["date", "id", "symbol"])
out.to_parquet(os.path.join(STORE, "fno_members.parquet"), index=False)
print("months", out["date"].nunique(), "missing", [f"{d:%Y-%m-%d}" for d in missing])
