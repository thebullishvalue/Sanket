"""v35 - NSE's own list of corporate actions, 2006 to 2026: every bonus and face-value split, with its price factor.

    python3 studies/v35_splits/actions.py            # -> out/actions.csv (ex_date, symbol, isin, series, subject, factor)

Source: nseindia.com's corporate-actions page (equities), asked a month at a time by ex-date.
"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
from nse_eq import action_factor                                   # noqa: E402  (the rule the app uses)

URL = "https://www.nseindia.com/api/corporates-corporateActions?index=equities&from_date={a:%d-%m-%Y}&to_date={b:%d-%m-%Y}"
KEEP = os.environ.get("V35_ACTIONS")                              # a directory
H = {"User-Agent": "Mozilla/5.0", "Accept": "application/json",
     "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-actions"}


def month(a):
    b = a + pd.offsets.MonthEnd(0)
    f = os.path.join(KEEP, f"{a:%Y-%m}.json") if KEEP else None        # NSE's answers, kept so a second run asks nothing
    if f and os.path.exists(f):
        return json.load(open(f))
    for k in range(5):
        try:
            r = requests.get(URL.format(a=a, b=b), headers=H, timeout=30)
            if r.status_code == 200:
                got = r.json()
                if f:
                    json.dump(got, open(f, "w"))
                return got
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 ** k)
    raise SystemExit(f"NSE did not answer for {a:%b %Y}")


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as ex:
        got = list(ex.map(month, pd.date_range("2006-01-01", "2026-12-01", freq="MS")))
    D = pd.DataFrame([x for m in got for x in m])
    print(f"{len(D):,} actions · months with none: {sum(not m for m in got)}")
    D["ex_date"] = pd.to_datetime(D["exDate"], format="%d-%b-%Y", errors="coerce")
    D["factor"] = D["subject"].map(action_factor)
    said = D["subject"].str.contains("bonus|spl|sub-?div|consol", case=False, na=False)
    odd = {x for x in D.loc[said & (D["factor"] == 1), "subject"] if not re.search(r"spl\w*\W*(?:&\s*)?(div|fin|int|rs|re|\d)", x, re.I)}
    print("named a bonus or split but not read:", sorted(odd))
    D = D[D["factor"] != 1].dropna(subset=["ex_date"])
    D = D[["ex_date", "symbol", "isin", "series", "subject", "factor"]].drop_duplicates().sort_values(["ex_date", "symbol"])
    D.to_csv(os.path.join(HERE, "out", "actions.csv"), index=False)
    print(f"{len(D):,} bonuses and splits · {D['ex_date'].min():%d %b %Y} to {D['ex_date'].max():%d %b %Y}")
    print(D.groupby(D["ex_date"].dt.year).size().to_dict())
