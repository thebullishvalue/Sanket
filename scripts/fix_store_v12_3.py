"""One-off (v12.3.0): put right what earlier versions stored in data/ranks. Run once, by hand, not by the nightly Action.

    SANKET_STORE=<the study archive> python3 scripts/fix_store_v12_3.py

1. funds.parquet: the exchange-traded funds stored beside the stocks, so reading leaves them out.
2. The weekend sessions NSE held inside the store's window, which the weekday-only fetch never asked for.
3. aliases: a stock's ISINs across splits, from the whole archive, so each is one stock however its rows were kept.
4. restored.parquet: rows of stocks that reached the top 700 by traded value but were reduced to a count when the
   store was built, because their ISIN or listing was then too new for a 63-session median.
5. The live record of P and L: its sessions so far were computed on the top 500 as it was. No event's window has ended,
   so no result has been seen; they are computed again (studies/v31_forward/PROTOCOL.md).

It adds files and never edits a stored session. base.parquet's counts lose the rows step 4 restores. Step 5 replaces the
live files, and refuses once any outcome exists.
"""
import glob, os, sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import forward as FW         # noqa: E402
import nse_eq                # noqa: E402
import ranks as RK           # noqa: E402

ST, D, EQ = RK.store, RK.DATA, os.path.join(os.environ["SANKET_STORE"], "eq")
OUT = os.path.join(ROOT, "studies", "v34_clean_data", "out")
if (D / "funds.parquet").exists():
    sys.exit("already run")

sym = pd.read_csv(os.path.join(OUT, "funds.csv"))["symbol"].astype(str)
pd.DataFrame({"id": sorted("SYM:" + s for s in sym)}).to_parquet(D / "funds.parquet", index=False)
print(f"funds: {len(sym)} ids")

# the archive's window, as nse_eq.session gives a day
days = ST.stored(D)
A = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(EQ, "*.parquet")))
               if days[0] <= pd.Timestamp(os.path.basename(f)[:8]) <= days[-1]], ignore_index=True)
isin = A["isin"].astype(str)
A = A[~isin.str.startswith("INF")].reset_index(drop=True)
isin = A["isin"].astype(str)
A["id"] = np.where(isin.str.startswith("INE"), isin, "SYM:" + A["symbol"].astype(str))
A["name"] = ""
A["ret"] = A["close"] / A["prev_close"] - 1
A["ret"] = A["ret"].where(A["ret"].abs() <= nse_eq.JUMP)
A = pd.concat([A, nse_eq.ratios(A["open"], A["high"], A["low"], A["close"])], axis=1).drop_duplicates(["date", "id"], keep="last")

have = set(days)
new = A[~A["date"].isin(have)]
print("sessions the store lacks:", [f"{d:%a %d %b %Y}" for d in sorted(new["date"].unique())])
base = pd.read_parquet(D / "base.parquet")
nm = ST._known_names(D, base)["name"]
new = new.assign(name=new["id"].map(nm).fillna(""))
ST.append(new, D, fill=True)

# each stock's ISINs under the earliest one the store holds
link = pd.read_csv(os.path.join(OUT, "splits.csv")).set_index("later")["first"]
raw = ST._read_sessions(D)
first = raw[raw["kept"].astype(bool)].groupby("id")["date"].min()
ids = pd.Index(set(base["id"]) | set(raw["id"]) | set(A["id"]))
stock = pd.Series([link.get(i, i) for i in ids], index=ids)
alias = {}
for whole, g in stock.groupby(stock):
    if len(g) > 1:
        held = first.reindex(g.index).dropna()
        to = held.idxmin() if len(held) else whole if whole in g.index else g.index[0]
        alias.update({i: to for i in g.index if i != to})
known = ST.aliases(D)                 # recorded already: they chain to the earliest through the links added here
alias = {k: v for k, v in alias.items() if k not in known}
ST.record_aliases(alias, D, days[-1])
amap = ST.aliases(D)
split = [w for w, g in stock.groupby(stock) if len({amap.get(i, i) for i in g.index}) > 1]
if split:
    sys.exit(f"still more than one id for {split}")

# rows left out
A["stock"] = A["id"].map(amap).fillna(A["id"])
V = A.pivot_table(index="date", columns="stock", values="value", aggfunc="last").sort_index()
liq = V.rolling(ST.MEDV_WIN, min_periods=ST.MEDV_MIN).median().rank(axis=1, ascending=False).min()
matter = set(liq[liq <= 700].index)
panel, _ = ST.load(D)
held = set(zip(panel["date"], panel["id"]))
x = A[A["stock"].isin(matter)]
x = x[[k not in held for k in zip(x["date"], x["stock"])]]
rows = pd.concat([ST._rows(g.reset_index(drop=True), pd.Timestamp(d), set(g["id"])) for d, g in x.groupby("date")], ignore_index=True)
ST._write(rows, D / "restored.parquet", ST.SCHEMA)
ghost = set(zip(raw["date"], raw["id"]))
inbase = rows[np.isfinite(rows["ret"].astype(float)) & [k not in ghost for k in zip(rows["date"], rows["id"])]]
n = inbase.groupby("id").size()
b = base.set_index("id")
hit = n.index.intersection(b.index)
b.loc[hit, "nh0"] = (b.loc[hit, "nh0"] - n[hit]).clip(lower=0).astype(b["nh0"].dtype)
b.reset_index()[["id", "nh0", "symbol", "name"]].to_parquet(D / "base.parquet", index=False)
print(f"restored: {len(rows):,} rows of {x['stock'].nunique()} stocks ({(D / 'restored.parquet').stat().st_size / 1e3:.0f} KB); "
      f"aliases added {len(alias)}")

live = D / "live"
if any((live / "outcomes").glob("**/*.parquet")):
    sys.exit("the live record already holds outcomes: its signals stay as they were logged")
old = FW.load_signals(D)
for p in (live / "signals").glob("*/*.parquet"):
    p.unlink()
L = RK.live(fetch=False)
FW.log_signals(L["engine"], L["panel"])
new = FW.load_signals(D)
k = ["date", "symbol", "set"]
a, b = set(map(tuple, old[k].astype(str).to_numpy())), set(map(tuple, new[k].astype(str).to_numpy()))
print(f"live record: {len(a)} event(s) before, {len(b)} now · gone {sorted(a - b)} · added {sorted(b - a)}")
