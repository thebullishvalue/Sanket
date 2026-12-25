"""One-off (v12.4.0): bonuses and splits in what data/ranks already holds. Run once, by hand, not by the nightly Action.

    SANKET_STORE=<the study archive> python3 scripts/fix_store_v12_4.py            # after studies/v35_splits (actions.py, run.py)

1. adjusted.parquet: the return of every stored bonus or split day, on NSE's own factor (nse_eq.day_return). Earlier
   versions took NSE's raw previous close for an adjusted one: a 1:2 bonus was a 33% loss, a larger split a lost day.
2. The records and the 20-name book's state, from the studies on the same correction (studies/v35_splits/out).
3. The live record of P and L: its three sessions are computed again. No event's window has ended, so no result has been
   seen (studies/v31_forward/PROTOCOL.md).

It adds files and never edits a stored session. Step 3 replaces the live files, and refuses once any outcome exists.
"""
import os, shutil, sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import forward as FW         # noqa: E402
import nse_eq                # noqa: E402
import ranks as RK           # noqa: E402

ST, D = RK.store, RK.DATA
OUT = os.path.join(ROOT, "studies", "v35_splits", "out")
if (D / "adjusted.parquet").exists():
    sys.exit("already run")
if any((D / "live" / "outcomes").glob("**/*.parquet")):
    sys.exit("the live record already holds outcomes: its signals stay as they were logged")

raw = ST._read_sessions(D)
raw = raw[raw["kept"].astype(bool)].sort_values("date")
al = ST.aliases(D)
raw["stock"] = raw["id"].map(al).fillna(raw["id"])
raw["prev"] = raw.groupby("stock")["close"].shift()
raw["since"] = raw["date"].map({d: i for i, d in enumerate(ST.stored(D))})
gap = raw["since"] - raw.groupby("stock")["since"].shift()
base = pd.read_parquet(D / "base.parquet")
sym = ST._known_names(D, base)["symbol"]
latest = raw.groupby("stock")["id"].last().map(sym)

A = pd.read_csv(os.path.join(OUT, "actions.csv"), parse_dates=["ex_date"])
A = A[A["series"].isin(["EQ", "BE"])].drop_duplicates(["ex_date", "symbol", "subject"])
f = pd.Series(np.nan, index=raw.index)
for key, col in ((raw["id"].map(sym), "symbol"), (raw["stock"].map(latest), "symbol"), (raw["id"], "isin")):
    m = A.groupby(["ex_date", col])["factor"].prod()
    f = f.fillna(pd.Series(m.reindex(pd.MultiIndex.from_arrays([raw["date"], key])).to_numpy(), index=raw.index))
x = raw[f.notna()].assign(f=f, gap=gap)
# NSE's previous close is the stock's own last one when it traded the session before; where the stored return says otherwise
# (it was in another series), the previous close is read back from that return
back = x["close"] / (1 + x["ret"].astype(float))
prev = back.where(back.notna(), x["prev"].where(x["gap"] == 1))
for i in prev.index[prev.isna()]:                     # a new ISIN after a gap: NSE's file for that day has the previous close
    e = pd.read_parquet(os.path.join(os.environ["SANKET_STORE"], "eq", f"{x.loc[i, 'date']:%Y%m%d}.parquet"))
    e = e[e["isin"].astype(str) == x.loc[i, "id"]]
    if len(e):
        prev[i] = float(e["prev_close"].iloc[-1])
new = nse_eq.day_return(x["close"].astype(float), prev.astype(float), x["f"])
out = x.assign(new=new)
out = out[out["new"].notna() & ~np.isclose(out["new"], out["ret"].astype(float).fillna(9), atol=1e-6)]
pd.DataFrame({"date": out["date"], "id": out["id"], "ret": out["new"].astype("float32")}).to_parquet(D / "adjusted.parquet", index=False)
print(f"adjusted: {len(out)} days of {out['stock'].nunique()} stocks · read as real losses before {int(out['ret'].notna().sum())} · "
      f"dropped before {int(out['ret'].isna().sum())} · matched and still without a return {int(new.isna().sum())}: "
      + ", ".join(f"{latest.get(s, s)} {d:%d %b %Y}" for s, d in zip(x.loc[new.isna(), "stock"], x.loc[new.isna(), "date"])))

for n in ("record.parquet", "book20_record.parquet", "book20_state.parquet"):
    shutil.copy(os.path.join(OUT, n), D / n)
shutil.copy(D / "book20_state.parquet", D / "book20_r3_state.parquet")      # R3's book starts from the same holdings (31 Dec 2026)

old = FW.load_signals(D)
for p in (D / "live" / "signals").glob("*/*.parquet"):
    p.unlink()
L = RK.live(fetch=False)
FW.log_signals(L["engine"], L["panel"])
new = FW.load_signals(D)
k = ["date", "symbol", "set"]
a, b = set(map(tuple, old[k].astype(str).to_numpy())), set(map(tuple, new[k].astype(str).to_numpy()))
print(f"live record: {len(a)} event(s) before, {len(b)} now · gone {sorted(a - b)} · added {sorted(b - a)}")
