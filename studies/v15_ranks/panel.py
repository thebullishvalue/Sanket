"""v15 - the daily panel: one column per stock (by ISIN where known), adjusted returns, traded value, delivery.

    SANKET_STORE=<dir> python3 studies/v15_ranks/panel.py

Reads $SANKET_STORE/eq/*.parquet (fetch.py), writes $SANKET_STORE/panel_*.parquet (date x id, float32):
    ret    close / prev_close - 1 (prev_close is raw, not adjusted for bonuses and splits: corrected in v35_splits); beyond +-40% dropped
    value  traded value, rupees
    close  the session's close (for the price floor)
    deliv  delivery %
Identity: the ISIN where the file has one; before ISIN appears (~2011) a symbol takes the ISIN it first carries,
so a later rename (same ISIN) stays one stock. A symbol never seen with an ISIN keeps "SYM:<symbol>".
"""
import glob, os
import numpy as np, pandas as pd

STORE = os.environ.get("SANKET_STORE", os.path.expanduser("~/.sanket_store"))
JUMP = 0.40

files = sorted(glob.glob(os.path.join(STORE, "eq", "*.parquet")))
cols = ["date", "symbol", "isin", "close", "prev_close", "value", "deliv_pct"]
D = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
D["isin"] = D["isin"].astype(str).where(D["isin"].astype(str).str.startswith("INE"))
first_isin = D.dropna(subset=["isin"]).sort_values("date").groupby("symbol")["isin"].first()
D["id"] = D["isin"].fillna(D["symbol"].map(first_isin)).fillna("SYM:" + D["symbol"])
D = D.sort_values(["date", "id", "value"]).drop_duplicates(["date", "id"], keep="last")   # one row per stock per day
D["ret"] = D["close"] / D["prev_close"] - 1.0
bad = D["ret"].abs() > JUMP
print(f"rows {len(D):,} · stocks {D['id'].nunique():,} · sessions {D['date'].nunique():,} · "
      f"moves beyond ±{JUMP:.0%} dropped: {int(bad.sum()):,}")
D.loc[bad, "ret"] = np.nan
for name, col in (("ret", "ret"), ("value", "value"), ("close", "close"), ("deliv", "deliv_pct")):
    P = D.pivot(index="date", columns="id", values=col).astype("float32")
    P.columns = P.columns.astype(str)
    P.to_parquet(os.path.join(STORE, f"panel_{name}.parquet"))
names = D.sort_values("date").groupby("id")["symbol"].last()
names.to_frame("symbol").to_parquet(os.path.join(STORE, "panel_names.parquet"))
print("written", STORE)
