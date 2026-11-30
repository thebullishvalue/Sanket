"""v18 - each session's open and low as a ratio to its close, keyed exactly as the v15 panel (studies/v15_ranks/panel.py).

    SANKET_STORE=<dir> python3 studies/v18_exits/ohl.py

Writes $SANKET_STORE/panel_openr.parquet and panel_lowr.parquet (date x id, float32). A ratio is a same-session one, so
it puts the open and low on the panel's split-adjusted scale: adjusted open = adjusted close x open/close. A row whose
open or low is missing, not positive, or inconsistent with its close (low above close) is left empty and read as the close.
"""
import glob, os
import numpy as np, pandas as pd

STORE = os.environ.get("SANKET_STORE", os.path.expanduser("~/.sanket_store"))
files = sorted(glob.glob(os.path.join(STORE, "eq", "*.parquet")))
cols = ["date", "symbol", "isin", "open", "low", "high", "close", "value"]
D = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
D["isin"] = D["isin"].astype(str).where(D["isin"].astype(str).str.startswith("INE"))
first_isin = D.dropna(subset=["isin"]).sort_values("date").groupby("symbol")["isin"].first()
D["id"] = D["isin"].fillna(D["symbol"].map(first_isin)).fillna("SYM:" + D["symbol"])
D = D.sort_values(["date", "id", "value"]).drop_duplicates(["date", "id"], keep="last")
ok = (D["close"] > 0) & (D["low"] > 0) & (D["open"] > 0) & (D["low"] <= D["close"] * 1.0001) & (D["low"] <= D["open"] * 1.0001) \
     & (D["high"] >= D["open"] * 0.9999)
D["openr"] = (D["open"] / D["close"]).where(ok)
D["lowr"] = (D["low"] / D["close"]).where(ok)
print(f"rows {len(D):,} · unusable open/low {int((~ok).sum()):,}")
ref = pd.read_parquet(os.path.join(STORE, "panel_ret.parquet"), columns=[])
for name in ("openr", "lowr"):
    P = D.pivot(index="date", columns="id", values=name).astype("float32")
    P.columns = P.columns.astype(str)
    P.reindex(index=ref.index).to_parquet(os.path.join(STORE, f"panel_{name}.parquet"))
print("written", STORE)
