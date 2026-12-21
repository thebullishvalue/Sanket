"""One-off: add open, high and low (as ratios to the close, nse_eq.ratios, stored as basis points: ranks.OHLC) to the
Ranked Book's bundle for the sessions it already holds, so the nightly refresh can compute the trend tape from the start. Sessions fetched after this carry
them from nse_eq.session itself. (Written for the single-file bundle, data/ranks/panel.parquet, which v12.1.1
replaced with the append-only store ranks_store; it was run once, on 21 Dec 2026, before that.)

    SANKET_STORE=<dir with eq/YYYYMMDD.parquet, studies/v15_ranks/fetch.py's archive> python3 studies/v29_rank_trend/backfill_ohlc.py

A row is matched to the bundle by the id nse_eq would give it (the ISIN, or SYM:symbol), or, for an ISIN the bundle
has folded into its first one (ranks.join_splits), by its symbol. Its close must agree with the bundle's.
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import nse_eq                # noqa: E402
import ranks as RK           # noqa: E402

STORE = os.environ["SANKET_STORE"]
panel, base, _ = RK.load_bundle()
panel = panel.drop(columns=[c for c in (*RK.OHLC, "openr", "highr", "lowr") if c in panel])
ids = set(panel["id"])
sym = base.drop_duplicates("symbol", keep=False).set_index("symbol")["id"]
parts = []
for d in np.sort(panel["date"].unique()):
    f = os.path.join(STORE, "eq", f"{pd.Timestamp(d):%Y%m%d}.parquet")
    x = pd.read_parquet(f, columns=["symbol", "isin", "open", "high", "low", "close", "value"])
    isin = x["isin"].astype(str).str.strip()
    raw = pd.Series(np.where(isin.str.startswith("INE"), isin, "SYM:" + x["symbol"].astype(str)), index=x.index)
    x["id"] = raw.where(raw.isin(ids), x["symbol"].map(sym))
    x = pd.concat([x, nse_eq.ratios(x["open"], x["high"], x["low"], x["close"])], axis=1)
    x["date"] = pd.Timestamp(d)
    for c, r in zip(RK.OHLC, ("openr", "highr", "lowr")):
        x[c] = RK.to_bp(x[r])
    parts.append(x.dropna(subset=["id"]).sort_values("value").drop_duplicates("id", keep="last")[["date", "id", "close", *RK.OHLC]])
R = pd.concat(parts, ignore_index=True).rename(columns={"close": "close_eq"})
out = panel.merge(R, on=["date", "id"], how="left")
hit = out["close_eq"].notna()
agree = (out.loc[hit, "close_eq"] / out.loc[hit, "close"] - 1).abs() < 1e-3
print(f"rows {len(out):,} · matched {hit.mean():.2%} · close agrees on {agree.mean():.4%} of matched")
bad = hit & ~((out["close_eq"] / out["close"] - 1).abs() < 1e-3)
out.loc[bad, list(RK.OHLC)] = pd.NA                      # a row that is not the bundle's own stock: no ratios
out = out.drop(columns=["close_eq"])
print("ratios present:", out[list(RK.OHLC)].notna().mean().round(4).to_dict())
out.to_parquet(RK.DATA / "panel.parquet", index=False, compression="zstd")
print(f"wrote {RK.DATA / 'panel.parquet'} ({os.path.getsize(RK.DATA / 'panel.parquet') / 1e6:.1f} MB)")
