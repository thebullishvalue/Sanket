"""Nightly: append every session NSE has published since the ranked book's bundle, trim it, save it.

    python3 scripts/refresh_ranks.py

Run by .github/workflows/ranks.yml after NSE's evening files are out; safe to run any time (a session the bundle has
is not fetched again, a holiday has no file).
"""
import os, sys
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import nse_eq                # noqa: E402
import ranks as RK           # noqa: E402

panel, base, record = RK.load_bundle()
last = panel["date"].max()
today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
new = nse_eq.sessions_after(last.date(), today.date())
print(f"bundle to {last:%d %b %Y}; NSE sessions since: {new['date'].nunique() if len(new) else 0}")
if len(new):
    panel, base = RK.extend(panel, base, new)
panel, base, alias = RK.join_splits(panel, base)       # a split stock keeps its history; stored joined
if len(new) or alias:
    panel, base = RK.trim(panel, base)
    panel.to_parquet(RK.DATA / "panel.parquet", index=False, compression="zstd")
    base.to_parquet(RK.DATA / "base.parquet", index=False)
    print(f"split ISINs joined: {len(alias)}" + (f" ({', '.join(sorted(base.set_index('id').loc[list(set(alias.values())), 'symbol']))})" if alias else ""))
    print(f"bundle now {panel['date'].min():%d %b %Y} – {panel['date'].max():%d %b %Y} · {panel['id'].nunique():,} stocks · "
          f"{len(panel):,} rows")

# the 20-name book: carry its state to the last complete month and add those months to its record, so the live
# roll stays short however far the bundle slides
L = RK.live(fetch=False)
B = L["book"]
if B is not None and B.get("state") is not None:
    rec = pd.read_parquet(RK.DATA / "book20_record.parquet")
    add = B["record"][B["record"]["sig"] > rec["sig"].max()] if "period" in B["record"] else B["record"].iloc[0:0]
    add = add[add["period"] == "live"] if len(add) else add
    B["state"].to_parquet(RK.DATA / "book20_state.parquet", index=False)
    if len(add):
        pd.concat([rec, add], ignore_index=True).to_parquet(RK.DATA / "book20_record.parquet", index=False)
    print(f"20-name book: state after {B['state']['last_sig'].iloc[0]:%b %Y} · {len(add)} month(s) added to its record")

# the R3 shadow (studies/v29_rank_trend): the trend tape at each new month-end, and the month(s) each ranking's books
# completed, recorded beside the book the app offers; nothing in that book changes
sh = RK.update_shadow(L["engine"], panel)
if len(sh):
    last = sh.groupby(["book", "ranking"])["sig"].max()
    print("R3 shadow record: " + " · ".join(f"{b} {r} to {s:%b %Y}" for (b, r), s in last.items()))
else:
    print(f"R3 shadow: nothing complete yet (its first month-end is {RK.SHADOW_FROM:%d %b %Y})")
