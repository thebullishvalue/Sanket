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
    panel, base = RK.trim(panel, base)
    panel.to_parquet(RK.DATA / "panel.parquet", index=False, compression="zstd")
    base.to_parquet(RK.DATA / "base.parquet", index=False)
    print(f"bundle now {panel['date'].min():%d %b %Y} – {panel['date'].max():%d %b %Y} · {panel['id'].nunique():,} stocks · "
          f"{len(panel):,} rows")
