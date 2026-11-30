"""v15 -> the app: the ranked book's record and its live data bundle, and the check that the live module (ranks.py)
is the study's rule.

    SANKET_STORE=<dir> python3 studies/v15_ranks/bundle.py [sessions]

1. ranks.Engine on the full 2006 – 2026 panel: its monthly book must reproduce the study's confirmation (B: +6.4% a
   year, t = 2.75). Written to data/ranks/record.parquet (every month 2007 on, flagged design / confirmation).
2. The bundle: the last `sessions` sessions (default 760) of every stock that was in the top 1,000 by liquidity at any
   month-end in them, with each stock's count of returns before the bundle (data/ranks/panel.parquet, base.parquet).
3. ranks.Engine on the bundle must hold the same book as on the full panel for every month it shows.
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import ranks as RK                     # noqa: E402

STORE = os.environ.get("SANKET_STORE", os.path.expanduser("~/.sanket_store"))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 760
OUT = os.path.join(ROOT, "data", "ranks")
os.makedirs(OUT, exist_ok=True)
CUT = pd.Timestamp("2016-12-31")

load = lambda n: pd.read_parquet(os.path.join(STORE, f"panel_{n}.parquet"))
R, V, CL = load("ret"), load("value"), load("close")
names = pd.read_parquet(os.path.join(STORE, "panel_names.parquet"))["symbol"]
V, CL = V.reindex(columns=R.columns), CL.reindex(columns=R.columns)
full = RK.Panel(R.index, R.columns, R.to_numpy(np.float64), V.to_numpy(np.float64), CL.to_numpy(np.float64),
                np.zeros(R.shape[1]), names.reindex(R.columns).fillna(pd.Series(R.columns, index=R.columns)))
E = RK.Engine(full, from_listing=True)
rec = E.live_record()
rec["period"] = np.where(rec["entry"] > CUT, "confirmation", np.where(rec["exit"] <= CUT, "design", "boundary"))


def nw_t(x, lags=3):
    x = np.asarray(x, float); n, mu = len(x), x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(s / n)


for p, g in rec.groupby("period"):
    print(f"{p:13s} months {len(g):3d} · net excess {g.net.mean() * 12:+.2%}/yr · t {nw_t(g.net):.2f} · gross {g.gross.mean() * 12:+.2%}/yr")
rec.to_parquet(os.path.join(OUT, "record.parquet"), index=False)

# ── the bundle ──
start = len(R) - N
Rb, Vb, Cb = R.iloc[start:], V.iloc[start:], CL.iloc[start:]
medv = Vb.rolling(126, min_periods=63).median()
me = pd.Series(np.arange(len(Rb)), index=Rb.index).groupby([Rb.index.year, Rb.index.month]).max().to_numpy()
keep = set()
for i in me:
    row = medv.iloc[i].dropna()
    keep |= set(row.sort_values(ascending=False).index[:1000])
keep = sorted(keep)
nh0 = R.iloc[:start][keep].notna().sum()
long = (pd.concat({"ret": Rb[keep].stack(future_stack=True), "value": Vb[keep].stack(future_stack=True),
                   "close": Cb[keep].stack(future_stack=True)}, axis=1)
        .dropna(how="all").reset_index().rename(columns={"level_0": "date", "level_1": "id"}))
long.columns = ["date", "id", "ret", "value", "close"]
for c in ("ret", "value", "close"):
    long[c] = long[c].astype("float32")
long.to_parquet(os.path.join(OUT, "panel.parquet"), index=False, compression="zstd")
# every stock in the archive: a stock held in the bundle counts the returns before it; any other, all of its returns
# (none are in the bundle), so if it turns liquid later its history is already counted
cnt_all = R.notna().sum()
nh0_all = cnt_all.copy()
nh0_all.loc[keep] = nh0.reindex(keep)
import nse_eq                                                         # noqa: E402
nm = None
for back in range(0, 10):
    nm = nse_eq.session((Rb.index[-1] - pd.Timedelta(days=back)).date())
    if nm is not None:
        break
nm = nm.set_index("id")["name"] if nm is not None else pd.Series(dtype=str)
base = pd.DataFrame({"id": R.columns, "nh0": nh0_all.reindex(R.columns).to_numpy().astype("int32"),
                     "symbol": names.reindex(R.columns).to_numpy(), "name": nm.reindex(R.columns).fillna("").to_numpy()})
base.to_parquet(os.path.join(OUT, "base.parquet"), index=False)
print(f"bundle: {N} sessions {Rb.index[0]:%d %b %Y} – {Rb.index[-1]:%d %b %Y} · {len(keep):,} stocks · {len(long):,} rows · "
      f"{os.path.getsize(os.path.join(OUT, 'panel.parquet')) / 1e6:.1f} MB")

# ── the check ──
long = long.merge(base[["id", "symbol"]], on="id", how="left")
Eb = RK.Engine(RK.Panel.from_long(long, base))
fb = {b["sig"]: set(b["rank"].loc[b["rank"]["book"], "id"]) for b in E.books()}
same, diff = [], []
for b in Eb.books():
    s = set(b["rank"].loc[b["rank"]["book"], "id"])
    (same if s == fb.get(b["sig"]) else diff).append((b["sig"], len(s ^ fb.get(b["sig"], set()))))
print("months the bundle ranks:", len(same) + len(diff), "· identical books:", len(same),
      "· differing:", [(f"{d:%b %Y}", k) for d, k in diff])
