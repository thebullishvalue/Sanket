"""v15 - the ten characteristics, the monthly long-only book and its measures, exactly as PROTOCOL.md fixes them.

    SANKET_STORE=<dir> python3 studies/v15_ranks/research.py explore [--composite NAME=F1,F4,...]
    SANKET_STORE=<dir> python3 studies/v15_ranks/research.py confirm --composite A=... --composite B=...

explore  truncates the panel at 31 Dec 2016 BEFORE anything is computed: no later return can reach it.
confirm  refuses to run until EXPLORATION.md exists beside this file, and reports only books entered from Jan 2017.

The book: ranks on the last session of month m; bought at the close of the first session of m+1, held to the close of
the first session of m+2; the top quintile of U500, equal-weight; a stock that stops trading earns nothing from its
last close. Cost: 0.40% of every unit of weight traded, buys and sells alike (0.80% for a full round trip; the
stricter reading of the protocol's words). Measured against the equal-weight U500, gross of its own costs.
"""
import argparse, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.environ.get("SANKET_STORE", os.path.expanduser("~/.sanket_store"))
CUT = pd.Timestamp("2016-12-31")
COST, U_MAIN, U_SMALL, PRICE_MIN, HIST_MIN = 0.004, 500, 200, 20.0, 252
NAMES = {"F1": "Momentum 12-1", "F2": "Momentum 6-1", "F3": "Residual momentum", "F4": "52-week high", "F5": "Low volatility",
         "F6": "Low beta", "F7": "Short-term reversal", "F8": "Delivery", "F9": "Illiquidity", "F10": "Small size"}

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["explore", "confirm"])
ap.add_argument("--composite", action="append", default=[])
ap.add_argument("--years", action="store_true", help="year-by-year table for every test")
args = ap.parse_args()
if args.mode == "confirm" and not os.path.exists(os.path.join(HERE, "EXPLORATION.md")):
    sys.exit("confirmation is sealed until EXPLORATION.md is written")

load = lambda n: pd.read_parquet(os.path.join(STORE, f"panel_{n}.parquet"))
R, V, CL, DL = load("ret"), load("value"), load("close"), load("deliv")
if args.mode == "explore":                                  # the guard: nothing after the cut exists from here on
    R, V, CL, DL = (x.loc[:CUT] for x in (R, V, CL, DL))
dates = R.index
r = R.to_numpy(np.float64)
lg = np.log1p(np.nan_to_num(r, nan=0.0))
C = np.vstack([np.zeros((1, r.shape[1])), np.cumsum(lg, axis=0)])[1:]        # cumulative log price; a missing day is flat
nh = np.cumsum(~np.isnan(r), axis=0)
v = V.to_numpy(np.float64)
cl = CL.to_numpy(np.float64)
dl = DL.to_numpy(np.float64)
medv = V.rolling(126, min_periods=63).median().to_numpy(np.float64)

me = pd.Series(np.arange(len(dates)), index=dates).groupby([dates.year, dates.month]).max().to_numpy()   # month-end rows
me = me[me >= HIST_MIN]

# membership at each month-end, and the daily equal-weight market of the members (the latest month-end's)
members = {}
for i in me:
    ok = (nh[i] >= HIST_MIN) & (cl[i] >= PRICE_MIN) & np.isfinite(medv[i])
    idx = np.where(ok)[0]
    members[i] = idx[np.argsort(-medv[i, idx])][:U_MAIN]
mkt = np.full(len(dates), np.nan)
cur = None
for t in range(len(dates)):
    if cur is not None:
        mkt[t] = np.nanmean(r[t, cur]) if np.isfinite(r[t, cur]).any() else np.nan
    if t in members:
        cur = members[t]


def window_stats(i, cols):
    """beta, residual momentum, vol over the 252 sessions to i."""
    W = r[i - 251:i + 1][:, cols]
    m = mkt[i - 251:i + 1][:, None]
    ok = np.isfinite(W) & np.isfinite(m)
    n = ok.sum(0)
    Wz, mz = np.where(ok, W, 0.0), np.where(ok, m, 0.0)
    mw, mm = Wz.sum(0) / np.maximum(n, 1), mz.sum(0) / np.maximum(n, 1)
    cov = (Wz * mz).sum(0) / np.maximum(n, 1) - mw * mm
    var = (mz * mz).sum(0) / np.maximum(n, 1) - mm * mm
    beta = cov / np.where(var > 0, var, np.nan)
    e = np.where(ok, W - beta[None, :] * m, np.nan)
    e_part = e[: 252 - 21]
    k = np.isfinite(e_part).sum(0)
    res = np.nansum(e_part, 0) / (np.nanstd(e_part, 0) * np.sqrt(np.maximum(k, 1)))
    vol = np.nanstd(np.where(ok, W, np.nan), 0)
    bad = n < 200
    for a in (beta, res, vol):
        a[bad] = np.nan
    return beta, res, vol


rows = []          # one per (month-end, member): the characteristics and the holding return
pos_of = {d: k for k, d in enumerate(me)}
for k, i in enumerate(me[:-1]):
    j = me[k + 1]
    e1, e2 = i + 1, j + 1
    if e2 >= len(dates):
        break
    cols = members[i]
    beta, res, vol = window_stats(i, cols)
    P = np.exp(C[i - 251:i + 1][:, cols])
    f = {
        "F1": np.exp(C[i - 21, cols] - C[i - 252, cols]) - 1,
        "F2": np.exp(C[i - 21, cols] - C[i - 126, cols]) - 1,
        "F3": res,
        "F4": P[-1] / P.max(0),
        "F5": -vol,
        "F6": -beta,
        "F7": -(np.exp(C[i, cols] - C[i - 21, cols]) - 1),
        "F8": np.nanmean(dl[i - 62:i + 1][:, cols], 0),
        "F9": np.nanmean(np.abs(r[i - 125:i + 1][:, cols]) / np.where(v[i - 125:i + 1][:, cols] > 0, v[i - 125:i + 1][:, cols], np.nan), 0),
        "F10": -np.log(medv[i, cols]),
    }
    hold = np.exp(C[e2, cols] - C[e1, cols]) - 1
    df = pd.DataFrame(f)
    df["id"], df["sig"], df["entry"], df["exit"], df["hold"], df["rank_liq"] = cols, dates[i], dates[e1], dates[e2], hold, np.arange(len(cols))
    rows.append(df)
X = pd.concat(rows, ignore_index=True)
if args.mode == "confirm":
    X = X[X["entry"] > CUT]
else:
    X = X[X["exit"] <= CUT]
for spec in args.composite:
    name, fs = spec.split("=")
    X[name] = X.groupby("sig")[fs.split(",")].rank(pct=True).mean(axis=1)


def book(X, f, universe=U_MAIN):
    """Monthly excess of the top quintile over the equal-weight universe, net and gross; also Q5-Q1 gross."""
    out, prev = [], set()
    for s, g in X[X["rank_liq"] < universe].groupby("sig"):
        g = g.dropna(subset=[f, "hold"])
        if len(g) < 50:
            continue
        q = g[f].rank(pct=True)
        top, bot = g[q > 0.8], g[q <= 0.2]
        names = set(top["id"])
        n = max(len(names), 1)
        traded = (len(names - prev) + len(prev - names)) / n if prev else 1.0       # sum |dw|, equal weights
        prev = names
        bench = g["hold"].mean()
        gross = top["hold"].mean()
        out.append(dict(sig=s, year=pd.Timestamp(s).year, gross=gross - bench, net=gross - COST * traded - bench,
                        ls=top["hold"].mean() - bot["hold"].mean(), traded=traded))
    return pd.DataFrame(out)


def nw_t(x, lags=3):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n, mu = len(x), x.mean()
    e = x - mu
    s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(s / n)


def summary(b):
    x = b["net"].to_numpy()
    cum = np.cumprod(1 + x)
    dd = float((cum / np.maximum.accumulate(cum) - 1).min())
    yrs = b.groupby("year")["net"].apply(lambda s: np.prod(1 + s) - 1)
    return dict(ann=x.mean() * 12, t=nw_t(x), sharpe=x.mean() / x.std(ddof=1) * np.sqrt(12), dd=dd,
                turn=b["traded"].mean() * 12 / 2, hit=float((yrs > 0).mean()), years=len(yrs),
                gross=b["gross"].mean() * 12, ls=b["ls"].mean() * 12, ls_t=nw_t(b["ls"]), months=len(b), by_year=yrs)


tests = list(NAMES) + [c.split("=")[0] for c in args.composite]
label = {**NAMES, **{c.split("=")[0]: f"composite {c.split('=')[1]}" for c in args.composite}}
span = f"{X['entry'].min():%b %Y} – {X['exit'].max():%b %Y}"
L = [f"# v15 · {'exploration' if args.mode == 'explore' else 'CONFIRMATION'} · books entered {span}", "",
     f"Top quintile of U500 vs the equal-weight U500 · monthly · net of {COST:.2%} per unit of weight traded · "
     f"{X.groupby('sig').size().median():.0f} members a month (median)", "",
     "| | Characteristic | Excess / yr, net | t (NW) | Sharpe | Worst | Turnover / yr | Years up | Gross / yr | Q5−Q1 / yr (t) | U200 net / yr (t) |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
res = {}
for f in tests:
    s = summary(book(X, f))
    s2 = summary(book(X, f, U_SMALL))
    res[f] = s
    L.append(f"| {f} | {label[f]} | {s['ann']:+.1%} | {s['t']:.2f} | {s['sharpe']:.2f} | {s['dd']:.0%} | {s['turn']:.1f}× | "
             f"{s['hit'] * s['years']:.0f}/{s['years']} | {s['gross']:+.1%} | {s['ls']:+.1%} ({s['ls_t']:.1f}) | {s2['ann']:+.1%} ({s2['t']:.1f}) |")
if args.years:
    yrs = sorted(set().union(*[set(res[f]["by_year"].index) for f in tests]))
    L += ["", "Net excess by year:", "", "| | " + " | ".join(str(y) for y in yrs) + " |", "|---|" + "---|" * len(yrs)]
    for f in tests:
        by = res[f]["by_year"]
        L.append(f"| {f} | " + " | ".join(f"{by.get(y, np.nan):+.1%}" for y in yrs) + " |")
if args.mode == "explore":
    M = pd.DataFrame({f: book(X, f).set_index("sig")["net"] for f in NAMES})
    cm = M.corr()
    L += ["", "Correlation of the monthly net excess:", "", "| | " + " | ".join(cm.columns) + " |", "|---|" + "---|" * len(cm)]
    L += [f"| {a} | " + " | ".join(f"{cm.loc[a, b]:+.2f}" for b in cm.columns) + " |" for a in cm.index]
else:
    L += ["", "## Verdicts (PROTOCOL.md: t ≥ 2.64 and positive net excess in 2017–2021 and in 2022–2026)", "",
          "| | | t | 2017–21 | 2022–26 | Verdict |", "|---|---|---|---|---|---|"]
    for f in tests:
        by = res[f]["by_year"]
        h1 = np.prod(1 + by[by.index <= 2021]) - 1
        h2 = np.prod(1 + by[by.index >= 2022]) - 1
        ok = res[f]["t"] >= 2.64 and h1 > 0 and h2 > 0
        L.append(f"| {f} | {label[f]} | {res[f]['t']:.2f} | {h1:+.1%} | {h2:+.1%} | {'PASS' if ok else 'fail'} |")
txt = "\n".join(L)
print(txt)
open(os.path.join(HERE, "out", f"{args.mode}.md"), "w").write(txt + "\n")
