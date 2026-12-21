"""v27 - the Signal Screen's own record for sets P and L, re-measured with the app's engine on the split-joined panel.

    SANKET_STORE=<dir> python3 studies/v27_set_records/run.py            # splits joined
    SANKET_STORE=<dir> V26_NOJOIN=1 python3 studies/v27_set_records/run.py   # v15's panel as it was

The screen quotes v23's numbers (engine.SET_RECORD), which were measured with the Indicator terminal's port of the
engine on v15's panel, where a stock that split restarted with no history. This re-measures the same thing the same
way (v23 sets.py: U500 stock-days, from the close after the signal over 21 sessions, excess over the equal-weight U500,
averaged per date, Newey-West t with lags = 21), with Sanket's own engine.add_features - the code that fires P and L
on the screen - on v26's data (split-adjusted bars, ISINs joined across splits).
"""
import importlib.util, os, sys, time
import multiprocessing as mp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("v26", os.path.join(ROOT, "studies", "v26_pick", "run.py"))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
RK, eng = V.RK, V.eng
HS = (10, 21)
CUT = pd.Timestamp("2016-12-31")
TAG = "unjoined" if os.environ.get("V26_NOJOIN") else "joined"


def one(j):
    rows = np.where(V.traded[:, j])[0]
    if len(rows) < V.SET.min_bars + 25:
        return j, None
    c = np.exp(V.C[rows, j])
    d = pd.DataFrame({"Open": c * V.OP[rows, j], "High": c * V.HI[rows, j], "Low": c * V.LO[rows, j], "Close": c,
                      "Volume": 1.0}, index=V.dates[rows])
    d["High"] = d[["High", "Open", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    g = eng.add_features(d, V.SET)
    return j, (rows, g["P_Buy"].to_numpy(bool), g["L_Sell"].to_numpy(bool))


if __name__ == "__main__":
    t0 = time.time()
    R, dates, r = V.R, V.dates, V.r
    names = V.load("names")["symbol"]
    P = RK.Panel(dates, R.columns, r, V.join(V.load("value"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 V.join(V.load("close"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 np.zeros(len(R.columns)), names.reindex(R.columns).fillna(""))
    E = RK.Engine(P, from_listing=True)
    T, N = len(dates), len(R.columns)
    U5 = np.zeros((T, N), bool)
    ends = list(E.month_ends)
    for k, i in enumerate(ends):
        nxt = ends[k + 1] if k + 1 < len(ends) else T - 1
        U5[i + 1:nxt + 1, E.members[i]] = True
    ever = np.where(U5.any(0))[0]
    PB, LS = np.zeros((T, N), bool), np.zeros((T, N), bool)
    with mp.Pool(os.cpu_count()) as pool:
        for j, out in pool.imap_unordered(one, ever, chunksize=4):
            if out is not None:
                rows, pb, ls = out
                PB[rows, j], LS[rows, j] = pb, ls
    print(f"{TAG}: {len(ever)} stocks [{time.time() - t0:.0f}s]", flush=True)
    lm = np.cumsum(np.log1p(np.nan_to_num(E.mkt, nan=0.0)))
    yrs = dates.year.to_numpy()
    out = []
    for h in HS:
        F = np.full((T, N), np.nan)
        F[: T - 1 - h] = np.exp(V.C[1 + h:] - V.C[1:T - h]) - 1
        F[: T - 1 - h][~V.traded[1:T - h]] = np.nan
        mk = np.full(T, np.nan)
        mk[: T - 1 - h] = np.exp(lm[1 + h:] - lm[1:T - h]) - 1
        X = F - mk[:, None]
        for nm, M in (("P", PB), ("L", LS)):
            for per, pm in (("2007-16", (yrs >= 2007) & (dates <= CUT)), ("2017-26", dates > CUT)):
                m = M & U5 & np.isfinite(X) & pm[:, None]
                cnt = m.sum(1)
                ok = cnt > 0
                xs = np.where(m, X, 0).sum(1)[ok] / cnt[ok]
                rs = np.where(m, F, 0).sum(1)[ok] / cnt[ok]
                out.append(dict(panel=TAG, set=nm, h=h, period=per, events=int(m.sum()), excess=xs.mean(), t=V.nw(xs, h),
                                raw=rs.mean(), beat=float((X[m] > 0).mean())))
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(HERE, "out", f"records_{TAG}.csv"), index=False)
    print(df.assign(excess=lambda d: (100 * d.excess).round(2), raw=lambda d: (100 * d.raw).round(2)).round(2).to_string(index=False))
