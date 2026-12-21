"""v30 - a stronger trend cut-off for P ▲ (T ≥ 1.785), tested on NSE liquidity ranks 501-1000, as PROTOCOL.md fixed it.

    SANKET_STORE=<v26 store> python3 studies/v30_strong_trend/run.py      # -> out/*.csv, then report.py

v26's data and code (studies/v26_pick/run.py): Sanket's set P and trend tape from engine.add_features on each stock's
split-adjusted bars; the U500 from ranks.Engine; the N500 is the same filters ranked 501 to 1000 by median value.
"""
import importlib.util, os, time
import multiprocessing as mp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("v26", os.path.join(ROOT, "studies", "v26_pick", "run.py"))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
RK = V.RK
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
CUT, H, H2 = 1.785, 10, 21
COSTS = {"net_0.40": 0.004, "net_0.80": 0.008}
BANDS = [(1.0, 1.25), (1.25, 1.5), (1.5, 1.785), (1.785, 2.25), (2.25, np.inf)]


def one(j):
    """v26's ledger run for stock column j (defined here so the worker processes can pickle it)."""
    return V.one(j)


def next500(E, i):
    """Stocks passing the U500's own filters at session i, ranked 501 to 1000 by 126-session median value."""
    ok = (E.nh[i] >= RK.HIST_MIN) & (E.P.cl[i] >= RK.PRICE_MIN) & np.isfinite(E.medv[i])
    idx = np.where(ok)[0]
    return idx[np.argsort(-E.medv[i, idx])][RK.U500:2 * RK.U500]


if __name__ == "__main__":
    t0 = time.time()
    R, dates, r, C, traded = V.R, V.dates, V.r, V.C, V.traded
    names = V.load("names")["symbol"]
    P = RK.Panel(dates, R.columns, r, V.join(V.load("value"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 V.join(V.load("close"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 np.zeros(len(R.columns)), names.reindex(R.columns).fillna(""))
    E = RK.Engine(P, from_listing=True)
    T, N = len(dates), len(R.columns)
    ends = list(E.month_ends)

    # membership by session: the latest month-end's set, from the session after it (as v26)
    U5, N5 = np.zeros((T, N), bool), np.zeros((T, N), bool)
    sizes = []
    for k, i in enumerate(ends):
        nxt = ends[k + 1] if k + 1 < len(ends) else T - 1
        sl = slice(i + 1, nxt + 1)
        n5 = next500(E, i)
        U5[sl, E.members[i]] = True
        N5[sl, n5] = True
        sizes.append(dict(date=dates[i], u500=len(E.members[i]), n500=len(n5)))
    sizes = pd.DataFrame(sizes)
    sizes.to_csv(os.path.join(OUT, "sizes.csv"), index=False)
    assert not (U5 & N5).any()
    print(f"panel {T:,} x {N:,} · month-ends {len(ends)} · N500 median size "
          f"{int(sizes['n500'].median())} [{time.time() - t0:.0f}s]", flush=True)

    # set P and the trend tape on every stock ever in either universe (cached: the ledger is the slow part)
    cpb, ctr = os.path.join(V.STORE, "v30_pb.npy"), os.path.join(V.STORE, "v30_tr.npy")
    if os.path.exists(cpb) and os.path.exists(ctr):
        PB, TR = np.load(cpb), np.load(ctr)
        fails = []
    else:
        ever = np.where(U5.any(0) | N5.any(0))[0]
        PB, TR, fails = np.zeros((T, N), bool), np.full((T, N), np.nan, np.float32), []
        with mp.Pool(os.cpu_count()) as pool:
            for k, (j, out) in enumerate(pool.imap_unordered(one, ever, chunksize=4)):
                if isinstance(out, str):
                    fails.append((R.columns[j], out))
                elif out is not None:
                    rows, pb, tr = out
                    PB[rows, j], TR[rows, j] = pb, tr
                if k % 250 == 0:
                    print(f"  ledger {k}/{len(ever)} [{time.time() - t0:.0f}s]", flush=True)
        np.save(cpb, PB)
        np.save(ctr, TR)
    pd.DataFrame(fails, columns=["id", "error"]).to_csv(os.path.join(OUT, "failed.csv"), index=False)
    print(f"ledger ready · failed {len(fails)} [{time.time() - t0:.0f}s]", flush=True)

    # forward returns from the close after the signal (t+1) to h sessions later, and each universe's market
    def fwd(h):
        F = np.full((T, N), np.nan)
        F[: T - 1 - h] = np.exp(C[1 + h:] - C[1:T - h]) - 1
        F[~traded] = np.nan
        F[: T - 1 - h][~traded[1:T - h]] = np.nan
        return F

    def mkt_fwd(m, h):
        lm = np.cumsum(np.log1p(np.nan_to_num(m, nan=0.0)))
        out = np.full(T, np.nan)
        out[: T - 1 - h] = np.exp(lm[1 + h:] - lm[1:T - h]) - 1
        return out

    def ew(mask):
        x = np.where(mask & np.isfinite(r), r, np.nan)
        with np.errstate(all="ignore"):
            return np.nanmean(x, axis=1)

    UNI = {"N500": N5, "U500": U5}
    MK = {"N500": ew(N5), "U500": E.mkt}
    Tn = np.nan_to_num(TR, nan=-9)
    S = Tn >= CUT
    groups = {"G0": PB, "GS": PB & S, "GW": PB & ~S, "CS": S & ~PB}
    for lo, hi in BANDS:
        groups[f"B[{lo},{hi})"] = PB & (Tn >= lo) & (Tn < hi)
    yrs = dates.year.to_numpy()
    periods = {"2007-2016": (yrs >= 2007) & (yrs <= 2016), "2017-2026": yrs >= 2017}

    res, diffs, spread = [], [], []
    for h in (H, H2):
        F = fwd(h)
        for un, mask in UNI.items():
            X = F - mkt_fwd(MK[un], h)[:, None]
            series = {}
            for g, gm in groups.items():
                m = gm & mask & np.isfinite(X)
                cnt = m.sum(1)
                with np.errstate(all="ignore"):
                    series[g] = (pd.Series(np.where(cnt > 0, np.where(m, X, 0).sum(1) / np.maximum(cnt, 1), np.nan), index=dates),
                                 pd.Series(np.where(cnt > 0, np.where(m, F, 0).sum(1) / np.maximum(cnt, 1), np.nan), index=dates), cnt)
                if h == H and g in ("G0", "GS", "GW", "CS"):
                    for pn, pm in periods.items():
                        x = X[m & pm[:, None]]
                        spread.append(dict(universe=un, period=pn, group=g, events=len(x), beat=float((x > 0).mean()),
                                           median=float(np.median(x)), lose5=float((x < -0.05).mean()),
                                           win5=float((x > 0.05).mean())))
            for pn, pm in periods.items():
                for g, (sx, sr, cnt) in series.items():
                    x = sx[pm].dropna()
                    row = dict(h=h, universe=un, period=pn, group=g, events=int(cnt[pm].sum()), dates=len(x),
                               excess=x.mean(), t=V.nw(x, h), raw=sr[pm].dropna().mean())
                    for k_, c in COSTS.items():
                        row[k_] = x.mean() - c
                    res.append(row)
                for a, b in (("GS", "GW"), ("GS", "G0"), ("GS", "CS")):
                    d = (series[a][0] - series[b][0])[pm].dropna()
                    diffs.append(dict(h=h, universe=un, period=pn, diff=f"{a} - {b}", dates=len(d), mean=d.mean(), t=V.nw(d, h)))
    pd.DataFrame(res).to_csv(os.path.join(OUT, "groups.csv"), index=False)
    pd.DataFrame(diffs).to_csv(os.path.join(OUT, "diffs.csv"), index=False)
    pd.DataFrame(spread).to_csv(os.path.join(OUT, "spread.csv"), index=False)
    print(f"done [{time.time() - t0:.0f}s]")
