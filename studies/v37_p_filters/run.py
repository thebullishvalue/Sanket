"""v37 - P with v36's conditions added, as PROTOCOL.md fixed it.

    SANKET_STORE=<v35 store>/splits V26_NOJOIN=1 python3 studies/v37_p_filters/run.py      # -> out/results.md, out/sets.csv
"""
import importlib.util, itertools, os, sys
import multiprocessing as mp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("v36e", os.path.join(HERE, "..", "v36_early_turn", "entry.py"))
Q = importlib.util.module_from_spec(spec)
sys.modules["v36e"] = Q
spec.loader.exec_module(Q)
V = Q.V
OUT = os.path.join(HERE, "out")
NAMES = {"L": "ladder inside", "M": "above the 50-day average", "R": "risk momentum rising", "N": "risk normal"}


def one(j):
    """(sessions, P, the four conditions) for stock column j."""
    rows = np.where(V.traded[:, j])[0]
    if len(rows) < V.SET.min_bars + 25:
        return j, None
    c = np.exp(V.C[rows, j])
    d = pd.DataFrame({"Open": c * V.OP[rows, j], "High": c * V.HI[rows, j], "Low": c * V.LO[rows, j], "Close": c, "Volume": 1.0},
                     index=V.dates[rows])
    d["High"], d["Low"] = d[["High", "Open", "Close"]].max(axis=1), d[["Low", "Open", "Close"]].min(axis=1)
    f = V.eng.compute_frame(d, V.SET).reindex(d.index)
    up, dn, rm, prk = (pd.to_numeric(f[k], errors="coerce").to_numpy(np.float64) for k in ("lg_lad_up", "lg_lad_dn", "lg_rmom", "lg_prk"))
    ma = pd.Series(c).rolling(50).mean().to_numpy()
    with np.errstate(invalid="ignore"):                          # a missing reading compares False: its condition is blocked
        K = np.c_[(up == 0) & (dn == 0), c > ma, rm > 0.10, (prk >= 100 / 3) & (prk < 200 / 3)]
        known = np.isfinite(np.c_[up, ma, rm, prk])
    return j, (rows, f["p_buy"].fillna(False).astype(bool).to_numpy(), K, known)


def hac(z, lags):
    s = z @ z
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (z[l:] @ z[:-l])
    return np.sqrt(s) if s > 0 else np.nan


def daily(m, X):
    """(per-session mean of X over m, the sessions with any)."""
    c = m.sum(1)
    return np.where(m, X, 0).sum(1) / np.maximum(c, 1), c > 0


def gain(a, b, pm, h):
    """Mean of a minus mean of b over the sessions pm, and its t; a and b as daily() gives them."""
    ia, ib = a[1] & pm, b[1] & pm
    ma, mb = a[0][ia].mean(), b[0][ib].mean()
    z = np.where(ia, a[0] - ma, 0) / ia.sum() - np.where(ib, b[0] - mb, 0) / ib.sum()
    return ma - mb, (ma - mb) / hac(z[pm], h)


if __name__ == "__main__":
    dates, C, traded = V.dates, V.C, V.traded
    names = V.load("names")["symbol"]
    P = V.RK.Panel(dates, V.R.columns, V.r, *(V.load(k).reindex(index=dates, columns=V.R.columns).to_numpy(np.float64) for k in ("value", "close")),
                   np.zeros(len(V.R.columns)), names.reindex(V.R.columns).fillna(""))
    E = V.RK.Engine(P, from_listing=True)
    T, N = C.shape
    O = C + np.log(V.OP)
    U5, FO = np.zeros((T, N), bool), np.zeros((T, N), bool)
    ends = list(E.month_ends)
    for k, i in enumerate(ends):
        U5[i + 1: (ends[k + 1] if k + 1 < len(ends) else T - 1) + 1, E.members[i]] = True
    link = dict(pd.read_csv(os.path.join(HERE, "..", "v35_splits", "out", "splits.csv"))[["later", "first"]].values)
    fm = pd.read_parquet(os.path.join(V.STORE, "fno_members.parquet"))
    fm["date"], fm["id"] = pd.to_datetime(fm["date"]), fm["id"].replace(link)
    ix = {c: i for i, c in enumerate(V.R.columns)}
    fd = sorted(fm["date"].unique())
    for d, nxt in zip(fd, fd[1:] + [dates[-1]]):
        FO[np.ix_((dates > d) & (dates <= nxt), [ix[i] for i in fm.loc[fm["date"] == d, "id"] if i in ix])] = True
    PB = np.zeros((T, N), bool)
    K, KN = np.zeros((4, T, N), bool), np.zeros((4, T, N), bool)
    with mp.Pool(os.cpu_count()) as pool:
        for j, out in pool.imap_unordered(one, np.where((U5 | FO).any(0))[0], chunksize=4):
            if out is not None:
                rows, p, k, kn = out
                PB[rows, j], K[:, rows, j], KN[:, rows, j] = p, k.T, kn.T
    keys = list(NAMES)
    combos = ["".join(x) for n in range(1, 5) for x in itertools.combinations(keys, n)]
    sets = {"P": PB, **{c: PB & np.logical_and.reduce([K[keys.index(x)] for x in c]) for c in combos}}
    sets.update({f"not {x}": PB & ~K[i] & KN[i] for i, x in enumerate(keys)})
    if len(sys.argv) > 1:
        np.savez(sys.argv[1], PB=PB, K=K, FO=FO)
    lm = np.cumsum(np.log1p(np.nan_to_num(E.mkt, nan=0.0)))
    m = U5 & traded
    lo = (lm - np.log1p(np.where(m, np.expm1(C - O), 0).sum(1) / np.maximum(m.sum(1), 1)))[:, None]
    yrs = dates.year.to_numpy()
    per = {"2007-16": (yrs >= 2007) & (yrs <= 2016), "2017-26": yrs >= 2017, "2017-21": (yrs >= 2017) & (yrs <= 2021), "2022-26": yrs >= 2022}
    res = []
    for h in (10, 21):
        F = np.expm1(Q.forward("next open", h, C, O, traded))
        X = F - np.expm1(Q.forward("next open", h, lm[:, None], lo, np.ones((T, 1), bool)))
        for un, U in (("500", U5), ("F&O", FO)):
            ok = U & np.isfinite(X)
            base = daily(PB & ok, X)
            for nm, s in sets.items():
                q = s & ok
                a, w = daily(q, X), daily(q, F)
                for pn, pm in per.items():
                    i = a[1] & pm
                    if i.sum() < 40:
                        continue
                    g, gt = gain(a, base, pm, h) if nm != "P" else (np.nan, np.nan)
                    v = X[q & pm[:, None]]
                    res.append(dict(set=nm, universe=un, h=h, period=pn, events=len(v), dates=int(i.sum()), excess=a[0][i].mean(), t=V.nw(a[0][i], h),
                                    gain=g, gain_t=gt, raw=w[0][i].mean(), median=np.median(v), beat=(v > 0).mean()))
    G = pd.DataFrame(res)
    G.to_csv(os.path.join(OUT, "sets.csv"), index=False)
    A = {(r.set, r.universe, r.h, r.period): r for r in G.itertuples()}
    d, c = "2007-16", "2017-26"
    pool = [x for x in combos if ("%s" % x, "500", 21, d) in A and A[x, "500", 21, d].events >= 1000]
    pick = max(pool, key=lambda x: A[x, "500", 21, d].excess)
    y = A[pick, "500", 21, c]
    t1, t2, t3 = y.t >= 2, y.gain_t >= 2, A[pick, "F&O", 21, c].excess > A["P", "F&O", 21, c].excess
    label = lambda x: "P" if x == "P" else "P, not " + NAMES[x[4:]] if x.startswith("not") else "P + " + " + ".join(NAMES[k] for k in x)
    L = ["# v37 · results", "", f"Next open to the close of the 21st session after the signal, excess over the equal-weight 500, before costs. Data to {dates[-1]:%d %b %Y}.", ""]
    for un in ("500", "F&O"):
        L += [f"## {'The 500' if un == '500' else 'F&O members'}", "", "| Set | 2007-16 | Gain on P | Events | 2017-26 | Gain on P | Events | Beat | 2017-21 | 2022-26 |", "|" + "---|" * 10]
        for x in sorted(sets, key=lambda x: (x != "P", x.startswith("not"), -(A[x, un, 21, d].excess if (x, un, 21, d) in A else -9))):
            r = [A.get((x, un, 21, p)) for p in per]
            f = lambda z: f"{z.excess:+.2%} (t {z.t:.1f})" if z else "few"
            g = lambda z: f"{z.gain:+.2%} (t {z.gain_t:.1f})" if z and x != "P" else ""
            n = lambda z: f"{z.events:,}" if z else ""
            L.append(f"| {label(x)} | {f(r[0])} | {g(r[0])} | {n(r[0])} | {f(r[1])} | {g(r[1])} | {n(r[1])} | {f'{r[1].beat:.0%}' if r[1] else ''} | {f(r[2])} | {f(r[3])} |")
        L.append("")
    L += ["## The bar", "", f"Picked on 2007-16 (among {len(pool)} with 1,000 events): **{label(pick)}**", "",
          f"- 2017-26 excess, t ≥ 2: {y.excess:+.2%}, t {y.t:.2f}: {'pass' if t1 else 'fail'}",
          f"- 2017-26 gain over P, t ≥ 2: {y.gain:+.2%}, t {y.gain_t:.2f}: {'pass' if t2 else 'fail'}",
          f"- F&O, 2017-26, above P: {A[pick, 'F&O', 21, c].excess:+.2%} against {A['P', 'F&O', 21, c].excess:+.2%}: {'pass' if t3 else 'fail'}",
          f"- Verdict: **{'pass' if t1 and t2 and t3 else 'fail'}**"]
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "results.md"), "w").write(txt)
    print(txt)
