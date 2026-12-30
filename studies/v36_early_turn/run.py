"""v36 - the early turn against P, as PROTOCOL.md fixed it.

    SANKET_STORE=<v35 store>/splits V26_NOJOIN=1 python3 studies/v36_early_turn/run.py      # -> out/results.md, out/sets.csv
"""
import importlib.util, os, time
import multiprocessing as mp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("v26", os.path.join(ROOT, "studies", "v26_pick", "run.py"))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
RK, eng = V.RK, V.eng
OUT = os.path.join(HERE, "out")
HS = (5, 10, 21, 42, 63)
CONDS = ("ladder inside", "trend flat", "above the 50-day average", "histogram above zero", "risk momentum rising", "risk normal")
COST = 0.004


def one(j):
    """(rows, the six conditions a column each, all tapes ready, P) for stock column j."""
    rows = np.where(V.traded[:, j])[0]
    if len(rows) < V.SET.min_bars + 25:
        return j, None
    c = np.exp(V.C[rows, j])
    d = pd.DataFrame({"Open": c * V.OP[rows, j], "High": c * V.HI[rows, j], "Low": c * V.LO[rows, j], "Close": c,
                      "Volume": 1.0}, index=V.dates[rows])
    d["High"] = d[["High", "Open", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    try:
        f = eng.compute_frame(d, V.SET).reindex(d.index)
    except Exception as e:
        return j, repr(e)
    g = lambda k: pd.to_numeric(f[k], errors="coerce").to_numpy(np.float64)
    up, dn, T, u, rm, prk = (g(k) for k in ("lg_lad_up", "lg_lad_dn", "lg_trend", "lg_u", "lg_rmom", "lg_prk"))
    ma = pd.Series(c).rolling(50).mean().to_numpy()
    ready = np.isfinite(np.c_[up, dn, T, u, rm, prk, ma]).all(1)
    with np.errstate(invalid="ignore"):
        K = np.c_[(up == 0) & (dn == 0), np.abs(T) <= 0.5, c > ma, u > 0, rm > 0.10, (prk >= 100 / 3) & (prk < 200 / 3)]
    return j, (rows, K & ready[:, None], ready, f["p_buy"].fillna(False).astype(bool).to_numpy())


def first(on):
    """The bars on which a state begins, within one stock's own bars."""
    return on & ~np.r_[False, on[:-1]]


if __name__ == "__main__":
    t0 = time.time()
    R, dates, r, C, traded = V.R, V.dates, V.r, V.C, V.traded
    names = V.load("names")["symbol"]
    P = RK.Panel(dates, R.columns, r, V.join(V.load("value"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 V.join(V.load("close"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 np.zeros(len(R.columns)), names.reindex(R.columns).fillna(""))
    E = RK.Engine(P, from_listing=True)
    T, N = len(dates), len(R.columns)
    U5 = np.zeros((T, N), bool)
    ends = list(E.month_ends)
    for k, i in enumerate(ends):
        U5[i + 1: (ends[k + 1] if k + 1 < len(ends) else T - 1) + 1, E.members[i]] = True
    ever = np.where(U5.any(0))[0]
    nms = ["P", "E-new", "E-on"] + [f"without {x}" for x in CONDS]
    sets = {k: np.zeros((T, N), bool) for k in nms}
    alone, seen = np.zeros(6), 0
    fails = []
    with mp.Pool(os.cpu_count()) as pool:
        for j, out in pool.imap_unordered(one, ever, chunksize=4):
            if isinstance(out, str):
                fails.append((R.columns[j], out))
            elif out is not None:
                rows, K, ready, p = out
                on = K.all(1)
                sets["P"][rows, j], sets["E-on"][rows, j], sets["E-new"][rows, j] = p, on, first(on)
                for i, x in enumerate(CONDS):
                    sets[f"without {x}"][rows, j] = first(np.delete(K, i, 1).all(1))
                m = ready & U5[rows, j]
                alone += K[m].sum(0)
                seen += int(m.sum())
    print(f"{len(ever)} stocks, failed {len(fails)} [{time.time() - t0:.0f}s]", flush=True)
    assert not (sets["P"] & sets["E-on"]).any()

    lm = np.cumsum(np.log1p(np.nan_to_num(E.mkt, nan=0.0)))
    yrs = dates.year.to_numpy()
    periods = {"2007-16": (yrs >= 2007) & (yrs <= 2016), "2017-26": yrs >= 2017}
    halves = {"2007-11": (yrs >= 2007) & (yrs <= 2011), "2012-16": (yrs >= 2012) & (yrs <= 2016),
              "2017-21": (yrs >= 2017) & (yrs <= 2021), "2022-26": yrs >= 2022}
    res = []
    for h in HS:
        F = np.full((T, N), np.nan)
        F[: T - 1 - h] = np.exp(C[1 + h:] - C[1:T - h]) - 1
        F[: T - 1 - h][~traded[1:T - h]] = np.nan
        mk = np.full(T, np.nan)
        mk[: T - 1 - h] = np.exp(lm[1 + h:] - lm[1:T - h]) - 1
        X = F - mk[:, None]
        for nm, m0 in sets.items():
            m = m0 & U5 & np.isfinite(X)
            cnt = m.sum(1)
            s, w = (np.where(cnt > 0, np.where(m, Z, 0).sum(1) / np.maximum(cnt, 1), np.nan) for Z in (X, F))
            for pn, pm in {**periods, **halves}.items():
                x, v = s[pm & (cnt > 0)], X[m & pm[:, None]]
                res.append(dict(set=nm, h=h, period=pn, events=int(cnt[pm].sum()), dates=len(x), excess=x.mean(), t=V.nw(x, h),
                                raw=w[pm & (cnt > 0)].mean(), median=np.median(v), beat=(v > 0).mean()))
    G = pd.DataFrame(res)
    G.to_csv(os.path.join(OUT, "sets.csv"), index=False)
    g = lambda nm, h, p, k="excess": float(G[(G.set == nm) & (G.h == h) & (G.period == p)][k].iloc[0])
    ps = list(periods)
    sound = all(g("E-new", 21, p) > 0 and g("E-new", 21, p, "t") >= 2 for p in ps)
    better = sound and all(g("E-new", h, p) > g("P", h, p) for h in (10, 21) for p in ps)
    beside = sound and all(g("E-new", 21, p) > COST for p in ps)
    L = ["# v36 · results", "", f"{len(ever)} stocks ever in the 500, ledger failed on {len(fails)}. Excess over the equal-weight 500, per signal date, "
         f"before costs. Data to {dates[-1]:%d %b %Y}.", "",
         "| Set | Sessions | Period | Events | Excess | t | Raw | Median event | Beat the market |", "|---|---|---|---|---|---|---|---|---|"]
    for _, x in G[G.set.isin(["P", "E-new", "E-on"]) & G.period.isin(ps)].sort_values(["h", "set", "period"]).iterrows():
        L.append(f"| {x.set} | {x.h} | {x.period} | {x.events:,} | {x.excess:+.2%} | {x.t:.2f} | {x.raw:+.2%} | {x['median']:+.2%} | {x.beat:.0%} |")
    L += ["", "## The bar", "", f"- E replaces P: **{'pass' if better else 'fail'}**", f"- E beside P: **{'pass' if beside else 'fail'}**", "",
          "## Five years at a time, 21 sessions", "", "| Set | " + " | ".join(halves) + " |", "|---|" + "---|" * 4]
    for nm in ("P", "E-new"):
        L.append(f"| {nm} | " + " | ".join(f"{g(nm, 21, p):+.2%} (t {g(nm, 21, p, 't'):.1f})" for p in halves) + " |")
    L += ["", "## E-new with one condition left out, 21 sessions (looked at, not judged)", "",
          "| | How often it holds alone | 2007-16 | 2017-26 | Events 2017-26 |", "|---|---|---|---|---|",
          f"| all six | | {g('E-new', 21, ps[0]):+.2%} (t {g('E-new', 21, ps[0], 't'):.1f}) | {g('E-new', 21, ps[1]):+.2%} (t {g('E-new', 21, ps[1], 't'):.1f}) | {g('E-new', 21, ps[1], 'events'):,.0f} |"]
    for i, x in enumerate(CONDS):
        n = f"without {x}"
        L.append(f"| {n} | {alone[i] / seen:.0%} | {g(n, 21, ps[0]):+.2%} (t {g(n, 21, ps[0], 't'):.1f}) | {g(n, 21, ps[1]):+.2%} (t {g(n, 21, ps[1], 't'):.1f}) | {g(n, 21, ps[1], 'events'):,.0f} |")
    d = (sets["E-on"] & U5)[yrs >= 2017].sum(1)
    q = (sets["E-new"] & U5)[yrs >= 2017].sum(1)
    pq = (sets["P"] & U5)[yrs >= 2017].sum(1)
    L += ["", f"Names on an evening, 2017-26: E-on {d.mean():.1f} on average (none on {(d == 0).mean():.0%} of evenings, most {d.max()}); "
          f"E-new {q.mean():.1f}; P {pq.mean():.1f}."]
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "results.md"), "w").write(txt)
    print(txt, f"[{time.time() - t0:.0f}s]")
