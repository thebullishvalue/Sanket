"""v33 - Trend Reversal as the Signal Screen's logic, as PROTOCOL.md fixed it.

    SANKET_STORE=<v26 store> python3 studies/v33_reversal_screen/run.py      # -> out/results.md, out/*.csv

v26's data and per-stock bars (studies/v26_pick/run.py), the ledger's exported readings from engine.compute_frame,
membership, market and forward returns as v30.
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
os.makedirs(OUT, exist_ok=True)
HS = (10, 21)
COSTS = (0.004, 0.008)


def one(j):
    """(rows, T, the trigger, L's conditions bar the tape, shipped P, shipped L) for stock column j."""
    rows = np.where(V.traded[:, j])[0]
    if len(rows) < V.SET.min_bars + V.H + 3:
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
    b = lambda k: f[k].fillna(False).astype(bool).to_numpy()
    T, flip, mid, ladx, rmom = g("lg_trend"), g("lg_flip"), g("lg_mid"), g("lg_ladx"), g("lg_rmom")
    trig = flip == -1
    with np.errstate(invalid="ignore"):
        lbase = trig & (c < mid) & b("lg_calm") & np.isfinite(rmom) & ~b("lg_rising") & np.isfinite(ladx) & (ladx < 0)
    return j, (rows, T.astype(np.float32), trig, lbase, b("p_buy"), b("l_sell"))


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
    U5 = np.zeros((T, N), bool)
    for k, i in enumerate(ends):
        nxt = ends[k + 1] if k + 1 < len(ends) else T - 1
        U5[i + 1: nxt + 1, E.members[i]] = True

    cache = os.path.join(V.STORE, "v33_ledger.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        TR, TG, LB, PB, LS = z["TR"], z["TG"], z["LB"], z["PB"], z["LS"]
        fails = []
    else:
        ever = np.where(U5.any(0))[0]
        TR = np.full((T, N), np.nan, np.float32)
        TG, LB, PB, LS = (np.zeros((T, N), bool) for _ in range(4))
        fails = []
        with mp.Pool(os.cpu_count()) as pool:
            for k, (j, out) in enumerate(pool.imap_unordered(one, ever, chunksize=4)):
                if isinstance(out, str):
                    fails.append((R.columns[j], out))
                elif out is not None:
                    rows, TR[rows, j], TG[rows, j], LB[rows, j], PB[rows, j], LS[rows, j] = out
                if k % 250 == 0:
                    print(f"  ledger {k}/{len(ever)} [{time.time() - t0:.0f}s]", flush=True)
        np.savez(cache, TR=TR, TG=TG, LB=LB, PB=PB, LS=LS)
    print(f"ledger ready · failed {len(fails)} [{time.time() - t0:.0f}s]", flush=True)

    Tn = np.nan_to_num(TR, nan=np.nan)
    with np.errstate(invalid="ignore"):
        sets = {"P": TG & (Tn >= 1.0), "P-TR": TG & (Tn <= -1.0), "L": LB & (Tn < 0), "L-TR": LB & (Tn >= 0)}
    # the rebuilt sets are the shipped ones
    chk = {"P": int((sets["P"] != PB).sum()), "L": int((sets["L"] != LS).sum())}
    assert chk["P"] == 0 and chk["L"] == 0, chk

    # the order: each session, the U500's fifth with the highest T and the fifth with the lowest
    with np.errstate(invalid="ignore"):
        Tm = np.where(U5 & np.isfinite(Tn), Tn, np.nan)
        pr = pd.DataFrame(Tm).rank(axis=1, pct=True).to_numpy()
    sets["Order: highest T"] = pr > 0.8
    sets["Order: lowest T"] = pr <= 0.2

    def fwd(h):
        F = np.full((T, N), np.nan)
        F[: T - 1 - h] = np.exp(C[1 + h:] - C[1:T - h]) - 1
        F[~traded] = np.nan
        F[: T - 1 - h][~traded[1:T - h]] = np.nan
        return F

    lm = np.cumsum(np.log1p(np.nan_to_num(E.mkt, nan=0.0)))
    yrs = dates.year.to_numpy()
    periods = {"2007-16": (yrs >= 2007) & (yrs <= 2016), "2017-26": yrs >= 2017}
    rows, S = [], {}
    for h in HS:
        F = fwd(h)
        mk = np.full(T, np.nan)
        mk[: T - 1 - h] = np.exp(lm[1 + h:] - lm[1:T - h]) - 1
        X = F - mk[:, None]
        for nm, m0 in sets.items():
            m = m0 & U5 & np.isfinite(X)
            cnt = m.sum(1)
            s = pd.Series(np.where(cnt > 0, np.where(m, X, 0).sum(1) / np.maximum(cnt, 1), np.nan), index=dates)
            S[(nm, h)] = s
            for pn, pm in periods.items():
                x = s[pm].dropna()
                rows.append(dict(set=nm, h=h, period=pn, events=int(cnt[pm].sum()), dates=len(x), excess=x.mean(),
                                 t=V.nw(x, h), beat=float((X[m & pm[:, None]] > 0).mean())))
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(OUT, "sets.csv"), index=False)

    def get(nm, h, p, k="excess"):
        return float(G[(G.set == nm) & (G.h == h) & (G.period == p)][k].iloc[0])

    L = ["# v33 · results", "", "Data: v26's (NSE archive 2006-26, splits joined), the ledger run on every stock ever in the U500 "
         f"(failed: {len(fails)}). Rebuilt P and L match the shipped sets exactly. Excess = over the equal-weight U500, "
         "per signal date, before costs.", "",
         "| Set | Sessions | Period | Events | Excess | t | Beat the market | After 0.40% | After 0.80% |",
         "|---|---|---|---|---|---|---|---|---|"]
    for _, x in G.iterrows():
        L.append(f"| {x.set} | {x.h} | {x.period} | {x.events:,} | {x.excess:+.2%} | {x.t:.2f} | {x.beat:.0%} | "
                 f"{x.excess - COSTS[0]:+.2%} | {x.excess - COSTS[1]:+.2%} |")
    ps = list(periods)
    p_ok = all(get("P-TR", 21, p) > 0 and get("P-TR", 21, p, "t") >= 2 for p in ps) and \
        all(get("P-TR", h, p) > get("P", h, p) for h in HS for p in ps)
    l_ok = all(get("L-TR", 21, p) < 0 and get("L-TR", 21, p, "t") <= -2 for p in ps) and \
        all(get("L-TR", h, p) < get("L", h, p) for h in HS for p in ps)
    od = []
    for p, pm in periods.items():
        d = (S[("Order: lowest T", 21)] - S[("Order: highest T", 21)])[pm].dropna()
        od.append((p, d.mean(), V.nw(d, 21)))
    o_ok = all(m > 0 and t >= 2 for _, m, t in od)
    L += ["", "## The bar", "",
          f"- **P-TR** (dip with T ≤ −1) in place of P: **{'pass' if p_ok else 'fail'}**",
          f"- **L-TR** (L with T ≥ 0) in place of L: **{'pass' if l_ok else 'fail'}**",
          "- **Order**, lowest T first minus highest T first, 21 sessions: "
          + " · ".join(f"{p} {m:+.2%} (t {t:.2f})" for p, m, t in od) + f" → **{'pass' if o_ok else 'fail'}**", ""]
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "results.md"), "w").write(txt)
    print(txt)
    print(f"done [{time.time() - t0:.0f}s]")
