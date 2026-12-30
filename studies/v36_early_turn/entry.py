"""v36, added after the results at the owner's request: the same signals entered at the signal day's close or the next
session's open, beside the protocol's next close. The first two sell at the close of the h-th session after the signal.

    SANKET_STORE=<v35 store>/splits V26_NOJOIN=1 python3 studies/v36_early_turn/entry.py      # -> out/entry.csv
"""
import importlib.util, os, sys
import multiprocessing as mp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("v36", os.path.join(HERE, "run.py"))
M = importlib.util.module_from_spec(spec)
sys.modules["v36"] = M
spec.loader.exec_module(M)
V = M.V
ENTRIES = ("same close", "next open", "next close")


def forward(entry, h, C, O, traded):
    """Log move from the entry to the exit, by signal session; NaN where the stock did not trade on the signal or entry day."""
    T = len(C)
    F = np.full(C.shape, np.nan)
    if entry == "same close":
        F[:T - h] = C[h:] - C[:T - h]
    elif entry == "next open":
        F[:T - h] = C[h:] - C[:T - h]
        F[:T - h] -= (O[1:] - C[:-1])[:T - h]                    # less the overnight move the buyer misses
    else:
        F[:T - 1 - h] = C[1 + h:] - C[1:T - h]
    F[~traded] = np.nan
    if entry != "same close":
        F[:-1][~traded[1:]] = np.nan
    return F


if __name__ == "__main__":
    dates, C, traded = V.dates, V.C, V.traded
    names = V.load("names")["symbol"]
    P = V.RK.Panel(dates, V.R.columns, V.r, *(V.load(k).reindex(index=dates, columns=V.R.columns).to_numpy(np.float64) for k in ("value", "close")),
                   np.zeros(len(V.R.columns)), names.reindex(V.R.columns).fillna(""))
    E = V.RK.Engine(P, from_listing=True)
    T, N = C.shape
    O = C + np.log(V.OP)
    U5 = np.zeros((T, N), bool)
    ends = list(E.month_ends)
    for k, i in enumerate(ends):
        U5[i + 1: (ends[k + 1] if k + 1 < len(ends) else T - 1) + 1, E.members[i]] = True
    sets = {k: np.zeros((T, N), bool) for k in ("P", "E-new", "E-on")}
    with mp.Pool(os.cpu_count()) as pool:
        for j, out in pool.imap_unordered(M.one, np.where(U5.any(0))[0], chunksize=4):
            assert not isinstance(out, str), out
            if out is not None:
                rows, K, _, p = out
                sets["P"][rows, j], sets["E-on"][rows, j], sets["E-new"][rows, j] = p, K.all(1), M.first(K.all(1))
    if len(sys.argv) > 1:
        np.savez(sys.argv[1], **sets)
    lm = np.cumsum(np.log1p(np.nan_to_num(E.mkt, nan=0.0)))
    m = U5 & traded                                              # the market's own first day, open to close
    day = np.log1p(np.where(m, np.expm1(C - O), 0).sum(1) / np.maximum(m.sum(1), 1))
    lo = (lm - day)[:, None]
    yrs, res = dates.year.to_numpy(), []
    print("open missing on a signal day's next session:", {k: int((s[:-1] & U5[:-1] & traded[1:] & (V.OP[1:] == 1.0)).sum()) for k, s in sets.items()})
    for h in (5, 10, 21):
        for en in ENTRIES:
            F = np.expm1(forward(en, h, C, O, traded))
            X = F - np.expm1(forward(en, h, lm[:, None], lo, np.ones((T, 1), bool)))
            for nm, s in sets.items():
                for pn, pm in {"2007-16": (yrs >= 2007) & (yrs <= 2016), "2017-26": yrs >= 2017}.items():
                    q = s & U5 & np.isfinite(X) & pm[:, None]
                    c = q.sum(1)
                    a, b = (np.where(q, Z, 0).sum(1)[c > 0] / c[c > 0] for Z in (X, F))
                    res.append(dict(set=nm, entry=en, h=h, period=pn, events=int(c.sum()), excess=a.mean(), t=V.nw(a, h), raw=b.mean(),
                                    beat=(X[q] > 0).mean()))
    G = pd.DataFrame(res)
    G.to_csv(os.path.join(HERE, "out", "entry.csv"), index=False)
    print(G.assign(excess=(100 * G.excess).round(2), raw=(100 * G.raw).round(2)).round(2).to_string(index=False))
