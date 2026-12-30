"""v38, step 1: every P signal with its six parameters and what followed.

    SANKET_STORE=<v35 store>/splits V26_NOJOIN=1 python3 studies/v38_p_winners/events.py <events.parquet>
"""
import importlib.util, os, sys
import multiprocessing as mp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("v36e", os.path.join(HERE, "..", "v36_early_turn", "entry.py"))
Q = importlib.util.module_from_spec(spec)
sys.modules["v36e"] = Q
spec.loader.exec_module(Q)
V = Q.V


def one(j):
    rows = np.where(V.traded[:, j])[0]
    if len(rows) < V.SET.min_bars + 25:
        return None
    c = np.exp(V.C[rows, j])
    d = pd.DataFrame({"Open": c * V.OP[rows, j], "High": c * V.HI[rows, j], "Low": c * V.LO[rows, j], "Close": c, "Volume": 1.0},
                     index=V.dates[rows])
    d["High"], d["Low"] = d[["High", "Open", "Close"]].max(axis=1), d[["Low", "Open", "Close"]].min(axis=1)
    f = V.eng.compute_frame(d, V.SET).reindex(d.index)
    p = f["p_buy"].fillna(False).astype(bool).to_numpy()
    g = lambda k: pd.to_numeric(f[k], errors="coerce").to_numpy(np.float64)[p]
    ma = pd.Series(c).rolling(50).mean().to_numpy()
    return pd.DataFrame(dict(t=rows[p], j=j, ladder=g("lg_ladx"), trend=g("lg_trend"), ma50=(c / ma - 1)[p], hist=g("lg_u"),
                             riskmom=g("lg_rmom"), riskrank=g("lg_prk"), sigma=g("lg_sigma")))


if __name__ == "__main__":
    dates, C, traded = V.dates, V.C, V.traded
    names = V.load("names")["symbol"].reindex(V.R.columns).fillna("")
    P = V.RK.Panel(dates, V.R.columns, V.r, *(V.load(k).reindex(index=dates, columns=V.R.columns).to_numpy(np.float64) for k in ("value", "close")),
                   np.zeros(len(V.R.columns)), names)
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
    with mp.Pool(os.cpu_count()) as pool:
        D = pd.concat([x for x in pool.imap_unordered(one, np.where((U5 | FO).any(0))[0], chunksize=4) if x is not None], ignore_index=True)
    lm = np.cumsum(np.log1p(np.nan_to_num(E.mkt, nan=0.0)))
    m = U5 & traded
    lo = (lm - np.log1p(np.where(m, np.expm1(C - O), 0).sum(1) / np.maximum(m.sum(1), 1)))[:, None]
    t, j = D["t"].to_numpy(), D["j"].to_numpy()
    F = np.expm1(Q.forward("next open", 21, C, O, traded))
    D["x"] = (F - np.expm1(Q.forward("next open", 21, lm[:, None], lo, np.ones((T, 1), bool))))[t, j]
    D["raw"], D["u500"], D["fno"] = F[t, j], U5[t, j], FO[t, j]
    D["date"], D["symbol"] = dates[t], names.to_numpy()[j]
    D = D[D["x"].notna() & (D["u500"] | D["fno"]) & (D["date"].dt.year >= 2007)].sort_values(["t", "j"]).reset_index(drop=True)
    D.to_parquet(sys.argv[1])
    print(len(D), "signals;", D["u500"].sum(), "in the 500; all six known", D[["ladder", "trend", "ma50", "hist", "riskmom", "riskrank"]].notna().all(axis=1).sum())
