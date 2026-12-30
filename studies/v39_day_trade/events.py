"""v39, step 1: every stock-day of the 500 and of F&O with its six states and the three trades that follow.

    SANKET_STORE=<v35 store>/splits V26_NOJOIN=1 python3 studies/v39_day_trade/events.py <days.parquet>
"""
import importlib.util, os, sys
import multiprocessing as mp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("v26", os.path.join(HERE, "..", "v26_pick", "run.py"))
V = importlib.util.module_from_spec(spec)
sys.modules["v26"] = V
spec.loader.exec_module(V)


def one(j):
    rows = np.where(V.traded[:, j])[0]
    if len(rows) < V.SET.min_bars + 5:
        return None
    c = np.exp(V.C[rows, j])
    d = pd.DataFrame({"Open": c * V.OP[rows, j], "High": c * V.HI[rows, j], "Low": c * V.LO[rows, j], "Close": c, "Volume": 1.0},
                     index=V.dates[rows])
    d["High"], d["Low"] = d[["High", "Open", "Close"]].max(axis=1), d[["Low", "Open", "Close"]].min(axis=1)
    f = V.eng.compute_frame(d, V.SET).reindex(d.index)
    g = lambda k: pd.to_numeric(f[k], errors="coerce").to_numpy(np.float64)
    up, dn, T, u, rm, prk = (g(k) for k in ("lg_lad_up", "lg_lad_dn", "lg_trend", "lg_u", "lg_rmom", "lg_prk"))
    ma = pd.Series(c).rolling(50).mean().to_numpy()
    ok = np.isfinite(np.c_[up, dn, T, u, rm, prk, ma]).all(1)
    with np.errstate(invalid="ignore"):
        lad = np.where((up == 0) & (dn == 0), 0, np.where(dn == 0, 1, np.where(up == 0, 2, 3)))       # 3: rungs on both sides
        x = pd.DataFrame(dict(t=rows, j=j, lad=lad, tr=np.where(np.abs(T) <= .5, 0, np.where(T > .5, 1, 2)), ma=np.where(c > ma, 0, 1),
                              hi=np.where(u > 0, 0, 1), rm=np.where(rm > .1, 0, np.where(rm < -.1, 2, 1)),
                              rk=np.where(prk < 100 / 3, 0, np.where(prk < 200 / 3, 1, 2)),
                              P=f["p_buy"].fillna(False).astype(bool).to_numpy(), L=f["l_sell"].fillna(False).astype(bool).to_numpy()))
    return x[ok].astype({k: np.int8 for k in ("lad", "tr", "ma", "hi", "rm", "rk")})


if __name__ == "__main__":
    dates, C, traded = V.dates, V.C, V.traded
    names = V.load("names")["symbol"].reindex(V.R.columns).fillna("")
    P = V.RK.Panel(dates, V.R.columns, V.r, *(V.load(k).reindex(index=dates, columns=V.R.columns).to_numpy(np.float64) for k in ("value", "close")),
                   np.zeros(len(V.R.columns)), names)
    E = V.RK.Engine(P, from_listing=True)
    T, N = C.shape
    O = C + np.log(V.RT["open"].reindex(columns=V.R.columns).to_numpy(np.float64))                  # NaN where no open was recorded
    O[~traded] = np.nan
    locked = np.abs(V.HI / V.LO - 1) < 1e-6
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
    t, j = D["t"].to_numpy(), D["j"].to_numpy()
    D["u500"], D["fno"] = U5[t, j], FO[t, j]
    k = (D["u500"] | D["fno"]).to_numpy() & (t < T - 2)
    D, t, j = D[k], t[k], j[k]
    ent, c1 = O[t + 1, j], np.where(traded[t + 1, j], C[t + 1, j], np.nan)
    ent = np.where(locked[t + 1, j], np.nan, ent)
    D["A"], D["B"] = np.expm1(c1 - ent).astype("float32"), np.expm1(O[t + 2, j] - ent).astype("float32")
    D["C"] = np.expm1(np.where(traded[t + 2, j], C[t + 2, j], np.nan) - ent).astype("float32")
    D["date"], D["symbol"] = dates[t], names.to_numpy()[j]
    D = D.sort_values(["t", "j"]).reset_index(drop=True)
    D.to_parquet(sys.argv[1])
    F = D[D["fno"]]
    print(len(D), "stock-days;", len(F), "F&O from", F["date"].min().date(), "; without a trade", F[["A", "B", "C"]].isna().mean().round(4).to_dict())
    print(F[["A", "B", "C"]].describe(percentiles=[.001, .5, .999]).round(4))
