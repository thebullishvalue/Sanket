"""v21 - Anumaan's readings on every traded day of every stock ever in the U500 (dense date x stock arrays).

    SANKET_STORE=<dir> python3 studies/v21_system/features.py <Indicator checkout>

Reuses v20's readings.py (the same engine runs, daily and weekly, and the market's). Writes $SANKET_STORE/v21_feat.npz:
D_T, D_u, D_E, D_ladX, D_mid, D_risk, W_T, W_u, X_dd52 (NaN where the stock did not trade or a reading is undefined)
and the market's M_E, M_T.
"""
import importlib.util, os, sys, time
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("v20r", os.path.join(ROOT, "studies", "v20_bottoms", "readings.py"))
RD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RD)
KEYS = ["D_T", "D_u", "D_E", "D_ladX", "D_mid", "D_risk", "W_T", "W_u", "X_dd52"]


def one(j):
    j, res = RD.one(j)
    if res is None:
        return j, None
    rows, f = res
    return j, (rows, np.stack([f[k] if k in f else np.full(len(rows), np.nan, np.float32) for k in KEYS]))


if __name__ == "__main__":
    t0 = time.time()
    E = RD.RK.Engine(RD.RK.Panel(RD.R.index, RD.R.columns, RD.r, np.nan_to_num(RD.load("value").reindex(columns=RD.R.columns).to_numpy(np.float64)),
                                 RD.load("close").reindex(columns=RD.R.columns).to_numpy(np.float64), np.zeros(RD.R.shape[1]),
                                 pd.Series(RD.R.columns, index=RD.R.columns)), from_listing=True)
    ever = sorted(set(np.concatenate([E.members[i] for i in E.month_ends])))
    T, M = RD.r.shape
    out = np.full((len(KEYS), T, M), np.nan, np.float32)
    with mp.get_context("fork").Pool(4) as pool:
        for n, (j, res) in enumerate(pool.imap_unordered(one, ever, chunksize=4)):
            if res is not None:
                rows, a = res
                out[:, rows, j] = a
            if n % 500 == 0:
                print(f"{n}/{len(ever)} [{time.time() - t0:.0f}s]", flush=True)
    MK = np.concatenate([[0.0], np.cumsum(np.log1p(np.nan_to_num(E.mkt[1:], nan=0.0)))])
    mc = np.exp(MK)
    fm = RD.features(pd.DataFrame(dict(open=mc, high=mc, low=mc, close=mc, volume=1.0), index=RD.dates))
    np.savez(os.path.join(RD.STORE, "v21_feat.npz"), **{k: out[i] for i, k in enumerate(KEYS)}, M_E=fm["E"], M_T=fm["T"],
             cols=np.array(RD.R.columns))
    print(f"written [{time.time() - t0:.0f}s]")
