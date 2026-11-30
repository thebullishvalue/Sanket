"""v22 - Anumaan's readings (v21's features.py, v20's engine runs) for every stock ever in the U500 or the next 500.

    SANKET_STORE=<dir> python3 studies/v22_tapes/features.py <Indicator checkout>

Writes $SANKET_STORE/v22_feat.npz (date x stock): D_T, W_T, D_E, D_ladX, D_risk.
"""
import importlib.util, os, sys, time
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("v20r", os.path.join(ROOT, "studies", "v20_bottoms", "readings.py"))
RD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RD)
from universe import Next500        # noqa: E402
KEYS = ["D_T", "W_T", "D_E", "D_ladX", "D_risk"]


def one(j):
    j, res = RD.one(j)
    if res is None:
        return j, None
    rows, f = res
    return j, (rows, np.stack([f[k] if k in f else np.full(len(rows), np.nan, np.float32) for k in KEYS]))


if __name__ == "__main__":
    t0 = time.time()
    P = RD.RK.Panel(RD.R.index, RD.R.columns, RD.r, np.nan_to_num(RD.load("value").reindex(columns=RD.R.columns).to_numpy(np.float64)),
                    RD.load("close").reindex(columns=RD.R.columns).to_numpy(np.float64), np.zeros(RD.R.shape[1]),
                    pd.Series(RD.R.columns, index=RD.R.columns))
    ever = set()
    for E in (RD.RK.Engine(P, from_listing=True), Next500(P, from_listing=True)):
        ever |= set(np.concatenate([E.members[i] for i in E.month_ends]).tolist())
    ever = sorted(ever)
    print(f"stocks: {len(ever)}", flush=True)
    T, M = RD.r.shape
    out = np.full((len(KEYS), T, M), np.nan, np.float32)
    with mp.get_context("fork").Pool(4) as pool:
        for n, (j, res) in enumerate(pool.imap_unordered(one, ever, chunksize=4)):
            if res is not None:
                rows, a = res
                out[:, rows, j] = a
            if n % 1000 == 0:
                print(f"{n}/{len(ever)} [{time.time() - t0:.0f}s]", flush=True)
    np.savez(os.path.join(RD.STORE, "v22_feat.npz"), **{k: out[i] for i, k in enumerate(KEYS)}, cols=np.array(RD.R.columns))
    print(f"written [{time.time() - t0:.0f}s]")
