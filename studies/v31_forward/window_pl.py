"""v31 - do P and L computed on the last WIN sessions match full history? (v26 data, splits joined)

    SANKET_STORE=<v26 store> python3 studies/v31_forward/window_pl.py 760      # also run with 1000 and 1260

Every 3rd session of the last year, every U500 member that day: the flag on the stock's full history against the flag
on its last WIN sessions only. Prints the counts; out/window_pl.md has them for 760, 1000 and 1260.
"""
import importlib.util, os, sys, time
import multiprocessing as mp
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("v26", os.path.join(ROOT, "studies", "v26_pick", "run.py"))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
import engine as eng
RK = V.RK
WIN = int(sys.argv[1]) if len(sys.argv) > 1 else 760
SET = eng.EngineSettings()
dates, r, C, traded = V.dates, V.r, V.C, V.traded
T = len(dates)
TEST = [i for i in range(T - 260, T) if (T - 1 - i) % 3 == 0]       # every 3rd session of the last year


def frame(j, rows):
    c = np.exp(C[rows, j] - C[rows[0], j])
    d = pd.DataFrame({"Open": c * V.OP[rows, j], "High": c * V.HI[rows, j], "Low": c * V.LO[rows, j], "Close": c, "Volume": 1.0},
                     index=dates[rows])
    d["High"] = d[["High", "Open", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    return d


def flags(d):
    g = eng.add_features(d, SET)
    return g["P_Buy"].to_numpy(bool), g["L_Sell"].to_numpy(bool)


def one(job):
    j, tests = job
    rows_all = np.where(traded[:, j])[0]
    if len(rows_all) < SET.min_bars:
        return j, []
    try:
        pf, lf = flags(frame(j, rows_all))
    except Exception:
        return j, []
    pos = {t: k for k, t in enumerate(rows_all)}
    out = []
    for t in tests:
        if t not in pos:
            continue
        w = rows_all[(rows_all > t - WIN) & (rows_all <= t)]        # the store's window: the last WIN sessions, traded days
        if len(w) < SET.min_bars:
            continue
        try:
            pw, lw = flags(frame(j, w))
        except Exception:
            continue
        out.append((t, j, pf[pos[t]], pw[-1], lf[pos[t]], lw[-1], len(w)))
    return j, out


if __name__ == "__main__":
    t0 = time.time()
    names = V.load("names")["symbol"]
    P = RK.Panel(dates, V.R.columns, r, V.join(V.load("value"), V.LINK).reindex(index=dates, columns=V.R.columns).to_numpy(np.float64),
                 V.join(V.load("close"), V.LINK).reindex(index=dates, columns=V.R.columns).to_numpy(np.float64),
                 np.zeros(len(V.R.columns)), names.reindex(V.R.columns).fillna(""))
    E = RK.Engine(P, from_listing=True)
    ends = np.array(E.month_ends)
    jobs = {}
    for t in TEST:
        me = ends[ends < t][-1]
        for j in E.members[me]:
            jobs.setdefault(int(j), []).append(t)
    with mp.Pool(os.cpu_count()) as pool:
        rows = [x for _, o in pool.imap_unordered(one, list(jobs.items()), chunksize=2) for x in o]
    df = pd.DataFrame(rows, columns=["t", "j", "p_full", "p_win", "l_full", "l_win", "bars"])
    for s in ("p", "l"):
        f, w = df[f"{s}_full"], df[f"{s}_win"]
        print(f"{s.upper()}: stock-days {len(df):,} · full {int(f.sum())} · window {int(w.sum())} · both {int((f & w).sum())} · "
              f"only full {int((f & ~w).sum())} · only window {int((~f & w).sum())}")
    print(f"window bars: min {df['bars'].min()} median {int(df['bars'].median())} [{time.time() - t0:.0f}s]")
