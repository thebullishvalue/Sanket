"""v29 - the check PROTOCOL.md requires before R3 is recorded nightly: does the trend tape computed on the bundle's
window (the last 760 sessions, ranks.KEEP_SESSIONS) agree with the full-history tape the study used, closely enough to
choose the same top fifth?

    SANKET_STORE=<v26 store> python3 studies/v29_rank_trend/window.py      # -> out/window.md

For each of the last 36 month-ends, and every June and December month-end back to 2012: the tape of every U500 member
computed on only the 760 sessions ending at that month-end, against v28's full-history tape; then R3's top fifth
with each.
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
KEEP = RK.KEEP_SESSIONS
TAPE_MIN = 253


def r3(df):
    """R3's score and top fifth, as run.py's score(df, "R3")."""
    s = df[["mom61", "resmom", "tape"]].rank(pct=True).mean(axis=1)
    out = pd.DataFrame({"id": df["id"], "score": s})
    out["book"] = s.notna() & (s.rank(pct=True) > 1 - RK.TOP)
    out["rank"] = s.rank(ascending=False, method="first")
    return out


def tape_window(args):
    """The tape at session i for stock j, from the KEEP sessions ending at i only."""
    j, i = args
    lo = max(0, i - KEEP + 1)
    rows = lo + np.where(V.traded[lo:i + 1, j])[0]
    if len(rows) < TAPE_MIN or rows[-1] != i:            # the tape exists from bar 253 (causal: as on the full history)
        return j, i, np.nan
    c = np.exp(V.C[rows, j] - V.C[rows[0], j])
    d = pd.DataFrame({"Open": c * V.OP[rows, j], "High": c * V.HI[rows, j], "Low": c * V.LO[rows, j], "Close": c, "Volume": 1.0},
                     index=V.dates[rows])
    d["High"] = d[["High", "Open", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    g = eng.add_features(d, V.SET)
    return j, i, float(pd.to_numeric(g["LG_Trend"], errors="coerce").iloc[-1])


if __name__ == "__main__":
    t0 = time.time()
    R, dates, r = V.R, V.dates, V.r
    names = V.load("names")["symbol"]
    P = RK.Panel(dates, R.columns, r, V.join(V.load("value"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 V.join(V.load("close"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 np.zeros(len(R.columns)), names.reindex(R.columns).fillna(pd.Series(R.columns, index=R.columns)))
    E = RK.Engine(P, from_listing=True)
    TR = np.load(os.path.join(V.STORE, "v28_trend.npy"))
    col = {c: j for j, c in enumerate(E.P.ids)}
    books = [b for b in E.books()]
    pick = books[-36:] + [b for b in books[:-36] if b["sig"].year >= 2012 and b["sig"].month in (6, 12)]
    jobs = [(col[x], b["i"]) for b in pick for x in b["rank"]["id"]]
    print(f"{len(pick)} month-ends, {len(jobs)} tapes", flush=True)
    win = {}
    with mp.Pool(os.cpu_count()) as pool:
        for j, i, v in pool.imap_unordered(tape_window, jobs, chunksize=16):
            win[(j, i)] = v
    print(f"tapes done [{time.time() - t0:.0f}s]", flush=True)
    rows, diffs = [], []
    for b in pick:
        df = b["rank"].copy()
        js = [col[x] for x in df["id"]]
        full = TR[b["i"], js].astype(float)
        w = np.array([win[(j, b["i"])] for j in js])
        ok = np.isfinite(full) & np.isfinite(w)
        diffs.append(np.abs(full - w)[ok])
        a = r3(df.assign(tape=full))
        c = r3(df.assign(tape=w))
        ta, tc = set(a.loc[a["book"], "id"]), set(c.loc[c["book"], "id"])
        a20 = set(a.nsmallest(20, "rank")["id"]); c20 = set(c.nsmallest(20, "rank")["id"])
        rows.append(dict(sig=b["sig"], members=len(df), tape_full=int(np.isfinite(full).sum()), tape_window=int(np.isfinite(w).sum()),
                         med_absdiff=float(np.median(np.abs(full - w)[ok])), p95_absdiff=float(np.percentile(np.abs(full - w)[ok], 95)),
                         corr=float(np.corrcoef(full[ok], w[ok])[0, 1]), top_fifth=len(ta), top_fifth_differ=len(ta ^ tc) // 2,
                         top20_differ=len(a20 ^ c20) // 2))
    df = pd.DataFrame(rows).sort_values("sig")
    df.to_csv(os.path.join(HERE, "out", "window.csv"), index=False)
    alld = np.concatenate(diffs)
    L = ["# v29 · the tape on the bundle's window against the full history", "",
         f"{len(df)} month-ends; the tape of every U500 member from only the {KEEP} sessions ending at the month-end.", "",
         f"Tape difference over all stock-months: median {np.median(alld):.3f}, 95th percentile {np.percentile(alld, 95):.3f}, "
         f"max {alld.max():.3f}.",
         f"Months whose R3 top fifth differs at all: {(df['top_fifth_differ'] > 0).sum()} of {len(df)}; names swapped per month: "
         f"mean {df['top_fifth_differ'].mean():.2f}, max {df['top_fifth_differ'].max()}.",
         f"Months whose R3 top 20 differs: {(df['top20_differ'] > 0).sum()} of {len(df)}.", "",
         "| Month-end | Tapes (full / window) | Median diff | 95th pct | Corr | Top fifth swaps | Top 20 swaps |", "|---|---|---|---|---|---|---|"]
    L += [f"| {x.sig:%b %Y} | {x.tape_full} / {x.tape_window} | {x.med_absdiff:.3f} | {x.p95_absdiff:.3f} | {x.corr:.4f} | "
          f"{x.top_fifth_differ} | {x.top20_differ} |" for x in df.itertuples()]
    txt = "\n".join(L) + "\n"
    open(os.path.join(HERE, "out", "window.md"), "w").write(txt)
    print(txt)
