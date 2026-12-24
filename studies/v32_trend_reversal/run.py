"""v32 - Pragyam's Trend Reversal on Sanket's universe, as PROTOCOL.md fixed it.

    SANKET_STORE=<v26 store> python3 studies/v32_trend_reversal/run.py      # -> out/results.md, out/*.csv

v26's data, v28's tape (cached in the store), ranks.Engine's U500 and R0. Trend Reversal's weights are Pragyam's
nco.trend_reversal_weights, copied here.
"""
import importlib.util, os, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("v26", os.path.join(ROOT, "studies", "v26_pick", "run.py"))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
RK = V.RK
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
CUT = pd.Timestamp("2016-12-31")
COST, CLIP, HS = 0.004, 2.0, (12, 24, 36)
NAMES = ("TR", "TRq", "R0", "U500")


def nw_t(x, lags=3):
    x = np.asarray(x, float); n, mu = len(x), x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(s / n)


def tr_weights(t: pd.Series) -> pd.Series:
    """Pragyam nco.trend_reversal_weights: w ∝ max(z, 0), z the z-score of -T clipped at ±2."""
    t = t.dropna()
    if len(t) < 2 or not (t.std() > 0):
        return pd.Series(0.0, index=t.index)
    z = ((-t - (-t).mean()) / (-t).std()).clip(-CLIP, CLIP).clip(lower=0.0)
    return z / z.sum()


def weights(df: pd.DataFrame) -> dict:
    t = df.set_index("id")["tape"]
    lo = t.dropna()
    q = lo[lo.rank(pct=True) <= RK.TOP]
    top = df.loc[df["book"], "id"]
    eq = lambda ids: pd.Series(1.0 / len(ids), index=list(ids)) if len(ids) else pd.Series(dtype=float)
    return {"TR": tr_weights(t), "TRq": eq(q.index), "R0": eq(top), "U500": eq(df["id"])}


if __name__ == "__main__":
    t0 = time.time()
    R, dates, r = V.R, V.dates, V.r
    names = V.load("names")["symbol"]
    P = RK.Panel(dates, R.columns, r, V.join(V.load("value"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 V.join(V.load("close"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 np.zeros(len(R.columns)), names.reindex(R.columns).fillna(pd.Series(R.columns, index=R.columns)))
    E = RK.Engine(P, from_listing=True)
    T = len(dates)
    TP = np.load(os.path.join(V.STORE, "v28_trend.npy"))
    assert TP.shape == (T, len(R.columns))
    col = {c: j for j, c in enumerate(E.P.ids)}
    fin = np.isfinite(r)
    last = np.where(fin.any(axis=0), T - 1 - np.argmax(fin[::-1], axis=0), -1)    # each stock's last traded session
    books = E.books()
    W = []
    for b in books:
        df = b["rank"].copy()
        df["tape"] = TP[b["i"], [col[x] for x in df["id"]]].astype(float)
        W.append(weights(df))
    print(f"{len(books)} month-ends weighted [{time.time() - t0:.0f}s]", flush=True)

    def growth(ids, e1, e2, stress=False):
        j = np.array([col[i] for i in ids], dtype=int)
        g = np.exp(E.C[e2, j] - E.C[e1, j])
        if stress:
            g = np.where(last[j] < e2, 0.0, g)            # stopped trading in the hold and never again: −100%
        return pd.Series(g, index=list(ids))

    # ── Q1: re-formed monthly ──────────────────────────────────────────────────────────────────────────────────
    rows = []
    prev = {k: pd.Series(dtype=float) for k in NAMES}
    for k in range(len(books) - 1):
        e1, e2 = books[k]["i"] + 1, books[k + 1]["i"] + 1
        if e2 >= T:
            continue
        row = dict(sig=books[k]["sig"], entry=dates[e1])
        for nm in NAMES:
            w = W[k][nm]
            turn = float(w.sub(prev[nm], fill_value=0).abs().sum()) if len(prev[nm]) else 1.0
            prev[nm] = w
            gross = float((w * (growth(w.index, e1, e2) - 1)).sum())
            row[nm] = gross - (COST * turn if nm != "U500" else 0.0)
            row[nm + "_turn"] = turn
            row[nm + "_n"] = int((w > 0).sum())
        rows.append(row)
    M = pd.DataFrame(rows)
    for nm in ("TR", "TRq", "R0"):
        M[nm + "_ex"] = M[nm] - M["U500"]
    M.to_csv(os.path.join(OUT, "q1_months.csv"), index=False)

    # ── Q2: cohorts bought and held H months ─────────────────────────────────────────────────────────────────────
    C = []
    for H in HS:
        for k in range(len(books) - H):
            e1, e2 = books[k]["i"] + 1, books[k + H]["i"] + 1
            if e2 >= T:
                continue
            row = dict(H=H, sig=books[k]["sig"], entry=dates[e1], exit=dates[e2])
            for stress in (False, True):
                for nm in NAMES:
                    w = W[k][nm]
                    v = float((w * growth(w.index, e1, e2, stress)).sum()) * (1 - COST) ** 2
                    row[nm + ("_s" if stress else "")] = max(v, 0.0) ** (12 / H) - 1
            C.append(row)
    C = pd.DataFrame(C)
    C.to_csv(os.path.join(OUT, "q2_cohorts.csv"), index=False)
    print(f"simulated [{time.time() - t0:.0f}s]", flush=True)

    # ── report ───────────────────────────────────────────────────────────────────────────────────────────────────
    parts = {"2007-16": lambda d: d[(d["entry"] > pd.Timestamp("2006-12-31")) & (d["entry"] <= CUT)],
             "2017-26": lambda d: d[d["entry"] > CUT]}
    L = ["# v32 · results", "", "Data: v26's (NSE archive 2006-26, splits joined); the tape from v28's run. Net of 0.40% "
         "on every rupee bought or sold. Excess = over the equal-weight U500.", "",
         f"Names held, median: TR {M['TR_n'].median():.0f} · TRq {M['TRq_n'].median():.0f} · R0 {M['R0_n'].median():.0f} "
         f"· U500 {M['U500_n'].median():.0f}", "", "## Q1: re-formed monthly", "",
         "| Books entered | Portfolio | Excess / yr | t | Turnover / month | Years up (excess) |", "|---|---|---|---|---|---|"]
    q1 = {}
    for p, f in parts.items():
        d = f(M)
        for nm in ("TR", "TRq", "R0"):
            x = d[nm + "_ex"]
            yrs = d.groupby(d["sig"].dt.year)[nm + "_ex"].apply(lambda s: np.prod(1 + s) - 1)
            L.append(f"| {p} | {nm} | {x.mean() * 12:+.1%} | {nw_t(x):.2f} | {d[nm + '_turn'].iloc[1:].mean():.0%} | "
                     f"{int((yrs > 0).sum())}/{len(yrs)} |")
        for nm in ("TR", "TRq"):
            dd_ = d[nm] - d["R0"]
            q1[(p, nm)] = (dd_.mean() * 12, nw_t(dd_))
    L += ["", "| Difference | 2007-16 / yr | t | 2017-26 / yr | t | Bar |", "|---|---|---|---|---|---|"]
    q1pass = {}
    for nm in ("TR", "TRq"):
        a, b = q1[("2007-16", nm)], q1[("2017-26", nm)]
        q1pass[nm] = all(m > 0 and t >= 2.0 for m, t in (a, b))
        L.append(f"| {nm} − R0 | {a[0]:+.1%} | {a[1]:.2f} | {b[0]:+.1%} | {b[1]:.2f} | {'pass' if q1pass[nm] else 'fail'} |")

    L += ["", "## Q2: bought and held (annualised, per cohort; mean over cohorts)", ""]
    q2pass = {}
    for H in HS:
        L += [f"### H = {H} months" + (" (primary)" if H == 24 else ""), "",
              "| Cohorts entered | n | TR | TRq | R0 | U500 | TR − R0 (t) | TRq − R0 (t) | TR − R0, stress (t) | TRq − R0, stress (t) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for p, f in parts.items():
            d = f(C[C["H"] == H])
            if not len(d):
                continue
            cell = lambda a, b: f"{(d[a] - d[b]).mean():+.1%} ({nw_t(d[a] - d[b], H):.2f})"
            L.append(f"| {p} | {len(d)} | {d['TR'].mean():+.1%} | {d['TRq'].mean():+.1%} | {d['R0'].mean():+.1%} | "
                     f"{d['U500'].mean():+.1%} | {cell('TR', 'R0')} | {cell('TRq', 'R0')} | {cell('TR_s', 'R0_s')} | "
                     f"{cell('TRq_s', 'R0_s')} |")
            if H == 24:
                for nm in ("TR", "TRq"):
                    for s in ("", "_s"):
                        x = d[nm + s] - d["R0" + s]
                        q2pass.setdefault((nm, s), []).append(x.mean() > 0 and nw_t(x, H) >= 2.0)
        L.append("")
    L += ["| Bar at H = 24 | Base | Stress |", "|---|---|---|"]
    for nm in ("TR", "TRq"):
        b, s = all(q2pass[(nm, "")]), all(q2pass[(nm, "_s")])
        L.append(f"| {nm} − R0, both cohort groups t ≥ 2 | {'pass' if b else 'fail'} | {'pass' if s else 'fail'} |")
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "results.md"), "w").write(txt)
    print(txt)
    print(f"done [{time.time() - t0:.0f}s]")
