"""v25 - PROTOCOL.md: trend and ladder green + volume >= 3x its 20-bar average + green candle.

    SANKET_STORE=<dir> python3 studies/v25_volume/run.py

Reads v20's rows and the panels (returns, open/close ratio, traded value). Writes out/results.md.
"""
import os, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
STORE = os.environ["SANKET_STORE"]
CUT = pd.Timestamp("2016-12-31")
load = lambda n: pd.read_parquet(os.path.join(STORE, f"panel_{n}.parquet"))


def nw(x, lags):
    n = len(x)
    if n < 30:
        return np.nan, np.nan
    mu = x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu, mu / np.sqrt(s / n) if s > 0 else np.nan


if __name__ == "__main__":
    t0 = time.time()
    R = load("ret")
    r = R.to_numpy(np.float64)
    traded = np.isfinite(r)
    C = np.cumsum(np.log1p(np.nan_to_num(r, nan=0.0)), axis=0)
    OP = load("openr").reindex(index=R.index, columns=R.columns).to_numpy(np.float64)
    V = load("value").reindex(index=R.index, columns=R.columns).to_numpy(np.float64)
    TT, M = r.shape
    # split-adjusted volume = traded value / split-adjusted close; its 20-bar average over the stock's own traded bars
    vr = np.full(r.shape, np.nan)
    for j in range(M):
        rows = np.where(traded[:, j])[0]
        if len(rows) < 21:
            continue
        v = V[rows, j] / np.exp(C[rows, j])
        sma = pd.Series(v).rolling(20, min_periods=20).mean().to_numpy()
        vr[rows, j] = v / sma
    print(f"volume ratios [{time.time() - t0:.0f}s]", flush=True)
    D = pd.read_parquet(os.path.join(STORE, "v20_rows.parquet"), columns=["t", "j", "D_u", "D_T", "D_ladX", "D_u_x0dn"])
    t, j = D["t"].to_numpy(), D["j"].to_numpy()
    mem = np.zeros(r.shape, bool); mem[t, j] = True
    mret = np.where(mem, np.nan_to_num(r), 0).sum(1) / np.maximum(mem.sum(1), 1)
    MK = np.concatenate([[0.0], np.cumsum(np.log1p(mret[1:]))])

    def fwd(h, from_open, excess=True):
        ok = t + 1 + h < TT
        a = np.where(ok, t, 0)
        e0 = C[a + 1, j] + (np.log(OP[a + 1, j]) if from_open else 0.0)
        m0 = MK[a + 1] + (np.log(1 + mret[a + 1]) * 0 if not from_open else 0.0)
        x = np.exp(C[a + 1 + h, j] - e0) - 1
        if excess:   # the market from the same point: close after (open entry: the market's close-to-close from t)
            mb = MK[a] if from_open else MK[a + 1]
            x = x - (np.exp(MK[a + 1 + h] - mb) - 1)
        return np.where(ok & np.isfinite(x), x, np.nan)

    Y = {("ex", h, "c"): fwd(h, False) for h in (10, 21, 63)}
    Y[("ex", 21, "o")] = fwd(21, True)
    Y[("raw", 21, "c")] = fwd(21, False, excess=False)
    g = lambda c: D[c].to_numpy(np.float64)
    with np.errstate(invalid="ignore"):
        tape = (g("D_T") > 0) & (g("D_ladX") > 0)
        candle = OP[t, j] < 1.0
        x = vr[t, j]
        SIG = {
            "G · trend and ladder green": tape,
            "G + green candle": tape & candle,
            "G + surge ≥ 3×": tape & (x >= 3),
            "Surge ≥ 3× + green candle, no tapes": (x >= 3) & candle,
            "**S · G + surge ≥ 3× + green candle**": tape & (x >= 3) & candle,
            "S at 2× (sensitivity)": tape & (x >= 2) & candle,
            "S at 5× (sensitivity)": tape & (x >= 5) & candle,
            "P ▲ · pull-back (reference)": (g("D_T") >= 1) & (g("D_u_x0dn") == 1),
        }
    date = R.index[t]
    per = {"2007–16": date <= CUT, "2017–26": date > CUT}
    dayid = pd.factorize(t)[0]; nd = dayid.max() + 1
    sy = {p: per[p].sum() / 250 for p in per}

    def stat(m, y, h):
        mm = m & np.isfinite(y)
        cnt = np.bincount(dayid[mm], minlength=nd); s = np.bincount(dayid[mm], weights=y[mm], minlength=nd)
        ok = cnt > 0
        return nw(s[ok] / cnt[ok], h)

    res = {}
    L = ["# v25 · results", "", "Top-500 stock-days 2007–26 (PROTOCOL.md). Excess over the equal-weight top 500; t: Newey-West, "
         "lags = horizon. 'From open': bought at the next session's open (the market measured from the signal's close).", ""]
    for p, sel in per.items():
        L += [f"## {p}", "", "| Signal | Signals | Per stock per year | Excess 10d | Excess 21d | Excess 63d | Excess 21d from open | Raw 21d |",
              "|---|---|---|---|---|---|---|---|"]
        for nm, m in SIG.items():
            m = m & sel
            cells = []
            for key in [("ex", 10, "c"), ("ex", 21, "c"), ("ex", 63, "c"), ("ex", 21, "o"), ("raw", 21, "c")]:
                mu, tv = stat(m, Y[key], key[1])
                res[(nm, p, key)] = (mu, tv)
                cells.append(f"{mu:+.2%} (t {tv:.1f})")
            L.append(f"| {nm} | {m.sum():,} | {m.sum() / sy[p]:.2f} | " + " | ".join(cells) + " |")
        L.append("")
    k = ("ex", 21, "c")
    S, G, P = "**S · G + surge ≥ 3× + green candle**", "G · trend and ladder green", "P ▲ · pull-back (reference)"
    works = all(res[(S, p, k)][0] > 0 and res[(S, p, k)][1] >= 2 and res[(S, p, k)][0] > res[(G, p, k)][0] for p in per)
    beats = works and all(res[(S, p, k)][0] > res[(P, p, k)][0] for p in per)
    L += ["## Verdict (the bar as declared)", ""]
    for p in per:
        L.append(f"* {p}: S {res[(S, p, k)][0]:+.2%} (t {res[(S, p, k)][1]:.1f}) · G {res[(G, p, k)][0]:+.2%} · P {res[(P, p, k)][0]:+.2%}")
    L.append(f"* **S {'works' if works else 'does not work'}**; **{'it beats P' if beats else 'it does not beat P'}**.")
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"done [{time.time() - t0:.0f}s]")
