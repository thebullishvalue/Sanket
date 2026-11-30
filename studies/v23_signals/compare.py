"""v23 - PROTOCOL.md: Anumaan's proven-state triangles against the v19-v20 signals.

    SANKET_STORE=<dir> python3 studies/v23_signals/compare.py <Indicator checkout>

Reads v20's rows ($SANKET_STORE/v20_rows.parquet), adds the script's provenUp / provenDn (the engine run on each stock's
daily bars, as v20), writes out/results.md.
"""
import importlib.util, os, sys, time
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("v20r", os.path.join(ROOT, "studies", "v20_bottoms", "readings.py"))
RD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RD)
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
CUT = pd.Timestamp("2016-12-31")


def one(j):
    rows, d = RD.bars(j)
    if len(rows) < 300:
        return j, None
    s = RD.AN.run(d)["series"]
    return j, (rows, s["provenUp"].astype(bool), s["provenDn"].astype(bool))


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
    D = pd.read_parquet(os.path.join(RD.STORE, "v20_rows.parquet"))
    T, M = RD.r.shape
    PU, PD = np.zeros((T, M), bool), np.zeros((T, M), bool)
    js = sorted(D["j"].unique())
    with mp.get_context("fork").Pool(4) as pool:
        for j, res in pool.imap_unordered(one, js, chunksize=4):
            if res is not None:
                rows, u, dn = res
                PU[rows, j], PD[rows, j] = u, dn
    t, j = D["t"].to_numpy(), D["j"].to_numpy()
    D["tri_up"], D["tri_dn"] = PU[t, j], PD[t, j]
    print(f"triangles: up {D['tri_up'].sum():,} · down {D['tri_dn'].sum():,} [{time.time() - t0:.0f}s]", flush=True)
    C = RD.C
    for h in (10, 21, 63):
        ok = t + 1 + h < T
        tt = np.where(ok, t, 0)
        D[f"raw{h}"] = np.where(ok, np.exp(C[tt + 1 + h, j] - C[tt + 1, j]) - 1, np.nan)
    g = lambda c: D[c].to_numpy(np.float64)
    with np.errstate(invalid="ignore"):
        SIG = {
            "Triangle up (the script's)": ("long", D["tri_up"].to_numpy()),
            "Dip in a strong trend (v20 W1)": ("long", (g("D_T") >= 1) & (g("D_u_x0dn") == 1) & (g("M_E") >= 0.75)),
            "Dip in a strong trend, no market condition (added after seeing the results)": ("long", (g("D_T") >= 1) & (g("D_u_x0dn") == 1)),
            "Bottom locator (v20)": ("long", (g("D_band_in_lo") == 1) & (g("W_ladDn") >= 3)),
            "v19 long trigger": ("long", (((g("D_T") > 0) | (g("D_ladX") > 0)) & (g("D_u_x0up") == 1))),
            "Triangle down (the script's)": ("short", D["tri_dn"].to_numpy()),
            "Laggard in a strong market (v20)": ("short", (g("D_T") >= -1) & (g("D_T") < -0.5) & (g("M_T") >= 1)),
            "v19 short trigger, both tapes red": ("short", (g("D_T") < 0) & (g("D_ladX") < 0) & (g("D_u_x0dn") == 1)),
        }
    date = RD.dates[t]
    per = {"2007–16": date <= CUT, "2017–26": date > CUT}
    dayid = pd.factorize(t)[0]
    nd = dayid.max() + 1
    stock_years = {p: per[p].sum() / 250 for p in per}

    def stat(mask, col, h):
        out = {}
        for p, sel in per.items():
            m = mask & sel & np.isfinite(D[col].to_numpy())
            cnt = np.bincount(dayid[m], minlength=nd)
            s = np.bincount(dayid[m], weights=D[col].to_numpy()[m], minlength=nd)
            okd = cnt > 0
            mu, tt_ = nw(s[okd] / cnt[okd], h)
            out[p] = dict(n=int(m.sum()), mean=mu, t=tt_, freq=m.sum() / stock_years[p])
        return out

    R = {nm: {(kind, h): stat(m, f"{'fx' if kind == 'excess' else 'raw'}{h}", h) for kind in ("excess", "raw") for h in (10, 21, 63)}
         for nm, (side, m) in SIG.items()}
    L = ["# v23 · results", "", "Signals on U500 stock-days, 2007–26 (as PROTOCOL.md). Excess: over the equal-weight U500; raw: the stock's own "
         "return. From the close after the signal. t: Newey-West, lags = horizon.", ""]
    for p in ("2007–16", "2017–26"):
        L += [f"## {p}", "", "| Signal | Side | Signals | Per stock per year | Excess 10d | Excess 21d | Excess 63d | Raw 21d |",
              "|---|---|---|---|---|---|---|---|"]
        for nm, (side, _) in SIG.items():
            e = lambda h: R[nm][("excess", h)][p]
            rw = R[nm][("raw", 21)][p]
            L.append(f"| {nm} | {side} | {e(21)['n']:,} | {e(21)['freq']:.2f} | " +
                     " | ".join(f"{e(h)['mean']:+.2%} (t {e(h)['t']:.1f})" for h in (10, 21, 63)) + f" | {rw['mean']:+.2%} (t {rw['t']:.1f}) |")
        L.append("")
    L += ["## Verdict", ""]
    for side, tri in (("long", "Triangle up (the script's)"), ("short", "Triangle down (the script's)")):
        for nm, (s_, _) in SIG.items():
            if s_ != side or nm == tri:
                continue
            a, b = R[nm][("excess", 21)], R[tri][("excess", 21)]
            raw = R[nm][("raw", 21)]
            sgn = 1 if side == "long" else -1
            defined = [p for p in per if np.isfinite(b[p]["mean"]) and b[p]["n"] >= 30]
            undefined = [p for p in per if p not in defined]
            beats = all(sgn * (a[p]["mean"] - b[p]["mean"]) > 0 for p in defined) and sgn * a["2017–26"]["t"] >= 2.0
            chart = all(sgn * raw[p]["mean"] > 0 for p in per)
            note = f" (the triangle has fewer than 30 signals in {', '.join(undefined)}: not comparable there)" if undefined else ""
            tri_t = b["2017–26"]["t"]
            L.append(f"* {nm} vs the triangle {'up' if side == 'long' else 'down'}: **{'beats it' if beats else 'does not beat it'}** where "
                     f"comparable{note}; the triangle's own 2017–26 t is {tri_t:.1f} on {b['2017–26']['n']} signals · raw 21-session return "
                     f"{'with' if chart else 'NOT with'} its side in both decades")
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"done [{time.time() - t0:.0f}s]")
