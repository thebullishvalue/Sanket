"""v24 - PROTOCOL.md: the pull-back (T >= 1, u crosses below 0) bought when the histogram turns up instead.

    SANKET_STORE=<dir> python3 studies/v24_turn/run.py

Reads v20's rows ($SANKET_STORE/v20_rows.parquet: Anumaan's daily readings on every top-500 stock-day, 2007-26) and
the return panel. Writes out/results.md and out/episodes.parquet.
"""
import os, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
STORE = os.environ["SANKET_STORE"]
CUT = pd.Timestamp("2016-12-31")
MAXB = 40
RULES = ["P0", "R1", "R2", "R3", "R4", "R5", "X"]
NAME = {"P0": "P0 · today's P (the cross below 0)", "R1": "R1 · turns up (u − u[1] > 0)", "R2": "R2 · rises twice",
        "R3": "R3 · 3-bar rate up (u − u[3] > 0)", "R4": "R4 · off the low by 0.25", "R5": "R5 · off the low by 0.50",
        "X": "X · back above 0 (reference)"}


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
    R = pd.read_parquet(os.path.join(STORE, "panel_ret.parquet"))
    r = R.to_numpy(np.float64)
    traded = np.isfinite(r)
    C = np.cumsum(np.log1p(np.nan_to_num(r, nan=0.0)), axis=0)
    dates = R.index
    rank = np.cumsum(traded, axis=0) - 1
    D = pd.read_parquet(os.path.join(STORE, "v20_rows.parquet"), columns=["t", "j", "D_u", "D_T", "fx10", "fx21", "fx63"])
    t, j = D["t"].to_numpy(), D["j"].to_numpy()
    # the equal-weight top 500: the mean member return each session (checked against v20's fx21 below)
    mem = np.zeros(r.shape, bool); mem[t, j] = True
    mret = np.where(mem, np.nan_to_num(r), 0).sum(1) / np.maximum(mem.sum(1), 1)
    MK = np.concatenate([[0.0], np.cumsum(np.log1p(mret[1:]))])
    TT = len(dates)

    def fx(tt, jj, h):
        ok = tt + 1 + h < TT
        a = np.where(ok, tt, 0)
        x = (np.exp(C[a + 1 + h, jj] - C[a + 1, jj]) - 1) - (np.exp(MK[a + 1 + h] - MK[a + 1]) - 1)
        return np.where(ok, x, np.nan)

    chk = np.isfinite(D["fx21"].to_numpy())
    err = np.abs(fx(t[chk], j[chk], 21) - D["fx21"].to_numpy()[chk])
    print(f"market check: median |fx21 diff| {np.nanmedian(err):.2e}, 99th {np.nanpercentile(err, 99):.2e}", flush=True)

    D = D.sort_values(["j", "t"]).reset_index(drop=True)
    t, j = D["t"].to_numpy(), D["j"].to_numpy()
    u, T = D["D_u"].to_numpy(np.float64), D["D_T"].to_numpy(np.float64)
    k = rank[t, j]
    nxt = np.r_[(j[1:] == j[:-1]) & (k[1:] == k[:-1] + 1), False]   # row i+1 is the next traded bar of the same stock
    prv = np.r_[False, nxt[:-1]]
    with np.errstate(invalid="ignore"):
        start = prv & (np.r_[np.nan, u[:-1]] >= 0) & (u < 0) & (T >= 1)
    eps = []
    n = len(D)
    for i in np.where(start)[0]:
        # u[1..3] before the start must exist for R2/R3 on early bars: read them only within the stock's run
        fire = {"P0": i}
        lo = u[i]
        end = None
        ok = True
        for b in range(0, MAXB + 1):
            q = i + b
            if b > 0 and (q >= n or not prv[q]):
                ok = False
                break
            if not np.isfinite(u[q]):
                ok = False
                break
            if b > 0 and u[q] >= 0:
                end = q
                fire["X"] = q
                break
            lo = min(lo, u[q])
            d1 = u[q] - u[q - 1] if prv[q] else np.nan
            if "R1" not in fire and d1 > 0:
                fire["R1"] = q
            if "R2" not in fire and d1 > 0 and prv[q - 1] and u[q - 1] - u[q - 2] > 0:
                fire["R2"] = q
            if "R3" not in fire and prv[q] and prv[q - 1] and prv[q - 2] and u[q] - u[q - 3] > 0:
                fire["R3"] = q
            if "R4" not in fire and u[q] >= lo + 0.25:
                fire["R4"] = q
            if "R5" not in fire and u[q] >= lo + 0.50:
                fire["R5"] = q
        if not ok:
            continue
        if end is None:
            end = i + MAXB
        eps.append(dict(i=i, length=end - i, **{f"q_{x}": fire.get(x, -1) for x in RULES}))
    E = pd.DataFrame(eps)
    print(f"episodes {len(E):,} (from {start.sum():,} P bars) [{time.time() - t0:.0f}s]", flush=True)
    E["t0"], E["j"] = t[E["i"]], j[E["i"]]
    E["date"] = dates[E["t0"]]
    E["dec"] = np.where(E["date"] <= CUT, "2007–16", "2017–26")
    for x in RULES:
        q = E[f"q_{x}"].to_numpy()
        f = q >= 0
        qq = np.where(f, q, 0)
        E[f"t_{x}"] = np.where(f, t[qq], -1)
        E[f"Tok_{x}"] = f & (T[qq] >= 1)
        E[f"u_{x}"] = np.where(f, u[qq], np.nan)
        for h in (10, 21, 63):
            E[f"fx{h}_{x}"] = np.where(f, fx(t[qq], j[qq], h), np.nan)
        # what waiting cost: excess from P0's entry (close after the P bar) to this rule's entry (close after its bar)
        a, b = E["t0"].to_numpy() + 1, np.where(f, t[qq] + 1, -1)
        okw = f & (b < TT)
        bb = np.where(okw, b, 0)
        E[f"wait_{x}"] = np.where(okw, (np.exp(C[bb, j[qq]] - C[a, j[qq]]) - 1) - (np.exp(MK[bb] - MK[a]) - 1), np.nan)
        E[f"bars_{x}"] = np.where(f, q - E["i"].to_numpy(), np.nan)
    E.to_parquet(os.path.join(OUT, "episodes.parquet"), index=False)

    def daily(tt, x, lags):
        m = np.isfinite(x)
        tt, x = tt[m], x[m]
        if len(x) == 0:
            return np.nan, np.nan, 0
        s = pd.Series(x).groupby(tt).mean()
        mu, tv = nw(s.to_numpy(), lags)
        return mu, tv, len(x)

    L = ["# v24 · results", "",
         "Pull-back episodes on top-500 stock-days (PROTOCOL.md). Excess over the equal-weight top 500 from the close after "
         "the firing bar; mean of the daily average; Newey-West t, lags = horizon. Market check (rebuilt index vs v20's "
         f"fx21): median difference {np.nanmedian(err):.1e}.", ""]
    res = {}
    for tcheck in (False, True):
        L += [f"## {'Sensitivity: T ≥ 1 also on the firing bar' if tcheck else 'Primary: T checked on the P bar only'}", ""]
        for p in ("2007–16", "2017–26"):
            S = E[E["dec"] == p]
            L += [f"### {p} · {len(S):,} episodes", "",
                  "| Rule | Fires in | Median bars after P | Excess 10d | Excess 21d | Excess 63d | Waiting: P entry → rule entry | Paired 21d gap vs P0 |",
                  "|---|---|---|---|---|---|---|---|"]
            for x in RULES:
                f = (S[f"q_{x}"] >= 0).to_numpy()
                if tcheck and x != "P0":
                    f &= S[f"Tok_{x}"].to_numpy()
                F = S[f]
                cells = []
                for h in (10, 21, 63):
                    mu, tv, nn = daily(F[f"t_{x}"].to_numpy(), F[f"fx{h}_{x}"].to_numpy(), h)
                    cells.append(f"{mu:+.2%} (t {tv:.1f})")
                    if h == 21:
                        res[(tcheck, p, x)] = (mu, tv)
                wmu, wt, _ = daily(F["t0"].to_numpy(), F[f"wait_{x}"].to_numpy(), 10)
                gmu, gt, _ = daily(F["t0"].to_numpy(), (F[f"fx21_{x}"] - F["fx21_P0"]).to_numpy(), 21)
                res[(tcheck, p, x, "gap")] = (gmu, gt)
                L.append(f"| {NAME[x]} | {f.mean():.0%} | {np.nanmedian(F[f'bars_{x}']):.0f} | " + " | ".join(cells) +
                         (" | — | — |" if x == "P0" else f" | {wmu:+.2%} (t {wt:.1f}) | {gmu:+.2%} (t {gt:.1f}) |"))
            L.append("")
    cand = ["R1", "R2", "R3", "R4", "R5"]
    pick = max(cand, key=lambda x: res[(False, "2007–16", x)][0])
    a, b0, g = res[(False, "2017–26", pick)], res[(False, "2017–26", "P0")], res[(False, "2017–26", pick, "gap")]
    ca, cb, cc = a[0] > b0[0], g[1] >= 2.0, a[1] >= 2.0
    L += ["## Verdict (the bar as declared)", "",
          f"* The pick on 2007–16: **{NAME[pick]}** ({res[(False, '2007–16', pick)][0]:+.2%} vs P0 {res[(False, '2007–16', 'P0')][0]:+.2%}).",
          f"* 2017–26: (a) excess above P0: {'yes' if ca else 'no'} ({a[0]:+.2%} vs {b0[0]:+.2%}); (b) paired gap t ≥ 2: "
          f"{'yes' if cb else 'no'} ({g[0]:+.2%}, t {g[1]:.1f}); (c) own t ≥ 2: {'yes' if cc else 'no'} (t {a[1]:.1f}).",
          f"* **{'Replace P0 with ' + pick if (ca and cb and cc) else 'P stays as it is'}.**"]
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"done [{time.time() - t0:.0f}s]")
