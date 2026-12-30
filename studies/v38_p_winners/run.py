"""v38, step 2: the winners against the losers, and three evolved versions of P, as PROTOCOL.md fixed them (needs scikit-learn).

    python3 studies/v38_p_winners/run.py <events.parquet>      # -> out/results.md, out/*.csv
"""
import itertools, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
PAR = {"ladder": "Ladder lean", "trend": "Trend tape", "ma50": "Distance from the 50-day average", "hist": "Histogram",
       "riskmom": "Risk momentum", "riskrank": "Risk rank"}
K, H = list(PAR), 21
D = pd.read_parquet(sys.argv[1]).sort_values(["t", "j"])
D = D[D[K].notna().all(axis=1)].reset_index(drop=True)
Z, X, t, yr = D[K].to_numpy(float), D["x"].to_numpy(float), D["t"].to_numpy(int), D["date"].dt.year.to_numpy()
u5, fo, T = D["u500"].to_numpy(bool), D["fno"].to_numpy(bool), D["t"].max() + 1
first = {y: t[yr == y].min() for y in np.unique(yr)}
SPAN = {"2007-16": (0, first[2017]), "2017-26": (first[2017], T), "2017-21": (first[2017], first[2022]), "2022-26": (first[2022], T),
        "2012-26": (first[2012], T), "2012-16": (first[2012], first[2017])}
A = u5 & (yr <= 2016)                                            # what may be learned from
CUT = np.quantile(Z[A], [.2, .4, .6, .8], axis=0)                # 4 cuts x 6 parameters


def daily(m):
    c = np.bincount(t[m], minlength=T)
    return np.bincount(t[m], X[m], minlength=T) / np.maximum(c, 1), c > 0


def hac(z):
    s = z @ z + sum(2 * (1 - l / (H + 1)) * (z[l:] @ z[:-l]) for l in range(1, H + 1))
    return np.sqrt(s) if s > 0 else np.nan


def stat(m, span, base=None):
    a, b = SPAN[span]
    v, i = daily(m)
    v, i = v[a:b], i[a:b]
    mu = v[i].mean()
    z = np.where(i, v - mu, 0) / i.sum()
    n = m & (t >= a) & (t < b)
    r = dict(n=int(n.sum()), excess=mu, t=mu / hac(z), median=np.median(X[n]), beat=(X[n] > 0).mean())
    if base is not None:
        w, k = daily(base)
        w, k = w[a:b], k[a:b]
        nu = w[k].mean()
        r.update(gain=mu - nu, gain_t=(mu - nu) / hac(z - np.where(k, w - nu, 0) / k.sum()), kept=n.sum() / (base & (t >= a) & (t < b)).sum())
    return r


# ── V1's rules ──
HALF = [(p, c, s) for p in range(6) for c in range(4) for s in (1, -1)]
RULES = [r for n in (1, 2, 3) for r in itertools.combinations(range(48), n) if len({HALF[i][0] for i in r}) == n]


def masks(z):
    return np.array([(z[:, p] > CUT[c, p]) if s > 0 else (z[:, p] <= CUT[c, p]) for p, c, s in HALF])


def search(z, x, d):
    """(best excess, its rule) among the rules that keep a quarter; the per-date mean, as everywhere."""
    M = masks(z).astype(np.float32)
    day = np.unique(d, return_inverse=True)[1]
    edge = np.r_[0, np.flatnonzero(np.diff(day)) + 1]
    best, arg = -9, None
    for g in range(0, len(RULES), 1500):
        R = RULES[g:g + 1500]
        B = np.array([np.prod(M[list(r)], axis=0) for r in R], np.float32)
        keep = B.sum(1) >= 0.25 * len(x)
        if not keep.any():
            continue
        B = B[keep]
        c, s = np.add.reduceat(B, edge, axis=1), np.add.reduceat(B * x.astype(np.float32), edge, axis=1)
        v = np.where(c > 0, s / np.maximum(c, 1), 0).sum(1) / (c > 0).sum(1)
        i = int(v.argmax())
        if v[i] > best:
            best, arg = float(v[i]), [r for r, k in zip(R, keep) if k][i]
    return best, arg


def luck(seed):
    g, n = np.random.default_rng(seed), int(A.sum())
    return search(np.roll(Z[A], int(g.integers(n // 10, n - n // 10)), axis=0), X[A], t[A])[0]


def score(tr, z):
    """V2: the sum of the mean excess of the fifths a signal falls in; cuts and means from the signals tr."""
    q = np.quantile(Z[tr], [.2, .4, .6, .8], axis=0)
    out = np.zeros(len(z))
    for p in range(6):
        b, bz = np.searchsorted(q[:, p], Z[tr, p]), np.searchsorted(q[:, p], z[:, p])
        out += np.array([X[tr][b == k].mean() for k in range(5)])[bz]
    return out


def trees(tr, z):
    lo, hi = np.quantile(X[tr], [.01, .99])
    m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.03, min_samples_leaf=300, early_stopping=False, random_state=0)
    return m.fit(Z[tr], np.clip(X[tr], lo, hi)).predict(z)


if __name__ == "__main__":
    L = ["# v38 · results", "", f"{int(u5.sum()):,} P signals on the 500 with all six parameters known: {int(A.sum()):,} in 2007-16, {int((u5 & ~A).sum()):,} in 2017-26. "
         "Next open to the close of the 21st session, excess over the equal-weight 500, before costs.", "", "## Part 1: winners against losers", "",
         "Median reading among the best fifth, the worst fifth and the middle; and, given a signal's reading, the chance the reading of a winner is "
         "higher than a loser's (50% = tells nothing).", "", "| Parameter | Decade | Winners | Losers | Middle | Winner higher than loser |", "|---|---|---|---|---|---|"]
    dec = {"2007-16": A, "2017-26": u5 & ~A}
    cols = {**{k: Z[:, i] for i, k in enumerate(K)}, "sigma": D["sigma"].to_numpy(float) * 100}
    lab = {**PAR, "sigma": "(Daily risk itself, %)"}
    G = []
    for k, z in cols.items():
        for d, m in dec.items():
            lo, hi = np.quantile(X[m], [.2, .8])
            w, l = m & (X >= hi), m & (X <= lo)
            rk = pd.Series(np.r_[z[w], z[l]]).rank().to_numpy()
            auc = (rk[:w.sum()].sum() - w.sum() * (w.sum() + 1) / 2) / (w.sum() * l.sum())
            s = 100 if k == "ma50" else 1
            L.append(f"| {lab[k]} | {d} | {s * np.median(z[w]):.2f} | {s * np.median(z[l]):.2f} | {s * np.median(z[m & ~w & ~l]):.2f} | {auc:.1%} |")
            G.append(dict(parameter=k, decade=d, winners=np.median(z[w]), losers=np.median(z[l]), middle=np.median(z[m & ~w & ~l]), auc=auc))
    pd.DataFrame(G).to_csv(os.path.join(OUT, "winners.csv"), index=False)
    for d, m in dec.items():
        L += [f"", f"{d}: a winner gained at least {np.quantile(X[m], .8):+.1%} on the market, a loser lost at least {np.quantile(X[m], .2):+.1%}."]
    L += ["", "### Excess in each fifth of a parameter (cut on 2007-16, lowest to highest)", "", "| Parameter | Decade | Lowest | 2 | 3 | 4 | Highest | Cuts |", "|" + "---|" * 8]
    G = []
    for i, k in enumerate(K):
        b = np.searchsorted(CUT[:, i], Z[:, i])
        for d, m in dec.items():
            r = [stat(m & (b == q), d) for q in range(5)]
            G += [dict(parameter=k, decade=d, fifth=q + 1, **x) for q, x in enumerate(r)]
            s = 100 if k == "ma50" else 1
            L.append(f"| {PAR[k]} | {d} | " + " | ".join(f"{x['excess']:+.2%} (t {x['t']:.1f})" for x in r) + " | " + " / ".join(f"{s * c:.2f}" for c in CUT[:, i]) + " |")
    pd.DataFrame(G).to_csv(os.path.join(OUT, "fifths.csv"), index=False)

    # ── evolution ──
    best, rule = search(Z[A], X[A], t[A])
    with ProcessPoolExecutor(4) as ex:
        null = np.array(list(ex.map(luck, range(200))))
    words = " and ".join(f"{PAR[K[p]].lower()} {'above' if s > 0 else 'at or below'} {CUT[c, p] * (100 if p == 2 else 1):.2f}{'%' if p == 2 else ''}" for p, c, s in (HALF[i] for i in rule))
    ver = {"V1 rule": np.logical_and.reduce(masks(Z)[list(rule)])}
    for n, f in (("V2 score", score), ("V3 trees", trees)):
        s = f(A, Z)
        ver[n] = s > np.median(s[A])
        for y in range(2012, 2027):                              # afresh each January
            tr, te = u5 & (t + H + 1 < first[y]), yr == y
            s = f(tr, Z[tr | te])
            w = ver.setdefault(n + ", yearly", np.zeros(len(Z), bool))
            w[te] = f(tr, Z[te]) > np.median(f(tr, Z[tr]))
    rows = []
    for un, U in (("500", u5), ("F&O", fo)):
        for n, m in {"P": np.ones(len(Z), bool), **ver}.items():
            for sp in SPAN:
                if n.endswith("yearly") and sp == "2007-16":
                    continue
                rows.append(dict(version=n, universe=un, span=sp, **stat(m & U, sp, U if n != "P" else None)))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "versions.csv"), index=False)
    g = lambda n, sp, un="500": R[(R.version == n) & (R.span == sp) & (R.universe == un)].iloc[0]
    L += ["", "## Part 2: evolution", "", f"V1, best of {len(RULES):,} rules on 2007-16: **P and {words}**, {best:+.2%} there. "
          f"The same search with nothing to find: {np.median(null):+.2%} typically, {np.quantile(null, .95):+.2%} one time in twenty; "
          f"{(null >= best).mean():.0%} of the 200 did as well.", "",
          "| Version | Learned 2007-16 | 2017-26 | Kept | Gain on P | 2017-21 gain | 2022-26 gain | Beat | F&O 2017-26 | F&O gain |", "|" + "---|" * 10]
    f = lambda x: f"{x.excess:+.2%} (t {x.t:.1f})"
    h = lambda x: "" if not np.isfinite(x.gain) else f"{x.gain:+.2%} (t {x.gain_t:.1f})"
    for n in ["P"] + list(ver):
        y, o = g(n, "2017-26"), g(n, "2017-26", "F&O")
        L.append(f"| {n} | {'' if n.endswith('yearly') else f(g(n, '2007-16'))} | {f(y)} | {'' if n == 'P' else f'{y.kept:.0%}'} | {h(y)} | {h(g(n, '2017-21'))} | {h(g(n, '2022-26'))} | {y.beat:.0%} | {f(o)} | {h(o)} |")
    L += ["", "Learned afresh each January, 2012-26:", ""] + [f"- {n}: {f(g(n, '2012-26'))}, gain on P {h(g(n, '2012-26'))}" for n in ver if n.endswith("yearly")]
    L += ["", "## The bar", ""]
    for n in list(ver):
        if n.endswith("yearly"):
            continue
        y = g(n, "2017-26")
        ok = y.t >= 2 and y.gain_t >= 2.4 and g(n, "2017-21").gain > 0 and g(n, "2022-26").gain > 0 and g(n, "2017-26", "F&O").gain > 0
        L.append(f"- {n}: **{'pass' if ok else 'fail'}**")
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "results.md"), "w").write(txt)
    print(txt)
