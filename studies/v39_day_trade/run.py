"""v39, step 2: the owner's condition and its 2,304 variations as a one- or two-day trade, as PROTOCOL.md fixed them.

    python3 studies/v39_day_trade/run.py <days.parquet>      # -> out/results.md, out/*.csv
"""
import itertools, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
ST = {"lad": ("ladder inside", "rungs above", "rungs below"), "tr": ("trend flat", "trend up", "trend down"), "ma": ("above the 50-day", "below the 50-day"),
      "hi": ("histogram above zero", "histogram not above zero"), "rm": ("risk rising", "risk steady", "risk falling"), "rk": ("risk calm", "risk normal", "risk stressed")}
EX = {"A": "same day's close", "B": "next day's open", "C": "next day's close"}
SIZE, COST, LAG = (4, 3, 2, 2, 3, 3), 0.0010, 5
CELLS = np.array(list(itertools.product(*map(range, SIZE))))
VARS = list(itertools.product(*[(None, *range(len(v))) for v in ST.values()]))
W = np.array([np.logical_and.reduce([np.ones(len(CELLS), bool)] + [CELLS[:, i] == s for i, s in enumerate(v) if s is not None]) for v in VARS], np.float32).T
OWN = VARS.index((0, 0, 0, 0, 0, 1))
D = pd.read_parquet(sys.argv[1])
CODE = np.ravel_multi_index([D[k].to_numpy(int) for k in ST], SIZE)


def name(v):
    return " + ".join(ST[k][s] for k, s in zip(ST, v) if s is not None) or "any F&O stock"


def sheets(code, t, x):
    """(trades, summed return) per session and variation; t from 0."""
    ok = np.isfinite(x)
    n, k = t.max() + 1, t[ok] * len(CELLS) + code[ok]
    c = np.bincount(k, minlength=n * len(CELLS)).reshape(n, -1).astype(np.float32)
    s = np.bincount(k, x[ok], minlength=n * len(CELLS)).reshape(n, -1).astype(np.float32)
    return c @ W, s @ W


def tstat(v, i):
    """Mean over the sessions i of each column of v, and its Newey-West t."""
    n = np.maximum(i.sum(0), 1)
    mu = np.where(i, v, 0).sum(0) / n
    z = np.where(i, v - mu, 0)
    q = (z * z).sum(0)
    for l in range(1, LAG + 1):
        q = q + 2 * (1 - l / (LAG + 1)) * (z[l:] * z[:-l]).sum(0)
    return mu, mu * n / np.sqrt(np.maximum(q, 1e-12)), n


def best(code, t, x):
    """For buying and for selling: (t of the net return, variation)."""
    c, s = sheets(code, t, x)
    i = c > 0
    v = np.where(i, s / np.maximum(c, 1), 0)
    fit = (c.sum(0) >= 500) & (i.sum(0) >= 250)
    out = []
    for side in (1, -1):
        tt = tstat(side * v - COST, i)[1]
        tt[~fit] = -99
        out.append((float(tt.max()), int(tt.argmax())))
    return out


F = D["fno"].to_numpy(bool)
yr = D["date"].dt.year.to_numpy()
LEARN = F & (yr <= 2016)


def luck(seed):
    g, n = np.random.default_rng(seed), int(LEARN.sum())
    code, t = np.roll(CODE[LEARN], int(g.integers(n // 10, n - n // 10))), D["t"].to_numpy(int)[LEARN]
    return [b[0] for e in EX for b in best(code, t - t.min(), D[e].to_numpy(float)[LEARN])]


def record(m, e, side, u, span):
    """One rule's trades m (a mask on D) within universe u and years span."""
    a, b = span
    r = u & (yr >= a) & (yr <= b)
    t, x = D["t"].to_numpy(int)[r], side * D[e].to_numpy(float)[r]
    ok, k = np.isfinite(x), m[r]
    t = t - t.min()
    n = t.max() + 1
    base = np.bincount(t[ok], x[ok], minlength=n) / np.maximum(np.bincount(t[ok], minlength=n), 1)
    q = ok & k
    if q.sum() < 30:
        return None
    c = np.bincount(t[q], minlength=n)
    v, i = np.bincount(t[q], x[q], minlength=n) / np.maximum(c, 1), c > 0
    g, tg, nd = tstat(v[:, None], i[:, None])
    net, tn, _ = tstat(v[:, None] - COST, i[:, None])
    ex, te, _ = tstat((v - base)[:, None], i[:, None])
    return dict(trades=int(q.sum()), dates=int(nd[0]), gross=g[0], net=net[0], net_t=tn[0], net20=net[0] - COST, excess=ex[0], excess_t=te[0],
                won=(x[q] > COST).mean(), median=np.median(x[q]))


if __name__ == "__main__":
    U = {"F&O": F, "500": D["u500"].to_numpy(bool)}
    SP = {"2007-16": (2007, 2016), "2017-26": (2017, 2026), "2017-21": (2017, 2021), "2022-26": (2022, 2026)}
    mask = lambda v: W[CODE, VARS.index(v)] > 0
    rows = []

    def add(kind, label, m, e, side):
        for un, u in U.items():
            for sp, y in SP.items():
                r = record(m, e, side, u, y)
                if r:
                    rows.append(dict(kind=kind, rule=label, exit=e, side="buy" if side > 0 else "short", universe=un, span=sp, **r))

    t = D["t"].to_numpy(int)[LEARN]
    picks = {e: best(CODE[LEARN], t - t.min(), D[e].to_numpy(float)[LEARN]) for e in EX}
    with ProcessPoolExecutor(4) as ex:
        null = np.array(list(ex.map(luck, range(200)))).reshape(200, 3, 2)
    for e in EX:
        for s, side in enumerate((1, -1)):
            add("pick", name(VARS[picks[e][s][1]]), mask(VARS[picks[e][s][1]]), e, side)
            add("owner", "the owner's condition", mask(VARS[OWN]), e, side)
        add("every", "every stock", np.ones(len(D), bool), e, 1)
        add("P", "P", D["P"].to_numpy(bool), e, 1)
        add("L", "L", D["L"].to_numpy(bool), e, -1)
        for i, (k, v) in enumerate(ST.items()):
            for q, w in enumerate(v):
                add("single", w, D[k].to_numpy() == q, e, 1)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "records.csv"), index=False)
    # every variation in both decades, for the reader who looks: found by looking
    al = []
    for sp in ("2007-16", "2017-26"):
        m = F & (yr >= SP[sp][0]) & (yr <= SP[sp][1])
        tt = D["t"].to_numpy(int)[m]
        for e in EX:
            c, s = sheets(CODE[m], tt - tt.min(), D[e].to_numpy(float)[m])
            i = c > 0
            v = np.where(i, s / np.maximum(c, 1), 0)
            mu, tg, n = tstat(v, i)
            al.append(pd.DataFrame(dict(rule=[name(x) for x in VARS], exit=e, span=sp, trades=c.sum(0).astype(int), dates=n, gross=mu,
                                        buy_t=tstat(v - COST, i)[1], short_t=tstat(-v - COST, i)[1])))
    al = pd.concat(al)
    al.to_csv(os.path.join(OUT, "variations.csv.gz"), index=False, float_format="%.5g")
    g = lambda k, e, sd, sp, un="F&O": next(iter(R[(R.kind == k) & (R.exit == e) & (R.side == sd) & (R.span == sp) & (R.universe == un)].itertuples()), None)
    f = lambda x: "too few" if x is None else f"{x.net:+.2%} (t {x.net_t:.1f})"
    h = lambda x: "" if x is None else f"{x.excess:+.2%} (t {x.excess_t:.1f})"
    L = ["# v39 · results", "", f"Entry at the next open. Net = raw return less 0.10% a round trip, per signal date. F&O members unless said. Signals {D['date'][F].min():%b %Y} to {D['date'].max():%d %b %Y}.", "",
         "## The owner's condition", "", "| Side | Closed at | 2007-16 net | 2017-26 net | Trades | Gross | Won | Against the average F&O stock | The 500, 2017-26 net |", "|" + "---|" * 9]
    for k, sd, lab in (("owner", "buy", "Buy"), ("owner", "short", "Short"), ("P", "buy", "P, buy"), ("L", "short", "L, short"), ("every", "buy", "Every F&O stock, buy")):
        for e in EX:
            y = g(k, e, sd, "2017-26")
            L.append(f"| {lab} | {EX[e]} | {f(g(k, e, sd, '2007-16'))} | {f(y)} | {y.trades:,} | {y.gross:+.2%} | {y.won:.0%} | {h(y)} | {f(g(k, e, sd, '2017-26', '500'))} |")
    ok = [e for e in EX if all(g("owner", e, "buy", sp) and g("owner", e, "buy", sp).net_t >= 2 for sp in ("2007-16", "2017-26"))]
    L += ["", f"The owner's condition, bought: **{'pass' if ok else 'fail'}**", "", "## The best variation for each exit and side, picked on 2007-16", "",
          "| Side | Closed at | Variation | 2007-16 net | Luck gives t | 2017-26 net | Trades | Against the average F&O stock | 2017-21 | 2022-26 | At 0.20% | The 500 | Bar |", "|" + "---|" * 13]
    for x, e in enumerate(EX):
        for s, sd in enumerate(("buy", "short")):
            a, b, c, d = (g("pick", e, sd, sp) for sp in SP)
            n = null[:, x, s]
            good = b is not None and b.net_t >= 2.64 and c is not None and d is not None and c.net > 0 and d.net > 0 and b.excess_t >= 2
            L.append(f"| {sd} | {EX[e]} | {name(VARS[picks[e][s][1]])} | {f(a)} | {np.median(n):.1f}, 1 in 20 {np.quantile(n, .95):.1f} | {f(b)} | {b.trades if b else 0:,} | {h(b)} | {f(c)} | {f(d)} | "
                     f"{b.net20 if b else np.nan:+.2%} | {f(g('pick', e, sd, '2017-26', '500'))} | **{'pass' if good else 'fail'}** |")
    L += ["", "## Each state alone: raw return bought at the next open, before costs", "", "| State | " + " | ".join(f"{EX[e]}, {sp}" for e in EX for sp in ("2007-16", "2017-26")) + " |", "|" + "---|" * 7]
    for k in [w for v in ST.values() for w in v] + ["every stock"]:
        r = R[(R.rule == k) & (R.universe == "F&O") & (R.side == "buy")].set_index(["exit", "span"])
        L.append(f"| {k} | " + " | ".join(f"{r.loc[(e, sp), 'gross']:+.2%} ({r.loc[(e, sp), 'excess']:+.2%})" for e in EX for sp in ("2007-16", "2017-26")) + " |")
    L += ["", "In brackets: against the average F&O stock in the same hours.", "", "## How many of the 2,304 made money", ""]
    for e in EX:
        a, b = (al[(al.exit == e) & (al.span == sp)].reset_index(drop=True) for sp in ("2007-16", "2017-26"))
        k = (a.trades >= 500) & (a.dates >= 250) & (b.trades >= 500) & (b.dates >= 250)
        L.append(f"- {EX[e]}, {int(k.sum())} with enough trades: bought, net above 0 in both decades {int((k & (a.gross > COST) & (b.gross > COST)).sum())}, with t ≥ 2 in both "
                 f"{int((k & (a.buy_t >= 2) & (b.buy_t >= 2)).sum())}; short, {int((k & (a.gross < -COST) & (b.gross < -COST)).sum())} and {int((k & (a.short_t >= 2) & (b.short_t >= 2)).sum())}.")
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "results.md"), "w").write(txt)
    print(txt)
