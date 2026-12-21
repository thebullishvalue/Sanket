"""v28 - a strong-trend filter on the 20-name Ranked Book, as PROTOCOL.md fixed it.

    SANKET_STORE=<v26 store> python3 studies/v28_book_trend/run.py      # -> out/results.md, out/*.csv

v26's data and trend tape (engine.add_features on every stock ever in the U500, splits joined); the book simulated as
v16's practical.py does, with the variants' buy and sell filters read on the month-end session the book is ranked on.
"""
import importlib.util, os, time
import multiprocessing as mp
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
COST, N, K = 0.004, 20, 100
VARIANTS = {"A": dict(buy=None, sell=None), "B1": dict(buy=1.0, sell=None), "B2": dict(buy=1.785, sell=None),
            "C1": dict(buy=1.0, sell=0.0)}


def one(j):
    """v26's ledger run for stock column j (defined here so the worker processes can pickle it)."""
    return V.one(j)


def nw_t(x, lags=3):
    x = np.asarray(x, float); n, mu = len(x), x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(s / n)


def dd(r):
    c = np.cumprod(1 + np.asarray(r))
    return float((c / np.maximum.accumulate(c) - 1).min())


if __name__ == "__main__":
    t0 = time.time()
    R, dates, r = V.R, V.dates, V.r
    names = V.load("names")["symbol"]
    P = RK.Panel(dates, R.columns, r, V.join(V.load("value"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 V.join(V.load("close"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 np.zeros(len(R.columns)), names.reindex(R.columns).fillna(pd.Series(R.columns, index=R.columns)))
    E = RK.Engine(P, from_listing=True)
    T, NS = len(dates), len(R.columns)
    col = {c: j for j, c in enumerate(E.P.ids)}

    # the trend tape on every stock ever in the U500 (v26's run, cached)
    cache = os.path.join(V.STORE, "v28_trend.npy")
    if os.path.exists(cache):
        TR = np.load(cache)
    else:
        ever = sorted({j for m in E.members.values() for j in m})
        TR = np.full((T, NS), np.nan, np.float32)
        with mp.Pool(os.cpu_count()) as pool:
            for j, out in pool.imap_unordered(one, ever, chunksize=4):
                if out is not None and not isinstance(out, str):
                    rows, _, tr = out
                    TR[rows, j] = tr
        np.save(cache, TR)
    print(f"trend tape ready [{time.time() - t0:.0f}s]", flush=True)

    books = E.books()
    months = [(b["sig"], b["i"], b["i"] + 1, books[k + 1]["i"] + 1, b["rank"].dropna(subset=["score"]))
              for k, b in enumerate(books[:-1]) if books[k + 1]["i"] + 1 < T]

    def growth(ids, e1, e2):
        j = np.array([col[i] for i in ids])
        return pd.Series(np.exp(E.C[e2, j] - E.C[e1, j]), index=list(ids))

    def tape(ids, i):
        return pd.Series(TR[i, [col[x] for x in ids]].astype(float), index=list(ids))

    # Q1: inside the top fifth, strong against not strong
    q1 = []
    for sig, i, e1, e2, rk in months:
        top = rk.loc[rk["book"], "id"].tolist()
        g = growth(rk["id"], e1, e2) - 1
        bench = g.mean()
        tp = tape(top, i)
        row = dict(sig=sig, entry=dates[e1], exit=dates[e2], top=len(top))
        for cut in (1.0, 1.785):
            s, w = tp[tp >= cut].index, tp[~(tp >= cut)].index
            row[f"n_strong_{cut}"], row[f"n_not_{cut}"] = len(s), len(w)
            row[f"strong_{cut}"] = g[s].mean() - bench if len(s) else np.nan
            row[f"not_{cut}"] = g[w].mean() - bench if len(w) else np.nan
        q1.append(row)
    q1 = pd.DataFrame(q1)
    q1.to_csv(os.path.join(OUT, "q1_months.csv"), index=False)

    # Q2: the book and its variants
    def simulate(buy=None, sell=None):
        """The v16 book. Funding (README, 'a gap in the protocol'): names bought split the month's sale proceeds, as v16;
        a name bought into a slot that no sale freed takes 1/N of the book's value, trimmed pro rata from the holdings kept
        (both legs at 0.40%); with nothing kept, the book's value is split 1/N a name and the rest waits in cash at zero.
        The book as shipped (A) never has such a slot after its first month, so it is v16's book exactly."""
        hold, rows, c = {}, [], 0.0
        for k, (sig, i, e1, e2, rk) in enumerate(months):
            rank = rk.set_index("id")["rank"]
            v0 = sum(hold.values()) + c if k else 1.0
            tp_h = tape(hold.keys(), i) if hold else pd.Series(dtype=float)
            sold = {x: v for x, v in hold.items()
                    if not (rank.get(x, np.inf) <= K) or (sell is not None and tp_h.get(x, np.nan) < sell)}
            keep = {x: v for x, v in hold.items() if x not in sold}
            need = N - len(keep)
            cand = [x for x in rank.sort_values().index if x not in keep]
            if buy is not None:
                cand = [x for x in cand if rank[x] <= K]
                tc = tape(cand, i)
                cand = [x for x in cand if tc[x] >= buy]
            fresh = cand[:max(need, 0)]
            cash = (1.0 if k == 0 else sum(sold.values()) * (1 - COST)) + c
            c = 0.0
            new = {}
            if fresh and not keep:                           # an empty book (or the first month): 1/N a name
                each = min(cash / len(fresh), v0 / N)
                new = {x: each * (1 - COST) for x in fresh}
                c = cash - each * len(fresh)
            elif fresh:
                extra = max(len(fresh) - len(sold), 0)        # slots no sale freed this month
                tot = sum(keep.values())
                trim = min(extra * v0 / N, tot)
                if trim > 0:
                    keep = {x: v * (1 - trim / tot) for x, v in keep.items()}
                    cash += trim * (1 - COST)
                new = {x: cash * (1 - COST) / len(fresh) for x in fresh}
            elif keep:                                       # nothing to buy: proceeds to the holdings kept, pro rata
                tot = sum(keep.values())
                keep = {x: v + cash * v / tot for x, v in keep.items()}
            else:
                c = cash
            hold = {**keep, **new}
            g = growth(hold.keys(), e1, e2) if hold else pd.Series(dtype=float)
            hold = {x: v * g[x] for x, v in hold.items()}
            v1 = sum(hold.values()) + c
            rows.append(dict(sig=sig, entry=dates[e1], exit=dates[e2], ret=v1 / v0 - 1, bench=growth(rk["id"], e1, e2).mean() - 1,
                             buys=len(fresh), sells=len(sold) if len(rows) else 0, n=len(hold), held=list(hold)))
        df = pd.DataFrame(rows)
        df["ex"] = df["ret"] - df["bench"]
        return df

    def hold_months(df):
        runs, cur = [], {}
        for held in df["held"]:
            s = set(held)
            for x in list(cur):
                if x not in s:
                    runs.append(cur.pop(x))
            for x in s:
                cur[x] = cur.get(x, 0) + 1
        runs += list(cur.values())
        return float(np.mean(runs)) if runs else np.nan

    def summary(df):
        x, rr, b = df["ex"].to_numpy(), df["ret"].to_numpy(), df["bench"].to_numpy()
        yrs = df.groupby(df["sig"].dt.year)["ex"].apply(lambda s: np.prod(1 + s) - 1)
        n = len(df)
        return dict(ann=x.mean() * 12, t=nw_t(x), exdd=dd(x), cagr=np.prod(1 + rr) ** (12 / n) - 1,
                    bcagr=np.prod(1 + b) ** (12 / n) - 1, bdd=dd(rr), buys=df["buys"].mean(), names=df["n"].mean(),
                    hold=hold_months(df), up=int((yrs > 0).sum()), years=len(yrs))

    runs = {v: simulate(**kw) for v, kw in VARIANTS.items()}
    print(f"books simulated [{time.time() - t0:.0f}s]", flush=True)
    allm = pd.concat([d.drop(columns=["held"]).assign(variant=v) for v, d in runs.items()])
    allm.to_csv(os.path.join(OUT, "q2_months.csv"), index=False)

    design = {v: d[d["exit"] <= CUT] for v, d in runs.items()}
    second = {v: d[d["entry"] > CUT] for v, d in runs.items()}

    def diff(v, part):
        a = part["A"].set_index("sig")["ex"]
        b = part[v].set_index("sig")["ex"]
        return (b - a).dropna()

    choose = {v: diff(v, design) for v in ("B1", "B2", "C1")}
    ct = {v: (d.mean() * 12, nw_t(d)) for v, d in choose.items()}
    pos = {v: s for v, s in ct.items() if s[0] > 0}
    chosen = max(pos, key=lambda v: pos[v][1]) if pos else None

    L = ["# v28 · results", "", "Data: v26's (NSE archive 2006-26, splits joined). Excess = over the equal-weight U500. "
         "Book figures net of 0.40% on every rupee bought or sold.", "",
         "## Q1 · inside the top fifth: strong trend tape against not strong (gross, per month)", "",
         "| Cut | Period | Months | Strong / month | Not strong / month | Strong excess / yr | Not strong excess / yr | Difference / yr | t |",
         "|---|---|---|---|---|---|---|---|---|"]
    q1res = {}
    for cut in (1.0, 1.785):
        for pn, pm in (("2007-16", q1["exit"] <= CUT), ("2017-26", q1["entry"] > CUT)):
            d = q1[pm]
            dif = (d[f"strong_{cut}"] - d[f"not_{cut}"]).dropna()
            q1res[(cut, pn)] = (dif.mean() * 12, nw_t(dif))
            L.append(f"| {cut} | {pn} | {len(dif)} | {d[f'n_strong_{cut}'].mean():.0f} | {d[f'n_not_{cut}'].mean():.0f} | "
                     f"{d[f'strong_{cut}'].mean() * 12:+.1%} | {d[f'not_{cut}'].mean() * 12:+.1%} | {dif.mean() * 12:+.1%} | {nw_t(dif):.2f} |")
    sep = q1res[(1.0, "2007-16")][0] > 0 and q1res[(1.0, "2017-26")][0] > 0 and q1res[(1.0, "2017-26")][1] >= 2.0
    L += ["", f"**Q1 at the cut of 1: {'separates' if sep else 'does not separate'}** "
              "(positive in both decades, t ≥ 2.0 in 2017-26).", ""]

    def table(part, title):
        out = [f"### {title}", "",
               "| Variant | Excess / yr | t | Worst (excess) | Book / yr | U500 / yr | Book worst | Buys / month | Names held | Months held | Years up |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for v, d in part.items():
            s = summary(d)
            out.append(f"| {v} | {s['ann']:+.1%} | {s['t']:.2f} | {s['exdd']:.0%} | {s['cagr']:+.1%} | {s['bcagr']:+.1%} | {s['bdd']:.0%} | "
                       f"{s['buys']:.1f} | {s['names']:.1f} | {s['hold']:.1f} | {s['up']}/{s['years']} |")
        return out

    L += ["## Q2 · the 20-name book and its variants", ""]
    L += table(design, "Books entered 2007-16 (design)") + [""]
    L += ["| Variant − A, 2007-16 | Difference / yr | t |", "|---|---|---|"]
    L += [f"| {v} | {m:+.1%} | {t:.2f} |" for v, (m, t) in ct.items()]
    L += ["", f"**Chosen on 2007-16: {chosen or 'none (no variant beat A)'}.**", ""]
    L += table(second, "Books entered 2017-26 (one look at the chosen; all shown)") + [""]
    verdict = "the book stays as it is (nothing chosen)"
    if chosen:
        d2 = diff(chosen, second)
        h1, h2 = d2[d2.index.year <= 2021], d2[d2.index.year >= 2022]
        s2 = second[chosen]
        x1, x2 = s2[s2["sig"].dt.year <= 2021]["ex"], s2[s2["sig"].dt.year >= 2022]["ex"]
        b1 = d2.mean() > 0 and nw_t(d2) >= 2.0 and h1.sum() > 0 and h2.sum() > 0
        b2 = nw_t(s2["ex"]) >= 2.0 and np.prod(1 + x1) > 1 and np.prod(1 + x2) > 1
        L += ["| 2017-26, the chosen | Difference / yr | t | 2017-21 | 2022-26 |", "|---|---|---|---|---|",
              f"| {chosen} − A | {d2.mean() * 12:+.1%} | {nw_t(d2):.2f} | {h1.sum():+.1%} | {h2.sum():+.1%} |", "",
              f"Bar 1 (beats A: t ≥ 2.0, positive in both halves): **{'pass' if b1 else 'fail'}**  ",
              f"Bar 2 (passes the book's own bar): **{'pass' if b2 else 'fail'}** "
              f"(t {nw_t(s2['ex']):.2f}; 2017-21 {np.prod(1 + x1) - 1:+.1%}, 2022-26 {np.prod(1 + x2) - 1:+.1%})", ""]
        verdict = f"{chosen} ships" if (b1 and b2) else f"{chosen} does not ship"
    for v in ("B1", "B2", "C1"):
        d = diff(v, second)
        L.append(f"- {v} − A on 2017-26 (information): {d.mean() * 12:+.1%} a year, t {nw_t(d):.2f}")
    y08 = {v: float(np.prod(1 + d[d["sig"].dt.year == 2008]["ret"]) - 1) for v, d in runs.items()}
    L += ["", "2008, the book's own return: " + " · ".join(f"{v} {x:+.0%}" for v, x in y08.items()), "",
          f"**Verdict: {verdict}.**"]
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "results.md"), "w").write(txt)
    print(txt)
    print(f"done [{time.time() - t0:.0f}s]")
