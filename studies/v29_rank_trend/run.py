"""v29 - ranking the top 500 on momentum and the trend tape together, as PROTOCOL.md fixed it.

    SANKET_STORE=<v26 store> python3 studies/v28_book_trend/run.py      # once: the trend tape (cached in the store)
    SANKET_STORE=<v26 store> python3 studies/v29_rank_trend/run.py      # -> out/results.md, out/*.csv

v26's data, v28's tape; ranks.Engine's U500, momentum 6-1 and residual momentum. The broad book as
Engine.live_record measures it; the 20-name book as v16's practical.py simulates it.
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
COST, N, K = 0.004, 20, 100
RANKINGS = ("R0", "R3", "R2")


def nw_t(x, lags=3):
    x = np.asarray(x, float); n, mu = len(x), x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(s / n)


def dd(r):
    c = np.cumprod(1 + np.asarray(r))
    return float((c / np.maximum.accumulate(c) - 1).min())


def score(df, which):
    """The ranking's score, top-fifth flag and rank, as ranks.Engine.rank makes them from its score."""
    if which == "R0":
        s = df[["mom61", "resmom"]].rank(pct=True).mean(axis=1)
    elif which == "R3":
        s = df[["mom61", "resmom", "tape"]].rank(pct=True).mean(axis=1)
    else:
        r0 = df[["mom61", "resmom"]].rank(pct=True).mean(axis=1)
        s = pd.concat([r0.rank(pct=True), df["tape"].rank(pct=True)], axis=1).mean(axis=1)
    out = pd.DataFrame({"id": df["id"], "score": s})
    out["pct"] = s.rank(pct=True)
    out["book"] = s.notna() & (out["pct"] > 1 - RK.TOP)
    out["rank"] = s.rank(ascending=False, method="first")
    return out


if __name__ == "__main__":
    t0 = time.time()
    R, dates, r = V.R, V.dates, V.r
    names = V.load("names")["symbol"]
    P = RK.Panel(dates, R.columns, r, V.join(V.load("value"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 V.join(V.load("close"), V.LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 np.zeros(len(R.columns)), names.reindex(R.columns).fillna(pd.Series(R.columns, index=R.columns)))
    E = RK.Engine(P, from_listing=True)
    T = len(dates)
    TR = np.load(os.path.join(V.STORE, "v28_trend.npy"))
    assert TR.shape == (T, len(R.columns))
    col = {c: j for j, c in enumerate(E.P.ids)}
    books = E.books()
    months = []
    for k, b in enumerate(books[:-1]):
        e2 = books[k + 1]["i"] + 1
        if e2 >= T:
            continue
        df = b["rank"].copy()
        df["tape"] = TR[b["i"], [col[x] for x in df["id"]]].astype(float)
        rk = {w: score(df, w) for w in RANKINGS}
        assert (rk["R0"]["book"].to_numpy() == df["book"].to_numpy()).all()          # R0 is the app's ranking
        months.append((b["sig"], b["i"], b["i"] + 1, e2, df["id"].tolist(), rk))
    print(f"{len(months)} months ranked [{time.time() - t0:.0f}s]", flush=True)

    def growth(ids, e1, e2):
        j = np.array([col[i] for i in ids])
        return pd.Series(np.exp(E.C[e2, j] - E.C[e1, j]), index=list(ids))

    # the broad book: Engine.live_record's arithmetic, for each ranking
    def broad(w):
        rows, prev = [], set()
        for sig, i, e1, e2, ids, rk in months:
            h = growth(ids, e1, e2) - 1
            x = rk[w]
            top = set(x.loc[x["book"], "id"])
            traded = (len(top - prev) + len(prev - top)) / max(len(top), 1) if prev else 1.0
            prev = top
            bench, gross = h.mean(), h.reindex(list(top)).mean()
            rows.append(dict(sig=sig, entry=dates[e1], exit=dates[e2], ret=gross - COST * traded, bench=bench,
                             ex=gross - COST * traded - bench, traded=traded, n=len(top), top=sorted(top)))
        return pd.DataFrame(rows)

    # the 20-name book: v16's practical.py, the ranking swapped
    def book20(w):
        hold, rows = {}, []
        for sig, i, e1, e2, ids, rk in months:
            x = rk[w].dropna(subset=["score"])
            rank = x.set_index("id")["rank"]
            v0 = sum(hold.values()) if hold else 1.0
            sold = {s: v for s, v in hold.items() if not (rank.get(s, np.inf) <= K)}
            keep = {s: v for s, v in hold.items() if s not in sold}
            fresh = [s for s in rank.sort_values().index if s not in keep][:N - len(keep)]
            cash = sum(sold.values()) if hold else 1.0
            cash -= COST * (sum(sold.values()) if hold else 0.0)
            if fresh:
                cash -= COST * cash
            new = {s: cash / len(fresh) for s in fresh} if fresh else {}
            if not fresh and cash > 0 and keep:
                tot = sum(keep.values())
                keep = {s: v + cash * v / tot for s, v in keep.items()}
            hold = {**keep, **new}
            g = growth(hold.keys(), e1, e2)
            hold = {s: v * g[s] for s, v in hold.items()}
            v1 = sum(hold.values())
            rows.append(dict(sig=sig, entry=dates[e1], exit=dates[e2], ret=v1 / v0 - 1, bench=growth(ids, e1, e2).mean() - 1,
                             buys=len(fresh), sells=len(sold) if len(rows) else 0, n=len(hold), held=sorted(hold)))
        df = pd.DataFrame(rows)
        df["ex"] = df["ret"] - df["bench"]
        return df

    B = {w: broad(w) for w in RANKINGS}
    S = {w: book20(w) for w in RANKINGS}
    print(f"books simulated [{time.time() - t0:.0f}s]", flush=True)
    pd.concat([d.drop(columns=["top"]).assign(ranking=w) for w, d in B.items()]).to_csv(os.path.join(OUT, "broad_months.csv"), index=False)
    pd.concat([d.drop(columns=["held"]).assign(ranking=w) for w, d in S.items()]).to_csv(os.path.join(OUT, "book20_months.csv"), index=False)

    design = lambda d: d[d["exit"] <= CUT]
    second = lambda d: d[d["entry"] > CUT]

    def diff(D, w, part):
        a, b = part(D["R0"]).set_index("sig")["ex"], part(D[w]).set_index("sig")["ex"]
        return (b - a).dropna()

    def summ(d, buys=False):
        x = d["ex"].to_numpy()
        yrs = d.groupby(d["sig"].dt.year)["ex"].apply(lambda s: np.prod(1 + s) - 1)
        n = len(d)
        out = dict(ann=x.mean() * 12, t=nw_t(x), exdd=dd(x), cagr=np.prod(1 + d["ret"]) ** (12 / n) - 1,
                   bdd=dd(d["ret"]), up=f"{int((yrs > 0).sum())}/{len(yrs)}")
        out["turn"] = d["buys"].mean() if buys else d["traded"].mean()
        return out

    def table(D, part, buys):
        L = ["| Ranking | Excess / yr | t | Worst (excess) | Book / yr | Book worst | " + ("Buys / month" if buys else "Turnover / month") + " | Years up |",
             "|---|---|---|---|---|---|---|---|"]
        for w in RANKINGS:
            s = summ(part(D[w]), buys)
            L.append(f"| {w} | {s['ann']:+.1%} | {s['t']:.2f} | {s['exdd']:.0%} | {s['cagr']:+.1%} | {s['bdd']:.0%} | "
                     + (f"{s['turn']:.1f}" if buys else f"{s['turn']:.0%}") + f" | {s['up']} |")
        return L

    ch = {w: diff(B, w, design) for w in ("R3", "R2")}
    ct = {w: (d.mean() * 12, nw_t(d)) for w, d in ch.items()}
    pos = {w: s for w, s in ct.items() if s[0] > 0}
    chosen = max(pos, key=lambda w: pos[w][1]) if pos else None

    over = {}
    for w in ("R3", "R2"):
        o = [len(set(a) & set(b)) / max(len(a), 1) for a, b in zip(B["R0"]["top"], B[w]["top"])]
        over[w] = float(np.mean(o))

    L = ["# v29 · results", "", "Data: v26's (NSE archive 2006-26, splits joined); the tape from v28's run. Excess = over the "
         "equal-weight U500, net of 0.40% on every rupee bought or sold.", "",
         f"Top fifth shared with R0, on average: R3 {over['R3']:.0%} · R2 {over['R2']:.0%}", "",
         "## The broad book (the top fifth, re-formed monthly)", "", "### Books entered 2007-16 (design)", ""]
    L += table(B, design, False)
    L += ["", "| Broad − R0, 2007-16 | Difference / yr | t |", "|---|---|---|"]
    L += [f"| {w} | {m:+.1%} | {t:.2f} |" for w, (m, t) in ct.items()]
    L += ["", f"**Chosen on 2007-16: {chosen or 'none (neither beat R0)'}.**", "", "### Books entered 2017-26", ""]
    L += table(B, second, False)
    L += ["", "## The 20-name book (v16's rule, the ranking swapped)", "", "### Books entered 2007-16", ""]
    L += table(S, design, True)
    L += ["", "### Books entered 2017-26", ""]
    L += table(S, second, True)
    L += [""]
    for w in ("R3", "R2"):
        for nm, D in (("broad", B), ("20 names", S)):
            d = diff(D, w, second)
            L.append(f"- {w} − R0, {nm}, 2017-26 (information): {d.mean() * 12:+.1%} a year, t {nw_t(d):.2f}")
    y08 = {(nm, w): float(np.prod(1 + D[w][D[w]["sig"].dt.year == 2008]["ret"]) - 1) for nm, D in (("broad", B), ("20", S)) for w in RANKINGS}
    L += ["", "2008, the book's own return: " + " · ".join(f"{nm} {w} {x:+.0%}" for (nm, w), x in y08.items()), ""]

    verdict = "nothing changes (no ranking chosen)"
    if chosen:
        d = diff(B, chosen, second)
        h1, h2 = d[d.index.year <= 2021], d[d.index.year >= 2022]
        p1 = d.mean() > 0 and nw_t(d) >= 2.0 and h1.sum() > 0 and h2.sum() > 0
        s2 = second(S[chosen])
        x1, x2 = s2[s2["sig"].dt.year <= 2021]["ex"], s2[s2["sig"].dt.year >= 2022]["ex"]
        d20 = diff(S, chosen, second)
        p2 = nw_t(s2["ex"]) >= 2.0 and np.prod(1 + x1) > 1 and np.prod(1 + x2) > 1 and d20.mean() > 0
        L += ["## The bar (the chosen ranking, 2017-26)", "",
              f"1. Broad, {chosen} − R0: {d.mean() * 12:+.1%} a year, t {nw_t(d):.2f}; 2017-21 {h1.sum():+.1%}, 2022-26 {h2.sum():+.1%} "
              f"→ **{'pass' if p1 else 'fail'}**",
              f"2. 20 names on {chosen}: t {nw_t(s2['ex']):.2f}; 2017-21 {np.prod(1 + x1) - 1:+.1%}, 2022-26 {np.prod(1 + x2) - 1:+.1%}; "
              f"over the R0 book {d20.mean() * 12:+.1%} a year → **{'pass' if p2 else 'fail'}**", ""]
        verdict = ("both parts pass: the ranking changes" if p1 and p2 else
                   "part 1 passes, part 2 fails: recorded, the app stays on R0" if p1 else "part 1 fails: nothing changes")
    L += [f"**Verdict: {verdict}.**"]
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "results.md"), "w").write(txt)
    print(txt)
    print(f"done [{time.time() - t0:.0f}s]")
