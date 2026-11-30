"""v17 - parts A, B and C of PROTOCOL.md, verdicts in code.

    SANKET_STORE=<dir> VAAYDO_DATA=<dir> python3 studies/v17_fno/run.py <Vaaydo checkout> <Indicator checkout>
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
VA, IND = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, ROOT)
import ranks as RK                                            # noqa: E402
sys.path.insert(0, os.path.join(IND, "terminal"))
from engine import anumaan as AN                              # noqa: E402

STORE, OUT = os.environ["SANKET_STORE"], os.path.join(HERE, "out")
CUT = pd.Timestamp("2016-12-31")
COST = 0.004
N = 20

load = lambda n: pd.read_parquet(os.path.join(STORE, f"panel_{n}.parquet"))
R, V, CL = load("ret"), load("value"), load("close")
names = pd.read_parquet(os.path.join(STORE, "panel_names.parquet"))["symbol"]
V, CL = V.reindex(columns=R.columns), CL.reindex(columns=R.columns)
P = RK.Panel(R.index, R.columns, R.to_numpy(np.float64), V.to_numpy(np.float64), CL.to_numpy(np.float64),
             np.zeros(R.shape[1]), names.reindex(R.columns).fillna(pd.Series(R.columns, index=R.columns)))
fm = pd.read_parquet(os.path.join(STORE, "fno_members.parquet"))
fm["date"] = pd.to_datetime(fm["date"])
FNO = {d: set(g["id"]) for d, g in fm.groupby("date")}
E5 = RK.Engine(P, from_listing=True)
EF = RK.Engine(P, from_listing=True, universe=FNO)


def months(E):
    bk = E.books()
    return [(b["sig"], b["i"], b["i"] + 1, bk[k + 1]["i"] + 1, b["rank"]) for k, b in enumerate(bk[:-1]) if bk[k + 1]["i"] + 1 < len(E.P.dates)]


def growth(E, ids, e1, e2):
    j = E.P.ids.get_indexer(list(ids))
    return pd.Series(np.exp(E.C[e2, j] - E.C[e1, j]), index=list(ids))


def book(E, K=None, score=None, start=None, end=None):
    """v16's rule. K: None = the top fifth of the month's universe. score: optional (sig -> Series id -> score) replacing
    the ranking. Returns month rows: ret (book, net), bench (equal-weight universe)."""
    hold, rows = {}, []
    for sig, i, e1, e2, rk in months(E):
        if (start is not None and sig < start) or (end is not None and sig > end):
            continue
        rk = rk.dropna(subset=["score"])
        if score is not None:
            sc = score(sig, rk)
            rk = rk.assign(score=sc.reindex(rk["id"]).to_numpy()).dropna(subset=["score"])
            rk["rank"] = rk["score"].rank(ascending=False, method="first")
        rank = rk.set_index("id")["rank"]
        k = K if K is not None else int(round(0.2 * len(rk)))
        v0 = sum(hold.values()) if hold else 1.0
        sold = {x: v for x, v in hold.items() if not (rank.get(x, np.inf) <= k)}
        keep = {x: v for x, v in hold.items() if x not in sold}
        fresh = [x for x in rank.sort_values().index if x not in keep][: N - len(keep)]
        cash = (sum(sold.values()) * (1 - COST)) if hold else 1.0
        cash *= (1 - COST) if fresh else 1.0
        if not fresh and keep and cash > 0:
            tot = sum(keep.values()); keep = {x: v + cash * v / tot for x, v in keep.items()}
        hold = {**keep, **({x: cash / len(fresh) for x in fresh} if fresh else {})}
        g = growth(E, hold, e1, e2)
        hold = {x: v * g[x] for x, v in hold.items()}
        rows.append(dict(sig=sig, i=i, entry=E.P.dates[e1], exit=E.P.dates[e2], ret=sum(hold.values()) / v0 - 1,
                         bench=growth(E, rk["id"], e1, e2).mean() - 1, buys=len(fresh)))
    df = pd.DataFrame(rows)
    df["ex"] = df["ret"] - df["bench"]
    return df


def broad(E):
    rec = E.live_record()
    rec["ex"] = rec["net"]
    return rec


def longshort(E):
    out, pl, ps = [], set(), set()
    for sig, i, e1, e2, rk in months(E):
        rk = rk.dropna(subset=["score"])
        q = rk["score"].rank(pct=True)
        L_, S_ = set(rk.loc[q > 0.8, "id"]), set(rk.loc[q <= 0.2, "id"])
        tl = (len(L_ ^ pl) / max(len(L_), 1)) if pl else 1.0
        ts = (len(S_ ^ ps) / max(len(S_), 1)) if ps else 1.0
        pl, ps = L_, S_
        g = growth(E, rk["id"], e1, e2) - 1
        gross = g.reindex(list(L_)).mean() - g.reindex(list(S_)).mean()
        out.append(dict(sig=sig, gross=gross, ex=gross - COST * (tl + ts)))
    return pd.DataFrame(out)


def nw_t(x, lags=3):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n, mu = len(x), x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(s / n)


def dd(r):
    c = np.cumprod(1 + np.asarray(r)); return float((c / np.maximum.accumulate(c) - 1).min())


def summ(df, col="ex"):
    x = df[col].to_numpy()
    out = dict(ann=x.mean() * 12, t=nw_t(x), n=len(x))
    if "ret" in df:
        r = df["ret"].to_numpy()
        out.update(cagr=np.prod(1 + r) ** (12 / len(r)) - 1, sharpe=r.mean() / r.std(ddof=1) * np.sqrt(12), dd=dd(r))
    yrs = df.groupby(pd.to_datetime(df["sig"]).dt.year)[col].apply(lambda s: np.prod(1 + s) - 1)
    out.update(up=int((yrs > 0).sum()), years=len(yrs))
    return out


def halves(df):
    s = df[df["sig"] > CUT]
    a = np.prod(1 + s[s["sig"].dt.year <= 2021]["ex"]) - 1
    b = np.prod(1 + s[s["sig"].dt.year >= 2022]["ex"]) - 1
    return a, b


L = []
P_ = lambda df: (df[df["exit"] <= CUT] if "exit" in df else df[df["sig"] < CUT], df[df["sig"] > CUT])

# ── A ──
a1, u5 = book(EF), book(E5, K=100)
L += ["# v17 · results", "", "## A · the F&O universe", "",
      f"F&O members a month (ranked): median {int(np.median([len(m[4].dropna(subset=['score'])) for m in months(EF)]))}.", "",
      "| Book | Period | Excess / yr over its universe | t | Book / yr | Universe / yr | Sharpe (book) | Worst (book) | Buys / month | Years up |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for nm, df in (("F&O · 20 names (A1)", a1), ("U500 · 20 names (v16)", u5)):
    for per, g in zip(("2007–16", "2017–26"), P_(df)):
        s = summ(g); bc = np.prod(1 + g["bench"]) ** (12 / len(g)) - 1
        L.append(f"| {nm} | {per} | {s['ann']:+.1%} | {s['t']:.2f} | {s['cagr']:+.1%} | {bc:+.1%} | {s['sharpe']:.2f} | {s['dd']:.0%} | "
                 f"{g['buys'].mean():.1f} | {s['up']}/{s['years']} |")
h1, h2 = halves(a1)
tA = summ(P_(a1)[1])["t"]
passA = tA >= 2.0 and h1 > 0 and h2 > 0
L += ["", f"**A1:** t {tA:.2f} on 2017–26 · 2017–21 {h1:+.1%} · 2022–26 {h2:+.1%} → **{'PASS' if passA else 'FAIL'}**", "",
      "A2 (information): | Book | Period | Excess / yr | t |", "|---|---|---|---|"]
for nm, df in (("F&O broad (top fifth, monthly)", broad(EF)), ("F&O long-short (net)", longshort(EF)),
               ("U500 broad", broad(E5)), ("U500 long-short (net)", longshort(E5))):
    for per, g in zip(("2007–16", "2017–26"), (df[df["sig"] < CUT], df[df["sig"] > CUT])):
        s = summ(g); L.append(f"| {nm} | {per} | {s['ann']:+.1%} | {s['t']:.2f} |")

# ── B ── the dial on the market index of each universe
def dial(E):
    idx = np.cumprod(1 + np.nan_to_num(E.mkt, nan=0.0))
    o = np.r_[idx[0], idx[:-1]]
    d = pd.DataFrame({"open": o, "high": np.maximum(o, idx), "low": np.minimum(o, idx), "close": idx, "volume": 0.0},
                     index=E.P.dates)
    first = np.argmax(np.isfinite(E.mkt))
    d = d.iloc[first:]
    e = AN.run(d, AN.Inputs())
    return pd.Series(e["series"]["E"], index=d.index[-len(e["series"]["E"]):])


def with_dial(df, Ex, E):
    x = Ex.reindex(E.P.dates[df["i"].to_numpy()]).fillna(1.0).clip(0, 1).to_numpy()
    prev = np.r_[x[0], x[:-1]]
    out = df.copy()
    out["ret"] = x * df["ret"] - COST * np.abs(x - prev)
    out["ex"] = out["ret"] - out["bench"]
    out["dial"] = x
    return out


L += ["", "## B · Anumaan's exposure dial on the book", "",
      "| Book | Period | Book / yr | Sharpe | Worst | with dial: Book / yr | Sharpe | Worst | mean dial |", "|---|---|---|---|---|---|---|---|---|"]
verdictB = {}
for nm, df, E in (("U500 · 20 names", u5, E5),) + ((("F&O · 20 names", a1, EF),) if passA else ()):
    dd_ = with_dial(df, dial(E), E)
    ok = True
    for per, g0, g1 in zip(("2007–16", "2017–26"), P_(df), P_(dd_)):
        s0, s1 = summ(g0), summ(g1)
        ok &= (s1["sharpe"] > s0["sharpe"]) and (s1["dd"] > s0["dd"])
        L.append(f"| {nm} | {per} | {s0['cagr']:+.1%} | {s0['sharpe']:.2f} | {s0['dd']:.0%} | {s1['cagr']:+.1%} | {s1['sharpe']:.2f} | "
                 f"{s1['dd']:.0%} | {g1['dial'].mean():.0%} |")
    verdictB[nm] = ok
L += ["", "**B1:** " + " · ".join(f"{k} → **{'PASS' if v else 'FAIL'}**" for k, v in verdictB.items())]

# ── C ── VAAYDO's option score in F&O, Jul 2019 – Nov 2026
sys.path.insert(0, VA)
from vaaydo import signal as SG                               # noqa: E402
fe = pd.read_parquet(os.path.join(os.environ["VAAYDO_DATA"], "panels", "features_legacy.parquet"))
fe["date"] = pd.to_datetime(fe["date"])
oi = pd.read_parquet(os.path.join(VA, "data", "opi_inputs.parquet")); oi["date"] = pd.to_datetime(oi["date"])
inputs = pd.concat([fe[["date", "symbol", *SG.INPUTS]], oi[["date", "symbol", *SG.INPUTS]]]).drop_duplicates(["date", "symbol"], keep="last")
inputs = inputs[~inputs["symbol"].isin(SG.INDICES)]
sc = SG.scores(inputs)
sym2id = fm.groupby("symbol")["id"].last()


def opi_at(sig, rk):
    day = sc[sc["date"] <= sig]
    day = day[day["date"] == day["date"].max()]
    o = day.assign(id=day["symbol"].map(sym2id)).dropna(subset=["id", "score"]).drop_duplicates("id").set_index("id")["score"]
    b = rk.set_index("id")["score"]
    return pd.concat([b.rank(pct=True), o.reindex(b.index).rank(pct=True)], axis=1).mean(axis=1)


start, end = pd.Timestamp("2019-07-01"), pd.Timestamp("2026-11-30")
c1 = book(EF, score=opi_at, start=start, end=end)
a1w = book(EF, start=start, end=end)
m = c1.set_index("sig")[["ex"]].join(a1w.set_index("sig")[["ex"]], lsuffix="_c", rsuffix="_a").dropna()
diff = m["ex_c"] - m["ex_a"]
d1 = diff[diff.index <= pd.Timestamp("2022-12-31")].mean() * 12
d2 = diff[diff.index > pd.Timestamp("2022-12-31")].mean() * 12
tC = nw_t(diff.to_numpy())
passC = d1 > 0 and d2 > 0 and tC >= 1.65
sa, scc = summ(a1w.assign(sig=a1w["sig"])), summ(c1)
L += ["", "## C · VAAYDO's option positioning in the F&O book (Jul 2019 – Nov 2026)", "",
      "| Book | Excess / yr | t | Book / yr | Worst |", "|---|---|---|---|---|",
      f"| F&O · momentum only | {sa['ann']:+.1%} | {sa['t']:.2f} | {sa['cagr']:+.1%} | {sa['dd']:.0%} |",
      f"| F&O · momentum + options | {scc['ann']:+.1%} | {scc['t']:.2f} | {scc['cagr']:+.1%} | {scc['dd']:.0%} |", "",
      f"**C1:** difference {diff.mean() * 12:+.1%} a year (t {tC:.2f}) · Jul 2019 – Dec 2022 {d1:+.1%} · 2023 – Nov 2026 {d2:+.1%} → "
      f"**{'PASS' if passC else 'FAIL'}**"]
txt = "\n".join(L)
print(txt)
open(os.path.join(OUT, "results.md"), "w").write(txt + "\n")
