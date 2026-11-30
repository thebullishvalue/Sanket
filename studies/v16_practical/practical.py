"""v16 - the practical book: N names, sold only when their rank falls past K, as PROTOCOL.md fixes it.

    SANKET_STORE=<dir> python3 studies/v16_practical/practical.py

Rankings: ranks.Engine on the full 2006–2026 panel (the study's arithmetic). The variant is chosen from the 2007–2016
table by the protocol's rule, in code, before the 2017–2026 numbers are computed. Writes out/design.md, out/second.md
and out/chosen_months.parquet (the chosen book's month-by-month record, for the app).
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import ranks as RK                     # noqa: E402

STORE = os.environ.get("SANKET_STORE", os.path.expanduser("~/.sanket_store"))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
CUT = pd.Timestamp("2016-12-31")
COST = 0.004
VARIANTS = [(n, k) for n in (10, 15, 20, 30) for k in (n, 2 * n, 100)]

load = lambda n: pd.read_parquet(os.path.join(STORE, f"panel_{n}.parquet"))
R, V, CL = load("ret"), load("value"), load("close")
names = pd.read_parquet(os.path.join(STORE, "panel_names.parquet"))["symbol"]
V, CL = V.reindex(columns=R.columns), CL.reindex(columns=R.columns)
E = RK.Engine(RK.Panel(R.index, R.columns, R.to_numpy(np.float64), V.to_numpy(np.float64), CL.to_numpy(np.float64),
                       np.zeros(R.shape[1]), names.reindex(R.columns).fillna(pd.Series(R.columns, index=R.columns))),
              from_listing=True)
books = E.books()
col = {c: j for j, c in enumerate(E.P.ids)}
dates = E.P.dates
# the months: signal k, traded at e_k = i_k + 1, held to e_{k+1}
months = [(b["sig"], b["i"] + 1, books[k + 1]["i"] + 1, b["rank"]) for k, b in enumerate(books[:-1]) if books[k + 1]["i"] + 1 < len(dates)]


def growth(ids, e1, e2):
    j = np.array([col[i] for i in ids])
    return pd.Series(np.exp(E.C[e2, j] - E.C[e1, j]), index=list(ids))


def simulate(N, K, state=None):
    hold, rows, since = {}, [], {}      # id -> value; id -> the signal it was bought on
    for sig, e1, e2, rk in months:
        rk = rk.dropna(subset=["score"])
        rank = rk.set_index("id")["rank"]
        v0 = sum(hold.values()) if hold else 1.0
        sold = {i: v for i, v in hold.items() if not (rank.get(i, np.inf) <= K)}
        keep = {i: v for i, v in hold.items() if i not in sold}
        need = N - len(keep)
        fresh = [i for i in rank.sort_values().index if i not in keep][:need]
        cash = sum(sold.values()) if hold else 1.0
        cost = COST * (sum(sold.values()) if hold else 0.0)
        cash -= cost
        buy_cost = COST * cash if fresh else 0.0
        cash -= buy_cost
        new = {i: cash / len(fresh) for i in fresh} if fresh else {}
        if not fresh and cash > 0 and keep:             # nothing to buy: proceeds stay invested pro rata
            tot = sum(keep.values())
            keep = {i: v + cash * v / tot for i, v in keep.items()}
        hold = {**keep, **new}
        since = {**{i: since[i] for i in keep}, **{i: sig for i in new}}
        g = growth(hold.keys(), e1, e2)
        hold = {i: v * g[i] for i, v in hold.items()}
        v1 = sum(hold.values())
        bench = growth(rk["id"], e1, e2).mean() - 1
        rows.append(dict(sig=sig, entry=dates[e1], exit=dates[e2], ret=v1 / v0 - 1, bench=bench, buys=len(fresh),
                         sells=len(sold) if len(rows) else 0, n=len(hold), held=list(hold)))
    df = pd.DataFrame(rows)
    df["ex"] = df["ret"] - df["bench"]
    if state is not None:
        state.update(hold=hold, since=since)
    return df


def nw_t(x, lags=3):
    x = np.asarray(x, float); n, mu = len(x), x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(s / n)


def dd(r):
    c = np.cumprod(1 + np.asarray(r))
    return float((c / np.maximum.accumulate(c) - 1).min())


def hold_months(df):
    """Average months a name stays, from the month-by-month holdings."""
    runs, cur = [], {}
    for held in df["held"]:
        s = set(held)
        for i in list(cur):
            if i not in s:
                runs.append(cur.pop(i))
        for i in s:
            cur[i] = cur.get(i, 0) + 1
    runs += list(cur.values())
    return float(np.mean(runs)) if runs else np.nan


def summary(df):
    x, r, b = df["ex"].to_numpy(), df["ret"].to_numpy(), df["bench"].to_numpy()
    yrs = df.groupby(df["sig"].dt.year)["ex"].apply(lambda s: np.prod(1 + s) - 1)
    n = len(df)
    return dict(ann=x.mean() * 12, t=nw_t(x), sh=x.mean() / x.std(ddof=1) * np.sqrt(12), exdd=dd(x),
                cagr=np.prod(1 + r) ** (12 / n) - 1, bcagr=np.prod(1 + b) ** (12 / n) - 1, bdd=dd(r), buys=df["buys"].mean(),
                hold=hold_months(df), up=int((yrs > 0).sum()), years=len(yrs))


def table(res, title):
    L = [f"# {title}", "", "Net of 0.40% on every rupee bought or sold. Excess = the book's monthly return minus the equal-weight U500's.", "",
         "| N | K | Excess / yr | t | Sharpe (excess) | Worst (excess) | Book / yr | U500 / yr | Book worst | Buys / month | Months held | Years up |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (n, k), s in res.items():
        L.append(f"| {n} | {k} | {s['ann']:+.1%} | {s['t']:.2f} | {s['sh']:.2f} | {s['exdd']:.0%} | {s['cagr']:+.1%} | {s['bcagr']:+.1%} | "
                 f"{s['bdd']:.0%} | {s['buys']:.1f} | {s['hold']:.1f} | {s['up']}/{s['years']} |")
    return "\n".join(L)


STATE = {}
runs = {v: simulate(*v, state=STATE if v == (20, 100) else None) for v in VARIANTS}
design = {v: summary(df[df["exit"] <= CUT]) for v, df in runs.items()}
txt = table(design, "v16 · design, books entered 2007 – 2016")
# the protocol's choice, from the design table only
best_t = max(s["t"] for s in design.values())
near = [v for v, s in design.items() if s["t"] >= best_t - 0.1]
chosen = min(near, key=lambda v: (design[v]["buys"], -design[v]["t"]))
txt += f"\n\n**Chosen (highest t; within 0.1 of it, fewest buys a month): N = {chosen[0]}, K = {chosen[1]}.**\n"
print(txt)
open(os.path.join(OUT, "design.md"), "w").write(txt + "\n")

second = {v: summary(df[df["entry"] > CUT]) for v, df in runs.items()}
txt2 = table(second, "v16 · second look, books entered 2017 – 2026")
df = runs[chosen]
s2 = df[df["entry"] > CUT]
h1 = np.prod(1 + s2[s2["sig"].dt.year <= 2021]["ex"]) - 1
h2 = np.prod(1 + s2[s2["sig"].dt.year >= 2022]["ex"]) - 1
ok = second[chosen]["t"] >= 2.0 and h1 > 0 and h2 > 0
yrs = s2.groupby(s2["sig"].dt.year)["ex"].apply(lambda s: np.prod(1 + s) - 1)
txt2 += (f"\n\n## The chosen book: N = {chosen[0]}, K = {chosen[1]}\n\n"
         f"t {second[chosen]['t']:.2f} · 2017–21 {h1:+.1%} · 2022–26 {h2:+.1%} → **{'SHIPS' if ok else 'DOES NOT SHIP'}** "
         f"(PROTOCOL.md: t ≥ 2.0 and positive in both halves)\n\n"
         "| " + " | ".join(str(y) for y in yrs.index) + " |\n|" + "---|" * len(yrs) + "\n| " + " | ".join(f"{v:+.1%}" for v in yrs) + " |\n")
print(txt2)
open(os.path.join(OUT, "second.md"), "w").write(txt2 + "\n")
out = runs[chosen].drop(columns=["held"]).assign(period=lambda d: np.where(d["entry"] > CUT, "second look", np.where(d["exit"] <= CUT, "design", "boundary")))
out.to_parquet(os.path.join(OUT, "chosen_months.parquet"), index=False)

# the chosen book, carried to the app: its holdings after the last month the data completes, and its record
if chosen == (20, 100):
    last = runs[chosen].iloc[-1]
    st_ = pd.DataFrame({"id": list(STATE["hold"]), "value": list(STATE["hold"].values()),
                        "since": [STATE["since"][i] for i in STATE["hold"]]})
    st_["last_sig"], st_["as_of"] = last["sig"], last["exit"]
    data = os.path.join(ROOT, "data", "ranks")
    st_.to_parquet(os.path.join(data, "book20_state.parquet"), index=False)
    out.to_parquet(os.path.join(data, "book20_record.parquet"), index=False)
    print(f"app state: {len(st_)} names after the book ranked {last['sig']:%d %b %Y}, valued to {last['exit']:%d %b %Y}")
