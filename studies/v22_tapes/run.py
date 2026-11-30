"""v22 - PROTOCOL.md: 56 tape systems, chosen on the U500 2007-16, judged on the U500 2017-26 and on the next 500.

    SANKET_STORE=<dir> PYTHONPATH=<sanket> python3 studies/v22_tapes/run.py

Needs features.py's $SANKET_STORE/v22_feat.npz; reuses v18's simulator data and measures. Writes out/results.md and
out/systems.csv.
"""
import importlib.util, itertools, os, sys, time
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("v18", os.path.join(ROOT, "studies", "v18_exits", "run.py"))
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
from universe import Next500      # noqa: E402

STORE, OUT = X.STORE, os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
C, r, dates = X.C, X.r, X.dates
T_ = X.T
CUT, COST, RF, N, K = X.CUT, X.COST, X.RF, X.N, X.K

Z = np.load(os.path.join(STORE, "v22_feat.npz"), allow_pickle=True)
assert list(Z["cols"]) == list(X.E.P.ids)
RAW = {k: Z[k] for k in ("D_T", "W_T", "D_E", "D_ladX", "D_risk")}
LAST = {k: pd.DataFrame(v).ffill().to_numpy(np.float32) for k, v in RAW.items()}
traded = np.isfinite(r)
with np.errstate(invalid="ignore"):
    TNEG = traded & (RAW["D_T"] < 0)                 # the trend tape below 0 at a session's close

RANKINGS = {"T": ["D_T"], "weekly T": ["W_T"], "T + weekly T": ["D_T", "W_T"], "E": ["D_E"], "T + E": ["D_T", "D_E"],
            "T + ladX": ["D_T", "D_ladX"], "T + weekly T + E": ["D_T", "W_T", "D_E"]}
EXITS = ["band (rank > 100)", "T < 0 at month-end", "T < 0.5 at month-end", "T < 0 any day"]
BUYS = ["any", "risk tape not stressed"]


def months_of(E):
    """as v18's MONTHS: signal, entry, exit, the ranked universe (live composite), its order and the benchmark"""
    bk = E.books()
    col = {c: j for j, c in enumerate(E.P.ids)}
    out = []
    for k, b in enumerate(bk[:-1]):
        e2 = bk[k + 1]["i"] + 1
        if e2 >= T_:
            continue
        rk = b["rank"].dropna(subset=["score"])
        jj = np.array([col[x] for x in rk["id"]])
        order = jj[np.argsort(rk["rank"].to_numpy())]
        e1 = b["i"] + 1
        out.append(dict(i=b["i"], e1=e1, e2=e2, sig=b["sig"], univ=jj, order=order,
                        rank=dict(zip(order.tolist(), range(1, len(order) + 1))),
                        bench=float(np.exp(C[e2, jj] - C[e1, jj]).mean() - 1)))
    return out


def tape_order(m, keys):
    jj = m["univ"]
    f = pd.DataFrame({k: LAST[k][m["i"], jj] for k in keys}, index=jj).rank(pct=True)
    s = f.mean(axis=1, skipna=True).dropna().sort_values(ascending=False, kind="mergesort")
    o = s.index.to_numpy()
    return o, dict(zip(o.tolist(), range(1, len(o) + 1)))


def simulate(MON, ranking, exit_, buy, rf=RF, cost=COST):
    rfd = X.RF_D(rf)
    ev = {}
    for k, m in enumerate(MON):
        o, rk = (m["order"], m["rank"]) if ranking == "live" else tape_order(m, RANKINGS[ranking])
        ev[m["e1"]] = (k, m, o, rk, set(m["univ"].tolist()))
    T0, T1 = MON[0]["e1"], MON[-1]["e2"]
    pos, pend = {}, set()
    cash = 1.0
    trades, vpre, vpost = [], {}, np.full(T_, np.nan)

    def close_pos(j, t, why):
        nonlocal cash
        p = pos.pop(j)
        cash += p[0] * (1 - cost)
        trades.append(dict(j=j, buy=p[1], sell=t, ret=float(np.exp(C[t, j] - p[2]) - 1), v_in=p[3], v_out=p[0],
                           mae=float(np.exp(min(p[4], C[t, j]) - p[2]) - 1), mfe=float(np.exp(p[5] - p[2]) - 1), why=why))

    for t in range(T0, T1 + 1):
        if t > T0:
            for j, p in pos.items():
                p[0] *= np.exp(C[t, j] - C[t - 1, j]); p[4] = min(p[4], C[t, j]); p[5] = max(p[5], C[t, j])
            cash *= 1 + rfd
            for j in list(pend):
                if j in pos:
                    close_pos(j, t, "stop")
            pend.clear()
        if t in ev:
            k, m, o, rk, univ = ev[t]
            vpre[k] = sum(p[0] for p in pos.values()) + cash
            i = m["i"]
            for j in list(pos):
                if j not in univ:
                    close_pos(j, t, "rank")
                elif exit_ == "band (rank > 100)" and not (rk.get(j, np.inf) <= K):
                    close_pos(j, t, "rank")
                elif exit_ == "T < 0 at month-end" and LAST["D_T"][i, j] < 0:
                    close_pos(j, t, "rank")
                elif exit_ == "T < 0.5 at month-end" and LAST["D_T"][i, j] < 0.5:
                    close_pos(j, t, "rank")
            need = N - len(pos)
            fresh = []
            for j in o:
                if len(fresh) >= need:
                    break
                if j in pos:
                    continue
                if buy == "risk tape not stressed" and LAST["D_risk"][i, j] == 2:
                    continue
                if exit_ != "band (rank > 100)" and LAST["D_T"][i, j] < (0.5 if exit_ == "T < 0.5 at month-end" else 0):
                    continue                    # never buy what the sell rule would sell
                fresh.append(j)
            if fresh:
                b = cash * (1 - cost) / len(fresh); cash = 0.0
                for j in fresh:
                    pos[j] = [b, t, C[t, j], b, C[t, j], C[t, j]]
            elif cash > 1e-12 and pos and exit_ == "band (rank > 100)":
                tv = sum(p[0] for p in pos.values())
                for p in pos.values():
                    p[0] += cash * p[0] / tv
                cash = 0.0
        if exit_ == "T < 0 any day":
            for j, p in pos.items():
                if p[1] != t and TNEG[t, j]:
                    pend.add(j)
        vpost[t] = sum(p[0] for p in pos.values()) + cash
    for j in list(pos):
        close_pos(j, T1, "end")
    vpre[len(MON)] = vpost[T1]
    ks = range(len(MON))
    mon = pd.DataFrame(dict(k=list(ks), sig=[MON[k]["sig"] for k in ks], entry=[dates[MON[k]["e1"]] for k in ks],
                            exit=[dates[MON[k]["e2"]] for k in ks], ret=[vpre[k + 1] / vpre[k] - 1 for k in ks],
                            bench=[MON[k]["bench"] for k in ks]))
    mon["ex"] = mon["ret"] - mon["bench"]
    tr = pd.DataFrame(trades)
    tr["buy_d"], tr["sell_d"] = dates[tr["buy"].to_numpy()], dates[tr["sell"].to_numpy()]
    tr["days"] = tr["sell"] - tr["buy"]
    return dict(mon=mon, daily=pd.Series(vpost, index=dates).iloc[T0:T1 + 1], trades=tr, vpre=vpre)


def both(res):
    return X.measure(res, "design"), X.measure(res, "second")


U500 = [dict(m, univ=m["order"]) for m in X.MONTHS]       # the ranked U500 of each month-end
SYSTEMS = list(itertools.product(RANKINGS, EXITS, BUYS))


def _run(args):
    which, sysd = args
    res = simulate(U500 if which == "U500" else NEXT, *sysd)
    d, s = both(res)
    return (which, sysd), d, s, res["mon"]["ret"].to_numpy()


def paired(a, b, sel):
    x = (a - b)[sel]
    return x.mean() * 12, X.nw_t(x)


if __name__ == "__main__":
    t0 = time.time()
    E2 = Next500(X.E.P, from_listing=True)
    NEXT = months_of(E2)
    live = simulate(U500, "live", "band (rank > 100)", "any")
    assert np.allclose(live["mon"]["ret"], X.simulate()["mon"]["ret"]), "the live book does not reproduce"
    print(f"live reproduces · next-500 months {len(NEXT)} [{time.time() - t0:.0f}s]", flush=True)
    jobs = [("U500", s) for s in SYSTEMS] + [("next500", s) for s in SYSTEMS] + [("next500", ("live", "band (rank > 100)", "any"))]
    with mp.get_context("fork").Pool(4) as pool:
        R = {key: (d, s, ret) for key, d, s, ret in pool.map(_run, jobs, chunksize=2)}
    print(f"systems run [{time.time() - t0:.0f}s]", flush=True)
    ld, ls = both(live)
    LR = live["mon"]["ret"].to_numpy()
    rows = []
    for s in SYSTEMS:
        d, s2, _ = R[("U500", s)]
        nd, ns, _ = R[("next500", s)]
        rows.append(dict(ranking=s[0], exit=s[1], buy=s[2], t1=d["t"], ex1=d["ex"], sh1=d["sharpe"], dd1=d["worst"], t2=s2["t"], ex2=s2["ex"],
                         sh2=s2["sharpe"], dd2=s2["worst"], trades=s2["trades"], n_ex1=nd["ex"], n_t1=nd["t"], n_ex2=ns["ex"], n_t2=ns["t"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "systems.csv"), index=False)
    ch = df.loc[df["t1"].idxmax()]
    sysc = (ch["ranking"], ch["exit"], ch["buy"])
    d, s2, ret = R[("U500", sysc)]
    sel2 = (live["mon"]["entry"] > CUT).to_numpy()
    yr = live["mon"]["sig"].dt.year.to_numpy()
    dm, dt_ = paired(ret, LR, sel2)
    h1, _ = paired(ret, LR, sel2 & (yr <= 2021))
    h2, _ = paired(ret, LR, yr >= 2022)
    A = [s2["ex"] > ls["ex"] and s2["t"] >= 2.0 and s2["h1"] > 0 and s2["h2"] > 0, s2["sharpe"] > ls["sharpe"], s2["worst"] >= ls["worst"],
         h1 > 0 and h2 > 0, dt_ >= 1.65]
    # B: next 500
    nl_d, nl_s, nl_ret = R[("next500", ("live", "band (rank > 100)", "any"))]
    nc_d, nc_s, nc_ret = R[("next500", sysc)]
    nm = pd.DataFrame(dict(sig=[m["sig"] for m in NEXT], exit=[dates[m["e2"]] for m in NEXT], entry=[dates[m["e1"]] for m in NEXT]))
    s_d, s_s = (nm["exit"] <= CUT).to_numpy(), (nm["entry"] > CUT).to_numpy()
    bd1, bt1 = paired(nc_ret, nl_ret, s_d)
    bd2, bt2 = paired(nc_ret, nl_ret, s_s)
    B = nc_d["ex"] > nl_d["ex"] and nc_s["ex"] > nl_s["ex"] and bd1 > 0 and bd2 > 0
    verdict = "SUPERIOR - ships" if all(A) and B else "better but not proven" if B and all(A[:4]) else "NOT superior"

    L = ["# v22 · results", "", "Choices and verdicts as PROTOCOL.md fixes them, computed in `run.py`. 20 names; excess over the equal-weight "
         "universe, net of 0.40% a side; cash 6% a year. **U500 2017–26 is contaminated for the trend tape (v21 showed it); the next 500 is "
         "untouched.**", "",
         f"**The live book (U500):** 2007–16 excess {ld['ex']:+.1%} (t {ld['t']:.2f}) · 2017–26 {ls['ex']:+.1%} (t {ls['t']:.2f}), Sharpe "
         f"{ls['sharpe']:.2f}, worst fall {ls['worst']:.0%}. **The live rule on the next 500:** 2007–16 {nl_d['ex']:+.1%} (t {nl_d['t']:.2f}) · "
         f"2017–26 {nl_s['ex']:+.1%} (t {nl_s['t']:.2f}).", "",
         "## All 56 systems (sorted by the U500 2007–16 t, the choosing column)", "",
         "| Ranking | Hold / sell | Buy | U500 07–16 excess | t | U500 17–26 excess | t | Sharpe | Worst | Next 500 07–16 | Next 500 17–26 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, q in df.sort_values("t1", ascending=False).iterrows():
        L.append(f"| {q['ranking']} | {q['exit']} | {q['buy']} | {q['ex1']:+.1%} | {q['t1']:.2f} | {q['ex2']:+.1%} | {q['t2']:.2f} | {q['sh2']:.2f} | "
                 f"{q['dd2']:.0%} | {q['n_ex1']:+.1%} | {q['n_ex2']:+.1%} |")
    L += ["", f"| **live** | band (rank > 100) | any | {ld['ex']:+.1%} | {ld['t']:.2f} | {ls['ex']:+.1%} | {ls['t']:.2f} | {ls['sharpe']:.2f} | "
              f"{ls['worst']:.0%} | {nl_d['ex']:+.1%} | {nl_s['ex']:+.1%} |", "",
          f"## The chosen tape system: {sysc[0]} · {sysc[1]} · buy {sysc[2]}", "",
          "### A · U500, 2017–26 (contaminated)", "",
          "| | Excess / yr | t | Sharpe | Worst fall | Book / yr | 2017–21 | 2022–26 | Trades / yr |", "|---|---|---|---|---|---|---|---|---|",
          f"| live book | {ls['ex']:+.1%} | {ls['t']:.2f} | {ls['sharpe']:.2f} | {ls['worst']:.0%} | {ls['cagr']:+.1%} | {ls['h1']:+.0%} | {ls['h2']:+.0%} | {ls['trades']:.0f} |",
          f"| tape system | {s2['ex']:+.1%} | {s2['t']:.2f} | {s2['sharpe']:.2f} | {s2['worst']:.0%} | {s2['cagr']:+.1%} | {s2['h1']:+.0%} | {s2['h2']:+.0%} | {s2['trades']:.0f} |", "",
          f"Monthly difference (tape − live): {dm:+.1%} a year, t {dt_:.2f} · 2017–21 {h1:+.1%} · 2022–26 {h2:+.1%}.", "",
          "Tests: " + " · ".join(f"{n} {'✓' if ok else '✗'}" for n, ok in zip(("1 excess", "2 Sharpe", "3 worst fall", "4 both halves", "5 t ≥ 1.65"), A)), "",
          "### B · the next 500 (untouched)", "",
          "| | 2007–16 excess | t | 2017–26 excess | t | Sharpe 17–26 | Worst 17–26 |", "|---|---|---|---|---|---|---|",
          f"| live rule | {nl_d['ex']:+.1%} | {nl_d['t']:.2f} | {nl_s['ex']:+.1%} | {nl_s['t']:.2f} | {nl_s['sharpe']:.2f} | {nl_s['worst']:.0%} |",
          f"| tape system | {nc_d['ex']:+.1%} | {nc_d['t']:.2f} | {nc_s['ex']:+.1%} | {nc_s['t']:.2f} | {nc_s['sharpe']:.2f} | {nc_s['worst']:.0%} |", "",
          f"Monthly difference (tape − live): 2007–16 {bd1:+.1%} a year (t {bt1:.2f}) · 2017–26 {bd2:+.1%} (t {bt2:.2f}) → **{'replicates' if B else 'does not replicate'}**.", "",
          f"## Verdict: **{verdict}**"]
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-22:]))
    print(f"done [{time.time() - t0:.0f}s]")
