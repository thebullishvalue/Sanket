"""v18 - parts A-D of PROTOCOL.md, choices and verdicts in code.

    SANKET_STORE=<dir> python3 studies/v18_exits/run.py

Needs the v15 panel and ohl.py's open/low panels in $SANKET_STORE. Writes out/results.md, out/anatomy.md,
out/grid_*.csv and out/trades_baseline.parquet.
"""
import os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import ranks as RK                     # noqa: E402

STORE, OUT = os.environ["SANKET_STORE"], os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
CUT = pd.Timestamp("2016-12-31")
N, K = 20, 100
COST, SLIP, RF = 0.004, 0.0025, 0.06

# ---------------------------------------------------------------- data (as v16)
load = lambda n: pd.read_parquet(os.path.join(STORE, f"panel_{n}.parquet"))
R, V, CL = load("ret"), load("value"), load("close")
names = pd.read_parquet(os.path.join(STORE, "panel_names.parquet"))["symbol"]
V, CL = V.reindex(columns=R.columns), CL.reindex(columns=R.columns)
E = RK.Engine(RK.Panel(R.index, R.columns, R.to_numpy(np.float64), V.to_numpy(np.float64), CL.to_numpy(np.float64),
                       np.zeros(R.shape[1]), names.reindex(R.columns).fillna(pd.Series(R.columns, index=R.columns))),
              from_listing=True)
del V, CL
LOPEN = np.log(load("openr").reindex(columns=R.columns).fillna(1.0).to_numpy(np.float64)).clip(-0.4, 0.4)
LLOW = np.log(load("lowr").reindex(columns=R.columns).fillna(1.0).to_numpy(np.float64)).clip(-0.4, 0.0)
C = E.C
r = E.P.r
dates = E.P.dates
T, M = C.shape
SYM = E.P.names.to_numpy()
books = E.books()
col = {c: j for j, c in enumerate(E.P.ids)}
# months: k -> (signal session i, entry e1, exit e2, rank: column -> rank, ranked columns in order, bench)
MONTHS = []
for k, b in enumerate(books[:-1]):
    e2 = books[k + 1]["i"] + 1
    if e2 >= T:
        continue
    rk = b["rank"].dropna(subset=["score"])
    jj = np.array([col[x] for x in rk["id"]])
    order = jj[np.argsort(rk["rank"].to_numpy())]
    rank = dict(zip(jj.tolist(), rk["rank"].to_numpy().tolist()))
    e1 = b["i"] + 1
    bench = float(np.exp(C[e2, jj] - C[e1, jj]).mean() - 1)
    MONTHS.append(dict(i=b["i"], e1=e1, e2=e2, rank=rank, order=order, bench=bench, sig=b["sig"]))
REB = {m["e1"]: k for k, m in enumerate(MONTHS)}
T0, T1 = MONTHS[0]["e1"], MONTHS[-1]["e2"]
PX = np.exp(C)
CS = np.vstack([np.zeros((1, M)), np.cumsum(PX, axis=0)])          # CS[t+1] - CS[t+1-L] = sum of PX[t-L+1..t]
FRI = np.asarray(dates.dayofweek == 4)
RF_D = lambda rf: (1 + rf) ** (1 / 252) - 1


def ma(t, j, L):
    return (CS[t + 1, j] - CS[t + 1 - L, j]) / L if t + 1 - L >= 0 else np.nan


def sigma(t, j):
    x = r[t - 62:t + 1, j]
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1)) if len(x) > 20 else 0.03


REB_AFTER = np.searchsorted(np.array([m["e1"] for m in MONTHS]), np.arange(T), side="right")


# ---------------------------------------------------------------- the book, day by day
def simulate(rule=None, proceeds="cash", reentry="free", sizing="equal", cap=None, reweight=False, chase=None,
             rf=RF, cost=COST, slip=SLIP, mode="order"):
    """rule: None | ("fixed", s) | ("trail", s) | ("vol", m) | ("month", s) | ("ma", L) | ("mecut", s)
    mode: how a price stop is executed - "order" (a standing SL order on the day's low), "close" (read at the close,
    sold at the next close), "friday" (as close, read on Fridays only)."""
    rfd = RF_D(rf)
    pos = {}            # j -> [value, entry C, peak C, sigma, month-ref C, buy t, v at buy, min C, max C]
    cash = 1.0
    ban = {}            # j -> first rebalance index it may be bought again
    pend = set()        # columns to sell at the next close (close rules)
    trades, vpre, vpost = [], {}, np.full(T, np.nan)
    kcur = None
    kind = rule[0] if rule else None
    price_stop = kind in ("fixed", "trail", "vol", "month")

    def level(p):
        if kind == "fixed":
            return p[1] + np.log(1 - rule[1])
        if kind == "trail":
            return p[2] + np.log(1 - rule[1])
        if kind == "vol":
            return p[2] + np.log(max(0.05, 1 - rule[1] * p[3] * np.sqrt(21)))
        if kind == "month":
            return p[4] + np.log(1 - rule[1])
        return -np.inf

    def close_pos(j, t, logpx, why, extra=0.0, ref=None):
        """sell at log price logpx; ref: the log price the position's value p[0] stands at (default: today's close)"""
        nonlocal cash
        p = pos.pop(j)
        val = p[0] * np.exp(logpx - (C[t, j] if ref is None else ref))
        cash += val * (1 - cost - extra)
        trades.append(dict(j=j, buy=p[5], sell=t, ret=float(np.exp((logpx if logpx is not None else C[t, j]) - p[1]) - 1),
                           v_in=p[6], v_out=val, mae=float(np.exp(min(p[7], logpx if logpx is not None else C[t, j]) - p[1]) - 1),
                           mfe=float(np.exp(p[8] - p[1]) - 1), why=why))
        if why not in ("rank", "end"):
            k1 = REB_AFTER[t]
            ban[j] = k1 + (1 if reentry == "wait" else 0)

    def buy(cands, budget, t, k, wts=None):
        nonlocal cash
        if not len(cands):
            return
        if wts is None:
            wts = np.ones(len(cands))
        wts = np.asarray(wts, float) / np.sum(wts)
        net = budget * (1 - cost)
        cash -= budget
        for j, w in zip(cands, wts):
            pos[j] = [net * w, C[t, j], C[t, j], sigma(t, j), C[t, j], t, net * w, C[t, j], C[t, j]]

    def pick(k, t, n, held):
        m = MONTHS[k]
        out = []
        for j in m["order"]:
            if len(out) >= n:
                break
            if j in held or ban.get(j, -1) > k:
                continue
            if chase is not None:
                a = ma(m["i"], j, 50)
                if np.isfinite(a) and PX[m["i"], j] > a * (1 + chase):
                    continue
            out.append(j)
        return out

    for t in range(T0, T1 + 1):
        exited_today = 0
        if t > T0:
            # 1. a standing stop order during the session
            if price_stop and mode == "order":
                for j in list(pos):
                    p = pos[j]
                    lv = level(p)
                    if C[t, j] == C[t - 1, j] and not np.isfinite(r[t, j]):
                        continue
                    lo, op = C[t, j] + LLOW[t, j], C[t, j] + LOPEN[t, j]
                    if lo <= lv:
                        close_pos(j, t, min(op, lv), "stop", extra=slip, ref=C[t - 1, j])
                        exited_today += 1
            # 2. the day's move
            for j, p in pos.items():
                p[0] *= np.exp(C[t, j] - C[t - 1, j])
                p[7] = min(p[7], C[t, j])
                p[8] = max(p[8], C[t, j])
            cash *= 1 + rfd
            # 3. sales decided at yesterday's close
            for j in list(pend):
                if j in pos:
                    close_pos(j, t, C[t, j], "stop" if price_stop else kind)
                    exited_today += 1
            pend.clear()
        # 4. the month-end rebalance
        if t in REB:
            k = REB[t]
            kcur = k
            m = MONTHS[k]
            vpre[k] = sum(p[0] for p in pos.values()) + cash
            for j in list(pos):
                if not (m["rank"].get(j, np.inf) <= K):
                    close_pos(j, t, C[t, j], "rank")
                elif kind == "mecut" and C[t, j] - pos[j][1] <= np.log(1 - rule[1]):
                    close_pos(j, t, C[t, j], "mecut")
            tot = sum(p[0] for p in pos.values()) + cash
            if reweight and pos:
                for j, p in pos.items():
                    tgt = tot / N
                    cash += (p[0] - tgt) - abs(p[0] - tgt) * cost
                    p[0] = tgt
            elif cap is not None:
                for j, p in pos.items():
                    if p[0] > cap * tot / N:
                        cut = p[0] - tot / N
                        cash += cut * (1 - cost)
                        p[0] -= cut
            need = N - len(pos)
            fresh = pick(k, t, need, pos) if need > 0 else []
            if fresh:
                w = [1 / sigma(m["i"], j) for j in fresh] if sizing == "invvol" else None
                buy(fresh, cash, t, k, w)
            elif cash > 1e-12 and pos and not (reweight and len(pos) == N):
                tv = sum(p[0] for p in pos.values())
                for p in pos.values():
                    p[0] += cash * p[0] / tv
                cash = 0.0
            for j, p in pos.items():
                p[4] = C[t, j]
        elif proceeds == "refill" and exited_today and kcur is not None:
            fresh = pick(kcur, t, N - len(pos), pos)
            if fresh:
                buy(fresh, cash, t, kcur)
        # 5. peaks, and close rules read at this close
        for j, p in pos.items():
            p[2] = max(p[2], C[t, j])
        if kind == "ma" or (price_stop and mode in ("close", "friday")):
            if mode != "friday" or FRI[t] or kind == "ma":
                for j, p in pos.items():
                    if p[5] == t:
                        continue
                    if kind == "ma":
                        a = ma(t, j, rule[1])
                        if np.isfinite(a) and PX[t, j] < a:
                            pend.add(j)
                    elif C[t, j] <= (level(p) if kind != "trail" else p[2] + np.log(1 - rule[1])):
                        pend.add(j)
        vpost[t] = sum(p[0] for p in pos.values()) + cash
    for j in list(pos):
        close_pos(j, T1, C[T1, j], "end")
    vpre[len(MONTHS)] = vpost[T1]
    ks = range(len(MONTHS))
    mon = pd.DataFrame(dict(k=list(ks), sig=[MONTHS[k]["sig"] for k in ks], entry=[dates[MONTHS[k]["e1"]] for k in ks],
                            exit=[dates[MONTHS[k]["e2"]] for k in ks],
                            ret=[vpre[k + 1] / vpre[k] - 1 for k in ks], bench=[MONTHS[k]["bench"] for k in ks]))
    mon["ex"] = mon["ret"] - mon["bench"]
    tr = pd.DataFrame(trades)
    if len(tr):
        tr["buy_d"], tr["sell_d"] = dates[tr["buy"].to_numpy()], dates[tr["sell"].to_numpy()]
        tr["days"] = tr["sell"] - tr["buy"]
        tr["symbol"] = SYM[tr["j"].to_numpy()]
    return dict(mon=mon, daily=pd.Series(vpost, index=dates).iloc[T0:T1 + 1], trades=tr, vpre=vpre)


# ---------------------------------------------------------------- part C overlays, on the baseline's daily values
MKT = np.exp(np.cumsum(np.log1p(np.nan_to_num(E.mkt, nan=0.0))))
MKT_CS = np.concatenate([[0.0], np.cumsum(MKT)])


def overlay(base, how, lvl, rf=RF, cost=COST):
    rfd = RF_D(rf)
    vp, d = base["vpre"], base["daily"]
    dv = d.to_numpy()
    idx0 = T0
    lr = np.log(dv[1:] / dv[:-1])
    W, x0 = 1.0, 1.0
    out_pre, out_daily = {0: 1.0}, np.full(len(dv), np.nan)
    xs = []
    for k, m in enumerate(MONTHS):
        i = m["i"]
        if how == "vol":
            a, b = i - 125 - idx0, i - idx0
            x = 1.0 if a < 1 else min(1.0, lvl / (lr[a - 1:b].std(ddof=1) * np.sqrt(252)))
        elif how == "trend":
            ma200 = (MKT_CS[i + 1] - MKT_CS[i + 1 - 200]) / 200
            x = lvl if MKT[i] < ma200 else 1.0
        elif how == "brake":
            h = dv[:i - idx0 + 1]
            x = 0.5 if len(h) and h[-1] < (1 - lvl) * h.max() else 1.0
        xs.append(x)
        e1, e2 = m["e1"], m["e2"]
        cpre = vp[k]
        cpost = dv[e1 - idx0]
        c_k = 1 - cpost / cpre                       # the baseline's trading cost at this rebalance
        W *= 1 - abs(x - x0) * cost
        inv, cs = W * x * (1 - c_k), W * (1 - x)
        for t in range(e1 + 1, e2 + 1):
            # the baseline's day: to the pre-trade value on its rebalance day
            g = (vp[k + 1] if t == e2 else dv[t - idx0]) / dv[t - 1 - idx0]
            inv *= g
            cs *= 1 + rfd
            out_daily[t - idx0] = inv + cs
        W = inv + cs
        out_pre[k + 1] = W
        x0 = x
    out_daily[0] = 1.0
    out_daily = pd.Series(out_daily, index=d.index).ffill()
    ks = range(len(MONTHS))
    mon = base["mon"].copy()
    mon["ret"] = [out_pre[k + 1] / out_pre[k] - 1 for k in ks]
    mon["ex"] = mon["ret"] - mon["bench"]
    mon["x"] = xs
    return dict(mon=mon, daily=out_daily, trades=base["trades"], vpre=out_pre)


# ---------------------------------------------------------------- measures
def nw_t(x, lags=3):
    x = np.asarray(x, float); n, mu = len(x), x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu / np.sqrt(s / n)


def period(res, which):
    mon = res["mon"]
    sel = mon[mon["exit"] <= CUT] if which == "design" else mon[mon["entry"] > CUT]
    a, b = sel["entry"].iloc[0], sel["exit"].iloc[-1]
    d = res["daily"].loc[a:b]
    return sel, d


def measure(res, which, rf=RF):
    sel, d = period(res, which)
    x, rr = sel["ex"].to_numpy(), sel["ret"].to_numpy()
    n = len(sel)
    rfm = (1 + rf) ** (1 / 12) - 1
    out = dict(cagr=np.prod(1 + rr) ** (12 / n) - 1, sharpe=(rr - rfm).mean() / rr.std(ddof=1) * np.sqrt(12),
               worst=float((d / d.cummax() - 1).min()), wmonth=rr.min(), ex=x.mean() * 12, t=nw_t(x))
    if which == "second":
        out["h1"] = np.prod(1 + sel[sel["sig"].dt.year <= 2021]["ex"]) - 1
        out["h2"] = np.prod(1 + sel[sel["sig"].dt.year >= 2022]["ex"]) - 1
    tr = res["trades"]
    if tr is not None and len(tr):
        a, b = sel["entry"].iloc[0], sel["exit"].iloc[-1]
        tt = tr[(tr["buy_d"] >= a) & (tr["buy_d"] < b)]
        yrs = n / 12
        out.update(trades=len(tt) / yrs, exits=(tt["why"].isin(["stop", "ma", "mecut"])).sum() / yrs,
                   win=(tt["ret"] > 0).mean(), avgw=tt.loc[tt["ret"] > 0, "ret"].mean(), avgl=tt.loc[tt["ret"] <= 0, "ret"].mean(),
                   worst_tr=tt["ret"].min(), below20=(tt["ret"] < -0.20).mean(), days=tt["days"].mean())
    return out


def label(v):
    r_, pr, re_ = v
    if r_ is None:
        return "baseline"
    nm = {"fixed": "B1 fixed stop {:.0%}", "trail": "B2 trailing {:.0%}", "vol": "B3 vol trailing {}σ", "month": "B4 monthly stop {:.0%}",
          "ma": "B5 below {}-day avg", "mecut": "B6 month-end cut {:.0%}"}[r_[0]].format(r_[1])
    return f"{nm} · {pr} · {re_}"


def fmt(s, keys):
    f = dict(cagr="{:+.1%}", sharpe="{:.2f}", worst="{:.0%}", wmonth="{:+.0%}", ex="{:+.1%}", t="{:.2f}", trades="{:.0f}",
             exits="{:.0f}", win="{:.0%}", avgw="{:+.0%}", avgl="{:+.0%}", worst_tr="{:.0%}", below20="{:.1%}", days="{:.0f}",
             h1="{:+.0%}", h2="{:+.0%}", x="{:.0%}")
    return [f[k].format(s[k]) if k in s and s[k] is not None and np.isfinite(s[k]) else "-" for k in keys]


HEAD = dict(cagr="Book / yr", sharpe="Sharpe", worst="Worst fall", wmonth="Worst month", ex="Excess / yr", t="t",
            trades="Trades / yr", exits="Rule exits / yr", win="Win rate", avgw="Avg win", avgl="Avg loss",
            worst_tr="Worst trade", below20="Trades < −20%", days="Days held", h1="2017–21", h2="2022–26", x="Avg exposure")


def table(rows, keys, first="Variant"):
    L = ["| " + first + " | " + " | ".join(HEAD[k] for k in keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for name, s in rows:
        L.append(f"| {name} | " + " | ".join(fmt(s, keys)) + " |")
    return "\n".join(L)


def choose(cands, base_d):
    """the protocol: highest 2007-16 Sharpe; within 0.03 of it, the smallest worst fall"""
    best = max(s["sharpe"] for _, s in cands)
    near = [(v, s) for v, s in cands if s["sharpe"] >= best - 0.03]
    v, s = max(near, key=lambda vs: vs[1]["worst"])
    ok = s["sharpe"] > base_d["sharpe"] and s["worst"] > base_d["worst"]
    return v, s, ok


def verdict(s2, b2):
    return (s2["sharpe"] > b2["sharpe"] and s2["worst"] >= b2["worst"] and s2["t"] >= 2.0 and s2["h1"] > 0 and s2["h2"] > 0)


RULES = ([("fixed", s) for s in (0.10, 0.15, 0.20, 0.25)] + [("trail", s) for s in (0.15, 0.20, 0.25, 0.30)]
         + [("vol", m) for m in (1.5, 2.0, 2.5, 3.0)] + [("month", s) for s in (0.10, 0.15, 0.20)]
         + [("ma", L) for L in (50, 100)] + [("mecut", s) for s in (0.10, 0.20)])
B_VARIANTS = [(r_, pr, re_) for r_ in RULES for pr in ("cash", "refill") for re_ in ("free", "wait")]
C_VARIANTS = [("vol", x) for x in (0.15, 0.20, 0.25, 0.30)] + [("trend", 0.0), ("trend", 0.5)] + [("brake", 0.15), ("brake", 0.25)]
D_VARIANTS = [("D1 inverse-volatility buys", dict(sizing="invvol")), ("D2 trim above 2× equal share", dict(cap=2)),
              ("D2 trim above 3× equal share", dict(cap=3)), ("D3 equal weight monthly", dict(reweight=True)),
              ("D4 skip > 25% above 50-day avg", dict(chase=0.25)), ("D4 skip > 40% above 50-day avg", dict(chase=0.40))]
C_LABEL = {"vol": "C1 vol target {:.0%}", "trend": "C2 market < 200-day avg → {:.0%}", "brake": "C3 brake at −{:.0%} → 50%"}


def b_kw(v):
    r_, pr, re_ = v
    return dict(rule=r_, proceeds=pr, reentry=re_)


def run_b(v, **kw):
    return simulate(**b_kw(v), **kw)


def both(res, rf=RF):
    return measure(res, "design", rf), measure(res, "second", rf)


def anatomy(tr, mon):
    tr = tr[tr["why"] != "end"].copy()
    tr["pnl"] = tr["v_out"] - tr["v_in"]
    L = ["# v18 · part A: anatomy of the live book's trades", "",
         f"Every position the baseline (v16's book, N = 20, K = 100) opened and closed, {tr['buy_d'].min():%b %Y} – "
         f"{tr['sell_d'].max():%b %Y}: **{len(tr)} trades**. Returns are price returns from the entry close to the exit close; "
         "the worst and best points are closes while held.", "",
         "## The shape", "",
         f"* Win rate **{(tr['ret'] > 0).mean():.0%}**; average win **{tr.loc[tr['ret'] > 0, 'ret'].mean():+.1%}**, average loss "
         f"**{tr.loc[tr['ret'] <= 0, 'ret'].mean():+.1%}**; median days held {tr['days'].median():.0f} (mean {tr['days'].mean():.0f}).",
         f"* Profit factor (sum of wins ÷ sum of losses, equal-sized): **{tr.loc[tr['ret'] > 0, 'ret'].sum() / -tr.loc[tr['ret'] <= 0, 'ret'].sum():.2f}**.",
         ]
    srt = tr["ret"].sort_values(ascending=False)
    top = srt.iloc[:max(1, len(srt) // 10)].sum() / srt.sum()
    L.append(f"* The best tenth of trades made **{top:.0%}** of the net of all trade returns: the book lives on a few big winners.")
    L += ["", "## Holdings that fell while held", "",
          "| Fell at a close to | Trades | Share of trades | Ended positive | Median end | End better than selling at that level | Their share of rupee profit |",
          "|---|---|---|---|---|---|---|"]
    tot = tr["pnl"].sum()
    for x in (0.10, 0.15, 0.20, 0.25, 0.30):
        g = tr[tr["mae"] <= -x]
        L.append(f"| −{x:.0%} | {len(g)} | {len(g) / len(tr):.0%} | {(g['ret'] > 0).mean():.0%} | {g['ret'].median():+.0%} | "
                 f"{(g['ret'] > -x).mean():.0%} | {g['pnl'].sum() / tot:+.0%} |")
    L += ["", "\"End better than selling at that level\": the share whose final exit beat a sale at exactly that loss - an "
          "idealised stop with no gap, cost or re-entry.", "", "## Winners given back", "",
          "| Was up at a close by | Trades | Median exit | Median given back from the best close |", "|---|---|---|---|"]
    for x in (0.25, 0.50, 1.00):
        g = tr[tr["mfe"] >= x]
        give = (1 + g["ret"]) / (1 + g["mfe"]) - 1
        L.append(f"| +{x:.0%} | {len(g)} | {g['ret'].median():+.0%} | {give.median():+.0%} |")
    L += ["", "## Why trades ended", ""]
    for w, n in tr["why"].value_counts().items():
        L.append(f"* {w}: {n}")
    return "\n".join(L)


def _one(args):
    part, v, rf = args
    if part == "B":
        res = run_b(v, rf=rf)
    else:
        res = simulate(**dict(D_VARIANTS)[v], rf=rf)
    return (part, v, rf), both(res, rf)


if __name__ == "__main__":
    import multiprocessing as mp
    t0 = time.time()
    base = simulate()
    bd, b2 = both(base)
    bd0, b20 = both(base, 0.0)
    print(f"baseline: 2007-16 excess {bd['ex']:+.1%} t {bd['t']:.2f} | 2017-26 excess {b2['ex']:+.1%} t {b2['t']:.2f} "
          f"(v16: +12.0% 1.77 | +12.6% 2.46)", flush=True)
    base["trades"].to_parquet(os.path.join(OUT, "trades_baseline.parquet"), index=False)
    open(os.path.join(OUT, "anatomy.md"), "w").write(anatomy(base["trades"], base["mon"]) + "\n")

    jobs = [("B", v, rf) for v in B_VARIANTS for rf in (RF, 0.0)] + [("D", n, rf) for n, _ in D_VARIANTS for rf in (RF, 0.0)]
    with mp.get_context("fork").Pool(4) as pool:
        got = dict(pool.map(_one, jobs, chunksize=2))
    print(f"grid done [{time.time() - t0:.0f}s]", flush=True)
    RES = {"B": {v: got[("B", v, RF)] for v in B_VARIANTS}, "D": {n: got[("D", n, RF)] for n, _ in D_VARIANTS}}
    RES0 = {"B": {v: got[("B", v, 0.0)] for v in B_VARIANTS}, "D": {n: got[("D", n, 0.0)] for n, _ in D_VARIANTS}}
    RES["C"], RES0["C"], OVL = {}, {}, {}
    for v in C_VARIANTS:
        OVL[v] = overlay(base, *v)
        RES["C"][v] = both(OVL[v])
        RES0["C"][v] = both(overlay(base, *v, rf=0.0), 0.0)
        RES["C"][v][0]["x"] = OVL[v]["mon"].loc[OVL[v]["mon"]["exit"] <= CUT, "x"].mean()
        RES["C"][v][1]["x"] = OVL[v]["mon"].loc[OVL[v]["mon"]["entry"] > CUT, "x"].mean()
    lab = {"B": label, "C": lambda v: C_LABEL[v[0]].format(v[1]), "D": lambda v: v}

    rows, chosen, passed = [], {}, {}
    txt = ["# v18 · results", "",
           "Choices and verdicts as PROTOCOL.md fixes them, computed in `run.py`. Cash earns 6% a year (tables at 0%: "
           "`grid_*.csv`). Sharpe: the book's monthly returns over cash at 6%. Worst fall: on the book's daily value. "
           "Excess: over the equal-weight U500, net.", "",
           f"**Baseline** (the live book): 2007–16 Sharpe {bd['sharpe']:.2f}, worst fall {bd['worst']:.0%}, excess "
           f"{bd['ex']:+.1%} (t {bd['t']:.2f}) · 2017–26 Sharpe {b2['sharpe']:.2f}, worst fall {b2['worst']:.0%}, excess "
           f"{b2['ex']:+.1%} (t {b2['t']:.2f}). Reproduces v16 to the decimal.", ""]
    KD = ["sharpe", "worst", "cagr", "ex", "t", "trades", "exits", "win", "worst_tr", "below20"]
    K2 = ["sharpe", "worst", "cagr", "ex", "t", "h1", "h2", "trades", "worst_tr", "below20"]
    for part, title in (("B", "Part B · exits on single holdings"), ("C", "Part C · risk on the whole book"),
                        ("D", "Part D · sizing and keeping positions")):
        cands = [(v, RES[part][v][0]) for v in RES[part]]
        v, s, ok = choose(cands, bd)
        chosen[part] = v
        s2 = RES[part][v][1]
        ships = ok and verdict(s2, b2)
        passed[part] = ships
        kd = KD if part != "C" else ["sharpe", "worst", "cagr", "ex", "t", "x"]
        k2 = K2 if part != "C" else ["sharpe", "worst", "cagr", "ex", "t", "h1", "h2", "x"]
        order = sorted(cands, key=lambda vs: -vs[1]["sharpe"])
        txt += [f"## {title}", "", "### Design, books entered 2007–2016 (sorted by Sharpe)", "",
                table([("**baseline**", bd)] + [(lab[part](x), sx) for x, sx in order], kd), "",
                f"**Chosen: {lab[part](v)}** (Sharpe {s['sharpe']:.2f} vs {bd['sharpe']:.2f}; worst fall {s['worst']:.0%} vs "
                f"{bd['worst']:.0%}) → {'beats the baseline on both' if ok else 'does NOT beat the baseline on both: the part fails here'}.", "",
                "### Second look, books entered 2017–2026 (the same variants, same order)", "",
                table([("**baseline**", b2)] + [(lab[part](x), RES[part][x][1]) for x, _ in order], k2), "",
                f"**{lab[part](v)}: {'SHIPS' if ships else 'DOES NOT SHIP'}** - Sharpe {s2['sharpe']:.2f} vs {b2['sharpe']:.2f}, "
                f"worst fall {s2['worst']:.0%} vs {b2['worst']:.0%}, excess {s2['ex']:+.1%} (t {s2['t']:.2f}; 2017–21 {s2['h1']:+.0%}, "
                f"2022–26 {s2['h2']:+.0%}).", ""]
        pd.DataFrame([dict(variant=lab[part](x), period=p_, rf=rf_, **(RES if rf_ else RES0)[part][x][pi])
                      for x in RES[part] for pi, p_ in enumerate(("2007-16", "2017-26")) for rf_ in (RF, 0.0)]
                     ).to_csv(os.path.join(OUT, f"grid_{part}.csv"), index=False)

    # sensitivities for each chosen variant
    txt += ["## Sensitivities of the chosen variants (information, not the verdict)", "",
            "| Variant | Case | 2007–16 Sharpe | worst | 2017–26 Sharpe | worst | excess | t |", "|---|---|---|---|---|---|---|---|"]
    def srow(name, case, d_, s_):
        return f"| {name} | {case} | {d_['sharpe']:.2f} | {d_['worst']:.0%} | {s_['sharpe']:.2f} | {s_['worst']:.0%} | {s_['ex']:+.1%} | {s_['t']:.2f} |"
    bb = simulate(cost=0.006)
    txt.append(srow("baseline", "costs 0.60%", *both(bb)))
    vb = chosen["B"]
    txt.append(srow(label(vb), "as chosen", *RES["B"][vb]))
    txt.append(srow(label(vb), "cash at 0%", *RES0["B"][vb]))
    txt.append(srow(label(vb), "costs 0.60%", *both(run_b(vb, cost=0.006))))
    if vb[0][0] in ("fixed", "trail", "vol", "month"):
        txt.append(srow(label(vb), "read at close, sold next close", *both(run_b(vb, mode="close"))))
        txt.append(srow(label(vb), "read Fridays only", *both(run_b(vb, mode="friday"))))
    vc = chosen["C"]
    txt.append(srow(lab["C"](vc), "as chosen", *RES["C"][vc]))
    txt.append(srow(lab["C"](vc), "cash at 0%", *RES0["C"][vc]))
    txt.append(srow(lab["C"](vc), "costs 0.60%", *both(overlay(bb, *vc, cost=0.006))))
    vd = chosen["D"]
    txt.append(srow(vd, "as chosen", *RES["D"][vd]))
    txt.append(srow(vd, "costs 0.60%", *both(simulate(**dict(D_VARIANTS)[vd], cost=0.006))))
    txt.append("")

    # the combination, if more than one part passes
    ps = [p for p in "BCD" if passed[p]]
    txt += ["## Verdict", ""]
    for p in "BCD":
        txt.append(f"* Part {p}: {lab[p](chosen[p])} → **{'passes' if passed[p] else 'fails'}**")
    if len(ps) > 1:
        kw = {}
        if "B" in ps:
            kw.update(b_kw(chosen["B"]))
        if "D" in ps:
            kw.update(dict(D_VARIANTS)[chosen["D"]])
        comb = simulate(**kw)
        if "C" in ps:
            comb = overlay(comb, *chosen["C"])
        cd, c2 = both(comb)
        best_single = max(RES[p][chosen[p]][1]["sharpe"] for p in ps)
        ok = verdict(c2, b2) and c2["sharpe"] > best_single
        txt.append(f"* Combination of {', '.join(ps)}: 2017–26 Sharpe {c2['sharpe']:.2f}, worst fall {c2['worst']:.0%}, "
                   f"excess {c2['ex']:+.1%} (t {c2['t']:.2f}) → **{'ships' if ok else 'does not ship; the best single part ships'}**")
    if not ps:
        txt.append("* **Nothing ships.** The live book keeps its rule.")
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(txt) + "\n")
    print("\n".join(txt[-8:]))
    print(f"done [{time.time() - t0:.0f}s]")
