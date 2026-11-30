"""v19 - parts A-D of PROTOCOL.md, choices and verdicts in code.

    SANKET_STORE=<dir> python3 studies/v19_anumaan_timing/run.py

Needs signals.py's $SANKET_STORE/v19_anumaan.npz and v18's panels. Reuses v18's day-by-day simulator data and
measures (studies/v18_exits/run.py), so the baseline is the live book to the decimal. Writes out/results.md.
"""
import importlib.util, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("v18", os.path.join(ROOT, "studies", "v18_exits", "run.py"))
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)

STORE, OUT = X.STORE, os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
C, r, dates, T_, M_ = X.C, X.r, X.dates, X.T, X.M
CUT, COST, RF, N, K = X.CUT, X.COST, X.RF, X.N, X.K
E = X.E

# ---------------------------------------------------------------- the readings, on the panel's grid
Z = np.load(os.path.join(STORE, "v19_anumaan.npz"), allow_pickle=True)
assert list(Z["cols"]) == list(E.P.ids), "signal columns differ from the panel's"
u, Tt, ladX, ladOk, ladN = (Z[k].astype(np.float64) for k in ("u", "T", "ladX", "ladOk", "ladN"))
traded = np.isfinite(r)
uf = pd.DataFrame(np.where(traded, u, np.nan)).ffill().shift(1).to_numpy()     # u on the stock's previous traded bar
lad = ladOk > 0.5
with np.errstate(invalid="ignore"):
    G = (Tt > 0) | (lad & (ladX > 0))                       # either upper tape green
    Rd = (Tt < 0) | (lad & (ladX < 0))                      # either red
    Rd2 = (Tt < 0) & lad & (ladX < 0)                       # both red
    Gs = (Tt > 0.5) | (lad & (ladX >= 0) & (ladN >= 1))     # solid green
    up = traded & (uf < 0) & (u >= 0)
    dn = traded & (uf >= 0) & (u < 0)
    ok = traded & np.isfinite(u) & np.isfinite(uf)
LONG = ok & G & up
SHORT = ok & Rd & dn
SHORT2 = ok & Rd2 & dn
LONG_S = ok & Gs & up
STATE = traded & np.isfinite(u) & G & (u >= 0)
STATE_S = traded & np.isfinite(u) & Gs & (u >= 0)
CROSS = ok & up
CROSS_DN = ok & dn

# the U500 of the latest month-end, each session
MEM = np.zeros((T_, M_), bool)
ends = sorted(E.month_ends)
for a, b in zip(ends, ends[1:] + [T_ - 1]):
    MEM[a + 1:b + 1, E.members[a]] = True
MK = np.concatenate([[0.0], np.cumsum(np.log1p(np.nan_to_num(E.mkt[1:], nan=0.0)))])


def nw(x, lags):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n, mu = len(x), x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu, mu / np.sqrt(s / n), n


def part_a():
    H = (5, 10, 21, 63)
    sets = [("long trigger (a tape green, u crosses up)", LONG), ("short trigger (a tape red, u crosses down)", SHORT),
            ("short trigger, both tapes red", SHORT2), ("u crosses up, no tape condition", CROSS),
            ("u crosses down, no tape condition", CROSS_DN), ("a tape green (any day)", G & ok),
            ("every stock-day (unconditional)", ok)]
    res = {}
    for h in H:
        t = np.arange(T_ - h - 1)
        ex = (np.exp(C[t + 1 + h] - C[t + 1]) - 1) - (np.exp(MK[t + 1 + h] - MK[t + 1]) - 1)[:, None]
        for name, ev in sets:
            m = ev[t] & MEM[t]
            cnt = m.sum(1)
            day = np.where(cnt > 0, np.where(m, ex, 0).sum(1) / np.maximum(cnt, 1), np.nan)
            for per, sel in (("2007–16", dates[t] <= CUT), ("2017–26", dates[t] > CUT),
                             ("2017–21", (dates[t] > CUT) & (dates[t].year <= 2021)), ("2022–26", dates[t].year >= 2022)):
                sel = sel & (dates[t] >= pd.Timestamp("2007-01-01"))
                mu, tt, nd = nw(day[sel], h)
                res[(name, h, per)] = dict(mean=mu, t=tt, events=int(cnt[sel].sum()), days=nd,
                                           hit=float((np.where(m, ex, np.nan)[sel] > 0).sum() / max(1, cnt[sel].sum())))
    return res, sets, H


# ---------------------------------------------------------------- the book, with Anumaan timing
def simulate(entry=None, exit_=None, proceeds="cash", rf=RF, cost=COST):
    """entry: None | (kind "cross"|"state", solid bool); exit_: None | "either" | "both"."""
    rfd = X.RF_D(rf)
    LG = LONG_S if (entry and entry[1]) else LONG
    ST = STATE_S if (entry and entry[1]) else STATE
    SX = {None: None, "either": SHORT, "both": SHORT2}[exit_]
    pos, wait, ban, pend = {}, {}, {}, set()
    cash = 1.0
    trades, vpre, vpost, buys = [], {}, np.full(T_, np.nan), []
    kcur = None

    def close_pos(j, t, why):
        nonlocal cash
        p = pos.pop(j)
        cash += p[0] * (1 - cost)
        trades.append(dict(j=j, buy=p[5], sell=t, ret=float(np.exp(C[t, j] - p[1]) - 1), v_in=p[6], v_out=p[0],
                           mae=float(np.exp(min(p[7], C[t, j]) - p[1]) - 1), mfe=float(np.exp(p[8] - p[1]) - 1), why=why))
        if why == "signal":
            ban[j] = X.REB_AFTER[t]

    def open_pos(j, t, budget, k):
        net = budget * (1 - cost)
        pos[j] = [net, C[t, j], C[t, j], 0.0, C[t, j], t, net, C[t, j], C[t, j]]
        buys.append(dict(j=j, k=k, t=t, vs_month_end=float(np.exp(C[t, j] - C[X.MONTHS[k]["e1"], j]) - 1)))

    def pick(k, n, excl):
        out = []
        for j in X.MONTHS[k]["order"]:
            if len(out) >= n:
                break
            if j in excl or ban.get(j, -1) > k:
                continue
            out.append(j)
        return out

    for t in range(X.T0, X.T1 + 1):
        exited = 0
        if t > X.T0:
            for j, p in pos.items():
                p[0] *= np.exp(C[t, j] - C[t - 1, j])
                p[7] = min(p[7], C[t, j]); p[8] = max(p[8], C[t, j])
            cash *= 1 + rfd
            for j in wait:
                wait[j] *= 1 + rfd
            for j in list(pend):
                if j in pos:
                    close_pos(j, t, "signal")
                    exited += 1
            pend.clear()
        if t in X.REB:
            k = kcur = X.REB[t]
            m = X.MONTHS[k]
            vpre[k] = sum(p[0] for p in pos.values()) + cash + sum(wait.values())
            cash += sum(wait.values())
            dropped = len(wait)
            wait.clear()
            for j in list(pos):
                if not (m["rank"].get(j, np.inf) <= K):
                    close_pos(j, t, "rank")
            need = N - len(pos)
            fresh = pick(k, need, pos) if need > 0 else []
            if fresh:
                b = cash / len(fresh)
                cash = 0.0
                for j in fresh:
                    now = entry is None or LG[m["i"], j] or (entry[0] == "state" and ST[m["i"], j])
                    if now:
                        open_pos(j, t, b, k)
                    else:
                        wait[j] = b
            elif cash > 1e-12 and pos:
                tv = sum(p[0] for p in pos.values())
                for p in pos.values():
                    p[0] += cash * p[0] / tv
                cash = 0.0
            if k > 0:
                buys.append(dict(j=-1, k=k, t=t, dropped=dropped))
        else:
            if wait:
                for j in list(wait):
                    if LG[t - 1, j]:
                        open_pos(j, t, wait.pop(j), kcur)
            if proceeds == "refill" and exited and kcur is not None:
                fresh = pick(kcur, N - len(pos) - len(wait), set(pos) | set(wait))
                if fresh:
                    b = cash / len(fresh)
                    cash = 0.0
                    for j in fresh:
                        open_pos(j, t, b, kcur)
        for j, p in pos.items():
            p[2] = max(p[2], C[t, j])
        if SX is not None:
            for j, p in pos.items():
                if p[5] != t and SX[t, j]:
                    pend.add(j)
        vpost[t] = sum(p[0] for p in pos.values()) + cash + sum(wait.values())
    for j in list(pos):
        close_pos(j, X.T1, "end")
    vpre[len(X.MONTHS)] = vpost[X.T1]
    ks = range(len(X.MONTHS))
    mon = pd.DataFrame(dict(k=list(ks), sig=[X.MONTHS[k]["sig"] for k in ks], entry=[dates[X.MONTHS[k]["e1"]] for k in ks],
                            exit=[dates[X.MONTHS[k]["e2"]] for k in ks], ret=[vpre[k + 1] / vpre[k] - 1 for k in ks],
                            bench=[X.MONTHS[k]["bench"] for k in ks]))
    mon["ex"] = mon["ret"] - mon["bench"]
    tr = pd.DataFrame(trades)
    tr["buy_d"], tr["sell_d"] = dates[tr["buy"].to_numpy()], dates[tr["sell"].to_numpy()]
    tr["days"] = tr["sell"] - tr["buy"]
    tr["why"] = tr["why"].replace({"signal": "stop"})          # counted as rule exits by v18's measure
    return dict(mon=mon, daily=pd.Series(vpost, index=dates).iloc[X.T0:X.T1 + 1], trades=tr, vpre=vpre, buys=pd.DataFrame(buys))


B_VARIANTS = {"B1 cross": ("cross", False), "B2 state or cross": ("state", False),
              "B3 cross, solid tape": ("cross", True), "B4 state or cross, solid tape": ("state", True)}
C_VARIANTS = {"C1 short trigger · cash": ("either", "cash"), "C2 short trigger · buy at once": ("either", "refill"),
              "C3 both tapes red · cash": ("both", "cash"), "C4 both tapes red · buy at once": ("both", "refill")}


def both(res, rf=RF):
    return X.measure(res, "design", rf), X.measure(res, "second", rf)


def entry_stats(res, which):
    b = res["buys"]
    sel = X.MONTHS
    lo, hi = (pd.Timestamp("2007-01-01"), CUT) if which == "design" else (CUT, pd.Timestamp("2100-01-01"))
    bb = b[b["j"] >= 0]
    bb = bb[[lo < dates[t] <= hi for t in bb["t"]]]
    dr = b[b["j"] < 0]
    dr = dr[[lo < dates[t] <= hi for t in dr["t"]]]
    n_buy, n_drop = len(bb), dr["dropped"].sum()
    late = bb[bb["t"] > [sel[k]["e1"] for k in bb["k"]]]
    return dict(price=bb["vs_month_end"].mean(), late_price=late["vs_month_end"].mean() if len(late) else np.nan,
                late_share=len(late) / max(1, n_buy), never=n_drop / max(1, n_buy + n_drop),
                wait=float(np.mean([t - sel[k]["e1"] for t, k in zip(late["t"], late["k"])])) if len(late) else np.nan)


if __name__ == "__main__":
    t0 = time.time()
    L = ["# v19 · results", "", "Choices and verdicts as PROTOCOL.md fixes them, computed in `run.py`. Anumaan readings: `signals.py`.", ""]
    # ---- part A
    res, sets, H = part_a()
    print(f"part A [{time.time() - t0:.0f}s]", flush=True)
    L += ["## Part A · the triggers on their own", "",
          "Mean excess return over the equal-weight U500, from the close after the trigger. t: Newey-West on the daily "
          "average across triggers (lags = horizon). Stocks in the U500 of the latest month-end.", ""]
    for per in ("2007–16", "2017–26", "2017–21", "2022–26"):
        L += [f"### {per}", "", "| Reading | Triggers | " + " | ".join(f"{h} sessions" for h in H) + " | Hit rate (10) |",
              "|---|---|" + "---|" * len(H) + "---|"]
        for name, _ in sets:
            cells = [f"{res[(name, h, per)]['mean']:+.2%} (t {res[(name, h, per)]['t']:.1f})" for h in H]
            L.append(f"| {name} | {res[(name, 10, per)]['events']:,} | " + " | ".join(cells) + f" | {res[(name, 10, per)]['hit']:.0%} |")
        L.append("")
    lg = [res[("long trigger (a tape green, u crosses up)", 10, p)] for p in ("2007–16", "2017–26")]
    sh = [res[("short trigger (a tape red, u crosses down)", 10, p)] for p in ("2007–16", "2017–26")]
    a_long = lg[0]["mean"] > 0 and lg[1]["mean"] > 0 and lg[1]["t"] >= 2.0
    a_short = sh[0]["mean"] < 0 and sh[1]["mean"] < 0 and sh[1]["t"] <= -2.0
    L += [f"**Long trigger: {'HAS AN EDGE' if a_long else 'NO EDGE'}** (10 sessions: 2007–16 {lg[0]['mean']:+.2%}, 2017–26 "
          f"{lg[1]['mean']:+.2%}, t {lg[1]['t']:.2f}). **Short trigger: {'HAS AN EDGE' if a_short else 'NO EDGE'}** "
          f"(2007–16 {sh[0]['mean']:+.2%}, 2017–26 {sh[1]['mean']:+.2%}, t {sh[1]['t']:.2f}).", ""]

    # ---- the book
    base = simulate()
    bd, b2 = both(base)
    xb = X.simulate()
    assert np.allclose(base["mon"]["ret"], xb["mon"]["ret"]), "baseline differs from v18's"
    print(f"baseline matches v18 [{time.time() - t0:.0f}s]", flush=True)
    L += [f"**Baseline** (the live book, v18's simulator): 2007–16 Sharpe {bd['sharpe']:.2f}, worst fall {bd['worst']:.0%}, "
          f"excess {bd['ex']:+.1%} (t {bd['t']:.2f}) · 2017–26 Sharpe {b2['sharpe']:.2f}, worst fall {b2['worst']:.0%}, excess "
          f"{b2['ex']:+.1%} (t {b2['t']:.2f}).", ""]
    KD = ["sharpe", "worst", "cagr", "ex", "t", "trades", "exits", "win", "worst_tr"]
    K2 = ["sharpe", "worst", "cagr", "ex", "t", "h1", "h2", "trades", "exits", "worst_tr"]
    RUNS, RUNS0 = {}, {}
    for name, v in B_VARIANTS.items():
        RUNS[name] = simulate(entry=v)
        RUNS0[name] = simulate(entry=v, rf=0.0)
    for name, (ex_, pr) in C_VARIANTS.items():
        RUNS[name] = simulate(exit_=ex_, proceeds=pr)
        RUNS0[name] = simulate(exit_=ex_, proceeds=pr, rf=0.0)
    DN = "D Anumaan-timed book (B1 entry + C1 exit)"
    RUNS[DN] = simulate(entry=("cross", False), exit_="either")
    RUNS0[DN] = simulate(entry=("cross", False), exit_="either", rf=0.0)
    M = {n: both(v) for n, v in RUNS.items()}
    M0 = {n: both(v, 0.0) for n, v in RUNS0.items()}
    print(f"book variants [{time.time() - t0:.0f}s]", flush=True)
    verdicts = {}
    for part, names, title in (("B", list(B_VARIANTS), "Part B · timing the buys"), ("C", list(C_VARIANTS), "Part C · the short trigger as an exit"),
                               ("D", [DN], "Part D · the Anumaan-timed book")):
        if part == "D":
            v, s = DN, M[DN][0]
            ok = True
        else:
            v, s, ok = X.choose([(n, M[n][0]) for n in names], bd)
        s2 = M[v][1]
        ships = ok and X.verdict(s2, b2) if part != "D" else X.verdict(s2, b2)
        verdicts[part] = (v, ships)
        L += [f"## {title}", "", "### Books entered 2007–2016", "", X.table([("**baseline**", bd)] + [(n, M[n][0]) for n in names], KD), "",
              "### Books entered 2017–2026", "", X.table([("**baseline**", b2)] + [(n, M[n][1]) for n in names], K2), ""]
        if part in ("B", "D"):
            L += ["What the timed buys paid against buying at the month-end (negative = cheaper):", "",
                  "| Variant | Period | Average buy vs month-end | Bought later than month-end | Those, vs month-end | Their wait (sessions) | Never bought |",
                  "|---|---|---|---|---|---|---|"]
            for n in names:
                for p_ in ("design", "second"):
                    es = entry_stats(RUNS[n], p_)
                    L.append(f"| {n} | {'2007–16' if p_ == 'design' else '2017–26'} | {es['price']:+.2%} | {es['late_share']:.0%} | "
                             f"{es['late_price']:+.2%} | {es['wait']:.1f} | {es['never']:.0%} |")
            L.append("")
        if part != "D":
            L.append(f"**Chosen on 2007–16: {v}** (Sharpe {s['sharpe']:.2f} vs {bd['sharpe']:.2f}; worst fall {s['worst']:.0%} vs "
                     f"{bd['worst']:.0%}) → {'beats the baseline on both' if ok else 'does NOT beat the baseline on both: the part fails here'}.")
        L += ["", f"**{v}: {'SHIPS' if ships else 'DOES NOT SHIP'}** - 2017–26 Sharpe {s2['sharpe']:.2f} vs {b2['sharpe']:.2f}, worst "
                  f"fall {s2['worst']:.0%} vs {b2['worst']:.0%}, excess {s2['ex']:+.1%} (t {s2['t']:.2f}; 2017–21 {s2['h1']:+.0%}, "
                  f"2022–26 {s2['h2']:+.0%}).", ""]
    L += ["## With cash at 0% (information)", "", "| Variant | 2007–16 Sharpe | 2017–26 Sharpe | 2017–26 excess |", "|---|---|---|---|"]
    bd0, b20 = both(base, 0.0)
    L.append(f"| baseline | {bd0['sharpe']:.2f} | {b20['sharpe']:.2f} | {b20['ex']:+.1%} |")
    for n in M0:
        L.append(f"| {n} | {M0[n][0]['sharpe']:.2f} | {M0[n][1]['sharpe']:.2f} | {M0[n][1]['ex']:+.1%} |")
    L += ["", "## Verdict", "", f"* Part A · long trigger: **{'edge' if a_long else 'no edge'}**; short trigger: **{'edge' if a_short else 'no edge'}**"]
    for p_ in "BCD":
        L.append(f"* Part {p_}: {verdicts[p_][0]} → **{'ships' if verdicts[p_][1] else 'does not ship'}**")
    if not any(v[1] for v in verdicts.values()):
        L.append("* **Nothing ships.** The live book keeps its rule.")
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-7:]))
    print(f"done [{time.time() - t0:.0f}s]")
