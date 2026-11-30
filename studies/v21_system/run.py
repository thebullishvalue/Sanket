"""v21 - stages 1-4 of PROTOCOL.md, choices and verdicts in code.

    SANKET_STORE=<dir> VAAYDO_DATA=<dir> python3 studies/v21_system/run.py <Vaaydo checkout>

Needs features.py's $SANKET_STORE/v21_feat.npz, v17's fno_members.parquet and v18's panels; reuses v18's simulator data
and measures (the live book reproduces to the decimal). Writes out/results.md and out/stage*.csv.
"""
import importlib.util, itertools, os, sys, time
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("v18", os.path.join(ROOT, "studies", "v18_exits", "run.py"))
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
VA = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None

STORE, OUT = X.STORE, os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
C, r, dates, E = X.C, X.r, X.dates, X.E
T_, M_ = X.T, X.M
CUT, COST, RF, N, K = X.CUT, X.COST, X.RF, X.N, X.K
MONTHS = X.MONTHS

# ---------------------------------------------------------------- characteristics
Z = np.load(os.path.join(STORE, "v21_feat.npz"), allow_pickle=True)
assert list(Z["cols"]) == list(E.P.ids)
RAW = {k: Z[k] for k in ("D_T", "D_u", "D_E", "D_ladX", "D_mid", "D_risk", "W_T", "W_u", "X_dd52")}
LAST = {k: pd.DataFrame(v).ffill().to_numpy(np.float32) for k, v in RAW.items()}      # the latest reading at a session
M_E, M_T = Z["M_E"], Z["M_T"]
VOL63 = pd.DataFrame(r).rolling(63, min_periods=40).std().to_numpy(np.float32)
FACTORS = ["mom61", "resmom", "mom121", "hi52", "dT", "wT", "dE", "lowvol", "dip21", "ladDip", "wU", "uDip"]
FNAME = dict(mom61="momentum 6-1", resmom="residual momentum", mom121="momentum 12-1", hi52="near 52w high", dT="daily trend tape",
             wT="weekly trend tape", dE="daily exposure dial", lowvol="low volatility", dip21="1-month dip", ladDip="ladder dip",
             wU="weekly surprise", uDip="daily dip (−u)")


def table_at(i):
    """the U500 at session i with the twelve characteristics, as percentile ranks (higher = better)"""
    if i not in E.members:
        E.members[i] = E._members(i)
    rk = E.rank(i)
    if rk is None:
        return None
    j = np.array([X.col[x] for x in rk["id"]])
    f = pd.DataFrame(index=j)
    f["mom61"], f["resmom"] = rk["mom61"].to_numpy(), rk["resmom"].to_numpy()
    f["mom121"] = np.exp(C[i - 21, j] - C[i - 252, j]) - 1
    f["hi52"] = LAST["X_dd52"][i, j]
    f["dT"], f["wT"], f["dE"] = LAST["D_T"][i, j], LAST["W_T"][i, j], LAST["D_E"][i, j]
    f["lowvol"] = -VOL63[i, j]
    f["dip21"] = -(np.exp(C[i, j] - C[i - 21, j]) - 1)
    f["ladDip"], f["wU"], f["uDip"] = -LAST["D_ladX"][i, j], LAST["W_u"][i, j], -LAST["D_u"][i, j]
    return f.rank(pct=True)


def order_of(pct, subset):
    s = pct[list(subset)].mean(axis=1, skipna=True).dropna()
    s = s.sort_values(ascending=False, kind="mergesort")
    j = s.index.to_numpy()
    return j, dict(zip(j.tolist(), range(1, len(j) + 1)))


PCT = {k: table_at(m["i"]) for k, m in enumerate(MONTHS)}
MID = {}                      # month k -> the session 10 after its month-end, if the next trade is later
for k, m in enumerate(MONTHS):
    im = m["i"] + 10
    if im + 1 < m["e2"]:
        MID[k] = im
PCT_MID = {}

# ---------------------------------------------------------------- buy filters, entry gates, exposure
def flt(name, i, j):
    if name == "none":
        return True
    v = {"dT>0": ("D_T", lambda x: x > 0), "dT>=-0.5": ("D_T", lambda x: x >= -0.5), "risk not stressed": ("D_risk", lambda x: x != 2),
         "wT>0": ("W_T", lambda x: x > 0), "within 30% of 52w high": ("X_dd52", lambda x: x >= -0.30), "dE>=0.5": ("D_E", lambda x: x >= 0.5)}[name]
    x = LAST[v[0]][i, j]
    return True if not np.isfinite(x) else bool(v[1](x))


FILTERS = ["none", "dT>0", "dT>=-0.5", "risk not stressed", "wT>0", "within 30% of 52w high", "dE>=0.5"]
traded = np.isfinite(r)
du = np.where(traded, RAW["D_u"], np.nan)
uprev = pd.DataFrame(du).ffill().shift(1).to_numpy()
with np.errstate(invalid="ignore"):
    GATES = {"month-end": None, "after daily u < 0": traded & (du < 0), "after u crosses below 0": traded & (uprev >= 0) & (du < 0),
             "after a close below the midline": traded & (RAW["D_mid"] == -1)}
EXPO = ["all", "market dial", "half when market trend < 0"]


# ---------------------------------------------------------------- the book
def simulate(subset, filt="none", gate="month-end", mid=False, rf=RF, cost=COST, veto=None, blend=None):
    """veto(k, j) -> True to skip buying j at month k; blend(k, pct) -> new score Series (VAAYDO)."""
    rfd = X.RF_D(rf)
    G = GATES[gate]
    events = {}
    for k, m in enumerate(MONTHS):
        pct = PCT[k]
        if blend is not None:
            s = blend(k, pct[list(subset)].mean(axis=1, skipna=True)).dropna().sort_values(ascending=False, kind="mergesort")
            o = s.index.to_numpy(); rk = dict(zip(o.tolist(), range(1, len(o) + 1)))
        else:
            o, rk = order_of(pct, subset)
        events[m["e1"]] = (k, m["i"], o, rk, True)
        if mid and k in MID:
            im = MID[k]
            if im not in PCT_MID:
                PCT_MID[im] = table_at(im)
            o2, rk2 = order_of(PCT_MID[im], subset)
            events[im + 1] = (k, im, o2, rk2, False)
    pos, wait, ban = {}, {}, {}
    cash = 1.0
    trades, vpre, vpost = [], {}, np.full(T_, np.nan)
    cur = None

    def close_pos(j, t, why):
        nonlocal cash
        p = pos.pop(j)
        cash += p[0] * (1 - cost)
        trades.append(dict(j=j, buy=p[1], sell=t, ret=float(np.exp(C[t, j] - p[2]) - 1), v_in=p[3], v_out=p[0],
                           mae=float(np.exp(min(p[4], C[t, j]) - p[2]) - 1), mfe=float(np.exp(p[5] - p[2]) - 1), why=why))

    def open_pos(j, t, b):
        net = b * (1 - cost)
        pos[j] = [net, t, C[t, j], net, C[t, j], C[t, j]]

    for t in range(X.T0, X.T1 + 1):
        if t > X.T0:
            for j, p in pos.items():
                p[0] *= np.exp(C[t, j] - C[t - 1, j]); p[4] = min(p[4], C[t, j]); p[5] = max(p[5], C[t, j])
            cash *= 1 + rfd
            for j in wait:
                wait[j] *= 1 + rfd
        if t in events:
            k, i, o, rk, monthly = events[t]
            cur = (k, i, o, rk)
            if monthly:
                vpre[k] = sum(p[0] for p in pos.values()) + cash + sum(wait.values())
            cash += sum(wait.values()); wait.clear()
            for j in list(pos):
                if not (rk.get(j, np.inf) <= K):
                    close_pos(j, t, "rank")
            need = N - len(pos)
            fresh = []
            if need > 0:
                for j in o:
                    if len(fresh) >= need:
                        break
                    if j in pos or not flt(filt, i, j) or (veto is not None and veto(k, j)):
                        continue
                    fresh.append(j)
            if fresh:
                b = cash / len(fresh); cash = 0.0
                for j in fresh:
                    if G is None or G[i, j]:
                        open_pos(j, t, b)
                    else:
                        wait[j] = b
            elif cash > 1e-12 and pos:
                tv = sum(p[0] for p in pos.values())
                for p in pos.values():
                    p[0] += cash * p[0] / tv
                cash = 0.0
        elif wait:
            for j in list(wait):
                if G[t - 1, j]:
                    open_pos(j, t, wait.pop(j))
        vpost[t] = sum(p[0] for p in pos.values()) + cash + sum(wait.values())
    for j in list(pos):
        close_pos(j, X.T1, "end")
    vpre[len(MONTHS)] = vpost[X.T1]
    ks = range(len(MONTHS))
    mon = pd.DataFrame(dict(k=list(ks), sig=[MONTHS[k]["sig"] for k in ks], entry=[dates[MONTHS[k]["e1"]] for k in ks],
                            exit=[dates[MONTHS[k]["e2"]] for k in ks], ret=[vpre[k + 1] / vpre[k] - 1 for k in ks],
                            bench=[MONTHS[k]["bench"] for k in ks]))
    mon["ex"] = mon["ret"] - mon["bench"]
    tr = pd.DataFrame(trades)
    tr["buy_d"], tr["sell_d"] = dates[tr["buy"].to_numpy()], dates[tr["sell"].to_numpy()]
    tr["days"] = tr["sell"] - tr["buy"]
    return dict(mon=mon, daily=pd.Series(vpost, index=dates).iloc[X.T0:X.T1 + 1], trades=tr, vpre=vpre)


def expose(base, how, rf=RF, cost=COST):
    """the book's names in the book's proportions, x of the value; the rest in cash (as v18's overlay)"""
    if how == "all":
        return base
    rfd = X.RF_D(rf)
    vp, d = base["vpre"], base["daily"]
    dv = d.to_numpy(); i0 = X.T0
    W, x0, pre, daily, xs = 1.0, 1.0, {0: 1.0}, np.full(len(dv), np.nan), []
    for k, m in enumerate(MONTHS):
        i = m["i"]
        x = float(np.clip(M_E[i], 0, 1)) if how == "market dial" and np.isfinite(M_E[i]) else (0.5 if how != "market dial" and np.isfinite(M_T[i]) and M_T[i] < 0 else 1.0)
        xs.append(x)
        e1, e2 = m["e1"], m["e2"]
        c_k = 1 - dv[e1 - i0] / vp[k]
        W *= 1 - abs(x - x0) * cost
        inv, cs = W * x * (1 - c_k), W * (1 - x)
        for t in range(e1 + 1, e2 + 1):
            inv *= (vp[k + 1] if t == e2 else dv[t - i0]) / dv[t - 1 - i0]
            cs *= 1 + rfd
            daily[t - i0] = inv + cs
        W = inv + cs; pre[k + 1] = W; x0 = x
    daily[0] = 1.0
    mon = base["mon"].copy()
    mon["ret"] = [pre[k + 1] / pre[k] - 1 for k in range(len(MONTHS))]
    mon["ex"] = mon["ret"] - mon["bench"]
    mon["x"] = xs
    return dict(mon=mon, daily=pd.Series(daily, index=d.index).ffill(), trades=base["trades"], vpre=pre)


def both(res, rf=RF):
    return X.measure(res, "design", rf), X.measure(res, "second", rf)


LIVE = ("mom61", "resmom")


def _s1(subset):
    res = simulate(subset)
    d, s = both(res)
    return subset, d, s, res["mon"]["ret"].to_numpy()


def _s2(args):
    subset, filt, gate = args
    base = simulate(subset, filt=filt, gate=gate)
    out = []
    for ex in EXPO:
        res = expose(base, ex)
        d, s = both(res)
        out.append(((subset, filt, gate, ex), d, s, res["mon"]["ret"].to_numpy()))
    return out


def paired(a, b, sel):
    x = (a - b)[sel]
    return x.mean() * 12, X.nw_t(x)


if __name__ == "__main__":
    t0 = time.time()
    mon0 = simulate(LIVE)
    assert np.allclose(mon0["mon"]["ret"], X.simulate()["mon"]["ret"]), "the live ranking does not reproduce v18's baseline"
    print(f"live book reproduces [{time.time() - t0:.0f}s]", flush=True)
    sig = mon0["mon"]["sig"]
    SEL = {"design": (mon0["mon"]["exit"] <= CUT).to_numpy(), "second": (mon0["mon"]["entry"] > CUT).to_numpy()}
    H1 = SEL["second"] & (sig.dt.year <= 2021).to_numpy()
    H2 = (sig.dt.year >= 2022).to_numpy()
    live_d, live_s = both(mon0)
    LIVE_RET = mon0["mon"]["ret"].to_numpy()
    L = ["# v21 · results", "", "Choices and verdicts as PROTOCOL.md fixes them, computed in `run.py`. Every book holds 20 names; "
         "excess is over the equal-weight U500, net of 0.40% a side; cash earns 6% a year.", "",
         f"**The live book:** 2007–16 excess {live_d['ex']:+.1%} (t {live_d['t']:.2f}), Sharpe {live_d['sharpe']:.2f}, worst fall "
         f"{live_d['worst']:.0%} · 2017–26 excess {live_s['ex']:+.1%} (t {live_s['t']:.2f}), Sharpe {live_s['sharpe']:.2f}, worst fall "
         f"{live_s['worst']:.0%}.", ""]

    # ---- stage 1
    subsets = [s for n in range(1, 5) for s in itertools.combinations(FACTORS, n)]
    with mp.get_context("fork").Pool(4) as pool:
        S1 = pool.map(_s1, subsets, chunksize=8)
    print(f"stage 1: {len(S1)} rankings [{time.time() - t0:.0f}s]", flush=True)
    df1 = pd.DataFrame([dict(ranking=" + ".join(FNAME[f] for f in s), n=len(s), t1=d["t"], ex1=d["ex"], sh1=d["sharpe"], dd1=d["worst"],
                             t2=s2["t"], ex2=s2["ex"], sh2=s2["sharpe"], dd2=s2["worst"], buys2=s2["trades"] / 2) for s, d, s2, _ in S1])
    df1.to_csv(os.path.join(OUT, "stage1.csv"), index=False)
    best1 = max(S1, key=lambda z: z[1]["t"])
    from scipy.stats import spearmanr
    rho1 = spearmanr(df1["t1"], df1["t2"]).correlation
    top = df1.nlargest(20, "t1")
    L += ["## Stage 1 · the ranking (793 rankings)", "",
          f"Chosen (highest 2007–16 t): **{' + '.join(FNAME[f] for f in best1[0])}**. Rank correlation of 2007–16 t with 2017–26 t "
          f"across all 793: {rho1:.2f}. The top 20 by 2007–16 t averaged {top['ex1'].mean():+.1%} a year then and "
          f"{top['ex2'].mean():+.1%} in 2017–26 (the live ranking: {live_d['ex']:+.1%} and {live_s['ex']:+.1%}).", "",
          "| Ranking | 2007–16 excess | t | 2017–26 excess | t | Sharpe | Worst fall |", "|---|---|---|---|---|---|---|"]
    live_row = df1[df1["ranking"] == "momentum 6-1 + residual momentum"].iloc[0]
    for _, rr in pd.concat([top, live_row.to_frame().T]).iterrows():
        nm = rr["ranking"] + (" **(live)**" if rr["ranking"] == "momentum 6-1 + residual momentum" else "")
        L.append(f"| {nm} | {rr['ex1']:+.1%} | {rr['t1']:.2f} | {rr['ex2']:+.1%} | {rr['t2']:.2f} | {rr['sh2']:.2f} | {rr['dd2']:.0%} |")
    L += ["", "Each characteristic alone:", "", "| Characteristic | 2007–16 excess | t | 2017–26 excess | t |", "|---|---|---|---|---|"]
    for _, rr in df1[df1["n"] == 1].sort_values("t1", ascending=False).iterrows():
        L.append(f"| {rr['ranking']} | {rr['ex1']:+.1%} | {rr['t1']:.2f} | {rr['ex2']:+.1%} | {rr['t2']:.2f} |")
    L.append("")

    # ---- stage 2
    jobs = [(s, f, g) for s in dict.fromkeys([best1[0], LIVE]) for f in FILTERS for g in GATES]
    with mp.get_context("fork").Pool(4) as pool:
        S2 = [z for part in pool.map(_s2, jobs, chunksize=2) for z in part]
    print(f"stage 2: {len(S2)} systems [{time.time() - t0:.0f}s]", flush=True)
    best2 = max(S2, key=lambda z: z[1]["t"])
    df2 = pd.DataFrame([dict(ranking="live" if v[0] == LIVE else "stage 1", filter=v[1], entry=v[2], exposure=v[3], t1=d["t"], ex1=d["ex"], sh1=d["sharpe"],
                             dd1=d["worst"], t2=s2["t"], ex2=s2["ex"], sh2=s2["sharpe"], dd2=s2["worst"]) for v, d, s2, _ in S2])
    df2.to_csv(os.path.join(OUT, "stage2.csv"), index=False)
    rho2 = spearmanr(df2["t1"], df2["t2"]).correlation
    L += ["## Stage 2 · around the ranking (filter × entry × exposure)", "",
          f"Chosen: **{'live' if best2[0][0] == LIVE else 'stage-1'} ranking · filter: {best2[0][1]} · entry: {best2[0][2]} · exposure: "
          f"{best2[0][3]}**. Rank correlation 2007–16 → 2017–26: {rho2:.2f}.", "",
          "| Ranking | Filter | Entry | Exposure | 2007–16 excess | t | 2017–26 excess | t | Sharpe | Worst fall |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, rr in df2.nlargest(20, "t1").iterrows():
        L.append(f"| {rr['ranking']} | {rr['filter']} | {rr['entry']} | {rr['exposure']} | {rr['ex1']:+.1%} | {rr['t1']:.2f} | {rr['ex2']:+.1%} | "
                 f"{rr['t2']:.2f} | {rr['sh2']:.2f} | {rr['dd2']:.0%} |")
    L += ["", "Each choice on its own, on the live ranking (the others at none / month-end / all):", "",
          "| Change | 2007–16 excess | t | 2017–26 excess | t | Sharpe | Worst fall |", "|---|---|---|---|---|---|---|"]
    lv = df2[df2["ranking"] == "live"]
    for col_, default, vals in (("filter", "none", FILTERS), ("entry", "month-end", list(GATES)), ("exposure", "all", EXPO)):
        for v in vals:
            q = lv[(lv["filter"] == ("none" if col_ != "filter" else v)) & (lv["entry"] == ("month-end" if col_ != "entry" else v)) &
                   (lv["exposure"] == ("all" if col_ != "exposure" else v))]
            if len(q):
                rr = q.iloc[0]
                L.append(f"| {col_}: {v} | {rr['ex1']:+.1%} | {rr['t1']:.2f} | {rr['ex2']:+.1%} | {rr['t2']:.2f} | {rr['sh2']:.2f} | {rr['dd2']:.0%} |")
    L.append("")

    # ---- stage 3
    sub, filt, gate, ex = best2[0]
    cands = {}
    for mid in (False, True):
        res = expose(simulate(sub, filt=filt, gate=gate, mid=mid), ex)
        cands[mid] = (res, *both(res))
    pick = max(cands, key=lambda m: cands[m][1]["t"])
    res, d3, s3 = cands[pick]
    L += ["## Stage 3 · how often", "", "| Cadence | 2007–16 excess | t | 2017–26 excess | t | Sharpe | Worst fall | Trades / yr |", "|---|---|---|---|---|---|---|---|"]
    for mid in (False, True):
        _, d_, s_ = cands[mid]
        L.append(f"| {'monthly + mid-month' if mid else 'monthly'} | {d_['ex']:+.1%} | {d_['t']:.2f} | {s_['ex']:+.1%} | {s_['t']:.2f} | "
                 f"{s_['sharpe']:.2f} | {s_['worst']:.0%} | {s_['trades']:.0f} |")
    L.append("")
    final = dict(ranking=" + ".join(FNAME[f] for f in sub), filter=filt, entry=gate, exposure=ex, cadence="monthly + mid-month" if pick else "monthly")

    # ---- the judgement
    ret = res["mon"]["ret"].to_numpy()
    dm, dt_ = paired(ret, LIVE_RET, SEL["second"])
    d1m, _ = paired(ret, LIVE_RET, H1)
    d2m, _ = paired(ret, LIVE_RET, H2)
    c = [s3["ex"] > live_s["ex"] and s3["t"] >= 2.0 and s3["h1"] > 0 and s3["h2"] > 0, s3["sharpe"] > live_s["sharpe"],
         s3["worst"] >= live_s["worst"], d1m > 0 and d2m > 0, dt_ >= 1.65]
    same = final["ranking"] == "momentum 6-1 + residual momentum" and filt == "none" and gate == "month-end" and ex == "all" and not pick
    verdict = ("the live book itself was chosen: nothing to ship" if same else "SUPERIOR - ships" if all(c) else
               "better on 2017-26 but not proven" if all(c[:4]) else "NOT superior")
    L += ["## The judgement: the chosen system against the live book, 2017–2026", "",
          "**The chosen system:** " + " · ".join(f"{k}: {v}" for k, v in final.items()), "",
          "| | Excess / yr | t | Sharpe | Worst fall | Book / yr | 2017–21 | 2022–26 | Trades / yr |", "|---|---|---|---|---|---|---|---|---|",
          f"| live book | {live_s['ex']:+.1%} | {live_s['t']:.2f} | {live_s['sharpe']:.2f} | {live_s['worst']:.0%} | {live_s['cagr']:+.1%} | {live_s['h1']:+.0%} | {live_s['h2']:+.0%} | {live_s['trades']:.0f} |",
          f"| chosen system | {s3['ex']:+.1%} | {s3['t']:.2f} | {s3['sharpe']:.2f} | {s3['worst']:.0%} | {s3['cagr']:+.1%} | {s3['h1']:+.0%} | {s3['h2']:+.0%} | {s3['trades']:.0f} |", "",
          f"Monthly difference (chosen − live), 2017–26: {dm:+.1%} a year, t {dt_:.2f} · 2017–21 {d1m:+.1%} · 2022–26 {d2m:+.1%}.", "",
          "Tests: " + " · ".join(f"{n} {'✓' if ok else '✗'}" for n, ok in zip(("1 excess", "2 Sharpe", "3 worst fall", "4 both halves", "5 t ≥ 1.65"), c)),
          "", f"**Verdict: {verdict}.**", ""]

    # ---- stage 4: VAAYDO
    if VA is not None:
        sys.path.insert(0, VA)
        from vaaydo import signal as SG                               # noqa: E402
        fe = pd.read_parquet(os.path.join(os.environ["VAAYDO_DATA"], "panels", "features_legacy.parquet"))
        fe["date"] = pd.to_datetime(fe["date"])
        oi = pd.read_parquet(os.path.join(VA, "data", "opi_inputs.parquet")); oi["date"] = pd.to_datetime(oi["date"])
        inputs = pd.concat([fe[["date", "symbol", *SG.INPUTS]], oi[["date", "symbol", *SG.INPUTS]]]).drop_duplicates(["date", "symbol"], keep="last")
        inputs = inputs[~inputs["symbol"].isin(SG.INDICES)]
        sc = SG.scores(inputs).dropna(subset=["score"])
        fm = pd.read_parquet(os.path.join(STORE, "fno_members.parquet")); fm["date"] = pd.to_datetime(fm["date"])
        sym2id = fm.groupby("symbol")["id"].last()
        sc["j"] = sc["symbol"].map(sym2id).map(X.col)
        sc = sc.dropna(subset=["j"])
        sdates = np.sort(sc["date"].unique())
        OPT = {}
        for k, m in enumerate(MONTHS):
            p = np.searchsorted(sdates, np.datetime64(m["sig"]), side="right") - 1
            if p < 0 or m["sig"] < pd.Timestamp("2019-07-01"):
                continue
            day = sc[sc["date"] == sdates[p]]
            if (m["sig"] - pd.Timestamp(sdates[p])).days > 10:
                continue
            OPT[k] = day.drop_duplicates("j").set_index(day.drop_duplicates("j")["j"].astype(int))["score"].rank(pct=True)
        vet = lambda k, j: k in OPT and j in OPT[k].index and OPT[k][j] < 0.2
        req = lambda k, j: k in OPT and j in OPT[k].index and OPT[k][j] < 0.5

        def blend(k, s):
            if k not in OPT:
                return s
            p = s.rank(pct=True)
            o = OPT[k].reindex(p.index)
            return p.where(o.isna(), (p + o) / 2)
        W1, W2 = (pd.Timestamp("2019-07-01"), pd.Timestamp("2022-12-31")), (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-12-31"))

        def win(res_, w, ref=None):
            mon = res_["mon"]; sel = ((mon["sig"] >= w[0]) & (mon["sig"] <= w[1])).to_numpy()
            rr = mon["ret"].to_numpy()[sel]; rfm = (1 + RF) ** (1 / 12) - 1
            d = res_["daily"].loc[mon["entry"][sel].iloc[0]:mon["exit"][sel].iloc[-1]]
            o = dict(sharpe=(rr - rfm).mean() / rr.std(ddof=1) * np.sqrt(12), ex=mon["ex"].to_numpy()[sel].mean() * 12, worst=float((d / d.cummax() - 1).min()))
            if ref is not None:
                o["diff"] = (rr - ref["mon"]["ret"].to_numpy()[sel]).mean() * 12
            return o
        L += ["## Stage 4 · VAAYDO's option positioning (Jul 2019 – Nov 2026)", "",
              f"Months with an option score: {len(OPT)}. Searched on Jul 2019 – Dec 2022, judged on Jan 2023 – Nov 2026.", "",
              "| System | VAAYDO | 2019–22 Sharpe | excess | vs without | 2023–26 Sharpe | excess | vs without |", "|---|---|---|---|---|---|---|---|"]
        v4 = {}
        for nm, args in (("live book", dict(subset=LIVE)), ("chosen system", dict(subset=sub, filt=filt, gate=gate, mid=pick))):
            exn = "all" if nm == "live book" else ex
            ref = expose(simulate(**args), exn)
            rows = {}
            for vn, kw in (("none", {}), ("veto bottom fifth", dict(veto=vet)), ("require top half", dict(veto=req)), ("blend", dict(blend=blend))):
                rs = ref if vn == "none" else expose(simulate(**args, **kw), exn)
                a, b = win(rs, W1, ref), win(rs, W2, ref)
                rows[vn] = (a, b)
                L.append(f"| {nm} | {vn} | {a['sharpe']:.2f} | {a['ex']:+.1%} | {a['diff']:+.1%} | {b['sharpe']:.2f} | {b['ex']:+.1%} | {b['diff']:+.1%} |")
            ch = max([v for v in rows if v != "none"], key=lambda v: rows[v][0]["sharpe"])
            a, b = rows[ch]
            adds = a["sharpe"] > rows["none"][0]["sharpe"] and b["sharpe"] > rows["none"][1]["sharpe"] and a["diff"] > 0 and b["diff"] > 0
            v4[nm] = (ch, adds)
        L += ["", " · ".join(f"{nm}: chosen on 2019–22 **{ch}** → **{'adds' if ok else 'does not add'}**" for nm, (ch, ok) in v4.items()), ""]
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-14:]))
    print(f"done [{time.time() - t0:.0f}s]")
