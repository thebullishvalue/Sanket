"""v20 - parts A-C of PROTOCOL.md, choices and verdicts in code.

    SANKET_STORE=<dir> python3 studies/v20_bottoms/search.py

Reads $SANKET_STORE/v20_rows.parquet (readings.py). Writes out/results.md, out/search.parquet (every condition
searched, with its 2007-16 and 2017-26 numbers) and out/fingerprint.csv.
"""
import itertools, os, sys, time
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
STORE, OUT = os.environ["SANKET_STORE"], os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
CUT = pd.Timestamp("2016-12-31")
MIN_EV, MIN_DAYS = 1000, 250
COST = 0.008

D = pd.read_parquet(os.path.join(STORE, "v20_rows.parquet"))
dates = pd.read_parquet(os.path.join(STORE, "panel_ret.parquet"), columns=[]).index
D["date"] = dates[D["t"].to_numpy()]

# ---------------------------------------------------------------- the atoms
BINS6 = [(-np.inf, -1), (-1, -0.5), (-0.5, 0), (0, 0.5), (0.5, 1), (1, np.inf)]
UBINS = [(-np.inf, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, np.inf)]
EBINS = [(0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)]


def rng(x, a, b):
    with np.errstate(invalid="ignore"):
        return (x >= a) & (x < b)


def atoms_for(p, market=False):
    A = {}
    g = lambda k: D[f"{p}_{k}"].to_numpy(np.float64)
    T, u, E = g("T"), g("u"), g("E")
    for a, b in BINS6:
        A[(f"{p}.trend", f"{p} trend {a:g}…{b:g}")] = rng(T, a, b)
    for a, b in UBINS:
        A[(f"{p}.surprise", f"{p} u {a:g}…{b:g}")] = rng(u, a, b)
    bd = g("band")
    for v, nm in ((-1, "below"), (1, "above"), (0, "inside")):
        A[(f"{p}.band", f"{p} close {nm} the band")] = bd == v
    for k, nm in (("u_x0up", "u crosses up"), ("u_x0dn", "u crosses down"), ("band_in_lo", "back inside the band from below"),
                  ("band_in_hi", "back inside the band from above")):
        A[(f"{p}.surpriseEv", f"{p} {nm}")] = g(k) == 1
    rk = g("risk")
    for v, nm in ((0, "calm"), (1, "normal"), (2, "stressed")):
        A[(f"{p}.risk", f"{p} risk {nm}")] = rk == v
    rm = g("rmom")
    for v, nm in ((0, "falling"), (1, "steady"), (2, "rising")):
        A[(f"{p}.riskMom", f"{p} risk momentum {nm}")] = rm == v
    for a, b in EBINS:
        A[(f"{p}.exposure", f"{p} exposure {a:g}…{min(b, 1):g}")] = rng(E, a, b)
    if market:
        return A
    for k, nm in (("T_x0up", "trend crosses above 0"), ("T_xm05up", "trend crosses above −0.5"), ("T_x0dn", "trend crosses below 0")):
        A[(f"{p}.trendEv", f"{p} {nm}")] = g(k) == 1
    lx = g("ladX")
    for a, b in BINS6:
        A[(f"{p}.ladder", f"{p} ladder {a:g}…{b:g}")] = rng(lx, a, b)
    up, dn = g("ladUp"), g("ladDn")
    A[(f"{p}.rungs", f"{p} 3+ rungs below")] = dn >= 3
    A[(f"{p}.rungs", f"{p} 1+ rungs below")] = dn >= 1
    A[(f"{p}.rungs", f"{p} 1+ rungs above")] = up >= 1
    A[(f"{p}.rungs", f"{p} 3+ rungs above")] = up >= 3
    for k, nm in (("lad_x0up", "ladder crosses up"), ("lad_x0dn", "ladder crosses down"), ("lad_release", "stretch releases (3+ below → fewer)")):
        A[(f"{p}.ladderEv", f"{p} {nm}")] = g(k) == 1
    A[(f"{p}.riskEv", f"{p} risk leaves stressed")] = g("risk_leave") == 1
    md = g("mid")
    A[(f"{p}.mid", f"{p} above the midline")] = md == 1
    A[(f"{p}.mid", f"{p} below the midline")] = md == -1
    A[(f"{p}.midEv", f"{p} crosses above the midline")] = g("mid_up") == 1
    A[(f"{p}.midEv", f"{p} crosses below the midline")] = g("mid_dn") == 1
    return A


ATOMS = {**atoms_for("D"), **atoms_for("W"), **atoms_for("M", market=True)}
dd = D["X_dd52"].to_numpy(np.float64)
CTX = {("X.dd52", "within 10% of 52w high"): rng(dd, -0.10, 0.01), ("X.dd52", "10–30% below 52w high"): rng(dd, -0.30, -0.10),
       ("X.dd52", "30–50% below 52w high"): rng(dd, -0.50, -0.30), ("X.dd52", "> 50% below 52w high"): rng(dd, -1.01, -0.50)}
NAMES = [k[1] for k in ATOMS]
FAM = [k[0] for k in ATOMS]
BITS = np.stack([ATOMS[k] for k in ATOMS]).astype(bool)          # atoms x rows
CBITS = np.stack([CTX[k] for k in CTX]).astype(bool)

# ---------------------------------------------------------------- the measure
PER = {"design": (D["date"] <= CUT).to_numpy(), "second": (D["date"] > CUT).to_numpy(),
       "h1": ((D["date"] > CUT) & (D["date"].dt.year <= 2021)).to_numpy(), "h2": (D["date"].dt.year >= 2022).to_numpy()}
FX = {h: D[f"fx{h}"].to_numpy(np.float64) for h in (10, 21, 63)}
NEAR = D["B_near5"].to_numpy(np.float64)
tday = D["t"].to_numpy()
DAYID = pd.factorize(tday)[0]
ND = DAYID.max() + 1


def nw(x, lags):
    n = len(x)
    if n < 30:
        return np.nan, np.nan
    mu = x.mean(); e = x - mu; s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return mu, mu / np.sqrt(s / n) if s > 0 else np.nan


def stats(mask, per, h=21):
    m = mask & PER[per] & np.isfinite(FX[h])
    n = int(m.sum())
    if n == 0:
        return dict(n=0, days=0, mean=np.nan, t=np.nan, hit=np.nan, near=np.nan)
    di = DAYID[m]
    cnt = np.bincount(di, minlength=ND)
    s = np.bincount(di, weights=FX[h][m], minlength=ND)
    ok = cnt > 0
    day = s[ok] / cnt[ok]
    mu, t = nw(day, h)
    nr = np.isfinite(NEAR) & m
    return dict(n=n, days=int(ok.sum()), mean=mu, t=t, hit=float((FX[h][m] > 0).mean()),
                near=float(NEAR[nr].mean()) if nr.any() else np.nan)


BASE_NEAR = {p: float(np.nanmean(NEAR[PER[p]])) for p in PER}


def evaluate(combo):
    m = BITS[combo[0]].copy()
    for c in combo[1:]:
        m &= BITS[c]
    nd = int((m & PER["design"]).sum())
    if nd < MIN_EV:
        return None
    s1 = stats(m, "design")
    if s1["days"] < MIN_DAYS:
        return None
    s2 = stats(m, "second")
    return combo, s1, s2


def _pairs_chunk(args):
    lo, hi = args
    out = []
    A = len(NAMES)
    for a in range(lo, hi):
        for b in range(a + 1, A):
            if FAM[a] == FAM[b]:
                continue
            r = evaluate((a, b))
            if r:
                out.append(r)
    return out


def _triples_chunk(pairs):
    out = []
    A = len(NAMES)
    for a, b in pairs:
        fam = {FAM[a], FAM[b]}
        mab = BITS[a] & BITS[b] & PER["design"]
        for c in range(b + 1, A):
            if FAM[c] in fam:
                continue
            if int((mab & BITS[c]).sum()) < MIN_EV:
                continue
            r = evaluate((a, b, c))
            if r:
                out.append(r)
    return out


def label(combo):
    return " · ".join(NAMES[c] for c in combo)


def fingerprint():
    """Part A: readings around hindsight bottoms, and each atom's lift on bottom days."""
    key = pd.Index(D["j"].to_numpy().astype(np.int64) * 100000 + tday)
    cols = ["D_u", "D_T", "D_ladX", "D_E", "W_u", "W_T", "W_ladX", "M_u", "M_T", "X_dd52"]
    flags = {"D below band": D["D_band"].to_numpy() == -1, "W below band": D["W_band"].to_numpy() == -1,
             "D risk stressed": D["D_risk"].to_numpy() == 2, "M below band": D["M_band"].to_numpy() == -1,
             "D 3+ rungs below": D["D_ladDn"].to_numpy() >= 3}
    L = []
    offs = (-20, -10, -5, -2, -1, 0, 1, 2, 5, 10, 20)
    for kind in ("B_swing", "B_major"):
        b = np.where(D[kind].to_numpy() == 1)[0]
        tab = {}
        for o in offs:
            pos = key.get_indexer(D["j"].to_numpy()[b].astype(np.int64) * 100000 + tday[b] + o)
            pos = pos[pos >= 0]
            row = {c: float(np.nanmean(D[c].to_numpy()[pos])) for c in cols}
            row.update({f: float(np.mean(v[pos])) for f, v in flags.items()})
            tab[o] = row
        L.append((kind, len(b), pd.DataFrame(tab)))
    base = {c: float(np.nanmean(D[c].to_numpy())) for c in cols}
    base.update({f: float(np.mean(v)) for f, v in flags.items()})
    # lift of each atom on swing-bottom days
    sw = D["B_swing"].to_numpy() == 1
    lifts = []
    for i, nm in enumerate(NAMES):
        a = BITS[i]
        pa = a.mean()
        if pa == 0:
            continue
        pb = a[sw].mean()
        nr = a & np.isfinite(NEAR)
        lifts.append(dict(atom=nm, share_all=pa, share_bottoms=pb, lift=pb / pa, near5=float(NEAR[nr].mean()) if nr.any() else np.nan))
    return L, base, pd.DataFrame(lifts)


def pct(x):
    return f"{x:+.2%}" if np.isfinite(x) else "-"


if __name__ == "__main__":
    t0 = time.time()
    A = len(NAMES)
    print(f"rows {len(D):,} · atoms {A} in {len(set(FAM))} families", flush=True)
    singles = [r for r in (evaluate((a,)) for a in range(A)) if r]
    with mp.get_context("fork").Pool(4) as pool:
        chunks = [(lo, min(A, lo + 4)) for lo in range(0, A, 4)]
        pairs = [r for part in pool.map(_pairs_chunk, chunks) for r in part]
        print(f"singles {len(singles)} · pairs {len(pairs)} [{time.time() - t0:.0f}s]", flush=True)
        pp = [p[0] for p in pairs]
        pchunks = [pp[i::16] for i in range(16)]
        triples = [r for part in pool.map(_triples_chunk, pchunks) for r in part]
    print(f"triples {len(triples)} [{time.time() - t0:.0f}s]", flush=True)
    allr = singles + pairs + triples
    S = pd.DataFrame([dict(cond=label(c), k=len(c), combo=c, n1=s1["n"], days1=s1["days"], m1=s1["mean"], t1=s1["t"], hit1=s1["hit"],
                           near1=s1["near"], n2=s2["n"], m2=s2["mean"], t2=s2["t"], near2=s2["near"]) for c, s1, s2 in allr])
    S["lift1"], S["lift2"] = S["near1"] / BASE_NEAR["design"], S["near2"] / BASE_NEAR["second"]
    S.drop(columns=["combo"]).to_parquet(os.path.join(OUT, "search.parquet"), index=False)

    # ---- winners, from 2007-16 alone
    w1 = S.loc[S["t1"].idxmax()]
    w2 = S[S["t1"] >= 3].loc[lambda x: x["m1"].idxmax()]
    bc = S.loc[S["lift1"].idxmax()]
    L = ["# v20 · results", "", f"Conditions searched on 2007–16 (≥ {MIN_EV:,} signals, ≥ {MIN_DAYS} days): **{len(S):,}** "
         f"({len(singles)} single states, {len(pairs):,} pairs, {len(triples):,} triples) from {A} states in {len(set(FAM))} families "
         "(daily, weekly and market engines). Forward excess: over the equal-weight U500, from the close after the signal.", ""]

    def judge(row, name):
        combo = row["combo"] if "combo" in row else None
        m = BITS[list(S.loc[S["cond"] == row["cond"], "combo"].iloc[0])].all(axis=0) if combo is None else BITS[list(combo)].all(axis=0)
        out = {}
        for h in (10, 21, 63):
            for p in ("design", "second", "h1", "h2"):
                out[(h, p)] = stats(m, p, h)
        s2, a, b = out[(21, "second")], out[(21, "h1")], out[(21, "h2")]
        marks = s2["mean"] > 0 and s2["t"] >= 2.0 and a["mean"] > 0 and b["mean"] > 0
        net_t = (s2["mean"] - COST) / (s2["mean"] / s2["t"]) if s2["t"] and np.isfinite(s2["t"]) and s2["mean"] != 0 else np.nan
        trade = marks and s2["mean"] > COST and net_t >= 2.0
        L.extend([f"### {name}: {row['cond']}", "", "| Horizon | 2007–16 | 2017–26 | 2017–21 | 2022–26 |", "|---|---|---|---|---|"])
        for h in (10, 21, 63):
            L.append(f"| {h} sessions | " + " | ".join(f"{pct(out[(h, p)]['mean'])} (t {out[(h, p)]['t']:.1f})" for p in ("design", "second", "h1", "h2")) + " |")
        L.extend(["", f"Signals: {out[(21, 'design')]['n']:,} (2007–16), {out[(21, 'second')]['n']:,} (2017–26) · hit rate (21) "
                      f"{out[(21, 'design')]['hit']:.0%} / {out[(21, 'second')]['hit']:.0%} · a swing bottom within 5 sessions: "
                      f"{out[(21, 'design')]['near']:.0%} / {out[(21, 'second')]['near']:.0%} (any day: {BASE_NEAR['design']:.0%} / {BASE_NEAR['second']:.0%})",
                  "", f"**Real-time edge (the protocol's \"marks bottoms\" bar): {'YES' if marks else 'NO'}** · **tradeable: {'YES' if trade else 'NO'}** "
                      f"(PROTOCOL.md: 2017–26 t ≥ 2.0, both halves positive; tradeable if the mean beats a 0.80% round trip with t ≥ 2.0 net)", ""])
        return marks, trade

    S_idx = S.set_index("cond")
    L += ["## Part C · the winners, judged on 2017–26", ""]
    v1 = judge(S.loc[S["t1"].idxmax()], "W1 · the most reliable (highest 2007–16 t)")
    v2 = judge(w2, "W2 · the strongest (highest 2007–16 mean with t ≥ 3)")
    L += ["### The best bottom-catcher (highest 2007–16 lift of a swing bottom within 5 sessions)", "",
          f"**{bc['cond']}** · a bottom within 5 sessions on {bc['near1']:.0%} of its days in 2007–16 ({bc['lift1']:.1f}× any day) and "
          f"{bc['near2']:.0%} in 2017–26 ({bc['lift2']:.1f}×) · its 21-session excess: {pct(bc['m1'])} (t {bc['t1']:.1f}) and "
          f"{pct(bc['m2'])} (t {bc['t2']:.1f}).", ""]
    # ---- how far the search can be trusted
    from scipy.stats import spearmanr
    ok = S.dropna(subset=["t1", "t2"])
    rho = spearmanr(ok["t1"], ok["t2"]).correlation
    top = ok.nlargest(max(1, len(ok) // 100), "t1")
    rho_m = spearmanr(ok["m1"], ok["m2"]).correlation
    L += ["## How much the search can be trusted", "",
          f"* Across all {len(ok):,} conditions: rank correlation of 2007–16 t with 2017–26 t **{rho:.2f}**; of the means **{rho_m:.2f}**.",
          f"* The top 1% by 2007–16 t ({len(top)}): average 21-session excess {pct(top['m1'].mean())} in 2007–16, "
          f"**{pct(top['m2'].mean())}** in 2017–26; {(top['t2'] >= 2).mean():.0%} of them have t ≥ 2 in 2017–26.",
          f"* All conditions: average {pct(ok['m1'].mean())} in 2007–16, {pct(ok['m2'].mean())} in 2017–26.", "",
          "### The top 25 of 2007–16, with 2017–26", "",
          "| Condition | Signals 07–16 | 21d excess 07–16 | t | 21d excess 17–26 | t | Bottom ≤5d 17–26 |", "|---|---|---|---|---|---|---|"]
    for _, rr in S.nlargest(25, "t1").iterrows():
        L.append(f"| {rr['cond']} | {rr['n1']:,} | {pct(rr['m1'])} | {rr['t1']:.1f} | {pct(rr['m2'])} | {rr['t2']:.1f} | {rr['near2']:.0%} |")
    L += ["", "### The 15 strongest of 2007–16 (highest mean, t ≥ 3), with 2017–26", "",
          "| Condition | Signals 07–16 | 21d excess 07–16 | t | 21d excess 17–26 | t |", "|---|---|---|---|---|---|"]
    for _, rr in S[S["t1"] >= 3].nlargest(15, "m1").iterrows():
        L.append(f"| {rr['cond']} | {rr['n1']:,} | {pct(rr['m1'])} | {rr['t1']:.1f} | {pct(rr['m2'])} | {rr['t2']:.1f} |")
    L += ["", "### The 15 weakest of 2007–16 (lowest t: what to avoid buying), with 2017–26", "",
          "| Condition | Signals 07–16 | 21d excess 07–16 | t | 21d excess 17–26 | t |", "|---|---|---|---|---|---|"]
    for _, rr in S.nsmallest(15, "t1").iterrows():
        L.append(f"| {rr['cond']} | {rr['n1']:,} | {pct(rr['m1'])} | {rr['t1']:.1f} | {pct(rr['m2'])} | {rr['t2']:.1f} |")
    L += ["", "### The 10 best bottom-catchers of 2007–16 (lift), with 2017–26", "",
          "| Condition | Signals 07–16 | Bottom ≤5d 07–16 | lift | Bottom ≤5d 17–26 | lift | 21d excess 17–26 | t |", "|---|---|---|---|---|---|---|---|"]
    for _, rr in S.nlargest(10, "lift1").iterrows():
        L.append(f"| {rr['cond']} | {rr['n1']:,} | {rr['near1']:.0%} | {rr['lift1']:.1f}× | {rr['near2']:.0%} | {rr['lift2']:.1f}× | {pct(rr['m2'])} | {rr['t2']:.1f} |")

    # ---- context (information): 52-week drawdown alone and with each single Anumaan state
    L += ["", "## Context (not Anumaan; information): distance from the 52-week high", "",
          "| Condition | Signals 07–16 | 21d excess 07–16 | t | 21d excess 17–26 | t |", "|---|---|---|---|---|---|"]
    crow = []
    for ci, (k, nm) in enumerate(CTX):
        for a in [None] + list(range(A)):
            m = CBITS[ci] if a is None else CBITS[ci] & BITS[a]
            if int((m & PER["design"]).sum()) < MIN_EV:
                continue
            s1, s2 = stats(m, "design"), stats(m, "second")
            if s1["days"] < MIN_DAYS:
                continue
            crow.append((nm if a is None else f"{nm} · {NAMES[a]}", s1, s2, a is None))
    for nm, s1, s2, alone in crow:
        if alone:
            L.append(f"| {nm} | {s1['n']:,} | {pct(s1['mean'])} | {s1['t']:.1f} | {pct(s2['mean'])} | {s2['t']:.1f} |")
    L += ["", "Best five context × Anumaan pairs by 2007–16 t:", "", "| Condition | 21d excess 07–16 | t | 21d excess 17–26 | t |", "|---|---|---|---|---|"]
    for nm, s1, s2, _ in sorted([c for c in crow if not c[3]], key=lambda c: -np.nan_to_num(c[1]["t"], nan=-9))[:5]:
        L.append(f"| {nm} | {pct(s1['mean'])} | {s1['t']:.1f} | {pct(s2['mean'])} | {s2['t']:.1f} |")

    # ---- part A
    FP, base, lifts = fingerprint()
    PA = ["## Part A · the fingerprint of a bottom (hindsight; information)", "",
          "Averages over every bottom of a U500 stock, 2007–26, from 20 sessions before to 20 after (0 = the bottom's close). "
          "Last column: any U500 stock-day.", ""]
    for kind, n, tab in FP:
        PA += [f"### {'Swing bottoms (lowest of ±21 sessions, then +15% within 63)' if kind == 'B_swing' else 'Major bottoms (lowest of ±63, then +30% within 126)'}: {n:,}", "",
               "| Reading | " + " | ".join(f"{o:+d}" for o in tab.columns) + " | any day |", "|---|" + "---|" * (len(tab.columns) + 1)]
        for c in tab.index:
            fmt = (lambda v: f"{v:.0%}") if (c.startswith(("D ", "W ", "M ")) or c == "X_dd52") else (lambda v: f"{v:+.2f}")
            PA.append(f"| {c} | " + " | ".join(fmt(v) for v in tab.loc[c]) + f" | {fmt(base[c])} |")
        PA.append("")
    lifts.to_csv(os.path.join(OUT, "fingerprint.csv"), index=False)
    PA += ["### The states most over-represented on swing-bottom days", "",
           "| State | On bottom days | On any day | Lift | A bottom within 5 sessions when it holds |", "|---|---|---|---|---|"]
    for _, rr in lifts[lifts["share_all"] >= 0.002].nlargest(15, "lift").iterrows():
        PA.append(f"| {rr['atom']} | {rr['share_bottoms']:.1%} | {rr['share_all']:.1%} | {rr['lift']:.1f}× | {rr['near5']:.0%} (any day {np.nanmean(NEAR):.0%}) |")
    PA.append("")
    i = L.index("## Part C · the winners, judged on 2017–26")
    L = L[:i] + PA + L[i:]
    L += ["", "## Verdict", "", f"* W1: **{'real-time edge' if v1[0] else 'no real-time edge'}**, **{'tradeable' if v1[1] else 'not tradeable'}**",
          f"* W2: **{'real-time edge' if v2[0] else 'no real-time edge'}**, **{'tradeable' if v2[1] else 'not tradeable'}**",
          "* Whether a winner is a bottom at all: its 'a swing bottom within 5 sessions' share against any day's (above)."]
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-3:]))
    print(f"done [{time.time() - t0:.0f}s]")
