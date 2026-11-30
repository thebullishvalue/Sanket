"""v14 - the one measurement both parts use: VAAYDO's book scored with Sanket's peer-relative score.

    score = side * (fwd - peer) / sigma
    fwd    the 10-session return from the session after the signal (close to close)
    peer   the same-date mean of fwd over the stocks with one (at least 8)
    sigma  the stock's trailing std of its realised 10-session returns (500 sessions, at least `sig_min`)
"""
import numpy as np, pandas as pd

H, SIG_WIN, BLOCK, DRAWS = 10, 500, 10, 2000


def outcome(C: pd.DataFrame, universe, sig_min: int) -> pd.DataFrame:
    """C: closes (date x symbol). Returns the unsigned peer-relative, vol-scaled outcome (date x symbol)."""
    C = C.where(C > 0)
    fwd = C.shift(-1 - H) / C.shift(-1) - 1.0
    sigma = (C / C.shift(H) - 1.0).rolling(SIG_WIN, min_periods=sig_min).std()
    u = sorted(set(universe) & set(C.columns))
    f = fwd[u]
    peer = f.mean(axis=1).where(f.notna().sum(axis=1) >= 8)
    return f.sub(peer, axis=0).div(sigma[u])


def _lookup(xs: pd.DataFrame, dates, syms):
    s = xs.stack()
    return s.reindex(pd.MultiIndex.from_arrays([pd.DatetimeIndex(dates), pd.Index(syms)])).to_numpy()


def boot(df: pd.DataFrame, col: str = "score", seed: int = 13) -> dict:
    """Mean and 95% interval, resampling blocks of sessions."""
    rng = np.random.default_rng(seed)
    df = df.dropna(subset=[col])
    if len(df) < 20:
        return dict(n=len(df), mean=np.nan, lo=np.nan, hi=np.nan, p_le0=np.nan, draws=np.array([]))
    by = df.groupby("date")[col].agg(["sum", "count"])
    S, K, nd = by["sum"].to_numpy(), by["count"].to_numpy(), len(by)
    nb = int(np.ceil(nd / BLOCK))
    st = rng.integers(0, max(1, nd - BLOCK), size=(DRAWS, nb))
    idx = (st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(DRAWS, -1)
    idx = np.where(idx < nd, idx, nd - 1)
    m = S[idx].sum(axis=1) / K[idx].sum(axis=1)
    return dict(n=len(df), mean=float(df[col].mean()), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)),
                p_le0=float((m <= 0).mean()), draws=m)


def boot_diff(a: pd.DataFrame, b: pd.DataFrame, seed: int = 13) -> dict:
    """(mean of a) - (mean of b) on the same resampled sessions."""
    rng = np.random.default_rng(seed)
    a, b = a.dropna(subset=["score"]), b.dropna(subset=["score"])
    dates = pd.DatetimeIndex(sorted(set(a.date) | set(b.date)))
    A = a.groupby("date").score.agg(["sum", "count"]).reindex(dates, fill_value=0)
    B = b.groupby("date").score.agg(["sum", "count"]).reindex(dates, fill_value=0)
    nd = len(dates)
    nb = int(np.ceil(nd / BLOCK))
    st = rng.integers(0, max(1, nd - BLOCK), size=(DRAWS, nb))
    idx = (st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(DRAWS, -1)
    idx = np.where(idx < nd, idx, nd - 1)
    d = A["sum"].to_numpy()[idx].sum(1) / A["count"].to_numpy()[idx].sum(1) - B["sum"].to_numpy()[idx].sum(1) / B["count"].to_numpy()[idx].sum(1)
    return dict(mean=float(a.score.mean() - b.score.mean()), lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)))


def evaluate(SG, sc: pd.DataFrame, C: pd.DataFrame, sig_min: int, title: str, periods) -> tuple[str, dict]:
    """The full report. SG: vaaydo.signal. sc: its scores. periods: a function date -> label."""
    xs = outcome(C, sc.symbol.unique(), sig_min)
    daily = {}
    _, log = SG.replay(sc, daily=daily)
    ev = log[log.action == "enter"].copy()
    ev["score"] = ev.side * _lookup(xs, ev.date, ev.symbol)
    held = pd.DataFrame([(d, s, side) for d, b in daily.items() for s, side in b.items()], columns=["date", "symbol", "side"])
    held["score"] = held.side * _lookup(xs, held.date, held.symbol)
    held = held.dropna(subset=["score"])
    L = [f"# {title}", "", f"{len(set(held.symbol))} stocks measured · sessions {held.date.min():%d %b %Y} – {held.date.max():%d %b %Y} · H = {H}", "",
         "| Slice | n | mean (σ) | 95% interval | P(≤0) |", "|---|---|---|---|---|"]
    res = {}
    for name, df in (("Entries ▲ (long)", ev[ev.side == 1]), ("Entries ▼ (short)", ev[ev.side == -1]), ("Entries, both", ev),
                     ("Held days ▲", held[held.side == 1]), ("Held days ▼", held[held.side == -1]), ("Held days, both", held)):
        b = boot(df)
        res[name] = b
        L.append(f"| {name} | {b['n']:,} | {b['mean']:+.3f} | {b['lo']:+.3f} … {b['hi']:+.3f} | {b['p_le0']:.2f} |")
    dd = boot_diff(held[held.side == -1], held[held.side == 1])
    res["diff"] = dd
    L += ["", f"Held days ▼ minus ▲: {dd['mean']:+.3f}σ, 95% interval {dd['lo']:+.3f} … {dd['hi']:+.3f}", "",
          "By period (held days):", "", "| Period | ▲ | ▼ | both | interval (both) |", "|---|---|---|---|---|"]
    held["per"] = held.date.map(periods)
    for p, g in held.groupby("per"):
        b = boot(g)
        L.append(f"| {p} | {g[g.side == 1].score.mean():+.3f} | {g[g.side == -1].score.mean():+.3f} | {b['mean']:+.3f} | {b['lo']:+.3f} … {b['hi']:+.3f} |")
    ics = []
    for d, g in sc.dropna(subset=["score"]).groupby("date"):
        if d not in xs.index:
            continue
        y = xs.loc[d].reindex(g.symbol).to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() >= 50:
            ics.append((d, pd.Series(g.score.to_numpy()[ok]).rank().corr(pd.Series(y[ok]).rank())))
    ic = pd.DataFrame(ics, columns=["date", "ic"]).set_index("date").ic
    nono = ic.iloc[::H]
    t = float(nono.mean() / nono.std(ddof=1) * np.sqrt(len(nono)))
    res["ic"] = dict(mean=float(ic.mean()), nono=float(nono.mean()), t=t, n=len(nono))
    L += ["", f"Rank IC with the outcome: {ic.mean():+.4f} every session; every {H}th session {nono.mean():+.4f}, t = {t:.2f}, n = {len(nono)}"]
    q = sc.dropna(subset=["pct"]).copy()
    q["y"] = _lookup(xs, q.date, q.symbol)
    q["qn"] = np.minimum((q.pct * 5).astype(int), 4) + 1
    qq = q.dropna(subset=["y"]).groupby("qn").y.mean()
    L += ["", "Quintiles of the score (1 = leans to calls, 5 = leans to puts), mean outcome (σ):", "",
          "| " + " | ".join(f"Q{i}" for i in qq.index) + " |", "|" + "---|" * len(qq), "| " + " | ".join(f"{v:+.3f}" for v in qq.values) + " |"]
    return "\n".join(L), dict(res=res, held=held, ev=ev)
