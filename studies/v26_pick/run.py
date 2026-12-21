"""v26 - P ▲ with a strong trend tape and momentum that agrees, on the point-in-time U500 and F&O, as PROTOCOL.md fixed.

    SANKET_STORE=<dir> python3 studies/v15_ranks/fetch.py      # every NSE EQ session since 2006
    SANKET_STORE=<dir> python3 studies/v15_ranks/panel.py      # returns, value, close panels
    SANKET_STORE=<dir> python3 studies/v26_pick/fno.py         # F&O members at each month-end
    SANKET_STORE=<dir> python3 studies/v26_pick/run.py         # -> studies/v26_pick/out/results.md

Sanket's own set P (engine.add_features, default settings) on each stock's split-adjusted daily bars (open, high and
low as ratios to the close, as v19 built them); the Ranked Book's composite (ranks.Engine) for momentum.
"""
import glob, os, sys, time
import multiprocessing as mp
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import ranks as RK                              # noqa: E402
import engine as eng                            # noqa: E402

STORE = os.environ["SANKET_STORE"]
S_CUT, H, H2, COST, COST_CASH = 1.785, 10, 21, 0.0010, 0.0040
load = lambda n: pd.read_parquet(os.path.join(STORE, f"panel_{n}.parquet"))
R = load("ret")


def ratios():
    """open, high and low over the close, per stock-day (v19's highr, for all three)."""
    p = {k: os.path.join(STORE, f"panel_{k}r.parquet") for k in ("open", "high", "low")}
    if all(os.path.exists(x) for x in p.values()):
        return {k: pd.read_parquet(x) for k, x in p.items()}
    files = sorted(glob.glob(os.path.join(STORE, "eq", "*.parquet")))
    D = pd.concat([pd.read_parquet(f, columns=["date", "symbol", "isin", "open", "high", "low", "close", "value"]) for f in files],
                  ignore_index=True)
    D["isin"] = D["isin"].astype(str).where(D["isin"].astype(str).str.startswith("INE"))
    first_isin = D.dropna(subset=["isin"]).sort_values("date").groupby("symbol")["isin"].first()
    D["id"] = D["isin"].fillna(D["symbol"].map(first_isin)).fillna("SYM:" + D["symbol"])
    D = D.sort_values(["date", "id", "value"]).drop_duplicates(["date", "id"], keep="last")
    ok = D["close"] > 0
    D["highr"] = (D["high"] / D["close"]).where(ok & (D["high"] >= D["close"] * 0.9999))
    D["lowr"] = (D["low"] / D["close"]).where(ok & (D["low"] <= D["close"] * 1.0001) & (D["low"] > 0))
    D["openr"] = (D["open"] / D["close"]).where(ok & (D["open"] > 0) & ((D["open"] / D["close"] - 1).abs() < 0.4))
    out = {}
    for k in ("open", "high", "low"):
        P = D.pivot(index="date", columns="id", values=f"{k}r").astype("float32")
        P.columns = P.columns.astype(str)
        P = P.reindex(index=R.index)
        P.to_parquet(p[k])
        out[k] = P
    return out


def split_links(R, names):
    """{later ISIN: first ISIN} where a symbol moves to a new ISIN within 10 sessions of its old one's last session - a
    face-value split, after which v15's panel would start the stock afresh. NSE's previous close on the new ISIN's first
    session is the old, unadjusted price, so that day's return is beyond ±40% and already dropped; the rest join as is."""
    first = R.apply(pd.Series.first_valid_index)
    last = R.apply(pd.Series.last_valid_index)
    pos = pd.Series(np.arange(len(R.index)), index=R.index)
    link = {}
    for sym, ids in names.groupby(names).groups.items():
        ids = sorted((i for i in ids if pd.notna(first.get(i))), key=lambda i: first[i])
        for a, b in zip(ids, ids[1:]):
            gap = pos[first[b]] - pos[last[a]]
            if 0 < gap <= 10:
                link[b] = link.get(a, a)
    return link


def join(P, link):
    """Columns of a later ISIN folded into its first (no overlap: the first value wins)."""
    P = P.copy()
    for b, a in link.items():
        if b in P and a in P:
            P[a] = P[a].combine_first(P[b])
    return P.drop(columns=[b for b in link if b in P])


NAMES0 = pd.read_parquet(os.path.join(STORE, "panel_names.parquet"))["symbol"]
LINK = {} if os.environ.get("V26_NOJOIN") else split_links(R, NAMES0.reindex(R.columns))   # V26_NOJOIN=1: v15 as it was
R = join(R, LINK)
RT = {k: join(v.reindex(columns=v.columns), LINK) for k, v in ratios().items()}
OP, HI, LO = (RT[k].reindex(columns=R.columns).fillna(1.0).to_numpy(np.float64) for k in ("open", "high", "low"))
r = R.to_numpy(np.float64)
C = np.cumsum(np.log1p(np.nan_to_num(r, nan=0.0)), axis=0)
traded = np.isfinite(r)
dates = R.index
SET = eng.EngineSettings()


def one(j):
    """(rows, P ▲, trend tape) for stock column j, on the sessions it traded."""
    rows = np.where(traded[:, j])[0]
    if len(rows) < SET.min_bars + H + 3:
        return j, None
    c = np.exp(C[rows, j])
    d = pd.DataFrame({"Open": c * OP[rows, j], "High": c * HI[rows, j], "Low": c * LO[rows, j], "Close": c, "Volume": 1.0},
                     index=dates[rows])
    d["High"] = d[["High", "Open", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    try:
        g = eng.add_features(d, SET)
    except Exception as e:                      # a frame the ledger cannot read: counted, not hidden
        return j, repr(e)
    return j, (rows, g["P_Buy"].to_numpy(bool), pd.to_numeric(g["LG_Trend"], errors="coerce").to_numpy(np.float64))


def nw(x, lags):
    """Newey-West t of the mean of x."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lags + 5:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(s / n) if s > 0 else np.nan


if __name__ == "__main__":
    t0 = time.time()
    names = load("names")["symbol"]
    P = RK.Panel(dates, R.columns, r, join(load("value"), LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 join(load("close"), LINK).reindex(index=dates, columns=R.columns).to_numpy(np.float64),
                 np.zeros(len(R.columns)), names.reindex(R.columns).fillna(""))
    E = RK.Engine(P, from_listing=True)
    ends = list(E.month_ends)
    print(f"split links {len(LINK)}", flush=True)
    print(f"panel {len(dates):,} sessions x {len(R.columns):,} stocks · month-ends {len(ends)} [{time.time() - t0:.0f}s]", flush=True)

    # membership and the momentum flag, by session (the latest month-end before it)
    T, N = len(dates), len(R.columns)
    U5 = np.zeros((T, N), bool)
    MOM = np.zeros((T, N), bool)
    fm = pd.read_parquet(os.path.join(STORE, "fno_members.parquet"))
    fm["date"] = pd.to_datetime(fm["date"])
    fm["id"] = fm["id"].replace(LINK)
    col = pd.Series(np.arange(N), index=R.columns)
    FNO = np.zeros((T, N), bool)
    fsets = {d: col.reindex(g["id"]).dropna().astype(int).to_numpy() for d, g in fm.groupby("date")}
    nb = 0
    for k, i in enumerate(ends):
        nxt = ends[k + 1] if k + 1 < len(ends) else T - 1
        sl = slice(i + 1, nxt + 1)
        U5[sl, E.members[i]] = True
        rk = E.rank(i)
        if rk is not None:
            book = col.reindex(rk.loc[rk["book"], "id"]).dropna().astype(int).to_numpy()
            MOM[sl, book] = True
            nb += 1
        f = fsets.get(dates[i])
        if f is not None:
            FNO[sl, f] = True
    print(f"months ranked {nb} · F&O months {len(fsets)}", flush=True)

    # Sanket's set P on every stock ever in the U500 or F&O
    ever = np.where(U5.any(0) | FNO.any(0))[0]
    PB = np.zeros((T, N), bool)
    TR = np.full((T, N), np.nan, np.float32)
    fails = []
    with mp.Pool(max(1, os.cpu_count())) as pool:
        for k, (j, out) in enumerate(pool.imap_unordered(one, ever, chunksize=4)):
            if isinstance(out, str):
                fails.append((R.columns[j], out))
            elif out is not None:
                rows, pb, tr = out
                PB[rows, j], TR[rows, j] = pb, tr
            if k % 200 == 0:
                print(f"  ledger {k}/{len(ever)} [{time.time() - t0:.0f}s]", flush=True)
    print(f"ledger done · {len(ever)} stocks · failed {len(fails)} [{time.time() - t0:.0f}s]", flush=True)

    # forward returns: from the close after the signal (t+1) to h sessions later
    def fwd(h):
        F = np.full((T, N), np.nan)
        F[: T - 1 - h] = np.exp(C[1 + h:] - C[1:T - h]) - 1
        F[~traded] = np.nan
        F[: T - 1 - h][~traded[1:T - h]] = np.nan          # no entry price the session after
        return F

    def mkt_fwd(m, h):
        lm = np.cumsum(np.log1p(np.nan_to_num(m, nan=0.0)))
        out = np.full(T, np.nan)
        out[: T - 1 - h] = np.exp(lm[1 + h:] - lm[1:T - h]) - 1
        return out

    def ew(mask):
        x = np.where(mask & np.isfinite(r), r, np.nan)
        with np.errstate(all="ignore"):
            return np.nanmean(x, axis=1)

    MK = {"U500": E.mkt, "F&O": ew(FNO)}           # equal-weight members of the latest month-end
    UNI = {"U500": U5, "F&O": FNO}
    S = np.nan_to_num(TR, nan=-9) >= S_CUT
    groups = {"G0": PB, "GS": PB & S, "GM": PB & MOM, "G3": PB & S & MOM, "C1": S & MOM & ~PB}
    yrs = dates.year.to_numpy()
    periods = {"2007-2016": (yrs >= 2007) & (yrs <= 2016), "2017-2026": (yrs >= 2017), "2007-2011": (yrs >= 2007) & (yrs <= 2011)}

    res, diffs = [], []
    for h in (H, H2):
        F = fwd(h)
        for un, mask in UNI.items():
            X = F - mkt_fwd(MK[un], h)[:, None]
            series = {}
            for g, gm in groups.items():
                m = gm & mask & np.isfinite(X)
                cnt = m.sum(1)
                with np.errstate(all="ignore"):
                    series[g] = (pd.Series(np.where(cnt > 0, np.where(m, X, 0).sum(1) / np.maximum(cnt, 1), np.nan), index=dates),
                                 pd.Series(np.where(cnt > 0, np.where(m, F, 0).sum(1) / np.maximum(cnt, 1), np.nan), index=dates), cnt)
            for pn, pm in periods.items():
                for g, (sx, sr, cnt) in series.items():
                    x = sx[pm].dropna()
                    cost = COST if g != "C1" else 0.0
                    res.append(dict(h=h, universe=un, period=pn, group=g, events=int(cnt[pm].sum()), dates=len(x),
                                    excess=x.mean(), net=x.mean() - COST, net_cash=x.mean() - COST_CASH, t=nw(x - cost, h),
                                    t_gross=nw(x, h), raw=sr[pm].dropna().mean()))
                for a, b in (("G3", "G0"), ("G3", "C1"), ("GS", "G0"), ("GM", "G0")):
                    d = (series[a][0] - series[b][0])[pm].dropna()
                    diffs.append(dict(h=h, universe=un, period=pn, diff=f"{a} - {b}", dates=len(d), mean=d.mean(), t=nw(d, h)))
    res, diffs = pd.DataFrame(res), pd.DataFrame(diffs)
    res.to_csv(os.path.join(HERE, "out", "groups.csv"), index=False)
    diffs.to_csv(os.path.join(HERE, "out", "diffs.csv"), index=False)

    # event-level spread for the candidate (U500, 10 sessions): how often one trade beats the market
    F = fwd(H)
    X = F - mkt_fwd(MK["U500"], H)[:, None]
    ev = {}
    for g in ("G0", "G3", "C1"):
        m = groups[g] & U5 & np.isfinite(X)
        x = X[m]
        ev[g] = dict(events=int(m.sum()), beat=float((x > 0).mean()), median=float(np.median(x)),
                     lose5=float((x < -0.05).mean()), win5=float((x > 0.05).mean()))
    pd.DataFrame(ev).T.to_csv(os.path.join(HERE, "out", "spread.csv"))
    # the latest month: which stocks the candidate would mark now (a sanity check against the screen)
    last = np.where(PB[-1] & (U5[-1] | FNO[-1]))[0]
    print("P ▲ on the last session:", [(names.get(R.columns[j], R.columns[j]), round(float(TR[-1, j]), 2), bool(MOM[-1, j])) for j in last])
    pd.DataFrame(fails, columns=["id", "error"]).to_csv(os.path.join(HERE, "out", "failed.csv"), index=False)
    print(f"done [{time.time() - t0:.0f}s]")
