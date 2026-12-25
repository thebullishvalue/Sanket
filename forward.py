"""The forward record (studies/v31_forward/PROTOCOL.md): what the live data may decide, computed the same way every night.

Sanket does not tune itself. Two decisions were fixed in advance, and this module computes the numbers they rest on:

* **A - R3 or R0.** v29's 2017-26 months of the Ranked Book's R3-minus-R0 difference, pooled with the shadow record's
  months (ranks.update_shadow), tested at each review against a bar written down before any shadow month existed.
* **B - the live record of P ▲ and L ▼.** From 22 Dec 2026, every P ▲ and L ▼ on a top-500 stock, computed by
  engine.add_features on the stock's stored NSE bars from the 1,665 calendar days up to that session (the depth the
  Signal Screen fetches), and each one's excess over the equal-weight top 500 at 10 and 21 sessions.

The live log is append-only, like the store it sits in (scripts/check_bundle_growth.py guards both):

    data/ranks/live/
      signals/YYYY/YYYY-MM-DD.parquet       the session's events: date, id, symbol, set (P/L), close; written once,
                                            even when empty, so a session is never computed twice
      outcomes/hNN/YYYY/YYYY-MM-DD.parquet  for the events of that signal date, once its NN-session window has ended:
                                            date, id, set, entry, exit, ret, mkt, ex

Reviews fall on the first NSE session of February 2028-2032. Between them the numbers are shown with no conclusion.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

import engine as eng
import ranks_store as store

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ranks"
LIVE_FROM = pd.Timestamp("2026-12-22")      # the first session no study has read
LIVE_DAYS = 1665                            # the Signal Screen's depth: 1,300 calendar days and 365 of padding
HS = (10, 21)                               # the screen's hold, and v27's second horizon
SETS = {"P": "P_Buy", "L": "L_Sell"}
REVIEW_YEARS = (2028, 2029, 2030, 2031, 2032)
TESTED = {("P", 10): 0.0036, ("P", 21): 0.0083, ("L", 10): -0.0024, ("L", 21): -0.0064}   # v34 (v27 on corrected data), 2017-26: the record quoted
R3_BAR = {2028: 2.5, 2029: 2.5, 2030: 2.5, 2031: 2.5, 2032: 2.0}
V29 = ROOT / "studies" / "v34_clean_data" / "out"      # v29's months on corrected data
V29_CUT = pd.Timestamp("2016-12-31")        # v29's second look: books entered after this
SET_NAMES = {"P": "P ▲", "L": "L ▼"}


def nw_t(x, lags: int) -> float:
    """Newey-West t of the mean of x (as v26-v29)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < lags + 5:
        return float("nan")
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else float("nan")


def _write(df: pd.DataFrame, path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"{path} is already stored; the live log is append-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _sig_path(data: Path, d) -> Path:
    d = pd.Timestamp(d)
    return data / "live" / "signals" / f"{d:%Y}" / f"{d:%Y-%m-%d}.parquet"


def _out_path(data: Path, h: int, d) -> Path:
    d = pd.Timestamp(d)
    return data / "live" / "outcomes" / f"h{h}" / f"{d:%Y}" / f"{d:%Y-%m-%d}.parquet"


def _done(data: Path, kind: str) -> set:
    return {pd.Timestamp(p.stem) for p in (data / "live" / kind).glob("**/*.parquet")}


# ── B. the live log ─────────────────────────────────────────────────────────────────────────────────────────────────

def _ratios(panel: pd.DataFrame, P) -> dict:
    """open, high and low over the close (sessions x stocks, the Engine's grid), 1.0 where not stored."""
    out = {}
    for c in store.OHLC:
        if c in panel:
            x = panel.pivot(index="date", columns="id", values=c).reindex(index=P.dates, columns=P.ids)
            out[c] = 1.0 + x.astype("float64").to_numpy() / 1e4
        else:
            out[c] = np.ones(P.r.shape)
        out[c] = np.where(np.isfinite(out[c]), out[c], 1.0)
    return out


def _frame(E, R: dict, j: int, rows: np.ndarray) -> pd.DataFrame:
    """A stock's daily bars on the sessions it traded, as v26/v27 built them: the close from its returns (a dropped
    move, such as a split day, is flat), open/high/low from the stored ratios."""
    c = np.exp(E.C[rows, j] - E.C[rows[0], j])
    d = pd.DataFrame({"Open": c * R["open_bp"][rows, j], "High": c * R["high_bp"][rows, j],
                      "Low": c * R["low_bp"][rows, j], "Close": c, "Volume": 1.0}, index=E.P.dates[rows])
    d["High"] = d[["High", "Open", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    return d


def signals_at(E, R: dict, i: int, settings: "eng.EngineSettings | None" = None) -> pd.DataFrame:
    """The P ▲ and L ▼ that fired at session i on the members of the latest month-end before it."""
    S = settings or eng.EngineSettings()
    ends = np.asarray(E.month_ends)
    ends = ends[ends < i]
    cols = ["date", "id", "symbol", "set", "close"]
    if not len(ends):
        return pd.DataFrame(columns=cols)
    d = E.P.dates[i]
    lo = d - pd.Timedelta(days=LIVE_DAYS)
    win = np.where((E.P.dates > lo) & (E.P.dates <= d))[0]
    rows = []
    for j in E.members[ends[-1]]:
        if not np.isfinite(E.P.r[i, j]):
            continue                                    # did not trade that session: no bar, no signal
        rj = win[np.isfinite(E.P.r[win, j])]
        if len(rj) < S.min_bars:
            continue
        try:
            g = eng.add_features(_frame(E, R, j, rj), S)
        except Exception:                               # a frame the ledger cannot read fires nothing
            continue
        for s, col in SETS.items():
            if bool(g[col].iloc[-1]):
                rows.append((d, str(E.P.ids[j]), str(E.P.names.iloc[j]), s, float(E.P.cl[i, j])))
    return pd.DataFrame(rows, columns=cols)


def log_signals(E, panel: pd.DataFrame, data: Path = DATA, log=print) -> list:
    """Compute and store every session from LIVE_FROM that the log does not hold. A session is computed on the bars up
    to it only, so a missed night is caught up exactly."""
    have = _done(data, "signals")
    todo = [i for i, d in enumerate(E.P.dates) if d >= LIVE_FROM and d not in have]
    if not todo:
        return []
    first = E.P.dates[0]
    R = _ratios(panel, E.P)
    wrote = []
    for i in todo:
        d = E.P.dates[i]
        if first > d - pd.Timedelta(days=LIVE_DAYS):
            raise ValueError(f"the store starts {first:%d %b %Y}, after {d:%d %b %Y}'s {LIVE_DAYS}-day window opens")
        ev = signals_at(E, R, i)
        _write(ev, _sig_path(data, d))
        wrote.append(d)
        n = ev["set"].value_counts()
        log(f"live log {d:%d %b %Y}: {int(n.get('P', 0))} P ▲, {int(n.get('L', 0))} L ▼")
    return wrote


def load_signals(data: Path = DATA) -> pd.DataFrame:
    files = sorted((data / "live" / "signals").glob("*/*.parquet"))
    if not files:
        return pd.DataFrame(columns=["date", "id", "symbol", "set", "close"])
    parts = [x for x in (pd.read_parquet(f) for f in files) if len(x)]      # a quiet session's file is empty
    if not parts:
        return pd.DataFrame(columns=["date", "id", "symbol", "set", "close"])
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def log_outcomes(E, data: Path = DATA, alias: "dict | None" = None, log=print) -> int:
    """For each signal date whose h-session window has ended (entry: the close after the signal; exit: h sessions
    later), each event's return and the equal-weight top 500's over the same span, written once."""
    sig = load_signals(data)
    if not len(sig):
        return 0
    amap = {**store.aliases(data), **(alias or {})}
    pos = pd.Series(np.arange(len(E.P.dates)), index=E.P.dates)
    col = pd.Series(np.arange(len(E.P.ids)), index=E.P.ids)
    lm = np.cumsum(np.log1p(np.nan_to_num(E.mkt, nan=0.0)))
    T, n = len(E.P.dates), 0
    for h in HS:
        have = _done(data, f"outcomes/h{h}")
        for d, g in sig.groupby("date"):
            if d in have or d not in pos.index:
                continue
            i = int(pos[d])
            if i + 1 + h > T - 1:
                continue                                # the window has not ended
            a, b = i + 1, i + 1 + h
            ids = g["id"].replace(amap)
            j = col.reindex(ids).to_numpy()
            ret = np.full(len(g), np.nan)
            ok = np.isfinite(j)
            jj = j[ok].astype(int)
            traded = np.isfinite(E.P.r[a, jj])
            ret[np.where(ok)[0]] = np.where(traded, np.exp(E.C[b, jj] - E.C[a, jj]) - 1, np.nan)
            mk = float(np.exp(lm[b] - lm[a]) - 1)
            out = pd.DataFrame({"date": d, "id": g["id"].to_numpy(), "set": g["set"].to_numpy(),
                                "entry": E.P.dates[a], "exit": E.P.dates[b], "ret": ret, "mkt": mk, "ex": ret - mk})
            _write(out, _out_path(data, h, d))
            n += 1
    if n:
        log(f"live log: {n} signal date(s) completed a window")
    return n


def load_outcomes(data: Path = DATA) -> pd.DataFrame:
    parts = []
    for h in HS:
        for f in sorted((data / "live" / "outcomes" / f"h{h}").glob("*/*.parquet")):
            parts.append(pd.read_parquet(f).assign(h=h))
    if not parts:
        return pd.DataFrame(columns=["date", "id", "set", "entry", "exit", "ret", "mkt", "ex", "h"])
    df = pd.concat(parts, ignore_index=True)
    for c in ("date", "entry", "exit"):
        df[c] = pd.to_datetime(df[c])
    return df


def live_stats(out: pd.DataFrame, s: str, h: int, by=None) -> dict:
    """One set at one horizon: events, dates, the per-date mean excess and its Newey-West t (lags = h), share beating
    the market. `by`: only windows that ended on or before it (a review)."""
    x = out[(out["set"] == s) & (out["h"] == h) & np.isfinite(out["ex"].astype(float))]
    if by is not None:
        x = x[x["exit"] <= by]
    daily = x.groupby("date")["ex"].mean()
    return dict(set=s, h=h, events=int(len(x)), dates=int(len(daily)), mean=float(daily.mean()) if len(daily) else np.nan,
                t=nw_t(daily.to_numpy(), h), beat=float((x["ex"] > 0).mean()) if len(x) else np.nan,
                tested=TESTED[(s, h)])


def review_sessions(dates) -> dict:
    """{year: the first stored session of February that year} for the review years the data has reached."""
    d = pd.DatetimeIndex(dates)
    out = {}
    for y in REVIEW_YEARS:
        x = d[d >= pd.Timestamp(y, 2, 1)]
        if len(x):
            out[y] = x[0]
    return out


def live_verdict(st: dict, year: int) -> str:
    """Part B's three conclusions for one set's 10-session record at a review."""
    s, m, t = st["set"], st["mean"], st["t"]
    if not np.isfinite(t):
        return "no conclusion"
    if (s == "P" and t <= -2.0) or (s == "L" and t >= 2.0):
        return "not holding live"
    short = st.get("short_t", np.nan)          # t of (tested mean - live, per date), in the set's own direction
    if year >= 2030 and np.isfinite(short) and short >= 2.0:
        return "weaker live than tested"
    return "no conclusion"


def live_record(data: Path = DATA, dates=None) -> dict:
    """What the app shows: the running numbers (10 and 21 sessions, P and L), the latest review's conclusions, the
    next review."""
    sig, out = load_signals(data), load_outcomes(data)
    run = [live_stats(out, s, h) for s in SETS for h in HS]
    reviews = review_sessions(dates if dates is not None else store.stored(data))
    last = None
    if reviews:
        y, at = max(reviews.items())
        verdict = {}
        for s in SETS:
            st = live_stats(out, s, 10, by=at)
            x = out[(out["set"] == s) & (out["h"] == 10) & (out["exit"] <= at) & np.isfinite(out["ex"].astype(float))]
            daily = x.groupby("date")["ex"].mean()
            sign = 1 if s == "P" else -1                 # the set's own direction
            st["short_t"] = nw_t((sign * (TESTED[(s, 10)] - daily)).to_numpy(), 10)
            verdict[s] = dict(st, verdict=live_verdict(st, y))
        last = dict(year=y, at=at, sets=verdict)
    nxt = next((y for y in REVIEW_YEARS if y not in reviews), None)
    return dict(since=LIVE_FROM, sessions=len(_done(data, "signals")), events=int(len(sig)),
                by_set=sig["set"].value_counts().to_dict() if len(sig) else {}, running=pd.DataFrame(run),
                last_review=last, next_review=nxt)


# ── A. R3 or R0 ─────────────────────────────────────────────────────────────────────────────────────────────────────

def r3_series(data: Path = DATA) -> dict:
    """{book: (v29's second-look months, the shadow's months)} of R3's monthly net excess minus R0's. The shadow's
    frame carries each month's exit, so a review counts only the months that had ended by then."""
    import ranks as RK
    sh = pd.read_parquet(data / "shadow_record.parquet") if (data / "shadow_record.parquet").exists() else pd.DataFrame()
    out = {}
    for book, f in (("broad", "broad_months.csv"), ("20", "book20_months.csv")):
        v = pd.read_csv(V29 / f, parse_dates=["sig", "entry", "exit"])
        pv = v[v["entry"] > V29_CUT].pivot(index="sig", columns="ranking", values="ex")
        past = (pv["R3"] - pv["R0"]).dropna()
        fw = pd.DataFrame(columns=["diff", "exit"])
        if len(sh):
            x = sh[(sh["book"] == book)].copy()
            x["sig"] = pd.to_datetime(x["sig"])
            x = x[x["sig"] >= RK.SHADOW_FROM]
            if len(x) and {"R0", "R3"} <= set(x["ranking"]):
                ps = x.pivot_table(index="sig", columns="ranking", values="ex", aggfunc="last")
                fw = pd.DataFrame({"diff": ps["R3"] - ps["R0"],
                                   "exit": pd.to_datetime(x.groupby("sig")["exit"].max())}).dropna(subset=["diff"])
        out[book] = (past, fw)
    return out


def r3_review(data: Path = DATA, dates=None) -> dict:
    """The running numbers for Part A, and the verdict at the latest review reached."""
    S = r3_series(data)
    past, fw = S["broad"]
    _, fw20 = S["20"]

    def at(by=None):
        f = fw if by is None else fw[fw["exit"] <= by]
        f20 = fw20 if by is None else fw20[fw20["exit"] <= by]
        pooled = pd.concat([past, f["diff"].astype(float)]) if len(f) else past
        return dict(months_past=int(len(past)), months_forward=int(len(f)), pooled_mean=float(pooled.mean()),
                    pooled_t=nw_t(pooled.to_numpy(), 3),
                    forward_mean=float(f["diff"].mean()) if len(f) else np.nan,
                    forward20_mean=float(f20["diff"].mean()) if len(f20) else np.nan, forward20_months=int(len(f20)))

    run = at()
    reviews = review_sessions(dates if dates is not None else store.stored(data))
    last = None
    if reviews:
        y, when = max(reviews.items())
        r = at(when)
        ok = (np.isfinite(r["pooled_t"]) and r["pooled_t"] >= R3_BAR[y] and np.isfinite(r["forward_mean"])
              and r["forward_mean"] > 0 and np.isfinite(r["forward20_mean"]) and r["forward20_mean"] >= 0)
        verdict = "promote" if ok else ("retire" if y == REVIEW_YEARS[-1] else "not yet")
        last = dict(r, year=y, at=when, bar=R3_BAR[y], verdict=verdict)
    nxt = next((y for y in REVIEW_YEARS if y not in reviews), None)
    return dict(running=run, last_review=last, next_review=nxt, next_bar=R3_BAR.get(nxt))

