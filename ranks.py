"""The ranked book: the one rule that passed v15's confirmation (studies/v15_ranks), computed live.

Every month, on its last session: take the NSE stocks with at least 252 sessions of returns and a close of at least
₹20, keep the 500 with the highest median traded value over the last 126 sessions (U500), and rank each by the average
of two cross-sectional ranks:

    momentum 6-1        the return from 126 to 21 sessions ago
    residual momentum   the sum of its daily returns net of beta x the equal-weight U500, 252 to 21 sessions ago,
                        over their std x sqrt(n) - how much it beat the market on its own, not by riding it

The book is the top fifth (about 100 names), equal-weight, bought at the close of the first session of the next
month and held to the close of the first session of the month after. Tested on 2007-2016 (design) and confirmed on
2017-2026 (sealed until then): +6.4% a year over the equal-weight U500 after 0.80% round-trip costs, t = 2.75 (+6.5%,
t = 2.80, with split stocks joined: v12.0.11).

This module is the research's arithmetic (studies/v15_ranks/research.py), restated for a panel that starts later
than 2006: `nh0` carries each stock's count of returns before the panel's first session, so "252 sessions of
history" means the same thing here as in the study. `verify.py` beside the study checks the two agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

U500, PRICE_MIN, HIST_MIN, MEDV_WIN, MEDV_MIN, TOP = 500, 20.0, 252, 126, 63, 0.20
COST_ROUND_TRIP = 0.008
RULE = "momentum 6-1 + residual momentum"


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    ids: pd.Index
    r: np.ndarray          # daily returns (sessions x stocks), nan where the stock did not trade or the move was dropped
    v: np.ndarray          # traded value, rupees
    cl: np.ndarray         # close
    nh0: np.ndarray        # returns each stock had before the panel's first session
    names: pd.Series       # id -> symbol (latest)

    @classmethod
    def from_long(cls, df: pd.DataFrame, base: pd.DataFrame) -> "Panel":
        """df: date, id, symbol, ret, value, close. base: id, nh0, symbol."""
        df = df.sort_values("date")
        piv = lambda c: df.pivot(index="date", columns="id", values=c).sort_index()
        R = piv("ret")
        ids = R.columns
        V, CL = piv("value").reindex(columns=ids), piv("close").reindex(columns=ids)
        b = base.set_index("id").reindex(ids)
        names = df.groupby("id")["symbol"].last().reindex(ids).fillna(b["symbol"])
        return cls(R.index, ids, R.to_numpy(np.float64), V.to_numpy(np.float64), CL.to_numpy(np.float64),
                   b["nh0"].fillna(0).to_numpy(np.float64), names)


class Engine:
    """Everything the screen needs from one panel."""

    def __init__(self, P: Panel, from_listing: bool = False, today: "pd.Timestamp | None" = None,
                 universe: "dict | None" = None):
        """from_listing: the panel starts where the data does (the study's 2006 panel). A later-starting panel (the
        app's bundle) ranks only month-ends whose whole 252-session window reads a market built from complete
        126-session liquidity medians: before that its universe, and so its residual momentum, can differ.
        today: the date it is (IST). The panel's newest month counts as ended - its last session a month-end - once a
        later month has begun, or once that session is the month's last weekday (its close is published, nothing can
        follow it in that month). Without it, a month ends only when a session of the next month is in the panel.
        universe: {month-end date: set of ids} - rank only within it (e.g. the F&O stocks on that day); a session
        between month-ends uses the latest set. None: the U500 by liquidity, as the study."""
        self.P = P
        self.universe = None
        if universe:
            self.universe = pd.Series(universe).sort_index()
        r = P.r
        self.C = np.cumsum(np.log1p(np.nan_to_num(r, nan=0.0)), axis=0)          # a missing day is flat
        self.nh = P.nh0[None, :] + np.cumsum(~np.isnan(r), axis=0)
        self.medv = pd.DataFrame(P.v).rolling(MEDV_WIN, min_periods=MEDV_MIN).median().to_numpy(np.float64)
        d = P.dates
        last = pd.Series(np.arange(len(d)), index=d).groupby([d.year, d.month]).max().to_numpy()
        # a month's last session is final once a session of the next month exists, or (given today) once the month is over
        self.month_ends = last[:-1] if len(last) else last
        if len(last) and today is not None:
            ld = d[last[-1]]
            final_wd = ld + pd.offsets.MonthEnd(0)
            while final_wd.weekday() >= 5:
                final_wd -= pd.Timedelta(days=1)
            if pd.Timestamp(today).to_period("M") > ld.to_period("M") or ld.normalize() >= final_wd.normalize():
                self.month_ends = last
        self.latest = len(d) - 1
        self.members = {i: self._members(i) for i in sorted(set(self.month_ends) | {self.latest})}
        self.mkt = self._market()
        if from_listing:
            self.warm = 0
        else:
            m0 = next((e for e in self.month_ends if e >= MEDV_WIN - 1), len(d))
            self.warm = m0 + 252

    def _members(self, i: int) -> np.ndarray:
        ok = (self.nh[i] >= HIST_MIN) & (self.P.cl[i] >= PRICE_MIN) & np.isfinite(self.medv[i])
        if self.universe is not None:
            k = self.universe.index.searchsorted(self.P.dates[i], side="right") - 1
            allowed = self.universe.iloc[k] if k >= 0 else set()
            ok &= self.P.ids.isin(list(allowed))
        idx = np.where(ok)[0]
        return idx[np.argsort(-self.medv[i, idx])][:U500]

    def _market(self) -> np.ndarray:
        """The equal-weight daily return of the latest final month-end's members."""
        r, mk, cur = self.P.r, np.full(len(self.P.dates), np.nan), None
        ends = set(self.month_ends)
        for t in range(len(r)):
            if cur is not None:
                x = r[t, cur]
                mk[t] = np.nanmean(x) if np.isfinite(x).any() else np.nan
            if t in ends:
                cur = self.members[t]
        return mk

    def rank(self, i: int) -> pd.DataFrame | None:
        """The U500 at session i, its two characteristics, the composite and the book flag. None without enough history."""
        if i < 251 or i < self.warm or i not in self.members:
            return None
        cols = self.members[i]
        r, C = self.P.r, self.C
        W = r[i - 251:i + 1][:, cols]
        m = self.mkt[i - 251:i + 1][:, None]
        ok = np.isfinite(W) & np.isfinite(m)
        n = ok.sum(0)
        Wz, mz = np.where(ok, W, 0.0), np.where(ok, m, 0.0)
        mw, mm = Wz.sum(0) / np.maximum(n, 1), mz.sum(0) / np.maximum(n, 1)
        cov = (Wz * mz).sum(0) / np.maximum(n, 1) - mw * mm
        var = (mz * mz).sum(0) / np.maximum(n, 1) - mm * mm
        with np.errstate(invalid="ignore", divide="ignore"):
            beta = cov / np.where(var > 0, var, np.nan)
            e = np.where(ok, W - beta[None, :] * m, np.nan)[: 252 - 21]
            k = np.isfinite(e).sum(0)
            res = np.nansum(e, 0) / (np.nanstd(e, 0) * np.sqrt(np.maximum(k, 1)))
        res[n < 200] = np.nan
        mom = np.exp(C[i - 21, cols] - C[i - 126, cols]) - 1
        df = pd.DataFrame({"id": self.P.ids[cols], "symbol": self.P.names.iloc[cols].to_numpy(), "mom61": mom, "resmom": res,
                           "medv": self.medv[i, cols], "liq_rank": np.arange(1, len(cols) + 1)})
        # as the study ranked it: the mean of the ranks a stock has (one where its residual momentum is not yet defined)
        df["score"] = df[["mom61", "resmom"]].rank(pct=True).mean(axis=1)
        valid = df["score"].notna()
        df["pct"] = df["score"].rank(pct=True)
        df["book"] = valid & (df["pct"] > 1 - TOP)
        df["rank"] = df["score"].rank(ascending=False, method="first")
        return df.sort_values("rank", na_position="last").reset_index(drop=True)

    def books(self) -> list[dict]:
        """Every final month-end the panel can rank: its signal session, entry session, ranking."""
        if getattr(self, "_books", None) is not None:
            return self._books
        out = []
        for i in self.month_ends:
            df = self.rank(i)
            if df is None or not df["score"].notna().any():
                continue
            entry = i + 1 if i + 1 < len(self.P.dates) else None
            out.append(dict(sig=self.P.dates[i], i=i, entry=self.P.dates[entry] if entry is not None else None, rank=df))
        self._books = out
        return out

    def hold_returns(self, i: int, cols_ids: pd.Index, e1: int, e2: int) -> pd.Series:
        j = self.P.ids.get_indexer(cols_ids)
        return pd.Series(np.exp(self.C[e2, j] - self.C[e1, j]) - 1, index=cols_ids)

    def live_record(self, rank_of=None) -> pd.DataFrame:
        """Monthly excess of the book over the equal-weight U500 for every complete holding month in the panel,
        net of 0.40% on every unit bought or sold, as the study measured it. `rank_of(book)`, if given, ranks each
        month instead of the composite (the R3 shadow); where it returns None the record stops."""
        bk = self.books()
        ends = list(self.month_ends)
        rows, prev = [], set()
        for k, b in enumerate(bk):
            i = b["i"]
            nxt = [e for e in ends if e > i]
            if not nxt or nxt[0] + 1 >= len(self.P.dates):
                continue
            e1, e2 = i + 1, nxt[0] + 1
            df = b["rank"] if rank_of is None else rank_of(b)
            if df is None:
                break
            df = df.dropna(subset=["score"])
            h = self.hold_returns(i, pd.Index(b["rank"]["id"]), e1, e2)
            top = set(df.loc[df["book"], "id"])
            n = max(len(top), 1)
            traded = (len(top - prev) + len(prev - top)) / n if prev else 1.0
            prev = top
            bench, gross = h.mean(), h.reindex(list(top)).mean()
            rows.append(dict(sig=b["sig"], entry=self.P.dates[e1], exit=self.P.dates[e2], gross=gross - bench,
                             net=gross - COST_ROUND_TRIP / 2 * traded - bench, traded=traded, book=gross, bench=bench))
        return pd.DataFrame(rows)

    def changes(self) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
        """(current book, entered at its rebalance, left at its rebalance)."""
        bk = self.books()
        if not bk:
            return None, None, None
        cur = bk[-1]["rank"]
        book = cur[cur["book"]]
        if len(bk) < 2:
            return book, book.iloc[0:0], book.iloc[0:0]
        prev = bk[-2]["rank"]
        was = set(prev.loc[prev["book"], "id"])
        now = set(book["id"])
        entered = book[~book["id"].isin(was)]
        left = prev[prev["id"].isin(was - now)].copy()
        left = left.merge(cur[["id", "rank", "pct"]].rename(columns={"rank": "rank_now", "pct": "pct_now"}), on="id", how="left")
        return book, entered, left


# ── the data: a bundle in the repo, refreshed nightly, plus any session NSE published after it ─────────────────────
from pathlib import Path   # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "ranks"
KEEP_SESSIONS = 760                # three years: the 252-session window, its 126-session lead-in, and the months shown
PRUNE_VALUE = 5e6                  # a stock whose median traded value is under ₹50 lakh is nowhere near the top 500


OHLC = ("open_bp", "high_bp", "low_bp")   # open, high and low over the close (nse_eq.ratios), stored as whole basis
                                          # points from 1 (int16): the trend tape's risk reads them (the R3 shadow)


def to_bp(x) -> pd.Series:
    """A ratio to the close (1.0123) as whole basis points from 1 (123), int16; missing stays missing."""
    x = pd.to_numeric(pd.Series(x), errors="coerce").astype(float)
    return np.round((x - 1.0) * 1e4).clip(-32767, 32767).astype("Int16")


def load_bundle(data: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(panel rows: date, id, ret, value, close, open_bp, high_bp, low_bp; base: id, nh0, symbol, name; record: the
    study's monthly book)."""
    panel = pd.read_parquet(data / "panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    base = pd.read_parquet(data / "base.parquet")
    if "name" not in base:
        base["name"] = ""
    record = pd.read_parquet(data / "record.parquet")
    return panel, base, record


SPLIT_GAP = 10                     # sessions between an ISIN's last day and its successor's first, at most


def split_aliases(spans: pd.DataFrame, dates: pd.DatetimeIndex) -> dict:
    """{later id: first id} for a stock that moved to a new ISIN: the same symbol, the new ISIN's first session within
    SPLIT_GAP sessions after the old one's last. NSE issues a new ISIN on a face-value split; without this the stock
    starts again with no history and cannot rank for a year (MCX after Jan 2026). A chain (two splits) maps to its first.

    spans: id, symbol, first, last (the first and last session the id has data)."""
    pos = pd.Series(np.arange(len(dates)), index=pd.DatetimeIndex(dates))
    s = spans.dropna(subset=["first", "last"])
    s = s[s["symbol"].notna() & (s["symbol"].astype(str) != "")]
    alias = {}
    for _, g in s.sort_values("first").groupby("symbol", sort=False):
        rows = list(g.itertuples(index=False))
        for a, b in zip(rows, rows[1:]):
            gap = pos.get(b.first, -1) - pos.get(a.last, -1)
            if 0 < gap <= SPLIT_GAP and str(a.id).startswith("INE") and str(b.id).startswith("INE"):
                alias[b.id] = alias.get(a.id, a.id)
    return alias


def join_splits(panel: pd.DataFrame, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fold each later ISIN of a split stock into its first (split_aliases): its rows take the first id, its count of
    earlier returns is added to the first's, and the first takes its symbol and name (the latest). On the new ISIN's first
    session NSE's previous close is the old, unadjusted price, so that one return reads as a move beyond nse_eq.JUMP (±40%) and is
    already dropped (a flat day); every other return is the stock's own.
    Returns (panel, base, {later id: first id})."""
    if not len(panel):
        return panel, base, {}
    g = panel.groupby("id")["date"]
    sym = base.set_index("id")["symbol"]
    spans = pd.DataFrame({"first": g.min(), "last": g.max()})
    spans["symbol"] = sym.reindex(spans.index)
    alias = split_aliases(spans.rename_axis("id").reset_index(), pd.DatetimeIndex(np.sort(panel["date"].unique())))
    if not alias:
        return panel, base, {}
    panel = panel.copy()
    panel["id"] = panel["id"].replace(alias)
    panel = panel.sort_values(["date", "id"]).drop_duplicates(["date", "id"], keep="last").reset_index(drop=True)
    b = base.set_index("id")
    for later, first in alias.items():
        if later not in b.index:
            continue
        if first in b.index:
            b.loc[first, "nh0"] = b.loc[first, "nh0"] + b.loc[later, "nh0"]
            for c in ("symbol", "name"):
                if c in b and str(b.loc[later, c]):
                    b.loc[first, c] = b.loc[later, c]
        else:
            b.loc[first] = b.loc[later]
    b = b.drop(index=[i for i in alias if i in b.index])
    b.index.name = "id"
    return panel, b.reset_index(), alias


def extend(panel: pd.DataFrame, base: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append sessions (nse_eq.session rows) the panel does not have; new stocks join the base with no history."""
    if new is None or not len(new):
        return panel, base
    new = new[~new["date"].isin(panel["date"].unique())]
    if not len(new):
        return panel, base
    rows = new[["date", "id", "ret", "value", "close"]].astype({"ret": "float32", "value": "float32", "close": "float32"})
    for c, r in zip(OHLC, ("openr", "highr", "lowr")):          # nse_eq's ratios, when the session has them
        if r in new:
            rows[c] = to_bp(new[r]).to_numpy()
    panel = pd.concat([panel, rows], ignore_index=True)
    latest = new.sort_values("date").groupby("id")[["symbol", "name"]].last()
    b = base.set_index("id")
    add = latest.index.difference(b.index)
    b = pd.concat([b, pd.DataFrame({"nh0": 0, "symbol": latest.loc[add, "symbol"], "name": latest.loc[add, "name"]}, index=add)])
    b.loc[latest.index, "symbol"] = latest["symbol"]
    b.loc[latest.index, "name"] = latest["name"]
    b.index.name = "id"
    return panel, b.reset_index()


def trim(panel: pd.DataFrame, base: pd.DataFrame, keep: int = KEEP_SESSIONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the last `keep` sessions and the stocks that were ever liquid enough to matter in them. Every return
    dropped is counted into its stock's nh0, so a stock's history (252 sessions to enter the universe) stays exact."""
    dates = np.sort(panel["date"].unique())
    drop = panel["date"] < dates[-keep] if len(dates) > keep else pd.Series(False, index=panel.index)
    # thin = never liquid anywhere in the window: its 126-session median value never reached the bar, so it was never
    # near a top-500 universe and dropping it changes no book, past or present
    V = panel.pivot_table(index="date", columns="id", values="value", aggfunc="last").sort_index()
    peak = V.rolling(MEDV_WIN, min_periods=MEDV_MIN).median().max()
    thin = set(peak[~(peak >= PRUNE_VALUE)].index)
    drop |= panel["id"].isin(thin)
    gone = panel[drop & panel["ret"].notna()].groupby("id").size()
    b = base.set_index("id")
    b.loc[gone.index, "nh0"] = b.loc[gone.index, "nh0"] + gone
    b.index.name = "id"
    return panel[~drop].reset_index(drop=True), b.reset_index()


def live(fetch: bool = True, today: "pd.Timestamp | None" = None, data: Path = DATA, progress=None) -> dict:
    """The engine on the bundle plus every session NSE has published since, and the record to date.

    `progress(pct, label, sub)`, if given, hears each phase: the record, the NSE sessions one by one,
    the ranking, the book."""
    def say(pct, label, sub=""):
        if progress:
            progress(pct, label, sub)

    say(4, "Loading the record", "the bundled NSE top 500 panel and the study's record")
    panel, base, record = load_bundle(data)
    last = panel["date"].max()
    fetched, error = 0, None
    if fetch:
        import nse_eq
        try:
            today = (today or pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)).normalize()
            say(10, "Fetching NSE sessions", f"every session after {last:%d %b %Y}")
            new = nse_eq.sessions_after(last.date(), today.date(), progress=lambda k, n, d: say(
                10 + int(40 * k / n), "Fetching NSE sessions", f"{d:%d %b %Y} · {k} of {n} weekdays"))
            if len(new):
                fetched = int(new["date"].nunique())
                panel, base = extend(panel, base, new)
        except Exception as exc:          # the bundle alone still ranks
            error = f"{type(exc).__name__}: {exc}"
    panel, base, alias = join_splits(panel, base)       # a split stock keeps its history (split_aliases)
    say(55, "Ranking the top 500", f"{panel['date'].nunique():,} sessions · {base['id'].nunique():,} names")
    rows = panel.merge(base[["id", "symbol"]], on="id", how="left")
    E = Engine(Panel.from_long(rows, base), today=today or pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None))
    names = base.set_index("id")["name"] if "name" in base else pd.Series(dtype=str)
    rec = record.copy()
    lr = E.live_record()
    if len(lr):
        lr = lr[lr["sig"] > rec["sig"].max()]
        lr["period"] = "live"
        rec = pd.concat([rec, lr], ignore_index=True)
    book = None
    say(80, "Carrying the book forward", "the 20-name book through every month-end since the study")
    if (data / "book20_state.parquet").exists():
        st0 = pd.read_parquet(data / "book20_state.parquet")
        st0["id"] = st0["id"].replace(alias)
        b20 = roll_book(E, st0)
        r20 = pd.read_parquet(data / "book20_record.parquet")
        if len(b20["record"]):
            r20 = pd.concat([r20, b20["record"][b20["record"]["sig"] > r20["sig"].max()]], ignore_index=True)
        b20["record"] = r20
        book = b20
    return dict(engine=E, record=rec, names=names, bundle_last=last, fetched=fetched, fetch_error=error,
                last_session=E.P.dates[-1], book=book)


# ── the practical book (studies/v16_practical): 20 names, sold only when ranked worse than 100 ─────────────────────
BOOK_N, BOOK_K = 20, 100


def _book_trades(rank: pd.Series, held: "list[str]", n: int = BOOK_N, k: int = BOOK_K) -> tuple[list, list, list]:
    """(sell, keep, buy) for a book holding `held`, against one month's ranks (id -> rank, best 1)."""
    sell = [i for i in held if not (rank.get(i, np.inf) <= k)]
    keep = [i for i in held if i not in sell]
    buy = [i for i in rank.sort_values().index if i not in keep][: max(0, n - len(keep))]
    return sell, keep, buy


def roll_book(E: "Engine", state: pd.DataFrame, n: int = BOOK_N, k: int = BOOK_K, rank_of=None) -> dict:
    """Carry the study's 20-name book forward through every month-end the engine has ranked since it.

    state: id, value, since, last_sig, as_of - the book after the study's last complete month, valued at the close of
    the session the next book was traded on. Returns the holdings now (value, since), the latest month's trades, and
    one record row for each month completed since (the book's return and the equal-weight 500's). `rank_of(book)`, if
    given, ranks each month instead of the composite (the R3 shadow); where it returns None the roll stops."""
    last_sig = pd.Timestamp(state["last_sig"].iloc[0])
    hold = dict(zip(state["id"], state["value"].astype(float)))
    since = dict(zip(state["id"], pd.to_datetime(state["since"])))
    bk = [b for b in E.books() if b["sig"] > last_sig]
    if bk and (bk[0]["sig"].to_period("M") - last_sig.to_period("M")).n > 1:
        raise ValueError(f"the book's state ({last_sig:%b %Y}) is older than the data can rank ({bk[0]['sig']:%b %Y}): "
                         "run scripts/refresh_ranks.py, which carries the state forward")
    rows, trades, done = [], None, None
    for j, b in enumerate(bk):
        rk = b["rank"] if rank_of is None else rank_of(b)
        if rk is None:
            break
        rk = rk.dropna(subset=["score"])
        rank = rk.set_index("id")["rank"]
        v0 = sum(hold.values())
        sell, keep, buy = _book_trades(rank, list(hold), n, k)
        cash = sum(hold[i] for i in sell) * (1 - COST_ROUND_TRIP / 2)
        cash *= (1 - COST_ROUND_TRIP / 2) if buy else 1.0
        new = {i: cash / len(buy) for i in buy} if buy else {}
        hold = {**{i: hold[i] for i in keep}, **new}
        since = {**{i: since[i] for i in keep}, **{i: b["sig"] for i in buy}}
        trades = dict(sig=b["sig"], entry=b["entry"], sell=sell, buy=buy, keep=keep)
        if b["entry"] is None:
            break                                            # set, not yet traded
        e1 = b["i"] + 1
        nxt = bk[j + 1]["i"] + 1 if j + 1 < len(bk) and bk[j + 1]["i"] + 1 < len(E.P.dates) else None
        e2 = nxt if nxt is not None else E.latest
        ids = list(hold)
        g = np.exp(E.C[e2, E.P.ids.get_indexer(ids)] - E.C[e1, E.P.ids.get_indexer(ids)])
        hold = {i: v * gi for (i, v), gi in zip(hold.items(), g)}
        if nxt is not None:
            bench = E.hold_returns(e1, pd.Index(rk["id"]), e1, e2).mean()
            rows.append(dict(sig=b["sig"], entry=E.P.dates[e1], exit=E.P.dates[e2], ret=sum(hold.values()) / v0 - 1,
                             bench=bench, buys=len(buy), sells=len(sell), n=len(hold)))
            # the state after this complete month, as the study left its own: valued at the next book's trade close
            done = pd.DataFrame({"id": list(hold), "value": list(hold.values()), "since": [since[i] for i in hold]})
            done["last_sig"], done["as_of"] = b["sig"], E.P.dates[e2]
    rec = pd.DataFrame(rows)
    if len(rec):
        rec["ex"], rec["period"] = rec["ret"] - rec["bench"], "live"
    return dict(hold=hold, since=since, trades=trades, record=rec, state=done,
                pending=bool(bk) and bk[-1]["entry"] is None)


def my_trades(E: "Engine", rank_df: pd.DataFrame, symbols: "list[str]", n: int = BOOK_N, k: int = BOOK_K) -> dict:
    """The month's trades for a book you hold yourself: symbols in, (sell, keep, buy, unknown) out."""
    sym2id = {s.upper(): i for i, s in E.P.names.items()}
    ids = [sym2id[s] for s in symbols if s in sym2id]
    unknown = [s for s in symbols if s not in sym2id]
    rank = rank_df.dropna(subset=["score"]).set_index("id")["rank"]
    sell, keep, buy = _book_trades(rank, ids, n, k)
    return dict(sell=sell, keep=keep, buy=buy, unknown=unknown)


# ── the R3 shadow (studies/v29_rank_trend): momentum and the trend tape, recorded beside the book from Jan 2027 ─────────
# v29 tested ranking on momentum 6-1, residual momentum and Sanket's trend tape, a third each (R3). It was better in
# every period, but not by enough to pass (2017-26: +0.8% a year over the shipped ranking, t 1.25). Its rule was fixed
# on 21 Dec 2026, so every month from the Dec 2026 month-end on is out of sample for it. The nightly refresh records
# both rankings' books here; nothing in the book the app offers changes.
SHADOW_FROM = pd.Timestamp("2026-12-31")   # R3's first month-end out of sample (traded 1 Jan 2027)
TAPE_MIN = 253                            # bars before the tape's first reading (engine.add_features)
SHADOW_FILES = dict(tape="r3_tape.parquet", state="book20_r3_state.parquet", record="shadow_record.parquet")


def tape_at(panel: pd.DataFrame, ids, when: pd.Timestamp) -> pd.Series:
    """The trend tape (engine.add_features' LG_Trend) of each id at session `when`, from the bundle's rows up to it:
    the sessions it traded, its price rebuilt from returns (split-adjusted, as the study), open/high/low from the
    stored ratios. nan for a stock that did not trade that session or has fewer than TAPE_MIN sessions."""
    import engine as eng
    st = eng.EngineSettings()
    x = panel[(panel["date"] <= when) & panel["id"].isin(set(ids)) & np.isfinite(panel["ret"].astype(float))]
    out = {}
    for i, g in x.sort_values("date").groupby("id", sort=False):
        if len(g) < TAPE_MIN or g["date"].iloc[-1] != when:
            out[i] = np.nan
            continue
        c = np.exp(np.cumsum(np.log1p(g["ret"].to_numpy(np.float64))))
        r = {k: 1.0 + pd.to_numeric(g[k], errors="coerce").astype(float).fillna(0.0).to_numpy() / 1e4 if k in g else 1.0
             for k in OHLC}
        d = pd.DataFrame({"Open": c * r["open_bp"], "High": c * r["high_bp"], "Low": c * r["low_bp"], "Close": c, "Volume": 1.0},
                         index=pd.DatetimeIndex(g["date"]))
        d["High"] = d[["High", "Open", "Close"]].max(axis=1)
        d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
        try:
            out[i] = float(pd.to_numeric(eng.add_features(d, st)["LG_Trend"], errors="coerce").iloc[-1])
        except Exception:                       # a frame the ledger cannot read: no reading, as a missing characteristic
            out[i] = np.nan
    return pd.Series(out, dtype=float).reindex(list(ids))


def rank_r3(rk: pd.DataFrame, tape: pd.Series) -> pd.DataFrame:
    """Engine.rank's table re-ranked on R3: the mean of the percentile ranks of momentum 6-1, residual momentum and the
    tape, over those the stock has (as the composite treats a missing residual momentum)."""
    df = rk.copy()
    df["tape"] = df["id"].map(tape).astype(float)
    df["score"] = df[["mom61", "resmom", "tape"]].rank(pct=True).mean(axis=1)
    df["pct"] = df["score"].rank(pct=True)
    df["book"] = df["score"].notna() & (df["pct"] > 1 - TOP)
    df["rank"] = df["score"].rank(ascending=False, method="first")
    return df.sort_values("rank", na_position="last").reset_index(drop=True)


def r3_ranker(tapes: pd.DataFrame):
    """rank_of for live_record / roll_book: the composite before SHADOW_FROM, R3 from it, None where no tape is stored."""
    by = {d: g.set_index("id")["tape"] for d, g in tapes.groupby("sig")} if len(tapes) else {}

    def rank_of(b):
        if b["sig"] < SHADOW_FROM:
            return b["rank"]
        t = by.get(pd.Timestamp(b["sig"]))
        return None if t is None else rank_r3(b["rank"], t)
    return rank_of


def update_shadow(E: "Engine", panel: pd.DataFrame, data: Path = DATA, log=print) -> pd.DataFrame:
    """The nightly step: the tape at every month-end from SHADOW_FROM the bundle has not read yet, then the month(s)
    each book completed since, appended to the shadow record (book: broad / 20, ranking: R0 / R3). R0's rows are the
    app's own records; R3's 20-name book starts from R0's holdings and differs only from SHADOW_FROM on."""
    f = {k: data / v for k, v in SHADOW_FILES.items()}
    tapes = pd.read_parquet(f["tape"]) if f["tape"].exists() else pd.DataFrame(columns=["sig", "id", "tape"])
    tapes["sig"] = pd.to_datetime(tapes["sig"])
    have = set(tapes["sig"])
    for b in E.books():
        if b["sig"] >= SHADOW_FROM and b["sig"] not in have:
            t = tape_at(panel, b["rank"]["id"], b["sig"])
            tapes = pd.concat([tapes, pd.DataFrame({"sig": b["sig"], "id": t.index, "tape": t.to_numpy(np.float32)})], ignore_index=True)
            log(f"R3 shadow: tape read at {b['sig']:%d %b %Y} for {int(t.notna().sum())} of {len(t)} names")
    if len(tapes):
        tapes.to_parquet(f["tape"], index=False)
    rank_of = r3_ranker(tapes)
    rows = []
    for nm, rf in (("R0", None), ("R3", rank_of)):
        lr = E.live_record(rank_of=rf)
        if len(lr):
            rows.append(pd.DataFrame({"book": "broad", "ranking": nm, "sig": lr["sig"], "entry": lr["entry"], "exit": lr["exit"],
                                      "ret": lr["book"] - COST_ROUND_TRIP / 2 * lr["traded"], "bench": lr["bench"],
                                      "ex": lr["net"], "turnover": lr["traded"]}))
    r20 = pd.read_parquet(data / "book20_record.parquet") if (data / "book20_record.parquet").exists() else pd.DataFrame()
    if len(r20):
        rows.append(pd.DataFrame({"book": "20", "ranking": "R0", "sig": r20["sig"], "entry": r20["entry"], "exit": r20["exit"],
                                  "ret": r20["ret"], "bench": r20["bench"], "ex": r20["ex"], "turnover": r20["buys"]}))
    if not f["state"].exists() and (data / "book20_state.parquet").exists():
        st = pd.read_parquet(data / "book20_state.parquet")
        if pd.Timestamp(st["last_sig"].iloc[0]) < SHADOW_FROM:
            st.to_parquet(f["state"], index=False)           # R3's book starts as the app's, before its first month
    if f["state"].exists():
        st = pd.read_parquet(f["state"])
        b3 = roll_book(E, st, rank_of=rank_of)
        if b3["state"] is not None:
            b3["state"].to_parquet(f["state"], index=False)
        r = b3["record"]
        if len(r):
            rows.append(pd.DataFrame({"book": "20", "ranking": "R3", "sig": r["sig"], "entry": r["entry"], "exit": r["exit"],
                                      "ret": r["ret"], "bench": r["bench"], "ex": r["ex"], "turnover": r["buys"]}))
    new = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    new = new[new["sig"] >= SHADOW_FROM] if len(new) else new
    old = pd.read_parquet(f["record"]) if f["record"].exists() else pd.DataFrame(columns=new.columns if len(new) else [])
    if len(new):
        last = old.groupby(["book", "ranking"])["sig"].max() if len(old) else pd.Series(dtype="datetime64[ns]")
        keep = [g[g["sig"] > last.get(k, pd.Timestamp.min)] for k, g in new.groupby(["book", "ranking"])]
        add = pd.concat(keep, ignore_index=True)
        if len(add):
            old = pd.concat([old, add], ignore_index=True).sort_values(["book", "ranking", "sig"]).reset_index(drop=True)
            log(f"R3 shadow: {len(add)} month row(s) added")
    if len(old) or not f["record"].exists():
        old.to_parquet(f["record"], index=False)
    return old


def load_shadow(data: Path = DATA) -> "pd.DataFrame | None":
    """The shadow record (book, ranking, sig, entry, exit, ret, bench, ex, turnover), None before it exists."""
    f = data / SHADOW_FILES["record"]
    return pd.read_parquet(f) if f.exists() else None
