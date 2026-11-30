"""The ranked book: the one rule that passed v15's confirmation (studies/v15_ranks), computed live.

Every month, on its last session: take the NSE stocks with at least 252 sessions of returns and a close of at least
₹20, keep the 500 with the highest median traded value over the last 126 sessions (U500), and rank each by the average
of two cross-sectional ranks:

    momentum 6-1        the return from 126 to 21 sessions ago
    residual momentum   the sum of its daily returns net of beta x the equal-weight U500, 252 to 21 sessions ago,
                        over their std x sqrt(n) - how much it beat the market on its own, not by riding it

The book is the top fifth (about 100 names), equal-weight, bought at the close of the first session of the next
month and held to the close of the first session of the month after. Tested on 2007-2016 (design) and confirmed on
2017-2026 (sealed until then): +6.4% a year over the equal-weight U500 after 0.80% round-trip costs, t = 2.75.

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

    def __init__(self, P: Panel, from_listing: bool = False, today: "pd.Timestamp | None" = None):
        """from_listing: the panel starts where the data does (the study's 2006 panel). A later-starting panel (the
        app's bundle) ranks only month-ends whose whole 252-session window reads a market built from complete
        126-session liquidity medians: before that its universe, and so its residual momentum, can differ.
        today: the date it is (IST). The panel's newest month counts as ended - its last session a month-end - once a
        later month has begun, or once that session is the month's last weekday (its close is published, nothing can
        follow it in that month). Without it, a month ends only when a session of the next month is in the panel."""
        self.P = P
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

    def live_record(self) -> pd.DataFrame:
        """Monthly excess of the book over the equal-weight U500 for every complete holding month in the panel,
        net of 0.40% on every unit bought or sold, as the study measured it."""
        bk = self.books()
        ends = list(self.month_ends)
        rows, prev = [], set()
        for k, b in enumerate(bk):
            i = b["i"]
            nxt = [e for e in ends if e > i]
            if not nxt or nxt[0] + 1 >= len(self.P.dates):
                continue
            e1, e2 = i + 1, nxt[0] + 1
            df = b["rank"].dropna(subset=["score"])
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


def load_bundle(data: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(panel rows: date, id, ret, value, close; base: id, nh0, symbol, name; record: the study's monthly book)."""
    panel = pd.read_parquet(data / "panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    base = pd.read_parquet(data / "base.parquet")
    if "name" not in base:
        base["name"] = ""
    record = pd.read_parquet(data / "record.parquet")
    return panel, base, record


def extend(panel: pd.DataFrame, base: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append sessions (nse_eq.session rows) the panel does not have; new stocks join the base with no history."""
    if new is None or not len(new):
        return panel, base
    new = new[~new["date"].isin(panel["date"].unique())]
    if not len(new):
        return panel, base
    rows = new[["date", "id", "ret", "value", "close"]].astype({"ret": "float32", "value": "float32", "close": "float32"})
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


def live(fetch: bool = True, today: "pd.Timestamp | None" = None, data: Path = DATA) -> dict:
    """The engine on the bundle plus every session NSE has published since, and the record to date."""
    panel, base, record = load_bundle(data)
    last = panel["date"].max()
    fetched, error = 0, None
    if fetch:
        import nse_eq
        try:
            today = (today or pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)).normalize()
            new = nse_eq.sessions_after(last.date(), today.date())
            if len(new):
                fetched = int(new["date"].nunique())
                panel, base = extend(panel, base, new)
        except Exception as exc:          # the bundle alone still ranks
            error = f"{type(exc).__name__}: {exc}"
    rows = panel.merge(base[["id", "symbol"]], on="id", how="left")
    E = Engine(Panel.from_long(rows, base), today=today or pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None))
    names = base.set_index("id")["name"] if "name" in base else pd.Series(dtype=str)
    rec = record.copy()
    lr = E.live_record()
    if len(lr):
        lr = lr[lr["sig"] > rec["sig"].max()]
        lr["period"] = "live"
        rec = pd.concat([rec, lr], ignore_index=True)
    return dict(engine=E, record=rec, names=names, bundle_last=last, fetched=fetched, fetch_error=error,
                last_session=E.P.dates[-1])
