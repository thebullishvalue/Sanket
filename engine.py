"""
Sanket's signal engine — the two sets that held up, on Pragyam's ledger (v12).

THE STACK
─────────
    ledger.py   Pragyam's engine, ported bar for bar from pragyam.pine: the risk forecast, the
                trend tape, the learned cones and the stretch ladder; and the two signal sets
                read from them (P ▲, L ▼). It needs a name's daily OHLC and nothing else.
    engine.py   THIS FILE — settings, the per-symbol event columns, the snapshot row the
                screen carries, and the cross-sectional order.
    edge.py     each set's measured expectancy on the universe on screen.

v12 removed the Pragati layer (conviction × value, the trace, the grid, the tapes, the macro
drivers and the intraday ladder): Sanket's own v8 and v9 audits measured those readings with
almost no timing information, and the stretch ranking built on them at about zero since 2021.

THE TWO SETS (ledger.py has the exact rules)
────────────
    P · PULL-BACK  ▲ the trend tape at 1 or more while the surprise column crosses below zero:
                   a strong stock on a short dip. NSE top 500, daily, over the equal-weight
                   market, 2007–16 / 2017–26: +0.77% / +0.40% over the 10-session hold (t 4.4 / 3.1),
                   +1.49% / +0.88% over 21 (t 5.0 / 3.7). About half its signals beat the market,
                   and at 0.80% a round trip the 10-session edge does not cover the cost
                   (studies/v20_bottoms, v23_signals, v26_pick; records from v27_set_records, on v35's corrected data).
    L · LAGGING    ▼ the column flips down below the midline, risk calm and not rising, the
                   ladder and the trend down. −0.42% / −0.25% over 10 sessions (t −2.9 / −1.9),
                   −0.99% / −0.65% over 21 (t −4.0 / −3.3), but the names roughly held their
                   price: lagging, not falling.
    READY          a set's conditions in place but the trigger, the column at or above zero.

THE ORDER of a screen: a ▲ / ▼ on this bar first on its side, then every name by its trend
tape — highest first on the long side, lowest first on the short. The trend tape alone, as a
ranking, earned +15.1% a year over the NSE top 500 on 2017–26 (studies/v21_system).

Bar convention: an event is committed on the close of the bar that produced it; entry is the
next session's open. A signal on a session that has not closed yet is provisional until it does.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import ledger as lg
import say

# Hold horizon in bars — how long an event stays "open" in the tables, and the forward window the
# Edge Study measures. Declared in v7 and never re-chosen after the fact.
HORIZON = 10

# Round-trip cost for the Edge Study and the cost gate, in basis points. NSE universes are charged what every NSE study
# here charges (0.40% each way: brokerage, taxes and slippage); elsewhere a liquid instrument's spread.
COST_BPS = 3.0
NSE_COST_BPS = 80.0
NSE_UNIVERSES = ("India Indexes", "ETF Index")

# The largest edge the source family had shown on any instrument group, as a ceiling: a cost
# above it cannot be survived (the cost gate), and a test whose minimum detectable effect exceeds
# it cannot resolve anything (edge.py).
LARGEST_KNOWN_EFFECT = 0.036

# Cost-gate fallback in bps before a study has measured this universe's own cost charge.
POOLED_BREAKEVEN_BPS = 7.0

# Bars before a name can signal: the risk forecast's 252-bar warm-up and the trend tape's
# 252-bar look-back, with a margin. Set L also needs risk's 500-bar rank (bar ~752) and fires
# from there by itself; a name between the two can fire P and not yet L.
MIN_BARS = 300

UNIVERSE_CLASS_MAP = {
    "US Indexes": "US index / ETF", "India Indexes": "India index", "Global Indexes": "International equity",
    "ETF Index": "India index", "Commodities": "Commodity", "Currency": "FX", "Global Macro": "Rates / Credit",
    "Crypto": "Other / unknown",
}


def instrument_class(universe: str, selected_index: str | None = None) -> str:
    """The display label for a universe. Nothing computes from it."""
    return UNIVERSE_CLASS_MAP.get(universe, "Other / unknown")


# ════════════════════════════════════════════════════════════════════════════════════════
# THE SETS, IN WORDS
# ════════════════════════════════════════════════════════════════════════════════════════
KIND_GLYPH = {"P": "▲", "L": "▼"}                 # P is always ▲, L always ▼
EVENT_LABEL = {("P", 1): "▲ P · PULL-BACK", ("L", -1): "▼ L · LAGGING"}


def event_label(side: int, tag: str) -> str:
    """'▲ P', '▼ L' — an event named by the set that fired it."""
    return f"{'▲' if side > 0 else '▼'} {tag}" if tag else ""


TRIGGER_PROSE = "P ▲ a pull-back in a strong trend · L ▼ a name lagging its peers"
SET_TITLE = {"P": "Pull-back", "L": "Lagging"}
SET_LINE = {
    "P": "a strong stock on a short dip: the trend tape at 1 or more, the column crossing below zero",
    "L": "behind its peers: the column flips down below the midline, risk calm, the ladder and trend down",
}
SET_CONDITIONS = {
    "P": ("trend tape at 1 or more", "the column crosses below zero"),
    "L": ("the column flips negative", "close below the midline", "risk calm", "risk not rising",
          "ladder leaning down", "trend down"),
}
# What each set has measured, and where (studies/v27_set_records, v26_pick): the line a reader needs
# beside it. Quoted at the screen's own 10-session hold first, then 21 sessions.
SET_RECORD = {
    "P": "On the NSE top 500 it led the market by +0.77% in 2007–16 and +0.40% in 2017–26 over 10 sessions, "
         "+1.49% and +0.88% over 21; about half its signals beat the market",
    "L": "On the NSE top 500 it trailed the market by 0.42% in 2007–16 and 0.25% in 2017–26 over 10 sessions, "
         "0.99% and 0.65% over 21; the price itself roughly held",
}


# ════════════════════════════════════════════════════════════════════════════════════════
# SETTINGS
# ════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class EngineSettings:
    """One run's configuration. Nothing in it is fitted, and nothing is a user knob."""
    timeframe: str = "Daily"
    horizon: int = HORIZON
    cost_bps: float = COST_BPS
    iclass: str = "Other / unknown"

    @property
    def params_sig(self) -> tuple:
        """Everything that changes a per-symbol frame."""
        return ("ledger", int(self.horizon))

    @property
    def study_sig(self) -> tuple:
        """The Edge Study's identity."""
        return self.params_sig + (f"c{self.cost_bps:g}", "m3")       # m3: v12.4.0, on cleaned bars (bars.py)

    @property
    def trigger_label(self) -> str:
        return TRIGGER_PROSE

    @property
    def min_bars(self) -> int:
        return MIN_BARS

    def cost_ok(self, study=None) -> bool:
        return cost_ok(self.cost_bps, study)

    def cost_basis(self, study=None) -> str:
        return cost_basis(study)


def settings_for(universe, selected_index, timeframe="Daily", overrides: dict | None = None) -> EngineSettings:
    """The settings for a selection. ``overrides`` may carry horizon / cost_bps — for research."""
    o = dict(overrides or {})
    return EngineSettings(timeframe="Daily", horizon=int(o.get("horizon", HORIZON)),
                          cost_bps=float(o.get("cost_bps", NSE_COST_BPS if universe in NSE_UNIVERSES else COST_BPS)),
                          iclass=instrument_class(universe, selected_index))


# ════════════════════════════════════════════════════════════════════════════════════════
# COST GATE  (a question about cost, never about edge)
# ════════════════════════════════════════════════════════════════════════════════════════
def _measured_cost_charge(study) -> float | None:
    if study is None:
        return None
    r = study.get("buy", "holdout") or study.get("buy", "full")
    if r is None:
        return None
    ch = getattr(r, "cost_charge", float("nan"))
    return float(ch) if np.isfinite(ch) else None


def cost_ok(cost_bps: float, study=None) -> bool:
    """Is this round-trip cost survivable here? Compared against LARGEST_KNOWN_EFFECT, never
    against the measured edge (that would smuggle the expectancy back in as a hidden multiplier)."""
    try:
        c = float(cost_bps)
    except (TypeError, ValueError):
        return False
    charge = _measured_cost_charge(study)
    if charge is not None:
        return bool(charge < LARGEST_KNOWN_EFFECT)
    return c <= POOLED_BREAKEVEN_BPS


def cost_basis(study=None) -> str:
    return "measured" if _measured_cost_charge(study) is not None else f"pooled prior (~{POOLED_BREAKEVEN_BPS:.0f}bp)"


# ════════════════════════════════════════════════════════════════════════════════════════
# PER SYMBOL  (one name, every bar)
# ════════════════════════════════════════════════════════════════════════════════════════
def _bars(df: pd.DataFrame) -> pd.DataFrame:
    """Sanket frames are Title-case (yfinance); the ledger reads lower-case OHLC. A non-positive
    close has no log return and is dropped."""
    lo = pd.DataFrame({k.lower(): pd.to_numeric(df[k], errors="coerce") for k in ("Open", "High", "Low", "Close")},
                      index=pd.DatetimeIndex(df.index))
    if lo.index.tz is not None:
        lo.index = lo.index.tz_convert(None)
    return lo[lo["close"].notna() & lo["high"].notna() & lo["low"].notna() & (lo["close"] > 0)]


def compute_frame(df: pd.DataFrame, settings: EngineSettings) -> pd.DataFrame:
    """The ledger's columns for one name, on the chart's own index (the Edge Study reads this)."""
    return lg.compute(_bars(df), settings.horizon)


def add_features(df: pd.DataFrame, settings: EngineSettings | None = None) -> pd.DataFrame:
    """Attach the sets' columns to one symbol's OHLC frame. Columns written:

      turn_buy / turn_sell          set P's ▲ / set L's ▼ on this bar
      P_Buy / L_Sell (P_Sell, L_Buy always False)
      PRG_Buy_Sets / PRG_Sell_Sets  the set that fired each side: 'P' / 'L' or ''
      PRG_Event                     '▲ P' / '▼ L' on an event bar, else ''
      PRG_Ready                     +1 set P armed · −1 set L armed · 0 neither
      PRG_State                     ▲ P / ▼ L · READY ▲ P · READY ▼ L · WARMING UP · WAITING
      PRG_Decl / PRG_Decl_Age       the last event (+1 / −1) and bars since
      PRG_Hold_Dir / _Age / _Kind   the latest event while inside the hold horizon
      LG_Trend / LG_U / LG_Flip / LG_Mid / LG_Above_Mid / LG_Risk_Rank / LG_Calm / LG_Risk_Mom /
      LG_Rising / LG_Ladder / LG_Lad_Up / LG_Lad_Dn / LG_Sigma    the readings the sets read
    """
    settings = settings or EngineSettings()
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_convert(None)
    f = compute_frame(df, settings).reindex(df.index)
    n = len(df)
    horizon = int(settings.horizon)
    b = lambda c: f[c].fillna(False).astype(bool).to_numpy()     # noqa: E731
    tb, ts = b("turn_buy"), b("turn_sell")
    none = np.zeros(n, dtype=bool)
    df["turn_buy"], df["turn_sell"] = tb, ts
    df["long_cond"], df["short_cond"] = tb, ts
    df["P_Buy"], df["P_Sell"], df["L_Buy"], df["L_Sell"] = b("p_buy"), none, none, b("l_sell")
    buy_tag, sell_tag = lg.tags(P=b("p_buy")), lg.tags(L=b("l_sell"))
    df["PRG_Buy_Sets"], df["PRG_Sell_Sets"] = buy_tag, sell_tag
    ev = np.where(tb, np.array(["▲ " + t for t in buy_tag], dtype=object),
                  np.where(ts, np.array(["▼ " + t for t in sell_tag], dtype=object), ""))
    df["PRG_Event"] = ev
    for src, dst in (("lg_sigma", "LG_Sigma"), ("lg_trend", "LG_Trend"), ("lg_u", "LG_U"), ("lg_mid", "LG_Mid"),
                     ("lg_prk", "LG_Risk_Rank"), ("lg_rmom", "LG_Risk_Mom"), ("lg_ladx", "LG_Ladder"),
                     ("lg_lad_up", "LG_Lad_Up"), ("lg_lad_dn", "LG_Lad_Dn")):
        df[dst] = f[src]
    df["LG_Flip"] = f["lg_flip"].fillna(0).astype(int)
    df["LG_Above_Mid"] = (pd.to_numeric(df["Close"], errors="coerce") > f["lg_mid"]).where(f["lg_mid"].notna())
    df["LG_Calm"], df["LG_Rising"] = b("lg_calm"), b("lg_rising")
    rdy = np.where(b("ready_p_buy"), 1, np.where(b("ready_l_sell"), -1, 0))
    df["PRG_Ready"] = rdy
    decl = f["decl"].fillna(0).astype(int).to_numpy()
    since = f["decl_since"].fillna(-1).astype(int).to_numpy()
    pos = np.arange(n)
    df["PRG_Decl"] = decl
    df["PRG_Decl_Age"] = np.where(decl != 0, pos - since, np.nan)
    # the hold window: the latest event, while it is inside the declared horizon
    fires = tb | ts
    last_fire = pd.Series(np.where(fires, pos.astype(float), np.nan)).ffill().to_numpy()
    held_dir = pd.Series(np.where(tb, 1.0, np.where(ts, -1.0, np.nan))).ffill().to_numpy()
    held_kind = pd.Series(np.where(fires, ev, None), dtype=object).ffill().to_numpy()
    age = pos - last_fire
    in_win = np.isfinite(age) & (age <= horizon)
    df["PRG_Hold_Dir"] = np.where(in_win, np.nan_to_num(held_dir), 0.0).astype(int)
    df["PRG_Hold_Age"] = np.where(in_win, age, np.nan)
    df["PRG_Hold_Kind"] = np.where(in_win, held_kind, "")
    sig = pd.to_numeric(f["lg_sigma"], errors="coerce").to_numpy(dtype=float)
    df["PRG_State"] = np.select([tb, ts, rdy > 0, rdy < 0, ~np.isfinite(sig)],
                                [ev, ev, "READY ▲ P", "READY ▼ L", "WARMING UP"], default="WAITING")
    return df


# ════════════════════════════════════════════════════════════════════════════════════════
# THE SNAPSHOT ROW  (one symbol, one date — what the screen's tables carry)
# ════════════════════════════════════════════════════════════════════════════════════════
SNAPSHOT_COLUMNS = (
    "PRG_Event", "turn_buy", "turn_sell", "long_cond", "short_cond",
    "P_Buy", "P_Sell", "L_Buy", "L_Sell", "PRG_Buy_Sets", "PRG_Sell_Sets", "PRG_Ready", "PRG_State",
    "PRG_Decl", "PRG_Decl_Age", "PRG_Hold_Dir", "PRG_Hold_Age", "PRG_Hold_Kind",
    "LG_Sigma", "LG_Trend", "LG_U", "LG_Flip", "LG_Mid", "LG_Above_Mid", "LG_Risk_Rank", "LG_Calm",
    "LG_Risk_Mom", "LG_Rising", "LG_Ladder", "LG_Lad_Up", "LG_Lad_Dn",
)


def _clean(v):
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def snapshot(df: pd.DataFrame, idx_pos: int, settings: EngineSettings) -> dict:
    """The engine's fields for one bar, plus the per-age event history the tables bucket.

    ``BUY_Today … BUY_5d`` carry ▲ at the age set P fired (or '—'); ``SELL_*`` set L's ▼.
    ``Buy_Tags_Hist`` / ``Sell_Tags_Hist`` and ``Close_Hist`` are [today, 1 back, …, 4 back], so an
    aged row can report the bar that fired it.
    """
    row = df.iloc[idx_pos]
    out = {c: _clean(row.get(c)) for c in SNAPSHOT_COLUMNS if c in df.columns}
    win = df.iloc[max(0, idx_pos - 4): idx_pos + 1]
    longs = ["▲" if v else "—" for v in win["turn_buy"].tolist()][::-1]
    shorts = ["▼" if v else "—" for v in win["turn_sell"].tolist()][::-1]
    longs += ["—"] * (5 - len(longs))
    shorts += ["—"] * (5 - len(shorts))
    for i, lab in enumerate(("Today", "1d", "2d", "3d")):
        out[f"BUY_{lab}"], out[f"SELL_{lab}"] = longs[i], shorts[i]
    out["BUY_5d"] = next((g for g in longs if g != "—"), "—")
    out["SELL_5d"] = next((g for g in shorts if g != "—"), "—")

    def _tags(col):
        v = [str(x or "") for x in win[col].tolist()][::-1]
        return v + [""] * (5 - len(v))

    out["Buy_Tags_Hist"], out["Sell_Tags_Hist"] = _tags("PRG_Buy_Sets"), _tags("PRG_Sell_Sets")
    v = [float(x) if pd.notna(x) else float("nan") for x in win["Close"].tolist()][::-1]
    out["Close_Hist"] = v + [float("nan")] * (5 - len(v))
    out["PRG_Horizon"] = int(settings.horizon)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════
# THE ORDER  (one date's universe)
# ════════════════════════════════════════════════════════════════════════════════════════
RANK_CONTRACT = ("Side", "Signal_Kind", "Priority_Long", "Priority_Short", "Priority_Long_pct",
                 "Priority_Short_pct", "Cost_OK", "Signal_Reason")


def compute_ranking(df: pd.DataFrame, settings: EngineSettings | None = None, study=None) -> pd.DataFrame:
    """Order one date's cross-section: an event on this bar first on its side, then by the trend tape
    (highest first for the long side, lowest first for the short). Adds RANK_CONTRACT."""
    settings = settings or EngineSettings()
    df = df.copy()
    if len(df) == 0:
        for c in RANK_CONTRACT:
            df[c] = pd.Series(dtype=float)
        return df

    def _b(c):
        return df[c].fillna(False).astype(bool).to_numpy() if c in df.columns else np.zeros(len(df), dtype=bool)

    def _f(c, default=np.nan):
        return pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float) if c in df.columns else np.full(len(df), default)

    tb, ts = _b("turn_buy"), _b("turn_sell")
    tr = _f("LG_Trend")
    s = np.clip(np.nan_to_num(tr, nan=0.0) / 20.0, -0.5, 0.5)        # the trend tape, squeezed into ±½
    p_long = pd.Series(np.where(tb, 5.0 + s, s), index=df.index).where(np.isfinite(tr) | tb)
    p_short = pd.Series(np.where(ts, 5.0 - s, -s), index=df.index).where(np.isfinite(tr) | ts)
    df["Side"] = np.where(tb, "Buy", np.where(ts, "Sell", "—"))
    btag = df.get("PRG_Buy_Sets", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    stag = df.get("PRG_Sell_Sets", pd.Series("", index=df.index)).fillna("").astype(str).to_numpy()
    df["Signal_Kind"] = np.where(tb, btag, np.where(ts, stag, ""))
    df["Priority_Long"], df["Priority_Short"] = p_long * 100.0, p_short * 100.0
    df["Priority_Long_pct"] = p_long.rank(pct=True) * 100
    df["Priority_Short_pct"] = p_short.rank(pct=True) * 100
    df["Cost_OK"] = cost_ok(settings.cost_bps, study)
    rdy = _f("PRG_Ready", 0.0)
    reasons = []
    for i in range(len(df)):
        t = f"trend tape {say.near(tr[i], (0, lg.STRONG), 1)}" if np.isfinite(tr[i]) else "trend tape not read yet"
        if tb[i]:
            reasons.append(f"▲ P · a pull-back in a strong trend: {t}, and the column has just crossed below zero")
        elif ts[i]:
            reasons.append(f"▼ L · lagging: the column flipped down below the midline, risk calm and not rising, "
                           f"the ladder and the trend down, {t}")
        elif rdy[i] > 0:
            reasons.append(f"READY ▲ P · {t}, the column at or above zero. Its next crossing below zero fires P")
        elif rdy[i] < 0:
            reasons.append(f"READY ▼ L · risk calm, the ladder and the trend down, {t}. The next flip down below the midline fires L")
        else:
            reasons.append(t)
    df["Signal_Reason"] = reasons
    return df.sort_values("Priority_Long", ascending=False, kind="stable", na_position="last")


__all__ = [
    "COST_BPS", "EVENT_LABEL", "EngineSettings", "HORIZON", "KIND_GLYPH", "LARGEST_KNOWN_EFFECT", "MIN_BARS",
    "POOLED_BREAKEVEN_BPS", "RANK_CONTRACT", "SET_CONDITIONS", "SET_LINE", "SET_RECORD", "SET_TITLE",
    "SNAPSHOT_COLUMNS", "TRIGGER_PROSE", "add_features", "compute_frame", "compute_ranking", "cost_basis",
    "cost_ok", "event_label", "instrument_class", "settings_for", "snapshot",
]
