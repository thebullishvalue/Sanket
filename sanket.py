"""
Sanket — the ranked book and the two signals that held up. A Pragyam family member.

Two modes:
    Ranked Book    (ranks_view.py, ranks.py) the NSE top 500 ranked each month by momentum 6-1 and
                   residual momentum; a 20-name book that sells what falls out of the top 100 and buys
                   the best-ranked not held. The one rule with a confirmed edge: +16.3% a year over the
                   equal-weight 500 on 2017–26 after costs (studies/v16_practical, v35_splits).
    Signal Screen  (engine.py, ledger.py, edge.py) a universe on one date through Pragyam's engine:
                   P ▲, a pull-back in a strong trend, and L ▼, a name lagging its peers; who is armed
                   for either; and each set's Edge Study verdict on the universe on screen
                   (studies/v20_bottoms, v23_signals; records re-measured in v27_set_records).
v12 removed the Historical Range, Correlation and Pulse Narrative modes and the Pragati layer
(conviction × value, the grid, the trace and tapes, the macro drivers, the intraday ladder, the
order-flow and regime context): none carried a measured edge. See docs/ARCHITECTURE.md.
"""

import os

# ── BLAS thread pinning (MUST run before numpy import) ────────────────────────
# The screener runs the regime engine + a rolling volume profile across a ~500-
# symbol universe. On Streamlit Community Cloud the container is throttled to ~1
# shared vCPU but the host reports many logical CPUs, so OpenBLAS/MKL spawn one
# thread per reported core and thrash. One thread per process is strictly faster
# here. os.environ.setdefault → respects any explicit override from the env.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import html
import re
import streamlit as st
import pandas as pd
import yfinance as yf
import datetime
import time
import numpy as np
import requests
import io
import boot

for attempt in boot.attempts():
    with attempt:
        import bars
        import engine as eng
        import edge
        import forward as FW
        import ledger as lg
        import ranks_view as RV
        import warnings
        import logging
        from dataclasses import dataclass
        from typing import Optional
        from nsepython import nse_get_advances_declines
        from logger import console, capture_library_output

        # UI — Obsidian Quant Terminal System
        from ui import usage
        from ui.theme import inject_css, one_stays, keep_day, keep_pick, kept_appearance, progress_bar
        import ui.components as ui


# Disable SSL warnings

# Silence noisy warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
np.seterr(divide="ignore", invalid="ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="SANKET | Ranked Book · Signals",
    page_icon="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PGNpcmNsZSBjeD0iMTIiIGN5PSIxMiIgcj0iMTAiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIi8+PHBhdGggZD0iTTggMTRsMy01IDIgMyAzLTQiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzNENkZFOCIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiLz48L3N2Zz4=",
    layout="wide",
    initial_sidebar_state="auto",
)

VERSION = "v12.8.1"


# Bumped whenever the engine's OUTPUT changes for inputs that are otherwise identical.
# It feeds both cache identities — the analysed-frame signature and the edge-study key —
# because a parameter tuple is not sufficient on its own.
#   sid1  v7.0.0  initial Siddhi port
#   sid2  v7.0.1  counted warmup (452 bars, was 245); "Raw share" scaling removed
#   prg1  v8.0.0  Pragati v6: trace, tapes, TURN / RESUME, the 4 × 4 grid
#   prg2  v9.0.0  Pragati v9: the ▲▼ read from the grid; the Edge Study scored causally
#   prg3  v9.1.0  the conviction ladder reads DOWN from yfinance intraday (↺ W·D before it)
#   prg4  v9.3.0  the ▲ skips conviction's quiet regime
#   prg5  v10.0.0 the ▲▼ are Pragyam's proven-state triangles (ledger.py); ◆ and the watch removed
#   prg6  v10.1.0 three signal sets (A proven · B flip · C flip + trend), all measured
#         v10.2.0 keeps prg6: every set now fires at once, but the Edge Study's inputs and
#         answer are unchanged, so a measurement taken under v10.1 is still this one's.
#   prg7  v10.3.x (rolled back in v10.4: set C against the trend, set D)
#   prg8  v10.4.0 the Edge Study scores against same-day PEERS (drift-free kept as a second reading)
#   prg9  v11.0.0 two sets, the two that held up: P pull-back ▲ and L lagging ▼ (A, B and C ▲ retired)
#   prg10 v12.0.0 the ledger alone: the Pragati layer removed; daily bars only
ENGINE_SIG = "prg10"

# IST timezone offset — used wherever "today" matters for data or display
_IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))

def _missed(what: str, e: Exception, instead: str = "the next source") -> None:
    """A source that did not answer: which, why, and what the app uses in its place."""
    console.event("source", "failed", what, why=f"{type(e).__name__}: {e}", instead=instead)


def _today_ist() -> datetime.date:
    """Return the current calendar date in IST (UTC+5:30)."""
    return datetime.datetime.now(_IST).date()


# ══════════════════════════════════════════════════════════════════════════════
# SESSION-STATE DATA REGISTRY
#
# Unified OHLCV pool per session.  Instead of re-fetching the same universe
# on every mode switch, all analysis paths share one in-memory store keyed by
# (frozenset(stock_list), days_back), so a re-run on the same universe reads the pool
# without a round-trip.
#
# Two-tier caching:
#   L1 — session-state registry (per-user, sub-millisecond lookup)
#   L2 — @st.cache_data on fetch_batch_data (cross-user, process-level, 5 min TTL)
#   L3 — yfinance network fetch (slow path, only on true misses)
# ══════════════════════════════════════════════════════════════════════════════

_REGISTRY_KEY  = "data_registry"

# Fetch depth in calendar days (`fetch_batch_data` pads a further 365): about 1,150 daily bars.
# The ledger needs 300 before a name can fire P, and set L about 752 (risk's 500-bar rank after
# its 252-bar warm-up), which leaves about 1.5 years in which L can fire.
_MAX_DAYS_BACK = 1300
# Bound the L1 registry so cycling through indices (or stock_list variations from
# transient fetch failures) can't accumulate stale 500-day universe DataFrames in
# session_state until the tab closes. Keep only the N most-recently-used universes;
# each entry is one universe's worth of OHLCV (~a few hundred rows × N symbols).
_REGISTRY_MAX_ENTRIES = 6


def _registry_ttl_seconds() -> int:
    """15 min during NSE market hours (Mon–Fri 09:15–15:30 IST), 90 min outside."""
    now = datetime.datetime.now(_IST)
    mo  = now.replace(hour=9,  minute=15, second=0, microsecond=0)
    mc  = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now.weekday() < 5 and mo <= now <= mc:
        return 15 * 60
    return 90 * 60


def _max_days_back(timeframe: str = "Daily") -> int:
    """Calendar days of history to fetch. See the constant above."""
    return _MAX_DAYS_BACK


def _registry_get(stock_list: list, end_date: datetime.date, days_back: int):
    """Return cached data_dict if still fresh for this universe+date+depth, else None.

    ``days_back`` is part of the identity, so a pool fetched at another depth is never served.

    On a hit, the key is moved to the most-recently-used position so the LRU
    eviction in _registry_put drops genuinely-cold universes, not just oldest-stored.
    """
    reg   = st.session_state.get(_REGISTRY_KEY, {})
    key   = (frozenset(stock_list), int(days_back))
    entry = reg.get(key)
    if entry is None or entry["end_date"] != end_date:
        return None
    age = (datetime.datetime.now(_IST) - entry["fetched_at"]).total_seconds()
    if age > _registry_ttl_seconds():
        return None
    # Mark as recently used (dict preserves insertion order → re-insert = move to end).
    reg[key] = reg.pop(key)
    return entry["data"]


def _registry_put(stock_list: list, end_date: datetime.date, data_dict: dict,
                  days_back: int):
    """Store data_dict in the session-state registry under (frozenset(stock_list), depth).

    DataFrames are stored as copies so downstream mutation (adding indicator
    columns) never corrupts the cached source data. Bounded LRU: when the registry
    exceeds _REGISTRY_MAX_ENTRIES, the least-recently-used universes are evicted so
    memory can't grow without limit across index switches / re-fetches.
    """
    if _REGISTRY_KEY not in st.session_state:
        st.session_state[_REGISTRY_KEY] = {}
    reg = st.session_state[_REGISTRY_KEY]
    key = (frozenset(stock_list), int(days_back))
    reg.pop(key, None)            # ensure re-insert lands at the most-recent end
    reg[key] = {
        "data":       {k: v.copy() for k, v in data_dict.items()},
        "end_date":   end_date,
        "fetched_at": datetime.datetime.now(_IST),
    }
    # Evict least-recently-used (front of the insertion-ordered dict) past the cap.
    while len(reg) > _REGISTRY_MAX_ENTRIES:
        reg.pop(next(iter(reg)))


def get_universe_data(stock_list: list, end_date: datetime.date = None,
                      timeframe: str = "Daily"):
    """Fetch OHLCV data for a universe, checking the session-state registry first.

    Fetches :func:`_max_days_back` days, so a re-run on the same universe reads the pool.

    Returns: (data_dict, message_str) — same contract as fetch_batch_data.
    """
    if end_date is None:
        end_date = _today_ist()
    days_back = _max_days_back(timeframe)

    cached = _registry_get(stock_list, end_date, days_back)
    if cached is not None:
        console.detail(
            f"Data registry HIT — {len(cached)} symbols available "
            f"(requested {len(stock_list)}, end_date={end_date})"
        )
        return cached, f"✓ {len(cached)} symbols (session registry)"

    console.detail(
        f"Data registry MISS — fetching {len(stock_list)} symbols "
        f"from yfinance (end_date={end_date}, days_back={days_back}, {timeframe})"
    )
    data_dict, msg = fetch_batch_data(
        stock_list, end_date=end_date, days_back=days_back
    )
    if data_dict:
        _registry_put(stock_list, end_date, data_dict, days_back)
    return data_dict, msg


# ══════════════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALIZATION
# ══════════════════════════════════════════════════════════════════════════════

if "results_df" not in st.session_state:
    st.session_state["results_df"] = None
if "run_screener_flag" not in st.session_state:
    st.session_state["run_screener_flag"] = False
if "timeseries_done" not in st.session_state:
    st.session_state["timeseries_done"] = False
if "ts_results_df" not in st.session_state:
    st.session_state["ts_results_df"] = None
if "ts_meta" not in st.session_state:
    st.session_state["ts_meta"] = None
if "run_error" not in st.session_state:
    st.session_state["run_error"] = None
if "corr_data" not in st.session_state:
    st.session_state["corr_data"] = None
if "screener_meta" not in st.session_state:
    st.session_state["screener_meta"] = None
if _REGISTRY_KEY not in st.session_state:
    st.session_state[_REGISTRY_KEY] = {}

# ──────────────────────────────────────────────────────────────────────────────
# Engine settings — ONE definition, in engine.py (EngineSettings), shared by the screen and
# the Edge Study. Nothing in it is fitted, and `iclass` is a DISPLAY LABEL only.
# ──────────────────────────────────────────────────────────────────────────────
def _engine_settings(universe, selected_index, timeframe="Daily", overrides=None) -> eng.EngineSettings:
    """The settings for a selection. There is nothing to pick: both sets fire on every screen."""
    return eng.settings_for(universe, selected_index, "Daily", overrides)


def _active_engine_settings() -> eng.EngineSettings:
    """The settings the last run resolved, for renderers that don't take them as args."""
    es = st.session_state.get("engine_settings")
    if isinstance(es, eng.EngineSettings):
        return es
    return _engine_settings(None, None, "Daily")


# ══════════════════════════════════════════════════════════════════════════════
# EDGE STUDY — measured expectancy for the universe on screen
#
# Replaces what used to be a hardcoded eight-row lookup of the source study's per-class
# results. See edge.py for the method and why each step exists.
#
# Everything here is shaped by the deployment target: Streamlit Community Cloud, ~1 GB RAM
# on a shared vCPU. The naive implementation — fetch 15 years for 500 symbols, run the full
# analysis pipeline, hold the panel — is ~500 MB and OOMs. Three choices avoid that:
#
#   1. LEAN     the study computes the ledger's events and forward returns ONLY.
#   2. STREAMING symbols are fetched and reduced in chunks; each chunk's frames are released
#               before the next is fetched. What accumulates is event tuples at a ~11% fire
#               rate — a few MB, not a panel.
#   3. SAMPLED  large universes are sampled. This costs almost nothing statistically because
#               the participation ratio saturates: 500 correlated NSE equities carry ~15-20
#               independent observations per date, not 500. Sampling is reported, not hidden.
# ══════════════════════════════════════════════════════════════════════════════

# ~15 years. The power arithmetic: resolving an effect of e needs n_eff ~ (1.96/e)^2, and
# n_eff = (n_dates / horizon) x participation_ratio. At 15y daily with a 10-bar horizon and
# a typical equity participation ratio of ~10, n_eff ~ 3500 → resolves ~0.033. The screener's
# own 900-day window would give n_eff ~260 → resolves only ~0.12, i.e. nothing but the single
# largest effect the source study ever found. Hence a separate, deeper fetch.
_STUDY_YEARS = 15
_STUDY_SYMBOL_CAP = 80      # sampling cap; the participation ratio saturates well below this
_STUDY_CHUNK = 20           # symbols per yfinance request — bounds the download memory spike
_STUDY_CORR_BARS = 1000     # bars used for the participation-ratio correlation matrix
_STUDY_MIN_SYMBOLS = 5      # below this the cross-section is too thin to study at all
# Share of one run's progress bar the study takes when it actually measures. The analysis that
# follows renders into the remainder of the SAME bar, so a run shows one continuous bar.
_STUDY_PROGRESS_SHARE = 35

_EDGE_KEY = "edge_studies"          # session cache: {key: EdgeStudy}
_EDGE_DISK_DIR = ".sanket_cache"    # ephemeral on Streamlit Cloud; treated as best-effort


def _edge_key(universe, selected_index, timeframe, sid: eng.EngineSettings) -> str:
    """Cache identity for a study: engine + universe + timeframe + measured-at parameters.

    :data:`ENGINE_SIG` is in the key because the disk cache outlives a deploy: a study
    measured against a previous engine must never be served as a measurement of this one.
    """
    parts = [ENGINE_SIG, str(universe), str(selected_index), str(timeframe),
             "p" + _slug("_".join(str(x) for x in sid.study_sig))]
    return _slug("__".join(parts))


def _study_is_fresh(study) -> bool:
    """Is this study still current?

    The study reads completed bars and needs forward returns, so it excludes the forming bar:
    two runs on the same calendar day measure identical data and must produce a bit-identical
    answer. Re-measuring within a day is therefore provably redundant work — a 15-year fetch
    for a result we already have. A study is fresh for the IST day it was measured on, and
    goes stale when the date rolls, which is exactly when new bars can change the answer.
    """
    stamp = str(getattr(study, "measured_at", "") or "")[:10]
    return stamp == _today_ist().strftime("%Y-%m-%d")


def _edge_cache_get(key: str, require_fresh: bool = False):
    """Session cache first, then the best-effort disk cache. None on a miss.

    ``require_fresh`` is used by :func:`ensure_edge_study` to decide whether to re-measure.
    Renderers leave it False: showing yesterday's measurement is far better than showing
    nothing, and the card carries the measurement timestamp.
    """
    mem = st.session_state.setdefault(_EDGE_KEY, {})
    hit = mem.get(key)
    if hit is not None:
        return None if (require_fresh and not _study_is_fresh(hit)) else hit
    # Disk is a courtesy: on Streamlit Cloud the container filesystem is wiped on restart,
    # so a miss here is normal and never an error.
    try:
        import json
        path = os.path.join(_EDGE_DISK_DIR, f"{key}.json")
        if os.path.exists(path):
            with open(path, "r") as fh:
                study = edge.EdgeStudy.from_dict(json.load(fh))
            mem[key] = study
            console.detail("Edge study: loaded from disk cache")
            return None if (require_fresh and not _study_is_fresh(study)) else study
    except Exception as e:
        console.detail(f"Edge study: disk cache read skipped ({type(e).__name__}: {e})")
    return None


def _edge_cache_put(key: str, study) -> None:
    st.session_state.setdefault(_EDGE_KEY, {})[key] = study
    try:
        import json
        os.makedirs(_EDGE_DISK_DIR, exist_ok=True)
        with open(os.path.join(_EDGE_DISK_DIR, f"{key}.json"), "w") as fh:
            json.dump(study.to_dict(), fh)
    except Exception as e:
        console.detail(f"Edge study: disk cache write skipped ({type(e).__name__}: {e})")


#: How much each rung says FOR a set — the strongest rung leads wherever sets are summarised.
_VERDICT_RANK = {"CONFIRMED": 5, "GROSS ONLY": 4, "DISCOVERY ONLY": 3, "UNDERPOWERED": 2,
                 "NO EDGE": 1, "ANTI-PREDICTS": 0, "NOT MEASURED": -1}
_SIDE_GLYPH = {"buy": "▲", "sell": "▼"}
KIND_GLYPH_OF = eng.KIND_GLYPH          # P ▲, L ▼ - each set fires one side


def _set_verdict(study, sset: str, side: str) -> tuple:
    """(label, css_kind, detail, result) for one set's side: the verdict and the number behind it."""
    if study is None:
        return ("NOT MEASURED", "neutral", "expectancy not measured on this universe yet", None)
    lbl, kind, detail = study.verdict(side, sset)
    r = study.get(side, "holdout", sset) or study.get(side, "full", sset)
    return lbl, kind, detail, r


def _set_tone(study, sset: str) -> str:
    """A set's card tone: its side's verdict (each set fires one side)."""
    best = max((_set_verdict(study, sset, sd)[0] for sd in lg.SIDES[sset]), key=lambda v: _VERDICT_RANK.get(v, -1))
    return {"CONFIRMED": "success", "GROSS ONLY": "warning", "DISCOVERY ONLY": "warning"}.get(best, "neutral")


def _board_state(study) -> tuple:
    """(label, css_kind) — the universe's measured answer across both slices, for the command bar.

    Leads with the strongest slice: a CONFIRMED set names itself; otherwise the bar says plainly
    that no set has earned a claim here, instead of quoting one set's verdict for both.
    """
    if study is None:
        return ("EDGE NOT TESTED YET", "neutral")
    best, where = "NOT MEASURED", []
    for k in lg.SETS:
        for sd in lg.SIDES[k]:
            v = study.verdict(sd, k)[0]
            if _VERDICT_RANK.get(v, -1) > _VERDICT_RANK.get(best, -1):
                best, where = v, [f"{k}{_SIDE_GLYPH[sd]}"]
            elif v == best:
                where.append(f"{k}{_SIDE_GLYPH[sd]}")
    if best == "CONFIRMED":
        return (f"CONFIRMED · {' '.join(where)}", "success")
    if best in ("GROSS ONLY", "DISCOVERY ONLY"):
        return (f"{best} · {' '.join(where)}", "warning")
    if best == "UNDERPOWERED":
        return ("TOO LITTLE DATA HERE", "neutral")
    return ("NOT CONFIRMED HERE", "neutral")


def _tags_at(row, side: str, offset: int) -> str:
    """The sets that fired ``side`` on the bar ``offset`` back ('' for none)."""
    v = row.get('Buy_Tags_Hist' if _is_buy_side(side) else 'Sell_Tags_Hist')
    if isinstance(v, (list, tuple)) and 0 <= offset < len(v):
        return str(v[offset] or "")
    if offset == 0:
        return str(row.get('PRG_Buy_Sets' if _is_buy_side(side) else 'PRG_Sell_Sets', '') or '')
    return ""


def _set_counts(results_df: pd.DataFrame, sset: str, side: str) -> tuple:
    """(names with a ``sset`` event on ``side`` in the last 5 bars, of which on this bar)."""
    if results_df is None or results_df.empty:
        return 0, 0
    n5 = n0 = 0
    for _, r in results_df.iterrows():
        hits = [sset in _tags_at(r, side, o).split("·") for o in range(5)]
        n5 += any(hits)
        n0 += hits[0]
    return n5, n0


def _rate_text(rate: float) -> str:
    """How often a set fires, in words a trader reads at a glance."""
    per_k = rate * 1000
    if per_k >= 1:
        return f"~{per_k:.0f} per 1k bars"
    if rate <= 0:
        return "none yet"
    n = 1 / rate                                   # two significant figures: ~1 per 170k bars
    return f"~1 per {n / 1000:.0f}k bars" if n >= 10_000 else f"~1 per {round(n, -2):,.0f} bars"


def _set_board_cards(results_df, study, *, when: str = "today", events: bool = True) -> list:
    """The two cards of the signal board — one per set, in the same grammar.

    ``events`` True: what fired in the last 5 bars (from ``results_df``) and the watch line.
    False (the Edge Study): the events the study measured instead, and no watch line.
    """
    live = _live_verdicts()      # a review's conclusion (studies/v31_forward), shown on the card
    cards = []
    for k in lg.SETS:
        if events:
            sides = []
            for sd in lg.SIDES[k]:
                n5, n0 = _set_counts(results_df, k, sd)
                sides.append((_SIDE_GLYPH[sd], n5, f"{n0} {when}" if n0 else "last 5 bars",
                              ("long" if sd == "buy" else "short") if n5 else "dim"))
            v = pd.to_numeric(results_df.get("PRG_Ready", pd.Series(dtype=float)), errors="coerce").fillna(0) \
                if results_df is not None else pd.Series(dtype=float)
            ready = int((v > 0).sum()) if lg.SIDES[k] == ("buy",) else int((v < 0).sum())
            watch = ("Ready to fire", f"{ready} {KIND_GLYPH_OF[k]}")
        else:
            n = study.counts() if study is not None else {}
            sides = [(_SIDE_GLYPH[sd], n.get(f"{k}_{sd}", 0), "events measured", "long" if sd == "buy" else "short")
                     for sd in lg.SIDES[k]]
            watch = ("", "")
        edges = []
        for sd in lg.SIDES[k]:
            lbl, kind, detail, r = _set_verdict(study, k, sd)
            num = (f"{r.edge:+.3f}σ · {r.hit:.0f}% hit".replace("-", "−") if r is not None else "—")
            if r is not None and r.n_events < edge.MIN_EVENTS:
                num = f"{r.n_events} event{'s' if r.n_events != 1 else ''} · too few"
            edges.append((_SIDE_GLYPH[sd], lbl, kind, num, detail))
        cards.append({
            "key": k, "title": eng.SET_TITLE[k],
            "line": eng.SET_LINE[k] + " · " + eng.SET_RECORD[k] + (f" · live: {live[k]}" if k in live else ""),
            "tone": _set_tone(study, k),
            "rate": (_rate_text(study.rate(k)) if study is not None else ""),
            "sides": sides, "watch": watch, "edges": edges,
        })
    return cards


def _render_edge_study_panel(sid: eng.EngineSettings, study) -> None:
    """Full Edge Study readout — the numbers behind the verdict, per slice and per era."""
    ui.render_section_header(
        "Edge Study",
        "Each set's record on the symbols on screen · out of sample · re-measured daily",
        icon="activity", accent="violet",
    )
    if study is None:
        ui.render_interpretation_card(
            "Not measured on this universe",
            "The study runs with every screen — about 15 years of history through the same engine. "
            "This one did not complete: too few symbols, or the data provider cut the history "
            "request short. It retries next session.",
            "neutral",
        )
        return

    rows = []
    for key in edge.SLICES:
        for era in ("discovery", "holdout", "full"):
            r = study.get(key, era)
            if r is None:
                continue
            rows.append({
                "Slice": edge.SLICE_LABEL[key], "Era": era.title(),
                "Edge (vol)": r.edge, "CI low": r.ci_lo, "CI high": r.ci_hi,
                "Drift-free": (lambda d: d.edge if d is not None else np.nan)(study.get_drift(key, era)),
                "Net": r.net, "Hit %": r.hit,
                "Events": r.n_events, "Dates": r.n_dates,
                "N eff": r.n_eff, "Resolves ≥": r.mde,
                "Significant": "yes" if r.significant else ("ANTI" if r.anti else "no"),
            })
    if not rows:
        ui_info("The study ran but no event of either set fired in the measured history — a thin or "
                "short universe can go years without one.")
        return

    # The two sets, one card each: events measured, and the set's verdict with the
    # holdout number behind it. Hover a verdict for its interval.
    ui.render_set_board(_set_board_cards(None, study, events=False))
    _basis = ("scored against the same-day average of the other names" if study.score_basis == "peer"
              else "scored against each name's own past (too few names for peers)")
    _span = f"{pd.Timestamp(study.start):%d %b %Y} to {pd.Timestamp(study.end):%d %b %Y}"
    ui.render_note(f"**{study.n_symbols_studied}** names, {_span} · {_basis} · "
                   f"**{study.part_ratio:.1f}** independent names per date · held out from {pd.Timestamp(study.split_date):%d %b %Y}.")

    ui.render_table_panel(
        pd.DataFrame(rows), key="edge-results",
        context=f"{study.n_symbols_studied} symbols · {_span}",
        show_index=False, label_col="Slice", max_height=560,
        col_precision={"Edge (vol)": 4, "CI low": 4, "CI high": 4, "Drift-free": 4, "Net": 4,
                       "Hit %": 1, "N eff": 0, "Resolves \u2265": 4},
        footer=_glossary({
            "Slice": "Each set on the one side it fires, measured on the same symbols and dates. P ▲: the "
                     "trend tape at 1 or more, the column crossing below zero: a pull-back in a strong trend. "
                     "L ▼: the column flips down below the midline, risk calm and not rising, the ladder and "
                     "the trend down: a name lagging its peers. Each set is judged on its own rows.",
            "Edge (vol)": "Average 10-bar return after an event minus the same-day average of the other names on "
                          "screen, in units of the instrument's volatility, before costs. This is the score every "
                          "verdict reads.",
            "Drift-free": "The same events scored against each name's own trailing average return instead — the "
                          "score before v10.4. It flatters any rule that fires in a downtrend (a falling name's "
                          "trailing average is negative), so it is shown for comparison, not judged.",
            "CI low / high": "Block-bootstrap 95% bounds. An edge is claimed only when the low is > 0.",
            "Net": f"Edge minus the cost charge at {sid.cost_bps:.1f} bp, in the same vol units "
                   f"via each instrument's own h-bar sigma.",
            "Hit %": "Share of events where the name beat its peers in the signal's direction. 50% is the no-edge line.",
            "N eff": "Independent observations = (dates / horizon) × participation ratio. Not the "
                     "event count — overlapping returns and a correlated cross-section both reduce it.",
            "Resolves \u2265": "Minimum detectable effect at this power (1.96·\u03c3/\u221aN eff). A "
                          "'no edge' verdict only means anything when this is smaller than the "
                          "effect you would care about.",
        }),
    )

    st.markdown(
        f'<div style="font-family:var(--data); font-size:var(--fs-xs); color:var(--ink-tertiary); '
        f'padding:0.7rem 0 0.1rem 0; line-height:1.6;">'
        f'<b style="color:var(--ink-secondary);">Method.</b> Entry the bar after each event, held '
        f'{study.horizon} bars. Each event\'s return is measured against the same-day average of the other '
        f'names on screen, so a rising or falling market cannot read as an edge, and scaled by the '
        f'instrument\'s own volatility. Intervals are a block bootstrap over dates; the verdict is judged on '
        f'the final 40% of dates, held out. Parameters are fixed — the study measures the rule, it does '
        f'not search for a better one.'
        f'</div>',
        unsafe_allow_html=True,
    )


def ensure_edge_study(universe, selected_index, timeframe, sid,
                      progress_slot=None, progress_offset=0, progress_scale=100):
    """Guarantee a current edge measurement for this selection. Runs on EVERY run.

    Not opt-in. The expectancy of the rule on the universe in front of you is not an optional
    extra — it is the thing that tells you whether to believe the signals — so the app measures
    it as part of every run rather than hiding it behind a checkbox.

    Reuses a same-day measurement (see :func:`_study_is_fresh`: within one calendar day the
    study reads identical data and must return a bit-identical answer, so re-measuring is a
    15-year fetch for a result we already hold). Re-measures automatically once the date rolls.

    A failure is never fatal and is not retried on every click: if the study cannot complete —
    too few usable symbols, or yfinance rate-limiting a deep request from a shared cloud IP —
    the attempt is recorded for the day and the run proceeds with the last measurement if there
    is one, or "not measured" if there is not.
    """
    return _ensure_edge_study(universe, selected_index, timeframe, sid, progress_slot,
                              progress_offset, progress_scale)


def _edge_study_will_measure(universe, selected_index, timeframe, sid) -> bool:
    """Whether :func:`ensure_edge_study` will measure on this call, and so paint the head of the
    run's progress bar: no measurement from today, and no failed attempt today. The run reads this
    BEFORE the study, to hand the analysis the rest of the bar; deciding afterwards from whether a
    study came back put the analysis back at 0% whenever a measurement failed (the bar ran to
    ~30%, then restarted at 15%) or a stale one was re-measured."""
    key = _edge_key(universe, selected_index, timeframe, sid)
    if _edge_cache_get(key, require_fresh=True) is not None:
        return False
    return st.session_state.get("_edge_failed", {}).get(key) != _today_ist().strftime("%Y-%m-%d")


def _ensure_edge_study(universe, selected_index, timeframe, sid, progress_slot, progress_offset,
                       progress_scale):
    key = _edge_key(universe, selected_index, timeframe, sid)
    fresh = _edge_cache_get(key, require_fresh=True)
    if fresh is not None:
        console.detail(f"Edge study: reusing today's measurement · "
                       f"{_board_state(fresh)[0]} ({fresh.n_symbols_studied} symbols)")
        return fresh

    # Don't re-attempt a failed study on every click within a session.
    failed = st.session_state.setdefault("_edge_failed", {})
    today = _today_ist().strftime("%Y-%m-%d")
    if failed.get(key) == today:
        console.detail("Edge study: already failed today for this selection — not retrying")
        return _edge_cache_get(key)

    study = run_edge_study(universe, selected_index, timeframe, sid,
                           progress_slot=progress_slot,
                           progress_offset=progress_offset, progress_scale=progress_scale)
    if study is None:
        failed[key] = today
        return _edge_cache_get(key)      # fall back to a stale measurement if one exists
    _edge_cache_put(key, study)
    return study


def _study_sample(symbols: list, cap: int = _STUDY_SYMBOL_CAP) -> list:
    """Deterministically sample a large universe down to `cap` symbols.

    Fixed-seed random sampling rather than "first N": taking the head of an NSE constituent
    list would bias the study toward one alphabetical slice (and, since those lists are often
    sector-ordered, toward one sector). Seeded from the symbol set so the same universe always
    yields the same sample — a study that changed answer on every run would be worthless.
    """
    if len(symbols) <= cap:
        return list(symbols)
    # hashlib, not hash(): Python salts str hashes per process, so hash() drew a new sample after every restart
    pool = sorted(set(symbols))
    seed = int.from_bytes(hashlib.sha256("\n".join(pool).encode()).digest()[:8], "big")
    idx = np.random.default_rng(seed).choice(len(pool), size=min(cap, len(pool)), replace=False)
    return [pool[i] for i in sorted(idx)]


def _fetch_study_chunk(symbols: list, start, end, timeframe: str = "Daily"):
    """Deep-history OHLCV for one chunk of symbols. Returns {ticker: frame}.

    Separate from ``fetch_batch_data`` because that path is tuned for the screener: it caps
    history, appends a live intraday bar, and is memoised for 5 minutes. The study wants the
    opposite — long history, completed bars only, no live append (a forming bar has no
    forward return anyway).
    """
    try:
        raw = yf.download(symbols, start=start, end=end, progress=False,
                          auto_adjust=True, group_by="ticker", threads=True)
    except Exception as e:
        _missed("edge study history", e, "the study without these names")
        return {}
    if raw is None or (hasattr(raw, "empty") and raw.empty):
        return {}
    out = {}
    if isinstance(raw, pd.DataFrame) and isinstance(raw.columns, pd.MultiIndex):
        for t in symbols:
            try:
                f = raw.xs(t, level=0, axis=1)
            except KeyError:
                continue
            if f.empty or f["Close"].isnull().all():
                continue
            out[t] = bars.clean(f, nse_share=bars.is_nse(t) and t not in _NSE_FUNDS)
    elif isinstance(raw, pd.DataFrame) and len(symbols) == 1:
        out[symbols[0]] = bars.clean(raw, nse_share=bars.is_nse(symbols[0]) and symbols[0] not in _NSE_FUNDS)
    return out


def run_edge_study(universe, selected_index, timeframe, sid: eng.EngineSettings,
                   progress_slot=None, progress_offset=0, progress_scale=100):
    """Measure the signal set's out-of-sample expectancy on this universe. Returns an EdgeStudy.

    Streams chunk-by-chunk so peak memory stays a few MB regardless of universe size (see
    the section header). Partial coverage is reported rather than fatal: if a chunk fails to
    fetch — yfinance rate-limits shared cloud IPs — the study proceeds on what arrived and
    flags itself ``partial``.
    """
    def _p(pct, label, sub):
        if progress_slot is not None:
            progress_bar(progress_slot, int(progress_offset + pct * progress_scale / 100),
                         label, sub)

    console.start_phase("Edge study")
    console.section("Measuring expectancy on this universe")

    all_symbols = _universe_symbols(universe, selected_index)
    if not all_symbols:
        console.error("Edge study: could not resolve the universe")
        return None
    symbols = _study_sample(all_symbols)
    sampled = len(symbols) < len(all_symbols)

    end = _today_ist() + datetime.timedelta(days=1)
    start = end - datetime.timedelta(days=int(_STUDY_YEARS * 365.25))
    console.item("Universe", f"{len(all_symbols)} symbols"
                             + (f" → sampled {len(symbols)}" if sampled else ""))
    console.item("History", f"{start} to {end} (~{_STUDY_YEARS}y)")
    console.item("Parameters", f"{sid.trigger_label} · hold {sid.horizon} · {sid.cost_bps:.1f}bp")

    _p(3, "Measuring Edge", f"{len(symbols)} symbols · ~{_STUDY_YEARS}y")

    events, baselines, ret_cols, bar_counts = [], {}, {}, []
    n_failed_chunks = 0
    chunks = [symbols[i:i + _STUDY_CHUNK] for i in range(0, len(symbols), _STUDY_CHUNK)]

    for ci, chunk in enumerate(chunks):
        _p(3 + (ci / max(len(chunks), 1)) * 82, "Measuring Edge",
           f"chunk {ci + 1}/{len(chunks)} · {len(baselines)} symbols reduced")
        data = _fetch_study_chunk(chunk, start, end, timeframe)
        if not data:
            n_failed_chunks += 1
            continue
        for tkr, f in data.items():
            try:
                if len(f) < sid.min_bars + sid.horizon + 2:
                    continue
                # The exact engine call the screener makes — so the study measures the rule
                # the screen fires, guards and all.
                ev = edge.symbol_events(f, sid)
                base = edge.symbol_baseline(f["Close"], sid.horizon)
                if base.empty:
                    continue
                baselines[tkr] = base
                bar_counts.append(len(f))
                ret_cols[tkr] = f["Close"].pct_change().tail(_STUDY_CORR_BARS)
                if not ev.empty:
                    events.append(ev.assign(symbol=tkr))
            except Exception as e:
                console.detail(f"Edge study: {tkr} reduced with error ({type(e).__name__}: {e})")
                continue
        # Release the chunk's frames before fetching the next one — this is what keeps peak
        # memory flat instead of growing with the universe.
        del data

    if len(baselines) < _STUDY_MIN_SYMBOLS:
        console.warning(f"Edge study: only {len(baselines)} symbols usable — "
                        f"cross-section too thin to measure")
        console.end_phase("Edge study")
        return None

    _p(88, "Measuring Edge", "bootstrapping confidence intervals")
    ev_all = pd.concat(events, ignore_index=True) if events else pd.DataFrame(
        columns=["date", "side", "fwd", "symbol"])
    ret_matrix = pd.DataFrame(ret_cols)

    study = edge.measure(
        ev_all, baselines, ret_matrix,
        universe=universe, selected_index=selected_index, timeframe=timeframe,
        iclass=sid.iclass, length=0, trigger=sid.trigger_label,
        horizon=sid.horizon, cost_bps=sid.cost_bps,
        n_symbols_universe=len(all_symbols),
        n_bars_median=int(np.median(bar_counts)) if bar_counts else 0,
        partial=bool(n_failed_chunks),
        measured_at=datetime.datetime.now(_IST).strftime("%Y-%m-%d %H:%M"),
    )
    if sampled:
        study.note = (f"measured on a fixed-seed random sample of {len(baselines)} of "
                      f"{len(all_symbols)} symbols").strip()
    if n_failed_chunks:
        study.note = (study.note + " · " if study.note else "") + \
                     f"{n_failed_chunks} of {len(chunks)} fetch chunks failed"

    for side in edge.SLICES:
        lbl, _kind, detail = study.verdict(side)
        console.item(f"{edge.SLICE_LABEL[side]} verdict", f"{lbl} — {detail}")
    console.item("Coverage", f"{study.n_symbols_studied} symbols · {study.start} to "
                             f"{study.end} · participation ratio {study.part_ratio:.1f}")
    console.item("Fire rate", " · ".join(f"set {k} {study.rate(k)*1000:.1f}" for k in lg.SETS) + " events per 1000 bars")
    console.end_phase("Edge study")
    _p(100, "Edge Measured", f"{study.n_symbols_studied} symbols")
    return study


# ══════════════════════════════════════════════════════════════════════════════
# APPEARANCE
# ══════════════════════════════════════════════════════════════════════════════
#: The DURABLE record of the appearance choice — a plain session key, never a
#: widget key.
#:
#: This distinction is the whole fix for a theme that flips back on its own.
#: Streamlit garbage-collects the state of any widget that was NOT instantiated
#: during a run. The appearance control lives at the foot of the rail, so every
#: run that returns or reruns before reaching it — clicking RUN (which executes
#: the analysis inline and re-renders), switching mode, a failed fetch — would
#: discard a widget key entirely, and the next run would fall back to the
#: default. That is the failure mode where a theme survives idle reruns but
#: dies on exactly the actions a user takes, which reads as "entirely buggy"
#: rather than simply broken.
#:
#: A plain key is never collected, so it survives every one of those paths.
_THEME_CHOICE = "theme_choice"

#: The two appearances. Both are reading surfaces — Slate is the dark one you
#: work on, Paper the light one you read a result on and print from.
#:
#: PAPER LEADS, and the order is the default: `theme_choice()` falls back to
#: APPEARANCES[0] for any unset or unrecognised value, so first-in-tuple IS
#: first-run. Kept as one fact rather than a separate DEFAULT_ constant, so the
#: toggle's left-to-right order and the default can never disagree.
#:
#: Paper leads as in every member of the family (Sanket led with Slate until
#: v10.4.4). .streamlit/config.toml keeps the dark base, as in Tattva: theme.css
#: is built Slate-first and ui.theme.LIGHT_TOKENS reclaims Streamlit's natives
#: for Paper, so the first load renders them on Paper's ground.
APPEARANCES = ("Paper", "Slate")


def theme_choice() -> str:
    """The appearance the user last chose, always one of ``APPEARANCES``.

    A value that is not in the list is treated as unset. That matters across a
    rename: a session opened before this list changed still holds the old
    string in the durable key, and handing an unknown option to the segmented
    control as its default is an error rather than a fallback.
    """
    choice = st.session_state.get(_THEME_CHOICE)
    return choice if choice in APPEARANCES else kept_appearance(APPEARANCES)


# ─── Resolve the theme BEFORE anything is styled ──────────────────────────
# This runs at module scope, which in Streamlit IS the top of the script, and
# therefore before render_sidebar() emits the control that sets it.
#
# The bug it prevents: if `theme` were written by the appearance control down
# in the rail, then on the rerun following a click inject_css() would still see
# the PREVIOUS theme while every chart — which resolves its palette at render
# time, further down the script — already saw the new one. The page renders as
# a mix of both: chrome in one theme, plots in the other, which is exactly
# "some elements show up, some do not". Reading the DURABLE choice here, first,
# makes the whole script agree on one value for the whole run.
st.session_state["theme"] = "light" if theme_choice() == "Paper" else "dark"
inject_css(theme=st.session_state["theme"])
keep_day("sanket_date", "sb_analysis_date", _today_ist(), _today_ist() - datetime.timedelta(days=3652))


def _render_appearance_control() -> None:
    """The theme switch — LAST control in the rail, deliberately.

    Anywhere higher gives the least consequential switch in the application the
    most valuable position in it.
    """
    with st.container(key="appearance"):
        st.markdown('<div class="sidebar-title">Appearance</div>', unsafe_allow_html=True)
        _mode = st.segmented_control(
            "Appearance", list(APPEARANCES), key="theme_mode",
            on_change=one_stays("theme_mode", theme_choice()), label_visibility="collapsed",
            help="Slate — dark, for working. Paper — light, for reading and print.",
        )
        # Mirror the widget into the DURABLE key, and rerun so the stylesheet at
        # the top of the script is re-injected with the new value. Without the
        # rerun the change would land half-way down the page and the run would
        # render as a mix of both themes.
        if _mode is not None and _mode != theme_choice():
            st.session_state[_THEME_CHOICE] = _mode
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# CONSTANTS & UNIVERSE DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

INDEX_LIST = [
    "F&O Stocks",
    # Broad market
    "NIFTY 50", "NIFTY NEXT 50", "NIFTY 100", "NIFTY 200", "NIFTY 500",
    # Midcap
    "NIFTY MIDCAP 50", "NIFTY MIDCAP 100", "NIFTY MIDCAP 150", "NIFTY MID SELECT",
    # Smallcap
    "NIFTY SMLCAP 50", "NIFTY SMLCAP 100", "NIFTY SMLCAP 250",
    # Sectoral
    "NIFTY BANK", "NIFTY PRIVATE BANK", "NIFTY PSU BANK",
    "NIFTY FIN SERVICE",
    "NIFTY IT", "NIFTY AUTO", "NIFTY FMCG", "NIFTY PHARMA",
    "NIFTY METAL", "NIFTY ENERGY", "NIFTY INFRA", "NIFTY REALTY",
    "NIFTY MEDIA",
    # All indexes as instruments
    "Benchmark Indexes",
]

# Broad-market + sectoral index instruments (traded as tickers, not constituents)
# Every ticker on the lists below was checked on 25 Dec 2026: those Yahoo no longer serves, or keeps a single day of
# (Nifty Midcap 100, Media and Private Bank among them), are off the lists, since a name needs 300 bars to be read.
BENCHMARK_INDEXES_LIST = [
    # Broad market — NSE
    "^NSEI",           # Nifty 50
    "^NSMIDCP",        # Nifty Next 50
    "^CNX100",    # Nifty 100
    "^CNX200",    # Nifty 200
    "^CRSLDX",    # Nifty 500
    "^NSEMDCP50",      # Nifty Midcap 50
    "NIFTYMIDCAP150.NS",    # Nifty Midcap 150
    "NIFTYSMLCAP250.NS",  # Nifty Smallcap 250
    # Volatility
    "^INDIAVIX",       # India VIX
    # Broad market — BSE
    "^BSESN",          # S&P BSE Sensex
    "BSE-100.BO",      # BSE 100
    "BSE-200.BO",      # BSE 200
    "BSE-500.BO",      # BSE 500
    # Sectoral — NSE
    "^NSEBANK",        # Nifty Bank
    "NIFTY_FIN_SERVICE.NS",         # Nifty Financial Services
    "^CNXIT",          # Nifty IT
    "^CNXAUTO",        # Nifty Auto
    "^CNXFMCG",        # Nifty FMCG
    "^CNXPHARMA",      # Nifty Pharma
    "^CNXMETAL",       # Nifty Metal
    "^CNXREALTY",      # Nifty Realty
    "^CNXENERGY",      # Nifty Energy
    "^CNXINFRA",       # Nifty Infrastructure
    "^CNXPSUBANK",     # Nifty PSU Bank
]

BASE_URL = "https://archives.nseindia.com/content/indices/"
INDEX_URL_MAP = {
    "NIFTY 50": f"{BASE_URL}ind_nifty50list.csv",
    "NIFTY NEXT 50": f"{BASE_URL}ind_niftynext50list.csv",
    "NIFTY 100": f"{BASE_URL}ind_nifty100list.csv",
    "NIFTY 200": f"{BASE_URL}ind_nifty200list.csv",
    "NIFTY 500": f"{BASE_URL}ind_nifty500list.csv",
    "NIFTY MIDCAP 50": f"{BASE_URL}ind_niftymidcap50list.csv",
    "NIFTY MIDCAP 100": f"{BASE_URL}ind_niftymidcap100list.csv",
    "NIFTY MIDCAP 150": f"{BASE_URL}ind_niftymidcap150list.csv",
    "NIFTY MID SELECT": f"{BASE_URL}ind_niftymidcapselectlist.csv",
    "NIFTY SMLCAP 50":  f"{BASE_URL}ind_niftysmallcap50list.csv",
    "NIFTY SMLCAP 100": f"{BASE_URL}ind_niftysmallcap100list.csv",
    "NIFTY SMLCAP 250": f"{BASE_URL}ind_niftysmallcap250list.csv",
    "NIFTY BANK": f"{BASE_URL}ind_niftybanklist.csv",
    "NIFTY PRIVATE BANK": f"{BASE_URL}ind_niftypvtbanklist.csv",
    "NIFTY PSU BANK": f"{BASE_URL}ind_niftypsubanklist.csv",
    "NIFTY AUTO": f"{BASE_URL}ind_niftyautolist.csv",
    "NIFTY FIN SERVICE": f"{BASE_URL}ind_niftyfinancelist.csv",
    "NIFTY FMCG": f"{BASE_URL}ind_niftyfmcglist.csv",
    "NIFTY IT": f"{BASE_URL}ind_niftyitlist.csv",
    "NIFTY PHARMA": f"{BASE_URL}ind_niftypharmalist.csv",
    "NIFTY METAL": f"{BASE_URL}ind_niftymetallist.csv",
    "NIFTY ENERGY": f"{BASE_URL}ind_niftyenergylist.csv",
    "NIFTY INFRA": f"{BASE_URL}ind_niftyinfrastructurelist.csv",
    "NIFTY REALTY": f"{BASE_URL}ind_niftyrealtylist.csv",
    "NIFTY MEDIA": f"{BASE_URL}ind_niftymedialist.csv",
}

WIKI_URL_MAP = {
    "NIFTY 50": "https://en.wikipedia.org/wiki/NIFTY_50",
    "NIFTY NEXT 50": "https://en.wikipedia.org/wiki/NIFTY_Next_50",
    "NIFTY BANK": "https://en.wikipedia.org/wiki/NIFTY_Bank",
    "NIFTY IT": "https://en.wikipedia.org/wiki/NIFTY_IT",
    "NIFTY FIN SERVICE": "https://en.wikipedia.org/wiki/Nifty_Financial_Services_Index",
}

UNIVERSE_OPTIONS = ["India Indexes", "Global Indexes", "US Indexes", "ETF Index", "Commodities", "Currency", "Crypto", "Global Macro"]
# The two modes. The app opens on the Signal Screen (v12.1.3, the owner's choice); the Ranked Book is the
# one rule with a confirmed edge, a pick away in the rail.
SIGNAL_MODE = "Single Date"
MODES = [SIGNAL_MODE, RV.MODE]
MODE_LABEL = {RV.MODE: "Ranked Book", SIGNAL_MODE: "Signal Screen"}

# ETF Universe (from Pragyam)
ETF_LIST = [
    "CHEMICAL.NS", "NIFTYIETF.NS", "MON100.NS", "MAKEINDIA.NS", "SILVERIETF.NS",
    "HEALTHIETF.NS", "CONSUMIETF.NS", "GOLDIETF.NS", "INFRAIETF.NS", "CPSEETF.NS",
    "TNIDETF.NS", "COMMOIETF.NS", "MODEFENCE.NS", "MOREALTY.NS", "PSUBNKIETF.NS",
    "MASPTOP50.NS", "FMCGIETF.NS", "GROWWPOWER.NS", "ITIETF.NS", "EVINDIA.NS",
    "MNC.NS", "FINIETF.NS", "AUTOIETF.NS", "PVTBANIETF.NS", "MONIFTY500.NS",
    "ECAPINSURE.NS", "MIDCAPIETF.NS", "MOSMALL250.NS", "OILIETF.NS", "METALIETF.NS"
]

# US Index list
US_INDEX_LIST = ["S&P 500", "DOW JONES", "NASDAQ 100"]

# Hardcoded DOW 30 fallback (as of late 2024 — used only when Wikipedia is unreachable)
_DOW30_FALLBACK = [
    "AAPL", "AMGN", "AMZN", "AXP", "BA",  "CAT", "CRM", "CSCO", "CVX", "DIS",
    "DOW",  "GS",   "HD",   "HON", "IBM",  "JNJ", "JPM", "KO",   "MCD", "MRK",
    "MSFT", "NKE",  "NVDA", "PG",  "SHW",  "TRV", "UNH", "V",    "VZ",  "WMT",
]

# Commodities list (Yahoo Finance) — Expanded from Pragyam
COMMODITY_MAP = {
    "Gold": "GC=F",
    "Silver": "SI=F",
    "Platinum": "PL=F",
    "Palladium": "PA=F",
    "Copper": "HG=F",
    "Crude Oil WTI": "CL=F",
    "Brent Crude": "BZ=F",
    "Natural Gas": "NG=F",
    "Gasoline RBOB": "RB=F",
    "Heating Oil": "HO=F",
    "Corn": "ZC=F",
    "Wheat": "ZW=F",
    "Soybeans": "ZS=F",
    "Soybean Meal": "ZM=F",
    "Soybean Oil": "ZL=F",
    "Cotton": "CT=F",
    "Coffee": "KC=F",
    "Sugar": "SB=F",
    "Orange Juice": "OJ=F",
    "Lumber": "LBR=F",
    "Live Cattle": "LE=F",
    "Lean Hogs": "HE=F",
    "Feeder Cattle": "GF=F",
}

# Currency pairs (Yahoo Finance) — Expanded from Pragyam
CURRENCY_MAP = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "USD/CHF": "USDCHF=X",
    "AUD/USD": "AUDUSD=X",
    "USD/CAD": "USDCAD=X",
    "NZD/USD": "NZDUSD=X",
    "USD/INR": "USDINR=X",
    "EUR/GBP": "EURGBP=X",
    "EUR/JPY": "EURJPY=X",
    "GBP/JPY": "GBPJPY=X",
    "AUD/JPY": "AUDJPY=X",
    "EUR/CHF": "EURCHF=X",
    "EUR/AUD": "EURAUD=X",
    "GBP/CHF": "GBPCHF=X",
    "GBP/AUD": "GBPAUD=X",
    "USD/SGD": "USDSGD=X",
    "USD/HKD": "USDHKD=X",
    "USD/CNY": "CNY=X",
    "USD/ZAR": "USDZAR=X",
    "USD/MXN": "USDMXN=X",
    "USD/TRY": "USDTRY=X",
    "USD/BRL": "USDBRL=X",
    "USD/KRW": "USDKRW=X",
}

# Crypto universe (Yahoo Finance)
CRYPTO_MAP = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Solana": "SOL-USD",
    "Binance Coin": "BNB-USD",
    "Ripple (XRP)": "XRP-USD",
    "Cardano": "ADA-USD",
    "Dogecoin": "DOGE-USD",
    "Tron": "TRX-USD",
    "Chainlink": "LINK-USD",
    "Polkadot": "DOT-USD",
    "Polygon (POL)": "POL28321-USD",
    "Litecoin": "LTC-USD",
    "Bitcoin Cash": "BCH-USD",
    "Shiba Inu": "SHIB-USD",
    "Avalanche": "AVAX-USD",
    "Near Protocol": "NEAR-USD",
    "Uniswap": "UNI7083-USD",
    "Stellar": "XLM-USD",
    "Ethereum Classic": "ETC-USD",
    "Monero": "XMR-USD",
    "Cosmos": "ATOM-USD"
}

# Global Macro Bond ETF Universe — proxy for global yield dynamics via yfinance-available instruments
GLOBAL_MACRO_MAP = {
    # ── US Treasuries (Full Curve) ─────────────────────────────────────────────
    "US Treasury 1-3 Month":             "BIL",
    "US Treasury Ultra-Short (0-1Y)":    "SHV",
    "US Treasury 0-3 Month (SGOV)":      "SGOV",
    "US Treasury Short (1-3Y)":          "SHY",
    "US Treasury Short (1-3Y) Vanguard": "VGSH",
    "US Treasury Intermediate (3-7Y)":   "IEI",
    "US Treasury Intermediate (7-10Y)":  "IEF",
    "US Treasury Intermediate Vanguard": "VGIT",
    "US Treasury Long (10-20Y)":         "TLH",
    "US Treasury Long (20Y+)":           "TLT",
    "US Treasury Long Vanguard":         "VGLT",
    "US Treasury Total Market":          "GOVT",
    # ── Direct Yield Indices (Raw %) ──────────────────────────────────────────
    "US 13-Week T-Bill Yield":           "^IRX",
    "US 5-Year Treasury Yield":          "^FVX",
    "US 10-Year Treasury Yield":         "^TNX",
    "US 30-Year Treasury Yield":         "^TYX",
    # ── Inflation-Protected (TIPS) ─────────────────────────────────────────────
    "US TIPS Broad Market":              "TIP",
    "US TIPS Short-Term":                "VTIP",
    "International Govt Inflation-Linked": "WIP",
    # ── Aggregate / Multi-Sector ───────────────────────────────────────────────
    "US Core Aggregate Bond":            "AGG",
    "US Total Bond Market":              "BND",
    "US Floating Rate Notes":            "FLOT",
    "Global Aggregate Bond (Hedged)":    "BNDW",
    "Total International Bond (ex-US)":  "BNDX",
    # ── US Corporate: Investment Grade ────────────────────────────────────────
    "US Corporate Investment Grade":     "LQD",
    "US Corporate Short-Term (1-5Y)":    "VCSH",
    "US Corporate Intermediate":         "VCIT",
    "US Corporate Long-Term":            "VCLT",
    # ── High Yield & Alternative Credit ───────────────────────────────────────
    "US High Yield Corporate":           "HYG",
    "US High Yield Corporate SPDR":      "JNK",
    "Global High Yield Bond":            "GHYG",
    "Global Green Bond":                 "BGRN",
    "Preferred Stock (Hybrid)":          "PFF",
    "Convertible Bonds":                 "CWB",
    "Fallen Angels (Recent HY)":         "FALN",
    # ── Structured & Asset-Backed ─────────────────────────────────────────────
    "US Mortgage-Backed Securities":     "MBB",
    "US Mortgage-Backed Vanguard":       "VMBS",
    "US Senior Loan (Floating Rate)":    "BKLN",
    # ── Municipal Bonds ───────────────────────────────────────────────────────
    "US Municipal National":             "MUB",
    "US Municipal Tax-Exempt Vanguard":  "VTEB",
    # ── Developed Markets Sovereign (Europe) ─────────────────────────────────
    "International Treasury (ex-US)":    "IGOV",
    "International Treasury SPDR":       "BWX",
    "International Corporate Bonds":     "IBND",
    "Eurozone Corporate Bond (IG)":      "IEAC.L",
    "Germany Short-Term (Schatz)":       "SDEU.L",
    "UK Gilts":                          "IGLT.L",
    "UK Gilts (Inflation-Linked)":       "INXG.L",
    "UK Corporate Bonds":                "SLXX.L",
    # ── Developed Markets Sovereign (Asia-Pacific) ────────────────────────────
    "Japan Government Bonds (Broad)":    "JGBL.L",
    "Australia Government Bonds":        "VGB.AX",
    "Canada Broad Aggregate Bond":       "XBB.TO",
    # ── India Fixed Income ────────────────────────────────────────────────────
    "India Gov Bonds (LSE Proxy)":       "IIND.L",
    "India 8-13Y G-Sec":                 "LTGILTBEES.NS",
    "India 5Y G-Sec":                    "GILT5YBEES.NS",
    "India AAA PSU Bond (Bharat 2030)":  "EBBETF0430.NS",
    "India Overnight Rate (Liquid)":     "LIQUIDBEES.NS",
    # ── Emerging Markets ──────────────────────────────────────────────────────
    "EM Sovereign Debt (USD)":           "EMB",
    "EM Sovereign Debt USD Invesco":     "PCY",
    "EM Sovereign (Local Currency)":     "EMLC",
    "EM High Yield Corporate":           "EMHY",
    "China Government Bonds":            "CBON",
    "China CNY Local Bonds":             "CNYB.L",
    # ── Broad Duration Proxies ────────────────────────────────────────────────
    "Short-Term Broad Bond":             "BSV",
    "Long-Term Broad Bond":              "BLV",
}

# Global Benchmark Indexes Universe — primary national equity index per country.
# Futures proxies used where the cash index is not available on Yahoo Finance.
GLOBAL_INDEXES_MAP = {
    # ── North America ──────────────────────────────────────────────────────────
    "S&P 500 (USA)":                     "^GSPC",
    "Dow Jones (USA)":                   "^DJI",
    "NASDAQ 100 (USA)":                  "^NDX",
    "Russell 2000 (USA)":                "^RUT",
    "TSX Composite (Canada)":            "^GSPTSE",
    "IPC (Mexico)":                      "^MXX",
    "Bovespa (Brazil)":                  "^BVSP",
    # ── Europe ─────────────────────────────────────────────────────────────────
    "FTSE 100 (UK)":                     "^FTSE",
    "DAX (Germany)":                     "^GDAXI",
    "CAC 40 (France)":                   "^FCHI",
    "IBEX 35 (Spain)":                   "^IBEX",
    "FTSE MIB (Italy)":                  "FTSEMIB.MI",
    "AEX (Netherlands)":                 "^AEX",
    "SMI (Switzerland)":                 "^SSMI",
    "OMX Stockholm 30 (Sweden)":         "^OMX",
    "OBX 25 (Norway)":                   "OBX.OL",
    "OMX Copenhagen 25 (Denmark)":       "^OMXC25",
    "ATX (Austria)":                     "^ATX",
    "BEL 20 (Belgium)":                  "^BFX",
    "BIST 100 (Turkey)":                 "XU100.IS",
    "PSI 20 (Portugal)":                 "PSI20.LS",
    "ASE General (Greece)":              "GD.AT",
    "OMX Helsinki 25 (Finland)":         "^OMXH25",
    # ── Asia-Pacific ───────────────────────────────────────────────────────────
    "Nikkei 225 (Japan)":                "^N225",
    "Shanghai Composite (China)":        "000001.SS",
    "Hang Seng (Hong Kong)":             "^HSI",
    "KOSPI (South Korea)":               "^KS11",
    "KOSDAQ (South Korea)":              "^KQ11",
    "TAIEX (Taiwan)":                    "^TWII",
    "Nifty 50 (India)":                  "^NSEI",
    "Sensex (India)":                    "^BSESN",
    "ASX 200 (Australia)":               "^AXJO",
    "All Ordinaries (Australia)":        "^AORD",
    "STI (Singapore)":                   "^STI",
    "KLCI (Malaysia)":                   "^KLSE",
    "Jakarta Composite (Indonesia)":     "^JKSE",
    "NZX 50 (New Zealand)":              "^NZ50",
    # ── Middle East & Africa ───────────────────────────────────────────────────
    "TA-125 (Israel)":                   "^TA125.TA",
}

#: NSE funds and bond funds on the lists above: Yahoo's daily bars for these lose sessions (bars.with_hourly)
_NSE_FUNDS = frozenset(ETF_LIST) | {t for t in GLOBAL_MACRO_MAP.values() if t.endswith('.NS')}

# Asset Name Lookup for friendly display (Reverse map tickers to names)
ASSET_NAME_LOOKUP = {v: k for k, v in {**COMMODITY_MAP, **CURRENCY_MAP, **CRYPTO_MAP, **GLOBAL_MACRO_MAP, **GLOBAL_INDEXES_MAP}.items()}

# ══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _dedupe_preserve_order(items):
    """Return items with duplicates removed, keeping first-seen order."""
    seen = set()
    out = []
    for it in items:
        if it not in seen:
            seen.add(it)
            out.append(it)
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def get_fno_stock_list():
    """Fetch F&O eligible stocks from NSE with multiple fallback sources."""
    # ── Source 0: NseKit (preferred) ──────────────────────────────────────────
    # Uses NSE's official "underlying-information" API (the authoritative F&O
    # underlyings master), not the equity-stockIndices index view. No index
    # aggregate header row, and NseKit handles NSE's cookie/session warmup itself,
    # which tends to survive datacenter-IP blocking better. Lazy-imported so a
    # missing/broken package simply falls through to the legacy sources below.
    try:
        from NseKit import NseKit
        symbols = NseKit.Nse().nse_eom_fno_full_list(list_only=True)
        if symbols:
            symbols_ns = _dedupe_preserve_order(
                [str(s).strip() + ".NS" for s in symbols if s and str(s).strip()]
            )
            if symbols_ns:
                return symbols_ns, f"✓ Fetched {len(symbols_ns)} F&O securities (NseKit)"
    except Exception as e:
        _missed("F&O list from NseKit", e)

    try:
        url = "https://www.nseindia.com/api/equity-stockIndices?index=SECURITIES%20IN%20F%26O"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json',
            'Accept-Language': 'en-US,en;q=0.9',
            'Referer': 'https://www.nseindia.com/market-data/live-equity-market?symbol=NIFTY%20FIN%20SERVICE',
        }

        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=10)

        response = session.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if 'data' in data:
                symbols = [item['symbol'] for item in data['data'] if 'symbol' in item]
                # Skip the first entry — equity-stockIndices always returns the index
                # aggregate row as data[0], not a constituent (same as get_index_stock_list).
                symbols = [s for s in symbols[1:] if s and str(s).strip()]
                if symbols:
                    symbols_ns = _dedupe_preserve_order([str(s) + ".NS" for s in symbols])
                    return symbols_ns, f"✓ Fetched {len(symbols_ns)} F&O securities"
    except Exception as e:
        _missed("F&O list from NSE", e)

    try:
        # NOTE: nse_get_advances_declines() hits the SAME "SECURITIES IN F&O" endpoint
        # as source 1 (the name is misleading); it's a redundant retry via nsepython's
        # session handling, and its data[0] is likewise the index aggregate row.
        stock_data = nse_get_advances_declines()
        if isinstance(stock_data, pd.DataFrame) and not stock_data.empty:
            symbols = None
            if 'SYMBOL' in stock_data.columns:
                symbols = stock_data['SYMBOL'].tolist()
            elif 'symbol' in stock_data.columns:
                symbols = stock_data['symbol'].tolist()
            elif len(stock_data.index) > 0 and not isinstance(stock_data.index, pd.RangeIndex):
                symbols = stock_data.index.tolist()

            if symbols:
                # Drop the leading index aggregate row, same as source 1.
                symbols = [s for s in symbols[1:] if s and str(s).strip()]
                symbols_ns = _dedupe_preserve_order([str(s) + ".NS" for s in symbols])
                if symbols_ns:
                    return symbols_ns, f"✓ Fetched {len(symbols_ns)} F&O securities"
    except Exception as e:
        _missed("F&O list from NSE, second way", e, "the NIFTY 500 file")

    try:
        # Last-resort fallback. NOTE: NIFTY 500 is a DIFFERENT, ~2.5x larger universe
        # than the ~220 F&O securities (it is a superset that contains them). Surfaced
        # with an explicit ⚠ so the user knows the screened universe is not pure F&O.
        url = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            csv_file = io.StringIO(response.text)
            stock_df = pd.read_csv(csv_file)
            symbol_col = next((c for c in stock_df.columns if str(c).strip().lower() == 'symbol'), None)
            if symbol_col:
                symbols = stock_df[symbol_col].tolist()
                symbols_ns = _dedupe_preserve_order(
                    [str(s) + ".NS" for s in symbols if s and str(s).strip()]
                )
                return symbols_ns, (f"⚠ F&O endpoint unavailable — using NIFTY 500 superset "
                                    f"({len(symbols_ns)} stocks, not pure F&O)")
    except Exception as e:
        _missed("NIFTY 500 file", e, "no list")

    return None, "Failed to fetch F&O list from all sources"


def get_index_stock_list(index):
    if index == "F&O Stocks":
        return get_fno_stock_list()

    if index == "Benchmark Indexes":
        return BENCHMARK_INDEXES_LIST, f"✓ Loaded {len(BENCHMARK_INDEXES_LIST)} benchmark index instruments"

    # --- Source 1: NSE JSON API (most reliable, same endpoint as F&O) ---
    try:
        import urllib.parse
        api_url = f"https://www.nseindia.com/api/equity-stockIndices?index={urllib.parse.quote(index)}"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json',
            'Accept-Language': 'en-US,en;q=0.9',
            'Referer': 'https://www.nseindia.com/market-data/live-equity-market',
        }
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=headers, timeout=10)
        response = session.get(api_url, headers=headers, timeout=15)
        if response.status_code == 200:
            data = response.json()
            if 'data' in data:
                symbols = [item['symbol'] for item in data['data'] if 'symbol' in item]
                # Skip the first entry — it's always the index itself, not a constituent
                symbols = [s for s in symbols[1:] if s and str(s).strip()]
                if symbols:
                    symbols_ns = [str(s) + ".NS" for s in symbols]
                    return symbols_ns, f"✓ Fetched {len(symbols_ns)} constituents (NSE API)"
    except Exception as e:
        _missed(f"{index} members from NSE", e, "NSE's archive")

    # --- Source 2: NSE archives CSV ---
    # NSE is migrating its archive host from archives.nseindia.com to the newer
    # nsearchives.nseindia.com. Try both so the fallback keeps working if either
    # host is retired or blocked; the static-file hosts are rarely IP-blocked.
    url = INDEX_URL_MAP.get(index)
    if url:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Cache-Control': 'max-age=0',
        }
        for host in ("archives.nseindia.com", "nsearchives.nseindia.com"):
            candidate_url = re.sub(r"https://[^/]+", f"https://{host}", url)
            try:
                session = requests.Session()
                session.get(f"https://{host}", headers=headers, timeout=10)
                response = session.get(candidate_url, headers=headers, timeout=15)
                if response.status_code == 403:
                    # Some egress paths are refused on the full browser string and accepted
                    # on the bare token — retry once with it before moving on.
                    response = session.get(candidate_url, headers={**headers, 'User-Agent': 'Mozilla/5.0'},
                                           timeout=15)
                response.raise_for_status()
                stock_df = pd.read_csv(io.StringIO(response.text))
                symbol_col = next((c for c in stock_df.columns if c.lower() == 'symbol'), None)
                if symbol_col:
                    symbols = stock_df[symbol_col].tolist()
                    symbols_ns = _dedupe_preserve_order(
                        [str(s) + ".NS" for s in symbols if s and str(s).strip()]
                    )
                    if symbols_ns:
                        return symbols_ns, f"✓ Fetched {len(symbols_ns)} constituents (NSE archive · {host})"
            except Exception as e:
                _missed(f"{index} members from {host}", e)

    # --- Source 3: Wikipedia fallback ---
    wiki_result = _fetch_index_from_wikipedia(index)
    if wiki_result[0]:
        return wiki_result

    return None, f"Could not fetch constituents for '{index}'. NSE API, archive CSV, and Wikipedia all failed."


def _fetch_index_from_wikipedia(index):
    wiki_url = WIKI_URL_MAP.get(index)
    if not wiki_url:
        return None, f"No Wikipedia fallback for {index}"
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(wiki_url, headers=headers, timeout=15)
        response.raise_for_status()
        tables = pd.read_html(io.StringIO(response.text))
        for table in tables:
            cols_lower = [str(c).lower() for c in table.columns]
            symbol_col = None
            for candidate in ('symbol', 'ticker', 'nse code', 'code'):
                for i, c in enumerate(cols_lower):
                    if candidate in c:
                        symbol_col = table.columns[i]
                        break
                if symbol_col is not None:
                    break
            if symbol_col is None:
                continue
            symbols = [str(s).strip() for s in table[symbol_col].dropna().tolist()]
            symbols_ns = [s + ".NS" for s in symbols if s and s.lower() != 'nan']
            if symbols_ns:
                return symbols_ns, f"✓ Fetched {len(symbols_ns)} constituents (Wikipedia fallback)"
        return None, "No symbol table found on Wikipedia page"
    except Exception as e:
        return None, f"Wikipedia fallback error: {e}"


def _fetch_us_index_from_wikipedia(index_name):
    """Scrape constituent tickers for a US index from Wikipedia."""
    wiki_urls = {
        "S&P 500":    "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "NASDAQ 100": "https://en.wikipedia.org/wiki/Nasdaq-100",
        "DOW JONES":  "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average",
    }
    url = wiki_urls.get(index_name)
    if not url:
        return None, f"No Wikipedia URL configured for {index_name}"
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        tables = pd.read_html(io.StringIO(response.text))
        for table in tables:
            cols_lower = [str(c).lower() for c in table.columns]
            symbol_col = None
            for candidate in ('symbol', 'ticker'):
                for i, c in enumerate(cols_lower):
                    if candidate in c:
                        symbol_col = table.columns[i]
                        break
                if symbol_col is not None:
                    break
            if symbol_col is None:
                continue
            raw = [str(s).strip() for s in table[symbol_col].dropna().tolist()]
            # Normalise BRK.B → BRK-B style; drop header echoes and junk rows
            symbols = []
            for s in raw:
                s = s.replace('.', '-')
                if s and s.lower() not in ('symbol', 'ticker', 'nan') and 1 <= len(s) <= 6:
                    symbols.append(s)
            if len(symbols) >= 10:
                return symbols, f"✓ Fetched {len(symbols)} constituents (Wikipedia)"
        return None, "No valid symbol table found on Wikipedia page"
    except Exception as e:
        return None, f"Wikipedia fetch error: {e}"


def get_us_index_symbols(index_name):
    """Get constituent stock tickers for a US index.

    Primary source: Wikipedia scrape. Fallback: hardcoded list for DOW JONES.
    Returns plain NYSE/NASDAQ tickers (no exchange suffix).
    """
    symbols, msg = _fetch_us_index_from_wikipedia(index_name)
    if symbols:
        return symbols, msg
    if index_name == "DOW JONES":
        return _DOW30_FALLBACK.copy(), f"✓ Loaded {len(_DOW30_FALLBACK)} DOW constituents (hardcoded fallback)"
    return None, f"Could not fetch constituents for '{index_name}': {msg}"


def get_global_macro_symbols():
    """Return the Global Macro bond ETF universe."""
    symbols = list(GLOBAL_MACRO_MAP.values())
    return symbols, f"✓ Loaded {len(symbols)} Global Macro instruments"


def get_global_index_symbols():
    """Return the Global Indexes universe — one benchmark index per country."""
    symbols = list(GLOBAL_INDEXES_MAP.values())
    return symbols, f"✓ Loaded {len(symbols)} global benchmark indexes"


def get_commodity_symbols(commodity_type=None):
    """Get commodity futures symbols."""
    if commodity_type is None:
        return list(COMMODITY_MAP.values()), f"✓ Fetched {len(COMMODITY_MAP)} commodities"
    symbol = COMMODITY_MAP.get(commodity_type)
    if symbol:
        return [symbol], f"✓ Fetched {commodity_type}"
    return None, f"Unknown commodity: {commodity_type}"


def get_currency_symbols(currency_pair=None):
    """Get currency pair symbols."""
    if currency_pair is None:
        return list(CURRENCY_MAP.values()), f"✓ Fetched {len(CURRENCY_MAP)} currency pairs"
    symbol = CURRENCY_MAP.get(currency_pair)
    if symbol:
        return [symbol], f"✓ Fetched {currency_pair}"
    return None, f"Unknown currency pair: {currency_pair}"


def get_crypto_symbols(crypto_name=None):
    """Get cryptocurrency symbols."""
    if crypto_name is None:
        return list(CRYPTO_MAP.values()), f"✓ Fetched {len(CRYPTO_MAP)} digital assets"
    symbol = CRYPTO_MAP.get(crypto_name)
    if symbol:
        return [symbol], f"✓ Fetched {crypto_name}"
    return None, f"Unknown crypto asset: {crypto_name}"


def get_etf_symbols():
    """Return the fixed ETF universe for analysis"""
    return ETF_LIST, f"✓ Loaded {len(ETF_LIST)} ETFs"


def resolve_universe(universe, selected_index):
    """Universe selection → (symbols, message). Single dispatch for every analysis path.

    The screen and the Edge Study must study the SAME symbols for a selection, or a measured
    expectancy would describe a different set than the one on screen.
    """
    if universe == "India Indexes":
        return get_index_stock_list(selected_index)
    if universe == "Global Indexes":
        return get_global_index_symbols()
    if universe == "US Indexes":
        return get_us_index_symbols(selected_index)
    if universe == "Commodities":
        return get_commodity_symbols(None)
    if universe == "Currency":
        return get_currency_symbols(None)
    if universe == "Crypto":
        return get_crypto_symbols(None)
    if universe == "ETF Index":
        return get_etf_symbols()
    if universe == "Global Macro":
        return get_global_macro_symbols()
    return None, f"Unknown universe: {universe}"


def _universe_symbols(universe, selected_index):
    """Just the symbol list (no message), or None. Used by the edge study."""
    syms, _msg = resolve_universe(universe, selected_index)
    return list(syms) if syms else None


def _fund_hours(tickers: list) -> dict:
    """Six months of hourly bars for NSE funds, whose daily bars Yahoo drops now and then (bars.with_hourly)."""
    if not tickers:
        return {}
    try:
        raw = yf.download(tickers, period="6mo", interval="1h", progress=False, auto_adjust=True, group_by="ticker", threads=True)
        have = set(raw.columns.get_level_values(0))
        return {t: raw.xs(t, level=0, axis=1) for t in tickers if t in have}
    except Exception as e:                      # the daily bars still stand on their own
        _missed("hourly bars for NSE funds", e, "the daily bars alone")
        return {}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_batch_data(stock_list, end_date=None, days_back=300, include_live=True):
    if end_date is None:
        end_date = _today_ist()

    # to today, not the date looked back to: every read of a name stops at the analysis date, except "% Chng Since",
    # which is the move from that date to now
    download_end = max(end_date, _today_ist()) + datetime.timedelta(days=1)
    start_date = end_date - datetime.timedelta(days=days_back + 365)

    try:
        all_data = yf.download(
            stock_list,
            start=start_date,
            end=download_end,
            progress=False,
            auto_adjust=True,
            group_by='ticker',
            threads=True,
        )
        
        if all_data.empty:
            return None, "No data returned"
            
        if isinstance(all_data, pd.DataFrame) and isinstance(all_data.columns, pd.MultiIndex):
            data_dict = {}
            for ticker in stock_list:
                try:
                    ticker_df = all_data.xs(ticker, level=0, axis=1)
                    if not ticker_df.empty and not ticker_df['Close'].isnull().all():
                        data_dict[ticker] = bars.plain_index(ticker_df.dropna(subset=['Close']))
                except KeyError:
                    pass
        elif isinstance(all_data, dict):
            data_dict = {t: bars.plain_index(df.dropna(subset=['Close'])) for t, df in all_data.items()
                         if not df.empty and not df['Close'].isnull().all()}
        else:
             return None, "Unexpected data structure"

        if include_live and end_date == _today_ist() and data_dict:
            _ist_today = _today_ist()
            # Asked for when any name lacks today's bar, and added only where a name lacks it, by calendar date: live
            # bars carry a time and daily ones do not, so matching the timestamps would add a second "today".
            _hint_has_today = all(f.index[-1].date() >= _ist_today for f in data_dict.values() if len(f))
            if not _hint_has_today:
                try:
                    live_data = yf.download(list(data_dict.keys()), period="1d", progress=False, auto_adjust=True, group_by='ticker')
                    if not live_data.empty:
                        for ticker in data_dict.keys():
                            try:
                                live = bars.plain_index(live_data.xs(ticker, level=0, axis=1).dropna(subset=['Close']))
                                hist = data_dict[ticker]
                                live = live[live.index > hist.index[-1]] if len(hist) else live
                                if len(live):
                                    data_dict[ticker] = pd.concat([hist, live])
                            except KeyError:
                                pass
                except Exception as e:
                    _missed("today's bar", e, "bars to the last close")
        hourly = _fund_hours([t for t in data_dict if t in _NSE_FUNDS])
        data_dict = {t: bars.clean(f, nse_share=bars.is_nse(t) and t not in _NSE_FUNDS, hourly=hourly.get(t))
                     for t, f in data_dict.items()}
        return data_dict, f"✓ Downloaded {len(data_dict)} tickers"
    except Exception as e:
        return None, f"Download error: {e}"


def _slug(value) -> str:
    """Sanitize a string for use in a filename. Returns 'na' for empty/None inputs."""
    if value is None:
        return "na"
    s = str(value).strip().lower()
    if not s:
        return "na"
    # Collapse non-[A-Za-z0-9_-] runs into a single underscore.
    s = re.sub(r"[^a-z0-9_-]+", "_", s).strip("_")
    return s or "na"


def _date_slug(value) -> str:
    """Date or datetime → YYYYMMDD. Pass-through for already-formatted strings."""
    if value is None:
        return "na"
    if hasattr(value, "strftime"):
        return value.strftime("%Y%m%d")
    s = str(value).replace("-", "").replace("/", "")[:8]
    return s if s.isdigit() else _slug(value)


def build_download_filename(context: str, *,
                            universe=None, selected_index=None,
                            dates=None, ext: str = "xlsx") -> str:
    """Standardized download filename.

    Format: ``sanket_<context>_<universe>[_<index>]_<dates>.<ext>``

    Args:
        context: short label identifying the export (e.g. ``"snapshot"``,
            ``"bullish"``, ``"range"``, ``"profile"``, ``"correlation"``).
        universe: sidebar universe (e.g. ``"India Indexes"``).
        selected_index: optional sub-selection (e.g. ``"NIFTY 50"``).
        dates: a single date, a (start, end) tuple, or a pre-formatted string.
        ext: file extension without the dot.

    Examples:
        sanket_snapshot_india_indexes_nifty_50_20260507.xlsx
        sanket_range_us_indexes_dow_jones_20240101-20260507.xlsx
        sanket_profile_crypto_digital_assets_top_20_20260507.json
    """
    parts = ["sanket", _slug(context)]
    if universe:
        uni = _slug(universe)
        if selected_index:
            uni = f"{uni}_{_slug(selected_index)}"
        parts.append(uni)
    if dates is not None:
        if isinstance(dates, (tuple, list)) and len(dates) == 2:
            parts.append(f"{_date_slug(dates[0])}-{_date_slug(dates[1])}")
        else:
            parts.append(_date_slug(dates))
    return "_".join(parts) + "." + ext.lstrip(".")


def to_excel(df):
    """Convert DataFrame to Excel bytes for download with a Legend sheet.

    Per-bar history columns (Trace_Hist / Close_Hist / Units_Hist) hold Python lists — they
    exist so the UI can report the bar a signal fired on, and would serialise as list-reprs.
    Dropped from the export; the per-age BUY_*/SELL_* columns carry the events legibly.
    """
    output = io.BytesIO()
    _drop = [c for c in ('Trace_Hist', 'Units_Hist', 'Close_Hist') if c in df.columns]
    if _drop:
        df = df.drop(columns=_drop)
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Sanket_Quant_Data')
        
        # Add Legend for user clarity. THE SIGNAL block comes first, then everything
        # that is descriptive context — the distinction matters more than the ordering.
        legend = [
            ("— THE SIGNALS (P · pull-back ▲, L · lagging ▼) —", ""),
            ("turn_buy / turn_sell", "Set P's ▲ / set L's ▼ on this bar. P · PULL-BACK — the trend tape at 1 or more while the surprise column crosses below zero: a strong stock on a short dip. NSE top 500, daily: +0.77% (2007–16) and +0.40% (2017–26) over the equal-weight market in the 10-session hold, +1.49% and +0.88% in 21; about half its signals beat the market. L · LAGGING — the column flips down below the midline, risk calm and not rising, the ladder and the trend down: −0.42% / −0.25% in 10 sessions and −0.99% / −0.65% in 21 against the market, the names roughly holding their price - lagging, not falling."),
            ("P_Buy / L_Sell", "Set P's ▲ and set L's ▼ on this bar (P never fires ▼, L never ▲)."),
            ("PRG_Buy_Sets / PRG_Sell_Sets / Signal_Kind", "The set that fired: P or L."),
            ("PRG_Ready", "+1 when set P is armed (trend tape ≥ 1, the column at or above zero); −1 when set L is armed."),
            ("PRG_Event / PRG_State", "The event label on this bar (▲ P / ▼ L); each name's standing: an event, READY ▲ P, READY ▼ L, WARMING UP or WAITING."),
            ("BUY_* / SELL_*", "The long / short event by age (Today … Within 5): ▲ / ▼, — none."),
            ("PRG_Decl / PRG_Decl_Age", "The last event (+1 after a ▲, −1 after a ▼) and bars since."),
            ("PRG_Hold_Dir / PRG_Hold_Age / PRG_Hold_Kind", "The latest event while inside the 10-bar hold window."),
            ("— THE READINGS (Pragyam's engine, ledger.py) —", ""),
            ("LG_Trend", "The trend tape: the 3-, 6- and 12-month move in units of the name's own risk, averaged."),
            ("LG_U / LG_Flip", "The surprise column (the 10-bar move over its forecast, σ) and +1 / −1 when it crossed zero on this bar."),
            ("LG_Mid / LG_Above_Mid", "The midline (the middle of the landing band) and whether the close is above it."),
            ("LG_Risk_Rank / LG_Calm / LG_Risk_Mom / LG_Rising", "Risk's rank in its last 500 bars, calm (bottom third), its change over 10 bars, and rising (past +10%)."),
            ("LG_Ladder / LG_Lad_Up / LG_Lad_Dn", "The stretch ladder's lean (+ up / − down) and how many of its four horizons closed outside their cones."),
            ("LG_Sigma", "The risk forecast per bar."),
            ("— THE ORDER —", ""),
            ("Side / Priority_Long / Priority_Short", "An event on this bar first on its side, then by the trend tape: highest first long, lowest first short."),
            ("Cost_OK / Signal_Reason", "Whether the round-trip cost is survivable here, and the row's reading in words."),
        ]
        legend_data = {"Column Identifier": [k for k, _ in legend],
                       "Metric Description": [v for _, v in legend]}
        pd.DataFrame(legend_data).to_excel(writer, index=False, sheet_name='Legend')
        
    return output.getvalue()

# ══════════════════════════════════════════════════════════════════════════════
# DATA HANDLING & UTILITIES
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# UI HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

# ── Column glossaries ─────────────────────────────────────────────────────
# Streamlit's grid puts per-column explanations in a hover tooltip, which is
# the only place it HAS to put them. Moving off that grid would have thrown the
# text away, so it lands here instead: a definition list under the table, in
# the same key/value grammar the rail readout and the landing specs use. More
# discoverable than a tooltip nobody hovers, and it survives a screenshot.

def _glossary(defs: "dict[str, str]") -> str:
    """Render ``{column: explanation}`` as the panel-footer definition list."""
    if not defs:
        return ""
    return ('<div class="panel-specs glossary">' + "".join(
        f'<div class="lookback-row"><span class="lbl">{html.escape(str(k))}</span>'
        f'<span class="val">{ui._glue(html.escape(str(v)))}</span></div>'
        for k, v in defs.items()) + "</div>")


# ── The context line every chart panel carries ────────────────────────────
# A panel header does not restate the section header above it — that would be
# the same title four pixels lower. What the section header cannot say is which
# universe and timeframe the plot is actually drawn on, so that is what the
# panel carries. Built from the same session keys the command bar reads, which
# is both less plumbing than threading it through every call site and strictly
# more correct: a context built from those keys cannot disagree with the bar.


# ── Notices, in the app's own vocabulary ──────────────────────────────────
# Streamlit's st.error / st.warning / st.info each bring their own typeface,
# icon, radius and ink, none of which the stylesheet reaches — three of them on
# a page read as three different products' alert systems. These are drop-in
# replacements taking the same single string, so a call site does not have to
# know which component it lands in.
#
# The split is by SEVERITY, not by colour: an error is something that failed, a
# warning is something the reader must not miss, an info is context. Amber
# appears only in the warning tier, because amber is caution in this system and
# nothing else.

def ui_error(msg, *_a, **_kw) -> None:
    """Something failed. Rendered as the app's warning box, titled."""
    ui.render_warning_box("Error", str(msg))


def ui_warning(msg, *_a, **_kw) -> None:
    """Something the reader must not miss, but the page still works."""
    ui.render_warning_box("Warning", str(msg))


def ui_info(msg, *_a, **_kw) -> None:
    """Context — the empty/degraded state, not an alert.

    ``render_empty_state`` rather than an info box because almost every
    ``st.info`` in this app was a "nothing to show, and here is why" message,
    which is what an empty state IS. An info box around that copy reads as an
    interruption of content that is not there.
    """
    ui.render_empty_state("Nothing to show", str(msg))


def render_footer():
    """Render app footer with copyright and version info."""
    ist = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30)))
    st.markdown(f"""
    <div class="app-footer">
        <div class="content">
            © {ist.year} <strong>Sanket</strong>&nbsp;&nbsp;·&nbsp; @thebullishvalue&nbsp;&nbsp;·&nbsp; {VERSION}&nbsp;&nbsp;·&nbsp; {ist.strftime("%Y-%m-%d %H:%M:%S IST")}
        </div>
    </div>
    """, unsafe_allow_html=True)


#: The signal screen's landing, in the family's three segments: Engines (the two sets and the record
#: each rests on), Inputs & Scope, Run Outputs. Plain words first; a method's name only where it helps.
_ENGINES = (
    ("P ▲ · Pull-back", "a strong stock on a short dip",
     "The trend tape — the 3-, 6- and 12-month move in units of the name's own risk — is at 1 or more, "
     "and the surprise column crosses below zero: a strong stock on a short dip.",
     (("10-session hold", "+0.77% / +0.40% vs market"),
      ("21 sessions", "+1.49% / +0.88% · 2007–16 / 2017–26"),
      ("Read as", "context · about half beat the market"))),
    ("L ▼ · Lagging", "behind its peers",
     "The surprise column flips down below the midline while risk is calm and not rising and the "
     "stretch ladder and the trend both point down.",
     (("10-session hold", "−0.42% / −0.25% vs market"),
      ("21 sessions", "−0.99% / −0.65% · 2007–16 / 2017–26"),
      ("Read as", "lagging peers, not falling"))),
    ("Edge Study", "tested on your universe",
     "Every run re-tests both sets on the universe on screen over about fifteen years, against the "
     "same-day average of the other names, and shows the verdict beside the signal.",
     (("Measured on", "NSE top 500, daily"),
      ("Elsewhere", "unmeasured until tested"),
      ("Verdict", "per set, held out"))),
)

_OUTPUTS = (
    ("Signals", "What fired in the last five sessions, each set's record on this universe, and every "
                "event by age."),
    ("Watchlist", "The names one crossing below zero from firing P or L, nearest first."),
    ("System Data", "Every name with its readings, the exports, the definitions, and the Edge Study in full."),
)


def render_landing_page():
    """Cold start of the signal screen: the claim, then Engines, Inputs & Scope and Run Outputs (Arthagati's three)."""
    st.markdown(
        """<div class="lede">
  <div class="lede-claim">Two events, the two that held up: a strong stock pulling back, and a name
    lagging the market. What fired on a universe, who is next, and whether either has paid on it.</div>
  <div class="lede-cta">Pick a universe and a date in the rail, then <strong>Run screen</strong>.</div>
</div>""",
        unsafe_allow_html=True,
    )
    ui.render_section_header("Engines", "Two rules, each with the record behind it, and the study that "
                             "re-tests both on the universe on screen.", icon="cpu")
    ui.render_system_grid(_ENGINES)
    ui.render_section_header("Inputs & Scope", "What the screen can be pointed at, the history each run reads, "
                             "and the history the study tests on.", icon="database")
    ui.render_kpi_strip([
        {"label": "Universes", "value": str(len(UNIVERSE_OPTIONS)),
         "subtext": f"{len(INDEX_LIST)} NSE index lists, US and global indexes, NSE ETFs, commodities, "
                    "currencies, crypto and global macro"},
        {"label": "History Per Run", "value": "~4.5y",
         "subtext": "About 1,150 daily bars; P needs 300 before it can fire and L about 750, and every "
                    "reading uses only the bars before it"},
        {"label": "Edge Study", "value": f"~{_STUDY_YEARS}y",
         "subtext": "Both sets re-tested on the universe on screen, against the same day's other names"},
    ], max_cols=3, key="landing-coverage")
    ui.render_section_header("Run Outputs", "Three views land on screen when a run finishes, one per tab.",
                             icon="target")
    ui.render_outcome_grid(_OUTPUTS)


# ══════════════════════════════════════════════════════════════════════════════
# UI COMPONENTS & SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class SidebarState:
    """Inputs collected from the rail for one render frame."""
    universe: Optional[str]
    selected_index: Optional[str]
    analysis_date: datetime.date
    mode: str
    run_clicked: bool
    sid: "eng.EngineSettings"


def render_sidebar() -> SidebarState:
    """The rail: the mode first (the app opens on the Signal Screen), then that mode's controls."""
    keep_pick("sanket_universe", "sb_universe", UNIVERSE_OPTIONS, UNIVERSE_OPTIONS[0])
    keep_pick("sanket_india", "sb_india_index", INDEX_LIST, "NIFTY 50")
    keep_pick("sanket_us", "sb_us_index", US_INDEX_LIST, "DOW JONES")
    with st.sidebar:
        ui.render_nav_brand("SANKET", "संकेत · ranked book · signals")
        st.markdown('<div class="sidebar-title">Mode</div>', unsafe_allow_html=True)
        mode = st.selectbox("Mode", MODES, key="sb_mode", label_visibility="collapsed",
                            format_func=lambda m: MODE_LABEL.get(m, m))
        universe, selected_index, analysis_date = None, None, _today_ist()
        if mode == RV.MODE:
            run_clicked = st.button("REFRESH BOOK", type="primary", width='stretch')
        else:
            st.markdown('<div class="sidebar-title">Universe</div>', unsafe_allow_html=True)
            universe = st.selectbox("Universe", UNIVERSE_OPTIONS, key="sb_universe", label_visibility="collapsed")
            if universe == "India Indexes":
                selected_index = st.selectbox("Index", INDEX_LIST, key="sb_india_index", label_visibility="collapsed")
            elif universe == "US Indexes":
                selected_index = st.selectbox("Index", US_INDEX_LIST, key="sb_us_index", label_visibility="collapsed")
            else:
                selected_index = {"Global Indexes": "Global Benchmark Indexes", "ETF Index": "NSE ETF Universe",
                                  "Commodities": "Global Commodities", "Currency": "Major FX Pairs",
                                  "Crypto": "Digital Assets", "Global Macro": "Global Macro Bonds"}.get(universe)
            st.markdown('<div class="sidebar-title">Date</div>', unsafe_allow_html=True)
            analysis_date = st.date_input("Date", format="DD/MM/YYYY", min_value=_today_ist() - datetime.timedelta(days=3652),
                                          max_value=_today_ist(), key="sb_analysis_date",
                                          label_visibility="collapsed")
            run_clicked = st.button("RUN SCREEN", type="primary", width='stretch')
        sid = _engine_settings(universe, selected_index)
        st.session_state["engine_settings"] = sid
        _render_appearance_control()
        return SidebarState(universe=universe, selected_index=selected_index, analysis_date=analysis_date,
                            mode=mode, run_clicked=run_clicked, sid=sid)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN SCREENER FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def _still_forming(universe, bar_date) -> bool:
    """Is the bar on screen one its market has not closed yet? Its events can still come and go before the close."""
    now = datetime.datetime.now(_IST)
    if bar_date is None or bar_date < now.date() - datetime.timedelta(days=1):
        return False
    if universe in ("India Indexes", "ETF Index"):
        return bar_date == now.date() and now.time() < datetime.time(15, 45)
    # elsewhere the day ends in New York, or at midnight UTC for coins: 02:30 and 05:30 IST the next morning
    end = datetime.time(5, 30) if universe == "Crypto" else datetime.time(2, 45)
    return bar_date >= now.date() or now.time() < end


def _fix_text(fixes: list, most: int = 6) -> str:
    """'VEDL 30 Apr 2026 (a −65% step read as flat); 25 funds 18 Dec 2026 (built from hourly prices)'"""
    by: dict = {}
    for sym, d, what in fixes:
        by.setdefault((d, what), []).append(sym)
    out = [f"{', '.join(v) if len(v) <= 3 else f'{len(v)} names'} {d:%d %b %Y} ({what})"
           for (d, what), v in sorted(by.items(), key=lambda x: x[0][0], reverse=True)]
    return re.sub(r"-(?=\d)", "−", "; ".join(out[:most]) + (f"; and {len(out) - most} more" if len(out) > most else ""))


def run_screener_analysis(universe, selected_index, analysis_date, show_progress=True, external_progress_slot=None,
                          progress_offset=0, progress_scale=100, sid=None, study=None):
    """The signal screen: each name's daily bars through the ledger, its P / L events and readiness,
    then the cross-section in order (engine.compute_ranking): an event on this bar first on its side,
    then by the trend tape.

    Args:
        sid: the run's :class:`eng.EngineSettings`; ``None`` resolves the defaults.
        study: the :class:`edge.EdgeStudy` measured on this universe, for the cost gate and each
            set's verdict; it never filters or scales a signal.
        external_progress_slot / progress_offset / progress_scale: a progress bar shared with the
            Edge Study that runs before this.

    Returns: the ranked cross-section, or None when the universe cannot be resolved or fetched.
    """
    if sid is None:
        sid = _engine_settings(universe, selected_index)
    progress_slot = external_progress_slot if external_progress_slot is not None else (st.empty() if show_progress else None)
    _show = show_progress or external_progress_slot is not None

    def _p(pct, label, sub):
        if _show:
            progress_bar(progress_slot, progress_offset + pct * progress_scale / 100, label, sub)

    _p(5, "Initializing", f"Universe: {universe}")
    console.start_phase("Data acquisition", 1, 2)
    stock_list, msg = resolve_universe(universe, selected_index)
    if not stock_list:
        console.error(msg)
        ui_error(msg)
        return None
    console.success(f"Fetched {len(stock_list)} symbols for {selected_index}")
    _p(15, "Fetching Market Data", f"{len(stock_list)} symbols")
    # Anchored at the analysis date: every read snaps to the bar on or before it (the only later
    # read is the display-only "% Chng Since").
    end_date = analysis_date if isinstance(analysis_date, datetime.date) else _today_ist()
    data_dict, fetch_msg = get_universe_data(stock_list, end_date=end_date, timeframe="Daily")
    if not data_dict:
        console.error(fetch_msg)
        ui_error(fetch_msg)
        return None
    console.success(f"Downloaded {len(data_dict)} symbols")
    console.end_phase("Data acquisition")

    console.start_phase("SIGNAL SCREEN", 2, 2)
    console.item("Signals", f"{sid.trigger_label} · hold {sid.horizon} bars · entry next open")
    console.item("Measured", _board_state(study)[0])
    for _k in lg.SETS:
        console.item(f"  set {_k}", " · ".join(f"{_SIDE_GLYPH[_sd]} {_set_verdict(study, _k, _sd)[0]}"
                                               for _sd in lg.SIDES[_k]))
    console.section(f"Signal analysis — {len(data_dict)} instruments")
    console.text(f"  {'#':>2} {'instrument':<14} {'trend':>6}  {'state':<12}")

    results, failed, warming, seen, fixes = [], [], 0, [], []
    target_dt = pd.to_datetime(analysis_date)
    for i, (ticker, df) in enumerate(data_dict.items()):
        try:
            _p(20 + (i + 1) / len(data_dict) * 75, "Reading Instruments", f"{i + 1} / {len(data_dict)}")
            if len(df) < sid.min_bars:
                console.detail(f"{i + 1:>2} {ticker:<14} warming up · {len(df)} of {sid.min_bars} bars")
                warming += 1
                continue
            df = eng.add_features(df, sid)
            # The bar on or before the analysis date (a holiday snaps back to the last session).
            pos = df.index.get_indexer([target_dt], method="pad")[0]
            if pos < sid.min_bars - 1:                   # on a past date: the history up to that date counts, not to now
                warming += 1
                continue
            fixes += [(ticker.replace(".NS", ""), d, what) for d, what in data_dict[ticker].attrs.get("fixed", [])
                      if df.index[max(pos - 252, 0)] <= d <= df.index[pos]]
            seen.append(df.index[pos].date())
            last = df.iloc[pos]
            prev = df["Close"].iloc[pos - 1]
            pct_change = float((last["Close"] - prev) / prev * 100) if prev > 0 else 0.0
            since = None
            if pos < len(df) - 1 and last["Close"] > 0:
                since = round(float((df["Close"].iloc[-1] - last["Close"]) / last["Close"] * 100), 2)
            try:
                retvol20 = float(df["Close"].pct_change().rolling(20).std().iloc[pos])
            except Exception:
                retvol20 = float("nan")
            simple = ticker.replace(".NS", "").lstrip("^")
            friendly = ASSET_NAME_LOOKUP.get(ticker)
            row = {
                "% Chng Since": since, "Symbol": ticker, "SimpleName": simple,
                "DisplayName": f"{ticker} ({friendly})" if friendly else simple,
                "Price": round(float(last["Close"]), 2), "PctChange": round(pct_change, 2), "RetVol20": retvol20,
            }
            row.update(eng.snapshot(df, pos, sid))
            row["Bar_Date"] = df.index[pos].date()
            results.append(row)
            tt = last.get("LG_Trend")
            console.detail(f"{i + 1:>2} {ticker:<14} {float(tt) if pd.notna(tt) else float('nan'):+6.2f}  "
                           f"{str(last.get('PRG_State', '—')):<12}")
        except Exception as e:
            console.failure(f"Analysis Failed: {ticker}", f"{type(e).__name__}: {e}")
            failed.append(ticker)
    # the session most names were read on: a holiday or a morning before the open snaps back to the last one. A name whose
    # own last bar is more than a week older is not trading (or Yahoo stopped serving it): its "today" would be weeks ago
    bar_date = max(set(seen), key=seen.count) if seen else None
    stale = [r["SimpleName"] for r in results if (bar_date - r["Bar_Date"]).days > 7]
    results = [r for r in results if (bar_date - r["Bar_Date"]).days <= 7]
    console.end_phase("SIGNAL SCREEN")
    console.summary("Run summary", {
        "Universe": universe, "Universe Index": selected_index, "Total Symbols": len(stock_list),
        "Data Success": len(data_dict), "Analyzed Stocks": len(results), "Warming Up": warming,
        "Failed Symbols": f"{len(failed)} ({', '.join(failed[:5])}{'…' if len(failed) > 5 else ''})" if failed else "0",
        "Analysis Date": analysis_date, "Status": "COMPLETE" if results else "FAILED",
    })
    st.session_state["screener_run_stats"] = {
        "total_in_universe": len(stock_list), "data_fetched": len(data_dict), "analyzed": len(results),
        "failed": len(failed), "warming_up": warming,
        "bar_date": bar_date, "stale": stale, "fixes": fixes, "forming": _still_forming(universe, bar_date),
    }
    _p(100 if (external_progress_slot is None or progress_offset + progress_scale >= 100) else 95,
       "Analysis Complete", f"{len(results)} symbols")
    if show_progress and external_progress_slot is None:
        progress_slot.empty()
    if not results:
        if not data_dict:
            ui_warning(f"**No market data retrieved** for {selected_index} as of {analysis_date}.")
        elif warming >= len(data_dict):
            ui_warning(f"**Every symbol is still warming up.** The ledger needs {sid.min_bars} daily bars "
                       f"before a name can signal, and none of the {len(data_dict)} symbols has that much "
                       f"history as of {analysis_date}.")
        else:
            ui_info(f"**Nothing to show** — {len(data_dict)} of {len(stock_list)} symbols had data for "
                    f"{analysis_date}, but none could be read. Try an adjacent trading date.")
        return pd.DataFrame(columns=list(dict.fromkeys(
            ["Symbol", "DisplayName", "SimpleName", "Price", "PctChange", "BUY_Today", "BUY_1d", "BUY_2d",
             "BUY_3d", "BUY_5d", "SELL_Today", "SELL_1d", "SELL_2d", "SELL_3d", "SELL_5d"]
            + list(eng.SNAPSHOT_COLUMNS) + list(eng.RANK_CONTRACT))))
    return eng.compute_ranking(pd.DataFrame(results), sid, study=study)


# ══════════════════════════════════════════════════════════════════════════════
# TIMESERIES — AGGREGATION + DASHBOARD RENDERER
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# CORRELATION MODE ENGINE
# ══════════════════════════════════════════════════════════════════════════════


# ══════════════════════════════════════════════════════════════════════════════
# CORRELATION MODE — HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

# ── Shared HTML-builder palette helpers ──────────────────────────────────────
# Used by every bespoke table below. Keep these in sync — changing one colour here
# propagates to every signal table.
#
# THE COLOUR LANGUAGE: GREEN AND RED ARE DIRECTION — a long event, a strong trend and a
# rising price are green; their opposites red. GOLD (the app's amber) means one thing: READ
# WITH CAUTION — a condition not yet met, a name still warming up. It never means up or down.
#
# THESE ARE FUNCTIONS, NOT CONSTANTS. A module-level colour binds once at import, when
# there is no session to read an appearance from — which is how a UI ends up with its
# chrome in one theme and its cells in the other. Every one resolves from
# ui.table_tokens() at render time instead. They are literals inside the iframe because
# an iframe cannot see the app's CSS variables; they are not literals in this module.


def _long_c() -> str:
    """Long / up / rich — green."""
    return ui.table_tokens()["emerald"]


def _short_c() -> str:
    """Short / down / cheap — red."""
    return ui.table_tokens()["rose"]


def _gold_c() -> str:
    """Read with caution. Never a direction."""
    return ui.table_tokens()["amber"]


def _neut_c() -> str:
    """No claim. The muted ink, not a colour."""
    return ui.table_tokens()["ink_tertiary"]


def _dim() -> str:
    """The 'nothing here' ink for an em-dash cell."""
    return ui.table_tokens()["ink_quaternary"]

# 'buy'/'sell' are the canonical side keys. 'long'/'short' are accepted so any
# lingering caller keeps working rather than silently getting the sell palette.
_BUY_SIDES = ('buy', 'long')


def _is_buy_side(side: str) -> bool:
    return str(side).lower() in _BUY_SIDES


def _side_palette(side: str) -> dict:
    """Side-keyed accents — long green ▲, short red ▼. Resolved per call."""
    t = ui.table_tokens()
    if _is_buy_side(side):
        return {"accent_light": t["emerald"], "border_color": t["border"],
                "header_bg": t["header_a"], "mark": "▲", "label": "LONG"}
    return {"accent_light": t["rose"], "border_color": t["border"],
            "header_bg": t["header_a"], "mark": "▼", "label": "SHORT"}


def _signed_color(value: float, pos: str = "", neg: str = "", dp: int = 2) -> str:
    """Green for a gain, red for a loss (or supplied overrides), and neutral for a value that shows as
    zero at ``dp`` places (every caller prints two): +0.004 printed "0.00" took the gain colour."""
    t = ui.table_tokens()
    if round(float(value), dp) == 0:
        return t["ink_tertiary"]
    return (pos or t["emerald"]) if value > 0 else (neg or t["rose"])


def _dash_cell() -> str:
    return f'<td class="numeric" style="color:{_dim()};">—</td>'


#: What each set's triangle means — the tooltip an event cell carries for the set that fired it.
_SET_TIPS = {
    ("P", 1): "P ▲ - a pull-back in a strong trend: the trend tape at 1 or more while the surprise column "
              "crossed below zero. NSE top 500, daily, over the equal-weight market: +0.77% (2007–16) and "
              "+0.40% (2017–26) in the 10-session hold, +1.49% and +0.88% in 21. About half its signals beat "
              "the market, and at 0.80% a round trip the 10-session edge does not cover the cost: "
              "context, not a trade.",
    ("L", -1): "L ▼ - lagging: the surprise column flipped negative below the midline, risk calm and not rising, "
               "the ladder and the trend down. NSE top 500, against the market: −0.42% / −0.25% in 10 sessions, "
               "−0.99% / −0.65% in 21 (2007–16 / 2017–26), but the names roughly held their price: lagging, "
               "not falling.",
}


def _parse_event(label) -> tuple:
    """'▲ P' -> (+1, 'P'); anything else -> (0, '')."""
    s = str(label or "").strip()
    if s[:1] in ("▲", "▼"):
        return (1 if s[:1] == "▲" else -1), s[1:].strip()
    return 0, ""


def _event_tip(side: int, tag: str, study=None) -> str:
    """Every fired set's meaning, each with its measured verdict on this universe."""
    out = []
    for k in [t for t in tag.split("·") if t]:
        tip = _SET_TIPS.get((k, side), k)
        if study is not None:
            v = study.verdict("buy" if side > 0 else "sell", k)[0]
            tip += f" Measured here: {v}."
        out.append(tip)
    return "\n".join(out)


def _sets_cell(tag: str, side: int, study=None, *, glyph: bool = True) -> str:
    """The set an event fired, as one badge — ▲ P or ▼ L — with its meaning and tested record on hover."""
    on = [t for t in str(tag or "").split("·") if t]
    if not on or side == 0:
        return f'<td class="numeric" style="color:{_dim()}; font-size:{ui.FS["xs"]};">—</td>'
    col = _long_c() if side > 0 else _short_c()
    label = f'{"▲" if side > 0 else "▼"} {" · ".join(on)}' if glyph else " · ".join(on)
    badge = (f'<span style="display:inline-block; padding:0 5px; border:1px solid {col}; border-radius:3px; '
             f'color:{col}; font-weight:700;">{html.escape(label)}</span>')
    return (f'<td class="numeric" style="white-space:nowrap; font-size:{ui.FS["2xs"]};" '
            f'title="{html.escape(_event_tip(side, "·".join(on), study))}">{badge}</td>')


def _event_cell(label, study=None) -> str:
    side, tag = _parse_event(label)
    return _sets_cell(tag, side, study)


def _state_cell(row, study=None) -> str:
    """PRG_State — the bar's standing across both sets."""
    s = str(row.get('PRG_State', '') or '')
    if s[:1] in ("▲", "▼"):
        return _event_cell(s, study)
    if s.startswith("READY"):
        up = "▲" in s
        tag = s.split()[-1]
        title = ("Set P is armed: the trend tape is at 1 or more and the surprise column is still at or above zero. "
                 "Its next crossing below zero fires P - a pull-back in a strong trend." if up else
                 "Set L is armed: risk calm and not rising, the ladder and the trend down, the column still at or above "
                 "zero. Its next flip down with the close below the midline fires L.")
        return (f'<td class="numeric" style="color:{_long_c() if up else _short_c()}; font-size:{ui.FS["2xs"]}; '
                f'white-space:nowrap;" title="{html.escape(title)}">ready {"▲" if up else "▼"} {html.escape(tag)}</td>')
    if s == "WARMING UP":
        title = "No risk forecast yet - the engine needs about a year of bars."
        return (f'<td class="numeric" style="color:{_gold_c()}; font-size:{ui.FS["2xs"]};" '
                f'title="{html.escape(title)}">{s.lower()}</td>')
    tt = row.get('LG_Trend')
    tt = float(tt) if tt is not None and pd.notna(tt) else float("nan")
    title = (f"Trend tape {tt:+.1f}" if np.isfinite(tt) else "Trend tape not read") + \
            (" - below 1, so P is not armed." if np.isfinite(tt) and tt < lg.STRONG else
             " - strong, P fires when the column next crosses below zero." if np.isfinite(tt) else ".")
    d = int(row.get('PRG_Decl', 0) or 0)
    if d:
        age = row.get('PRG_Decl_Age')
        age_t = f" {int(age)}b" if age is not None and pd.notna(age) else ""
        title = f"The last event was {'▲ P' if d > 0 else '▼ L'}{age_t} ago. " + title
        return (f'<td class="numeric" style="color:{_long_c() if d > 0 else _short_c()}; '
                f'font-size:{ui.FS["2xs"]};" title="{html.escape(title)}">'
                f'last {"▲" if d > 0 else "▼"} ·{age_t}</td>')
    return (f'<td class="numeric" style="color:{_dim()}; font-size:{ui.FS["2xs"]};" '
            f'title="{html.escape(title)}">—</td>')


def _hold_cell(age, horizon, direction) -> str:
    """Render the hold window as "day N/H" — how far into the declared horizon this event is."""
    try:
        a = float(age)
        h = int(horizon)
    except (TypeError, ValueError):
        return _dash_cell()
    if not np.isfinite(a) or h <= 0:
        return _dash_cell()
    n = int(a)
    d = int(direction or 0)
    col = _long_c() if d > 0 else _short_c() if d < 0 else _neut_c()
    if n > h:
        return (f'<td class="numeric" style="color:{_neut_c()}; font-size:{ui.FS["2xs"]};" '
                f'title="window expired — the declared horizon is {h} bars">expired</td>')
    frac = 1.0 - (n / max(h, 1))
    title = (f'day {n} of {h} in the hold window · {frac*100:.0f}% of the declared horizon left. '
             f'Entry was the open after the signal bar.')
    return (f'<td class="numeric" style="color:{col}; font-weight:600; font-size:{ui.FS["2xs"]};" '
            f'title="{html.escape(title)}">{n}/{h}</td>')


def _entry_status(row, offset: int, side: str = 'buy'):
    """Has price already run since the event fired — i.e. is the entry now late?

    Directional move from the fire bar to the snapshot bar, normalised by the symbol's
    own recent return volatility x sqrt(bars elapsed) so the bands are asset-agnostic
    (sigma units). Returns (label, color, title).
    """
    if offset == 0:
        return ('Now', _neut_c(), 'fresh — fired on the snapshot bar')
    closes = row.get('Close_Hist')
    if not isinstance(closes, (list, tuple)) or offset >= len(closes):
        return ('—', _dim(), '')
    fire_close, now_close = closes[offset], closes[0]
    if not (pd.notna(fire_close) and pd.notna(now_close) and float(fire_close) > 0):
        return ('—', _dim(), '')
    side_sign = 1.0 if _is_buy_side(side) else -1.0
    dm = (float(now_close) - float(fire_close)) / float(fire_close) * side_sign
    good = _long_c() if _is_buy_side(side) else _short_c()
    rv = row.get('RetVol20')
    scale = (float(rv) * (offset ** 0.5)) if (rv is not None and pd.notna(rv) and float(rv) > 0) else None
    if scale and scale > 0:
        sig = dm / scale
        title = f'{dm*100:+.1f}% since the fire bar, in the signal\'s direction ({sig:+.1f} sigma)'
        if sig <= -1.0: return ('Adverse', _neut_c(), title)
        if sig >= 1.5:  return ('Extended', _gold_c(), title)
        if sig >= 0.5:  return ('Running', good, title)
        return ('Open', good, title)
    title = f'{dm*100:+.1f}% since the fire bar, in the signal\'s direction'
    if dm <= -0.03: return ('Adverse', _neut_c(), title)
    if dm >= 0.06:  return ('Extended', _gold_c(), title)
    if dm >= 0.02:  return ('Running', good, title)
    return ('Open', good, title)


def _status_cell(status) -> str:
    """Render a (label, color, title) status tuple as a small table cell."""
    label, color, title = (status if isinstance(status, (tuple, list)) and len(status) == 3
                           else ('—', _dim(), ''))
    _t = html.escape(str(title)) if title else ''
    return (f'<td class="numeric" style="color:{color}; font-weight:700; font-size:{ui.FS["2xs"]};" '
            f'title="{_t}">{html.escape(str(label))}</td>')


#: Every column a bespoke table can carry, by KIND: where its content sits.
#:
#: The rule, the same in every table: words to the left (the name, the state, the grid
#: cell), numbers to the right, short codes centred (the A·B·C slots, the push glyph, a
#: regime word). The header takes its column's alignment, so a label always sits over its
#: data — SETS stood 90px from its own letters, PUSH's glyph sat right under a left header.
#:
#: Width: the tables filled their frame by `width:100%` alone, and the browser handed the
#: slack to columns in proportion to their longest content, so the Grid column carried
#: ~180px of blank. Now every data column is as wide as its content and one gutter (the
#: cells' 12px padding either side), and Symbol takes the slack: the data keeps one even
#: pitch however wide the frame, and nothing needs more room than it did.
_COLS = {
    "rank": "r", "symbol": "l", "pct": "r", "price": "r", "chg": "r", "corr": "r", "sets": "c",
    "state": "l", "grid": "l", "push": "c", "trace": "r", "c": "r", "v": "r", "evidence": "c",
    "hold": "r", "entry": "c", "regime": "c", "vol": "c", "column": "r", "vsmid": "r",
    "risk": "r", "ladder": "r", "trend": "r", "bardelta": "r", "absorp": "r", "zone": "c",
    "actual": "r", "expected": "r", "div": "r", "confluence": "r",
}
_FLEX_COL = "symbol"
_ALIGN = {"l": "left", "r": "right", "c": "center"}


def _cols_markup(cols) -> tuple:
    """`<colgroup>` and the alignment rules for a column list (kinds from _COLS)."""
    # width:1px on a nowrap column is "as wide as its content"; the one column without a
    # width (Symbol) is where the browser puts the slack.
    group = "".join("<col>" if k == _FLEX_COL else '<col style="width:1px">' for k in cols)
    css = "".join(f"table.cols tr > :is(th, td:not(.sect):not(.empty)):nth-child({i}) "
                  f"{{ text-align:{_ALIGN[_COLS[k]]} !important; }}"
                  for i, k in enumerate(cols, 1))
    # One body size: cells were 11px or 10px by renderer, so a row ran on two baselines.
    css += f"table.cols tbody td:not(.sect):not(.empty) {{ font-size:{ui.FS['xs']} !important; }}"
    return f"<colgroup>{group}</colgroup>", css


def _sect_row(ncols: int, color: str, label: str, meta: str = "") -> str:
    """A group row: what the group is, in the side's ink, then its tally, quieter."""
    m = (f'<span style="color:{_neut_c()}; font-weight:500;"> · {meta}</span>' if meta else "")
    return (f'<tr><td class="sect" colspan="{ncols}"><span style="color:{color};">{label}</span>'
            f'{m}</td></tr>')


_SIGNED = re.compile(r"(?<![\w.])-(?=[₹$€£]?\d)")
#: A printed zero carries no sign ("+0.00%" -> "0.00%"), as it takes no colour.
_ZERO_SIGN = re.compile(r"(?<![\w.])[+\u2212-](0(?:\.0+)?)(?![\d.])")


def _minus(markup: str) -> str:
    """Signed numbers in a table's text and tooltips take the typographic minus (U+2212), as in
    every family table; tags, styles and dates are left alone (a hyphen after a digit stays)."""
    markup = re.sub(r">([^<]+)<", lambda m: ">" + _ZERO_SIGN.sub(r"\1", _SIGNED.sub("\u2212", m.group(1))) + "<", markup)
    return re.sub(r'title="([^"]*)"', lambda m: 'title="' + _SIGNED.sub("\u2212", m.group(1)) + '"', markup)


def _html_doc(head_cells: str, rows: list, max_h: int, cols=None) -> str:
    """The iframe document every bespoke table uses — one shell, one set of tokens."""
    group, css = _cols_markup(cols) if cols else ("", "")
    head_cells, body = _minus(head_cells), _minus("".join(rows))
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>{ui.table_shell_css(max_height=max_h)}{css}</style>
    </head>
    <body>
    <div class="tt-scroll">
        <table{' class="cols"' if cols else ''}>
            {group}
            <thead><tr>{head_cells}</tr></thead>
            <tbody>{body}</tbody>
        </table>
    </div>
    </body>
    </html>
    """


def _th(label: str, title: str = "", numeric: bool = True, center: bool = False) -> str:
    cls = ' class="numeric"' if numeric and not center else ""
    sty = ' style="text-align:center;"' if center else ""
    t = f' title="{html.escape(title)}"' if title else ""
    return f"<th{cls}{sty}{t}>{html.escape(label)}</th>"


def _is_latest(analysis_date) -> bool:
    """Is the screen on the latest session, or looking back at a past date?"""
    try:
        return analysis_date >= _today_ist()
    except TypeError:
        return True


def _age_labels(timeframe: str, latest: bool = True) -> list:
    """Age buckets, worded for the date on screen: 'Today' only when it is today."""
    if timeframe == 'Weekly':
        return (["This Week", "1 Week Ago", "2 Weeks Ago", "3 Weeks Ago", "Within 5 Weeks"] if latest else
                ["That Week", "1 Week Before", "2 Weeks Before", "3 Weeks Before", "Within 5 Weeks"])
    return (["Today", "1 Day Ago", "2 Days Ago", "3 Days Ago", "Within 5 Days"] if latest else
            ["On the Date", "1 Session Before", "2 Sessions Before", "3 Sessions Before", "Within 5 Sessions"])


def _bucket_signals_by_age(results_df: pd.DataFrame, side: str = 'buy', timeframe: str = 'Daily',
                           latest: bool = True) -> tuple:
    """Bucket fired events by age (Today, 1d, 2d, 3d, within 5d) for the timeline.

    side: 'buy' (long events, BUY_* columns) or 'sell' (short events, SELL_*). Each cell
    holds the event's glyph at that age — ▲ / ▼ — or '—'; *_Tags_Hist says which sets fired it.

    A symbol appears in the NEWEST bucket it fired in and nowhere else, and each row carries the
    close of the bar that fired it (from its per-age history) and an entry-exhaustion read.
    """
    prefix = 'BUY' if _is_buy_side(side) else 'SELL'
    age_labels = _age_labels(timeframe, latest)
    buckets = {label: [] for label in age_labels}
    col_map = dict(zip(age_labels, [f"{prefix}_Today", f"{prefix}_1d", f"{prefix}_2d",
                                    f"{prefix}_3d", f"{prefix}_5d"]))
    seen = set()
    for _offset, age in enumerate(age_labels):
        col = col_map[age]
        if col not in results_df.columns:
            continue
        subset = results_df[(results_df[col].astype(str) != "—") & (~results_df['Symbol'].isin(seen))]
        for _, r in subset.iterrows():
            r = r.copy()
            # Walked newest-first with `seen` blocking re-listing, so a symbol reaching
            # the last bucket did NOT fire at offsets 0-3; the *_5d column holds the newest
            # glyph in the window, which is then offset 4's.
            tag = _tags_at(r, side, _offset) if _offset < 4 else next(
                (t for t in (_tags_at(r, side, o) for o in range(4, -1, -1)) if t), "")

            def _at(hist_col, fallback_col):
                v = r.get(hist_col)
                if isinstance(v, (list, tuple)) and _offset < len(v):
                    x = v[_offset]
                    if pd.notna(x) and np.isfinite(float(x)):
                        return x
                return r.get(fallback_col, float('nan'))

            r['_tags'] = tag
            r['_event'] = eng.event_label(1 if _is_buy_side(side) else -1, tag)
            r['_fire_close'] = _at('Close_Hist', 'Price')
            r['_age_offset'] = _offset
            r['_entry'] = _entry_status(r, _offset, side)
            buckets[age].append(r)
            seen.add(r['Symbol'])

    stats = {}
    for age, rows in buckets.items():
        since = [float(r['Price']) / float(r['_fire_close']) * 100 - 100 for r in rows
                 if pd.notna(r.get('_fire_close')) and float(r['_fire_close'] or 0) > 0]
        stats[age] = {
            'count': len(rows),
            'avg_since': float(np.mean(since)) if since else float('nan'),
            'rows': rows,
        }
    n_all = sum(s['count'] for s in stats.values())
    trend = f"{n_all} {'▲' if _is_buy_side(side) else '▼'} in the last 5 bars"
    trend_color = _side_palette(side)["accent_light"] if n_all else _neut_c()
    return buckets, stats, trend, trend_color


def _build_signal_table_html(stats: dict, side: str = 'buy', timeframe: str = 'Daily', study=None,
                             latest: bool = True) -> str:
    """The age-grouped table of fired events: each name once, at its newest event."""
    _pal = _side_palette(side)
    _NCOLS = 9
    rows = []
    for age in _age_labels(timeframe, latest):
        if stats[age]['count'] == 0:
            continue
        s = stats[age]
        _since = "" if not np.isfinite(s['avg_since']) else f" · avg since fired {s['avg_since']:+.1f}%"
        rows.append(_sect_row(_NCOLS, _pal["accent_light"],
                              f"{_pal['mark']} {age} · {s['count']} name{'s' if s['count'] != 1 else ''}", _since.lstrip(" ·")))
        for row in s['rows']:
            symbol = html.escape(str(row.get('DisplayName', row.get('Symbol', ''))))
            price = float(row.get('Price', 0) or 0)
            pct_change = float(row.get('PctChange', 0) or 0)
            fc = row.get('_fire_close')
            since = (price / float(fc) - 1) * 100 if fc is not None and pd.notna(fc) and float(fc) > 0 else float('nan')
            since_td = (f'<td class="numeric" style="color:{_signed_color(since)}; font-weight:600;" '
                        f'title="close at the event bar {float(fc):,.2f}">{since:+.2f}%</td>'
                        if np.isfinite(since) else _dash_cell())
            rows.append(f"""
            <tr>
                <td class="symbol">{symbol}</td>
                <td class="numeric currency">{price:,.2f}</td>
                <td class="numeric" style="color: {_signed_color(pct_change)}; font-weight: 600;">{pct_change:+.2f}%</td>
                {_event_cell(row.get('_event'), study)}
                {_trend_cell(row.get('LG_Trend'))}
                {_column_cell(row.get('LG_U'))}
                {since_td}
                {_hold_cell(row.get('PRG_Hold_Age'), row.get('PRG_Horizon', eng.HORIZON), row.get('PRG_Hold_Dir'))}
                {_status_cell(row.get('_entry', ('—', _dim(), '')))}
            </tr>""")
    if not rows:
        rows.append(f'<tr><td class="empty" colspan="{_NCOLS}">— no {_pal["label"]} events in the last 5 bars —</td></tr>')
    head = (_th("Symbol", numeric=False) + _th("Price") + _th("% Change")
            + _th("Set", "The set that fired this event — P a pull-back in a strong trend (▲) · L a name lagging its "
                         "peers (▼). Hover for what it means and its measured verdict on this universe.", numeric=False)
            + _th("Trend", "The trend tape: the 3-, 6- and 12-month move in units of the name's own risk. P needs "
                           "it at 1 or more; L below 0.")
            + _th("Column", "The surprise column now: the 10-bar move over its forecast, in σ. Both sets fire on "
                            "its crossing below zero.")
            + _th("Since fired", "The price now against the close of the bar that fired the event.")
            + _th("Hold", "Bars into the 10-bar hold window (entry was the open after the event bar)")
            + _th("Entry", "Has price already run in the event's direction since it fired (σ units)?"))
    return _html_doc(head, rows, 760, cols=("symbol", "price", "chg", "sets", "trend", "column", "chg", "hold", "entry"))


def _trend_cell(v) -> str:
    """The trend tape: emerald at P's strong level (≥ 1), rose below zero, neutral between."""
    try:
        t = float(v)
    except (TypeError, ValueError):
        return _dash_cell()
    if not np.isfinite(t):
        return _dash_cell()
    col = _long_c() if t >= lg.STRONG else _short_c() if t < 0 else _neut_c()
    return f'<td class="numeric" style="color:{col}; font-weight:600;">{t:+.2f}</td>'


def _column_cell(v) -> str:
    """The surprise column, in σ."""
    try:
        u = float(v)
    except (TypeError, ValueError):
        return _dash_cell()
    if not np.isfinite(u):
        return _dash_cell()
    return f'<td class="numeric" style="color:{_signed_color(u)};">{u:+.2f}σ</td>'


def _build_watch_table_html(df: pd.DataFrame, side: str = 'buy', study=None) -> str:
    """The watchlist for one side: names armed for its set - P on the ▲ side, L on the ▼ side.

    Read across a row as 'how far from firing': the column (the surprise, in σ — both sets fire on
    its crossing below zero), then the readings the set needs: for P only the trend tape (≥ 1); for
    L the close below the midline, calm risk, and the ladder and the trend down.
    """
    _MAXH = 620
    _NCOLS = 10
    buy = _is_buy_side(side)
    rows = []
    if df.empty:
        rows.append(f'<tr><td class="empty" colspan="{_NCOLS}">Nothing on this side\'s watch</td></tr>')
    for _, row in df.iterrows():
        symbol = html.escape(str(row.get('DisplayName', row.get('Symbol', ''))))
        price = float(row.get('Price', 0) or 0)
        pct_change = float(row.get('PctChange', 0) or 0)
        u = pd.to_numeric(row.get('LG_U'), errors='coerce')
        mid = pd.to_numeric(row.get('LG_Mid'), errors='coerce')
        prk = pd.to_numeric(row.get('LG_Risk_Rank'), errors='coerce')
        lad = pd.to_numeric(row.get('LG_Ladder'), errors='coerce')
        trd = pd.to_numeric(row.get('LG_Trend'), errors='coerce')
        if pd.notna(u):
            armed = u >= 0                                 # both sets fire on the crossing below zero
            u_col = _neut_c() if armed else _dim()
            u_tip = (f"the surprise is {u:+.2f}σ; the trigger is its crossing below zero"
                     + ("" if armed else " — it is already below, so it must cross back up and down again"))
            u_td = (f'<td class="numeric" style="color:{u_col}; font-weight:600;" title="{html.escape(u_tip)}">'
                    f'{u:+.2f}σ</td>')
        else:
            u_td = _dash_cell()
        if pd.notna(mid) and mid > 0 and price > 0 and not buy:        # only L needs the midline
            dm = (price / mid - 1) * 100
            ok = dm < 0
            m_td = (f'<td class="numeric" style="color:{(_long_c() if buy else _short_c()) if ok else _neut_c()}; '
                    f'font-weight:600;" title="close {"above" if dm > 0 else "below"} the midline by {abs(dm):.2f}% — '
                    f'{"on" if ok else "not yet on"} the side the event needs">{dm:+.2f}%</td>')
        else:
            m_td = _dash_cell()
        r_td = (f'<td class="numeric" style="color:{_long_c() if prk < 100 / 3 else _gold_c()};" '
                f'title="risk\'s rank in its last 500 bars — calm is below 33 (set L needs it)">{prk:.0f}</td>'
                if pd.notna(prk) and not buy else _dash_cell())
        lad_wrong = pd.notna(lad) and lad >= 0
        l_td = (f'<td class="numeric" style="color:{_gold_c() if lad_wrong else _signed_color(lad)};" '
                f'title="the stretch ladder\'s lean — the mean surprise across four horizons as a share of its band'
                f'{" · not yet leaning down, as set L needs" if lad_wrong else ""}">{lad:+.2f}</td>'
                if pd.notna(lad) and not buy else _dash_cell())
        t_ok = pd.notna(trd) and ((trd >= lg.STRONG) if buy else (trd < 0))
        t_td = (f'<td class="numeric" style="color:{_signed_color(trd) if t_ok else _gold_c()}; font-weight:600;" '
                f'title="the trend tape in σ over 63 / 126 / 252 bars — set ' + ('P needs it at 1 or more' if buy else 'L needs it below 0')
                + f'">{trd:+.2f}</td>' if pd.notna(trd) else _dash_cell())
        rows.append(f"""
        <tr>
            <td class="symbol">{symbol}</td>
            <td class="numeric currency">{price:,.2f}</td>
            <td class="numeric" style="color: {_signed_color(pct_change)}; font-weight: 600;">{pct_change:+.2f}%</td>
            {_state_cell(row, study)}
            {u_td}{m_td}{r_td}{l_td}{t_td}
            {_hold_cell(row.get('PRG_Hold_Age'), row.get('PRG_Horizon', eng.HORIZON), row.get('PRG_Hold_Dir'))}
        </tr>""")
    head = (_th("Symbol", numeric=False) + _th("Price") + _th("% Change")
            + _th("Watch", "ready ▲ P: the trend tape at 1 or more, the column at or above zero — its next crossing "
                           "below zero fires P. ready ▼ L: risk calm and not rising, the ladder and the trend down, "
                           "the column at or above zero — its next flip down below the midline fires L.")
            + _th("Column", "The surprise column, in σ. Both sets fire on its crossing below zero. Bright: at or "
                            "above zero, the trigger is the next thing that can happen. Dim: already below — it "
                            "must cross back up first.")
            + _th("vs Mid", "Close against the midline (the middle of the landing band). Set L needs it below on "
                            "the trigger bar; set P does not read it.")
            + _th("Risk", "Risk's rank in its last 500 bars, 0-100. Calm (green) is the bottom third. Set L only.")
            + _th("Ladder", "The stretch ladder's lean — the outer trend tape. Set L needs it below zero. Set L only.")
            + _th("Trend", "The trend tape in σ. Set P needs it at 1 or more; set L below 0. Gold: not there.")
            + _th("Hold", "Bars into the hold window of the latest event, of either set"))
    return _html_doc(head, rows, _MAXH, cols=("symbol", "price", "chg", "state", "column", "vsmid", "risk",
                                              "ladder", "trend", "hold"))


#: The watch groups, with what each measured on the NSE's 500 most liquid stocks, daily, 2007-26
#: (v11; studies/v23_signals): the share firing its set on the next bar and within 10 bars. Names
#: not ready: ~0.0–0.3% on the next bar, ~4–5% within 10.
_WATCH_GROUPS = (
    ("Ready · P ▲ pull-back", "the trend tape at 1 or more, the column at or above zero", "~10% next bar · ~57% in 10"),
    ("Ready · L ▼ lagging", "risk calm and not rising, the ladder and the trend down, the column at or above zero",
     "~24% next bar · ~62% in 10"),
)


def _watch_frame(results_df: pd.DataFrame, side: str) -> pd.DataFrame:
    """One side's watch: the names armed for its set (P on the ▲ side, L on the ▼) — nearest the trigger first.

    Every ready name is ARMED: its column is at or above zero, so the next crossing below zero is the
    trigger (ledger.py). The 'Column' value is then the distance to it.
    """
    if results_df is None or results_df.empty:
        return results_df
    sg = 1 if _is_buy_side(side) else -1
    rb = pd.to_numeric(results_df.get('PRG_Ready', 0), errors='coerce').fillna(0) * sg > 0
    w = results_df[rb].copy()
    w['_dist'] = pd.to_numeric(w.get('LG_U'), errors='coerce').abs()
    return w.sort_values(['_dist'], na_position='last')


# ══════════════════════════════════════════════════════════════════════════════
# CORRELATION MODE — RESULTS RENDERER
# ══════════════════════════════════════════════════════════════════════════════


_SIGNAL_TYPE_REFERENCE = [
    ("P ▲ · Pull-back", "emerald",
     "Fires when the trend tape — the 3-, 6- and 12-month move in units of the name's own risk — is at 1 or "
     "more and the surprise column (the 10-bar move against its forecast) crosses below zero: a strong "
     "stock on a short dip. On the NSE top 500, daily, it beat the equal-weight market by +0.77% (2007–16) "
     "and +0.40% (2017–26) over the 10-session hold, t 4.4 and 3.1, and by +1.49% and +0.88% over 21 "
     "sessions, t 5.0 and 3.7. One signal is close to a coin flip: about half beat the market, the median "
     "by −0.12%. At 0.80% a round trip (the Ranked Book's cost) the 10-session edge does not "
     "cover the cost, and the 21-session one about covers it: context, not a trade. Strong-trend names with "
     "top-fifth momentum did better, but as well on days with no P — that edge is the "
     "Ranked Book's. The same mark Anumaan draws from v2.8."),
    ("L ▼ · Lagging", "rose",
     "Fires when the surprise column flips negative with the close below the midline, risk calm (the "
     "bottom third of its 500-bar range) and not rising, and the stretch ladder and the trend tape both "
     "down. Same stocks: −0.42% (2007–16) and −0.25% (2017–26) against the market over 10 sessions, "
     "t −2.9 and −1.9 (the later one is weak), and −0.99% and −0.65% over 21, t −4.0 and −3.3 — but the names roughly held their "
     "price: a name lagging its peers, not one about to fall."),
    ("Edge Study · tested on your universe", "amber",
     "Every run tests both sets on the universe on screen: about 15 years of events, each measured "
     "against the same-day average of the other names, scaled by its volatility, intervals from a block "
     "bootstrap over dates, judged on the final 40% held out. Nothing is tuned to your data, and a weak "
     "verdict is reported, never applied: the sets still fire."),
    ("Retired in v11 · no edge", "violet",
     "v10's set A (entering a state the name's own record had proven: too rare to judge — on the NSE top "
     "500 it never fired before 2017), set B on both sides (a column flip in calm risk: no edge in either "
     "decade) and set C ▲ (B with the trend up: weaker than P in both decades)."),
]


def _live_stamp() -> tuple:
    """Changes when the nightly job adds to the live record, so the cached read below refreshes with it."""
    root = FW.DATA / "live"
    return tuple(len(list((root / k).glob("**/*.parquet"))) for k in ("signals", "outcomes"))


@st.cache_data(ttl=3600, show_spinner=False)
def _live_record_cached(stamp: tuple) -> dict:
    return FW.live_record()


def _live_verdicts() -> dict:
    try:
        lr = _live_record_cached(_live_stamp())
    except Exception as e:                  # the record is context; a read failure never blocks the screen
        usage.event("source", "failed", "live record", once=True, why=f"{type(e).__name__}: {e}", instead="the screen without it")
        return {}
    last = lr.get("last_review") or {}
    return {s: v["verdict"] for s, v in last.get("sets", {}).items() if v["verdict"] != "no conclusion"}


def _signed_pct(x, nd=2) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:+.{nd}f}%".replace("-", "−")


def _render_live_record() -> None:
    """The live record of P ▲ and L ▼ (forward.py, studies/v31_forward): logged nightly from 22 Dec 2026 on the NSE
    top 500, read at fixed reviews and never in between."""
    try:
        lr = _live_record_cached(_live_stamp())
    except Exception as exc:
        usage.event("source", "failed", "live record", once=True, why=f"{type(exc).__name__}: {exc}", instead="a line saying so")
        st.caption(f"Live record unavailable: {type(exc).__name__}")
        return
    nxt = lr["next_review"]
    ui.render_section_header(
        "Live Record",
        f"Every P ▲ and L ▼ on the NSE top 500 since {FW.LIVE_FROM:%d %b %Y}, logged nightly · "
        + (f"no conclusion before the review of Feb {nxt}" if nxt else "every review has been read"),
        icon="activity", accent="emerald")
    run = lr["running"].set_index(["set", "h"])
    items = []
    for s in ("P", "L"):
        for h in FW.HS:
            x = run.loc[(s, h)]
            tested = f"tested 2017–26: {_signed_pct(x['tested'])}"
            if not x["events"]:
                items.append(dict(label=f"{FW.SET_NAMES[s]} · {h} sessions", value="—",
                                  subtext=f"no {h}-session window has ended yet · {tested}"))
                continue
            good = (x["mean"] > 0) if s == "P" else (x["mean"] < 0)
            t = "t —" if not np.isfinite(x["t"]) else f"t {x['t']:.2f}".replace("-", "−")
            items.append(dict(label=f"{FW.SET_NAMES[s]} · {h} sessions", value=_signed_pct(x["mean"]),
                              color_class="success" if good else "danger",
                              subtext=f"{t} · {int(x['events'])} events on {int(x['dates'])} dates · "
                                      f"{x['beat']:.0%} beat the market · {tested}"))
    ui.render_kpi_strip(items, max_cols=4, key="kpi-live-record")
    sig = FW.load_signals()
    a, b = st.columns([1.1, 1])
    with a:
        if not len(sig):
            st.caption("Nothing logged yet. The nightly job computes each session's P ▲ and L ▼ after NSE's files are out.")
        else:
            out = FW.load_outcomes()
            ex = {h: out[out["h"] == h].set_index(["date", "id"])["ex"] for h in FW.HS}
            v = sig.sort_values(["date", "set", "symbol"], ascending=[False, True, True]).head(200)
            key = list(zip(v["date"], v["id"]))
            view = pd.DataFrame({"Date": v["date"].dt.strftime("%d %b %Y"), "Symbol": v["symbol"],
                                 "Set": v["set"].map(FW.SET_NAMES), "Close": v["close"].round(2)})
            for h in FW.HS:
                view[f"{h} sessions"] = [_signed_pct(ex[h].get(k_, np.nan)) for k_ in key]
            ui.render_table_panel(view, key="live-record", title="Events",
                                  context=f"{lr['events']} on {lr['sessions']} sessions · excess over the equal-weight "
                                          "top 500 from the next close, filled in as each window ends",
                                  label_col="Symbol", show_index=False, max_height=480,
                                  sign_color_cols={f"{h} sessions" for h in FW.HS})
    with b:
        last = lr["last_review"]
        said = ""
        if last:
            said = (f"<b>Review of {last['at']:%d %b %Y}:</b> "
                    + "; ".join(f"{FW.SET_NAMES[s]} {v['verdict']}" for s, v in last["sets"].items()) + ".<br><br>")
        ui.render_interpretation_card(
            "How it is read",
            said +
            "<b>Logged, not tuned.</b> Each session's signals are computed on the 1,665 calendar days of NSE closes "
            "up to it, the depth the screen fetches, and stored once; each outcome is written when its window ends."
            "<br><br><b>Read at fixed reviews:</b> the first NSE session of February, 2028 to 2032. A set whose "
            "10-session mean sits on the wrong side of zero with a t beyond 2 is marked <i>not holding live</i>; "
            "from 2030, one that falls short of its tested mean with a t of 2 is marked <i>weaker live than tested</i>. "
            "No rule changes because of it; a study is opened.<br><br>"
            "<b>L depends on its history:</b> its bands are learned over every bar it sees, so at this depth it agrees "
            "with the tested full-history L on about 88–90% of events (P on all).",
            color="neutral")


def _render_system_data_tab(results_df, analysis_date, universe=None, selected_index=None,
                            sid=None, study=None):
    """System Data tab — exports, raw frame, the signal reference and the Edge Study."""
    if sid is None:
        sid = _active_engine_settings()
    ui.render_section_header(
        "System Data",
        "Exports, every name, the definitions and the Edge Study",
        icon="database", accent="cyan",
    )

    # ── Downloads — split on the FIRED events, not on the sign of a level ──
    _side = results_df['Side'] if 'Side' in results_df.columns else None
    buy_df = results_df[_side == 'Buy'] if _side is not None else results_df.iloc[0:0]
    sell_df = results_df[_side == 'Sell'] if _side is not None else results_df.iloc[0:0]

    _visit = st.session_state.get("_usage_id", "")

    def _file(frame, what: str) -> bytes:
        """Built when its button is pressed: three workbooks used to be made on every run of the page."""
        console.event("export", "ok", what, session=_visit, page="Signal Screen", rows=len(frame))
        return to_excel(frame)

    with ui.panel("sysdata-exports", context=f"Exports · {len(results_df)} symbols · Excel"):
        foot = ui.panel_foot("sysdata-exports", "Every computed column, and a Legend sheet defining each one.")
    with foot:
        st.download_button(
            "Full report (Excel)",
            data=lambda: _file(results_df, "full report as Excel"),
            file_name=build_download_filename("snapshot", universe=universe,
                                              selected_index=selected_index,
                                              dates=analysis_date, ext="xlsx"),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="sysdata_dl_full", on_click="ignore",
            help=(f"All {len(results_df)} symbols with every computed column, and a Legend "
                  "sheet defining each one."),
        )
        st.download_button(
            "Pull-backs (Excel)",
            data=lambda: _file(buy_df, "pull-backs as Excel"),
            file_name=build_download_filename("long", universe=universe,
                                              selected_index=selected_index,
                                              dates=analysis_date, ext="xlsx"),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="sysdata_dl_buy", on_click="ignore", disabled=len(buy_df) == 0,
            help=f"{len(buy_df)} symbols firing P ▲ on this bar.",
        )
        st.download_button(
            "Laggards (Excel)",
            data=lambda: _file(sell_df, "laggards as Excel"),
            file_name=build_download_filename("short", universe=universe,
                                              selected_index=selected_index,
                                              dates=analysis_date, ext="xlsx"),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="sysdata_dl_sell", on_click="ignore", disabled=len(sell_df) == 0,
            help=f"{len(sell_df)} symbols firing L ▼ on this bar.",
        )

    # ── The full frame ────────────────────────────────────────────────────
    ui.render_section_header("Every Name", f"{len(results_df)} symbols · events first, then by the trend tape",
                             icon="list", accent="emerald")
    cols = ["DisplayName", "Price", "PctChange", "Side", "Signal_Kind", "PRG_State", "LG_Trend", "LG_U",
            "LG_Ladder", "LG_Risk_Rank", "PRG_Hold_Age", "Signal_Reason"]
    if "% Chng Since" in results_df.columns and results_df["% Chng Since"].notna().any():
        cols.insert(3, "% Chng Since")
    cols = [c for c in cols if c in results_df.columns]
    display_frame = results_df[cols].rename(columns={
        "DisplayName": "Symbol", "PctChange": "% Change", "Signal_Kind": "Set", "PRG_State": "State",
        "LG_Trend": "Trend", "LG_U": "Column", "LG_Ladder": "Ladder", "LG_Risk_Rank": "Risk rank",
        "PRG_Hold_Age": "Hold age", "Signal_Reason": "Read"})
    ui.render_table_panel(
        display_frame, key="sysdata-frame", context=f"{len(display_frame)} symbols",
        show_index=False, label_col="Symbol", max_height=560,
        col_precision={"% Change": 2, "Trend": 2, "Column": 2, "Ladder": 2, "Risk rank": 0, "Hold age": 0},
        sign_color_cols={"% Change", "Trend", "Column", "Ladder"},
        footer=_glossary({
            "Set / State": "The set that fired on this bar (P or L), and each name's standing: an event, "
                           "READY ▲ P, READY ▼ L, WARMING UP or WAITING.",
            "Trend": "The trend tape: the 3-, 6- and 12-month move in units of the name's own risk. P needs "
                     "it at 1 or more, L below 0.",
            "Column": "The surprise column: the 10-bar move over the forecast made 10 bars ago, in σ. Both "
                      "sets fire on its crossing below zero.",
            "Ladder": "The stretch ladder's lean: the surprise at four horizons as a share of each band. L "
                      "needs it below zero.",
            "Risk rank": "Risk's rank in its last 500 bars, 0-100. L needs it below 33 (calm).",
        }),
    )

    # ── Run configuration ─────────────────────────────────────────────────
    ui.render_section_header("Run Configuration", "The settings this frame was computed under",
                             icon="cpu", accent="violet")
    ui.render_kv_table({
        "Universe": f"{universe or '—'}" + (f" · {selected_index}" if selected_index else ""),
        "Analysis date": f"{pd.Timestamp(analysis_date):%d %b %Y}" if analysis_date else "—",
        "Bars": "daily",
        "Signal sets": "P ▲ · L ▼ — both fire, each measured apart",
        "Hold horizon": f"{sid.horizon} bars",
        "Round-trip cost": f"{sid.cost_bps:g} bps",
        "Instrument class": sid.iclass,
    }, header_left="Setting", header_right="Value")

    # ── Signal Reference ──────────────────────────────────────────────────
    ui.render_section_header(
        "Signal Reference",
        "The two sets, how they are tested, and what was retired",
        icon="info", accent="amber",
    )
    ref_cols = st.columns(2)
    for i, (title, accent_key, body) in enumerate(_SIGNAL_TYPE_REFERENCE):
        with ref_cols[i % 2]:
            with ui.panel(f"sigref-{accent_key}-{_slug(title)[:24]}", title):
                st.markdown(f'<div class="panel-copy">{body}</div>', unsafe_allow_html=True)

    # ── Live Record ───────────────────────────────────────────────────────
    _render_live_record()

    # ── Edge Study ────────────────────────────────────────────────────────
    _render_edge_study_panel(sid, study)


def _event_frames(results_df) -> tuple:
    """The Signals tab's two lists: every long / short event of the last 5 bars, by priority."""
    buys = results_df[results_df['BUY_5d'].astype(str) != "—"].copy().sort_values(
        'Priority_Long', ascending=False, na_position='last')
    sells = results_df[results_df['SELL_5d'].astype(str) != "—"].copy().sort_values(
        'Priority_Short', ascending=False, na_position='last')
    return buys, sells


def _render_signals_tab(results_df, study, timeframe, n_analyzed, n_universe, date_str, mv_label,
                        selected_index, analysis_date, n_warming, sid) -> None:
    """Signals — both sets at once: the board, then every event of the last 5 bars by age.

    The board is read across (what each set fired, what is about to fire, what this universe
    measured for it); the tables are read down (each name once, at its newest event, its sets
    lit). A trader never has to choose a set to see what the others did.
    """
    latest = _is_latest(analysis_date)
    weekly = timeframe == 'Weekly'
    if latest:
        title = "This Week's Signals" if weekly else "Today's Signals"
        when = 'this week' if weekly else 'today'
    else:
        title = f"Signals · {'week of ' if weekly else ''}{date_str}"
        when = 'that week' if weekly else 'on the date'
    span = "weeks" if weekly else "sessions"
    ui.render_section_header(
        title, f"{n_analyzed} / {n_universe} symbols · events from the last 5 {span}",
        icon="zap", accent="amber",
    )
    ui.render_set_board(_set_board_cards(results_df, study, when=when))

    buys_df, sells_df = _event_frames(results_df)
    if buys_df.empty and sells_df.empty:
        ui.render_empty_state(
            "No events",
            f"No set fired a ▲ or ▼ in the last 5 {span}. Set P needs a strong trend to pull back, and "
            "set L stays quiet while risk is elevated. The Watchlist shows who is closest to firing.")
    else:
        _age_order = _age_labels(timeframe, latest)
        buy_tab, sell_tab = st.tabs([f"▲ Pull-backs · {len(buys_df)}", f"▼ Laggards · {len(sells_df)}"])

        def _render_age_table(df_, side_key):
            _, _stats, _trend, _tcol = _bucket_signals_by_age(df_, side=side_key, timeframe=timeframe, latest=latest)
            _html = _build_signal_table_html(_stats, side=side_key, timeframe=timeframe, study=study, latest=latest)
            _g = sum(1 for a in _age_order if _stats[a]['count'] > 0)
            _r = sum(_stats[a]['count'] for a in _age_order)
            st.components.v1.html(_html, height=ui.table_iframe_height(_r, extra_rows=_g * 2, max_height=760),
                                  scrolling=True)

        _how = (f"Each name once, at its newest event; hover the set for its tested record. Entry is the next open; "
                f"the hold is {sid.horizon} bars.")
        for tab, df_, key_ in ((buy_tab, buys_df, 'buy'), (sell_tab, sells_df, 'sell')):
            with tab:
                st.markdown(f'<div style="font-family:var(--data); font-size:var(--fs-xs); '
                            f'color:var(--ink-tertiary); padding:0.2rem 0 0.5rem 0;">{html.escape(_how)}</div>',
                            unsafe_allow_html=True)
                if df_.empty:
                    ui.render_empty_state("No events", f"No {'pull-backs' if key_ == 'buy' else 'laggards'} "
                                                       f"in the last 5 {span}.")
                else:
                    _render_age_table(df_, key_)


def _render_watch_tab(results_df, study, timeframe, key: str = "watch") -> None:
    """Watchlist — the names armed for set P (▲) and set L (▼), one crossing from firing."""
    wl, ws = _watch_frame(results_df, 'buy'), _watch_frame(results_df, 'sell')
    ui.render_section_header(
        "Watchlist",
        "Names armed for set P or set L — one crossing below zero from firing",
        icon="eye", accent="violet",
    )
    kpis = []
    for w, (name, what, measured), tone in ((wl, _WATCH_GROUPS[0], "success"), (ws, _WATCH_GROUPS[1], "danger")):
        kpis.append({"label": name, "value": str(len(w)), "subtext": measured,
                     "color_class": tone if len(w) else "neutral", "tooltip": what})
    ui.render_kpi_strip(kpis, max_cols=2, key=f"{key}-strip")
    ui.render_note("Each card shows how often names in that group fired their set on the NSE top 500 — on the "
                   "next bar, and within 10 (names not ready: ~0.0–0.3% and ~4–5%). A watch is a heads-up, not an entry.")
    for w, side_key, label in ((wl, 'buy', "▲ Ready for P"), (ws, 'sell', "▼ Ready for L")):
        _p = _side_palette(side_key)
        st.markdown(f'<p style="font-family:var(--data); font-size:var(--fs-2xs); font-weight:600; '
                    f'text-transform:uppercase; letter-spacing:0.1em; color:{_p["accent_light"]}; '
                    f'margin:0.6rem 0 0.4rem 0;">{label} · {len(w)}</p>', unsafe_allow_html=True)
        st.components.v1.html(_build_watch_table_html(w, side=side_key, study=study),
                              height=ui.table_iframe_height(len(w), max_height=620), scrolling=True)


def main():
    """The app: the rail, then the mode's page. The Ranked Book loads itself; the signal screen runs on
    the rail's button (the Edge Study first, then the screen) and re-renders from session state."""
    is_first_render = not st.session_state.get("_first_render_done")
    # Entrance animations play once, not on every rerun. The slot is written on every run, the first
    # one too, so the page keeps one shape: an element that appeared only from the second run would
    # shift everything below it, and the tab bars would rebuild on their first tab.
    st.markdown("<style></style>" if is_first_render else
                "<style>.metric-card, .system-card, .system-spec { animation: none !important; }</style>",
                unsafe_allow_html=True)
    st.session_state["_first_render_done"] = True
    capture_library_output()
    console.banner("Sanket", VERSION, "Ranked book · signals", {"Signals": eng.TRIGGER_PROSE})
    usage.begin()
    usage.view(mode=MODE_LABEL.get(st.session_state.get("sb_mode"), st.session_state.get("sb_mode")), theme=theme_choice())

    sbs = render_sidebar()
    mode = sbs.mode

    with usage.drawing("Ranked Book" if mode == RV.MODE else "Signal Screen"):
        _draw(sbs)


def _draw(sbs: SidebarState) -> None:
    mode, universe, selected_index, analysis_date, sid = sbs.mode, sbs.universe, sbs.selected_index, \
        sbs.analysis_date, sbs.sid

    # ── The Ranked Book: its own data and record; it loads on open ──
    if mode == RV.MODE:
        # Served from the hour's build when there is one; otherwise built here, on the family's
        # progress card, and traced in the console like any run (a first open is a run too).
        _L = RV.cached(force=bool(sbs.run_clicked))
        if _L is None:
            console.header("Sanket · Ranked book", VERSION)
            console.main_header("Run inputs", {"Universe": "NSE top 500", "Book": "20 names, monthly",
                                               "Trigger": "Refresh book" if sbs.run_clicked else "opened"})
            _slot, _t0 = st.empty(), time.perf_counter()
            try:
                _L = RV.compute(progress=lambda pct, label, sub="": progress_bar(_slot, pct, label, sub))
            except Exception as e:
                _slot.empty()
                usage.event("run", "failed", "ranked book", since=_t0, why=f"{type(e).__name__}: {e}")
                console.end_run("FAILED")     # the run closes in the terminal; the page shows the error
                raise
            _bk = _L["engine"].books()
            console.item("NSE data", f"bundle to {_L['bundle_last']:%d %b %Y} · {_L['fetched']} session(s) "
                                     f"fetched · latest {_L['last_session']:%d %b %Y}")
            console.item("Book", f"ranked {_bk[-1]['sig']:%d %b %Y}" if _bk else "no month ranked yet")
            if _L.get("fetch_error"):
                usage.event("source", "failed", "NSE sessions", why=_L["fetch_error"],
                            instead=f"the bundle to {_L['bundle_last']:%d %b %Y}")
            usage.event("run", "ok", "ranked book", since=_t0, by="refresh" if sbs.run_clicked else "opened",
                        to=f"{_L['last_session']:%d %b %Y}", ranked=f"{_bk[-1]['sig']:%d %b %Y}" if _bk else None)
            console.end_run(None)          # a fetch failure is a counted warning; the bundle still ranks
            _slot.empty()
        st.session_state["active_universe"], st.session_state["active_timeframe"] = "NSE top 500", "Daily"
        RV.command_bar(_L)
        ui.render_notice_rail(RV.notices(_L))
        RV.render(_L)
        render_footer()
        return

    # ── The signal screen ──
    if sbs.run_clicked:
        st.session_state["results_df"] = None
        st.session_state["run_error"] = None
        console.header("Sanket · Signal screen", VERSION)
        console.main_header("Run inputs", {"Universe": universe, "Index": selected_index, "Date": analysis_date})
        # The Edge Study first: every verdict on the page reads from it. It reuses a same-day
        # measurement, re-measures once the date rolls, and never blocks the screen if it fails.
        _slot, _t0 = st.empty(), time.perf_counter()
        _had = _edge_cache_get(_edge_key(universe, selected_index, "Daily", sid)) is not None
        _measures = _edge_study_will_measure(universe, selected_index, "Daily", sid)
        study = ensure_edge_study(universe, selected_index, "Daily", sid, progress_slot=_slot,
                                  progress_offset=0, progress_scale=_STUDY_PROGRESS_SHARE)
        if study is None and not _had:
            ui_warning("**Edge study could not complete.** Not enough history came back to test this universe "
                       "(often yfinance rate-limiting a deep request). The screen still runs; the verdicts read "
                       "as not measured, and the study retries next session.")
        results_df = run_screener_analysis(
            universe, selected_index, analysis_date, external_progress_slot=_slot,
            progress_offset=_STUDY_PROGRESS_SHARE if _measures else 0,
            progress_scale=(100 - _STUDY_PROGRESS_SHARE) if _measures else 100, sid=sid, study=study)
        _slot.empty()
        if results_df is None:
            st.session_state["run_error"] = f"Failed to fetch constituents for '{selected_index}'."
        st.session_state["results_df"] = results_df
        st.session_state["screener_meta"] = {"universe": universe, "selected_index": selected_index,
                                             "analysis_date": analysis_date, "timeframe": "Daily"}
        console.end_run("FAILED" if st.session_state.get("run_error") else None)
        _stats = st.session_state.get("screener_run_stats") or {}
        if results_df is None or not len(results_df):
            usage.event("run", "failed", selected_index or universe, since=_t0, asof=f"{analysis_date:%d %b %Y}",
                        why=st.session_state.get("run_error") or "no name could be read")
        else:
            usage.event("run", "ok", selected_index or universe, since=_t0, asof=f"{analysis_date:%d %b %Y}",
                        read=f"{len(results_df)} of {_stats.get('total_in_universe', '?')}", failed=_stats.get("failed") or None)

    results_df = st.session_state.get("results_df")
    # The page speaks of the run it shows, not of what the rail says now: changing the index or the date without
    # running again used to put the new name over the old rows, in the header and in the exported files.
    _meta = st.session_state.get("screener_meta") or {}
    _rail = (universe, selected_index, analysis_date)
    if results_df is not None and _meta:
        universe, selected_index, analysis_date = _meta["universe"], _meta["selected_index"], _meta["analysis_date"]
        if (universe, selected_index) != _rail[:2]:
            sid = _engine_settings(universe, selected_index)
            st.session_state["engine_settings"] = sid
    _stale = results_df is not None and bool(_meta) and (universe, selected_index, analysis_date) != _rail
    study = _edge_cache_get(_edge_key(universe, selected_index, "Daily", sid))
    _mv_label, _mv_kind = _board_state(study)
    _cb_universe = selected_index or universe
    st.session_state["active_universe"], st.session_state["active_timeframe"] = _cb_universe, "Daily"

    if results_df is None:
        ui.render_header("Sanket", "Signal screen · P pull-back · L lagging")
        if st.session_state.get("run_error"):
            ui.render_warning_box("Run failed", str(st.session_state["run_error"]))
        render_landing_page()
        render_footer()
        return

    _run_stats = st.session_state.get("screener_run_stats", {}) or {}
    _bar_date = _run_stats.get("bar_date") or analysis_date      # the session on screen, which a holiday puts before the date
    _date_str = _bar_date.strftime("%d %b %Y") if hasattr(_bar_date, "strftime") else str(_bar_date)
    _cb_meta = [("As of", _date_str)]
    if _run_stats.get("analyzed"):
        _cb_meta.insert(0, ("Symbols", f"{_run_stats['analyzed']} / {_run_stats.get('total_in_universe', '—')}"))
    ui.render_top_bar(target=_cb_universe, status_label=_mv_label, status_tone=_mv_kind, meta_items=_cb_meta)
    _notices = []
    if _stale:
        _now = " · ".join([str(_rail[1] or _rail[0]), f"{_rail[2]:%d %b %Y}" if hasattr(_rail[2], "strftime") else str(_rail[2])])
        _notices.append({"kind": "info", "title": "Not run yet",
                         "body": f"The rail now reads {html.escape(_now)}. The page still shows "
                                 f"{html.escape(str(_cb_universe))}: press RUN SCREEN to read the new selection."})
    if st.session_state.get("run_error"):
        _notices.append({"kind": "warning", "title": "Run failed", "body": html.escape(str(st.session_state["run_error"]))})
    if _run_stats.get("warming_up"):
        _notices.append({"kind": "info", "title": "Warming up",
                         "body": f"{_run_stats['warming_up']} {'symbol' if _run_stats['warming_up'] == 1 else 'symbols'} "
                                 f"skipped: fewer than {sid.min_bars} daily bars up to the date."})
    _missing = max(int(_run_stats.get("total_in_universe") or 0) - int(_run_stats.get("data_fetched") or 0), 0)
    if _missing or _run_stats.get("failed"):
        _parts = ([f"no prices came back for {_missing} {'symbol' if _missing == 1 else 'symbols'}"] if _missing else []) + (
            [f"{_run_stats['failed']} could not be analysed"] if _run_stats.get("failed") else [])
        _body = " and ".join(_parts)
        _notices.append({"kind": "warning", "title": "Incomplete run",
                         "body": f"{_body[0].upper()}{_body[1:]}; the screen shows the rest."})
    if _run_stats.get("forming"):
        _notices.append({"kind": "info", "title": "Session still open",
                         "body": "The latest bar is not closed yet, so a signal on it can still appear or go before the close."})
    if _run_stats.get("stale"):
        _st = _run_stats["stale"]
        _notices.append({"kind": "warning", "title": "No recent prices",
                         "body": html.escape(f"{', '.join(_st[:6])}{' and others' if len(_st) > 6 else ''}: the last bar is over a "
                                             "week older than the rest, so left out.")})
    if _run_stats.get("fixes"):
        _notices.append({"kind": "info", "title": "Prices put right", "body": html.escape(_fix_text(_run_stats["fixes"]))})
    if study is None:
        _notices.append({"kind": "info", "title": "Not yet tested",
                         "body": "The Edge Study has not measured this universe yet. Signals fire as usual."})
    ui.render_notice_rail(_notices)

    for _col in ['BUY_Today', 'BUY_1d', 'BUY_2d', 'BUY_3d', 'BUY_5d', 'SELL_Today', 'SELL_1d', 'SELL_2d', 'SELL_3d', 'SELL_5d']:
        if _col not in results_df.columns:
            results_df[_col] = "—"
    n_watch = len(_watch_frame(results_df, 'buy')) + len(_watch_frame(results_df, 'sell'))
    n_events = sum(len(f) for f in _event_frames(results_df))
    tab_signals, tab_watch, tab_raw = st.tabs([f"Signals · {n_events}", f"Watchlist · {n_watch}", "System Data"])
    with tab_signals:
        _render_signals_tab(results_df, study, "Daily", _run_stats.get("analyzed", len(results_df)),
                            _run_stats.get("total_in_universe", len(results_df)), _date_str, _mv_label,
                            selected_index, _bar_date, _run_stats.get("warming_up", 0), sid)
    with tab_watch:
        _render_watch_tab(results_df, study, "Daily", key="sd-watch")
    with tab_raw:
        _render_system_data_tab(results_df, _bar_date, universe=universe, selected_index=selected_index,
                                sid=sid, study=study)
    render_footer()


if __name__ == "__main__":
    main()
