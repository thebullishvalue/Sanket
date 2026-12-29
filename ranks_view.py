"""The Ranked Book mode: the NSE top 500 ranked by momentum, and the 20-name book that runs on it.

    Book · 20       this month's sells and buys, the holdings, and the same rule on your own holdings (v16)
    Top 100         the broad rule behind the book: the top fifth, equal weight, re-formed monthly (v15)
    Universe · 500  the NSE top 500 ranked as of the latest session, searchable
    Record          either book, month by month: design (2007–16), the test (2017–26), live since; and the trial
                    ranking (R3), momentum and the trend tape, recorded beside the book from Jan 2027 (v29)

Names, everywhere: "the NSE top 500" (the universe, by liquidity — not the Nifty 500 index), "the top 500"
for short; "the book" for the 20 names; "the top 100" for the broad rule.
"""
from __future__ import annotations

import html
import threading

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import forward as FW
import ranks as RK
import say
import ui.components as ui
from ui.theme import _zero_unsigned, apply_chart_theme, chart_color, chart_rgba, one_stays

MODE = "Ranked Book"
PERIOD_LABEL = {"design": "Chosen on · 2007–16", "confirmation": "Tested on · 2017–26", "second look": "Tested on · 2017–26",
                "live": "Live · since Dec 2026"}
SHADES = ("The shading marks the years the rule was chosen on (2007–16), the years it was then tested on (2017–26) and the "
          "months since, lived through.")
LEFT_OUT = "2007 starts in February. December 2016 stands between the two spans and is counted in neither."
READINGS = {
    "Score": "The stock's ranks on momentum and own move, averaged, as a percentile of the top 500: 100 is the best.",
    "Momentum": "The price move from 126 to 21 sessions ago: about five months, leaving out the latest one.",
    "Own move": "How far the stock rose beyond what the market's own moves explain, 252 to 21 sessions ago, against its "
                "usual swing. A dash means it has too few sessions, and is ranked on momentum alone.",
    "Liquidity": "Its place by traded value over the last 126 sessions: 1 is the most traded.",
}


def _defs(*names: str, **more: str) -> str:
    return say.glossary({**{k: READINGS[k] for k in names}, **{k.replace("_", " "): v for k, v in more.items()}})


def _now_ist() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)


# The live book, shared by every session and rebuilt at most hourly (NSE publishes once a day).
# A plain process-wide dict rather than st.cache_resource: the build draws a progress card, and a
# cached function that draws into a slot made outside it cannot be replayed on the next hit.
_BOOK: dict = {}
_BOOK_LOCK = threading.Lock()


def _hour() -> str:
    return _now_ist().strftime("%Y-%m-%d %H")


def cached(force: bool = False) -> "dict | None":
    """This hour's book if it is built (and not being refreshed), else None."""
    with _BOOK_LOCK:
        if force:
            _BOOK.clear()
        return _BOOK.get(_hour())


def compute(progress=None) -> dict:
    """Build the live book now, with a phase-by-phase console trace; `progress(pct, label, sub)` draws the card."""
    from logger import console
    from ui.theme import _phase_of
    cur = {"phase": None}

    def step(pct, label, sub=""):
        if progress:
            progress(pct, label, sub)
        n, total, phase = _phase_of(label, pct)
        if phase != cur["phase"]:
            if cur["phase"]:
                console.end_phase(cur["phase"])
            console.start_phase(phase, n, total)
            cur["phase"] = phase
        if label != "Fetching NSE sessions" or " of " not in sub:     # one line per phase, not per weekday
            console.detail(f"{label} · {sub}" if sub else label)

    L = RK.live(fetch=True, progress=step)
    if cur["phase"]:
        console.end_phase(cur["phase"])
    if progress:
        progress(100, "Book ready", f"ranked {L['engine'].books()[-1]['sig']:%d %b %Y}" if L["engine"].books() else "")
    with _BOOK_LOCK:
        _BOOK.clear()
        _BOOK[_hour()] = L
    return L


# ── formatting ────────────────────────────────────────────────────────────────
def _pct(x, d=1, sign=True) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    s = f"{100 * x:{'+' if sign else ''}.{d}f}%"
    return _zero_unsigned(s.replace("-", "−"))           # a figure that rounds to zero carries no sign


def _num(x, d=2, sign=False) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return _zero_unsigned(f"{x:{'+' if sign else ''}.{d}f}".replace("-", "−"))


def _nw_t(x, lags=3) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 6:
        return float("nan")
    n, mu = len(x), x.mean()
    e = x - mu
    s = (e @ e) / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return float(mu / np.sqrt(s / n))


def _years(g: pd.DataFrame, col: str) -> pd.Series:
    """Each year's months compounded, a month counted in the year it was held: the ranking of December 2016 was held in
    January 2017, and filed by the ranking it gave the ten years from 2017 an eleventh."""
    return g.groupby(g["entry"].dt.year)[col].apply(lambda s: np.prod(1 + s) - 1)


def _tested(L: dict) -> dict:
    """What 2017–26 measured for each rule, read from the record on the page, so a card cannot quote another figure."""
    out = {}
    r = L["record"]
    g = r[r["period"] == "confirmation"]
    out["top"] = dict(_summary(g), gross=g["gross"].mean() * 12, turns=g["traded"].mean() * 12 / 2,
                      by_year=_years(r[r["period"].isin(PERIOD_LABEL)], "net"))
    if L.get("book") is not None:
        r = L["book"]["record"]
        fall = lambda x: float((np.cumprod(1 + x) / np.maximum.accumulate(np.cumprod(1 + x)) - 1).min())  # noqa: E731
        for p, key in (("second look", "book"), ("design", "chosen")):
            g = r[r["period"] == p]
            a = lambda c: float(np.prod(1 + g[c]) ** (12 / len(g)) - 1)  # noqa: E731, B023
            out[key] = dict(_summary(g.assign(net=g["ex"])), book=a("ret"), u500=a("bench"), fall=fall(g["ret"]),
                            by_year=_years(r, "ex"))
    return out


def _listed(by_year: pd.Series, n: int) -> str:
    """'2024 +8.2%, 2025 −5.8% and 2026 +1.7%'"""
    x = [f"{y} {_pct(v)}" for y, v in by_year.tail(n).items()]
    return ", ".join(x[:-1]) + " and " + x[-1]


def _summary(g: pd.DataFrame) -> dict:
    x = g["net"].to_numpy(float)
    if not len(x):
        return {}
    cum = np.cumprod(1 + x)
    yrs = _years(g, "net")
    return dict(ann=x.mean() * 12, t=_nw_t(x), sharpe=(x.mean() / x.std(ddof=1) * np.sqrt(12)) if len(x) > 2 else float("nan"),
                worst=float((cum / np.maximum.accumulate(cum) - 1).min()), up=int((yrs > 0).sum()), years=len(yrs),
                months=len(x), total=float(cum[-1] - 1))


def _next_rebalance(sig: pd.Timestamp) -> str:
    """The last weekday of the month after the one last ranked. Not counted from today or by adding a month to `sig`: when
    a month's last session is before its last day (29 Jan 2027), both name the ranking that is already done."""
    end = (sig.to_period("M") + 1).to_timestamp(how="end").normalize()
    while end.weekday() >= 5:
        end -= pd.Timedelta(days=1)
    return end.strftime("%d %b %Y")


# ── command bar, notices ──────────────────────────────────────────────────────
def command_bar(L: dict) -> None:
    E, T = L["engine"], _tested(L)
    bk = E.books()
    lead = T.get("book", T["top"])["ann"]
    meta = [("Book", "20 names"),
            ("Ranked", f"{bk[-1]['sig']:%d %b %Y}" if bk else "—"),
            ("Trades at", f"{bk[-1]['entry']:%d %b %Y} close" if bk and bk[-1]["entry"] is not None else "next session's close"),
            ("NSE data to", f"{L['last_session']:%d %b %Y}")]
    ui.render_top_bar(target="NSE top 500", status_label=f"Tested · lead {_pct(lead)} / yr",
                      status_tone=say.tone(lead), meta_items=meta, band={"Ranked": "", "NSE data to": "Data to"}, band_keep=True)


def notices(L: dict) -> list:
    out = []
    if L.get("fetch_error"):
        out.append({"kind": "warning", "title": "NSE unreachable",
                    "body": f"Sessions after {L['bundle_last']:%d %b %Y} could not be fetched, so the book reads the data to that date."})
    age = (_now_ist().normalize() - L["last_session"]).days
    if age > 4:
        out.append({"kind": "warning", "title": "Data behind",
                    "body": f"The latest NSE session here is {L['last_session']:%d %b %Y} ({age} days ago)."})
    return out


# ── the mode ──────────────────────────────────────────────────────────────────
_TAB_KEY = "_ranks_tab"


def _stay(i: int):
    """on_change for a control in tab ``i``: the rerun it starts reopens tab ``i``."""
    return lambda: st.session_state.__setitem__(_TAB_KEY, i)


def render(L: dict) -> None:
    E = L["engine"]
    bk = E.books()
    if not bk:
        ui.render_empty_state("No book yet", "There are too few sessions in the data to rank a month. The nightly update adds one each evening.")
        return
    book, entered, left = E.changes()
    prov = E.rank(E.latest)
    names = L["names"]
    labels = ["Book · 20", f"Top {len(book)}", f"Universe · {len(prov) if prov is not None else 0}", "Record"]
    # st.tabs keeps no state on the server, so a rerun that rebuilds the tab bar
    # opens the first tab. A control inside a tab names its tab on change, and
    # that one rerun opens there instead.
    want = st.session_state.pop(_TAB_KEY, None)
    tabs = st.tabs(labels, default=labels[want] if isinstance(want, int) and 0 <= want < len(labels) else None)
    with tabs[0]:
        _book20_tab(L, E, bk[-1], names)
    with tabs[1]:
        _book_tab(L, E, bk[-1], book, entered, left, names)
        _rebalance_tab(E, bk[-1], book, entered, left, prov, names)
    with tabs[2]:
        _universe_tab(E, book, prov, names, set((L.get("book") or {}).get("hold") or {}))
    with tabs[3]:
        _record_tab(L)


def _since_entry(E, entry: pd.Timestamp, ids) -> pd.Series:
    if entry is None or entry not in E.P.dates:
        return pd.Series(np.nan, index=pd.Index(ids))
    e1 = E.P.dates.get_loc(entry)
    return E.hold_returns(e1, pd.Index(ids), e1, E.latest)


def _book_tab(L, E, last, book, entered, left, names) -> None:
    sig, entry = last["sig"], last["entry"]
    ui.render_section_header(
        "The top 100: the rule behind the book",
        f"The top fifth of the NSE top 500, ranked on {sig:%d %b %Y}, equal weight, formed again every month. "
        "This is the broad rule, tested on 2017–26. The book holds 20 names picked from it: trade the Book tab.",
        icon="layers", accent="violet")
    uni = last["rank"]
    since = _since_entry(E, entry, uni["id"])
    b_ret, u_ret = since.reindex(book["id"]).mean(), since.mean()
    rec, T = L["record"], _tested(L)["top"]
    rec12 = rec.sort_values("sig").tail(12)
    r12 = float(np.prod(1 + rec12["net"]) - 1) if len(rec12) else float("nan")
    ui.render_kpi_strip([
        dict(label="Names", value=f"{len(book)}", subtext="the top fifth of the NSE top 500, equal weight",
             tooltip="The same amount in each name, set again every month."),
        (dict(label=f"Lead since {entry:%d %b}", value=_pct(b_ret - u_ret), color_class=say.tone(b_ret - u_ret),
              subtext=f"top 100 {_pct(b_ret)} · top 500 {_pct(u_ret)} · to {L['last_session']:%d %b}",
              tooltip="The top 100's return since the close it was formed at, less the NSE top 500's, both in equal amounts and before costs.")
         if entry is not None else
         dict(label="This month-end", value=f"{len(entered)} in · {len(left)} out", color_class="info",
              subtext="effective at the next session's close",
              tooltip="The month's last session has closed, so this month's top 100 is set.")),
        dict(label="Next rebalance", value=_next_rebalance(sig),
             subtext="ranked at the close of the month's last session; traded at the next close",
             tooltip="The book changes once a month. Mid-month moves change the Universe tab's ranks, not the book."),
        dict(label="Lead 2017–26", value=f"{_pct(T['ann'])} / yr", color_class=say.tone(T["ann"]),
             subtext=f"over the top 500 · t {say.near(T['t'], (2,), sign=False)} · ahead in {T['up']} of {T['years']} years",
             tooltip="After 0.80% for each round trip, on years that were not looked at when the rule was chosen. A t above 2 is "
                     "more than chance usually gives."),
        dict(label="Last 12 months", value=_pct(r12), color_class=say.tone(r12),
             subtext="over the top 500, net of costs", tooltip="The lead of the last twelve complete months, compounded."),
    ], max_cols=5, key="kpi-ranks")
    tbl = book.assign(
        company=book["id"].map(names).fillna(""),
        since=book["id"].map(since),
        status=np.where(book["id"].isin(entered["id"]), "New", "Stays"),
    )
    view = pd.DataFrame({
        "Rank": tbl["rank"].astype(int), "Symbol": tbl["symbol"], "Company": tbl["company"].str.title().str.slice(0, 34),
        "Score": (100 * tbl["pct"]).round(1), "Momentum": tbl["mom61"].map(_pct), "Own move": tbl["resmom"].map(lambda v: _num(v, 2, True)),
        "Since formed": tbl["since"].map(_pct), "Liquidity": tbl["liq_rank"].astype(int), "This month": tbl["status"],
    })
    if entry is None:                       # formed at the next close: nothing to measure since yet
        view = view.drop(columns=["Since formed"])
    ui.render_table_panel(view, key="ranks-book", context=f"Ranked {sig:%d %b %Y} · NSE top 500",
                          label_col="Symbol", show_index=False,
                          col_precision={"Score": 1}, sign_color_cols={"Momentum", "Own move", "Since formed"}, max_height=720,
                          footer=_defs("Score", "Momentum", "Own move", "Liquidity"))


def _rebalance_tab(E, last, book, entered, left, prov, names) -> None:
    def small(df, rank_col="rank", extra=None):
        v = pd.DataFrame({"Symbol": df["symbol"], "Company": df["id"].map(names).fillna("").str.title().str.slice(0, 30),
                          "Rank": df[rank_col].astype("Int64"), "Momentum": df["mom61"].map(_pct)})
        if extra:
            for k, s in extra.items():
                v[k] = s
        return v
    pending = last["entry"] is None            # this month's book is set and not yet bought: these are the trades
    ui.render_section_header("In and out at the latest month-end", f"Ranked {last['sig']:%d %b %Y} against the month before",
                             icon="history", accent="cyan")
    a, b = st.columns(2)
    with a:
        ui.render_table_panel(small(entered), key="ranks-in", title=f"In · {len(entered)}", context="new to the top 100",
                              label_col="Symbol", show_index=False, sign_color_cols={"Momentum"}, max_height=420)
    with b:
        ui.render_table_panel(small(left), key="ranks-out", title=f"Out · {len(left)}",
                              context="out of the top 100 (rank at that month-end)",
                              label_col="Symbol", show_index=False, sign_color_cols={"Momentum"}, max_height=420)
    if prov is None or pending:              # once the month has ended there is no "if it ended today"
        return
    ui.render_section_header("If the month ended now",
                             f"Ranked on {E.P.dates[E.latest]:%d %b %Y}. Nothing here is a trade: the book changes only at the month's last session",
                             icon="compass", accent="amber")
    held = set(book["id"])
    top = prov[prov["book"]]
    would_in = top[~top["id"].isin(held)]
    would_out = book[~book["id"].isin(set(top["id"]))].merge(prov[["id", "rank"]].rename(columns={"rank": "now"}), on="id", how="left")
    c, d = st.columns(2)
    with c:
        ui.render_table_panel(small(would_in), key="ranks-win", title=f"Would enter · {len(would_in)}", context="in the top 100 now",
                              label_col="Symbol", show_index=False, sign_color_cols={"Momentum"}, max_height=420)
    with d:
        v = small(would_out, extra={"Rank now": would_out["now"].astype("Int64")}).drop(columns="Momentum")
        ui.render_table_panel(v, key="ranks-wout", title=f"Would leave · {len(would_out)}", context="in the month's top 100, out of it now",
                              label_col="Symbol", show_index=False, max_height=420)


def _universe_tab(E, book, prov, names, in_book: set) -> None:
    if prov is None:
        ui.render_empty_state("Not ranked yet", "The latest session has too few prices to rank. The books on the other tabs stand.")
        return
    ui.render_section_header("The NSE top 500 now",
                             f"Every name ranked on {E.P.dates[E.latest]:%d %b %Y}. The ranks move daily; the book follows the month's last session",
                             icon="list", accent="violet")
    q = st.text_input("Find", key="ranks_find", placeholder="Symbol or company", label_visibility="collapsed",
                      help="Any part of a symbol or a company's name. Empty it to see all 500.",
                      on_change=_stay(2))
    v = prov.assign(company=prov["id"].map(names).fillna(""))
    if q:
        m = v["symbol"].str.contains(q, case=False, regex=False) | v["company"].str.contains(q, case=False, regex=False)
        v = v[m]
    view = pd.DataFrame({
        "Rank": v["rank"].astype("Int64"), "Symbol": v["symbol"], "Company": v["company"].str.title().str.slice(0, 34),
        "Score": (100 * v["pct"]).round(1), "Momentum": v["mom61"].map(_pct), "Own move": v["resmom"].map(lambda x: _num(x, 2, True)),
        "Liquidity": v["liq_rank"].astype(int), "Top 100": np.where(v["book"], "●", ""),
        "In the book": np.where(v["id"].isin(in_book), "●", ""),
    })
    ui.render_table_panel(view, key="ranks-uni", context=f"{len(view)} of {len(prov)} · NSE top 500 by liquidity",
                          label_col="Symbol", show_index=False, col_precision={"Score": 1},
                          sign_color_cols={"Momentum", "Own move"}, max_height=720,
                          footer=_defs("Score", "Momentum", "Own move", "Liquidity"))


def _record_tab(L: dict) -> None:
    pick = st.segmented_control("Book", ["Book · 20", "Top 100", "Trial"], key="ranks_rec_pick",
                                label_visibility="collapsed",
                                on_change=one_stays("ranks_rec_pick", "Book · 20", _stay(3))) or "Book · 20"
    if pick == "Book · 20" and L.get("book") is not None:
        _record20(L["book"]["record"])
        return
    if pick == "Trial":
        _shadow()
        return
    rec = L["record"]
    rec = rec[rec["period"].isin(PERIOD_LABEL)].sort_values("sig").reset_index(drop=True)
    ui.render_section_header("The record: top 100",
                             "Each month's top 100 against the NSE top 500, both in equal amounts, net of 0.80% for each round trip. "
                             "The rule was chosen on 2007–16, then tested once on 2017–26",
                             icon="activity", accent="emerald")
    items = []
    for p in ("design", "confirmation", "live"):
        g = rec[rec["period"] == p]
        s = _summary(g)
        if not s:
            items.append(dict(label=PERIOD_LABEL[p], value="—", subtext="starts when December 2026's month is complete"))
            continue
        items.append(dict(label=PERIOD_LABEL[p], value=f"{_pct(s['ann'])} / yr",
                          color_class=say.tone(s["ann"]),
                          subtext=f"over the top 500 · t {say.near(s['t'], (2,), sign=False)} · ahead in {s['up']} of {s['years']} "
                                  f"year{'s' if s['years'] != 1 else ''} · furthest behind {_pct(s['worst'], 0)}"))
    ui.render_kpi_strip(items, max_cols=3, key="kpi-ranks-record")
    cum = (1 + rec["net"]).cumprod() - 1
    fig = go.Figure()
    for p, col in (("design", "slate"), ("confirmation", "emerald"), ("live", "accent")):
        g = rec[rec["period"] == p]
        if len(g):
            fig.add_vrect(x0=g["entry"].min(), x1=g["exit"].max(), fillcolor=chart_rgba(col, 0.07), line_width=0, layer="below")
    # Hover values are finished strings (unit, typographic minus) in customdata: the theme keeps a
    # customdata template, and the unified header already carries the month.
    fig.add_trace(go.Scatter(x=rec["exit"], y=100 * cum, mode="lines", name="Lead over the top 500",
                             line=dict(color=chart_color("emerald"), width=2),
                             customdata=[_num(v, 1, True) + "%" if np.isfinite(v) else "—" for v in 100 * cum],
                             hovertemplate="Lead · %{customdata}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=chart_rgba("slate", 0.6), width=1, dash="dot"))
    fig.update_layout(title="", height=340, hovermode="x unified", showlegend=False, yaxis=dict(ticksuffix="%"))
    fig.update_xaxes(hoverformat="%b %Y")       # the unified header carries the month; the line, the value
    apply_chart_theme(fig)
    fig.update_layout(showlegend=False)         # one line, named by its panel; the theme turns legends on
    ui.render_chart_panel(fig, key="ranks-record", context="lead over the NSE top 500, net of costs, compounded",
                          footer=SHADES)
    yr = rec.groupby([rec["entry"].dt.year.rename("year"), "period"]).agg(net=("net", lambda s: np.prod(1 + s) - 1),
                                                          gross=("gross", lambda s: np.prod(1 + s) - 1),
                                                          months=("net", "size")).reset_index()
    view = pd.DataFrame({"Year": yr["year"].astype(str), "Period": yr["period"].map(PERIOD_LABEL).str.split().str[0],
                         "Lead, net": yr["net"].map(_pct), "Before costs": yr["gross"].map(_pct), "Months": yr["months"]})
    a, b = st.columns([1.1, 1])
    with a:
        ui.render_table_panel(view.iloc[::-1], key="ranks-years", title="By year", context="held in that year",
                              label_col="Year", show_index=False, sign_color_cols={"Lead, net", "Before costs"}, max_height=560,
                              footer=LEFT_OUT)
    T = _tested(L)["top"]
    with b:
        ui.render_interpretation_card(
            "What to expect",
            "<b>It is a book, not a tip.</b> The lead is a few percent a year across about 100 names; any one of them can lag.<br><br>"
            f"<b>It is uneven.</b> Against the top 500: {_listed(T['by_year'], 3)}. In 2009 it fell {-T['by_year'][2009]:.0%} "
            "behind, when the market rebounded from its crash and the year before's losers led.<br><br>"
            f"<b>What it costs.</b> The book is replaced about {T['turns']:.1f} times a year, at 0.80% each time. Before costs "
            f"the lead was {_pct(T['gross'])} a year in 2017–26; paying less keeps more of it.<br><br>"
            "<b>It is momentum:</b> what has risen tends to go on rising for some months. Measured here on every NSE stock "
            "since 2006, those since delisted included.", color="neutral")


# ── the trial ranking: R3 against the book's own, R0 (studies/v29_rank_trend) ─────────────────────────────────────
def _shadow() -> None:
    ui.render_section_header("Trial: a ranking with the trend tape",
                             "The book's ranking reads momentum and own move. The trial adds the Signal Screen's trend tape, a third "
                             "each, and is recorded beside the book from the Dec 2026 month-end. The book you trade does not change",
                             icon="activity", accent="slate")
    sh = RK.load_shadow()
    sh = sh if sh is not None and len(sh) else None
    items = []
    for book, label in (("broad", "Top 100"), ("20", "Book · 20")):
        g = sh[sh["book"] == book].pivot(index="sig", columns="ranking", values="ex") if sh is not None else None
        if g is None or not {"R0", "R3"} <= set(g.columns) or not len(g.dropna()):
            items.append(dict(label=f"{label} · trial's lead", value="—",
                              subtext=f"the first month is ranked {RK.SHADOW_FROM:%d %b %Y} and held through Jan 2027"))
            continue
        g = g.dropna()
        d, lead = g["R3"] - g["R0"], float(np.prod(1 + g["R3"]) / np.prod(1 + g["R0"]) - 1)
        items.append(dict(label=f"{label} · trial's lead", value=_pct(lead), color_class=say.tone(lead),
                          subtext=f"{len(d)} month{'s' if len(d) != 1 else ''} · ahead in {int((d > 0).sum())} · "
                                  f"trial {_pct(np.prod(1 + g['R3']) - 1)}, book's {_pct(np.prod(1 + g['R0']) - 1)} over the top 500"))
    try:
        rv = FW.r3_review()
    except Exception:                       # the review line is context; it never blocks the record
        rv = None
    if rv is not None:
        r, last = rv["running"], rv["last_review"]
        verdict = {"promote": "passed: the book takes it up in the next release",
                   "retire": "did not pass: the trial ends",
                   "not yet": f"not passed at the {last['year']} review"}.get(last["verdict"]) if last else None
        nxt = f"next review Feb {rv['next_review']}, needs t {rv['next_bar']:.1f}" if rv["next_review"] else ""
        items.append(dict(label="Review · top 100", value=f"{_pct(12 * r['pooled_mean'])} / yr",
                          color_class=say.tone(12 * r["pooled_mean"]),
                          subtext=f"the trial's lead, t {say.near(r['pooled_t'], (2, 2.5), sign=False)} · {r['months_past']} months of "
                                  f"2017–26, {r['months_forward']} since · " + (verdict or nxt)))
    ui.render_kpi_strip(items, max_cols=3, key="kpi-ranks-shadow")
    a, b = st.columns([1.1, 1])
    with a:
        if sh is None:
            ui.render_empty_state("No month recorded yet", "The nightly update ranks the top 500 both ways at each month-end from "
                                  f"{RK.SHADOW_FROM:%d %b %Y}, and writes down a month when it is complete.")
        else:
            w = sh.pivot_table(index=["sig", "book"], columns="ranking", values="ex").reset_index().sort_values(["sig", "book"])
            w = w.reindex(columns=["sig", "book", "R0", "R3"])
            view = pd.DataFrame({"Month": w["sig"].dt.strftime("%b %Y"), "Book": w["book"].map({"broad": "Top 100", "20": "Book · 20"}),
                                 "The book's": w["R0"].map(_pct), "Trial": w["R3"].map(_pct),
                                 "Trial's lead": (w["R3"] - w["R0"]).map(_pct)})
            ui.render_table_panel(view.iloc[::-1], key="ranks-shadow", title="Month by month",
                                  context="lead over the NSE top 500, net of costs · by the month ranked",
                                  label_col="Month", show_index=False, sign_color_cols={"The book's", "Trial", "Trial's lead"},
                                  max_height=560)
    with b:
        ui.render_interpretation_card(
            "Why it is recorded",
            "<b>Better, not proven.</b> The trial beat the book's ranking in both 2007–16 and 2017–26, but in the later years by "
            "+1.3% a year in the top 100, with a t of 1.92 where 2 was needed.<br><br>"
            "<b>The decision is written down in advance.</b> At each February review, 2028 to 2032, the trial replaces the "
            "book's ranking only if all its months since 2017 together give its lead a t of 2.5 (2.0 in 2032), and the months "
            "since the trial began are ahead in the top 100 and not behind in the 20-name book. If it has not passed by 2032 "
            "it ends. Nothing changes between reviews.<br><br>"
            "<b>Nothing to trade.</b> The book's buys and sells stay on its own ranking. The trial's 20 names start from the "
            "same holdings and follow the trial's ranks from Dec 2026.", color="neutral")


# ── the 20-name book ─────────────────────────────────────────────────────────
def _book20_tab(L: dict, E, last: dict, names: pd.Series) -> None:
    B = L.get("book")
    if B is None or B["trades"] is None:
        ui.render_empty_state("No book yet", "The book's holdings are missing from the data. The nightly update writes them; the Top 100 tab still ranks.")
        return
    t, pending = B["trades"], B["pending"]
    T = _tested(L)
    done, chosen = T["book"], T["chosen"]
    rank_now = last["rank"].set_index("id")
    ui.render_section_header(
        "The book: 20 names",
        "Hold 20. Each month, sell only the names ranked worse than 100 and buy the best-ranked names you do not hold with "
        "the proceeds; leave the rest alone. The rule was chosen on 2007–16, then tested on 2017–26.",
        icon="layers", accent="emerald")
    hold = pd.Series(B["hold"], dtype=float)
    w = hold / hold.sum()
    since = pd.Series(B["since"])
    ui.render_kpi_strip([
        dict(label="This month" if pending else "Latest month-end",
             value=f"sell {len(t['sell'])} · buy {len(t['buy'])}", color_class="info" if pending else "neutral",
             subtext=(f"at the next session's close · keep {len(t['keep'])}" if pending
                      else f"traded {t['entry']:%d %b %Y} · kept {len(t['keep'])}"),
             tooltip="Ranked at the close of the month's last session; traded at the close of the next one."),
        dict(label="Next rebalance", value=_next_rebalance(last["sig"]),
             subtext="about 4 sells and 4 buys a month on average", tooltip="The book changes once a month."),
        dict(label="Lead 2017–26", value=f"{_pct(done['ann'])} / yr", color_class=say.tone(done["ann"]),
             subtext=f"over the top 500 · t {say.near(done['t'], (2,), sign=False)} · ahead in {done['up']} of {done['years']} years",
             tooltip="After 0.80% for each round trip, against the same amount in every name of the NSE top 500. A t above 2 is "
                     "more than chance usually gives."),
        dict(label="Book 2017–26", value=f"{_pct(done['book'])} / yr", color_class=say.tone(done["book"]),
             subtext=f"the top 500: {_pct(done['u500'])} a year", tooltip="The book's own price return a year, after costs and before tax."),
        dict(label="Worst fall", value=_pct(done["fall"], 0), color_class="danger",
             subtext=f"2017–26 · {_pct(chosen['fall'], 0)} in 2008–09", tooltip="From the book's highest month to its lowest after it. "
             "It holds only shares, so it falls with the market, and harder in a crash."),
    ], max_cols=5, key="kpi-book20")

    def lst(ids):
        r = rank_now.reindex(ids)
        return pd.DataFrame({"Symbol": [E.P.names.get(i, i) for i in ids],
                             "Company": [str(names.get(i, "")).title()[:30] for i in ids],
                             "Rank": r["rank"].astype("Int64").to_numpy(), "Momentum": r["mom61"].map(_pct).to_numpy()})
    a, b = st.columns(2)
    verb = "to trade at the next close" if pending else f"traded {t['entry']:%d %b}" if t["entry"] is not None else ""
    with a:
        ui.render_table_panel(lst(t["sell"]), key="b20-sell", title=f"Sell · {len(t['sell'])}", context=f"ranked worse than 100 · {verb}",
                              label_col="Symbol", show_index=False, sign_color_cols={"Momentum"}, max_height=300)
    with b:
        ui.render_table_panel(lst(t["buy"]), key="b20-buy", title=f"Buy · {len(t['buy'])}", context=f"best-ranked not held · {verb}",
                              label_col="Symbol", show_index=False, sign_color_cols={"Momentum"}, max_height=300)

    ids = list(w.sort_values(ascending=False).index)
    r = rank_now.reindex(ids)
    bought_ret, bought_on = [], []            # bought at the close of the session after the ranking
    for i in ids:
        sg = since.get(i)
        k = E.P.dates.searchsorted(sg) + 1 if sg is not None else None
        bought_ret.append(np.exp(E.C[E.latest, E.P.ids.get_loc(i)] - E.C[k, E.P.ids.get_loc(i)]) - 1
                          if (k is not None and k <= E.latest) else np.nan)
        bought_on.append(f"{E.P.dates[k]:%d %b %Y}" if k is not None and k <= E.latest else "next close")
    view = pd.DataFrame({
        "Symbol": [E.P.names.get(i, i) for i in ids], "Company": [str(names.get(i, "")).title()[:32] for i in ids],
        "Weight": [f"{100 * w[i]:.1f}%" for i in ids], "Rank": r["rank"].astype("Int64").to_numpy(),
        "Bought": bought_on,
        "Since bought": [_pct(x) for x in bought_ret],
        "Status": ["Sell" if i in set(t["sell"]) else "Buy" if i in set(t["buy"]) else "Keep" for i in ids] if pending else
                  ["New" if i in set(t["buy"]) else "Held" for i in ids],
    })
    ui.render_table_panel(view, key="b20-hold", title="Holdings", context=(
        "after this month's trades · weights move with prices" if pending else f"at {L['last_session']:%d %b %Y} prices · weights move with prices"),
        label_col="Symbol", show_index=False, sign_color_cols={"Since bought"}, max_height=720)

    # your own book: the same rule on what you actually hold
    ui.render_section_header("Your own holdings", "Hold different names, or started later? Paste your symbols, and the same rule "
                             "says what to sell and buy this month.", icon="briefcase", accent="cyan")
    qp = st.query_params.get("hold", "")
    txt = st.text_area("Symbols", value=qp, key="ranks_my_hold", placeholder="e.g. SSWL, CUPID, WELCORP …",
                       label_visibility="collapsed", height=80, on_change=_stay(0),
                       help="The NSE symbols you hold, with commas, spaces or new lines between them. They stay in this page's "
                            "address, so a bookmark brings them back.")
    # each symbol once: one pasted twice counted as two of the 20 names, and the rule bought one fewer
    syms = list(dict.fromkeys(x.strip().upper() for x in txt.replace("\n", ",").replace(" ", ",").split(",") if x.strip()))
    if ",".join(syms) != qp:
        st.query_params["hold"] = ",".join(syms)
    if syms:
        m = RK.my_trades(E, last["rank"], syms)
        if m["unknown"]:
            ui.render_notice_rail([{"kind": "warning", "title": "Not found",
                                    "body": html.escape(f"No NSE stock here goes by {', '.join(m['unknown'])}. Check the spelling; "
                                                        "the trades below leave it out.")}])
        c, d = st.columns(2)
        with c:
            ui.render_table_panel(lst(m["sell"]), key="b20-my-sell", title=f"Sell · {len(m['sell'])}",
                                  context="ranked worse than 100, or out of the top 500", label_col="Symbol", show_index=False,
                                  sign_color_cols={"Momentum"}, max_height=320,
                                  footer=f"Keep the other {len(m['keep'])} as they are." if m["keep"] else "")
        with d:
            ui.render_table_panel(lst(m["buy"]), key="b20-my-buy", title=f"Buy · {len(m['buy'])}",
                                  context=f"to bring you back to {RK.BOOK_N} names", label_col="Symbol", show_index=False,
                                  sign_color_cols={"Momentum"}, max_height=320,
                                  footer=("" if not m["buy"] else "The same amount in each, from the sales" + ("." if len(m["buy"]) <= len(m["sell"]) else " and from new money.") if m["sell"]
                                          else "Nothing is sold, so these need new money: the same amount in each."))
    ui.render_interpretation_card(
        "How to trade it",
        "<b>Once a month.</b> After the close of the month's last session the trades are set. At the next session's close, "
        "sell the names in <i>Sell</i>, split the proceeds equally across <i>Buy</i>, and leave everything else alone. "
        "To start: buy the 20 holdings above in equal amounts.<br><br>"
        "<b>The rule, not a selection.</b> What was tested is holding the 20 it names and trading only what it says: no stops, "
        "no trades inside the month, no borrowing.<br><br>"
        f"<b>The risk.</b> Twenty momentum stocks swing hard: the book fell {-done['fall']:.0%} at worst in 2017–26 and "
        f"{-chosen['fall']:.0%} in 2008–09. Its lead is uneven. Against the top 500: {_listed(done['by_year'], 4)}. Over 2007–16 it "
        f"led by {_pct(chosen['ann'])} a year, too little to tell from chance (t {_num(chosen['t'], 1)}). Size it as a part of your "
        "equity, for years. Names held under a year are taxed as short-term gains; the record is before tax.", color="info")


def _record20(rec: pd.DataFrame) -> None:
    rec = rec[rec["period"].isin(["design", "second look", "live"])].sort_values("sig").reset_index(drop=True)
    ui.render_section_header("The record: the book",
                             "The book month by month, net of 0.80% for each round trip, against the same amount in every name of the "
                             "NSE top 500. Chosen on 2007–16, tested on 2017–26", icon="activity", accent="emerald")
    items = []
    for p in ("design", "second look", "live"):
        g = rec[rec["period"] == p].assign(net=lambda d: d["ex"])
        s = _summary(g)
        if not s:
            items.append(dict(label=PERIOD_LABEL[p], value="—", subtext="starts when December 2026's month is complete"))
            continue
        book = float(np.prod(1 + g["ret"]) ** (12 / len(g)) - 1)
        items.append(dict(label=PERIOD_LABEL[p], value=f"{_pct(s['ann'])} / yr", color_class=say.tone(s["ann"]),
                          subtext=f"over the top 500 · t {say.near(s['t'], (2,), sign=False)} · the book {_pct(book)} a year · ahead in "
                                  f"{s['up']} of {s['years']} year{'s' if s['years'] != 1 else ''}"))
    ui.render_kpi_strip(items, max_cols=3, key="kpi-b20-record")
    fig = go.Figure()
    for p, col in (("design", "slate"), ("second look", "emerald"), ("live", "accent")):
        g = rec[rec["period"] == p]
        if len(g):
            fig.add_vrect(x0=g["entry"].min(), x1=g["exit"].max(), fillcolor=chart_rgba(col, 0.07), line_width=0, layer="below")
    for col, name, short, color, w in (("ret", "The book", "The book", "emerald", 2),
                                       ("bench", "The top 500", "Top 500", "slate", 1.5)):
        g = np.cumprod(1 + rec[col].to_numpy(float))
        fig.add_trace(go.Scatter(x=rec["exit"], y=g, mode="lines", name=name, line=dict(color=chart_color(color), width=w),
                                 customdata=[f"×{v:.2f}" for v in g], hovertemplate=short + " · %{customdata}<extra></extra>"))
    fig.update_layout(title="", height=360, hovermode="x unified")
    fig.update_xaxes(hoverformat="%b %Y")
    apply_chart_theme(fig)
    ticks = [0.25, 0.5, 1, 2, 5, 10, 20, 50, 100]
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"×{t:g}" for t in ticks], title=None)
    ui.render_chart_panel(fig, key="b20-record", context="what 1 rupee became · log scale · net of costs",
                          footer=SHADES)
    yr = rec.groupby(rec["entry"].dt.year.rename("year")).agg(book=("ret", lambda s: np.prod(1 + s) - 1), u=("bench", lambda s: np.prod(1 + s) - 1),
                                             ex=("ex", lambda s: np.prod(1 + s) - 1), period=("period", lambda s: s.mode().iloc[0])).reset_index()
    view = pd.DataFrame({"Year": yr["year"].astype(str), "Period": yr["period"].map(PERIOD_LABEL).str.split().str[0],
                         "The book": yr["book"].map(_pct), "Top 500": yr["u"].map(_pct), "Over the top 500": yr["ex"].map(_pct)})
    ui.render_table_panel(view.iloc[::-1], key="b20-years", title="By year", context="held in that year · price returns, before tax",
                          label_col="Year", show_index=False, sign_color_cols={"The book", "Top 500", "Over the top 500"}, max_height=560,
                          footer=LEFT_OUT)
