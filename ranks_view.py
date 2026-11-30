"""The Ranked Book mode: v15's confirmed rule on today's NSE, in Sanket's design system.

    Book       the 100 names held, ranked at the last month-end, and how they have done since entry
    Rebalance  what entered and left at the last month-end, and what would change if the month ended today
    Universe   the NSE top 500 ranked as of the latest session, searchable
    Record     the rule's month-by-month record: design (2007–16), confirmation (2017–26), live since
"""
from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ranks as RK
import ui.components as ui
from ui.theme import apply_chart_theme, chart_color, chart_rgba

MODE = "Ranked Book"
CONFIRMED = dict(ann=0.064, t=2.75, sharpe=0.86, worst=-0.11, years="9 of 11")
PERIOD_LABEL = {"design": "Design · 2007–16", "confirmation": "Confirmation · 2017–26", "live": "Live · since publication"}


def _now_ist() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)


@st.cache_resource(ttl=3600, show_spinner=False)
def _load(key: str) -> dict:
    return RK.live(fetch=True)


def load(force: bool = False) -> dict:
    """The live book, recomputed at most hourly (NSE publishes once a day)."""
    if force:
        _load.clear()
    return _load(_now_ist().strftime("%Y-%m-%d %H"))


# ── formatting ────────────────────────────────────────────────────────────────
def _pct(x, d=1, sign=True) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    s = f"{100 * x:{'+' if sign else ''}.{d}f}%"
    return s.replace("-", "−")


def _num(x, d=2, sign=False) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:{'+' if sign else ''}.{d}f}".replace("-", "−")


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


def _summary(g: pd.DataFrame) -> dict:
    x = g["net"].to_numpy(float)
    if not len(x):
        return {}
    cum = np.cumprod(1 + x)
    yrs = g.groupby(g["sig"].dt.year)["net"].apply(lambda s: np.prod(1 + s) - 1)
    return dict(ann=x.mean() * 12, t=_nw_t(x), sharpe=(x.mean() / x.std(ddof=1) * np.sqrt(12)) if len(x) > 2 else float("nan"),
                worst=float((cum / np.maximum.accumulate(cum) - 1).min()), up=int((yrs > 0).sum()), years=len(yrs),
                months=len(x), total=float(cum[-1] - 1))


def _rebalance_hint(now: pd.Timestamp) -> str:
    end = (now + pd.offsets.MonthEnd(0)).normalize()
    while end.weekday() >= 5:
        end -= pd.Timedelta(days=1)
    return end.strftime("%d %b %Y")


# ── rail, command bar, notices ────────────────────────────────────────────────
def rail_readout() -> None:
    st.markdown('<div class="sidebar-title">The Rule</div>', unsafe_allow_html=True)
    ui.render_rail_readout([
        ("Ranks", "momentum 6-1 + residual", ""),
        ("Universe", "NSE top 500 by liquidity", ""),
        ("Book", "top fifth · equal weight", ""),
        ("Rebalance", "monthly", ""),
        ("Confirmed", f"2017–26 · t {CONFIRMED['t']:.2f}", "long"),
        ("Net / yr", _pct(CONFIRMED["ann"]), "long"),
    ])


def command_bar(L: dict) -> None:
    E = L["engine"]
    bk = E.books()
    meta = [("Book", f"{int(bk[-1]['rank']['book'].sum())} names") if bk else ("Book", "—"),
            ("Ranked", f"{bk[-1]['sig']:%d %b %Y}" if bk else "—"),
            ("Held since", f"{bk[-1]['entry']:%d %b %Y}" if bk and bk[-1]["entry"] is not None else "next session"),
            ("NSE data to", f"{L['last_session']:%d %b %Y}")]
    ui.render_top_bar(target="NSE top 500 · ranked book", status_label=f"Confirmed · t {CONFIRMED['t']:.2f}",
                      status_tone="success", meta_items=meta)


def notices(L: dict) -> list:
    out = []
    if L.get("fetch_error"):
        out.append({"kind": "warning", "title": "NSE unreachable",
                    "body": f"Sessions after {L['bundle_last']:%d %b %Y} could not be fetched; the book reads the data to that date."})
    age = (_now_ist().normalize() - L["last_session"]).days
    if age > 4:
        out.append({"kind": "warning", "title": "Data behind",
                    "body": f"The latest NSE session here is {L['last_session']:%d %b %Y} ({age} days ago)."})
    return out


# ── the mode ──────────────────────────────────────────────────────────────────
def render(L: dict) -> None:
    E = L["engine"]
    bk = E.books()
    if not bk:
        ui.render_empty_state("No book yet", "The data holds too few sessions to rank a month.")
        return
    book, entered, left = E.changes()
    prov = E.rank(E.latest)
    names = L["names"]
    tabs = st.tabs([f"Book · {len(book)}", "Rebalance", f"Universe · {len(prov) if prov is not None else 0}", "Record"])
    with tabs[0]:
        _book_tab(L, E, bk[-1], book, entered, left, names)
    with tabs[1]:
        _rebalance_tab(E, bk[-1], book, entered, left, prov, names)
    with tabs[2]:
        _universe_tab(E, book, prov, names)
    with tabs[3]:
        _record_tab(L["record"])


def _since_entry(E, entry: pd.Timestamp, ids) -> pd.Series:
    if entry is None or entry not in E.P.dates:
        return pd.Series(np.nan, index=pd.Index(ids))
    e1 = E.P.dates.get_loc(entry)
    return E.hold_returns(e1, pd.Index(ids), e1, E.latest)


def _book_tab(L, E, last, book, entered, left, names) -> None:
    sig, entry = last["sig"], last["entry"]
    ui.render_section_header(
        "The book",
        f"The top fifth of the NSE top 500, ranked on {sig:%d %b %Y} by momentum 6-1 and residual momentum · equal weight · "
        f"held since {entry:%d %b %Y}" if entry is not None else f"Ranked on {sig:%d %b %Y} · bought at the next session's close",
        icon="layers", accent="emerald")
    uni = last["rank"]
    since = _since_entry(E, entry, uni["id"])
    b_ret, u_ret = since.reindex(book["id"]).mean(), since.mean()
    rec = L["record"]
    rec12 = rec.sort_values("sig").tail(12)
    r12 = float(np.prod(1 + rec12["net"]) - 1) if len(rec12) else float("nan")
    ui.render_kpi_strip([
        dict(label="Book", value=f"{len(book)}", subtext=f"{len(entered)} in · {len(left)} out at the last rebalance",
             tooltip="Equal weight: each name is a hundredth of the book."),
        (dict(label="Since entry vs the 500", value=_pct(b_ret - u_ret), color_class="success" if b_ret > u_ret else "danger",
              subtext=f"book {_pct(b_ret)} · universe {_pct(u_ret)} · to {L['last_session']:%d %b}",
              tooltip="The book's equal-weight return since it was bought, against the equal-weight NSE top 500, before costs.")
         if entry is not None else
         dict(label="To trade", value="next close", color_class="info",
              subtext=f"buy {len(entered)} · sell {len(left)} · keep {len(book) - len(entered)} · equal weight",
              tooltip="This month's book is set: the month's last session has closed. Trade it at the close of the next session.")),
        dict(label="Next rebalance", value=_rebalance_hint(_now_ist() if entry is not None else sig + pd.offsets.MonthEnd(1)),
             subtext="ranked at the close of the month's last session; traded at the next close",
             tooltip="The book changes once a month. Mid-month moves change the Universe tab's ranks, not the book."),
        dict(label="Confirmed 2017–26", value=f"{_pct(CONFIRMED['ann'])} / yr", color_class="success",
             subtext=f"t {CONFIRMED['t']:.2f} · Sharpe {CONFIRMED['sharpe']:.2f} · {CONFIRMED['years']} years up",
             tooltip="Over the equal-weight NSE top 500, after 0.80% a round trip, on data the rule's design never saw."),
        dict(label="Last 12 months", value=_pct(r12), color_class="success" if r12 > 0 else "danger",
             subtext="the rule's record, net of costs", tooltip="The last twelve complete monthly books, compounded."),
    ], max_cols=5, key="kpi-ranks")
    tbl = book.assign(
        company=book["id"].map(names).fillna(""),
        since=book["id"].map(since),
        status=np.where(book["id"].isin(entered["id"]), "New" if entry is not None else "Buy",
                        "Held" if entry is not None else "Keep"),
    )
    view = pd.DataFrame({
        "Rank": tbl["rank"].astype(int), "Symbol": tbl["symbol"], "Company": tbl["company"].str.title().str.slice(0, 34),
        "Score": (100 * tbl["pct"]).round(1), "Mom 6-1": tbl["mom61"].map(_pct), "Residual": tbl["resmom"].map(lambda v: _num(v, 2, True)),
        "Since entry": tbl["since"].map(_pct), "Liquidity": tbl["liq_rank"].astype(int), "Status": tbl["status"],
    })
    ui.render_table_panel(view, key="ranks-book", context=f"Ranked {sig:%d %b %Y} · NSE top 500",
                          meta="score = percentile of the composite", label_col="Symbol", show_index=False,
                          col_precision={"Score": 1}, sign_color_cols={"Mom 6-1", "Residual", "Since entry"}, max_height=720)


def _rebalance_tab(E, last, book, entered, left, prov, names) -> None:
    def small(df, rank_col="rank", extra=None):
        v = pd.DataFrame({"Symbol": df["symbol"], "Company": df["id"].map(names).fillna("").str.title().str.slice(0, 30),
                          "Rank": df[rank_col].astype("Int64"), "Mom 6-1": df["mom61"].map(_pct)})
        if extra:
            for k, s in extra.items():
                v[k] = s
        return v
    pending = last["entry"] is None            # this month's book is set and not yet bought: these are the trades
    if pending:
        ui.render_section_header("To trade at the next session's close",
                                 f"Ranked {last['sig']:%d %b %Y}, the month's last session · sell what left the top fifth, buy what "
                                 "entered, bring every holding back to equal weight", icon="history", accent="emerald")
    else:
        ui.render_section_header("At the last rebalance", f"Ranked {last['sig']:%d %b %Y} against the month before",
                                 icon="history", accent="cyan")
    a, b = st.columns(2)
    with a:
        ui.render_table_panel(small(entered), key="ranks-in", title=f"{'Buy' if pending else 'Entered'} · {len(entered)}",
                              context="new to the top fifth",
                              label_col="Symbol", show_index=False, sign_color_cols={"Mom 6-1"}, max_height=420)
    with b:
        ui.render_table_panel(small(left), key="ranks-out", title=f"{'Sell' if pending else 'Left'} · {len(left)}",
                              context="out of the top fifth (rank at that month-end)",
                              label_col="Symbol", show_index=False, sign_color_cols={"Mom 6-1"}, max_height=420)
    ui.render_interpretation_card(
        "How to trade it",
        "<b>Once a month.</b> After the close of the month's last session the new book is set (this tab says <i>To trade</i>). "
        "At the next session's close, sell the names in <i>Sell</i>, buy those in <i>Buy</i>, and bring every holding back to "
        "equal weight - about 1% each. Then nothing until the next month-end.<br><br>"
        "<b>The whole book.</b> The edge was measured on all ~100 names together; picking a few from the list was not tested "
        "and is much noisier. No stops, no mid-month trades on <i>If the month ended today</i>, no leverage.<br><br>"
        "<b>Capital.</b> Whole shares at the current prices: about ₹10 lakh holds 97 of the 100 within a quarter of equal "
        "weight; ₹20–30 lakh holds nearly all of them closely. Gains are short-term for tax, and the record is before tax.",
        color="info")
    if prov is None or pending:              # once the month has ended there is no "if it ended today"
        return
    ui.render_section_header("If the month ended today",
                             f"Provisional, as of {E.P.dates[E.latest]:%d %b %Y}: the book changes only at the month's last session",
                             icon="compass", accent="amber")
    held = set(book["id"])
    top = prov[prov["book"]]
    would_in = top[~top["id"].isin(held)]
    would_out = book[~book["id"].isin(set(top["id"]))].merge(prov[["id", "rank"]].rename(columns={"rank": "now"}), on="id", how="left")
    c, d = st.columns(2)
    with c:
        ui.render_table_panel(small(would_in), key="ranks-win", title=f"Would enter · {len(would_in)}", context="in today's top fifth",
                              label_col="Symbol", show_index=False, sign_color_cols={"Mom 6-1"}, max_height=420)
    with d:
        v = small(would_out, extra={"Rank today": would_out["now"].astype("Int64")})
        ui.render_table_panel(v, key="ranks-wout", title=f"Would leave · {len(would_out)}", context="held, out of today's top fifth",
                              label_col="Symbol", show_index=False, sign_color_cols={"Mom 6-1"}, max_height=420)


def _universe_tab(E, book, prov, names) -> None:
    if prov is None:
        ui.render_empty_state("Not ranked yet", "The latest session cannot be ranked.")
        return
    ui.render_section_header("The NSE top 500 today",
                             f"Every member ranked as of {E.P.dates[E.latest]:%d %b %Y} · provisional until the month's last session",
                             icon="list", accent="violet")
    q = st.text_input("Find", key="ranks_find", placeholder="Symbol or company", label_visibility="collapsed")
    v = prov.assign(company=prov["id"].map(names).fillna(""))
    if q:
        m = v["symbol"].str.contains(q, case=False, regex=False) | v["company"].str.contains(q, case=False, regex=False)
        v = v[m]
    held = set(book["id"])
    view = pd.DataFrame({
        "Rank": v["rank"].astype("Int64"), "Symbol": v["symbol"], "Company": v["company"].str.title().str.slice(0, 34),
        "Score": (100 * v["pct"]).round(1), "Mom 6-1": v["mom61"].map(_pct), "Residual": v["resmom"].map(lambda x: _num(x, 2, True)),
        "Liquidity": v["liq_rank"].astype(int), "Top fifth": np.where(v["book"], "●", ""), "Held": np.where(v["id"].isin(held), "●", ""),
    })
    ui.render_table_panel(view, key="ranks-uni", context=f"{len(view)} of {len(prov)} · NSE top 500 by liquidity",
                          label_col="Symbol", show_index=False, col_precision={"Score": 1},
                          sign_color_cols={"Mom 6-1", "Residual"}, max_height=720)


def _record_tab(rec: pd.DataFrame) -> None:
    rec = rec[rec["period"].isin(PERIOD_LABEL)].sort_values("sig").reset_index(drop=True)
    ui.render_section_header("The record",
                             "Each month's book against the equal-weight NSE top 500, net of 0.80% a round trip · "
                             "the rule was fixed on 2007–16 and confirmed on 2017–26, sealed until then",
                             icon="activity", accent="emerald")
    items = []
    for p in ("design", "confirmation", "live"):
        g = rec[rec["period"] == p]
        s = _summary(g)
        if not s:
            items.append(dict(label=PERIOD_LABEL[p], value="—", subtext="starts with the first book held after Nov 2026"))
            continue
        items.append(dict(label=PERIOD_LABEL[p], value=f"{_pct(s['ann'])} / yr",
                          color_class="success" if s["ann"] > 0 else "danger",
                          subtext=f"t {_num(s['t'])} · Sharpe {_num(s['sharpe'])} · worst {_pct(s['worst'], 0)} · "
                                  f"{s['up']} of {s['years']} years up"))
    ui.render_kpi_strip(items, max_cols=3, key="kpi-ranks-record")
    cum = (1 + rec["net"]).cumprod() - 1
    fig = go.Figure()
    for p, col in (("design", "slate"), ("confirmation", "emerald"), ("live", "accent")):
        g = rec[rec["period"] == p]
        if len(g):
            fig.add_vrect(x0=g["entry"].min(), x1=g["exit"].max(), fillcolor=chart_rgba(col, 0.07), line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=rec["exit"], y=100 * cum, mode="lines", name="Cumulative excess",
                             line=dict(color=chart_color("emerald"), width=2),
                             hovertemplate="%{x|%b %Y} · %{y:.1f}%<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=chart_rgba("slate", 0.6), width=1, dash="dot"))
    fig.update_layout(title="", height=340, hovermode="x unified", showlegend=False, yaxis=dict(ticksuffix="%"))
    apply_chart_theme(fig)
    fig.update_layout(showlegend=False)         # one line, named by its panel; the theme turns legends on
    ui.render_chart_panel(fig, key="ranks-record", context="cumulative net excess over the equal-weight NSE top 500",
                          meta="grey: design · green: confirmation · blue: live")
    yr = rec.groupby([rec["sig"].dt.year, "period"]).agg(net=("net", lambda s: np.prod(1 + s) - 1),
                                                          gross=("gross", lambda s: np.prod(1 + s) - 1),
                                                          months=("net", "size")).reset_index()
    view = pd.DataFrame({"Year": yr["sig"].astype(str), "Period": yr["period"].map(PERIOD_LABEL).str.split(" · ").str[0],
                         "Net excess": yr["net"].map(_pct), "Gross excess": yr["gross"].map(_pct), "Months": yr["months"]})
    a, b = st.columns([1.1, 1])
    with a:
        ui.render_table_panel(view.iloc[::-1], key="ranks-years", title="By year", context="ranked in that year",
                              label_col="Year", show_index=False, sign_color_cols={"Net excess", "Gross excess"}, max_height=560)
    with b:
        ui.render_interpretation_card(
            "What to expect",
            "<b>It is a book, not a tip.</b> The edge is a few percent a year across about 100 names; any one of them can lag.<br><br>"
            "<b>It fades and it crashes.</b> 2024–26 was flat. On 2007–16 the rule lost about 29% to the universe in 2009, "
            "when the market rebounded from its crash and the previous year's losers led.<br><br>"
            "<b>Costs are stated.</b> 0.80% a round trip on about 3.5 replacements of the book a year; paying less keeps more "
            "(gross +9.2% a year in 2017–26).<br><br>"
            "<b>It is momentum,</b> the most documented effect in equities, measured here on every NSE stock since 2006 "
            "(delistings included), with its rules fixed before the test. studies/v15_ranks holds the protocol, the data "
            "and every number.", color="neutral")
