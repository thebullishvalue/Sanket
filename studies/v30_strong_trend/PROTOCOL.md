# v30: a stronger trend cut-off for P ▲ - does it pick the better pull-backs?

Declared before any v30 number was computed.

## Where the question comes from (and what has already been seen)

Set P fires when the trend tape (`LG_Trend`) is at 1 or more and the surprise column crosses below zero. The 1 was
chosen in v20 and has held in both decades (v23, v27). v26 asked whether P ▲ names with a strong trend (≥ 1.785) **and**
top-fifth momentum beat the rest, and split the answer by its two halves:

| U500, P ▲ names, 10 sessions, per date | 2007-16 | 2017-26 |
|---|---|---|
| strong trend (≥ 1.785) over every P ▲ | +0.33% (t 2.0) | +0.57% (t 3.5) |
| top-fifth momentum over every P ▲ | +0.13% (t 1.6) | +0.02% (t 0.4) |

So the trend half carried v26's selection. That split was read **after** v26's results, and 1.785 itself came from a
quick test on today's F&O stocks (the top fifth of P events' trend there). On the NSE top 500 (U500) and on the F&O
list, the comparison has therefore been **seen in both decades**: repeating it on that data cannot confirm anything.

**Not seen:** any P ▲ result on NSE stocks outside the U500. This study tests the cut-off there, fixed at 1.785 and
not re-chosen, and reports the U500 beside it as the reference it is.

## Data

v26's: NSE's own end-of-day archive Jan 2006 - 21 Dec 2026, every EQ stock including later delistings, returns from
NSE's adjusted previous close, ISINs joined across face-value splits (v26's `split_links`), open/high/low as ratios to
the close, moves beyond ±40% dropped (v15).

* **U500** (reference): `ranks.Engine`'s members at each month-end, used until the next.
* **N500** (the test): at each month-end, the stocks that pass the U500's own filters (≥ 252 sessions of history,
  close ≥ ₹20, a 126-session median traded value) ranked **501 to 1000** by that median value, used until the next
  month-end. In early years fewer than 1,000 stocks may qualify; N500 is then ranks 501 to the last, and its median
  size per year is reported.
* **Market:** the equal-weight return of each universe's members at the latest month-end (as `ranks.Engine._market`).

## The signal and the groups (all fixed)

**P ▲** is Sanket's set P exactly as the app computes it (`engine.add_features`, default settings, daily) on each
stock's split-adjusted bars, every stock ever in either universe. An event counts on a session the stock is a member
of the universe being tested. **T** is `LG_Trend` on the signal bar.

| Group | Events |
|---|---|
| G0 | every P ▲ |
| **GS** | P ▲ with T ≥ 1.785 - the strong pull-backs |
| GW | P ▲ with 1 ≤ T < 1.785 - the rest |
| CS | **control:** member stock-days with T ≥ 1.785 and **no** P ▲ that day |

## Measures

From the close of the session after the signal to the close 10 sessions later (the screen's hold), and over 21 for
information. **Excess** = the stock's return minus its universe's equal-weight market over the same window. Events
are averaged per signal date, and a dated series' mean is tested with a Newey-West t, lags = the horizon (v23, v26). A
difference between groups is taken per date where both have events, then averaged the same way. Gross; net of 0.40%
(cash, v16) and 0.80% (the Ranked Book's cost) reported beside.

Periods: **2007-2016** and **2017-2026**.

## The questions and the bar (N500, 10 sessions)

* **Q1, does the cut-off separate?** GS minus GW is positive in 2007-16 **and** 2017-26, with t ≥ 2.0 in 2017-26.
* **Q2, do the strong pull-backs earn?** GS's excess (gross) is positive in both decades, t ≥ 2.0 in 2017-26.
* **Q3, information, not a bar:** GS minus CS - does the dip add to a strong trend, or do strong-trend names do as
  well on any day (v26's finding for trend and momentum)? It is not a bar because the marker below answers "which of
  the names on screen", not "whether to wait for P". If it is near zero the marker's tooltip says so.

Reported beside, as information: the same three on the U500 (seen) and GS minus G0 on both universes; P ▲ events by
trend band, T in [1, 1.25), [1.25, 1.5), [1.5, 1.785), [1.785, 2.25), 2.25 and above, on both universes (to see
whether the separation rises with T or sits at one step); how often one GS and one GW event beat the market, and
their medians.

## What ships

* **Q1 and Q2 pass:** the Signal Screen marks P ▲ names with T ≥ 1.785 as **strong** in the Pull-backs table (the
  Trend cell, with a tooltip giving this study's numbers). P's own rule is unchanged: it still fires at 1, the
  Watchlist and the Anumaan mark do not move, and no name is hidden. The tables already list P names by T, highest
  first, so nothing is re-ordered.
* **Q1 passes, Q2 fails:** nothing ships. The strong names separate from the rest but do not earn on their own.
* **Q1 fails:** nothing ships. The U500's separation did not carry to the next 500 names.

Moving P's own threshold from 1 is out of scope: the mark is shared with Anumaan and the Indicator terminal, and 1 has
a two-decade record of its own.

This is research on past data, not advice on any trade.
