# v32: Pragyam's Trend Reversal on Sanket's universe

Declared before any v32 number was computed.

## The question

Pragyam (13.3.0) added a fourth style, **Trend Reversal**: hold the names whose Anumaan trend tape `T` is furthest
**below** the universe's average, weighted by how far. Does it, adopted to Sanket, beat the system Sanket ships (the
Ranked Book on momentum, R0)?

## What has already been seen

* **Pragyam's evidence** (`research/tape_atlas2.py`): the 200 most liquid NSE stocks, bought on Vyapti breadth washouts
  2017-26 and **held for years**: XIRR 15.34% against Equal Weight's 10.34%. Over one year it was not ahead. On ETFs, on a
  monthly SIP, and on a round trip sold at the breadth recovery (36-82 days) it trailed. So its edge was found on
  **2017-26**, and only for long holds.
* **Sanket's own evidence on `T`** (v28, v29): over one month, inside the top fifth, a **strong** tape beat a weak one
  (+12% to +15% a year, both decades); adding `+T` to the ranking (R3) beat R0 slightly in both decades. Trend
  Reversal bets the other way. v26-v29 read `T` only at the top of the ranking; nobody has looked at the bottom of `T`
  across the U500, nor at holds longer than a month, on this data.

**So 2007-16 is the clean test** (Trend Reversal's rule was found on 2017-26 stocks). 2017-26 is a second look.
Both must pass.

## Data

v26's: NSE's own end-of-day archive 2006-26, every EQ stock including later delistings, split-adjusted. The U500 and
R0 exactly as `ranks.Engine.rank` computes them. `T`: v28's run (`engine.add_features`' `LG_Trend`), read on the
month-end session. It is Pragyam's `anumaan_trend` formula (the 63-, 126- and 252-session log moves in units of the
risk forecast, averaged); Sanket's risk forecast uses the day's range where Pragyam's falls back to closes. Not
re-fit.

A stock with no price after it stops trading is held **flat** at its last close (`ranks.Engine`). Trend Reversal buys
weak stocks, which delist in distress more often, so this flatters it. A stress case is reported (below).

## The portfolios (each month-end, over that month's U500 members with a `T` reading)

| Name | Holds |
|---|---|
| **TR** | Pragyam's `trend_reversal_weights` exactly: z = the cross-sectional z-score of −T, clipped at ±2; weight ∝ max(z, 0) |
| **TRq** | the fifth with the lowest `T`, equal weight (Sanket's top fifth turned upside down) |
| **R0** | the Ranked Book's top fifth, equal weight: what Sanket ships |
| U500 | the equal-weight U500: the benchmark |

Bought at the close of the session after the month-end, as the Ranked Book is. 0.40% on every rupee bought or sold.

## Q1: Sanket's use, re-formed monthly

Held to the next month's entry, then re-formed. Turnover = Σ|w_new − w_old| (for R0 this is `Engine.live_record`'s
count). Monthly net excess over the U500; difference TR − R0 and TRq − R0; Newey-West t, 3 lags.

**Bar:** TR − R0 (or TRq − R0) positive with t ≥ 2.0 on books entered 2007-16 **and** on books entered 2017-26.

## Q2: Trend Reversal's own use, bought and held

A cohort is bought at every month-end and held, untouched, for **H = 24 months** (primary), 12 and 36 (reported).
0.40% in, 0.40% out. Per cohort: annualised return, (1 + r)^(12/H) − 1, for TR, TRq, R0 and U500. Mean annualised
difference TR − R0 across cohorts; Newey-West t with H lags (the cohorts overlap). Cohorts grouped by entry: 2007-16
and 2017 onward (those whose hold ends by the data's end).

**Bar:** at H = 24, TR (or TRq) − R0 positive with t ≥ 2.0 in both cohort groups.

**Stress (reported with the bar):** a name that stops trading during a hold and never trades again in the data is
counted at −100%. If a pass becomes a fail under it, the result is called fragile.

## What a pass changes

Nothing is shipped from this study. A pass in Q1 would make Trend Reversal a candidate for a second record beside R0
(as R3 is), forward-tested from 2027. A pass in Q2 only would say it belongs in a long-hold use, which Sanket does not
have. A fail in both: Trend Reversal stays a Pragyam style.

This is research on past data, not advice on any trade.
