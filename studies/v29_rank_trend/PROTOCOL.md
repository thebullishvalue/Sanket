# v29: ranking on momentum and the trend tape together

Declared before any v29 number was computed.

## Where the question comes from (and what has already been seen)

The Ranked Book ranks the NSE top 500 each month by the average of two cross-sectional ranks, momentum 6-1 and
residual momentum, and holds the top fifth (v15) or 20 names from it (v16). v28 found that inside the top fifth, names
whose trend tape (`LG_Trend`, Sanket's `engine.add_features`) read 1 or more beat the rest by +12.3% a year (t 2.2,
2007-16) and +15.4% (t 2.9, 2017-26). But a filter on the 20-name book's buys did not help: 79% of the names ranked
1-20 already had a strong tape, and the weak tapes sat lower in the top fifth. v28's README named the next question:
rank on momentum and the tape **together**, so that the tape can move names up and down the ranking instead of only
vetoing the top.

**Seen already, so 2017-26 is a second look, not a clean holdout:** v28's Q1 on both decades (the tape separates names
inside the top fifth by the cut of 1), its Q2 (filters on the 20-name book), and the 20-name book's record on this
data. Not seen: any ranking that uses the tape, the top fifth it would choose, and any book built on it. The choice
below is made on 2007-16 alone, and the 2017-26 bar is reported by halves so that one strong stretch cannot carry it.

## Data

v26's: NSE's own end-of-day archive 2006-26, every EQ stock including later delistings, split-adjusted, ISINs joined
across face-value splits, open/high/low as ratios to the close. The U500, momentum 6-1 and residual momentum exactly
as `ranks.Engine.rank` computes them. The tape: v28's run (`engine.add_features`, default settings, daily, on each
stock's full history), read on the month-end session the ranking is made on.

## The rankings (three, fixed here)

Each is a score per U500 stock: the mean of the cross-sectional percentile ranks (within that month's U500) of the
characteristics it uses, over those the stock has (as `ranks.Engine.rank` treats a missing residual momentum).

| Ranking | Score |
|---|---|
| **R0** | momentum 6-1 and residual momentum: the ranking as shipped |
| **R3** | momentum 6-1, residual momentum and the tape, a third each |
| **R2** | R0's score and the tape, a half each (the tape weighs as much as both momenta together) |

The top fifth is the stocks whose score's percentile is above 0.8, as `ranks.Engine.rank`'s `book` flag.

## The books

* **Broad** (v15, `Engine.live_record`): the top fifth, equal weight, bought at the close of the session after the
  month-end and held to the close of the session after the next one; 0.40% on every rupee bought or sold.
* **20 names** (v16, as shipped): hold 20; sell names ranked worse than 100; buy the best-ranked names not held with
  the proceeds; no re-weighting; 0.40% on every rupee bought or sold. The same rule, only the ranking changes.

Excess is over the equal-weight U500 (the members at the month-end), monthly, Newey-West t with 3 lags.

## Choosing, on 2007-16 only

For R3 and R2: the broad book's monthly net excess minus R0's, on books entered 2007-16 (exits by 31 Dec 2016).
The one with the higher Newey-West t of that difference is chosen. If neither has a positive mean, nothing is chosen
and v29 stops: the ranking stays as it is.

## The bar, on 2017-26 (books entered from Jan 2017), one look at the chosen ranking

1. **Broad:** its net excess minus R0's is positive with t ≥ 2.0, and positive in 2017-21 **and** 2022-26.
2. **20 names:** the book on the chosen ranking passes the book's own bar (v16: net excess over the U500 with
   t ≥ 2.0, positive in 2017-21 and 2022-26), and its net excess over the 20-name book on R0 is positive over 2017-26.

Reported beside it, not part of the bar: every ranking on both decades for both books, the worst fall of each
(2008 included), turnover, buys a month, and how much the chosen ranking's top fifth overlaps R0's.

## What ships

* **Both parts pass:** the Ranked Book ranks on the chosen score. Its records (broad and 20 names) are rebuilt on
  it. The nightly refresh computes each candidate's tape and stores it in the bundle. The bundle holds closes only
  today, so this needs open, high and low for those names. Before shipping, the tape computed from the bundle's
  three-year window is checked against the full-history tape used here; if they disagree enough to change the top
  fifth in more than one month in ten, the change waits until that is solved.
* **Part 1 passes, part 2 fails:** the broad finding is recorded. The 20-name book, which is what the app offers,
  stays on R0.
* **Part 1 fails:** nothing changes.

Nothing is tuned after this file: no other weights, characteristics, cut-offs or horizons.
