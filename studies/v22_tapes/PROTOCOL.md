# v22: a system built on Anumaan's tapes, against the live book

Declared before any v22 number was computed.

## Why, and the problem with the evidence

v21 found that Anumaan's daily trend tape, used alone as a ranking, earned more than the live ranking in both decades
(2007-16 +13.9% a year over the equal-weight U500, t 1.88; 2017-26 +15.1%, t 3.03). So: does a system built on the
tapes - ranked by them, held and sold by them - beat the live book?

That 2017-26 number has now been seen, so 2017-26 on the U500 is no longer a clean test for a tape system. v22 therefore
judges the chosen tape system twice: on the U500 2017-26 as before (contaminated, reported as such), and on data no
study has touched: **the next 500 stocks by liquidity** (ranked 501-1000, point in time), in both decades.

## The tapes (anumaan.pine defaults; daily unless said)

* **Trend tape** T: the 3-, 6- and 12-month move in units of risk. Weekly T: the same on weekly bars.
* **Ladder tape** ladX: the surprise at four horizons, as a share of its band (positive = stretched up).
* **Exposure dial** E: risk × trend, 0 to 1.
* **Risk tape**: calm / normal / stressed (risk forecast against its own history).

## The systems (56)

Every combination of:

* **Ranking** (7), the mean of the percentile ranks: T · weekly T · T + weekly T · E · T + E · T + ladX ·
  T + weekly T + E.
* **Holding and selling** (4): v16's band (sell when ranked below 100) · sell when T < 0 (read at month-end) · sell when
  T < 0.5 (month-end) · sell at the close after T < 0 on any day (the slot is refilled at the next month-end). In
  every rule a stock that leaves the universe is sold at the month-end.
* **Buying** (2): any of the best-ranked · only those whose risk tape is not stressed.

Each holds 20 names, buys the best-ranked not held at month-end, splits the money equally, and leaves the rest alone
(as v16). 0.40% a side; cash 6% a year. v18's day-by-day simulator; the live book reproduces to the decimal.

**Chosen:** the highest t of the net excess over the equal-weight U500 on books entered 2007-16.

## The judgement

**A · U500, 2017-26 (contaminated for the trend tape):** v21's five tests against the live book: higher excess that
still passes v16's bar; higher Sharpe; no deeper worst fall; ahead in 2017-21 and in 2022-26; paired monthly
difference with Newey-West t ≥ 1.65.

**B · the next 500, 2007-16 and 2017-26 (untouched):** the chosen tape system and the live rule (momentum 6-1 +
residual momentum, the same band rule) run on stocks ranked 501-1000 by liquidity, each against the equal-weight next
500. **Replicates** when the tape system's excess is higher than the live rule's **in both decades** and the paired
monthly difference is positive in both.

**Superior (ships)** only if A passes all five tests and B replicates. If B replicates and A passes 1-4, it is
**better but not proven**. Every one of the 56 is reported on all three data sets.
