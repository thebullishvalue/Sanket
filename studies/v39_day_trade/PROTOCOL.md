# v39: the owner's condition, and every variation of it, as a one- or two-day trade

Written on 30 Dec 2026, before any one- or two-day number was computed.

## The question

A signal at today's close, traded at **tomorrow's open**, and closed at one of three moments:
**A** tomorrow's close · **B** the open of the day after · **C** the close of the day after.
Does v36's condition, or any variation of it, make money that way after costs?

## The variations

| Parameter | States |
|---|---|
| Ladder | **inside** · rungs above only · rungs below only · any |
| Trend tape | **flat** · up · down · any |
| 50-day average | **above** · below · any |
| Histogram | **above zero** · not above · any |
| Risk momentum | **rising** · steady · falling · any |
| Risk rank | calm · **normal** · stressed · any |

4 × 4 × 3 × 3 × 4 × 4 = 2,304 variations (the owner's in bold), each bought or sold short, for three exits. Cuts as the script's own
(v36). All six tapes must have a reading. A signal is every evening the condition holds.

## Data and measure

v35's data. **F&O members, point in time**: what the owner screens, the cheapest to trade, and the only stocks that can be held short
overnight. The 500 are shown beside it. A day without a recorded open is dropped, and so is an entry day on which the stock never moved
(high = low: locked at its limit, no fill). Each signal date's trades are averaged; then the dates; Newey-West t with 5 lags.
**Judged on the money made: raw return less 0.10% a round trip** (v26's figure for F&O: charges and a little slippage; 0.20% also
shown), not the excess alone, since a day trade is not a choice between stocks. The excess over the average F&O stock in the same hours is shown as well.

## The bar

* **The owner's condition, bought**: net > 0 with t ≥ 2.0 in 2007-16 **and** in 2017-26, at an exit.
* **The variations**: for each exit and each side, the one with the highest t of net return on 2007-16, among those with at least 500
  trades on 250 dates. These six are checked on 2017-26. One passes only if there its net return has **t ≥ 2.64** (six are tried), is
  positive in both 2017-21 and 2022-26, and its trades beat the average F&O stock in the same hours with t ≥ 2.0.
* **Luck**: the whole search repeated 200 times with the readings slid against the returns, to show what the best of so many looks like
  when there is nothing to find.

## Reported, not judged

Each single state for each exit; P and L traded the same way; the average F&O stock in the same hours.

A pass would be recorded live first. 2017-26 has been read many times, though not at this horizon.
This is research on past data, not advice on any trade.
