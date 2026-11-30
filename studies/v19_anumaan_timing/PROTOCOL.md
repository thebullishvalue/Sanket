# v19: Anumaan's tapes and surprise column as entry and exit timing for the 20-name book

Declared before any v19 number was computed.

## The idea under test

On a chart, Anumaan often shows a turn early: the two upper tapes go (or already are) green and the surprise
histogram crosses above zero just as a move starts. The live book buys only at month-end, often after the move has run.
Does this signal have an edge on its own, and does it give the book a better entry (or exit) than its delayed one?

## The readings (anumaan.pine, script defaults, H = 10)

Computed with the Indicator terminal's bar-for-bar port (`terminal/engine/anumaan.py`) on each stock's split-adjusted
daily bars (`signals.py`), for every stock that was ever in the point-in-time U500.

* **Trend tape** (inner): T, the 3-, 6- and 12-month trend in units of risk. Green when T > 0.
* **Stretch-ladder tape** (outer): ladX, the surprise at H/2, H, 2H and 4H as a share of its band. Green when ladX > 0.
* **Histogram**: u, the 10-bar move over its risk forecast (the surprise column).

**Long trigger** on session t: the trend tape **or** the ladder tape is green at t, and u crosses up (u[t−1] < 0 ≤ u[t]).
**Short trigger**: the trend tape or the ladder tape is red, and u crosses down (u[t−1] ≥ 0 > u[t]).
A trigger is read at the close of t and acted on at the close of t+1.

## Part A: the signal on its own (information, with a bar)

Every trigger on a stock in the U500 of the latest month-end, 2007-2026. Its return from the close of t+1 over the
next 5, 10, 21 and 63 sessions, minus the equal-weight U500's over the same sessions. Mean per trigger; t from the
daily average across triggers, Newey-West with lags equal to the horizon. Beside it: the unconditional stock-day, the
cross alone (no tape condition) and the tapes alone (green or red with no cross).

**The long trigger has an edge** when its 10-session excess is positive in 2007-16 and in 2017-26, with t ≥ 2.0 in
2017-26. **The short trigger has an edge** when its 10-session excess is negative in both, with t ≤ −2.0 in 2017-26.

## Part B: timing the book's buys (4 variants)

The book's ranking, sells and slots are unchanged (v16: N = 20, K = 100). A name the month-end picks to buy is bought
when Anumaan says so instead of at once; its share of the money waits in cash (6% a year) meanwhile. A name not
bought by the next month-end is dropped, and that month-end picks again by the usual rule.

| Variant | Bought at the close after |
|---|---|
| B1 cross | the first long trigger on or after the month-end |
| B2 state or cross | the month-end if the long state already holds (a tape green and u ≥ 0), else the first long trigger |
| B3 cross, solid tape | as B1, with "green" meaning solid: T > 0.5, or the ladder leaning up with a rung outside its band |
| B4 state or cross, solid tape | as B2, with solid green |

Also reported: how much lower (or higher) the timed buys paid than the month-end price, and the share never bought.

## Part C: the short trigger as an exit (4 variants)

A holding is sold at the close after a short trigger; the rank rule still applies at each month-end.

| Variant | Fires on | The money |
|---|---|---|
| C1 | the short trigger (either tape red) | waits in cash for the month-end |
| C2 | the short trigger (either tape red) | buys the best-ranked name not held, at once |
| C3 | the short trigger with **both** tapes red | waits in cash |
| C4 | the short trigger with **both** tapes red | buys at once |

An exited name may be bought again from the next month-end.

## Part D: the Anumaan-timed book (1 variant, fixed here)

B1's entry and C1's exit together: the month-end ranking chooses what, Anumaan chooses when.

## Choosing and the bar (as v18)

Costs 0.40% a side; cash 6% a year (also reported at 0%). In B and C: the variant with the highest Sharpe on books
entered 2007-16 (within 0.03: the smaller worst fall); it must beat the baseline's Sharpe and worst fall there. D is
judged as it stands. **A variant ships when, on 2017-26,** its Sharpe is higher than the live book's, its worst fall no
deeper, and its excess over the equal-weight U500 passes v16's bar (t ≥ 2.0, positive in 2017-21 and 2022-26).
Every result is written up whether or not it ships.
