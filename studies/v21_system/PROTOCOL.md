# v21: searching for a system that beats the live book - Sanket's ranking, Anumaan's recipes, VAAYDO's positioning

Declared before any v21 number was computed.

## The question

Free hand: any logic built from Sanket's ranking, Anumaan's readings (daily, weekly, market) and VAAYDO's option
positioning - does one beat the live book (v16: the NSE top 500 ranked by momentum 6-1 + residual momentum, hold 20,
sell outside the top 100)? A search this wide will always find a variant that looks better on the years it was
searched on, so the search is fenced: it is done on 2007-2016, and one system, chosen in code, is judged on 2017-2026
against the live book. The book keeps 20 names (the owner's choice).

## Stage 1: the ranking (793 rankings)

Twelve characteristics, each measured at the month's last session for every stock in the point-in-time U500, higher
meaning better:

| | Characteristic | Source |
|---|---|---|
| 1 | momentum 6-1 | Sanket (live) |
| 2 | residual momentum | Sanket (live) |
| 3 | momentum 12-1 | price |
| 4 | nearness to the 52-week high (close ÷ 52-week high) | price |
| 5 | daily trend tape T | Anumaan daily |
| 6 | weekly trend tape T | Anumaan weekly |
| 7 | daily exposure dial E | Anumaan daily |
| 8 | low volatility (minus the 63-session daily volatility) | price |
| 9 | short-term dip (minus the last 21 sessions' return) | price |
| 10 | ladder dip (minus daily ladX) | Anumaan daily |
| 11 | weekly surprise u | Anumaan weekly |
| 12 | daily dip (minus daily u) | Anumaan daily |

A ranking is the mean of the percentile ranks of a subset of one to four of them (the mean of those a stock has, as
the live composite). All 793 subsets are run as v16's book (N = 20, K = 100, month-end, 0.40% a side) through v18's
day-by-day simulator; the live book is the subset {1, 2}. **Chosen:** the highest t of the net excess over the
equal-weight U500 on books entered 2007-16.

## Stage 2: around the ranking (168 systems)

For the Stage-1 ranking and for the live one, every combination of:

* **a filter on what is bought** (7): none · daily T > 0 · daily T ≥ −0.5 · daily risk not stressed · weekly T > 0 ·
  within 30% of the 52-week high · daily E ≥ 0.5. A reading a stock does not have does not exclude it.
* **when it is bought** (4): at the month-end trade · at the close after the first session (from the month-end on)
  with daily u < 0 · after daily u crosses below 0 · after the close is below Anumaan's midline. Until then the money
  waits in cash (6% a year); a name not bought by the next month-end is dropped and that month-end picks again.
* **how much is invested** (3): all of it · the market's Anumaan exposure dial (equal-weight U500 index) · half when
  the market's Anumaan trend tape is below 0.

**Chosen:** the highest 2007-16 t of the net excess.

## Stage 3: how often (2)

The Stage-2 system ranked and traded monthly, or also at mid-month (ranked 10 sessions after the month-end, the same
sell band and buy rule). **Chosen:** the higher 2007-16 t.

## The judgement: the chosen system against the live book, 2017-2026, once

**Superior (ships)** when, on books entered 2017-2026, all of:

1. its net excess over the equal-weight U500 is higher than the live book's, and still passes v16's bar (t ≥ 2.0,
   positive in 2017-21 and 2022-26);
2. its Sharpe is higher;
3. its worst fall is no deeper;
4. its monthly return minus the live book's is positive in 2017-21 and in 2022-26;
5. that monthly difference has a Newey-West t (3 lags) of at least 1.65.

If 1-4 hold and 5 does not, it is reported as **better on 2017-26 but not proven**, and does not ship.

Also reported: the top 20 of each stage with their 2017-26 results, and how a stage's 2007-16 ordering carries into
2017-26 (rank correlation), so the reader can see how much of each stage is search luck.

## Stage 4: VAAYDO (Jul 2019 - Nov 2026 only: its option data starts in 2019, and covers F&O stocks)

On the chosen system and on the live book, the F&O names among the buy candidates (point-in-time F&O list, v17)
judged by VAAYDO's option-positioning score (`vaaydo/signal.py`, the latest session at or before the month-end):

* none · **veto** the bottom fifth of the score · **require** the top half · **blend**: for F&O names the ranking's
  percentile and the option score's percentile (among F&O names) averaged; others unchanged.

Searched on Jul 2019 - Dec 2022, judged on Jan 2023 - Nov 2026. **Adds to the system** when, in the judged window, its
Sharpe is higher and its monthly difference against the same system without VAAYDO is positive in both windows.
(Three and a half years each: this can show a direction, not prove one.)

## What ships

Only a system that is superior by the five tests. Every stage is written up whatever it shows.
