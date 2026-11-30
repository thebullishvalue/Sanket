# v18: running the 20-name book as a trading system - exits, risk and position keeping

Declared before any v18 number was computed.

## Why

The live book (v16: hold 20 of the NSE top 500 ranked by momentum 6-1 + residual momentum; each month sell what has
fallen out of the top 100, buy the best-ranked not held, leave the rest alone) has no stop. A holding can fall 20%,
30%, more, and is kept as long as its rank stays in the top 100. A trader would not run a book that way. v18 treats
the live book as the pilot and tests, from every side a trader or a book-keeper would look at it, whether a rule
improves it: exits on single holdings, risk on the whole book, and how positions are sized and kept.

The baseline is the live book exactly as it runs (`studies/v16_practical`, N = 20, K = 100), re-simulated day by day.
Nothing in the ranking changes.

## Data and execution

The v15 panel (every NSE EQ stock since 2006, by ISIN), plus each session's **open and low** from the same NSE files,
put on the panel's split-adjusted price scale (`adjusted price × open/close`, `× low/close`).

* **Month-end trades** as v16: ranked on the month's last session, traded at the next session's close.
* **Stop orders** (rules B1-B4) work as a standing stop-loss order (SL / GTT) placed each evening from closing prices
  known that evening: on session t the order fills if the session's low reaches the stop level, at the stop level, or
  at the open if the stock opened below it (a gap fills at the open, never at the level).
* **Close rules** (B5) are read at the close and sold at the next session's close.
* **Costs:** 0.40% of every rupee bought or sold (as v15/v16); stop fills pay another **0.25%** of slippage.
* **Cash** (left by an exit until it is re-used, or held by a risk rule) earns **6% a year** (Indian liquid funds and
  T-bills averaged roughly that over 2007-26). Every table is also reported with cash at 0%.
* A stock that stops trading is flat from its last close and leaves at the next month-end, as v15/v16.

## Measures (for every variant)

* **Book:** return a year, **Sharpe** (monthly returns over cash at 6%, annualised), **worst fall** (on the daily value
  of the book), worst month.
* **Against the equal-weight U500** (as v15/v16): net excess a year, Newey-West t (3 lags), 2017-21 and 2022-26.
* **Trades:** trades a year, exits by the rule a year, win rate, average win and loss, worst single trade, share of
  trades closed below −20%, days held, costs a year.

## Part A: anatomy of the live book's trades (information, no verdict)

Every position the baseline opened, 2007-2026: its result, its worst close against the entry price (MAE) and its best
(MFE), days held. How many touched −10 / −15 / −20 / −25 / −30% while held; of those, how they ended and what share of
the book's profit came from positions that were once that far down. This is the direct answer to "it held something
at −20%": how often that happens and what holding it cost or earned.

## Part B: exits on single holdings (76 variants)

| Rule | Fires when | Levels |
|---|---|---|
| B1 fixed stop | price falls s below the entry price | s = 10, 15, 20, 25% |
| B2 trailing stop | price falls s below the highest close since entry | s = 15, 20, 25, 30% |
| B3 volatility trailing stop | price falls m × σ × √21 below the highest close since entry (σ: the stock's daily volatility over the 63 sessions before the buy, fixed at the buy) | m = 1.5, 2, 2.5, 3 |
| B4 monthly stop | price falls s below the month's rebalance close (or the buy close, if bought later in the month) | s = 10, 15, 20% |
| B5 trend exit | the close is below its 50- / 100-session average | 50, 100 |
| B6 month-end loss cut | at the month-end rebalance, the holding is s below its entry price (checked monthly only) | s = 10, 20% |

Each rule is crossed with:

* **What happens to the money** - *cash*: it waits in cash for the month-end rebalance, which fills the slot by the
  usual rule; *refill*: on the exit day, at the close, it buys the best-ranked name of the latest month-end ranking that
  is not held and was not exited since that ranking.
* **Re-entry** - *free*: an exited name may be bought again at any later month-end the rule picks it; *wait*: it sits
  out the first month-end after its exit.

(B6 acts at the rebalance itself, so its *cash* and *refill* are the same book.)

## Part C: risk on the whole book (8 variants)

Each month-end the book holds a fraction x of its value (the baseline's names in the baseline's proportions) and the
rest in cash; changing x costs 0.40% of the change.

| Rule | x | Levels |
|---|---|---|
| C1 volatility target | min(1, T / the book's annualised volatility over the last 126 sessions) | T = 15, 20, 25, 30% |
| C2 market trend | 0 (C2a) or ½ (C2b) when the equal-weight U500 closes below its 200-session average at the signal; else 1 | - |
| C3 drawdown brake | ½ while the book is more than D below its peak at the signal; else 1 | D = 15, 25% |

## Part D: sizing and keeping positions (6 variants)

| Rule | Change to the baseline |
|---|---|
| D1 inverse-volatility buys | the money for a month's buys is split in proportion to 1/σ (63 sessions), not equally |
| D2 trim winners | at each rebalance a holding above c × the equal share (1/20 of the book) is cut back to the equal share; the money joins the month's buys (or, with none, goes pro rata to the other holdings) | c = 2, 3 |
| D3 equal weight monthly | every holding is reset to 1/20 of the book at each rebalance (the opposite of letting winners run) |
| D4 do not chase | a candidate more than X above its 50-session average at the signal is skipped; the next-ranked is bought instead | X = 25, 40% |

## Choosing, on 2007-2016 only

In each of B, C and D: the variant with the **highest Sharpe** of the book on books entered 2007-2016 (exits by 31 Dec
2016); among those within 0.03 of it, the one with the smallest worst fall. If the chosen variant does not have a
higher Sharpe **and** a smaller worst fall than the baseline on 2007-2016, the part has failed.

## The second look, on 2017-2026

The chosen variant of each part, one run, on books entered from Jan 2017, against the baseline on the same months.
**It ships when, on 2017-2026:**

1. the book's Sharpe is higher than the baseline's, **and**
2. its worst fall is no deeper than the baseline's, **and**
3. its net excess over the equal-weight U500 still passes v16's bar (t ≥ 2.0; positive in 2017-21 and in 2022-26).

If more than one part passes, their combination is run once; it ships if it passes the same bar against the baseline
and has a higher 2017-26 Sharpe than each passing part alone; otherwise the best passing part ships alone.

**Sensitivities** for each chosen variant (reported beside it, not part of the verdict): cash at 0%; costs at 0.60%; a
stop read at the close and sold at the next close instead of a standing order; stops checked only on Fridays.

## What ships

A passing rule changes how the live book is run (its state is re-derived from the study with the new rule, as v16's
was). If no exit passes, the write-up says what a stop costs this book, so a trader who wants one anyway knows the
price. Every result is written up beside this protocol whether or not it ships.
