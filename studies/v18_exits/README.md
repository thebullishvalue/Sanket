# v18: the 20-name book as a trading system - stops, book risk and position keeping

The live book (v16) has no stop: a holding is kept while it ranks in the top 100, however far it has fallen. v18
asked, from every side a trader or a book-keeper would look at it, whether a rule makes it better: **76 exit rules on
single holdings, 8 risk rules on the whole book, 6 ways to size and keep positions**, all fixed in `PROTOCOL.md`
before any number was computed. Stops were simulated as real standing SL/GTT orders on each day's low (a gap fills
at the open, never at the stop), with 0.25% slippage on top of the 0.40% cost.

**Nothing passes.** The live book keeps its rule. Full tables: `out/results.md`; the trades: `out/anatomy.md`.

The baseline is the live book re-simulated day by day; it reproduces v16 to the decimal (2017–26: Sharpe 0.84, worst
fall −37%, +12.6% a year over the equal-weight 500, t 2.46).

## A · What the live book's trades look like (912 trades, 2007–2026)

| | |
|---|---|
| Win rate | 53% |
| Average win / average loss | +43.8% / −18.6% |
| Profit factor | 2.69 |
| Median days held | 98 |
| Share of all net trade returns made by the best tenth of trades | 103% |
| Trades that were 20% below entry at some close | 31% |
| ... of which ended positive | 13% |
| ... whose final exit beat a sale at exactly −20% | 45% (median end −21%) |

A momentum book is a few big winners paying for many small and medium losers. A holding at −20% usually does not
come back, but selling it at −20% is not better either: on average it ends at about −21%, a coin flip **before** the
stop's costs, its gaps and buying the name back when it ranks again.

## B · Stops on single holdings: every one costs the book

| 2017–26 (books entered) | Sharpe | Worst fall of the book | Excess / yr | Worst trade |
|---|---|---|---|---|
| **live book (no stop)** | **0.84** | **−37%** | **+12.6%** | −78% |
| fixed stop −25% | 0.79 | −38% | +11.8% | −31% |
| fixed stop −20% | 0.76 | −40% | +10.7% | −29% |
| fixed stop −15% | 0.64 | −44% | +7.5% | −26% |
| trailing stop −20% | 0.45 | −46% | +2.0% | −27% |
| trailing stop −15% | 0.31 | −47% | −2.1% | −24% |
| monthly stop −10% (Han-Zhou-Zhu) | 0.38 | −47% | −0.4% | −24% |
| close below 50-day average | 0.53 | −41% | +0.7% | −34% |
| month-end cut at −20% | 0.82 | −40% | +12.1% | −49% |

(cash variants, free re-entry; all 76 in `out/results.md`.) On 2007–16 no stop order (fixed, trailing, volatility or
monthly) beat the baseline's Sharpe; the month-end −20% cut tied it (0.52). The
protocol's choice there, *sell when the close is below its 100-day average*, cut 2008's fall (−75% → −59%) and then
gave up most of the edge on 2017–26 (excess +4.8%, t 0.84). **Fails.**

Why stops hurt this book:

* **They cap the trade, not the book.** A stop turns the worst trade from −78% into about −29%, but the book's worst
  fall gets *deeper* (−37% → −40% at −20%). The book's big falls are market-wide (2008–09, 2020, 2022, 2025): every holding drops
  together, the stops sell near the low, and the rebalance buys back the same leaders higher up.
* **Momentum leaders are volatile.** 57% of trades are 10% under water at some close, 31% are 20% under. Tight stops
  (trailing 15-20%, monthly 10%) sell the future big winners on an ordinary pull-back; those winners are the whole
  profit (the best tenth make 103% of it), so the excess goes to zero.
* **Every exit is a round trip.** Stops add up to ~90 trades a year at 0.65% out and 0.40% back in.

## C · Risk on the whole book: smaller crashes, much smaller returns

| | 2007–16 Sharpe | worst | 2017–26 Sharpe | worst | 2017–26 excess / yr |
|---|---|---|---|---|---|
| live book | 0.52 | −75% | 0.84 | −37% | +12.6% |
| volatility target 15% (chosen) | 0.67 | −40% | 0.70 | −36% | +2.5% |
| volatility target 25% | 0.61 | −61% | 0.77 | −38% | +9.5% |
| half when the market is below its 200-day average | 0.51 | −62% | 0.83 | −30% | +8.7% |
| drawdown brake at −25% | 0.58 | −56% | 0.75 | −37% | +9.6% |

The volatility target nearly halves 2008's crash but held 61% on average in 2017–26 and gave up four-fifths of the
excess. **Fails.** (The market-trend half is the nearest miss: same Sharpe and a shallower worst fall in 2017–26, but
it failed 2007–16 and costs about 4% a year of excess. It is the one worth watching, not shipping.)

## D · Sizing and keeping positions: let winners run, equal weight is fine

Inverse-volatility sizing (chosen on 2007–16) matched the baseline in 2017–26 (Sharpe 0.83 vs 0.84) and **fails**.
Trimming big winners or resetting to equal weight every month did not help (monthly equal weight was the worst on
2007–16: Sharpe 0.40); skipping stretched names did not help either. v16's "leave winners alone" is right.

## What it means for the live book

* **The position size is the stop.** Each name is 1/20 of the book: a holding at −20% costs the book 1%. Nothing
  tested here manages that loss better than the rank rule does.
* **The risk to manage is the book's crash, not the single name.** Every tool that cut it (volatility target, trend,
  brake) cut 2017–26's return by more than it saved. Tested, fails the bar.
* **If a trader wants a hard stop anyway**, this is its price on 2017–26 (excess a year given up, against the book's
  +12.6%): month-end cut at −20%: ~0.5%; a −25% GTT stop: ~0.8%; a −20% GTT stop: ~1.9%; anything tighter or trailing:
  most or all of the edge.

## Files

`ohl.py` (each session's open and low as ratios to the close, keyed as the v15 panel), `run.py` (the day-by-day
simulator, all parts, choices and verdicts in code), `out/`.
