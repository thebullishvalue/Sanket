# v16: a book a person can run - few names, few trades

Declared before any v16 number was computed.

## Why

v15 confirmed one rule: rank the NSE top 500 every month by momentum 6-1 and residual momentum, hold the top fifth
(~100 names), equal weight, and re-form it every month. It passed (2017–26: +6.4% a year over the equal-weight 500
after costs, t = 2.75). It is also not a book most people can hold: 100 names, ~25 swaps a month, every holding
re-weighted.

The practical shape is a **small book that trades only what it must**: hold N names; each month sell only the names
that have fallen far enough down the ranks, buy the best-ranked names not held with the proceeds, leave the rest
alone. That is a different rule from the one confirmed - more concentrated, with fewer and slower changes - and a
concentrated momentum book can behave differently from a broad one (noisier; more exposed to crashes, or less). So it
is tested before it is shipped.

## The ranking (unchanged)

The live engine's (`ranks.py`, identical to the study's): the point-in-time U500, the composite of momentum 6-1 and
residual momentum ranks, ranked on each month's last session.

## The book (the rule under test)

At the first month-end: buy the N best-ranked names, equal weight, at the next session's close.
At each later month-end, ranked on its last session, traded at the next session's close:
1. **Sell** every holding whose rank is worse than K (the hold band), or that has no rank (out of the U500, no
   longer trading).
2. **Buy** the best-ranked names not held, until the book holds N again, splitting the sale proceeds equally
   between them.
3. **Leave every other holding alone.** No re-weighting: a winner is allowed to grow.

A holding that stops trading earns nothing from its last close and is sold at it (as in v15).
**Cost:** 0.40% of every rupee bought or sold (0.80% for a round trip), as in v15.

## The variants (twelve, fixed here)

| N (names held) | K (hold while rank is at most) |
|---|---|
| 10, 15, 20, 30 | N (always the top N: the most trading), 2N, 100 (the top fifth: the least trading) |

## Measures

Against the equal-weight U500 (as v15): monthly excess net of costs, its annual mean, Newey-West t (3 lags),
Sharpe of the excess, worst drawdown of the excess. Also: the book's own return a year and its worst drawdown,
buys a month, months a name is held on average, years up.

## Choosing, on 2007–2016 only

The variant with the highest t of its net excess on books entered 2007–2016 (exits by 31 Dec 2016). Where two are
within 0.1 of each other, the one with fewer buys a month.

## The second look, on 2017–2026

The chosen variant, one run, on books entered from Jan 2017 (all twelve reported beside it).
**It ships when** its net excess over the equal-weight 500 has t ≥ 2.0 and is positive in 2017–21 and in 2022–26.

This is a second look, not a pristine holdout: 2017–26 is where v15's broad book passed. What was not seen there is
this rule: how few names, how wide a band, and holding winners without re-weighting. If the chosen book fails, the
app keeps the broad book and says why the small one is not offered.
