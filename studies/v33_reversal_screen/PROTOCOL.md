# v33: Trend Reversal as the Signal Screen's logic

Declared before any v33 number was computed.

## The question

Pragyam's Trend Reversal buys the names whose trend tape `T` is furthest **below** average. Sanket's Signal Screen
does the opposite: set P ▲ needs `T ≥ 1` (a dip in a strong trend), set L ▼ needs `T < 0`, and the screen lists the
long side highest `T` first. Would the screen be better with Trend Reversal's logic in its place?

## Seen already

* P ▲ and L ▼ as shipped (v20-v27): P +0.75% / +0.35% over 10 sessions (2007-16 / 2017-26), +1.38% / +0.84% over 21;
  L −0.45% / −0.29% over 10, −1.09% / −0.69% over 21. Over the equal-weight U500.
* v32 (same day): the lowest-`T` fifth of the U500, re-formed monthly, trailed the U500 by 8-10% a year; the
  strongest-`T` order is v21's (+15.1% a year, 2017-26). So the **order** question is close to answered: it is
  re-measured here on the screen's own daily terms, not decided afresh.
* Not seen: any event set with Trend Reversal's tape condition.

## Data

v26's (NSE archive 2006-26, all EQ stocks including delistings, split-adjusted, open/high/low). The ledger
(`ledger.compute` through `engine.add_features`, default settings, daily) run once more on every stock ever in the
U500, keeping its exported readings. U500 membership, the market (equal-weight U500), forward returns from the close
after the signal: all exactly v26 / v30.

## The candidates (each a change to one rule; everything else as shipped)

| Set | Fires when |
|---|---|
| **P** (shipped) | the column crosses below zero, `T ≥ 1` |
| **P-TR** ▲ | the column crosses below zero, `T ≤ −1`: a dip in the weakest trends, Trend Reversal's side |
| **L** (shipped) | the column flips down below the midline, risk calm and not rising, the ladder down, `T < 0` |
| **L-TR** ▼ | the same, with `T ≥ 0` in place of `T < 0`: Trend Reversal's short side is the strong trend |

The screen's **order** (long side): highest `T` first (shipped) against lowest `T` first (Trend Reversal), measured as
the fifth of the U500 at the head of each order, formed every session, held 10 and 21 sessions.

## Measure

Per signal date, the mean excess of that day's events over the market for 10 and 21 sessions; Newey-West t with h
lags; split 2007-16 and 2017-26. Costs reported at 0.40% and 0.80% a round trip, as v30.

## The bar (a candidate replaces the shipped rule only if all hold)

* **P-TR:** excess > 0 with t ≥ 2.0 at 21 sessions in **both** decades, **and** its mean excess above P's in both
  decades at 10 and 21 sessions.
* **L-TR:** excess < 0 with t ≤ −2.0 at 21 sessions in both decades, **and** below L's in both decades at 10 and 21.
* **Order:** the lowest-`T` fifth's excess above the highest-`T` fifth's, t ≥ 2.0 at 21 sessions, in both decades.

2007-16 is the clean decade for Trend Reversal (its Pragyam evidence is 2017-26); both must pass. A pass would be
recorded and forward-tested, not shipped at once (as R3).

This is research on past data, not advice on any trade.
