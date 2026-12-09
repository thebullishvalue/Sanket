# v25: green tapes, a volume surge and a green candle

Declared before any v25 number was computed. No search: the condition is the user's, as given.

## The signal (S), on each top-500 stock-day 2007-26 (v20's rows, anumaan.pine defaults, daily bars)

All four on the same bar:

1. **Trend tape green:** T > 0.
2. **Ladder tape green:** ladX > 0 (the ladder defined).
3. **Volume surge:** volume ≥ 3 × its 20-bar simple average, today included (Pine's `volume >= 3 * ta.sma(volume, 20)`).
   Volume is split-adjusted: the day's traded value ÷ the split-adjusted close, so a split never reads as a surge.
4. **Green candle:** close > open.

## Comparisons (same rows, same measures)

| Name | Condition |
|---|---|
| G | trend and ladder green (1-2), every such day |
| G + candle | 1, 2, 4 |
| G + surge | 1, 2, 3 |
| Surge + candle, no tapes | 3, 4 |
| **S** | 1-4 |
| P ▲ (reference) | T ≥ 1, u crosses below 0 |

Sensitivity (reported, not used to judge): the surge at 2× and 5×.

## Measures (as v23)

Excess over the equal-weight top 500 over 10, 21 and 63 sessions, from the close after the signal; the same from the
next session's open (how the Signal Screen trades). Raw 21-session return. Mean of the daily average, Newey-West t with
lags = horizon. 2007-16 and 2017-26 separately; signals per stock per year.

## The bar

S **works** if its 21-session excess (from the close after) is positive with t ≥ 2.0 in both decades **and** above
G's in both decades (the surge and candle add something to the tapes). S **beats P** if, in addition, it is above P's
in both decades.
