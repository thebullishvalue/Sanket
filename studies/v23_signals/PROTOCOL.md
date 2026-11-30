# v23: Anumaan's triangle against the signals v19-v20 found

Declared before any v23 number was computed. No search: every signal below is already defined.

## The signals, on each U500 stock-day 2007-2026 (v20's rows, anumaan.pine defaults)

| Signal | Side | Definition |
|---|---|---|
| **Triangle up** (the script's) | long | `provenUp`: the chart enters a trend × band state its own ledger has proven positive (z ≥ 2) |
| **Triangle down** (the script's) | short | `provenDn`: enters a state proven negative (z ≤ −2) |
| Dip in a strong trend (v20 W1) | long | daily trend tape ≥ 1 · daily u crosses below 0 · the market's (equal-weight U500) exposure dial ≥ 0.75 |
| Laggard in a strong market (v20) | short | daily trend tape −1 to −0.5 · the market's trend tape ≥ 1 |
| Bottom locator (v20) | long | daily u back inside the landing band from below · 3+ weekly ladder rungs below |
| v19 long trigger | long | trend or ladder tape green · u crosses above 0 |
| v19 short trigger, both tapes red | short | trend and ladder tape red · u crosses below 0 |

## Measures

Forward return from the close after the signal over 10, 21 and 63 sessions: against the equal-weight U500 (excess),
and raw (what a chart shows). Mean of the daily average over signals; Newey-West t with lags = horizon. 2007-16 and
2017-26 separately; signals per stock per year.

## The question and the bar

Does a signal from v19-v20 beat the triangle? A long signal **beats the triangle** if its 21-session excess is higher
than the triangle-up's in both decades and has t ≥ 2.0 in 2017-26; the same for a short signal against the triangle-down
(lower, t ≤ −2.0). A signal worth drawing on a chart must also be positive (long) or negative (short) in raw terms
over 21 sessions in both decades.
