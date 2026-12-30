# v37: P with the owner's conditions added

Written on 30 Dec 2026, before any number on P with these conditions was computed.

## The question

v36's six conditions failed as a screen of their own. Does any of them, or any combination, make P ▲ better?

## The candidates

P fires when the histogram (`lg_u`) crosses below zero with the trend tape at 1 or more. So **trend flat** and **histogram
above zero** can never hold on P's bar. The other four can, each cut as in v36:

| | |
|---|---|
| L | ladder inside: no rung outside, above or below |
| M | close above its 50-day average |
| R | risk momentum rising: `lg_rmom` > 0.10 |
| N | risk normal: 33.3 ≤ `lg_prk` < 66.7 |

Every combination of them: 15 filtered versions of P. A tape with no reading yet blocks its own condition only.

## Data and measure

v35's data, the point-in-time 500, 2007-16 and 2017-26 apart. **Bought at the next session's open** (the owner's
choice), sold at the close of the 21st session after the signal; excess over the equal-weight 500 from the same open,
averaged per signal date, Newey-West t with 21 lags. The gain over P is the difference of the two averages, with a
Newey-West t that allows for the days they share.

## How the best is picked, and the bar

1. **Pick on 2007-16 only**: the highest excess among the versions with at least 1,000 events there.
2. **Check on 2017-26**: the pick passes only if there its excess has t ≥ 2.0, **and** its gain over P has t ≥ 2.0, **and** it
   also beats P among F&O members (point-in-time) in 2017-26.

A pass is recorded live beside P first (as v31), not shipped at once. A failure leaves P as it is. With 15 tries the best on
2007-16 is expected to look good there by luck; only step 2 counts.

## Reported, not judged

All 15 in both decades, 10 sessions, F&O members, how often each fires; and P where each single condition does **not**
hold. Which version did best in 2017-26 is shown, but it was found by looking.

2017-26 has been read many times. This is research on past data, not advice on any trade.
