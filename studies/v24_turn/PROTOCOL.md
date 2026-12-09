# v24: buy the pull-back when the histogram turns up, not when it crosses below 0

Declared before any v24 number was computed.

## The question

The Signal Screen's P ▲ fires the day the surprise histogram (u) crosses below 0 while the trend tape (T) is ≥ 1. The
dip may still have further to fall. Is it better to wait until the histogram **starts rising back toward 0** (its rate
of change turns positive) while still below 0?

## The episode

A **pull-back episode** starts on the P bar (T ≥ 1, u was ≥ 0 on the bar before and is < 0 now). It ends on the first
later bar with u ≥ 0 (the dip is over) or after 40 bars. Bars are the stock's own traded sessions; an episode whose
bars are not all stored (the stock left the top 500) is dropped from every rule, so all rules are measured on the same
episodes.

## The rules (each fires at most once per episode, on the first bar that qualifies; u < 0 on that bar)

| Rule | Fires on the first bar of the episode where |
|---|---|
| **P0** (today's P) | the P bar itself |
| **R1 · turns up** | u rises on the bar: u − u[1] > 0 |
| **R2 · rises twice** | u rose on this bar and the one before |
| **R3 · 3-bar rate up** | u − u[3] > 0 (the 3-bar rate of change is positive) |
| **R4 · off the low by 0.25** | u ≥ (the episode's lowest u so far) + 0.25 |
| **R5 · off the low by 0.50** | u ≥ (the episode's lowest u so far) + 0.50 |
| **X · back above 0** (reference) | the bar the episode ends with u ≥ 0 (not required to be < 0) |

Primary form: T is checked on the P bar only. Sensitivity (reported, not used to choose): T ≥ 1 also on the firing bar.

## Measures (as v23)

Excess return over the equal-weight top 500 from the close after the firing bar, over 10, 21 and 63 sessions; mean of
the daily average; Newey-West t, lags = horizon. 2007-16 (design) and 2017-26 (second look) separately. Also per rule:
share of episodes it fires in, median bars after P, and the **paired gap**: per episode, the rule's 21-session excess
minus P0's, and the excess from P0's entry to the rule's entry (what waiting cost or saved).

## The bar

The rule with the highest 21-session excess in 2007-16 among R1-R5 is **the pick**. It replaces P0 only if, in
2017-26, (a) its 21-session excess is higher than P0's, (b) its paired gap over P0 has t ≥ 2.0, and (c) its own t is
≥ 2.0. Otherwise P stays as it is.
