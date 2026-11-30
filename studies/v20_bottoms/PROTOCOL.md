# v20: what Anumaan reads when a stock bottoms - daily, weekly and market tapes, searched exhaustively

Declared before any v20 number was computed.

## The question

What do Anumaan's readings - the daily ones, the **weekly** ones and the market's - look like when a stock makes a
bottom, and which condition, read in real time, best marks one? The search is exhaustive by design, so it is built to
tell a real condition from the best of many lucky ones: it searches on 2007-2016 only, and the conditions it picks
there are judged once on 2017-2026.

## Data

Every stock that was ever in the point-in-time U500 (v15 panel, 2006-2026, split-adjusted open, high, low, close).
Anumaan (`anumaan.pine` defaults through the Indicator terminal's port) is run three ways:

* **daily**, on each stock's daily bars;
* **weekly**, on each stock's weekly bars (Monday-Friday; a week's readings are known at its last session and used
  from then until the next week completes). The weekly engine needs 252 weeks of history before its risk forecast is
  defined, so weekly readings exist from about 2011 (this data starts in 2006);
* **market**, on the equal-weight U500 index (daily; open = the previous close, so its risk reads close-to-close).

Rows: each stock on each session it is in the U500 of the latest month-end, 2007-2026.

## The readings, as states (the atoms)

For the daily stock engine (prefix D), the weekly (W), and the market (M; the families marked *):

| Family | States |
|---|---|
| trend tape* (T) | < −1, −1 to −0.5, −0.5 to 0, 0 to 0.5, 0.5 to 1, ≥ 1 |
| trend event | T crosses above 0, T crosses above −0.5, T crosses below 0 |
| ladder tape (ladX) | < −1, −1 to −0.5, −0.5 to 0, 0 to 0.5, 0.5 to 1, ≥ 1 |
| ladder rungs | 3+ rungs below their bands, 1+ below, 1+ above, 3+ above |
| ladder event | ladX crosses above 0, ladX crosses below 0, the stretch releases (3+ rungs below yesterday, fewer today) |
| surprise* (u, the histogram) | < −2, −2 to −1, −1 to 0, 0 to 1, 1 to 2, ≥ 2 |
| landing band* | close below the band, above it, inside |
| surprise event* | u crosses above 0, u crosses below 0, back inside the band from below, back inside from above |
| risk tape* | calm, normal, stressed |
| risk event | leaves stressed |
| risk momentum* | falling, steady, rising |
| exposure dial* (E) | < 0.25, 0.25-0.5, 0.5-0.75, ≥ 0.75 |
| midline | close above it, below it |
| midline event | crosses above, crosses below |

Weekly events refer to the last completed week. A reading that is not defined on a row (warm-up) makes every state of
its family false there.

**Context (not Anumaan; searched separately, reported as information):** the close against its 52-week high: within
10%, 10-30% below, 30-50% below, more than 50% below.

## Measures

* **Forward excess:** the stock's return from the close after the signal over 10, 21 and 63 sessions, minus the
  equal-weight U500's over the same sessions. A condition's mean is the average over days of the day's average over
  its signals; t is Newey-West with lags equal to the horizon. **Primary: 21 sessions.**
* **Bottoms (Part A, hindsight labels):** a *swing bottom* is a close that is the lowest of the 21 sessions either side
  and is followed by a close at least 15% higher within 63 sessions; a *major bottom* the lowest of 63 either side,
  followed by +30% within 126.

## Part A: the fingerprint of a bottom (information)

Around every swing and major bottom of a U500 stock: each reading's average from 20 sessions before to 20 after; and for
each atom, how much more often it holds on a bottom day than on any day (lift), and how often a bottom lies within 5
sessions of a day it holds (precision against the base rate).

## Part B: the exhaustive search (2007-2016 only)

Every atom alone, every pair and every triple of atoms from different families (daily, weekly and market together),
with at least 1,000 signals and 250 distinct days in 2007-16. For each, the 21-session forward excess on 2007-16.

Two winners, chosen in code from 2007-16 alone:

* **W1, the most reliable:** the highest t.
* **W2, the strongest:** the highest mean among those with t ≥ 3.

Also searched and reported the same way: the best condition for **catching a bottom** (highest lift of "a swing
bottom within 5 sessions", same support).

## Part C: the judgement (2017-2026, once)

For W1 and W2: **a condition marks bottoms in real time** if its 21-session excess on 2017-26 is positive with t ≥ 2.0
and positive in 2017-21 and in 2022-26. **It is tradeable** if, in addition, its 2017-26 mean exceeds a round trip's
cost (0.80%) with t ≥ 2.0 on the excess net of that cost.

How much the search can be trusted is reported alongside: the top 25 conditions of 2007-16 with their 2017-26 results,
and across every condition searched, how their 2017-26 results line up with their 2007-16 ones (rank correlation; the
2017-26 average of the top 1% against their 2007-16 average).

## What it leads to

A condition that is tradeable is then tested for the book in a later, separately declared study (as an entry for the
20-name book, or a book of its own). One that only marks bottoms is documented for reading charts. One that does neither
is written up as such.
