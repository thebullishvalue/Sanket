# v20: what Anumaan reads when a stock bottoms - daily, weekly and market tapes, searched exhaustively

Anumaan (`anumaan.pine` defaults, the Indicator terminal's port) was run on every stock ever in the U500, on its
**daily** and its **weekly** bars, and on the equal-weight **market** index: 129 states in 35 families (trend, ladder,
rungs, surprise, landing band, risk, risk momentum, exposure, midline and their turns), on 2.4 million stock-days,
2007-2026. Then **86,442 conditions** (every single state, pair and triple with enough signals) were searched on
2007-16 and judged once on 2017-26, as `PROTOCOL.md` fixed in advance. Full tables: `out/results.md`; every condition:
`out/search.parquet`.

(The weekly engine needs 252 weeks to start, so weekly readings exist from about 2011; its risk tape needs 752 weeks
and exists only from 2020, so it could not be searched.)

## 1 · What Anumaan looks like at a bottom (hindsight)

Around 28,223 swing bottoms (the lowest close of ±21 sessions, then +15% within 63) and 8,311 major ones (lowest of
±63, then +30% within 126):

| On the bottom's close | Swing bottom | Major bottom | Any day |
|---|---|---|---|
| Daily surprise u (the histogram) | −1.4 | −1.7 | 0.0 |
| Close below its landing band (daily) | 49% | 58% | 10% |
| 3+ ladder rungs below their bands (daily) | 30% | 45% | 5% |
| Daily trend tape | −0.3 | −0.8 | +0.2 |
| Weekly trend tape | +0.4 | +0.2 | +0.6 |
| The **market** below its band | 33% | 38% | 10% |
| Below the 52-week high | 33% | 41% | 22% |

* **A bottom is a daily washout**: the histogram deep red, the close under the landing band, the ladder stretched. It
  builds over the 10 sessions before and is gone 5 sessions after (u back to 0, then about +1.3 at +10).
* **Most bottoms happen with the market's**: a third of them with the index itself under its band.
* **The weekly lags**: the weekly histogram and ladder keep falling until 2 sessions after the daily bottom, and the
  weekly trend is still positive at most swing bottoms - they are pullbacks in longer uptrends.
* **The risk tape turns stressed after the bottom, not before** (28% on the day, 31% the day after).

## 2 · The best real-time bottom locator: it finds bottoms, and they do not pay

The conditions that most often have a swing bottom within 5 sessions are all one shape: **the daily surprise comes back
inside its landing band from below, while the weekly is still stretched** (3+ weekly rungs below, or the weekly close
below its band), often with the market's risk stressed.

| | Bottom within 5 sessions, 2007–16 | 2017–26 | 21-session excess after it, 2017–26 |
|---|---|---|---|
| any day | 13% | 12% | - |
| daily back inside the band from below · weekly close below its band · market risk stressed | 52% | **45%** | −0.7% (t −1.8) |
| daily back inside the band from below · 3+ weekly rungs below | 49% | **43%** | +0.8% (t 1.7) |

So Anumaan **does locate bottoms**, and the locator holds out of sample: about 3.6 times as often as chance, nearly
half the time. **But buying them does not beat the market**: the month after is about flat. A bottom that is located
is a weak stock bouncing with a market that bounces too; and stocks far below their 52-week high keep lagging on
average (−1.6% a month at more than 50% below, 2017–26).

## 3 · What actually pays is not a bottom: a dip in a strong uptrend

The search's winners on forward return, chosen on 2007–16 and confirmed on 2017–26:

| | 21-session excess 2007–16 | 2017–26 | t (2017–26) | Bottom within 5 sessions |
|---|---|---|---|---|
| **W1**: daily trend ≥ 1 · u crosses down · market exposure ≥ 0.75 | +1.71% | **+0.88%** | 4.1 | 8% (less than any day) |
| **W2**: daily risk normal · below the midline · weekly u ≥ 2 | +5.63% | +1.58% | 2.5 | 8% |

Both pass the real-time bar (positive in both halves of 2017–26); **neither is tradeable on its own**: +0.9% a month is
about one round trip's cost (0.80%). They are the momentum effect read through Anumaan - a strong stock on a short dip,
in a healthy market - not bottoms. The same holds across the list: about half of the top 25 are "daily trend ≥ 1" plus a dip
or a calm market, and most of the rest are a strong weekly reading (weekly u ≥ 2, or the weekly ladder ≥ 1).

**What to avoid buying**, the most consistent result of the search: a stock whose daily trend tape is −1 to −0.5 while
the **market's** trend is ≥ 1 (a laggard in a strong market): −2.9% a month in 2007–16, **−1.6%** in 2017–26 (t −4.5).

## 4 · How far the search can be trusted

* The ranking carries: the rank correlation of a condition's 2007–16 t with its 2017–26 t is 0.61. The search is finding
  something real, and it is mostly trend.
* The winners shrink: the top 1% of 2007–16 (864 conditions) averaged +2.13% a month then and +0.66% in 2017–26. A
  condition's best-looking number is about three times its real one.

## What it means

* **For reading a chart:** a bottom looks like the daily histogram back inside the band from a washout while the
  weekly is still stretched. That is a fair description, and nearly half the time a bottom is within a week, but it is
  not an edge to buy.
* **For the book:** nothing here replaces the ranking, which already holds strong-trend stocks and avoids laggards.
  W1 (buy the ranked name on a dip rather than at once) is the one idea worth its own test as an entry rule, declared
  separately (v19 found that waiting for the histogram to turn *up* cost 2.4%; this is the opposite - buying as it turns
  *down*).

## Files

`readings.py` (Anumaan daily, weekly and market on every U500 stock-day, forward returns, bottom labels),
`search.py` (parts A-C), `out/results.md`, `out/search.parquet`, `out/fingerprint.csv`.
