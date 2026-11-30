# v14: VAAYDO's option positioning does not rescue the screener

**Question.** Every study since v10 found that Sanket's readings forecast risk but carry almost nothing about which
stock beats its peers over 10 bars (v13: the largest consistent gap is about 0.03σ). VAAYDO (thebullishvalue/Vaaydo)
found one thing that does carry information across NSE F&O stocks: where the options crowd is positioned. Can it give
Sanket a set that works, on Sanket's own peer-relative score?

**Answer: not enough to put on the screener.** The protocol (`PROTOCOL.md`, committed before Part 2's data was
fetched) required the information to be there (H1) and the short side to work (H2). H1 passed, weakly. H2 failed.

## Part 1: exploration, Jul 2024 – Nov 2026 (VAAYDO's bundled inputs, spot) - `out/results.md`

| | Result |
|---|---|
| Rank IC, every 10th session | +0.046, t = 3.0 |
| Held days ▼ (the crowd leans to calls; short) | **+0.111σ**, interval +0.062 … +0.152, positive in all five half-years |
| Held days ▲ (leans to puts; long) | −0.045σ |
| ▼ minus ▲ | +0.156σ, interval +0.084 … +0.219 |
| Pragyam's trend and risk regime as filters (`condition.py`) | no split separates |

## Part 2: confirmation, Jul 2019 – Jul 2024 (NSE's F&O archive, front futures) - `out/confirm.md`

1,237 sessions fetched with VAAYDO's own code; inputs, score and book are VAAYDO's; 210 stocks measured, including
names that later left F&O.

| | Hypothesis | Result | Verdict |
|---|---|---|---|
| H1 | the score ranks the cross-section | IC +0.027, t = 2.23 | **pass** (weakly) |
| H2 | the short side works | held ▼ +0.030σ, interval −0.012 … +0.070 | **fail** |
| H3 | the short side carries it | ▼ − ▲ +0.034σ, interval −0.016 … +0.080 | **fail** |
| H4 | the long side | held ▲ −0.004σ | no effect |

| Year | ▲ | ▼ |
|---|---|---|
| 2020 | −0.021 | +0.108 |
| 2021 | −0.015 | +0.152 |
| 2022 | +0.039 | −0.012 |
| 2023 – Jun 2024 (VAAYDO's validation) | −0.020 | −0.026 |

## What it means

1. **The information is real but small and comes and goes.** The rank IC is positive in both windows (t = 2.2 and
   3.0), as VAAYDO found. On a 10-bar, peer-relative, spot-or-futures view, its five-year book is worth about
   +0.01σ (both sides) and +0.03σ (short side): the same size as the best of Sanket's own readings, and below what
   costs and a stop leave room for.
2. **2024 – 26 was a good stretch, not the signal's normal strength.** The short side's +0.11σ there compares with
   +0.11 and +0.15 in 2020 – 21 and slightly negative in 2022 – 24. The asymmetry (H3) formed in Part 1 did not
   hold.
3. **VAAYDO's own result is a different claim and is not contradicted.** Its book is a ~30-name long-short futures
   portfolio held for weeks with a trailing stop, judged by Sharpe over 2019 – 2026 (0.77), and it reports the same
   intermittency (flat in 2023 – mid-2024). Sanket's question is narrower: does a name it flags beat its peers over
   the next 10 bars by enough to act on? On that question, positioning is no better than Sanket's own readings.
4. **By the protocol's rule, the screener gains no positioning set.** Nothing in the app changes.

## What could still be worth testing

- The same score at a longer horizon (VAAYDO holds for weeks; 10 bars may be too short for this kind of
  information). This would be a new hypothesis on data already seen; it needs a new protocol and fresh data
  (the period after Nov 2026) to confirm.
- Positioning as a portfolio weight, not an event: what VAAYDO actually trades. That belongs in Pragyam's allocator,
  not in a screener of events.

## Reproduce

```
python3 studies/v14_positioning/measure.py   <Vaaydo checkout>          # Part 1
python3 studies/v14_positioning/condition.py <Vaaydo checkout>          # Part 1, filters
VAAYDO_DATA=<store> python3 -c "from datetime import date; from vaaydo.data import legacy; legacy.sync(date(2019,7,1), date(2024,7,5))"
VAAYDO_DATA=<store> python3 studies/v14_positioning/confirm.py <Vaaydo checkout>   # Part 2 (~700 MB archive)
```
