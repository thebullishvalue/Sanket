# v21 · results

Choices and verdicts as PROTOCOL.md fixes them, computed in `run.py`. Every book holds 20 names; excess is over the equal-weight U500, net of 0.40% a side; cash earns 6% a year.

**The live book:** 2007–16 excess +12.0% (t 1.77), Sharpe 0.52, worst fall -75% · 2017–26 excess +12.6% (t 2.46), Sharpe 0.84, worst fall -37%.

## Stage 1 · the ranking (793 rankings)

Chosen (highest 2007–16 t): **residual momentum + daily exposure dial**. Rank correlation of 2007–16 t with 2017–26 t across all 793: 0.76. The top 20 by 2007–16 t averaged +14.0% a year then and +10.8% in 2017–26 (the live ranking: +12.0% and +12.6%).

| Ranking | 2007–16 excess | t | 2017–26 excess | t | Sharpe | Worst fall |
|---|---|---|---|---|---|---|
| residual momentum + daily exposure dial | +16.4% | 3.07 | +13.8% | 3.38 | 0.98 | -41% |
| residual momentum + weekly trend tape + daily exposure dial | +17.6% | 3.07 | +12.0% | 2.75 | 0.86 | -48% |
| residual momentum + weekly trend tape + daily exposure dial + weekly surprise | +15.9% | 2.90 | +11.5% | 2.45 | 0.89 | -45% |
| residual momentum + daily trend tape + weekly surprise + daily dip (−u) | +11.9% | 2.81 | +8.9% | 2.12 | 0.81 | -40% |
| residual momentum + daily exposure dial + weekly surprise | +15.1% | 2.74 | +11.4% | 2.67 | 0.86 | -49% |
| residual momentum + momentum 12-1 + near 52w high + daily exposure dial | +15.4% | 2.68 | +15.5% | 3.49 | 1.02 | -48% |
| residual momentum + daily trend tape + daily exposure dial + ladder dip | +14.7% | 2.68 | +11.7% | 2.75 | 0.89 | -48% |
| residual momentum + near 52w high + daily trend tape + daily dip (−u) | +13.3% | 2.48 | +6.0% | 1.44 | 0.74 | -42% |
| momentum 6-1 + daily trend tape + weekly surprise | +17.4% | 2.33 | +14.2% | 2.74 | 0.93 | -35% |
| residual momentum + daily trend tape + weekly trend tape + daily dip (−u) | +10.0% | 2.31 | +6.3% | 1.56 | 0.70 | -48% |
| momentum 6-1 + residual momentum + near 52w high + daily dip (−u) | +12.7% | 2.30 | +6.1% | 1.60 | 0.72 | -43% |
| daily trend tape + weekly trend tape + daily exposure dial + daily dip (−u) | +13.8% | 2.29 | +7.4% | 1.80 | 0.73 | -42% |
| residual momentum + weekly trend tape + daily exposure dial + daily dip (−u) | +9.9% | 2.27 | +3.6% | 0.94 | 0.59 | -45% |
| residual momentum + daily trend tape + weekly trend tape | +14.5% | 2.25 | +13.7% | 3.49 | 0.95 | -48% |
| residual momentum + daily trend tape + weekly trend tape + daily exposure dial | +14.9% | 2.23 | +11.9% | 2.86 | 0.88 | -51% |
| daily trend tape + daily exposure dial | +16.2% | 2.23 | +13.8% | 3.08 | 1.01 | -42% |
| residual momentum + daily trend tape + daily dip (−u) | +8.0% | 2.21 | +9.2% | 2.04 | 0.79 | -41% |
| momentum 6-1 + daily trend tape + daily exposure dial + daily dip (−u) | +12.2% | 2.19 | +9.8% | 2.35 | 0.76 | -45% |
| residual momentum + daily trend tape + weekly trend tape + weekly surprise | +14.1% | 2.19 | +14.0% | 2.96 | 0.98 | -47% |
| momentum 6-1 + daily trend tape + daily exposure dial + weekly surprise | +16.0% | 2.19 | +15.0% | 2.71 | 0.91 | -43% |
| momentum 6-1 + residual momentum **(live)** | +12.0% | 1.77 | +12.6% | 2.46 | 0.84 | -37% |

Each characteristic alone:

| Characteristic | 2007–16 excess | t | 2017–26 excess | t |
|---|---|---|---|---|
| daily trend tape | +13.9% | 1.88 | +15.1% | 3.03 |
| daily exposure dial | +12.8% | 1.73 | +5.1% | 1.37 |
| momentum 6-1 | +7.7% | 1.07 | +9.3% | 1.77 |
| near 52w high | +7.7% | 0.95 | +2.3% | 0.61 |
| residual momentum | +3.3% | 0.55 | +11.7% | 2.62 |
| weekly trend tape | +5.2% | 0.45 | +2.5% | 0.63 |
| weekly surprise | +4.8% | 0.43 | +4.9% | 1.15 |
| momentum 12-1 | +2.3% | 0.29 | +14.4% | 2.58 |
| low volatility | -8.1% | -0.90 | -7.0% | -1.38 |
| ladder dip | -15.5% | -2.86 | -8.3% | -2.16 |
| daily dip (−u) | -15.9% | -3.03 | -5.0% | -1.13 |
| 1-month dip | -24.0% | -4.40 | -15.8% | -3.65 |

## Stage 2 · around the ranking (filter × entry × exposure)

Chosen: **stage-1 ranking · filter: none · entry: month-end · exposure: all**. Rank correlation 2007–16 → 2017–26: 0.80.

| Ranking | Filter | Entry | Exposure | 2007–16 excess | t | 2017–26 excess | t | Sharpe | Worst fall |
|---|---|---|---|---|---|---|---|---|---|
| stage 1 | none | month-end | all | +16.4% | 3.07 | +13.8% | 3.38 | 0.98 | -41% |
| stage 1 | dE>=0.5 | month-end | all | +16.4% | 3.07 | +13.1% | 3.27 | 0.96 | -41% |
| stage 1 | wT>0 | month-end | all | +16.4% | 3.02 | +14.0% | 3.40 | 0.99 | -41% |
| stage 1 | risk not stressed | month-end | all | +16.5% | 2.97 | +13.4% | 3.17 | 0.96 | -43% |
| stage 1 | dT>=-0.5 | month-end | all | +16.2% | 2.88 | +13.8% | 3.38 | 0.98 | -41% |
| stage 1 | risk not stressed | after a close below the midline | all | +16.0% | 2.83 | +11.5% | 2.81 | 0.89 | -42% |
| stage 1 | none | after a close below the midline | all | +15.6% | 2.77 | +12.0% | 3.05 | 0.93 | -39% |
| stage 1 | dE>=0.5 | after a close below the midline | all | +15.6% | 2.77 | +11.8% | 3.03 | 0.92 | -39% |
| stage 1 | wT>0 | after a close below the midline | all | +15.8% | 2.76 | +12.4% | 3.06 | 0.94 | -39% |
| stage 1 | dT>=-0.5 | after a close below the midline | all | +15.7% | 2.71 | +12.0% | 3.05 | 0.93 | -39% |
| stage 1 | none | after daily u < 0 | all | +15.2% | 2.71 | +11.4% | 2.94 | 0.92 | -39% |
| stage 1 | dE>=0.5 | after daily u < 0 | all | +15.2% | 2.71 | +11.5% | 2.99 | 0.92 | -39% |
| stage 1 | wT>0 | after daily u < 0 | all | +15.3% | 2.70 | +11.4% | 2.94 | 0.92 | -39% |
| stage 1 | risk not stressed | after daily u < 0 | all | +15.1% | 2.68 | +10.0% | 2.37 | 0.86 | -41% |
| stage 1 | dT>=-0.5 | after daily u < 0 | all | +15.3% | 2.67 | +11.4% | 2.94 | 0.92 | -39% |
| stage 1 | dT>0 | month-end | all | +15.0% | 2.51 | +13.9% | 3.39 | 0.99 | -41% |
| stage 1 | risk not stressed | after u crosses below 0 | all | +15.8% | 2.39 | +9.9% | 2.40 | 0.93 | -37% |
| stage 1 | wT>0 | after u crosses below 0 | all | +15.6% | 2.36 | +8.4% | 2.22 | 0.88 | -34% |
| stage 1 | none | after u crosses below 0 | all | +15.2% | 2.31 | +8.4% | 2.23 | 0.88 | -34% |
| stage 1 | dE>=0.5 | after u crosses below 0 | all | +15.2% | 2.31 | +7.8% | 2.02 | 0.86 | -34% |

Each choice on its own, on the live ranking (the others at none / month-end / all):

| Change | 2007–16 excess | t | 2017–26 excess | t | Sharpe | Worst fall |
|---|---|---|---|---|---|---|
| filter: none | +12.0% | 1.77 | +12.6% | 2.46 | 0.84 | -37% |
| filter: dT>0 | +11.7% | 1.67 | +12.3% | 2.42 | 0.83 | -37% |
| filter: dT>=-0.5 | +11.3% | 1.57 | +12.6% | 2.46 | 0.84 | -37% |
| filter: risk not stressed | +11.2% | 1.72 | +10.7% | 2.28 | 0.80 | -44% |
| filter: wT>0 | +12.5% | 1.85 | +12.7% | 2.37 | 0.83 | -38% |
| filter: within 30% of 52w high | +10.6% | 1.35 | +12.2% | 2.34 | 0.83 | -40% |
| filter: dE>=0.5 | +10.9% | 1.55 | +13.0% | 2.45 | 0.85 | -39% |
| entry: month-end | +12.0% | 1.77 | +12.6% | 2.46 | 0.84 | -37% |
| entry: after daily u < 0 | +10.3% | 1.55 | +10.7% | 2.24 | 0.78 | -40% |
| entry: after u crosses below 0 | +12.2% | 1.79 | +9.9% | 1.97 | 0.81 | -38% |
| entry: after a close below the midline | +10.8% | 1.57 | +11.0% | 2.26 | 0.79 | -40% |
| exposure: all | +12.0% | 1.77 | +12.6% | 2.46 | 0.84 | -37% |
| exposure: market dial | +8.3% | 1.08 | +7.3% | 1.47 | 0.83 | -27% |
| exposure: half when market trend < 0 | +9.1% | 1.13 | +7.4% | 1.36 | 0.73 | -36% |

## Stage 3 · how often

| Cadence | 2007–16 excess | t | 2017–26 excess | t | Sharpe | Worst fall | Trades / yr |
|---|---|---|---|---|---|---|---|
| monthly | +16.4% | 3.07 | +13.8% | 3.38 | 0.98 | -41% | 48 |
| monthly + mid-month | +12.6% | 2.22 | +12.1% | 2.94 | 0.89 | -46% | 60 |

## The judgement: the chosen system against the live book, 2017–2026

**The chosen system:** ranking: residual momentum + daily exposure dial · filter: none · entry: month-end · exposure: all · cadence: monthly

| | Excess / yr | t | Sharpe | Worst fall | Book / yr | 2017–21 | 2022–26 | Trades / yr |
|---|---|---|---|---|---|---|---|---|
| live book | +12.6% | 2.46 | 0.84 | -37% | +27.2% | +196% | +4% | 48 |
| chosen system | +13.8% | 3.38 | 0.98 | -41% | +29.4% | +178% | +30% | 48 |

Monthly difference (chosen − live), 2017–26: +1.3% a year, t 0.31 · 2017–21 -1.7% · 2022–26 +4.4%.

Tests: 1 excess ✓ · 2 Sharpe ✓ · 3 worst fall ✗ · 4 both halves ✗ · 5 t ≥ 1.65 ✗

**Verdict: NOT superior.**

## Stage 4 · VAAYDO's option positioning (Jul 2019 – Nov 2026)

Months with an option score: 87. Searched on Jul 2019 – Dec 2022, judged on Jan 2023 – Nov 2026.

| System | VAAYDO | 2019–22 Sharpe | excess | vs without | 2023–26 Sharpe | excess | vs without |
|---|---|---|---|---|---|---|---|
| live book | none | 1.20 | +17.5% | +0.0% | 0.65 | +3.3% | +0.0% |
| live book | veto bottom fifth | 1.22 | +18.0% | +0.5% | 0.67 | +3.9% | +0.6% |
| live book | require top half | 1.27 | +19.1% | +1.6% | 0.68 | +3.9% | +0.6% |
| live book | blend | 1.26 | +20.4% | +2.9% | 0.62 | +2.0% | -1.3% |
| chosen system | none | 1.22 | +18.0% | +0.0% | 0.98 | +7.6% | +0.0% |
| chosen system | veto bottom fifth | 1.22 | +18.3% | +0.3% | 0.97 | +7.5% | -0.1% |
| chosen system | require top half | 1.21 | +17.0% | -1.0% | 0.94 | +6.6% | -1.0% |
| chosen system | blend | 1.26 | +17.9% | -0.1% | 0.70 | +3.7% | -3.9% |

live book: chosen on 2019–22 **require top half** → **adds** · chosen system: chosen on 2019–22 **blend** → **does not add**

