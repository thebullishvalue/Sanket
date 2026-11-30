# v22 · results

Choices and verdicts as PROTOCOL.md fixes them, computed in `run.py`. 20 names; excess over the equal-weight universe, net of 0.40% a side; cash 6% a year. **U500 2017–26 is contaminated for the trend tape (v21 showed it); the next 500 is untouched.**

**The live book (U500):** 2007–16 excess +12.0% (t 1.77) · 2017–26 +12.6% (t 2.46), Sharpe 0.84, worst fall -37%. **The live rule on the next 500:** 2007–16 +10.1% (t 1.65) · 2017–26 +10.4% (t 2.40).

## All 56 systems (sorted by the U500 2007–16 t, the choosing column)

| Ranking | Hold / sell | Buy | U500 07–16 excess | t | U500 17–26 excess | t | Sharpe | Worst | Next 500 07–16 | Next 500 17–26 |
|---|---|---|---|---|---|---|---|---|---|---|
| T + E | band (rank > 100) | risk tape not stressed | +16.9% | 2.33 | +12.2% | 2.61 | 0.94 | -42% | +17.3% | +11.2% |
| T + E | band (rank > 100) | any | +16.1% | 2.22 | +14.3% | 3.19 | 1.02 | -41% | +18.6% | +9.5% |
| T + weekly T + E | band (rank > 100) | risk tape not stressed | +15.6% | 2.09 | +11.0% | 2.59 | 0.88 | -43% | +16.1% | +10.0% |
| T | band (rank > 100) | any | +13.9% | 1.88 | +15.3% | 3.04 | 1.01 | -41% | +17.5% | +9.9% |
| T + weekly T + E | band (rank > 100) | any | +13.9% | 1.84 | +10.6% | 2.43 | 0.88 | -42% | +14.9% | +8.3% |
| T + weekly T + E | T < 0.5 at month-end | any | +13.3% | 1.80 | +11.3% | 2.36 | 0.83 | -53% | +13.0% | +6.8% |
| E | band (rank > 100) | risk tape not stressed | +13.1% | 1.77 | +5.2% | 1.30 | 0.62 | -55% | +13.3% | +13.0% |
| T + E | T < 0.5 at month-end | any | +13.5% | 1.77 | +13.5% | 2.89 | 0.95 | -47% | +10.7% | +5.4% |
| E | band (rank > 100) | any | +12.8% | 1.73 | +4.9% | 1.30 | 0.61 | -54% | +12.7% | +11.3% |
| T + weekly T | band (rank > 100) | any | +12.7% | 1.69 | +14.5% | 3.42 | 0.99 | -44% | +14.3% | +6.6% |
| T + ladX | band (rank > 100) | any | +11.3% | 1.67 | +8.4% | 1.64 | 0.75 | -53% | +7.7% | +3.3% |
| T + ladX | band (rank > 100) | risk tape not stressed | +10.8% | 1.67 | +11.9% | 2.58 | 0.92 | -38% | +6.0% | +3.5% |
| T | band (rank > 100) | risk tape not stressed | +12.2% | 1.63 | +12.8% | 2.89 | 0.94 | -39% | +18.1% | +9.7% |
| T + weekly T | band (rank > 100) | risk tape not stressed | +12.3% | 1.61 | +12.8% | 3.24 | 0.90 | -42% | +13.2% | +10.5% |
| T + E | T < 0.5 at month-end | risk tape not stressed | +11.7% | 1.58 | +17.1% | 2.79 | 0.98 | -45% | +10.7% | +5.0% |
| T + weekly T + E | T < 0 any day | any | +11.3% | 1.51 | +10.3% | 2.57 | 0.93 | -37% | +7.5% | +8.5% |
| T + weekly T + E | T < 0.5 at month-end | risk tape not stressed | +10.8% | 1.50 | +16.7% | 2.78 | 0.94 | -44% | +12.5% | +2.9% |
| T + weekly T + E | T < 0 at month-end | any | +11.6% | 1.48 | +11.6% | 3.05 | 0.97 | -45% | +4.9% | +7.1% |
| T + weekly T + E | T < 0 any day | risk tape not stressed | +10.7% | 1.42 | +9.7% | 2.41 | 0.89 | -39% | +7.3% | +8.1% |
| E | T < 0 any day | risk tape not stressed | +11.2% | 1.41 | +8.2% | 2.10 | 0.81 | -36% | +9.6% | +6.7% |
| T + E | T < 0 any day | any | +10.4% | 1.39 | +9.6% | 2.32 | 0.86 | -38% | +9.4% | +5.3% |
| T + E | T < 0 any day | risk tape not stressed | +10.6% | 1.37 | +10.6% | 2.77 | 0.93 | -39% | +10.3% | +7.4% |
| E | T < 0.5 at month-end | risk tape not stressed | +10.0% | 1.29 | +18.0% | 2.86 | 0.99 | -46% | +10.5% | +2.2% |
| E | T < 0.5 at month-end | any | +9.7% | 1.26 | +12.9% | 2.76 | 0.94 | -49% | +9.7% | +4.6% |
| E | T < 0 any day | any | +9.7% | 1.23 | +7.3% | 1.82 | 0.80 | -42% | +10.4% | +4.9% |
| T + weekly T + E | T < 0 at month-end | risk tape not stressed | +9.6% | 1.22 | +11.9% | 3.18 | 0.98 | -45% | +4.8% | +8.6% |
| T | T < 0.5 at month-end | any | +8.7% | 1.20 | +14.5% | 2.43 | 0.92 | -48% | +10.9% | +7.9% |
| T | T < 0.5 at month-end | risk tape not stressed | +8.4% | 1.14 | +17.5% | 3.25 | 0.97 | -36% | +16.3% | +5.2% |
| T | T < 0 any day | risk tape not stressed | +7.8% | 1.06 | +12.6% | 2.82 | 0.95 | -38% | +13.3% | +7.6% |
| T + E | T < 0 at month-end | any | +8.0% | 0.99 | +7.9% | 2.20 | 0.79 | -48% | +5.3% | +9.1% |
| T + weekly T | T < 0.5 at month-end | risk tape not stressed | +7.2% | 0.98 | +15.6% | 3.11 | 0.89 | -41% | +11.8% | +2.9% |
| T + weekly T | T < 0.5 at month-end | any | +7.2% | 0.98 | +11.8% | 2.35 | 0.87 | -47% | +13.7% | +6.8% |
| T | T < 0 any day | any | +7.1% | 0.97 | +14.0% | 2.86 | 0.98 | -38% | +11.3% | +7.3% |
| E | T < 0 at month-end | risk tape not stressed | +7.3% | 0.92 | +6.4% | 1.50 | 0.67 | -45% | +4.6% | +4.9% |
| T + weekly T | T < 0 any day | risk tape not stressed | +6.6% | 0.90 | +10.7% | 2.39 | 0.85 | -36% | +13.1% | +10.3% |
| T + weekly T | T < 0 any day | any | +6.5% | 0.89 | +12.9% | 2.79 | 0.93 | -34% | +13.0% | +8.6% |
| T + weekly T | T < 0 at month-end | risk tape not stressed | +6.4% | 0.83 | +10.9% | 2.59 | 0.84 | -43% | +7.3% | +8.8% |
| T + ladX | T < 0.5 at month-end | risk tape not stressed | +6.0% | 0.80 | +11.3% | 2.70 | 0.79 | -46% | +10.5% | +2.1% |
| T + E | T < 0 at month-end | risk tape not stressed | +6.3% | 0.77 | +9.3% | 2.48 | 0.86 | -42% | +3.6% | +7.2% |
| T + ladX | T < 0 any day | any | +5.3% | 0.75 | +11.4% | 2.51 | 0.93 | -41% | +10.7% | +2.0% |
| E | T < 0 at month-end | any | +5.5% | 0.70 | +5.7% | 1.49 | 0.72 | -46% | +3.0% | +6.6% |
| T + ladX | T < 0.5 at month-end | any | +5.1% | 0.68 | +10.8% | 1.96 | 0.84 | -43% | +10.7% | +7.2% |
| T + ladX | T < 0 any day | risk tape not stressed | +4.2% | 0.57 | +13.1% | 3.83 | 1.05 | -29% | +9.3% | +7.8% |
| T | T < 0 at month-end | any | +3.9% | 0.51 | +14.3% | 2.89 | 0.97 | -44% | +8.1% | +6.3% |
| weekly T | T < 0 at month-end | any | +5.3% | 0.46 | +6.7% | 1.49 | 0.70 | -37% | +4.7% | +4.4% |
| weekly T | band (rank > 100) | any | +5.2% | 0.45 | +2.5% | 0.63 | 0.54 | -41% | +4.6% | +2.4% |
| weekly T | band (rank > 100) | risk tape not stressed | +5.1% | 0.44 | +1.4% | 0.34 | 0.47 | -41% | +3.2% | +7.0% |
| T | T < 0 at month-end | risk tape not stressed | +3.3% | 0.44 | +13.2% | 3.27 | 0.95 | -43% | +9.9% | +7.8% |
| T + weekly T | T < 0 at month-end | any | +2.9% | 0.38 | +10.2% | 2.32 | 0.79 | -44% | +10.2% | +7.4% |
| T + ladX | T < 0 at month-end | any | +2.8% | 0.34 | +9.3% | 2.08 | 0.82 | -51% | +5.2% | +4.6% |
| T + ladX | T < 0 at month-end | risk tape not stressed | +2.5% | 0.32 | +12.3% | 3.13 | 1.05 | -33% | +3.5% | +5.3% |
| weekly T | T < 0 any day | any | +3.3% | 0.29 | +4.6% | 1.05 | 0.65 | -36% | +4.6% | +3.5% |
| weekly T | T < 0 at month-end | risk tape not stressed | +3.0% | 0.26 | +1.4% | 0.34 | 0.48 | -40% | +3.2% | +7.6% |
| weekly T | T < 0 any day | risk tape not stressed | +1.9% | 0.17 | +3.0% | 0.67 | 0.58 | -36% | +5.0% | +7.2% |
| weekly T | T < 0.5 at month-end | any | +1.3% | 0.12 | +6.0% | 1.32 | 0.70 | -45% | +7.4% | +2.0% |
| weekly T | T < 0.5 at month-end | risk tape not stressed | +0.7% | 0.06 | +9.4% | 2.03 | 0.79 | -34% | +8.3% | +4.5% |

| **live** | band (rank > 100) | any | +12.0% | 1.77 | +12.6% | 2.46 | 0.84 | -37% | +10.1% | +10.4% |

## The chosen tape system: T + E · band (rank > 100) · buy risk tape not stressed

### A · U500, 2017–26 (contaminated)

| | Excess / yr | t | Sharpe | Worst fall | Book / yr | 2017–21 | 2022–26 | Trades / yr |
|---|---|---|---|---|---|---|---|---|
| live book | +12.6% | 2.46 | 0.84 | -37% | +27.2% | +196% | +4% | 48 |
| tape system | +12.2% | 2.61 | 0.94 | -42% | +27.7% | +120% | +39% | 60 |

Monthly difference (tape − live): -0.3% a year, t -0.07 · 2017–21 -6.1% · 2022–26 +5.8%.

Tests: 1 excess ✗ · 2 Sharpe ✓ · 3 worst fall ✗ · 4 both halves ✗ · 5 t ≥ 1.65 ✗

### B · the next 500 (untouched)

| | 2007–16 excess | t | 2017–26 excess | t | Sharpe 17–26 | Worst 17–26 |
|---|---|---|---|---|---|---|
| live rule | +10.1% | 1.65 | +10.4% | 2.40 | 0.78 | -60% |
| tape system | +17.3% | 2.90 | +11.2% | 2.66 | 0.92 | -39% |

Monthly difference (tape − live): 2007–16 +7.1% a year (t 1.79) · 2017–26 +0.8% (t 0.20) → **replicates**.

## Verdict: **NOT superior**
