# v14 Part 2 · confirmation, Jul 2019 – Jul 2024, front futures

210 stocks measured · sessions 13 Jan 2020 – 18 Jun 2024 · H = 10

| Slice | n | mean (σ) | 95% interval | P(≤0) |
|---|---|---|---|---|
| Entries ▲ (long) | 897 | +0.007 | -0.050 … +0.068 | 0.37 |
| Entries ▼ (short) | 1,146 | +0.050 | -0.004 … +0.104 | 0.04 |
| Entries, both | 2,043 | +0.031 | -0.012 … +0.074 | 0.08 |
| Held days ▲ | 15,630 | -0.004 | -0.037 … +0.032 | 0.58 |
| Held days ▼ | 12,977 | +0.030 | -0.012 … +0.070 | 0.07 |
| Held days, both | 28,607 | +0.011 | -0.017 … +0.041 | 0.21 |

Held days ▼ minus ▲: +0.034σ, 95% interval -0.016 … +0.080

By period (held days):

| Period | ▲ | ▼ | both | interval (both) |
|---|---|---|---|---|
| 2020 | -0.021 | +0.108 | +0.039 | -0.059 … +0.124 |
| 2021 | -0.015 | +0.152 | +0.050 | -0.003 … +0.102 |
| 2022 | +0.039 | -0.012 | +0.016 | -0.042 … +0.060 |
| 2023 – Jun 2024 (VAAYDO's validation) | -0.020 | -0.026 | -0.023 | -0.072 … +0.024 |

Rank IC with the outcome: +0.0237 every session; every 10th session +0.0274, t = 2.23, n = 110

Quintiles of the score (1 = leans to calls, 5 = leans to puts), mean outcome (σ):

| Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|
| -0.023 | +0.001 | -0.006 | -0.006 | +0.013 |

## Verdicts (PROTOCOL.md)

| | Hypothesis | Verdict |
|---|---|---|
| H1 | the score ranks the cross-section (IC every 10th session > 0, t ≥ 2) | PASS (t = 2.23) |
| H2 | the short side works (held ▼ interval above 0) | FAIL |
| H3 | the short side carries it (▼ − ▲ interval above 0) | FAIL |
| H4 | the long side (held ▲ interval above 0; no threshold) | not above 0 |

