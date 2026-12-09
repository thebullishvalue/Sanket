# v24 · results

Pull-back episodes on top-500 stock-days (PROTOCOL.md). Excess over the equal-weight top 500 from the close after the firing bar; mean of the daily average; Newey-West t, lags = horizon. Market check (rebuilt index vs v20's fx21): median difference 1.1e-09.

## Primary: T checked on the P bar only

### 2007–16 · 16,335 episodes

| Rule | Fires in | Median bars after P | Excess 10d | Excess 21d | Excess 63d | Waiting: P entry → rule entry | Paired 21d gap vs P0 |
|---|---|---|---|---|---|---|---|
| P0 · today's P (the cross below 0) | 100% | 0 | +0.72% (t 3.7) | +1.35% (t 3.8) | +3.42% (t 3.5) | — | — |
| R1 · turns up (u − u[1] > 0) | 63% | 2 | +0.94% (t 5.6) | +1.60% (t 5.1) | +3.52% (t 4.2) | -0.15% (t -1.9) | +0.27% (t 2.4) |
| R2 · rises twice | 40% | 5 | +1.09% (t 6.3) | +1.63% (t 5.8) | +3.83% (t 5.6) | -1.11% (t -8.7) | +1.42% (t 8.6) |
| R3 · 3-bar rate up (u − u[3] > 0) | 57% | 3 | +0.92% (t 5.3) | +1.70% (t 5.6) | +3.27% (t 4.4) | -0.50% (t -5.8) | +0.78% (t 6.2) |
| R4 · off the low by 0.25 | 48% | 4 | +0.91% (t 5.6) | +1.66% (t 5.8) | +3.67% (t 4.4) | -0.56% (t -4.7) | +0.81% (t 5.0) |
| R5 · off the low by 0.50 | 35% | 6 | +0.77% (t 4.1) | +1.43% (t 4.7) | +2.83% (t 3.6) | -1.37% (t -8.4) | +1.62% (t 7.1) |
| X · back above 0 (reference) | 100% | 3 | +0.56% (t 3.2) | +1.30% (t 3.8) | +3.08% (t 3.6) | +0.47% (t 4.2) | -0.22% (t -1.5) |

### 2017–26 · 17,748 episodes

| Rule | Fires in | Median bars after P | Excess 10d | Excess 21d | Excess 63d | Waiting: P entry → rule entry | Paired 21d gap vs P0 |
|---|---|---|---|---|---|---|---|
| P0 · today's P (the cross below 0) | 100% | 0 | +0.38% (t 2.8) | +0.93% (t 3.9) | +2.14% (t 4.3) | — | — |
| R1 · turns up (u − u[1] > 0) | 62% | 2 | +0.26% (t 2.0) | +0.79% (t 3.3) | +1.94% (t 3.5) | -0.12% (t -2.2) | +0.16% (t 2.2) |
| R2 · rises twice | 39% | 5 | +0.38% (t 2.3) | +0.96% (t 3.5) | +2.47% (t 4.2) | -1.28% (t -12.0) | +1.37% (t 9.1) |
| R3 · 3-bar rate up (u − u[3] > 0) | 56% | 3 | +0.32% (t 2.5) | +0.79% (t 3.3) | +1.87% (t 3.5) | -0.60% (t -9.0) | +0.62% (t 7.1) |
| R4 · off the low by 0.25 | 47% | 4 | +0.40% (t 2.8) | +0.75% (t 3.1) | +1.60% (t 2.9) | -0.66% (t -8.0) | +0.70% (t 5.8) |
| R5 · off the low by 0.50 | 35% | 6 | +0.24% (t 1.5) | +0.60% (t 2.1) | +1.56% (t 2.5) | -1.63% (t -13.7) | +1.74% (t 9.7) |
| X · back above 0 (reference) | 100% | 3 | +0.38% (t 2.8) | +0.75% (t 3.3) | +2.14% (t 4.4) | +0.29% (t 3.9) | -0.17% (t -1.6) |

## Sensitivity: T ≥ 1 also on the firing bar

### 2007–16 · 16,335 episodes

| Rule | Fires in | Median bars after P | Excess 10d | Excess 21d | Excess 63d | Waiting: P entry → rule entry | Paired 21d gap vs P0 |
|---|---|---|---|---|---|---|---|
| P0 · today's P (the cross below 0) | 100% | 0 | +0.72% (t 3.7) | +1.35% (t 3.8) | +3.42% (t 3.5) | — | — |
| R1 · turns up (u − u[1] > 0) | 54% | 2 | +0.91% (t 5.2) | +1.60% (t 5.0) | +3.65% (t 4.2) | +0.07% (t 1.1) | +0.01% (t 0.1) |
| R2 · rises twice | 29% | 4 | +1.10% (t 5.7) | +1.72% (t 5.4) | +4.05% (t 5.3) | -0.35% (t -2.7) | +0.63% (t 3.4) |
| R3 · 3-bar rate up (u − u[3] > 0) | 48% | 3 | +0.92% (t 5.1) | +1.73% (t 5.5) | +3.44% (t 4.2) | -0.10% (t -1.4) | +0.37% (t 3.2) |
| R4 · off the low by 0.25 | 37% | 3 | +1.01% (t 5.4) | +1.73% (t 5.4) | +3.93% (t 4.1) | -0.01% (t -0.1) | +0.24% (t 1.6) |
| R5 · off the low by 0.50 | 24% | 5 | +0.90% (t 4.0) | +1.74% (t 4.4) | +3.77% (t 4.8) | -0.40% (t -2.6) | +0.68% (t 2.8) |
| X · back above 0 (reference) | 85% | 3 | +0.78% (t 4.0) | +1.69% (t 4.7) | +3.70% (t 4.1) | +1.09% (t 12.0) | -0.82% (t -7.2) |

### 2017–26 · 17,748 episodes

| Rule | Fires in | Median bars after P | Excess 10d | Excess 21d | Excess 63d | Waiting: P entry → rule entry | Paired 21d gap vs P0 |
|---|---|---|---|---|---|---|---|
| P0 · today's P (the cross below 0) | 100% | 0 | +0.38% (t 2.8) | +0.93% (t 3.9) | +2.14% (t 4.3) | — | — |
| R1 · turns up (u − u[1] > 0) | 54% | 2 | +0.35% (t 2.5) | +0.88% (t 3.4) | +2.10% (t 3.4) | +0.08% (t 1.6) | -0.03% (t -0.4) |
| R2 · rises twice | 29% | 4 | +0.46% (t 2.5) | +1.06% (t 3.5) | +3.09% (t 4.6) | -0.48% (t -4.8) | +0.66% (t 4.6) |
| R3 · 3-bar rate up (u − u[3] > 0) | 47% | 3 | +0.31% (t 2.2) | +0.77% (t 3.0) | +1.95% (t 3.7) | -0.14% (t -2.2) | +0.21% (t 2.4) |
| R4 · off the low by 0.25 | 38% | 3 | +0.41% (t 2.6) | +0.84% (t 3.0) | +2.08% (t 3.4) | -0.05% (t -0.5) | +0.14% (t 1.1) |
| R5 · off the low by 0.50 | 24% | 5 | +0.16% (t 0.9) | +0.76% (t 2.4) | +2.10% (t 2.9) | -0.60% (t -4.6) | +0.80% (t 4.5) |
| X · back above 0 (reference) | 86% | 3 | +0.47% (t 3.0) | +0.89% (t 3.6) | +2.39% (t 4.3) | +1.03% (t 14.5) | -0.84% (t -7.9) |

## Verdict (the bar as declared)

* The pick on 2007–16: **R3 · 3-bar rate up (u − u[3] > 0)** (+1.70% vs P0 +1.35%).
* 2017–26: (a) excess above P0: no (+0.79% vs +0.93%); (b) paired gap t ≥ 2: yes (+0.62%, t 7.1); (c) own t ≥ 2: yes (t 3.3).
* **P stays as it is.**

## Added after seeing the results (not pre-registered)

**Where the edge sits.** P0's own 21-session excess, split by whether the rule later fires in the episode (fires = the dip went on falling, then turned while still below 0; skips = it snapped straight back above 0).

| Rule | P0 when the rule fires 07–16 | P0 when it skips 07–16 | P0 when it fires 17–26 | P0 when it skips 17–26 |
|---|---|---|---|---|
| R1 · turns up (u − u[1] > 0) | +1.21% (t 3.9) | +1.83% (t 4.9) | +0.67% (t 2.7) | +1.61% (t 5.9) |
| R2 · rises twice | -0.07% (t -0.2) | +2.27% (t 5.8) | -0.67% (t -2.6) | +2.04% (t 8.4) |
| R3 · 3-bar rate up (u − u[3] > 0) | +0.81% (t 2.4) | +2.21% (t 6.1) | -0.06% (t -0.3) | +2.32% (t 8.7) |
| R4 · off the low by 0.25 | +0.50% (t 1.5) | +2.17% (t 6.1) | -0.02% (t -0.1) | +1.83% (t 7.3) |
| R5 · off the low by 0.50 | -0.57% (t -1.8) | +2.28% (t 6.6) | -1.08% (t -3.7) | +1.88% (t 7.9) |

**Hybrid** (usable in real time): buy at the rule's bar if it fires, otherwise on the bar u is back above 0. Every episode is traded once. 21-session excess from the entry; paired gap vs P0 per episode.

| Rule | Hybrid 21d 07–16 | Gap vs P0 07–16 | Hybrid 21d 17–26 | Gap vs P0 17–26 |
|---|---|---|---|---|
| R1 · turns up (u − u[1] > 0) | +1.61% (t 4.4) | +0.00% (t 0.0) | +0.86% (t 3.9) | -0.11% (t -1.8) |
| R2 · rises twice | +1.50% (t 4.7) | -0.07% (t -0.6) | +0.85% (t 3.9) | -0.10% (t -1.1) |
| R3 · 3-bar rate up (u − u[3] > 0) | +1.55% (t 4.3) | +0.03% (t 0.3) | +0.83% (t 3.6) | -0.13% (t -1.7) |
| R4 · off the low by 0.25 | +1.53% (t 5.0) | -0.06% (t -0.6) | +0.89% (t 4.2) | -0.17% (t -2.1) |
| R5 · off the low by 0.50 | +1.47% (t 4.5) | -0.08% (t -0.7) | +0.80% (t 3.8) | -0.13% (t -1.4) |
