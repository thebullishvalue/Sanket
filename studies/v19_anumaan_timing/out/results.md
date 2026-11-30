# v19 · results

Choices and verdicts as PROTOCOL.md fixes them, computed in `run.py`. Anumaan readings: `signals.py`.

## Part A · the triggers on their own

Mean excess return over the equal-weight U500, from the close after the trigger. t: Newey-West on the daily average across triggers (lags = horizon). Stocks in the U500 of the latest month-end.

### 2007–16

| Reading | Triggers | 5 sessions | 10 sessions | 21 sessions | 63 sessions | Hit rate (10) |
|---|---|---|---|---|---|---|
| long trigger (a tape green, u crosses up) | 66,136 | -0.03% (t -0.6) | -0.00% (t -0.0) | +0.00% (t 0.0) | +0.35% (t 0.7) | 45% |
| short trigger (a tape red, u crosses down) | 61,100 | +0.01% (t 0.1) | -0.09% (t -1.1) | -0.31% (t -2.2) | -0.85% (t -2.2) | 46% |
| short trigger, both tapes red | 26,402 | -0.24% (t -3.4) | -0.54% (t -4.5) | -1.26% (t -5.7) | -3.11% (t -4.8) | 45% |
| u crosses up, no tape condition | 84,256 | -0.06% (t -1.2) | -0.07% (t -0.9) | -0.13% (t -0.9) | -0.19% (t -0.5) | 45% |
| u crosses down, no tape condition | 84,410 | +0.05% (t 1.1) | +0.03% (t 0.4) | -0.10% (t -0.7) | -0.18% (t -0.4) | 47% |
| a tape green (any day) | 848,165 | +0.05% (t 1.5) | +0.09% (t 1.4) | +0.13% (t 1.0) | +0.61% (t 1.4) | 46% |
| every stock-day (unconditional) | 1,216,790 | +0.00% (t 0.1) | -0.01% (t -0.5) | -0.02% (t -0.7) | +0.01% (t 0.1) | 46% |

### 2017–26

| Reading | Triggers | 5 sessions | 10 sessions | 21 sessions | 63 sessions | Hit rate (10) |
|---|---|---|---|---|---|---|
| long trigger (a tape green, u crosses up) | 68,452 | +0.02% (t 0.5) | +0.03% (t 0.5) | +0.01% (t 0.1) | +0.15% (t 0.7) | 45% |
| short trigger (a tape red, u crosses down) | 60,903 | -0.05% (t -1.4) | -0.15% (t -2.6) | -0.28% (t -3.2) | -0.76% (t -3.5) | 45% |
| short trigger, both tapes red | 24,743 | -0.14% (t -2.4) | -0.38% (t -4.0) | -0.80% (t -4.7) | -2.45% (t -5.8) | 45% |
| u crosses up, no tape condition | 84,642 | +0.01% (t 0.1) | +0.00% (t 0.0) | -0.08% (t -1.1) | -0.16% (t -1.0) | 45% |
| u crosses down, no tape condition | 84,639 | +0.00% (t 0.1) | -0.03% (t -0.7) | -0.04% (t -0.6) | -0.17% (t -0.9) | 46% |
| a tape green (any day) | 889,710 | +0.02% (t 1.1) | +0.03% (t 0.8) | +0.06% (t 0.9) | +0.42% (t 2.4) | 46% |
| every stock-day (unconditional) | 1,211,379 | +0.00% (t 0.8) | +0.00% (t 0.4) | +0.00% (t 0.1) | +0.03% (t 0.5) | 46% |

### 2017–21

| Reading | Triggers | 5 sessions | 10 sessions | 21 sessions | 63 sessions | Hit rate (10) |
|---|---|---|---|---|---|---|
| long trigger (a tape green, u crosses up) | 34,926 | +0.08% (t 1.3) | +0.18% (t 1.7) | +0.19% (t 1.5) | +0.58% (t 1.8) | 46% |
| short trigger (a tape red, u crosses down) | 30,259 | -0.02% (t -0.3) | -0.16% (t -1.8) | -0.34% (t -2.5) | -0.97% (t -2.8) | 45% |
| short trigger, both tapes red | 12,316 | -0.07% (t -0.8) | -0.43% (t -2.9) | -0.90% (t -3.6) | -2.92% (t -5.0) | 45% |
| u crosses up, no tape condition | 43,013 | +0.07% (t 1.1) | +0.13% (t 1.3) | +0.02% (t 0.2) | +0.04% (t 0.2) | 46% |
| u crosses down, no tape condition | 42,929 | +0.05% (t 1.0) | -0.03% (t -0.4) | -0.05% (t -0.4) | -0.16% (t -0.5) | 46% |
| a tape green (any day) | 450,932 | +0.04% (t 1.5) | +0.06% (t 1.0) | +0.08% (t 0.7) | +0.56% (t 2.0) | 46% |
| every stock-day (unconditional) | 615,211 | +0.01% (t 2.9) | +0.02% (t 2.4) | +0.03% (t 1.5) | +0.07% (t 0.8) | 46% |

### 2022–26

| Reading | Triggers | 5 sessions | 10 sessions | 21 sessions | 63 sessions | Hit rate (10) |
|---|---|---|---|---|---|---|
| long trigger (a tape green, u crosses up) | 33,526 | -0.05% (t -1.2) | -0.13% (t -2.1) | -0.18% (t -1.9) | -0.31% (t -1.6) | 45% |
| short trigger (a tape red, u crosses down) | 30,644 | -0.09% (t -1.8) | -0.13% (t -1.8) | -0.23% (t -2.0) | -0.54% (t -2.2) | 46% |
| short trigger, both tapes red | 12,427 | -0.20% (t -2.7) | -0.33% (t -2.8) | -0.69% (t -3.0) | -1.96% (t -3.3) | 46% |
| u crosses up, no tape condition | 41,629 | -0.07% (t -1.9) | -0.13% (t -2.4) | -0.18% (t -2.1) | -0.38% (t -2.8) | 45% |
| u crosses down, no tape condition | 41,710 | -0.04% (t -1.0) | -0.04% (t -0.6) | -0.04% (t -0.4) | -0.19% (t -1.2) | 46% |
| a tape green (any day) | 438,778 | -0.01% (t -0.4) | -0.01% (t -0.2) | +0.03% (t 0.5) | +0.26% (t 1.3) | 46% |
| every stock-day (unconditional) | 596,168 | -0.01% (t -3.2) | -0.02% (t -3.2) | -0.03% (t -2.4) | -0.02% (t -0.3) | 46% |

**Long trigger: NO EDGE** (10 sessions: 2007–16 -0.00%, 2017–26 +0.03%, t 0.48). **Short trigger: HAS AN EDGE** (2007–16 -0.09%, 2017–26 -0.15%, t -2.56).

**Baseline** (the live book, v18's simulator): 2007–16 Sharpe 0.52, worst fall -75%, excess +12.0% (t 1.77) · 2017–26 Sharpe 0.84, worst fall -37%, excess +12.6% (t 2.46).

## Part B · timing the buys

### Books entered 2007–2016

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | Trades / yr | Rule exits / yr | Win rate | Worst trade |
|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.52 | -75% | +19.1% | +12.0% | 1.77 | 46 | 0 | 53% | -89% |
| B1 cross | 0.52 | -67% | +18.5% | +10.2% | 1.55 | 44 | 0 | 53% | -89% |
| B2 state or cross | 0.54 | -72% | +19.8% | +12.1% | 1.88 | 45 | 0 | 53% | -89% |
| B3 cross, solid tape | 0.56 | -63% | +19.7% | +10.8% | 1.61 | 42 | 0 | 52% | -89% |
| B4 state or cross, solid tape | 0.53 | -69% | +19.2% | +11.3% | 1.68 | 44 | 0 | 51% | -89% |

### Books entered 2017–2026

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | 2017–21 | 2022–26 | Trades / yr | Rule exits / yr | Worst trade |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.84 | -37% | +27.2% | +12.6% | 2.46 | +196% | +4% | 48 | 0 | -78% |
| B1 cross | 0.85 | -36% | +25.8% | +10.8% | 2.41 | +136% | +13% | 44 | 0 | -81% |
| B2 state or cross | 0.86 | -35% | +27.0% | +12.1% | 2.36 | +189% | +2% | 46 | 0 | -78% |
| B3 cross, solid tape | 0.84 | -35% | +24.9% | +9.9% | 2.14 | +132% | +5% | 43 | 0 | -81% |
| B4 state or cross, solid tape | 0.85 | -35% | +26.5% | +11.6% | 2.24 | +179% | +1% | 45 | 0 | -78% |

What the timed buys paid against buying at the month-end (negative = cheaper):

| Variant | Period | Average buy vs month-end | Bought later than month-end | Those, vs month-end | Their wait (sessions) | Never bought |
|---|---|---|---|---|---|---|
| B1 cross | 2007–16 | +0.93% | 89% | +1.05% | 8.1 | 21% |
| B1 cross | 2017–26 | +2.36% | 93% | +2.55% | 7.2 | 22% |
| B2 state or cross | 2007–16 | +0.70% | 42% | +1.67% | 6.2 | 8% |
| B2 state or cross | 2017–26 | +1.61% | 51% | +3.18% | 5.6 | 7% |
| B3 cross, solid tape | 2007–16 | +1.18% | 89% | +1.32% | 8.0 | 30% |
| B3 cross, solid tape | 2017–26 | +2.21% | 92% | +2.39% | 7.2 | 27% |
| B4 state or cross, solid tape | 2007–16 | +0.87% | 41% | +2.12% | 5.9 | 16% |
| B4 state or cross, solid tape | 2017–26 | +1.52% | 50% | +3.06% | 5.8 | 11% |

**Chosen on 2007–16: B3 cross, solid tape** (Sharpe 0.56 vs 0.52; worst fall -63% vs -75%) → beats the baseline on both.

**B3 cross, solid tape: DOES NOT SHIP** - 2017–26 Sharpe 0.84 vs 0.84, worst fall -35% vs -37%, excess +9.9% (t 2.14; 2017–21 +132%, 2022–26 +5%).

## Part C · the short trigger as an exit

### Books entered 2007–2016

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | Trades / yr | Rule exits / yr | Win rate | Worst trade |
|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.52 | -75% | +19.1% | +12.0% | 1.77 | 46 | 0 | 53% | -89% |
| C1 short trigger · cash | 0.05 | -67% | +3.7% | -4.6% | -0.75 | 156 | 146 | 42% | -88% |
| C2 short trigger · buy at once | 0.20 | -79% | +7.0% | +1.2% | 0.21 | 251 | 222 | 46% | -88% |
| C3 both tapes red · cash | 0.45 | -79% | +16.4% | +9.6% | 1.35 | 50 | 12 | 51% | -89% |
| C4 both tapes red · buy at once | 0.38 | -79% | +13.5% | +7.2% | 0.98 | 55 | 15 | 49% | -88% |

### Books entered 2017–2026

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | 2017–21 | 2022–26 | Trades / yr | Rule exits / yr | Worst trade |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.84 | -37% | +27.2% | +12.6% | 2.46 | +196% | +4% | 48 | 0 | -78% |
| C1 short trigger · cash | 0.63 | -42% | +18.1% | +3.8% | 0.78 | +52% | -14% | 161 | 151 | -58% |
| C2 short trigger · buy at once | 0.66 | -47% | +20.6% | +6.7% | 1.56 | +62% | +10% | 262 | 229 | -61% |
| C3 both tapes red · cash | 0.80 | -36% | +25.5% | +11.1% | 2.17 | +165% | +0% | 49 | 7 | -78% |
| C4 both tapes red · buy at once | 0.81 | -39% | +26.7% | +12.4% | 2.31 | +194% | +2% | 50 | 8 | -78% |

**Chosen on 2007–16: C3 both tapes red · cash** (Sharpe 0.45 vs 0.52; worst fall -79% vs -75%) → does NOT beat the baseline on both: the part fails here.

**C3 both tapes red · cash: DOES NOT SHIP** - 2017–26 Sharpe 0.80 vs 0.84, worst fall -36% vs -37%, excess +11.1% (t 2.17; 2017–21 +165%, 2022–26 +0%).

## Part D · the Anumaan-timed book

### Books entered 2007–2016

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | Trades / yr | Rule exits / yr | Win rate | Worst trade |
|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.52 | -75% | +19.1% | +12.0% | 1.77 | 46 | 0 | 53% | -89% |
| D Anumaan-timed book (B1 entry + C1 exit) | 0.29 | -31% | +9.9% | -0.7% | -0.09 | 125 | 117 | 41% | -79% |

### Books entered 2017–2026

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | 2017–21 | 2022–26 | Trades / yr | Rule exits / yr | Worst trade |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.84 | -37% | +27.2% | +12.6% | 2.46 | +196% | +4% | 48 | 0 | -78% |
| D Anumaan-timed book (B1 entry + C1 exit) | 0.37 | -25% | +10.1% | -4.6% | -0.98 | -15% | -34% | 133 | 126 | -66% |

What the timed buys paid against buying at the month-end (negative = cheaper):

| Variant | Period | Average buy vs month-end | Bought later than month-end | Those, vs month-end | Their wait (sessions) | Never bought |
|---|---|---|---|---|---|---|
| D Anumaan-timed book (B1 entry + C1 exit) | 2007–16 | +1.35% | 87% | +1.55% | 7.8 | 21% |
| D Anumaan-timed book (B1 entry + C1 exit) | 2017–26 | +1.71% | 90% | +1.90% | 7.1 | 19% |


**D Anumaan-timed book (B1 entry + C1 exit): DOES NOT SHIP** - 2017–26 Sharpe 0.37 vs 0.84, worst fall -25% vs -37%, excess -4.6% (t -0.98; 2017–21 -15%, 2022–26 -34%).

## With cash at 0% (information)

| Variant | 2007–16 Sharpe | 2017–26 Sharpe | 2017–26 excess |
|---|---|---|---|
| baseline | 0.68 | 1.07 | +12.6% |
| B1 cross | 0.69 | 1.07 | +10.3% |
| B2 state or cross | 0.71 | 1.09 | +11.9% |
| B3 cross, solid tape | 0.73 | 1.06 | +9.3% |
| B4 state or cross, solid tape | 0.70 | 1.08 | +11.4% |
| C1 short trigger · cash | 0.20 | 0.82 | +1.9% |
| C2 short trigger · buy at once | 0.37 | 0.90 | +6.7% |
| C3 both tapes red · cash | 0.62 | 1.03 | +11.0% |
| C4 both tapes red · buy at once | 0.55 | 1.03 | +12.4% |
| D Anumaan-timed book (B1 entry + C1 exit) | 0.45 | 0.58 | -7.7% |

## Verdict

* Part A · long trigger: **no edge**; short trigger: **edge**
* Part B: B3 cross, solid tape → **does not ship**
* Part C: C3 both tapes red · cash → **does not ship**
* Part D: D Anumaan-timed book (B1 entry + C1 exit) → **does not ship**
* **Nothing ships.** The live book keeps its rule.
