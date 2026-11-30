# v23 · results

Signals on U500 stock-days, 2007–26 (as PROTOCOL.md). Excess: over the equal-weight U500; raw: the stock's own return. From the close after the signal. t: Newey-West, lags = horizon.

## 2007–16

| Signal | Side | Signals | Per stock per year | Excess 10d | Excess 21d | Excess 63d | Raw 21d |
|---|---|---|---|---|---|---|---|
| Triangle up (the script's) | long | 0 | 0.00 | +nan% (t nan) | +nan% (t nan) | +nan% (t nan) | +nan% (t nan) |
| Dip in a strong trend (v20 W1) | long | 13,248 | 2.72 | +0.79% (t 5.3) | +1.71% (t 6.1) | +3.53% (t 6.3) | +2.94% (t 4.1) |
| Dip in a strong trend, no market condition (added after seeing the results) | long | 16,479 | 3.38 | +0.72% (t 3.7) | +1.35% (t 3.8) | +3.41% (t 3.5) | +2.40% (t 3.6) |
| Bottom locator (v20) | long | 1,202 | 0.25 | +0.13% (t 0.3) | +0.98% (t 1.0) | +0.17% (t 0.2) | +2.09% (t 1.3) |
| v19 long trigger | long | 66,196 | 13.58 | -0.01% (t -0.1) | -0.00% (t -0.0) | +0.33% (t 0.7) | +1.05% (t 1.5) |
| Triangle down (the script's) | short | 0 | 0.00 | +nan% (t nan) | +nan% (t nan) | +nan% (t nan) | +nan% (t nan) |
| Laggard in a strong market (v20) | short | 16,373 | 3.36 | -1.49% (t -6.8) | -2.89% (t -6.5) | -6.33% (t -5.6) | -0.97% (t -0.8) |
| v19 short trigger, both tapes red | short | 26,472 | 5.43 | -0.54% (t -4.5) | -1.28% (t -5.7) | -3.13% (t -4.9) | -0.29% (t -0.4) |

## 2017–26

| Signal | Side | Signals | Per stock per year | Excess 10d | Excess 21d | Excess 63d | Raw 21d |
|---|---|---|---|---|---|---|---|
| Triangle up (the script's) | long | 33 | 0.01 | -0.31% (t -0.3) | +1.19% (t 1.2) | +2.47% (t 1.3) | +3.42% (t 5.6) |
| Dip in a strong trend (v20 W1) | long | 15,501 | 3.18 | +0.46% (t 3.9) | +0.88% (t 4.1) | +2.01% (t 4.0) | +1.94% (t 3.5) |
| Dip in a strong trend, no market condition (added after seeing the results) | long | 17,905 | 3.67 | +0.35% (t 2.6) | +0.88% (t 3.7) | +2.09% (t 4.2) | +1.92% (t 3.5) |
| Bottom locator (v20) | long | 2,645 | 0.54 | +0.27% (t 0.8) | +0.80% (t 1.7) | -1.39% (t -1.5) | +1.87% (t 1.8) |
| v19 long trigger | long | 68,131 | 13.98 | +0.03% (t 0.5) | -0.00% (t -0.0) | +0.09% (t 0.4) | +1.28% (t 2.7) |
| Triangle down (the script's) | short | 115 | 0.02 | -1.10% (t -2.3) | -1.47% (t -1.8) | -2.28% (t -1.1) | +0.33% (t 0.4) |
| Laggard in a strong market (v20) | short | 18,299 | 3.75 | -0.71% (t -3.6) | -1.64% (t -4.5) | -4.09% (t -4.5) | +0.82% (t 1.0) |
| v19 short trigger, both tapes red | short | 24,712 | 5.07 | -0.40% (t -4.2) | -0.82% (t -4.8) | -2.47% (t -5.9) | +0.35% (t 0.7) |

## Verdict

* Dip in a strong trend (v20 W1) vs the triangle up: **does not beat it** where comparable (the triangle has fewer than 30 signals in 2007–16: not comparable there); the triangle's own 2017–26 t is 1.2 on 33 signals · raw 21-session return with its side in both decades
* Dip in a strong trend, no market condition (added after seeing the results) vs the triangle up: **does not beat it** where comparable (the triangle has fewer than 30 signals in 2007–16: not comparable there); the triangle's own 2017–26 t is 1.2 on 33 signals · raw 21-session return with its side in both decades
* Bottom locator (v20) vs the triangle up: **does not beat it** where comparable (the triangle has fewer than 30 signals in 2007–16: not comparable there); the triangle's own 2017–26 t is 1.2 on 33 signals · raw 21-session return with its side in both decades
* v19 long trigger vs the triangle up: **does not beat it** where comparable (the triangle has fewer than 30 signals in 2007–16: not comparable there); the triangle's own 2017–26 t is 1.2 on 33 signals · raw 21-session return with its side in both decades
* Laggard in a strong market (v20) vs the triangle down: **beats it** where comparable (the triangle has fewer than 30 signals in 2007–16: not comparable there); the triangle's own 2017–26 t is -1.8 on 115 signals · raw 21-session return NOT with its side in both decades
* v19 short trigger, both tapes red vs the triangle down: **does not beat it** where comparable (the triangle has fewer than 30 signals in 2007–16: not comparable there); the triangle's own 2017–26 t is -1.8 on 115 signals · raw 21-session return NOT with its side in both decades

## Appendix · Sanket's Single Date sets B and C, the same way

Sets as `engine.SET_CONDITIONS` defines them (calm = the risk tape's bottom third; not rising = risk momentum not rising; ladder leaning = ladX's sign; trend = T's sign). Set A is the triangle above.

| Signal | Side | Signals 07–16 | Excess 21d 07–16 | Signals 17–26 | Excess 21d 17–26 | Raw 21d 17–26 |
|---|---|---|---|---|---|---|
| Set B ▲ (flip up, calm) | long | 11,325 | -0.01% (t -0.0) | 10,725 | +0.22% (t 1.1) | +1.23% |
| Set C ▲ (B ▲ + trend up) | long | 7,437 | +0.48% (t 1.3) | 7,308 | +0.56% (t 2.5) | +1.45% |
| Pull-back mark ▲ (trend ≥ 1, u crosses below 0) | long | 16,479 | +1.35% (t 3.8) | 17,905 | +0.88% (t 3.7) | +1.92% |
| Set B ▼ (flip down, calm) | short | 16,298 | -0.32% (t -1.4) | 18,735 | -0.23% (t -1.7) | +0.76% |
| Set C ▼ (B ▼ + trend down) | short | 6,857 | -1.21% (t -4.5) | 8,259 | -0.74% (t -3.6) | +0.05% |
