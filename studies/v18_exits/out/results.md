# v18 · results

Choices and verdicts as PROTOCOL.md fixes them, computed in `run.py`. Cash earns 6% a year (tables at 0%: `grid_*.csv`). Sharpe: the book's monthly returns over cash at 6%. Worst fall: on the book's daily value. Excess: over the equal-weight U500, net.

**Baseline** (the live book): 2007–16 Sharpe 0.52, worst fall -75%, excess +12.0% (t 1.77) · 2017–26 Sharpe 0.84, worst fall -37%, excess +12.6% (t 2.46). Reproduces v16 to the decimal.

## Part B · exits on single holdings

### Design, books entered 2007–2016 (sorted by Sharpe)

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | Trades / yr | Rule exits / yr | Win rate | Worst trade | Trades < −20% |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.52 | -75% | +19.1% | +12.0% | 1.77 | 46 | 0 | 53% | -89% | 21.3% |
| B5 below 100-day avg · cash · wait | 0.62 | -60% | +21.0% | +11.3% | 1.68 | 96 | 86 | 41% | -46% | 6.4% |
| B5 below 100-day avg · cash · free | 0.59 | -59% | +19.9% | +10.2% | 1.53 | 103 | 94 | 41% | -46% | 5.8% |
| B6 month-end cut 20% · cash · wait | 0.52 | -72% | +19.3% | +12.0% | 1.90 | 52 | 12 | 49% | -68% | 29.2% |
| B6 month-end cut 20% · refill · wait | 0.52 | -72% | +19.3% | +12.0% | 1.90 | 52 | 12 | 49% | -68% | 29.2% |
| B1 fixed stop 20% · refill · wait | 0.52 | -73% | +19.2% | +12.2% | 1.94 | 69 | 31 | 41% | -36% | 8.9% |
| B6 month-end cut 10% · cash · wait | 0.50 | -73% | +18.3% | +11.0% | 1.63 | 59 | 23 | 44% | -68% | 16.8% |
| B6 month-end cut 10% · refill · wait | 0.50 | -73% | +18.3% | +11.0% | 1.63 | 59 | 23 | 44% | -68% | 16.8% |
| B6 month-end cut 20% · cash · free | 0.50 | -73% | +18.2% | +11.0% | 1.69 | 53 | 12 | 49% | -68% | 29.0% |
| B6 month-end cut 20% · refill · free | 0.50 | -73% | +18.2% | +11.0% | 1.69 | 53 | 12 | 49% | -68% | 29.0% |
| B5 below 50-day avg · cash · free | 0.49 | -45% | +15.5% | +5.3% | 0.71 | 160 | 155 | 41% | -36% | 1.0% |
| B6 month-end cut 10% · cash · free | 0.47 | -76% | +17.4% | +10.3% | 1.47 | 59 | 22 | 44% | -68% | 17.4% |
| B6 month-end cut 10% · refill · free | 0.47 | -76% | +17.4% | +10.3% | 1.47 | 59 | 22 | 44% | -68% | 17.4% |
| B3 vol trailing 3.0σ · cash · wait | 0.47 | -76% | +17.3% | +10.4% | 1.53 | 49 | 8 | 49% | -79% | 23.7% |
| B3 vol trailing 3.0σ · cash · free | 0.45 | -77% | +16.5% | +9.7% | 1.35 | 49 | 8 | 49% | -79% | 23.8% |
| B5 below 50-day avg · cash · wait | 0.45 | -47% | +14.7% | +4.8% | 0.67 | 152 | 146 | 40% | -43% | 1.6% |
| B1 fixed stop 15% · cash · free | 0.45 | -66% | +16.1% | +8.3% | 1.21 | 69 | 39 | 35% | -29% | 1.9% |
| B1 fixed stop 20% · cash · wait | 0.45 | -71% | +16.1% | +8.8% | 1.35 | 60 | 27 | 41% | -34% | 9.4% |
| B1 fixed stop 25% · cash · wait | 0.45 | -75% | +16.2% | +9.4% | 1.42 | 56 | 20 | 44% | -39% | 35.7% |
| B1 fixed stop 20% · cash · free | 0.44 | -70% | +15.9% | +8.6% | 1.25 | 61 | 28 | 41% | -34% | 10.5% |
| B1 fixed stop 25% · cash · free | 0.43 | -74% | +15.6% | +8.6% | 1.20 | 56 | 21 | 46% | -39% | 37.2% |
| B3 vol trailing 3.0σ · refill · wait | 0.43 | -80% | +15.5% | +9.3% | 1.41 | 51 | 8 | 50% | -79% | 21.8% |
| B1 fixed stop 20% · refill · free | 0.42 | -77% | +15.3% | +9.1% | 1.37 | 70 | 31 | 40% | -34% | 11.0% |
| B3 vol trailing 3.0σ · refill · free | 0.42 | -80% | +15.4% | +9.4% | 1.44 | 51 | 9 | 50% | -79% | 22.7% |
| B1 fixed stop 10% · cash · wait | 0.41 | -62% | +14.6% | +6.4% | 1.01 | 82 | 55 | 29% | -28% | 1.0% |
| B4 monthly stop 20% · cash · wait | 0.41 | -64% | +14.8% | +7.2% | 1.16 | 65 | 34 | 44% | -39% | 15.1% |
| B3 vol trailing 2.5σ · cash · wait | 0.39 | -82% | +13.9% | +7.9% | 1.15 | 51 | 16 | 47% | -80% | 26.2% |
| B1 fixed stop 25% · refill · free | 0.39 | -76% | +13.9% | +7.4% | 1.04 | 61 | 22 | 46% | -38% | 36.9% |
| B1 fixed stop 15% · cash · wait | 0.39 | -70% | +13.8% | +6.4% | 0.94 | 68 | 38 | 36% | -29% | 1.6% |
| B1 fixed stop 25% · refill · wait | 0.38 | -77% | +13.5% | +7.2% | 1.04 | 61 | 22 | 45% | -38% | 36.9% |
| B1 fixed stop 10% · cash · free | 0.37 | -64% | +13.1% | +5.1% | 0.74 | 85 | 59 | 27% | -28% | 1.0% |
| B3 vol trailing 2.5σ · refill · wait | 0.36 | -83% | +12.6% | +6.9% | 0.97 | 55 | 16 | 47% | -72% | 23.5% |
| B2 trailing 30% · refill · wait | 0.35 | -69% | +12.7% | +5.7% | 0.78 | 70 | 32 | 46% | -41% | 27.0% |
| B3 vol trailing 2.5σ · cash · free | 0.34 | -82% | +12.1% | +6.2% | 0.81 | 52 | 16 | 47% | -80% | 25.8% |
| B4 monthly stop 20% · refill · wait | 0.34 | -77% | +12.0% | +5.8% | 0.99 | 80 | 41 | 43% | -39% | 16.2% |
| B2 trailing 30% · cash · wait | 0.32 | -68% | +11.6% | +4.5% | 0.67 | 61 | 29 | 45% | -41% | 27.7% |
| B2 trailing 25% · cash · wait | 0.32 | -63% | +11.7% | +4.1% | 0.61 | 68 | 41 | 44% | -34% | 25.4% |
| B2 trailing 25% · refill · wait | 0.32 | -74% | +11.6% | +5.1% | 0.69 | 83 | 47 | 43% | -36% | 23.7% |
| B2 trailing 30% · refill · free | 0.32 | -75% | +11.4% | +4.6% | 0.63 | 70 | 33 | 45% | -41% | 25.6% |
| B4 monthly stop 20% · cash · free | 0.32 | -70% | +11.4% | +4.4% | 0.64 | 68 | 38 | 42% | -41% | 16.7% |
| B5 below 100-day avg · refill · wait | 0.31 | -84% | +10.9% | +4.6% | 0.63 | 261 | 238 | 42% | -46% | 2.6% |
| B5 below 100-day avg · refill · free | 0.30 | -80% | +10.9% | +4.4% | 0.61 | 287 | 266 | 43% | -46% | 2.2% |
| B2 trailing 30% · cash · free | 0.30 | -72% | +10.8% | +4.0% | 0.59 | 62 | 30 | 45% | -41% | 28.1% |
| B4 monthly stop 15% · cash · wait | 0.29 | -54% | +10.6% | +2.8% | 0.42 | 82 | 58 | 39% | -34% | 5.1% |
| B3 vol trailing 2.5σ · refill · free | 0.29 | -85% | +9.8% | +4.6% | 0.62 | 56 | 16 | 47% | -80% | 23.3% |
| B4 monthly stop 20% · refill · free | 0.29 | -76% | +10.1% | +4.0% | 0.60 | 82 | 43 | 42% | -41% | 16.0% |
| B1 fixed stop 15% · refill · wait | 0.27 | -80% | +9.4% | +3.8% | 0.53 | 83 | 46 | 36% | -29% | 1.6% |
| B1 fixed stop 15% · refill · free | 0.27 | -81% | +9.3% | +4.0% | 0.56 | 87 | 49 | 35% | -30% | 1.6% |
| B3 vol trailing 2.0σ · refill · wait | 0.27 | -80% | +9.1% | +3.8% | 0.56 | 66 | 28 | 45% | -67% | 21.4% |
| B2 trailing 25% · refill · free | 0.26 | -77% | +9.3% | +2.9% | 0.38 | 86 | 49 | 42% | -39% | 24.0% |
| B2 trailing 25% · cash · free | 0.25 | -71% | +9.1% | +2.3% | 0.34 | 72 | 44 | 42% | -34% | 27.4% |
| B1 fixed stop 10% · refill · wait | 0.25 | -79% | +8.7% | +2.7% | 0.39 | 114 | 76 | 29% | -28% | 0.8% |
| B3 vol trailing 2.0σ · cash · free | 0.24 | -78% | +8.4% | +2.5% | 0.35 | 59 | 26 | 46% | -72% | 23.3% |
| B4 monthly stop 15% · cash · free | 0.23 | -63% | +8.7% | +1.3% | 0.20 | 85 | 61 | 39% | -34% | 5.4% |
| B4 monthly stop 15% · refill · wait | 0.23 | -74% | +8.0% | +2.2% | 0.35 | 110 | 74 | 39% | -34% | 5.6% |
| B3 vol trailing 2.0σ · refill · free | 0.23 | -84% | +7.5% | +2.5% | 0.34 | 68 | 30 | 44% | -67% | 21.0% |
| B3 vol trailing 2.0σ · cash · wait | 0.22 | -79% | +7.6% | +1.8% | 0.26 | 58 | 26 | 44% | -72% | 24.0% |
| B2 trailing 20% · cash · wait | 0.22 | -55% | +8.3% | +0.6% | 0.09 | 83 | 61 | 42% | -34% | 4.0% |
| B3 vol trailing 1.5σ · cash · wait | 0.22 | -72% | +7.9% | +1.3% | 0.21 | 72 | 46 | 41% | -50% | 18.2% |
| B4 monthly stop 15% · refill · free | 0.22 | -79% | +7.1% | +2.0% | 0.29 | 113 | 77 | 39% | -34% | 4.5% |
| B3 vol trailing 1.5σ · refill · free | 0.21 | -81% | +7.0% | +1.5% | 0.23 | 92 | 56 | 41% | -71% | 17.0% |
| B1 fixed stop 10% · refill · free | 0.21 | -78% | +7.0% | +1.4% | 0.21 | 118 | 81 | 28% | -28% | 0.7% |
| B3 vol trailing 1.5σ · cash · free | 0.20 | -75% | +7.2% | +0.9% | 0.12 | 73 | 47 | 41% | -50% | 20.8% |
| B4 monthly stop 10% · cash · free | 0.20 | -53% | +8.0% | -0.4% | -0.06 | 116 | 100 | 34% | -24% | 0.6% |
| B4 monthly stop 10% · cash · wait | 0.19 | -46% | +7.8% | -0.8% | -0.12 | 114 | 98 | 35% | -28% | 0.8% |
| B2 trailing 20% · cash · free | 0.19 | -64% | +7.2% | -0.2% | -0.04 | 86 | 64 | 41% | -34% | 5.2% |
| B2 trailing 20% · refill · free | 0.19 | -76% | +6.6% | +0.4% | 0.06 | 111 | 76 | 42% | -33% | 4.1% |
| B2 trailing 20% · refill · wait | 0.17 | -74% | +6.2% | -0.1% | -0.02 | 109 | 73 | 42% | -32% | 3.6% |
| B3 vol trailing 1.5σ · refill · wait | 0.17 | -80% | +5.5% | -0.1% | -0.01 | 91 | 55 | 41% | -50% | 17.8% |
| B2 trailing 15% · cash · free | 0.06 | -54% | +4.2% | -4.1% | -0.54 | 114 | 99 | 38% | -26% | 0.9% |
| B4 monthly stop 10% · refill · free | 0.04 | -78% | +1.2% | -4.4% | -0.77 | 184 | 148 | 34% | -23% | 0.3% |
| B5 below 50-day avg · refill · wait | 0.04 | -79% | +0.9% | -4.6% | -0.67 | 519 | 476 | 45% | -39% | 0.8% |
| B4 monthly stop 10% · refill · wait | 0.01 | -80% | +0.1% | -5.6% | -0.95 | 180 | 142 | 33% | -26% | 0.3% |
| B2 trailing 15% · refill · free | -0.03 | -79% | -1.0% | -6.8% | -1.18 | 170 | 134 | 39% | -28% | 0.7% |
| B5 below 50-day avg · refill · free | -0.04 | -82% | -2.1% | -7.2% | -1.11 | 541 | 509 | 45% | -39% | 0.7% |
| B2 trailing 15% · cash · wait | -0.06 | -55% | +1.1% | -7.4% | -1.10 | 111 | 97 | 37% | -27% | 0.9% |
| B2 trailing 15% · refill · wait | -0.13 | -81% | -4.0% | -10.0% | -1.70 | 165 | 129 | 39% | -27% | 0.7% |

**Chosen: B5 below 100-day avg · cash · free** (Sharpe 0.59 vs 0.52; worst fall -59% vs -75%) → beats the baseline on both.

### Second look, books entered 2017–2026 (the same variants, same order)

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | 2017–21 | 2022–26 | Trades / yr | Worst trade | Trades < −20% |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.84 | -37% | +27.2% | +12.6% | 2.46 | +196% | +4% | 48 | -78% | 12.9% |
| B5 below 100-day avg · cash · wait | 0.65 | -39% | +20.0% | +6.0% | 1.04 | +105% | -23% | 94 | -33% | 3.6% |
| B5 below 100-day avg · cash · free | 0.61 | -42% | +18.7% | +4.8% | 0.84 | +108% | -33% | 103 | -33% | 2.8% |
| B6 month-end cut 20% · cash · wait | 0.82 | -40% | +26.5% | +12.0% | 2.39 | +179% | +5% | 51 | -49% | 17.2% |
| B6 month-end cut 20% · refill · wait | 0.82 | -40% | +26.5% | +12.0% | 2.39 | +179% | +5% | 51 | -49% | 17.2% |
| B1 fixed stop 20% · refill · wait | 0.73 | -49% | +24.0% | +10.2% | 2.09 | +168% | -8% | 61 | -26% | 4.5% |
| B6 month-end cut 10% · cash · wait | 0.77 | -43% | +24.7% | +10.5% | 2.02 | +158% | -1% | 60 | -45% | 7.6% |
| B6 month-end cut 10% · refill · wait | 0.77 | -43% | +24.7% | +10.5% | 2.02 | +158% | -1% | 60 | -45% | 7.6% |
| B6 month-end cut 20% · cash · free | 0.82 | -40% | +26.6% | +12.1% | 2.42 | +182% | +5% | 51 | -49% | 17.2% |
| B6 month-end cut 20% · refill · free | 0.82 | -40% | +26.6% | +12.1% | 2.42 | +182% | +5% | 51 | -49% | 17.2% |
| B5 below 50-day avg · cash · free | 0.53 | -41% | +15.0% | +0.7% | 0.11 | +43% | -36% | 164 | -34% | 0.9% |
| B6 month-end cut 10% · cash · free | 0.73 | -46% | +23.6% | +9.6% | 1.81 | +143% | -5% | 61 | -45% | 7.6% |
| B6 month-end cut 10% · refill · free | 0.73 | -46% | +23.6% | +9.6% | 1.81 | +143% | -5% | 61 | -45% | 7.6% |
| B3 vol trailing 3.0σ · cash · wait | 0.84 | -35% | +27.5% | +12.9% | 2.29 | +227% | -3% | 51 | -51% | 14.6% |
| B3 vol trailing 3.0σ · cash · free | 0.81 | -36% | +26.4% | +11.9% | 2.17 | +198% | -3% | 51 | -51% | 15.1% |
| B5 below 50-day avg · cash · wait | 0.60 | -42% | +16.7% | +2.2% | 0.37 | +32% | -19% | 153 | -34% | 0.9% |
| B1 fixed stop 15% · cash · free | 0.64 | -44% | +21.0% | +7.5% | 1.48 | +144% | -23% | 65 | -26% | 0.9% |
| B1 fixed stop 20% · cash · wait | 0.72 | -38% | +23.3% | +9.5% | 1.80 | +186% | -20% | 56 | -29% | 5.2% |
| B1 fixed stop 25% · cash · wait | 0.79 | -38% | +25.6% | +11.3% | 2.22 | +191% | -5% | 52 | -31% | 22.7% |
| B1 fixed stop 20% · cash · free | 0.76 | -40% | +24.9% | +10.7% | 2.06 | +184% | -9% | 57 | -29% | 5.5% |
| B1 fixed stop 25% · cash · free | 0.79 | -38% | +26.0% | +11.8% | 2.22 | +213% | -9% | 53 | -31% | 22.5% |
| B3 vol trailing 3.0σ · refill · wait | 0.81 | -43% | +26.8% | +12.6% | 2.50 | +222% | -4% | 51 | -51% | 14.8% |
| B1 fixed stop 20% · refill · free | 0.77 | -48% | +25.4% | +11.4% | 2.18 | +198% | -7% | 62 | -30% | 5.2% |
| B3 vol trailing 3.0σ · refill · free | 0.82 | -42% | +27.3% | +12.9% | 2.53 | +231% | -3% | 52 | -51% | 14.9% |
| B1 fixed stop 10% · cash · wait | 0.66 | -40% | +20.9% | +7.1% | 1.36 | +118% | -17% | 78 | -24% | 0.7% |
| B4 monthly stop 20% · cash · wait | 0.67 | -39% | +22.0% | +8.3% | 1.63 | +172% | -25% | 62 | -36% | 9.5% |
| B3 vol trailing 2.5σ · cash · wait | 0.79 | -36% | +25.5% | +11.1% | 2.05 | +221% | -18% | 52 | -47% | 13.2% |
| B1 fixed stop 25% · refill · free | 0.75 | -46% | +24.8% | +11.0% | 2.31 | +198% | -10% | 55 | -32% | 22.2% |
| B1 fixed stop 15% · cash · wait | 0.64 | -42% | +20.7% | +7.1% | 1.39 | +153% | -28% | 64 | -26% | 0.8% |
| B1 fixed stop 25% · refill · wait | 0.79 | -46% | +26.4% | +12.4% | 2.39 | +225% | -7% | 55 | -32% | 22.4% |
| B1 fixed stop 10% · cash · free | 0.58 | -44% | +18.6% | +5.2% | 1.00 | +106% | -27% | 80 | -24% | 0.4% |
| B3 vol trailing 2.5σ · refill · wait | 0.74 | -49% | +24.8% | +11.3% | 2.39 | +184% | -4% | 56 | -47% | 13.7% |
| B2 trailing 30% · refill · wait | 0.72 | -49% | +23.6% | +10.0% | 2.11 | +152% | -4% | 62 | -36% | 17.5% |
| B3 vol trailing 2.5σ · cash · free | 0.83 | -37% | +26.7% | +12.1% | 2.22 | +199% | -2% | 53 | -47% | 13.1% |
| B4 monthly stop 20% · refill · wait | 0.74 | -43% | +24.7% | +11.1% | 2.25 | +187% | -6% | 69 | -36% | 10.1% |
| B2 trailing 30% · cash · wait | 0.72 | -43% | +23.0% | +9.0% | 1.81 | +155% | -14% | 56 | -31% | 17.4% |
| B2 trailing 25% · cash · wait | 0.66 | -45% | +21.2% | +7.4% | 1.43 | +135% | -20% | 62 | -29% | 15.9% |
| B2 trailing 25% · refill · wait | 0.72 | -53% | +24.1% | +10.5% | 2.20 | +162% | -3% | 72 | -29% | 14.6% |
| B2 trailing 30% · refill · free | 0.66 | -50% | +21.8% | +8.4% | 1.87 | +148% | -16% | 61 | -36% | 16.4% |
| B4 monthly stop 20% · cash · free | 0.67 | -38% | +22.1% | +8.5% | 1.58 | +186% | -28% | 63 | -36% | 10.7% |
| B5 below 100-day avg · refill · wait | 0.54 | -57% | +18.2% | +5.7% | 1.00 | +82% | -15% | 186 | -34% | 2.4% |
| B5 below 100-day avg · refill · free | 0.41 | -57% | +14.1% | +2.2% | 0.36 | +61% | -32% | 215 | -32% | 2.0% |
| B2 trailing 30% · cash · free | 0.70 | -43% | +22.6% | +8.7% | 1.71 | +155% | -16% | 57 | -31% | 18.1% |
| B4 monthly stop 15% · cash · wait | 0.57 | -44% | +18.7% | +5.4% | 1.05 | +97% | -23% | 79 | -33% | 4.6% |
| B3 vol trailing 2.5σ · refill · free | 0.78 | -50% | +26.2% | +12.3% | 2.48 | +202% | +0% | 56 | -47% | 14.2% |
| B4 monthly stop 20% · refill · free | 0.73 | -47% | +24.5% | +11.0% | 2.10 | +200% | -12% | 70 | -36% | 10.0% |
| B1 fixed stop 15% · refill · wait | 0.71 | -49% | +23.3% | +9.7% | 2.00 | +135% | -0% | 73 | -26% | 0.8% |
| B1 fixed stop 15% · refill · free | 0.58 | -56% | +19.8% | +7.1% | 1.45 | +105% | -13% | 76 | -26% | 0.9% |
| B3 vol trailing 2.0σ · refill · wait | 0.69 | -47% | +22.8% | +9.4% | 2.17 | +140% | -5% | 64 | -45% | 13.1% |
| B2 trailing 25% · refill · free | 0.69 | -55% | +22.8% | +9.4% | 1.92 | +141% | -6% | 73 | -29% | 15.1% |
| B2 trailing 25% · cash · free | 0.67 | -44% | +21.2% | +7.4% | 1.47 | +137% | -21% | 64 | -29% | 16.0% |
| B1 fixed stop 10% · refill · wait | 0.70 | -46% | +23.8% | +10.5% | 1.87 | +207% | -18% | 97 | -23% | 0.3% |
| B3 vol trailing 2.0σ · cash · free | 0.83 | -34% | +26.2% | +11.5% | 2.14 | +179% | -1% | 58 | -44% | 12.8% |
| B4 monthly stop 15% · cash · free | 0.49 | -43% | +16.2% | +3.2% | 0.63 | +96% | -38% | 81 | -31% | 4.7% |
| B4 monthly stop 15% · refill · wait | 0.55 | -64% | +18.5% | +6.2% | 1.35 | +66% | -1% | 96 | -30% | 4.1% |
| B3 vol trailing 2.0σ · refill · free | 0.61 | -55% | +20.5% | +7.7% | 1.67 | +121% | -13% | 64 | -44% | 14.6% |
| B3 vol trailing 2.0σ · cash · wait | 0.87 | -35% | +27.6% | +12.7% | 2.44 | +209% | +1% | 58 | -44% | 12.5% |
| B2 trailing 20% · cash · wait | 0.56 | -38% | +17.9% | +4.5% | 0.91 | +95% | -28% | 79 | -24% | 1.7% |
| B3 vol trailing 1.5σ · cash · wait | 0.57 | -46% | +18.5% | +5.0% | 0.90 | +133% | -37% | 72 | -38% | 10.2% |
| B4 monthly stop 15% · refill · free | 0.51 | -63% | +17.4% | +5.3% | 1.18 | +71% | -11% | 99 | -30% | 3.9% |
| B3 vol trailing 1.5σ · refill · free | 0.46 | -60% | +15.8% | +3.7% | 0.78 | +75% | -26% | 88 | -34% | 10.1% |
| B1 fixed stop 10% · refill · free | 0.58 | -56% | +19.6% | +7.0% | 1.65 | +104% | -12% | 101 | -23% | 0.2% |
| B3 vol trailing 1.5σ · cash · free | 0.52 | -43% | +17.3% | +4.2% | 0.76 | +124% | -41% | 72 | -38% | 10.2% |
| B4 monthly stop 10% · cash · free | 0.38 | -47% | +12.8% | -0.4% | -0.07 | +44% | -41% | 112 | -24% | 0.3% |
| B4 monthly stop 10% · cash · wait | 0.40 | -49% | +13.2% | -0.0% | -0.00 | +46% | -40% | 109 | -27% | 0.6% |
| B2 trailing 20% · cash · free | 0.45 | -45% | +14.9% | +2.0% | 0.40 | +69% | -36% | 82 | -27% | 1.6% |
| B2 trailing 20% · refill · free | 0.48 | -61% | +16.0% | +3.6% | 0.83 | +60% | -19% | 99 | -27% | 2.2% |
| B2 trailing 20% · refill · wait | 0.43 | -54% | +14.7% | +2.4% | 0.54 | +68% | -31% | 96 | -28% | 2.0% |
| B3 vol trailing 1.5σ · refill · wait | 0.55 | -47% | +18.7% | +6.4% | 1.24 | +139% | -30% | 87 | -38% | 10.9% |
| B2 trailing 15% · cash · free | 0.31 | -47% | +10.9% | -2.1% | -0.41 | +25% | -41% | 112 | -24% | 0.4% |
| B4 monthly stop 10% · refill · free | 0.46 | -61% | +15.7% | +3.6% | 0.85 | +58% | -18% | 155 | -27% | 0.2% |
| B5 below 50-day avg · refill · wait | 0.45 | -64% | +15.5% | +3.3% | 0.53 | +43% | -15% | 423 | -32% | 0.6% |
| B4 monthly stop 10% · refill · wait | 0.43 | -59% | +14.6% | +2.6% | 0.50 | +72% | -32% | 154 | -28% | 0.3% |
| B2 trailing 15% · refill · free | 0.35 | -60% | +12.1% | +0.2% | 0.05 | +45% | -35% | 151 | -27% | 0.3% |
| B5 below 50-day avg · refill · free | 0.33 | -66% | +11.7% | -0.1% | -0.01 | +37% | -36% | 471 | -37% | 0.6% |
| B2 trailing 15% · cash · wait | 0.37 | -44% | +12.5% | -0.7% | -0.13 | +34% | -37% | 107 | -33% | 0.7% |
| B2 trailing 15% · refill · wait | 0.33 | -59% | +11.5% | -0.4% | -0.09 | +35% | -34% | 148 | -27% | 0.5% |

**B5 below 100-day avg · cash · free: DOES NOT SHIP** - Sharpe 0.61 vs 0.84, worst fall -42% vs -37%, excess +4.8% (t 0.84; 2017–21 +108%, 2022–26 -33%).

## Part C · risk on the whole book

### Design, books entered 2007–2016 (sorted by Sharpe)

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | Avg exposure |
|---|---|---|---|---|---|---|
| **baseline** | 0.52 | -75% | +19.1% | +12.0% | 1.77 | - |
| C1 vol target 15% | 0.67 | -40% | +19.4% | +8.4% | 1.14 | 67% |
| C1 vol target 20% | 0.66 | -52% | +21.6% | +11.5% | 1.67 | 82% |
| C1 vol target 25% | 0.61 | -61% | +21.4% | +12.4% | 1.90 | 91% |
| C1 vol target 30% | 0.59 | -68% | +21.5% | +13.2% | 2.01 | 96% |
| C3 brake at −25% → 50% | 0.58 | -56% | +19.4% | +9.8% | 1.19 | 74% |
| C3 brake at −15% → 50% | 0.57 | -56% | +18.7% | +9.1% | 1.11 | 70% |
| C2 market < 200-day avg → 50% | 0.51 | -62% | +17.7% | +8.8% | 1.10 | 79% |
| C2 market < 200-day avg → 0% | 0.44 | -53% | +14.7% | +5.6% | 0.52 | 58% |

**Chosen: C1 vol target 15%** (Sharpe 0.67 vs 0.52; worst fall -40% vs -75%) → beats the baseline on both.

### Second look, books entered 2017–2026 (the same variants, same order)

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | 2017–21 | 2022–26 | Avg exposure |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.84 | -37% | +27.2% | +12.6% | 2.46 | +196% | +4% | - |
| C1 vol target 15% | 0.70 | -36% | +17.4% | +2.5% | 0.58 | +39% | -15% | 61% |
| C1 vol target 20% | 0.76 | -36% | +21.6% | +6.9% | 1.51 | +97% | -8% | 80% |
| C1 vol target 25% | 0.77 | -38% | +23.9% | +9.5% | 1.91 | +144% | -6% | 93% |
| C1 vol target 30% | 0.80 | -37% | +25.7% | +11.2% | 2.22 | +171% | -0% | 98% |
| C3 brake at −25% → 50% | 0.75 | -37% | +23.7% | +9.6% | 1.78 | +148% | -8% | 97% |
| C3 brake at −15% → 50% | 0.64 | -44% | +19.7% | +5.8% | 1.14 | +115% | -26% | 86% |
| C2 market < 200-day avg → 50% | 0.83 | -30% | +23.8% | +8.7% | 1.63 | +150% | -17% | 84% |
| C2 market < 200-day avg → 0% | 0.70 | -33% | +19.6% | +4.9% | 0.79 | +104% | -36% | 68% |

**C1 vol target 15%: DOES NOT SHIP** - Sharpe 0.70 vs 0.84, worst fall -36% vs -37%, excess +2.5% (t 0.58; 2017–21 +39%, 2022–26 -15%).

## Part D · sizing and keeping positions

### Design, books entered 2007–2016 (sorted by Sharpe)

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | Trades / yr | Rule exits / yr | Win rate | Worst trade | Trades < −20% |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.52 | -75% | +19.1% | +12.0% | 1.77 | 46 | 0 | 53% | -89% | 21.3% |
| D1 inverse-volatility buys | 0.57 | -72% | +21.2% | +13.4% | 1.96 | 46 | 0 | 53% | -89% | 21.3% |
| D4 skip > 40% above 50-day avg | 0.53 | -75% | +19.5% | +12.3% | 1.85 | 46 | 0 | 52% | -89% | 20.6% |
| D4 skip > 25% above 50-day avg | 0.52 | -76% | +19.3% | +12.0% | 1.78 | 47 | 0 | 55% | -89% | 20.1% |
| D2 trim above 2× equal share | 0.51 | -77% | +18.9% | +11.8% | 1.84 | 46 | 0 | 53% | -89% | 21.3% |
| D2 trim above 3× equal share | 0.50 | -74% | +18.5% | +11.3% | 1.70 | 46 | 0 | 53% | -89% | 21.3% |
| D3 equal weight monthly | 0.40 | -77% | +14.6% | +8.1% | 1.26 | 46 | 0 | 53% | -89% | 21.3% |

**Chosen: D1 inverse-volatility buys** (Sharpe 0.57 vs 0.52; worst fall -72% vs -75%) → beats the baseline on both.

### Second look, books entered 2017–2026 (the same variants, same order)

| Variant | Sharpe | Worst fall | Book / yr | Excess / yr | t | 2017–21 | 2022–26 | Trades / yr | Worst trade | Trades < −20% |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 0.84 | -37% | +27.2% | +12.6% | 2.46 | +196% | +4% | 48 | -78% | 12.9% |
| D1 inverse-volatility buys | 0.83 | -37% | +26.4% | +11.8% | 2.41 | +172% | +5% | 48 | -78% | 12.9% |
| D4 skip > 40% above 50-day avg | 0.79 | -38% | +25.4% | +11.2% | 2.20 | +167% | +0% | 48 | -78% | 13.4% |
| D4 skip > 25% above 50-day avg | 0.76 | -39% | +24.3% | +10.2% | 2.19 | +154% | -3% | 49 | -78% | 14.0% |
| D2 trim above 2× equal share | 0.85 | -36% | +27.2% | +12.5% | 2.44 | +202% | +1% | 48 | -78% | 12.9% |
| D2 trim above 3× equal share | 0.87 | -37% | +28.2% | +13.4% | 2.57 | +217% | +4% | 48 | -78% | 12.9% |
| D3 equal weight monthly | 0.82 | -37% | +26.6% | +12.1% | 2.33 | +183% | +3% | 48 | -78% | 12.9% |

**D1 inverse-volatility buys: DOES NOT SHIP** - Sharpe 0.83 vs 0.84, worst fall -37% vs -37%, excess +11.8% (t 2.41; 2017–21 +172%, 2022–26 +5%).

## Sensitivities of the chosen variants (information, not the verdict)

| Variant | Case | 2007–16 Sharpe | worst | 2017–26 Sharpe | worst | excess | t |
|---|---|---|---|---|---|---|---|
| baseline | costs 0.60% | 0.49 | -75% | 0.81 | -38% | +11.7% | 2.28 |
| B5 below 100-day avg · cash · free | as chosen | 0.59 | -59% | 0.61 | -42% | +4.8% | 0.84 |
| B5 below 100-day avg · cash · free | cash at 0% | 0.75 | -60% | 0.81 | -44% | +3.6% | 0.62 |
| B5 below 100-day avg · cash · free | costs 0.60% | 0.52 | -61% | 0.53 | -45% | +2.9% | 0.50 |
| C1 vol target 15% | as chosen | 0.67 | -40% | 0.70 | -36% | +2.5% | 0.58 |
| C1 vol target 15% | cash at 0% | 0.85 | -43% | 0.91 | -36% | +0.3% | 0.06 |
| C1 vol target 15% | costs 0.60% | 0.64 | -41% | 0.66 | -36% | +1.8% | 0.42 |
| D1 inverse-volatility buys | as chosen | 0.57 | -72% | 0.83 | -37% | +11.8% | 2.41 |
| D1 inverse-volatility buys | costs 0.60% | 0.55 | -72% | 0.80 | -38% | +10.9% | 2.22 |

## Verdict

* Part B: B5 below 100-day avg · cash · free → **fails**
* Part C: C1 vol target 15% → **fails**
* Part D: D1 inverse-volatility buys → **fails**
* **Nothing ships.** The live book keeps its rule.
