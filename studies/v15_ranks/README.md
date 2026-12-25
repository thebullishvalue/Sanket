# v15: a ranked screener that passed its own confirmation

> **Corrected in v12.3.0.** Funds were ranked as stocks here, and NSE's weekend sessions were missing. The same code on
> corrected data is in [`v35_splits`](../v35_splits/README.md), after [`v34_clean_data`](../v34_clean_data/README.md); its figures are the ones the app quotes.

> **Re-run with split stocks joined (Dec 2026, Sanket v12.0.11).** NSE issues a new ISIN on a face-value split, and
> this panel keyed stocks by ISIN, so a stock that split restarted with no history. With the ISINs joined the broad
> book reads **+6.5% a year on 2017–26 (t 2.8)** to Sep 2026, design +5.5%; the app's record
> (`data/ranks/record.parquet`) is the joined re-run.

**Result.** One rule passed the bar `PROTOCOL.md` set before any number was computed: **composite B** - rank the
point-in-time top 500 NSE stocks each month by the average of their momentum 6-1 rank and their residual-momentum
rank, and hold the top fifth. On 2017–2026, which no choice had seen, it beat the equal-weight top 500 by **+6.4% a
year after costs** (t = 2.75, Sharpe of the excess 0.86, worst −11%, 9 of 11 years up). Nothing else passed.

## How it was found

1. **Data** (`fetch.py`, `panel.py`): NSE's own end-of-day archive, every EQ stock on every session from 2 Jan 2006 to
   27 Nov 2026: 5,157 sessions, 4,608 stocks, delistings included (survivorship-free). Returns from NSE's adjusted
   previous close; stocks followed by ISIN through renames (from about 2011).
2. **Protocol** (`PROTOCOL.md`, committed before the data was in): ten documented characteristics, a point-in-time
   U500 rebuilt each month by liquidity, a long-only monthly top-quintile book bought the session after the signal,
   **0.40% on every unit bought or sold** (0.80% a round trip), measured against the equal-weight U500.
3. **Exploration, 2007–2016 only** (`EXPLORATION.md`, committed before the confirmation ran): nothing cleared t = 2;
   2009's crash rebound cost every momentum and defensive book 30–43%. Two composites carried: B (momentum 6-1 +
   residual momentum, t = 1.37) and D (residual momentum + 52-week high, t = 1.28).
4. **Confirmation, 2017–2026, one run** (`out/confirm.md`): twelve tests at t ≥ 2.64 (Bonferroni over twelve), each
   also positive in 2017–21 and in 2022–26.

## The confirmation

| | | Net / yr | t | Sharpe | Worst | Years up | 2017–21 | 2022–26 | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| **B** | **Momentum 6-1 + residual momentum** | **+6.4%** | **2.75** | **0.86** | **−11%** | **9/11** | **+62.5%** | **+12.1%** | **PASS** |
| D | Residual momentum + 52-week high | +6.0% | 2.37 | 0.73 | −13% | 9/11 | +55.0% | +12.1% | fail (t) |
| F1 | Momentum 12-1 | +5.8% | 2.34 | 0.74 | −11% | 8/11 | +43.0% | +19.9% | fail (t) |
| F3 | Residual momentum | +5.0% | 2.28 | 0.70 | −11% | 8/11 | +40.6% | +13.6% | fail (t) |
| F2 | Momentum 6-1 | +2.5% | 1.07 | 0.32 | −20% | 7/11 | +23.6% | −0.0% | fail |
| F4 | 52-week high | +0.3% | 0.10 | 0.03 | −35% | 6/11 | +9.8% | −9.5% | fail |
| F8 | Delivery | +0.8% | 0.35 | 0.11 | −20% | 5/11 | +16.1% | −9.4% | fail |
| F10 | Small size | −0.6% | −0.30 | −0.10 | −22% | 5/11 | −8.0% | +1.4% | fail |
| F9 | Illiquidity | −1.1% | −0.42 | −0.14 | −30% | 5/11 | −11.8% | −1.6% | fail |
| F6 | Low beta | −2.3% | −0.64 | −0.21 | −48% | 4/11 | −8.3% | −17.5% | fail |
| F5 | Low volatility | −3.0% | −0.84 | −0.29 | −49% | 5/11 | −12.0% | −19.7% | fail |
| F7 | Short-term reversal | −8.1% | −4.04 | −1.24 | −57% | 1/11 | −31.3% | −36.1% | fail |

Composite B, year by year (net excess over the equal-weight U500):

| 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| +8.4% | +13.3% | +11.0% | +0.0% | +16.3% | +1.5% | +12.4% | −3.2% | +1.6% | −0.1% |

## What it means, and what it does not

* **It is momentum, measured honestly in India.** Stocks that have beaten the market over the last six months, and
  whose gains came from themselves rather than from the market's swing, kept beating it over the next month. This is
  the best-documented effect in equities; v15's contribution is to measure it on Indian stocks without survivorship
  bias, after realistic costs, with its rules fixed before the test.
* **It is a book, not a signal on one name.** The edge is a few percent a year across ~100 names. Any one name it
  ranks first can and often will lag; it is the top fifth, held and refreshed monthly, that earned +6.4%.
* **It fades and it crashes.** 2024–26 is flat (−3.2%, +1.6%, −0.1%). On 2007–16 the same rule lost about 29% to
  the universe in 2009, when the market rebounded from its crash and last year's losers led. Expect years like both.
* **Costs are stated, not tuned.** 0.80% a round trip on ~3.5 replacements of the book a year (~2.8% a year of
  drag). A trader paying less keeps more (gross +9.2% a year).
* **Price returns.** Dividends are in neither the book nor the benchmark; low-volatility and value-like names, which
  pay more, are slightly understated.
* **Short-term reversal is robustly wrong in India** (0 of 10 years up in 2007–16, 1 of 11 in 2017–26), but in
  2017–26 its loss is almost all its own turnover (gross −0.5% a year): last month's winners kept winning in the
  first decade, not clearly in the second.
* **Knowledge.** These ten characteristics come from the literature, and the protocol's author knew roughly how
  factor investing fared after 2017. Every definition, threshold, cost and composite was fixed in the protocol or on
  2007–2016, and all twelve tests are reported.

## Reproduce

```
SANKET_STORE=<dir> python3 studies/v15_ranks/fetch.py 2006-01-02 2026-11-27   # ~600 MB, about 1.5 hours
SANKET_STORE=<dir> python3 studies/v15_ranks/panel.py
SANKET_STORE=<dir> python3 studies/v15_ranks/research.py explore --years
SANKET_STORE=<dir> python3 studies/v15_ranks/research.py confirm --years --composite B=F2,F3 --composite D=F3,F4
```
