# v16: a book a person can run - 20 names, about 4 trades a month

> **Corrected in v12.3.0.** Funds were ranked as stocks here, and NSE's weekend sessions were missing. The same code on
> corrected data is in [`v35_splits`](../v35_splits/README.md), after [`v34_clean_data`](../v34_clean_data/README.md); its figures are the ones the app quotes.

> **Re-run with split stocks joined (Dec 2026, Sanket v12.0.11).** v15's panel keyed stocks by ISIN, and NSE issues a
> new ISIN on a face-value split, so a stock that split restarted with no history and could not rank for a year. With
> the ISINs joined, on the same NSE archive: the 20-name book earns **+12.3% a year over the equal-weight 500 on
> 2017–26 (t 2.22)**, positive in 2017–21 and 2022–26, so it still ships; 2007–16 reads +8.8% (was +12.0%). The
> choice of the variant does not survive the re-run: on 2007–16 the protocol's rule now picks N = 30, K = 100, which
> reads +8.6% (t 1.94, 2022–26 negative) on 2017–26 and would not have shipped. The app's record
> (`data/ranks/book20_record.parquet`) is the joined re-run.

**Result.** Chosen on 2007–2016 by the rule `PROTOCOL.md` fixed beforehand, then checked once on 2017–2026: hold
**20 names**; each month **sell only the ones ranked worse than 100** (out of the top fifth) and **buy the
best-ranked names not held** with the proceeds; leave the rest alone. On 2017–2026 it beat the equal-weight NSE top
500 by **+12.6% a year after costs (t = 2.46)**, positive in 2017–21 and in 2022–26, so it ships. About 4 buys and
4 sells a month; a name is held about five months.

## Design, 2007–2016 (`out/design.md`)

Twelve variants: N = 10, 15, 20, 30 names; hold while ranked at most N, 2N or 100. The highest t was N = 30, K = 100
(1.85); N = 20, K = 100 was within 0.1 of it (1.77) with fewer buys a month (3.9 against 5.9), so by the rule it was
chosen. Every variant beat the universe in 7 of 10 years; every one lost heavily in 2008–09 (the chosen book's own
worst drawdown was −73%, against the universe's own fall).

## Second look, 2017–2026 (`out/second.md`)

| | Excess / yr | t | Sharpe (excess) | Worst (excess) | Book / yr | U500 / yr | Book worst | Buys / month | Months held | Years up |
|---|---|---|---|---|---|---|---|---|---|---|
| **20 names, hold to rank 100** | **+12.6%** | **2.46** | **0.85** | **−20%** | **+27.2%** | **+13.4%** | **−32%** | **4.0** | **4.8** | **9/11** |
| v15's broad book (top fifth, re-formed monthly) | +6.4% | 2.75 | 0.86 | −11% | | | | ~25 | | 9/11 |

By year (excess over the 500): 2017 +13.8%, 2018 +28.6%, 2019 +8.6%, 2020 +40.1%, 2021 +29.4%, 2022 −4.1%,
2023 +11.1%, 2024 −11.0%, 2025 +2.2%, 2026 +7.0%.

## What it means

* **Fewer names, larger swings.** The small book's excess was twice the broad book's in 2017–26, with the same
  Sharpe: more return, more risk. Its worst run against the universe was −20% (−47% in 2007–16), the broad book's −11%.
* **It falls with the market, and harder in a crash.** It is long-only stocks: in 2008 it fell 73% from its peak.
  In 2022–26 it was ahead of the universe by only 3.8% in all.
* **Letting winners run is part of the rule.** Holdings are never re-weighted; a name that keeps its rank keeps its
  gains, and can grow to a large share of the book.
* **A second look, not a pristine holdout.** 2017–26 is where v15's broad book passed. What had not been seen there is
  this rule (how few names, how wide a band, no re-weighting), and it was chosen on 2007–16 alone.
