# v29: ranking on momentum and the trend tape together

> **Corrected in v12.3.0.** Funds were ranked as stocks here, and NSE's weekend sessions were missing. The same code on
> corrected data is in [`v35_splits`](../v35_splits/README.md), after [`v34_clean_data`](../v34_clean_data/README.md); its figures are the ones the app quotes.

v28 found that the trend tape separates better from worse names inside the Ranked Book's top fifth, but that a filter
on the 20-name book's buys did not help. v29 asked, as `PROTOCOL.md` fixed before any number: does a ranking that
uses the tape **with** momentum beat the ranking as shipped? Full tables: `out/results.md`; month rows: `out/*.csv`.

## Verdict: the ranking stays as it is

The tape-aware ranking was better in every period and every book, but on 2017-26 its edge over the ranking as
shipped was too small to clear the bar.

**Chosen on 2007-16:** R3 (momentum 6-1, residual momentum and the tape, a third each). Its broad book beat R0's by
+2.6% a year (t 3.1). R2 (the tape weighing as much as both momenta) was close: +2.4%, t 2.4.

**The bar on 2017-26:**

| | R0, as shipped | R3 | R3 − R0 | Bar |
|---|---|---|---|---|
| Broad book (top fifth), excess / yr | +6.3% (t 2.7) | +7.1% (t 3.1) | **+0.8% (t 1.25)** | needs t ≥ 2.0: **fail** |
| … the difference by half | | | 2017-21 +0.6%, 2022-26 +7.5% (summed months) | |
| 20-name book, excess / yr | +12.3% (t 2.2) | +13.2% (t 2.6) | +0.9% (t 0.4) | passes its own part |

Part 1 failed, so per the protocol nothing changes. The 20-name book on R3 did pass its own part: t 2.6, up in both
halves, ahead of R0's book. That is reported, not acted on.

## What it does show

* **The direction is the same everywhere.** R3 beat R0 in the broad and 20-name books in both decades. R2 did too.
  Turnover fell from 57% to 52% of the broad book a month, and the 20-name book bought 3.5 names a month instead of
  3.9. Neither book's crash changed: 2008 was −59% to −64% for every ranking.
* **The edge is small and recent.** The rankings share 89% (R3) and 84% (R2) of their top fifth, so they differ by
  about ten names in a hundred. On 2017-26, nearly all of R3's edge came in 2022-26. +0.8% a year with t 1.25 is what
  a real but small improvement looks like, and it is also what noise looks like.
* **2017-26 was a second look.** v28 had already shown the tape separating names inside the top fifth on these
  years. That makes the failed bar more telling, not less: even with that help, the improvement did not reach t 2.

## What would settle it

More months. R3's rule is fixed now, so every month from Jan 2027 is a clean out-of-sample month for it. Recording
R3 beside R0 in the nightly bundle would answer the question in a few years without a new study. That needs the tape
nightly (open/high/low for the top 500), which is the cost the protocol named. It is a decision to take, not a result
to ship.

## Recorded from Dec 2026 (v12.1.0)

The nightly refresh records R3 beside the shipped ranking from the 31 Dec 2026 month-end (`ranks.update_shadow`;
Record · Shadow · R3 in the app). Before it was switched on, the protocol's check on the tape's window was run
(`window.py` → `out/window.md`): the tape from only the 760 sessions the bundle keeps, against the full-history tape,
at 59 month-ends since 2012. Tape values agree to a median difference of 0.000 (95th percentile 0.004), and R3's top
fifth differs by one name in 3 of 59 months (under the protocol's one in ten). The bundle's open/high/low were
backfilled from NSE's archive (`backfill_ohlc.py`), and the tape read from the bundle itself at the Nov 2026
month-end matched the study's (486 names, median difference 0.0003, identical R3 top 100 and top 20).

## Checks

R0 here is the app's ranking exactly (`run.py` asserts every month's top fifth matches `ranks.Engine.rank`). Its
books reproduce the app's records on this data: broad +6.3% (t 2.72) on books entered 2017-26 to Nov 2026 (the app
shows +6.5%, t 2.80, to Sep 2026); 20 names +12.3% (t 2.22).

This is research on past data, not advice on any trade.
