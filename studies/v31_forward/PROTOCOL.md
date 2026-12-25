# v31: what the forward record decides, and when

Declared on 24 Dec 2026, before any R3 shadow month and any live P ▲ or L ▼ outcome existed. (Corrected the same
day, still before any: the count of v29's months, which book falls between the two series, and their mean, read from the files.)

Sanket does not tune itself. Its rules change only through a study with a protocol written first. This file fixes,
in advance, the two decisions the live record is allowed to make, so that the record can decide them and nothing else:

* **A** - whether the Ranked Book switches from its shipped ranking (R0) to R3 (v29);
* **B** - what the live record of the Signal Screen's two sets, P ▲ and L ▼, may conclude.

Both are computed by code from the data the nightly job stores, on fixed review dates. Between reviews the app shows
the running numbers and draws no conclusion from them.

**Review dates:** the first NSE session of February 2028, 2029, 2030, 2031 and 2032. A review uses every month (A) or
every event (B) whose holding period has ended by that session.

## A. R3: promote it, or retire it

**What is compared.** v29's R3 (momentum 6-1, residual momentum and the trend tape, a third each) against R0 (the
shipped momentum composite), in both books as v29 defined them: the broad book (the top fifth, equal weight) and the
20-name book (v16's rule). Monthly net excess over the equal-weight U500, 0.40% on every rupee traded.

**The series.** v29's 2017-26 months (`studies/v29_rank_trend/out/broad_months.csv` and `book20_months.csv`, the
books v29 counted as its second look, entered after 31 Dec 2016: Jan 2017 - Nov 2026, 119 months; R3 was chosen on
2007-16) followed by the shadow record's months (`data/ranks/shadow_record.parquet`, books ranked from the 31 Dec 2026
month-end). The Dec 2026 book, ranked on 30 Nov 2026 before the shadow began and still open when v29 ran, is in
neither. The 2017-26 months used the tape on each stock's full history; the shadow reads it on the store's history (about 4.6 years from v12.2.0).

**The bar at a review.** R3 is promoted if all three hold:

1. **Broad, pooled:** the mean of R3's monthly net excess minus R0's, over v29's months and the shadow's, has a
   Newey-West t (3 lags) of **2.5 or more at the reviews of 2028-2031, and 2.0 or more at the review of 2032**. The
   higher bar at the earlier looks pays for looking five times.
2. **Broad, forward alone:** the same difference averaged over the shadow's months only is above zero. The 2017-26
   months were seen; the forward months must point the same way.
3. **20 names, forward alone:** the R3 20-name book's monthly net excess minus the shipped book's, averaged over the
   shadow's months, is zero or above. (Its R3 book starts from the shipped book's holdings, so early months differ
   little.)

**What happens.**

* **Promoted at a review:** the Ranked Book switches to R3 in the next release; its records are rebuilt from v29's
  months and the shadow. R0 is then recorded beside it as the shadow, the same way.
* **Not promoted at the review of 2032:** R3 is retired. The shadow stops, and the app says R3 did not pass.
* **Between reviews, nothing switches**, however the running numbers look. R3's definition (its three parts, their
  weights, the top fifth, the books) does not change during the test; any change to it, or to the shipped ranking for
  another reason, ends this test and needs a protocol of its own.

**What to expect.** Over v29's 2017-26 months R3 led by about 0.8% a year with a monthly spread of 0.54% (t 1.25).
If R3's edge is the size it was on 2007-16 (+2.6% a year), the pooled t should reach about 2.0 around 2030 and 2.5 by
2032. If it is the 2017-26 size, it will not pass, and R3 is retired in 2032. The test separates those two, slowly.

## Amendment, 25 Dec 2026 (before any shadow month, and before any live outcome)

An audit found funds ranked among the stocks and NSE's weekend sessions missing (studies/v34_clean_data). Corrected
before the shadow's first month-end (31 Dec 2026) and before any live event's window had ended:

* Part A pools v29's 119 months **recomputed on the corrected data**: R3 − R0 is +1.3% a year, t 1.81 (was +0.8%,
  t 1.25). The bars, the review dates and R3's definition do not change. The pooled t starts higher, so R3 may pass
  sooner than "What to expect" says.
* Part B's three sessions so far (22-24 Dec 2026) are computed again: LIQUIDBEES' L ▼, a cash fund, leaves; CHOLAFIN
  and GVT&D's L ▼ of 22 Dec, crowded out by funds before, come in. The tested means a review compares with become
  P +0.36% and L −0.24% (10 sessions). Nothing else changes, and no logged session is computed again after this.

## Second amendment, 25 Dec 2026 (before any shadow month, and before any live outcome)

NSE's previous close is not adjusted for bonuses and splits, as every study here had assumed (studies/v35_splits).
Corrected the same day:

* Part A pools v29's 119 months recomputed with those returns put right: R3 − R0 is +1.3% a year, t 1.92 (was t 1.81).
  The bars, the review dates and R3's definition do not change.
* Part B's three sessions were computed again: the same 23 events. The tested means a review compares with become
  P +0.40% and L −0.25% (10 sessions).

## B. The live record of P ▲ and L ▼

**What is logged.** From **22 Dec 2026**, the first session no study has read: every P ▲ and L ▼ that fires on an
NSE top 500 stock (the members at the latest month-end before the session, as v27). Each is computed with
`engine.add_features`, default settings, daily, on the stock's stored NSE bars from the **1,665 calendar days up to
that session**: the same depth the screen fetches (1,300 days plus 365). Split ISINs are joined as the Ranked Book
joins them.

L depends on how much history it is given: its band widths are learned online over every bar it has seen. On v26's
data the 1,665-day depth agrees with the full-history L of v27's record on about 88-90% of L events (P agrees on all).
So the live L is the L the screen shows, which is close to, but not exactly, the L whose record is quoted.

**Outcomes.** From the close of the session after the signal to the close 10 sessions later (the screen's hold), and
21 sessions later, minus the equal-weight U500 over the same span: v27's measure. Each outcome is written once, when
its window ends.

**Measured.** Events averaged per signal date, the dated series' mean tested with a Newey-West t, lags = the horizon
(v27). Events, dates and how often one event beat the market are shown beside it.

**What a review may conclude** (10 sessions, each set on its own):

1. **Not holding live:** the live mean is on the wrong side of zero with t beyond 2.0 that way (P: t ≤ −2.0; L:
   t ≥ +2.0). The screen marks the set "not holding live" on its card and tooltip, and a study is opened. The set
   keeps firing: no rule changes because of this record.
2. **Weaker live than tested:** from the review of 2030 on (three years of events), the live mean falls short of the
   set's tested 2017-26 mean (P +0.35%, L −0.29%, in its own direction) with a t of 2.0 or more for that shortfall.
   The screen shows the live record beside the tested one and says it is weaker.
3. **Otherwise** the live record is shown beside the tested one, with its count, and no conclusion.

**What to expect.** P fires about 1,800 times a year on the top 500, on about 220 dates. At its tested size a year
of it gives a t near 0.8, so the record can show a clear failure within a few years, not a small fade.

## What this file does not allow

No weight, cut-off, horizon, universe or rule of either test changes after this file. No extra looks. A result
between reviews is not a result. Any new idea the live record suggests becomes a new study with its own protocol.

This is research on past data and a record of live data, not advice on any trade.
