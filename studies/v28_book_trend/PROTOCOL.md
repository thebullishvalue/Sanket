# v28: a strong-trend filter on the 20-name Ranked Book

Declared before any v28 number was computed.

## Where the question comes from (and what has already been seen)

v26 asked how to pick among the Signal Screen's P ▲ names. Its strongest group was not a P ▲ group at all: its control
C1, every U500 stock-day with a strong trend tape (`LG_Trend` ≥ 1.785) **and** a place in the Ranked Book's top fifth,
beat the equal-weight U500 by +0.80% (2007-16) and +1.24% (2017-26) over 10 sessions, gross. P ▲'s timing added
nothing on top of it (G3 − C1: +0.12%, t 0.6). So the finding points at the Ranked Book, which already holds top-fifth
names but pays no attention to their trend tape.

What v26 did **not** measure: top-fifth names **without** a strong trend. Whether the tape separates better from
worse names inside the top fifth - the thing a filter needs - is unseen. The 20-name book's own record on this data
has been seen (v12.0.11: +12.3% a year over the U500 on 2017-26, t 2.20; 2007-16 +8.8%; worst fall −73% in 2008).

## Data

v26's: NSE's own end-of-day archive 2006-26, every EQ stock including later delistings, split-adjusted, ISINs joined
across face-value splits, open/high/low as ratios to the close. Rankings: `ranks.Engine` on that panel (the app's
engine), point-in-time U500, the composite of momentum 6-1 and residual momentum. The trend tape: Sanket's
`engine.add_features` (default settings, daily), the same run as v26/v27, read on the **month-end session the book is
ranked on** (known at the decision; the trade is at the next session's close). A name with no tape reading yet is
treated as not strong.

## Q1 - does the tape separate names inside the top fifth? (the mechanism)

At each month-end, the U500's top fifth by the composite (`book` flag), split into **strong** (`LG_Trend` ≥ 1) and
**not strong** (< 1). Each group's equal-weight return from the next session's close to the next month's trade
(the book's month), minus the equal-weight U500's. Per month: strong − not strong; mean and Newey-West t (3 lags),
2007-16 and 2017-26. The 1.785 cut is reported beside it. Gross of costs (no trading rule here).
**Separates** when the difference at the cut of 1 is positive in both decades with t ≥ 2.0 in 2017-26.

## Q2 - does the filter improve the 20-name book? (the rule)

The book as shipped (v16): hold 20; each month sell names ranked worse than 100 (or unranked), buy the best-ranked
names not held with the proceeds, split equally; no re-weighting; 0.40% on every rupee bought or sold.

| Variant | Change to the book |
|---|---|
| **A** | none (the book as shipped) |
| **B1** | buy only names with `LG_Trend` ≥ 1, best-ranked first, from ranks 1-100 |
| **B2** | buy only names with `LG_Trend` ≥ 1.785, best-ranked first, from ranks 1-100 |
| **C1** | B1, and also sell a holding whose `LG_Trend` is below 0 (its trend has turned down) |

When fewer eligible names exist than open slots, the eligible names found split the proceeds; when none, the
proceeds go to the holdings kept, pro rata (as v16 does when nothing is bought). The book can then hold fewer than 20
until a later month fills it.

**Choosing, on 2007-16 only:** for each of B1, B2, C1, the monthly net excess minus A's (books entered 2007-16).
The variant with the highest Newey-West t of that difference is chosen; if none has a positive mean, nothing is
chosen and v28 stops at "the book stays as it is".

**The bar, on 2017-26 (books entered from Jan 2017), one look at the chosen variant:**
1. its monthly net excess minus A's is positive, with t ≥ 2.0, and positive in 2017-21 **and** 2022-26;
2. it still passes the book's own bar (v16): net excess over the U500 with t ≥ 2.0, positive in both halves.

Reported beside it, not part of the bar: every variant on both decades; the worst fall of the book and of its
excess (2008 included); buys a month; months a name is held; names held on average.

## What ships

* The chosen variant passes both: the Ranked Book's buy rule (and sell rule, for C1) changes to it, the record is
  rebuilt with it, and the trend tape is added to the nightly bundle for the names the book can buy (the bundle holds
  closes only today, so this needs open/high/low for those names).
* Q2 fails and Q1 shows a separation: nothing changes in the rule; the Ranked Book's Top-100 table may show each
  name's trend tape as information, with the v28 result beside it.
* Both fail: nothing changes. The README says so.

Nothing is tuned after this file: no other cut, no other band, no other horizon.
