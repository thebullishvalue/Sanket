# v28: a strong-trend filter on the 20-name Ranked Book

v26 found that a strong trend tape plus a place in the Ranked Book's top fifth beat the market whether or not P ▲
fired. v28 asked, as `PROTOCOL.md` fixed before any number: does the trend tape separate better from worse names
inside the top fifth (Q1), and does a trend filter improve the 20-name book after costs (Q2)?
Full tables: `out/results.md`; month rows: `out/q1_months.csv`, `out/q2_months.csv`.

## Verdict: the book stays as it is

**Q1 - the tape does separate names inside the top fifth.** Each month, top-fifth names with the trend tape at 1 or
more beat those below it (gross, equal weight, over the U500):

| Cut | 2007-16 | 2017-26 |
|---|---|---|
| tape ≥ 1 (55-63 of the ~100 names) | +12.3% a year (t 2.2) | **+15.4% a year (t 2.9)** |
| tape ≥ 1.785 (about 20) | +13.1% (t 1.5) | +22.6% (t 2.8) |

The not-strong names earned about −3% a year against the market in both decades; the strong ones +9% to +12%.

**Q2 - the filter does not improve the book.** No variant beat the book as shipped on 2007-16, so none was chosen and
the 2017-26 bar was never reached. On 2017-26, shown for information, every variant also trails it:

| Book (net of costs, over the U500) | 2007-16 | 2017-26 | 2008, book |
|---|---|---|---|
| **A, as shipped** | **+8.8% (t 1.3)** | **+12.3% (t 2.22)** | −62% |
| B1, buy only tape ≥ 1 | +7.9% | +9.8% | −61% |
| B2, buy only tape ≥ 1.785 | +3.5% | +11.0% | −79% |
| C1, B1 and sell when the tape falls below 0 | +0.9% | +10.1% | −68% |

The filter did not soften 2008 either.

## Why the two answers differ

The book buys from the very top of the ranking, and **79% of the names ranked 1-20 already have the tape at 1 or
more** (64% at ranks 21-50, 48% at 51-100: a descriptive count of the filter variable, not a test). Most of the weak
tapes, and most of Q1's separation, sit in the lower part of the top fifth, which the book rarely buys. The filter
mostly swaps a top-ranked name for a lower-ranked one, and that swap did not pay. A held name also stays about five
months, while the tape is read only on the day it is bought.

## A gap in the protocol, found and fixed while running

The protocol said a filtered book could hold fewer than 20 names "until a later month fills it", but not where the
money for that later buy comes from. v16's code funds buys only from that month's sales, so the first run gave names
bought into an empty slot **no money**, and in 2008 B2's book emptied and produced undefined returns. The rule used
(`run.py`, `simulate`) funds such a slot the way v16 funds its first month: 1/20 of the book, trimmed pro rata from
the names kept, both legs at 0.40%. With nothing kept, the book's value is split 1/20 a name and the rest waits in
cash. The book as shipped never has such a slot after its first month, so A is v16's book exactly (it reproduces the
app's record, +12.3%, t 2.22 against 2.20; the split join here is v26's, which matches `ranks.join_splits` closely
but not to the last month). Before the fix, the verdict was the same: B1 −1.2%, B2 −3.1%, C1 −2.5% a year against A
on 2007-16, none chosen.

## What changes

Nothing in the book's rule. The protocol allowed showing each name's tape in the Top-100 table when Q1 separates.
It isn't added: the bundle holds closes only, so the tape needs open/high/low for 500 names every night, and v28
shows it would not change what the book buys. The finding is kept here. A top-fifth name with a weak tape is, on this
history, one to rank lower than its momentum alone suggests. A test of that would rank on momentum and tape
together, which is a new study.

This is research on past data, not advice on any trade.
