# v38: what P's winners had in common, and whether P can be evolved from it

Written on 30 Dec 2026, before any number here was computed. The question is the owner's: take every P ▲, read the six
parameters in depth, see what the ones that did well had, and build the best P from that.

## The trap this is built around

Looking only at winners finds what winners **and losers** share: a volatile stock is in both. So every reading is shown for
winners and losers side by side, and any rule is learned on 2007-16 and checked on 2017-26, which plays no part in making it.

## Data

Every P ▲ on the point-in-time 500, v35's data, next open to the close of the 21st session, excess over the equal-weight 500
(v37's measure). The six parameters as **numbers**, not yes/no, at the signal's close: the ladder's lean (`lg_ladx`), the trend
tape (`lg_trend`), the distance from the 50-day average in %, the histogram (`lg_u`: how far below zero P's crossing went), risk
momentum (`lg_rmom`), and the risk rank (`lg_prk`). Signals with all six known; P is re-measured on the same signals.

## Part 1, description (both decades)

Winners = the best fifth of a decade's P signals, losers = the worst fifth. For each parameter: its median among winners,
losers and the rest; and the excess in each fifth of the parameter, with fifths cut on 2007-16.

## Part 2, evolution (learned on 2007-16 only)

* **V1, the best rule.** Every rule of one to three conditions "parameter above / below a cut", cuts at the 2007-16 fifths. The
  one with the highest 2007-16 excess that keeps at least a quarter of P's signals.
* **V2, the score.** Each parameter's fifths earn the 2007-16 mean excess of that fifth; a signal's score is the sum of its six.
  Keep signals scoring above the 2007-16 median.
* **V3, the trees.** Boosted trees on the six (depth 3, 200 trees, rate 0.03, leaves of 300 or more), fixed here and not tuned.
  Keep signals scoring above the 2007-16 median.

**Luck.** V1's search is repeated 200 times with the parameters slid against the outcomes, so nothing real is left to find:
what the best of so many rules earns then.

**Learning as it goes.** V2 and V3 also learned afresh each January from 2012 on all signals finished before it, and applied to
that year, 2012-26: reported.

## The bar

A version replaces P only if on 2017-26: its excess has t ≥ 2.0; its gain over P has **t ≥ 2.4** (three are tried); the gain is
positive in both 2017-21 and 2022-26; and it beats P among F&O members. A pass is recorded live first. Otherwise P stays.

2017-26 has been read many times, and v37 showed these conditions, as yes/no, on it: a pass is weaker evidence than it looks.
This is research on past data, not advice on any trade.
