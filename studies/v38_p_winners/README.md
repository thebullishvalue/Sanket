# v38: what P's winners had in common, and whether P can be evolved from it

30,532 P signals on the 500 with all six parameters known, bought at the next open and sold at the close of the 21st session.
`PROTOCOL.md` fixed the method and the bar before any number. Tables: `out/results.md`; afterwards: `out/posthoc.md`.
The risk rank needs three years of bars, so "2007-16" here starts in April 2009.

## Verdict: all three evolved versions fail the bar. P stays

| | Learned 2007-16 | 2017-26 | Gain on P | F&O gain |
|---|---|---|---|---|
| P (same signals) | +1.59% | +0.82% (t 3.2) | | |
| V1, best of 11,248 rules | +2.41% | +1.28% (t 4.0) | +0.47% (t 1.9) | −0.02% |
| **V2, the score of all six** | +1.95% | +1.30% (t 4.6) | **+0.49% (t 2.7)** | **−0.07% (t −0.4)** |
| V3, trees | +3.00% | +1.11% (t 4.0) | +0.30% (t 1.7) | +0.07% |

V2 passed every test but one: among F&O members it adds nothing. V1's +2.41% is only just better than the +2.38% that the same
search finds one time in twenty when there is nothing to find.

## Winners looked almost the same as losers

On the signal's day the best fifth and the worst fifth had nearly the same readings on all six. Shown a winner and a loser, no
parameter tells which is which more than 54% of the time (50% is a coin). Low risk marks the middle, not the winners: winners and
losers both had more risk than the rest.

## What did matter, by fifths

* **Trend tape.** The strongest fifth (above 1.83) was the best in both decades: +2.17%, +2.26%; the others +1.2-1.5%, then
  +0.6-1.3%.
* **Distance from the 50-day average.** The further above, the better: lowest fifth +0.93% / +0.04%, highest +2.07% / +1.46%.
* **Risk momentum rising** (top fifth) was among the weaker fifths in both, and the **risk rank** paid less as it rose in 2017-26.
* **Ladder and histogram:** no steady pattern.

This is the opposite of v36's rule, which asked for a flat trend and rising risk.

## Looked at afterwards

* Most of V2's gain in 2017-26 is the strong trend: with the trend at or below 1.51 the score adds nothing (−0.03%).
* The strong trend is not news. v26 found it on these stocks, and v30 tested it on the next 500: it failed there. v26 also found such
  stocks did as well on days with no P: the edge is the strong stock, which the Ranked Book already holds.
* Among F&O members a trend above 1.83 gained +0.39% (t 0.7), then −0.18% (t −0.4).

Nothing in the app changes.

    SANKET_STORE=<v35's store>/splits V26_NOJOIN=1 python3 studies/v38_p_winners/events.py <events.parquet>
    python3 studies/v38_p_winners/run.py <events.parquet>        # needs scikit-learn (not one of the app's packages)
    python3 studies/v38_p_winners/posthoc.py <events.parquet>

This is research on past data, not advice on any trade.
