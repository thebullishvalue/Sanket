# v37: P with the owner's conditions added

`PROTOCOL.md` fixed the 15 versions, the way the best is picked and the bar before any number. Bought at the next open,
sold at the close of the 21st session after the signal, excess over the equal-weight 500 before costs. All 15:
`out/results.md`, `out/sets.csv`.

## Verdict: fail. No combination is shown to be better than P

Trend flat and histogram above zero can never hold on P's bar, which leaves four conditions and 15 combinations.

| | 2007-16 | 2017-26 | Gain on P, 2017-26 | F&O, 2017-26 |
|---|---|---|---|---|
| **P as shipped** | +1.54% (t 5.1) | +0.89% (t 3.6) | | +0.50% |
| **P + risk normal** (picked on 2007-16) | +1.95% (t 4.6) | +0.87% (t 3.0) | −0.02% (t −0.1) | +0.44% |
| P + above the 50-day average | +1.60% (t 5.2) | +1.10% (t 4.2) | +0.21% (t 3.0) | +0.51% |
| P + above the 50-day average + risk normal | +1.89% (t 4.2) | +1.09% (t 3.7) | +0.21% (t 0.9) | +0.62% |
| P + ladder inside | +1.46% (t 5.1) | +0.85% (t 3.3) | −0.04% (t −0.3) | +0.55% |
| P + risk momentum rising | +1.34% (t 2.7) | +0.11% (t 0.3) | −0.78% (t −2.3) | +0.08% |

The version that did best on 2007-16 was no better than P afterwards.

## Looked at, not judged

* **The 50-day average is the one worth watching.** It keeps 84% of P's signals and was a little ahead in both decades
  (+0.06%, t 0.6, then +0.21%, t 3.0). P's signals below the average were weak: +1.04% and +0.22%. But it was found by
  looking at 15 versions, for which t 3.0 is only about the level chance would need, it added nothing to speak of in 2007-16,
  and among F&O members it adds nothing (−0.08%, then +0.01%).
* **Risk momentum rising hurts P** in 2017-26 (−0.78%, t −2.3).
* The highest figures of 2017-26 (+1.44%, all four conditions; +1.40%, all but the ladder) rest on 207 and 325 signals in
  ten years, were below P in 2007-16, and their gains over P have t 0.8.

Nothing in the app changes.

    SANKET_STORE=<v35's store>/splits V26_NOJOIN=1 python3 studies/v37_p_filters/run.py    # -> out/

This is research on past data, not advice on any trade.
