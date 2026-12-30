# v36: the early turn, against P

The owner's rule: ladder inside, trend flat, close above the 50-day average, histogram above zero, risk momentum rising,
risk normal. `PROTOCOL.md` fixed it and the bar before any number. Full tables: `out/results.md`, `out/sets.csv`.

## Verdict: it fails. It neither replaces P nor earns a place beside it

Excess over the equal-weight 500, per signal date, before costs:

| | 10 sessions, 2007-16 | 10, 2017-26 | 21 sessions, 2007-16 | 21, 2017-26 |
|---|---|---|---|---|
| **P ▲ as shipped** | +0.77% (t 4.4) | +0.40% (t 3.1) | **+1.49%** (t 5.0) | **+0.88%** (t 3.7) |
| **E, the day all six first hold** (judged) | −0.01% (t 0.0) | −0.35% (t −2.1) | +0.33% (t 0.9) | **−0.65%** (t −2.4) |
| E, every day they hold | +0.15% (t 0.7) | −0.18% (t −1.0) | +0.76% (t 1.9) | −0.44% (t −1.6) |

* Longer holds do not help: over 42 and 63 sessions E is behind the market in both decades, while P's lead grows.
* E beat the market 45% and 43% of the time over 21 sessions; P 51% and 48%.
* It is rare: 1.7 names on an average evening in 2017-26, and none on 35% of evenings. P gives 7.6.

## What each condition does (looked at, not judged; 21 sessions)

* **Trend flat is what hurts most in 2017-26**: without it −0.65% becomes +0.17% (t 0.9), still nothing to trade.
* No version with one condition left out reaches t 2 on the plus side in either decade.

It fits what v21, v22 and v33 found: over a month or so the edge on these tapes is in the strong trend. P asks for a trend of 1 or more;
this rule asks for its absence.

P came out as v35 published it, and the ledger ran on all 1,707 stocks ever in the 500. Nothing in the app changes.

    SANKET_STORE=<v35's store>/splits V26_NOJOIN=1 python3 studies/v36_early_turn/run.py    # -> out/

This is research on past data, not advice on any trade.
