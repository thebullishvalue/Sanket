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

## Entry at the same close or the next open (added after the results, at the owner's request)

The protocol buys at the next session's close, as every study here. `entry.py` buys the same signals at the signal day's
close, or at the next open, and sells at the close of the 21st session after the signal; the market is measured from the
same moment. Excess over 21 sessions:

| | Same close, 2007-16 | 2017-26 | Next open, 2007-16 | 2017-26 |
|---|---|---|---|---|
| P | +1.50% (t 4.9) | +0.88% (t 3.6) | +1.54% (t 5.1) | +0.89% (t 3.6) |
| E | +0.42% (t 1.1) | −0.64% (t −2.3) | +0.42% (t 1.1) | −0.61% (t −2.2) |

The verdict does not depend on the entry. All horizons: `out/entry.csv`. Where the archive has no usable open (35 of E's
signals, 164 of P's, or an open equal to the close) that day's close stands in for it.

P came out as v35 published it, and the ledger ran on all 1,707 stocks ever in the 500. Nothing in the app changes.

    SANKET_STORE=<v35's store>/splits V26_NOJOIN=1 python3 studies/v36_early_turn/run.py    # -> out/

This is research on past data, not advice on any trade.
