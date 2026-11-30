# v14: does VAAYDO's option-positioning score give Sanket what its readings cannot?

Part 1 was an exploration on the data VAAYDO ships (Jul 2024 – Nov 2026). Part 2 is declared here, after Part 1
and **before any 2019–24 data was downloaded or computed**. Nothing in Part 2 may change once its data is in.

## Why

Every study since v10 (v13 above all) found that Sanket's readings forecast risk but say almost nothing about which
stock will beat its peers over 10 bars: the largest consistent gap is about 0.03σ. VAAYDO (thebullishvalue/Vaaydo)
found the same of price charts, and one thing that does carry information across NSE F&O stocks: where the options
crowd is positioned.

## Part 1: exploration (done) - `measure.py`, `condition.py`, `out/results.md`

VAAYDO's score (its own `vaaydo/signal.py`, imported) on its bundled inputs, scored with Sanket's peer-relative
score (`studies/v13_lab`): the 10-bar return from the bar after the signal, minus the same-date mean of the F&O
stocks, over the stock's trailing σ of 10-bar returns, in the signal's direction. 221 stocks, spot prices.

| | Result |
|---|---|
| Rank IC, every 10th session | +0.046, t = 3.0 (n = 58) |
| Held days ▼ (leaning to calls, short) | +0.111σ, 95% interval +0.061 … +0.152 |
| Held days ▲ (leaning to puts, long) | −0.045σ, −0.112 … +0.029 |
| By half-year (both sides) | +0.13, −0.02, +0.06, −0.06, +0.04 |
| Pragyam's trend and risk regime as filters | no split separates (intervals overlap) |

Part 1 formed one hypothesis VAAYDO never stated: **the information is on the short side.**

## Part 2: confirmation, fixed here

**Data.** NSE's F&O bhavcopy, 1 Jul 2019 – 5 Jul 2024 (the pre-UDiFF archive VAAYDO's long test reads), fetched
with VAAYDO's own `vaaydo/data/legacy.py`. Inputs by VAAYDO's `features.day_features(d, legacy=True)`; the score by
its `signal.scores`; the book by its `signal.replay`. Nothing re-implemented.

**Prices.** Each stock's front futures contract, as VAAYDO trades it: the nearest expiry with more than 3 sessions
left; a day's return is taken within one contract (yesterday's active contract, its close today over its close
yesterday). A daily move beyond ±25% is dropped as a corporate action (this archive carries no adjustment factors).
Futures, not spot, so a name that later left F&O is still measured (the bundled spot history holds only today's
names).

**Outcome.** As Part 1: fwd = the 10-session return from the session after the signal; peer = the same-date mean
over stocks with an outcome (at least 8); σ = the stock's trailing std of its realised 10-session returns, 500
sessions, **at least 120** (Part 1 used 250; the archive is shorter at its start); score = side × (fwd − peer) / σ.

**Hypotheses and thresholds.** Intervals are 95%, block bootstrap over sessions (blocks of 10, 2,000 draws).

| | Hypothesis | Passes when |
|---|---|---|
| H1 | the score ranks the cross-section | mean rank IC on every 10th session > 0, t ≥ 2 |
| H2 | the short side works | held days ▼: interval above 0 |
| H3 | the short side carries it | (held days ▼) − (held days ▲): interval above 0 |
| H4 | the long side | reported, no threshold |

Every year is reported. 2023 – Jun 2024 is reported apart: VAAYDO's author used it as validation, and it was flat.

**What is not out of sample.** VAAYDO's author saw 2019–22 when fixing the 10-session smoothing and the 5% / 15%
bands. H1 and H2 on 2019–22 are therefore a re-measurement with Sanket's score on futures, not a pristine holdout.
H3 is new: it was formed in Part 1 on 2024–26 and has never been tested on these years.

**The decision.** Sanket's screener gains a positioning set only if H1 and H2 pass here; its long side only if
held days ▲ also has an interval above 0. Either way the result is written to `README.md` beside this protocol.
