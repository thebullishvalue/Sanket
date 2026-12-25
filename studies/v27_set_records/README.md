# v27: the Signal Screen's P and L records, re-measured

> **Corrected in v12.3.0.** Funds were ranked as stocks here, and NSE's weekend sessions were missing. The same code on
> corrected data is in [`v35_splits`](../v35_splits/README.md), after [`v34_clean_data`](../v34_clean_data/README.md); its figures are the ones the app quotes.

The Signal Screen quoted v23's figures for its two sets (`engine.SET_RECORD`). v23 measured them with the Indicator
terminal's port of the engine, on v15's panel, where a stock that split got a new ISIN and restarted with no history.
v26 rebuilt the data (split-adjusted bars, ISINs joined across splits) and fires P and L with Sanket's own
`engine.add_features`. This study re-measures the two records the same way, on that data, so the screen quotes numbers
from the code it runs.

No rule changed and nothing was chosen here: same sets, same horizon, same measure as v23.

## Method (as v23's `sets.py`)

* Every U500 stock-day, 2007-26 (members of the latest month-end; Ranked Book universe rules).
* P ▲ and L ▼ as `engine.add_features` fires them, on daily OHLC from NSE's archive.
* Return from the close after the signal over 21 sessions (10 also shown), minus the equal-weight U500 over the
  same span; averaged per date; Newey-West t with lags = the horizon. Gross of costs.

```
SANKET_STORE=<v26 store> python3 studies/v27_set_records/run.py               # splits joined
SANKET_STORE=<v26 store> V26_NOJOIN=1 python3 studies/v27_set_records/run.py  # v15's panel as it was
```

## The engine matches v23's port

Run on the unjoined panel, Sanket's engine reproduces v23's published record to within a few hundredths:

| 21 sessions | v23 (terminal port) | v27 unjoined (Sanket engine) |
|---|---|---|
| P ▲ 2007-16 | +1.35% (t 3.8) | +1.35% (t 3.9) |
| P ▲ 2017-26 | +0.88% (t 3.7) | +0.86% (t 3.6) |
| L ▼ 2007-16 | −1.21% | −1.19% (t −4.5) |
| L ▼ 2017-26 | −0.74% | −0.75% (t −3.9) |

## The record with splits joined (what the screen now shows)

| 21 sessions | Events | Excess | t | Raw | Beat the market |
|---|---|---|---|---|---|
| P ▲ 2007-16 | 16,599 | **+1.38%** | 3.9 | +2.39% | 51% |
| P ▲ 2017-26 | 18,199 | **+0.84%** | 3.4 | +1.89% | 49% |
| L ▼ 2007-16 | 6,944 | **−1.09%** | −4.4 | +0.10% | 43% |
| L ▼ 2017-26 | 8,539 | **−0.69%** | −3.5 | +0.06% | 44% |

10 sessions: P +0.75% (t 4.0) / +0.35% (t 2.6); L −0.45% (t −3.2) / −0.29% (t −2.4). Full rows: `out/`.

Joining the splits moves each figure by a few hundredths: P is unchanged in substance, L is slightly weaker
(−1.09% / −0.69%, was −1.21% / −0.74%). Both sets still hold in both decades.

## What it means for the screen

* P ▲ beats the market by about one round trip's cost over a month, on average, and only about half its signals
  beat the market at all: it is an edge across many signals, not a call on any one. v26 found which P signals carry
  most of it (strong trend + momentum top fifth), and that the screen's own P adds little once those two are known.
* L ▼ is relative: its stocks still rose a little in raw terms in both decades. It marks names to avoid or
  underweight, not names that fall.
* Data note: NSE's archive is not dividend-adjusted; the app's Yahoo bars are. Readings on high-payout stocks can
  differ (v26 README: TECHM).

This is research on past data, not advice on any trade.
