# v26: picking among the screen's P ▲ names - a strong trend tape and momentum that agrees

The question came from the Signal Screen on 21 Dec 2026: of four P ▲ names on the F&O list, LAURUSLABS was picked by
judgment because it had the strongest trend tape and sat near the top of the Ranked Book's momentum ranking. A quick
test on today's F&O names (Yahoo bars, survivorship-biased) suggested the combination worked. `PROTOCOL.md` then fixed
the rule and the bar, and it was tested on every NSE stock since 2006 (point-in-time U500 and F&O, delistings
included). Full tables: `out/results.md`.

## Verdict: the combination earns, the P ▲ timing does not add to it - nothing ships to the screen

| U500, 10 sessions, net of 0.10% | 2007-16 | 2017-26 |
|---|---|---|
| every P ▲ | +0.64% (t 3.4) | +0.25% (t 1.9) |
| **P ▲ + strong trend (≥ 1.785) + momentum top fifth** | **+1.09% (t 4.0)** | **+1.07% (t 4.5)** |
| the same trend and momentum on days with **no** P ▲ (control, gross) | +0.80% (t 3.0) | +1.24% (t 5.5) |

* **Q1, the candidate earns - passes.** About +1.1% over the market per 10-session trade in both decades.
* **Q2, it beats every P ▲ - passes.** +0.41% (2007-16), +0.66% (2017-26, t 3.8) per date.
* **Q3, the P ▲ timing adds to trend and momentum - fails.** +0.30% (2007-16), +0.12% (2017-26, t 0.6). Stocks in a
  strong trend with top-fifth momentum did as well on any day as on the day P ▲ fired. The edge is the stock, not the
  pull-back.

By the protocol: **nothing is added to the screen; the finding points to the Ranked Book**, which already holds
momentum leaders for a month at a time.

On F&O (information): the candidate earns (+1.20%, +0.71% net, t 2.2 in 2017-26), but neither beats every P ▲ at
the bar (+0.47%, t 2.0, needed more than 2.0) nor beats the control (+0.37%, t 1.6).

## What carries the selection

Which half of the condition did the work changed between the decades:

| U500, per date, 10 sessions | 2007-16 | 2017-26 |
|---|---|---|
| strong trend over every P ▲ | +0.33% (t 2.0) | +0.57% (t 3.5) |
| momentum over every P ▲ | +0.13% (t 1.6) | +0.02% (t 0.4) |

Together they were steadier than either alone, which is why Q1 and Q2 pass. In the quick test on today's F&O names
momentum looked like the key; on the full, survivorship-free data it is the trend tape in 2017-26.

## One trade at a time

| U500, 10 sessions, 2007-26 | Beat the market | Median | Lost > 5% to it | Beat it by > 5% |
|---|---|---|---|---|
| every P ▲ | 49% | −0.12% | 20% | 22% |
| the candidate | 51% | +0.20% | 20% | 26% |

The edge is an average over many trades. One trade is close to a coin flip.

## Data notes

* **Rebuilt from NSE's archive** (v15's `fetch.py` and `panel.py`): 5,174 sessions, 2006 - 21 Dec 2026; checked
  against vyapti-data's session list for 2016-26 - one session (13 Jul 2020) had been marked a holiday because its
  file writes the year as two digits; `fetch.py` now reads both forms.
* **F&O membership** from NSE's month-end F&O bhavcopies (`fno.py`), all 252 months present.
* **Splits joined (added after the protocol, before any result of the full run was read).** A face-value split gives
  a stock a new ISIN, and v15's panel then starts it afresh: it cannot signal for 300 sessions or rank for a year.
  `run.py` joins the two ISINs when the same symbol moves to a new one within 10 sessions (443 joins); the split day's
  own return is missing (NSE's previous close on the new ISIN is the unadjusted price, so v15 drops it as a ±40% move). Without it MCX,
  split in Jan 2026, was missing from today's P ▲ names. The same gap exists in the live Ranked Book's data (MCX is
  unranked since its split) - not fixed here.
* **Dividends.** NSE's previous close is adjusted for splits, bonuses and rights, not dividends; the app's Yahoo bars
  are. On 21 Dec 2026 the study reproduces the screen's P ▲ for LAURUSLABS (trend 2.38 vs 2.39), MCX (1.54 vs 1.52)
  and KALYANKJIL (1.07 vs 1.08), but not TECHM, whose dividends lift its Yahoo trend tape to 1.15 against 0.86 here.
  Earlier studies (v20, v23) share this property.
* The 2007-2011 preview read on 21 Dec 2026 ran before the splits were joined; its numbers differ slightly from
  `out/results.md`.

## Files

`PROTOCOL.md` (committed before any number), `fno.py`, `run.py`, `report.py`, `out/results.md`, `out/groups.csv`,
`out/diffs.csv`, `out/spread.csv`, `out/failed.csv` (empty: every stock's ledger ran).
