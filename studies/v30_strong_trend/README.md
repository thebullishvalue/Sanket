# v30: a stronger trend cut-off for P ▲ (T ≥ 1.785)

v26 found that, on the NSE top 500, P ▲ names with a trend tape of 1.785 or more beat the other P ▲ names. That was
read after the fact, on data already seen in both decades. `PROTOCOL.md` (committed before any number) fixed the cut-off
and tested it where no P ▲ result had been read: **NSE liquidity ranks 501-1000 (N500)**, point in time, same filters
as the top 500, 2007-26. The top 500 (U500) is reported beside it as the seen reference.

## Verdict: the cut-off does not carry to the next 500 names - nothing ships

| N500, 10 sessions (the screen's hold), per date | 2007-16 | 2017-26 | Bar |
|---|---|---|---|
| **Q1** strong (GS) minus the rest (GW) | +0.77% (t 1.76) | **−0.15% (t −0.50)** | > 0 both, t ≥ 2 in 2017-26: **fails** |
| **Q2** strong P ▲ (GS) over the market | +1.14% (t 2.91) | +0.44% (**t 1.54**) | > 0 both, t ≥ 2 in 2017-26: **fails** |
| Q3 (information) strong P ▲ minus strong trend with no P (CS) | +0.23% (t 0.58) | −0.34% (t −1.41) | - |

In 2017-26 the strong pull-backs among the next 500 names did slightly **worse** than the others. By the protocol,
nothing is added to the screen: P keeps its cut-off of 1, and the Trend column stays as it is.

## The seen reference (U500) - reproduced, and why it is not enough

| U500, 10 sessions | 2007-16 | 2017-26 |
|---|---|---|
| strong minus every P ▲ (v26's split) | +0.33% (t 2.01) | +0.57% (t 3.45) |
| strong minus the rest | +0.54% (t 2.13) | +0.82% (t 3.61) |
| strong minus strong trend with no P | +0.23% (t 1.09) | +0.14% (t 0.74) |

v26's numbers reproduce exactly. On the top 500 the separation is large in 2017-26, but it was found on this data and
does not appear on the next 500. On both universes the last row is near zero: where strong P ▲ names did well, strong-
trend names did as well on days with no pull-back (v26's finding again).

## By trend band (10 sessions, every P ▲)

| T on the signal bar | N500 2007-16 | N500 2017-26 | U500 2007-16 | U500 2017-26 |
|---|---|---|---|---|
| 1 - 1.25 | +0.56% | +0.57% | +0.65% | +0.21% |
| 1.25 - 1.5 | +0.59% | +0.61% | +0.89% | +0.34% |
| 1.5 - 1.785 | +0.90% | +0.38% | +0.66% | +0.46% |
| 1.785 - 2.25 | +1.07% | +0.58% | +1.30% | +1.12% |
| 2.25 and above | +0.80% | +0.37% | +0.83% | +1.14% |

Only the U500 in 2017-26 rises steadily with T. Elsewhere the bands are uneven, and on the next 500 in 2017-26 they
are flat.

## What did hold: P ▲ itself, on stocks it had never been measured on

| Every P ▲, 10 sessions, over the market | 2007-16 | 2017-26 |
|---|---|---|
| N500 (unseen) | +0.63% (t 3.23) | +0.62% (t 4.00) |
| U500 (v27) | +0.74% (t 3.92) | +0.35% (t 2.63) |

Not a question the protocol asked (G0 is reported as information), but it is the first measurement of set P outside
the top 500, and it holds in both decades. Smaller names cost more to trade: at 0.40% a round trip the next 500's
edge is about +0.2% per trade, and at 0.80% it is negative. One signal is still close to a coin flip: 46% of next-500
P ▲ events beat their market (median −0.7%), 48-51% on the top 500.

## Where the trend question goes from here

The trend tape's forward test is already running: the Ranked Book's R3 shadow (v29) ranks on momentum and the tape
together and is recorded beside the shipped ranking from the Dec 2026 month-end, on months no study has seen.

## Data and files

v26's store (NSE archive Jan 2006 - 21 Dec 2026, delistings included, splits joined). N500 had fewer than 500 names
in 2007-09 and 2013-14 (median 199 in 2007, 350-375 in 2008-09); 500 from 2015. The ledger ran on all 2,625 stocks ever
in either universe, none failed.

```
SANKET_STORE=<v26 store> python3 studies/v30_strong_trend/run.py
```

`PROTOCOL.md`, `run.py`, `out/groups.csv` (every group, both horizons, gross and net), `out/diffs.csv`,
`out/spread.csv` (one trade at a time), `out/sizes.csv` (universe sizes by month-end), `out/failed.csv` (empty).

This is research on past data, not advice on any trade.
