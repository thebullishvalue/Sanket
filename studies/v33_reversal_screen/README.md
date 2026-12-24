# v33: Trend Reversal as the Signal Screen's logic

Could Pragyam's Trend Reversal idea (buy the weakest trends) replace the trend condition in the Signal Screen's
P ▲ / L ▼ sets, or its order? `PROTOCOL.md` fixed the candidates and the bar before any number. Full table:
`out/results.md`; rows: `out/sets.csv`.

## Verdict: all three fail. Each one does the opposite of what Trend Reversal expects

Excess over the equal-weight U500 over the next 21 sessions, before costs:

| Rule | 2007-16 | 2017-26 |
|---|---|---|
| **P ▲ as shipped** (dip, trend tape ≥ 1) | **+1.37%** (t 3.9) | **+0.84%** (t 3.4) |
| P-TR ▲ (same dip, trend tape ≤ −1) | −1.66% (t −4.1) | −0.66% (t −1.8) |
| **L ▼ as shipped** (trend tape < 0) | **−1.09%** (t −4.4) | **−0.69%** (t −3.5) |
| L-TR ▼ (same, trend tape ≥ 0) | +0.43% (t 1.7) | +0.10% (t 0.6) |
| **Order as shipped**: strongest fifth first | **+0.83%** (t 2.6) | **+0.86%** (t 4.8) |
| Order Trend Reversal's way: weakest fifth first | −0.70% (t −2.5) | −0.56% (t −3.0) |

The 10-session numbers point the same way. A dip in a weak trend is not a reversal to buy: over the next month those
names lagged the market. An L ▼ on a strong trend stopped being a laggard. On a one-month horizon the trend tape works
as momentum, in both decades.

## Why it differs from Pragyam

Trend Reversal's edge is buying the weakest trends **on market-wide washouts and holding for years** (Pragyam's
`tape_atlas2`). The Signal Screen's signals are held 10-21 sessions, on any day. Over that horizon the weak stay weak.
v32 found the same for monthly books.

## Not acted on

P-TR is itself a fall signal (−1.66% in 2007-16), but weaker than L in 2017-26 and found by this test, not
pre-registered as a sell set. It is not added.

The rebuilt P and L matched the shipped sets on every stock-day, and the ledger ran on all stocks ever in the U500
(none failed).

This is research on past data, not advice on any trade.
