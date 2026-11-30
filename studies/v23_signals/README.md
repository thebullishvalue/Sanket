# v23: Anumaan's triangle against the signals v19-v20 found

Anumaan's triangles are its proven-state marks: the chart enters one of nine trend × band states that its own history
has proven positive (▲) or negative (▼) at z ≥ 2. They were compared with the v19-v20 signals on every U500 stock-day,
2007-26, as `PROTOCOL.md` fixed. Full tables: `out/results.md`.

## The triangle barely exists on this data

On ~1,900 stocks over 20 years it fired **36 times up and 116 down** (about once per 50-100 stock-years), and **never
in 2007-16**: its ledger needs years of a chart's own history before it can prove a state, and this data starts in
2006. On TradingView (5,000 bars, decades of history for old stocks) it fires more; it is still rare by design.

| 2017–26 | Signals | Per stock per year | Excess 21d | Raw 21d |
|---|---|---|---|---|
| ▲ triangle up | 33 | 0.01 | +1.19% (t 1.2) | +3.42% |
| **Dip in a strong trend** (daily T ≥ 1, u crosses below 0, market dial ≥ 0.75) | 15,501 | 3.2 | **+0.88% (t 4.1)** | +1.94% |
| the same without the market condition (added after seeing results) | 17,905 | 3.7 | +0.88% (t 3.7) | +1.92% |
| ▼ triangle down | 115 | 0.02 | −1.47% (t −1.8) | +0.33% |
| **Laggard in a strong market** (daily T −1 to −0.5, market T ≥ 1) | 18,299 | 3.8 | **−1.64% (t −4.5)** | +0.82% |

In 2007-16 (no triangles): the dip +1.71% (t 6.1), the laggard −2.89% (t −6.5).

## Verdict (the bar as declared)

* **Long:** the dip signal does **not** beat the triangle by the bar: its 2017-26 mean (+0.88%) is below the
  triangle's (+1.19%), and 2007-16 cannot be compared. But the triangle's number rests on 33 signals with t 1.2 - it
  is indistinguishable from zero - while the dip signal's is confirmed in both decades on thousands.
* **Short:** the laggard signal **beats** the triangle-down where comparable (−1.64% vs −1.47%, t −4.5 vs −1.8).
* **On a chart, neither short signal predicts a fall:** both are *relative*. Laggards still rose in raw terms in
  2017-26 (+0.8% a month); they rose less than the market.

## What it means for the indicator

The triangle is honest about itself (its tooltip says no state had a reliable edge across 151 instruments), and on
this data it is too rare to judge. The dip-in-a-strong-trend mark has a measured, two-decade record, fires about three
times a stock a year, and works without the market condition, so it can be drawn from a single chart. Its edge is small
(about one round-trip cost over a month) and relative to the market: it is a context mark ("a pull-back in a strong
trend - historically the better moment"), not a trade signal. The laggard mark is the more consistent of the two and
would read as "lagging a strong market", not "sell".

## Appendix: Sanket's Single Date sets B and C, measured the same way (`sets.py`)

| | 21d excess 2007–16 | 2017–26 | Raw 21d 2017–26 |
|---|---|---|---|
| Set B ▲ (flip up, calm) | −0.01% (t −0.0) | +0.22% (t 1.1) | +1.2% |
| Set C ▲ (B ▲ + trend up) | +0.48% (t 1.3) | +0.56% (t 2.5) | +1.5% |
| **Pull-back mark ▲** | **+1.35% (t 3.8)** | **+0.88% (t 3.7)** | +1.9% |
| Set B ▼ (flip down, calm) | −0.32% (t −1.4) | −0.23% (t −1.7) | +0.8% |
| Set C ▼ (B ▼ + trend down) | −1.21% (t −4.5) | −0.74% (t −3.6) | +0.1% |

On NSE stocks against the market, the pull-back mark is the strongest long event; set B has no edge either way;
set C ▼ marks real relative weakness (like the laggard signal) but not falls; set A is the triangle above.
