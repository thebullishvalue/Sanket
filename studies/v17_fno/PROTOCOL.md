# v17: the 20-name book on the F&O universe, and whether Anumaan or VAAYDO improve it

Declared before any v17 number was computed.

## Questions

1. **Universe.** Sanket can screen the NSE F&O stocks. Does v16's book (20 names; sell when ranked below the top
   fifth; buy the best-ranked not held) work there as it does on the NSE top 500?
2. **Anumaan.** Its proven strength is risk, not direction. Does its exposure dial, applied to the whole book, cut
   the book's crash losses (−73% in 2008) without giving up what the book earns?
3. **VAAYDO.** Its option-positioning score exists only for F&O stocks. Does adding it to the momentum ranking
   improve the F&O book?

## Data

The study panel (v15: every NSE EQ stock since 2006). **F&O membership, point in time:** the stocks with a stock
future (FUTSTK / STF) in NSE's F&O bhavcopy on each month's last session — fetched once a month from NSE's archive
for 2007 – Jun 2019, from the daily archive already fetched for Jul 2019 – Jul 2024 (v14), and from VAAYDO's bundled
futures after. A symbol is mapped to its stock by that day's equity file (ISIN where known, as in v15).

## Part A: the F&O universe (2007 – 2026)

The universe at a month-end: its F&O stocks with at least 252 sessions of history and a close of at least ₹20. The
ranking is v15's composite (momentum 6-1 + residual momentum), computed within that universe (residual momentum on
the equal-weight F&O market). Benchmark: the equal-weight F&O universe. Costs as v15/v16.

* **A1, the book:** N = 20, sell when ranked worse than the top fifth of the universe (K = 20% of its members,
  rounded), buy the best-ranked not held, leave the rest alone (v16's rule; on the U500 the top fifth was rank 100).
  **Passes when** its net excess over the equal-weight F&O universe has t ≥ 2.0 on 2017–2026 and is positive in
  2017–21 and in 2022–26 (v16's bar). 2007–16 reported beside it.
* **A2, information only:** the broad book (the whole top fifth, re-formed monthly), and a long-short book (top fifth
  long, bottom fifth short, through futures; monthly), gross and net. No verdict.

F&O is mostly the larger stocks of the U500, so this is not independent data; it asks whether the rule survives the
narrower, more liquid universe.

## Part B: Anumaan's exposure dial (2007 – 2026)

Each month, the book holds E of its value in its names and the rest in cash (earning nothing), E being Anumaan's
exposure (`anumaan.pine` defaults; risk × trend, in steps) on the equal-weight market index of the universe the book
is drawn from, read at the signal session. The index is built from the panel's daily returns (open = the previous
close, high and low = the larger and smaller of open and close, so the risk forecast reads close-to-close moves; the
dial is a ratio of risk forecasts, so their scale cancels).

* **B1:** the dial on the shipped U500 book, and on the F&O book if A1 passes.
  **Passes when**, on the book's own returns, the Sharpe ratio is higher **and** the worst drawdown smaller with the
  dial than without it, in 2007–16 **and** in 2017–26.

## Part C: VAAYDO's option positioning (Jul 2019 – Nov 2026, the only years with option data)

VAAYDO's score (`vaaydo/signal.py`, imported: six option-chain readings, ranked across F&O stocks, 10-session mean),
read at each month's last session.

* **C1:** within the F&O universe, rank by the average of the momentum composite's rank and the option score's rank;
  the same book rule as A1. Compared month by month with A1's book on the same months.
  **Passes when** the monthly difference (C1 minus A1, net) is positive in Jul 2019 – Dec 2022 and in Jan 2023 –
  Nov 2026, with a Newey-West t of at least 1.65 over the whole window.

## What ships

An F&O universe for the Ranked Book only if A1 passes; the dial only if B1 passes; the option tilt only if C1 passes.
Every result is written up beside this protocol whether or not it ships.
