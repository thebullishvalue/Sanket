# v17: F&O is the wrong universe for this book, and neither Anumaan nor VAAYDO improves it

Three questions, each with a bar fixed in `PROTOCOL.md` before any number was computed. **All three fail.** The
Ranked Book stays as it is: the NSE top 500, 20 names. Full tables: `out/results.md`.

## A · The F&O universe: the edge mostly disappears

Point-in-time F&O stocks (116–266 a month, median 185; `fno_members.py` from NSE's archive), ranked within F&O,
measured against the equal-weight F&O universe.

| 20-name book | Excess / yr (2007–16) | Excess / yr (2017–26) | t (2017–26) | Book / yr (2017–26) | Worst (2017–26) |
|---|---|---|---|---|---|
| **F&O** | +5.1% | **+1.3%** | **0.40** | +11.8% (universe +10.9%) | −36% |
| U500 (what ships) | +12.0% | +12.4% | 2.39 | +26.2% (universe +12.7%) | −32% |

The broad F&O book (+1.7% a year, t = 0.73) and a long-short F&O book through futures (+3.9%, t = 0.81) say the
same. Momentum is much weaker among India's largest, most-followed stocks: its edge lives in the stocks just below
them, which the top 500 includes and F&O does not. Shorting through futures does not rescue it.
**A1 fails** (t 0.40; 2017–21 −3.3%).

## B · Anumaan's exposure dial: less risk, less return, not better

Each month the book held Anumaan's exposure (on the equal-weight market of its universe) and kept the rest in cash.

| U500 book | Book / yr | Sharpe | Worst fall | with the dial: Book / yr | Sharpe | Worst fall | Average exposure |
|---|---|---|---|---|---|---|---|
| 2007–16 | +19.1% | 0.68 | −73% | +17.6% | 0.72 | −60% | 79% |
| 2017–26 | +26.2% | 1.03 | −32% | +19.6% | 0.98 | −23% | 80% |

The dial does what it is built to do: the worst falls shrink by about a sixth to a quarter. It also gives up a quarter
of 2017–26's return, and the Sharpe ratio drops there. It is a risk setting a person may want, not an improvement.
**B1 fails** (it needed a higher Sharpe in both decades).

## C · VAAYDO's option positioning: it hurts the book

Jul 2019 – Nov 2026 (the only years with option data), F&O universe: ranking by the average of the momentum
composite and VAAYDO's option score, against momentum alone.

| F&O book | Excess / yr | t | Book / yr | Worst |
|---|---|---|---|---|
| momentum only | +3.5% | 0.95 | +19.4% | −31% |
| momentum + options | +1.0% | 0.27 | +16.5% | −33% |

Worse in both halves (−0.2% and −4.6% a year). **C1 fails.** Consistent with v14: the option score's information is
small and comes and goes, and on a monthly momentum book it dilutes the signal that works.

## What it means for Sanket

* **Keep the NSE top 500.** It is where momentum pays in India, and the 20-name book there is the one that passed.
  An F&O universe for the Ranked Book is not offered.
* **No overlay ships.** Anumaan's dial is a valid way to hold less in risky markets, at the cost of return; it is not
  an edge, and the protocol required one.
* **The broader lesson, across v13–v17:** the families' other tools (Pragati's readings, Anumaan's direction-free risk,
  VAAYDO's option positioning) are good at what they were built for (risk, calibration, F&O context) and do not add
  to a momentum ranking of Indian stocks.
