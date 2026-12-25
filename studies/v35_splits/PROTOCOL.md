# v35: the ranking studies again, with bonuses and splits in the returns

Written on 25 Dec 2026, before any performance number on the corrected data was computed. Not a new idea: the same
rules, code, costs and dates, on data with one more fault removed.

## The fault

Every study here, and the live store, took the day's return as close / previous close and said NSE adjusts that previous
close for bonuses and splits. It does not. On 1,164 bonus and split days since 2006 it was the raw close every time:

- **189 were counted as real losses.** A 1:2 bonus reads as −33%, inside the 40% limit (TRENT, 4 Jun 2026: −33.4%; the
  stock closed flat). That false loss then sits in a stock's momentum for six months and its residual momentum for a year.
- **975 lost the day.** A larger split reads beyond 40% and the day was dropped as flat (BOSCHLTD, 23 Dec 2026: +19.5%).

## What is corrected

- NSE's own list of corporate actions, by ex-date (`actions.py`): a bonus of a:b multiplies the previous close by
  b / (a + b), a face-value split from X to Y by Y / X (`nse_eq.action_factor`). Checked against prices, the ex-day move
  is then an ordinary one (median 3.3%).
- A factor that leaves a move beyond 40% does not fit the price and is not used (`nse_eq.day_return`).
- An action is matched on its ex-date by symbol, then by the stock's latest symbol, then by ISIN.
- Nothing else. Dividends stay in the price return. Demergers and rights are listed without a price ratio: they stay as
  they were (beyond 40% dropped, otherwise counted), and so does a split NSE lists without its ratio. A stock's moves
  while it trades outside the EQ series (trade-to-trade) stay unseen, as in every study here.

## What is run, unchanged

What v34 ran (`studies/v34_clean_data/run.py`): v15's confirmation, v16's book, v28's tape and v29's rankings, v27's
records of P and L. v34's panel plus this correction. Data ends 24 Dec 2026.

## What the results decide (fixed here, as in v34)

- **The ranking** keeps its bar: t >= 2.64 and positive in 2017-21 and in 2022-26.
- **The 20-name book** keeps its bar: t >= 2.0 and positive in both halves, at N = 20, K = 100.
- **R3** keeps v29's bar; its months in v31's pooled test become these before any shadow month exists.
- **P and L**: the quoted records, and v31's "tested" means, become these. The live log's three sessions (22-24 Dec 2026)
  are computed again: no outcome exists yet.
- Every corrected number replaces the old one in the app and its docs, **whichever way it moves**. If a rule fails its
  bar, the app says so where it quotes the record. No rule, size, cut or cost changes: that would be a new study.

2017-26 has been read many times. This corrects what was published; it is not fresh evidence.
