# v15: a screener with an edge, built from scratch

Declared before any v15 number was computed: the NSE archive was downloading as this was written.

## Why this design, and not another event set

Every study from v10 to v14 asked the same question: does a name the screener flags beat its peers over the next
10 bars? No reading Sanket has, nor VAAYDO's option positioning, does so by a margin worth acting on: the largest
consistent effects are about 0.03σ. That is not a failure of those readings so much as the size of every real edge
in liquid equities: a few percent a year, invisible one name and one fortnight at a time, worth having only across
many names held for weeks or months. VAAYDO earns its Sharpe that way: a ranked book of ~30 names, held for weeks.

So v15 does not look for a better event. It asks: **ranked every month across a whole universe, which documented
characteristics have picked a book of Indian stocks that beat the universe, net of costs - first on 2007–2016, then
on 2017–2026, which no choice below has seen?**

## Data

NSE's own end-of-day archive (`fetch.py`), every EQ-series stock on every session from 2 Jan 2006: the cm bhavcopy to
5 Jul 2024, UDiFF CM after, delivery from the MTO files. **Survivorship-free:** a stock that later delisted is in
every file it traded in. A day's return is close / PREVCLOSE − 1; NSE adjusts PREVCLOSE on the ex-date of a split,
bonus or rights issue, so the chain is adjusted for them. Dividends are not in it (price returns), which understates
every book and the benchmark alike. A daily move beyond ±40% is dropped as a data error and counted. A stock is
followed by ISIN where the archive carries one (from about 2011), so a rename is one stock; before that, by symbol.

## Universe, each month

On the last session of each month: EQ stocks with at least 252 sessions of returns, a close of at least ₹20, ranked
by their median daily traded value over the last 126 sessions. **U500** = the top 500 (the primary universe);
**U200** = the top 200 (reported).

## The ten characteristics (fixed here)

| | Name | Definition, on the last session of the month (higher = bought) |
|---|---|---|
| F1 | Momentum 12-1 | return from 252 to 21 sessions ago |
| F2 | Momentum 6-1 | return from 126 to 21 sessions ago |
| F3 | Residual momentum | sum of the residuals of daily returns on the equal-weight universe, 252 to 21 sessions ago, over their std |
| F4 | 52-week high | close over the highest close of the last 252 sessions |
| F5 | Low volatility | minus the std of daily returns, 252 sessions |
| F6 | Low beta | minus the beta on the equal-weight universe, 252 sessions |
| F7 | Short-term reversal | minus the return over the last 21 sessions |
| F8 | Delivery | mean delivery % over the last 63 sessions |
| F9 | Illiquidity | Amihud: mean of abs(return) / traded value, 126 sessions |
| F10 | Small size (liquidity proxy) | minus the log of the median traded value, 126 sessions (the archive carries no shares outstanding) |

## The book and the measure

Ranks are taken on the last session of month m. The book is bought at the close of the **first session of month
m+1** (one session after the signal: no same-close look-ahead) and held to the close of the first session of m+2.
A stock that stops trading while held earns nothing from its last close (cash).

**Long-only**, because a cash equity cannot be shorted overnight in India: the top quintile of U500 (100 names),
equal-weight. Its **excess return** over the equal-weight U500, after **0.40% per unit of weight traded**, both ways
(STT, charges and impact for a top-500 name). The top-minus-bottom quintile is reported as information.

Reported for every characteristic and composite: annual excess return net, its Newey-West t (3 lags, monthly),
Sharpe of the excess, worst excess drawdown, turnover, hit rate by year.

## Exploration: Jan 2007 – Dec 2016 only

Any look, any combination, any chart, on the ten characteristics. The code that measures exploration cannot read a
return after 31 Dec 2016 (the guard is in `research.py`).

Exploration may carry **at most two composites** to confirmation: each an equal-weight average of the cross-sectional
rank of characteristics chosen in exploration, signs as above.

## Confirmation: Jan 2017 – Nov 2026, sealed until exploration is written up

Twelve tests: F1–F10 and the two composites. One run.

**A test passes** when the top quintile's net excess over U500 has a Newey-West t ≥ 2.64 (one-sided 5%, Bonferroni
over twelve) **and** is positive in both halves (2017–2021 and 2022–2026).

**The decision.** The screener ranks by the passing composite with the higher exploration t, else by the passing
single characteristic with the higher exploration t. If nothing passes, Sanket gets no ranking and the write-up says
so. Nothing above changes after the confirmation is run.

**What this cannot rule out.** These ten are documented characteristics, chosen because the literature, including
Indian evidence, has found them before, and the author of this protocol has broad knowledge of how factor investing
fared after 2017. That knowledge cannot be unlearned; what the protocol fixes is that every choice of definition,
universe, timing, cost and composite is made here or on 2007–2016, and all twelve are reported whatever they show.
