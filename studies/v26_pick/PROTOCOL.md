# v26: picking among the screen's P ▲ names - a strong trend tape and momentum that agrees

Declared before any v26 number was computed on the data below.

## Where the question comes from (and what has already been seen)

On 21 Dec 2026 the Signal Screen showed four P ▲ names on the F&O list. The one picked by judgment (LAURUSLABS) had
the strongest trend tape and sat near the top of the Ranked Book's momentum ranking. A quick backtest of that
judgment on **today's** 218 F&O stocks, Yahoo bars, 2012-2026 (survivorship-biased, not point in time) found:

* every P ▲ event: +0.47% over the equal-weight list in the next 10 sessions;
* P ▲ with the trend tape in the top fifth of P events (≥ 1.785) **and** the momentum composite in the top fifth:
  +1.12%, about the same in 2012-18 and 2019-26; the same strong trend without that momentum: +0.26%.
* skipping a signal day that fell more than 4% did not help (it was dropped).

The cut-offs below were therefore chosen **after** seeing those numbers, on data that overlaps this study's years.
This study does not search: it fixes them and asks whether they survive (1) a survivorship-free, point-in-time
universe, (2) the years the quick test never saw (2007-2011), and (3) the control in Q3, which the quick test did not
run. Nothing is tuned after this file.

## Data

* **Prices:** v15's panel, rebuilt from NSE's own end-of-day archive: every EQ stock that traded on each session
  since Jan 2006, including later delistings; returns from NSE's adjusted previous close (splits, bonuses, rights);
  open, high and low carried as ratios to the close, as v19 built them. Moves beyond ±40% dropped (v15).
* **U500, point in time:** `ranks.Engine`'s members at each month-end (top 500 by 126-session median traded value,
  close ≥ ₹20, ≥ 252 sessions of history), used until the next month-end.
* **F&O, point in time:** the stocks with a stock future (FUTSTK / STF) in NSE's F&O bhavcopy on each month's last
  session, from NSE's archive (legacy file to 5 Jul 2024, UDiFF after), mapped to stocks by ISIN as v17 did.
* **Market:** the equal-weight U500 (`ranks.Engine._market`); for the F&O universe, the equal-weight F&O members.

## The signal and the two conditions (all fixed)

* **P ▲** - Sanket's set P exactly as the app computes it (`engine.add_features`, default settings, daily): the trend
  tape at 1 or more and the column crossing below zero. Run on each stock's split-adjusted daily bars, every stock
  ever in the U500; an event counts on a session the stock is a member of the universe being tested.
* **Strong trend (S):** `LG_Trend` ≥ 1.785 on the signal bar.
* **Momentum agrees (M):** the stock is in the top fifth of the Ranked Book's composite (`ranks.Engine.rank`'s
  `book` flag: momentum 6-1 + residual momentum, ranked within the U500) at the latest month-end before the signal.
  For the F&O universe the same U500 flag is used (a stock is ranked as the app ranks it).

## Measures

From the close of the session after the signal to the close 10 sessions later (the edge study's EXEC-B, the app's
hold), and over 21 sessions for information. **Excess** = the stock's return minus the equal-weight market's over the
same window. Each group's events are averaged per signal date, and the dated series' mean is tested with a
Newey-West t (lags = horizon), as v23. Raw returns reported beside. Cost: 0.10% per round trip (a stock future)
subtracted from the excess in the bar; 0.40% (cash, as v16) reported.

Periods: **2007-2016** (design years of every earlier Sanket study) and **2017-2026**; 2007-2011 (unseen by the
quick test) reported on its own.

## Groups

| | Events |
|---|---|
| G0 | every P ▲ |
| GS | P ▲ and S |
| GM | P ▲ and M |
| **G3** | P ▲ and S and M - the candidate |
| C1 | **control:** every member stock-day with S and M and **no** P ▲ that day (the same trend and momentum, any day) |

## The questions and the bar (U500; F&O reported beside it with the same bar, as information)

* **Q1, does the candidate earn?** G3's 10-session excess net of 0.10% is positive in 2007-16 **and** 2017-26, with
  t ≥ 2.0 in 2017-26.
* **Q2, does it pick better than the plain screen?** G3 minus G0 (per date where both exist, then the dated mean) is
  positive in both decades, t ≥ 2.0 in 2017-26.
* **Q3, does the P ▲ timing add anything to trend and momentum?** G3 minus C1 (per date) is positive in both
  decades, t ≥ 2.0 in 2017-26.

## What ships

* Q1, Q2 and Q3 pass: the screen marks P ▲ names that meet S and M ("momentum agrees") and lists them first. Nothing
  is hidden: the other P ▲ names stay on the screen.
* Q1 and Q2 pass, Q3 fails: the edge is trend and momentum, not the P ▲ timing. Nothing is added to the screen; the
  finding points to the Ranked Book, which already holds those names.
* Q1 or Q2 fails: nothing ships.
