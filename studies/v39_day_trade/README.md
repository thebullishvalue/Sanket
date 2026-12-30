# v39: the owner's condition, and every variation of it, as a one- or two-day trade

Signal at the close, entry at the next open, closed at that day's close, the next open or the next close. F&O members, 779,390
stock-days, January 2009 (the risk rank needs three years of bars) to 22 December 2026. `PROTOCOL.md` fixed the rules before any number.
Tables: `out/results.md`; every variation in both decades: `out/variations.csv.gz`.

## Verdict: no. Neither the condition nor any variation passes

Net of 0.10% a round trip, per signal date:

| The owner's condition, bought, closed at | 2009-16 | 2017-26 | Before costs, 2017-26 | Won |
|---|---|---|---|---|
| the same day's close | −0.22% (t −2.4) | −0.17% (t −2.7) | −0.07% | 44% |
| the next day's open | −0.07% (t −0.7) | −0.03% (t −0.4) | +0.07% | 47% |
| the next day's close | −0.14% (t −1.0) | −0.18% (t −1.7) | −0.08% | 45% |

Short, it lost after costs in 2017-26 at every exit too.

**The variations.** 2,304 of them, each side, three exits. The six picked on 2009-16 all fail on 2017-26. The nearest: **sell short** a stock with
rungs below, trend down, histogram not above zero and risk calm, closed the same day: +0.25% (t 4.9), then +0.06% (t 1.9), and +0.01%
(t 0.2) since 2022. At 0.20% a round trip it loses. Of 1,793 variations with enough trades, **none** bought at the open and closed at
that day's close made money after costs in both decades. 39 short ones did with t 2 in both; found by looking, close relations of the one
above, not evidence.

## Why: the day is the wrong half to own

The average F&O stock **lost 0.10%** from open to close in 2017-26 (0.12% before), and was 0.06% above the entry by the next open: the gain comes
overnight. Buying at the open pays for a night's rise already gone, then holds the losing hours. The six readings move that by a few
hundredths of a percent, less than the cost. They describe weeks, not hours; P, whose edge is real over a month, also loses this way.

Fifteen December 2026 trades were checked against NSE's files: entry and exits agree. The open is NSE's recorded one; a real order does not
always get it, which would make these figures worse.

    SANKET_STORE=<v35's store>/splits V26_NOJOIN=1 python3 studies/v39_day_trade/events.py <days.parquet>
    python3 studies/v39_day_trade/run.py <days.parquet>

This is research on past data, not advice on any trade.
