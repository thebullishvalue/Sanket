# v36: the early turn, against P

Written on 30 Dec 2026, before any number on this rule was computed. The rule is the owner's.

## The question

P ▲ buys a dip in a strong trend. The owner's idea looks earlier: a stock with no trend yet, moving up inside its normal
range, above its 50-day average, while its risk starts to grow. Is that a better long screen than P, or a useful one beside it?

## The rule, E ▲ (all on one closed daily bar)

| In words | In `ledger.compute` |
|---|---|
| Ladder tape: inside | `lg_lad_up == 0` and `lg_lad_dn == 0` (all four rungs settled) |
| Trend tape: flat | −0.5 ≤ `lg_trend` ≤ 0.5 |
| Price above its 50-day average | close > mean of the last 50 closes |
| Histogram above zero | `lg_u` > 0 |
| Momentum, outer risk tape: rising | `lg_rmom` > 0.10 |
| Risk, inner risk tape: normal | 33.3 ≤ `lg_prk` < 66.7 |

A tape with no reading yet blocks it. These are the script's own cuts; none is chosen here.

P fires on a crossing; E is a state that can last days. So E is read two ways: **E-new**, the first bar on which all six hold
(the bar before they did not), which is like P's and **is the one judged**; and **E-on**, every bar on which they hold,
which is what a screen would list each evening, reported.

E and P never fire together: P needs a trend of 1 or more, E one between −0.5 and 0.5.

## Data and measure

v35's corrected data (NSE archive 2006 to 24 Dec 2026, delisted stocks in, bonuses and splits in the returns). The
point-in-time 500 most liquid stocks. From the close of the session after the signal, over 10 and 21 sessions, the excess
over the equal-weight 500, averaged per signal date, Newey-West t with as many lags as sessions. 2007-16 and 2017-26 apart.
As a check, P must come out as v35 published it (+0.77% / +1.49% and +0.40% / +0.88% over 10 / 21).

## The bar

* **E replaces P** only if E-new's excess is above 0 with t ≥ 2.0 at 21 sessions in both decades, **and** above P's at 10 and
  at 21 sessions in both decades.
* **E earns a place beside P** only if E-new's excess is above 0 with t ≥ 2.0 at 21 sessions in both decades, **and** more
  than 0 after 0.40% a round trip in both. A pass is recorded live first (as v31), not shipped at once.
* Otherwise it is not added.

## Reported, not judged

E-on; 5, 42 and 63 sessions (an early turn may need longer); the raw return; events a year; and E-new with each condition
left out in turn, to see which carry it. A variant that looks good there was found by looking: it would need its own study.

2017-26 has been read many times, and v21-v24 saw these tapes on this data. This exact rule has not been measured before.

This is research on past data, not advice on any trade.
