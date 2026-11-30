# v19: Anumaan's tapes and surprise column as timing for the 20-name book

On a chart, Anumaan often looks early: the trend and stretch-ladder tapes are (or turn) green and the surprise
histogram crosses above zero just as the move starts. v19 tested that, as `PROTOCOL.md` fixed before any number:
the triggers on their own, as timing for the book's buys, as an exit, and both together. Anumaan's readings come from
the Indicator terminal's bar-for-bar port of `anumaan.pine` (script defaults), run on every one of the 1,893 stocks
that were ever in the point-in-time U500 (`signals.py`). Full tables: `out/results.md`.

**Nothing ships.** The live book keeps its rule.

## A · The triggers on their own

Excess return over the equal-weight U500 from the close after the trigger, 2017–26 (2007–16 in `out/results.md`):

| | Triggers | 10 sessions | 21 sessions | 63 sessions | Hit rate |
|---|---|---|---|---|---|
| **Long**: a tape green, u crosses up | 68,452 | +0.03% (t 0.5) | +0.01% (t 0.1) | +0.15% (t 0.7) | 45% |
| **Short**: a tape red, u crosses down | 60,903 | −0.15% (t −2.6) | −0.28% (t −3.2) | −0.76% (t −3.5) | 45% |
| Short, both tapes red | 24,743 | −0.38% (t −4.0) | −0.80% (t −4.7) | −2.45% (t −5.8) | 45% |
| u crosses up alone | 84,642 | +0.00% | −0.08% | −0.16% | 45% |

* **The long trigger has no edge.** In 2007–16 its 10-session excess was −0.00%. Across ~135,000 triggers in twenty
  years, what follows it is what follows any day. The charts where it nailed the turn are real, but they are matched by
  as many where it did not; on one chart the eye remembers the first kind.
* **The short trigger has a statistical edge, too small to trade:** −0.15% in ten sessions, against 0.80% for a round
  trip. With both tapes red it is larger (−2.5% over three months): a stock in a downtrend keeps lagging. That is
  momentum read from the other side, which the book's ranking already uses: such stocks are not in its top 100.

## B · Waiting for the trigger to buy: it buys higher, not lower

| 2017–26 | Sharpe | Worst fall | Excess / yr | Buys vs the month-end price | Never bought |
|---|---|---|---|---|---|
| **live book (buys at month-end)** | 0.84 | −37% | +12.6% | - | - |
| B1 wait for the cross | 0.85 | −36% | +10.8% | **+2.4% higher** | 22% |
| B2 buy now if the state holds, else wait | 0.86 | −35% | +12.1% | +1.6% higher | 7% |
| B3 cross, solid green (chosen on 2007–16) | 0.84 | −35% | +9.9% | +2.2% higher | 27% |

The wait is about 7 sessions, and in that time a top-ranked momentum stock usually goes **up**: the timed entry pays
more than the "delayed" month-end one, and a fifth of the picks never trigger and are missed. B3, chosen on 2007–16,
only tied the live book's Sharpe on 2017–26 and earned 2.7% a year less. **Fails.**

## C · The short trigger as an exit: it sells the leaders on ordinary dips

Selling on the short trigger (either tape red) fires ~150 times a year and cuts the excess to +3.8% (t 0.78). With both
tapes red it fires ~7 times a year and still costs a little (2007–16 Sharpe 0.45 vs 0.52). **Fails.**

## D · The Anumaan-timed book: ranking chooses what, Anumaan chooses when

| | Sharpe | Worst fall | Excess / yr |
|---|---|---|---|
| 2007–16 | 0.29 (live 0.52) | −31% (−75%) | −0.7% (+12.0%) |
| 2017–26 | 0.37 (live 0.84) | −25% (−37%) | **−4.6%** (+12.6%) |

Smaller falls, because it is often out of the market, and no edge left. **Fails.**

## What it means

Anumaan is built to forecast **risk**: how far a stock may move and how sure the band is. It is good at that (v17's
dial cut crashes too). Its surprise column and tapes do not forecast **direction** a few weeks out, which is what an
entry or exit trigger needs. The book's edge is the month-end ranking (which stocks), and it is best taken at once.

## Files

`signals.py` (Anumaan on every stock ever in the U500, split-adjusted OHLC), `run.py` (parts A-D, reusing v18's
simulator; the baseline matches it exactly), `out/results.md`.
