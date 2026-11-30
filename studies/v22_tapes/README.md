# v22: a system built on Anumaan's tapes, against the live book

56 systems built on Anumaan's tapes (7 tape rankings × 4 hold/sell rules × 2 buy rules), chosen on the U500 2007-16,
judged against the live book on the U500 2017-26 (contaminated: v21 had shown the trend tape there) and replicated on
data no study had touched, **the next 500 stocks by liquidity** (ranked 501-1000), in both decades. `PROTOCOL.md` fixed
all of it first. Full table: `out/results.md`, `out/systems.csv`.

**Verdict: not superior.** The tapes make a system as good as the live one, not a better one.

## The chosen tape system

**Rank by the daily trend tape + the exposure dial; buy only names whose risk tape is not stressed; hold while ranked in
the top 100** (the live book's band).

| | U500 2017–26 excess | t | Sharpe | Worst fall | 2017–21 | 2022–26 |
|---|---|---|---|---|---|---|
| live book | +12.6% | 2.46 | 0.84 | −37% | +196% | +4% |
| tape system | +12.2% | 2.61 | 0.94 | −42% | +120% | +39% |

On the U500 it earned slightly less (−0.3% a year against the live book, t −0.07), with a better Sharpe and a deeper
fall: far behind in 2017–21 (−6.1% a year), far ahead in 2022–26 (+5.8%). **Fails A** (tests 1, 3, 4, 5).

| Next 500 (untouched) | 2007–16 excess | 2017–26 excess | Sharpe 17–26 | Worst 17–26 |
|---|---|---|---|---|
| live rule | +10.1% | +10.4% | 0.78 | −60% |
| tape system | +17.3% | +11.2% | 0.92 | −39% |

On the next 500 it beat the live rule in both decades (+7.1% a year then, t 1.79; +0.8% now, t 0.20) with a much
shallower worst fall. **Replicates B** - but the margin in the decade that matters most is less than one percent.

## What the 56 show

* **Rank by the tapes, hold by the band.** All the top systems keep v16's rule (sell below the top 100). Selling when
  the trend tape turns red or loses solid green - the tape-native exits - was worse on 2007–16 in every ranking, as
  v18 found for stops: they sell leaders on ordinary pull-backs.
* **The daily trend tape is the useful tape**, alone or with the dial. The weekly trend tape is weak (+2.5% a year on
  2017–26 alone). Adding the ladder makes the ranking worse.
* **The risk tape as a buy filter helps a little** in 2007–16 and is mixed after.
* **The tape systems and the live book take turns**: tapes ahead in 2007–16 and 2022–26, the live book in 2017–21.
  Over twenty years neither is reliably ahead.

## What it means

Anumaan's trend tape is a second, independent-looking measure of the same edge the live ranking captures: trend,
measured in units of the stock's own risk. A tape-ranked book is a legitimate alternative, not an upgrade. Because the
two take turns, the open question is whether holding both (part of the book on each ranking) is steadier than either.
That was not tested here; it would need its own declared study.
