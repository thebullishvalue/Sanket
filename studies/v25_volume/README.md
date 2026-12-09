# v25: green tapes, a 3× volume surge and a green candle

The condition: trend tape green (T > 0), ladder green (ladX > 0), volume ≥ 3× its 20-day average, close above open,
all on one day. Declared in `PROTOCOL.md` before computing; NSE top 500, 2007-26, excess over the equal-weight top 500.
Full tables: `out/results.md`.

## Answer: it doesn't work

| 21-session excess | Fires per stock per year | 2007–16 | 2017–26 |
|---|---|---|---|
| **The condition** | ~3.9 | +0.11% (t 0.3) | −0.15% (t −0.8) |
| Bought at the next open (as the Signal Screen trades) | | −0.46% | −0.53% (t −2.5) |
| Green tapes alone, any day | ~90 | +0.31% | +0.25% |
| Surge + green candle, without the tapes | ~6.4 | −0.35% | −0.44% (t −3.5) |
| P ▲ · pull-back | ~3.5 | **+1.35%** | **+0.88%** |

It fails the declared bar: no edge in either decade, and below the green tapes on their own. At 2× or 5× it is the same.

## What the volume surge does

* **On its own, a surge day on a green candle is a mild short.** It lags the market by 0.4% over a month in both
  decades, and by 0.8% if bought at the next open. The buying has mostly happened by the close; the next days give some back.
* **The green tapes don't rescue it.** They cut the loss to about zero over a month; they don't turn it into a gain.
* **Over three months it's slightly positive (+1.0%, t 2.4 in 2017–26).** Green tapes alone earn about the same
  (+1.0%), so the surge adds nothing there either.
* **The pull-back is the opposite situation and the one that works:** a strong stock on a quiet down day, not a strong
  stock on a loud up day.

## Reproduce

    SANKET_STORE=<dir> python3 studies/v25_volume/run.py

Volume is split-adjusted (traded value ÷ split-adjusted close), so a split never reads as a surge.
