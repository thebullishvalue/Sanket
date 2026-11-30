# v21: searching for a system that beats the live book

Free hand, as fenced by `PROTOCOL.md`: 793 rankings built from twelve characteristics (Sanket's momentum, price, and
Anumaan's daily, weekly and exposure readings); 168 systems of buy filter × entry timing × market exposure around the
best ranking and the live one; monthly or twice-monthly trading; and VAAYDO's option positioning on top. Everything was
chosen on 2007-16, in code, and judged once on 2017-26 against the live book. Every book holds 20 names. Full tables:
`out/results.md`, `out/stage1.csv`, `out/stage2.csv`.

**No system is proven superior. The live book stays.** The nearest candidate is real enough to watch.

## The candidate the search chose

**Residual momentum + Anumaan's daily exposure dial** (the dial is Anumaan's risk × trend reading for the stock),
bought at month-end, all invested, monthly; the same 20-name, top-100 band rule.

| 2017–26 | Excess / yr | t | Sharpe | Worst fall | Book / yr | 2017–21 | 2022–26 |
|---|---|---|---|---|---|---|---|
| live book | +12.6% | 2.46 | 0.84 | −37% | +27.2% | +196% | +4% |
| candidate | +13.8% | 3.38 | 0.98 | −41% | +29.4% | +178% | +30% |

It earned more and had the better Sharpe, and it did much better in 2022–26, when the live book barely kept up with
the market. But it fell deeper, did worse in 2017–21, and its edge over the live book is +1.3% a year with t 0.31: on
ten years of data that is indistinguishable from nothing. **Fails** tests 3, 4 and 5.

## What the search shows

* **Trend is the edge; Anumaan's trend reading is as good a measure of it as Sanket's.** Alone, Anumaan's daily trend
  tape earned +15.1% a year over the U500 in 2017–26 (t 3.03), more than momentum 6-1 alone (+9.3%). Every strong
  ranking is a blend of trend measures. Rankings carry from 2007–16 into 2017–26 (rank correlation 0.76).
* **But the search cannot beat the live ranking reliably.** The live ranking was 73rd of 793 on 2007–16. Of the top 20
  of 2007–16, only 7 beat it on 2017–26, and on average they earned less (+10.8% against +12.6%). Across all 793,
  only 14% beat it on 2017–26. The best 2017–26 rankings (residual momentum + momentum 12-1 + nearness to the 52-week
  high, +19% a year) were unremarkable on 2007–16 (t 1.3): they can only be picked with hindsight.
* **Dips lose.** Ranking on a 1-month dip, Anumaan's ladder dip or a negative surprise all lost to the market in both
  decades (the 1-month dip −15.8% a year in 2017–26). Indian stocks keep going the way they went over a month; buying the
  pull-back is buying the laggard.
* **Around the ranking, nothing helps.** Buy filters (trend, weekly trend, risk, 52-week high, dial) change almost
  nothing. Waiting for a dip to buy (u < 0, u crossing down, below the midline) costs 1-4% a year. Scaling exposure with
  the market's dial or trend cuts the worst fall (−37% → −27% with the dial) but halves the excess. Trading twice a month
  is worse than monthly.

## VAAYDO (Jul 2019 – Nov 2026)

| | 2019–22 vs without | 2023–26 vs without |
|---|---|---|
| live book, buy F&O names only in the top half of the option score | +1.6% / yr | +0.6% / yr |
| candidate, the same rule | −1.0% / yr | −1.0% / yr |

On the live book, requiring a supportive option score was a little better in both windows (it passes Stage 4's bar); on
the candidate the same rule was worse in both, and the rule chosen for the candidate (blending) lost 3.9% a year in
2023–26. A filter that helps one system and hurts a close cousin is not a robust effect: three and a half years a
window cannot separate it from luck. Not shipped.

## What it means

The live book is not the best ranking that 2017–26 would have chosen in hindsight, but no ranking that 2007–16 would
have chosen beats it reliably. Anumaan's trend readings are a genuine alternative measure of the same edge, not an
addition to it. The honest next step, if any, is to **track the candidate beside the live book from here on** (a paper
book in the app) and let new data decide; nothing in twenty years of history decides it now.

## Files

`features.py` (Anumaan's readings on every traded day of every stock ever in the U500), `run.py` (stages 1–4,
choices and verdicts in code), `out/`.
