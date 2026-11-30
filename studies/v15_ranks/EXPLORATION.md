# v15 exploration, Jan 2007 – Dec 2016: written before the confirmation was unsealed

Run with the guard on: `research.py explore` truncates the panel at 31 Dec 2016 before computing anything.
4,608 stocks, 5,157 sessions in the archive; 500 members every month; 2,137 daily moves beyond ±40% dropped.
Full tables: `out/explore_singles.md` (the ten), `out/explore.md` (the ten and six composites).

## The ten characteristics

Top quintile of U500 against the equal-weight U500, net of 0.40% of every unit of weight traded:

| | | Net / yr | t | Years up | Q5−Q1 / yr (t) |
|---|---|---|---|---|---|
| F1 | Momentum 12-1 | +2.2% | 0.48 | 7/10 | +9.2% (1.0) |
| F2 | Momentum 6-1 | +3.2% | 0.71 | 8/10 | +15.2% (1.9) |
| F3 | Residual momentum | +4.6% | 1.24 | 6/10 | +13.9% (1.8) |
| F4 | 52-week high | +1.4% | 0.27 | 7/10 | +14.0% (1.3) |
| F5 | Low volatility | +1.0% | 0.19 | 6/10 | +8.0% (0.8) |
| F6 | Low beta | +0.8% | 0.14 | 7/10 | +6.9% (0.6) |
| F7 | Short-term reversal | **−13.9%** | **−4.91** | 0/10 | −11.1% (−2.2) |
| F8 | Delivery | +0.2% | 0.07 | 5/10 | +5.1% (0.7) |
| F9 | Illiquidity | −4.3% | −1.79 | 3/10 | −1.1% (−0.2) |
| F10 | Small size | −2.3% | −1.01 | 4/10 | +1.3% (0.3) |

What the decade says:

1. **Nothing clears t = 2 long-only.** The long-only book only keeps half of a spread: the top quintile's gain over
   the average, not the bottom's loss.
2. **2009 is most of it.** Momentum, 52-week high, low volatility, low beta and delivery all made money in most years
   and then lost 30–43% to the universe in 2009's rebound from the crash, when the most beaten-down, most volatile
   names led. Momentum crashes like this are documented everywhere momentum is.
3. **Short-term reversal runs the wrong way, every year.** Buying last month's losers lost 14% a year to the universe,
   0 of 10 years up: in Indian stocks, last month's winners kept winning. The protocol fixed this characteristic's
   sign, so the flipped version is **not** carried; it is a hypothesis for a future protocol, to be tested on data
   that did not suggest it.
4. Characteristics cluster: momentum (F1–F4) and defensive (F4–F6, F8; low volatility and delivery correlate at
   0.91 here) are two families, illiquidity and size a third.

## The composites carried to confirmation

Six were looked at, all on 2007–2016 (equal-weight average of cross-sectional ranks, signs as fixed):

| | Composite | Net / yr | t | Years up | Q5−Q1 / yr (t) |
|---|---|---|---|---|---|
| A | F3 + F5 | +2.6% | 0.45 | 5/10 | +12.9% (1.2) |
| **B** | **F2 + F3** (momentum 6-1, residual momentum) | **+5.8%** | **1.37** | 7/10 | +16.5% (2.0) |
| C | F1 + F5 | +2.9% | 0.51 | 6/10 | +12.9% (1.2) |
| **D** | **F3 + F4** (residual momentum, 52-week high) | **+6.0%** | **1.28** | 8/10 | +17.0% (1.8) |
| E | F3 + F8 | +3.2% | 0.70 | 7/10 | +10.0% (1.1) |
| G | F2 + F3 + F5 | +6.2% | 1.16 | 7/10 | +18.3% (1.8) |

**Carried: B and D**, the two with the highest exploration t. Both are momentum books; both lost about 30–35% to the
universe in 2009. Going in, neither reached t = 2 on its own decade, so passing t ≥ 2.64 on the next one would need
the next decade to be kinder to momentum than this one was. The bar stays where the protocol put it.

## Fixed for the confirmation

    research.py confirm --years --composite B=F2,F3 --composite D=F3,F4

Twelve tests (F1–F10, B, D); a test passes at t ≥ 2.64 with positive net excess in 2017–2021 and in 2022–2026.
