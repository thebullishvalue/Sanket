# v35: the ranking studies again, with bonuses and splits in the returns

Every study here took NSE's previous close to be adjusted for bonuses and splits. **It never is** (1,164 of 1,164 such days
since 2006). A 1:2 bonus was read as a real 33% loss, and a larger split lost its day. [PROTOCOL.md](PROTOCOL.md) fixed the
correction, and what it decides, before any number. The studies' own code was then run again, unchanged.

In the study's data 1,239 bonus and split days were put right: 204 had been read as real losses and 1,035 had been dropped.

| 2017–26, over the equal-weight 500, after costs | v34 | Bonuses and splits in |
|---|---|---|
| **The 20-name book** | +16.4% a year, t 3.13 | **+16.3% a year, t 3.18** (passes) |
| its worst fall, 2017–26 / 2008 | −36% / −78% | −36% / −79% |
| The top fifth (about 100 names) | +6.7%, t 3.08 | **+7.0%, t 3.23** (bar 2.64: passes) |
| R3 − R0, top fifth | +1.3%, t 1.81 | +1.3%, t 1.92 (bar 2.0: fails) |
| R3 − R0, 20 names | −1.3%, t −0.7 | +0.5%, t 0.3 |
| P ▲, 10 / 21 sessions | +0.36% / +0.83% | +0.40% / +0.88% (t 3.1 / 3.7) |
| L ▼, 10 / 21 sessions | −0.24% / −0.64% | −0.25% / −0.65% (t −1.9 / −3.3) |

2007–16: the book +5.6% a year (t 0.8, was +5.1%); P +0.77% / +1.49%; L −0.42% / −0.99%. **No verdict changes.** The size
rule still picks 30 names sold at 60, as in v34; the app carries 20 / 100, as v16's protocol fixed.

**In the live book** it matters more than in the averages, because one name's false loss sits in its rank for months. On
the store, 330 days of 288 stocks were put right (`scripts/fix_store_v12_4.py`). TDPOWERSYS is held where RATNAVEER was,
and on 24 Dec 2026 TRENT ranks 196th, not 297th. The app gives this study's universe, top fifth and top 20 on every one of
the 36 month-ends it can rank, and on 24 Dec 2026.

**Known and left.** NSE lists demergers and rights without a price ratio, so those days stay as they were. A stock moved
to the trade-to-trade series leaves the data, and its moves there are not seen when it returns (HFCL fell 23% between 2 Sep
and 7 Dec 2026): counting them would be a new rule, so it needs its own study.

    python3 studies/v35_splits/actions.py                                  # NSE's list of corporate actions -> out/
    SANKET_STORE=<dir from v15's fetch.py> python3 studies/v35_splits/run.py    # -> out/

This is research on past data, not advice on any trade.
