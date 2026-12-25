# v34: the ranking studies again, on corrected data

An audit on 25 Dec 2026 found two faults in the archive every ranking study here had read: **funds ranked as stocks**, and
**NSE's weekend sessions missing**. [PROTOCOL.md](PROTOCOL.md) fixed the corrections and what they decide before any
number. The studies' own code was then run again, unchanged.

| 2017–26, over the equal-weight 500, after costs | As published | Corrected |
|---|---|---|
| **The 20-name book** | +12.3% a year, t 2.20 | **+16.4% a year, t 3.13** |
| its worst fall, 2017–26 / 2008 | −32% / −73% | −36% / −78% |
| The top fifth (about 100 names) | +6.5%, t 2.80 | +6.7%, t 3.08 (bar 2.64: passes) |
| R3 − R0, top fifth | +0.8%, t 1.25 | +1.3%, t 1.81 (bar 2.0: fails) |
| R3 − R0, 20 names | +0.9%, t 0.4 | −1.3%, t −0.7 |
| P ▲, 10 / 21 sessions | +0.35% / +0.84% | +0.36% / +0.83% (t 2.7 / 3.4) |
| L ▼, 10 / 21 sessions | −0.29% / −0.69% | −0.24% / −0.64% (t −1.8 / −3.3) |

**Read the book's rise with care.** The correction moved return from one half to the other more than it added any:

| The 20-name book's lead, a year | As published | Corrected |
|---|---|---|
| 2007–16 (the design years) | +8.9% | +5.2% (t 0.8: not tellable from chance) |
| 2017–21 | +21.9% | +23.2% |
| 2022–26 | +2.6% | +9.5% (2024 +0.6%, 2025 −1.2%, 2026 +32%) |
| All twenty years | +10.6% | +10.8% |

Twenty names change easily: 26 added sessions and the funds' removal move which names are held, month after month, and a
standard error on this book's yearly lead is about five points. That is the honest width of the number.

**Is the rise an artifact?** The new panel code on the old data gives the old figure (+12.3%, 2007–16 +8.9%). Funds
out alone gives +14.0%, weekend sessions alone +14.8%, both +16.4%. Starting the book in any of the 24 months before
2017 gives +15.9% to +16.6%.

**The size rule.** v16 picked N = 20, K = 100 by a rule on 2007–16. On corrected data the rule picks N = 30, K = 60, which
also passes on 2017–26 (+10.2%, t 2.20). The app carries 20 / 100, as the protocol fixed.

**The app agrees.** The app's store (from May 2022) gives this study's universe, top fifth and top 20 in every one of the 36
months it can rank. It did not before: rows of stocks that had just split or listed had been left out when the store was
built (`scripts/fix_store_v12_3.py`).

**Not re-run:** v17-v26, v28's filters, v30, v32 and v33, whose verdicts were "nothing changes". Their numbers were made
on the old data and are not quoted by the app, except the split of P ▲'s signals that v26 describes.

    SANKET_STORE=<dir> python3 studies/v15_ranks/fetch.py 2006-01-02 2026-12-24
    SANKET_STORE=<dir> python3 studies/v34_clean_data/run.py            # -> out/

This is research on past data, not advice on any trade. 2017–26 has been read many times; the shadow and live records
(v31) are the only fresh evidence.
