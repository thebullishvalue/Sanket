# v31: the forward record

Not a study with a result yet: the rules by which the live data will decide two things, and the code that
keeps the record.

* **PROTOCOL.md** - written on 24 Dec 2026, before any R3 shadow month or live P ▲ / L ▼ outcome existed.
  (A) when the Ranked Book switches from R0 to R3, or retires R3; (B) what the live record of P ▲ and L ▼ may
  conclude. Reviews: the first NSE session of each February, 2028-2032.
* **`forward.py`** (the repository's root) computes both, nightly, from `data/ranks`: the live log
  (`data/ranks/live/`) and the review numbers. The app shows them in System Data · Live Record and on the
  Ranked Book's Shadow card.
* **window_pl.py**, **out/window_pl.md** - the check behind the log's depth. P computed on the last 760, 1,000
  or 1,260 sessions agrees with P on full history on every event (454 of 454 at 1,000); L does not (289 to 336
  of 375), because its bands are learned over every bar it sees. So the log computes both on the screen's own
  depth (1,665 calendar days, about 1,130 sessions), and L there agrees with the tested L on about 88-90% of events.
* **extend_store.py** - the one-off that extended the Ranked Book's store back to 2 May 2022 so the log has
  that depth: 385 sessions from NSE's archive, every stock's count of history checked against the store
  before anything was written. The book was unchanged by it (holdings, weights, trades, ranking, records).

**Corrected on 25 Dec 2026** (PROTOCOL.md, Amendment): R3 − R0 pooled is +1.3% a year, t 1.92; the live log holds
22-24 Dec, 23 events. As first written:

Where things stood on 24 Dec 2026: R3 − R0 pooled over v29's 119 months, +0.8% a year, t 1.25, no shadow
month yet; the live log holds 22 and 23 Dec 2026 (8 P ▲, 4 L ▼), no window ended. Next review: Feb 2028.

This is research on past data and a record of live data, not advice on any trade.
