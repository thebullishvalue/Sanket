# v31 · P and L on a window of history against full history

v26's data (NSE archive 2006 - 21 Dec 2026, splits joined). Every 3rd session of the last 260, every U500 member that
day (42,842-42,853 stock-days): set P and set L from `engine.add_features` on the stock's full history, and on its
last WIN sessions only. Computed on 24 Dec 2026, before v31's protocol, to fix the live log's design.

| WIN (sessions) | P full · window · both | L full · window · both | L events the window misses · adds |
|---|---|---|---|
| 760 (the store until v12.2.0) | 453 · 454 · 452 | 375 · 315 · 289 | 86 (23%) · 26 |
| 1,000 | 454 · 454 · 454 | 375 · 346 · 329 | 46 (12%) · 17 |
| 1,260 | 454 · 454 · 454 | 375 · 352 · 336 | 39 (10%) · 16 |

Among stocks with all 760 sessions in the window, L agreed on 236 of 275 events: the gap is not short listings. L
reads the landing band's midline and the stretch ladder, and both use cone widths the ledger learns online over every
bar it has seen (`ledger.py`, ETA), so L keeps changing slowly with more history. P does not use the learned widths.

The screen fetches 1,665 calendar days (about 1,130 sessions), between the 1,000 and 1,260 rows: its L agrees with
the full-history L of v27's record on roughly 88-90% of events.
