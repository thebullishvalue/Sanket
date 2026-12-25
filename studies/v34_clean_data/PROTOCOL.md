# v34: the ranking studies again, on corrected data

Written on 25 Dec 2026, before any number on the corrected data was computed. Not a new idea: the same rules, the same
code, the same costs and dates, on data with two faults removed. An audit found them.

## The two faults

1. **Funds were ranked as stocks.** The archive's EQ series also lists exchange-traded funds (gold, silver, cash and
   index funds; their ISINs begin INF). The protocol of v15 says "EQ stocks"; nothing removed the funds. In 2026 about
   22 of the "top 500" were funds, and in some months a quarter of the top fifth.
2. **Weekend sessions were never fetched.** NSE holds a session on some Saturdays and Sundays (Muhurat, Budget days,
   disaster-recovery drills). The fetch asked for weekdays only, and the next session's previous close is the weekend's
   own close, so those days' returns were lost.

## What is corrected

- A row whose ISIN begins INF is dropped. Before ISINs appear (about 2011) a symbol is a fund if the archive ever shows
  that symbol with an INF ISIN and never with a share's. A fund that closed before 2011 cannot be told apart and stays.
- Every calendar day from 2 Jan 2006 is asked for, and every file NSE has for its own date is used.
- Splits are joined as in v26 (`split_links`), once, when the panel is built.
- Nothing else. Data ends 24 Dec 2026.

## What is run, unchanged

v15's confirmation (twelve tests, composites B and D as fixed in its exploration), the app's engine on the full panel
(`record.parquet`), v16's book, v28's tape and v29's rankings, v27's records of P and L.

## What the results decide (fixed here)

- **The ranking** (B) keeps its bar from v15: t >= 2.64 and positive in 2017-21 and in 2022-26.
- **The 20-name book** keeps its bar from v16: t >= 2.0 and positive in both halves. N = 20, K = 100 is what the app
  carries, so that is the book tested; if v16's size rule would now choose another, that is reported beside it.
- **R3** keeps v29's bar. Its shadow record starts on 31 Dec 2026, so v29's months are replaced by the corrected ones
  in the pooled test before any shadow month exists; v31's review bars do not move.
- **P and L**: the quoted records, and v31's "tested" means, become the corrected ones.
- Every corrected number replaces the old one in the app and its docs, **whichever way it moves**. If a rule fails its
  own bar, the app says so where it quotes the rule's record. No rule, size, cut or cost is changed to rescue one: that
  would be a new study.

2017-26 has been read many times by now. This is a correction of what was published, not fresh evidence.
