<div align="center">

# SANKET

**संकेत** · *signal, indicator, forewarning*

Market Signal Screener · Pragati · Conviction × Value

[![Version](https://img.shields.io/badge/version-11.0.0-2B5FD9)](CHANGELOG.md) [![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](requirements.txt) [![Streamlit](https://img.shields.io/badge/streamlit-1.52.2-FF4B4B)](requirements.txt) [![License](https://img.shields.io/badge/license-proprietary-6B7280)](LICENSE) [![Pragyam Family](https://img.shields.io/badge/pragyam-family-0F1217)](#the-pragyam-family)

</div>

> What fired, what is about to, and whether it has paid: a universe screened with Pragati,
> with every signal set's out-of-sample record measured on the names you put on screen.

## Overview

Sanket screens a universe with **Pragati** (`pragati.pine` v9.3) — the indicator Pragyam's
Conviction-Value Grid already reads — and asks of every name the indicator's own question:
**is the push paid for, and at what price?**

It reports three things, and keeps them apart:

- **Events** (two signal sets, both on screen at once, both read from Pragyam's engine; v11 kept
  only the two that held up when measured on the NSE's 500 most liquid stocks, 2007–2026).
  **P ▲** — a pull-back in a strong trend: the trend tape at 1 or more while the surprise column
  crosses below zero (+1.35% / +0.88% over the market in the next 21 sessions, 2007–16 / 2017–26).
  **L ▼** — a name lagging its peers: the column flips down below the midline, risk calm and not
  rising, the ladder and the trend down (−1.21% / −0.74% against the market; the names roughly held
  their price). A signal board shows each set's events, its watch and its own measured verdict side
  by side ([`studies/v23_signals`](studies/v23_signals/README.md)).
- **State.** Every name's cell in the **3 × 3 conviction-value grid** (v8), named as an action —
  Buy · Accumulate · Hold · Wait · Trim · Exit — with the measured v8 units, the same units
  Pragyam's book now sizes from. Where the name stands *between* events.
- **Evidence.** The out-of-sample expectancy of the event set **on the symbols you put on
  screen**, measured every day by the built-in Edge Study, with the interval and the power stated.

And, apart from all three, **the Ranked Book** (v10.5; the 20-name book in v10.6): the one rule in Sanket with a
measured edge. **The book you run** holds 20 NSE stocks: each month it sells only the names ranked worse than 100
and buys the best-ranked names not held, about 4 of each ([`studies/v16_practical`](studies/v16_practical/README.md):
chosen on 2007–16, then +12.6% a year over the equal-weight 500 on 2017–26 after costs, t = 2.46; its worst fall was
32%, and 73% in 2008). It is built on the broad rule below.
Every month it ranks the NSE's 500 most liquid stocks by **momentum 6-1 and residual momentum**
and holds the top fifth. Built from scratch in [`studies/v15_ranks`](studies/v15_ranks/README.md):
every NSE stock on every session since 2006 (delistings included), its rules fixed on 2007–2016,
then confirmed on 2017–2026, sealed until then: **+6.4% a year over the equal-weight top 500 after
0.80% round-trip costs (t = 2.75, Sharpe 0.86, 9 of 11 years up)**. It is a book of ~100 names, not
a signal on one; it was flat in 2024–26, and on 2007–16 it lost about 29% to the universe in 2009.

> **Read this first.** Sanket is **decision-support**, not a turnkey strategy.
> 1. **The events are small and relative.** The v9 audit
>    ([`studies/pragati_v9_audit.md`](studies/pragati_v9_audit.md); 380 instruments) found the
>    Pragati readings carry almost no timing information of their own; v10's sets A, B and C were
>    measured without an edge and retired in v11. P's edge is about one round trip's cost over a
>    month, and L marks a name lagging the market, not falling. Both were measured on NSE daily bars
>    only; elsewhere they are unmeasured, and the Edge Study's verdict on your symbols is the number
>    that applies.
> 2. **The grid is a weight, not a forecast.** Its v8 units were chosen before 2018 and confirmed
>    after on 380 instruments, and in Pragyam's allocator they beat the seed units in both eras on
>    Nifty 50 and Dow 30 — but no single t clears 2 there. Sanket shows it as the indicator's own
>    reading of where a name stands; the screener does not rank by it.
> 3. **Scope is earned per universe, never inherited.** Nothing about your symbols is hardcoded;
>    until the Edge Study measures, the app says "not measured".

## What It Does

1. **Single Date Screener** — **Signals** (the signal board — sets P and L side by side, each
   with its events, its watch and its measured verdict — then every event of the last 5 bars by
   age, its set lit, with its grid state, push, tapes and evidence) · **Watchlist** (names armed for
   P or L, one crossing below zero from firing, nearest first) · **Grid** (the 3 × 3 census, names by
   action) · Signal Strength (the ranking) · System Data (exports, raw frame, Edge Study).
2. **Historical Range** — the two sets compared on the range (what followed each set's events,
   beside its Edge Study verdict), events per set, breadth, the watch over time, grid breadth
   (build vs cut), the universe-mean tapes, regime context, forward-return labels, Excel export.
3. **Correlation Analysis** — cross-asset correlation, with confluence = |correlation| × the
   normalised Pragati priority.
4. **Pulse Narrative** — every name's state, both sides, the signal board, plus the Watchlist,
   Grid and Strength tabs.
5. **Ranked Book** — **Book · 20** (this month's sells and buys, the 20 holdings with their weights and
   returns since bought, and *your own holdings*: paste what you hold and the same rule says what to sell
   and buy) · **Top fifth** (the broad ~100-name book v15 confirmed, and its rebalance) · **Universe** (the
   NSE top 500 ranked as of the latest session, searchable) · **Record** (either book, every month since
   2007: design, confirmation or second look, live). NSE's own end-of-day files, not
   yfinance: a bundle in `data/ranks`, appended nightly by `.github/workflows/ranks.yml`, and any
   session published since fetched when the page opens.

## Quick Start

```bash
git clone https://github.com/thebullishvalue/Sanket.git
cd Sanket
pip install -r requirements.txt
streamlit run sanket.py
```

Opens at `http://localhost:8501`. There is nothing to configure and nothing to tick: every
indicator input is the Pine's own default, and the **Edge Study runs on every run**. It fetches
~15 years (and the macro drivers behind them) the first time it sees a universe on a given day and
reuses that measurement for the rest of the day — within one calendar day the study reads
identical data, so re-measuring would return a bit-identical answer. It re-measures once the date
rolls. `scipy` is required (the value engine's Šidák floor).

## Project Structure

```
sanket.py           Streamlit entry point: UI, data + macro-driver fetch, screen routing
engine.py           settings, per-symbol features, the snapshot row, ranking, cost gate
pragati.py          pragati.pine v9.3: conviction, ladders, trace, histogram, tapes (readings only)
ledger.py           the signals: Pragyam's engine (risk, trend, cones, ladder, ledger) and sets A / B / C
samanvaya.py        the value engine (Samanvaya, section 4c), carried from Pragyam
cvgrid.py           the 3 × 3 conviction-value grid: the state engine, names, units, tones
pragati.pine        the indicator itself, v9.3: the Pine the port mirrors (earlier versions are in git history)
intraday.py         the conviction ladder's lower frames from yfinance (1m … 4h), batched and cached
charts.py           chart builders: the conviction-value map, tone history, correlation heatmap
edge.py             measured expectancy: event study, scored against peers, block bootstrap, power
logger.py           the family console: structured terminal logging
ranks.py            the Ranked Book's rule (studies/v15_ranks), live: universe, ranks, books, record, data
ranks_view.py       the Ranked Book mode: Book · Rebalance · Universe · Record
nse_eq.py           NSE's end-of-day equity file for one session (UDiFF): the Ranked Book's live data
data/ranks/         the Ranked Book's bundle (760 sessions, refreshed nightly) and its record since 2007
scripts/            refresh_ranks.py: append NSE sessions to the bundle (run by .github/workflows/ranks.yml)
ui/                 theme.py · theme.css · components.py (the family design system)
docs/               the guide, the architecture and its evidence, the release notes
studies/            the audits and labs behind every design decision (v9_lab … v23_signals)
```

The **regime engine** (HMM + GARCH + CUSUM) and the **order-flow layer** (inferred delta, CVD,
volume profile, absorption) are unchanged and remain context only.

## Documentation

| Document | What it covers |
|---|---|
| [Guide](docs/GUIDE.md) | How Pragati reads a name, the stack, the signals, the grid, ranking, the Edge Study, the outputs, coverage, the UI system |
| [Architecture](docs/ARCHITECTURE.md) | The stack, the evidence and the design rationale, with known limitations |
| [Release Notes](docs/RELEASE_NOTES.md) | What changed in each major release, and why, from v5 to v10.4 |
| [Pragati v9 audit](studies/pragati_v9_audit.md) | The 380-instrument audit the v10 signals rest on |
| [Pine audit](studies/pine_audit.md) | The port checked against the indicator itself |
| [Changelog](CHANGELOG.md) | Every release, newest first |

## The Pragyam Family

Eleven Streamlit applications built on one design system and one set of components, so a
panel, a table, a chart or a number reads the same in each.

| Product | What it is |
|---|---|
| [**Tattva**](https://github.com/thebullishvalue/Tattva) | Cross-asset fair value, with a call only where its own record supports one |
| [**Nishkarsh**](https://github.com/thebullishvalue/Nishkarsh) | Nifty 50 inference: a top-down forecast and bottom-up breadth, read as one |
| [**Arthagati**](https://github.com/thebullishvalue/Arthagati) | Valuation-anchored market sentiment, tested on data it never saw |
| [**Vyapti**](https://github.com/thebullishvalue/Vyapti) | Market breadth: where participation stands, which way it moves, and what that has meant |
| [**Pragyam**](https://github.com/thebullishvalue/Pragyam) | Portfolio curation that spreads risk rather than predicting returns |
| **Sanket** · *this repository* | A market signal screener: what fired, what is about to, and whether it has paid |
| [**Vaaydo**](https://github.com/thebullishvalue/Vaaydo) | An F&O trade screener on option positioning, with futures tickets |
| [**Anumaan**](https://github.com/thebullishvalue/Indicator) | A chart terminal: calibrated risk, stops and exposure, audited on the chart it is on |
| [**Nivesa**](https://github.com/thebullishvalue/Nivesa) | A bond portfolio ledger: cost, yield, duration and cashflows across accounts |
| [**Samhita**](https://github.com/thebullishvalue/Samhita) | A portfolio tracker: live prices, performance and risk against the benchmark |
| [**Swing**](https://github.com/thebullishvalue/Swing) | A portfolio tracker for the swing book, on the same engine as Samhita |

## License

Proprietary. © 2026 @thebullishvalue. All rights reserved. The source is visible here
for reference only: viewing it grants no right to use, copy, modify or distribute it.
See [LICENSE](LICENSE).

## Disclaimer

Sanket is a research and decision-support tool, not investment advice. Nothing it shows is
a recommendation to buy or sell any security, and past or measured results do not guarantee
future ones. Every decision made with it is your own.

---

<div align="center"><sub>© 2026 @thebullishvalue · Part of the Pragyam product family</sub></div>
