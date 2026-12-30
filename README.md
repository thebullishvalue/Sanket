<div align="center">

# SANKET

**संकेत** · *signal, indicator, forewarning*

The ranked book · the two signals that held up

[![Version](https://img.shields.io/badge/version-12.12.0-2B5FD9)](CHANGELOG.md) [![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](requirements.txt) [![Streamlit](https://img.shields.io/badge/streamlit-1.52.2-FF4B4B)](requirements.txt) [![License](https://img.shields.io/badge/license-proprietary-6B7280)](LICENSE) [![Pragyam Family](https://img.shields.io/badge/pragyam-family-0F1217)](#the-pragyam-family)

</div>

> A book to run and a screen to read, each with the record behind it: twenty NSE stocks a month by
> momentum, and two events on any universe, tested on the names you put on screen.

## Overview

Sanket keeps only what was measured to work (v12). Two modes:

**1. Ranked Book**. Every month the NSE's 500 most liquid stocks are ranked by
**momentum 6-1 and residual momentum**. **The book you run holds 20**: it sells only the names ranked
worse than 100 and buys the best-ranked names not held, about four of each a month, and leaves winners
alone. Chosen on 2007–16, then **+16.3% a year over the equal-weight 500 on 2017–26 after 0.80%
round-trip costs (t = 3.2)**. It is uneven: by the year held it was ahead in 8 of 10, with 2023 at −2.1% and 2025 at −2.6%; 2007–16 led by +5.6% a year (t 0.8, not
tellable from chance), and the book's worst fall was 36% in 2017–26 and 79% in 2008–09
([`studies/v16_practical`](studies/v16_practical/README.md); on corrected data since v12.4.0,
[`studies/v35_splits`](studies/v35_splits/README.md): first published as +12.3%, t 2.20). Tabs: **Book · 20** (this month's sells and
buys, the holdings, and *your own holdings*: paste what you hold and the same rule says what to trade) ·
**Top 100** (the broad rule behind the book, confirmed by v15) · **Universe · 500** (with each name's place in the top 100 and in the book) · **Record** (every month since
2007). NSE's own end-of-day files, appended nightly by `.github/workflows/ranks.yml`.

**2. Signal Screen.** A universe on one date through Pragyam's engine (`ledger.py`). Two events, the two
that held up on the NSE top 500 against the equal-weight market
([`studies/v23_signals`](studies/v23_signals/README.md), re-measured in
[`studies/v27_set_records`](studies/v27_set_records/README.md)):

| Set | Fires when | 10 sessions (the hold), 2007–16 · 2017–26 | 21 sessions, 2007–16 · 2017–26 |
|---|---|---|---|
| **P ▲ · pull-back** | the trend tape is at 1 or more and the surprise column crosses below zero | +0.77% (t 4.4) · +0.40% (t 3.1) | +1.49% (t 5.0) · +0.88% (t 3.7) |
| **L ▼ · lagging** | the column flips down below the midline, risk calm and not rising, the ladder and the trend down | −0.42% (t −2.9) · −0.25% (t −1.9) | −0.99% (t −4.0) · −0.65% (t −3.3) |

P is a strong stock on a short dip: about half its signals beat the market, and at 0.80% a round trip its
10-session edge does not cover the cost — context, not a trade.
L marks a name lagging its peers, not one about to fall. Tabs: **Signals** (each set's events of the last
five sessions and its verdict on this universe) · **Watchlist** (the names armed for either) · **System
Data** (the full frame, exports, definitions, the Edge Study). The **Edge Study** re-tests both sets on
every universe screened, over ~15 years, against same-day peers; outside NSE daily stocks the sets are
unmeasured until it does.

**What v12 removed, and why.** The Historical Range, Correlation and Pulse Narrative modes, the Weekly
timeframe, and the whole Pragati layer — conviction × value, the trace and its tapes, the 3 × 3 grid, the
stretch ranking, the macro drivers, the intraday ladder, order flow and the regime engine. Sanket's own
audits measured them without an edge (`studies/pragati_v9_audit.md`, `studies/v13_lab`, `studies/trace_study_*`),
and v10's signal sets A, B and C ▲ without one either (`studies/v10_sets`, `studies/v23_signals`). They
remain in git history.

## Quick Start

```bash
git clone https://github.com/thebullishvalue/Sanket.git
cd Sanket
pip install -r requirements.txt
streamlit run sanket.py
```

Opens on the Signal Screen at `http://localhost:8501`; the Ranked Book is a pick away in the rail. Nothing to configure. The Signal Screen's Edge
Study fetches ~15 years the first time it sees a universe on a given day and reuses the measurement
until the date rolls.

## Project Structure

```
sanket.py           Streamlit entry point: the rail, the two modes, the signal screen's pages
ranks.py            the Ranked Book's rule, live: universe, ranks, books, record, the bundle
say.py              how the pages say a figure: on its own side of a line, in the colour of a gain or a loss only when it is one
ranks_store.py      the bundle on disk: an append-only store, one file per session, so git history grows with the data
ranks_view.py       the Ranked Book mode: Book · 20 · Top 100 · Universe · 500 · Record
forward.py          the forward record: the live log of P and L, and the R3 review (studies/v31_forward)
nse_eq.py           NSE's end-of-day equity file for one session (UDiFF), with its bonus and split factors: the book's live data
bars.py             Yahoo's daily bars put right before the Signal Screen and the Edge Study read them
ledger.py           Pragyam's engine (risk, trend, cones, stretch ladder) and the two sets, P and L
engine.py           settings, the per-symbol event columns, the snapshot row, the order, the cost gate
edge.py             measured expectancy: event study, scored against peers, block bootstrap, power
logger.py           the family console: structured terminal logging
data/ranks/         the Ranked Book's bundle (~1,160 sessions, refreshed nightly), its record since 2007, the R3 shadow,
                    the live log of P and L
scripts/            refresh_ranks.py: store NSE sessions, record the R3 shadow and the live log · check_bundle_growth.py:
                    the nightly commit's guard
ui/                 theme.py · theme.css · components.py (the family design system)
docs/               the guide, the architecture, the release notes
studies/            the audits and labs behind every decision (v9_lab … v35_splits)
pragati.pine        the Pragati indicator for TradingView (no longer read by the app)
```

## Documentation

| Document | What it covers |
|---|---|
| [Guide](docs/GUIDE.md) | Using the Ranked Book and the Signal Screen, every column, the Edge Study, the UI system |
| [Architecture](docs/ARCHITECTURE.md) | How each mode is built, the evidence behind it, and the known limits |
| [Release Notes](docs/RELEASE_NOTES.md) | What changed in each major release, and why |
| [Changelog](CHANGELOG.md) | Every release, newest first |

## The Pragyam Family

Twelve Streamlit applications built on one design system and one set of components, so a
panel, a table, a chart or a number reads the same in each.

| Product | What it is |
|---|---|
| [**Tattva**](https://github.com/thebullishvalue/Tattva) | Cross-asset fair value, with a call only where its own record supports one |
| [**Nishkarsh**](https://github.com/thebullishvalue/Nishkarsh) | Nifty 50 inference: a top-down forecast and bottom-up breadth, read as one |
| [**Arthagati**](https://github.com/thebullishvalue/Arthagati) | Valuation-anchored market sentiment, tested on data it never saw |
| [**Vyapti**](https://github.com/thebullishvalue/Vyapti) | Market breadth: where participation stands, which way it moves, and what that has meant |
| [**Aarambh**](https://github.com/thebullishvalue/Aarambh) | Fair value for the NIFTY 50 PE, how unusual the gap is, and what that has been worth |
| [**Pragyam**](https://github.com/thebullishvalue/Pragyam) | Portfolio curation that spreads risk rather than predicting returns |
| **Sanket** · *this repository* | A momentum book to run, and two tested signals to read |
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
