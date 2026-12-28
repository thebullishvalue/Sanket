# Sanket · Guide

Sanket has two modes, chosen at the top of the rail. It opens on the **Signal Screen**; the **Ranked Book** is the other choice.

**Names, used the same way everywhere.** *The NSE top 500*: the universe, the 500 most liquid NSE stocks
at each month-end (not the Nifty 500 index), *the top 500* for short. *The book*: the 20 names you run.
*The top 100*: the rule behind it. *P ▲ · Pull-back* and *L ▼ · Lagging*: the two signals. *Edge*: the
return over the equal-weight top 500 (Ranked Book) or over the same-day peers (Edge Study).

## The Ranked Book

The book you run. Every month the NSE's 500 most liquid stocks are ranked by momentum 6-1 and
residual momentum; the book holds 20 of them.

**Each month**, after the close of the month's last session, the page shows the month's trades:

1. **Sell** the holdings ranked worse than 100 (or no longer in the top 500).
2. **Buy** the best-ranked names you do not hold, splitting the sale proceeds equally between them.
3. **Leave everything else alone** — no re-weighting; winners are allowed to grow.

Trade at the next session's close. About four sells and four buys a month; a name is held about five
months. To start, buy the 20 holdings shown in equal amounts.

| Tab | What it shows |
|---|---|
| **Book · 20** | This month's sells and buys, the 20 holdings with their weights and returns since bought, and *your own holdings*: paste what you hold and the same rule says what to sell and buy. The box is kept in the page's address, so a bookmark remembers it |
| **Top 100** | The rule behind the book, for reference: the whole top fifth, equal weight, re-formed monthly, confirmed on a sealed 2017–26 test. What came in and went out at the month-end, and what would change if the month ended now. Not a second book to trade |
| **Universe · 500** | Every name in the NSE top 500 with its rank, whether it is in the top 100, and whether it is in the book; searchable |
| **Record** | Either book, every month since 2007: chosen on (2007–16), tested on (2017–26), live; and the trial ranking (R3). A month counts in the year it was held |

**The record.** Chosen on 2007–16, then +16.3% a year over the equal-weight 500 on 2017–26 after
0.80% round-trip costs (t = 3.2), ahead in 8 of the 10 years it was held. The lead is uneven: 2023 −2.1%, 2024 +18.1%, 2025 −2.6%,
and 2007–16 led by +5.6% a year, too little to tell from chance (t 0.8). The book's worst fall was 36% in 2017–26 and
79% in 2008–09. Size it as a part of your equity,
for years. No stops: v18 tested 76 exit rules and none improved it.

**The trial ranking (R3).** v29 tested ranking on momentum and Sanket's trend tape together (R3): better in every
period, but not by enough to pass (+1.3% a year in the top 100 on 2017–26, t 1.92). Its rule is fixed, so
from the Dec 2026 month-end the nightly refresh records R3's books beside the shipped ones (Record ·
Trial). The book you trade does not change. Whether it should is decided by a rule written down in
advance (studies/v31_forward): at the first NSE session of each February from 2028 to 2032, R3 switches in
only if v29's 2017–26 months and the shadow's together give it a t of 2.5 (2.0 in 2032) and the shadow's own
months are ahead; if not by 2032, it is retired. The Trial tab shows the running numbers and the next
review.

**Loading.** The book is built once an hour and shared by every reader: the record, then any NSE
sessions published since the bundle, the ranking, then the 20 names carried forward. The first open
in an hour (or **Refresh book**) shows that build on the progress card, phase by phase, and writes it
to the terminal as a run; every other open is served the hour's book at once.

## The Signal Screen

A universe on one date: pick it in the rail and **Run screen**. Each name's daily bars go through
Pragyam's engine, and two events are read from it.

| Set | Fires on one closed bar when… | vs the market, NSE top 500, 2007–16 · 2017–26 |
|:---|:---|:---|
| **P ▲ · pull-back** | the trend tape is at 1 or more, and the surprise column crosses below zero | +0.77% · +0.40% over the 10-session hold; +1.49% · +0.88% over 21 |
| **L ▼ · lagging** | the column flips below zero with the close below the midline, risk calm and not rising, the stretch ladder and the trend tape down | −0.42% · −0.25% over 10; −0.99% · −0.65% over 21 — the names roughly held their price |

**Notices.** *Prices put right* names any bar Yahoo had wrong and what was done; *No recent prices* names what was left
out because its prices stopped; *Session still open* means a signal on the latest bar can still appear or go.

**Read P as context, not a trade**: about half its signals beat the market (the median by −0.12%), and at
0.80% a round trip its 10-session edge does not cover the cost. Strong-trend names with top-fifth
momentum did better, but as well on days with no P (`studies/v26_pick`): that edge is the Ranked Book's.
**Read L as a name lagging
its peers**, not one about to fall. Both were measured on NSE daily stocks; elsewhere the Edge Study's
verdict on your universe is the evidence.

| Term | Definition |
|:---|:---|
| Trend tape | the move over 63, 126 and 252 bars in units of the name's own risk, averaged |
| Surprise column | the 10-bar move over the forecast made 10 bars ago, in σ |
| Midline | the middle of the landing band — the cone drawn 10 bars ago |
| Risk calm / not rising | risk's rank in its last 500 bars in the bottom third / up no more than 10% over 10 bars |
| Stretch ladder | the surprise at 5, 10, 20 and 40 bars, each as a share of its own band, averaged |
| Ready | a set's conditions in place but the trigger, the column at or above zero: its next crossing below zero fires |

### The tabs

| Tab | What it shows |
|---|---|
| **Signals** | The board — each set's events in the last five sessions, the names ready to fire, and its verdict on this universe — then the **Pull-backs** and **Laggards**, each event by age: price, % change, the set, the trend tape, the column now, the move since the event, the hold (10 bars) and whether price has already run |
| **Watchlist** | The names armed for P (strong trend, column still at or above zero) and for L, nearest the trigger first. On the NSE top 500 a ready name fired on the next bar ~10% (P) and ~24% (L) of the time, and within 10 bars ~57% and ~62% |
| **System Data** | Excel exports (all names, ▲ events, ▼ events, each with a Legend sheet), the full frame, the run configuration, the signal reference, the live record and the Edge Study in full |

**The order.** An event on this bar first on its side, then by the trend tape — highest first on the
long side, lowest first on the short.

### The Edge Study

Every run re-tests both sets on the universe on screen: about 15 years, each event against the
same-day average of the other names, scaled by the name's own volatility, intervals from a block
bootstrap over dates, judged on the final 40% held out. Verdicts: `CONFIRMED` · `LESS THAN IT COSTS` ·
`EARLIER YEARS ONLY` · `NO EDGE` · `WRONG WAY ROUND` · `TOO LITTLE DATA`. Expect **TOO LITTLE DATA** on a small
universe — the status pill then reads *too few names to confirm here*. It is measured once per
universe per day. Method: [Architecture](ARCHITECTURE.md#the-edge-study-edgepy).

### The live record

The records quoted on the cards were measured on the past. From 22 Dec 2026 the nightly job also logs every
P ▲ and L ▼ that fires on the NSE top 500, computed on the same depth of history the screen fetches, and
fills in each one's excess over the equal-weight top 500 at 10 and 21 sessions as its window ends (System
Data · Live Record). It is read only at the reviews fixed in advance (studies/v31_forward): the first NSE
session of each February from 2028 to 2032. A set whose 10-session mean is on the wrong side of zero with a
t beyond 2 is marked *not holding live* on its card; from 2030, one that falls short of its tested mean
with a t of 2 is marked *weaker live than tested*. The sets keep firing either way: a mark opens a study,
it does not change a rule. L's bands are learned over the history it is given, so at the screen's depth it
agrees with the tested L on about 88–90% of events.

### Coverage

| Universe group | Constituents |
|:---|:---|
| **India Indexes** | NIFTY indices (NIFTY 50 by default, 500, sectoral, midcap, smallcap) and the NSE F&O stocks |
| **US / Global Indexes** | S&P 500, NASDAQ, DOW, international benchmarks |
| **ETF · Commodities · Currencies · Crypto · Global Macro** | NSE ETFs, gold/silver/crude/gas, FX majors, BTC/ETH, bond/macro series |

Data: Yahoo Finance (`yfinance`), NSE (`nsepython` / `NseKit`) and Wikipedia for constituent lists.
Daily bars only.

## UI System

The design system is **Tattva's, adopted wholesale**. These two are the same product family,
and a reader moving between them should not have to relearn what a panel, a chip or a number
looks like. Everything below arrived with a reason attached, and the stylesheet keeps those
reasons as comments — they name the bug each rule fixes, which is what stops the next author
reverting one.

| Element | Specification |
|:---|:---|
| Ground | Graphite `#0A0C10` → `#1C212A` — near-achromatic, deliberately |
| Interactive | Cobalt `#4C7DF0` (Slate) / `#2B5FD9` (Paper) |
| Long / Short | `#2CA36B` / `#DD5A5A` (Slate) · `#0F7A54` / `#C0392F` (Paper) |
| Caution | Amber `#D79A3C` — **caution only, never brand** |
| Appearances | **Paper** (light, default, for reading and print) and **Slate** (dark) |
| Display / data fonts | Inter (prose) · JetBrains Mono (every figure, tabular numerals) |

**Amber is no longer the brand.** The previous system made amber-gold both the product accent
and its caution colour, so "this is Sanket" and "be careful" were the same signal. Amber now
means caution and nothing else; cobalt carries interaction.

**Paper is a token swap, not a second stylesheet.** `theme.css` defines the canonical dark
`:root`; every component rule reads `var(--token)` with nothing hardcoded outside that block, so
light mode is a second, smaller `:root` appended after it. The choice lives in a plain session
key (never a widget key — Streamlit garbage-collects widget state on any run that does not reach
the control) and the theme is resolved at the top of the script, so chrome and charts can never
disagree about which appearance is active.

**Streamlit is pinned exactly at 1.52.2.** It is a UI contract, not a dependency with a floor —
see the note in `requirements.txt`.

**What the family settled, and Sanket follows.**

| Behaviour | How |
|:---|:---|
| One stylesheet block | The fidelity block at the end of `theme.css` is byte-identical in every member; Sanket's own rules sit above it |
| Landing | Every cold start reads the same three segments: **Engines**, **Inputs & Scope**, **Run Outputs** |
| Progress | One card, phased and monotonic, for every build (the Edge Study and the screen; the Ranked Book's data, ranking and book); no spinners |
| Console | One run block per build: inputs, timed phases, the result, warnings counted |
| Tabs | A control inside a tab (the Universe search, the Record's switch, your holdings) reruns the page on that tab; downloads do not rerun at all |
| Numbers | Signed figures carry the typographic minus (−1.23%, not -1.23%), in tables, cards and hovers |
| Hovers | A unified hover's header carries the date once; each line carries its value and unit |
| Inputs | Every field, the holdings box included, is a token well on Paper and Slate alike |

### The type contract

Two families, one job each. **Inter** carries prose and headings; **JetBrains Mono** carries
every figure, with tabular numerals on — a column of prices that shimmers as digits change
width is a column the eye cannot hold a baseline in. You should be able to tell data from
commentary with the page out of focus.

Nine tiers, and nothing may invent a tenth:

| tier | px | what it is for |
|:---|---:|:---|
| `--fs-3xs` | 9 | micro labels, eyebrows — **the floor**, nothing is smaller |
| `--fs-2xs` | 10 | table headers, chips, cells one tier below body |
| `--fs-xs` | 11 | dense metadata, table body |
| `--fs-sm` | 12 | secondary body, compact card values |
| `--fs-md` | 13 | **body** |
| `--fs-lg` | 15 | section titles, compact card headline |
| `--fs-xl` | 19 | card values |
| `--fs-2xl` | 24 | hero secondary |
| `--fs-3xl` | 32 | hero signal |

The ramp steps ~1.08–1.15 through the reading tiers and ~1.26–1.33 through display: it
tightens where sizes must be *told apart* at a glance and opens where they must not be
*confused*. Component tiers descend monotonically with importance — 24 → 19 → 15 → 13 → 12
→ 10 → 9 across masthead, card value, section title, body, description, context, label.

**Uppercase is for terse labels, not for small text.** Chips, card labels, rail group labels
and panel context are one or two words at 9–10px, where uppercase plus positive tracking
(0.08–0.18em) aids scanning. The 10px control-hint/note tier is *not* uppercase, because it
carries sentences and uppercase sentences read slower. The wordmark is the one exemption in
the other direction: a mark is allowed to be uppercase at display size because it is a mark.

**Two statements of the ramp, never three.** `theme.css` declares `--fs-*` for the app DOM;
`ui.components.FS` mirrors the same nine values for markup that renders into a
`components.v1.html` iframe, which cannot see a CSS variable. Using `var(--fs-*)` inside a
table cell applies *no size at all* — it fails silently and the cell falls back to the body
tier. `ui.components.MONO_STACK` exists for the same reason: an iframe that declares a face
it has not imported falls through to the system default, which is how tables end up as the
one surface rendering in a typeface the rest of the UI does not use.

### One anatomy for every framed thing

Charts, tables and embedded iframes all go through the same panel: header (title / context ·
meta · chip) · body · footer. There is no bare `st.dataframe`, `st.error`, `st.warning`,
`st.info` or `st.caption` anywhere in the app — each brings its own typeface, radius and ink
that the stylesheet cannot reach, and three of them on a page read as three different products.
Sanket's screener tables stay bespoke, because per-cell glyphs (▲ / ▼, the lit
set, the state) and hold counters are not expressible as a DataFrame — but they draw their typeface,
row height, header and tokens from `ui.components.table_shell_css`, so the only thing that
differs from a generic table is the content of a cell.

## Tech Stack

| Layer | Technology |
|:---|:---|
| Language | Python 3.10+ |
| Web Framework | Streamlit 1.52.2 (pinned) |
| Numerical | NumPy 1.24+, Pandas 2.1+ |
| Charts | Plotly 5.18+ (the Ranked Book's record) |
| Data | yfinance, nsepython / NseKit |
| Parsing / Excel | BeautifulSoup4, lxml, html5lib, openpyxl |
| Terminal | colorama |
