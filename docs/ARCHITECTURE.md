# Sanket — Architecture & Evidence (v12)

Sanket keeps two things, both measured before they were shipped: a **ranked book** to run and a
**signal screen** to read. Everything else it once computed was measured without an edge and removed
in v12 (the last section lists it).

```
                          ┌──────────────────────────── RANKED BOOK ────────────────────────────────────────┐
NSE end-of-day files ───► │ nse_eq.py ─► ranks.py: panel · U500 by liquidity · momentum 6-1 + residual        │
(data/ranks bundle,       │ momentum ranks · the 20-name book (sell > 100, buy best not held) · record        │
 nightly workflow)        │ ranks_view.py: Book · 20 · Top 100 · Universe · 500 · Record                       │
                          └───────────────────────────────────────────────────────────────────────────────────┘
                          ┌──────────────────────────── SIGNAL SCREEN ───────────────────────────────────────┐
yfinance daily OHLC ────► │ ledger.py: risk σ · trend tape T · learned cones · surprise u · stretch ladder   │
(any universe)            │            set P ▲ (T ≥ 1, u crosses below 0) · set L ▼ (C ▼ of v10)             │
                          │ engine.py: event columns · snapshot · order (event first, then T) · cost gate    │
                          │ edge.py:   each set's out-of-sample expectancy on the universe on screen          │
                          └───────────────────────────────────────────────────────────────────────────────────┘
```

## The Ranked Book

`ranks.py` is the rule exactly as `studies/v15_ranks` and `studies/v16_practical` tested it.

- **Universe**, at each month's last session: NSE EQ stocks with at least 252 sessions of history and a
  close of at least ₹20, the 500 with the highest 126-session median traded value.
- **Ranks**: the mean of each stock's percentile ranks on momentum 6-1 (the return from 126 to 21
  sessions ago) and residual momentum (the 11-month residual of its returns against the equal-weight
  U500, scaled by its own volatility).
- **The book** (`roll_book`, the default tab): hold 20; at each month-end sell the holdings ranked worse
  than 100 or no longer in the universe, buy the best-ranked names not held with the proceeds, equal
  split, and leave the rest alone. Trades at the next session's close. The live state is the study's
  state rolled forward month by month (`data/ranks/book20_state.parquet`).
- **Evidence**: chosen on 2007–16 among twelve variants; on 2017–26 +16.4% a year over the equal-weight
  500 after 0.80% round-trip costs, t = 3.13 (`studies/v34_clean_data`), positive in both halves;
  worst fall 36% (78% in 2008). On 2007–16 +5.1%, t 0.8. v16's own size rule would now pick 30 names, sold at 60
  (+10.2% a year, t 2.20 on 2017–26: it also passes).
- **Data**: NSE's own end-of-day files (cm bhavcopy, UDiFF), keyed by ISIN, survivorship-free. The app
  ships about 4.6 years of sessions (close, return, traded value, and open/high/low as basis points from
  the close) in an append-only store (`ranks_store`, `data/ranks/sessions/`): one file per session, written
  once and never changed, with small ledgers for names, recorded splits and months that left the window.
  `scripts/refresh_ranks.py` adds sessions nightly and `ranks.live()` fetches any published since. A night
  adds ~50-70 KB to the repository's history; `scripts/check_bundle_growth.py` refuses a nightly commit that
  rewrites a stored file or adds more than a few MB (the single-file bundle it replaced cost 12-16 MB a night).
  The book needs three years; the extra depth is the Signal Screen's 1,665 calendar days, for the live log
  below. It was extended back once, to May 2022, from NSE's archive (`ranks_store.prepend`,
  `studies/v31_forward/extend_store.py`), every stock's count of history kept exact.
- **The R3 shadow** (`ranks.update_shadow`, studies/v29_rank_trend): at each month-end from 31 Dec 2026
  the nightly refresh reads the trend tape (`engine.add_features`) of the top 500 from the bundle
  (`data/ranks/r3_tape.parquet`), ranks on momentum 6-1, residual momentum and the tape (R3), and appends
  each completed month of R3's books and the shipped ones to `data/ranks/shadow_record.parquet`. R3's
  20-name book starts from the shipped book's holdings (`book20_r3_state.parquet`). Nothing the app
  trades reads it; the Record tab shows it.
- **The forward record** (`forward.py`, studies/v31_forward/PROTOCOL.md): two decisions written down before
  any forward number existed. (A) R3 or R0: v29's 119 months of 2017–26 pooled with the shadow's, reviewed on
  the first NSE session of February 2028–2032; R3 is promoted only at t ≥ 2.5 (2.0 in 2032) with the
  shadow's own months ahead, retired if not by 2032. (B) The live log: from 22 Dec 2026 the nightly refresh
  computes every P ▲ and L ▼ on the top 500 with `engine.add_features` on each stock's stored bars from the
  1,665 calendar days up to the session (`data/ranks/live/signals/`), and each one's excess over the
  equal-weight 500 at 10 and 21 sessions once its window ends (`data/ranks/live/outcomes/`), every file
  written once. A review may mark a set "not holding live" or, from 2030, "weaker live than tested"; no rule
  changes because of it. System Data shows the log, the Shadow card the review.

What was tested around it and **not** adopted (studies v17–v22): the F&O universe instead of the top
500; Anumaan's exposure dial; VAAYDO's option positioning; 76 stop and exit rules; book-level risk
overlays; timed entries; 793 alternative rankings and a tape-ranked book. None beat it reliably.

## The Signal Screen

### The engine (`ledger.py`, from `pragyam.pine`, bar for bar)

```
risk     σ per bar: Garman-Klass on the bar's range and gap, 0.25·EMA5 + 0.40·EMA22 + 0.35·EMA252,
         rescaled to close-to-close; first reading after 252 bars; its rank in the last 500 bars
trend    T = mean over 63 / 126 / 252 bars of (ln C − ln C[j]) / (σ √j)
cones    ± q·σ·√j at four horizons (5 / 10 / 20 / 40), q learned per side by risk regime and trend state
surprise u = the 10-bar move over the forecast made 10 bars ago; it crosses below 0 when it is ≥ 0 on
         one bar and < 0 on the next
mid      the middle of the 10-bar cone drawn 10 bars ago (the landing band)
ladder   the mean, over the four horizons, of each surprise as a fraction of its own band
set P    ▲ only: u crosses below 0 · T ≥ 1
set L    ▼ only: u crosses below 0 · close < mid · risk rank < 33.3 · ln(σ/σ[10]) ≤ 0.10 · ladder < 0 · T < 0
ready    P: T ≥ 1 and u ≥ 0 · L: L's slow conditions and u ≥ 0 — the next crossing below zero fires
```

`ledger.compute`'s P and L match `studies/v23_signals`' definition bar for bar (30 stocks checked).
A name needs 300 daily bars before it can fire P; L needs risk's 500-bar rank, about bar 752.

### The evidence

On the NSE's 500 most liquid stocks, daily, against the equal-weight market (`studies/v20_bottoms`,
`studies/v23_signals`; re-measured with splits joined in `studies/v27_set_records`):

| Set | 10 sessions (the hold), 2007–16 · 2017–26 | 21 sessions, 2007–16 · 2017–26 | Raw 21, 2017–26 | Read as |
|---|---|---|---|---|
| P ▲ | +0.80% (t 4.6) · +0.36% (t 2.7) | +1.52% (t 5.1) · +0.83% (t 3.4) | +1.9% | a strong stock on a short dip; about half beat the market |
| L ▼ | −0.39% (t −2.7) · −0.24% (t −1.8) | −0.95% (t −3.9) · −0.64% (t −3.3) | +0.2% | lagging its peers, not falling |

At 0.80% a round trip (the Ranked Book's cost), P's 10-session edge does not cover the cost and its
21-session edge about covers it. v26 (`studies/v26_pick`) found that P names with a strong trend and top-fifth
momentum did better (+1.07% over 10 sessions net of 0.10%, t 4.5, 2017–26) but did as well on days with no P;
by its protocol nothing was added to the screen.

Retired in v11, measured without an edge: v10's set A (entering a state proven on the name's own
record — too rare to judge), B on both sides, and C ▲.

### The order (`engine.compute_ranking`)

An event on this bar first on its side, then every name by its trend tape: highest first on the long
side, lowest first on the short. (The trend tape alone, as a monthly ranking, earned +15.1% a year over
the NSE top 500 on 2017–26 — `studies/v21_system`.)

### The Edge Study (`edge.py`)

It measures both sets on the symbols on screen, through `engine.compute_frame` — the exact call the
screen makes — so every warm-up applies to the study by construction. Two slices: P's ▲ and L's ▼.

| # | Step | The failure it prevents |
|:--|:---|:---|
| 1 | Event study: enter the bar after the signal, hold 10 | Measuring a continuous form nobody trades |
| 2 | **Scored against peers**: the same-day mean h-bar return of the other names (at least 5) is subtracted; the name's own trailing mean ("drift-free") is kept as a second column | Beta read as edge |
| 3 | Vol normalisation by the symbol's own trailing σ | Incomparable instruments |
| 4 | Sign folding | Two sides on opposite conventions |
| 5 | Block bootstrap over dates | Overlap and a correlated cross-section inflating significance |
| 6 | Cost in the same vol units | The same bps costing 4× more on a low-vol name |
| 7 | Power stated: `n_eff = (dates / h) × participation ratio`, and a minimum detectable effect | "No edge" from a test that could never have seen one |

The interval decides first: one that excludes zero in the holdout is `CONFIRMED` (or `GROSS ONLY`, or
`ANTI-PREDICTS`) if at least 20 separate 10-bar blocks of dates are behind it. `UNDERPOWERED` is an interval that
straddles zero while the universe could not resolve 0.036σ, or one with too few dates; it is distinct from `NO EDGE`.
NSE universes are charged 0.80% a round trip, the studies' cost; on a 50-name universe both sets
usually read underpowered — the NSE record behind them used 500 names over twenty years. Streaming in
chunks of 20 symbols, universes above 80 sampled with a fixed seed; measured once per universe per day.

## Repaint posture

Every column is computed from bars that exist; an event is committed on the bar's close and entered
at the next session's open. A live, unclosed session is provisional until it closes.

## Removed in v12, and why

| Removed | Why |
|---|---|
| The Pragati layer: conviction × value, the trace and its histogram, the conviction and value tapes, the 3 × 3 grid, the macro drivers (Samanvaya), the intraday ladder | The v9 audit (380 instruments) found the readings carried almost no timing information; Pragyam's grid measured no better than equal weight |
| The stretch ranking (Signal Strength) | `trace_study`: reversion read through the indicator, about zero since 2021 |
| Order flow (inferred delta, CVD, absorption, volume profile) and the regime engine (HMM, GARCH, CUSUM) | Context only, never measured as an input |
| Historical Range, Correlation Analysis, Pulse Narrative | Descriptive views of the above, unmeasured |
| The Weekly timeframe | P and L were measured on daily bars only |

The code is in git history before v12.0.0; `pragati.pine` stays in the repository as the TradingView
indicator.

## Known limitations

- **The signals are small and relative.** P's edge is about one 0.80% round trip over a month and less
  than one over its 10-session hold, and only about half its signals beat the market; L marks
  lagging, not falling. Neither is a trade on its own.
- **Measured on NSE daily stocks only.** On other markets the Edge Study is the only evidence.
- **The ledger needs history.** About 1,150 daily bars are fetched, so L can fire on roughly the last
  year and a half.
- **The book is concentrated.** Twenty momentum stocks fell 78% in 2008 and 36% in 2017–26, and were
  level with the market in 2024 and 2025.
- **One split, not a walk-forward**, for every claim above; large universes are sampled for the study.
