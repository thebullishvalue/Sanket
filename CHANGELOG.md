# Changelog

All notable changes to **Sanket** are documented in this file.

The format is based on [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

Entries read `[version] · date — release title`.

---

## [Unreleased]
### Research
- **v33 — Trend Reversal as the Signal Screen's logic: fails, the opposite holds.** Pre-registered, run once. Over
  21 sessions a dip in a weak trend (T ≤ −1) lagged the market (−1.66% / −0.66%) where P ▲ on a strong trend led
  (+1.37% / +0.84%); L ▼ with T ≥ 0 stopped lagging; the screen's weakest-first order trailed strongest-first by
  1.5% / 1.4%. P ▲, L ▼ and the order stay. `studies/v33_reversal_screen/`.
- **v32 — Pragyam's Trend Reversal on Sanket's universe: it does not beat the Ranked Book.** Pre-registered, run once.
  Re-formed monthly, TR − R0 was −15.2% a year (2007-16) and −14.2% (2017-26, t −3.5); bought and held 24 months,
  −6.9% and −4.9%. Behind the plain U500 at every hold. Its Pragyam edge comes from buying only on breadth washouts,
  which Sanket's monthly book does not do. Nothing changes. `studies/v32_trend_reversal/`.

## [v12.12.1] · 2026-12-31
### Fixed
- **The calendar's empty squares are empty again.** The days before the 1st and after the month's last were each drawn in a
  blue box, from 29 December. Only the highlighted day has a ring now.

## [v12.12.0] · 2026-12-30
### Changed
- **The app opens in Slate.** It is the default in every app of the family, first on the switch, and what the browser draws before the page.
  Paper is one press away and stays chosen in the browser that chose it.
- **The look an earlier version kept is not used.** The old default was written down for everyone, chosen or not, and
  would have hidden the new one. Whoever wants Paper chooses it once more.

### Fixed
- **A number box's − and + are seen in both looks when they are off,** at the end of the box's range. They took their
  colour from the browser's own theme and were lost on the look that theme is not. A heatmap's ticks and
  the loading ring took theirs there too.

## [v12.11.0] · 2026-12-29
### Changed
- **The appearance changes in one cut.** Colours, cards and charts turned over one by one; now the old picture stays until the new one is drawn,
  then gives way to it. Nothing fades or slides.
- **Nothing is washed out while it works.** A slow press faded the page to a third and back. It stays as it is; work past half a second
  is said by one still line at the top edge.
- **The first picture is light.** The app opened white, then black, then light.
- **A chart costs the browser far less to draw.** Some of the stylesheet's rules made it re-read the whole page for every label.
  They are written another way and look the same.
- **The appearance is changed by one drawing of the page.** Each press drew it twice, first in the old colours.
- **Less is sent.** The stylesheet goes without its notes, near half of it, and what the server sends is compressed.
### Fixed
- **A number being typed is not covered** by "Press Enter to submit form".

## [v12.10.1] · 2026-12-29
### Changed
- **The band at the top shows more than one thing.** Beside the date it now gives how many signals and how many symbols were read; on the Ranked Book, when it was ranked and how far the data runs.
  On a phone they stand on two short lines.
- **The Signal Screen's summary bar counts the signals.**
### Fixed
- **The footer stays in one place.** It stood wherever the page ended, so on a short page it was part way up the screen. It now
  rests at the bottom of the screen there, and at the end of a longer page.

## [v12.10.0] · 2026-12-29
### Added
- **The band at the top says where you are.** With the sidebar folded it was empty. It gives the name of the app, and once the
  summary bar has scrolled away it shows what is being read and its date,
  with a button back to the top. On a phone it keeps to what fits; a warning goes first.

## [v12.9.1] · 2026-12-29
### Fixed
- **The name at the top of the sidebar has one shape in every app of the family:** the name, then one line under it. That
  line was in wide capitals, broke in two on most sidebars, and came within 5px of the « button. It now gives the
  name in its own script and what the app is; on a tablet's narrow sidebar, the script alone.
- **The « is in the middle of its button.**

## [v12.9.0] · 2026-12-28
### Fixed
- **Years are counted by when the book was held.** A month was filed under the year it was ranked in, so December 2016's
  ranking, held in January 2017, gave the ten years from 2017 an eleventh. The 20-name book was ahead in 8 of 10 years, not
  10 of 11, and the top 100 in 9 of 10, not 9 of 11. The page also said that 2024 and 2025 were level with the market: held, the
  book led by 18.1% in 2024 and trailed by 2.6% in 2025. The cards, the year tables and the text now read the record itself.
  The monthly returns, the averages and the ranking are unchanged.
- **A symbol pasted twice in Your own holdings counts once.** It took two of the 20 places, and the rule bought one name fewer.
- **The signals say when their records buy: at the next session's close.** The page said the next open, which was not measured.
- An event four sessions old was listed as "Within 5 days". Ages count sessions, so a Monday no longer calls Friday "1 day ago".
- A figure is never rounded onto the line it stands beside: a trend of 0.998 shows as 0.998, not 1.00, and is not P's.
- A lead of 0.0% takes neither green nor red.
- The Excel report no longer carries two columns of code lists.
### Changed
- **Every line stands in a box.** Loose notes moved into the panel they explain, or the heading above it.
- **Plain words.** Verdicts read "less than it costs", "too little data", "wrong way round"; the Edge Study's table and the
  Ranked Book's columns are explained at their foot; σ, bars and round trips are said once and the same way. The shadow
  ranking is called the trial. Notes on versions long gone are off the page.
- **A failed run says what did not answer and what to do.** The technical reason stays in the log.
- Each input in the rail explains itself.

## [v12.8.2] · 2026-12-28
### Fixed
- **The note behind the small ? on a card is whole.** On a phone the left card's note could run off the page. A note
  is now a little wider than its card, wherever the card stands.

## [v12.8.1] · 2026-12-28
### Fixed
- **The log keeps to those who use the app.** Streamlit runs the app by itself every few minutes to see that it works, and
  each time read as a new visitor. The check is now said once, under the session `self`, and again only when its answer
  changes.

## [v12.8.0] · 2026-12-28
### Added
- **The terminal says what was done with the app**, one line for each thing, always in the same columns: time, session, page,
  event, result, time taken, facts. Visits, pages, settings, runs and how many names were read, the store, downloads and
  failures. A click that changes nothing adds no line, and nothing private is written.
### Fixed
- **An update no longer breaks a page that is open.** Streamlit dropped the app's code file by file while pages were still
  reading it, and a page could fail with a KeyError. Changed code is now read all at once, one page at a time.

## [v12.7.1] · 2026-12-27
### Fixed
- **Record: a year is filed under the period most of its months belong to.** 2016 was marked by its last month alone.
- Ranges of years take a dash (2007–16), the analysis date reads 27 Dec 2026, and notes no longer cite files of the repository.
- **Wide tables**: a text column that starts past the edge of the frame runs on one line. Wrapped, it made every row tall for words nobody
  could see yet.
- **A date or a figure is not split at the end of a line.** "to 29 / Dec" and "₹2.72 / L" were. Now the whole of it moves down.
- A list in the cards of the start screen breaks after its dot. A line could begin with one.
- The date field reads day first (15/09/2026), as the rest of the page does.
- The signal board runs on Python 3.10 and 3.11, as the README says. One line needed 3.12.
- The upload box is as tall as its words, which had run out of it.

## [v12.7.0] · 2026-12-27
### Fixed
- **A finger passing over a chart scrolls the page.** It zoomed the chart instead, and the page stood still. A tap shows the
  figures until the next touch. To move a chart by finger, press Zoom or Pan in its toolbar; press it again to scroll the page.
  A mouse works as before.
- **An iPhone or iPad no longer enlarges the page when a field is touched.** Safari does so for type under 16px, so under a
  finger every field is 16px. A computer keeps 14px.
- **The record's book, tapped again, stays chosen.** Top 100 or Shadow had gone back to the first book, with none marked. So do
  Paper and Slate.
- **The menu under a finger:** its close button works at the first tap, the button that opens it is a full finger wide and stands
  on a bar of its own, and on a small tablet held upright the menu closes once a page is chosen.
- On a tablet a message's title stands over its words, not beside them.

## [v12.6.4] · 2026-12-27
### Fixed
- **Turning an iPad in Chrome.** The page could keep the width and height of the way it was held, with the rest of the
  screen blank, also when its tab was in the background at the turn. It now takes the window's own size in one step.
- An address ending in `?turncheck` shows a small box with the sizes the device reports, for checking this on a real one.

## [v12.6.3] · 2026-12-27
### Fixed
- **Section titles are drawn at the weight they were made for.** They asked for 650, which was not loaded, and came out as 700.
- **₹, ▲ ▼, ≈, → and the name in Devanagari look the same on every device**, on the page and in tables. Neither face's usual files have them, so each device drew its own.
- **The family skill** checks both: every weight is loaded, and every sign has a face.

## [v12.6.2] · 2026-12-27
### Fixed
- An error or a warning has no coloured edge, like the other messages. Four kinds had kept theirs.
- **Charts group figures as the page does.** A scale or a hover reads 1,30,000, not 130,000.
- A chosen item in a list shows its whole name where there is room, and a message stands level in its box.
- **The family skill** has what Samhita's pass taught.

## [v12.6.1] · 2026-12-27 — A second look
### Changed
- The glossary's terms and meanings stand in two clear columns, and an empty side of the watchlist says so.
- The status in the header is short enough for the narrowest phone: "Too little data here".
- **The family skill** has what this pass taught.

### Fixed
- **On a phone the rail closes when you press Run.** It stayed open over the page, so the result was hidden behind it.
- Back leaves a page in one press. Each choice kept in the address had added a step.
- **A figure is never cut in two.** On a 1280px laptop a long rupee amount dropped its last digit to a second line, and on
  a phone its sign stood alone above it. The row now takes the size at which its longest figure fits.
- A line never starts with a dot, and a plus or minus stays with its rupees.
- Greek letters keep their case in headings: σ had become Σ, which means a sum.
- A table one or two rows longer than its panel is shown whole, and an empty cell reads "—".

## [v12.6.0] · 2026-12-27 — Clear Sight
### Changed
- **Easier to read, in both appearances.** Text stands at 7:1 or more against what it sits on (it was 4.5:1).
  Nothing is set under 12px: labels are 12, figures and tables 14, explanations 16. Pages are a little longer
  for it.
- **Cards you can see the edge of.** They stand clearly off the page in Slate and in Paper.
- **Four colours that mean something:** green up, red down, amber caution, blue for the app itself. A
  direction is never colour alone: the figure carries its sign or arrow as well.
- **The header is in order at every width.** What it is, its value and its status stand in one band, the facts
  in a row of cells under it. On a wide desk all of it is one line. The parts used to drop wherever the room
  ran out.
- **A chart's head is in order too.** Its words stand at the left and its status in the right corner, and a
  line of phrases breaks at a dot.
- **One ring on a list you are using.** A small blue pill stood beside the chosen values: the focus ring of
  the hidden typing field.
- **The family skill** has these rules, and a check for each fault found by eye.

### Fixed
- On a phone, figures stand two to a row, the first across both when the number is odd.
- A table longer than its panel ends half-way down a row, so it is plain there is more.
- The study's dates read 22 Jan 2013, not 2013-01-22.

## [v12.5.2] · 2026-12-26 — The market you left it on
### Changed
- **A refresh keeps the Signal Screen's universe and index.** It used to come back at the default. Unlike a
  date it stays until you change it. So does a visit to the Ranked Book. The app still opens on the Signal
  Screen.

## [v12.5.1] · 2026-12-25 — Where you left it
### Changed
- **A refresh keeps the Signal Screen's date**, and so does a visit to the Ranked Book. It lasts until the end
  of the day it was chosen on: tomorrow the app opens on tomorrow's date, not on an old one.

## [v12.5.0] · 2026-12-25 — the December look
### Changed
- **Turning an iPad leaves no blank.** A row of figures that did not fit left the page empty beside it. It now
  divides evenly and fills its row at any width: five as three and two, never one alone. After a turn the page
  also asks Safari to measure it again, for when Safari keeps the zoom of the way it was held.
- **Message boxes have no coloured bar**: a hairline, a faint tint and the title in its colour, in every kind
  of box.
- **Tables sort** by a press on a heading, on the unrounded figure; a second press turns the order round and a
  third gives the table's own back. The first column stays in view when a table scrolls sideways.
- **A refresh keeps the appearance.** It used to come back in Paper whatever had been chosen.
- **The three exports** stand together in one panel, named in words.

### Fixed
- A table's column headings have their full row (their top 8px were under the band above), and the chosen
  value in a select box stands in the middle (it was 4px high).
- The palest text, the status chips and the main button in Slate now reach the 4.5:1 that small text needs.
- A loss written with its currency sign, "-₹11,800", takes the proper minus in tables.

## [v12.4.0] · 2026-12-25 — bonuses and splits counted, and Yahoo's faults caught
A second audit, this time from using the app and checking its prices against NSE.

### The Ranked Book
- **A bonus or split is no longer a loss.** NSE's "previous close" is not adjusted for them (1,164 of 1,164 such days since
  2006). TRENT's 1:2 bonus on 4 Jun 2026 was read as −33% on a flat day, and larger splits lost the day altogether. The
  factor now comes from NSE's own daily list of corporate actions (`nse_eq.factors`), every night and in the app.
- **What was stored is put right**: 330 days of 288 stocks (`data/ranks/adjusted.parquet`, `scripts/fix_store_v12_4.py`; the
  stored sessions themselves are unchanged). TDPOWERSYS is held where RATNAVEER was; TRENT ranks 196th, not 297th.
- **The studies were run again** (`studies/v35_splits`, its protocol written first). The 20-name book: +16.3% a year over the
  equal-weight 500 in 2017–26, t 3.18 (was +16.4%, 3.13). The top 100: +7.0%, t 3.23. P +0.40% / +0.88% and L −0.25% /
  −0.65% over 10 / 21 sessions. No verdict changes, and every figure in the app and docs is the new one.
- The live record's three sessions were computed again before any had an outcome: the same 23 events.
- **Next rebalance** could show the rebalance just done when a month's last session was not its last day (29 Jan 2027).
- **Holdings** give the day each name was bought, not the month it was ranked, and names bought this month show their return.

### The Signal Screen
- **Yahoo's faults are caught before anything is read** (`bars.py`), and the screen says which prices it put right: days
  without a close (blank prices on every index on 25 Dec), misprints, sessions missing from NSE funds (18 and 21 Dec, filled
  from hourly prices) and steps of over 40% in an NSE share, such as VEDL's demerger (−65%), read as flat, as P and L were tested.
- **Names whose prices stopped are left out**, and named, instead of shown as today's.
- **"Session still open"** says when the latest bar has not closed, so a signal on it can still go.
- **The lists were cleaned**: tickers Yahoo no longer serves (17 of 56 on Global, 7 of 30 on Benchmark, more on others) were
  replaced or dropped.
- A large universe without enough events now reads "Too little data to confirm here", not "Too few names".

## [v12.3.0] · 2026-12-25 — the audit's faults, put right
The whole system was audited on 25 Dec 2026. These are its findings for Sanket, fixed.

### The Ranked Book's data and record
- **Funds are no longer ranked as stocks.** NSE lists exchange-traded funds in the same series as shares; about 22 of the
  "top 500" were gold, silver, cash and index funds. They are dropped as NSE's file is read, and left out of what was
  stored before (`data/ranks/funds.parquet`).
- **Weekend sessions count.** NSE trades on some weekends (Muhurat, Budget days, drills). Those days were never asked
  for, and their returns were lost: seven since May 2022, among them 1 Feb 2026, when the top 500 fell 2% on average.
- **Rows the store left out are back.** A stock that had just split, or just listed, when the store was built was too new
  to judge and was kept only as a count: NESTLEIND and COCHINSHIP were missing from the 500 through most of 2024, KMEW
  this month (`data/ranks/restored.parquet`). The app's store now gives the study's own ranking, name for name, in all
  36 months it can rank.
- **The record is re-run on corrected data** ([`studies/v34_clean_data`](studies/v34_clean_data/README.md); its rules
  were written down before any number). The 20-name book: **+16.4% a year over the equal-weight 500 on 2017–26
  (t 3.13)**, was +12.3% (t 2.20); on 2007–16 +5.1% (t 0.8), was +8.8%. Over all twenty years it is where it was:
  +10.8% a year, was +10.6%. Worst fall 36% (was 32%), 78% in 2008 (was 73%). The top 100: +6.7% (t 3.08).
- The book now holds MANINDS and SETL where it held AVALON and THANGAMAYL.
- P ▲ and L ▼ barely move: P +0.80% / +0.36% in 10 sessions, L −0.39% / −0.24%; L's second half is weak (t −1.8).
- R3 still does not pass (+1.3% a year over the shipped ranking, t 1.81; the bar is 2). Its shadow record starts on
  31 Dec 2026 against corrected months, and the three live-logged sessions were computed again before any outcome
  existed (`studies/v31_forward/PROTOCOL.md`, Amendment).
- **A failed download is no longer a holiday.** The nightly job stores nothing after a day NSE did not answer for, ends as
  failed so GitHub writes to the owner, and asks again the next night. It never runs twice at once, retries a push that
  another commit beat, and uses fixed versions of its packages.

### The Signal Screen
- **The page names the run it shows.** Changing the index or date without pressing RUN SCREEN put the new name over the
  old rows, in the header and in the exported files. It now keeps the run's own name and says the rail has moved on.
- **"Today's signals" are today's.** On a holiday, or before the open, the page shows the date of the session it read.
- "% Chng Since" runs to the latest price; it stopped about five days after the date.
- The notice for an incomplete run says how many names had no prices and how many could not be analysed.

### The Edge Study
- **A clear result is reported as one.** Every universe read UNDERPOWERED, even with a planted edge of 3% a trade, because
  a power test came before the result. The interval now decides, given at least 20 separate blocks of dates.
- **NSE names are charged 0.80% a round trip**, as in every NSE study here; it was 0.03%. Expect GROSS ONLY where the
  gross edge is smaller than that.
- The sample of a large universe is the same after every restart. Cash-like funds, whose tiny volatility made one tick
  read as 32σ, are not scored, and the interval covers the same dates as the mean beside it.

### Security and checks
- Certificates are verified on every request to NSE.
- The tests run on GitHub on every push (`.github/workflows/tests.yml`).

## [v12.2.1] · 2026-12-25 — the corner, lined up
### The corner, lined up
- The read card's corner lines up at tablet width. With the rail open on a tablet, the corner (the record
  chip, what to do, and why) wrapped under the signal to the left edge, right-aligned inside its own width:
  the chip sat centred over left-set prose. It now keeps to the right edge, as on a desktop. Desktop and phone
  are unchanged.
- Aarambh joins the family. The README's family table lists twelve applications, Aarambh among them: fair
  value for the NIFTY 50 PE, how unusual the gap is, and what that has been worth.

---

## [v12.2.0] · 2026-12-24 — the forward record
### What the live data may decide, written down first
- studies/v31_forward/PROTOCOL.md fixes two decisions before any forward number exists. **R3 or R0:** v29's
  119 months of 2017–26 pooled with the shadow's months, reviewed on the first NSE session of each February
  2028–2032; R3 switches in only at a Newey-West t of 2.5 (2.0 in 2032) with the shadow's own months ahead
  in the top 100 and not behind in the 20-name book, and is retired if it has not passed by 2032. **The live
  record of P ▲ and L ▼:** what a review may conclude, and that no rule changes because of it.
- The Shadow card shows the pooled R3 − R0 (today +0.8% a year, t 1.25 over 119 months), the next review
  and its bar.

### The live record of P ▲ and L ▼
- From 22 Dec 2026 the nightly refresh logs every P ▲ and L ▼ on the NSE top 500 (`forward.py`), computed
  by the screen's own engine on each stock's stored NSE bars from the 1,665 calendar days up to the session,
  the depth the screen fetches; it matches the same computation on the study data event for event. Each
  event's excess over the equal-weight 500 is filled in at 10 and 21 sessions as its window ends. One file
  per session, written once (`data/ranks/live/`); the growth guard treats it as append-only.
- System Data · Live Record shows the running means beside the tested ones, every event, and how it is
  read; a review's conclusion appears on the set's card.
- Measured while building it: L's bands are learned over every bar it is given, so L on the screen's depth
  agrees with the full-history L of the quoted record on about 88–90% of events (P on all).
  studies/v31_forward/out/window_pl.md.

### The store reaches back to May 2022
- The Ranked Book's store was extended back 385 sessions from NSE's archive (`ranks_store.prepend`,
  `studies/v31_forward/extend_store.py`): ~4.6 years, the screen's depth, kept by `KEEP_SESSIONS = 1160`.
  Every stock's count of history is unchanged: base's count before the store was checked against the
  archive for all 1,162 stocks held in full before any file was written. A one-off 18 MB in history.
- The book is unchanged: the same 20 holdings and weights, trades, latest ranking and records (live record
  equal to 1e-17). The longer history found 66 split stocks whose old ISIN had left the store; they are
  recorded, and both saved books now follow a held stock through a split (the R3 shadow's did not).
- Loading is faster despite the longer store (4.5 s against 4.8 s): split ids are folded in one pass.
- A second split found on the same session no longer stops the nightly job.

---

## [v12.1.6] · 2026-12-24 — a bar named by default
### A bar named by default
- The shared default hover names a bar lying down. A horizontal bar with no hover of its own was given the
  shared default, which formats the y value: on a bar lying down that is its name, so the hover printed "—"
  where the holding belonged (Samhita's Risk & Return Contribution read "— · −0.10%", fixed there in its own
  chart). The default now reads the figure from x and names the bar, "GOLDIETF: −0.28", so a chart added later
  without a hover cannot fall into it. Upright bars and hand-written hovers are unchanged.

---

## [v12.1.5] · 2026-12-24 — a bar hovers as itself
### A bar hovers as itself
- A bar lying down hovers as itself. A chart of horizontal bars took the shared x hover, which is headed by
  the x value: on a bar lying down that is its own length, so a hover read "7.237" over "Agriculture: 7.2%".
  Such a chart now hovers one bar, named. A series named beside its hover reads "Read: −20", as every other
  line does, not Plotly's "Read : −20". Both rules sit in the shared chart helpers.

---

## [v12.1.4] · 2026-12-23 — hovers in the family's hand
### Hovers in the family's hand
- A chart's hover reads as the family writes. A date in a hover read as Plotly writes it, "Aug 11, 2026"; it
  now reads "11 Aug 2026", "Mar 2026" for a monthly series, with the time for an intraday one, on every chart
  whose axis does not name its own format. A value that rounds to zero no longer carries a sign: "−0.00" and
  "+0.0%" read "0.00" and "0.0%", as in the family's tables. A value in the default hover keeps its thousands
  separator, "13,294.10" as on its axis, not "13294.10". The rules sit in the shared chart helpers, so every
  chart passes through them; they come from Vaaydo 7.5.1's Health chart. The Ranks view's own percentages and
  multiples take the same zero rule.

---

## [v12.1.3] · 2026-12-22 — the app opens on the Signal Screen

### Changed
- **The Signal Screen is the default mode** and comes first in the rail's Mode list; the Ranked Book is the
  second choice. Nothing else moved: the Ranked Book loads when picked, and its nightly data is unchanged.

## [v12.1.2] · 2026-12-22 — the signal records read at the screen's own hold

### Changed
- **P ▲ and L ▼ quote their record over the 10-session hold the tables count**, then over 21 sessions. They
  quoted only 21 sessions while the Hold column, the Edge Study and the "entry is the next open; the hold is
  10 bars" line all read 10. From `studies/v27_set_records`: P +0.75% / +0.35% (t 4.0 / 2.6), L −0.45% / −0.29%
  (t −3.2 / −2.4) over 10 sessions, 2007–16 / 2017–26; the 21-session figures are unchanged.
- **"About one round trip's cost" now names the cost.** It meant the Ranked Book's 0.80% a round trip, which
  the 21-session edge about covers and the 10-session edge does not, in either decade. The text now says so.
- **P says a single signal is close to a coin flip.** About half its signals beat the market, the median by
  −0.12% over 10 sessions (`studies/v26_pick`). The Signal Reference adds v26's finding: strong-trend names
  with top-fifth momentum did better, but as well on days with no P, so that edge belongs to the Ranked Book.

Where: the set cards and tooltips on the Signals tab, the landing's engine cards, System Data's glossary and
Signal Reference, `engine.SET_RECORD`, the engine and ledger docstrings, README, GUIDE and ARCHITECTURE. No
rule, column or signal changed.

## [v12.1.1] · 2026-12-22
### The Ranked Book's data stops growing the repository
- The bundle was one parquet file the nightly refresh rewrote, so every nightly commit added a full copy to git's
  history: 16 copies, 200 MB, in its first three weeks, on course for about 4 GB a year. It now lives in an
  append-only store (`ranks_store`, `data/ranks/sessions/`): one file per session, written once and never changed,
  so a night adds only that session (~50-70 KB). Thin stocks are kept as a count of their returns, so every stock's
  "252 sessions of history" stays exact; small ledgers carry name changes, splits found (so a split stock stays one
  stock after its old ISIN's rows leave the window), and the months that leave the three-year window.
- **A guard on the nightly commit** (`scripts/check_bundle_growth.py`, in the workflow before `git commit`): it refuses
  a commit that rewrites a stored file, rewrites any other file over 512 KB, or adds more than 3 MB. A change that
  would bring the growth back fails the job instead of landing.
- Checked against the old pipeline: the 18 Dec bundle moved into the store and refreshed to 21 Dec gives the same top
  500, ranks and scores at every month-end shown, the same monthly record (to 1e-17), the same holdings and the same
  trades; dropping eight months from the window leaves every stock's count of history and the latest rankings
  unchanged. 18 tests pass, 7 of them new.
- The repository's history was rewritten once to remove the old bundle's copies (`data/ranks/panel.parquet` in every
  past commit; nothing else changed). A clone made before it needs `git fetch` and `git reset --hard origin/main`;
  past commits no longer carry that file, so checking one out does not run the Ranked Book.

---

## [v12.1.0] · 2026-12-22
### The R3 shadow: a second ranking, recorded out of sample
- v29 tested ranking the NSE top 500 on momentum 6-1, residual momentum and Sanket's trend tape together (R3). It
  was better than the shipped ranking in every period and both books, but on 2017-26 only by +0.8% a year in the top
  100 (t 1.25), short of the bar (t 2.0), so the book stays on its ranking. R3's rule was fixed on 21 Dec 2026, which
  makes every month from here one it has not seen.
- **The nightly refresh now records it** (`ranks.update_shadow`). At each month-end from 31 Dec 2026 it reads the tape
  of the top 500 from the bundle, ranks on R3, and appends each completed month of R3's top 100 and 20-name book,
  beside the shipped ones, to `data/ranks/shadow_record.parquet`. R3's 20-name book starts from the shipped book's
  holdings. **Record · Shadow · R3** shows it; its first month completes on the first session of Feb 2027. Nothing
  the book trades changes.
- The bundle now carries each session's open, high and low (as whole basis points from the close: +4 MB), which the
  tape's risk reads; `nse_eq` returns them, and the bundle's 760 sessions were backfilled from NSE's archive.
  Checked before recording: the tape read from the bundle's three-year window matches the full-history tape the study
  used (median difference 0.0003; the same R3 top 100 and top 20 at the Nov 2026 month-end), and over 59 month-ends
  since 2012 a three-year window changes R3's top 100 by one name in 3 of them.
- The guide and the architecture note now give the 20-name book's record as rebuilt in v12.0.11 (+12.3% a year,
  t 2.20); they still read +12.6%.

---

## [v12.0.12] · 2026-12-21
### The screen's record, from its own engine
- The Signal Screen's P ▲ and L ▼ records are re-measured (`studies/v27_set_records`) with Sanket's own
  `engine.add_features`, the code that fires them on the screen, on the rebuilt NSE data with split stocks joined.
  They were v23's figures, measured with the Indicator terminal's port of the engine on data where a split stock
  restarted with no history. Run on that old data, Sanket's engine reproduces v23 to within a few hundredths, so the
  two engines agree; the new figures differ only by the joined histories.
- **P ▲ beats the equal-weight NSE top 500 by +1.38% (2007-16, t 3.9) and +0.84% (2017-26, t 3.4)** over the next
  21 sessions (was +1.35% / +0.88%). **L ▼ trails it by −1.09% (t −4.4) and −0.69% (t −3.5)** (was −1.21% / −0.74%).
  The landing cards, set notes, glossary, README and guides show these. No rule changed.

---

## [v12.0.11] · 2026-12-21
### A split stock keeps its history
- The Ranked Book follows a stock through a face-value split. NSE gives a stock a new ISIN when it splits, and the
  book's data, keyed by ISIN, then started it again with no history: it could not rank for a year (252 sessions to
  enter the top 500, 200 for its residual momentum). MCX had been unranked since its split in Jan 2026, and 69 stocks
  in the book's three-year window had restarted this way, BAJFINANCE, KOTAKBANK, SHRIRAMFIN, PERSISTENT, COFORGE and
  NAUKRI among them. Where the same symbol moves to a new ISIN within 10 sessions of the old one's last, the two are
  now one stock (`ranks.join_splits`): in the app on every load, in the nightly bundle, and in the 20-name book's
  holdings. The split day's own return is still missing (NSE's previous close on the new ISIN is the unadjusted
  price, read as a move beyond ±40%), as before.
- **The record is rebuilt with splits joined**, from NSE's archive 2006-26 through the study's own code (v15's
  `bundle.py`, v16's `practical.py`): the 20-name book earns **+12.3% a year over the equal-weight 500 on 2017-26
  (t 2.20)**, was +12.6% (t 2.46), 8 of 11 years up (was 9), still positive in 2017-21 and 2022-26; 2007-16 reads +8.8% (was +12.0%). The broad
  top-fifth book reads +6.5% (t 2.80), was +6.4% (t 2.75). The figures the app shows are these. The book's holdings after Oct 2026 change by two names (MCX
  and TDPOWERSYS for RATNAVEER and SKYGOLD); this December's trades bring it back to the same names.
- One caveat, recorded in `studies/v16_practical`: with splits joined, v16's rule for choosing the book's size on
  2007-16 picks 30 names, not 20, and that book would not have passed on 2017-26. The 20-name book still passes its
  own bar; the choice of it had help from the missing histories.

---

## [v12.0.10] · 2026-12-16
### Whole words on a button
- A button keeps its words whole. A button's label broke anywhere once its column was narrower than one of its
  words, so a squeezed row could read "REFRES / H", "POSITI / ONS" or "BANKNI / FTY". A label now breaks only between
  words; a column holding a button may still shrink, but never below that button's longest word, and when a
  word cannot fit, the row wraps instead of squeezing it. The rule sits in the family's shared block, measured
  under every app's theme at 320, 390, 834 and 1024px in Paper and Slate.

---

## [v12.0.9] · 2026-12-16
### Checkbox on the line
- A checkbox's box sits level with its option. Streamlit sets the box 4px under the top of its label, which
  centres a 16px box on a 24px line; the family's options are 12px type on an 18px line, so the box hung 3.5px
  below its text and below the option's (?) mark. It now sits on the centre of the option's first line, 1px
  down, worked out from the option's type size, with the option's line height set to match; a toggle's track
  moves the same way, and an option that wraps keeps its box on the first line.

---

## [v12.0.8] · 2026-12-15
### Legends under the chart
- Legends stay under the chart on a phone. A legend was placed a fixed distance under the axis, in a 58px
  strip that holds one row. When it wrapped to two or three rows (a phone, and above all a phone turned to
  landscape) Plotly pulled it back inside the figure, over the lowest pane and its dates, and after a turn it
  kept the room it had made at the old width. It now stands on the figure's bottom edge, and Plotly keeps room
  for every row it is drawn with, at every width and after every turn: one row sits where it did, just under
  the dates; more rows take their height from the plot.
- No room kept for an x title that is not there. Every chart without an x title was given an empty one, and
  Plotly keeps about 40px under the axis for any title but its own default, an empty one too. That room is
  gone: a chart ends under its dates as its margin says, and a legend sits just under them.

---

## [v12.0.7] · 2026-12-15
### One input set across the family
- Each app styled only the inputs it used, and any other input fell to Streamlit's static dark base: a
  near-black slab on Paper (a date picker in four apps, a multi-select in eight, a number's − and + in eight,
  a notes box in nine). The inputs an app did style disagreed between apps: white or grey fills (Vyāpti's As
  of was grey under a white Judge against), 34 to 40px tall, values at 11, 12 or 16px. The shared block now
  carries one set for every app, used yet or not. A field is one bordered box, white on Paper and the recessed
  well on Slate, 40px tall, its value in the data face at 11px, the accent on focus; a number's − and + sit
  inside its box; a multi-select's values are quiet chips; the calendar is painted from tokens; a checkbox or
  toggle names its option in the reading face, with no square behind its (?). The set sits in a cascade layer,
  so no app's own field rule repaints a field, and Paper's white is a new `--well` token in LIGHT_TOKENS. In
  Sanket the rail's dropdowns and date box are white (they were grey) and the date box is 40px (34px).

---

## [v12.0.6] · 2026-12-15
### The help mark at the label's scale
- Streamlit draws the (?) that a `help=` puts beside a control's label at 16px: a 13px ring beside the
  family's 9-10px uppercase labels, more than twice their capitals and the largest thing in a rail of quiet
  labels (Vyāpti's Judge against and As of showed it). It is drawn at 12px, the size of the family's own (?)
  on a metric card, centred on the label's line.

---

## [v12.0.5] · 2026-12-14
### Alerts in the family's type and colours
- Streamlit's alerts (an error, a warning, a note, a success) were given the family's type on their box, sans
  at the small size, but the message inside is Streamlit markdown, and its wrapper sets Streamlit's own 16px
  Source Sans between the box and the text, so every message read in Streamlit's type, off the scale. The
  message now takes the box's type.
- The rules that colour an alert by kind keyed on a `kind` attribute Streamlit does not set (it marks the kind
  on an inner element), so none of them matched: every alert wore the same neutral edge and fill, and an error
  read like a success. They key on the inner mark now: an error takes the short colour, a warning the caution
  colour, a note the system colour, a success the long colour.

---

## [v12.0.4] · 2026-12-08
### Zero reads as zero
- A table coloured a signed cell by its unrounded value: +0.004 printed as 0.00 took the gain colour, and a
  column of zeros could read as a split between gains and losses (Pragyam's Style Attribution showed one). A
  cell that shows zero now takes no colour and no sign ("−0.00" is "0.00", "+0.0%" is "0.0%"): in the shared
  table, and in the signal and watchlist tables, whose sign colour is neutral for a value that prints as 0.00.

---

## [v12.0.3] · 2026-12-04
### Every number signed with a minus
- **Every signed number carries the typographic minus** (−0.97, not -0.97), as the family writes them. It
  is applied where numbers reach the screen rather than at each f-string that makes one: Streamlit's
  markdown (`ui.theme.typographic_minus`, installed once; HTML-aware: only text and title tooltips change,
  never a style or script, never a hyphen after a digit or letter, so dates and tickers keep theirs)
  and the chart panel (hover values, bar and heatmap text, legend names, annotations; a hover field
  Plotly would print with a hyphen is formatted in Python instead). Tables have had it since 12.0.1.

---

## [v12.0.2] · 2026-12-01
### A panel title keeps its words
- A short title beside a long context shrank with it, so on a phone and an
  iPad the title broke mid-phrase (Sanket's *Sell · 3* read *Sell* above *· 3*; here and in Samhita, Swing and
  Arthagati too) while the context took the row. The title keeps its natural width; the context fills the rest of
  the row, or drops under the title when too little room is left. An empty right-hand slot no longer wraps onto a
  row of its own, which added 16px of empty band under the header. The shared fidelity block, in every member.

---

## [v12.0.1] · 2026-11-30
### The family's fidelity, on the new two-mode Sanket
- **A tab stays open.** Searching the Universe, switching the Record between the book and the top 100,
  or pasting your holdings reopened the page on its first tab. Two causes: `st.tabs` keeps no state on
  the server, and an entrance-animation style that appeared only from the second run shifted every
  element below it, so the tab bars were rebuilt. The slot is now written on every run, and each
  in-tab control names its tab for the rerun it starts. The exports download without a rerun.
- **The Ranked Book loads on the progress card**, not a spinner: Phase 1 of 4 Data Acquisition (the
  record, then each NSE session since the bundle), Ranking, The Book. The build is a console run like
  the screen's (inputs, timed phases, the data and the month ranked), on the first open of the hour as
  well as on **Refresh book**; every other open is served the hour's book at once.
- **The signal screen's landing has the family's three segments**: Engines, **Inputs & Scope**
  (universes, the history each run reads, the Edge Study's ~15 years) and Run Outputs, three cards
  laid out three across.
- **Signed numbers carry the typographic minus** in the signal and watchlist tables and their tooltips,
  the set board, and System Data's frame and Edge Study tables (−1.21%, not -1.21%). The shared table's
  cell formatter writes it for raw numbers and for signed figures inside text; dates and tickers keep
  their hyphens.
- **The Record charts' hovers** carry the month once, in the header, and each line its value with its
  unit (*The book · ×5.57*, *Cumulative excess · −4.7%*); they had repeated the date on every line.
- **The holdings box is a token well on Paper**; it was the native near-black field on a white page.
- The shared fidelity block is the family's again (it had drifted on the Run Outputs grid).

---

## [v12.0.0] · 2026-11-30
### Two modes, both measured: the Ranked Book and the Signal Screen
- **Sanket opens on the Ranked Book**, the one rule with a confirmed edge (the 20-name NSE momentum book,
  +12.6% a year over the equal-weight 500 on 2017–26). The rail leads with the mode; on a phone the rail
  starts closed, so the month's trades are the first thing on screen.
- **The Signal Screen** (was Single Date) shows only the two sets that held up — P ▲ pull-back and L ▼
  lagging — in three tabs: **Signals** (the board, then every event with its set, the trend tape, the
  column, the move since it fired, the hold and the entry read), **Watchlist** (names armed for either)
  and **System Data** (the full frame, exports with a Legend sheet, the reference, the Edge Study).
- **Removed, measured without an edge:** the Historical Range, Correlation Analysis and Pulse Narrative
  modes; the Grid and Signal Strength tabs; and the whole Pragati layer behind them — conviction × value,
  the trace and its tapes, the 3 × 3 grid, the stretch ranking, the macro drivers, the intraday ladder,
  the order-flow columns and the regime engine (`pragati.py`, `samanvaya.py`, `cvgrid.py`, `intraday.py`,
  `charts.py`). The Weekly timeframe goes too: P and L were measured on daily bars only.
- **The engine is the ledger alone** (`engine.py`, rewritten): a screen fetches daily OHLC and nothing
  else, so a run is faster, and the Edge Study measures exactly what the screen fires. The order is an
  event first on its side, then the trend tape. Engine signature `prg10`, so the study re-measures.
- **Plainer words on screen:** the status pill says *too few names to confirm here* or *not confirmed
  here* instead of *no set confirmed*; the book's header says when it trades (*the next session's close*).
- **One name for each thing, everywhere** (an audit of every label): *the NSE top 500* / *the top 500*
  (never "the 500", "NSE 500" — easily read as the Nifty 500 index — or "U500"); *the book* for the 20
  names; *the top 100* for the broad rule (the tab was *Top fifth · 100*); *P ▲ · Pull-back* and
  *L ▼ · Lagging* (the event tabs are *Pull-backs* and *Laggards*, the watch groups *Ready for P / L*).
- **The Top 100 tab is the rule behind the book, for reference** — its trade instructions and Buy/Sell
  labels are gone (it reads *In / Out* and *New / Stays*), so there is one book to trade. The Universe tab
  marks each name's place in the top 100 and **in the book** (it used to mark the top 100 as "Held").
- **Cleaner chrome:** the rail's *The Rule* panel is gone (the rule is on the page it governs); Streamlit's
  *Deploy* button is hidden; the event table's set is one badge (▲ P / ▼ L) instead of two slots of which
  one could never light; the book's figures read *Edge 2017–26* and *Book 2017–26*, so the cards line up;
  the reference cards read across (P, L, then the Edge Study and what was retired); on a phone the
  command bar's figures sit in a clean two-column grid.
- `sanket.py` went from ~6,500 lines to ~3,000.

---

## [v11.0.0] · 2026-11-30
### Only the signals that work: P ▲ pull-back and L ▼ lagging
- **Two sets replace three.** Measured on the NSE's 500 most liquid stocks, daily, 2007–2026, against the
  equal-weight market over the next 21 sessions (`studies/v20_bottoms`, `studies/v23_signals`), only two events
  held up in both decades:
  - **P ▲ · pull-back in a strong trend** (new): the trend tape at 1 or more while the surprise column crosses
    below zero. +1.35% (2007–16, t 3.8) and +0.88% (2017–26, t 3.7). About one round trip's cost over a month:
    context, not a trade. The same mark Anumaan draws from v2.8.
  - **L ▼ · lagging** (v10's set C ▼, unchanged): the column flips down below the midline, risk calm and not
    rising, the ladder and the trend down. −1.21% (t −4.5) and −0.74% (t −3.6) against the market, but the names
    roughly held their price: it marks a name lagging its peers, not one about to fall.
- **Retired, measured without an edge:** set A (entering a proven state — on the NSE top 500 it never fired before
  2017; 33 signals since, t 1.2), set B on both sides (no edge in either decade) and set C ▲ (weaker than P in
  both). Sanket's own v10 and v13 studies had already found no tradeable edge in A, B or C against peers.
- **Every screen follows.** The signal board has two cards, each with its measured record; the event tables
  light P or L; the Watchlist lists names armed for P (a strong trend, the column at or above zero: ~10% fire on
  the next bar, ~57% within 10) and for L (~24%, ~62%); the State column reads ▲ P / ▼ L / READY / WAITING; the
  Historical Range, the Edge Study (two slices), the exports and the Signal Reference read P and L.
- **The Edge Study re-measures.** The engine signature is `prg9`, so no measurement of the old sets is served as
  one of the new.

---

## [v10.6.0] · 2026-11-30
### A book a person can run: 20 names, about 4 trades a month
- **The Ranked Book's first tab is a 20-name book.** Holding the whole top fifth (~100 names, ~25 swaps a
  month) is not a book most people can run. The new book holds 20; each month it sells only the names ranked
  worse than 100 and buys the best-ranked names not held with the proceeds, leaving the rest alone (winners
  are not trimmed). About 4 sells and 4 buys a month; a name is held about five months.
- **Tested before shipped** (`studies/v16_practical`, protocol committed first): twelve variants (10–30 names,
  three hold bands) chosen on 2007–2016 by the t of their net excess; the chosen one then checked once on
  2017–2026: **+12.6% a year over the equal-weight NSE 500 after 0.80% round-trip costs, t = 2.46**, positive in
  both halves (only +3.8% in 2022–26), the book +27.2% a year against +13.4%. Its own worst fall: 32% in
  2017–26, 73% in 2008. A second look, not a pristine holdout: 2017–26 is where the broad book passed.
- **The live book is the study's book, carried on.** The study's holdings after its last complete month ship
  in `data/ranks/book20_state.parquet`; `ranks.roll_book` applies the rule at every month-end since. Tonight
  (ranked 30 Nov 2026): sell 3, buy 3, keep 17.
- **Your own holdings.** Paste the symbols you hold: the same rule says which to sell and what to buy to get
  back to 20. Kept in the page's address, so a bookmark remembers them.
- The broad top-fifth book stays, as its own tab; the Record tab switches between the two.

---

## [v10.5.1] · 2026-11-30
### The book is ready on the day it is traded
- **A month ends when the calendar says so.** The newest month's last session counted as a month-end only once
  a session of the next month was in the data, so on the day the book is traded (the first session of the
  month) the page still showed last month's book and the new one only as "if the month ended today". A month
  now also ends once a later month has begun, or once its last weekday's close is in: on 30 Nov 2026, after the
  close, the December book is the book.
- **A book not yet bought reads as the trade.** The command bar says *held since: next session*; the Book tab
  shows a *To trade* card (buy, sell, keep) and marks names *Buy* / *Keep*; the Rebalance tab heads its lists
  *To trade at the next session's close · Buy / Sell* and drops the "if the month ended today" preview, the
  month having ended; the next rebalance is the following month's end.
- **How to trade it**, on the Rebalance tab: once a month, the whole book, equal weight, no stops or mid-month
  trades, and the capital whole shares need (about ₹10 lakh for 97 of 100 names within a quarter of equal weight).

---

## [v10.5.0] · 2026-11-30
### The Ranked Book: a screener with a confirmed edge
- **A new mode, Ranked Book.** Every month, on its last session: the NSE's 500 most liquid stocks
  (at least 252 sessions of history, a close of at least ₹20, ranked by median traded value over
  126 sessions), each ranked by the average of its **momentum 6-1** rank and its **residual
  momentum** rank (its daily returns net of beta × the equal-weight 500, 252 to 21 sessions ago,
  over their spread); the book is the **top fifth**, equal weight, bought at the next session's
  close and held to the next month-end's. Four tabs: **Book** (the names held, since entry against
  the 500), **Rebalance** (what entered and left, and what would change if the month ended today),
  **Universe** (all 500 ranked today, searchable), **Record** (every month since 2007).
- **Why this rule.** Built from scratch in `studies/v15_ranks`, after v10–v14 found that no event
  Sanket fires, nor VAAYDO's option positioning, picks names that beat their peers by enough to act
  on. Every NSE stock on every session since 2006 from NSE's own archive (survivorship-free); ten
  documented characteristics and the protocol fixed before the data was in; the rule chosen on
  2007–2016 (+5.8% a year, t = 1.37) and confirmed on 2017–2026, sealed until then: **+6.4% a year
  over the equal-weight 500 after 0.80% round-trip costs, t = 2.75**, the one test of twelve to
  pass. Flat in 2024–26; a ~29% loss to the universe in 2009's crash rebound.
- **Its data is NSE's, not yfinance's.** `data/ranks` ships 760 sessions of every stock that could
  enter the 500, with each one's count of returns before them so the history rule stays exact; a
  nightly workflow appends each session; the page fetches any session NSE published since.
  `ranks.py` on the 2006–2026 panel reproduces the study (design +5.84%, t = 1.37; confirmation
  +6.40%, t = 2.76), and on the bundle holds the identical book for every month it shows.
- **The rail follows the mode.** In the Ranked Book the timeframe and universe pickers step aside
  (the rule reads the NSE 500 on daily closes) and come back as they were left; the run button
  refreshes the book; the rail states the rule and its record in place of the Edge Study.

---

## [v10.4.12] · 2026-11-30
### A table's header on its panel
- **A table's header sits on its panel's header band.** The table iframe began with 2px of top padding, a
  guard from before the panel header drew its own rule; it showed the panel's surface as a white strip
  between the grey header band and the grey column-header row of every table (plain on a phone: Vyāpti's
  Daily Breadth). The padding is gone from table_shell_css, so Sanket's bespoke tables lose it too; the band's rule is the one line between them.

---

## [v10.4.11] · 2026-11-25
### Text keeps its size on an iPhone
- **Text keeps its size on an iPhone.** iOS Safari enlarges the text of a block it judges too wide to read
  ("text autosizing"): a table that scrolls sideways with long lines in it was drawn with its prose
  columns, and their headers, at twice the size of the rest (found on Nivesa's Audit Trail). The page and
  every table's own iframe now keep the type scale as written (the shared fidelity block, and table_shell_css, which every table's iframe uses).

---

## [v10.4.10] · 2026-11-24
### The help icon, in step
- **The family's fidelity block, in step.** It gains the rule that makes a help icon's (?) follow its colour:
  Streamlit strokes the ring near-white at 60% whatever colour it is given, which all but hid it on Paper in
  Vyāpti, Pragyam, Arthagati, Nivesa and Anumaan. No widget here shows a help icon today; the block stays
  identical in every member, so the next one reads.

---

## [v10.4.9] · 2026-11-20
### One box per tooltip
- **A tooltip is one box, in the family's note type.** Every `help=` tip, the rail's refresh hint
  among them, drew a box inside a box: the tooltip rule styled the tip and the wrapper Streamlit
  nests in it alike, so it had two borders, two shadows and its padding twice. Its words kept
  Streamlit's own markdown type (Source Sans, 14px), so a two-sentence hint stood 250px tall in a
  narrow column. The wrapper is plain again and the words take the 10px mono note tier the rule
  always asked for: the same hint is one box, about half as tall, with every line inside it.

---

## [v10.4.8] · 2026-11-19
### The rail holds controls
- **The rail holds controls only.** The Engine readout under the controls is gone (each set's
  verdict, the hold and the cost). Every member's rail reads identity, controls, appearance, and
  VAAYDO's never had one; where a readout stood, each app showed a different kind of fact, and
  each pushed the appearance switch further down. Nothing is lost: the verdicts are on the set
  board, the hold and the cost in its context and in System Data's definitions.
- **The appearance switch sits at the foot on every screen.** Streamlit ends the rail with 96px of
  padding, so the switch "pinned to the foot" floated well above it on every screen, and on a rail
  taller than the screen it sat below the fold. The rail now ends 16px under the switch (plus a
  phone's home-bar inset), and the switch is pinned: where the rail scrolls, it stays at the foot
  on the rail's own ground and the controls pass behind it. A rail that carries the page list pins
  it on a desktop at least 820px tall; on a smaller screen it is the rail's last item, 16px from
  its end, so a long page list never leaves it half-hidden over the controls.

---

## [v10.4.7] · 2026-11-19
### The landing page in three segments
- **The landing page reads as Arthagati's.** Below the masthead and the claim, three segments in
  one order: **Engines** (the three parts of the system, each a plain paragraph on what it does
  and why it matters, then three short facts), **Inputs & Scope** (what it can be pointed at and
  the history behind it) and **Run Outputs** (the four views a run puts on screen, one per tab).
  It ran Coverage, System, What a Run Returns: scope before the system it bounds. Each section now
  opens with one sentence saying what it holds.
- **Plain words.** The copy says what each part does and why it matters, without the internal
  shorthand it carried ("who controls, 1m → W", "3 × 3 · Buy → Exit", "block bootstrap", four-row
  fact lists). A method's name stays only where it helps the reader.
- **One height, one row.** The three panels are one grid, so they stand at one height with their
  facts on one baseline (as Streamlit containers each sized to its own copy, the longest panel
  stood taller); the four output cards sit in one row, then two by two, then one per row on a
  phone (they wrapped three and one, the fourth alone on its row).

---

## [v10.4.6] · 2026-11-18
### The family console
- **One console, shared by the family.** `logger.py` is now the family console, the same file
  in all nine apps, as the fidelity block of `theme.css` is for the page. Seven consoles had grown
  from one design (five copies of the same module, two more embedded in Samhita and Swing) and
  drifted: rules 60 and 70 wide, phases written three ways, timers rounded to whole seconds
  ("[0s]"), colour codes written into captured logs, a second run id printed under the first.
- **One grammar.** The product's banner once per process; a run's masthead (title, version, one
  run id, its start); its inputs in a labelled block; numbered phases with their time; numbered
  steps that close with what they produced and how long they took; labels in one column, long
  values wrapping under it at 72 columns; ✓ ⚠ ✗ ℹ in their colours; result cards; and a closing
  line, RUN COMPLETE or RUN FAILED, with the run's time and its warning and error counts.
- **Library output joins the run.** yfinance's HTTP errors (`HTTP Error 401: Unauthorized{"finance":
  …}`), its "possibly delisted" notices and Python warnings (a pandas RuntimeWarning with its full
  site-packages path) printed raw into the middle of a run. Each now arrives as one dimmed ⚠ line
  naming its source, once per run, counted as a warning.
- **Colour only on a terminal**, so a captured log is plain text (`NO_COLOR` / `FORCE_COLOR` honoured).
- The run opens before the edge study it starts with (the study's phase printed above the run's
  header), with one masthead in every mode; correlation analysis reports errors as errors (they
  were "Error: …" items) and closes with a summary.
- The per-instrument lines are a table under column heads; "snapped 2026-11-19 → bar 2026-11-18"
  is one line for every instrument it applies to, not one each; the banner prints once per
  process (it printed once per browser session); the 160-character edge-study cache key is gone.

---

## [v10.4.5] · 2026-11-18
### The progress bar never runs backwards; numbers written as text read as numbers
- **One bar, forward only.** When the edge study measured and failed, the bar ran to about 30%
  and then restarted at 15%: the screen's share of the bar was decided by whether a study came
  back, not by whether one was measured on this click, so a failed (or re-measured stale) study
  handed the screen the whole bar again. The split is now decided before the study runs; when it
  measures, it owns the head of the bar whether it succeeds or not, and the screen fills the rest.
- **"Fetching Intraday Ladder" is a Data Acquisition step.** The phase table did not know it, so
  the card fell back to a guess from the percentage and showed "Phase 1 of 4 · Edge Study"
  between two Data Acquisition steps.
- **Numbers written as text read as numbers.** A table column whose numbers arrive already
  formatted ("1,901.70", "+3.4%", "₹25,575", "12.4×", "1,625.48 (−14.5%)") was read by its type,
  text, so it sat left-aligned in the tertiary ink like a column of labels, beside the right-aligned
  numbers of the same table. A column whose every value is a written number (a dash for a missing
  one allowed) is now a numeric column: right-aligned, tabular, in the primary ink, and one the
  table colours by sign takes its colour from the written sign. The label column stays a label,
  whatever it holds. Brought from VAAYDO, where it was built.

---

## [v10.4.4] · 2026-11-18
### Paper first, as the family
- **Paper is the first-run appearance**, as in every member of the family (Tattva, Nishkarsh,
  Nivesa, Pragyam, Arthagati, Samhita, Swing, VAAYDO); the switch reads PAPER · SLATE. Sanket
  was the one member that opened in Slate. A choice once made is kept for the session, as
  before. `.streamlit/config.toml` keeps the dark base, as in Tattva: the stylesheet is built
  Slate-first and Paper's tokens reclaim Streamlit's native widgets (the date picker included)
  on the first load.

---

## [v10.4.3] · 2026-11-18
### The appearance switch reaches the rail's foot
- **The appearance switch reaches the rail's foot.** The rail is meant to read identity →
  controls → settings, with the Slate / Paper switch pinned to its foot. It stayed under the last
  control instead in every app whose rail is shorter than the window: the rail's content column
  was only as tall as its content, so there was nothing to push against, and Streamlit 1.52 wraps
  a keyed container in a layout wrapper, so the pin sat on the inner block rather than on the
  column's item. The column now fills the rail and the wrapper takes the pin; a rail taller than
  the window scrolls as before. Found while bringing VAAYDO into the family.

---

## [v10.4.2] · 2026-11-17
### Tooltips print rounded numbers
- **Chart tooltips print rounded numbers.** Plotly.js 3.1, which Streamlit bundles, rejects a
  number format that pairs the sign flag with a fixed precision (`%{y:+.2f}`) and prints the raw
  float in its place: a tooltip read "Consensus : 0.2295574715461816 · NEUTRAL". Plain formats
  (`.2f`) were never affected, so the leak sat only in the signed readings. Every chart now passes
  through `fix_hover_formats` on its way to the page, which formats each signed value in Python
  and hands Plotly the finished string; a unified tooltip's header (the axis value) is rounded the
  same way. Measured by sweeping the pointer across every chart on every page.

---

## [v10.4.1] · 2026-11-16
### The cursor shows on Paper
- **The cursor and typed search text are visible on Paper.** Streamlit's base theme is the dark
  one, and its inputs carried that theme's near-white text colour into two places the theme never
  named: the blinking cursor in every text, number and date field, and the characters typed into
  a dropdown to filter it. On Paper's white fields both measured 1.2:1, all but invisible. Both
  now take the page's ink: 16.3:1 on the rail's Paper fields, unchanged on Slate. A dropdown
  keeps its hidden cursor; the letters you type are their own feedback.

---

## [v10.4.0] · 2026-11-16
### The Edge Study scores against peers; v10.3's set changes rolled back

- **Why.** The v13 study (`studies/v13_lab`) re-scored every event on four datasets three ways. The
  Edge Study's drift-free score subtracts each name's OWN trailing average return, so a name in a
  downtrend (negative trailing average) scores an ordinary future as a gain. Under a raw score and a
  peer-relative score the "counter-trend works" gradient vanished, and with it the edge behind
  v10.3:
  - D ▲ against peers: −0.031 / −0.023 / −0.009 / 0.000 (research daily / hourly, fresh daily /
    hourly). Its raw gains sit on days when many names fire together — broad rebounds after
    selloffs — and failed in the last two years.
  - The reversed C was about zero against peers, and the original C was marginally better on the
    fresh data.
- **The Edge Study now scores against same-day peers.** Each event's return has the same-day mean of
  the OTHER names on screen subtracted (leave-one-out, at least 5), scaled by the name's own trailing
  σ. The drift-free reading is still measured and shown as a **Drift-free** column; a universe with
  fewer than six names falls back to it. `EdgeStudy.score_basis`, `results_drift`, `get_drift`;
  `edge.PEER_MIN`. Cache key `prg7` → `prg8`.
- **Rolled back to v10.2.15's sets** (`ledger.py`, `engine.py`, `edge.py`, `sanket.py`, `ui/theme.css`
  restored exactly, then the scoring added): set C is again B with the trend agreeing; set D is
  removed; the per-set power rule (`SLICE_EFFECT`), whose numbers came from the drift-free score, is
  withdrawn. Every v10.2.x screen and copy change stays.
- `studies/v11_lab` and `studies/v12_sets` carry correction notes pointing to `studies/v13_lab`.

---

## [v10.3.1] · 2026-11-16
### Power judged per set

- **UNDERPOWERED now means "this test cannot resolve the edge this set has shown"**, per Edge
  Study slice (`engine.SLICE_EFFECT`, `engine.effect_for`): **0.10σ for D ▲** (the lower bound of its
  confirmed interval), **0.08σ for C ▲ / C ▼** (fresh and research measurements, rounded down),
  **0.036σ for A and B** (no out-of-sample edge; the old ceiling stands). Until now every slice was
  held to 0.036σ, so C and D read UNDERPOWERED on any normal-sized universe however clearly they
  measured. The verdict's detail names the slice's own number.
- The cost gate is unchanged (`LARGEST_KNOWN_EFFECT`): it asks whether costs are survivable, not
  whether a set has an edge.
- Studies already measured keep their numbers; only the verdict label is recomputed, so no
  re-measurement is needed and the cache key stays `prg7`.

---

## [v10.3.0] · 2026-11-16
### Set C reversed; set D added

- **Set C now trades against the trend.** C was B with the trend tape agreeing (T ≥ 0 for ▲,
  T < 0 for ▼). It is now B with the trend tape in its **opposing strong state**: T < −0.5 for ▲,
  T > +0.5 for ▼ (`studies/v12_sets`, declared, chosen on the research set, confirmed on fresh data).
  - Fresh daily (572 stocks): ▼ +0.011 → **+0.080σ** [+0.022, +0.142]; ▲ −0.053 → +0.029.
  - Fresh hourly (595 stocks): ▼ −0.000 → **+0.132σ**; ▲ −0.059 → **+0.107σ**.
  - Ready C follows (`ready_c_*`, `PRG_Ready_C`, `NEAR … B·C`); the Watchlist's ready rates were
    re-measured (ready B·C: ~23-27% next bar, ~52-60% within 10).
- **Set D added: a band break up in a downtrend, long only.** ▲ when the trend tape is in its down
  state (T < −0.5) and the close enters above the landing band; at most once per 10 bars.
  - Confirmed on 572 fresh stocks no study had used (`studies/v11_lab`, protocol committed before the
    data was fetched): **+0.259σ** over 10 bars, 98.3% interval [+0.097, +0.407], 59% hit, +1.7%
    raw mean, positive in the US and India and in 2005–12, 2013–19 and 2020–26. It also holds on
    instruments that cannot be delisted (commodities, FX, bonds, crypto).
  - `ledger.d_buy` / `d_sell` (always False), `ledger.LONG_ONLY`, `D_Buy` / `D_Sell`, a `D_buy` Edge
    Study slice (no ▼ slice).
- **Screens:** four set cards (four across, two by two under 1,200px); four slots per event; events
  within a day ordered D, C, A, B by out-of-sample evidence; D on the rail, the Edge Study, the
  Historical Range (cards, table, charts, terminal), the reference cards and the landing page.
- **Edge Study cache key `prg6` → `prg7`:** C's answer changed and D is new.
- Verified: the engine's C equals the confirmed rule (Cx5) and D equals the confirmed H2 bar for
  bar on all 151 research instruments; lint clean (one pre-existing warning); every mode runs
  without exception under Streamlit's test harness; checked in a browser on NIFTY 50.

---

## [v10.2.15] · 2026-11-14
### One column grid for every table
- **A header sits over its data.** The five screener tables (events, watchlist, the grid lists,
  signal strength, confluence) aligned each cell by its renderer and each header by a flag, and
  the two disagreed: SETS was a left header over right-aligned letters, 90px from its own data;
  the push glyph and the state sat right under left or right headers at random. Every column now
  has one alignment, by kind, for its header and its cells: words left (symbol, state, grid),
  numbers right, short codes centred (the A·B·C slots, the push glyph, evidence, entry, regime).
- **The slack goes to one place.** The tables filled their frame by `width:100%`, and the
  browser shared the spare width out by content length, so the Grid column carried ~180px of
  blank before PUSH. Each data column is now as wide as its content plus one gutter, and the
  Symbol column takes the rest: an even pitch across the data however wide the frame, and no
  table needs more room than it did.
- **One cell size.** Cells were 11px or 10px depending on the renderer, so a row ran on two
  baselines; every cell is now 11px.
- **Group rows read once.** "GRID 1.00U AVG · AVG -0.4%" said avg twice and capitalised the unit;
  the row is now its label in the side's ink, then a quieter tally: "A 0 · B 1 · C 0 · avg grid
  1.00u · avg move −0.4%".

---

## [v10.2.14] · 2026-11-14
### A rail button's label is sized for the button
- **A rail button's label is sized for the button.** Every button in the sidebar is a full-width
  44px action, but its label was 10px, the size of the 30px buttons in the page and the 24px
  theme toggle, so "RUN ANALYSIS" filled 79 of its 195px. The rail's buttons now carry the type
  scale's 12px. Where the rail narrows to 200px (1024px and below) the tracking closes from
  0.08em to 0.04em so the longest label still sits on one line. The theme toggle, the collapse
  arrow and the compact buttons in the page are unchanged.

---

## [v10.2.13] · 2026-11-14
### The grid cell says one thing
- **"■ Trim · paid", nothing more, in every table's Grid column.** The cell also carried the
  units and the chart cell's lead ("◆ Wait · idle · 1u ↑"). A cell never wraps, so every row of
  every table reserved the widest of those, 167-178px of mostly blank column. The units and the
  lead are in the cell's hover, where the full reading already was; the column is now 125-135px.
- **Signals carries its count, as Watchlist does:** "Signals · n", the long and short events
  its two lists hold.
- **No diamond on the run button.** RUN SCREENER, RUN PULSE, RUN HARVEST, RUN CORRELATION: the
  label alone, as on every other app's primary button.

---

## [v10.2.12] · 2026-11-14
### The sidebar stays open under a calendar
- **The sidebar stays open while you use a pop-up drawn from it on a phone.** Below 768px
  Streamlit collapses the sidebar on any press outside it, so a tap on the page dismisses the
  rail. A date picker's calendar is drawn in a pop-up layer outside the sidebar, so on a phone the
  first tap on a day or a month arrow counted as "outside" and the whole sidebar closed under the
  finger. Every pop-up now keeps its presses to itself, as dropdown menus always did, and only
  below 768px; a tap on the page beside the sidebar still dismisses it. The script that does this
  rides in a zero-height frame lifted out of the layout, so no block on any page moves.

---

## [v10.2.11] · 2026-11-14
### One type system, one vertical rhythm
- **Every label in the system's own faces.** Measured in all eight apps: every button, segmented
  control, tab and expander title rendered its label in Streamlit's Source Sans at 14-16px (the
  control was styled, but Streamlit wraps the label in a container that sets its own font). Labels
  now inherit their control's face; the ticker's separators, slider values and multiselect tags
  take the system's mono; one widget micro-label everywhere; page names at the rail's 12px; titles
  break into balanced lines instead of leaving one word on the last line.
- **One vertical rhythm.** A section's rule sat 24-72px below the block above it depending on what
  that block was; KPI cards sat flush on the panel below them; stacked card rows touched. Now:
  blocks in a section 16px apart, a boundary (section rule, page footer) 40px below the block
  above, a header 24px above its first block, a caption 8px under the block it describes. No
  doubled rule under a tab bar.
- **Rows keep one line and one height.** Cards in a row share the row's height (a row read
  162/132/132/147/147px); a row of buttons no longer drops its last button onto a line of its own
  on a tablet, and its buttons match when one label wraps.
- Section titles in Title Case and descriptions in sentence case throughout.

---

## [v10.2.10] · 2026-11-14
### Nothing hidden under the band
- **Nothing hidden under a panel's header band.** Streamlit slides the element after a markdown
  header 16px up beneath it; once the header took Pragyam's opaque band, that covered the top of
  charts drawn right under it (subplot titles, the labels of reference lines placed above the
  plot). A chart under a header now starts below the band, with its own 8px of air.
- **Column headings sit on the band's rule.** A table under a header row that also holds the
  window strip started 10px below the band; it now sits directly on the rule, as under every
  other header.
- **Values and names at the plot's edge are drawn whole** (they were cut by Plotly's plot-area
  clip), and **reference-line labels take their tone at full strength** (some reused their line's
  25% tint).

---

## [v10.2.9] · 2026-11-14
### Pragyam's panel chrome across the family
- **Pragyam's panel chrome, across the family.** Every chart, table and readout panel's header
  (its context line, meta and chip) sits on a tinted band above a rule, as Pragyam's always did,
  so a panel reads as a labelled object and its content starts below the band; seven apps drew
  the header on the panel's own ground, where it ran into the first table row or the top of the
  plot. A header that shares its row with a window strip tints the whole row.
- **Pragyam's table rhythm.** Tables take 30px rows (were 27px in most apps) with the cell padding
  derived from the row height, so every row is exactly the height its frame is sized for: no
  clipped last row, and no blank strip under it.

---

## [v10.2.8] · 2026-11-14
### One button face across the family
- **One button face across the family.** Measured in all eight apps, in Paper and Slate, at rest
  and on hover, the primary (run) button had drifted into several faces: a grey rim on the accent
  fill and a light-grey hover with dark type (Paper's generic button rules outranked the primary's
  own), a dark label on the accent (a Paper rule inking every markdown paragraph reached the
  button's label — Sanket's Run Screener), and Streamlit's own sans at 8px corners (Pragyam). The
  generic rules no longer match the primary at all, and one face is stated once: accent fill and
  rim, white mono label, uppercase, 6px corners, each appearance's own darker accent on hover.
- **One segmented control.** The appearance switch's idle segments are unfilled with tertiary ink
  in every app (one filled them grey, one white, with three different label inks).

---

## [v10.2.7] · 2026-11-14
### The copy keeps its gap below the header
- **A panel's opening copy keeps its gap below the header's rule.** The header is markdown, and
  Streamlit's -16px bottom margin pulled the copy up under the rule: its first line sat 2px below
  the line. When text follows a header, the header keeps its full height, so the copy starts 18px
  below the rule, as in Arthagati's one-block panels. Charts and tables, which carry their own
  top inset, are unchanged.
- A toast's icon takes the accent (it kept the native near-white on Paper).

---

## [v10.2.6] · 2026-11-14
### A fidelity pass over every page
- **A fidelity pass over every page.** Every page, tab and expander was scanned at 1440, 1024, 834
  and 390px in Paper and Slate for clipped or overlapping text, content past its panel or the
  page, chart-label collisions, native-theme colours on Paper and unreadable contrast; each
  defect was fixed at the rule that caused it.
  - *Panel header rows wrap.* On a phone a header's control (the 3M…ALL window strip) was pushed
    wholly outside its panel, invisible and untappable; it now drops to its own line.
  - *Nothing in the rail is cut with an ellipsis.* Page names on the 200px tablet rail, the
    tagline, and a select's value wrap instead.
  - *The page no longer drags sideways.* A KPI card's hidden tooltip opened to the right of an
    icon in the card's top-right corner and widened the page by 171px; it opens over its card.
  - *No native near-white or near-black on Paper.* The open-rail chevron (the only way to the
    navigation on a phone or tablet), help marks, slider min/max labels, expander rows and
    borders, toasts and unstyled widget labels are painted from tokens.
  - *Fields share one height.* A text input's wrapper kept a transparent 1px border, so every
    text field was 2px taller than the select or number field beside it.
  - *The instrument chip* no longer clips the tops of its capitals.
  - *Tables:* the census frame was 5px short of its last row, and an empty table drew a scrollbar
    (its empty-state row is 81px, sized as a 31px data row).
  - *The screener map* hides its point names on a phone, where they only overlapped (tap readout).
  - *Signal-set cards:* the edge row wraps; at tablet width its value ran past the card and the page.

---

## [v10.2.5] · 2026-11-14
### Production copy, and the date on screen

- **Fixed — the date on screen.** A past analysis date read "Today's Signals", "fired today" and
  "Today / 1 Day Ago". The Signals heading is now "Signals · 16 Oct 2026" (Weekly: "week of"), the
  board says "on the date", and the age buckets read "On the Date / 1 Session Before …" ("That
  Week / 1 Week Before …"). "Today" appears only on today.
- **Fixed — Historical Range command bar** showed today's date as "As of"; it now shows the range.
- **Fixed — tiny samples.** A set tested on fewer than 30 events printed its edge (e.g. "+1.495σ ·
  100% hit" from one event); the board now reads "1 event · too few". Fire rates read "~22 per 1k
  bars" or "~1 per 5,500 bars" instead of "21.49 / 1k bars" or "1 per 171,715".
- **Fixed — landing claim.** History per run is ~3.5 years Daily, ~16 Weekly (it said ~4.5y).
- **Copy, every page.** The landing page states the product in a few lines; its three panels are
  Readings, Signals and Edge Study with plain specs (no formulas), and "What a run returns" maps
  to the tabs. Each tab has a one-line subtitle and at most one reading note; methodology moved
  into tooltips, System Data and the README. Removed from screen: audit names and numbers ("v9
  audit", "380 instruments"), file and study paths, the Pine, and repeated disclaimers. Signal
  Reference cards are now rule definitions; the Edge Study method is four sentences; notices are
  one line each, and the weekly normalization notice moved to Run Configuration. State cells read
  "last ▲ · 21b" instead of "▲ decl 21b". Set cards label their verdict rows "tested".

---

## [v10.2.4] · 2026-11-13
### The Watchlist, verified against history

- **Checked** (`studies/v10_watch/watch_check.py`, 151 instruments, daily and hourly): for every
  bar a name would be listed, did the promised event fire, against names on no list?
- **Found**: 85% of "ready" bars had the surprise column already past zero, so the next flip could
  not come next — 0.0% fired on the next bar. The rest were real: 20-27% next bar.
- **Fixed — ready means armed.** `ready_b_*` / `ready_c_*` (`PRG_Ready`, `PRG_Ready_C`) now also
  require the column on the far side of zero, so its next crossing IS the flip. Signals unchanged
  (identical event counts). Ready names: B on the next bar ~19-27%, within 10 ~50-62%; names on no
  list ~0.3% and ~9-10%. Daily and hourly agree.
- **Added — near.** Half of B events were not ready the bar before; 81-87% of those were short only
  the stretch ladder, which the flip itself tips over. `near_b_*` / `PRG_Near`: armed, risk calm and
  not rising, the ladder within `ledger.NEAR` = 0.2 of agreeing. Near names: B on the next bar
  ~9-12%, within 10 ~37-44%. Ready and near together held ~80% of B and C events the bar before.
  `PRG_State` gains `NEAR ▲ B·C` / `NEAR ▲ B` (▼ mirrors).
- **Watchlist**: four groups per side — ready B·C, ready B, near, in A — each card printing its
  measured rate. "In A" is stated for what it is: the A triangle already fired; A fires again
  (re-entry) ~20-28% within 5 bars. The ladder cell turns gold when it is the condition a near name
  is short.

---

## [v10.2.3] · 2026-11-13
### The chart's bottom edge
- **The chart's own box holds its figure.** v10.2.2 gave the chart box 8px of bottom padding, but
  Streamlit fixes that box at the figure's height, so the padding (with the 8px on top) only pushed
  the figure's bottom 8px out of its container, toward the panel's clipping edge. Both now sit on the
  chart's container and the figure fits inside it: 8px clear above and below every chart.

---

## [v10.2.2] · 2026-11-13
### Nothing touches a panel's edge
- **The chosen day is one disc.** v10.2.1 filled the day's inner box, which drew a square inside BaseWeb's ring.
  The inner box stays clear; the ring itself (the cell's own `::after`) takes the accent.
- **A panel's last line was cut at the bottom on phones.** Streamlit gives every markdown block a −16px bottom
  margin; inside a panel that clips at `overflow: hidden` the panel ended 16px before its copy did. Body markdown
  inside panels keeps a zero margin, so the last line sits a full step above the border.
- **Charts lost their right edge — the last x tick ("100" read "10(") and the end of the legend.** Plotly draws at
  the element's full width, so the 8px side padding pushed the figure 16px past the panel. The side inset moved
  into the figure's own margins (`PLOTLY_MARGIN` and the two charts with their own margins, l/r +8), and the chart
  keeps 8px under it so a legend never sits on the border.
- **A long panel-header context line ran off the panel** ("… CONVICTION TAPE × VA"). It wraps at word breaks.

---

## [v10.2.1] · 2026-11-13
### UI fixes shared with the other terminals
- **iPad portrait: a blank strip when the sidebar is collapsed.** At 1024px and below the narrow-rail floor
  (200px) also held the collapsed sidebar's slot; it now applies only while the sidebar is open.
- **Icons drawn from `<rect>`** rendered blank or dotted: icon normalisation now strips sizes only from the outer `<svg>`.
- **Rows of columns stopped 16px short** of the panels around them: each unwrapped row gets the exact basis for its column count.
- **Tables lost their bottom 8px**: the gap under a panel header is container padding the iframe height includes.
- **Black native surfaces when the OS disagrees with the app.** `.streamlit/config.toml` declared both `[theme.light]` and
  `[theme.dark]`, so Streamlit's native widgets followed the viewer's OS; it now has exactly one `[theme]` section (dark,
  matching Slate, the first-run appearance). The tab strip's overflow fade is painted from `var(--bg)`, and the date picker
  takes the token-painted calendar block (empty cells clear in both appearances), with the chosen day filled from the accent.
- **Tattva's tab icon** — the same cobalt mark, in Tattva's own encoding, as every other terminal.

---

## [v10.2.0] · 2026-11-13
### All three sets at once

- **The Signal Set selector is gone.** Every set fires on every screen. `EngineSettings.signal_set`
  is retired (an override naming one is ignored); `ledger.compute` no longer takes a set.
  `turn_buy` / `turn_sell` are now any set's triangle; `PRG_Buy_Sets` / `PRG_Sell_Sets` name the
  sets that fired (`ledger.tags`: `A`, `B`, `B·C`, `A·B·C` …); `PRG_Event` reads `▲ B·C`.
  `PRG_Ready_C` joins `PRG_Ready` (set B). `PRG_State` is one ladder across all three: an event,
  `READY ▲ B·C` / `READY ▲ B`, `IN PROVEN + / −`, `WARMING UP`, `LEARNING`, `WAITING`.
- **Signal board** (`ui.render_set_board`): three cards, one per set — its events in the last
  5 bars per side (and how many on this bar), its watch line (ready, or in a proven state), its
  fire rate, and each side's own measured verdict with the holdout edge and hit rate. On the
  Signals tab, the Pulse view and the Edge Study.
- **Signals tab** (was Action Dashboard): events by age, each name once at its newest event, its
  sets drawn as three fixed slots A · B · C, lit when fired; within a day A first, then B·C, then B.
  Each slot's tooltip carries what the set means and what it measured here.
- **Watchlist tab** (new): per side, ready B·C, then ready B, then in a proven state; armed names
  (the surprise column still on the far side of zero) first, nearest the flip first. Columns: the
  surprise in σ, the close against the midline, risk's rank, the ladder, the trend, the grid.
- **Historical Range**: a per-set table of what followed each set's events on the range (1 / 5 /
  10 / 21 bars, hit rate) beside its Edge Study verdict; events charted per set; the watch over time
  (ready B with B·C, and in a proven state); per-set columns in the data terminal.
- **The rail and the command bar** summarise all six slices: one rail row per set (`▲ THIN ·
  ▼ NONE`), and the command bar names the strongest slice or says NO SET CONFIRMED.
- **Edge Study**: `EdgeStudy.get` / `verdict` take the set. Inputs and answer are unchanged, so the
  cache key stays `prg6`.
- Verified: lint clean (one pre-existing warning); the app runs end to end under Streamlit's test
  harness for a Daily screen, a Daily Historical Range, a Weekly Pulse and a Weekly correlation, with
  no exception; checked in a real browser on NIFTY 50.

---

## [v10.1.0] · 2026-11-13
### Three signal sets

- **Set A** is v10.0's proven-state triangles, unchanged. **Set B**: ▲ when the surprise column
  flips positive, the close is above the midline, risk is calm (bottom third of 500 bars), risk is
  not rising (≤ +10% over 10 bars) and the stretch ladder leans up; ▼ mirrors. **Set C**: set B
  with the trend on the same side. No cooldown; a warming tape blocks B and C.
- **Signal Set selector** in the rail (default A). `EngineSettings.signal_set`; every settings
  call reads it. Labels, the State column (READY ▲ / ▼ and WAITING for B and C), ranking reasons,
  Pulse cards, the Historical Range charts and the reference card follow the selected set.
- **`ledger.py`** now ports Pragyam's four-horizon stretch ladder (5 / 10 / 20 / 40 bars, each
  with its own learned cone), the midline and risk momentum, and computes all three sets on every
  run. Checked against `pragyam.pine`'s Python reference on 151 instruments: identical states,
  z-scores, cones, ladder, midline and signals. Fire rates there: A 0.2, B 25, C 14 per 1,000 bars.
- **Edge Study**: six slices (A / B / C × ▲ / ▼) measured together in one study whichever set is
  selected; the screen's verdicts read the selected set. Cache key `prg5` → `prg6`.
- **Weekly fetch 4,600 → 5,800 days**: B and C first fire at bar ~752.
- Verified: lint clean (one pre-existing warning); the app runs end to end under Streamlit's test
  harness for sets A, B and C on Daily, a Daily Historical Range on B and Weekly screens on B and C,
  with no exception.

---

## [v10.0.0] · 2026-11-13
### The signals are Pragyam's proven-state triangles

- **Pragati's signal set is stripped entirely.** `pragati.signals()` is gone, and with it the
  grid's ▲ capitulation / ▼ distribution, the ◆ RESUME (its candidates `con_cand_l/_s`, the
  `turn`, `resume`, `pull`, `effort` and `cool` settings), the 10-bar cooldown, the watchlist
  (`PRG_Armed`, `PRG_Armed_Age`) and the stack gate on events. `resume_long` / `resume_short`
  are no longer produced. Pragati still supplies every reading, the tapes and the grid.
- **New `ledger.py`: Pragyam's ledger, ported bar for bar.** Nine states (trend down / flat / up
  × the close below / inside / above the learned cone drawn 10 bars ago); each scored on the
  name's own next-10-bar outcomes, shrunk toward no edge (τ = 0.10σ), proven past two standard
  errors. ▲ / ▼ fire on the first bar of a state proven positive / negative. Checked against
  `pragyam.pine`'s Python reference on 151 instruments: identical states, z-scores and triangles
  on every bar. About one triangle per 5,500 bars.
- **Engine.** `compute_frame` reads `turn_buy` / `turn_sell` / `decl` from the ledger; new
  `LG_*` columns (state, samples, edge, shrunk edge, z, proven, risk, trend). `PRG_State` is now
  the ledger's: PROVEN ▲ / ▼, IN PROVEN + / −, LEARNING, UNPROVEN, WARMING UP. Ranking keeps the
  measured stretch order with a ▲▼ on this bar on top.
- **Edge Study.** Two slices, ▲ and ▼. Cache key `prg4` → `prg5`, so no study of the old events
  is reused.
- **UI.** Every ▲ capitulation / ▼ distribution / ◆ / watch reference rewritten; the watchlist
  panels replaced by "in a proven state" counts; State cells show the ledger with its z and
  samples in the tooltip.
- **Weekly fetch 2,600 → 4,600 days** (+365 pad): a state can be proven only after ~563 bars,
  which ~425 weekly bars never reached.
- Verified: lint clean (one pre-existing warning); the app runs end to end under Streamlit's test
  harness on Daily and Weekly single-date screens and a Daily Historical Range, with no exception.

---

## [v9.3.0] · 2026-09-28
### The ▲ skips conviction's quiet regime

- **▲ CAPITULATION now also requires conviction not to be in its quiet regime** on that bar (σ of
  the raw share in the bottom fifth of its history — the grid's own `gQuiet` in the Pine, the new
  `cvg_quiet` column in the port). There a small imbalance scales into a large reading and the
  capitulation is often amplified noise.
- **Measured** (`studies/v9_lab/SIGNAL_SEARCH.md`): three rounds, ~180 candidate events, discovery
  on 2006-19 with 2020-26 sealed until a shortlist was fixed. This was the one change that held in
  every test — daily all eras (better in 11 of 12 era × scorer × horizon readings; sealed 2020-26
  worst +0.052σ vs +0.046σ), weekly 2020-26 (+0.081 vs +0.054), and the Ladder-down window
  (indices, commodities, FX and stocks, both scorers). About 5% fewer ▲. Rejected: widening the ▲
  to "the chart already left capitulation" (better on Ladder up, worse on Ladder down), double
  phase confirmation (failed the sealed era), and every short / exit event (none consistent).
- Verified: on synthetic series only quiet-regime ▲ drop; the grid, ◆ and ▼ are unchanged.

---

## [v9.2.0] · 2026-09-27
### The legacy goes · the Pine's settings regrouped · tape names and spacing

- **v8's TURN removed.** Pine: the `▲ ▼ source` option, its confirmation and dislocation windows and
  the arm-then-confirm engine. Port: `signal_source`, `confirm`, `disloc`, the four TURN gates and
  the arm loop; `pragati.signals()` (was `v9_signals`) is the only producer of the ▲▼, the ◆, the
  declaration and the watch. Verified bar for bar identical to v9.1.0 (three synthetic series,
  daily and weekly, ◆ off and on).
- **Dead modules removed:** `pine_v5.py` (its grid state engine moved into `cvgrid.py`),
  `cvgrid4.py`, `pine_audit.py`, `research.py`, `trace_study.py` — none reached by the app. Their
  reports stay in `studies/`; the scripts are in git history (commit `9ab179f`).
- **Pine settings.** Impulse threshold k moved to the engine group (the grid's push gate and the
  conviction-momentum edge read it, not only the ◆); ◆-only knobs labelled `◆ ·`; the readout's
  position, OI row and grid row in one `10 · Readout` group; volume profile loses `Enable profile
  compute` (it now builds only when a layer or the detailed panel reads it) and `Split profile into
  inferred buy/sell` (follows the histogram style); build settings before draw layers; the impulse
  band under Histogram; tooltips rewritten where they still described v8 (Signal EMA, θ, Trace, ◆,
  gold cast, grid row) and added where missing.
- **Tapes.** Each tape and its momentum band sit exactly one point apart (`TAPE_GAP`; momentum at
  ±89). The right-edge names drop "MTF" and the frame list (now in the tooltip): `CONVICTION +34 ·
  building inside +12`, `VALUE ↺ cheap −48 · reverting +6` — coloured by what the tape says: green
  buyers / red sellers past the inner zone, green rich / red cheap past θ, soft inside, gold when a
  ladder has no frames.
- The screen's Evidence column keeps its recent divergence / absorption flags, now on their own
  20-bar window (`RECENT`) instead of the TURN's dislocation window.

---

## [v9.1.0] · 2026-09-27
### Conviction ladder DOWN in the Pine, Sanket and Pragyam · Buy · capitulation 4 units

- **The conviction ladder reads DOWN.** Measured head to head on the same daily charts (377
  instruments, Nov 2024 – Sep 2026, 1h + 4h rungs, value identical): the grid tied; the ▲ was as
  good or better on Ladder down in every non-crypto class, significantly on indices, commodities
  and FX pooled; tied on stocks. The Pine's default is now Ladder down (every timeframe's logic
  unchanged). Sanket and Pragyam read it from yfinance (`intraday.py`: 1m 7d, 5m/15m/30m 60d,
  1h 730d; 3m and 4h built), each rung joining where its history calibrates; bars older than the
  intraday history fall back to Ladder up, marked ↺ (`PRG_Ladder`). The grid's conviction momentum
  now follows each bar's ladder (fixes weekly, which read Ladder down with Ladder up's sign).
  `ENGINE_SIG` prg3.
- **CVG walkthrough on real data.** Buy · capitulation and Exit · distribution hold as stated in
  every era; Accumulate · washout weakly; the other cells read ≈ 0. Tested in Pragyam's allocator
  (pre-registered, three eras, both universes): a 200-day trend tilt HURT (−0.47 %/yr after 2020 on
  Nifty) and was rejected; neutralising the ≈ 0 cells was a wash and rejected; **Buy · capitulation
  4 units** beat 3 in all three eras on Nifty 50 and Dow 30 and improved the grid in the lab under
  both scorers — adopted in the Pine, Sanket and Pragyam.
- **Terminal log and progress bar.** The intraday ladder is fetched in its own progress step
  (screener 15→20 %, range 5→15 %; it takes ~20 s for 50 names) and logged once with per-frame
  coverage (`Intraday ladder: 1m 50 · … of 50 symbols`, weekly lists only 1h · 4h), with a warning
  for names that have none. The edge study prefetches silently. Each name shows `C↓` (Ladder down)
  or `C↺` (W · D fallback), and the screen closes with a `Conviction ladder` census. The signal line
  names the source (capitulation); bootstrap intervals that cannot be resampled print `[CI n/a]`
  instead of `[+nan,+nan]`.

---

## [v9.0.0] · 2026-09-27
### Pragati v9 — a fresh audit, the measuring stick fixed, the signals moved to where the edge is

Everything in `pragati.pine` v8 was audited again from scratch — purpose, engines, every signal,
the grid, open interest, and the presentation — on 380 instruments in six classes, ~20 years of
daily bars **and weekly bars**, with a stricter rule: a change must hold in **all three eras**
(2006–13, 2014–19, 2020–26). Report: [`studies/pragati_v9_audit.md`](studies/pragati_v9_audit.md);
scripts: `studies/v9_lab/`.

**The measuring stick was biased — fixed first.** v8's audit (and the app's Edge Study) scored
readings against returns demeaned by the era's *own* mean. On pure random walks that alone scores a
20-bar momentum reading at −0.04σ over 40 bars — "everything reverts" with nothing in it — and it
flatters events that cluster in names whose era went badly. v9's scorers are causal (a position
centred on its own trailing mean; returns over trailing volatility; market-neutral cross-section and
rank IC for stocks) and read ≈ 0 on random walks.

**What the data says, on the corrected stick.**
- The pane's readings — conviction, value, the trace, its histogram, both tapes — carry almost no
  timing information of their own. They describe; they barely forecast.
- **Capitulation** (sellers in control across the ladder at a price cheap past θ) was followed by
  gains in every era (+0.057 / +0.064 / +0.069σ at 10 bars, time-series; market-neutral agrees),
  on weekly bars too, and under every one of nine engine variations. It kept working after 2020,
  when plain oversold (RSI < 30) turned negative. Exit · distribution was negative in every era.
- v8's ▲▼ TURN faded to +0.005σ after 2020, read **−0.06 to −0.07σ on weekly bars**, and on daily
  worked only when a capitulation came first (TURN without one: −0.037σ after 2020). R divergence
  read ≈ 0 everywhere; H, the ◆ and the held declaration nothing.
- Inside capitulation, value momentum already reverting beat still-widening in every era.
- Open interest (187 F&O stocks): the gold cast and short-covering rallies lagged in both halves;
  build-ups did not predict continuation.

**What changed** (Pine and port in parity — 0 mismatches over 81,623 bars):

| | v8 | v9 |
|---|---|---|
| ▲ | TURN: the trace back through −θ, confirmed on its tapes | **CAPITULATION**: the grid's Buy · capitulation with value momentum reverting (+0.046 / +0.056 / +0.046σ, every era; weekly too) |
| ▼ | TURN, mirrored | **DISTRIBUTION**: sellers taking control of a rich price (measured as a state) |
| v8's TURN | the signal | one setting away — `▲ ▼ source: TURN (v8, legacy)` / `signal_source="turn"` |
| R divergence | on | **off by default** (H, ◆ already off) |
| App's Edge Study | drift removed within era | **drift and σ from returns realised before each event** |
| Claims | v5/v7 text in places | rewritten to what was measured — header, tooltips, panel, readout, alerts, app, docs |

In the Pine the grid's state engine moved above the signals (the ▲▼ are read from it); section 8b is
new; the alerts are "▲ capitulation turn" and "▼ distribution". In Sanket: `pragati.v9_signals`
(applied in `engine.compute_frame`), labels ▲ CAPITULATION / ▼ DISTRIBUTION, a watchlist of
capitulations whose value has not yet turned, `ENGINE_SIG` `prg2` so cached studies re-measure.
`archive/pragati_v8.pine` keeps v8.

**What did not change.** Every engine and every numeric input (nine ablations — participation off,
the Effort denominator, RV-only or breadth-only value, hedge off, inner zone 20/40, θ 1.0/2.0 — none
beat the defaults in its worst era); the grid's units; the ranking.

**Limits.** About +0.05σ over 10–20 bars: a lean, not a trade, usually UNDERPOWERED on one
universe's Edge Study. Crypto is the exception. Intraday unmeasured. The `.pine` is not compiled
here — load it in TradingView and confirm it compiles.

---

## [v8.4.0] · 2026-09-27
### Pragati v8 — the final version: v5's grid, measured units, the audit's defaults

The user's **Pragati v5** was audited exactly as v7 was: ported where it differs (`pine_v5.py`),
checked bar for bar, run on the same 380 instruments with the same scoring and the same
before/after-2018 split, then compared with v7 head to head. Report: sections 9–11 of
[`studies/pine_audit.md`](studies/pine_audit.md).

**What it found.**
- **The signals tie.** v5 and v7 TURN, and the declaration held, are paired ≈ 0.
- **◆ RESUME is negative in both eras** in both versions (v5 −0.021σ / −0.041σ, h 10, outside
  crypto), and significantly so on US stocks in both.
- **R divergence has no stable sign** (−0.031σ / +0.024σ) and **H is negative in both eras**. The
  source's "ranked first" claim did not reproduce.
- **The grid decides it.** v5's graded 3 × 3 with units re-weighted on discovery (U4) reads
  +0.039σ / +0.039σ at h 10 and +0.044σ / +0.051σ at h 20, against −0.007σ / −0.027σ for v5's own
  units and +0.016σ / +0.002σ for v7's 4 × 4. Paired on the holdout, U4 − v7 = **+0.017σ** (h 10)
  and **+0.020σ** (h 20), both significant.
- **OI:** no quadrant is stable. The gold cast marks weaker pushes in both eras (+0.027 vs +0.041;
  −0.060σ\*\* vs −0.018σ), so it earns its place as a caution colour.

**What v8 is** — v5 plus exactly what held in both eras:

| | v5 | v8 |
|---|---|---|
| DOWN · cheap | Watch 1u | **Buy · capitulation 3u** |
| DOWN · fair | Reduce ½u | **Accumulate · washout 1½u** |
| UP · fair | Add 3u | **Hold · building 1½u** |
| UP · rich | Hold 1½u | **Trim · paid ¾u** |
| ◆ RESUME | on | **off by default** |
| Conviction ladder | Ladder down | **Ladder up** (what every port runs; Ladder down is unmeasured) |
| OI gold cast | off | **on**, colour only |
| R / H | claims as written | drawn as before; the tooltips state what was measured |

**In the repo.** `pragati.pine` is v8 (v5 and v7 kept in `archive/`). `cvgrid.py` is the v8 3 × 3
(names, units, tones, the graded classify over `pine_v5.grid`); v7's 4 × 4 lives on as
`cvgrid4.py` for the audit. `pragati.py`: RESUME off by default, v5's ◆ condition (chart
conviction on its side, no in-zone test), the failed push read from absorption alone
(`div_evidence`, off), and the Pine's ρ and warm-up. The census, the map, the grid tabs
(*Build · Buy / Accumulate*, *Hold · Hold / Wait*, *Cut · Trim / Exit*), the legend and every
reference text are 3 × 3. The screener's ranking is unchanged.

**Pragyam** adopts the same units after its own pre-registered allocator test
(`research/cvg_reweight.py`): v8 − seed units, before / after 2018, Nifty 50 +0.42 / +0.98 %/yr,
Dow 30 +0.55 / +0.89 %/yr, at lower turnover; no single t clears 2.

**Not verified here:** the `.pine` file has no compiler in this environment. Load it in
TradingView and confirm it compiles.

---

## [v8.3.0] · 2026-09-27
### Pragati v7 — the indicator audited from scratch, and changed only where the data held

`pragati.pine` is now in the repo, and `pine_audit.py` measures it without relying on anything it
says about itself: its Python port run on **380 instruments in six asset classes** (NSE and US
stocks, world indices, commodities, FX, crypto), ~20 years of daily bars, every output turned into a
position and scored on the next bars' drift-free, vol-normalised return, split before / after 2018,
block-bootstrapped by date. Report: [`studies/pine_audit.md`](studies/pine_audit.md).

**What it found.**
- The readings (trace, conviction, value, both tapes) track plain 20-bar momentum, and their sign
  **flipped** between eras on US stocks, indices and FX. The ▲▼ declaration held to its opposite is ≈ 0.
- **Tuning does not transfer.** 161 random parameter sets: discovery-vs-holdout ρ = +0.10; picking the
  best tenth on discovery did *worse* on the holdout than a typical set. **Every default is kept.**
- ▲▼ TURN's four gates earn their place (the full rule beats every reduced one where TURN works).
- **The robust finding — capitulation.** Sellers *firmly* in control at a *cheap or below-fair* price
  was followed by gains in **both eras on every class but crypto** (+0.10 to +0.35σ after 2018 over
  10–20 bars, significant on US, indices, commodities, FX). It beats plain oversold; oversold names
  outside those cells lagged; the grid's push-gated row matters; the push's direction does not.
- **Open interest** (240 NSE F&O stocks, 2019–2026, from the exchange's bhavcopy): no OI character
  and not "crowded" kept its sign across eras; pushes made by exits continued like any other.

**What v7 changed** (Pine and port, in parity):

| Cell | v6 | v7 |
|---|---|---|
| sellers firm · cheap | Watch · still falling 1u | **Buy · capitulation 3u** |
| sellers firm · below fair | Reduce · downtrend ½u | **Accumulate · washout 1½u** |
| buyers firm · above fair | Add · strong trend 3u | **Hold · extended 1½u** |

and one rule: the OI gold cast no longer vetoes a push from moving the grid's row (Pine only —
Sanket reads no OI). The grid read as a position goes from significantly negative after 2018 (US,
FX) to ≈ 0 outside crypto. **Crypto is the stated limit** — it trends, and v7's grid side reads
−0.043σ there after 2018.

Also: the value and conviction engines now drop non-positive closes together (the port crashed on
CL=F, 20 April 2020); `pragati.Params` gains three TURN gate switches (default on, output identical).
The screener's ranking is unchanged — it already read the stretch as reversion; on real NIFTY 50 data
its top long now sits in *Buy · capitulation* rather than *Watch · still falling*.

---

## [v8.2.0] · 2026-09-27
### The ranking, measured — stretch read as reversion

`trace_study.py` was run on real NSE data: NIFTY 50 / 100 / 200, Midcap 100 and Smallcap 100 on
Daily, and NIFTY 50 / 100 and Midcap 100 on Weekly, ~15 years, holdout sealed from late 2020.

**Finding.** The v8.0.0 ranking — banded TURN > RESUME > hold > open window > grid state, ordered by
the grid's weight — ran **backwards**: long-minus-short −0.022σ in discovery and −0.043σ on the
holdout, clearly negative in 4 of 8 runs, under all three trace settings. Every component of the
stack (conviction, value, trace, push, grid weight) correlated negatively with the next 5–40 bars,
in both eras. The grid's buyers-firm cells (*Add · strong trend*, *Hold · don't add*) lagged; its
sellers-firm cheap cells (*Watch · still falling*, *Reduce · downtrend*) led. The trace measures
stretch, and on NSE equities stretch reverts.

**Fix** (`engine.priorities`, designed on the pre-2021 era only): a ▲/▼ TURN on this bar first, then
every name by stretch — the long side leads with the names stretched furthest down, the short side
with those stretched furthest up. RESUME and the hold / open-window bands no longer order the list
(they cost edge in discovery); they are still computed and shown. Holdout: better than the old ranking on average and in 6 of 8 runs; slightly worse on Midcap 100 (both timeframes, neither ranking significant there).
Averages: Daily −0.007σ vs −0.043σ, Weekly +0.087σ vs −0.040σ, rank IC clearly positive on
NIFTY 50 and NIFTY 100.

**Stated plainly.** Once a name's own 20-bar return is removed, the trace, tapes and push carry
~0 information: on these universes this ranking *is* short-term reversal read through the
indicator, and that effect weakened after 2021 on mid and small caps (holdout ≈ 0 there).
Push-confirmation (waiting for the stretch to turn) destroyed the edge, +0.058σ → +0.008σ.

**Trace setting.** Re-measured under the new ranking: keep **Conviction × value**. Conviction only
beat it in 1 of 8 runs and was worse on NIFTY 200 in discovery; Value only never beat it.

UI: ranking descriptions rewritten; the Grid tab now states the measurement. Reports in `studies/`.

Every row's read now states its stretch — "stretched down −54 — reversion candidate, leads the long
side · grid Watch · still falling (1u)" — so the reason matches the rank. Verified end to end on real
data (NIFTY 50 / NIFTY 100, all four modes, Daily and Weekly). The NSE archive index fetch retries a
403 with the bare user-agent token, which some egress paths require.

### The trace study tool — measure the three trace settings instead of assuming the default

`trace_study.py` backtests the screener under each of pragati.pine's three trace settings —
**Conviction × value** (the default Sanket shipped), **Conviction only**, **Value only** — on the
same names, bars and value engine, and says which one screens names that work.

- **Events** — ▲▼ TURN / ◆ RESUME under each setting, through the Edge Study's own `edge.measure`
  (next-bar entry, drift removed within era, block bootstrap, costs, power).
- **Screen** — every date, the top fifth of names by the screener's banded priority, long and
  short, scored against the cross-section; long−short spread and rank IC per side.
- **Paired** — each setting minus the default on the same dates, with a block-bootstrap CI.
  Decision rule fixed in advance: switch only if the holdout paired long−short CI excludes zero.
- `engine.priorities` (the ranking formula, shared by `compute_ranking` and the study) and
  `engine.value_frame` / `value=` (compute Samanvaya once, reuse across settings) — no change
  to any screener output.

Run: `python trace_study.py --index "NIFTY 50"` (needs Yahoo Finance; NSE archives for `--index`).

---

## [v8.1.0] · 2026-09-27
### The Grid in Pragyam's Grammar — tones, the map, and tables that fit

The UI now reads the conviction-value grid the way Pragyam does. No engine output changes.

**One tone per state, everywhere.** A grid cell is coloured by what it *means*, not by the side
it trades — Pragyam's `CVG_TONE`: **emerald** buyers firm below a rich price, **cyan** cheap and
watched, **amber** rich or stalling, **rose** sellers in control, **slate** no edge / unread
(`cvgrid.TONES`, `TONE_CHIP`, `ACTION_TONE`). The census, the Grid column of every screener table,
the KPI strip and the charts all use it. Because the semantic hues do not separate as a
categorical set under colour-vision deficiency, every tone also carries a **shape**
(▲ ● ◆ ■ ▼) — in the tables as a glyph, on the map as the marker.

**New `charts.py`** (Pragyam's `_LivePalette` arrangement, theme-live):
- **Conviction-value map** — every name at its two tapes on the 4 × 4 plane, cells tinted and named,
  knees dotted; hollow = held row, accent ring = TURN / RESUME on this bar.
- **Tone history** (Historical Range → Grid Dynamics) — the universe's share in each tone, stacked
  to 100% in the book's reading order; replaces the build / cut lines.
- **Correlation heatmap** — panel-midpoint diverging scale, sorted by ρ, primary-ink labels.

**Grid tab.** A five-card tone census (share + action mix) replaces the four side cards, followed
by a prose note, the map, and the census sized to its real rows (it clipped before).

**Tables & components, carried from Pragyam.** `.note` prose tier with inline **bold** / *italic*;
`render_kv_table` — System Data now shows the **Run Configuration** a frame was computed under;
`render_data_table(lower_is_better_cols=, best_in_row=)` marks a row's winner; table row height
re-measured to 31 px so iframes no longer cut their last row; `diverging_scale()` in the theme.

**Charts.** The dual-axis *Volatility Dynamics* chart is split into two single-axis panels
(high-vol share, regime change points).

**Fix.** Correlation Analysis on the Weekly timeframe resampled a close-only frame as OHLCV and
failed; it now takes each week's last close.

---

## [v8.0.0] · 2026-09-27
### Pragati · The Screener Re-envisioned on Conviction × Value

The Siddhi zero-crossing engine is replaced by **Pragati** (`pragati.pine` v6) — the indicator
Pragyam's Conviction-Value Grid reads — ported in full and carried to its signals. Sanket's own
machinery (the universe registry, the Edge Study's method, the Graphite UI, the order-flow and
regime context) is kept; everything that computed or displayed the signal is rebuilt.

**New modules.**
- `samanvaya.py` — the value engine, carried from Pragyam: macro-hedged relative value (stepwise
  driver selection, Šidák floor, ridge Gram-Schmidt, the hedge weighed by its own out-of-sample
  skill, a five-timescale spread ensemble) blended with seven breadth views. **Vectorised across
  time** — only the hysteresis paths run bar by bar — bit-identical to Pragyam's loop and 5–6×
  faster; breadth on plain arrays, identical to 1e-13 and 3× faster. Adds a Weekly chart (M parent
  rung), the basket-rotation state the TURN gate needs, and once-per-universe driver preparation.
  The Šidák quantile uses the standard library, so no scipy dependency.
- `pragati.py` — conviction (Nishchaya v3 exactly), the conviction ladder (Daily W · D with the
  weekly rung reconstructed from the forming week; Weekly the daily bars inside each week), the
  trace, its histogram and five-level push, divergence evidence on conviction's own pivots, and the
  ▲▼ TURN / ◆ RESUME signal set with its windows, cooldowns and standing declaration.
- `cvgrid.py` — the 4 × 4 conviction-value grid: actions with Pragyam's seed units, push-gated rows
  (held), the chart cell and its lead.

**Rewritten.**
- `engine.py` — `EngineSettings` (one definition for every path), `add_pragati_features`,
  `snapshot`, and a banded `compute_ranking`: TURN > RESUME > hold window > open TURN window > grid
  state, ordered inside every band by the grid weight. The crossing-force "Conviction" column and
  the Siddhi per-class priors are gone.
- `edge.py` — measures six slices (both sides pooled, and each kind) through
  `engine.compute_frame`, the exact call the screener makes.
- `sanket.py` — macro drivers fetched once per universe; a new **Grid** tab (census, watchlist of
  open TURN windows, names by action); every table rebuilt around event · grid · push · trace ·
  tapes · evidence; the Historical Range dashboard gains events by kind, open TURN windows and grid
  breadth; Pine colours (green up, red down, amber = caution only); notices for unhedged value and
  paused names; the Excel legend rewritten.

**Fixed on the way — the Pine's own edge case.** A volume-less symbol's reconstructed weekly
conviction rung required a volume baseline that never exists, so under Ladder up every index-spot
and FX name stayed PAUSED forever. It now calibrates on true range, as the develop step already
did. Found by the headless FX and global-index runs.

**Fetch depth.** Daily 1,300 + 365 calendar days (the stack first judges near bar ~670 — the
conviction tape's weekly rung binds), Weekly 2,600 + 365 (the monthly value rung binds).

**Verified offline** (Yahoo was unreachable from the build environment, so on a synthetic market):
a truncation test over 63 columns — every bar on the full history equals the same bar on history cut
at it — passes with 0 mismatches; the weekly-rung reconstruction lands to 1e-13; all four modes run
headless through `streamlit.testing` on Daily and Weekly with no exception; every bespoke table was
rendered and scanned for leaked placeholders.

Cache identity: `ENGINE_SIG = "prg1"`, so no Siddhi frame or study is served to the new engine.

---

## [v6.4.0] · 2026-08-17
### The Screen Measured Against Itself · Nifty 50, 23 Years, 23,055 Events

A full-history study (`backtest/`) put every fired signal on the current Nifty 50 — 49 names,
263,963 bars, 2003-2026 — against what happened next at 1, 2, 5 and 10 days, and asked which of
the screen's eight parameters marks the fires worth acting on. The answer was **none of them**,
and four defects surfaced on the way. Both are now reflected in the code.

**The measurement.** Winners were picked on the first 60% of history and tested unchanged on a
sealed 40% holdout. Of 56 pre-registered best-vs-worst bucket contrasts, **0 replicated**; the
mean holdout difference was −0.006 against +0.058 in discovery. A monotone slope test over every
event put 3 of 56 inside a 95% interval — exactly the chance rate — and all three reversed sign
between eras. A positive control (prior 5-day return, not a screen column) run through the same
machinery *was* detected, so the null describes the parameters, not the test.

Nothing was gating on those columns, and nothing does now. What changed is that the app no longer
presents them as if they were evidence: `ZONE`, `CVD_Slope` and `Absorption_Score` carry the
measured null in their legend text, and `CLR_Hold_Age` records that a day-0 signal did not beat a
day-3 one out of sample.

**Degenerate windows no longer fire** (`CLR_MIN_CLV_SIGMA`). `clv` is bounded in `[-1, +1]`, so a
healthy trailing window has a sigma near 0.5. When an instrument's close location stops varying,
that sigma collapses and the z-score explodes — the study's largest reading was **15.8σ**, from a
window with sigma 0.02. Those bars were not extreme closes but a divide-by-a-small-number, and
they scored worst of any bucket measured. Windows below sigma 0.30 are now suppressed and report
`CLR_State = DEGENERATE`. Effect: max \|z\| falls from 15.84 to 2.96, 106 of 23,161 fires (0.46%)
disappear, and the fire rate moves 8.78% → 8.74%. `edge.py` applies the identical guard, since it
re-derives the z-score rather than calling the engine — without it the Edge Study would have
measured a rule the screener will not trade.

**Conviction is scaled against what the z-score can actually reach** (`CLR_Z_Cap`). The magnitude
term was `|z|/3`, which assumes the z-score reaches 3. Bounded `clv` puts the ceiling near **1.9**,
so the old scale pinned **80% of all fires below 0.70** and presented a 0.65–0.75 band as if it
were 0–1. Worse, it was a *pure* function of \|z\| — Spearman rho against \|z\| of exactly
**1.000000** — so the CONV column duplicated Close-Loc z instead of adding to it. Magnitude is now
\|z\|'s position between the firing threshold and `CLR_Z_Cap = (1 ∓ mean)/sigma`, each bar's own
arithmetic ceiling: exact, per-row, no fitted constants. Conviction spans 0.30–1.00 (interquartile
width 0.032 → 0.193, a 6x gain in resolution), and two bars at an identical \|z\| of 1.70 can now
read 0.42 and 1.00 depending on how much room their windows had (rho falls to 0.93). Frames
without `CLR_Z_Cap` fall back to the measured ~1.9 ceiling, so older cached frames still rank.

It is a **better description, not a validated forecast** — run back through the same study,
cap-relative conviction showed no out-of-sample discrimination either (0 of 8 slope tests). It is
displayed, and it ranks nothing.

**Confluence no longer counts one variable twice.** The score was
`|Corr| × normalised |fade score| × (0.5 + 0.5·Conviction)`. The middle term is \|z\|, and
conviction *was* \|z\| — so the weight compressed the ranking toward what the fade term already
said while presenting itself as an independent check. The conviction factor is removed; the score
is `|Corr| × normalised |fade score|`.

**Fixed: `edge.block_bootstrap_ci` crashed on thin slices.** Its `n_blocks < 2` guard sat *after*
the reshape that needed it, and `max(n_dates // block, 1)` turned "no whole blocks" into a claim
of one. Any slice spanning fewer dates than the horizon — a thin side, a short era — raised
`ValueError: cannot reshape array of size 5 into shape (1,10)` and took the whole Edge Study down.
The guard now runs first and returns `(nan, nan)`.

**Also corrected:** five tooltips and both docs still described conviction as
`|z| × class expectancy × cost gate`. The class-expectancy term was removed back in v6.1.0 — the
labels had been describing a formula the engine no longer ran.

---

## [v6.3.1] · 2026-08-11
### Engine Status Card · 2x4 Grid

The card's content is now a **2-column x 4-row grid** — eight cells, one fact each, replacing the
stacked label/value rows:

```
▲ BUY    +0.052        ◆ SELL    +0.009
HIT      57.5%         RESOLVES  ≥0.039
SAMPLE   80 syms       INDEP     11.6
TRIGGER  ±1.5σ · 10b   COST      3bp net +
```

The eight answer, in order: is there an edge on each side, how often was the signal right and
could this test even have detected an edge that small, on how broad a sample, and at what settings
and cost. Everything verbose moved into per-cell tooltips — the confidence intervals, `n_eff`, the
event and date counts, the studied date range and holdout split, the z-lookback, and the cost
basis. The sidebar gives each column ~145px, so values are held to ~12 characters; asserted in the
tests along with the 8-cell shape, so neither can drift.

Dropped from the card (all still in **System Data ▸ Edge Study**): the fire rate, the measurement
timestamp, the sell-side verdict label (the sell interval says it), and the reference prior.

**The Weekly caveat stays visible.** Compacting nearly buried it: the "extrapolated" flag had
become tooltip-only, which would have quietly promoted a structural analogue to a measured
setting. On Weekly the trigger cell is now labelled `TRIGGER ⚠ EXTRAP` and rendered amber.

---

## [v6.3.0] · 2026-08-11
### The Study Runs On Every Run · Nothing Left To Configure

**The Edge Study is no longer opt-in.** Whether the rule carries an edge on the universe in front
of you is not an optional extra — it is the thing that tells you whether to believe the signals —
so it is measured as part of every run rather than hidden behind a checkbox. The
"🔬 Edge Study" expander and its "Measure edge on the next run" control are gone; the sidebar now
has **no controls at all**.

**Cadence: measured on every run, computed once a day.** `ensure_edge_study` reuses a same-day
measurement and re-measures once the date rolls. This is not a compromise on "every run" — the
study reads completed bars and needs forward returns, so it excludes the forming bar. Two runs on
the same calendar day therefore read identical data and must produce a bit-identical answer;
re-measuring inside a day is a 15-year fetch for a result already held, and on a shared cloud IP a
good way to earn a yfinance rate-limit mid-screen. The date rolling is exactly when new bars can
change the answer, and that is when it re-measures.

A failure is recorded for the day rather than retried on every click, and the run proceeds on the
last measurement if there is one, or "not measured" if there is not.

**One progress bar per click.** When the study actually measures it takes the head of the bar
(0→35%) and the analysis renders into the tail of the *same* bar; when the measurement is reused
the analysis owns all of it. Correlation keeps its own multi-phase bar rather than nesting two
offset schemes.

**Fixed: the measured edge was leaking into conviction through the cost gate.** `cost_ok` had
begun answering from the study's measured *net* (gross minus cost), which fails on any universe
that measures no edge — so a `NO EDGE` verdict silently halved conviction. That is precisely the
hidden multiplier this design exists to refuse. The gate now asks a question about **cost only**:
is this universe's measured cost *charge* (`cost_bps/1e4 ÷ σ_h`) smaller than
`LARGEST_KNOWN_EFFECT`, the most this signal has ever been worth on any asset class? If the cost
exceeds that ceiling no plausible version of the edge survives it; if it does not, the verdict is
irrelevant to conviction. Regression-tested: a measured `NO EDGE` study now leaves conviction
**bit-identical** to the unmeasured case, while a prohibitive cost charge still gates.
`LARGEST_KNOWN_EFFECT` moved to `engine.py` as the single source of truth (`edge.py` aliases it).

---

## [v6.2.0] · 2026-08-11
### Named For What It Measures · Quieter Surface

**The engine has a real name.** It is **Close-Location Reversal (CLR)** — in the code, the
column names and the UI. The source indicator titles itself "SB v8 — CLOSE-LOCATION REVERSAL";
only the descriptive half was ever meaningful. "SB v8" was a family tag for a lineage of
session-breadth indicators whose core measure tested flat at p_bonf = 1.00 and whose surviving
variable turned out to have the opposite sign — a label naming a premise this engine refutes.
It is retained nowhere but the source filename.

Renamed throughout: `CLR_Z`, `CLR_CLV`, `CLR_State`, `CLR_Hold_Dir/Age`, `CLR_Score`,
`CLR_Rank_Pct`, `CLR_THRESHOLD/HORIZON/COST_BPS/Z_LOOK_*`, `add_clr_features`, `CLRSettings`.
The engine name lives in one place (`ENGINE_NAME` / `ENGINE_CODE`) so it cannot drift between
screens. The analysed-frame cache tag moved `sbv8` → `clr1`, since the column schema changed.

**Parameter sliders removed.** The threshold, hold horizon and round-trip cost are no longer
exposed. Every one is a measured plateau from the source study, so a slider only invited fitting
them to whatever universe was on screen — precisely what would destroy the credibility of the
measurement beneath it. The values still appear, as one read-only `Setup` row, because a reader
needs to know what fired. Defaults are unchanged.

**Two message boxes removed.** The sidebar's "Measured on your data: …" panel and the Action
Dashboard's measured-expectancy banner are gone. The verdict lives in the Engine Status card and,
in full, in **System Data ▸ Edge Study** — one place for the status line, one for the report.

**Engine Status card consolidated: eleven rows → six.** Buy interval, sell interval, power
(`n_eff` + minimum detectable effect), sample (symbols · years · independent names), setup, cost
gate. Dropped: the redundant sell-verdict row, the separate trigger and z-lookback rows (merged),
the fire rate and the static "entry: next session open" (both belong in the report, not the
status line).

**Fixed: the card lagged a measurement by one interaction.** The sidebar renders before the
analysis executes (single-pass render), so a study measured on a click did not appear until the
next one. The card is now painted into a placeholder and repainted when the study completes —
the same pattern the retired alpha-health passport used, reinstated for the right reason.

**Fixed (edge.py): `verdict()` could report a confirmed holdout as UNDERPOWERED.** It keyed the
underpower check off the full-era result alone, so if that slice dropped out — every symbol
failing the in-era baseline minimum, say — a holdout whose CI excluded zero was still reported as
underpowered. It now requires *every* measured era to be underpowered, and picks its reference
from whichever era exists rather than dereferencing a possibly-absent one.

**Tests.** The two AppTest suites now use separate disk-cache directories: the study cache is
shared across processes by design, so suites running concurrently were seeing each other's
studies. Assertions that targeted whole-page text now target the specific card, and the
threshold-invalidation test moved from driving a (now absent) slider to asserting the cache-key
contract directly.

---

## [v6.1.0] · 2026-08-10
### Expectancy Is Measured, Not Hardcoded

v6.0.0 shipped the SB v8 signal with the source study's per-class expectancy wired in as a
lookup of eight frozen constants, used to scale conviction. That was the weakest part of the
design and it is now gone from every operative path.

**Why it had to go.** Eight numbers from someone else's 39 instruments could not cover a
universe the study never touched (NSE F&O single names, NSE thematic ETFs, crypto); they applied
an *asset-class* claim to *instrument-level* decisions; they could not report that the edge had
stopped working, while the study's own headline is that it decayed 4x since the 1990s; and they
were unfalsifiable in-product — you could not check them against your own data. A screen that
announces "this asset class is unproven" on authority it never earned is not institutional
fidelity, it is inherited assertion.

**New module: `edge.py`.** Measures SB v8's out-of-sample expectancy on the user's own symbols,
at the **pre-declared** parameters, using the methodology that makes the source numbers
credible. Seven steps, each killing one specific way of fooling yourself:

1. **Event study at the declared horizon** — enter the bar after the signal closes, hold
   `horizon` (the study's EXEC-B). Not a continuous IC: a continuous position on this signal
   nets -0.48 Sharpe, so measuring that form answers a question nobody trades.
2. **Drift removal, within era** — subtract each symbol's own mean forward return, computed
   inside the era being measured. Without it every long signal on an equity universe in a bull
   market prints a profit and you have measured beta. Computing it *within* era also stops the
   discovery period's drift leaking into the holdout.
3. **Volatility normalisation** — divide by the symbol's own forward sigma, so FX, bond ETFs and
   small-cap equities land on one scale.
4. **Sign folding** — a buy scores positive when it beat the symbol's drift, a sell when it fell
   short, so both sides read "positive = the signal was right".
5. **Block bootstrap over DATES** — resampling contiguous blocks of whole dates handles the
   h-bar forward-return overlap (blocks) and the within-date cross-sectional correlation (whole
   dates) in one move. Vectorised via per-date sums, so 2000 resamples is milliseconds.
6. **Costs charged in the same units** — `cost_bps/1e4 / sigma_h`. This is why the edge dies on
   low-volatility instruments: 3bp against a 4% 10-day sigma is 0.008 vol units, against a 1%
   sigma it is 0.030. A per-class cost table could not express that.
7. **Power stated, never assumed** — `n_eff = (n_dates / horizon) x participation_ratio`, where
   the participation ratio is the eigenvalue-based effective number of independent names
   (`(sum L)^2 / sum L^2` of the correlation matrix), **measured from the data**. A minimum
   detectable effect follows from it.

**The CI decides, not a p-value.** Verdict ladder: `CONFIRMED` (holdout CI excludes zero and
survives costs) · `GROSS ONLY` · `DISCOVERY ONLY` · `NO EDGE` · `ANTI-PREDICTS` ·
`UNDERPOWERED`. That last rung is deliberate: when the MDE exceeds the largest effect ever
measured for this signal the test is vacuous, so no verdict is claimed. "We could not detect an
edge" and "there is no edge" are different statements.

**Conviction lost its expectancy term.** Now `|z| magnitude x cost gate`, and nothing else:

```
Conviction = clip(0.30 + 0.70·clip(|z|/3, 0, 1)) x cost_factor
```

The measurement is **reported, never applied** — a universe that measures `NO EDGE` still fires
every signal at full conviction and says so on screen. `engine.compute_ranking` no longer takes
an `iclass` parameter at all. The cost gate reads the study's measured net when one exists and
falls back to the source study's pooled ~7bp breakeven otherwise, reporting which basis it used
(`engine.cost_basis` → `measured` / `pooled prior (~7bp)`).

**Built for a 1 GB shared container.** The study needs ~15 years of history — the power
arithmetic is unforgiving: resolving an effect of `e` needs `n_eff ~ (1.96/e)^2`, so the
screener's own 900-day window resolves only ~0.10, i.e. nothing but the single largest effect
the source study ever found. Fetching 15y naively for a large universe OOMs. Three choices avoid
it, and the numbers are measured, not asserted:

| Approach | Peak memory, 80 syms x 15y | Projected, NIFTY 500 |
|:---|:---|:---|
| **Streaming + lean (shipped)** | **31 MB** | **~31 MB — flat in universe size** |
| Raw OHLCV frames held for the universe | 14 MB | ~90 MB |
| Full analysed panel (the naive version) | 556 MB (6.8 MB/symbol) | **~3,400 MB — hard OOM** |

The middle row is why "just hold the raw data" is not the answer either: it is affordable at 80
symbols but the *analysed* panel is what a naive implementation actually builds, and that scales
at 6.8 MB per symbol. Streaming is flat in universe size, which is the property that matters.

  * **Lean** — close-location z and forward returns only. No volume profile (a Python double
    loop, the app's slowest path), no regime engine, no order flow.
  * **Streaming** — chunks of 20 symbols fetched, reduced to event tuples, then released. What
    accumulates is ~44k event rows, not a panel.
  * **Sampled** — universes above 80 symbols are sampled with a seed derived from the symbol set
    (reproducible, and not biased toward one alphabetical/sector slice). Nearly free
    statistically because the participation ratio saturates well below 80. Reported, not hidden.

**Opt-in, then cached.** A checkbox in sidebar ▸ Edge Study runs the measurement as part of the
next RUN; the result caches to session state and, best-effort, to disk (`.sanket_cache/`, which
is ephemeral on Streamlit Cloud — a miss there is normal, never an error). Deliberately not
automatic: it is a deep fetch, and an unprompted one from a shared cloud IP is a good way to get
rate-limited mid-screen. A failed study is never fatal — the screen runs and the UI reads "not
measured".

**Changing a parameter invalidates the study.** The cache key includes `(z_look, thr, horizon)`,
so a study measured at 1.5σ is never served for a 2.5σ screen.

**UI: verdicts replace assertions.**
- Sidebar Engine Status shows the **measured** buy/sell edge with intervals, the power (`n_eff`
  and MDE), coverage, the participation ratio and the fire rate — or an honest "not measured
  yet" with the control to fix it.
- The Action Dashboard banner states the measured verdict for both sides, and when the verdict
  is not `CONFIRMED` it adds, in as many words, that signals still fire because this is a
  measurement and not a filter.
- New **Edge Study** panel in System Data: every side x era row with edge, CI, net, hit rate,
  events, dates, `n_eff` and MDE, plus the method and the labelled reference prior.
- The old `Class Edge` metric cards and the hardcoded scope warning are gone.

**Statistical validation** (`scratchpad/stats_test.py`, six properties):
- **Null calibration** — 12/12 trials cover zero on pure noise; zero false "edge" verdicts.
- **Signal recovery** — planted edges of 0.05 / 0.10 / 0.20 recovered as 0.058 / 0.105 / 0.197,
  each inside its CI.
- **Drift immunity** — with +16%/yr drift and zero planted signal the measurement reads +0.005
  (`NO EDGE`), while the *same events* without drift removal read **+0.178, 33x larger**. Step 2
  is load-bearing.
- **Participation ratio** — 39.1/40 for independent names, collapsing to 1.5/40 at beta 0.9.
- **Overlap honesty** — the block-bootstrap interval is **2.3x wider** than a naive iid
  resample, i.e. the dependence correction genuinely binds.
- **Underpower honesty** — a thin sample returns `UNDERPOWERED` with the MDE explanation rather
  than guessing.

**Also:** the universe→symbols dispatch, previously duplicated across the screener, the range
harvest and correlation, is now one `resolve_universe` function — the study must screen exactly
the symbols the screen shows, or the measurement would describe a different set.

---

## [v6.0.0] · 2026-08-10
### One Screening Condition — SB v8 Close-Location Reversal

A deliberate subtraction. The system now runs **one** signal, ported from
[`sb_v8.pine`](sb_v8.pine): the z-score of where price closes inside its own bar range. Two
events, and nothing else.

```
sb_clv = ((close - low) - (high - close)) / (high - low)
SB_Z   = z-score of sb_clv over the trailing 252 bars (52 weekly)

SB_Z < -1.5σ  →  ▲ BUY   (green triangle · weak close · fade up)
SB_Z > +1.5σ  →  ◆ SELL  (yellow diamond · strong close)
```

The sign is the finding: **a strong close predicts weakness**, so the fade of a weak close is the
buy. Measured on 39 instruments / 251,200 daily bars / 1993-2026, 66 Bonferroni-corrected tests,
holdout 2014-2026 opened exactly once. Discovery IC -0.0634 (z -7.96, p_bonf 1.2e-13) — the
strongest result in that study by four orders of magnitude, and negative.

**Removed — the momentum engine.** The 12-1 cross-sectional momentum ranker, the reversion
entry-timing overlay, `VOL_REGIME_MOM`, and the whole `_mom_*` / `_rev_*` feature family.
`engine.py` was rewritten from scratch around SB v8.

**Removed — Set A / Set B.** Both entry screeners are gone, along with `compute_signal_sets`, the
`long_cond`/`short_cond`/`*_comp` booleans, and the `LA_`/`SA_`/`LB_`/`SB_` age columns. They are
replaced by `BUY_Today…BUY_5d` and `SELL_Today…SELL_5d` — the same age-bucketing UI, now driven by
the single condition.

**Removed — the entire Intelligence layer.**
- The **Intelligence tab** (Alpha-Health Monitor) and the signal-aging reference.
- The **alpha-health monitor** itself: `_measure_trailing_ic`, `_ensure_alpha_health`,
  `_edge_state`, the Engine Status passport (`_passport_status_html` / `_refresh_passport` /
  `_render_model_passport_sidebar`), `engine.alpha_health`, `engine.cross_sectional_ic`, and the
  `alpha_health_*` / `opt_results` session state. Conviction no longer scales by a live IC reading.
- **Layer-2 Signal Intelligence** — `Intel_Confidence`, `Intel_Stars`, `Intel_Source`, and the
  ◆/◇ Intel cells on every table.
- **Layer-3 Meta Intelligence** — `Meta_Score`, `Meta_Tier`, `Meta_Source`, `Meta_Reason` and the
  **Meta Filter** (Off/Dim/Hide + threshold slider).
- The **Context / Entry** aging machinery: `_context_status`, `_cached_conf_series`,
  `_fire_bar_metrics`, `_active_model_sig`, and the `intel_windows` / `intel_fire_cache` session
  caches. (An `_entry_status` move-exhaustion read survives, rebuilt to key off the z that fired.)

**Consequence:** the pre-screen harvest pass is gone. A Single-Date run is now a single pass over
the universe with one progress bar, instead of a 0→40% edge-measurement harvest followed by a
40→100% screen.

**The instrument class is wired to the universe selector.** The Pine exposes instrument class as an
input because the edge does not hold everywhere; `engine.instrument_class` derives it from the
selected universe, so the expectancy the UI reports always matches the asset class on screen:

| Universe | Class | OOS edge | Hit | Established? |
|:---|:---|:---|:---|:---|
| US Indexes | US index / ETF | **+0.121** | 57.5% | **yes** |
| — | US sector ETF | **+0.068** | 54.9% | **yes** |
| India Indexes · ETF Index | India index | +0.089 | 51.9% | no (n=239, CI includes zero) |
| Global Indexes | International equity | +0.003 | 53.2% | no |
| Commodities | Commodity | +0.028 | 51.0% | no |
| Currency | FX | +0.035 | 51.9% | no |
| Global Macro | Rates / Credit | -0.003 | 51.1% | no |
| Crypto | Other / unknown | 0.000 | 50.0% | no |

The sidebar Engine Status card shows the class, its edge and hit rate, the trigger, the z-lookback
and the cost gate; a **scope warning banner** appears on the Action Dashboard whenever the active
class is not holdout-confirmed.

**New conviction model.** `|z| magnitude × class expectancy × cost gate` — and nothing else:

```
Conviction = clip(0.30 + 0.70·clip(|z|/3, 0, 1)) × class_factor × cost_factor
class_factor: 1.00 established · 0.75 CI-includes-zero · 0.55 nominally positive · 0.40 zero/negative
cost_factor:  1.00 within the class breakeven (~7bp pooled, ~10bp established), else 0.50
```

Deliberately absent: no per-name vol factor, no regime factor, no live-IC scaling. The Pine has no
such terms. Conviction is labelled a relative weighting, not a probability, in every tooltip.

**The SELL side ships with its caveat attached.** The source indicator labels the strong-close side
CAUTION rather than a short entry: its drift-free holdout was +0.0094 with a CI of
[-0.030, +0.052], i.e. it did **not** confirm out of sample. Sanket surfaces it as a sell signal as
configured, and that caveat travels with it into the Action Dashboard tab description, the Signal
Reference cards, the Excel legend, and `Signal_Reason`.

**Warmup is a refusal, not a fudge.** A symbol needs `z_look + 2` bars before it can carry a signal
(the Pine's own `dBars < zLook + 2` guard). Shorter histories are excluded from the screen with a
"warming up" count surfaced in the run stats and a specific empty-state message when the whole
universe is too short.

**Four Pine inputs exposed** in a sidebar expander with the measured rationale in each tooltip:
signal threshold (σ), hold horizon (bars), round-trip cost (bps). The z-lookback follows the
timeframe (252 daily / 52 weekly) and the instrument class follows the universe — neither is a knob.
All three parameters are folded into the analyzed-frame cache signature, so changing the threshold
invalidates cached frames rather than serving stale conditions.

**UI rebuilt around the two events.**
- Signal colours now match the indicator's own markers (`#00E676` buy triangle, `#FFA726` sell
  diamond), so the app and a TradingView chart read the same.
- Tables gained **Close-Loc z** (coloured by SB v8 meaning, not price direction), **Side** (▲/◆/—),
  **Conv**, and **Hold** ("day 3/10" through the measured window); they lost Intel, Meta and Context.
- Aged signals report **the z that fired them**, not today's — via a per-symbol `Z_Hist`.
- Action Dashboard: `▲ BUY Signals by Timing` / `◆ SELL Signals by Timing`, each with a
  strengthening/weakening trend read computed on |z|.
- Historical Range: buy/sell **breadth** charts and an `Avg Fired |z|` metric replace the L/S counts;
  forward-return labels moved to the SB v8 horizons (`Ret_1b/5b/10b/21b`).
- Correlation: `Trade Intelligence` → **Confluence Setups**; confluence is now
  `|Corr| × normalised |fade score| × (0.5 + 0.5·Conviction)`.
- Excel legend split into **THE SIGNAL** and **CONTEXT ONLY** blocks — the distinction matters more
  than the ordering.

**Weekly is flagged as an extrapolation.** The study was daily; `z_look` becomes 52 on Weekly (one
year, the closest structural analogue) and the Engine Status card says so.

**Retained as displayed context, never as signal inputs:** the regime engine (HMM + GARCH + CUSUM,
per-name risk context — the "Regime Intelligence Engine" header was renamed to stop implying
otherwise), the order-flow layer (inferred delta, CVD, `Delta_Z`, absorption, volume profile), and
the flow zone. `Delta_Z` and `SB_Z` are cousins, not duplicates: the former z-scores the
*volume-weighted* close location, the latter the raw close location. Only the latter is the signal.

**`research.py` is now legacy.** It documents the cross-sectional momentum study the *previous*
engine was built on and does not validate SB v8. The evidence for this engine is the
[`sb_v8.pine`](sb_v8.pine) header.

---

## [v5.1.0] · 2026-07-23
### Rebuilt Entry Screeners (Set A/B) + Data-Calibrated Intelligence Engine

Follows v5.0.0's momentum thesis with a ground-up rebuild of the two live signal sets and an
empirical recalibration of the conviction engine — every change driven by the `research.py`
harness, not priors.

**New Set A / Set B — long-only, edge-validated entry screeners.** The old delta-divergence
(Set A) and clamp-cross (Set B) signals carried no tradeable edge and are retired. Across two
out-of-sample sweeps (~130 candidate conditions, ranked by train[≤2021]/test[≥2022] consistency +
per-year stability + beat-the-momentum-baseline), two survivors ship:
- **Set A · Momentum Pullback-Resumption** — an uptrend (Close>SMA200, 12-1 momentum>10%) that
  dips below its SMA20 and closes back above it. +0.25% vs universe @5d, positive in both OOS halves.
- **Set B · Gap-and-Go Continuation** — an uptrend gaps up ≥1.5%, holds it (Close>Open), finishes
  near its 20-day high. **+0.99% vs universe @5d, t~2.2, positive in 9 of 11 years** — the strongest
  signal in the system, near-orthogonal to Set A. Upgraded from a weaker volume-surge candidate.

Both are **long-only** (the short side of every tested event anti-predicted) and framed honestly as
*entry-odds screeners*, not standalone portfolio alpha. Two structural findings from the sweeps:
momentum-*ignition* (buy strength) beat *accumulation* (buy weakness), and **every inferred-delta
condition failed** — confirming, a third time, that the OHLC-proxy delta stays pure context.

**Intelligence engine recalibrated from data.** `VOL_REGIME_MOM` was a prior that damped high-vol
names. A calibration study showed per-name high-vol momentum names return *more* (that's beta, not
edge) and per-name vol does not predict the cross-sectional edge — so the weights were **flattened
to near-neutral** (`{1.0, 1.0, 1.0, 0.85}`, keeping only a mild extreme-vol risk trim). The real
edge-timing is market-wide (momentum IC +0.056 calm vs +0.007 turbulent) and is already owned by the
**alpha-health monitor**. HMM / GARCH-regime / CUSUM remain display context and never touch the rank.

**System-wide copy + version alignment.** Terminal logging, progress labels, headers, footer, system
cards, tooltips, and legends updated from "reversion" to the momentum + Set A/B language. `engine.py`
untouched at the rank (momentum IC re-confirmed +0.025/+0.032/+0.048). Version → **v5.1.0**.

---

## [v5.0.0] · 2026-07-23
### Thesis Replacement — Reversion → 12-1 Momentum, and a Reproducible Research Harness

**The core edge changed, because a new harness proved the old one wasn't tradeable.** The prior
core (cross-sectional reversion) was accepted on a docstring; nothing in the repo could reproduce
its claimed IC. This release makes evidence a first-class artifact and follows it wherever it led.

**Added — `research.py`, a reproducible point-in-time research harness.** Pulls corporate-action-
adjusted OHLCV, builds candidate cross-sectional signals under a strict no-lookahead contract, and
reports rank-IC + t-stat, IC decay across horizons, cost-aware **non-overlapping** quantile
backtests, turnover, per-year stability, and a **shuffled-null control** (which returns IC ≈ 0,
confirming the harness doesn't manufacture edge). Run `python research.py` to regenerate every
number in the docs. This is the permanent spine — no more edges-in-docstrings.

**Finding — reversion is a cost trap.** On 100 NIFTY-100 names, 2016–2026 (adjusted): reversion
rank-IC is real (+0.029…+0.031 @1–2d, t ≈ 7, positive every year) but its edge lives at a 1–2 day
horizon with ~80% turnover, so after realistic costs the L/S book is **net negative** (≈ −23%/yr at
25 bps). It predicts; it cannot be harvested.

**Finding — 12-1 momentum survives costs.** The same harness found the edge: momentum IC *grows*
with horizon (+0.025 @5d → +0.032 @21d → +0.048 @63d), so a monthly long-only book turns slowly
(~21%) and clears costs — **~+6%/yr excess over the equal-weight universe, excess Sharpe ~0.6**,
robust to 25 bps. Caveats stated everywhere: the ~30% absolute is mostly beta (abs Sharpe 1.34 ≈
benchmark 1.29), momentum **decayed 2024–2026**, and the current-constituent universe inflates it
(survivorship). The old engine had deleted momentum for "anti-predicting" — a horizon error; it was
measured at short horizons where reversion dominates.

**Changed — `engine.py` rebuilt around momentum.** `add_alpha_features` (12-1 + 6-1 momentum;
`add_reversion_features` kept as an alias) and a `compute_ranking` that ranks on the robust-z of
momentum. Reversion is demoted to an `Entry_Timing` overlay (favour momentum longs that have pulled
back; ±10% conviction nudge, never the rank). `VOL_REGIME_MOM` **damps** momentum in HIGH/EXTREME
vol (where it crashes) — the inverse of the old reversion regime map. The **output-column contract
is unchanged**, so the UI renders without edits (`Rev_Score` now carries the momentum score).

**Changed — `sanket.py` wiring.** `_MAX_DAYS_BACK` 500 → 900 (12-1 momentum needs ~273 bars of
warmup); the `_mom_12_1` / `_mom_6_1` features flow through the live results dict **and** the
alpha-health harvest panel; `HOLD_HORIZONS` → `[5,10,21,42,63]`; the alpha-health monitor now reads
`Ret_5b` with a horizon-correct overlap haircut. All user-facing copy (Alpha-Health tab, engine
card, tooltips) updated from reversion to momentum.

**Validated end-to-end on real data.** Engine `Priority_Long` IC vs forward return: +0.025 (5d) /
+0.032 (21d) / +0.048 (63d). Alpha-health monitor functional and, on a mid-2026 check, correctly
read trailing IC ≈ −0.005 → floored conviction at 0.35, detecting the live momentum dormancy.

**Docs.** `ARCHITECTURE.md` and `README.md` rewritten to the momentum thesis using only
harness-reproducible numbers; version → v5.0.0.

---

## [v4.0.5] · 2026-07-07
### Removed the Dead Breadth Engine

**Removed `breadth_engine.py`.** It ran on every screener and harvest — fetching NSE sector-index
membership (a network round-trip per sector) and attaching three columns (`Universe_Breadth`,
`Breadth_Momentum`, `Sector_Rel_Breadth`) to every symbol — but **nothing consumed its output**.
The ranking engine (`engine.py`) never referenced any breadth column, and no table or chart
displayed them; the columns were carried into the results/harvest dicts and dropped. Its old
consumers — the "Path-A/B/C" tuner factor (F8) and the Layer-2 `breadth_align` feature — were
deleted with the WRCI/intelligence stack in v4.0.0, orphaning the computation. Removed the module,
its import, both build/attach call sites, the three columns from the live + harvest row dicts, the
`Universe_Breadth` entry in the fire-bar feature window, and the market-breadth console line.
No behavior change (nothing read it); saves a per-run sector-map fetch and per-symbol attach. The
flow-zone "Distribution / Accumulation Breadth" charts are unrelated (they count the `Condition`
column) and are unaffected.

---

## [v4.0.4] · 2026-07-07
### Set A = Mean-Axis-Confirmed Divergence · Unified Progress Bar · UI Polish

**Changed — Set A is now a delta divergence confirmed by the thrust's side of the mean axis.**
Dropped the three-way trigger (exhaustion + delta divergence + weekly 80% rule) in favor of a
single, cleaner condition: **bullish = rawBull** (inferred_delta.pine — close down on positive
inferred delta at a 3-bar low) **AND vwm > vwm_mean** (net thrust above the clamp.pine mean
axis, force turning up); **bearish = rawBear AND vwm < vwm_mean**. The mean-axis gate keeps
only divergences the thrust is confirming. Fires ~1.5% of bars per side; verified bit-identical
to an independent inline reference over 40 seeds. Removed the now-dead exhaustion, cooldown, and
80%-rule / prior-week-VA machinery (~90 lines) and the `cool_bars` param; `compute_signal_sets`
no longer takes `opn`. Cache tag `rev4`→`rev5`.

**Fixed — one continuous progress bar per run.** A Single-Date run previously showed TWO
sequential bars: the alpha-health harvest ran its own 0→100% bar, then the screener ran a second
0→100% bar. Now the harvest renders into the first 40% ("Measuring Live Edge") and the screener
into 40→100% ("Screening") of a SINGLE shared bar (cached-edge runs give the screener the full
0→100%). Same fix applied to Correlation mode (the harvest was spawning a second bar mid-run).
`run_timeseries_analysis` / `_ensure_alpha_health` gained `external_progress_slot` + offset/scale
so a caller can own the bar. All progress headers are now Title Case.

**UI/UX polish (no fidelity or thesis change).**
- **Motion grammar unified.** Replaced all 28 `transition: all` declarations — which animated
  every property including layout (width/padding), causing reflow jank and unintended tweens —
  with an explicit compositor-safe property set (`--motion-props`) on one easing curve
  (`--ease`) and three duration tiers (`--dur-fast/base/slow`). Visible animations unchanged.
- **Keyboard focus rings.** Added `:focus-visible` outlines on buttons, tabs, radios,
  checkboxes, and expanders (previously no visible keyboard focus at all). Shows only for
  keyboard nav, never on mouse click — resting/pointer visuals unchanged.
- **Ultra-wide cap.** `.block-container` max-width is now `min(98%, 2100px)` so data tables stop
  sprawling edge-to-edge on ultra-wide monitors; typical displays (≤~2140px) are unaffected.

**Docs / copy.** Purged remaining stale signal vocabulary (Momentum/Crossover/triangle-diamond
comments, "three signal classes A·B·C", "Correlation × Momentum" confluence subtitle) to reflect
the Delta-Divergence (A) / Clamp-Cross (B) sets.

---

## [v4.0.3] · 2026-07-07
### Set B = Clamp Cross · Honest Edge Badge

**Changed — Set B is now the VWM clamp cross.** Replaced the 6-filter confluence with a
single, precise event from `clamp.pine`: **bullish when VWM thrust crosses UP through the
lower clamp** (a selling-thrust impact absorbed back into the band), **bearish when it crosses
DOWN through the upper clamp** (buying-thrust absorbed). Same direction convention as the pine
(below-lower = selling = bullish) — it's the Set A exhaustion re-entry without the
price-still-pushing gate or the cooldown. Fires ~1.5% of bars per side (vs the previous
selective-confluence ~11% and the original loose ~73%). Verified bit-identical to an
independent inline clamp reference over 40 seeds. `SignalType` priority unchanged (A > B).
Removed the now-dead confluence machinery (squeeze percentrank + `_percent_rank`, absorption
B4, thrust-σ B1, CVD-band B5, RVOL B6, and the `conf_min`/`thr_z_min`/`cvd_dev_k`/`rvol_min`/
`sq_*`/`abs_*` params); `compute_signal_sets` no longer takes `rel_delta`/`rel_range`/
`cvd_slope`/`rvol`/`vah`/`val`. Cache tag `rev3`→`rev4`.

**Fixed — the alpha-health "EDGE ACTIVE" badge was knife-edge and oversold noise.** The badge
flipped ACTIVE↔WEAK at a single `trailing_ic > 0.01` cutoff, so a live reading of **+0.0102
(t≈1.0, statistically indistinguishable from zero)** rendered a confident green "EDGE ACTIVE".
An empirical study (210 real F&O names, 4.5y, leak-free) confirmed the current regime is
marginal/dormant, so the confident badge was misleading — and was the main source of the
"ranking feels wrong" experience (the contrarian worst-first ranking is *correct* — reversion
IC positive every full year 2021-2025, momentum backwards — but a barely-positive edge was
being labeled as strong). Fixes:
- `_measure_trailing_ic` now also returns a **t-stat** with a 3-bar-overlap significance
  haircut (Newey-West-lite), threaded into session + `opt_results`.
- New shared `_edge_state(ic, t)` classifier: "EDGE ACTIVE" requires IC ≥ 0.015 **and**
  t ≥ 1.5; a positive-but-insignificant IC reads **"MARGINAL — not significant"**, not green.
  Hysteresis via a wide neutral band so a boundary reading doesn't oscillate. Both the
  Intelligence tab and sidebar Engine Status card show the IC **with its t-stat**.

The reversion ranking direction and the alpha-health *multiplier* math are unchanged — this
is a truthfulness fix on how the edge is *labeled*, plus the Set B swap.

---

## [v4.0.2] · 2026-07-07
### Set B Selectivity — Confluence That Actually Filters

**Fixed:** Set B fired on ~73% of the universe (screenshot showed 205/207 long, 199/203 short
candidates flagged), making it useless as a "confluence" read. Root cause was structural, not a
mere threshold: 3 of the 6 filters were direction-labeled coin-flips — B1 tested only the thrust
*sign* (~50% of bars), B5 was a 50/50 `cvd>ma OR slope>0` OR (~66%), B6 was `RVOL>1` (~50%). With
three ~50-66% filters the expected count already cleared the `≥2-of-6` gate on most bars.

Made the loose filters selective and raised the gate to `≥3-of-6`:
- **B1** now requires thrust beyond ±0.5σ (`thr_z_min`), not just a sign.
- **B5** now requires CVD to deviate ≥0.5 band-widths (`cvd_dev_k`) from its 20-bar mean in the
  signal's direction — the same deviation band the flow `Condition` column uses — replacing the
  50/50 OR.
- **B6** now requires `RVOL > 1.3` (`rvol_min`), not `> 1.0`.

Measured effect on synthetic daily panels: per-side Set B fire rate **73% → ~11% of bars**
(~20% of names on any given day); Set A unchanged (~6%). Cache tag bumped `rev2`→`rev3` so
frames computed under the old loose Set B invalidate. All knobs are keyword args on
`compute_signal_sets` (loosen `conf_min`/`thr_z_min`/`rvol_min` to widen it again).

---

## [v4.0.1] · 2026-07-07
### Fidelity Pass — Regime-Engine Corrections, Pine-Faithful Signal Sets, Honest Copy

A full-system audit (every module read, statistical claims verified by simulation) followed by
a dependency-ordered fix pass. No scoring-engine (`engine.py`) changes — the reversion ranker
and alpha-health monitor were audited and found sound (no look-ahead: forward returns are NaN
until realized; null-input simulation earns no health; skilled-input simulation earns full).

#### Fixed — statistical / correctness
- **GARCH vol-regime inversion under sustained high volatility.** The variance recursion was
  clipped at 1.0 while the long-term mean tracked *unclipped* realized shock variance, so the
  current/long-term ratio collapsed and sustained high-vol stretches read **"LOW"** (verified:
  a simulated σ 0.5→2.5 jump read LOW on 100% of bars after ~60 bars). Since `Vol_Regime`
  scales conviction (HIGH 1.15 / EXTREME 0.55 / LOW 0.90), this inverted the regime tilt in
  exactly the regime where the reversion edge is strongest. The cap is now a pure numerical
  guard (25.0). Post-fix, the same simulation reads EXTREME/HIGH right after the jump and
  re-baselines to NORMAL (the detector is relative-to-own-norm by design). NOTE: the
  `VOL_REGIME_REV` weights were validated against the old labels — flagged in ARCHITECTURE.md
  for re-validation.
- **HMM label switching.** The online adaptation of the 3-state Gaussian emissions had no
  ordering constraint, so the "BULL" state's mean could drift below "BEAR"'s (31/200 simulated
  paths fully inverted; 127/200 broke ordering at least once), semantically flipping every
  Regime / HMM_Bull / HMM_Bear output thereafter. An identifiability projection now re-sorts
  states by emission mean (permuting stds, beliefs, the transition matrix, and recorded state
  labels consistently). Post-fix: 0/200 violations.
- **Correlation "Trade Intelligence" setups were unreachable.** The classifier matched Zone
  against the WRCI-era `OB/OS` names; the flow Condition emits `Accumulation*/Distribution*`,
  so LAGGARD/RUNAWAY/CONTRA could never fire (the tab always showed 0 setups). Re-mapped to
  the real zone vocabulary — and fixed a second latent defect exposed by the resurrection:
  the divergence-sign conditions contradicted the classifier's own rationale (a "laggard"
  required div > +2, i.e. *out*-performance). Signs now match the stated semantics.
- **Expected % / Div % now use beta, not bare correlation.** `expected = corr × target_move`
  silently assumed every symbol has the target's volatility, inflating implied moves for
  low-vol names ~2× in simulation. Now `beta = corr × (σ_sym/σ_tgt)` over the same lookback.
- **Meta Filter "Hide" was inert.** Hiding was gated on a `Meta_Active` column that the
  reversion engine never emits, so Hide mode never hid anything. The gate is removed — the
  engine's Meta score is always the live conviction fusion and may hide.
- **"Aggregate Signal Momentum" chart was a dead flatline.** It plotted the daily mean of
  Delta_Z (which concentrates within ±0.25) on a ±80 axis with ±20 "extreme" bands sized for
  the removed WT1 ±100 oscillator; the strengthening/weakening trend badge used a ±5 threshold
  on the same scale and was pinned to "Stable". Rescaled (±0.25 bands, autoscaled axis,
  0.5 trend threshold) and retitled "Aggregate Flow Skew".
- **Volatility Dynamics chart:** the High-Vol % trace was never assigned to the labeled right
  axis (`yaxis2`), crushing the change-point bars on a shared axis. Assigned.
- **"TOP x%" percentile cell** could display >100% for bottom-ranked names. Clamped.

#### Changed — signal sets (two same-day steps; the second is what ships)
- **Step 1 (superseded within the day):** Set A / Set B were first replaced with exact Pine
  ports of the *structural* divergences — Set A = structural CVD divergence
  (`inferred_delta.pine` `rawSBull`/`rawSBear`), Set B = structural thrust divergence
  (`clamp.pine` `rawDivBull`/`rawDivBear`) — verified bit-identical to a bar-by-bar
  Pine-runtime simulator (25 seeds × 500 bars). These fire at pivot *confirmation*, i.e.
  10–20 bars after the swing, which made "Today" mean "confirmed today", not "happened today".
- **Step 2 (final): LIVE same-bar Trigger/Confluence sets.** Set A (`long_cond`/`short_cond`)
  = TRIGGERS, any one fires: (1) thrust EXHAUSTION (`clamp.pine` `rawExhSell`/`rawExhBuy`,
  Relative mode, adaptive clamp width, incl. the 5-bar same-side cooldown — part of the pine
  signal definition), (2) bar-level DELTA DIVERGENCE (`inferred_delta.pine` `rawBull`/
  `rawBear`), (3) the weekly 80% RULE (open outside the prior week's re-binned value area,
  two closes back inside; once per week; self-disables on weekly-resampled frames, matching
  pine's `sessionable` gate). Set B (`*_comp`) = CONFLUENCE, fires when ≥2 of 6
  direction-matched context filters agree: thrust sign, clamp squeeze (width percentile ≤15
  or just released), value-area edge (rolling or prior-week), one-sided absorption
  (relDelta>1.8, relRange<0.6), CVD agreement, RVOL>1. `SignalType` priority is now
  A (trigger) > B (context). The order-flow ATR feeding `Rel_Range` switched from SMA to
  pine's RMA (`ta.atr`) for absorption parity; the analyzed-frame cache tag bumped
  (`rev1`→`rev2`) so frames computed under the old sets invalidate. Verified bit-identical
  to a literal bar-by-bar pine-style reference (12 seeds × 520 bars × 4 signal streams).
  Observed firing rates on synthetic daily data: Set A ≈ 5% of bars per side; Set B ≈ 65%
  per side at the ≥2-of-6 gate (a deliberate, loose context read — raise `conf_min` to 3
  in `compute_signal_sets` for tighter confluence).

#### Removed — dead weight
- The theme toggle: it rendered in a 0-height component iframe (invisible, unstyled) and its
  JS set `data-theme` on the iframe's own document — it never switched anything. Its CSS rules
  went with it (the `[data-theme="light"]` palette is retained but currently unreachable).
- Ten zero-call-site UI components (~300 lines) from prior engine generations, two unused
  `_zone_colors` dicts, unused legacy signal frames, four never-called `reset()` methods, a
  dead `"tuned"` rerun branch, unused imports/locals, and the never-rendered "Intel Flags"
  column config.
- Duplicate CSS `@keyframes pulse`/`shimmer` definitions — the later bolt-on copies silently
  overrode the design-system originals for every consumer (the progress dot had lost its scale
  pulse; the skeleton sweep ran backwards).
- Duplicate `VERSION`/`PRODUCT_NAME`/`COMPANY` constants in `ui/theme.py` (zero importers);
  `sanket.VERSION` is the single source of truth.

#### Docs / copy honesty
- Purged stale WRCI/momentum/absorption/self-tuning vocabulary from every user-facing surface:
  landing tagline ("WRCI Engine"), tab names, tooltips (incl. an "Intel Conf" tooltip that
  described a removed calibrated-probability model), the Meta-Filter banner's pointer to a
  sidebar section that no longer exists, and export/legend copy. The historical-dashboard
  breadth series are now labeled what they are (Accumulation % / Distribution %).
- `ARCHITECTURE.md`: new "Known limitations" section (alpha-health survivorship, trailing-IC
  null behavior, vol-regime weight re-validation, relative nature of the GARCH regime).

---

## [v4.0.0] · 2026-06-29
### The Honest Rebuild — Cross-Sectional Reversion, Evidence-First

**"Trade what the data says, not what the indicator says"**

A **complete replacement of the scoring engine**. Every prior ranking subsystem (the WRCI
oscillator, Conviction/Pulse, the HCI count, the AutoTune filter, the order-flow signal sets,
the asymmetric Priority Engine, and the 3-layer self-tuning Intelligence stack) was validated
on real NSE F&O data — and **removed**, because it did not predict forward returns. The system
was rebuilt around the one edge that *did* survive walk-forward, cost-aware testing:
**short-horizon cross-sectional mean-reversion.** The full thesis, validation, and design
rationale live in the new `ARCHITECTURE.md`.

#### Why (the evidence)
- On daily NSE F&O (147 names, 5y, ~170k symbol-days), the old momentum factor stack had a
  **negative** cross-sectional rank-IC (naked Priority IC ≈ −0.023, t ≈ −3.9). The Optuna
  calibrator **could not fix it** — its factor-weight bounds are non-negative, so against
  anti-predictive factors the best it can do is shrink to noise. The 3 Intelligence layers
  added no out-of-sample edge over naked Priority and were fragile.
- A simple **reversion** composite scores **IC ≈ +0.031 (t ≈ +8.5)**, positive every year
  2021–2025, strongest in HIGH-vol regimes. The factors carried real information all along —
  the old engine was simply pointed the wrong way.
- After realistic costs the raw signal only survives at multi-day holding, so the product is
  honestly framed as a **decision-support ranker**, not a costless high-turnover strategy.

#### New engine (`engine.py`)
- **Cross-sectional reversion score**: an equal blend of within-date robustly-z-scored
  (median/MAD), sign-flipped reversion features — ATR-normalized 2/5-bar returns, distance
  from the 5/10-bar MA, and 10-bar range position. Equal-weighted on purpose (a fitted weight
  vector did not beat it out of sample and invites overfit).
- **Live alpha-health monitor**: the system measures its *own* realized edge — the trailing
  cross-sectional IC of its score vs forward returns — and scales a global Conviction
  multiplier in `[0.35, 1]`. When reversion is dormant (as it was in 2026) the screen
  **stands down**: it still ranks, but at honestly low conviction. This is surfaced, not hidden.
- **Conviction** = tail-strength × alpha-health × vol-regime suitability; **Side** is the
  cross-sectional tail (oversold → Long, overbought → Short), so the shortlist is never empty.
- Emits the prior UI column contract (`Priority_*`, `Intel_Confidence`, `Meta_*`) under new
  reversion semantics, so every table and card renders unchanged.

#### Removed
- **Deleted modules**: `priority_engine.py`, `intelligence.py` (Optuna calibration, per-set
  logistic, Meta fusion, asymmetric factor scoring, profile persistence). Removed the entire
  WRCI math library from `sanket.py` (EMA/HMA/WMA/VWMA/ALMA/RMA, `f_smooth`, linreg, RSI, the
  Ehlers AutoTune band-pass + its Numba JIT shim) and the WRCI-oscillator divergence detector.
- **Deleted indicators**: `wrci.pine`, `count.pine`, `Order Flow.pine` — they implemented the
  removed architecture and have no parity with the new (inherently cross-sectional) engine.
- **Dropped deps**: `optuna`, `numba`, `filelock` (all served calibration / JIT / profiles).

#### Retained
- The **regime engine** (HMM / GARCH / CUSUM) and **breadth engine** as order-flow-agnostic
  risk/regime context that conditions conviction.
- **Order-flow** (inferred delta / CVD / POC / value-area / absorption) as **descriptive UI
  context only** — validated to add zero cross-sectional ranking IC, so it informs the trader
  but never the rank.

#### UI / UX (identity preserved, copy made honest)
- "Intelligence Center" tab → **Alpha-Health Monitor** (trailing IC, edge state, conviction
  scaling). "Model Passport" sidebar → **Engine Status**. Signal guide, landing cards, table
  tooltips, terminal phases (`REVERSION RANKING`, `EDGE MEASUREMENT`), and progress labels all
  updated to reversion semantics. Layout, CSS, color system, and information hierarchy unchanged.

#### Documentation
- New `ARCHITECTURE.md` (thesis + validation + honest limits). README fully rewritten.

---

## [v3.5.0] · 2026-06-02
### Breadth Intelligence — Market & Sector Advance/Decline as a Three-Axis Edge

**"The Tape Joins the Engine"**

A feature release that folds advance/decline **breadth** into the ranking + intelligence stack along **three orthogonal axes**, from a single shared engine. Breadth is derived from the universe close panel the screener already holds (`get_universe_data`), so there is **zero new data dependency** — the same advances/declines the market shows are now read by the engine. A universe-wide breadth value is a *timing/regime* signal (one number per date), not a stock-discriminating one, so it deliberately enters in three different places rather than as a naïve cross-sectional factor (which would be inert — identical for every stock on a date → zero cross-sectional IC).

#### Features
- **Breadth Engine** (`breadth_engine.py`, new): ports the Hemrek "Relative Breadth" oscillator — EMA(10)-smoothed `A/(A+D)` blended with six Fibonacci-period SMAs (~[0,1], 0.40/0.50 oversold/overbought bands) — and adds `Breadth_Momentum` (3-bar) plus **sector-relative breadth** (`Sector_Rel_Breadth = sector_breadth − universe_breadth`, de-meaned so it's orthogonal to the market level). Built once per run from `data_dict`; attached identically in the live-screener and calibration-harvest paths so train and apply features match bar-for-bar. Self-tested.
- **Path A · Market-breadth regime tilt** (`priority_engine.py :: _breadth_tilt`, in `compute_priority`): a **bounded per-side multiplier** on final priority — `long ×(1+α·b)`, `short ×(1−α·b)`, where `b∈[-1,1]` blends breadth level + momentum and `α=0.20`. Breadth is uniform within a date, so this rescales **long-vs-short exposure** without reordering either side (within-side rank is invariant to the tilt — verified). Tilt is bounded to `[0.80, 1.20]` so it can never dominate the calibrated factors. Not IC-calibratable (zero within-date variance) → fixed, not searched.
- **Path B · Breadth confidence feature** (Layer 2): new `breadth_align = dir·(Universe_Breadth − 0.45)` in `CONF_FEATURES` / `signal_conf_features` — a long fired into an advancing tape scores positive, a short into a strong tape negative. A legitimate *temporal* feature (market-wide is fine for a per-signal classifier). Flows through `calibrate_signal_confidence` automatically (persisted in `feature_names`; name-aligned at predict, so old models still score).
- **Path C · F8 sector-relative breadth factor** (cross-sectional): `beta_F8_breadth_long/short` added to the inner score, the IC tuner kernel (`_PrecomputedDataset.M` → 7 factors, `_evaluate_ic`), and the Optuna search space. Because F8 is de-meaned against the market it varies across the cross-section (stocks in out-participating sectors rank up) and **can earn real IC** — unlike F7, it's searched by default (`enable_f8=True`), with the gate retained so it can be pinned to 0 if validation shows no edge. Sector map built from NSE sectoral-index membership (India universes only; fail-fast + cached, degrades to Path-C-off elsewhere so the screener is never stalled by breadth).
- **Intelligence-tab UI**: the **Active Weights** table now lists **F8 · Breadth** (a live calibrated factor, no probation tag) alongside F1–F7; the Optuna fANOVA importance chart surfaces F8's searched params automatically. A new **Fixed · Structural** section shows the Path-A **Breadth Tilt α** (long/short) with its implied `×[0.80, 1.20]` exposure band, explicitly flagged as *not calibrated* so it isn't mistaken for a tuned weight.

#### Design discipline
- **No double-counting**: Path C uses *sector minus universe* breadth, keeping it orthogonal to Path A's market-level tilt; Path A and Path B both condition on the same tape but on different stages (exposure scaling vs per-signal confidence), and Path B must prove marginal AUC under the existing probation gate. The self-regulating mechanisms (Optuna IC search for F8, Layer-2 calibration for `breadth_align`) shrink breadth toward zero automatically if it has no edge — so "default-on" is safe by construction.
- **Pine parity unaffected**: breadth is a market-wide / cross-sectional concept with no single-symbol equivalent, so — like Layer 3 — it is Python-only and `wrci.pine` carries the version stamp only. 1:1 indicator parity is preserved.

#### Versioning
- **Unification to `v3.5.0`** across `sanket.py`, `ui/theme.py`, `logger.py`, `breadth_engine.py`, `wrci.pine`, `count.pine` (stamp), `README.md`, and `LICENSE`.

#### Documentation
- **README**: new `breadth_engine.py` in the project structure; line counts refreshed — `sanket.py` (6,910), `priority_engine.py` (1,041), `intelligence.py` (807), `breadth_engine.py` (292).

---

## [v3.4.1] · 2026-06-02
### WaveTrend Parity Patch — `ci` Denominator Guard

**"1:1, To The Letter"**

A parity patch that brings `wrci.pine` into exact textual agreement with the `sanket.py` engine. A full line-by-line audit of the indicator against `run_full_analysis` / `compute_signal_sets` confirmed both sides are already in 1:1 functional parity across every engine — WaveTrend, Liquidity, AT Filter (Ehlers AutoTune), Conviction, Pulse, the Hemrek Count (HCI) trend gate, and all three signal sets (A · Momentum, B · Crossover, C · Threshold) with identical gates, parameters, and defaults. The audit surfaced a single source-level divergence: the WaveTrend channel-index (`ci`) zero-deviation guard was floored differently on each side. Output is unchanged on every real-data bar; the patch only closes a divergence that could appear on a pathologically flat series.

#### Fixes
- **WaveTrend `ci` guard aligned** (`wrci.pine §3A`): `(ap − esa) / (0.015 * math.max(d, 1e-9))` → `(ap − esa) / math.max(0.015 * d, 1e-6)`, matching `sanket.py :: run_full_analysis` exactly. The Pine form floored the raw deviation `d` (effective denominator floor ≈ 1.5e-11); the Python form floors the whole denominator at 1e-6. On real bars `0.015·d` dominates both guards, so screener and chart values are identical — the change only removes a ~6× divergence in the regime where `0.015·d < 1e-6` (near-flat / synthetic series). No engine, signal-logic, gate, parameter, or API change otherwise.

#### Versioning
- **Unification to `v3.4.1`** across `sanket.py`, `ui/theme.py`, `logger.py`, `wrci.pine`, `count.pine`, `README.md`, and `LICENSE`.

#### Documentation
- **README**: version strings refreshed to `v3.4.1`; project-structure line counts corrected to the current files — `sanket.py` (6,876), `priority_engine.py` (976), and `wrci.pine` (529, up from the stale 461 figure that predated the HCI / AT-Filter trace additions already present in the indicator).

---

## [v3.4.0] · 2026-06-02
### Meta Intelligence — The Final Intelligence Layer

**"The Final Layer"**

A feature release that upgrades **Layer 3** from a user-set threshold on a single confidence scalar into a calibrated, walk-forward-validated **meta intelligence** model. Layer 3 now *fuses* the two informationally-orthogonal views the earlier layers keep separate — the **cross-sectional Priority rank** (`compute_priority`) and the **per-signal Intel confidence** (Layers 1/2, per-symbol) — into a single `Meta_Score`, a 0–3 tier, and a human reason. Like the rest of the stack it is **probation-gated**: it may reorder/filter only when it has demonstrated out-of-sample edge, otherwise it stays advisory. `wrci.pine` carries the version stamp only — Layer 3 is a Python-only post-ranking layer with no Pine equivalent, so 1:1 indicator parity is unaffected.

#### Features
- **Layer 3 · Meta Intelligence** (`priority_engine.py`): `META_FEATURES` (rank percentile, confidence, their interaction, is-calibrated), `meta_conf_features`, `predict_meta_intel`, `set/get_active_meta_model`, and `compute_meta` → adds `Meta_Score` (0–1), `Meta_Tier` (0–3, fixed bands), `Meta_Source` (`meta`/`fallback`), `Meta_Active`, `Meta_Reason`, `Meta_Spread`. With no active model it falls back to `rank × confidence` (advisory).
- **Meta Intelligence calibrator** (`intelligence.py :: calibrate_meta`): materializes cross-sectional Priority on the harvested panel via a per-date `compute_priority` pass (the panel carries Intel confidence but not rank), fits a logistic on the same magnitude-aware directional-return-past-deadband label used by Layer 2, and reports out-of-sample diagnostics. New `_spearman_ir` helper computes the cross-sectional rank-IR (direction-signed, matching the Priority Engine's IC methodology).
- **Probation gate**: the model is `active` (allowed to reorder + Hide) **only if its OOS rank-IR beat naked Priority's** rank-IR and is positive; otherwise advisory (annotates, never hides). Same discipline that gates F7 and the Layer-2 filter.
- **Abstention**: when today's cross-section shows no spread in the Meta score, the screen falls back to the raw Priority order and labels it as such.
- **UI surfaces**: a new **`Meta`** column in the Action Dashboard, Priority Ranking, and Signal Strength tables (tier-banded fused score, ◆ calibrated / ◇ fallback); an **Intelligence-tab Layer-3 panel** reporting Meta-IR vs naked-Priority-IR, edge delta, AUC, and active/advisory status.

#### Behavior Changes
- **Layer-3 filter is now the Meta Filter**: the sidebar Off / Dim / Hide control and threshold act on the fused `Meta_Score` instead of `Intel_Confidence`. Today's fired signals filter by the Meta score; aged signals fall back to fire-bar Intel. An **advisory** meta model dims but **never hides** (probation guard); the threshold auto-seed prefers the meta AUC, then the Layer-2 AUC, then 0.45.
- **Profile artifacts**: each profile now persists a third model, `meta_intel`, alongside `weights` and `signal_conf`. Threaded through `save_profile` and every activation/import site via `set_active_meta_model`.
- **Calibration runner**: `run_priority_optimization` learns and logs the meta model (meta-IR vs priority-IR + active flag) right after Layer 2; `run_screener_analysis` applies `compute_meta` after `compute_signal_confidence`.

#### Versioning
- **Unification to `v3.4.0`** across `sanket.py`, `ui/theme.py`, `logger.py`, `wrci.pine` (stamp only), `README.md`, and `LICENSE`. (The prior `v3.3.0` changelog entry had shipped without the code version strings being bumped; this pass brings every component even.)

#### Documentation
- **README**: new **"The Intelligence Stack (Layers 1–3)"** section documenting all three layers, the probation/abstention discipline, and the Meta Filter; result-tabs and per-row output updated for the Intel + Meta columns; architecture blurbs and project-structure line counts refreshed.
- **LICENSE**: restriction §5 IP enumeration extended to the multi-layer intelligence stack (signal-confidence + meta intelligence calibration).
- Line counts: `sanket.py` (6,835), `priority_engine.py` (970), `intelligence.py` (793), `wrci.pine` (461), `logger.py` (226).

---

## [v3.3.0] · 2026-05-30
### Liquidity Engine, Inline Self-Tuning & Data-Source Hardening

**"Flow & Folded Intelligence"**

A feature release that adds a microstructure Liquidity engine and its per-set kinematic gates, folds the Self-Tuning calibration into the screener run (no separate mode), and hardens the F&O / index data sources. `wrci.pine` and `sanket.py` kept in 1:1 parity throughout.

#### Features
- **Liquidity Engine (microstructure flow)**: new ±100 oscillator (volume-weighted intrabar spread vs. multi-bar price impact → clipped z-score → sigmoid), with `liq_vel` (velocity) and `liq_accel` (acceleration). Added to both `wrci.pine` (§3B) and `sanket.py` (`run_full_analysis` → `Liquidity_Osc` / `Liq_Vel` / `Liq_Accel`), with a zero-volume divide guard on the Python side.
- **Inline, one-pass Self-Tuning**: the standalone "Intelligence (Self-Tuning)" analysis mode is **removed**; harvest + Optuna calibration now run inline on the **Single Date / Pulse** screener via `_ensure_intel_weights()`. Reuses a profile already calibrated **today** for the `(universe, index, timeframe)`; otherwise harvests a lookback (~2y daily / ~3y weekly) and calibrates, then ranks the screen with the tuned weights. Sidebar **Self-Tuning Intelligence** expander (below the Model Passport) carries trials / split / **Force recalibrate this run**.
- **Intelligence result tab**: Single-Date results gain an **Intelligence** tab (Train/Val IR, stability, factor-importance fANOVA chart, active-weights table) and a **Priority Rank** sub-tab listing the full universe by tuned priority (bull/bear aware).
- **NseKit F&O source**: F&O constituents now fetch via NseKit's official `underlying-information` endpoint as the primary source (survives datacenter-IP blocking), ahead of the legacy `equity-stockIndices` paths.

#### Behavior Changes
- **Per-set kinematic liquidity gates** (parity across `wrci.pine` + `sanket.py`): Set A & B require liquidity **level** (`Liquidity_Osc` same-signed); Set C requires liquidity **velocity** (`Liq_Vel`); Set D requires liquidity **level + acceleration** (`Liquidity_Osc` & `Liq_Accel`). Net effect: fewer, flow-confirmed signals.
- **Set C Δ-polarity gate**: Threshold now also requires `Conviction Δ` / `Pulse Δ` polarity (it previously omitted it), matching Sets A/B/D.
- **WT2 signal line = configurable MA, ALMA(20) default** (was SMA-4), plumbed through the sidebar/screener (`wt2_len`, `wt2_type`).
- **Profile key now includes timeframe**: profiles are keyed per `(universe, index, timeframe)` so daily and weekly weights no longer collide.

#### Fixes
- **F&O list correctness**: legacy `SECURITIES IN F&O` paths now skip the leading index-aggregate row (off-by-one phantom ticker) and de-duplicate; the NIFTY-500 fallback is flagged as a superset rather than reported as a clean F&O fetch.
- **Index-constituent resilience**: archive-CSV fallback tries both `archives.nseindia.com` and `nsearchives.nseindia.com`.
- **Model Passport refresh**: after a fresh inline calibration the Passport updated only on the next interaction; a guarded post-results `st.rerun()` now refreshes it in the same run (results are already persisted, so no recompute and no re-tune).
- **Streamlit deprecation**: all `use_container_width=True` replaced with `width='stretch'`.

#### Documentation
- **README**: added the Liquidity Engine core component + Micro Phase; corrected WT2 to configurable ALMA; reframed Intelligence as inline (no separate mode) with the new first-run workflow; renumbered Analysis Modes (Intelligence mode removed); fixed the profile key to `(universe, index, timeframe)`; Sets A–D table now lists each set's liquidity gate.
- **Docstrings/comments**: `compute_signal_sets` docstring documents the per-set liquidity gates; stale "Intelligence mode" references in the bulk-range comment and the legacy-profile import warning updated.
- Line counts: `sanket.py` (6,117), `wrci.pine` (523), `intelligence.py` (411), `priority_engine.py` (381).

---

## [v3.2.1] · 2026-05-21
### Set A Δ-Polarity Gate & Signal Engine Refactor

**"Symmetric Conviction"**

Behavior-changing tightening of the Momentum signal gate plus a focused refactor of `sanket.py` to extract long-lived inline blocks and surface the sidebar return as a typed dataclass. Pine indicator (`wrci.pine`) updated in lockstep to preserve 1:1 parity.

#### Behavior Change — Set A
- **Δ-polarity gate added to Set A** (Momentum): WT1/WT2 crossings now require `Conviction Δ` and `Pulse Δ` to be the same sign as the trade direction (long: both > 0; short: both < 0). Brings Set A in line with the gate already used by Sets B and D. Net effect: fewer but better-confirmed Set A signals; historical Set A counts will drop. The opposite-side Set B veto (long A blocked when B-short fires, and vice versa) is retained on top of the new gate.
- **`wrci.pine` synchronized**: Pine `momentum_long` / `momentum_short` now carry the same Δ gate, preserving 1:1 mathematical parity between the Python screener and the TradingView indicator.

#### Refactor (No Behavior Change)
- **`compute_signal_sets` helper extracted**: Sets A/B/C/D logic and the zone `Condition` column moved out of `run_full_analysis` into a dedicated function with a docstring explaining each set's predicate, gating, and the load-bearing `np.select` ordering for the zone label.
- **`SidebarState` dataclass**: `render_sidebar()` now returns a typed dataclass instead of a 16-element positional tuple. The data flow from sidebar to `main()` is name-keyed; new inputs no longer require updating a tuple unpack.
- **Shared HTML-builder palette helpers**: `_side_palette`, `_signed_color`, `_delta_arrow`, and `_GREEN` / `_RED` constants dedupe the green/red and arrow ternaries that were repeated across `_build_confluence_table_html`, `_build_signal_table_html`, `_build_narrative_table_html`, and `_build_signal_strength_table_html`.
- **Redundant imports removed**: Four local `import html as html_module` lines deleted — the top-level `import html` covers all `html.escape` callsites. Dead `from io import BytesIO` removed (all callers go through `io.BytesIO()`).

#### Documentation
- **README Signal Hierarchy table rewritten**: Sets B, C, D descriptions now accurately reflect the regime-filter crossover, signal-line-validated zone entry, and regime-zero-cross triggers respectively (previous text described unrelated logic).
- **README search-space breakdown corrected**: Now correctly enumerates 12 betas + 4 gammas (reversion + divergence, each side) + 5 tier multipliers = 21 dimensions.
- **README profile JSON example fixed**: Uses real field names (`val_score`/`train_score`/`sensitivity`/`tier_A_mult`) and the actual `" · "`-joined composite key format.
- **README line counts refreshed**: `sanket.py` (5,928) and `wrci.pine` (412).
- **`ui/components.py` Signal Types Reference rewritten**: Sets A and B descriptions match the actual triggers; Set D card added (CSS class `.signal-type.squeeze` already existed in `theme.css`, but the HTML card was missing).
- **Mislabeled comments fixed**: Two `# Set C: Momentum` comments at `sanket.py:2402-2408` and `sanket.py:5147` corrected to `# Set A: Momentum` (these labelled the legacy `L_`/`S_` alias columns, which read `long_cond` / `short_cond` — Set A's columns, not Set C's).

---

## [v3.2.0] · 2026-05-09
### System Hardening, Fidelity & UI Polish

**"Precision Instrument"**

Comprehensive institutional-grade hardening pass across the full stack — data correctness, multi-session isolation, calibration reliability, and terminal UI smoothness. No surface-level UX changes; all improvements are under-the-hood quality and fidelity improvements.

#### System Architecture
- **Per-session weight isolation**: Active weights now stored in `st.session_state["active_weights"]` per session, eliminating cross-user bleed when the app is deployed for multiple users simultaneously
- **Smart data registry**: TTL-aware fetch cache keyed by universe + date — avoids redundant OHLCV fetches across mode switches (15 min during market hours, 90 min outside)
- **Registry DataFrame copies**: Registry stores `.copy()` of each DataFrame, preventing downstream mutations from silently corrupting cached data
- **Reproducible calibration**: Optuna TPE sampler seeded with `seed=42` — calibration results are now reproducible across identical inputs
- **`HOLD_HORIZONS` constant**: Fibonacci-spaced horizons `[2, 3, 5, 8, 13]` extracted to `priority_engine.py` as a single source of truth, imported by `sanket.py` and `intelligence.py` — previously hardcoded in five separate places

#### Correctness Fixes
- **L/S Ratio division guard**: Long/Short signal ratio now emits `NaN` instead of `Inf` when short signal count is zero
- **Divergence order scaled to timeframe**: `argrelextrema` order parameter set to `2` for weekly and `3` for daily data — was fixed at `3` regardless of timeframe, causing missed weekly divergences
- **Regime detector warmup**: HMM state estimator now runs a 20-bar warm-up period before recording signal history, preventing false regime transitions at the start of the analysis window
- **ymax NaN/Inf guard**: Bar chart y-axis maximum now guarded against `NaN`/`Inf` values that caused silent chart rendering failures on short date ranges
- **Confluence score clipped**: `Confluence_Score` clamped to `[0.0, 1.0]` on both calibrated-priority and fallback paths — previously could exceed 1.0 on wide-spread cross-sections
- **% Change Since sentinel**: Percentage-change-since-analysis field now uses `None` sentinel instead of `0.0` when the analysis date equals the latest available date — eliminates spurious 0.00% displays

#### Calibration Improvements
- **Overfit detection split**: Separated `low_ir` (Val IR ≤ 0) and `overfit` (Train IR >> Val IR) flags — both are now detected independently with distinct user messages
- **Quality Check card**: Fourth metric card added to Calibration Diagnostics showing `No Edge` / `Overfit` / `Quality OK` status with semantic color coding
- **Small universe warning**: Calibration warns when average symbols per date falls below 20 — IC-based ranking is statistically unreliable on sparse cross-sections
- **Exception logging**: All `except: pass` patterns replaced with typed exception logging via `console.detail()` — silent failures are now surfaced in the terminal

#### Display & Data Quality
- **Run stats header**: Results header now shows total universe size, symbols fetched, analyzed, and failed — provides context that was previously invisible
- **Column display rename**: Result table columns use human-readable names (`Priority_Long_pct` → `Long Priority %ile`, `F1_PriceMom` → `Price Momentum`, etc.)
- **Widget state persistence**: All sidebar widgets keyed with `sb_*` session-state keys — widget selections persist across reruns without unexpected resets
- **Timeframe-aware passport**: Calibration profile keys now include timeframe — daily and weekly calibrations are stored and loaded independently under the same universe

#### UI Smoothness (No Visual Changes)
- **Skeleton shimmer suppressed**: `[data-testid="stSkeleton"] { display: none !important }` eliminates the native Streamlit shimmer that briefly appears between a button click and the first progress bar render
- **CSS loading cached**: `@st.cache_resource` on `_load_theme_css()` — the 4,300-line `theme.css` is read from disk once per process; subsequent reruns pay zero I/O cost
- **Equal-height metric cards**: `:has(.metric-card)` CSS block extends the flex chain through `element-container` and `stMarkdownContainer` — metric card rows are now equal height on all pages (Single Date, Pulse Narrative, Calibration Diagnostics, Historical Range, Intelligence, Correlation) regardless of content length or screen size

---

## [v3.1.0] · 2026-05-07
### Documentation & Version Unification

**"Uniform Signal"**

Version alignment pass bringing all system components — main application, UI theme, logger, and Pine Script indicator — to a single canonical version string. Accompanied by a full documentation rewrite.

#### Changes
- **Version unification**: `sanket.py`, `ui/theme.py`, and `logger.py` all bumped to `v3.1.0`, matching the existing `wrci.pine` indicator version
- **README rewrite**: Complete documentation overhaul — architecture deep-dive, engine internals, factor math, signal hierarchy, intelligence calibration workflow, deployment guide, profile structure reference
- **CHANGELOG rewrite**: Full version history reconstructed from v2.0.0 to present with accurate release notes
- **LICENSE update**: Product version updated to `v3.1.0`

---

## [v3.0.0] · 2026-05-06
### Production Calibration Release

**"The Asymmetric Engine"**

First production-grade release of the asymmetric Priority Engine with Bayesian self-tuning. Separated long and short factor betas, introduced per-universe profile persistence, and shipped the Intelligence Center UI.

#### Features
- **Asymmetric Priority Engine**: Separate `beta_*_long` and `beta_*_short` weights for all six factors — the system no longer assumes long/short symmetry
- **Intelligence Center**: Full Optuna TPE calibration workflow surfaced in UI — trial count control, live progress, val IC display, parameter importance chart
- **Model Passport**: Sidebar panel for viewing, exporting, importing, and deleting calibration profiles per universe
- **fANOVA Sensitivity Analysis**: Post-calibration parameter importance ranking using Optuna's fANOVA implementation
- **Per-Universe Profile Auto-Loading**: `load_profile_for()` auto-selects the matching profile when the user switches universe
- **F&O Sample Profile**: Seed calibration (`profiles/fno.json`) with pre-optimized weights for NSE F&O universe (val IC: 0.1556)
- **Legacy Profile Migration**: `_maybe_migrate_legacy_profile()` handles v1 → v2 key format upgrade

#### Internals
- **`_PrecomputedDataset`**: Pre-computes weight-invariant arrays before Optuna trials begin — ~50× speedup over per-trial recalculation
- **L2 regularization**: Added to `_evaluate_ic()` to prevent weight inflation in low-signal regimes
- **Change-point penalty**: Regime shift detection now applies a damping multiplier at structural breaks

---

## [v2.2.0] · 2026-05-05
### Obsidian Quant Transformation & Mathematical Parity

**"The Obsidian Quant Transformation"**

Final synchronization pass between the Python screener and the TradingView indicator. Achieved 1:1 mathematical parity across all calculations. Applied the Obsidian Quant design system terminal-wide.

#### Features
- **1:1 Mathematical Parity**: Unified HMA, WMA, and Linear Regression endpoint calculations across `sanket.py` and `wrci.pine` — screener signals now match chart signals exactly
- **Pulse Engine (v3)**: Implemented abnormal acceleration detection — 3-bar velocity modulated by 20-bar volatility Z-Score, with volume factor (`tanh(volZ/2)`) and price-action factor
- **Obsidian Quant UI**: Applied the full Obsidian design language — `#1a1a1a` background, JetBrains Mono data font, Syne display font, glass-morphism metric cards, staggered entrance animations
- **Pulse Narrative Matrix**: 4×4 state grid (SURGE/FIRM/SOFT/CRUSH × LEAD/DEEP/LIGHT/HOLLOW) for per-bar signal interpretation
- **Global Macro ETFs**: Expanded asset coverage to include global bond ETFs and treasury instruments
- **Fractal MTF Anchoring**: Integrated daily and weekly macro-regime context for tactical signal filtering

#### Fixes & Optimizations
- **VWAP Accuracy**: Refactored to ratio-of-sums instead of discrete averaging — eliminates accumulation drift
- **Signal Gating**: Hardened mutual exclusivity rules for Sets A–D — no double-firing on same bar
- **Anti-Clustering**: Enhanced pattern matching with anti-clustering logic to prevent redundant analog matches
- **Colorama Compatibility**: Fixed ANSI color rendering on Windows 10+ terminals via explicit `colorama.init()`

---

## [v2.1.0] · 2026-04-30
### WRCI Foundation

**"Wave-Regime Composite Index Core"**

Initial release of the WRCI engine and its companion Pine Script indicator. Established the WaveTrend core, Conviction engine, and signal hierarchy framework.

#### Features
- **WRCI Core Engine**: WaveTrend oscillator (WT1/WT2) with normalized HLC3 applied price
- **Conviction Engine**: Three-component composite score — Trend Strength (HMA slope / ATR), Momentum Quality (WT separation), Participation (Volume Z-Score × price direction)
- **Signal Sets A–D**: Defined non-redundant signal classification framework — Momentum, Contrarian, Threshold, Squeeze
- **Squeeze Engine**: Bollinger Band / Keltner Channel compression detection for volatility breakout identification
- **Pine Script v6 Indicator**: First release of `wrci.pine` companion TradingView indicator
- **Analog Pattern Matcher**: Cosine similarity-based historical pattern matching engine (first iteration)
- **Overbought/Oversold Logic**: Zone definitions at `±60` (Threshold) and `±80` (Extreme)

---

## [v2.0.0] · 2026-04-15
### Pragyam Family Rebirth

**"Modular Architecture & Web Terminal"**

Architectural rebuild from standalone script to the Pragyam modular product framework. Launched the Streamlit web terminal.

#### Changes
- **Pragyam Architecture**: Decomposed monolithic script into `sanket.py`, `priority_engine.py`, `intelligence.py`, `logger.py`, and `ui/` module
- **Streamlit Terminal**: Replaced CLI with interactive Streamlit web UI — session state management, sidebar routing, mode switching
- **Multi-Universe Scraping**: Introduced constituent scraping for NSE F&O (nsepython), NASDAQ, and S&P 500 (Wikipedia)
- **Obsidian Quant Design System**: Initial `theme.css` and `components.py` — dark terminal aesthetic with Plotly chart theming
- **Structured Logging**: Replaced `print()` statements with `ConsoleOutput` class — ANSI-colored, phase-timed, run-ID-tagged terminal output

---

*Full technical specifications: [README.md](README.md)*
*Author: [@thebullishvalue](https://github.com/thebullishvalue) · Pragyam Family*
