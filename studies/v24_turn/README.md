# v24: wait for the histogram to turn up before buying the pull-back?

P ▲ fires the day the surprise histogram (u) crosses below 0 in a strong trend (T ≥ 1). v24 asked whether it is
better to wait until u **starts rising back toward 0** while still below it. Five turn-up triggers were declared in
`PROTOCOL.md` before any number was computed, on 34,083 pull-back episodes in the NSE top 500, 2007-26. Full tables:
`out/results.md`.

## Answer: no, keep P as it is

| 21-session excess | 2007–16 | 2017–26 |
|---|---|---|
| P0 · today's P | +1.35% (t 3.8) | **+0.93% (t 3.9)** |
| R3 · 3-bar rate of u up (the pick on 2007–16) | **+1.70% (t 5.6)** | +0.79% (t 3.3) |
| R1 · u rises on the bar | +1.60% | +0.79% |
| R2 · u rises two bars running | +1.63% | +0.96% |
| Hybrid: R3 if it turns, else buy when u is back above 0 (added after) | +1.55% | +0.83% |

The pick beat P on 2007–16 and lost to it on 2017–26, so it fails the declared bar. Every turn-up rule did the same.

## Why the wait doesn't help

* **The turn only comes in the deeper dips.** A rule fires in 35–63% of episodes. In the rest u snaps straight back
  above 0 without a rising bar below it, and those are P's best trades: +2.3% over 21 sessions in 2017–26 when R3
  never fires, against −0.1% when it does.
* **Waiting does buy cheaper in the dips it fires in.** When R3 fires, the stock has fallen another 0.6% against the
  market since P's entry, and its 21 sessions beat P's by +0.6% (t 7.1).
* **The two effects cancel.** Turn-up rules skip the snap-backs, and catching them later (when u is back above 0)
  costs about what the cheaper entry saves. The hybrid is P minus about 0.1% (2017–26, t −1.7).

The rule is the same in both cases: a strong stock that bounces at once is the better trade, and a dip that keeps
falling and then turns is the weaker one. Waiting for confirmation picks the weaker one.

## Reproduce

    SANKET_STORE=<dir> python3 studies/v24_turn/run.py       # the declared test
    python3 studies/v24_turn/posthoc.py                       # the split and the hybrid (added after)
