"""v26 - out/groups.csv, diffs.csv and spread.csv (run.py) into out/results.md, with the protocol's bar applied."""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "out")
g, d = pd.read_csv(os.path.join(O, "groups.csv")), pd.read_csv(os.path.join(O, "diffs.csv"))
sp = pd.read_csv(os.path.join(O, "spread.csv"), index_col=0)
NAMES = {"G0": "every P ▲", "GS": "P ▲ + strong trend", "GM": "P ▲ + momentum agrees",
         "G3": "**P ▲ + strong trend + momentum agrees**", "C1": "control: strong trend + momentum, no P ▲"}
pc = lambda x: f"{100 * x:+.2f}%"
tt = lambda x: "—" if pd.isna(x) else f"{x:.1f}"
L = ["# v26 · results", "", "Every number as `PROTOCOL.md` fixed it. Excess: the stock's return from the close after the signal over the "
     "next h sessions, minus the equal-weight market's (U500, or the F&O members) over the same window; averaged per date, "
     "then the dated mean with a Newey-West t (lags = h). Net: less 0.10% per round trip (a stock future); the t is on "
     "the net series for the P groups and gross for the control.", ""]
for h in (10, 21):
    for un in ("U500", "F&O"):
        L += [f"## {un} · {h} sessions", "", "| Group | Period | Events | Excess | Net | t (net) | Raw |", "|---|---|---|---|---|---|---|"]
        for grp in ("G0", "GS", "GM", "G3", "C1"):
            for per in ("2007-2016", "2017-2026", "2007-2011"):
                r = g[(g.h == h) & (g.universe == un) & (g.group == grp) & (g.period == per)].iloc[0]
                L.append(f"| {NAMES[grp] if per == '2007-2016' else ''} | {per} | {int(r.events):,} | {pc(r.excess)} | "
                         f"{pc(r.net) if grp != 'C1' else '—'} | {tt(r.t)} | {pc(r.raw)} |")
        L += ["", "| Difference, per date | Period | Dates | Mean | t |", "|---|---|---|---|---|"]
        for df_ in ("G3 - G0", "G3 - C1", "GS - G0", "GM - G0"):
            for per in ("2007-2016", "2017-2026", "2007-2011"):
                r = d[(d.h == h) & (d.universe == un) & (d["diff"] == df_) & (d.period == per)].iloc[0]
                L.append(f"| {df_ if per == '2007-2016' else ''} | {per} | {int(r.dates):,} | {pc(r['mean'])} | {tt(r.t)} |")
        L.append("")

L += ["## The bar (10 sessions)", ""]
verdict = {}
for un in ("U500", "F&O"):
    q = lambda grp, per: g[(g.h == 10) & (g.universe == un) & (g.group == grp) & (g.period == per)].iloc[0]
    dq = lambda df_, per: d[(d.h == 10) & (d.universe == un) & (d["diff"] == df_) & (d.period == per)].iloc[0]
    a, b = q("G3", "2007-2016"), q("G3", "2017-2026")
    q1 = a.net > 0 and b.net > 0 and b.t >= 2.0
    x, y = dq("G3 - G0", "2007-2016"), dq("G3 - G0", "2017-2026")
    q2 = x["mean"] > 0 and y["mean"] > 0 and y.t >= 2.0
    x3, y3 = dq("G3 - C1", "2007-2016"), dq("G3 - C1", "2017-2026")
    q3 = x3["mean"] > 0 and y3["mean"] > 0 and y3.t >= 2.0
    verdict[un] = (q1, q2, q3)
    yn = lambda v: "**passes**" if v else "**fails**"
    L += [f"**{un}**" + (" (the bar)" if un == "U500" else " (information, the same bar)"), "",
          f"* Q1, the candidate earns: net {pc(a.net)} (2007-16), {pc(b.net)} (2017-26, t {tt(b.t)}) - {yn(q1)}",
          f"* Q2, it beats every P ▲: {pc(x['mean'])} (2007-16), {pc(y['mean'])} (2017-26, t {tt(y.t)}) - {yn(q2)}",
          f"* Q3, the P ▲ timing adds to trend and momentum: {pc(x3['mean'])} (2007-16), {pc(y3['mean'])} (2017-26, t {tt(y3.t)}) - {yn(q3)}", ""]
L += ["## One trade at a time (U500, 10 sessions, 2007-2026)", "", "| Group | Events | Beat the market | Median excess | Lost > 5% to it | Beat it by > 5% |",
      "|---|---|---|---|---|---|"]
for grp, r in sp.iterrows():
    L.append(f"| {NAMES[grp]} | {int(r.events):,} | {r.beat:.0%} | {pc(r['median'])} | {r.lose5:.0%} | {r.win5:.0%} |")
open(os.path.join(O, "results.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L[-20:]))
print("verdict", verdict)
