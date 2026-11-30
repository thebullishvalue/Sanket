"""v14 Part 2 - the confirmation declared in PROTOCOL.md, on NSE's F&O archive 1 Jul 2019 – 5 Jul 2024.

    VAAYDO_DATA=<store> python3 studies/v14_positioning/confirm.py <path to a Vaaydo checkout>

Needs the archive in $VAAYDO_DATA/bhav_legacy (vaaydo.data.legacy.sync). Inputs, score and book are VAAYDO's own
code; prices are each stock's front futures contract (the nearest expiry with more than 3 sessions left), a day's
return taken within one contract, moves beyond ±25% dropped. Writes out/confirm.md.
"""
import sys, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
VA = os.path.abspath(sys.argv[1])
sys.path.insert(0, VA)
from vaaydo import signal as SG, features as FE          # noqa: E402
from vaaydo.data import legacy as LG                     # noqa: E402
import common                                            # noqa: E402

ROLL_LEFT, JUMP, SIG_MIN = 3, 0.25, 120
OUT = os.path.join(HERE, "out")

# ── inputs and score (VAAYDO's) ──
fe = FE.build(processes=4, legacy=True)
fe["date"] = pd.to_datetime(fe["date"])
inputs = fe[["date", "symbol", *SG.INPUTS]]
inputs = inputs[~inputs.symbol.isin(SG.INDICES)]
sc = SG.scores(inputs)

# ── front futures, chained within contracts ──
days = LG.available_days()
cal = pd.DatetimeIndex([pd.Timestamp(d) for d in days])
parts = []
for d in days:
    x = pd.read_parquet(LG._path(d), columns=["inst", "symbol", "expiry", "close"])
    x = x[x.inst.astype(str) == "STF"]
    parts.append(pd.DataFrame({"date": pd.Timestamp(d), "symbol": x.symbol.astype(str), "expiry": pd.to_datetime(x.expiry),
                               "close": x.close.astype(float)}))
F = pd.concat(parts, ignore_index=True)
F = F[F.close > 0]
pos = {dt: i for i, dt in enumerate(cal)}
exp_pos = {e: int(np.searchsorted(cal, e)) for e in F.expiry.unique()}       # session index of each expiry
F["left"] = F.expiry.map(exp_pos) - F.date.map(pos)
act = F[F.left > ROLL_LEFT].sort_values("expiry").groupby(["date", "symbol"]).first().reset_index()[["date", "symbol", "expiry"]]
px = F.set_index(["date", "symbol", "expiry"]).close
act = act[act.date.map(pos) + 1 < len(cal)]                                    # yesterday's contract, today's close
c0 = px.reindex(pd.MultiIndex.from_frame(act[["date", "symbol", "expiry"]])).to_numpy()
today = act.date.map(lambda d: cal[pos[d] + 1])
c1 = px.reindex(pd.MultiIndex.from_arrays([today, act.symbol, act.expiry])).to_numpy()
r = pd.DataFrame({"date": today.to_numpy(), "symbol": act.symbol.to_numpy(), "r": c1 / c0 - 1.0})
r = r[np.isfinite(r.r) & (r.r.abs() <= JUMP)]
R = r.pivot_table(index="date", columns="symbol", values="r").sort_index()
C = (1.0 + R.fillna(0.0)).cumprod().where(R.notna())                           # a gap leaves the day unmeasured


def year(d):
    d = pd.Timestamp(d)
    return "2023 – Jun 2024 (VAAYDO's validation)" if d >= pd.Timestamp("2023-01-01") else str(d.year)


txt, out = common.evaluate(SG, sc, C, SIG_MIN, "v14 Part 2 · confirmation, Jul 2019 – Jul 2024, front futures", year)
res = out["res"]
h1 = res["ic"]["nono"] > 0 and res["ic"]["t"] >= 2
h2 = res["Held days ▼"]["lo"] > 0
h3 = res["diff"]["lo"] > 0
h4 = res["Held days ▲"]["lo"] > 0
txt += ("\n\n## Verdicts (PROTOCOL.md)\n\n| | Hypothesis | Verdict |\n|---|---|---|\n"
        f"| H1 | the score ranks the cross-section (IC every 10th session > 0, t ≥ 2) | {'PASS' if h1 else 'FAIL'} (t = {res['ic']['t']:.2f}) |\n"
        f"| H2 | the short side works (held ▼ interval above 0) | {'PASS' if h2 else 'FAIL'} |\n"
        f"| H3 | the short side carries it (▼ − ▲ interval above 0) | {'PASS' if h3 else 'FAIL'} |\n"
        f"| H4 | the long side (held ▲ interval above 0; no threshold) | {'above 0' if h4 else 'not above 0'} |\n")
print(txt)
open(os.path.join(OUT, "confirm.md"), "w").write(txt + "\n")
