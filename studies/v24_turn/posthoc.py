"""v24 - added after seeing results.md (not pre-registered): what P0's entry earns on the episodes each rule fires in
and on those it skips, and a usable hybrid that buys at the rule if it fires and otherwise when u is back above 0 (X).

    python3 studies/v24_turn/posthoc.py      (reads out/episodes.parquet; appends to out/results.md)
"""
import os
import numpy as np, pandas as pd
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("run", os.path.join(HERE, "run.py")); RN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RN)
E = pd.read_parquet(os.path.join(HERE, "out", "episodes.parquet"))


def daily(tt, x, lags=21):
    m = np.isfinite(x)
    s = pd.Series(x[m]).groupby(tt[m]).mean()
    return RN.nw(s.to_numpy(), lags)


L = ["", "## Added after seeing the results (not pre-registered)", "",
     "**Where the edge sits.** P0's own 21-session excess, split by whether the rule later fires in the episode "
     "(fires = the dip went on falling, then turned while still below 0; skips = it snapped straight back above 0).", "",
     "| Rule | P0 when the rule fires 07–16 | P0 when it skips 07–16 | P0 when it fires 17–26 | P0 when it skips 17–26 |", "|---|---|---|---|---|"]
for x in ["R1", "R2", "R3", "R4", "R5"]:
    c = []
    for p in ("2007–16", "2017–26"):
        S = E[E["dec"] == p]
        f = S[f"q_{x}"] >= 0
        for sel in (f, ~f):
            mu, tv = daily(S["t0"].to_numpy()[sel], S["fx21_P0"].to_numpy()[sel])
            c.append(f"{mu:+.2%} (t {tv:.1f})")
    L.append(f"| {RN.NAME[x]} | " + " | ".join(c) + " |")
L += ["", "**Hybrid** (usable in real time): buy at the rule's bar if it fires, otherwise on the bar u is back above 0. "
      "Every episode is traded once. 21-session excess from the entry; paired gap vs P0 per episode.", "",
      "| Rule | Hybrid 21d 07–16 | Gap vs P0 07–16 | Hybrid 21d 17–26 | Gap vs P0 17–26 |", "|---|---|---|---|---|"]
for x in ["R1", "R2", "R3", "R4", "R5"]:
    c = []
    for p in ("2007–16", "2017–26"):
        S = E[E["dec"] == p]
        f = (S[f"q_{x}"] >= 0).to_numpy()
        h = np.where(f, S[f"fx21_{x}"], S["fx21_X"])
        te = np.where(f, S[f"t_{x}"], S["t_X"])
        ok = te >= 0
        mu, tv = daily(te[ok], h[ok])
        gm, gt = daily(S["t0"].to_numpy()[ok], (h - S["fx21_P0"].to_numpy())[ok])
        c += [f"{mu:+.2%} (t {tv:.1f})", f"{gm:+.2%} (t {gt:.1f})"]
    L.append(f"| {RN.NAME[x]} | " + " | ".join(c) + " |")
txt = "\n".join(L)
open(os.path.join(HERE, "out", "results.md"), "a").write(txt + "\n")
print(txt)
