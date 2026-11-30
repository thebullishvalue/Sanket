"""v14 (exploratory) - do the Pragyam readings Sanket's sets use sharpen VAAYDO's book? One more look at the same data:
treat any split as a hypothesis for confirmation, not a finding.

    python3 studies/v14_positioning/condition.py <path to a Vaaydo checkout>
"""
import sys, os, runpy
import numpy as np, pandas as pd
VA = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
g = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "measure.py"), run_name="measure")
held = g["held"]
from common import boot  # noqa: E402
P = pd.read_parquet(os.path.join(VA, "data", "pragyam.parquet"))
P["date"] = pd.to_datetime(P["date"])
P["trend_dir"] = np.sign(P["trend"]).map({1.0: "up", -1.0: "down", 0.0: "flat"})
P["reg_name"] = P["reg"].map({0: "calm", 1: "normal", 2: "stressed"})
m = held.merge(P[["date", "symbol", "trend", "trend_dir", "reg_name"]], on=["date", "symbol"], how="left")
m["agree"] = np.where(np.sign(m["trend"]) == m["side"], "trend agrees", np.where(np.sign(m["trend"]) == -m["side"], "trend against", "flat"))
print("\nExploratory splits of the held days (peer-relative σ, 95% block-bootstrap interval):\n")
print("| Side | Split | n | mean | interval |\n|---|---|---|---|---|")
for side, sname in ((1, "▲"), (-1, "▼")):
    for col in ("agree", "reg_name"):
        for k, gg in m[m.side == side].groupby(col):
            b = boot(gg)
            print(f"| {sname} | {k} | {b['n']:,} | {b['mean']:+.3f} | {b['lo']:+.3f} … {b['hi']:+.3f} |")
