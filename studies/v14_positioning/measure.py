"""v14 Part 1 - VAAYDO's option-positioning score on its bundled inputs (Jul 2024 – Nov 2026), spot prices, scored with
Sanket's peer-relative score. See PROTOCOL.md.

    python3 studies/v14_positioning/measure.py <path to a Vaaydo checkout>
"""
import sys, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
VA = os.path.abspath(sys.argv[1])
sys.path.insert(0, VA)
from vaaydo import signal as SG          # noqa: E402
import common                            # noqa: E402

inputs = pd.read_parquet(os.path.join(VA, "data", "opi_inputs.parquet"))
inputs["date"] = pd.to_datetime(inputs["date"])
sc = SG.scores(inputs)
hist = pd.read_parquet(os.path.join(VA, "data", "history.parquet"))
hist["date"] = pd.to_datetime(hist["date"])
C = hist.pivot_table(index="date", columns="symbol", values="close").sort_index()


def half(d):
    d = pd.Timestamp(d)
    return "2024 H2" if d.year == 2024 else f"{d.year} {'H1' if d.month <= 6 else 'H2'}"


txt, out = common.evaluate(SG, sc, C, 250, "v14 Part 1 · VAAYDO's score, Jul 2024 – Nov 2026, spot", half)
held = out["held"]
if __name__ == "__main__" or True:
    print(txt)
    open(os.path.join(HERE, "out", "results.md"), "w").write(txt + "\n")
