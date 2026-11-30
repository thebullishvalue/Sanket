"""v23 appendix - Sanket's Single Date sets B and C (engine.SET_CONDITIONS, fixed by the app) beside the pull-back mark,
measured exactly as compare.py measures (v20's rows, U500 stock-days, excess over the equal-weight U500).

    SANKET_STORE=<dir> python3 studies/v23_signals/sets.py <Indicator checkout>

Set A is the proven-state triangle measured in compare.py.
"""
import importlib.util, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("cmp", os.path.join(HERE, "compare.py"))
CM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CM)
RD = CM.RD
D = pd.read_parquet(os.path.join(RD.STORE, "v20_rows.parquet"))
g = lambda c: D[c].to_numpy(np.float64)
with np.errstate(invalid="ignore"):
    calm, notrise = g("D_risk") == 0, g("D_rmom") != 2
    B_up = (g("D_u_x0up") == 1) & (g("D_mid") == 1) & calm & notrise & (g("D_ladX") > 0)
    B_dn = (g("D_u_x0dn") == 1) & (g("D_mid") == -1) & calm & notrise & (g("D_ladX") < 0)
    SIG = {"Set B ▲ (flip up, calm)": ("long", B_up), "Set C ▲ (B ▲ + trend up)": ("long", B_up & (g("D_T") >= 0)),
           "Pull-back mark ▲ (trend ≥ 1, u crosses below 0)": ("long", (g("D_T") >= 1) & (g("D_u_x0dn") == 1)),
           "Set B ▼ (flip down, calm)": ("short", B_dn), "Set C ▼ (B ▼ + trend down)": ("short", B_dn & (g("D_T") < 0))}
t, j = D["t"].to_numpy(), D["j"].to_numpy()
C = RD.C
T = C.shape[0]
for h in (21,):
    ok = t + 1 + h < T
    tt = np.where(ok, t, 0)
    D[f"raw{h}"] = np.where(ok, np.exp(C[tt + 1 + h, j] - C[tt + 1, j]) - 1, np.nan)
date = RD.dates[t]
per = {"2007–16": date <= CM.CUT, "2017–26": date > CM.CUT}
dayid = pd.factorize(t)[0]; nd = dayid.max() + 1
L = ["", "## Appendix · Sanket's Single Date sets B and C, the same way", "",
     "Sets as `engine.SET_CONDITIONS` defines them (calm = the risk tape's bottom third; not rising = risk momentum not "
     "rising; ladder leaning = ladX's sign; trend = T's sign). Set A is the triangle above.", "",
     "| Signal | Side | Signals 07–16 | Excess 21d 07–16 | Signals 17–26 | Excess 21d 17–26 | Raw 21d 17–26 |", "|---|---|---|---|---|---|---|"]
for nm, (side, m) in SIG.items():
    cells = []
    for col in ("fx21", "raw21"):
        for p, sel in per.items():
            mm = m & sel & np.isfinite(D[col].to_numpy())
            cnt = np.bincount(dayid[mm], minlength=nd); s = np.bincount(dayid[mm], weights=D[col].to_numpy()[mm], minlength=nd)
            okd = cnt > 0
            mu, tt_ = CM.nw(s[okd] / cnt[okd], 21)
            cells.append((p, col, int(mm.sum()), mu, tt_))
    c = {(p, col): (n, mu, tt_) for p, col, n, mu, tt_ in cells}
    L.append(f"| {nm} | {side} | {c[('2007–16', 'fx21')][0]:,} | {c[('2007–16', 'fx21')][1]:+.2%} (t {c[('2007–16', 'fx21')][2]:.1f}) | "
             f"{c[('2017–26', 'fx21')][0]:,} | {c[('2017–26', 'fx21')][1]:+.2%} (t {c[('2017–26', 'fx21')][2]:.1f}) | "
             f"{c[('2017–26', 'raw21')][1]:+.2%} |")
txt = "\n".join(L)
open(os.path.join(HERE, "out", "results.md"), "a").write(txt + "\n")
print(txt)
