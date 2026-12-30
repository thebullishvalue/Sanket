"""v38, looked at after the results: is the score the trend tape and the 50-day average under another name?

    python3 studies/v38_p_winners/posthoc.py <events.parquet>      # -> out/posthoc.md
"""
import importlib.util, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("v38", os.path.join(HERE, "run.py")); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
Z, u5, fo, A, CUT = M.Z, M.u5, M.fo, M.A, M.CUT
T, ma, rk = Z[:, 1], Z[:, 2], Z[:, 5]
s = M.score(A, Z); keep = s > np.median(s[A])
sets = {"trend above 1.83 (top fifth)": T > CUT[3, 1], "trend above 1.51 (top two fifths)": T > CUT[2, 1], "trend at or below 1.51": T <= CUT[2, 1],
        "50-day distance above 7.0%": ma > CUT[2, 2], "trend above 1.83, above the 50-day average": (T > CUT[3, 1]) & (ma > 0),
        "V2 score": keep, "V2 score, trend at or below 1.51": keep & (T <= CUT[2, 1]), "trend above 1.51, V2 score says no": ~keep & (T > CUT[2, 1])}
L = ["# v38 · looked at afterwards", "", "| P and | 2007-16 | gain | 2017-26 | gain | kept | 2017-21 gain | 2022-26 gain | F&O 2007-16 gain | F&O 2017-26 | gain |", "|" + "---|" * 11]
f = lambda x: f"{x['excess']:+.2%} (t {x['t']:.1f})"; g = lambda x: f"{x['gain']:+.2%} (t {x['gain_t']:.1f})"
for n, m in sets.items():
    a, b, c, d = (M.stat(m & u5, p, u5) for p in ("2007-16", "2017-26", "2017-21", "2022-26")); o, q = (M.stat(m & fo, p, fo) for p in ("2007-16", "2017-26"))
    L.append(f"| {n} | {f(a)} | {g(a)} | {f(b)} | {g(b)} | {b['kept']:.0%} | {g(c)} | {g(d)} | {g(o)} | {f(q)} | {g(q)} |")
C = pd.DataFrame(Z[u5], columns=M.K).corr("spearman").round(2)
L += ["", "Rank correlation of the six on P's signals:", "", "| | " + " | ".join(M.K) + " |", "|" + "---|" * 7] + ["| " + k + " | " + " | ".join(f"{v:+.2f}" for v in C.loc[k]) + " |" for k in M.K]
o = u5 & ~fo
L += ["", "P's signals of the 500 that are not F&O members, V2 score's gain: " + " · ".join(f"{p} {g(M.stat(keep & o, p, o))}" for p in ("2007-16", "2017-26"))]
open(os.path.join(HERE, "out", "posthoc.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
