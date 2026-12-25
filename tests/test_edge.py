"""edge: what the Edge Study may conclude, and from what."""
import subprocess, sys
from pathlib import Path

import numpy as np, pandas as pd, pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import edge                              # noqa: E402
import engine as eng                     # noqa: E402

H = 10


def world(plant=0.0, n=40, T=2500, seed=0, every=40, vol=0.02):
    """n names of noise; each fires P about once every `every` sessions, and an event earns `plant` over the hold."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2016-01-01", periods=T)
    r = rng.standard_t(5, (T, n)) * vol / 1.29 + rng.normal(0, 0.008, (T, 1))
    fire = rng.random((T, n)) < 1 / every
    for t, j in zip(*np.where(fire[: T - H - 2])):
        r[t + 2:t + 2 + H, j] += plant / H
    c = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=d, columns=[f"S{j}" for j in range(n)])
    return c, pd.DataFrame(fire, index=d, columns=c.columns)


def study(c, fire):
    base, ev = {}, []
    for s in c:
        b = edge.symbol_baseline(c[s], H)
        base[s] = b
        when = fire.index[fire[s]].intersection(b.index)
        ev.append(pd.DataFrame({"date": when, "side": 1.0, "kind": "P", "fwd": b[when].to_numpy(), "symbol": s}))
    return edge.measure(pd.concat(ev, ignore_index=True), base, c.pct_change().tail(500), universe="U", selected_index="I",
                        timeframe="Daily", iclass="x", length=0, trigger="t", horizon=H, cost_bps=3.0,
                        n_symbols_universe=c.shape[1], n_bars_median=len(c))


def test_a_large_planted_edge_is_found_not_called_underpowered():
    st = study(*world(plant=0.03))
    h = st.get("P_buy", "holdout")
    assert h.mde > eng.LARGEST_KNOWN_EFFECT and h.significant      # low power by the old bar, and still found
    assert st.verdict("P_buy")[0] == "CONFIRMED"
    assert study(*world(plant=-0.03)).verdict("P_buy")[0] == "ANTI-PREDICTS"


def test_noise_is_rarely_called_an_edge():
    said = [study(*world(seed=s, n=25, T=1800)).verdict("P_buy")[0] for s in range(40)]
    assert sum(x in ("CONFIRMED", "GROSS ONLY") for x in said) <= 4        # 2.5% nominal, one side
    assert "NO EDGE" not in said                                           # and it does not claim to have ruled one out


def test_a_handful_of_dates_decides_nothing():
    c, fire = world(plant=0.03, n=12)
    keep = fire.index[fire.any(axis=1)][-150:]
    st = study(c, fire & np.isin(fire.index, keep)[:, None])
    assert st.get("P_buy", "holdout").blocks < edge.MIN_BLOCKS and st.verdict("P_buy")[0] == "UNDERPOWERED"


def test_a_cash_fund_cannot_move_the_result():
    c, fire = world(n=40)
    a = study(c, fire).get("P_buy", "holdout")
    cash = 1000 * (1 + 0.00002 * np.random.default_rng(3).normal(size=len(c))).cumprod()
    c["CASH"], fire["CASH"] = cash, np.arange(len(c)) % 25 == 0
    b = study(c, fire).get("P_buy", "holdout")
    assert abs(b.n_events - a.n_events) < 10 and abs(b.edge - a.edge) < 0.02      # its dates move the split a little


def test_the_interval_covers_the_dates_the_mean_does():
    s = np.r_[np.zeros(40), np.full(9, 5.0)]                               # the last nine dates carry everything
    lo, hi = edge.block_bootstrap_ci(s, np.arange(49), 49, block=10)
    assert hi > s.mean() > lo


def test_nse_stocks_are_charged_the_studies_cost():
    assert eng.settings_for("India Indexes", "NIFTY 50").cost_bps == 80.0
    assert eng.settings_for("US Indexes", "DOW JONES").cost_bps == 3.0
    a, b = eng.settings_for("India Indexes", "X"), eng.settings_for("US Indexes", "X")
    assert a.study_sig != b.study_sig


def test_the_study_sample_is_the_same_in_every_process():
    code = ("import sys,types; sys.path.insert(0, %r); src=open(%r).read(); i=src.index('def _study_sample'); "
            "j=src.index('def _fetch_study_chunk'); import hashlib, numpy as np; ns=dict(hashlib=hashlib,np=np,_STUDY_SYMBOL_CAP=5); "
            "exec(src[i:j], ns); print(ns['_study_sample']([f'S{k}' for k in range(100)]))" % (str(ROOT), str(ROOT / "sanket.py")))
    out = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={"PYTHONHASHSEED": str(k), "PATH": ""}).stdout
           for k in (1, 2, 3)}
    assert len(out) == 1 and out != {""}
