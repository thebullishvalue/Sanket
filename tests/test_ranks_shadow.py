"""The R3 shadow (studies/v29_rank_trend): open/high/low in the bundle, the trend tape read from it, R3's ranking."""
import os, sys
import numpy as np, pandas as pd, pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import ranks as RK                      # noqa: E402
import engine as eng                    # noqa: E402
import nse_eq                           # noqa: E402

D = pd.bdate_range("2024-01-01", periods=400)


def walk(i, n=400, seed=0):
    """A stock's bundle rows: returns, and open/high/low ratios in basis points."""
    g = np.random.default_rng(seed)
    r = g.normal(0.0008, 0.018, n)
    r[0] = np.nan                                         # the first session has no return (as NSE's first day)
    hi, lo, op = 1 + np.abs(g.normal(0, 0.01, n)), 1 - np.abs(g.normal(0, 0.01, n)), 1 + g.normal(0, 0.006, n)
    return pd.DataFrame({"date": D[:n], "id": i, "ret": r.astype("float32"), "value": np.float32(1e9), "close": np.float32(100),
                         "open_bp": RK.to_bp(op).to_numpy(), "high_bp": RK.to_bp(hi).to_numpy(), "low_bp": RK.to_bp(lo).to_numpy()})


def test_basis_points_round_trip():
    x = pd.Series([1.0, 1.01234, 0.9, np.nan])
    bp = RK.to_bp(x)
    assert str(bp.dtype) == "Int16" and list(bp[:3]) == [0, 123, -1000] and pd.isna(bp[3])


def test_extend_stores_nse_ratios_as_basis_points():
    panel = walk("INE000A01011", n=5)
    base = pd.DataFrame({"id": ["INE000A01011"], "nh0": [0], "symbol": ["ABC"], "name": ["ABC LTD"]})
    new = pd.DataFrame({"date": [pd.Timestamp("2024-01-08")], "id": ["INE000A01011"], "symbol": ["ABC"], "name": ["ABC LTD"],
                        "ret": [0.01], "value": [1e9], "close": [101.0]})
    new = pd.concat([new, nse_eq.ratios(pd.Series([100.0]), pd.Series([102.0]), pd.Series([99.0]), pd.Series([101.0]))], axis=1)
    p, _ = RK.extend(panel, base, new)
    last = p.iloc[-1]
    assert last["high_bp"] == 99 and last["low_bp"] == -198 and last["open_bp"] == -99


def test_tape_is_the_engines_on_the_same_bars():
    panel = walk("INE000A01011")
    when = D[399]
    t = RK.tape_at(panel, ["INE000A01011"], when)
    x = panel[np.isfinite(panel["ret"].astype(float))]
    c = np.exp(np.cumsum(np.log1p(x["ret"].to_numpy(np.float64))))
    r = {k: 1 + x[k].astype(float).to_numpy() / 1e4 for k in RK.OHLC}
    d = pd.DataFrame({"Open": c * r["open_bp"], "High": c * r["high_bp"], "Low": c * r["low_bp"], "Close": c, "Volume": 1.0},
                     index=pd.DatetimeIndex(x["date"]))
    d["High"] = d[["High", "Open", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    want = float(pd.to_numeric(eng.add_features(d, eng.EngineSettings())["LG_Trend"], errors="coerce").iloc[-1])
    assert np.isfinite(want) and t.iloc[0] == pytest.approx(want)


def test_no_tape_for_a_short_history_or_a_session_not_traded():
    panel = pd.concat([walk("INE000A01011", n=200), walk("INE000B01011", seed=1)], ignore_index=True)
    t = RK.tape_at(panel, ["INE000A01011", "INE000B01011"], D[399])
    assert pd.isna(t["INE000A01011"]) and np.isfinite(t["INE000B01011"])
    assert pd.isna(RK.tape_at(panel, ["INE000A01011"], D[150]).iloc[0])        # 150 sessions: under TAPE_MIN


def test_r3_ranks_on_three_and_falls_back_to_the_composite_without_a_tape():
    rk = pd.DataFrame({"id": list("abcd"), "symbol": list("ABCD"), "mom61": [0.4, 0.3, 0.2, 0.1], "resmom": [1.0, 2.0, 3.0, 4.0]})
    same = RK.rank_r3(rk, pd.Series(dtype=float))
    comp = rk[["mom61", "resmom"]].rank(pct=True).mean(axis=1)
    assert np.allclose(same.set_index("id")["score"].reindex(rk["id"]).to_numpy(), comp.to_numpy())
    r = RK.rank_r3(rk, pd.Series({"a": 9.0, "b": 1.0, "c": 2.0, "d": 3.0}))
    assert r.iloc[0]["id"] == "a"                                                  # the tape breaks the tie in a's favour


def test_ranker_uses_the_composite_before_the_shadow_and_stops_without_a_tape():
    rk = pd.DataFrame({"id": ["a"], "mom61": [0.1], "resmom": [1.0], "score": [1.0], "rank": [1.0]})
    f = RK.r3_ranker(pd.DataFrame({"sig": [RK.SHADOW_FROM], "id": ["a"], "tape": [1.5]}))
    assert f({"sig": pd.Timestamp("2026-11-30"), "rank": rk}) is rk
    assert f({"sig": RK.SHADOW_FROM, "rank": rk})["tape"].iloc[0] == 1.5
    assert f({"sig": pd.Timestamp("2027-01-29"), "rank": rk}) is None
