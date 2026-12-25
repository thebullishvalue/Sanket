"""forward: the live record of P ▲ and L ▼, and the R3 review (studies/v31_forward/PROTOCOL.md)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np, pandas as pd, pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import forward as F                      # noqa: E402

D = pd.bdate_range("2026-12-01", periods=60)


def fake_engine(r, mkt, ids=("A", "B")):
    """What forward reads from ranks.Engine: the panel's dates, ids, returns, closes, names; C, mkt, month-ends."""
    r = np.asarray(r, float)
    P = SimpleNamespace(dates=D[: len(r)], ids=pd.Index(ids), r=r, cl=np.full(r.shape, 100.0),
                        names=pd.Series(list(ids), index=list(ids)))
    return SimpleNamespace(P=P, C=np.cumsum(np.log1p(np.nan_to_num(r, nan=0.0)), axis=0), mkt=np.asarray(mkt, float),
                           month_ends=np.array([0]), members={0: np.arange(len(ids))})


def put_signals(root, d, rows):
    F._write(pd.DataFrame(rows, columns=["date", "id", "symbol", "set", "close"]).assign(date=d), F._sig_path(root, d))


def test_outcome_is_the_excess_from_the_next_close_over_h_sessions_written_once(tmp_path):
    T = 40
    r = np.column_stack([np.full(T, 0.01), np.full(T, -0.01)])
    r[5, 1] = np.nan                                     # B did not trade the day after the signal
    E = fake_engine(r, np.full(T, 0.002))
    put_signals(tmp_path, D[4], [(D[4], "A", "A", "P", 1.0), (D[4], "B", "B", "L", 1.0)])
    put_signals(tmp_path, D[30], [(D[30], "A", "A", "P", 1.0)])
    assert F.log_outcomes(E, tmp_path, log=lambda m: None) == 2            # D[4] at 10 and 21; D[30]: not ended
    o = F.load_outcomes(tmp_path).set_index(["h", "id"])
    a10 = o.loc[(10, "A")]
    assert a10["entry"] == D[5] and a10["exit"] == D[15]
    assert a10["ret"] == pytest.approx(1.01 ** 10 - 1) and a10["mkt"] == pytest.approx(1.002 ** 10 - 1)
    assert a10["ex"] == pytest.approx(a10["ret"] - a10["mkt"])
    assert np.isnan(o.loc[(10, "B"), "ret"])                               # no entry: no outcome
    assert F.log_outcomes(E, tmp_path, log=lambda m: None) == 0            # each written once


def test_a_split_after_the_signal_follows_the_stock_to_its_new_id(tmp_path):
    E = fake_engine(np.full((30, 2), 0.01), np.zeros(30), ids=("FIRST", "B"))
    put_signals(tmp_path, D[2], [(D[2], "LATER", "X", "P", 1.0)])
    F.log_outcomes(E, tmp_path, alias={"LATER": "FIRST"}, log=lambda m: None)
    o = F.load_outcomes(tmp_path)
    assert o["id"].iloc[0] == "LATER" and o["ret"].iloc[0] == pytest.approx(1.01 ** 10 - 1)


def test_each_session_is_computed_once_and_a_quiet_one_is_still_stored(tmp_path, monkeypatch):
    E = fake_engine(np.full((20, 2), 0.01), np.zeros(20))
    E.P.dates = pd.bdate_range("2026-12-15", periods=20)
    calls = []

    def fake(E_, R, i, settings=None):
        calls.append(i)
        return pd.DataFrame(columns=["date", "id", "symbol", "set", "close"])

    monkeypatch.setattr(F, "signals_at", fake)
    monkeypatch.setattr(F, "LIVE_DAYS", 3)
    panel = pd.DataFrame({"date": [], "id": []})
    first = F.log_signals(E, panel, tmp_path, log=lambda m: None)
    assert first == [d for d in E.P.dates if d >= F.LIVE_FROM]             # from 22 Dec 2026 only
    assert F.log_signals(E, panel, tmp_path, log=lambda m: None) == [] and len(calls) == len(first)
    assert len(F.load_signals(tmp_path)) == 0


def test_a_session_whose_window_the_store_does_not_cover_is_refused(tmp_path, monkeypatch):
    E = fake_engine(np.full((20, 2), 0.01), np.zeros(20))
    E.P.dates = pd.bdate_range("2026-12-15", periods=20)
    monkeypatch.setattr(F, "signals_at", lambda *a, **k: pd.DataFrame())
    with pytest.raises(ValueError, match="window opens"):
        F.log_signals(E, pd.DataFrame({"date": [], "id": []}), tmp_path, log=lambda m: None)


def test_signals_at_reads_members_on_the_day_they_traded():
    rng = np.random.default_rng(1)
    T = 1200
    r = rng.normal(0.0005, 0.02, (T, 3))
    r[-1, 2] = np.nan                                                      # C did not trade on the day
    E = fake_engine(r, np.zeros(T), ids=("A", "B", "C"))
    E.P.dates = pd.bdate_range(end="2026-12-23", periods=T)
    E.month_ends = np.array([T - 10])
    E.members = {T - 10: np.array([0, 2])}                                 # B is not a member
    R = {c: np.ones((T, 3)) for c in ("open_bp", "high_bp", "low_bp")}
    ev = F.signals_at(E, R, T - 1)
    assert list(ev.columns) == ["date", "id", "symbol", "set", "close"]
    assert set(ev["id"]) <= {"A"}


def test_review_conclusions_follow_the_protocol():
    st = lambda s, t, short=np.nan: dict(set=s, mean=0.0, t=t, short_t=short)
    assert F.live_verdict(st("P", -2.1), 2028) == "not holding live"
    assert F.live_verdict(st("L", 2.0), 2028) == "not holding live"
    assert F.live_verdict(st("P", 2.1), 2028) == "no conclusion"
    assert F.live_verdict(st("P", 0.5, short=2.5), 2029) == "no conclusion"          # a shortfall counts from 2030
    assert F.live_verdict(st("P", 0.5, short=2.5), 2030) == "weaker live than tested"
    assert F.live_verdict(st("L", -0.5, short=1.9), 2031) == "no conclusion"


def test_reviews_fall_on_the_first_session_of_february():
    d = pd.bdate_range("2027-12-20", "2029-03-01")
    rs = F.review_sessions(d)
    assert rs == {2028: pd.Timestamp("2028-02-01"), 2029: pd.Timestamp("2029-02-01")}


def _r3(monkeypatch, past, fw, fw20):
    ex = pd.DatetimeIndex(pd.date_range("2027-01-31", periods=len(fw), freq="ME"))
    f = lambda x: pd.DataFrame({"diff": x, "exit": ex[: len(x)]}, index=ex[: len(x)])
    monkeypatch.setattr(F, "r3_series", lambda data=None: {"broad": (pd.Series(past), f(fw)), "20": (pd.Series(dtype=float), f(fw20))})


def test_r3_is_promoted_only_when_all_three_hold(monkeypatch):
    rng = np.random.default_rng(0)
    past = 0.004 + rng.normal(0, 0.002, 119)
    at = pd.bdate_range("2026-12-01", "2028-02-10")
    _r3(monkeypatch, past, np.full(12, 0.003), np.full(12, 0.001))
    r = F.r3_review(dates=at)
    assert r["last_review"]["year"] == 2028 and r["last_review"]["pooled_t"] >= 2.5
    assert r["last_review"]["verdict"] == "promote" and r["next_review"] == 2029
    _r3(monkeypatch, past, np.full(12, 0.003), np.full(12, -0.001))          # the 20-name book fell behind
    assert F.r3_review(dates=at)["last_review"]["verdict"] == "not yet"
    _r3(monkeypatch, past * 0 + rng.normal(0, 0.005, 119), np.full(12, -0.001), np.full(12, 0.0))
    assert F.r3_review(dates=pd.bdate_range("2026-12-01", "2032-02-10"))["last_review"]["verdict"] == "retire"


def test_r3_running_numbers_reproduce_v29():
    r = F.r3_review(dates=pd.bdate_range("2026-12-01", "2026-12-23"))
    assert r["running"]["months_past"] == 119 and r["last_review"] is None and r["next_review"] == 2028
    assert r["running"]["pooled_t"] == pytest.approx(1.81, abs=0.01)         # v29's 2017-26 months on v34's data
