"""bars: Yahoo's faults put right, and everything else left alone."""
import sys
from pathlib import Path

import numpy as np, pandas as pd, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bars                              # noqa: E402


def frame(close, start="2026-11-02"):
    c = np.asarray(close, float)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1.0},
                        index=pd.bdate_range(start, periods=len(c)))


def test_a_day_without_a_close_is_not_a_bar():
    d = frame([100, 101, np.nan])
    assert len(bars.clean(d)) == 2


def test_a_misprint_goes_and_a_spike_stays():
    d = bars.clean(frame([100, 101, 10.1, 10.2, 102, 103]))
    assert list(d["Close"]) == [100, 101, 102, 103] and len(d.attrs["fixed"]) == 2
    assert len(bars.clean(frame([20, 22, 41, 60, 45, 38]))) == 6             # a volatility spike does not come straight back


def test_a_demerger_is_flat_for_a_share_only():
    raw = frame([770, 773.6, 271.55, 275])
    d = bars.clean(raw, nse_share=True)
    r = d["Close"].pct_change().to_numpy()
    assert r[2] == pytest.approx(0) and r[1] == pytest.approx(773.6 / 770 - 1) and d["Close"].iloc[-1] == 275
    assert "−" not in d.attrs["fixed"][0][1] and "-65% step" in d.attrs["fixed"][0][1]
    assert bars.clean(raw)["Close"].iloc[0] == 770                           # a coin or a future can move that much
    assert bars.clean(frame([100, 65, 66]), nse_share=True)["Close"].iloc[0] == 100


def test_a_funds_dropped_session_comes_from_its_hours():
    d = frame([100, 101, 102, 103, 104])
    day = d.index[2]
    ix = pd.DatetimeIndex([t + pd.Timedelta(hours=h) for t in d.index for h in (10, 14)]).tz_localize("Asia/Kolkata")
    c = np.repeat(d["Close"].to_numpy(), 2)
    h = pd.DataFrame({"Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Volume": 5.0}, index=ix)
    got = bars.clean(d.drop(day), hourly=h)
    assert got.loc[day, "Close"] == 102 and got.loc[day, "Volume"] == 10 and [x[0] for x in got.attrs["fixed"]] == [day]
    wrong = d.copy()
    wrong.loc[day, "Close"] = 90.0                                         # a close that never traded that day
    assert bars.clean(wrong, hourly=h).loc[day, "Close"] == 102
    assert bars.clean(d, hourly=h).attrs["fixed"] == []


def test_the_next_rebalance_is_never_the_one_already_done():
    import ranks_view as V
    for sig, want in (("2026-11-30", "31 Dec 2026"), ("2027-01-29", "26 Feb 2027"), ("2026-12-31", "29 Jan 2027")):
        assert V._next_rebalance(pd.Timestamp(sig)) == want
