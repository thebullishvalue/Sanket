"""nse_eq: what a day's answer from NSE means."""
import io, sys, zipfile
from datetime import date
from pathlib import Path

import pandas as pd, pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import nse_eq                            # noqa: E402


def bhav(d, rows):
    x = pd.DataFrame([dict(TradDt=f"{d:%Y-%m-%d}", SctySrs=s, TckrSymb=k, ISIN=i, FinInstrmNm=k + " LTD", ClsPric=101.0,
                           PrvsClsgPric=100.0, TtlTrfVal=1e8, OpnPric=100, HghPric=102, LwPric=99) for k, i, s in rows])
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("x.csv", x.to_csv(index=False))
    return b.getvalue()


class Web:
    def __init__(self, days):
        self.days = days                 # date -> bytes, or a status code

    def get(self, url, headers=None, timeout=None):
        d = pd.Timestamp(url.split("0_0_0_")[1][:8]).date()
        a = self.days.get(d, 404)
        return type("R", (), dict(status_code=200 if isinstance(a, bytes) else a, content=a if isinstance(a, bytes) else b""))


ROWS = [("ABC", "INE000A01011", "EQ"), ("GOLDBEES", "INF204KB17I5", "EQ"), ("ABCDVR", "IN9000A01011", "EQ"), ("XY", "INE000B01011", "BE")]


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(nse_eq.time, "sleep", lambda s: None)


def test_funds_are_not_stocks():
    d = date(2026, 12, 24)
    assert set(nse_eq.session(d, Web({d: bhav(d, ROWS)}))["id"]) == {"INE000A01011", "SYM:ABCDVR"}


def test_a_weekend_session_is_read_and_a_holiday_is_none():
    d = date(2026, 11, 8)                                                  # a Sunday: Muhurat trading
    assert len(nse_eq.session(d, Web({d: bhav(d, ROWS)}))) == 2
    assert nse_eq.session(date(2026, 12, 25), Web({})) is None


def test_no_answer_is_not_a_holiday():
    d = date(2026, 12, 24)
    with pytest.raises(nse_eq.Unanswered):
        nse_eq.session(d, Web({d: 503}))


def test_nothing_after_an_unanswered_day_is_given(monkeypatch):
    days = {date(2026, 12, k): bhav(date(2026, 12, k), ROWS) for k in (21, 22, 24)}
    days[date(2026, 12, 23)] = 503
    monkeypatch.setattr(nse_eq.requests, "Session", lambda: Web(days))
    new = nse_eq.sessions_after(date(2026, 12, 20), date(2026, 12, 25))
    assert sorted(new["date"].dt.day.unique()) == [21, 22] and new.attrs["unanswered"] == "23 Dec 2026"
    days[date(2026, 12, 23)] = bhav(date(2026, 12, 23), ROWS)
    new = nse_eq.sessions_after(date(2026, 12, 20), date(2026, 12, 25))
    assert sorted(new["date"].dt.day.unique()) == [21, 22, 23, 24] and "unanswered" not in new.attrs
