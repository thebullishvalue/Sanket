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


def actions(rows, day="%Y-%m-%d"):
    x = "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n" + "".join(
        f"{s},{k},{k} Ltd,,,,{d.strftime(day)},,,{p}  \n" for s, k, d, p in rows)
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("Bc.csv", x)
    return b.getvalue()


class Web:
    def __init__(self, days, pr=None):
        self.pr = pr                     # date -> that evening's list of corporate actions; None: an empty one every day
        self.days = days                 # date -> bytes, or a status code

    def get(self, url, headers=None, timeout=None):
        if "/PR" in url:
            d = pd.to_datetime(url.split("/PR")[1][:6], format="%d%m%y").date()
            a = self.pr.get(d) if self.pr is not None else actions([])
            return type("R", (), dict(status_code=200 if a else 404, content=a or b""))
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


def test_a_bonus_or_split_day_is_the_stocks_own_move():
    """TRENT's 1:2 bonus (4 Jun 2026) was stored as a 33% loss and BOSCHLTD's 3:1 bonus with a 10-to-2 split (23 Dec 2026)
    as no move at all: NSE's previous close is never adjusted."""
    f = nse_eq.action_factor
    assert f("BONUS 1:2") == pytest.approx(2 / 3) and f("FVSPLT FRM RS 10 TO RE 1") == pytest.approx(0.1)
    assert f("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share") == pytest.approx(0.2)
    assert f("Bon 1:1/Fv Spl Rs.5tore.1") == pytest.approx(0.1)
    for other in ("DIV - RS 6 PER SH", "Div Fin-20%+Spl- 40%", "Bonus Preference Shares 21:1", "Sch Of Agmt- Bonus Deb1:1",
                  "RGHTS 1:4 @ PREM RS 10", "DEMERGER"):
        assert f(other) == 1.0
    r = nse_eq.day_return(pd.Series([66.6, 5.97, 99.0, 45.0]), pd.Series([100.0, 100.0, 100.0, 100.0]),
                          pd.Series([2 / 3, 0.05, 0.5, 1.0]))
    assert r[0] == pytest.approx(-0.001) and r[1] == pytest.approx(0.194)
    assert r[2] == pytest.approx(-0.01)                                    # a factor the price does not show is not used
    assert pd.isna(r[3])                                                   # and a jump NSE lists no factor for is dropped


@pytest.mark.parametrize("day", ["%Y-%m-%d", "%d/%m/%Y"])
def test_the_factor_comes_from_the_days_list_or_the_one_before(day):
    d, e = date(2026, 12, 23), date(2026, 12, 22)
    rows = [("EQ", "ABC", d, "BONUS 3:1"), ("EQ", "ABC", d, "FVSPLT FRM RS 10 TO RS 2"), ("BE", "ABC", d, "BONUS 3:1"),
            ("EQ", "ABCDVR", e, "BONUS 1:1")]
    s = Web({d: bhav(d, ROWS)}, {e: actions(rows, day)})     # the 23rd's own list is not out yet
    assert nse_eq.factors(d, s).to_dict() == {"ABC": pytest.approx(0.05)}
    assert len(nse_eq.session(d, s)) == 2
    with pytest.raises(nse_eq.Unanswered):
        nse_eq.session(d, Web({d: bhav(d, ROWS)}, {}))                     # no list at all: ask again, never guess
