"""12.9.0: every line stands in a box, and the page says what the code does."""
from __future__ import annotations

import ast
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import edge  # noqa: E402
import engine as eng  # noqa: E402
import ledger as lg  # noqa: E402
import ranks as RK  # noqa: E402
import ranks_view as RV  # noqa: E402
import say  # noqa: E402

PAGES = [ROOT / "sanket.py", ROOT / "ranks_view.py", ROOT / "engine.py", ROOT / "edge.py"]
BANNED = re.compile(r"vol units|h-bar|[Bb]lock.bootstrap|before v\d|Retired in v|\bR[03] [−-]|Mom 6-1|as shipped|"
                    r"next open;|\bin the last 5 bars|Within 5|hold window|ended today|fire bar|excludes zero")


def said(path: Path) -> list[str]:
    """Every string in the code that is not a docstring, an f-string's fixed parts included."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body
            and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    skip = {id(c) for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "VERDICTS"
            for c in ast.walk(n)}                                    # the study's own notes on its ladder, never shown
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs | skip]


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.stem)
def test_no_code_or_short_form_reaches_the_page(path):
    found = [s for s in said(path) if BANNED.search(s)]
    assert not found, found


def test_the_scan_can_fail(tmp_path):
    bad = tmp_path / "x.py"
    bad.write_text('"""Mom 6-1 in a docstring is not shown."""\nx = 3\ny = f"Mom 6-1 is {x}"\n', encoding="utf-8")
    assert [s for s in said(bad) if BANNED.search(s)] == ["Mom 6-1 is "]


@pytest.mark.parametrize("path", PAGES[:2], ids=lambda p: p.stem)
def test_no_note_on_the_bare_page_and_every_input_explains_itself(path):
    calls = [n for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute)]
    assert not [n.lineno for n in calls if n.func.attr in {"render_note", "caption", "error", "warning", "info"}
                and getattr(n.func.value, "id", "") in {"ui", "st"}]
    asked = [n for n in calls if n.func.attr in {"selectbox", "text_input", "text_area", "date_input"}]
    assert asked and not [n.lineno for n in asked if "help" not in {k.arg for k in n.keywords}]


def test_a_figure_stays_on_its_side_of_the_line():
    assert say.near(0.998, (0, 1)) == "+0.998" and say.near(1.0, (0, 1)) == "+1.00" and say.near(-0.003) == "−0.003"
    assert say.near(49.7, (50,), 0, False) == "49.7" and say.near(47.2, (50,), 0, False) == "47" and say.near(0.0) == "0.00"
    assert (say.tone(0.0004), say.tone(0.001), say.tone(-0.02), say.tone(np.nan)) == ("neutral", "success", "danger", "neutral")
    for x in np.random.default_rng(1).normal(1, .01, 400):
        assert (float(say.near(x, (0, 1)).replace("−", "-")) >= 1) == (x >= 1)


def test_every_verdict_has_a_name_for_the_page():
    codes = set(re.findall(r'return \("([A-Z -]+)"', inspect.getsource(edge.EdgeStudy.verdict)))
    assert codes and codes <= set(edge.WORDS) and codes <= set(edge.VERDICTS)


@pytest.mark.parametrize("n, dates, edge_, lo, hi, word", [
    (900, 600, .05, .02, .08, "after a cost"), (900, 600, -.05, -.08, -.02, "opposite"),
    (900, 600, .001, -.02, .02, "would have shown"), (8, 8, .1, -1., 1., "are needed")])
def test_a_verdict_is_told_in_words(n, dates, edge_, lo, hi, word):
    r = dict(side="P_buy", era="holdout", n_events=n, n_dates=dates, n_eff=9000, edge=edge_, ci_lo=lo, ci_hi=hi, hit=50.,
             net=edge_ - .01, cost_charge=.01, mde=.02, blocks=dates / 10)
    st = edge.EdgeStudy("", None, "Daily", "", 0, "", 10, 80., 50, 50, 1, "", "", 5., 0., "", results={"P_buy": {"holdout": r}})
    detail = st.verdict("P_buy")[2]
    assert word in detail and not re.search(r"holdout|gross|CI\b|bp\b|nan", detail), detail


@pytest.fixture(scope="module")
def L():
    live = RK.live(fetch=False)
    return {"record": live["record"], "book": {"record": live["book"]["record"]}}


def test_ten_years_are_counted_as_ten(L):
    T = RV._tested(L)
    assert T["book"]["years"] == T["top"]["years"] == T["chosen"]["years"] == 10
    assert (T["book"]["up"], T["top"]["up"]) == (8, 9)


def test_the_text_and_the_table_quote_the_same_year(L):
    T = RV._tested(L)["book"]
    rec = L["book"]["record"]
    held = rec[rec["entry"].dt.year == 2025]
    assert T["by_year"][2025] == pytest.approx(np.prod(1 + held["ex"]) - 1) and len(held) == 12
    assert "2025 −2.6%" in RV._listed(T["by_year"][T["by_year"].index <= 2026], 4)


def test_the_page_reads_the_study_that_the_signals_quote():
    """The quoted figures live in four texts; a new measurement has to reach them all."""
    text = "".join(said(ROOT / "sanket.py")) + "".join(eng.SET_RECORD.values())
    from forward import TESTED
    for (s, h), v in TESTED.items():
        assert text.count(f"{100 * abs(v):.2f}%") >= 4, (s, h)
    assert lg.STRONG == 1.0 and eng.HORIZON == 10
