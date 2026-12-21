"""ranks.join_splits: a stock that moves to a new ISIN (a face-value split) keeps its history."""
import os, sys
import numpy as np, pandas as pd, pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import ranks as RK                      # noqa: E402

D = pd.bdate_range("2026-01-01", periods=40)


def rows(i, days, ret=0.01):
    return pd.DataFrame({"date": D[days], "id": i, "ret": np.float32(ret), "value": np.float32(1e9), "close": np.float32(100)})


def test_split_joins_and_carries_history():
    panel = pd.concat([rows("INE000A01011", slice(0, 20)), rows("INE000A01029", slice(20, 40)),
                       rows("INE000B01011", slice(0, 40))], ignore_index=True)
    base = pd.DataFrame({"id": ["INE000A01011", "INE000A01029", "INE000B01011"], "nh0": [300, 2, 50],
                         "symbol": ["ABC", "ABC", "XYZ"], "name": ["", "ABC LTD", "XYZ LTD"]})
    p, b, alias = RK.join_splits(panel, base)
    assert alias == {"INE000A01029": "INE000A01011"}
    assert set(p["id"]) == {"INE000A01011", "INE000B01011"}
    assert (p["id"] == "INE000A01011").sum() == 40
    row = b.set_index("id").loc["INE000A01011"]
    assert row["nh0"] == 302 and row["name"] == "ABC LTD"
    assert "INE000A01029" not in set(b["id"])


def test_symbol_reused_long_after_is_not_joined():
    gap = RK.SPLIT_GAP + 5
    panel = pd.concat([rows("INE000A01011", slice(0, 10)), rows("INE000C01011", slice(10 + gap, 40)),
                       rows("INE000B01011", slice(0, 40))], ignore_index=True)   # the market trades through the gap
    base = pd.DataFrame({"id": ["INE000A01011", "INE000C01011", "INE000B01011"], "nh0": [0, 0, 0],
                         "symbol": ["ABC", "ABC", "XYZ"], "name": ["", "", ""]})
    _, _, alias = RK.join_splits(panel, base)
    assert alias == {}


def test_two_splits_chain_to_the_first():
    panel = pd.concat([rows("INE000A01011", slice(0, 10)), rows("INE000A01029", slice(10, 20)),
                       rows("INE000A01037", slice(20, 30))], ignore_index=True)
    base = pd.DataFrame({"id": ["INE000A01011", "INE000A01029", "INE000A01037"], "nh0": [0, 0, 0],
                         "symbol": ["ABC"] * 3, "name": [""] * 3})
    p, _, alias = RK.join_splits(panel, base)
    assert alias == {"INE000A01029": "INE000A01011", "INE000A01037": "INE000A01011"}
    assert set(p["id"]) == {"INE000A01011"}


def test_new_session_on_the_new_isin_joins_a_joined_bundle():
    panel = rows("INE000A01011", slice(0, 30))           # a bundle already stored joined
    base = pd.DataFrame({"id": ["INE000A01011"], "nh0": [400], "symbol": ["ABC"], "name": ["ABC LTD"]})
    new = rows("INE000A01029", slice(30, 31)).assign(symbol="ABC", name="ABC LTD")
    p, b = RK.extend(panel, base, new)
    p, b, alias = RK.join_splits(p, b)
    assert alias == {"INE000A01029": "INE000A01011"} and set(p["id"]) == {"INE000A01011"} and len(b) == 1


@pytest.mark.skipif(not (RK.DATA / "panel.parquet").exists(), reason="no bundle")
def test_mcx_ranks_with_its_history_after_its_2026_split():
    L = RK.live(fetch=False)
    E = L["engine"]
    rk = E.books()[-1]["rank"]
    mcx = rk[rk["symbol"] == "MCX"]
    assert len(mcx) == 1 and pd.notna(mcx["score"].iloc[0]) and pd.notna(mcx["resmom"].iloc[0])
    j = E.P.ids.get_loc(mcx["id"].iloc[0])
    assert E.nh[-1, j] > 3000                            # 2012 onwards, not the 236 sessions since the split
