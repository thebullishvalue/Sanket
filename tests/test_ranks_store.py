"""ranks_store: the Ranked Book's append-only data store, and the guard on the nightly commit."""
import os, subprocess, sys
from pathlib import Path

import numpy as np, pandas as pd, pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ranks_store as store              # noqa: E402

D = pd.bdate_range("2026-01-01", periods=80)


def day(d, rows):
    """nse_eq.session-like rows: (id, symbol, value, ret)."""
    return pd.DataFrame([dict(date=d, id=i, symbol=s, name=f"{s} LTD", ret=r, value=v, close=100.0,
                              openr=1.0, highr=1.01, lowr=0.99) for i, s, v, r in rows])


@pytest.fixture
def root(tmp_path):
    panel = pd.DataFrame({"date": np.repeat(D[:60], 2), "id": ["INE000A01011", "INE000B01011"] * 60,
                          "ret": np.float32(0.01), "value": np.float32(1e8), "close": np.float32(100)})
    base = pd.DataFrame({"id": ["INE000A01011", "INE000B01011"], "nh0": [300, 10], "symbol": ["ABC", "XYZ"], "name": ["ABC LTD", "XYZ LTD"]})
    store.migrate(panel, base, tmp_path)
    return tmp_path


def history(root):
    p, b = store.load(root)
    return b.set_index("id")["nh0"].add(p[p["ret"].notna()].groupby("id").size(), fill_value=0)


def test_migrate_round_trip(root):
    p, b = store.load(root)
    assert len(p) == 120 and set(p["id"]) == {"INE000A01011", "INE000B01011"}
    assert dict(zip(b["id"], b["nh0"])) == {"INE000A01011": 300, "INE000B01011": 10}
    assert len(store.stored(root)) == 60


def test_append_is_once_and_counts_thin_stocks(root):
    new = day(D[60], [("INE000A01011", "ABC", 1e8, 0.02), ("INE000T01011", "TINY", 1e4, 0.03)])
    assert store.append(new, root, log=lambda m: None) == [D[60]]
    assert store.append(new, root, log=lambda m: None) == []                   # held already: nothing written
    p, b = store.load(root)
    assert "INE000T01011" not in set(p["id"])                                    # thin: kept only as a count
    assert b.set_index("id").loc["INE000T01011", "nh0"] == 1
    assert b.set_index("id").loc["INE000T01011", "symbol"] == "TINY"             # its name is known (names ledger)
    assert history(root)["INE000A01011"] == 300 + 61


def test_a_stock_trading_enough_today_is_kept_in_full(root):
    store.append(day(D[60], [("INE000N01011", "NEW", 2e7, 0.01)]), root, log=lambda m: None)
    p, _ = store.load(root)
    assert "INE000N01011" in set(p["id"])


def test_a_stored_file_is_never_rewritten(root):
    with pytest.raises(FileExistsError):
        store._write(pd.DataFrame(columns=store.SCHEMA.names), store._sess(root, D[0]), store.SCHEMA)


def test_roll_drops_whole_months_and_keeps_history_exact(root):
    before = history(root)
    gone = store.roll(root, keep=30, log=lambda m: None)
    assert gone and len(store.stored(root)) >= 30
    assert all(store.stored(root)[0].to_period("M") > pd.Period(m) for m in gone)
    assert history(root).equals(before)


def test_a_recorded_split_survives_its_old_rows_leaving(root):
    store.append(day(D[60], [("INE000A01029", "ABC", 1e8, 0.01), ("INE000B01011", "XYZ", 1e8, 0.01)]), root, log=lambda m: None)
    store.record_aliases({"INE000A01029": "INE000A01011"}, root, D[60], log=lambda m: None)
    assert store.record_aliases({"INE000A01029": "INE000A01011"}, root, D[61], log=lambda m: None) == 0
    before = history(root)["INE000A01011"]
    store.roll(root, keep=20, log=lambda m: None)
    h = history(root)
    assert "INE000A01029" not in h.index and h["INE000A01011"] == before == 300 + 61
    p, b = store.load(root)
    assert set(p["id"]) == {"INE000A01011", "INE000B01011"}


def test_prepend_extends_back_and_keeps_every_count(root):
    before = history(root)
    old = pd.bdate_range(end=D[0] - pd.Timedelta(days=1), periods=20)
    new = pd.concat([day(d, [("INE000A01011", "ABC", 1e8, 0.01), ("INE000B01011", "XYZ", 1e8, np.nan),
                             ("INE000Z01011", "GONE", 1e8, 0.02)]) for d in old], ignore_index=True)
    wrote = store.prepend(new, root, nh_before=pd.Series({"INE000Z01011": 7}), log=lambda m: None)
    assert wrote == list(old) and store.stored(root)[0] == old[0]
    after = history(root)
    assert after["INE000A01011"] == before["INE000A01011"]          # its 20 returns moved from nh0 into the panel
    assert after["INE000B01011"] == before["INE000B01011"]          # no returns: nh0 untouched
    assert after["INE000Z01011"] == 7 + 20                          # a stock new to the store: its earlier count, then these
    b = pd.read_parquet(root / "base.parquet").set_index("id")
    assert b.loc["INE000A01011", "nh0"] == 280 and b.loc["INE000Z01011", "symbol"] == "GONE"
    assert store.prepend(new, root, log=lambda m: None) == []       # nothing older than the store now


def test_prepend_refuses_rows_that_are_not_the_stores_stocks(root):
    old = pd.bdate_range(end=D[0] - pd.Timedelta(days=1), periods=20)
    new = pd.concat([day(d, [("INE000B01011", "XYZ", 1e8, 0.01)]) for d in old], ignore_index=True)
    with pytest.raises(ValueError, match="more returns than base counts"):
        store.prepend(new, root, log=lambda m: None)              # B had 10 returns before the store, not 20
    assert store.stored(root)[0] == D[0]                          # nothing written


def test_a_second_split_found_on_the_same_session_gets_its_own_file(root):
    store.record_aliases({"INE000A01029": "INE000A01011"}, root, D[59], log=lambda m: None)
    store.record_aliases({"INE000B01029": "INE000B01011"}, root, D[59], log=lambda m: None)
    assert store.aliases(root) == {"INE000A01029": "INE000A01011", "INE000B01029": "INE000B01011"}
    assert len(list((root / "aliases").glob("*.parquet"))) == 2


def _git(cwd, *a):
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=cwd, check=True, capture_output=True, text=True)


def test_guard_refuses_a_rewritten_session_and_passes_a_normal_night(tmp_path):
    _git(tmp_path, "init", "-q")
    s = tmp_path / "data" / "ranks" / "sessions" / "2026"
    s.mkdir(parents=True)
    (s / "2026-01-01.parquet").write_bytes(b"x" * 1000)
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    guard = [sys.executable, str(ROOT / "scripts" / "check_bundle_growth.py")]
    (s / "2026-01-02.parquet").write_bytes(b"y" * 50_000)                          # a normal night: one new session
    _git(tmp_path, "add", "-A")
    assert subprocess.run(guard, cwd=tmp_path, capture_output=True).returncode == 0
    _git(tmp_path, "commit", "-qm", "night")
    (s / "2026-01-01.parquet").write_bytes(b"z" * 1000)                            # a stored session rewritten
    _git(tmp_path, "add", "-A")
    r = subprocess.run(guard, cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 1 and "append-only" in r.stdout
    _git(tmp_path, "reset", "-q", "--hard")
    big = tmp_path / "data" / "ranks" / "panel.parquet"                             # the old way: a big file rewritten
    big.write_bytes(b"a" * 2_000_000)
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "big")
    big.write_bytes(b"b" * 2_000_000)
    _git(tmp_path, "add", "-A")
    assert subprocess.run(guard, cwd=tmp_path, capture_output=True).returncode == 1


def test_a_session_missing_between_two_is_filled_only_when_asked(root):
    gap = pd.Timestamp("2026-02-01")                                       # a Sunday: the Budget session
    new = day(gap, [("INE000A01011", "ABC", 1e8, -0.02), ("INE000N01011", "NEWCO", 1e8, 0.01)])
    before = history(root)
    assert store.append(new, root, log=lambda m: None) == []
    assert store.append(new, root, log=lambda m: None, fill=True) == [gap]
    p, b = store.load(root)
    assert p.set_index(["date", "id"]).loc[(gap, "INE000A01011"), "ret"] == pytest.approx(-0.02)
    after = history(root)
    assert after["INE000A01011"] == before["INE000A01011"] + 1 and after["INE000B01011"] == before["INE000B01011"]
    assert b.set_index("id").loc["INE000N01011", "symbol"] == "NEWCO"
    assert store.append(new, root, log=lambda m: None, fill=True) == []    # written once


def test_funds_are_left_out_on_reading(root):
    store.append(day(D[60], [("INE000A01011", "ABC", 1e8, 0.0), ("SYM:LIQUIDBEES", "LIQUIDBEES", 9e9, 0.0)]), root, log=lambda m: None)
    assert "SYM:LIQUIDBEES" in set(store.load(root)[1]["id"])
    pd.DataFrame({"id": ["SYM:LIQUIDBEES"]}).to_parquet(root / "funds.parquet", index=False)
    p, b = store.load(root)
    assert "SYM:LIQUIDBEES" not in set(p["id"]) | set(b["id"]) and "INE000A01011" in set(p["id"])


def test_restored_rows_replace_the_count_and_keep_history_exact(root):
    thin = day(D[60], [("INE000A01011", "ABC", 1e8, 0.0), ("INE000T01011", "TINY", 1e3, 0.03)])
    store.append(thin, root, log=lambda m: None)
    assert "INE000T01011" not in set(store.load(root)[0]["id"])            # stored as a count only
    n = history(root)["INE000T01011"]
    rows = store._rows(thin[thin["id"] == "INE000T01011"].reset_index(drop=True), D[60], {"INE000T01011"})
    store._write(rows, root / "restored.parquet", store.SCHEMA)
    p, _ = store.load(root)
    assert p.set_index("id").loc["INE000T01011", "ret"] == pytest.approx(0.03) and history(root)["INE000T01011"] == n


def test_a_restored_row_leaves_with_its_month_and_is_still_counted(root):
    extra = day(D[3], [("INE000R01011", "BACK", 1e8, 0.01)])
    store._write(store._rows(extra, D[3], {"INE000R01011"}), root / "restored.parquet", store.SCHEMA)
    before = history(root)
    store.roll(root, keep=30, log=lambda m: None)
    p, _ = store.load(root)
    assert p["date"].min() > D[3] and "INE000R01011" not in set(p["id"])
    assert history(root).eq(before.reindex(history(root).index)).all()


def test_a_corrected_bonus_day_is_read_in_place_of_the_stored_one():
    import ranks as RK
    panel, _ = store.load(RK.DATA)
    j = panel[(panel["id"] == "INE849A01020")].set_index("date")["ret"]      # TRENT, 1:2 bonus on 4 Jun 2026
    if pd.Timestamp("2026-06-04") in j.index:
        assert abs(float(j[pd.Timestamp("2026-06-04")])) < 0.01              # stored as -33%
