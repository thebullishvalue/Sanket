"""The Ranked Book's data on disk: an append-only store that git can carry for years.

The bundle used to be one parquet file rewritten every night, so each nightly commit added a full copy (12-16 MB) to
the repository's history: about 4 GB a year. Here every file, once written, is never changed again, so a night adds
only that session's own rows (about 50 KB) and the history grows with the data, not with the bundle.

    data/ranks/
      base.parquet                  frozen when the store began: id, nh0 (returns before the store's first session),
                                    symbol, name
      sessions/YYYY/YYYY-MM-DD.parquet
                                    one per session, written once: date, id, kept, ret, value, close, open_bp, high_bp,
                                    low_bp. A row with kept=False is a stock too thin to matter (see `keep_ids`): only
                                    whether it had a return is stored, so its count of history stays exact
      names/YYYY/YYYY-MM-DD.parquet the ids whose symbol or name was new or changed that session (most days: none)
      dropped/YYYY-MM.parquet       written when a month leaves the window: id, n (the returns it held), so a stock's
                                    count of history stays exact after its rows are gone
      funds.parquet                 id: the exchange-traded funds that earlier versions stored beside the stocks. They
                                    are left out on reading (NSE lists them in the same series; nse_eq drops them now)
      restored.parquet              rows that belong to stored sessions but were left out of them (v12.3.0: stocks whose
                                    ISIN, or listing, was too new to judge when the store began, reduced to a count);
                                    read in the place of the count
      adjusted.parquet              date, id, ret: the day's return on a bonus or split day stored before v12.4.0, which
                                    took NSE's raw previous close for an adjusted one; read in the place of the stored
      aliases/YYYY-MM-DD.parquet    later, first: a stock that moved to a new ISIN (ranks.join_splits), recorded the
                                    night it is found, so the two stay one stock after the old ISIN's rows leave
                                    (YYYY-MM-DD_2.parquet, ... for a second find on the same session)

Reading folds them back into what ranks.Engine has always taken: a panel of the sessions held and, per stock, the
returns it had before them (nh0), its latest symbol and name. Deleting a month's files (`roll`) keeps the checkout near
KEEP_SESSIONS sessions; it never rewrites a file, so it adds nothing to history either.

How far back: the Ranked Book needs three years, but the live log of P and L (forward.py, v12.2.0) computes them
on the 1,665 calendar days the Signal Screen fetches, so the store keeps about 4.6 years. It was extended back once
(`prepend`, from 2 May 2022) when that began.

scripts/check_bundle_growth.py runs before the nightly commit and refuses one that rewrites a stored file or adds more
than a few megabytes, so a change that brings the old growth back fails loudly instead of quietly.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

KEEP_SESSIONS = 1160    # the screen's 1,665 calendar days (about 1,130 sessions, for the live log) and a month to spare;
                        # the Ranked Book itself needs three years: the 252-session window and its 126-session lead-in
PRUNE_VALUE = 5e6       # a stock whose 126-session median traded value never reaches ₹50 lakh is nowhere near the top 500
MEDV_WIN, MEDV_MIN = 126, 63
OHLC = ("open_bp", "high_bp", "low_bp")
SCHEMA = pa.schema([("date", pa.timestamp("ms")), ("id", pa.string()), ("kept", pa.bool_()), ("ret", pa.float32()),
                    ("value", pa.float32()), ("close", pa.float32()),
                    ("open_bp", pa.int16()), ("high_bp", pa.int16()), ("low_bp", pa.int16())])
NAMES_SCHEMA = pa.schema([("date", pa.timestamp("ms")), ("id", pa.string()), ("symbol", pa.string()), ("name", pa.string())])


def _sess(root: Path, d) -> Path:
    d = pd.Timestamp(d)
    return root / "sessions" / f"{d:%Y}" / f"{d:%Y-%m-%d}.parquet"


def _names(root: Path, d) -> Path:
    d = pd.Timestamp(d)
    return root / "names" / f"{d:%Y}" / f"{d:%Y-%m-%d}.parquet"


def stored(root: Path) -> list[pd.Timestamp]:
    """The sessions held, oldest first (from the file names: nothing is read)."""
    return sorted(pd.Timestamp(p.stem) for p in (root / "sessions").glob("*/*.parquet"))


def exists(root: Path) -> bool:
    return (root / "base.parquet").exists() and (root / "sessions").is_dir()


def _write(df: pd.DataFrame, path: Path, schema: pa.Schema) -> None:
    """Write once: a file that exists is never replaced (the store's one rule)."""
    if path.exists():
        raise FileExistsError(f"{path} is already stored; a stored file is never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, path)


def _read_sessions(root: Path) -> pd.DataFrame:
    files = sorted(str(p) for p in (root / "sessions").glob("*/*.parquet"))
    if not files:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in
                             (("date", "datetime64[ms]"), ("id", object), ("kept", bool), ("ret", "float32"),
                              ("value", "float32"), ("close", "float32"))})
    t = ds.dataset(files, format="parquet", schema=SCHEMA).to_table()
    df = t.to_pandas(types_mapper={pa.int16(): pd.Int16Dtype()}.get)
    f = root / "restored.parquet"
    if f.exists():
        x = pq.read_table(f, schema=SCHEMA).to_pandas(types_mapper={pa.int16(): pd.Int16Dtype()}.get)
        x = x[x["date"].isin(df["date"].unique())]               # a month that left the window takes its rows with it
        df = pd.concat([df, x], ignore_index=True).drop_duplicates(["date", "id"], keep="last")
    f = root / "adjusted.parquet"
    if f.exists():
        x = pd.read_parquet(f).rename(columns={"ret": "adj"})
        df = df.merge(x, on=["date", "id"], how="left")
        df["ret"] = df["adj"].where(df["adj"].notna() & df["kept"].astype(bool), df["ret"]).astype("float32")
        df = df.drop(columns="adj")
    return df


def _known_names(root: Path, base: pd.DataFrame) -> pd.DataFrame:
    """id -> (symbol, name): the frozen base, then every names file in date order."""
    nm = base.set_index("id")[["symbol", "name"]].copy()
    files = sorted((root / "names").glob("*/*.parquet"))
    if files:
        led = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).sort_values("date")
        led = led.drop_duplicates("id", keep="last").set_index("id")[["symbol", "name"]]
        nm = pd.concat([nm[~nm.index.isin(led.index)], led])
    nm.index.name = "id"
    return nm


def aliases(root: Path) -> dict:
    """{later id: first id} from every aliases file, chains resolved to the first."""
    files = sorted((root / "aliases").glob("*.parquet"))
    if not files:
        return {}
    a = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    m = dict(zip(a["later"], a["first"]))
    out = {}
    for k in m:
        v, seen = m[k], {k}
        while v in m and v not in seen:
            seen.add(v)
            v = m[v]
        out[k] = v
    return out


def record_aliases(alias: dict, root: Path, when, log=print) -> int:
    """Store the pairs in `alias` not recorded yet (aliases/<when>.parquet, written once). Returns how many."""
    have = aliases(root)
    new = {k: v for k, v in alias.items() if k not in have}
    if not new:
        return 0
    f = root / "aliases" / f"{pd.Timestamp(when):%Y-%m-%d}.parquet"
    k = 1
    while f.exists():                        # a second find on the same session (a re-run, or the store extended back)
        k += 1
        f = root / "aliases" / f"{pd.Timestamp(when):%Y-%m-%d}_{k}.parquet"
    f.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"later": list(new), "first": list(new.values())}).to_parquet(f, index=False)
    log(f"aliases: {len(new)} new ISIN(s) recorded as the same stock")
    return len(new)


def funds(root: Path) -> set:
    """The ids that are exchange-traded funds, not stocks: never read back."""
    f = root / "funds.parquet"
    return set(pd.read_parquet(f)["id"]) if f.exists() else set()


def _remap(ids: pd.Series, m: dict) -> pd.Series:
    """ids with each key of m replaced by its value: one pass (Series.replace compares once per key)."""
    return ids.map(m).fillna(ids) if m else ids


def load(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(panel: date, id, ret, value, close, open_bp, high_bp, low_bp - the stored sessions' kept rows;
    base: id, nh0, symbol, name - nh0 counts every return a stock had before the panel's first session or in a row
    the store kept only as a count)."""
    base = pd.read_parquet(root / "base.parquet")
    df = _read_sessions(root)
    fund = funds(root)
    if fund:
        base, df = base[~base["id"].isin(fund)], df[~df["id"].isin(fund)]
    kept = df["kept"].to_numpy(bool)
    ghost = df.loc[~kept & np.isfinite(df["ret"].astype(float).to_numpy()), "id"].value_counts()
    panel = df.loc[kept].drop(columns=["kept"]).reset_index(drop=True)
    gone = [pd.read_parquet(f) for f in sorted((root / "dropped").glob("*.parquet"))]
    gone = pd.concat(gone, ignore_index=True).groupby("id")["n"].sum() if gone else pd.Series(dtype=float)
    nm = _known_names(root, base)
    nm, gone = nm[~nm.index.isin(fund)], gone[~gone.index.isin(fund)]
    b = base.set_index("id")[["nh0"]].astype(float)
    ids = b.index.union(nm.index).union(ghost.index).union(gone.index).union(pd.Index(panel["id"].unique()))
    b = b.reindex(ids).fillna(0.0)
    b["nh0"] = b["nh0"] + gone.reindex(ids).fillna(0).to_numpy() + ghost.reindex(ids).fillna(0).to_numpy()
    b["symbol"] = nm["symbol"].reindex(ids).fillna("").to_numpy()
    b["name"] = nm["name"].reindex(ids).fillna("").to_numpy()
    b.index.name = "id"
    al = aliases(root)
    if al:                                   # recorded splits: one stock under its first id, its latest symbol and name
        panel["id"] = _remap(panel["id"], al)
        panel = panel.sort_values(["date", "id"]).drop_duplicates(["date", "id"], keep="last").reset_index(drop=True)
        b = b.reset_index()
        b["later"] = b["id"].isin(list(al))
        b["id"] = _remap(b["id"], al)
        nh0 = b.groupby("id")["nh0"].sum()
        lab = b.replace({"symbol": {"": np.nan}, "name": {"": np.nan}}).sort_values("later").groupby("id")[["symbol", "name"]].last()
        b = pd.DataFrame({"nh0": nh0, "symbol": lab["symbol"].reindex(nh0.index).fillna(""),
                          "name": lab["name"].reindex(nh0.index).fillna("")})
        b.index.name = "id"
    return panel, b.reset_index()


def keep_ids(values: pd.DataFrame, today: pd.DataFrame) -> set:
    """The ids worth storing in full on a new session: any whose 126-session median traded value reaches PRUNE_VALUE
    somewhere in the stored window (with today), or that traded at least PRUNE_VALUE today. The rest are thin: a
    count of their returns is enough (ranks.trim did the same, by deleting their rows and counting them into nh0)."""
    v = pd.concat([values[["date", "id", "value"]], today[["date", "id", "value"]]], ignore_index=True)
    V = v.pivot_table(index="date", columns="id", values="value", aggfunc="last").sort_index()
    peak = V.rolling(MEDV_WIN, min_periods=MEDV_MIN).median().max()
    return set(peak[peak >= PRUNE_VALUE].index) | set(today.loc[today["value"] >= PRUNE_VALUE, "id"])


def _rows(g: pd.DataFrame, d: pd.Timestamp, keep: set) -> pd.DataFrame:
    """One session's rows in SCHEMA from nse_eq.session's: ids in `keep` in full, the rest as a count (a return or not)."""
    rows = pd.DataFrame({"date": d, "id": g["id"].astype(str), "kept": g["id"].isin(keep).to_numpy(),
                         "ret": g["ret"].astype("float32"), "value": g["value"].astype("float32"),
                         "close": g["close"].astype("float32")})
    for c, r in zip(OHLC, ("openr", "highr", "lowr")):
        rows[c] = (np.round((pd.to_numeric(g[r], errors="coerce").astype(float) - 1) * 1e4).clip(-32767, 32767)
                   .astype("Int16") if r in g else pd.array([pd.NA] * len(g), dtype="Int16"))
    thin = ~rows["kept"]
    rows.loc[thin, "ret"] = np.where(np.isfinite(rows.loc[thin, "ret"].astype(float)), 0.0, np.nan).astype("float32")
    rows.loc[thin, ["value", "close"]] = np.nan
    for c in OHLC:
        rows.loc[thin, c] = pd.NA
    return rows


def append(new: pd.DataFrame, root: Path, log=print, fill: bool = False) -> list[pd.Timestamp]:
    """Store every session in `new` (nse_eq.session rows) that the store does not hold, oldest first. Never rewrites.
    `fill`: also a session missing between two that are held (the weekend sessions NSE held before v12.3.0 asked for
    them); every count of history then includes it, as if it had been stored on its night."""
    if new is None or not len(new):
        return []
    have = set(stored(root))
    base = pd.read_parquet(root / "base.parquet")
    names = _known_names(root, base)
    df = _read_sessions(root)
    values = df.loc[df["kept"].to_numpy(bool), ["date", "id", "value"]]
    wrote = []
    for d, g in new.sort_values("date").groupby("date"):
        d = pd.Timestamp(d)
        inside = bool(have) and d < max(have)
        if d in have or (inside and (not fill or d < min(have))):
            continue                                     # held already, or older than the store
        g = g.drop_duplicates("id", keep="last").sort_values("id").reset_index(drop=True)
        rows = _rows(g, d, keep_ids(values, g))
        thin = ~rows["kept"]
        _write(rows, _sess(root, d), SCHEMA)
        # names: only what is new or changed
        cur = g.set_index("id")[["symbol", "name"]].astype(str)
        old = names.reindex(cur.index)
        diff = cur[old["symbol"].isna()] if inside else cur[(old["symbol"].astype(str) != cur["symbol"]) | (old["name"].astype(str) != cur["name"])]
        if len(diff):
            _write(diff.reset_index().assign(date=d), _names(root, d), NAMES_SCHEMA)
            names = pd.concat([names[~names.index.isin(diff.index)], diff])
        values = pd.concat([values, rows.loc[rows["kept"], ["date", "id", "value"]]], ignore_index=True)
        have.add(d)
        wrote.append(d)
        log(f"stored {d:%d %b %Y}: {int(rows['kept'].sum())} stocks in full, {int(thin.sum())} as a count"
            + (f", {len(diff)} name change(s)" if len(diff) else ""))
    return wrote


def roll(root: Path, keep: int = KEEP_SESSIONS, log=print) -> list[str]:
    """Drop whole months from the front while at least `keep` sessions remain: each month's returns are counted into
    dropped/YYYY-MM.parquet (written once), then its session files are deleted."""
    days = stored(root)
    out = []
    while days:
        m = days[0].to_period("M")
        month = [d for d in days if d.to_period("M") == m]
        if len(days) - len(month) < keep or len(month) == len(days):
            break
        x = _read_sessions(root)
        x = x.loc[x["date"].isin(month), ["id", "ret"]]
        n = x[np.isfinite(x["ret"].astype(float))].groupby("id").size().rename("n").reset_index()
        f = root / "dropped" / f"{m}.parquet"
        if f.exists():
            raise FileExistsError(f"{f} is already stored")
        f.parent.mkdir(parents=True, exist_ok=True)
        n.to_parquet(f, index=False)
        for d in month:
            _sess(root, d).unlink()
        days = days[len(month):]
        out.append(str(m))
        log(f"window: {m} counted and removed ({len(month)} sessions); {len(days)} held")
    return out


def migrate(panel: pd.DataFrame, base: pd.DataFrame, root: Path) -> None:
    """One-off: a single-file bundle (panel, base) into this store. Every row is kept (the old bundle was pruned
    already, its thin stocks counted into nh0); base is frozen as it is."""
    if exists(root):
        raise FileExistsError(f"{root} already holds a store")
    root.mkdir(parents=True, exist_ok=True)
    base[["id", "nh0", "symbol", "name"]].to_parquet(root / "base.parquet", index=False)
    p = panel.copy()
    p["kept"] = True
    for c in OHLC:
        if c not in p:
            p[c] = pd.array([pd.NA] * len(p), dtype="Int16")
    for d, g in p.groupby("date"):
        _write(g.sort_values("id"), _sess(root, d), SCHEMA)


def prepend(new: pd.DataFrame, root: Path, nh_before: "pd.Series | None" = None, log=print) -> list[pd.Timestamp]:
    """One-off: store sessions OLDER than the store's first (nse_eq.session rows), so the store reaches further back.

    Every count of history stays exactly what it was: a stock's base nh0 (its returns before the store) loses the
    returns the new sessions now hold, in full or as a count. `nh_before` gives, for an id base does not know, its
    returns before new's first session. Thin stocks are stored as a count, by keep_ids' rule over the new sessions and
    the stored ones together. No names files are written (base keeps each id's latest symbol and name; an id new to the
    store takes its latest symbol in `new`). base.parquet is rewritten once; each session file is written once."""
    days = stored(root)
    if not days:
        raise ValueError("prepend needs a store to extend")
    new = new[new["date"] < days[0]].copy()
    if not len(new):
        return []
    new = new.sort_values(["date", "id"]).drop_duplicates(["date", "id"], keep="last")
    base = pd.read_parquet(root / "base.parquet")
    df = _read_sessions(root)
    vals = pd.concat([new[["date", "id", "value"]], df.loc[df["kept"].to_numpy(bool), ["date", "id", "value"]]],
                     ignore_index=True)
    V = vals.pivot_table(index="date", columns="id", values="value", aggfunc="last").sort_index()
    peak = V.rolling(MEDV_WIN, min_periods=MEDV_MIN).median().max()
    keep = set(peak[peak >= PRUNE_VALUE].index)
    fin = new[np.isfinite(new["ret"].astype(float))].groupby("id").size()
    b = base.set_index("id")
    nh0 = b["nh0"].astype(float) - fin.reindex(b.index).fillna(0)
    if (nh0 < 0).any():
        bad = nh0[nh0 < 0]
        raise ValueError(f"{len(bad)} id(s) would hold more returns than base counts before the store, e.g. "
                         f"{bad.head(5).to_dict()}: the new rows are not the store's stocks")
    b["nh0"] = nh0.round().astype(int)
    extra = fin.index.difference(b.index)
    if len(extra):
        if nh_before is None:
            raise ValueError(f"{len(extra)} id(s) are not in base; pass nh_before for them")
        sym = new.sort_values("date").drop_duplicates("id", keep="last").set_index("id")["symbol"]
        add = pd.DataFrame({"nh0": nh_before.reindex(extra).fillna(0).round().astype(int).to_numpy(),
                            "symbol": sym.reindex(extra).fillna("").astype(str).to_numpy(), "name": ""}, index=extra)
        b = pd.concat([b, add])
    wrote = []
    for d, g in new.groupby("date"):
        d = pd.Timestamp(d)
        g = g.reset_index(drop=True)
        rows = _rows(g, d, keep | set(g.loc[g["value"] >= PRUNE_VALUE, "id"]))
        _write(rows, _sess(root, d), SCHEMA)
        wrote.append(d)
    b.index.name = "id"
    tmp = root / "base.parquet.tmp"
    b.reset_index()[["id", "nh0", "symbol", "name"]].to_parquet(tmp, index=False)
    os.replace(tmp, root / "base.parquet")
    log(f"prepended {len(wrote)} sessions ({wrote[0]:%d %b %Y} - {wrote[-1]:%d %b %Y}); base nh0 reduced for "
        f"{int((fin.reindex(base['id']).fillna(0) > 0).sum())} ids, {len(extra)} id(s) added")
    return wrote
