"""v35 - v34's run with bonuses and splits in the returns (PROTOCOL.md). v34's code but for the marked lines.

    SANKET_STORE=<dir with eq/ from v15's fetch.py> python3 studies/v35_splits/run.py [panel|studies|all]

Writes its store beside the others ($SANKET_STORE/splits) and its outputs to out/. actions.py first.
"""
import glob, os, shutil, subprocess, sys, tempfile, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.environ["SANKET_STORE"]
DST = os.path.join(SRC, "splits")
sys.path.insert(0, ROOT)
from nse_eq import day_return             # noqa: E402  (v35: the rule the app uses)
JUMP = 0.40
what = sys.argv[1] if len(sys.argv) > 1 else "all"


def panel():
    os.makedirs(DST, exist_ok=True)
    if not os.path.exists(os.path.join(DST, "eq")):
        os.symlink(os.path.join(SRC, "eq"), os.path.join(DST, "eq"))
    cols = ["date", "symbol", "isin", "open", "high", "low", "close", "prev_close", "value", "deliv_pct"]
    parts = []
    for f in sorted(glob.glob(os.path.join(SRC, "eq", "*.parquet"))):
        x = pd.read_parquet(f)
        parts.append(x.reindex(columns=cols))
    D = pd.concat(parts, ignore_index=True)
    isin = D["isin"].astype(str)
    share, fund = isin.str.startswith(("INE", "IN9")), isin.str.startswith("INF")
    funds = set(D.loc[fund, "symbol"]) - set(D.loc[share, "symbol"])
    drop = fund | (~share & D["symbol"].isin(funds))
    wk = D["date"].dt.weekday >= 5
    print(f"rows {len(D):,} · fund rows dropped {int(drop.sum()):,} ({len(funds)} symbols) · weekend sessions "
          f"{D.loc[wk, 'date'].nunique()}: " + " ".join(sorted({f'{d:%Y-%m-%d}' for d in D.loc[wk, 'date']})), flush=True)
    D = D[~drop].copy()
    # from here v15's panel.py and v26's ratios, line for line
    D["isin"] = D["isin"].astype(str).where(D["isin"].astype(str).str.startswith("INE"))
    first_isin = D.dropna(subset=["isin"]).sort_values("date").groupby("symbol")["isin"].first()
    D["id"] = D["isin"].fillna(D["symbol"].map(first_isin)).fillna("SYM:" + D["symbol"])
    D = D.sort_values(["date", "id", "value"]).drop_duplicates(["date", "id"], keep="last")
    # v35: the ex-date's factor, by symbol, else by the stock's latest symbol, else by ISIN
    A = pd.read_csv(os.path.join(HERE, "out", "actions.csv"), parse_dates=["ex_date"])
    A = A[A["series"].isin(["EQ", "BE"])].drop_duplicates(["ex_date", "symbol", "subject"])
    latest = D.sort_values("date").groupby("id")["symbol"].last()
    f = pd.Series(np.nan, index=D.index)
    for key, col in ((D["symbol"], "symbol"), (D["id"].map(latest), "symbol"), (D["isin"], "isin")):
        m = A.groupby(["ex_date", col])["factor"].prod()
        f = f.fillna(pd.Series(m.reindex(pd.MultiIndex.from_arrays([D["date"], key])).to_numpy(), index=D.index))
    raw = D["close"] / D["prev_close"] - 1.0
    D["ret"] = day_return(D["close"], D["prev_close"], f.fillna(1.0))
    hit = f.notna()
    print(f"bonus and split days matched {int(hit.sum()):,} · read as real losses before {int((hit & (raw.abs() <= JUMP)).sum())} · "
          f"dropped before {int((hit & (raw.abs() > JUMP)).sum())} · still dropped {int((hit & D['ret'].isna()).sum())}", flush=True)
    ok = D["close"] > 0
    D["highr"] = (D["high"] / D["close"]).where(ok & (D["high"] >= D["close"] * 0.9999))
    D["lowr"] = (D["low"] / D["close"]).where(ok & (D["low"] <= D["close"] * 1.0001) & (D["low"] > 0))
    D["openr"] = (D["open"] / D["close"]).where(ok & (D["open"] > 0) & ((D["open"] / D["close"] - 1).abs() < 0.4))
    names = D.sort_values("date").groupby("id")["symbol"].last()
    # splits joined once, as v26's split_links and join
    span = D[D["ret"].notna()].groupby("id")["date"].agg(["min", "max"])
    pos = pd.Series(np.arange(D["date"].nunique()), index=np.sort(D["date"].unique()))
    link = {}
    for _, ids in names.groupby(names).groups.items():
        ids = sorted((i for i in ids if i in span.index), key=lambda i: span.loc[i, "min"])
        for a, b in zip(ids, ids[1:]):
            if 0 < pos[span.loc[b, "min"]] - pos[span.loc[a, "max"]] <= 10:
                link[b] = link.get(a, a)
    D["first"] = ~D["id"].isin(link)
    D["id"] = D["id"].map(link).fillna(D["id"])
    D = D.sort_values(["date", "id", "first"]).drop_duplicates(["date", "id"], keep="last")
    print(f"stocks {D['id'].nunique():,} · sessions {D['date'].nunique():,} · {D['date'].max():%d %b %Y} · split links {len(link)}", flush=True)
    for name, col in (("ret", "ret"), ("value", "value"), ("close", "close"), ("deliv", "deliv_pct"), ("openr", "openr"),
                      ("highr", "highr"), ("lowr", "lowr")):
        P = D.pivot(index="date", columns="id", values=col).astype("float32")
        P.columns = P.columns.astype(str)
        P.to_parquet(os.path.join(DST, f"panel_{name}.parquet"))
    D.sort_values("date").groupby("id")["symbol"].last().to_frame("symbol").to_parquet(os.path.join(DST, "panel_names.parquet"))
    pd.DataFrame({"later": list(link), "first": list(link.values())}).to_csv(os.path.join(HERE, "out", "splits.csv"), index=False)
    pd.Series(sorted(funds), name="symbol").to_frame().to_csv(os.path.join(HERE, "out", "funds.csv"), index=False)


def studies():
    tmp = tempfile.mkdtemp(prefix="v35_", dir=SRC)
    try:
        for d in ("studies/v15_ranks", "studies/v16_practical", "studies/v26_pick", "studies/v27_set_records",
                  "studies/v28_book_trend", "studies/v29_rank_trend", "data"):
            shutil.copytree(os.path.join(ROOT, d), os.path.join(tmp, d))
        for f in glob.glob(os.path.join(ROOT, "*.py")):
            shutil.copy(f, tmp)
        env = dict(os.environ, SANKET_STORE=DST, V26_NOJOIN="1")          # already joined in the panel
        # v16's file saves the app's book only when its size rule picks 20/100: here that book is saved whatever it picks
        p = os.path.join(tmp, "studies/v16_practical/practical.py")
        s = open(p).read()
        assert s.count("if chosen == (20, 100):") == 1
        s = s.replace("if chosen == (20, 100):", "chosen = (20, 100)\nif True:")
        s = s.replace("out = runs[chosen].drop", "out = runs[(20, 100)].drop")
        open(p, "w").write(s)
        # v15's bundle.py: only its first part (the record on the full panel); the live store is ranks_store's now
        p = os.path.join(tmp, "studies/v15_ranks/bundle.py")
        s = open(p).read().split("# ── the bundle ──")[0]
        open(p, "w").write(s)

        def go(name, *cmd):
            t = time.time()
            r = subprocess.run([sys.executable, *cmd], cwd=tmp, env=env, capture_output=True, text=True)
            open(os.path.join(HERE, "out", name + ".log"), "w").write(r.stdout)
            print(f"{name}: exit {r.returncode} [{time.time() - t:.0f}s]", flush=True)
            if r.returncode:
                print(r.stderr[-1500:], flush=True)
            return r.returncode

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as ex:                                  # two at a time: each holds the whole panel
            list(ex.map(lambda a: go(*a), [
                ("v15_confirm", "studies/v15_ranks/research.py", "confirm", "--years", "--composite", "B=F2,F3", "--composite", "D=F3,F4"),
                ("v15_record", "studies/v15_ranks/bundle.py"),
                ("v16", "studies/v16_practical/practical.py"),
                ("v27", "studies/v27_set_records/run.py")]))
        if go("v28", "studies/v28_book_trend/run.py") == 0:
            go("v29", "studies/v29_rank_trend/run.py")
        for a, b in (("data/ranks/record.parquet", "record.parquet"), ("data/ranks/book20_record.parquet", "book20_record.parquet"),
                     ("data/ranks/book20_state.parquet", "book20_state.parquet"),
                     ("studies/v29_rank_trend/out/broad_months.csv", "broad_months.csv"),
                     ("studies/v29_rank_trend/out/book20_months.csv", "book20_months.csv"),
                     ("studies/v29_rank_trend/out/results.md", "v29_results.md"),
                     ("studies/v16_practical/out/design.md", "v16_design.md"), ("studies/v16_practical/out/second.md", "v16_second.md"),
                     ("studies/v15_ranks/out/confirm.md", "v15_confirm.md"),
                     ("studies/v27_set_records/out/records_unjoined.csv", "v27_records.csv")):
            src = os.path.join(tmp, a)
            if os.path.exists(src):
                shutil.copy(src, os.path.join(HERE, "out", b))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if what in ("panel", "all"):
        panel()
    if what in ("studies", "all"):
        studies()
