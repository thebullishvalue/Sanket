"""One-off (v12.2.0): extend the Ranked Book's store back to 2 May 2022, so the live log of P and L can compute them on
the 1,665 calendar days the Signal Screen fetches (about 4.6 years; the store held 3).

    SANKET_STORE=<dir with eq/YYYYMMDD.parquet, studies/v15_ranks/fetch.py's archive> \\
        python3 studies/v31_forward/extend_store.py [<store dir>, default data/ranks]

The rows are built as nse_eq.session builds them (id: the ISIN, or SYM:symbol; return from NSE's previous close, a
move beyond ±40% dropped; open, high and low as ratios to the close). On 20 Nov 2023, the store's first session, the
archive reproduces every stored row exactly. Before writing, each stock the store holds in full is checked: base's
count of its returns before the store must equal the archive's.
"""
import glob, os, sys
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
import nse_eq                    # noqa: E402
import ranks_store as store      # noqa: E402

START = pd.Timestamp("2022-05-02")
ARCH = os.environ["SANKET_STORE"]
DEST = __import__("pathlib").Path(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "ranks"))


def day(f):
    x = pd.read_parquet(f, columns=["symbol", "isin", "open", "high", "low", "close", "prev_close", "value"])
    d = pd.Timestamp(os.path.basename(f)[:8])
    isin = x["isin"].astype(str).str.strip()
    ret = x["close"] / x["prev_close"] - 1.0
    out = pd.DataFrame({"date": d, "id": np.where(isin.str.startswith("INE"), isin, "SYM:" + x["symbol"].astype(str)),
                        "symbol": x["symbol"].astype(str), "name": "", "ret": ret.where(ret.abs() <= nse_eq.JUMP)})
    out["value"], out["close"] = x["value"].to_numpy(), x["close"].to_numpy()
    out = pd.concat([out, nse_eq.ratios(x["open"], x["high"], x["low"], x["close"]).reset_index(drop=True)], axis=1)
    return out.drop_duplicates("id", keep="last")


if __name__ == "__main__":
    first = store.stored(DEST)[0]
    files = sorted(glob.glob(os.path.join(ARCH, "eq", "*.parquet")))
    when = pd.to_datetime([os.path.basename(f)[:8] for f in files])
    new = pd.concat([day(f) for f, w in zip(files, when) if START <= w < first], ignore_index=True)
    print(f"archive rows {len(new):,} over {new['date'].nunique()} sessions, {new['date'].min():%d %b %Y} - {new['date'].max():%d %b %Y}")

    # returns before START (for ids base does not know) and before the store's first session (the cross-check), from
    # v15's panel: its ids map the archive's early files, which carry no ISIN, to the stock's ISIN
    # The store's base was counted on v15's panel before v26 recovered 13 Jul 2020 (its file wrote the year in two digits
    # and was read as a holiday): leave that session out, as base does. It is every difference between the two.
    R = pd.read_parquet(os.path.join(ARCH, "panel_ret.parquet"))
    R = R.drop(index=[pd.Timestamp("2020-07-13")], errors="ignore")
    fin = np.isfinite(R.to_numpy(np.float64))
    before_start = pd.Series(fin[R.index < START].sum(0), index=R.columns.astype(str))
    before_store = pd.Series(fin[R.index < first].sum(0), index=R.columns.astype(str))
    base = pd.read_parquet(DEST / "base.parquet").set_index("id")
    held = pd.read_parquet(store._sess(DEST, first))
    full = held.loc[held["kept"], "id"]
    chk = pd.DataFrame({"base": base["nh0"].reindex(full), "archive": before_store.reindex(full).fillna(0)})
    agree = (chk["base"] == chk["archive"]).mean()
    print(f"history before the store, stocks held in full on {first:%d %b %Y}: base = archive for {agree:.2%} of {len(chk)}")
    if agree < 0.99:
        print(chk[chk["base"] != chk["archive"]].head(20))
        sys.exit("ids do not line up with base: nothing written")
    store.prepend(new, DEST, nh_before=before_start)
    print(f"store now {len(store.stored(DEST))} sessions from {store.stored(DEST)[0]:%d %b %Y}")
