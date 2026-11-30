"""v19 - Anumaan's surprise column and its two upper tapes, for every stock that was ever in the point-in-time U500.

    SANKET_STORE=<dir> python3 studies/v19_anumaan_timing/signals.py <Indicator checkout>

Runs the Indicator terminal's port of anumaan.pine (terminal/engine/anumaan.py, script defaults, H = 10) on each
stock's own daily bars, split-adjusted: close = the panel's adjusted price exp(C); open, high, low = that close times
the session's open/close, high/close, low/close from NSE's file. A stock's bars are the sessions it traded. The whole
history is used (the script on TradingView sees its last 5,000 bars; here every stock has fewer than 5,200).
Writes $SANKET_STORE/v19_anumaan.npz: u (surprise, σ), T (trend tape), ladX / ladOk / ladN (stretch-ladder tape:
lean, settled, rungs outside on the side it leans), settled,
as date x stock arrays over the panel's columns, NaN where not computed.
"""
import glob, os, sys, time
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
IND = os.path.abspath(sys.argv[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(IND, "terminal"))
import ranks as RK                              # noqa: E402
from engine import anumaan as AN                # noqa: E402
AN.CALC_BARS = 10 ** 6                          # the whole history

STORE = os.environ["SANKET_STORE"]
load = lambda n: pd.read_parquet(os.path.join(STORE, f"panel_{n}.parquet"))
R = load("ret")


def highr():
    p = os.path.join(STORE, "panel_highr.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    files = sorted(glob.glob(os.path.join(STORE, "eq", "*.parquet")))
    D = pd.concat([pd.read_parquet(f, columns=["date", "symbol", "isin", "high", "close", "value"]) for f in files], ignore_index=True)
    D["isin"] = D["isin"].astype(str).where(D["isin"].astype(str).str.startswith("INE"))
    first_isin = D.dropna(subset=["isin"]).sort_values("date").groupby("symbol")["isin"].first()
    D["id"] = D["isin"].fillna(D["symbol"].map(first_isin)).fillna("SYM:" + D["symbol"])
    D = D.sort_values(["date", "id", "value"]).drop_duplicates(["date", "id"], keep="last")
    D["highr"] = (D["high"] / D["close"]).where((D["close"] > 0) & (D["high"] >= D["close"] * 0.9999))
    P = D.pivot(index="date", columns="id", values="highr").astype("float32")
    P.columns = P.columns.astype(str)
    P = P.reindex(index=R.index)
    P.to_parquet(p)
    return P


HI = highr().reindex(columns=R.columns).fillna(1.0).to_numpy(np.float64)
OP = load("openr").reindex(columns=R.columns).fillna(1.0).to_numpy(np.float64)
LO = load("lowr").reindex(columns=R.columns).fillna(1.0).to_numpy(np.float64)
r = R.to_numpy(np.float64)
C = np.cumsum(np.log1p(np.nan_to_num(r, nan=0.0)), axis=0)
traded = np.isfinite(r)
dates = R.index


def one(j):
    rows = np.where(traded[:, j])[0]
    if len(rows) < 300:
        return j, None
    c = np.exp(C[rows, j])
    d = pd.DataFrame(dict(open=c * OP[rows, j], high=np.maximum(c * HI[rows, j], c), low=np.minimum(c * LO[rows, j], c), close=c,
                          volume=1.0), index=dates[rows])
    d["high"] = np.maximum(d["high"], d["open"])
    d["low"] = np.minimum(d["low"], d["open"])
    s = AN.run(d)["series"]
    return j, (rows, np.stack([s["u"], s["T"], s["ladX"], s["ladOk"].astype(float), s["settled"].astype(float), s["ladN"].astype(float)]).astype(np.float32))


if __name__ == "__main__":
    t0 = time.time()
    if len(sys.argv) > 2 and sys.argv[2] == "--time":
        j = int(np.argmax(traded.sum(0)))
        one(j)
        print(f"one stock, {traded[:, j].sum()} bars: {time.time() - t0:.1f}s")
        sys.exit()
    E = RK.Engine(RK.Panel(R.index, R.columns, r, np.nan_to_num(load("value").reindex(columns=R.columns).to_numpy(np.float64)),
                           load("close").reindex(columns=R.columns).to_numpy(np.float64), np.zeros(R.shape[1]),
                           pd.Series(R.columns, index=R.columns)), from_listing=True)
    ever = sorted(set(np.concatenate([E.members[i] for i in E.month_ends])))
    print(f"stocks ever in the U500: {len(ever)}", flush=True)
    out = np.full((6, len(dates), R.shape[1]), np.nan, dtype=np.float32)
    with mp.get_context("fork").Pool(4) as pool:
        for n, (j, res) in enumerate(pool.imap_unordered(one, ever, chunksize=4)):
            if res is not None:
                rows, a = res
                out[:, rows, j] = a
            if n % 200 == 0:
                print(f"{n}/{len(ever)} [{time.time() - t0:.0f}s]", flush=True)
    np.savez_compressed(os.path.join(STORE, "v19_anumaan.npz"), u=out[0], T=out[1], ladX=out[2], ladOk=out[3], settled=out[4], ladN=out[5],
                        cols=np.array(R.columns), dates=np.array(dates))
    print(f"written [{time.time() - t0:.0f}s]")
