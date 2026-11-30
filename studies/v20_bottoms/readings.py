"""v20 - Anumaan's readings (daily, weekly, market) on every U500 stock-day, with forward excess returns and bottom labels.

    SANKET_STORE=<dir> python3 studies/v20_bottoms/readings.py <Indicator checkout>

Runs the Indicator terminal's port of anumaan.pine (script defaults) on each stock's daily bars and on its weekly bars
(split-adjusted, as v19's signals.py builds them), and on the equal-weight U500 index (close-only bars). Writes
$SANKET_STORE/v20_rows.parquet: one row per stock per session it is in the U500 of the latest month-end, 2007-2026.
"""
import os, sys, time
import numpy as np, pandas as pd
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
IND = os.path.abspath(sys.argv[1])
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(IND, "terminal"))
import ranks as RK                              # noqa: E402
from engine import anumaan as AN                # noqa: E402
AN.CALC_BARS = 10 ** 6

STORE = os.environ["SANKET_STORE"]
load = lambda n: pd.read_parquet(os.path.join(STORE, f"panel_{n}.parquet"))
R = load("ret")
HI = load("highr").reindex(columns=R.columns).fillna(1.0).to_numpy(np.float64)
OP = load("openr").reindex(columns=R.columns).fillna(1.0).to_numpy(np.float64)
LO = load("lowr").reindex(columns=R.columns).fillna(1.0).to_numpy(np.float64)
r = R.to_numpy(np.float64)
C = np.cumsum(np.log1p(np.nan_to_num(r, nan=0.0)), axis=0)
traded = np.isfinite(r)
dates = R.index
H_FWD = (10, 21, 63)


def lag1(x):
    return np.r_[np.nan, x[:-1]]


def features(d):
    """The engine's readings on bars d, and the events between consecutive bars. NaN where a reading is not defined."""
    e = AN.run(d)
    s = e["series"]
    n = len(d)
    f = {}
    u, T, lx = s["u"], s["T"], s["ladX"]
    lok = s["ladOk"]
    f["u"], f["T"] = u, T
    f["ladX"] = np.where(lok, lx, np.nan)
    f["ladUp"] = np.where(lok, s["ladUp"], np.nan)
    f["ladDn"] = np.where(lok, s["ladDn"], np.nan)
    f["risk"] = np.where(s["regOk"], s["regRaw"], np.nan)
    f["rmom"] = np.where(np.isfinite(s["rMom"]), s["rmS"], np.nan)
    f["E"] = s["E"]
    f["mid"] = np.where(np.isfinite(s["midL"]), s["midSide"], np.nan)
    f["band"] = np.where(s["settled"], np.where(s["mU"], 1.0, np.where(s["mD"], -1.0, 0.0)), np.nan)
    with np.errstate(invalid="ignore"):
        Tp, up, lp = lag1(T), lag1(u), lag1(f["ladX"])
        okT, oku, okl = np.isfinite(T) & np.isfinite(Tp), np.isfinite(u) & np.isfinite(up), np.isfinite(f["ladX"]) & np.isfinite(lp)
        ev = lambda ok, c: np.where(ok, c.astype(float), np.nan)
        f["T_x0up"] = ev(okT, (Tp < 0) & (T >= 0))
        f["T_xm05up"] = ev(okT, (Tp < -0.5) & (T >= -0.5))
        f["T_x0dn"] = ev(okT, (Tp >= 0) & (T < 0))
        f["lad_x0up"] = ev(okl, (lp < 0) & (f["ladX"] >= 0))
        f["lad_x0dn"] = ev(okl, (lp >= 0) & (f["ladX"] < 0))
        dp = lag1(f["ladDn"])
        f["lad_release"] = ev(np.isfinite(f["ladDn"]) & np.isfinite(dp), (dp >= 3) & (f["ladDn"] < 3))
        f["u_x0up"] = ev(oku, (up < 0) & (u >= 0))
        f["u_x0dn"] = ev(oku, (up >= 0) & (u < 0))
        bp = lag1(f["band"])
        okb = np.isfinite(f["band"]) & np.isfinite(bp)
        f["band_in_lo"] = ev(okb, (bp == -1) & (f["band"] == 0))
        f["band_in_hi"] = ev(okb, (bp == 1) & (f["band"] == 0))
        rp = lag1(f["risk"])
        f["risk_leave"] = ev(np.isfinite(f["risk"]) & np.isfinite(rp), (rp == 2) & (f["risk"] < 2))
        mp_ = lag1(f["mid"])
        okm = np.isfinite(f["mid"]) & np.isfinite(mp_)
        f["mid_up"] = ev(okm, (mp_ == -1) & (f["mid"] == 1))
        f["mid_dn"] = ev(okm, (mp_ == 1) & (f["mid"] == -1))
    return {k: np.asarray(v, np.float32) for k, v in f.items()}


def bars(j):
    rows = np.where(traded[:, j])[0]
    c = np.exp(C[rows, j])
    d = pd.DataFrame(dict(open=c * OP[rows, j], high=c * HI[rows, j], low=c * LO[rows, j], close=c, volume=1.0), index=dates[rows])
    d["high"] = d[["high", "open", "close"]].max(axis=1)
    d["low"] = d[["low", "open", "close"]].min(axis=1)
    return rows, d


def one(j):
    rows, d = bars(j)
    if len(rows) < 300:
        return j, None
    fd = features(d)
    # weekly bars: Monday-Friday, labelled by their last session; used from that session on
    wk = d.groupby(d.index.to_period("W-FRI"))
    w = pd.DataFrame(dict(open=wk["open"].first(), high=wk["high"].max(), low=wk["low"].min(), close=wk["close"].last(), volume=1.0))
    w.index = wk.apply(lambda g: g.index[-1]).to_numpy()
    fw = features(w) if len(w) >= 60 else None
    out = {f"D_{k}": v for k, v in fd.items()}
    if fw is not None:
        pos = np.searchsorted(w.index.to_numpy(), d.index.to_numpy(), side="right") - 1
        for k, v in fw.items():
            out[f"W_{k}"] = np.where(pos >= 0, v[np.maximum(pos, 0)], np.nan).astype(np.float32)
    # context: the close against its 52-week high (252 traded bars)
    cl = d["close"].to_numpy()
    out["X_dd52"] = (cl / pd.Series(cl).rolling(252, min_periods=126).max().to_numpy() - 1).astype(np.float32)
    # bottoms, on the stock's own bars
    s = pd.Series(cl)
    lo21 = s.rolling(43, center=True, min_periods=43).min().to_numpy()
    lo63 = s.rolling(127, center=True, min_periods=127).min().to_numpy()
    f63 = s[::-1].rolling(63, min_periods=63).max()[::-1].shift(-1).to_numpy()
    f126 = s[::-1].rolling(126, min_periods=126).max()[::-1].shift(-1).to_numpy()
    with np.errstate(invalid="ignore"):
        sw = (cl == lo21) & (f63 >= 1.15 * cl)
        mj = (cl == lo63) & (f126 >= 1.30 * cl)
    near = pd.Series(sw.astype(float)).rolling(11, center=True, min_periods=1).max().to_numpy()
    out["B_swing"], out["B_major"], out["B_near5"] = sw.astype(np.float32), mj.astype(np.float32), near.astype(np.float32)
    return j, (rows, out)


if __name__ == "__main__":
    t0 = time.time()
    E = RK.Engine(RK.Panel(R.index, R.columns, r, np.nan_to_num(load("value").reindex(columns=R.columns).to_numpy(np.float64)),
                           load("close").reindex(columns=R.columns).to_numpy(np.float64), np.zeros(R.shape[1]),
                           pd.Series(R.columns, index=R.columns)), from_listing=True)
    MEM = np.zeros(r.shape, bool)
    ends = sorted(E.month_ends)
    for a, b in zip(ends, ends[1:] + [len(dates) - 1]):
        MEM[a + 1:b + 1, E.members[a]] = True
    MEM &= traded
    MEM[dates < pd.Timestamp("2007-01-01")] = False
    MK = np.concatenate([[0.0], np.cumsum(np.log1p(np.nan_to_num(E.mkt[1:], nan=0.0)))])
    # the market engine: the equal-weight U500 index
    mc = np.exp(MK)
    # close-only bars (open = high = low = close): the engine then reads its risk from close-to-close moves (its own
    # fallback when a bar has no range); a made-up range would understate the risk and inflate every surprise
    md = pd.DataFrame(dict(open=mc, high=mc, low=mc, close=mc, volume=1.0), index=dates)
    fm = features(md)
    ever = sorted(set(np.concatenate([E.members[i] for i in E.month_ends])))
    print(f"stocks: {len(ever)} · member stock-days: {MEM.sum():,}", flush=True)
    parts = []
    with mp.get_context("fork").Pool(4) as pool:
        for n, (j, res) in enumerate(pool.imap_unordered(one, ever, chunksize=4)):
            if res is None:
                continue
            rows, f = res
            keep = MEM[rows, j]
            if not keep.any():
                continue
            t = rows[keep]
            df = pd.DataFrame({k: v[keep] for k, v in f.items()})
            df.insert(0, "t", t.astype(np.int32))
            df.insert(1, "j", np.int32(j))
            for h in H_FWD:
                ok = t + 1 + h < len(dates)
                tt = np.where(ok, t, 0)
                x = (np.exp(C[tt + 1 + h, j] - C[tt + 1, j]) - 1) - (np.exp(MK[tt + 1 + h] - MK[tt + 1]) - 1)
                df[f"fx{h}"] = np.where(ok, x, np.nan).astype(np.float32)
            parts.append(df)
            if n % 300 == 0:
                print(f"{n}/{len(ever)} [{time.time() - t0:.0f}s]", flush=True)
    rows = pd.concat(parts, ignore_index=True)
    for k, v in fm.items():
        if k in ("ladX", "ladUp", "ladDn", "lad_x0up", "lad_x0dn", "lad_release", "mid", "mid_up", "mid_dn", "T_xm05up", "T_x0dn", "T_x0up"):
            continue
        rows[f"M_{k}"] = v[rows["t"].to_numpy()]
    rows = rows.sort_values(["t", "j"]).reset_index(drop=True)
    rows.to_parquet(os.path.join(STORE, "v20_rows.parquet"), index=False)
    print(f"rows {len(rows):,} · columns {rows.shape[1]} · written [{time.time() - t0:.0f}s]")
