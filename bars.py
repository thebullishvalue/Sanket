"""Daily bars as Yahoo sends them, made fit to read: what the Signal Screen and the Edge Study both put a name through.

Each rule names a fault found in the data (docs/ARCHITECTURE.md) and leaves everything else alone. What was changed is
kept in ``df.attrs["fixed"]`` as (date, what), so the page can say it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OHLC = ["Open", "High", "Low", "Close"]
STEP = 0.40          # nse_eq.JUMP: a day's move beyond this is no trading move on an NSE share


def plain_index(df: pd.DataFrame) -> pd.DataFrame:
    """The frame on plain calendar dates, one row each (the last), oldest first."""
    ix = pd.DatetimeIndex(pd.to_datetime(df.index))
    df = df.copy()
    df.index = (ix.tz_localize(None) if ix.tz is not None else ix).normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def misprints(df: pd.DataFrame, factor: float = 1.8, near: float = 1.15, most: int = 3) -> list[int]:
    """Positions of bars printed on another scale (the terminal's rule, engine/data.py): a run of one to three whose close
    jumps by `factor` or more, jumps back by as much, lands within 15% of where it left, and whose whole range stays clear
    of the bars on either side. Nifty BeES at a tenth of its price on 19-20 Dec 2019; a real spike fails one of the four."""
    c, h, l = (df[k].to_numpy(float) for k in ("Close", "High", "Low"))
    n, out = len(c), []
    if n < 3:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        r = c[1:] / c[:-1]
    for i in np.flatnonzero((r > factor) | (r < 1 / factor)) + 1:
        if out and i <= out[-1]:
            continue
        up, a = c[i] > c[i - 1], i - 1
        for j in range(i + 1, min(i + most + 1, n)):
            back = c[j] / c[j - 1]
            if not (back < 1 / factor if up else back > factor):
                continue
            if 1 / near < c[j] / c[a] < near and all(
                    l[k] > 1.25 * max(h[a], h[j]) if up else 1.25 * h[k] < min(l[a], l[j]) for k in range(i, j)):
                out += range(int(i), j)
            break
    return out


def with_hourly(df: pd.DataFrame, hourly: "pd.DataFrame | None") -> pd.DataFrame:
    """An NSE fund's daily bars with the sessions Yahoo dropped, and those whose close lies over 2% outside what traded that
    day, taken from its hourly bars (18 and 21 Dec 2026 are missing for most NSE funds). The newest session is left alone."""
    if hourly is None or not len(df):
        return df
    h = hourly.dropna(subset=["Close"])
    if not len(h):
        return df
    ix = pd.DatetimeIndex(h.index)
    day = (ix.tz_convert("Asia/Kolkata").tz_localize(None) if ix.tz is not None else ix).normalize()
    g = h.groupby(day)
    d = pd.DataFrame({"Open": g["Open"].first(), "High": g["High"].max(), "Low": g["Low"].min(), "Close": g["Close"].last(),
                      "Volume": g["Volume"].sum()}).iloc[1:]          # the first may have begun before the request
    d = d[(d.index > df.index[0]) & (d.index < df.index[-1])]
    own = df["Close"].reindex(d.index)
    use = d[own.isna() | (own > d["High"] * 1.02) | (own < d["Low"] * 0.98)]
    if not len(use):
        return df
    out = pd.concat([df[~df.index.isin(use.index)], use]).sort_index()
    out.attrs = {**df.attrs, "fixed": df.attrs.get("fixed", []) + [(t, "built from hourly prices") for t in use.index]}
    return out


def flat_steps(df: pd.DataFrame) -> pd.DataFrame:
    """An NSE share's bars with any day's move beyond ±40% taken as flat: the prices before it are put on the scale after
    it. It is a demerger, or a split Yahoo has not adjusted for (Vedanta, 30 Apr 2026: -65%). P and L were measured on
    returns read this way (studies/v27_set_records)."""
    r = (df["Close"] / df["Close"].shift()).to_numpy(float)
    bad = np.isfinite(r) & (np.abs(r - 1) > STEP)
    if not bad.any():
        return df
    k = np.where(bad, r, 1.0)
    scale = np.append(np.cumprod(k[::-1])[::-1][1:], 1.0)
    out = df.copy()
    for c in OHLC:
        out[c] = out[c].to_numpy(float) * scale
    out.attrs = {**df.attrs, "fixed": df.attrs.get("fixed", []) + [
        (df.index[i], f"a {100 * (r[i] - 1):+.0f}% step read as flat") for i in np.flatnonzero(bad)]}
    return out


def is_nse(ticker: str) -> bool:
    return str(ticker).endswith(".NS")


def clean(df: pd.DataFrame, *, nse_share: bool = False, hourly: "pd.DataFrame | None" = None) -> pd.DataFrame:
    """One name's bars, ready for the engine: a bar needs a close (Yahoo sends empty ones for a day a market has not
    opened), then the rules above."""
    df = plain_index(df)
    df = df[pd.to_numeric(df["Close"], errors="coerce") > 0]
    fixed = []
    bad = misprints(df)
    if bad:
        fixed = [(df.index[i], "a misprint left out") for i in bad]
        df = df.drop(df.index[bad])
    df.attrs["fixed"] = fixed
    df = with_hourly(df, hourly)
    return flat_steps(df) if nse_share else df
