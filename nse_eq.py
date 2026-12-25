"""NSE's end-of-day equity file for one session: the ranked book's live data.

The UDiFF CM bhavcopy (from 8 Jul 2024): every EQ-series company share's close (the series also lists exchange-traded
funds, whose ISINs begin INF: they are not stocks and are dropped), the previous close NSE adjusts for splits,
bonuses and rights on the ex-date, traded value, ISIN and name; and its open, high and low as ratios to the close
(the trend tape's risk reads them: studies/v29_rank_trend). The same source and fields the study's archive used
(studies/v15_ranks/fetch.py), so a day fetched here is a day the study would have read.
"""
from __future__ import annotations

import io
import re
import time
import zipfile
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

H = {"User-Agent": "sanket/10 (end-of-day research)"}
URL = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
JUMP = 0.40          # a daily move beyond this is a data error, as in the study
RATIOS = ("openr", "highr", "lowr")


_SPLIT = re.compile(r"(\d+(?:\.\d+)?)[\s/.-]*(?:PER SHARE\s*|EACH\s*|PER\s*)?TO\s*(?:FACE VALUE\s*)?(?:RS|RE)?[\s.]*(\d+(?:\.\d+)?)", re.I)
_BONUS = re.compile(r"\bBON(?:US)?(?![A-Z])\D{0,30}?(\d+)\s*:\s*(\d+)", re.I)
_IS_SPLIT = re.compile(r"SPLI?T|FACE VALU\w+ SPL|\bSPL\b(?!\W*(?:&\s*FIN\s*)?DIV)|SUB-?\s?DIV|CONSOL", re.I)


def action_factor(subject) -> float:
    """The price factor of one corporate action as NSE words it: a bonus of a:b leaves b / (a + b) of the price, a
    face-value split (or a consolidation) from X to Y leaves Y / X. 1.0 for anything else: dividends stay in the
    return, as in every study here, and a rights issue or a demerger is listed without a ratio that gives its price."""
    t, f = str(subject or ""), 1.0
    if not re.search(r"\bDEB|PREFERENCE|\bNCD|\bNCRPS|\bDVR", t, re.I):     # those leave the share count alone
        for a, b in _BONUS.findall(t):
            if int(a) and int(b):
                f *= int(b) / (int(a) + int(b))
    k = _IS_SPLIT.search(t)
    m = _SPLIT.search(t[k.start():]) if k else None
    if m and float(m[1]) > 0 and float(m[2]) > 0:
        f *= float(m[2]) / float(m[1])
    return f


def day_return(close, prev, factor=1.0):
    """The day's return on NSE's prices. NSE's previous close is the raw one, never adjusted for a bonus or a split
    (1,164 of 1,164 since 2006: studies/v35_splits), so on an ex-date it is multiplied by that day's price factor. A
    factor that leaves a move beyond JUMP does not fit the price and is not used; a move beyond JUMP is dropped."""
    raw = close / prev - 1.0
    adj = close / (prev * factor) - 1.0
    ret = adj.where((factor != 1.0) & (adj.abs() <= JUMP), raw)
    return ret.where(ret.abs() <= JUMP)


class Unanswered(Exception):
    """NSE gave no usable answer for a day: not the same as a day with no session."""


def ratios(o, h, lo, c) -> pd.DataFrame:
    """Open, high and low over the close, as v19/v26 built them: nan where a price is missing or inconsistent (a high
    below the close, a low above it, an open more than JUMP from the close)."""
    o, h, lo, c = (pd.to_numeric(x, errors="coerce").astype(float) for x in (o, h, lo, c))
    ok = c > 0
    return pd.DataFrame({"openr": (o / c).where(ok & (o > 0) & ((o / c - 1).abs() < JUMP)),
                         "highr": (h / c).where(ok & (h >= c * 0.9999)),
                         "lowr": (lo / c).where(ok & (lo <= c * 1.0001) & (lo > 0))})


def session(d: date, s: requests.Session | None = None) -> pd.DataFrame | None:
    """One session's rows (date, id, symbol, name, ret, value, close, openr, highr, lowr), None for a day with no
    session (NSE has no file for it). Every calendar day is worth asking about: NSE trades on some weekends (Muhurat, a
    Budget day, a drill), and the next session's previous close is that weekend's own. Raises Unanswered when NSE does
    not answer, so a failed download is never taken for a holiday."""
    s = s or requests.Session()
    raw = None
    for k in range(3):
        try:
            r = s.get(URL.format(d=d), headers=H, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code == 200 and r.content[:2] == b"PK":
                raw = r.content
                break
        except requests.RequestException:
            pass
        time.sleep(2 ** k)
    if raw is None:
        raise Unanswered(f"NSE did not answer for {d:%d %b %Y}")
    z = zipfile.ZipFile(io.BytesIO(raw))
    x = pd.read_csv(z.open(z.namelist()[0]), skipinitialspace=True)
    if (pd.to_datetime(x["TradDt"], errors="coerce").dt.date != d).any():
        return None                          # a holiday answered with another session's file
    x = x[x["SctySrs"].astype(str).str.strip() == "EQ"]
    x = x[~x["ISIN"].astype(str).str.strip().str.startswith("INF")]        # funds: not stocks
    close, prev = pd.to_numeric(x["ClsPric"], errors="coerce"), pd.to_numeric(x["PrvsClsgPric"], errors="coerce")
    ret = close / prev - 1.0
    isin = x["ISIN"].astype(str).str.strip()
    out = pd.DataFrame({"date": pd.Timestamp(d), "id": np.where(isin.str.startswith("INE"), isin, "SYM:" + x["TckrSymb"].astype(str)),
                        "symbol": x["TckrSymb"].astype(str).str.strip(), "name": x["FinInstrmNm"].astype(str).str.strip(),
                        "ret": ret.where(ret.abs() <= JUMP), "value": pd.to_numeric(x["TtlTrfVal"], errors="coerce"), "close": close})
    out = pd.concat([out, ratios(x["OpnPric"], x["HghPric"], x["LwPric"], close).set_index(out.index)], axis=1)
    return out.drop_duplicates("id", keep="last").reset_index(drop=True)


def sessions_after(last: date, today: date, workers: int = 4, progress=None) -> pd.DataFrame:
    """Every session after `last` up to `today` that NSE has published, weekends included. If NSE does not answer for a
    day, the sessions before it are returned and the day is named in `.attrs["unanswered"]`: a later session is never
    given without the ones before it, because a store that skipped one would lose that day's returns for good.

    `progress(k, n, day)`, if given, is called after each day is read, on the calling thread
    (the downloads run on the pool; a Streamlit progress card can only be drawn from the caller)."""
    from concurrent.futures import ThreadPoolExecutor
    days = [last + timedelta(days=k) for k in range(1, (today - last).days + 1)]
    if not days:
        return pd.DataFrame()
    parts, failed = [], None

    def ask(d):
        try:
            return session(d)
        except Unanswered as e:
            return e

    with ThreadPoolExecutor(workers) as ex:
        for k, (d, p) in enumerate(zip(days, ex.map(ask, days)), 1):
            if isinstance(p, Unanswered):
                failed = failed or d
                continue
            if failed:
                continue
            if p is not None and len(p):
                parts.append(p)
            if progress:
                progress(k, len(days), d)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if failed:
        out.attrs["unanswered"] = f"{failed:%d %b %Y}"
    return out
