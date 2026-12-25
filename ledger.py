"""
ledger.py — Sanket's signals: two sets, the two that held up when measured, read from Pragyam's engine.

THE TWO SETS (v11; both fire on every screen, side by side; the Edge Study measures each)
------------------------------------------------------------------------------------------
    P · PULL-BACK   ▲ only. On one closed bar, both of:
                      · the trend tape T is 1 or more - the 3-, 6- and 12-month move well above
                        its risk (a strong uptrend)
                      · the surprise column crosses below zero - at or above zero on the bar
                        before, below zero on this one (the last h bars fell short of the forecast)
                    The mark anumaan.pine draws from v2.8. Measured on the NSE's 500 most liquid
                    stocks, daily bars, against the equal-weight market: +0.80% (2007-16, t 4.6) and
                    +0.36% (2017-26, t 2.7) over the 10-session hold; +1.52% (t 5.1) and +0.83%
                    (t 3.4) over 21. About half the signals beat the market (median −0.12% over 10
                    sessions, studies/v26_pick); at 0.80% a round trip the 10-session edge
                    does not cover the cost (studies/v20_bottoms, studies/v23_signals; re-measured in
                    studies/v27_set_records, on corrected data in v34_clean_data).
    L · LAGGING     ▼ only. On one closed bar, all of:
                      · the surprise column flips negative - at or above zero on the bar before,
                        below zero on this one
                      · the close is below the midline (the middle of the landing band)
                      · risk is CALM - the inner risk tape in its lightest third (σ's rank in
                        its last 500 bars below 33.3)
                      · risk is NOT RISING - the outer risk tape grey: σ has not risen more
                        than 10% over the last horizon
                      · the stretch ladder (the outer trend tape) leans down, and the trend tape
                        is red (T < 0)
                    v10's set C ▼, unchanged. Same measurement: −0.39% / −0.24% over 10 sessions
                    (t −2.7 / −1.8), −0.95% (2007-16, t −3.9) and −0.64% (2017-26, t −3.3) over 21
                    against the market - but the names roughly held their price
                    (+0.2% in 2017-26): it marks a name LAGGING its peers, not one about to fall.
Retired in v11, measured without an edge (studies/v10_sets, v13_lab, v23_signals): v10's set A
(entering a proven state: too rare to judge), set B both sides, and set C ▲. The ledger itself still
scores every state - LG_* below - as context.
A tape with no reading yet blocks both sets. No set has a cooldown.

READY: every condition of a set in place except the trigger, and the column ARMED - on the side of
zero its trigger crosses from. P: the trend tape at 1 or more and the column at or above zero, so its
next crossing below zero fires P. L: v10's set C ▼ ready - calm, not rising, the ladder and the trend
down, and the column at or above zero.

An EVENT is either set's triangle: P is always ▲, L always ▼.

THE ENGINE, carried from pragyam.pine (research/pragyam.py in the Indicator repo)
---------------------------------------------------------------------------------
    RISK    per-bar variance from the bar's range and its gap (Garman-Klass), blended
            0.25 · 5-bar + 0.40 · 22-bar + 0.35 · 252-bar EMA, rescaled to close-to-close;
            first reading after 252 bars. Its rank in the last 500 bars is the risk tape.
    TREND   T = mean over 63 / 126 / 252 bars of (ln C − ln C[j]) / (σ √j).
    CONES   four horizons - h/2, h, 2h, 4h - each closing at ± q · σ √j with q LEARNED: each
            settled forecast moves log q by η · (miss − target), one term per risk regime and
            one per trend state, each side separately. The h cone is the landing band; the
            surprise is the h-bar move over its forecast; the STRETCH LADDER is the mean, over
            the four horizons, of each surprise as a fraction of its own band.
    LEDGER  outcome y = (ln C[t] − ln O[t−h+1]) / (σ √h) of the bar h bars back, clipped ±6;
            per-state Welford means; samples independent only ≥ h bars apart; needs ≥ 5 of them
            and > 30 · h settled forecasts; se² = var / n_eff, B = τ² / (τ² + se²),
            z = (mean − grand mean) · √(B / se²); proven at |z| ≥ 2.
Checked bar for bar against research/pragyam.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statistics import NormalDist

WARM = 252            # bars before the first risk reading
RN = 500              # window for the risk regime's rank
COVER = 0.80          # the cone's stated coverage
ETA = 0.02            # learning speed of the cone's widths
TAU = 0.10            # the believable edge, σ over the horizon
STATE_NAMES = tuple(f"trend {t} · {c}" for t in ("down", "flat", "up")
                    for c in ("closed below the band", "inside the band", "closed above the band"))

SETS = ("P", "L")
SET_NAMES = {"P": "P · pull-back in a strong trend", "L": "L · lagging: flip down, calm, ladder and trend down"}
SIDES = {"P": ("buy",), "L": ("sell",)}   # each set fires one side: P ▲, L ▼
STRONG = 1.0         # the trend tape at or above this is a strong uptrend (set P)
RISE = 0.10           # risk momentum past this is "rising" (the outer risk tape turns gold)
COLUMNS = ("lg_sigma", "lg_trend", "lg_state", "lg_n", "lg_mean", "lg_grand", "lg_edge",
           "lg_post", "lg_z", "lg_proven",
           "lg_u", "lg_band_up", "lg_band_dn", "lg_mid", "lg_prk", "lg_calm", "lg_rmom", "lg_rising",
           "lg_ladx", "lg_lad_up", "lg_lad_dn", "lg_flip",
           "p_buy", "l_sell", "ready_p_buy", "ready_l_sell",
           "turn_buy", "turn_sell", "decl", "decl_since")


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    """ta.ema: alpha 2 / (n + 1), seeded with the first value."""
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def _lag(x: np.ndarray, j: int) -> np.ndarray:
    return np.r_[np.full(j, np.nan), x[:-j]] if j > 0 else x


def compute(lo: pd.DataFrame, horizon: int = 10, tau: float = TAU) -> pd.DataFrame:
    """The engine, the ledger and the two signal sets for one name.

    ``lo``: lower-case OHLC on the chart's own bars (engine._chart_bars). Returns ``COLUMNS``
    on the same index:

      lg_sigma / lg_trend     the per-bar risk forecast, and T in σ
      lg_state / lg_n         0 … 8 (−1 warming), and independent samples behind it
      lg_mean / lg_grand / lg_edge / lg_post / lg_z / lg_proven   the state's record
      lg_u                    the surprise: the h-bar move over the forecast made h bars ago
      lg_band_up / lg_band_dn the landing band's learned edges, in σ (the pane's two lines)
      lg_mid                  the midline - the middle of the landing band, in price
      lg_prk / lg_calm        σ's rank in its last 500 bars; calm = the bottom third
      lg_rmom / lg_rising     ln(σ / σ[h]); rising = past +10% (the outer risk tape gold)
      lg_ladx / lg_lad_up / lg_lad_dn   the stretch ladder's lean, and rungs outside above / below
      lg_flip                 +1 the column flipped positive on this bar, −1 negative, 0 none
      p_buy / l_sell          set P's ▲ and set L's ▼
      ready_p_buy / ready_l_sell   each set's conditions in place bar the trigger, the column armed
      turn_buy / turn_sell    set P's ▲ / set L's ▼ on this bar
      decl / decl_since       the last triangle of any set (+1 / −1, 0 none) and its bar
    """
    H = int(horizon)
    o, h, l, c = (lo[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    n = len(c)
    idx = lo.index
    if n == 0:
        return pd.DataFrame(columns=list(COLUMNS), index=idx)
    with np.errstate(divide="ignore", invalid="ignore"):
        lc, lop = np.log(c), np.log(o)
        r = np.r_[np.nan, np.diff(lc)]
        gp = lop - np.r_[np.nan, lc[:-1]]
        co = lc - lop
        hl = np.log(h) - np.log(l)
        gk = gp ** 2 + 0.5 * hl ** 2 - (2 * np.log(2) - 1) * co ** 2
        v = np.where((hl > 0) & (gk > 0), gk, r ** 2)
        S, M, L, rL = _ema(v, 5), _ema(v, 22), _ema(v, 252), _ema(r ** 2, 252)
        k = np.clip(rL / L, 0.5, 2.0)
        sig = np.sqrt(k * (0.25 * S + 0.40 * M + 0.35 * L))
    sig[:WARM] = np.nan
    sig[~(sig > 0)] = np.nan

    reg = np.ones(n, dtype=int)
    prk = np.full(n, np.nan)
    if n > RN:
        W = np.lib.stride_tricks.sliding_window_view(sig, RN + 1)
        p = (W[:, :-1] <= W[:, -1:]).sum(axis=1) / RN * 100.0
        bad = np.isnan(W).any(axis=1)
        prk[RN:] = np.where(bad, np.nan, p)
        reg[RN:] = np.where(bad, 1, np.where(p < 100 / 3, 0, np.where(p < 200 / 3, 1, 2)))

    RG = [max(2, H // 2), H, 2 * H, 4 * H]                       # the stretch ladder's rungs
    NR = len(RG)
    with np.errstate(divide="ignore", invalid="ignore"):
        T = sum((lc - _lag(lc, j)) / (sig * np.sqrt(j)) for j in (63, 126, 252)) / 3
        U = [(lc - _lag(lc, j)) / (_lag(sig, j) * np.sqrt(j)) for j in RG]
        sH = sig * np.sqrt(H)
        y = np.clip((lc - _lag(lop, H - 1)) / _lag(sH, H), -6, 6)
    trs = np.where(T > 0.5, 2, np.where(T < -0.5, 0, 1))

    a = (1 - COVER) / 2
    lz = np.log(NormalDist().inv_cdf(1 - a))
    bU = [[lz] * 3 for _ in RG]; bD = [[lz] * 3 for _ in RG]          # by risk regime
    tU = [[0.0] * 3 for _ in RG]; tD = [[0.0] * 3 for _ in RG]        # by trend state
    QU = np.full((NR, n), np.nan); QD = np.full((NR, n), np.nan)
    MU = np.zeros((NR, n), dtype=bool); MD = np.zeros((NR, n), dtype=bool)
    OK = np.zeros((NR, n), dtype=bool); X = np.full((NR, n), np.nan)
    st = np.full(n, -1)
    cnt, mean, neff = np.zeros(9), np.zeros(9), np.zeros(9)
    last = np.full(9, -10 ** 9)
    gn, gm, gq = 0, 0.0, 0.0
    lg_n, lg_mean, lg_grand = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    edge, post, zpost = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)

    for t in range(n):
        for i, j in enumerate(RG):
            if t >= j and not np.isnan(U[i][t]) and not np.isnan(QU[i][t - j]):   # forecast made j bars ago, settled
                qu, qd, uu = QU[i][t - j], QD[i][t - j], U[i][t]
                MU[i][t], MD[i][t], OK[i][t] = uu > qu, uu < -qd, True
                X[i][t] = uu / qu if uu >= 0 else uu / qd
                jr, jt = reg[t - j], trs[t - j]
                eu, ed = ETA * (MU[i][t] - a), ETA * (MD[i][t] - a)
                bU[i][jr] += eu; bD[i][jr] += ed
                tU[i][jt] += eu; tD[i][jt] += ed
        if OK[1][t]:
            s = st[t - H]
            if s >= 0 and not np.isnan(y[t]):
                cnt[s] += 1
                mean[s] += (y[t] - mean[s]) / cnt[s]
                gn += 1
                if t - H - last[s] >= H:            # independent samples: signal bars at least H apart
                    neff[s] += 1
                    last[s] = t - H
                dlt = y[t] - gm
                gm += dlt / gn
                gq += dlt * (y[t] - gm)
        if not np.isnan(sig[t]):
            jr, jt = reg[t], trs[t]
            for i in range(NR):
                QU[i][t], QD[i][t] = np.exp(bU[i][jr] + tU[i][jt]), np.exp(bD[i][jr] + tD[i][jt])
        if OK[1][t] and not np.isnan(T[t]):
            s = 3 * (2 if T[t] > 0.5 else 0 if T[t] < -0.5 else 1) + (2 if MU[1][t] else 0 if MD[1][t] else 1)
            st[t] = s
            lg_n[t], lg_mean[t], lg_grand[t] = neff[s], mean[s], gm
            if neff[s] >= 5 and gn > 30 * H:
                se2 = (gq / (gn - 1)) / neff[s]
                B = tau ** 2 / (tau ** 2 + se2)
                dd = mean[s] - gm
                edge[t], post[t], zpost[t] = dd, B * dd, dd * np.sqrt(B / se2)

    # ── the ledger's verdict on this bar's state (context since v11; no longer a set) ──
    proven = np.where(np.nan_to_num(zpost, nan=0.0) >= 2, 1, np.where(np.nan_to_num(zpost, nan=0.0) <= -2, -1, 0))

    # ── the readings the sets read ──
    allok = OK.all(axis=0)
    ladx = np.where(allok, np.nanmean(np.where(allok, X, 0.0), axis=0), np.nan)
    lad_up = np.where(allok, MU.sum(axis=0), np.nan)
    lad_dn = np.where(allok, MD.sum(axis=0), np.nan)
    u = U[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        band_up_px, band_dn_px = c * np.exp(QU[1] * sH), c * np.exp(-QD[1] * sH)
        mid = (_lag(band_up_px, H) + _lag(band_dn_px, H)) / 2.0
        rmom = np.log(sig / _lag(sig, H))
        u_prev = _lag(u, 1)
        flip = np.where((u >= 0) & (u_prev < 0), 1, np.where((u < 0) & (u_prev >= 0), -1, 0))
        calm = (reg == 0) & np.isfinite(prk)
        rising = rmom > RISE
        quiet = calm & np.isfinite(rmom) & ~rising                 # inner tape calm, outer tape grey
        lad_ok, t_ok = np.isfinite(ladx), np.isfinite(T)
        # set P: a pull-back in a strong trend - the column crosses below zero with T at 1 or more
        strong = t_ok & (T >= STRONG)
        p_buy = (flip == -1) & strong
        ready_p_buy = strong & (u >= 0)                              # armed: its next crossing below zero fires P
        # set L: v10's set C ▼ - the column flips down below the midline, risk calm and not rising,
        # the ladder and the trend down
        slow_l = quiet & lad_ok & (ladx < 0) & t_ok & (T < 0)
        l_sell = (flip == -1) & (c < mid) & slow_l
        ready_l_sell = slow_l & (u >= 0)

    buy, sell = p_buy, l_sell
    decl = np.zeros(n, dtype=int)
    since = np.full(n, -1, dtype=int)
    d_now, d_bar = 0, -1
    for t in range(n):
        if buy[t]:
            d_now, d_bar = 1, t
        elif sell[t]:
            d_now, d_bar = -1, t
        decl[t], since[t] = d_now, d_bar
    return pd.DataFrame({
        "lg_sigma": sig, "lg_trend": T, "lg_state": st, "lg_n": lg_n, "lg_mean": lg_mean,
        "lg_grand": lg_grand, "lg_edge": edge, "lg_post": post, "lg_z": zpost, "lg_proven": proven,
        "lg_u": u, "lg_band_up": QU[1], "lg_band_dn": QD[1], "lg_mid": mid, "lg_prk": prk,
        "lg_calm": calm, "lg_rmom": rmom, "lg_rising": rising,
        "lg_ladx": ladx, "lg_lad_up": lad_up, "lg_lad_dn": lad_dn, "lg_flip": flip,
        "p_buy": p_buy, "l_sell": l_sell, "ready_p_buy": ready_p_buy, "ready_l_sell": ready_l_sell,
        "turn_buy": buy, "turn_sell": sell, "decl": decl, "decl_since": since,
    }, index=idx)[list(COLUMNS)]


def tags(**fired) -> np.ndarray:
    """Which sets fired, per bar, as one label ('P', 'L' or ''): ``tags(P=p_buy)``. Sets are named by
    keyword so a label can never be attributed to the wrong set."""
    arrs = {k: np.asarray(v, dtype=bool) for k, v in fired.items()}
    shape = next(iter(arrs.values())).shape
    out = np.full(shape, "", dtype=object)
    for k in SETS:
        if k in arrs:
            out = np.where(arrs[k], np.where(out == "", k, out + "·" + k), out)
    return out


def state_name(s) -> str:
    """'trend up · inside the band', or '' before the first settled forecast."""
    try:
        s = int(s)
    except (TypeError, ValueError):
        return ""
    return STATE_NAMES[s] if 0 <= s < 9 else ""


def ready_bars(horizon: int = 10) -> int:
    """Bars of history before a state CAN be proven: the risk forecast's warm-up, one
    horizon to settle the first forecast, and 30 horizons of settled record."""
    return WARM + int(horizon) + 30 * int(horizon) + 1


__all__ = ["COLUMNS", "RISE", "SETS", "SET_NAMES", "SIDES", "STATE_NAMES", "STRONG", "TAU", "compute", "ready_bars", "state_name", "tags"]
