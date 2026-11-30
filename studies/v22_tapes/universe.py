"""v22 - the next 500: the live engine's universe rule, one tier down (stocks ranked 501-1000 by liquidity)."""
import numpy as np
import ranks as RK


class Next500(RK.Engine):
    """ranks.Engine with its members taken from liquidity ranks 501-1000 instead of 1-500 (same history, price and
    liquidity rules); its market (for residual momentum) is then the equal-weight next 500."""

    def _members(self, i):
        ok = (self.nh[i] >= RK.HIST_MIN) & (self.P.cl[i] >= RK.PRICE_MIN) & np.isfinite(self.medv[i])
        idx = np.where(ok)[0]
        return idx[np.argsort(-self.medv[i, idx])][RK.U500:2 * RK.U500]
