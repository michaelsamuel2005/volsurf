"""Black-76 pricing and implied volatility for Deribit's coin-settled options.

Deribit quotes option premiums in the coin (BTC or ETH). With F the price of the future
for the option's expiry and zero rates (Deribit's interest_rate field is 0), the coin
premium is the USD Black-76 price divided by F:  C_coin = Black76_USD(F, K, T, sigma) / F.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def b76_usd(F, K, T, sigma, is_call):
    F, K, T, sigma = map(np.asarray, (F, K, T, sigma))
    sd = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd ** 2) / sd
    d2 = d1 - sd
    call = F * norm.cdf(d1) - K * norm.cdf(d2)
    put = K * norm.cdf(-d2) - F * norm.cdf(-d1)
    return np.where(is_call, call, put)


def coin_price(F, K, T, sigma, is_call):
    return b76_usd(F, K, T, sigma, is_call) / F


def implied_vol(price_coin, F, K, T, is_call, lo=1e-3, hi=8.0):
    """Implied vol from a coin premium; NaN if the price is outside no-arbitrage bounds."""
    usd = price_coin * F
    intrinsic = max(F - K, 0.0) if is_call else max(K - F, 0.0)
    upper = F if is_call else K
    if not (usd > intrinsic + 1e-12 and usd < upper) or T <= 0:
        return np.nan
    f = lambda s: float(b76_usd(F, K, T, s, is_call)) - usd
    if f(lo) > 0 or f(hi) < 0:
        return np.nan
    return brentq(f, lo, hi, xtol=1e-10)
