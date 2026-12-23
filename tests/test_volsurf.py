import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volsurf.black76 import b76_usd, coin_price, implied_vol  # noqa: E402
from volsurf.chain import executable_arbitrage, expiry_utc  # noqa: E402
from volsurf.svi import (butterfly_violation, calendar_violations, durrleman_g, essvi_w,  # noqa: E402
                         fit_svi, ssvi_w, svi_w)


def test_put_call_parity_and_iv_round_trip():
    F, K, T, s = 45000.0, 50000.0, 0.25, 0.6
    c, p = b76_usd(F, K, T, s, True), b76_usd(F, K, T, s, False)
    assert abs((c - p) - (F - K)) < 1e-8
    for call in (True, False):
        px = float(coin_price(F, K, T, s, call))
        assert abs(implied_vol(px, F, K, T, call) - s) < 1e-8


def test_iv_rejects_prices_below_intrinsic():
    assert np.isnan(implied_vol(0.0, 45000, 40000, 0.1, True))


def test_expiry_code():
    assert expiry_utc("26MAR27") == datetime(2027, 3, 26, 8, tzinfo=timezone.utc)
    assert expiry_utc("1JAN27") == datetime(2027, 1, 1, 8, tzinfo=timezone.utc)


def test_svi_recovers_known_slice():
    k = np.linspace(-0.6, 0.6, 41)
    true = (0.02, 0.15, -0.35, 0.05, 0.12)
    p = fit_svi(k, svi_w(k, *true), np.ones_like(k))
    assert np.max(np.abs(svi_w(k, *p) - svi_w(k, *true))) < 1e-6


def test_durrleman_flags_a_known_arbitrage():
    # Axel Vogt's example (Gatheral and Jacquier 2014): an SVI slice with butterfly arbitrage
    bad = (-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)
    assert butterfly_violation(lambda x: svi_w(x, *bad), np.linspace(-1.5, 1.5, 601))


def test_ssvi_inside_gatheral_jacquier_conditions_is_butterfly_free():
    theta, rho, eta, gamma = 0.04, -0.4, 1.2, 0.4
    phi = eta / (theta ** gamma * (1 + theta) ** (1 - gamma))
    assert theta * phi * (1 + abs(rho)) < 4 and theta * phi ** 2 * (1 + abs(rho)) <= 4
    g = durrleman_g(np.linspace(-1.5, 1.5, 601), lambda x: ssvi_w(x, theta, rho, eta, gamma))
    assert g.min() >= 0


def test_calendar_check_uses_overlapping_strikes():
    f1 = lambda x: essvi_w(x, 0.02, -0.3, 0.1)
    f2 = lambda x: essvi_w(x, 0.01, -0.3, 0.1)          # lower total variance: calendar arbitrage
    assert calendar_violations([f1, f2], [(-0.2, 0.2), (-0.3, 0.3)]) == 1
    assert calendar_violations([f2, f1], [(-0.2, 0.2), (-0.3, 0.3)]) == 0


def test_executable_arbitrage_detects_crossed_call_spread():
    exp = datetime(2027, 3, 26, 8, tzinfo=timezone.utc)
    df = pd.DataFrame(dict(expiry=[exp] * 3, is_call=[True] * 3, K=[40000., 45000., 50000.], F=[45000.] * 3,
                           bid=[0.10, 0.12, 0.03], ask=[0.11, 0.13, 0.04]))
    out = executable_arbitrage(df)
    assert out["vertical"] >= 1
