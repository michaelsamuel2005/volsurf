"""Turn a raw Deribit chain snapshot into clean out-of-the-money quotes per expiry."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from volsurf.black76 import implied_vol

MIN_DAYS = 2.0          # drop expiries closer than two days
MIN_BID = 0.0005        # drop quotes bid below 5 ticks (0.0001 coin): their implied vol is mostly tick noise
YEAR = 365.0 * 86400.0
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


def expiry_utc(code: str) -> datetime:
    """'26MAR27' -> 2027-03-26 08:00 UTC (Deribit expiries settle at 08:00 UTC)."""
    day, mon, yr = int(code[:-5]), MONTHS[code[-5:-2]], 2000 + int(code[-2:])
    return datetime(yr, mon, day, 8, tzinfo=timezone.utc)


def load(path: str, currency: str) -> tuple[datetime, pd.DataFrame]:
    snap = json.load(open(path))
    t0 = datetime.fromisoformat(snap["utc"])
    rows = []
    for o in snap[currency]["options"]:
        _, code, strike, cp = o["instrument_name"].split("-")
        exp = expiry_utc(code)
        rows.append(dict(instrument=o["instrument_name"], expiry=exp, K=float(strike), is_call=cp == "C",
                         T=(exp - t0).total_seconds() / YEAR, F=o["underlying_price"],
                         bid=o["bid_price"] or 0.0, ask=o["ask_price"] or 0.0, mark=o["mark_price"],
                         mark_iv=o["mark_iv"] / 100.0, oi=o["open_interest"], index=snap[currency]["index"]))
    return t0, pd.DataFrame(rows)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Two-sided out-of-the-money quotes with computable bid, ask and mid implied vols."""
    d = df[(df["T"] * 365 >= MIN_DAYS) & (df["bid"] >= MIN_BID) & (df["ask"] > df["bid"])].copy()
    otm = (d["is_call"] & (d["K"] >= d["F"])) | (~d["is_call"] & (d["K"] < d["F"]))
    d = d[otm].copy()
    for col, src in (("iv_bid", "bid"), ("iv_ask", "ask")):
        d[col] = [implied_vol(p, F, K, T, c) for p, F, K, T, c in zip(d[src], d["F"], d["K"], d["T"], d["is_call"])]
    d["iv_mid"] = [implied_vol(0.5 * (b + a), F, K, T, c)
                   for b, a, F, K, T, c in zip(d["bid"], d["ask"], d["F"], d["K"], d["T"], d["is_call"])]
    d["iv_mark_mine"] = [implied_vol(p, F, K, T, c) for p, F, K, T, c in zip(d["mark"], d["F"], d["K"], d["T"], d["is_call"])]
    d = d.dropna(subset=["iv_bid", "iv_ask", "iv_mid"])
    d["k"] = np.log(d["K"] / d["F"])
    d["w"] = d["iv_mid"] ** 2 * d["T"]
    return d.sort_values(["expiry", "K"]).reset_index(drop=True)


def executable_arbitrage(df: pd.DataFrame) -> dict:
    """Static-arbitrage checks on tradable prices (all two-sided quotes, calls and puts separately).

    vertical: a further-out-of-the-money option bid above a nearer option's ask
    butterfly: buying the wings at the ask and selling the body twice at the bid nets a credit
    """
    out = {"vertical": 0, "butterfly": 0, "checked": 0}
    q = df[(df["bid"] > 0) & (df["ask"] > df["bid"])]
    for (_, call), g in q.groupby(["expiry", "is_call"]):
        g = g.sort_values("K")
        b, a, K = g["bid"].to_numpy(), g["ask"].to_numpy(), g["K"].to_numpy()
        F = g["F"].to_numpy()
        usd_b, usd_a = b * F, a * F
        for i in range(len(g) - 1):
            out["checked"] += 1
            if call and usd_b[i + 1] > usd_a[i] + 1e-9:   # higher-strike call bid above lower-strike call ask
                out["vertical"] += 1
            if not call and usd_b[i] > usd_a[i + 1] + 1e-9:
                out["vertical"] += 1
        for i in range(1, len(g) - 1):
            w1, w2 = (K[i + 1] - K[i]) / (K[i + 1] - K[i - 1]), (K[i] - K[i - 1]) / (K[i + 1] - K[i - 1])
            cost = w1 * usd_a[i - 1] + w2 * usd_a[i + 1] - usd_b[i]
            if cost < -1e-9:
                out["butterfly"] += 1
    return out
