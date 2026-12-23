"""Does implied volatility (DVOL) or public attention (Wikipedia) forecast realised volatility
better than past realised volatility (HAR)? Also measures the variance risk premium.

Usage: python run_forecast.py HIST_DIR OUT_DIR
Every forecast for day d uses only information available at 00:00 UTC on day d. Wikipedia views
are lagged two days, because a day's count is published after the day ends.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(sys.argv[1])
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
HORIZONS = (1, 7, 30)
OOS_START = "2022-01-01"
ARTICLE = {"BTC": "Bitcoin", "ETH": "Ethereum"}


def daily_rv(sym):
    k = pd.read_csv(H / f"binance_{sym}USDT_5m.csv")
    k["t"] = pd.to_datetime(k.open_time_ms, unit="ms", utc=True)
    k = k.sort_values("t").drop_duplicates("t")
    r = np.log(k.close).diff()
    day = k.t.dt.floor("D")
    rv = (r ** 2).groupby(day).sum()
    n = r.groupby(day).count()
    rv = rv[n >= 280]                          # need nearly all 288 five-minute bars
    rv.index = rv.index.tz_localize(None)
    return rv


def dvol_daily(cur):
    d = pd.read_csv(H / f"dvol_{cur}_1h.csv")
    d["t"] = pd.to_datetime(d.timestamp_ms, unit="ms", utc=True).dt.tz_localize(None)
    s = d.set_index("t").close
    s = s[s.index.hour == 0]                   # level at 00:00 UTC, known at the start of the day
    s.index = s.index.floor("D")
    return s


def views(cur):
    p = pd.read_csv(H / "pageviews_daily.csv", dtype={"date": str})
    p = p[p.article == ARTICLE[cur]]
    s = pd.Series(p.views.values, index=pd.to_datetime(p.date)).astype(float)
    return s


def ols(X, y):
    A = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    return beta, resid.var()


def qlike(y, f):
    return y / f - np.log(y / f) - 1


def dm_test(l1, l2, h):
    """Diebold-Mariano: is model 2's loss lower than model 1's? Newey-West variance, h-1 lags."""
    d = l1 - l2
    n = len(d)
    dm = d - d.mean()
    v = np.sum(dm ** 2) / n
    for lag in range(1, max(h, 1)):
        v += 2 * (1 - lag / h) * np.sum(dm[lag:] * dm[:-lag]) / n
    t = d.mean() / np.sqrt(v / n)
    from scipy.stats import norm
    return float(t), float(1 - norm.cdf(t))


results, curves, vrp_rows, coefs = [], {}, [], {}
for cur in ("BTC", "ETH"):
    rv = daily_rv(cur)
    df = pd.DataFrame({"rv": rv})
    df["dvol"] = dvol_daily(cur)
    v = views(cur)
    df["lv"] = np.log(v).reindex(df.index).shift(2)                       # views two days earlier
    df["abn"] = df.lv - np.log(v).rolling(28).mean().reindex(df.index).shift(3)
    df["rv_d"] = df.rv.shift(1)
    df["rv_w"] = df.rv.shift(1).rolling(7).mean()
    df["rv_m"] = df.rv.shift(1).rolling(30).mean()
    df["iv_var"] = (df.dvol / 100) ** 2 / 365                               # implied daily variance
    for h in HORIZONS:
        df[f"y{h}"] = df.rv[::-1].rolling(h).mean()[::-1]                  # mean daily RV over d .. d+h-1
    df = df.dropna(subset=["rv_d", "rv_w", "rv_m", "iv_var", "lv", "abn"])
    lg = lambda x: np.log(x)
    specs = {
        "HAR": ["rv_d", "rv_w", "rv_m"],
        "HAR + DVOL": ["rv_d", "rv_w", "rv_m", "iv_var"],
        "HAR + attention": ["rv_d", "rv_w", "rv_m", "lv", "abn"],
        "HAR + DVOL + attention": ["rv_d", "rv_w", "rv_m", "iv_var", "lv", "abn"],
    }
    for h in HORIZONS:
        d = df.dropna(subset=[f"y{h}"])
        days = d.index[d.index >= OOS_START]
        preds = {m: [] for m in specs}
        for t in days:
            train = d[d.index <= t - pd.Timedelta(days=h)]          # targets fully observed before t
            row = d.loc[t]
            for m, cols in specs.items():
                X = np.column_stack([lg(train[c]) if c not in ("lv", "abn") else train[c] for c in cols])
                beta, s2 = ols(X, lg(train[f"y{h}"]).to_numpy())
                x = np.array([lg(row[c]) if c not in ("lv", "abn") else row[c] for c in cols])
                preds[m].append(float(np.exp(beta[0] + x @ beta[1:] + s2 / 2)))
        y = d.loc[days, f"y{h}"].to_numpy()
        base = qlike(y, np.array(preds["HAR"]))
        for m in specs:
            f = np.array(preds[m])
            L = qlike(y, f)
            t_dm, p_dm = dm_test(base, L, h) if m != "HAR" else (np.nan, np.nan)
            results.append(dict(currency=cur, h=h, model=m, n=len(y), qlike=float(L.mean()),
                                qlike_vs_har_pct=float(100 * (1 - L.mean() / base.mean())),
                                mse_ratio=float(np.mean((y - f) ** 2) / np.mean((y - np.array(preds["HAR"])) ** 2)),
                                dm_t=t_dm, dm_p_one_sided=p_dm))
        if h == 30:
            curves[cur] = pd.DataFrame({"y": y, **{m: preds[m] for m in specs}}, index=days)
            full = d[[*specs["HAR + DVOL + attention"]]].copy()
            beta, _ = ols(np.column_stack([lg(full[c]) if c not in ("lv", "abn") else full[c] for c in specs["HAR + DVOL + attention"]]),
                          lg(d[f"y{h}"]).to_numpy())
            coefs[cur] = dict(zip(["const", *specs["HAR + DVOL + attention"]], map(float, beta)))
    # variance risk premium: DVOL against the volatility realised over the next 30 days
    v30 = df.dropna(subset=["y30"])
    rv30_vol = np.sqrt(v30.y30 * 365) * 100
    gap = v30.dvol - rv30_vol
    vrp = pd.DataFrame({"dvol": v30.dvol, "realised_30d": rv30_vol, "gap": gap,
                        "var_pnl": (v30.dvol / 100) ** 2 - v30.y30 * 365})
    vrp.to_csv(OUT / f"vrp_{cur}.csv")
    for yr, g in vrp.groupby(vrp.index.year):
        vrp_rows.append(dict(currency=cur, year=int(yr), days=len(g), mean_gap_volpts=float(g.gap.mean()),
                             share_dvol_above=float((g.gap > 0).mean())))
    vrp_rows.append(dict(currency=cur, year="all", days=len(vrp), mean_gap_volpts=float(vrp.gap.mean()),
                         share_dvol_above=float((vrp.gap > 0).mean())))
    print(cur, "done", flush=True)

pd.DataFrame(results).to_csv(OUT / "forecast_results.csv", index=False)
pd.DataFrame(vrp_rows).to_csv(OUT / "vrp_summary.csv", index=False)
for cur, c in curves.items():
    c.to_csv(OUT / f"forecast_30d_{cur}.csv")
(OUT / "forecast_coefficients.json").write_text(json.dumps(coefs, indent=1))
print(pd.DataFrame(results).round(4).to_string(index=False))
print(pd.DataFrame(vrp_rows).round(3).to_string(index=False))
