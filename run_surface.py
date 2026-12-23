"""Fit SVI and SSVI to every captured Deribit snapshot and test next-snapshot forecasts.

Usage: python run_surface.py CHAIN_DIR OUT_DIR
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from volsurf.chain import clean, executable_arbitrage, load
from volsurf.svi import butterfly_violation, calendar_violations, essvi_w, fit_essvi, fit_ssvi, fit_svi, ssvi_w, svi_w

MIN_QUOTES = 6
files = sorted(glob.glob(str(Path(sys.argv[1]) / "chain_*.json")))
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)


def slices_of(d):
    out = []
    for exp, g in d.groupby("expiry"):
        if len(g) < MIN_QUOTES:
            continue
        T = g["T"].iloc[0]
        spread_w = np.maximum((g.iv_ask ** 2 - g.iv_bid ** 2) * T, 1e-6)
        out.append((exp, T, g.k.to_numpy(), g.w.to_numpy(), 1 / spread_w.to_numpy(), g))
    return out


rows, fits, oos = [], {}, []
for f in files:
    for cur in ("BTC", "ETH"):
        t0, raw = load(f, cur)
        d = clean(raw)
        arb = executable_arbitrage(raw)
        sl = slices_of(d)
        svi_params, svi_fns = {}, []
        for exp, T, k, w, wt, g in sl:
            p = fit_svi(k, w, wt)
            svi_params[exp] = p
            fn = (lambda p: (lambda x: svi_w(x, *p)))(p)
            svi_fns.append(fn)
            iv_fit = np.sqrt(np.maximum(fn(k), 1e-12) / T)
            lo, hi = float(k.min()) - 0.05, float(k.max()) + 0.05
            grid = np.linspace(lo, hi, 201)
            rows.append(dict(file=Path(f).name, utc=t0.isoformat(), currency=cur, model="svi", expiry=str(exp.date()),
                             T_days=T * 365, n=len(k), rmse_volpts=100 * float(np.sqrt(np.mean((iv_fit - g.iv_mid) ** 2))),
                             inside=float(np.mean((iv_fit >= g.iv_bid - 1e-9) & (iv_fit <= g.iv_ask + 1e-9))),
                             butterfly=butterfly_violation(fn, grid)))
        # SSVI across all expiries at once
        rho, eta, gamma, theta = fit_ssvi([(T, k, w, wt) for _, T, k, w, wt, _ in sl])
        ss_fns = []
        for (exp, T, k, w, wt, g), th in zip(sl, theta):
            fn = (lambda th: (lambda x: ssvi_w(x, th, rho, eta, gamma)))(th)
            ss_fns.append(fn)
            iv_fit = np.sqrt(np.maximum(fn(k), 1e-12) / T)
            grid = np.linspace(float(k.min()) - 0.05, float(k.max()) + 0.05, 201)
            rows.append(dict(file=Path(f).name, utc=t0.isoformat(), currency=cur, model="ssvi", expiry=str(exp.date()),
                             T_days=T * 365, n=len(k), rmse_volpts=100 * float(np.sqrt(np.mean((iv_fit - g.iv_mid) ** 2))),
                             inside=float(np.mean((iv_fit >= g.iv_bid - 1e-9) & (iv_fit <= g.iv_ask + 1e-9))),
                             butterfly=butterfly_violation(fn, grid)))
        es_fns = []
        for (exp, T, k, w, wt, g), pr in zip(sl, fit_essvi([(T, k, w, wt) for _, T, k, w, wt, _ in sl])):
            fn = (lambda pr: (lambda x: essvi_w(x, *pr)))(pr)
            es_fns.append(fn)
            iv_fit = np.sqrt(np.maximum(fn(k), 1e-12) / T)
            grid = np.linspace(float(k.min()) - 0.05, float(k.max()) + 0.05, 201)
            rows.append(dict(file=Path(f).name, utc=t0.isoformat(), currency=cur, model="essvi", expiry=str(exp.date()),
                             T_days=T * 365, n=len(k), rmse_volpts=100 * float(np.sqrt(np.mean((iv_fit - g.iv_mid) ** 2))),
                             inside=float(np.mean((iv_fit >= g.iv_bid - 1e-9) & (iv_fit <= g.iv_ask + 1e-9))),
                             butterfly=butterfly_violation(fn, grid)))
        cal_grid = [(float(k.min()), float(k.max())) for _, T, k, w, wt, _ in sl]   # strikes both expiries quote
        ext = [(-0.5, 0.5)] * len(sl)                                                  # extrapolated out to |log K/F| = 0.5
        fits[(Path(f).name, cur)] = dict(svi=svi_params, ssvi=(rho, eta, gamma, theta), d=d,
                                         cal_svi=calendar_violations(svi_fns, cal_grid),
                                         cal_ssvi=calendar_violations(ss_fns, cal_grid),
                                         cal_essvi=calendar_violations(es_fns, cal_grid),
                                         cal_svi_ext=calendar_violations(svi_fns, ext),
                                         cal_ssvi_ext=calendar_violations(ss_fns, ext),
                                         cal_essvi_ext=calendar_violations(es_fns, ext), pairs=len(sl) - 1, arb=arb,
                                         mark_diff=float((d.iv_mark_mine - d.mark_iv).abs().median()))
        print(f"{Path(f).name} {cur}: {len(d)} quotes, {len(sl)} expiries; calendar breaks svi "
              f"{fits[(Path(f).name, cur)]['cal_svi']}/{len(sl) - 1} ssvi {fits[(Path(f).name, cur)]['cal_ssvi']}/{len(sl) - 1}",
              flush=True)

# next-snapshot forecasts: fit at s, predict mid IV at s+1
names = [Path(f).name for f in files]
for a, b in zip(names, names[1:]):
    for cur in ("BTC", "ETH"):
        fa, fb = fits[(a, cur)], fits[(b, cur)]
        da = fa["d"].set_index("instrument")
        for exp, p in fa["svi"].items():
            gb = fb["d"][fb["d"].expiry == exp]
            ga = fa["d"][fa["d"].expiry == exp]
            if gb.empty or ga.empty:
                continue
            Fa, Fb, T = ga.F.iloc[0], gb.F.iloc[0], gb["T"].iloc[0]
            k_strike = np.log(gb.K / Fa)          # sticky strike: same strike keeps its old vol
            k_money = np.log(gb.K / Fb)           # sticky moneyness: same K/F keeps its old vol
            ivs = np.sqrt(np.maximum(svi_w(k_strike, *p), 1e-12) / ga["T"].iloc[0])
            ivm = np.sqrt(np.maximum(svi_w(k_money, *p), 1e-12) / ga["T"].iloc[0])
            same = gb.instrument.isin(da.index)
            ivn = np.where(same, da.reindex(gb.instrument).iv_mid.to_numpy(), np.nan)
            for name, pred in (("sticky_strike", ivs), ("sticky_moneyness", ivm), ("last_quote", ivn)):
                err = pred - gb.iv_mid.to_numpy()
                m = np.isfinite(err)
                oos.append(dict(pair=f"{a}->{b}", currency=cur, expiry=str(exp.date()), rule=name, n=int(m.sum()),
                                sse=float(np.sum(err[m] ** 2)), dF=float(np.log(Fb / Fa))))

pd.DataFrame(rows).to_csv(OUT / "surface_fits.csv", index=False)
pd.DataFrame(oos).to_csv(OUT / "next_snapshot.csv", index=False)
meta = [dict(file=k[0], currency=k[1], cal_svi=v["cal_svi"], cal_ssvi=v["cal_ssvi"], cal_essvi=v["cal_essvi"], cal_svi_ext=v["cal_svi_ext"], cal_ssvi_ext=v["cal_ssvi_ext"], cal_essvi_ext=v["cal_essvi_ext"], pairs=v["pairs"],
             rho=float(v["ssvi"][0]), eta=float(v["ssvi"][1]), gamma=float(v["ssvi"][2]),
             quotes=len(v["d"]), mark_iv_median_abs_diff=v["mark_diff"], **{f"arb_{x}": y for x, y in v["arb"].items()})
        for k, v in fits.items()]
pd.DataFrame(meta).to_csv(OUT / "snapshot_meta.csv", index=False)
print("done")
