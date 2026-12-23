"""Figures and summary tables for volsurf. Usage: python make_report.py CHAIN_DIR RESULTS_DIR"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from volsurf.chain import clean, load
from volsurf.svi import essvi_w, fit_essvi, fit_svi, svi_w

CH, R = Path(sys.argv[1]), Path(sys.argv[2])
FIG = R / "figures"; FIG.mkdir(exist_ok=True)
S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
out = {}

fits = pd.read_csv(R / "surface_fits.csv")
meta = pd.read_csv(R / "snapshot_meta.csv")
nxt = pd.read_csv(R / "next_snapshot.csv")
fc = pd.read_csv(R / "forecast_results.csv")
vrp = pd.read_csv(R / "vrp_summary.csv")

fq = fits.groupby(["currency", "model"]).agg(rmse_median=("rmse_volpts", "median"), rmse_mean=("rmse_volpts", "mean"),
                                            inside=("inside", "mean"), butterfly_slices=("butterfly", "sum"),
                                            slices=("butterfly", "size"), quotes=("n", "sum")).reset_index()
cal = meta.groupby("currency")[[c for c in meta.columns if c.startswith("cal_")] + ["pairs"]].sum().reset_index()
out["fit_quality"] = fq.round(4).to_dict("records")
out["calendar"] = cal.to_dict("records")
out["snapshots"] = int(meta.file.nunique())
out["quotes_per_snapshot"] = meta.groupby("currency").quotes.mean().round(0).to_dict()
out["mark_iv_check_median_abs_volpts"] = (100 * meta.groupby("currency").mark_iv_median_abs_diff.median()).round(4).to_dict()
out["executable_arbitrage"] = meta.groupby("currency")[["arb_vertical", "arb_butterfly", "arb_checked"]].sum().to_dict("index")
g = nxt.groupby(["currency", "rule"])[["sse", "n"]].sum()
g["rmse_volpts"] = 100 * np.sqrt(g.sse / g.n)
out["next_snapshot"] = g.reset_index().round(4).to_dict("records")
out["forecast"] = fc.round(4).to_dict("records")
out["vrp"] = vrp.round(3).to_dict("records")

# Figure 1: one BTC and one ETH smile from the last snapshot, ~1 month expiry
last = sorted(glob.glob(str(CH / "chain_*.json")))[-1]
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
for ax, cur in zip(axes, ("BTC", "ETH")):
    t0, raw = load(last, cur)
    d = clean(raw)
    sl = []
    for exp, gg in d.groupby("expiry"):
        if len(gg) >= 6:
            T = gg["T"].iloc[0]
            sw = np.maximum((gg.iv_ask ** 2 - gg.iv_bid ** 2) * T, 1e-6)
            sl.append((exp, T, gg.k.to_numpy(), gg.w.to_numpy(), 1 / sw.to_numpy(), gg))
    es = fit_essvi([(T, k, w, wt) for _, T, k, w, wt, _ in sl])
    j = int(np.argmin([abs(s[1] * 365 - 35) for s in sl]))
    exp, T, k, w, wt, gg = sl[j]
    p = fit_svi(k, w, wt)
    kk = np.linspace(k.min(), k.max(), 300)
    ax.vlines(gg.k, 100 * gg.iv_bid, 100 * gg.iv_ask, color=INK2, lw=1.2, label="Bid-ask (implied vol)")
    ax.plot(kk, 100 * np.sqrt(svi_w(kk, *p) / T), color=S[0], lw=2, label="SVI (5 parameters)")
    ax.plot(kk, 100 * np.sqrt(essvi_w(kk, *es[j]) / T), color=S[1], lw=2, label="eSSVI (3, arbitrage-free)")
    ax.set_title(f"{cur}, expiry {exp:%d %b %Y} ({T * 365:.0f} days)", loc="left", fontsize=10, color=INK)
    ax.set_xlabel("Log-moneyness ln(K/F)")
axes[0].set_ylabel("Implied volatility (%)")
axes[0].legend(fontsize=7.5, loc="upper center")
fig.suptitle(f"Deribit smiles at {t0:%d %b %Y %H:%M} UTC: SVI threads the quotes; the arbitrage-free family is too stiff in the wings",
             x=0.01, y=1.06, ha="left", fontsize=10.5, color=INK)
fig.savefig(FIG / "fig1_smiles.png"); plt.close(fig)

# Figure 2: forecast gain over HAR
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True)
models = [("HAR + DVOL", "Implied vol (DVOL)"), ("HAR + attention", "Wikipedia attention"),
          ("HAR + DVOL + attention", "Both")]
for ax, cur in zip(axes, ("BTC", "ETH")):
    x = np.arange(3)
    for i, (m, lab) in enumerate(models):
        s = fc[(fc.currency == cur) & (fc.model == m)].sort_values("h")
        bars = ax.bar(x + (i - 1) * 0.26, s.qlike_vs_har_pct, 0.24, color=S[i], label=lab, zorder=2)
        for b, pval in zip(bars, s.dm_p_one_sided):
            if pval < 0.05:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, "*", ha="center", color=INK, fontsize=11)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, ["1 day", "7 days", "30 days"])
    ax.set_title(cur, loc="left", fontsize=10, color=INK)
axes[0].set_ylabel("Cut in forecast loss vs HAR (QLIKE, %)")
axes[0].legend(fontsize=7.5, loc="upper left")
fig.suptitle("Implied volatility improves the forecast significantly; attention's gains are not significant",
             x=0.01, y=1.06, ha="left", fontsize=10.5, color=INK)
fig.text(0.01, -0.05, "Out of sample, Jan 2022 to Dec 2026, refitted daily. * = Diebold-Mariano one-sided p < 0.05.",
         fontsize=7.5, color=INK2)
fig.savefig(FIG / "fig2_forecast_gain.png"); plt.close(fig)

# Figure 3: implied vs subsequently realised volatility, BTC
v = pd.read_csv(R / "vrp_BTC.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(figsize=(8.4, 2.9))
ax.plot(v.index, v.dvol, color=S[0], lw=1.4, label="DVOL (implied, 30 days)")
ax.plot(v.index, v.realised_30d, color=S[1], lw=1.2, label="Realised over the next 30 days")
ax.set_ylabel("Annualised volatility (%)")
ax.legend(fontsize=7.5, loc="upper right", ncol=2)
b = vrp[(vrp.currency == "BTC") & (vrp.year == "all")].iloc[0]
fig.suptitle(f"BTC options priced more volatility than followed on {100 * float(b.share_dvol_above):.0f}% of days "
             f"(average {float(b.mean_gap_volpts):+.1f} vol points), and the premium has shrunk",
             x=0.01, y=1.04, ha="left", fontsize=10.5, color=INK)
fig.savefig(FIG / "fig3_vrp_btc.png"); plt.close(fig)

(R / "results.json").write_text(json.dumps(out, indent=1, default=str))
print(fq.round(3).to_string(index=False)); print(cal.to_string(index=False)); print(g.round(3))
print(out["executable_arbitrage"], out["mark_iv_check_median_abs_volpts"], out["snapshots"])
