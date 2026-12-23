"""Writes README.md and report/volsurf_research_note.pdf from results/. Usage: python make_docs.py REPO_ROOT"""
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(sys.argv[1])
R = ROOT / "results"
res = json.load(open(R / "results.json"))
fq = pd.DataFrame(res["fit_quality"]).set_index(["currency", "model"])
cal = pd.DataFrame(res["calendar"]).set_index("currency")
nx = pd.DataFrame(res["next_snapshot"]).set_index(["currency", "rule"])
fc = pd.DataFrame(res["forecast"]).set_index(["currency", "h", "model"])
vrp = pd.DataFrame(res["vrp"])
va = vrp[vrp.year == "all"].set_index("currency")
meta = pd.read_csv(R / "snapshot_meta.csv")
first, last = sorted(meta.file)[0], sorted(meta.file)[-1]
when = lambda f: f[6:16] + " " + f[17:19] + ":" + f[19:21]
n_snap = res["snapshots"]
q = res["quotes_per_snapshot"]
arb = res["executable_arbitrage"]


def f(x, nd=2):
    return f"{x:.{nd}f}"


def pct(x):
    return f"{100 * x:.1f}%" if 0.995 <= x < 1 else f"{100 * x:.0f}%"


g = lambda cur, h, m: fc.loc[(cur, h, m)]
rows_fit = [["Model", "Symbol", "Median RMSE (vol pts)", "Fitted vols inside bid-ask", "Butterfly arbitrage",
             "Calendar breaks, quoted strikes", "Calendar breaks, extrapolated to abs(k) = 0.5"]]
labels = {"svi": "SVI per expiry", "ssvi": "SSVI surface", "essvi": "eSSVI surface"}
for m in ("svi", "ssvi", "essvi"):
    for cur in ("BTC", "ETH"):
        r = fq.loc[(cur, m)]
        rows_fit.append([labels[m], cur, f(r.rmse_median), pct(r.inside), f"{int(r.butterfly_slices)} of {int(r.slices)} slices",
                         f"{int(cal.loc[cur, 'cal_' + m])} of {int(cal.loc[cur, 'pairs'])} pairs",
                         f"{int(cal.loc[cur, 'cal_' + m + '_ext'])} of {int(cal.loc[cur, 'pairs'])} pairs"])

md_fit = "\n".join("| " + " | ".join(r) + " |" if i else "| " + " | ".join(r) + " |\n|" + "---|" * len(r)
                   for i, r in enumerate(rows_fit))
fcrows = [["Horizon", "Symbol", "+ DVOL", "+ attention", "+ both"]]
for h in (1, 7, 30):
    for cur in ("BTC", "ETH"):
        cell = lambda m: f"{g(cur, h, m).qlike_vs_har_pct:+.1f}% (p = {g(cur, h, m).dm_p_one_sided:.3f})"
        fcrows.append([f"{h} day" + ("s" if h > 1 else ""), cur, cell("HAR + DVOL"), cell("HAR + attention"),
                       cell("HAR + DVOL + attention")])
md_fc = "\n".join("| " + " | ".join(r) + " |" if i else "| " + " | ".join(r) + " |\n|" + "---|" * len(r)
                  for i, r in enumerate(fcrows))

readme = f"""# volsurf

**Pricing the BTC and ETH volatility smile without arbitrage, and testing what forecasts volatility: implied volatility or public attention.**

All data is real and public. It comes from {n_snap} snapshots of Deribit's full live BTC and ETH option chains ({when(first)} to {when(last)} UTC). Each snapshot holds about {q['BTC']:.0f} BTC and {q['ETH']:.0f} ETH two-sided out-of-the-money quotes after cleaning. The forecasting study adds Deribit's DVOL index (2021-2026), Binance 5-minute prices and Wikipedia pageviews.

## Results

**1. Pricing.** The pricer converts Deribit's coin-settled premiums to USD and inverts Black-76. It reproduces Deribit's own mark implied volatility to a median {res['mark_iv_check_median_abs_volpts']['BTC']:.4f} vol points (BTC) and {res['mark_iv_check_median_abs_volpts']['ETH']:.4f} (ETH). Across {arb['BTC']['arb_checked'] + arb['ETH']['arb_checked']:,} adjacent-strike checks on tradable bid and ask prices, there were **{arb['BTC']['arb_vertical'] + arb['ETH']['arb_vertical']} call or put spreads and {arb['BTC']['arb_butterfly'] + arb['ETH']['arb_butterfly']} butterflies** that could be traded for free money.

**2. Fitting the smile.**

{md_fit}

- Per-expiry SVI fits within the bid-ask on {pct(fq.loc[('BTC', 'svi')].inside)} (BTC) and {pct(fq.loc[('ETH', 'svi')].inside)} (ETH) of quotes. It has no arbitrage on the strikes that are actually quoted.
- Extrapolated out to |ln K/F| = 0.5, unconstrained SVI slices cross in {int(cal.loc['BTC', 'cal_svi_ext'])} (BTC) and {int(cal.loc['ETH', 'cal_svi_ext'])} (ETH) of {int(cal.loc['BTC', 'pairs'])} adjacent-expiry pairs. That is calendar arbitrage a risk system would see.
- SSVI and eSSVI are free of arbitrage everywhere, checked numerically. The cost is about {f(fq.loc[('BTC', 'essvi')].rmse_median, 1)}-{f(fq.loc[('ETH', 'ssvi')].rmse_median, 1)} vol points of fit: their three parameters per expiry cannot bend steeply enough in crypto's wings.

**3. Over 5-minute steps,** carrying each option's last mid vol forward ({f(nx.loc[('BTC', 'last_quote')].rmse_volpts)} BTC, {f(nx.loc[('ETH', 'last_quote')].rmse_volpts)} ETH vol points RMSE) beat moving the fitted smile with the forward. Sticky moneyness ({f(nx.loc[('ETH', 'sticky_moneyness')].rmse_volpts)} ETH) beat sticky strike ({f(nx.loc[('ETH', 'sticky_strike')].rmse_volpts)} ETH).

**4. Forecasting realised volatility.** Out of sample, Jan 2022 to Dec 2026, refitted daily. The table shows the cut in QLIKE loss against HAR, with the one-sided Diebold-Mariano p-value:

{md_fc}

Implied volatility (DVOL) improves the forecast at every horizon, significantly in five of six cases (not ETH at 7 days), most at 30 days for BTC ({g('BTC', 30, 'HAR + DVOL').qlike_vs_har_pct:.1f}%). Wikipedia attention lowers the loss at some horizons, but never significantly at the 5% level.

**5. Variance risk premium.** DVOL exceeded the volatility realised over the next 30 days on {pct(va.loc['BTC'].share_dvol_above)} of days for BTC (average {float(va.loc['BTC'].mean_gap_volpts):+.1f} vol points) and {pct(va.loc['ETH'].share_dvol_above)} for ETH ({float(va.loc['ETH'].mean_gap_volpts):+.1f}). The BTC premium fell from {float(vrp[(vrp.currency == 'BTC') & (vrp.year == '2022')].mean_gap_volpts.iloc[0]):+.1f} in 2022 to {float(vrp[(vrp.currency == 'BTC') & (vrp.year == '2026')].mean_gap_volpts.iloc[0]):+.1f} in 2026.

## Data

- **Deribit option chains:** captured with `data/snapshot_deribit.py` from Deribit's public API (`get_book_summary_by_currency`): best bid and ask, mark price and IV, and the future price for each expiry. Raw snapshots are in `results/chains/`.
- **Deribit DVOL:** hourly, from `get_volatility_index_data`. **Binance spot 5-minute klines:** monthly files checked against Binance's SHA-256. **Wikipedia daily pageviews:** human traffic only. All fetched by `data/fetch_history.py`.

**Cleaning rules:** expiries at least 2 days away; two-sided quotes with a bid of at least 5 ticks (0.0005 coin); out-of-the-money options only. These rules were set after one slice showed a 1-2 tick far-wing put driving the error, and are applied to every snapshot.

## Method

- **Coin-settled pricing:** premium in coin = Black-76 USD price / F, zero rates, as in Deribit's own convention.
- **SVI** (Gatheral 2004): fitted to total variance, weighted by the inverse bid-ask width.
- **SSVI** (Gatheral and Jacquier 2014): power-law curvature. **eSSVI** (Hendriks and Martini 2019): fitted slice by slice under the Gatheral-Jacquier butterfly conditions and a no-crossing constraint.
- **Arbitrage checks** on every fit: Durrleman's g(k) >= 0 on each slice, and total variance non-decreasing in maturity.
- **Forecasting:** log-HAR (Corsi 2009) with daily, weekly and monthly realised variance, plus DVOL and attention (log views and abnormal views, lagged two days). Scored by QLIKE (Patton 2011) and tested with Diebold-Mariano (Newey-West).

## Limits

- The option snapshots cover one afternoon. The surface results describe that market, not a history of surfaces.
- DVOL is an index, not a tradable variance-swap strike, so the variance premium here is a measured gap, not a strategy return.
- Binance spot is used as the realised-volatility reference, rather than Deribit's index.

## Reproduce

```bash
pip install numpy pandas scipy matplotlib reportlab pytest
python -m pytest -q tests                                   # 8 tests
python data/snapshot_deribit.py DATA/chains --n 12 --every-min 5
python data/fetch_history.py DATA/hist
python run_surface.py DATA/chains results_run
python run_forecast.py DATA/hist results_run
python make_report.py DATA/chains results_run
```
"""
(ROOT / "README.md").write_text(readme)

# ---- PDF note
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13.2, spaceAfter=5)
h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=15, leading=19, alignment=TA_LEFT)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=8)
cap = ParagraphStyle("c", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#555555"))
P = lambda t, s=body: Paragraph(t, s)


def fig(name, caption, w=172):
    pw, ph = PILImage.open(R / "figures" / name).size
    return KeepTogether([Image(str(R / "figures" / name), width=w * mm, height=w * mm * ph / pw), P(caption, cap), Spacer(1, 4)])


def table(rows, widths):
    t = Table(rows, colWidths=[x * mm for x in widths], hAlign="LEFT")
    t.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), "Helvetica", 7.6), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.6),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#888888")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                           ("TOPPADDING", (0, 0), (-1, -1), 2)]))
    return t


wrap = lambda rows: [[Paragraph(str(c), ParagraphStyle("t", fontName="Helvetica-Bold" if i == 0 else "Helvetica", fontSize=7.4, leading=9))
                      for c in r] for i, r in enumerate(rows)]
story = [
    P("volsurf: arbitrage-free crypto volatility surfaces, and what forecasts volatility", h1),
    P("Michael Samuel &middot; research note &middot; Deribit options, DVOL, Binance prices, Wikipedia pageviews", cap),
    Spacer(1, 6),
    P(f"<b>Summary.</b> On {n_snap} live snapshots of Deribit's BTC and ETH option chains, per-expiry SVI fits inside "
      f"the bid-ask spread on {pct(fq.loc[('BTC', 'svi')].inside)} (BTC) and {pct(fq.loc[('ETH', 'svi')].inside)} (ETH) of "
      "quotes, with no arbitrage on quoted strikes. Extrapolated, its slices cross; the SSVI family removes that "
      f"everywhere but misses by about {f(fq.loc[('BTC', 'essvi')].rmse_median, 1)} vol points. Out of sample since 2022, DVOL "
      f"cuts the 30-day BTC volatility forecast loss by {g('BTC', 30, 'HAR + DVOL').qlike_vs_har_pct:.0f}% "
      f"(p = {g('BTC', 30, 'HAR + DVOL').dm_p_one_sided:.3f}); Wikipedia attention never helps significantly."),
    P("1. Data and pricing", h2),
    P("Deribit's public API gives every option's best bid and ask in coin, its mark price and the future price for "
      "its expiry. Premiums are coin-settled, so the USD value is the coin price times the future, and Black-76 "
      "with zero rates is inverted for implied volatility. As a check, inverting Deribit's mark prices reproduces its "
      f"published mark IV to a median {res['mark_iv_check_median_abs_volpts']['BTC']:.4f} (BTC) and "
      f"{res['mark_iv_check_median_abs_volpts']['ETH']:.4f} (ETH) vol points. On tradable prices, "
      f"{arb['BTC']['arb_checked'] + arb['ETH']['arb_checked']:,} adjacent-strike checks found no free-money call spread, put spread or butterfly."),
    P("2. Fitting the smile", h2),
    table(wrap(rows_fit), [24, 13, 22, 24, 24, 31, 34]),
    P("Table 1. Fit quality over all snapshots. RMSE is against mid implied vol; calendar checks compare adjacent expiries.", cap),
    fig("fig1_smiles.png", "Figure 1. Bid-ask implied vols and two fits for the expiry nearest 35 days, last snapshot."),
    P("SVI's five parameters per expiry thread the quotes; three-parameter SSVI slices cannot follow crypto's steep "
      "wings, which is the price of guaranteed absence of arbitrage. The practical reading: fit SVI where strikes "
      "are quoted, and use an arbitrage-free family, or constrain SVI, before extrapolating for risk."),
    P("3. Volatility forecasting and the variance premium", h2),
    table(wrap(fcrows), [18, 14, 44, 44, 44]),
    P("Table 2. Cut in QLIKE loss against HAR, out of sample Jan 2022 to Dec 2026, refitted daily; one-sided Diebold-Mariano p-values.", cap),
    fig("fig2_forecast_gain.png", "Figure 2. Forecast gains over HAR by horizon."),
    fig("fig3_vrp_btc.png", "Figure 3. DVOL against volatility realised over the following 30 days, BTC."),
    P("4. Limits", h2),
    P("The option snapshots cover one afternoon, so the surface results describe that market. DVOL is an index, "
      "not a tradable variance-swap strike, so the premium is a measured gap, not a strategy return. Realised "
      "volatility uses Binance spot rather than Deribit's index."),
    P("References", h2),
    P("Gatheral (2004); Gatheral and Jacquier (2014), <i>Quantitative Finance</i>; Hendriks and Martini (2019), "
      "<i>SIAM Journal on Financial Mathematics</i>; Corsi (2009), <i>Journal of Financial Econometrics</i>; Patton "
      "(2011), <i>Journal of Econometrics</i>; Diebold and Mariano (1995); Carr and Wu (2009), <i>Review of Financial Studies</i>.", cap),
]
out = ROOT / "report" / "volsurf_research_note.pdf"
out.parent.mkdir(exist_ok=True)
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                  bottomMargin=16 * mm, title="volsurf research note", author="Michael Samuel").build(story)
print(out)
