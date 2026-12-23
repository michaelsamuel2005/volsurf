# volsurf

**Pricing the BTC and ETH volatility smile without arbitrage, and testing what forecasts volatility: implied volatility or public attention.**

All data is real and public. It comes from 11 snapshots of Deribit's full live BTC and ETH option chains (2026-12-22 15:32 to 2026-12-22 16:20 UTC). Each snapshot holds about 375 BTC and 273 ETH two-sided out-of-the-money quotes after cleaning. The forecasting study adds Deribit's DVOL index (2021-2026), Binance 5-minute prices and Wikipedia pageviews.

## Results

**1. Pricing.** The pricer converts Deribit's coin-settled premiums to USD and inverts Black-76. It reproduces Deribit's own mark implied volatility to a median 0.0048 vol points (BTC) and 0.0116 (ETH). Across 17,091 adjacent-strike checks on tradable bid and ask prices, there were **0 call or put spreads and 0 butterflies** that could be traded for free money.

**2. Fitting the smile.**

| Model | Symbol | Median RMSE (vol pts) | Fitted vols inside bid-ask | Butterfly arbitrage | Calendar breaks, quoted strikes | Calendar breaks, extrapolated to abs(k) = 0.5 |
|---|---|---|---|---|---|---|
| SVI per expiry | BTC | 0.52 | 82% | 0 of 99 slices | 0 of 88 pairs | 23 of 88 pairs |
| SVI per expiry | ETH | 0.24 | 99.7% | 0 of 99 slices | 0 of 88 pairs | 11 of 88 pairs |
| SSVI surface | BTC | 2.81 | 17% | 0 of 99 slices | 0 of 88 pairs | 0 of 88 pairs |
| SSVI surface | ETH | 2.89 | 33% | 0 of 99 slices | 0 of 88 pairs | 0 of 88 pairs |
| eSSVI surface | BTC | 2.02 | 39% | 0 of 99 slices | 0 of 88 pairs | 0 of 88 pairs |
| eSSVI surface | ETH | 2.08 | 59% | 0 of 99 slices | 0 of 88 pairs | 0 of 88 pairs |

- Per-expiry SVI fits within the bid-ask on 82% (BTC) and 99.7% (ETH) of quotes. It has no arbitrage on the strikes that are actually quoted.
- Extrapolated out to |ln K/F| = 0.5, unconstrained SVI slices cross in 23 (BTC) and 11 (ETH) of 88 adjacent-expiry pairs. That is calendar arbitrage a risk system would see.
- SSVI and eSSVI are free of arbitrage everywhere, checked numerically. The cost is about 2.0-2.9 vol points of fit: their three parameters per expiry cannot bend steeply enough in crypto's wings.

**3. Over 5-minute steps,** carrying each option's last mid vol forward (0.29 BTC, 0.35 ETH vol points RMSE) beat moving the fitted smile with the forward. Sticky moneyness (0.35 ETH) beat sticky strike (0.41 ETH).

**4. Forecasting realised volatility.** Out of sample, Jan 2022 to Dec 2026, refitted daily. The table shows the cut in QLIKE loss against HAR, with the one-sided Diebold-Mariano p-value:

| Horizon | Symbol | + DVOL | + attention | + both |
|---|---|---|---|---|
| 1 day | BTC | +3.0% (p = 0.007) | +1.4% (p = 0.159) | +2.6% (p = 0.038) |
| 1 day | ETH | +2.8% (p = 0.002) | +0.4% (p = 0.348) | +2.5% (p = 0.004) |
| 7 days | BTC | +5.6% (p = 0.012) | +4.4% (p = 0.182) | +4.3% (p = 0.203) |
| 7 days | ETH | +3.6% (p = 0.091) | +1.0% (p = 0.418) | +1.3% (p = 0.401) |
| 30 days | BTC | +17.2% (p = 0.001) | +6.4% (p = 0.324) | +8.9% (p = 0.275) |
| 30 days | ETH | +9.0% (p = 0.018) | +8.6% (p = 0.266) | +5.7% (p = 0.347) |

Implied volatility (DVOL) improves the forecast at every horizon, significantly in five of six cases (not ETH at 7 days), most at 30 days for BTC (17.2%). Wikipedia attention lowers the loss at some horizons, but never significantly at the 5% level.

**5. Variance risk premium.** DVOL exceeded the volatility realised over the next 30 days on 71% of days for BTC (average +5.2 vol points) and 63% for ETH (+3.1). The BTC premium fell from +10.8 in 2022 to -0.6 in 2026.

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
