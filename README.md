# Validating and Improving Shariah-Compliant Trading Signals on PSX KMI Stocks Using Machine Learning

**Course:** DS-5002 Data Science Tools and Techniques

| Role | Name | Roll No. |
|---|---|---|
| Group leader | Hamza Abdul Majeed | 26k-8055 |
| Member | Muhammad Hamza Khan | 26k-8052 |
| Member | Muhammad Taqi | 26k-8048 |
| Member | Saqlain Ali | 26k-8035 |
| Member | Syed Kamran Nadeem | 26k-8002 |

---

## 1. Overview

A popular TradingView screener buys a stock when its 13-day EMA crosses above its 34-day EMA, with RSI, relative-volume and trend filters. Its published backtest shows enormous profits. This project asks how much of that profit survives realistic trading, and whether machine learning can pick better signals than the fixed rules.

All trading follows Shariah-compliant rules: **long-only, cash-only (no shorting, no margin)**, signals on the close with fills at the **next open**, never sold on the buy date, and **0.30% cost per side**. The universe is the stocks of the KMI All Share Index on the Pakistan Stock Exchange (PSX).

### Research questions
1. How much of the EMA crossover strategy's headline profit survives realistic execution (next-open fills, 0.30% costs, split-adjusted prices, liquidity floor)?
2. Run as a 10-position cash account, what CAGR and drawdown does it deliver, and does it hold after 2023?
3. Can a classifier trained on pre-signal features pick winning signals better than the rules alone?
4. Which filters and features matter most, and do they stay important across time periods?

## 2. Repository contents

| File | Description |
|---|---|
| `KMI_Project_Notebook.ipynb` | Full pipeline: setup, data, features, models, backtest, evaluation |
| `kmi_daily_ohlcv.parquet` | Raw daily OHLCV data for 247 KMI symbols (Nov 2016 – Nov 2026) |
| `KMI_Project_Results.xlsx` | Results workbook (account results, Q1 decomposition, model metrics, feature importance, yearly returns, trades, data quality) |
| `README.md` | This report |

## 3. Data

- **Source:** PSX via the `psxdata` library (`psxdata.tickers("KMIALLSHR")`, then `psxdata.stocks(symbol)`).
- **Size:** 421,695 rows, 247 symbols, 2016-11-07 to 2026-11-06, no null cells or duplicate symbol-date rows.
- **Quality issues found:** 17,160 rows flagged `is_anomaly`; 9,722 rows with a price ≤ 0; 6,489 zero-volume rows; 47,535 flat rows (high = low, often circuit-locked); 14 symbols with under one year of history.
- **After cleaning:** 403,472 rows. 455 split/bonus events were detected in 149 symbols and back-adjusted.
- **Liquidity:** only 22.1% of symbol-days, and 41 of 246 symbols (by median), clear the PKR 40m 30-day traded-value floor.

## 4. Methodology

The notebook is split into five sections. Each reads only the files produced before it.

| Section | Owner | Produces |
|---|---|---|
| 0. Setup | Hamza Abdul Majeed | Shared settings |
| 1. Data ingestion and quality | Muhammad Hamza Khan | `clean_prices.parquet`, `data_quality.csv`, `split_events.csv` |
| 2. EDA, features and labels | Muhammad Taqi | `events.parquet`, `market_index.parquet` |
| 3. Machine-learning models | Saqlain Ali | `predictions.parquet`, `model_metrics.csv`, `feature_importance.csv` |
| 4. Strategy and account backtest | Hamza Abdul Majeed | `q1_decomposition.csv`, `equity_curves.parquet`, `account_trades.parquet` |
| 5. Evaluation and reporting | Syed Kamran Nadeem | `KMI_Project_Results.xlsx`, figures |

### 4.1 Data cleaning and split adjustment
Rows flagged as anomalies or with non-positive prices are dropped, and high/low are forced to contain open/close. PSX limits a daily move to about ±10%, so a bigger one-day drop is treated as a split, bonus or rights issue. Earlier prices are scaled down so that day's move is 0%, and volume is scaled the other way so traded value is unchanged.

### 4.2 Signals, labels and features
- **Signal:** the fast EMA (13) crosses above the slow EMA (34) on a close. This gave **5,249 crossover events**.
- **Trade:** buy at the next open. Exit on the first of (a) an **ATR stop** (low trades below signal close − 2.5 × ATR(14)), or (b) an **EMA cross down**, sold at the next open. The earliest sale is the day after the buy. Exit reasons: 3,803 EMA cross down, 1,405 ATR stop, 41 still open at the end (unlabelled).
- **Label:** `win` = 1 if the trade's return after costs is positive.
- **Screener rule filter:** close > EMA(100), RSI(14) > 56, relative volume (20) > 1.5.
- **16 scale-free features**, all known at the signal close: `ema_gap`, `dist_ema_macro`, `dist_ema200`, `ema200_slope20`, `rsi`, `rvol`, `atr_pct`, `vol63`, `ret_5`, `ret_21`, `ret_63`, `ret_126`, `dist_52w_high`, `log_value30`, plus two market-state features from an equal-weight KMI index (`mkt_trend`, `mkt_ret21`). Because every feature is a ratio, back-adjusting prices for splits does not change them.
- **Leakage checks:** every buy is after its signal and every sale is after its buy; a truncation test on 30 random events (history cut at the signal date, features recomputed) matched **30/30**.

### 4.3 Machine-learning models
Logistic regression, random forest and gradient boosting (LightGBM) predict whether a crossover will win. Validation is **walk-forward**: for each test year from 2019 to 2026, train only on trades that had closed before 1 January of that year (purged), then predict that year. This gave **4,672 out-of-sample predictions** over 8 test years. A signal is traded if the model's probability exceeds the training win rate. A random train/test split would leak future information and overstate results.

### 4.4 Account backtest
A 10-position cash account starting with PKR 1,000,000 from 2019 onwards. Each day at the open it sells due exits, then buys new signals (highest score first) with one-tenth of the previous day's equity each, if cash allows. Stops fill intraday and free cash the next day. Strategies compared:

- **Rules:** screener rules plus the liquidity floor
- **All crossovers:** every liquid crossover with no filter
- **ML (gradient boosting)** and **ML (logistic)**: liquid crossovers the model rates above its training win rate
- **Rules + ML:** screener signals the model also likes
- **Benchmark:** equal-weight liquid KMI stocks, rebalanced monthly (price only, no costs)

## 5. Results

### Q1. Where does the headline profit go?
Summed trade return of the screener rules fell from **12,823%** in the old-style backtest (raw prices, fills at the signal close, no costs) to **894%** once data were cleaned and split-adjusted, trades filled at the next open, 0.30% costs charged and the liquidity floor applied. Only about **7% of the headline profit survives**. The step-by-step decomposition is in the `Q1 decomposition` sheet of `KMI_Project_Results.xlsx`.

### Q2. 10-position cash account, 2019 to end

| Strategy | CAGR | Max drawdown | Avg invested | CAGR before 2023 | CAGR from 2023 |
|---|---|---|---|---|---|
| Rules | 7.4% | -39.7% | 51% | -3.3% | 19.8% |
| All crossovers | 11.1% | -51.9% | 69% | -4.5% | 30.1% |
| ML (gradient boosting) | 17.0% | -25.0% | 40% | 11.5% | 23.0% |
| ML (logistic) | 9.1% | -35.1% | 40% | -2.7% | 22.9% |
| Rules + ML | 11.2% | -18.5% | 20% | -0.4% | 24.7% |
| Benchmark (equal-weight) | 9.1% | -53.3% | n/a | -6.2% | 27.4% |

The screener rules (7.4% CAGR, Sharpe 0.48) did **not** beat the equal-weight benchmark (9.1% CAGR, Sharpe 0.44) on return, though they cut the drawdown from -53.3% to -39.7%. Both lost money before 2023 and did well after it, so the rules are regime-dependent.

### Q3. Can machine learning beat the rules?

| Model | Out-of-sample AUC | Top-30% win rate | Win rate, all signals |
|---|---|---|---|
| Logistic | 0.483 | 28.8% | 30.3% |
| Random forest | 0.524 | 34.6% | 30.3% |
| LightGBM | 0.535 | 34.0% | 30.3% |

The models have only weak skill (AUC 0.52–0.54, and logistic is no better than a coin flip). The gradient-boosting account reached the best CAGR (17.0%) with a much smaller drawdown (-25.0%), but it was invested only 40% of the time. Part of that advantage comes from **sitting in cash in falling markets** rather than from better stock picking, so the account result should not be read as proof of strong predictive power.

### Q4. Which features matter, and do they last?
Single-feature AUC (0.5 = no information), before 2023 → from 2023:

| Feature | Before 2023 | From 2023 |
|---|---|---|
| `mkt_ret21` | 0.565 | 0.513 |
| `vol63` | 0.533 | 0.521 |
| `log_value30` | 0.493 | 0.456 |
| `mkt_trend` | 0.532 | 0.505 |
| `atr_pct` | 0.505 | 0.532 |
| `rvol` (screener filter) | 0.513 | 0.492 |
| `rsi` (screener filter) | 0.509 | 0.497 |

Market-state and volatility features were the strongest early on but faded after 2023. The screener's own filters (`rvol`, `rsi`) carry almost no information on their own, and their signal flips below 0.5 in the later period.

## 6. Limitations
- Price-only returns (no dividends).
- Survivorship bias: only today's KMI members are included.
- No circuit-lock or partial-fill modelling.
- The `psxdata` `is_anomaly` flag is undocumented.
- The strategy settings were chosen with knowledge of the 2016–2026 sweep, so results are optimistic.
- Only 8 test years and a few hundred trades per strategy, so account results are noisy.

## 7. How to run

```bash
pip install pandas numpy matplotlib scikit-learn lightgbm pyarrow openpyxl
# optional, only to re-download the data
pip install psxdata
```

1. Keep `kmi_daily_ohlcv.parquet` in the same folder as the notebook (or set `DOWNLOAD = True` in Section 0).
2. Open `KMI_Project_Notebook.ipynb` and run all cells. A full run takes a few minutes.
3. Outputs are written to `outputs/` (hand-over files, `KMI_Project_Results.xlsx`) and `outputs/figures/`.

Each section only needs the files from the sections before it, so a member can rerun their own section after running Section 0.

## 8. References
- `psxdata` Python library for PSX market data.
- Pakistan Stock Exchange, KMI All Share Index (Shariah-compliant index).
- Wilder, J. W. (1978). *New Concepts in Technical Trading Systems* (RSI and ATR).
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12.
- Ke et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*.
- López de Prado, M. (2018). *Advances in Financial Machine Learning* (purged walk-forward validation).
- TradingView Pine Script v6 documentation (`ta.ema`, `ta.rsi`, `ta.atr`).# shariah-trade-ml
