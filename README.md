# Mutual Fund Trading Research

This repository contains a machine-learning research pipeline for rotating among Vietnamese equity mutual funds using QuestDB market data.

## What is included

- Research pipeline code in `src/`
- QuestDB data access in `mutual_fund_analysis.py`
- Current best-run outputs in `outputs/`
- LaTeX report in `best_strategy_report.tex` and `best_strategy_report.pdf`
- Fund fee schedule in `data/raw/fee_funds.csv`

## Current best verified strategy

- Model: `Gradient Boosting`
- Selected funds: `2`
- Forecast horizon: `4 months`
- Rebalance interval: `4 months`
- Weighting: equal weight
- Turnover control: sticky replacement, no forced liquidation

Current saved performance in `outputs/performance_summary.csv`:

- Cumulative return: `87.62%`
- Annualized return: `21.98%`
- Annualized volatility: `16.30%`
- Sharpe ratio: `1.311`
- Max drawdown: `-14.13%`
- Total transaction cost: `9.50%`

Current live portfolio in `outputs/current_portfolio_weights.csv`:

- `DCDS`: `50%`
- `BVFED`: `50%`

Current portfolio composition start:

- `2026-05-31`

Next expected rebalance:

- `2026-09-30`

## Project structure

- `main.py`: pipeline entrypoint
- `src/config.py`: research configuration
- `src/research_pipeline.py`: preprocessing, modeling, backtesting, output generation
- `mutual_fund_analysis.py`: QuestDB queries
- `outputs/`: saved results, charts, and reports
- `data/raw/fee_funds.csv`: fee schedule used by the backtest

## Requirements

- Python 3.11 or newer recommended
- QuestDB with tables queried by `mutual_fund_analysis.py`
- Environment variables in `.env`

Example `.env`:

```env
QUEST_DB_URL=http://localhost:9000
QUESTDB_USERNAME=your_username
QUESTDB_PASSWORD=your_password
```

If QuestDB is unavailable, the pipeline will fail unless you adapt the data loader.

## Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

The pipeline writes all generated outputs under `outputs/`.

## Main outputs

- `outputs/performance_summary.csv`
- `outputs/backtest_results.csv`
- `outputs/monthly_portfolio_weights.csv`
- `outputs/current_portfolio_weights.csv`
- `outputs/research_report.md`
- `outputs/charts/`
- `outputs/best_overall_2fund_4m4m_2026-06-11/`

## Notes

- The latest monthly portfolio files include a live extension beyond the labeled backtest window when newer market data exists.
- Partial current-month data can still produce a monthly snapshot if the latest raw records have not yet reached full month-end.
- `.env` is intentionally excluded from version control.
