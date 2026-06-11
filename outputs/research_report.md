# Vietnamese Equity Fund Monthly Selection Research Report

## Data Description
- Start date assumption: 2016-01-01
- Monthly deposit rate: 0.5654%
- Maximum selected funds: 2

## Methodology
- Monthly last-observation close sampling from daily or irregular NAV data.
- Price-only feature set covering momentum, risk, risk-adjusted, VNINDEX-relative, and cross-sectional ranks.
- Expanding-window ML predictions using the selected classifier: gradient_boosting.
- Forward training target aligned to a 4-month holding horizon.
- Turnover-aware equal_weight top-2 fund portfolio without deposit fallback.

## Model Comparison
- Evaluation summary rows: 1
- Baseline mean net returns by strategy: {"baseline_ret_3m": 0.04450856417518543, "baseline_ret_6m": 0.039932647829689596, "baseline_sharpe_6m": 0.03781484377810594, "baseline_ret_12m": 0.034384941046763845, "baseline_sortino_12m": 0.031964636459084664}

## Backtest Performance
- Annualized return: 21.9833%
- Annualized volatility: 16.3022%
- Sharpe ratio: 1.311
- Max drawdown: -14.1253%
- Total transaction cost: 9.5000%

## Benchmarks
- Percentage of months beating deposit: 63.16%
- Percentage of months beating VNINDEX: 55.26%
- Percentage of months beating both: 34.21%

## Portfolio Behavior
- Minimum holding period tested in selected output: 4 month(s)
- Average selected funds: 2.00
- Most frequently selected funds: {"VCBF-BCF": 24, "DCDS": 22, "VEOF": 12, "VNDAF": 8, "DCDE": 8, "MBVF": 4, "VESAF": 4, "BVFED": 2}
- Current live portfolio: BVFED (50.00%), DCDS (50.00%)
- Current portfolio composition started on: 2026-05-31
- Next expected rebalance month-end: 2026-09-30

## Limitations
- Results depend on QuestDB or equivalent raw file availability.
- Sell-cost-aware targeting is approximated at training time; realized costs are applied in the backtest.
- Small fund universe and monthly sample length can limit model stability.

## Next Steps
- Compare holding-period and confidence-threshold robustness grids.
- Review months with heavy turnover and low confidence for rule tuning.
- Validate whether VNINDEX symbol mapping matches your local market table.