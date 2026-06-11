from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ResearchConfig
from src.research_pipeline import (
    build_panel,
    construct_portfolio,
    generate_predictions,
    load_fee_schedule,
    load_raw_inputs,
    preprocess_to_monthly,
    summarize_performance,
)


def run_weighting_comparison() -> pd.DataFrame:
    base_config = ResearchConfig()
    funds, fund_prices, benchmark = load_raw_inputs(base_config)
    fee_schedule = load_fee_schedule(base_config)
    monthly_close, monthly_returns, _, daily_features = preprocess_to_monthly(
        funds,
        fund_prices,
        benchmark,
        base_config,
    )
    features_panel, targets_panel = build_panel(
        monthly_close,
        monthly_returns,
        daily_features,
        base_config,
        fee_schedule,
    )

    rows: list[dict[str, object]] = []
    selection_sizes = [1, 2, 3, 5]
    weighting_methods = ["equal_weight", "inverse_volatility", "hrp"]

    for selection_size in selection_sizes:
        prediction_config = replace(base_config, max_selected_funds=selection_size)
        predictions, _ = generate_predictions(features_panel, targets_panel, prediction_config)
        for weighting_method in weighting_methods:
            config = replace(
                prediction_config,
                max_selected_funds=selection_size,
                portfolio_weighting_method=weighting_method,
            )
            best_summary = None
            best_backtest = None
            best_holding_period = None
            for holding_period in config.min_holding_periods:
                weights, trades, backtest = construct_portfolio(
                    predictions,
                    monthly_returns,
                    config,
                    fee_schedule,
                    min_holding_period=holding_period,
                )
                summary = summarize_performance(backtest, trades, predictions, holding_period)
                if best_summary is None or (
                    not summary.empty
                    and summary["annualized_return"].iloc[0] > best_summary["annualized_return"].iloc[0]
                ):
                    best_summary = summary
                    best_backtest = backtest
                    best_holding_period = holding_period

            if best_summary is None or best_backtest is None or best_summary.empty:
                continue

            summary_row = best_summary.iloc[0].to_dict()
            deposit_cumulative = (1.0 + best_backtest["deposit_return"].fillna(0.0)).prod() - 1.0
            vnindex_cumulative = (1.0 + best_backtest["vnindex_return"].fillna(0.0)).prod() - 1.0
            rows.append(
                {
                    "selection_size": selection_size,
                    "weighting_method": weighting_method,
                    "best_holding_period_months": best_holding_period,
                    **summary_row,
                    "deposit_cumulative_return": deposit_cumulative,
                    "vnindex_cumulative_return": vnindex_cumulative,
                    "gap_vs_deposit": summary_row["cumulative_return"] - deposit_cumulative,
                    "gap_vs_vnindex": summary_row["cumulative_return"] - vnindex_cumulative,
                }
            )

    result = pd.DataFrame(rows).sort_values(
        ["selection_size", "cumulative_return"],
        ascending=[True, False],
    )
    output_path = base_config.tables_dir / "weighting_method_comparison.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    comparison = run_weighting_comparison()
    print(comparison.to_string(index=False))
