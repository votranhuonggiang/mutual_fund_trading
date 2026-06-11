from __future__ import annotations

from itertools import product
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


def _benchmark_cumulative(backtest: pd.DataFrame) -> tuple[float, float]:
    deposit_curve = (1.0 + backtest["deposit_return"].fillna(0.0)).prod() - 1.0
    vnindex_curve = (1.0 + backtest["vnindex_return"].fillna(0.0)).prod() - 1.0
    return float(deposit_curve), float(vnindex_curve)


def main() -> None:
    base_config = ResearchConfig()
    fee_schedule = load_fee_schedule(base_config)
    funds, fund_prices, benchmark = load_raw_inputs(base_config)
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
    predictions, _ = generate_predictions(features_panel, targets_panel, base_config)

    hold_rank_thresholds = (3, 4, 5, 6, 7, 8)
    replacement_margins = (0.00, 0.01, 0.03, 0.05, 0.08, 0.10)
    min_holding_periods = (1, 2, 3, 4, 6)

    rows: list[dict[str, object]] = []
    for hold_rank_threshold, replacement_margin, min_holding_period in product(
        hold_rank_thresholds,
        replacement_margins,
        min_holding_periods,
    ):
        scenario_config = ResearchConfig()
        scenario_config.hold_rank_threshold = hold_rank_threshold
        scenario_config.replacement_score_margin = replacement_margin

        weights, trades, backtest = construct_portfolio(
            predictions,
            monthly_returns,
            scenario_config,
            fee_schedule,
            min_holding_period=min_holding_period,
        )
        summary = summarize_performance(backtest, trades, predictions, min_holding_period)
        if summary.empty:
            continue

        perf = summary.iloc[0].to_dict()
        deposit_cum, vnindex_cum = _benchmark_cumulative(backtest)
        rows.append(
            {
                "hold_rank_threshold": hold_rank_threshold,
                "replacement_score_margin": replacement_margin,
                "min_holding_period_months": min_holding_period,
                "strategy": perf["strategy"],
                "strategy_cumulative_return": perf["cumulative_return"],
                "deposit_cumulative_return": deposit_cum,
                "vnindex_cumulative_return": vnindex_cum,
                "gap_vs_deposit": perf["cumulative_return"] - deposit_cum,
                "gap_vs_vnindex": perf["cumulative_return"] - vnindex_cum,
                "annualized_return": perf["annualized_return"],
                "annualized_volatility": perf["annualized_volatility"],
                "sharpe_ratio": perf["sharpe_ratio"],
                "max_drawdown": perf["max_drawdown"],
                "total_transaction_cost": perf["total_transaction_cost"],
                "avg_selected_funds": perf["avg_selected_funds"],
            }
        )

    results = pd.DataFrame(rows).sort_values(
        ["gap_vs_vnindex", "strategy_cumulative_return", "sharpe_ratio"],
        ascending=[False, False, False],
    )

    output_path = PROJECT_ROOT / "outputs" / "tables" / "execution_only_sweep.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    relative_output = output_path.relative_to(PROJECT_ROOT)
    print(f"Saved execution sweep to {relative_output}")
    print(results.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
