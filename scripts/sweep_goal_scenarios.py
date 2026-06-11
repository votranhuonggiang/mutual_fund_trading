from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ResearchConfig
from src.research_pipeline import run_research


def _benchmark_cumulative(backtest: pd.DataFrame) -> tuple[float, float]:
    deposit_curve = (1.0 + backtest["deposit_return"].fillna(0.0)).prod() - 1.0
    vnindex_curve = (1.0 + backtest["vnindex_return"].fillna(0.0)).prod() - 1.0
    return float(deposit_curve), float(vnindex_curve)


def main() -> None:
    scenarios = [
        {
            "name": "gb_base_3m",
            "selected_model_name": "gradient_boosting",
            "rebalance_interval_months": 3,
            "target_horizon_months": 3,
            "hold_rank_threshold": 6,
            "replacement_score_margin": 0.03,
            "min_holding_periods": (3, 6),
        },
        {
            "name": "gb_rank7_margin003_3m",
            "selected_model_name": "gradient_boosting",
            "rebalance_interval_months": 3,
            "target_horizon_months": 3,
            "hold_rank_threshold": 7,
            "replacement_score_margin": 0.03,
            "min_holding_periods": (3, 6),
        },
        {
            "name": "gb_rank7_margin005_3m",
            "selected_model_name": "gradient_boosting",
            "rebalance_interval_months": 3,
            "target_horizon_months": 3,
            "hold_rank_threshold": 7,
            "replacement_score_margin": 0.05,
            "min_holding_periods": (3, 6),
        },
        {
            "name": "gb_rank6_margin008_3m",
            "selected_model_name": "gradient_boosting",
            "rebalance_interval_months": 3,
            "target_horizon_months": 3,
            "hold_rank_threshold": 6,
            "replacement_score_margin": 0.08,
            "min_holding_periods": (3, 6),
        },
        {
            "name": "gb_hold6_only_3m",
            "selected_model_name": "gradient_boosting",
            "rebalance_interval_months": 3,
            "target_horizon_months": 3,
            "hold_rank_threshold": 6,
            "replacement_score_margin": 0.03,
            "min_holding_periods": (6,),
        },
        {
            "name": "gb_base_2m",
            "selected_model_name": "gradient_boosting",
            "rebalance_interval_months": 2,
            "target_horizon_months": 2,
            "hold_rank_threshold": 6,
            "replacement_score_margin": 0.03,
            "min_holding_periods": (2, 4),
        },
        {
            "name": "gb_rank7_margin005_2m",
            "selected_model_name": "gradient_boosting",
            "rebalance_interval_months": 2,
            "target_horizon_months": 2,
            "hold_rank_threshold": 7,
            "replacement_score_margin": 0.05,
            "min_holding_periods": (2, 4),
        },
        {
            "name": "gb_hold4_only_2m",
            "selected_model_name": "gradient_boosting",
            "rebalance_interval_months": 2,
            "target_horizon_months": 2,
            "hold_rank_threshold": 6,
            "replacement_score_margin": 0.03,
            "min_holding_periods": (4,),
        },
    ]

    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        config = ResearchConfig()
        for key, value in scenario.items():
            if key != "name":
                setattr(config, key, value)
        artifacts = run_research(config)
        perf = artifacts.performance_summary.iloc[0].to_dict()
        deposit_cum, vnindex_cum = _benchmark_cumulative(artifacts.backtest_results)
        rows.append(
            {
                "name": scenario["name"],
                "selected_model_name": config.selected_model_name,
                "rebalance_interval_months": config.rebalance_interval_months,
                "target_horizon_months": config.target_horizon_months,
                "hold_rank_threshold": config.hold_rank_threshold,
                "replacement_score_margin": config.replacement_score_margin,
                "min_holding_periods": ",".join(str(x) for x in config.min_holding_periods),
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
            }
        )
        print(
            f"{scenario['name']}: strategy={perf['cumulative_return']:.4f}, "
            f"deposit={deposit_cum:.4f}, vnindex={vnindex_cum:.4f}, "
            f"gap_vs_vnindex={perf['cumulative_return'] - vnindex_cum:.4f}"
        )

    results = pd.DataFrame(rows).sort_values(
        ["gap_vs_vnindex", "strategy_cumulative_return"],
        ascending=[False, False],
    )
    output_path = Path("outputs") / "tables" / "goal_scenario_sweep.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Saved sweep results to {output_path}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
