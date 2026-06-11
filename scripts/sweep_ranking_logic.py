from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ResearchConfig
from src.research_pipeline import PipelineArtifacts, run_research


def _benchmark_cumulative(backtest: pd.DataFrame) -> tuple[float, float]:
    deposit_curve = (1.0 + backtest["deposit_return"].fillna(0.0)).prod() - 1.0
    vnindex_curve = (1.0 + backtest["vnindex_return"].fillna(0.0)).prod() - 1.0
    return float(deposit_curve), float(vnindex_curve)


def _summarize_run(name: str, artifacts: PipelineArtifacts, config: ResearchConfig) -> dict[str, object]:
    perf = artifacts.performance_summary.iloc[0].to_dict()
    deposit_cum, vnindex_cum = _benchmark_cumulative(artifacts.backtest_results)
    return {
        "name": name,
        "expected_return_score_weight": config.expected_return_score_weight,
        "prob_deposit_score_weight": config.prob_deposit_score_weight,
        "prob_vnindex_score_weight": config.prob_vnindex_score_weight,
        "prob_dual_score_weight": config.prob_dual_score_weight,
        "agreement_score_weight": config.agreement_score_weight,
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


def main() -> None:
    scenarios = [
        {
            "name": "base",
            "expected_return_score_weight": 0.10,
            "prob_deposit_score_weight": 0.45,
            "prob_vnindex_score_weight": 0.30,
            "prob_dual_score_weight": 0.00,
            "agreement_score_weight": 0.10,
        },
        {
            "name": "no_expected_return",
            "expected_return_score_weight": 0.00,
            "prob_deposit_score_weight": 0.50,
            "prob_vnindex_score_weight": 0.35,
            "prob_dual_score_weight": 0.00,
            "agreement_score_weight": 0.15,
        },
        {
            "name": "dual_balanced",
            "expected_return_score_weight": 0.00,
            "prob_deposit_score_weight": 0.35,
            "prob_vnindex_score_weight": 0.25,
            "prob_dual_score_weight": 0.25,
            "agreement_score_weight": 0.15,
        },
        {
            "name": "vnindex_tilted",
            "expected_return_score_weight": 0.05,
            "prob_deposit_score_weight": 0.25,
            "prob_vnindex_score_weight": 0.45,
            "prob_dual_score_weight": 0.15,
            "agreement_score_weight": 0.10,
        },
        {
            "name": "pure_classification",
            "expected_return_score_weight": 0.00,
            "prob_deposit_score_weight": 0.45,
            "prob_vnindex_score_weight": 0.35,
            "prob_dual_score_weight": 0.10,
            "agreement_score_weight": 0.10,
        },
        {
            "name": "defensive_dual",
            "expected_return_score_weight": 0.00,
            "prob_deposit_score_weight": 0.40,
            "prob_vnindex_score_weight": 0.20,
            "prob_dual_score_weight": 0.25,
            "agreement_score_weight": 0.15,
        },
    ]

    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        config = ResearchConfig()
        for key, value in scenario.items():
            if key != "name":
                setattr(config, key, value)

        artifacts = run_research(config)
        row = _summarize_run(scenario["name"], artifacts, config)
        rows.append(row)
        print(
            f"{scenario['name']}: strategy={row['strategy_cumulative_return']:.4f}, "
            f"deposit={row['deposit_cumulative_return']:.4f}, "
            f"vnindex={row['vnindex_cumulative_return']:.4f}, "
            f"gap_vs_vnindex={row['gap_vs_vnindex']:.4f}"
        )

    results = pd.DataFrame(rows).sort_values(
        ["gap_vs_vnindex", "strategy_cumulative_return", "sharpe_ratio"],
        ascending=[False, False, False],
    )

    output_path = PROJECT_ROOT / "outputs" / "tables" / "ranking_logic_sweep.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Saved ranking sweep to {output_path.relative_to(PROJECT_ROOT)}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
