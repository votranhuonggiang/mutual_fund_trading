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
        "use_daily_derived_features": config.use_daily_derived_features,
        "use_regime_overlay": config.use_regime_overlay,
        "strategy": perf["strategy"],
        "hold_rank_threshold": config.hold_rank_threshold,
        "replacement_score_margin": config.replacement_score_margin,
        "min_holding_periods": ",".join(str(x) for x in config.min_holding_periods),
        "rebalance_interval_months": config.rebalance_interval_months,
        "target_horizon_months": config.target_horizon_months,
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
        ("base", False, False),
        ("daily_features", True, False),
        ("regime_overlay", False, True),
        ("daily_plus_regime", True, True),
    ]
    rows: list[dict[str, object]] = []

    for name, use_daily_derived_features, use_regime_overlay in scenarios:
        config = ResearchConfig()
        config.use_daily_derived_features = use_daily_derived_features
        config.use_regime_overlay = use_regime_overlay
        artifacts = run_research(config)
        row = _summarize_run(name, artifacts, config)
        rows.append(row)
        print(
            f"{name}: strategy={row['strategy_cumulative_return']:.4f}, "
            f"deposit={row['deposit_cumulative_return']:.4f}, "
            f"vnindex={row['vnindex_cumulative_return']:.4f}, "
            f"gap_vs_vnindex={row['gap_vs_vnindex']:.4f}"
        )

    results = pd.DataFrame(rows).sort_values(
        ["gap_vs_vnindex", "strategy_cumulative_return", "sharpe_ratio"],
        ascending=[False, False, False],
    )

    output_path = PROJECT_ROOT / "outputs" / "tables" / "signal_branch_sweep.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Saved signal sweep to {output_path.relative_to(PROJECT_ROOT)}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
