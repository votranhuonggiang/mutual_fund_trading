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


def _window_cumulative(backtest: pd.DataFrame, window_end: pd.Timestamp) -> tuple[float, float, float]:
    frame = backtest.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.loc[frame["date"] <= window_end].copy()
    strategy_curve = (1.0 + frame["net_return"].fillna(0.0)).prod() - 1.0
    deposit_curve = (1.0 + frame["deposit_return"].fillna(0.0)).prod() - 1.0
    vnindex_curve = (1.0 + frame["vnindex_return"].fillna(0.0)).prod() - 1.0
    return float(strategy_curve), float(deposit_curve), float(vnindex_curve)


def _summarize_run(name: str, artifacts: PipelineArtifacts, config: ResearchConfig) -> dict[str, object]:
    perf = artifacts.performance_summary.iloc[0].to_dict()
    deposit_cum, vnindex_cum = _benchmark_cumulative(artifacts.backtest_results)
    date_index = pd.to_datetime(artifacts.backtest_results["date"])
    return {
        "name": name,
        "rebalance_interval_months": config.rebalance_interval_months,
        "target_horizon_months": config.target_horizon_months,
        "min_holding_periods": ",".join(str(x) for x in config.min_holding_periods),
        "backtest_start": date_index.min(),
        "backtest_end": date_index.max(),
        "num_months": len(date_index),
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
        ("base_3m", 3, 3, (4, 6)),
        ("aligned_4m", 4, 4, (4, 8)),
        ("aligned_6m", 6, 6, (6, 12)),
    ]

    rows: list[dict[str, object]] = []
    backtests: dict[str, pd.DataFrame] = {}
    for name, rebalance_interval_months, target_horizon_months, min_holding_periods in scenarios:
        config = ResearchConfig()
        config.rebalance_interval_months = rebalance_interval_months
        config.target_horizon_months = target_horizon_months
        config.min_holding_periods = min_holding_periods
        artifacts = run_research(config)
        backtests[name] = artifacts.backtest_results.copy()
        row = _summarize_run(name, artifacts, config)
        rows.append(row)
        print(
            f"{name}: strategy={row['strategy_cumulative_return']:.4f}, "
            f"deposit={row['deposit_cumulative_return']:.4f}, "
            f"vnindex={row['vnindex_cumulative_return']:.4f}, "
            f"gap_vs_vnindex={row['gap_vs_vnindex']:.4f}"
        )

    results = pd.DataFrame(rows)
    common_end = pd.to_datetime(results["backtest_end"]).min()
    common_start = pd.to_datetime(results["backtest_start"]).max()
    for idx, row in results.iterrows():
        window_frame = backtests[row["name"]].copy()
        window_frame["date"] = pd.to_datetime(window_frame["date"])
        window_frame = window_frame.loc[
            (window_frame["date"] >= common_start) & (window_frame["date"] <= common_end)
        ]
        strategy_cum, deposit_cum, vnindex_cum = _window_cumulative(window_frame, common_end)
        results.at[idx, "common_window_start"] = common_start
        results.at[idx, "common_window_end"] = common_end
        results.at[idx, "common_window_months"] = len(window_frame)
        results.at[idx, "common_window_strategy_cumulative_return"] = strategy_cum
        results.at[idx, "common_window_deposit_cumulative_return"] = deposit_cum
        results.at[idx, "common_window_vnindex_cumulative_return"] = vnindex_cum
        results.at[idx, "common_window_gap_vs_deposit"] = strategy_cum - deposit_cum
        results.at[idx, "common_window_gap_vs_vnindex"] = strategy_cum - vnindex_cum

    results = results.sort_values(
        ["gap_vs_vnindex", "strategy_cumulative_return", "sharpe_ratio"],
        ascending=[False, False, False],
    )

    output_path = PROJECT_ROOT / "outputs" / "tables" / "horizon_alignment_sweep.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Saved horizon sweep to {output_path.relative_to(PROJECT_ROOT)}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
