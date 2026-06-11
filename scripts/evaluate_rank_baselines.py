from __future__ import annotations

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
    load_fee_schedule,
    load_raw_inputs,
    preprocess_to_monthly,
    summarize_performance,
)


def _benchmark_cumulative(backtest: pd.DataFrame) -> tuple[float, float]:
    deposit_curve = (1.0 + backtest["deposit_return"].fillna(0.0)).prod() - 1.0
    vnindex_curve = (1.0 + backtest["vnindex_return"].fillna(0.0)).prod() - 1.0
    return float(deposit_curve), float(vnindex_curve)


def _prediction_frame(features_panel: pd.DataFrame, score_column: str, ascending: bool = False) -> pd.DataFrame:
    predictions = features_panel[["date", "fund", score_column, "vol_6m", "vol_12m", "max_drawdown_12m"]].copy()
    predictions = predictions.dropna(subset=[score_column]).copy()
    predictions["expected_return"] = 0.0
    predictions["expected_excess_return_over_deposit"] = 0.0
    predictions["prob_beat_deposit"] = 0.0
    predictions["prob_beat_vnindex"] = 0.0
    predictions["prob_beat_dual"] = 0.0
    predictions["model_agreement_score"] = 0.0
    predictions["confidence_score"] = 0.0
    predictions["final_score"] = predictions[score_column]
    predictions["rank"] = predictions.groupby("date")["final_score"].rank(
        ascending=ascending,
        method="dense",
    )
    predictions["selected_flag"] = (predictions["rank"] <= 3).astype(int)
    return predictions[
        [
            "date",
            "fund",
            "expected_return",
            "expected_excess_return_over_deposit",
            "prob_beat_deposit",
            "prob_beat_vnindex",
            "prob_beat_dual",
            "model_agreement_score",
            "confidence_score",
            "final_score",
            "rank",
            "selected_flag",
        ]
    ].sort_values(["date", "rank", "fund"])


def main() -> None:
    config = ResearchConfig()
    funds, fund_prices, benchmark = load_raw_inputs(config)
    fee_schedule = load_fee_schedule(config)
    monthly_close, monthly_returns, _ = preprocess_to_monthly(funds, fund_prices, benchmark, config)
    features_panel, _ = build_panel(monthly_close, monthly_returns, config, fee_schedule)
    test_start = pd.Timestamp(config.test_start)
    if isinstance(features_panel["date"].dtype, pd.DatetimeTZDtype):
        test_start = test_start.tz_localize(features_panel["date"].dt.tz)
    features_panel = features_panel.loc[features_panel["date"] >= test_start].copy()

    candidates = [
        ("ret_3m", False),
        ("ret_6m", False),
        ("ret_12m", False),
        ("sharpe_6m", False),
        ("sortino_12m", False),
        ("information_ratio_12m", False),
    ]

    rows: list[dict[str, object]] = []
    for score_column, ascending in candidates:
        predictions = _prediction_frame(features_panel, score_column, ascending=ascending)
        weights, trades, backtest = construct_portfolio(
            predictions,
            monthly_returns,
            config,
            fee_schedule,
            min_holding_period=min(config.min_holding_periods),
        )
        perf = summarize_performance(backtest, trades, predictions, min(config.min_holding_periods)).iloc[0].to_dict()
        deposit_cum, vnindex_cum = _benchmark_cumulative(backtest)
        rows.append(
            {
                "strategy": score_column,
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
            f"{score_column}: strategy={perf['cumulative_return']:.4f}, "
            f"deposit={deposit_cum:.4f}, vnindex={vnindex_cum:.4f}, "
            f"gap_vs_vnindex={perf['cumulative_return'] - vnindex_cum:.4f}"
        )

    results = pd.DataFrame(rows).sort_values(
        ["gap_vs_vnindex", "strategy_cumulative_return"],
        ascending=[False, False],
    )
    output_path = Path("outputs") / "tables" / "rank_baseline_comparison.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Saved baseline comparison to {output_path}")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
