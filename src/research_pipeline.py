from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mutual_fund_analysis import active_mutual_fund_list, mutual_fund_price, vnindex
from src.config import ResearchConfig

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover
    XGBClassifier = None


@dataclass(slots=True)
class PipelineArtifacts:
    processed_monthly_close: pd.DataFrame
    processed_monthly_returns: pd.DataFrame
    features_panel: pd.DataFrame
    targets_panel: pd.DataFrame
    model_predictions: pd.DataFrame
    monthly_portfolio_weights: pd.DataFrame
    latest_live_portfolio_weights: pd.DataFrame
    current_portfolio_weights: pd.DataFrame
    monthly_trades: pd.DataFrame
    backtest_results: pd.DataFrame
    performance_summary: pd.DataFrame
    model_evaluation_summary: pd.DataFrame
    data_quality_summary: pd.DataFrame
    research_report_path: Path


@dataclass(slots=True)
class FeeSchedule:
    buy_fee: dict[str, float]
    sell_fee_by_bucket: dict[str, dict[str, float]]


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.replace(0.0, np.nan)
    return result.replace([np.inf, -np.inf], np.nan)


def _rolling_max_drawdown(close: pd.Series, window: int) -> pd.Series:
    rolling_peak = close.rolling(window).max()
    drawdown = close / rolling_peak - 1.0
    return drawdown.rolling(window).min()


def _load_csv_if_present(config: ResearchConfig, stem: str) -> pd.DataFrame | None:
    for suffix in (".csv", ".parquet"):
        path = config.raw_dir / f"{stem}{suffix}"
        if path.exists():
            if suffix == ".csv":
                return pd.read_csv(path)
            return pd.read_parquet(path)
    return None


def _normalize_symbol(value: str) -> str:
    return "".join(ch for ch in str(value).upper() if ch.isalnum())


def _align_timestamp(ts: str, index: pd.Index) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    if isinstance(index, pd.DatetimeIndex) and index.tz is not None:
        return stamp.tz_localize(index.tz) if stamp.tzinfo is None else stamp.tz_convert(index.tz)
    if stamp.tzinfo is not None:
        return stamp.tz_localize(None)
    return stamp


def _compute_aux_confidence_score(
    test: pd.DataFrame,
    deposit_model_cols: list[str],
    config: ResearchConfig,
) -> pd.Series:
    if config.confidence_aux_mode == "none":
        return pd.Series(0.0, index=test.index, dtype=float)

    if config.confidence_aux_mode == "probability_margin":
        score = (test["prob_beat_deposit"] - 0.5).abs() + (test["prob_beat_vnindex"] - 0.5).abs()
        return score.clip(lower=0.0, upper=1.0)

    if config.confidence_aux_mode == "dual_strength":
        return test["prob_beat_dual"].clip(lower=0.0, upper=1.0)

    agreement_scores = []
    for _, row in test.iterrows():
        votes = 0
        for col in deposit_model_cols:
            model_rank = test[col].rank(ascending=False, method="dense")
            if model_rank.loc[row.name] <= config.max_selected_funds:
                votes += 1
        agreement_scores.append(votes / len(deposit_model_cols))
    return pd.Series(agreement_scores, index=test.index, dtype=float)


def _feature_columns(features_panel: pd.DataFrame, config: ResearchConfig) -> list[str]:
    regime_feature_cols = {
        "vnindex_ret_3m",
        "vnindex_ret_6m",
        "vnindex_ret_12m",
        "vnindex_price_vs_ma_6m",
        "market_regime_positive",
    }
    return [
        col
        for col in features_panel.columns
        if col not in {"date", "fund"} and (config.use_regime_overlay or col not in regime_feature_cols)
    ]


def _score_prediction_frame(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    config: ResearchConfig,
    models: list[tuple[str, object]],
) -> pd.DataFrame:
    regressor = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
    x_train = train[feature_cols]
    x_test = test[feature_cols]
    y_deposit = train["target_deposit"].astype(int)
    y_vnindex = train["target_vnindex"].astype(int)
    y_return = train["next_month_return"]

    deposit_probs: dict[str, np.ndarray] = {}
    vnindex_probs: dict[str, np.ndarray] = {}

    for name, model in models:
        model.fit(x_train, y_deposit)
        deposit_probs[name] = model.predict_proba(x_test)[:, 1]
        model.fit(x_train, y_vnindex)
        vnindex_probs[name] = model.predict_proba(x_test)[:, 1]

    regressor.fit(x_train, y_return)
    expected_return = regressor.predict(x_test)

    scored = test.copy()
    for name, values in deposit_probs.items():
        scored[f"{name}_prob_beat_deposit"] = values
    for name, values in vnindex_probs.items():
        scored[f"{name}_prob_beat_vnindex"] = values

    deposit_model_cols = [col for col in scored.columns if col.endswith("_prob_beat_deposit")]
    vnindex_model_cols = [col for col in scored.columns if col.endswith("_prob_beat_vnindex")]
    scored["prob_beat_deposit"] = scored[deposit_model_cols].mean(axis=1)
    scored["prob_beat_vnindex"] = scored[vnindex_model_cols].mean(axis=1)
    scored["expected_return"] = expected_return

    scored["prob_beat_dual"] = np.minimum(scored["prob_beat_deposit"], scored["prob_beat_vnindex"])
    scored["model_agreement_score"] = _compute_aux_confidence_score(
        scored,
        deposit_model_cols,
        config,
    )
    scored["confidence_score"] = (
        0.50 * scored["prob_beat_deposit"]
        + 0.30 * scored["prob_beat_vnindex"]
        + 0.20 * scored["model_agreement_score"]
    )
    vol_scale = scored["vol_6m"].fillna(scored["vol_12m"]).fillna(0.0)
    dd_scale = scored["max_drawdown_12m"].abs().fillna(0.0)
    scored["volatility_penalty"] = vol_scale.rank(pct=True)
    scored["drawdown_penalty"] = dd_scale.rank(pct=True)
    scored["expected_excess_return_over_deposit"] = scored["expected_return"] - config.monthly_deposit_rate
    base_final_score = (
        config.expected_return_score_weight * scored["expected_excess_return_over_deposit"]
        + config.prob_deposit_score_weight * scored["prob_beat_deposit"]
        + config.prob_vnindex_score_weight * scored["prob_beat_vnindex"]
        + config.prob_dual_score_weight * scored["prob_beat_dual"]
        + config.agreement_score_weight * scored["model_agreement_score"]
        - config.volatility_penalty_weight * scored["volatility_penalty"]
        - config.drawdown_penalty_weight * scored["drawdown_penalty"]
    )
    if config.use_regime_overlay:
        positive_regime = bool(scored["market_regime_positive"].iloc[0])
        if positive_regime:
            scored["final_score"] = base_final_score
        else:
            low_beta_bonus = 1.0 - scored["fund_beta_to_vnindex_12m"].abs().fillna(1.0).rank(pct=True)
            defensive_momentum = scored["return_over_deposit_6m"].fillna(-1.0).rank(pct=True)
            relative_quality = scored["information_ratio_12m"].fillna(-1.0).rank(pct=True)
            scored["final_score"] = (
                0.30 * scored["prob_beat_deposit"]
                + 0.15 * scored["prob_beat_dual"]
                + 0.20 * defensive_momentum
                + 0.15 * relative_quality
                + 0.10 * low_beta_bonus
                - 0.07 * scored["volatility_penalty"]
                - 0.03 * scored["drawdown_penalty"]
            )
    else:
        scored["final_score"] = base_final_score
    scored["rank"] = scored["final_score"].rank(ascending=False, method="dense")
    scored["selected_flag"] = (scored["rank"] <= config.max_selected_funds).astype(int)
    return scored


def load_fee_schedule(config: ResearchConfig) -> FeeSchedule:
    fee_path = config.raw_dir / config.fee_file_name
    if not fee_path.exists():
        return FeeSchedule(buy_fee={}, sell_fee_by_bucket={})

    fee_frame = pd.read_csv(fee_path).copy()
    fee_frame["symbol_key"] = fee_frame["name"].map(_normalize_symbol)

    def parse_pct(series: pd.Series) -> pd.Series:
        raw = (
            series.astype(str)
            .str.replace("%", "", regex=False)
            .str.replace(",", "", regex=False)
        )
        numeric = pd.to_numeric(raw, errors="coerce").fillna(0.0)
        # If values are already decimal rates like 0.015, keep them as-is.
        return np.where(numeric.abs() > 1.0, numeric / 100.0, numeric)

    fee_frame["buy_fee"] = parse_pct(fee_frame["buy_fee"])
    sell_columns = [
        "sell_fee_below1m",
        "sell_fee_1to3m",
        "sell_fee_3to6m",
        "sell_fee_6to9m",
        "sell_fee_9to12m",
        "sell_fee_12to18m",
        "sell_fee_18to24m",
        "sell_fee_higher24m",
    ]
    for column in sell_columns:
        if column in fee_frame.columns:
            fee_frame[column] = parse_pct(fee_frame[column])
        else:
            fee_frame[column] = 0.0

    buy_map = fee_frame.drop_duplicates("symbol_key").set_index("symbol_key")["buy_fee"].to_dict()
    sell_bucket_map = (
        fee_frame.drop_duplicates("symbol_key")
        .set_index("symbol_key")[sell_columns]
        .to_dict(orient="index")
    )
    return FeeSchedule(buy_fee=buy_map, sell_fee_by_bucket=sell_bucket_map)


def get_sell_fee_for_holding(
    fee_schedule: FeeSchedule,
    symbol: str,
    holding_months: int,
    default_sell_fee: float,
) -> float:
    bucket_map = fee_schedule.sell_fee_by_bucket.get(_normalize_symbol(symbol))
    if not bucket_map:
        return default_sell_fee
    if holding_months <= 1:
        return float(bucket_map.get("sell_fee_below1m", default_sell_fee))
    if holding_months <= 3:
        return float(bucket_map.get("sell_fee_1to3m", default_sell_fee))
    if holding_months <= 6:
        return float(bucket_map.get("sell_fee_3to6m", default_sell_fee))
    if holding_months <= 9:
        return float(bucket_map.get("sell_fee_6to9m", default_sell_fee))
    if holding_months <= 12:
        return float(bucket_map.get("sell_fee_9to12m", default_sell_fee))
    if holding_months <= 18:
        return float(bucket_map.get("sell_fee_12to18m", default_sell_fee))
    if holding_months <= 24:
        return float(bucket_map.get("sell_fee_18to24m", default_sell_fee))
    return float(bucket_map.get("sell_fee_higher24m", default_sell_fee))


def load_raw_inputs(config: ResearchConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    try:
        funds = active_mutual_fund_list()
        fund_prices = mutual_fund_price()
        benchmark = vnindex()
    except Exception as exc:
        funds = _load_csv_if_present(config, "active_mutual_fund_list")
        fund_prices = _load_csv_if_present(config, "mutual_fund_price")
        benchmark = _load_csv_if_present(config, "vnindex")
        if any(frame is None for frame in (funds, fund_prices, benchmark)):
            raise RuntimeError(
                "QuestDB is unavailable and fallback raw files were not found in data/raw. "
                "Expected files: active_mutual_fund_list.csv, mutual_fund_price.csv, vnindex.csv."
            ) from exc
    return funds, fund_prices, benchmark


def preprocess_to_monthly(
    funds: pd.DataFrame,
    fund_prices: pd.DataFrame,
    benchmark: pd.DataFrame,
    config: ResearchConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    equity_funds = funds.copy()
    if "symbol" in equity_funds.columns and "symbol" in fund_prices.columns:
        symbols = set(equity_funds["symbol"].dropna().astype(str))
        fund_prices = fund_prices[fund_prices["symbol"].astype(str).isin(symbols)].copy()

    fund_prices = fund_prices.copy()
    benchmark = benchmark.copy()

    for frame in (fund_prices, benchmark):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        frame.sort_values(["timestamp", "symbol"], inplace=True)
        frame.drop_duplicates(subset=["timestamp", "symbol"], keep="last", inplace=True)
        frame = frame[frame["close"] > 0]

    fund_prices = fund_prices[fund_prices["close"] > 0].copy()
    benchmark = benchmark[benchmark["close"] > 0].copy()

    pivot_fund_close = (
        fund_prices.pivot(index="timestamp", columns="symbol", values="close")
        .sort_index()
    )
    if config.use_daily_derived_features:
        daily_fund_close = pivot_fund_close.resample("B").last()
        daily_fund_close = daily_fund_close.ffill(limit=config.short_fill_limit)
        monthly_close = daily_fund_close.resample("ME").last()
    else:
        daily_fund_close = pd.DataFrame()
        monthly_close = pivot_fund_close.resample("ME").last()

    pivot_benchmark_close = (
        benchmark[benchmark["symbol"].astype(str).str.upper() == config.vnindex_symbol]
        .pivot(index="timestamp", columns="symbol", values="close")
        .sort_index()
    )

    if pivot_benchmark_close.empty:
        # Fall back to the first available benchmark series if VNINDEX was not explicitly tagged.
        pivot_benchmark_close = (
            benchmark.pivot(index="timestamp", columns="symbol", values="close")
            .sort_index()
            .iloc[:, :1]
        )
        pivot_benchmark_close.columns = [config.vnindex_symbol]
    else:
        pivot_benchmark_close.columns = [config.vnindex_symbol]

    if config.use_daily_derived_features:
        daily_benchmark_close = pivot_benchmark_close.resample("B").last()
        daily_benchmark_close = daily_benchmark_close.ffill(limit=config.short_fill_limit)
        benchmark_frame = daily_benchmark_close.resample("ME").last()
    else:
        daily_benchmark_close = pd.DataFrame()
        benchmark_frame = pivot_benchmark_close.resample("ME").last()

    start_ts_close = _align_timestamp(config.start_date, monthly_close.index)
    start_ts_benchmark = _align_timestamp(config.start_date, benchmark_frame.index)
    monthly_close = monthly_close.loc[monthly_close.index >= start_ts_close]
    benchmark_frame = benchmark_frame.loc[benchmark_frame.index >= start_ts_benchmark]

    monthly_close = monthly_close.sort_index()
    benchmark_frame = benchmark_frame.sort_index()

    missing_summary = pd.DataFrame(
        {
            "fund": monthly_close.columns,
            "missing_count": monthly_close.isna().sum().to_numpy(),
            "missing_ratio": monthly_close.isna().mean().to_numpy(),
            "history_months": monthly_close.notna().sum().to_numpy(),
        }
    )
    missing_summary["excluded_insufficient_history"] = (
        missing_summary["history_months"] < config.min_history_months
    )
    missing_summary["excluded_excess_missing"] = (
        missing_summary["missing_ratio"] > config.strict_missing_ratio
    )

    eligible_funds = missing_summary.loc[
        ~missing_summary["excluded_insufficient_history"]
        & ~missing_summary["excluded_excess_missing"],
        "fund",
    ]
    monthly_close = monthly_close.loc[:, eligible_funds]
    if config.use_daily_derived_features and not daily_fund_close.empty:
        daily_fund_close = daily_fund_close.loc[:, eligible_funds]

    monthly_close = monthly_close.ffill(limit=config.short_fill_limit)
    combined_close = monthly_close.join(benchmark_frame, how="outer").sort_index()
    combined_close = combined_close.ffill(limit=config.short_fill_limit)
    combined_close = combined_close.dropna(how="all")

    returns = combined_close.pct_change()
    returns["deposit_return"] = config.monthly_deposit_rate

    if config.use_daily_derived_features:
        daily_features = build_daily_feature_snapshots(
            daily_fund_close=daily_fund_close,
            daily_benchmark_close=daily_benchmark_close,
            monthly_index=combined_close.index,
            config=config,
        )
    else:
        daily_features = pd.DataFrame(columns=["date", "fund"])
    return combined_close, returns, missing_summary, daily_features


def build_daily_feature_snapshots(
    daily_fund_close: pd.DataFrame,
    daily_benchmark_close: pd.DataFrame,
    monthly_index: pd.Index,
    config: ResearchConfig,
) -> pd.DataFrame:
    vn_daily_close = daily_benchmark_close[config.vnindex_symbol]
    vn_daily_ret = vn_daily_close.pct_change()
    panel_frames: list[pd.DataFrame] = []

    for fund in daily_fund_close.columns:
        close = daily_fund_close[fund]
        ret = close.pct_change()
        downside = ret.where(ret < 0.0, 0.0)
        rel_ret = ret - vn_daily_ret

        frame = pd.DataFrame(
            {
                "date": close.index,
                "fund": fund,
                "daily_ret_20d": close.pct_change(20),
                "daily_ret_60d": close.pct_change(60),
                "daily_ret_120d": close.pct_change(120),
                "daily_vol_20d": ret.rolling(20).std() * np.sqrt(21.0),
                "daily_vol_60d": ret.rolling(60).std() * np.sqrt(21.0),
                "daily_downside_vol_60d": downside.rolling(60).std() * np.sqrt(21.0),
                "daily_max_drawdown_60d": _rolling_max_drawdown(close, 60),
                "daily_rel_vn_20d": close.pct_change(20) - vn_daily_close.pct_change(20),
                "daily_rel_vn_60d": close.pct_change(60) - vn_daily_close.pct_change(60),
                "daily_beta_60d": ret.rolling(60).cov(vn_daily_ret) / vn_daily_ret.rolling(60).var(),
                "daily_information_ratio_60d": _safe_divide(
                    rel_ret.rolling(60).mean(),
                    rel_ret.rolling(60).std(),
                ),
            }
        )
        monthly_snapshot = frame.resample("ME", on="date").last().reset_index()
        monthly_snapshot["date"] = pd.to_datetime(monthly_snapshot["date"])
        panel_frames.append(monthly_snapshot)

    if not panel_frames:
        return pd.DataFrame(columns=["date", "fund"])

    daily_features = pd.concat(panel_frames, ignore_index=True)
    daily_features = daily_features[daily_features["date"].isin(pd.Index(monthly_index))]
    return daily_features


def build_panel(
    monthly_close: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    daily_features: pd.DataFrame,
    config: ResearchConfig,
    fee_schedule: FeeSchedule,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    vn_col = config.vnindex_symbol
    fund_columns = [col for col in monthly_close.columns if col != vn_col]
    target_horizon = config.target_horizon_months
    horizon_deposit_return = (1.0 + config.monthly_deposit_rate) ** target_horizon - 1.0
    panel_frames: list[pd.DataFrame] = []

    for fund in fund_columns:
        close = monthly_close[fund]
        ret = monthly_returns[fund]
        vn_close = monthly_close[vn_col]
        vn_ret = monthly_returns[vn_col]
        deposit = monthly_returns["deposit_return"]
        excess_vn = ret - vn_ret
        downside = ret.where(ret < 0.0, 0.0)
        forward_return = close.shift(-target_horizon) / close - 1.0
        forward_vnindex_return = vn_close.shift(-target_horizon) / vn_close - 1.0
        regime_lookback = config.regime_lookback_months
        frame = pd.DataFrame(
            {
                "date": monthly_close.index,
                "fund": fund,
                "close": close,
                "ret_1m": ret,
                "ret_3m": close.pct_change(3),
                "ret_6m": close.pct_change(6),
                "ret_12m": close.pct_change(12),
                "price_vs_ma_3m": close / close.rolling(3).mean() - 1.0,
                "price_vs_ma_6m": close / close.rolling(6).mean() - 1.0,
                "price_vs_ma_12m": close / close.rolling(12).mean() - 1.0,
                "vol_3m": ret.rolling(3).std(),
                "vol_6m": ret.rolling(6).std(),
                "vol_12m": ret.rolling(12).std(),
                "downside_vol_6m": downside.rolling(6).std(),
                "downside_vol_12m": downside.rolling(12).std(),
                "max_drawdown_6m": _rolling_max_drawdown(close, 6),
                "max_drawdown_12m": _rolling_max_drawdown(close, 12),
                "fund_minus_vnindex_1m": excess_vn,
                "fund_minus_vnindex_3m": excess_vn.rolling(3).mean(),
                "fund_minus_vnindex_6m": excess_vn.rolling(6).mean(),
                "tracking_error_12m": excess_vn.rolling(12).std(),
                "correlation_with_vnindex_12m": ret.rolling(12).corr(vn_ret),
                "fund_beta_to_vnindex_12m": ret.rolling(12).cov(vn_ret)
                / vn_ret.rolling(12).var(),
                "return_over_deposit_3m": close.pct_change(3) - (3 * config.monthly_deposit_rate),
                "return_over_deposit_6m": close.pct_change(6) - (6 * config.monthly_deposit_rate),
                "return_over_deposit_12m": close.pct_change(12) - (12 * config.monthly_deposit_rate),
                "vnindex_return": vn_ret,
                "vnindex_ret_3m": vn_close.pct_change(3),
                "vnindex_ret_6m": vn_close.pct_change(6),
                "vnindex_ret_12m": vn_close.pct_change(12),
                "vnindex_price_vs_ma_6m": vn_close / vn_close.rolling(regime_lookback).mean() - 1.0,
                "deposit_return": deposit,
            }
        )

        frame["sharpe_6m"] = _safe_divide(
            (ret - deposit).rolling(6).mean(),
            frame["vol_6m"],
        )
        frame["sharpe_12m"] = _safe_divide(
            (ret - deposit).rolling(12).mean(),
            frame["vol_12m"],
        )
        frame["sortino_6m"] = _safe_divide(
            (ret - deposit).rolling(6).mean(),
            frame["downside_vol_6m"],
        )
        frame["sortino_12m"] = _safe_divide(
            (ret - deposit).rolling(12).mean(),
            frame["downside_vol_12m"],
        )
        frame["calmar_12m"] = _safe_divide(frame["ret_12m"], frame["max_drawdown_12m"].abs())
        frame["information_ratio_12m"] = _safe_divide(
            excess_vn.rolling(12).mean(),
            frame["tracking_error_12m"],
        )
        frame["buy_fee"] = fee_schedule.buy_fee.get(_normalize_symbol(fund), config.buy_fee)
        frame["sell_fee"] = get_sell_fee_for_holding(
            fee_schedule,
            fund,
            config.rebalance_interval_months,
            config.sell_fee,
        )
        frame["next_month_return"] = forward_return
        frame["next_month_vnindex_return"] = forward_vnindex_return
        frame["next_month_net_return_after_buy"] = (
            frame["next_month_return"] - frame["buy_fee"] - frame["sell_fee"]
        )
        frame["next_month_excess_return_over_deposit"] = (
            frame["next_month_net_return_after_buy"] - horizon_deposit_return
        )
        frame["next_month_alpha_vs_vnindex"] = (
            frame["next_month_net_return_after_buy"] - frame["next_month_vnindex_return"]
        )
        frame["market_regime_positive"] = (
            (frame["vnindex_ret_6m"] > 0.0) & (frame["vnindex_price_vs_ma_6m"] > 0.0)
        ).astype(int)
        panel_frames.append(frame)

    panel = pd.concat(panel_frames, ignore_index=True)
    panel.sort_values(["date", "fund"], inplace=True)
    if config.use_daily_derived_features and not daily_features.empty:
        panel = panel.merge(daily_features, on=["date", "fund"], how="left")

    rank_features = [
        "ret_3m",
        "ret_6m",
        "sharpe_6m",
        "sortino_6m",
        "max_drawdown_12m",
        "information_ratio_12m",
    ]
    ascending_map = {
        "ret_3m": False,
        "ret_6m": False,
        "sharpe_6m": False,
        "sortino_6m": False,
        "max_drawdown_12m": True,
        "information_ratio_12m": False,
    }
    for feature in rank_features:
        panel[f"rank_{feature}"] = panel.groupby("date")[feature].rank(
            ascending=ascending_map[feature],
            method="dense",
        )

    panel["target_deposit"] = (
        panel["next_month_net_return_after_buy"] > horizon_deposit_return
    ).astype(float)
    panel["target_vnindex"] = (
        panel["next_month_net_return_after_buy"] > panel["next_month_vnindex_return"]
    ).astype(float)
    panel["target_dual"] = (
        panel["next_month_net_return_after_buy"]
        > np.maximum(horizon_deposit_return, panel["next_month_vnindex_return"])
    ).astype(float)

    feature_columns = [
        "date",
        "fund",
        "close",
        "ret_1m",
        "ret_3m",
        "ret_6m",
        "ret_12m",
        "price_vs_ma_3m",
        "price_vs_ma_6m",
        "price_vs_ma_12m",
        "vol_3m",
        "vol_6m",
        "vol_12m",
        "downside_vol_6m",
        "downside_vol_12m",
        "max_drawdown_6m",
        "max_drawdown_12m",
        "sharpe_6m",
        "sharpe_12m",
        "sortino_6m",
        "sortino_12m",
        "calmar_12m",
        "return_over_deposit_3m",
        "return_over_deposit_6m",
        "return_over_deposit_12m",
        "fund_minus_vnindex_1m",
        "fund_minus_vnindex_3m",
        "fund_minus_vnindex_6m",
        "vnindex_ret_3m",
        "vnindex_ret_6m",
        "vnindex_ret_12m",
        "vnindex_price_vs_ma_6m",
        "market_regime_positive",
        "fund_beta_to_vnindex_12m",
        "tracking_error_12m",
        "information_ratio_12m",
        "correlation_with_vnindex_12m",
        "rank_ret_3m",
        "rank_ret_6m",
        "rank_sharpe_6m",
        "rank_sortino_6m",
        "rank_max_drawdown_12m",
        "rank_information_ratio_12m",
    ]
    if config.use_daily_derived_features:
        insert_at = feature_columns.index("vnindex_ret_3m")
        feature_columns[insert_at:insert_at] = [
            "daily_ret_20d",
            "daily_ret_60d",
            "daily_ret_120d",
            "daily_vol_20d",
            "daily_vol_60d",
            "daily_downside_vol_60d",
            "daily_max_drawdown_60d",
            "daily_rel_vn_20d",
            "daily_rel_vn_60d",
            "daily_beta_60d",
            "daily_information_ratio_60d",
        ]
    panel = panel.rename(
        columns={
            "rank_ret_3m": "rank_ret_3m",
            "rank_ret_6m": "rank_ret_6m",
            "rank_sharpe_6m": "rank_sharpe_6m",
            "rank_sortino_6m": "rank_sortino_6m",
            "rank_max_drawdown_12m": "rank_drawdown_12m",
            "rank_information_ratio_12m": "rank_information_ratio_12m",
        }
    )
    feature_columns[-2] = "rank_drawdown_12m"

    features_panel = panel[feature_columns].copy()
    targets_panel = panel[
        [
            "date",
            "fund",
            "next_month_return",
            "next_month_excess_return_over_deposit",
            "next_month_alpha_vs_vnindex",
            "target_deposit",
            "target_vnindex",
            "target_dual",
            "buy_fee",
            "sell_fee",
        ]
    ].copy()
    return features_panel, targets_panel


def _build_models(config: ResearchConfig) -> list[tuple[str, object]]:
    models: list[tuple[str, object]] = [
        (
            "logistic_regression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, random_state=config.random_state)),
                ]
            ),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=4,
                random_state=config.random_state,
            ),
        ),
        (
            "gradient_boosting",
            GradientBoostingClassifier(random_state=config.random_state),
        ),
    ]
    if LGBMClassifier is not None:
        models.append(
            (
                "lightgbm",
                LGBMClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    num_leaves=15,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=config.random_state,
                    verbose=-1,
                ),
            )
        )
    if XGBClassifier is not None:
        models.append(
            (
                "xgboost",
                XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=3,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    eval_metric="logloss",
                    random_state=config.random_state,
                ),
            )
        )
    return models


def _build_selected_models(config: ResearchConfig) -> list[tuple[str, object]]:
    models = _build_models(config)
    if config.use_model_ensemble:
        return models
    selected = [item for item in models if item[0] == config.selected_model_name]
    if not selected:
        raise RuntimeError(f"Selected model '{config.selected_model_name}' is not available.")
    return selected


def generate_predictions(
    features_panel: pd.DataFrame,
    targets_panel: pd.DataFrame,
    config: ResearchConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    merged = features_panel.merge(targets_panel, on=["date", "fund"], how="inner")
    feature_cols = _feature_columns(features_panel, config)
    merged = merged.dropna(subset=feature_cols + ["target_deposit", "target_vnindex", "next_month_return"])

    models = _build_selected_models(config)
    if merged.empty:
        raise RuntimeError("Merged feature-target panel is empty after dropping missing values.")
    test_cutoff = _align_timestamp(config.test_start, pd.DatetimeIndex(merged["date"]))
    test_dates = sorted(date for date in merged["date"].unique() if date >= test_cutoff)

    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []

    for date in test_dates:
        train = merged[merged["date"] < date].copy()
        test = merged[merged["date"] == date].copy()
        if train.empty or test.empty:
            continue
        if train["target_deposit"].nunique() < 2 or train["target_vnindex"].nunique() < 2:
            continue
        test = _score_prediction_frame(train, test, feature_cols, config, models)
        test["is_live"] = 0

        prediction_rows.extend(
            test[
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
                    "next_month_return",
                    "target_deposit",
                    "target_vnindex",
                    "is_live",
                ]
            ].to_dict("records")
        )

    predictions = pd.DataFrame(prediction_rows)
    if predictions.empty:
        raise RuntimeError(
            "Prediction stage produced no rows. Check whether the dataset has enough monthly history "
            f"before {config.test_start} and whether the targets contain both classes."
        )

    latest_backtest_date = predictions["date"].max()
    live_candidates = features_panel.dropna(subset=feature_cols).copy()
    live_dates = sorted(date for date in live_candidates["date"].unique() if date > latest_backtest_date)
    live_rows: list[dict[str, object]] = []

    for date in live_dates:
        train = merged[merged["date"] < date].copy()
        test = live_candidates[live_candidates["date"] == date].copy()
        if train.empty or test.empty:
            continue
        if train["target_deposit"].nunique() < 2 or train["target_vnindex"].nunique() < 2:
            continue

        scored = _score_prediction_frame(train, test, feature_cols, config, models)
        scored["is_live"] = 1
        live_rows.extend(
            scored[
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
                    "is_live",
                ]
            ].to_dict("records")
        )

    live_predictions = pd.DataFrame(live_rows)

    for model_name in ("ensemble",):
        model_pred = predictions["prob_beat_deposit"]
        actual = predictions["target_deposit"].astype(int)
        binary_pred = (model_pred >= 0.5).astype(int)
        metrics = {
            "model": model_name,
            "target": "target_deposit",
            "accuracy": accuracy_score(actual, binary_pred),
            "precision": precision_score(actual, binary_pred, zero_division=0),
            "recall": recall_score(actual, binary_pred, zero_division=0),
            "f1_score": f1_score(actual, binary_pred, zero_division=0),
            "roc_auc": roc_auc_score(actual, model_pred) if actual.nunique() > 1 else np.nan,
            "brier_score": brier_score_loss(actual, model_pred),
        }
        cm = confusion_matrix(actual, binary_pred, labels=[0, 1])
        metrics["confusion_matrix"] = json.dumps(cm.tolist())
        cal_y, cal_x = calibration_curve(actual, model_pred, n_bins=5, strategy="quantile")
        metrics["calibration_curve"] = json.dumps({"pred": cal_x.tolist(), "actual": cal_y.tolist()})
        top_hit = (
            predictions.groupby("date")
            .apply(
                lambda frame: int(
                    any(
                        fund in set(frame.nlargest(config.max_selected_funds, "next_month_return")["fund"])
                        for fund in frame.nlargest(config.max_selected_funds, "prob_beat_deposit")["fund"]
                    )
                )
            )
            .mean()
        )
        metrics["top_3_hit_rate"] = top_hit
        metric_rows.append(metrics)

    return predictions, pd.DataFrame(metric_rows), live_predictions


def run_baselines(
    features_panel: pd.DataFrame,
    targets_panel: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    config: ResearchConfig,
) -> pd.DataFrame:
    merged = features_panel.merge(targets_panel, on=["date", "fund"], how="inner")
    baselines = {
        "baseline_ret_3m": "ret_3m",
        "baseline_ret_6m": "ret_6m",
        "baseline_ret_12m": "ret_12m",
        "baseline_sharpe_6m": "sharpe_6m",
        "baseline_sortino_12m": "sortino_12m",
    }
    rows: list[dict[str, object]] = []
    for strategy_name, feature in baselines.items():
        for date, frame in merged.groupby("date"):
            selected = frame.nlargest(config.max_selected_funds, feature)
            if selected.empty:
                continue
            next_ret = selected["next_month_return"].mean()
            rows.append(
                {
                    "strategy": strategy_name,
                    "date": date,
                    "gross_return": next_ret,
                    "net_return": next_ret - config.buy_fee,
                    "deposit_return": config.monthly_deposit_rate,
                    "vnindex_return": monthly_returns.loc[date, config.vnindex_symbol]
                    if date in monthly_returns.index
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _equal_weight(selected_funds: list[str]) -> dict[str, float]:
    if not selected_funds:
        return {}
    weight = 1.0 / len(selected_funds)
    return {fund: weight for fund in selected_funds}


def _inverse_volatility_weight(
    history: pd.DataFrame,
    selected_funds: list[str],
) -> dict[str, float]:
    if history.empty:
        return _equal_weight(selected_funds)
    vol = history[selected_funds].std(ddof=0).replace(0.0, np.nan)
    inv_vol = (1.0 / vol).replace([np.inf, -np.inf], np.nan).dropna()
    if inv_vol.empty or inv_vol.sum() <= 0.0:
        return _equal_weight(selected_funds)
    weights = (inv_vol / inv_vol.sum()).to_dict()
    return {fund: float(weights.get(fund, 0.0)) for fund in selected_funds}


def _cluster_variance(cov: pd.DataFrame, cluster: list[str]) -> float:
    cluster_cov = cov.loc[cluster, cluster]
    diag = np.diag(cluster_cov.to_numpy())
    diag = np.where(diag <= 0.0, np.nan, diag)
    inv_diag = np.where(np.isnan(diag), 0.0, 1.0 / diag)
    if inv_diag.sum() <= 0.0:
        parity_weights = np.repeat(1.0 / len(cluster), len(cluster))
    else:
        parity_weights = inv_diag / inv_diag.sum()
    variance = float(parity_weights @ cluster_cov.to_numpy() @ parity_weights)
    return max(variance, 0.0)


def _hrp_weight(
    history: pd.DataFrame,
    selected_funds: list[str],
) -> dict[str, float]:
    if len(selected_funds) <= 2 or history.shape[0] < 4:
        return _inverse_volatility_weight(history, selected_funds)

    returns = history[selected_funds].dropna(how="all").copy()
    returns = returns.fillna(returns.mean()).fillna(0.0)
    if returns.shape[0] < 4:
        return _inverse_volatility_weight(history, selected_funds)

    cov = returns.cov()
    corr = returns.corr().clip(-1.0, 1.0).fillna(0.0)
    distance_values = np.sqrt(0.5 * (1.0 - corr.to_numpy(copy=True)))
    np.fill_diagonal(distance_values, 0.0)
    distance = pd.DataFrame(distance_values, index=corr.index, columns=corr.columns)

    try:
        condensed = squareform(distance.to_numpy(), checks=False)
        linkage_matrix = linkage(condensed, method="single")
        ordered = corr.index[leaves_list(linkage_matrix)].tolist()
    except Exception:
        return _inverse_volatility_weight(history, selected_funds)

    weights = pd.Series(1.0, index=ordered, dtype=float)
    clusters: list[list[str]] = [ordered]
    while clusters:
        cluster = clusters.pop(0)
        if len(cluster) <= 1:
            continue
        split = len(cluster) // 2
        left = cluster[:split]
        right = cluster[split:]
        left_var = _cluster_variance(cov, left)
        right_var = _cluster_variance(cov, right)
        if left_var + right_var <= 0.0:
            alpha = 0.5
        else:
            alpha = 1.0 - left_var / (left_var + right_var)
        weights[left] *= alpha
        weights[right] *= 1.0 - alpha
        clusters.extend([left, right])

    weights = weights / weights.sum()
    return {fund: float(weights.get(fund, 0.0)) for fund in selected_funds}


def compute_target_weights(
    selected_funds: list[str],
    monthly_returns: pd.DataFrame,
    date: pd.Timestamp,
    config: ResearchConfig,
) -> dict[str, float]:
    if not selected_funds:
        return {}
    if config.portfolio_weighting_method == "equal_weight":
        return _equal_weight(selected_funds)

    history = monthly_returns.loc[monthly_returns.index < date, selected_funds].tail(
        config.weight_lookback_months
    )
    if config.portfolio_weighting_method == "inverse_volatility":
        return _inverse_volatility_weight(history, selected_funds)
    if config.portfolio_weighting_method == "hrp":
        return _hrp_weight(history, selected_funds)
    raise ValueError(
        f"Unsupported portfolio_weighting_method: {config.portfolio_weighting_method}"
    )


def construct_portfolio(
    predictions: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    config: ResearchConfig,
    fee_schedule: FeeSchedule,
    min_holding_period: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions = predictions.sort_values(["date", "rank", "fund"]).copy()
    dates = sorted(predictions["date"].unique())
    slot_weight = 1.0 / config.max_selected_funds
    current_weights: dict[str, float] = {}
    holding_age: dict[str, int] = {}
    months_since_rebalance = config.rebalance_interval_months
    weight_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    result_rows: list[dict[str, object]] = []
    portfolio_value = 1.0

    for date in dates:
        frame = predictions[predictions["date"] == date].copy()
        do_rebalance = months_since_rebalance >= config.rebalance_interval_months
        forced_full_refresh = do_rebalance and config.force_full_liquidation_on_rebalance
        if do_rebalance:
            ranked = frame.sort_values(["rank", "confidence_score"], ascending=[True, False])
            row_lookup = frame.set_index("fund")

            if forced_full_refresh:
                next_holdings = ranked["fund"].tolist()[: config.max_selected_funds]
            else:
                locked_holdings: list[str] = []
                retainable_holdings: list[str] = []
                for fund in current_weights:
                    if fund not in row_lookup.index:
                        continue
                    age = holding_age.get(fund, 0)
                    current_rank = int(row_lookup.at[fund, "rank"])
                    if age < min_holding_period:
                        locked_holdings.append(fund)
                    elif current_rank <= config.hold_rank_threshold:
                        retainable_holdings.append(fund)

                next_holdings: list[str] = []
                for fund in locked_holdings + retainable_holdings:
                    if fund not in next_holdings and len(next_holdings) < config.max_selected_funds:
                        next_holdings.append(fund)

                if len(next_holdings) < config.max_selected_funds:
                    for fund in ranked["fund"]:
                        if fund not in next_holdings:
                            next_holdings.append(fund)
                        if len(next_holdings) >= config.max_selected_funds:
                            break
                else:
                    # Only replace the weakest retainable incumbent if the challenger is meaningfully better.
                    challenger_pool = [
                        fund for fund in ranked["fund"].tolist() if fund not in next_holdings
                    ]
                    retained_candidates = [
                        fund for fund in next_holdings if fund not in locked_holdings
                    ]
                    if challenger_pool and retained_candidates:
                        worst_retained = max(
                            retained_candidates,
                            key=lambda fund: float(row_lookup.at[fund, "rank"]),
                        )
                        challenger = challenger_pool[0]
                        incumbent_score = float(row_lookup.at[worst_retained, "final_score"])
                        challenger_score = float(row_lookup.at[challenger, "final_score"])
                        incumbent_rank = int(row_lookup.at[worst_retained, "rank"])
                        if (
                            incumbent_rank > config.max_selected_funds
                            and challenger_score >= incumbent_score + config.replacement_score_margin
                        ):
                            next_holdings = [fund for fund in next_holdings if fund != worst_retained]
                            next_holdings.append(challenger)

            selected_funds = next_holdings[: config.max_selected_funds]
            new_weights = compute_target_weights(
                selected_funds,
                monthly_returns,
                date,
                config,
            )
            months_since_rebalance = 0
        else:
            new_weights = current_weights.copy()

        buy_turnover = 0.0
        sell_turnover = 0.0
        all_funds = sorted(set(current_weights) | set(new_weights))
        for fund in all_funds:
            old_weight = current_weights.get(fund, 0.0)
            new_weight = new_weights.get(fund, 0.0)
            if forced_full_refresh:
                buy = new_weight
                sell = old_weight
            else:
                buy = max(new_weight - old_weight, 0.0)
                sell = max(old_weight - new_weight, 0.0)
            fund_key = _normalize_symbol(fund)
            fund_buy_fee = fee_schedule.buy_fee.get(fund_key, config.buy_fee)
            fund_sell_fee = get_sell_fee_for_holding(
                fee_schedule,
                fund,
                holding_age.get(fund, 0),
                config.sell_fee,
            )
            buy_turnover += buy
            sell_turnover += sell
            if buy > 0.0 or sell > 0.0:
                trade_rows.append(
                    {
                        "date": date,
                        "fund": fund,
                        "old_weight": old_weight,
                        "new_weight": new_weight,
                        "buy_turnover": buy,
                        "sell_turnover": sell,
                        "buy_cost": buy * fund_buy_fee,
                        "sell_cost": sell * fund_sell_fee,
                        "total_cost": buy * fund_buy_fee + sell * fund_sell_fee,
                    }
                )

        gross_return = sum(
            weight * float(monthly_returns.loc[date, fund])
            for fund, weight in new_weights.items()
            if date in monthly_returns.index and fund in monthly_returns.columns
        )
        deposit_return = config.monthly_deposit_rate
        transaction_cost = sum(
            row["total_cost"] for row in trade_rows if row["date"] == date
        )
        net_return = gross_return - transaction_cost
        portfolio_value *= 1.0 + net_return
        vnindex_return = (
            float(monthly_returns.loc[date, config.vnindex_symbol])
            if date in monthly_returns.index and config.vnindex_symbol in monthly_returns.columns
            else np.nan
        )

        result_rows.append(
            {
                "date": date,
                "gross_return": gross_return,
                "transaction_cost": transaction_cost,
                "net_return": net_return,
                "deposit_return": deposit_return,
                "vnindex_return": vnindex_return,
                "beat_deposit": int(net_return > deposit_return),
                "beat_vnindex": int(net_return > vnindex_return) if pd.notna(vnindex_return) else np.nan,
                "beat_dual": int(net_return > max(deposit_return, vnindex_return))
                if pd.notna(vnindex_return)
                else np.nan,
                "portfolio_value": portfolio_value,
            }
        )

        for fund, weight in new_weights.items():
            weight_rows.append({"date": date, "fund": fund, "weight": weight, "is_deposit": 0})

        updated_holding_age: dict[str, int] = {}
        for fund in new_weights:
            if forced_full_refresh:
                updated_holding_age[fund] = 1
            elif fund in current_weights:
                updated_holding_age[fund] = holding_age.get(fund, 0) + 1
            else:
                updated_holding_age[fund] = 1
        current_weights = new_weights
        holding_age = updated_holding_age
        months_since_rebalance += 1

    return pd.DataFrame(weight_rows), pd.DataFrame(trade_rows), pd.DataFrame(result_rows)


def summarize_performance(
    backtest_results: pd.DataFrame,
    monthly_trades: pd.DataFrame,
    predictions: pd.DataFrame,
    min_holding_period: int,
) -> pd.DataFrame:
    returns = backtest_results["net_return"].fillna(0.0)
    if returns.empty:
        return pd.DataFrame()

    cumulative_return = (1.0 + returns).prod() - 1.0
    annualized_return = (1.0 + cumulative_return) ** (12.0 / max(len(returns), 1)) - 1.0
    annualized_volatility = returns.std(ddof=0) * np.sqrt(12.0)
    downside = returns.where(returns < 0.0, 0.0)
    sortino = returns.mean() / downside.std(ddof=0) * np.sqrt(12.0) if downside.std(ddof=0) else np.nan
    rolling_peak = backtest_results["portfolio_value"].cummax()
    drawdown = backtest_results["portfolio_value"] / rolling_peak - 1.0
    max_drawdown = drawdown.min()
    sharpe = returns.mean() / returns.std(ddof=0) * np.sqrt(12.0) if returns.std(ddof=0) else np.nan
    calmar = annualized_return / abs(max_drawdown) if max_drawdown else np.nan

    return pd.DataFrame(
        [
            {
                "strategy": f"ml_strategy_holding_{min_holding_period}m",
                "cumulative_return": cumulative_return,
                "annualized_return": annualized_return,
                "annualized_volatility": annualized_volatility,
                "sharpe_ratio": sharpe,
                "sortino_ratio": sortino,
                "max_drawdown": max_drawdown,
                "calmar_ratio": calmar,
                "monthly_win_rate": (returns > 0.0).mean(),
                "pct_months_beating_deposit": backtest_results["beat_deposit"].mean(),
                "pct_months_beating_vnindex": backtest_results["beat_vnindex"].mean(),
                "pct_months_beating_both": backtest_results["beat_dual"].mean(),
                "average_turnover": monthly_trades.groupby("date")["buy_turnover"].sum().mean()
                + monthly_trades.groupby("date")["sell_turnover"].sum().mean(),
                "total_transaction_cost": backtest_results["transaction_cost"].sum(),
                "net_return_after_costs": cumulative_return,
                "worst_monthly_return": returns.min(),
                "best_monthly_return": returns.max(),
                "avg_selected_funds": predictions.groupby("date")["selected_flag"].sum().mean(),
            }
        ]
    )


def save_outputs(
    artifacts: PipelineArtifacts,
    config: ResearchConfig,
) -> None:
    config.ensure_directories()
    artifacts.processed_monthly_close.to_csv(config.outputs_dir / "processed_monthly_close.csv")
    artifacts.processed_monthly_returns.to_csv(config.outputs_dir / "processed_monthly_returns.csv")
    artifacts.features_panel.to_csv(config.outputs_dir / "features_panel.csv", index=False)
    artifacts.targets_panel.to_csv(config.outputs_dir / "targets_panel.csv", index=False)
    artifacts.model_predictions.to_csv(config.outputs_dir / "model_predictions.csv", index=False)
    artifacts.monthly_portfolio_weights.to_csv(
        config.outputs_dir / "monthly_portfolio_weights.csv",
        index=False,
    )
    artifacts.latest_live_portfolio_weights.to_csv(
        config.outputs_dir / "latest_live_portfolio_weights.csv",
        index=False,
    )
    artifacts.current_portfolio_weights.to_csv(
        config.outputs_dir / "current_portfolio_weights.csv",
        index=False,
    )
    artifacts.monthly_trades.to_csv(config.outputs_dir / "monthly_trades.csv", index=False)
    artifacts.backtest_results.to_csv(config.outputs_dir / "backtest_results.csv", index=False)
    artifacts.performance_summary.to_csv(config.outputs_dir / "performance_summary.csv", index=False)
    artifacts.model_evaluation_summary.to_csv(
        config.outputs_dir / "model_evaluation_summary.csv",
        index=False,
    )
    artifacts.data_quality_summary.to_csv(
        config.outputs_dir / "data_quality_summary.csv",
        index=False,
    )
    stale_root_outputs = [
        "processed_monthly_close.csv",
        "processed_monthly_returns.csv",
        "features_panel.csv",
        "targets_panel.csv",
        "model_predictions.csv",
        "monthly_portfolio_weights.csv",
        "latest_live_portfolio_weights.csv",
        "current_portfolio_weights.csv",
        "monthly_trades.csv",
        "backtest_results.csv",
        "performance_summary.csv",
        "model_evaluation_summary.csv",
        "data_quality_summary.csv",
    ]
    for filename in stale_root_outputs:
        path = config.project_root / filename
        if path.exists():
            path.unlink()


def create_charts(
    backtest_results: pd.DataFrame,
    monthly_trades: pd.DataFrame,
    monthly_weights: pd.DataFrame,
    predictions: pd.DataFrame,
    config: ResearchConfig,
) -> None:
    config.ensure_directories()
    charts_dir = config.charts_dir

    strategy_curve = backtest_results.set_index("date")["portfolio_value"]
    deposit_curve = (1.0 + backtest_results.set_index("date")["deposit_return"]).cumprod()
    vn_curve = (1.0 + backtest_results.set_index("date")["vnindex_return"]).cumprod()

    plt.figure(figsize=(12, 6))
    plt.plot(strategy_curve.index, strategy_curve.values, label="Strategy Net")
    plt.plot(deposit_curve.index, deposit_curve.values, label="Deposit")
    plt.plot(vn_curve.index, vn_curve.values, label="VNINDEX")
    plt.legend()
    plt.title("Cumulative Return: Strategy vs Deposit vs VNINDEX")
    plt.tight_layout()
    plt.savefig(charts_dir / "cumulative_return.png")
    plt.close()

    strategy_dd = strategy_curve / strategy_curve.cummax() - 1.0
    vn_dd = vn_curve / vn_curve.cummax() - 1.0
    plt.figure(figsize=(12, 6))
    plt.plot(strategy_dd.index, strategy_dd.values, label="Strategy Drawdown")
    plt.plot(vn_dd.index, vn_dd.values, label="VNINDEX Drawdown")
    plt.legend()
    plt.title("Drawdown Curve")
    plt.tight_layout()
    plt.savefig(charts_dir / "drawdown_curve.png")
    plt.close()

    series_map = {
        "monthly_net_return.png": backtest_results.set_index("date")["net_return"],
        "rolling_12m_return.png": backtest_results.set_index("date")["net_return"].rolling(12).sum(),
        "rolling_12m_volatility.png": backtest_results.set_index("date")["net_return"].rolling(12).std(),
        "turnover_over_time.png": monthly_trades.groupby("date")["buy_turnover"].sum()
        + monthly_trades.groupby("date")["sell_turnover"].sum(),
        "transaction_cost_over_time.png": monthly_trades.groupby("date")["total_cost"].sum(),
        "confidence_score_distribution.png": predictions["confidence_score"],
        "selected_funds_by_month.png": predictions.groupby("date")["selected_flag"].sum(),
    }
    for filename, series in series_map.items():
        plt.figure(figsize=(12, 5))
        if isinstance(series.index, pd.DatetimeIndex):
            plt.plot(series.index, series.values)
        else:
            plt.hist(series.dropna().values, bins=20)
        plt.title(filename.replace(".png", "").replace("_", " ").title())
        plt.tight_layout()
        plt.savefig(charts_dir / filename)
        plt.close()

    holdings_only = monthly_weights.loc[monthly_weights["is_deposit"] == 0].copy()
    if not holdings_only.empty:
        fund_names = sorted(holdings_only["fund"].unique())
        fund_to_y = {fund: idx for idx, fund in enumerate(fund_names)}
        x = holdings_only["date"]
        y = holdings_only["fund"].map(fund_to_y)
        sizes = holdings_only["weight"] * 900

        plt.figure(figsize=(12, 6))
        plt.scatter(x, y, s=sizes, alpha=0.75)
        plt.yticks(list(fund_to_y.values()), list(fund_to_y.keys()))
        plt.title("Fund Selection Timeline")
        plt.tight_layout()
        plt.savefig(charts_dir / "fund_selection_timeline.png")
        plt.close()

    stale_chart = charts_dir / "selected_funds_vs_deposit.png"
    if stale_chart.exists():
        stale_chart.unlink()


def write_report(
    artifacts: PipelineArtifacts,
    baseline_results: pd.DataFrame,
    config: ResearchConfig,
    holding_period: int,
) -> Path:
    performance = artifacts.performance_summary.iloc[0].to_dict() if not artifacts.performance_summary.empty else {}
    baseline_summary = (
        baseline_results.groupby("strategy")["net_return"].mean().sort_values(ascending=False).to_dict()
        if not baseline_results.empty
        else {}
    )
    selected_funds = (
        artifacts.monthly_portfolio_weights.loc[artifacts.monthly_portfolio_weights["is_deposit"] == 0, "fund"]
        .value_counts()
        .head(10)
        .to_dict()
    )
    current_portfolio = artifacts.current_portfolio_weights.copy()
    current_portfolio_text = "Unavailable"
    current_hold_start_text = "Unavailable"
    current_rebalance_text = "Unavailable"
    if not current_portfolio.empty:
        current_date = pd.to_datetime(current_portfolio["date"].iloc[0])
        current_funds = tuple(sorted(current_portfolio["fund"].astype(str).tolist()))
        current_portfolio_text = ", ".join(
            f"{row['fund']} ({row['weight']:.2%})"
            for _, row in current_portfolio.sort_values("fund").iterrows()
        )

        live_history = artifacts.latest_live_portfolio_weights.copy()
        hold_start = current_date
        if live_history.empty:
            live_history = artifacts.monthly_portfolio_weights.copy()
        if not live_history.empty:
            live_history["date"] = pd.to_datetime(live_history["date"])
            composition_by_date = []
            for date, frame in live_history.groupby("date"):
                funds = tuple(sorted(frame.loc[frame["is_deposit"] == 0, "fund"].astype(str).tolist()))
                composition_by_date.append((date, funds))
            composition_by_date.sort(key=lambda item: item[0])
            hold_start = current_date
            for date, funds in reversed(composition_by_date):
                if date > current_date:
                    continue
                if funds == current_funds:
                    hold_start = date
                else:
                    break
            current_hold_start_text = str(hold_start.date())
        next_rebalance = hold_start + pd.offsets.MonthEnd(config.rebalance_interval_months)
        current_rebalance_text = str(next_rebalance.date())

    report_path = config.outputs_dir / "research_report.md"
    lines = [
        "# Vietnamese Equity Fund Monthly Selection Research Report",
        "",
        "## Data Description",
        f"- Start date assumption: {config.start_date}",
        f"- Monthly deposit rate: {config.monthly_deposit_rate:.4%}",
        f"- Maximum selected funds: {config.max_selected_funds}",
        "",
        "## Methodology",
        "- Monthly last-observation close sampling from daily or irregular NAV data.",
        f"- Price-only feature set covering momentum, risk, risk-adjusted, VNINDEX-relative, and cross-sectional ranks.",
        f"- Expanding-window ML predictions using the selected classifier: {config.selected_model_name}.",
        f"- Forward training target aligned to a {config.target_horizon_months}-month holding horizon.",
        f"- Turnover-aware {config.portfolio_weighting_method} top-{config.max_selected_funds} fund portfolio without deposit fallback.",
        "",
        "## Model Comparison",
        f"- Evaluation summary rows: {len(artifacts.model_evaluation_summary)}",
        f"- Baseline mean net returns by strategy: {json.dumps(baseline_summary)}",
        "",
        "## Backtest Performance",
        f"- Annualized return: {performance.get('annualized_return', np.nan):.4%}",
        f"- Annualized volatility: {performance.get('annualized_volatility', np.nan):.4%}",
        f"- Sharpe ratio: {performance.get('sharpe_ratio', np.nan):.3f}",
        f"- Max drawdown: {performance.get('max_drawdown', np.nan):.4%}",
        f"- Total transaction cost: {performance.get('total_transaction_cost', np.nan):.4%}",
        "",
        "## Benchmarks",
        f"- Percentage of months beating deposit: {performance.get('pct_months_beating_deposit', np.nan):.2%}",
        f"- Percentage of months beating VNINDEX: {performance.get('pct_months_beating_vnindex', np.nan):.2%}",
        f"- Percentage of months beating both: {performance.get('pct_months_beating_both', np.nan):.2%}",
        "",
        "## Portfolio Behavior",
        f"- Minimum holding period tested in selected output: {holding_period} month(s)",
        f"- Average selected funds: {performance.get('avg_selected_funds', np.nan):.2f}",
        f"- Most frequently selected funds: {json.dumps(selected_funds)}",
        f"- Current live portfolio: {current_portfolio_text}",
        f"- Current portfolio composition started on: {current_hold_start_text}",
        f"- Next expected rebalance month-end: {current_rebalance_text}",
        "",
        "## Limitations",
        "- Results depend on QuestDB or equivalent raw file availability.",
        "- Sell-cost-aware targeting is approximated at training time; realized costs are applied in the backtest.",
        "- Small fund universe and monthly sample length can limit model stability.",
        "",
        "## Next Steps",
        "- Compare holding-period and confidence-threshold robustness grids.",
        "- Review months with heavy turnover and low confidence for rule tuning.",
        "- Validate whether VNINDEX symbol mapping matches your local market table.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_research(config: ResearchConfig) -> PipelineArtifacts:
    config.ensure_directories()
    funds, fund_prices, benchmark = load_raw_inputs(config)
    fee_schedule = load_fee_schedule(config)
    monthly_close, monthly_returns, data_quality_summary, daily_features = preprocess_to_monthly(
        funds,
        fund_prices,
        benchmark,
        config,
    )
    features_panel, targets_panel = build_panel(
        monthly_close,
        monthly_returns,
        daily_features,
        config,
        fee_schedule,
    )
    model_predictions, model_evaluation_summary, live_predictions = generate_predictions(
        features_panel,
        targets_panel,
        config,
    )
    baseline_results = run_baselines(features_panel, targets_panel, monthly_returns, config)

    best_summary = None
    best_weights = None
    best_trades = None
    best_backtest = None
    for holding_period in config.min_holding_periods:
        weights, trades, backtest = construct_portfolio(
            model_predictions,
            monthly_returns,
            config,
            fee_schedule,
            min_holding_period=holding_period,
        )
        summary = summarize_performance(backtest, trades, model_predictions, holding_period)
        if best_summary is None or (
            not summary.empty
            and summary["annualized_return"].iloc[0] > best_summary["annualized_return"].iloc[0]
        ):
            best_summary = summary
            best_weights = weights
            best_trades = trades
            best_backtest = backtest
            best_holding_period = holding_period

    if best_summary is None or best_weights is None or best_trades is None or best_backtest is None:
        raise RuntimeError("Backtest stage did not produce results.")

    all_predictions = model_predictions.copy()
    latest_live_portfolio_weights = pd.DataFrame(columns=["date", "fund", "weight", "is_deposit"])
    current_portfolio_weights = pd.DataFrame(columns=["date", "fund", "weight", "is_deposit"])
    if not live_predictions.empty:
        all_predictions = pd.concat([model_predictions, live_predictions], ignore_index=True, sort=False)
        all_predictions = all_predictions.sort_values(["date", "rank", "fund"]).reset_index(drop=True)
        extended_weights, _, _ = construct_portfolio(
            all_predictions,
            monthly_returns,
            config,
            fee_schedule,
            min_holding_period=best_holding_period,
        )
        live_dates = sorted(live_predictions["date"].unique())
        latest_live_portfolio_weights = extended_weights[extended_weights["date"].isin(live_dates)].copy()
        if live_dates:
            latest_date = max(live_dates)
            current_portfolio_weights = extended_weights[extended_weights["date"] == latest_date].copy()
        best_weights = extended_weights

    artifacts = PipelineArtifacts(
        processed_monthly_close=monthly_close,
        processed_monthly_returns=monthly_returns,
        features_panel=features_panel,
        targets_panel=targets_panel,
        model_predictions=all_predictions,
        monthly_portfolio_weights=best_weights,
        latest_live_portfolio_weights=latest_live_portfolio_weights,
        current_portfolio_weights=current_portfolio_weights,
        monthly_trades=best_trades,
        backtest_results=best_backtest,
        performance_summary=best_summary,
        model_evaluation_summary=model_evaluation_summary,
        data_quality_summary=data_quality_summary,
        research_report_path=config.outputs_dir / "research_report.md",
    )
    save_outputs(artifacts, config)
    create_charts(best_backtest, best_trades, best_weights, model_predictions, config)
    artifacts.research_report_path = write_report(
        artifacts,
        baseline_results,
        config,
        best_holding_period,
    )
    return artifacts
