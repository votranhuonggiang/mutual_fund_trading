from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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


@dataclass(slots=True)
class SequenceRecord:
    date: pd.Timestamp
    fund: str
    x: np.ndarray
    vol_6m: float
    vol_12m: float
    max_drawdown_12m: float
    target_deposit: int
    target_vnindex: int


class SmallCNN(nn.Module):
    def __init__(self, channels: int, seq_len: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_sequence_records(
    features_panel: pd.DataFrame,
    targets_panel: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    config: ResearchConfig,
    lookback: int = 12,
) -> list[SequenceRecord]:
    merged = features_panel.merge(targets_panel, on=["date", "fund"], how="inner")
    merged = merged.dropna(
        subset=[
            "vol_6m",
            "vol_12m",
            "max_drawdown_12m",
            "target_deposit",
            "target_vnindex",
        ]
    ).copy()
    merged["date"] = pd.to_datetime(merged["date"])

    vn = config.vnindex_symbol
    idx_lookup = {ts: idx for idx, ts in enumerate(monthly_returns.index)}
    records: list[SequenceRecord] = []
    for row in merged.itertuples(index=False):
        if row.fund not in monthly_returns.columns or row.date not in idx_lookup:
            continue
        end_idx = idx_lookup[row.date]
        start_idx = end_idx - lookback + 1
        if start_idx < 0:
            continue
        fund_window = monthly_returns[row.fund].iloc[start_idx : end_idx + 1]
        vn_window = monthly_returns[vn].iloc[start_idx : end_idx + 1]
        deposit_window = monthly_returns["deposit_return"].iloc[start_idx : end_idx + 1]
        if fund_window.isna().any() or vn_window.isna().any() or deposit_window.isna().any():
            continue
        x = np.stack(
            [
                fund_window.to_numpy(dtype=np.float32),
                vn_window.to_numpy(dtype=np.float32),
                (fund_window - vn_window).to_numpy(dtype=np.float32),
                (fund_window - deposit_window).to_numpy(dtype=np.float32),
            ],
            axis=0,
        )
        records.append(
            SequenceRecord(
                date=row.date,
                fund=row.fund,
                x=x,
                vol_6m=float(row.vol_6m),
                vol_12m=float(row.vol_12m),
                max_drawdown_12m=float(row.max_drawdown_12m),
                target_deposit=int(row.target_deposit),
                target_vnindex=int(row.target_vnindex),
            )
        )
    return records


def standardize(train_x: np.ndarray, test_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train_x.mean(axis=(0, 2), keepdims=True)
    std = train_x.std(axis=(0, 2), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (train_x - mean) / std, (test_x - mean) / std


def fit_model(
    train_x: np.ndarray,
    train_y_dep: np.ndarray,
    train_y_vn: np.ndarray,
    seed: int,
    epochs: int = 20,
    batch_size: int = 64,
) -> SmallCNN:
    set_seed(seed)
    model = SmallCNN(channels=train_x.shape[1], seq_len=train_x.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()

    split = max(int(len(train_x) * 0.8), 1)
    x_fit = train_x[:split]
    y_fit = np.stack([train_y_dep[:split], train_y_vn[:split]], axis=1).astype(np.float32)
    x_val = train_x[split:] if split < len(train_x) else train_x[:1]
    y_val = (
        np.stack([train_y_dep[split:], train_y_vn[split:]], axis=1).astype(np.float32)
        if split < len(train_x)
        else y_fit[:1]
    )

    train_ds = TensorDataset(torch.tensor(x_fit), torch.tensor(y_fit))
    train_loader = DataLoader(train_ds, batch_size=min(batch_size, len(train_ds)), shuffle=True)
    x_val_t = torch.tensor(x_val)
    y_val_t = torch.tensor(y_val)

    best_state = None
    best_val = float("inf")
    patience = 4
    patience_left = patience
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_val_t), y_val_t).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_left = patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def run_experiment(config: ResearchConfig, lookback: int = 12) -> tuple[pd.DataFrame, pd.DataFrame]:
    funds, fund_prices, benchmark = load_raw_inputs(config)
    fee_schedule = load_fee_schedule(config)
    monthly_close, monthly_returns, _ = preprocess_to_monthly(funds, fund_prices, benchmark, config)
    features_panel, targets_panel = build_panel(monthly_close, monthly_returns, config, fee_schedule)
    records = build_sequence_records(features_panel, targets_panel, monthly_returns, config, lookback=lookback)
    if not records:
        raise RuntimeError("No sequence records were created for the CNN experiment.")

    test_cutoff = pd.Timestamp(config.test_start)
    if isinstance(monthly_returns.index, pd.DatetimeIndex) and monthly_returns.index.tz is not None:
        test_cutoff = test_cutoff.tz_localize(monthly_returns.index.tz)
    test_dates = sorted({r.date for r in records if r.date >= test_cutoff})

    prediction_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    for date in test_dates:
        train_records = [r for r in records if r.date < date]
        test_records = [r for r in records if r.date == date]
        if not train_records or not test_records:
            continue
        y_dep = np.array([r.target_deposit for r in train_records], dtype=np.float32)
        y_vn = np.array([r.target_vnindex for r in train_records], dtype=np.float32)
        if len(np.unique(y_dep)) < 2 or len(np.unique(y_vn)) < 2:
            continue
        train_x = np.stack([r.x for r in train_records]).astype(np.float32)
        test_x = np.stack([r.x for r in test_records]).astype(np.float32)
        train_x, test_x = standardize(train_x, test_x)

        model = fit_model(train_x, y_dep, y_vn, seed=config.random_state)
        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(torch.tensor(test_x))).numpy()

        frame_rows = []
        for rec, prob in zip(test_records, probs):
            frame_rows.append(
                {
                    "date": rec.date,
                    "fund": rec.fund,
                    "expected_return": 0.0,
                    "expected_excess_return_over_deposit": 0.0,
                    "prob_beat_deposit": float(prob[0]),
                    "prob_beat_vnindex": float(prob[1]),
                    "prob_beat_dual": float(min(prob[0], prob[1])),
                    "model_agreement_score": 1.0,
                    "vol_6m": rec.vol_6m,
                    "vol_12m": rec.vol_12m,
                    "max_drawdown_12m": rec.max_drawdown_12m,
                    "target_deposit": rec.target_deposit,
                    "target_vnindex": rec.target_vnindex,
                }
            )
        frame = pd.DataFrame(frame_rows)
        frame["confidence_score"] = (
            0.40 * frame["prob_beat_deposit"]
            + 0.30 * frame["prob_beat_vnindex"]
            + 0.30 * frame["prob_beat_dual"]
        )
        frame["volatility_penalty"] = frame["vol_6m"].fillna(frame["vol_12m"]).rank(pct=True)
        frame["drawdown_penalty"] = frame["max_drawdown_12m"].abs().rank(pct=True)
        frame["final_score"] = (
            0.35 * frame["prob_beat_deposit"]
            + 0.35 * frame["prob_beat_vnindex"]
            + 0.20 * frame["prob_beat_dual"]
            - 0.07 * frame["volatility_penalty"]
            - 0.03 * frame["drawdown_penalty"]
        )
        frame["rank"] = frame["final_score"].rank(ascending=False, method="dense")
        frame["selected_flag"] = (frame["rank"] <= config.max_selected_funds).astype(int)
        prediction_rows.extend(
            frame[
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
            ].to_dict(orient="records")
        )
        metric_rows.append(
            {
                "date": date,
                "accuracy_deposit": float(
                    ((frame["prob_beat_deposit"] >= 0.5).astype(int) == frame["target_deposit"]).mean()
                ),
                "accuracy_vnindex": float(
                    ((frame["prob_beat_vnindex"] >= 0.5).astype(int) == frame["target_vnindex"]).mean()
                ),
            }
        )

    predictions = pd.DataFrame(prediction_rows).sort_values(["date", "rank", "fund"])
    metrics = pd.DataFrame(metric_rows)
    weights, trades, backtest = construct_portfolio(
        predictions,
        monthly_returns,
        config,
        fee_schedule,
        min_holding_period=min(config.min_holding_periods),
    )
    performance = summarize_performance(backtest, trades, predictions, min(config.min_holding_periods))
    return performance, backtest


def main() -> None:
    config = ResearchConfig()
    performance, backtest = run_experiment(config)
    output_dir = PROJECT_ROOT / "outputs" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    performance_path = output_dir / "stage3_cnn_performance.csv"
    backtest_path = output_dir / "stage3_cnn_backtest.csv"
    performance.to_csv(performance_path, index=False)
    backtest.to_csv(backtest_path, index=False)
    print("Saved Stage 3 CNN performance to outputs/tables/stage3_cnn_performance.csv")
    print("Saved Stage 3 CNN backtest to outputs/tables/stage3_cnn_backtest.csv")
    print(performance.to_string(index=False))


if __name__ == "__main__":
    main()
