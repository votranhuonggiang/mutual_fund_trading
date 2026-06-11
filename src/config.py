from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class ResearchConfig:
    project_root: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = field(init=False)
    raw_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    outputs_dir: Path = field(init=False)
    charts_dir: Path = field(init=False)
    tables_dir: Path = field(init=False)

    start_date: str = "2016-01-01"
    deposit_rate_annual: float = 0.07
    buy_fee: float = 0.005
    sell_fee: float = 0.020
    max_selected_funds: int = 2
    confidence_threshold: float = 0.60
    hold_rank_threshold: int = 5
    min_holding_periods: tuple[int, ...] = (4,)
    rebalance_interval_months: int = 4
    target_horizon_months: int = 4
    replacement_score_margin: float = 0.10
    force_full_liquidation_on_rebalance: bool = False
    selected_model_name: str = "gradient_boosting"
    use_model_ensemble: bool = False
    portfolio_weighting_method: str = "equal_weight"
    weight_lookback_months: int = 12
    expected_return_score_weight: float = 0.0
    prob_deposit_score_weight: float = 0.50
    prob_vnindex_score_weight: float = 0.35
    prob_dual_score_weight: float = 0.0
    agreement_score_weight: float = 0.15
    confidence_aux_mode: str = "agreement"
    volatility_penalty_weight: float = 0.10
    drawdown_penalty_weight: float = 0.05
    use_regime_overlay: bool = False
    regime_lookback_months: int = 6
    use_daily_derived_features: bool = False
    selection_sizes: tuple[int, ...] = (1, 2, 3, 5)
    confidence_thresholds: tuple[float, ...] = (0.55, 0.60, 0.65, 0.70)
    strict_missing_ratio: float = 0.20
    short_fill_limit: int = 5
    min_history_months: int = 18
    vnindex_symbol: str = "VNINDEX"
    test_start: str = "2023-01-31"
    random_state: int = 42
    fee_file_name: str = "fee_funds.csv"

    def __post_init__(self) -> None:
        self.data_dir = self.project_root / "data"
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.outputs_dir = self.project_root / "outputs"
        self.charts_dir = self.outputs_dir / "charts"
        self.tables_dir = self.outputs_dir / "tables"

    @property
    def monthly_deposit_rate(self) -> float:
        return (1.0 + self.deposit_rate_annual) ** (1.0 / 12.0) - 1.0

    def ensure_directories(self) -> None:
        for path in (
            self.raw_dir,
            self.processed_dir,
            self.outputs_dir,
            self.charts_dir,
            self.tables_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
