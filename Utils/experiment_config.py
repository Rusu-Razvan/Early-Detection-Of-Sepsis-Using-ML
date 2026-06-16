from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence


@dataclass(frozen=True)
class ModelSelection:
    random_forest: bool = False
    xgboost: bool = False
    unet_end_to_end: bool = True
    unet_embeddings_random_forest: bool = True
    unet_embeddings_xgboost: bool = True


@dataclass(frozen=True)
class DataSettings:
    window_size: int = 22
    prediction_horizon: int = 18
    force_recompute_tabular_data: bool = False
    force_recompute_sequence_data: bool = False
    force_recompute_sequence_scaler: bool = False


@dataclass(frozen=True)
class RandomForestSettings:
    n_estimators: int = 500
    max_depth: int = 34
    class_weight: str = "balanced_subsample"
    min_samples_split: int = 5
    min_samples_leaf: int = 22
    bootstrap: bool = True
    criterion: str = "entropy"
    max_features: str = "log2"
    random_state: int = 42
    hyperparameter_tuning: bool = False


@dataclass(frozen=True)
class XGBoostSettings:
    random_state: int = 42
    n_estimators: int = 487
    max_depth: int = 3
    learning_rate: float = 0.026
    min_child_weight: int = 7
    subsample: float = 0.77
    colsample_bytree: float = 0.67
    hyperparameter_tuning: bool = False


@dataclass(frozen=True)
class UNetSettings:
    base_channels: int = 64
    channel_multipliers: Sequence[int] = (1, 2, 4)
    kernel_size: int = 3
    dropout: float = 0.15
    embedding_dim: int = 128
    batch_size: int = 512
    max_epochs: int = 30
    patience: int = 6
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "auto"
    use_mixed_precision: bool = True
    max_batches_per_epoch: Optional[int] = None
    train_from_scratch: bool = True
    checkpoint_name: str = "unet_end_to_end.pt"


@dataclass(frozen=True)
class EvaluationSettings:
    show_window_level: bool = True
    show_patient_level: bool = True
    show_brier_score: bool = True
    show_ece: bool = True
    ece_bins: int = 15
    save_reliability_plots: bool = True
    compute_bootstrap_ci: bool = True
    bootstrap_metrics: Sequence[str] = ("auroc", "auprc", "brier", "ece")
    n_bootstrap: int = 1000
    confidence_level: float = 0.95
    bootstrap_random_state: int = 42
    compute_physionet_utility: bool = True
    calibration_method: Optional[str] = "isotonic"
    consecutive_windows: int = 3
    target_recall: float = 0.80
    run_delong_pairs: Sequence[tuple[str, str]] = ()


@dataclass(frozen=True)
class SHAPSettings:
    enabled_for: Sequence[str] = ()
    rebuild: bool = False
    version: Optional[str] = None
    top_n_features: int = 20
    max_explain_samples: Optional[int] = 1000
    beeswarm_clip_percentiles: tuple[float, float] = (5.0, 95.0)


@dataclass(frozen=True)
class ExperimentConfig:
    models: ModelSelection = field(default_factory=ModelSelection)
    data: DataSettings = field(default_factory=DataSettings)
    random_forest: RandomForestSettings = field(default_factory=RandomForestSettings)
    xgboost: XGBoostSettings = field(default_factory=XGBoostSettings)
    unet: UNetSettings = field(default_factory=UNetSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    shap: SHAPSettings = field(default_factory=SHAPSettings)
