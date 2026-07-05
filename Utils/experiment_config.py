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
    include_missingness_indicators: bool = True
    window_mode: str = "fixed"
    min_history_hours: int = 6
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
    use_pos_weight: bool = True
    pos_weight_strategy: str = "sqrt"
    max_pos_weight: float = 10.0
    sampling_strategy: str = "balanced"
    max_windows_per_patient_per_epoch: Optional[int] = None
    train_window_stride: int = 1
    input_mask_probability: float = 0.0
    input_noise_std: float = 0.0
    loss_type: str = "bce"
    focal_gamma: float = 2.0
    use_mixed_precision: bool = True
    max_batches_per_epoch: Optional[int] = None
    max_validation_batches: Optional[int] = None
    validation_metric: str = "patient_auprc"
    lr_scheduler_factor: float = 0.5
    lr_scheduler_patience: int = 2
    min_learning_rate: float = 1e-5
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
    consecutive_windows_options: Sequence[int] = ()
    target_recall: float = 0.80
    run_delong_pairs: Sequence[tuple[str, str]] = ()
    tuning_sample_fraction: float = 0.5
    tuning_cv_splits: int = 3
    tuning_n_iter: int = 15


@dataclass(frozen=True)
class SHAPSettings:
    enabled_for: Sequence[str] = ()
    rebuild: bool = False
    version: Optional[str] = None
    top_n_features: Optional[int] = 20
    plot_top_n_features: Sequence[Optional[int]] = ()
    max_explain_samples: Optional[int] = 1000
    beeswarm_clip_percentiles: tuple[float, float] = (5.0, 95.0)


@dataclass(frozen=True)
class ExperimentConfig:
    results_subdir: Optional[str] = None
    models: ModelSelection = field(default_factory=ModelSelection)
    data: DataSettings = field(default_factory=DataSettings)
    random_forest: RandomForestSettings = field(default_factory=RandomForestSettings)
    xgboost: XGBoostSettings = field(default_factory=XGBoostSettings)
    unet: UNetSettings = field(default_factory=UNetSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    shap: SHAPSettings = field(default_factory=SHAPSettings)
