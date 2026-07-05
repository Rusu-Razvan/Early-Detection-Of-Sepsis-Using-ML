from __future__ import annotations

import sys
from pathlib import Path

from Utils.experiment_config import (
    DataSettings,
    EvaluationSettings,
    ExperimentConfig,
    ModelSelection,
    RandomForestSettings,
    SHAPSettings,
    UNetSettings,
    XGBoostSettings,
)
from Utils.experiment_runner import run_experiment


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> None:
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


CONFIG = ExperimentConfig(
    # Leave as None for the automatic folder:
    # Results/with_missingness_indicators or Results/without_missingness_indicators.
    # Set a custom string if you want a named experiment folder.
    results_subdir=None,
    models=ModelSelection(
        random_forest=True,
        xgboost=True,
        unet_end_to_end=True,
        unet_embeddings_random_forest=True,
        unet_embeddings_xgboost=True,
    ),
    data=DataSettings(
        window_size=22,
        prediction_horizon=18,
        include_missingness_indicators=False,
        # "fixed" keeps the old behavior: every window has exactly window_size hours.
        # "flexible" accepts shorter histories down to min_history_hours and pads sequences for U-Net.
        window_mode="flexible",
        min_history_hours=6,
        force_recompute_tabular_data=False,
        force_recompute_sequence_data=False,
        force_recompute_sequence_scaler=False,
    ),
    random_forest=RandomForestSettings(
        n_estimators=300,
        max_depth=34,
        class_weight="balanced_subsample",
        min_samples_split=5,
        min_samples_leaf=22,
        bootstrap=True,
        criterion="entropy",
        max_features="log2",
        random_state=42,
        hyperparameter_tuning=False,
    ),
    xgboost=XGBoostSettings(
        random_state=42,
        n_estimators=300,
        max_depth=3,
        learning_rate=0.026,
        min_child_weight=7,
        subsample=0.77,
        colsample_bytree=0.67,
        hyperparameter_tuning=False,
    ),
    unet=UNetSettings(
        base_channels=32,
        channel_multipliers=(1, 2, 4),
        kernel_size=3,
        dropout=0.25,
        embedding_dim=96,
        batch_size=1024,
        max_epochs=8,
        patience=3,
        learning_rate=2e-4,
        weight_decay=5e-4,
        device="auto",
        use_pos_weight=True,
        pos_weight_strategy="sqrt",
        sampling_strategy="patient_limited",
        max_windows_per_patient_per_epoch=5,
        train_window_stride=3,
        input_mask_probability=0.05,
        input_noise_std=0.01,
        loss_type="bce",
        focal_gamma=1.5,
        use_mixed_precision=True,
        max_batches_per_epoch=160,
        max_validation_batches=80,
        validation_metric="patient_auprc",
        lr_scheduler_factor=0.5,
        lr_scheduler_patience=2,
        min_learning_rate=1e-5,
        train_from_scratch=True,
        checkpoint_name="unet_poc_regularized.pt",
    ),
    evaluation=EvaluationSettings(
        show_window_level=True,
        show_patient_level=True,
        show_brier_score=True,
        show_ece=True,
        ece_bins=15,
        save_reliability_plots=True,
        compute_bootstrap_ci=True,
        bootstrap_metrics=("auroc", "auprc", "brier", "ece"),
        n_bootstrap=100,
        confidence_level=0.95,
        bootstrap_random_state=42,
        compute_physionet_utility=False,
        calibration_method="isotonic",
        consecutive_windows=3,
        consecutive_windows_options=(2, 3, 4),
        target_recall=0.80,
        tuning_sample_fraction=0.3,
        tuning_cv_splits=3,
        tuning_n_iter=5,
        run_delong_pairs=(),
    ),
    shap=SHAPSettings(
        enabled_for=(
            "random_forest",
            "xgboost",
            "unet_embeddings_random_forest",
            "unet_embeddings_xgboost",
        ),
        rebuild=True,
        version=None,
        top_n_features=10,
        plot_top_n_features=(5, 10, 20),
        max_explain_samples=300,
        beeswarm_clip_percentiles=(5.0, 95.0),
    ),
)


def main() -> None:
    if CONFIG.results_subdir:
        results_subdir = CONFIG.results_subdir
    else:
        missingness = (
            "with_missingness_indicators"
            if CONFIG.data.include_missingness_indicators
            else "without_missingness_indicators"
        )
        results_subdir = (
            f"{missingness}_flexible_windows"
            if CONFIG.data.window_mode == "flexible"
            else missingness
        )
    results_dir = Path("Results") / results_subdir
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "final_run_console.log"

    with log_path.open("w", encoding="utf-8") as log_file:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = Tee(original_stdout, log_file)
        sys.stderr = Tee(original_stderr, log_file)
        try:
            print(f"Writing final run log to: {log_path.resolve()}\n")
            print(
                "Missingness indicators: "
                f"{'enabled' if CONFIG.data.include_missingness_indicators else 'disabled'}\n"
            )
            print(f"Window mode: {CONFIG.data.window_mode}")
            print(f"Minimum history hours: {CONFIG.data.min_history_hours}\n")
            run_experiment(CONFIG)
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
