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


# Edit this block when you want to change what runs.
CONFIG = ExperimentConfig(
    models=ModelSelection(
        random_forest=False,
        xgboost=False,
        unet_end_to_end=True,
        unet_embeddings_random_forest=True,
        unet_embeddings_xgboost=True,
    ),
    data=DataSettings(
        window_size=22,
        prediction_horizon=18,
        force_recompute_tabular_data=False,
        force_recompute_sequence_data=True,
        force_recompute_sequence_scaler=True,
    ),
    unet=UNetSettings(
        base_channels=64,
        channel_multipliers=(1, 2, 4),
        kernel_size=3,
        dropout=0.15,
        embedding_dim=128,
        batch_size=512,
        max_epochs=30,
        patience=6,
        learning_rate=1e-3,
        weight_decay=1e-4,
        device="auto",
        train_from_scratch=True,
        checkpoint_name="unet_end_to_end.pt",
    ),
    random_forest=RandomForestSettings(
        n_estimators=500,
        max_depth=34,
        class_weight="balanced_subsample",
        min_samples_split=5,
        min_samples_leaf=22,
        bootstrap=True,
        criterion="entropy",
        max_features="log2",
        hyperparameter_tuning=False,
    ),
    xgboost=XGBoostSettings(
        n_estimators=487,
        max_depth=3,
        learning_rate=0.026,
        min_child_weight=7,
        subsample=0.77,
        colsample_bytree=0.67,
        hyperparameter_tuning=False,
    ),
    evaluation=EvaluationSettings(
        show_window_level=True,
        show_patient_level=True,
        show_brier_score=True,
        show_ece=True,
        ece_bins=15,
        save_reliability_plots=True,
        compute_bootstrap_ci=True,
        n_bootstrap=1000,
        compute_physionet_utility=True,
        calibration_method="isotonic",
        consecutive_windows=3,
        target_recall=0.80,
        run_delong_pairs=(),
    ),
    shap=SHAPSettings(
        enabled_for=(),
        rebuild=False,
        version=None,
        top_n_features=20,
        max_explain_samples=1000,
    ),
)


def main():
    run_experiment(CONFIG)


if __name__ == "__main__":
    main()
