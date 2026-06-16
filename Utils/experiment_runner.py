from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel
from MachineLearning.evaluation_enhancements import delong_roc_test
from Utils.experiment_config import ExperimentConfig
from Utils.interpretability import generate_shap_interpretability_artifacts
from Utils.main_helper_functions import create_and_load_model_data, run_ml_pipeline
from Utils.sequence_data import create_and_load_sequence_model_data, load_or_fit_sequence_standardizer


RF_PARAM_SPACE = {
    "n_estimators": (100, 500),
    "max_depth": (3, 50),
    "min_samples_split": (2, 20),
    "min_samples_leaf": (1, 20),
}

XGB_PARAM_SPACE = {
    "n_estimators": (100, 500),
    "max_depth": (3, 10),
    "learning_rate": (0.01, 0.3),
    "colsample_bytree": (0.5, 1.0),
    "subsample": (0.5, 1.0),
    "min_child_weight": (1, 10),
    "gamma": (0.0, 5.0),
    "reg_alpha": (0.0, 5.0),
    "reg_lambda": (0.5, 10.0),
}


MODEL_DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "unet_end_to_end": "U-Net 1D",
    "unet_embeddings_random_forest": "U-Net bottleneck embeddings + Random Forest",
    "unet_embeddings_xgboost": "U-Net bottleneck embeddings + XGBoost",
}


def _scale_pos_weight(Y_train: np.ndarray) -> float:
    positive_count = int(np.count_nonzero(Y_train))
    negative_count = int(len(Y_train) - positive_count)
    if positive_count == 0:
        raise ValueError("Y_train has no positive labels; cannot compute scale_pos_weight")
    return negative_count / positive_count


def _build_random_forest(config: ExperimentConfig) -> RandomForestModel:
    settings = config.random_forest
    return RandomForestModel(
        n_estimators=settings.n_estimators,
        max_depth=settings.max_depth,
        class_weight=settings.class_weight,
        min_samples_split=settings.min_samples_split,
        min_samples_leaf=settings.min_samples_leaf,
        bootstrap=settings.bootstrap,
        criterion=settings.criterion,
        max_features=settings.max_features,
        random_state=settings.random_state,
    )


def _build_xgboost(config: ExperimentConfig, Y_train: np.ndarray) -> XgBoostModel:
    settings = config.xgboost
    return XgBoostModel(
        random_state=settings.random_state,
        n_estimators=settings.n_estimators,
        max_depth=settings.max_depth,
        learning_rate=settings.learning_rate,
        min_child_weight=settings.min_child_weight,
        subsample=settings.subsample,
        colsample_bytree=settings.colsample_bytree,
        scale_pos_weight=_scale_pos_weight(Y_train),
    )


def _evaluation_flags(
    config: ExperimentConfig,
    results_dir: Path,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    model_key: str,
) -> Dict[str, Any]:
    evaluation = config.evaluation
    return {
        "show_window_level": evaluation.show_window_level,
        "show_patient_level": evaluation.show_patient_level,
        "show_brier_score": evaluation.show_brier_score,
        "show_ece": evaluation.show_ece,
        "ece_bins": evaluation.ece_bins,
        "save_reliability_plots_flag": evaluation.save_reliability_plots,
        "reliability_plots_dir": str(results_dir / "reliability_plots"),
        "reliability_plot_prefix": model_key,
        "compute_bootstrap_ci_flag": evaluation.compute_bootstrap_ci,
        "bootstrap_metrics": tuple(evaluation.bootstrap_metrics),
        "n_bootstrap": evaluation.n_bootstrap,
        "confidence_level": evaluation.confidence_level,
        "bootstrap_random_state": evaluation.bootstrap_random_state,
        "compute_physionet_utility_flag": evaluation.compute_physionet_utility,
        "compute_delong_flag": False,
        "calibration_method": evaluation.calibration_method,
        "X_calibration": X_val,
        "Y_calibration": Y_val,
    }


def _shap_enabled(config: ExperimentConfig, model_key: str) -> bool:
    enabled = set(config.shap.enabled_for)
    return "all" in enabled or model_key in enabled


def _maybe_generate_shap(
    config: ExperimentConfig,
    model_key: str,
    model,
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    results_dir: Path,
) -> None:
    if not _shap_enabled(config, model_key):
        return

    if model_key == "unet_end_to_end":
        print("Skipping SHAP for direct U-Net; SHAP is wired for tree models and embedding tree models.")
        return

    display_name = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    artifacts = generate_shap_interpretability_artifacts(
        model=model,
        X_train=X_train,
        X_explain=X_test,
        feature_names=feature_names,
        results_dir=str(results_dir),
        model_tag=model_key,
        model_name=display_name,
        rebuild_shap=config.shap.rebuild,
        shap_version=config.shap.version,
        version_notes=f"SHAP artifacts for {display_name}.",
        beeswarm_clip_percentiles=config.shap.beeswarm_clip_percentiles,
        max_explain_samples=config.shap.max_explain_samples,
        top_n_features=config.shap.top_n_features,
    )
    print(f"{display_name} SHAP artifacts:")
    for key, value in artifacts.items():
        print(f"  {key}: {value}")


def _run_model_pipeline(
    config: ExperimentConfig,
    model_key: str,
    model,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    group_patient_ids_train: np.ndarray,
    group_patient_ids_val: np.ndarray,
    group_patient_ids_test: np.ndarray,
    results_dir: Path,
    feature_names: list[str],
    train_model: bool = True,
    hyperparameter_tuning: bool = False,
    hyperparameter_tuning_param_space: Optional[dict] = None,
) -> Dict[str, Any]:
    display_name = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    effective_train_model = train_model and not hyperparameter_tuning
    run_ml_pipeline(
        ml_model=model,
        X_train=X_train,
        Y_train=Y_train,
        X_val=X_val,
        Y_val=Y_val,
        X_test=X_test,
        Y_test=Y_test,
        group_patient_ids_train=group_patient_ids_train,
        group_patient_ids_val=group_patient_ids_val,
        group_patient_ids_test=group_patient_ids_test,
        train_model=effective_train_model,
        evaluate_model=True,
        find_optimal_threshold_patient_level=True,
        find_optimnal_threshold_window_level=False,
        hyperparameter_tuning=hyperparameter_tuning,
        hyperparameter_tuning_param_space=hyperparameter_tuning_param_space,
        consecutive_windows_for_evaluation=config.evaluation.consecutive_windows,
        evaluate_kwargs=_evaluation_flags(config, results_dir, X_val, Y_val, model_key),
        model_display_name=display_name,
        target_recall=config.evaluation.target_recall,
    )
    _maybe_generate_shap(config, model_key, model, X_train, X_test, feature_names, results_dir)

    return {
        "model": model,
        "display_name": display_name,
        "X_val": X_val,
        "Y_val": Y_val,
        "X_test": X_test,
        "Y_test": Y_test,
    }


def _build_unet(config: ExperimentConfig, input_channels: int, scaler):
    try:
        from DeepLearning.unet1d import UNet1DConfig
        from DeepLearning.unet_model import UNetModel, UNetTrainingConfig
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise ModuleNotFoundError(
                "PyTorch is required for the U-Net pipeline. Install dependencies with "
                "`python -m pip install -r requirements.txt`, then rerun main.py."
            ) from exc
        raise

    unet_settings = config.unet
    model_config = UNet1DConfig(
        input_channels=input_channels,
        base_channels=unet_settings.base_channels,
        channel_multipliers=tuple(unet_settings.channel_multipliers),
        kernel_size=unet_settings.kernel_size,
        dropout=unet_settings.dropout,
        embedding_dim=unet_settings.embedding_dim,
    )
    training_config = UNetTrainingConfig(
        batch_size=unet_settings.batch_size,
        max_epochs=unet_settings.max_epochs,
        patience=unet_settings.patience,
        learning_rate=unet_settings.learning_rate,
        weight_decay=unet_settings.weight_decay,
        use_mixed_precision=unet_settings.use_mixed_precision,
        max_batches_per_epoch=unet_settings.max_batches_per_epoch,
    )

    return UNetModel(
        model_config=model_config,
        training_config=training_config,
        scaler=scaler,
        device=unet_settings.device,
    )


def _train_or_load_unet(
    config: ExperimentConfig,
    results_dir: Path,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    scaler,
):
    checkpoint_path = results_dir / "unet" / "checkpoints" / config.unet.checkpoint_name
    unet = _build_unet(config, input_channels=int(X_train.shape[2]), scaler=scaler)

    if checkpoint_path.exists() and not config.unet.train_from_scratch:
        print(f"Loading U-Net checkpoint from {checkpoint_path}\n")
        unet.load_checkpoint(checkpoint_path)
        return unet

    print("Training U-Net end-to-end model\n")
    unet.train(X_train, Y_train, X_val=X_val, Y_val=Y_val)
    unet.save_checkpoint(checkpoint_path)
    print(f"Saved U-Net checkpoint to {checkpoint_path}\n")
    return unet


def _embedding_paths(results_dir: Path) -> Dict[str, Path]:
    embedding_dir = results_dir / "unet" / "embeddings"
    return {
        "train": embedding_dir / "train_bottleneck_embeddings.npy",
        "val": embedding_dir / "val_bottleneck_embeddings.npy",
        "test": embedding_dir / "test_bottleneck_embeddings.npy",
    }


def _extract_or_load_embeddings(
    config: ExperimentConfig,
    results_dir: Path,
    unet,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths = _embedding_paths(results_dir)
    can_load = (
        not config.unet.train_from_scratch
        and all(path.exists() for path in paths.values())
    )
    if can_load:
        print("Loading cached U-Net bottleneck embeddings\n")
        return (
            np.load(paths["train"]),
            np.load(paths["val"]),
            np.load(paths["test"]),
        )

    print("Extracting U-Net bottleneck embeddings\n")
    paths["train"].parent.mkdir(parents=True, exist_ok=True)
    X_train_embed = unet.extract_embeddings(X_train)
    X_val_embed = unet.extract_embeddings(X_val)
    X_test_embed = unet.extract_embeddings(X_test)

    np.save(paths["train"], X_train_embed)
    np.save(paths["val"], X_val_embed)
    np.save(paths["test"], X_test_embed)
    return X_train_embed, X_val_embed, X_test_embed


def _calibrated_positive_probs(model, X_test, X_val, Y_val, calibration_method: Optional[str]) -> np.ndarray:
    probs = model._positive_class_probs(X_test)
    if calibration_method is None:
        return probs
    calibrator = model._fit_probability_calibrator(calibration_method, X_val, Y_val)
    return model._apply_probability_calibrator(probs, calibrator)


def _run_delong_pairs(config: ExperimentConfig, trained_runs: Dict[str, Dict[str, Any]]) -> None:
    for model_a_key, model_b_key in config.evaluation.run_delong_pairs:
        if model_a_key not in trained_runs or model_b_key not in trained_runs:
            print(f"Skipping DeLong pair ({model_a_key}, {model_b_key}); one model did not run.")
            continue

        run_a = trained_runs[model_a_key]
        run_b = trained_runs[model_b_key]
        if len(run_a["Y_test"]) != len(run_b["Y_test"]) or not np.array_equal(run_a["Y_test"], run_b["Y_test"]):
            print(f"Skipping DeLong pair ({model_a_key}, {model_b_key}); test labels do not align.")
            continue

        probs_a = _calibrated_positive_probs(
            run_a["model"],
            run_a["X_test"],
            run_a["X_val"],
            run_a["Y_val"],
            config.evaluation.calibration_method,
        )
        probs_b = _calibrated_positive_probs(
            run_b["model"],
            run_b["X_test"],
            run_b["X_val"],
            run_b["Y_val"],
            config.evaluation.calibration_method,
        )

        result = delong_roc_test(
            y_true=run_a["Y_test"],
            pred_a=probs_a,
            pred_b=probs_b,
            confidence_level=config.evaluation.confidence_level,
        )
        print(f"\nDeLong test (A: {run_a['display_name']}, B: {run_b['display_name']}):")
        for key, value in result.items():
            print(f"  {key}: {value}")


def run_experiment(config: ExperimentConfig) -> None:
    data_dir = Path(__file__).resolve().parents[1]
    results_dir = data_dir / "Results"
    results_dir.mkdir(parents=True, exist_ok=True)

    process = DataPreprocessor(
        window_size=config.data.window_size,
        prediction_horizon=config.data.prediction_horizon,
    )
    trained_runs: Dict[str, Dict[str, Any]] = {}

    classic_models_needed = config.models.random_forest or config.models.xgboost
    if classic_models_needed:
        (
            X_train,
            Y_train,
            X_val,
            Y_val,
            X_test,
            Y_test,
            group_patient_ids_train,
            group_patient_ids_val,
            group_patient_ids_test,
        ) = create_and_load_model_data(
            str(data_dir),
            process,
            force_recompute=config.data.force_recompute_tabular_data,
        )
        feature_names = process.get_engineered_feature_names()

        if config.models.xgboost:
            xgb_model = _build_xgboost(config, Y_train)
            trained_runs["xgboost"] = _run_model_pipeline(
                config,
                "xgboost",
                xgb_model,
                X_train,
                Y_train,
                X_val,
                Y_val,
                X_test,
                Y_test,
                group_patient_ids_train,
                group_patient_ids_val,
                group_patient_ids_test,
                results_dir,
                feature_names,
                train_model=True,
                hyperparameter_tuning=config.xgboost.hyperparameter_tuning,
                hyperparameter_tuning_param_space=XGB_PARAM_SPACE,
            )

        if config.models.random_forest:
            rf_model = _build_random_forest(config)
            trained_runs["random_forest"] = _run_model_pipeline(
                config,
                "random_forest",
                rf_model,
                X_train,
                Y_train,
                X_val,
                Y_val,
                X_test,
                Y_test,
                group_patient_ids_train,
                group_patient_ids_val,
                group_patient_ids_test,
                results_dir,
                feature_names,
                train_model=True,
                hyperparameter_tuning=config.random_forest.hyperparameter_tuning,
                hyperparameter_tuning_param_space=RF_PARAM_SPACE,
            )

    unet_models_needed = (
        config.models.unet_end_to_end
        or config.models.unet_embeddings_random_forest
        or config.models.unet_embeddings_xgboost
    )
    if unet_models_needed:
        (
            X_seq_train,
            Y_seq_train,
            X_seq_val,
            Y_seq_val,
            X_seq_test,
            Y_seq_test,
            group_patient_ids_seq_train,
            group_patient_ids_seq_val,
            group_patient_ids_seq_test,
        ) = create_and_load_sequence_model_data(
            str(data_dir),
            process,
            force_recompute=config.data.force_recompute_sequence_data,
            mmap_mode="r",
        )

        sequence_scaler = load_or_fit_sequence_standardizer(
            X_seq_train,
            data_dir / "X_seq_scaler.npz",
            force_recompute=config.data.force_recompute_sequence_scaler,
        )
        unet_model = _train_or_load_unet(
            config,
            results_dir,
            X_seq_train,
            Y_seq_train,
            X_seq_val,
            Y_seq_val,
            sequence_scaler,
        )

        if config.models.unet_end_to_end:
            sequence_feature_names = process.get_sequence_feature_names()
            trained_runs["unet_end_to_end"] = _run_model_pipeline(
                config,
                "unet_end_to_end",
                unet_model,
                X_seq_train,
                Y_seq_train,
                X_seq_val,
                Y_seq_val,
                X_seq_test,
                Y_seq_test,
                group_patient_ids_seq_train,
                group_patient_ids_seq_val,
                group_patient_ids_seq_test,
                results_dir,
                sequence_feature_names,
                train_model=False,
                hyperparameter_tuning=False,
            )

        if config.models.unet_embeddings_random_forest or config.models.unet_embeddings_xgboost:
            X_train_embed, X_val_embed, X_test_embed = _extract_or_load_embeddings(
                config,
                results_dir,
                unet_model,
                X_seq_train,
                X_seq_val,
                X_seq_test,
            )
            embedding_feature_names = [
                f"unet_bottleneck_{idx:03d}"
                for idx in range(X_train_embed.shape[1])
            ]

            if config.models.unet_embeddings_xgboost:
                embedding_xgb = _build_xgboost(config, Y_seq_train)
                trained_runs["unet_embeddings_xgboost"] = _run_model_pipeline(
                    config,
                    "unet_embeddings_xgboost",
                    embedding_xgb,
                    X_train_embed,
                    Y_seq_train,
                    X_val_embed,
                    Y_seq_val,
                    X_test_embed,
                    Y_seq_test,
                    group_patient_ids_seq_train,
                    group_patient_ids_seq_val,
                    group_patient_ids_seq_test,
                    results_dir,
                    embedding_feature_names,
                    train_model=True,
                    hyperparameter_tuning=config.xgboost.hyperparameter_tuning,
                    hyperparameter_tuning_param_space=XGB_PARAM_SPACE,
                )

            if config.models.unet_embeddings_random_forest:
                embedding_rf = _build_random_forest(config)
                trained_runs["unet_embeddings_random_forest"] = _run_model_pipeline(
                    config,
                    "unet_embeddings_random_forest",
                    embedding_rf,
                    X_train_embed,
                    Y_seq_train,
                    X_val_embed,
                    Y_seq_val,
                    X_test_embed,
                    Y_seq_test,
                    group_patient_ids_seq_train,
                    group_patient_ids_seq_val,
                    group_patient_ids_seq_test,
                    results_dir,
                    embedding_feature_names,
                    train_model=True,
                    hyperparameter_tuning=config.random_forest.hyperparameter_tuning,
                    hyperparameter_tuning_param_space=RF_PARAM_SPACE,
                )

    _run_delong_pairs(config, trained_runs)
