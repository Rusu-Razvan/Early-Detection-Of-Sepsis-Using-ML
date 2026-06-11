from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel
from MachineLearning.evaluation_enhancements import delong_roc_test
from Utils.main_helper_functions import create_and_load_model_data, run_ml_pipeline
from Utils.interpretability import generate_shap_interpretability_artifacts
import os
import numpy as np



def main():
    RUN_RF_SHAP = False
    RUN_XGB_SHAP = True
    RUN_UNET = True
    RUN_UNET_EMBEDDINGS = True

    UNET_VARIANTS = {
        "baseline": {},
        "focal_sampler": {
            "loss_type": "focal",
            "focal_alpha": 0.25,
            "focal_gamma": 2.0,
            "use_weighted_sampler": True,
        },
        "residual_dilated": {
            "use_residual": True,
            "dilation_growth": 2,
            "block_dropout": 0.1,
        },
        "ensemble": {
            "loss_type": "focal",
            "focal_alpha": 0.25,
            "focal_gamma": 2.0,
            "use_weighted_sampler": True,
            "use_residual": True,
            "dilation_growth": 2,
            "block_dropout": 0.1,
            "train_embedding_models": True,
            "ensemble_with_xgb": True,
            "ensemble_weight_unet": 0.5,
        },
    }
    #UNET_VARIANTS_TO_RUN = ("baseline", "focal_sampler", "residual_dilated", "ensemble")
    UNET_VARIANTS_TO_RUN = ("ensemble",)
    # SHAP artifact control:
    # - REBUILD_RF_SHAP=True: create new version; False: load from existing version
    # - RF_SHAP_VERSION: which version to load (None = use latest version)
    # - RF_SHAP_CHANGE_NOTES: reason for rebuilding (only used when REBUILD_RF_SHAP=True)
    REBUILD_RF_SHAP = False
    RF_SHAP_VERSION = None  # Set to e.g. "Version_1" to load specific version
    RF_SHAP_CHANGE_NOTES = "Initial build or changed training data/features for RF."
    RF_MAX_EXPLAIN_SAMPLES = 1000 #Number of instances -> Shap calculates instances x (2)classes <= this will show up in the progress bar 
                                  #about 10-15 minutes per 1000 samples  

    REBUILD_XGB_SHAP = False
    XGB_SHAP_VERSION = None  # Set to e.g. "Version_2" to load specific version
    XGB_SHAP_CHANGE_NOTES = "Initial build or changed training data/features for XGBoost."
    XGB_MAX_EXPLAIN_SAMPLES = None
    SHAP_TOP_N_FEATURES = 20

    RUN_DELONG_COMPARISON = True

    data_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(data_dir, "Results")

    process = DataPreprocessor()

    X_train, Y_train, X_val, Y_val, X_test, Y_test, group_patient_ids_train, group_patient_ids_val, group_patient_ids_test = create_and_load_model_data(data_dir, process)

    rf = RandomForestModel(n_estimators = 500,
        max_depth = 34,
        class_weight = 'balanced_subsample',
        min_samples_split = 5,
        min_samples_leaf = 22,
        bootstrap = True,
        criterion = 'entropy',
        max_features = 'log2',
        random_state = 42
        )

    rf_param_space = {
        "n_estimators": (100, 500),
        "max_depth": (3, 50),
        "min_samples_split": (2, 20),
        "min_samples_leaf": (1, 20),
    }

    positive_count = int(np.count_nonzero(Y_train))
    negative_count = int(len(Y_train) - positive_count)
    if positive_count == 0:
        raise ValueError(f"Y_train has no positive labels; cannot compute scale_pos_weight")
    scale_pos_weight = negative_count / positive_count

    xgb = XgBoostModel(
        scale_pos_weight=scale_pos_weight
    )

    xgb_param_space = {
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

    evaluation_flags = {
        "show_window_level": True,
        "show_patient_level": True,
        "show_brier_score": True,
        "show_ece": True,
        "ece_bins": 15,
        "save_reliability_plots_flag": True,
        "reliability_plots_dir": os.path.join(results_dir, "reliability_plots"),
        "reliability_plot_prefix": "calibrated_eval",
        "compute_bootstrap_ci_flag": True,
        "bootstrap_metrics": ("auroc", "auprc", "brier", "ece"),
        "n_bootstrap": 1000,
        "confidence_level": 0.95,
        "bootstrap_random_state": 42,
        "compute_physionet_utility_flag": True,
        # DeLong is run once after both models finish, in the orchestration block below.
        "compute_delong_flag": False,
        # Calibration is fitted on the validation split and applied on test probabilities.
        "calibration_method": "isotonic",
        "X_calibration": X_val,
        "Y_calibration": Y_val,
    }

    feature_names = process.get_engineered_feature_names()
    '''
    if RUN_RF_SHAP:       
        rf_artifacts = generate_shap_interpretability_artifacts(
            model=rf,
            X_train=X_train,
            X_explain=X_test,
            feature_names=feature_names,
            results_dir=results_dir,
            model_tag="rf",
            model_name="Random Forest",
            rebuild_shap=REBUILD_RF_SHAP,
            shap_version=RF_SHAP_VERSION,
            version_notes=RF_SHAP_CHANGE_NOTES,
            beeswarm_clip_percentiles=(5.0, 95.0),
            max_explain_samples=RF_MAX_EXPLAIN_SAMPLES,
            top_n_features=SHAP_TOP_N_FEATURES,
        )
        print("Random Forest SHAP artifacts:")
        for key, value in rf_artifacts.items():
            print(f"  {key}: {value}")
        
    if RUN_XGB_SHAP:
        xgb_artifacts = generate_shap_interpretability_artifacts(
            model=xgb,
            X_train=X_train,
            X_explain=X_test,
            feature_names=feature_names,
            results_dir=results_dir,
            model_tag="xgboost",
            model_name="XGBoost",
            rebuild_shap=REBUILD_XGB_SHAP,
            shap_version=XGB_SHAP_VERSION,
            version_notes=XGB_SHAP_CHANGE_NOTES,
            beeswarm_clip_percentiles=(5.0, 95.0),
            max_explain_samples=XGB_MAX_EXPLAIN_SAMPLES,
            top_n_features=SHAP_TOP_N_FEATURES,
        )
        print("XGBoost SHAP artifacts:")
        for key, value in xgb_artifacts.items():
            print(f"  {key}: {value}")
    '''

    xgb_params = xgb.model.get_xgb_params()

    print(f"XGBoost model parameters:\n{xgb_params}\n")

    run_ml_pipeline(
            ml_model=xgb,
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            group_patient_ids_train=group_patient_ids_train,
            group_patient_ids_val=group_patient_ids_val,
            group_patient_ids_test=group_patient_ids_test,
            train_model=True,
            evaluate_model=True,
            find_optimal_threshold_patient_level=True,
            find_optimnal_threshold_window_level=False,
            hyperparameter_tuning=False,
            hyperparameter_tuning_param_space=xgb_param_space,
            consecutive_windows_for_evaluation=3,
            evaluate_kwargs=evaluation_flags,
        )
        
    run_ml_pipeline(
            ml_model=rf,
            X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            group_patient_ids_train=group_patient_ids_train,
            group_patient_ids_val=group_patient_ids_val,
            group_patient_ids_test=group_patient_ids_test,
            train_model=True,
            evaluate_model=True,
            find_optimal_threshold_patient_level=True,
            find_optimnal_threshold_window_level=False,
            hyperparameter_tuning=False,
            hyperparameter_tuning_param_space=rf_param_space,
            consecutive_windows_for_evaluation=3,
            evaluate_kwargs=evaluation_flags,
        )

    if RUN_UNET:
        from DeepLearning.train_unet import run_unet_pipeline
        unet_eval_flags = dict(evaluation_flags)

        for variant_name in UNET_VARIANTS_TO_RUN:
            if variant_name not in UNET_VARIANTS:
                raise ValueError(f"Unknown U-Net variant: {variant_name}")

            variant_config = dict(UNET_VARIANTS[variant_name])
            variant_config.setdefault("train_embedding_models", RUN_UNET_EMBEDDINGS)

            run_unet_pipeline(
                data_dir=data_dir,
                evaluation_flags=unet_eval_flags,
                consecutive_windows=3,
                epochs=40,
                batch_size=256,
                lr=1e-3,
                patience=6,
                base_channels=32,
                depth=3,
                dropout=0.1,
                run_tag=variant_name,
                **variant_config,
            )

    if RUN_DELONG_COMPARISON:
        print("\nRunning one-shot DeLong comparison between XGBoost and Random Forest...")

        calibration_method = evaluation_flags.get("calibration_method")

        xgb_probs_test = xgb._positive_class_probs(X_test)
        rf_probs_test = rf._positive_class_probs(X_test)

        # Cache calibrated probabilities for an apples-to-apples AUROC comparison.
        if calibration_method is not None:
            xgb_calibrator = xgb._fit_probability_calibrator(calibration_method, X_val, Y_val)
            rf_calibrator = rf._fit_probability_calibrator(calibration_method, X_val, Y_val)
            xgb_probs_test = xgb._apply_probability_calibrator(xgb_probs_test, xgb_calibrator)
            rf_probs_test = rf._apply_probability_calibrator(rf_probs_test, rf_calibrator)

        delong_result = delong_roc_test(
            y_true=Y_test,
            pred_a=xgb_probs_test,
            pred_b=rf_probs_test,
            confidence_level=float(evaluation_flags.get("confidence_level", 0.95)),
        )
        print("DeLong test (A: XGBoost, B: Random Forest):")
        for key, value in delong_result.items():
            print(f"  {key}: {value}")



if __name__ == "__main__":
    main()


'''
TO-DO LIST:
-Change filling missing values from global mean to median
-Bootsrtap CI for training and evaluation metrics (bootstrap subsets of data)
-Look into DeLong
-Adauga metrici: Brier score, ECE, reliability plots, eventaul isotonic/Platt recalibration
-maybe add PhysioNet challenge evaluation sepsis score 
-maybe add missingness indicators as features: time since last measurement, is_missing 
-For shap interpretabilty, save plots for only the top 20, so that the plots are readable and more zoomed-in
'''
