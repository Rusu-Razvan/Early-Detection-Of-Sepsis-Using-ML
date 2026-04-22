from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel
from Utils.main_helper_functions import create_and_load_model_data, run_ml_pipeline
from Utils.interpretability import generate_shap_interpretability_artifacts
import os
import numpy as np



def main():
    RUN_RF_SHAP = False
    RUN_XGB_SHAP = True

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
            consecutive_windows_for_evaluation=1,
        )

    run_ml_pipeline(ml_model = xgb,
             X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            group_patient_ids_train=group_patient_ids_train,
            group_patient_ids_val=group_patient_ids_val,
            group_patient_ids_test=group_patient_ids_test,
            train_model = False,
            consecutive_windows_for_evaluation=2)
        
    run_ml_pipeline(ml_model = xgb,
             X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            group_patient_ids_train=group_patient_ids_train,
            group_patient_ids_val=group_patient_ids_val,
            group_patient_ids_test=group_patient_ids_test,
            train_model = False,
            consecutive_windows_for_evaluation=3)
        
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
            hyperparameter_tuning_param_space=xgb_param_space,
            consecutive_windows_for_evaluation=1,
        )

    run_ml_pipeline(ml_model = rf,
             X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            group_patient_ids_train=group_patient_ids_train,
            group_patient_ids_val=group_patient_ids_val,
            group_patient_ids_test=group_patient_ids_test,
            train_model = False,
            consecutive_windows_for_evaluation=2)
        
    run_ml_pipeline(ml_model = rf,
             X_train=X_train,
            Y_train=Y_train,
            X_val=X_val,
            Y_val=Y_val,
            X_test=X_test,
            Y_test=Y_test,
            group_patient_ids_train=group_patient_ids_train,
            group_patient_ids_val=group_patient_ids_val,
            group_patient_ids_test=group_patient_ids_test,
            train_model = False,
            consecutive_windows_for_evaluation=3)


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