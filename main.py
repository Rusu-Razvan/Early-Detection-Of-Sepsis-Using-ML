from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel
from Utils.loading_data_main_helper import create_and_load_model_data
from Utils.interpretability import generate_shap_interpretability_artifacts
import os
import numpy as np



def main():
    RUN_RF_MODEL = True
    RUN_XGB_MODEL = True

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
        raise ValueError(f"Y_train has no positive labels '; cannot compute scale_pos_weight")
    scale_pos_weight = negative_count / positive_count

    xgb = XgBoostModel(
        scale_pos_weight=scale_pos_weight
    )

  
    feature_names = process.get_engineered_feature_names()

    if RUN_RF_MODEL:
        rf.train(X_train, Y_train)
        rf.threshold = rf.find_optimal_threshold_patient_level(
            X_val,
            Y_val,
            group_patient_ids_val,
            consecutive_windows=1,
            target_recall=0.80,
        )
        print("\n" + "=" * 90)
        print("RandomForest baseline (imputed data)")
        print("=" * 90 + "\n")
        print("Evaluation with 3 consecutive windows alert rule:\n")
        rf.evaluate(X_test, Y_test, group_patient_ids_test, consecutive_windows=1)
        '''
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
        '''
    if RUN_XGB_MODEL:
        xgb.train(X_train, Y_train)
        xgb.threshold = xgb.find_optimal_threshold_patient_level(
            X_val,
            Y_val,
            group_patient_ids_val,
            consecutive_windows=3,
            target_recall=0.80,
        )
        print("\n" + "=" * 90)
        print("XGBoost baseline (imputed data)")
        print("=" * 90 + "\n")
        print("Evaluation with 3 consecutive windows alert rule:\n")
        xgb.evaluate(X_test, Y_test, group_patient_ids_test, consecutive_windows=1)

        '''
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
'''