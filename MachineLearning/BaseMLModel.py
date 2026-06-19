from typing import Any, Dict, Optional, Sequence, Tuple
import inspect
import numpy as np
import optuna
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, classification_report, confusion_matrix, precision_recall_curve, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.base import clone
from sklearn.feature_selection import SelectFromModel

from .patient_aggregation import build_patient_level_scores_from_probs
from .evaluation_enhancements import (
    bootstrap_metric_ci,
    compute_expected_calibration_error,
    compute_physionet_normalized_utility,
    delong_roc_test,
    save_reliability_plot,
)
from .tuning_utils import compute_patient_level_score, extract_positive_class_probs, suggest_params_from_trial, validate_param_space

class BaseMLModel:

    def _fit_probability_calibrator(
        self,
        method: str,
        X_calibration: np.ndarray,
        Y_calibration: np.ndarray,
    ):
        probs_calibration = self._positive_class_probs(X_calibration)
        y_calibration = np.asarray(Y_calibration).astype(np.int8)

        if np.unique(y_calibration).size < 2:
            raise ValueError("Calibration requires both classes in Y_calibration")

        method_normalized = method.strip().lower()
        if method_normalized == "platt":
            calibrator = LogisticRegression(solver="lbfgs", max_iter=1000)
            calibrator.fit(probs_calibration.reshape(-1, 1), y_calibration)
            return ("platt", calibrator)

        if method_normalized == "isotonic":
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(probs_calibration, y_calibration)
            return ("isotonic", calibrator)

        raise ValueError("calibration_method must be one of: None, 'platt', 'isotonic'")

    def _apply_probability_calibrator(
        self,
        probs: np.ndarray,
        calibrator_tuple,
    ) -> np.ndarray:
        method, calibrator = calibrator_tuple
        probs = np.asarray(probs, dtype=np.float64)

        if method == "platt":
            calibrated = calibrator.predict_proba(probs.reshape(-1, 1))[:, 1]
            return np.clip(calibrated.astype(np.float64), 0.0, 1.0)

        if method == "isotonic":
            calibrated = calibrator.predict(probs)
            return np.clip(np.asarray(calibrated, dtype=np.float64), 0.0, 1.0)

        raise ValueError(f"Unsupported calibrator method: {method}")

    def _calibrated_threshold(self, threshold: float, calibrator_tuple) -> float:
        method, calibrator = calibrator_tuple
        threshold_value = np.asarray([threshold], dtype=np.float64)

        if method == "platt":
            calibrated_threshold = calibrator.predict_proba(threshold_value.reshape(-1, 1))[0, 1]
            return float(np.clip(calibrated_threshold, 0.0, 1.0))

        if method == "isotonic":
            calibrated_threshold = calibrator.predict(threshold_value)[0]
            return float(np.clip(calibrated_threshold, 0.0, 1.0))

        raise ValueError(f"Unsupported calibrator method: {method}")

    def _positive_class_probs(self, X: np.ndarray, estimator=None) -> np.ndarray:
        source = estimator if estimator is not None else self
        return extract_positive_class_probs(source.predict_proba(X) if estimator is not None else self.predict_probabilities(X))

    def _fit_estimator_with_optional_early_stopping(
        self,
        estimator,
        X_train,
        Y_train,
        X_val=None,
        Y_val=None,
        early_stopping_rounds: Optional[int] = None,
    ):
        fit_kwargs = {}
        fit_params = inspect.signature(estimator.fit).parameters

        if X_val is not None and Y_val is not None:
            if "eval_set" in fit_params:
                fit_kwargs["eval_set"] = [(X_val, Y_val)]
            if "verbose" in fit_params:
                fit_kwargs["verbose"] = False
            if early_stopping_rounds is not None and "early_stopping_rounds" in fit_params:
                fit_kwargs["early_stopping_rounds"] = early_stopping_rounds

        estimator.fit(X_train, Y_train, **fit_kwargs)

    def build_patient_level_arrays(self, X, Y, group_patient_ids, consecutive_windows, estimator=None):
        if group_patient_ids is None or len(group_patient_ids) == 0:
            raise ValueError("group_patient_ids is empty; cannot build patient-level arrays")

        probs = self._positive_class_probs(X, estimator=estimator)
        patient_ids, y_true_patient, y_score_patient = build_patient_level_scores_from_probs(
            Y,
            group_patient_ids,
            probs,
            consecutive_windows,
        )

        y_pred_patient = np.array(
            [
                self._has_consecutive_windows(probs[group_patient_ids == pid], self.threshold, consecutive_windows)
                for pid in patient_ids
            ],
            dtype=np.int8,
        )

        return y_true_patient, y_score_patient, y_pred_patient

    def _subsample_patient_training_data(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        group_patient_ids_train: np.ndarray,
        sample_fraction: float,
        random_state: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if group_patient_ids_train is None or len(group_patient_ids_train) == 0:
            raise ValueError("group_patient_ids_train is empty; cannot do patient-level tuning subsample")

        # Subsample by patient (not by window) so one patient's windows never end up
        # split between sampled and non-sampled sets.
        patient_ids = np.unique(group_patient_ids_train)
        patient_labels = np.array(
            [int(np.any(Y_train[group_patient_ids_train == pid] == 1)) for pid in patient_ids],
            dtype=np.int8,
        )

        sampled_patient_ids, _ = train_test_split(
            patient_ids,
            test_size=1 - sample_fraction,
            stratify=patient_labels,
            random_state=random_state,
        )
        sampled_patient_ids = np.asarray(sampled_patient_ids)
        selected_mask = np.isin(group_patient_ids_train, sampled_patient_ids)

        X_tune = X_train[selected_mask]
        Y_tune = Y_train[selected_mask]
        group_tune = group_patient_ids_train[selected_mask]
        return X_tune, Y_tune, group_tune

    def _evaluate_tuning_candidate(
        self,
        params: Dict[str, Any],
        cv: StratifiedGroupKFold,
        X_tune: np.ndarray,
        Y_tune: np.ndarray,
        group_tune: np.ndarray,
        consecutive_windows: int,
        scoring_metric: str,
        early_stopping_rounds: Optional[int],
        tuning_cv_splits: int,
        tuning_n_iter: int,
        trial_number: int,
    ) -> float:
        fold_scores = []

        for fold_idx, (train_idx, val_idx) in enumerate(
            cv.split(X_tune, Y_tune, groups=group_tune),
            start=1,
        ):
            X_fold_train = X_tune[train_idx]
            Y_fold_train = Y_tune[train_idx]
            X_fold_val = X_tune[val_idx]
            Y_fold_val = Y_tune[val_idx]
            groups_fold_val = group_tune[val_idx]

            estimator = clone(self.model)
            estimator.set_params(**params)

            self._fit_estimator_with_optional_early_stopping(
                estimator,
                X_fold_train,
                Y_fold_train,
                X_fold_val,
                Y_fold_val,
                early_stopping_rounds=early_stopping_rounds,
            )

            y_true_patient, y_score_patient, _ = self.build_patient_level_arrays(
                X_fold_val,
                Y_fold_val,
                groups_fold_val,
                consecutive_windows,
                estimator=estimator,
            )

            fold_score = compute_patient_level_score(
                y_true_patient,
                y_score_patient,
                scoring_metric,
            )
            if fold_score is None:
                continue

            fold_scores.append(fold_score)
            print(
                f"Trial {trial_number}/{tuning_n_iter} | "
                f"fold {fold_idx}/{tuning_cv_splits} | score={fold_score:.6f}"
            )

        if len(fold_scores) == 0:
            return -1.0
        return float(np.mean(fold_scores))

    def hyperparameter_tuning(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        group_patient_ids_train: np.ndarray,
        param_space: Dict[str, Any],
        sample_fraction: float = 0.5,
        tuning_cv_splits: int = 5,
        tuning_n_iter: int = 50,
        tuning_n_jobs: int = 1,
        random_state: int = 42,
        consecutive_windows: int = 3,
        scoring_metric: str = "average_precision",
        early_stopping_rounds: Optional[int] = 50,
    ) -> Tuple[Any, Dict[str, Any], float]:
    
        print("Starting hyperparameter tuning...\n")

        validate_param_space(param_space)

        cv = StratifiedGroupKFold(
        n_splits=tuning_cv_splits, 
        shuffle=True, 
        random_state=random_state
        )

        X_tune, Y_tune, group_tune = self._subsample_patient_training_data(
            X_train,
            Y_train,
            group_patient_ids_train,
            sample_fraction,
            random_state,
        )

        print("Performing grouped patient-level Bayesian search with Optuna...\n")

        def objective(trial: optuna.trial.Trial) -> float:
            params = suggest_params_from_trial(trial, param_space)
            candidate_score = self._evaluate_tuning_candidate(
                params=params,
                cv=cv,
                X_tune=X_tune,
                Y_tune=Y_tune,
                group_tune=group_tune,
                consecutive_windows=consecutive_windows,
                scoring_metric=scoring_metric,
                early_stopping_rounds=early_stopping_rounds,
                tuning_cv_splits=tuning_cv_splits,
                tuning_n_iter=tuning_n_iter,
                trial_number=trial.number + 1,
            )

            print(
                f"Trial {trial.number + 1}/{tuning_n_iter} params={params} "
                f"mean_patient_{scoring_metric}={candidate_score:.6f}"
            )
            return candidate_score

        sampler = optuna.samplers.TPESampler(seed=random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(
            objective,
            n_trials=tuning_n_iter,
            n_jobs=tuning_n_jobs,
            show_progress_bar=False,
        )

        best_params = study.best_params if len(study.trials) > 0 else None
        best_score = float(study.best_value) if len(study.trials) > 0 else float("-inf")
        if best_params is None:
            raise RuntimeError("Hyperparameter tuning failed to produce a valid parameter set.")

        print(f"Best params found: {best_params}\n")

        print("Retraining final model on full X_train...\n")
        final_model = clone(self.model)
        final_model.set_params(**best_params)
        self._fit_estimator_with_optional_early_stopping(
            final_model,
            X_train,
            Y_train,
            early_stopping_rounds=None,
        )

        resolved_best_params = final_model.get_params()
        return final_model, resolved_best_params, best_score



    def find_optimal_threshold_window_level(self, final_model, X_val: np.ndarray, Y_val: np.ndarray,target_recall = 0.80) -> float:

        # Threshold calibration pe val set cu modelul final
        if hasattr(final_model, "predict_proba") and hasattr(final_model, "classes_"):
            proba_matrix = final_model.predict_proba(X_val)
            classes = final_model.classes_
        elif hasattr(final_model, "model") and hasattr(final_model.model, "predict_proba") and hasattr(final_model.model, "classes_"):
            proba_matrix = final_model.model.predict_proba(X_val)
            classes = final_model.model.classes_
        else:
            raise TypeError("final_model must be a fitted estimator or a wrapper with .model exposing predict_proba and classes_")

        positive_idx = np.where(classes == 1)[0]
        probs_val = proba_matrix[:, positive_idx[0]]

        precision, recall, thresholds = precision_recall_curve(Y_val, probs_val)

        precision = precision[:-1]
        recall = recall[:-1]

        target_idx = np.where(recall >= target_recall)[0]

        if target_idx.size == 0:
            print(f"No threshold found that achieves the target recall of {target_recall}. Defaulting to  threshold with highest recall.")
            return thresholds[np.argmax(recall)]
        

        optimal_idx = max(target_idx, key = lambda i : (precision[i], recall[i], -thresholds[i]))
        optimal_threshold = thresholds[optimal_idx]

        # Metrici pe val set
        val_auc = roc_auc_score(Y_val, probs_val)
        val_auprc = average_precision_score(Y_val, probs_val)
        val_brier = brier_score_loss(Y_val, probs_val)
        val_recall = recall_score(Y_val, (probs_val >= optimal_threshold).astype(int))

        print(f"Validation AUROC: {val_auc:.4f}")
        print(f"Validation AUPRC: {val_auprc:.4f}")
        print(f"Validation Recall: {val_recall:.4f}")
        print(f"Validation Brier:  {val_brier:.4f}")

        print(f"Optimal threshold found at recall >= {target_recall}: {optimal_threshold} with precision {precision[optimal_idx]} and recall {recall[optimal_idx]}")
        
        return optimal_threshold
    


    def find_optimal_threshold_patient_level(self, X_val, Y_val, group_patient_ids_val, consecutive_windows: int, target_recall=0.8):
            
            y_true_patient, y_score_patient, _ = self.build_patient_level_arrays(X_val, Y_val, group_patient_ids_val, consecutive_windows)

            precision, recall, thresholds = precision_recall_curve(y_true_patient, y_score_patient)

            precision = precision[:-1]
            recall = recall[:-1]

            if thresholds.size == 0:
                raise ValueError("No threshold candidates produced for patient-level calibration")

            target_idx = np.where(recall >= target_recall)[0]

            if target_idx.size == 0:
                print(f"No threshold found that achieves the target recall of {target_recall}. Defaulting to  threshold with highest recall.")
                best_idx = int(np.argmax(recall))
                optimal_threshold = float(thresholds[best_idx])
                self.threshold = optimal_threshold
                achieved_recall = float(recall_score(y_true_patient, (y_score_patient >= self.threshold).astype(int), zero_division=0))
                print(f"Fallback patient-level threshold: {optimal_threshold} | achieved validation recall={achieved_recall:.4f}")
                return optimal_threshold
        

            optimal_idx = max(target_idx, key = lambda i : (precision[i], recall[i], -thresholds[i]))
            optimal_threshold = thresholds[optimal_idx]

            # Keep threshold on the model instance so callers can immediately evaluate
            # even if they ignore this return value.
            self.threshold = optimal_threshold

            # Use >= to match evaluation semantics of triggering on probabilities
            # that are at least the threshold.
            y_pred_at_threshold = (y_score_patient >= self.threshold).astype(int)
            achieved_recall = float(recall_score(y_true_patient, y_pred_at_threshold, zero_division=0))
            achieved_precision = float(np.mean(y_true_patient[y_pred_at_threshold == 1])) if np.any(y_pred_at_threshold == 1) else 0.0

            print(f"Optimal threshold for patient-level evaluation found at recall >= {target_recall}: {optimal_threshold} with precision {precision[optimal_idx]} and recall {recall[optimal_idx]}")
            print(f"Patient-level validation at chosen threshold: precision={achieved_precision:.4f}, recall={achieved_recall:.4f}")
        
            return optimal_threshold
         

    def get_feature_importance(self, feature_names: list) -> dict:
        importances = self.model.feature_importances_
        feature_importance_dict = {feature_names[i]: importances[i] for i in range(len(feature_names))}
        return feature_importance_dict

    
    def feature_selection(self, X: np.ndarray, Y: np.ndarray, threshold: float = 'median', feature_names: list = None) -> np.ndarray:
        selector = SelectFromModel(self.model, prefit=True, threshold=threshold)
        selected_mask = selector.get_support()
        selected_feature_names = np.array(feature_names)[selected_mask]
        removed_feature_names = np.array(feature_names)[~selected_mask]

        return selector, selected_feature_names, removed_feature_names

    
    def write_feature_scores_to_file(self, feature_names: list, filename: str = "feature_importance_scores.txt"):
        importances = self.model.feature_importances_

        ranked_indices = np.argsort(importances)[::-1]

        with open(filename, "w", encoding="utf-8") as score_file:
            score_file.write("rank,feature,importance\n")
            for rank, idx in enumerate(ranked_indices, start=1):
                score_file.write(f"{rank},{feature_names[idx]},{importances[idx]:.10f}\n")

    def write_feature_selection_report_to_file(self, feature_names, selected_feature_names: list, removed_feature_names: list, filename: str = "feature_selection_report.txt"):
        feature_importance_dict = self.get_feature_importance(feature_names)
       
        with open(filename, "w", encoding="utf-8") as report_file:
            report_file.write(f"Selected features: {len(selected_feature_names)} / {len(feature_names)}\n")
            report_file.write(f"Removed features: {len(removed_feature_names)}\n\n")

            report_file.write("Selected feature names:\n")
            for feature_name in selected_feature_names:
                report_file.write(f"{feature_name}: {feature_importance_dict[feature_name]:.10f}\n")

            report_file.write("\nRemoved feature names:\n")
            for feature_name in removed_feature_names:
                report_file.write(f"{feature_name}: {feature_importance_dict[feature_name]:.10f}\n")

    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        if not hasattr(self, "model"):
            raise AttributeError(f"{self.__class__.__name__} must define self.model before training")
        self.model.fit(X_train, Y_train)

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "model") or not hasattr(self.model, "predict_proba"):
            raise AttributeError(f"{self.__class__.__name__}.model must expose predict_proba")
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "model") or not hasattr(self.model, "predict"):
            raise AttributeError(f"{self.__class__.__name__}.model must expose predict")
        return self.model.predict(X)

    def _has_consecutive_windows(self, probs: np.ndarray, threshold: float, consecutive_windows: int) -> int:
        if consecutive_windows <= 1:
            return int(np.any(probs >= threshold))
        if probs.size < consecutive_windows:
            # Keep behavior consistent with patient_score construction in
            # build_patient_level_arrays for short patient trajectories.
            return int(np.any(probs >= threshold))

        run = 0
        for p in probs:
            if p >= threshold:
                run += 1
                if run >= consecutive_windows:
                    return 1
            else:
                run = 0
        return 0

    def evaluate(
        self,
        X_test: np.ndarray,
        Y_test: np.ndarray,
        group_patient_ids_test: Optional[np.ndarray] = None,
        consecutive_windows: int = 1,
        model_display_name: Optional[str] = None,
        show_window_level: bool = True,
        show_patient_level: bool = True,
        show_brier_score: bool = True,
        show_ece: bool = True,
        ece_bins: int = 15,
        save_reliability_plots_flag: bool = False,
        reliability_plots_dir: str = "Results/reliability_plots",
        reliability_plot_prefix: str = "evaluation",
        compute_bootstrap_ci_flag: bool = False,
        bootstrap_metrics: Optional[Sequence[str]] = None,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        bootstrap_random_state: int = 42,
        compute_physionet_utility_flag: bool = False,
        compute_delong_flag: bool = False,
        delong_reference_probs: Optional[np.ndarray] = None,
        delong_reference_name: str = "reference_model",
        calibration_method: Optional[str] = None,
        X_calibration: Optional[np.ndarray] = None,
        Y_calibration: Optional[np.ndarray] = None,
    ):
        if bootstrap_metrics is None:
            bootstrap_metrics = ("auroc", "auprc", "brier", "ece")

        display_name = model_display_name or self.__class__.__name__
        safe_display_name = "_".join(display_name.lower().split())

        threshold = self.threshold
        raw_probs = self._positive_class_probs(X_test)

        calibrator_tuple = None
        if calibration_method is not None:
            if X_calibration is None or Y_calibration is None:
                raise ValueError("X_calibration and Y_calibration are required when calibration_method is set")
            calibrator_tuple = self._fit_probability_calibrator(calibration_method, X_calibration, Y_calibration)
            probs = self._apply_probability_calibrator(raw_probs, calibrator_tuple)
            threshold = self._calibrated_threshold(threshold, calibrator_tuple)
        else:
            probs = raw_probs

        y_pred = (probs >= threshold).astype(int)

        results: Dict[str, Any] = {
            "threshold": float(threshold),
            "window_level": {},
            "patient_level": {},
            "bootstrap_ci": {},
        }

        if calibrator_tuple is not None:
            print(f"Applied probability calibration: {calibrator_tuple[0]}")
            results["calibration_method"] = calibrator_tuple[0]

        metric_fn_map = {
            "auroc": (lambda yt, ys: roc_auc_score(yt, ys), True),
            "auprc": (lambda yt, ys: average_precision_score(yt, ys), False),
            "brier": (lambda yt, ys: brier_score_loss(yt, ys), False),
            "ece": (lambda yt, ys: compute_expected_calibration_error(yt, ys, n_bins=ece_bins), False),
        }

        print(f"The threshold is set to {threshold}\n")
        if show_window_level:
            print("Classification Report:")
            print(classification_report(Y_test, y_pred, zero_division=0))
            print("Confusion Matrix:")
            print(confusion_matrix(Y_test, y_pred))

            window_metrics: Dict[str, Any] = {
                "classification_report": classification_report(Y_test, y_pred, output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(Y_test, y_pred).tolist(),
                "auprc": float(average_precision_score(Y_test, probs)),
            }

            if np.unique(Y_test).size < 2:
                print("ROC AUC Score: n/a (single class)")
                window_metrics["auroc"] = None
            else:
                auroc = float(roc_auc_score(Y_test, probs))
                print("ROC AUC Score:")
                print(auroc)
                window_metrics["auroc"] = auroc

            print("PR AUC Score:")
            print(window_metrics["auprc"])

            if show_brier_score:
                brier = float(brier_score_loss(Y_test, probs))
                print("Brier Score:")
                print(brier)
                window_metrics["brier"] = brier

            if show_ece:
                ece = float(compute_expected_calibration_error(Y_test, probs, n_bins=ece_bins))
                print(f"ECE (bins={ece_bins}):")
                print(ece)
                window_metrics["ece"] = ece

            if save_reliability_plots_flag:
                reliability_path = save_reliability_plot(
                    y_true=Y_test,
                    y_prob=probs,
                    output_path=f"{reliability_plots_dir}/{safe_display_name}_{reliability_plot_prefix}_window_reliability.png",
                    title=f"{display_name} Window-level Reliability Diagram",
                    n_bins=ece_bins,
                )
                print(f"Saved window-level reliability plot to: {reliability_path}")
                window_metrics["reliability_plot_path"] = reliability_path

            if compute_bootstrap_ci_flag:
                window_bootstrap = {}
                for metric_name in bootstrap_metrics:
                    metric_key = metric_name.strip().lower()
                    if metric_key not in metric_fn_map:
                        continue
                    metric_fn, require_both_classes = metric_fn_map[metric_key]
                    ci = bootstrap_metric_ci(
                        y_true=Y_test,
                        y_score=probs,
                        metric_fn=metric_fn,
                        n_bootstrap=n_bootstrap,
                        confidence_level=confidence_level,
                        random_state=bootstrap_random_state,
                        require_both_classes=require_both_classes,
                    )
                    window_bootstrap[metric_key] = ci
                    print(f"Window-level bootstrap {metric_key} CI: {ci}")

                results["bootstrap_ci"]["window_level"] = window_bootstrap

            if compute_delong_flag:
                if delong_reference_probs is None:
                    raise ValueError("delong_reference_probs is required when compute_delong_flag=True")
                if np.asarray(delong_reference_probs).shape[0] != np.asarray(Y_test).shape[0]:
                    raise ValueError("delong_reference_probs length must match Y_test length")

                if np.unique(Y_test).size < 2:
                    print("DeLong test skipped: Y_test has a single class")
                    window_metrics["delong"] = None
                else:
                    delong_result = delong_roc_test(
                        y_true=Y_test,
                        pred_a=probs,
                        pred_b=np.asarray(delong_reference_probs, dtype=np.float64),
                        confidence_level=confidence_level,
                    )
                    print(f"DeLong test against {delong_reference_name}: {delong_result}")
                    window_metrics["delong"] = delong_result

            results["window_level"] = window_metrics

        if group_patient_ids_test is not None and show_patient_level:
            group_patient_ids_test = np.asarray(group_patient_ids_test)

            patient_ids, y_true_patient, y_score_patient = build_patient_level_scores_from_probs(
                Y_test,
                group_patient_ids_test,
                probs,
                consecutive_windows,
            )
            y_pred_patient = np.array(
                [
                    self._has_consecutive_windows(probs[group_patient_ids_test == pid], threshold, consecutive_windows)
                    for pid in patient_ids
                ],
                dtype=np.int8,
            )

            print("\nPatient-level evaluation:")
            print(f"Patients evaluated: {len(patient_ids)}")
            print(f"Patient alert rule: {consecutive_windows} consecutive windows")
            print("Patient-level Classification Report:")
            print(classification_report(y_true_patient, y_pred_patient, zero_division=0))
            print("Patient-level Confusion Matrix:")
            print(confusion_matrix(y_true_patient, y_pred_patient))

            patient_metrics: Dict[str, Any] = {
                "classification_report": classification_report(y_true_patient, y_pred_patient, output_dict=True, zero_division=0),
                "confusion_matrix": confusion_matrix(y_true_patient, y_pred_patient).tolist(),
                "auprc": float(average_precision_score(y_true_patient, y_score_patient)),
            }

            if np.unique(y_true_patient).size < 2:
                print("Patient-level ROC AUC Score: n/a (single class)")
                patient_metrics["auroc"] = None
            else:
                patient_auroc = float(roc_auc_score(y_true_patient, y_score_patient))
                print("Patient-level ROC AUC Score:")
                print(patient_auroc)
                patient_metrics["auroc"] = patient_auroc

            print("Patient-level PR AUC Score:")
            print(patient_metrics["auprc"])

            if show_brier_score:
                patient_brier = float(brier_score_loss(y_true_patient, y_score_patient))
                print("Patient-level Brier Score:")
                print(patient_brier)
                patient_metrics["brier"] = patient_brier

            if show_ece:
                patient_ece = float(compute_expected_calibration_error(y_true_patient, y_score_patient, n_bins=ece_bins))
                print(f"Patient-level ECE (bins={ece_bins}):")
                print(patient_ece)
                patient_metrics["ece"] = patient_ece

            if save_reliability_plots_flag:
                patient_reliability_path = save_reliability_plot(
                    y_true=y_true_patient,
                    y_prob=y_score_patient,
                    output_path=f"{reliability_plots_dir}/{safe_display_name}_{reliability_plot_prefix}_patient_reliability.png",
                    title=f"{display_name} Patient-level Reliability Diagram",
                    n_bins=ece_bins,
                )
                print(f"Saved patient-level reliability plot to: {patient_reliability_path}")
                patient_metrics["reliability_plot_path"] = patient_reliability_path

            if compute_bootstrap_ci_flag:
                patient_bootstrap = {}
                for metric_name in bootstrap_metrics:
                    metric_key = metric_name.strip().lower()
                    if metric_key not in metric_fn_map:
                        continue
                    metric_fn, require_both_classes = metric_fn_map[metric_key]
                    ci = bootstrap_metric_ci(
                        y_true=y_true_patient,
                        y_score=y_score_patient,
                        metric_fn=metric_fn,
                        n_bootstrap=n_bootstrap,
                        confidence_level=confidence_level,
                        random_state=bootstrap_random_state,
                        require_both_classes=require_both_classes,
                    )
                    patient_bootstrap[metric_key] = ci
                    print(f"Patient-level bootstrap {metric_key} CI: {ci}")

                results["bootstrap_ci"]["patient_level"] = patient_bootstrap

            if compute_physionet_utility_flag:
                physionet_utility = compute_physionet_normalized_utility(
                    y_true=Y_test,
                    y_pred=y_pred,
                    group_patient_ids=group_patient_ids_test,
                )
                print("PhysioNet normalized utility:")
                print(physionet_utility)
                patient_metrics["physionet_normalized_utility"] = physionet_utility

            results["patient_level"] = patient_metrics

        return results
