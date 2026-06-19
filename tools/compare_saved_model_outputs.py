from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from MachineLearning.patient_aggregation import build_patient_level_scores_from_probs
from Utils.model_artifacts import load_model_artifact


DEFAULT_RUN_DIR = ROOT / "Results" / "with_missingness_indicators"


def _positive_probs_from_artifact(artifact, X: np.ndarray, calibrated: bool) -> np.ndarray:
    model = artifact["model"]
    probs = model._positive_class_probs(X)
    if calibrated and artifact.get("calibrator") is not None:
        probs = model._apply_probability_calibrator(probs, artifact["calibrator"])
    return np.asarray(probs, dtype=np.float64)


def _patient_predictions(
    probs: np.ndarray,
    y: np.ndarray,
    group_ids: np.ndarray,
    threshold: float,
    consecutive_windows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    patient_ids, y_true_patient, y_score_patient = build_patient_level_scores_from_probs(
        y,
        group_ids,
        probs,
        consecutive_windows,
    )

    y_pred_patient = []
    for patient_id in patient_ids:
        patient_probs = probs[group_ids == patient_id]
        if consecutive_windows <= 1 or patient_probs.size < consecutive_windows:
            y_pred_patient.append(int(np.any(patient_probs >= threshold)))
            continue

        run = 0
        alert = 0
        for prob in patient_probs:
            if prob >= threshold:
                run += 1
                if run >= consecutive_windows:
                    alert = 1
                    break
            else:
                run = 0
        y_pred_patient.append(alert)

    return patient_ids, y_true_patient, y_score_patient, np.asarray(y_pred_patient, dtype=np.int8)


def _metric_block(name: str, y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray) -> list[str]:
    lines = [f"{name}"]
    if np.unique(y_true).size >= 2:
        lines.append(f"  AUROC: {roc_auc_score(y_true, y_score):.6f}")
    else:
        lines.append("  AUROC: n/a")
    lines.append(f"  AUPRC: {average_precision_score(y_true, y_score):.6f}")
    lines.append(f"  Brier: {brier_score_loss(y_true, y_score):.6f}")
    lines.append(f"  Precision: {precision_score(y_true, y_pred, zero_division=0):.6f}")
    lines.append(f"  Recall: {recall_score(y_true, y_pred, zero_division=0):.6f}")
    lines.append(f"  Confusion matrix: {confusion_matrix(y_true, y_pred).tolist()}")
    return lines


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Compare saved RF/XGBoost outputs for one experiment folder.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Experiment folder, e.g. Results/with_missingness_indicators.",
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir
    models_dir = results_dir / "models"
    cache_dir = results_dir / "cache" / "tabular"
    report_path = results_dir / "model_output_comparison.txt"
    diff_csv_path = results_dir / "model_output_window_differences.csv"

    rf_path = models_dir / "random_forest.pkl"
    xgb_path = models_dir / "xgboost.pkl"
    if not rf_path.exists() or not xgb_path.exists():
        raise FileNotFoundError(
            f"Expected both {rf_path} and {xgb_path}"
        )

    X_test = np.load(cache_dir / "X_test.npy", mmap_mode="r")
    y_test = np.load(cache_dir / "Y_test.npy")
    group_ids = np.load(cache_dir / "group_patient_ids_test.npy")

    rf_artifact = load_model_artifact(rf_path)
    xgb_artifact = load_model_artifact(xgb_path)

    consecutive_windows = int(rf_artifact.get("metadata", {}).get("consecutive_windows", 3))
    rf_threshold = float(rf_artifact["threshold"])
    xgb_threshold = float(xgb_artifact["threshold"])

    rf_raw = _positive_probs_from_artifact(rf_artifact, X_test, calibrated=False)
    xgb_raw = _positive_probs_from_artifact(xgb_artifact, X_test, calibrated=False)
    rf_cal = _positive_probs_from_artifact(rf_artifact, X_test, calibrated=True)
    xgb_cal = _positive_probs_from_artifact(xgb_artifact, X_test, calibrated=True)

    rf_pids, y_patient, rf_patient_score, rf_patient_pred = _patient_predictions(
        rf_cal,
        y_test,
        group_ids,
        rf_threshold,
        consecutive_windows,
    )
    xgb_pids, y_patient_xgb, xgb_patient_score, xgb_patient_pred = _patient_predictions(
        xgb_cal,
        y_test,
        group_ids,
        xgb_threshold,
        consecutive_windows,
    )
    if not np.array_equal(rf_pids, xgb_pids) or not np.array_equal(y_patient, y_patient_xgb):
        raise ValueError("Patient arrays do not align between RF and XGBoost")

    raw_corr = float(np.corrcoef(rf_raw, xgb_raw)[0, 1])
    cal_corr = float(np.corrcoef(rf_cal, xgb_cal)[0, 1])
    patient_corr = float(np.corrcoef(rf_patient_score, xgb_patient_score)[0, 1])

    abs_diff = np.abs(rf_cal - xgb_cal)
    top_idx = np.argsort(abs_diff)[::-1][:200]
    pd.DataFrame(
        {
            "row_index": top_idx,
            "patient_id": group_ids[top_idx],
            "y_true_window": y_test[top_idx],
            "rf_raw_prob": rf_raw[top_idx],
            "xgb_raw_prob": xgb_raw[top_idx],
            "rf_calibrated_prob": rf_cal[top_idx],
            "xgb_calibrated_prob": xgb_cal[top_idx],
            "abs_calibrated_diff": abs_diff[top_idx],
        }
    ).to_csv(diff_csv_path, index=False)

    report = [
        "Saved model output comparison",
        "=" * 36,
        f"X_test shape: {tuple(X_test.shape)}",
        f"Window labels: positives={int(np.sum(y_test))}, total={len(y_test)}",
        f"Patients: positives={int(np.sum(y_patient))}, total={len(y_patient)}",
        f"Consecutive-window rule: {consecutive_windows}",
        "",
        "Thresholds",
        f"  Random Forest threshold: {rf_threshold:.10f}",
        f"  XGBoost threshold:       {xgb_threshold:.10f}",
        "",
        "Window-level probability similarity",
        f"  Raw probability Pearson corr:        {raw_corr:.8f}",
        f"  Raw mean absolute difference:        {np.mean(np.abs(rf_raw - xgb_raw)):.8f}",
        f"  Raw max absolute difference:         {np.max(np.abs(rf_raw - xgb_raw)):.8f}",
        f"  Calibrated probability Pearson corr: {cal_corr:.8f}",
        f"  Calibrated mean abs difference:      {np.mean(abs_diff):.8f}",
        f"  Calibrated max abs difference:       {np.max(abs_diff):.8f}",
        "",
        "Patient-level score similarity",
        f"  Patient score Pearson corr:          {patient_corr:.8f}",
        f"  Patient mean absolute difference:    {np.mean(np.abs(rf_patient_score - xgb_patient_score)):.8f}",
        f"  Patient max absolute difference:     {np.max(np.abs(rf_patient_score - xgb_patient_score)):.8f}",
        f"  Same patient verdicts:               {int(np.sum(rf_patient_pred == xgb_patient_pred))}/{len(y_patient)}",
        "",
    ]
    report.extend(_metric_block("Random Forest patient-level", y_patient, rf_patient_score, rf_patient_pred))
    report.append("")
    report.extend(_metric_block("XGBoost patient-level", y_patient, xgb_patient_score, xgb_patient_pred))
    report.extend(
        [
            "",
            f"Top window-level disagreements CSV: {diff_csv_path}",
        ]
    )

    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote report: {report_path}")
    print(f"Wrote CSV:    {diff_csv_path}")
    print("\n".join(report[:28]))


if __name__ == "__main__":
    main()
