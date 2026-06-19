from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from predict_cli import predict_patient


def _load_test_patient_ids(path: Path) -> list[str] | None:
    if not path.exists():
        return None
    values = np.load(path, allow_pickle=True)
    return [str(value) for value in np.unique(values)]


def _candidate_frame(patient_df: pd.DataFrame, is_septic: bool, min_rows: int) -> pd.DataFrame | None:
    patient_df = patient_df.sort_values("Hour", kind="mergesort") if "Hour" in patient_df.columns else patient_df
    patient_df = patient_df.reset_index(drop=True)

    if is_septic:
        onset_positions = np.flatnonzero(patient_df["SepsisLabel"].to_numpy(dtype=int) == 1)
        if onset_positions.size == 0:
            return None
        onset_idx = int(onset_positions[0])
        if onset_idx < min_rows:
            return None
        return patient_df.iloc[:onset_idx].copy()

    if len(patient_df) < min_rows:
        return None
    return patient_df.copy()


def _prediction_summary(result: dict[str, Any], actual_has_sepsis: bool) -> dict[str, Any]:
    predicted_positive = bool(result["sepsis_alert"])
    if predicted_positive and actual_has_sepsis:
        outcome = "true_positive"
    elif not predicted_positive and not actual_has_sepsis:
        outcome = "true_negative"
    elif predicted_positive and not actual_has_sepsis:
        outcome = "false_positive"
    else:
        outcome = "false_negative"

    return {
        "outcome": outcome,
        "patient_id": result["patient_id"],
        "actual_has_sepsis": bool(actual_has_sepsis),
        "predicted_alert": predicted_positive,
        "patient_score_percent": result["patient_score_percent"],
        "display_risk_percent": result["display_risk_percent"],
        "display_threshold_percent": result["display_threshold_percent"],
        "risk_category": result["risk_category"],
        "threshold_percent": result["threshold_percent"],
        "alert_margin_percent_points": result["alert_margin_percent_points"],
        "alert_strength_percent": result["alert_strength_percent"],
        "windows_analyzed": result["windows_analyzed"],
        "threshold": result["threshold"],
        "consecutive_windows": result["consecutive_windows"],
    }


def create_examples(
    dataset_path: Path,
    model_path: Path,
    preprocessing_path: Path | None,
    output_dir: Path,
    test_patient_ids_path: Path,
    unet_checkpoint_path: Path | None,
    consecutive_windows: int,
    min_rows: int,
) -> dict[str, Any]:
    df = pd.read_csv(dataset_path, dtype={"Patient_ID": str}).drop(columns=["Unnamed: 0"], errors="ignore")
    test_patient_ids = _load_test_patient_ids(test_patient_ids_path)
    if test_patient_ids is not None:
        df = df[df["Patient_ID"].astype(str).isin(test_patient_ids)]

    output_dir.mkdir(parents=True, exist_ok=True)
    found: dict[str, Any] = {}

    for patient_id, patient_df in df.groupby("Patient_ID", sort=False):
        actual_has_sepsis = bool(patient_df["SepsisLabel"].fillna(0).astype(int).any())
        candidate = _candidate_frame(patient_df, actual_has_sepsis, min_rows=min_rows)
        if candidate is None:
            continue

        temp_csv = output_dir / f"candidate_{patient_id}.csv"
        candidate.to_csv(temp_csv, index=False)
        try:
            result = predict_patient(
                model_artifact_path=model_path,
                preprocessing_artifact_path=preprocessing_path,
                patient_csv_path=temp_csv,
                patient_id=str(patient_id),
                consecutive_windows_override=consecutive_windows,
                unet_checkpoint_path=unet_checkpoint_path,
                device="cpu",
            )
        except Exception:
            temp_csv.unlink(missing_ok=True)
            continue

        summary = _prediction_summary(result, actual_has_sepsis)
        temp_csv.unlink(missing_ok=True)

        if summary["outcome"] not in {"true_positive", "true_negative"}:
            continue

        final_csv = output_dir / f"{summary['outcome']}_patient_{patient_id}.csv"
        candidate.to_csv(final_csv, index=False)
        summary["csv_path"] = str(final_csv)
        summary["full_prediction"] = result
        found[summary["outcome"]] = summary

        if "true_positive" in found and "true_negative" in found:
            break

    output_path = output_dir / "example_predictions.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(found, f, indent=2)
    found["summary_path"] = str(output_path)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Create one true-positive and one true-negative CLI demo example.")
    parser.add_argument("--dataset", type=Path, default=Path("Data/Dataset.csv"))
    parser.add_argument("--model", type=Path, default=Path("Results/with_missingness_indicators/models/xgboost.pkl"))
    parser.add_argument("--preprocessing", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("Results/with_missingness_indicators/user_examples"))
    parser.add_argument(
        "--test-patient-ids",
        type=Path,
        default=Path("Results/with_missingness_indicators/cache/tabular/group_patient_ids_test.npy"),
    )
    parser.add_argument("--unet-checkpoint", type=Path, default=None)
    parser.add_argument("--consecutive-windows", type=int, default=3)
    parser.add_argument("--min-rows", type=int, default=22)
    args = parser.parse_args()

    examples = create_examples(
        dataset_path=args.dataset,
        model_path=args.model,
        preprocessing_path=args.preprocessing,
        output_dir=args.output_dir,
        test_patient_ids_path=args.test_patient_ids,
        unet_checkpoint_path=args.unet_checkpoint,
        consecutive_windows=args.consecutive_windows,
        min_rows=args.min_rows,
    )
    print(json.dumps(examples, indent=2))


if __name__ == "__main__":
    main()
