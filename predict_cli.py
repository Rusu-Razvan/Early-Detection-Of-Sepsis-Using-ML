from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd
import shap

from Data.DataLoader import FEATURE_COLUMNS
from Data.DataPreprocessing import DataPreprocessor
from Utils.model_artifacts import load_model_artifact, load_preprocessing_artifact
from Utils.interpretability import explain_prediction_windows


AGGREGATION_LABELS = {
    "mean": "average value",
    "std": "variability",
    "min": "lowest value",
    "max": "highest value",
    "last": "latest value",
    "delta": "change over the window",
    "last_vs_mean": "latest value compared with the average",
    "slope": "trend over time",
    "median": "median value",
    "iqr": "spread of values",
    "last_vs_max": "latest value compared with the maximum",
    "deterioration_rate": "change between the first and second half of the window",
    "cv": "relative variability",
    "above_mean_fraction": "time spent above the window average",
}


CLINICAL_LABELS = {
    "HR": "Heart rate",
    "O2Sat": "Oxygen saturation",
    "Temp": "Temperature",
    "SBP": "Systolic blood pressure",
    "MAP": "Mean arterial pressure",
    "DBP": "Diastolic blood pressure",
    "Resp": "Respiratory rate",
    "EtCO2": "End-tidal CO2",
    "BaseExcess": "Base excess",
    "HCO3": "Bicarbonate",
    "FiO2": "Inspired oxygen fraction",
    "pH": "pH",
    "PaCO2": "Arterial CO2 pressure",
    "SaO2": "Arterial oxygen saturation",
    "AST": "AST",
    "BUN": "Blood urea nitrogen",
    "Alkalinephos": "Alkaline phosphatase",
    "Calcium": "Calcium",
    "Chloride": "Chloride",
    "Creatinine": "Creatinine",
    "Bilirubin_direct": "Direct bilirubin",
    "Glucose": "Glucose",
    "Lactate": "Lactate",
    "Magnesium": "Magnesium",
    "Phosphate": "Phosphate",
    "Potassium": "Potassium",
    "Bilirubin_total": "Total bilirubin",
    "TroponinI": "Troponin I",
    "Hct": "Hematocrit",
    "Hgb": "Hemoglobin",
    "PTT": "PTT coagulation test",
    "WBC": "White blood cell count",
    "Fibrinogen": "Fibrinogen",
    "Platelets": "Platelets",
    "Age": "Age",
    "Gender": "Gender",
}


FEATURE_SUFFIXES = sorted(
    list(AGGREGATION_LABELS) + ["missing_fraction", "max_gap", "last_gap"],
    key=len,
    reverse=True,
)


RISK_CATEGORY_LABELS = {
    "low": "low",
    "moderate": "moderate",
    "high": "high",
}


CLINICAL_REFERENCE_HINTS = {
    "HR": {"high": 100.0, "unit": "beats/min"},
    "Resp": {"high": 22.0, "unit": "breaths/min"},
    "Temp": {"low": 36.0, "high": 38.0, "unit": "C"},
    "O2Sat": {"low": 92.0, "unit": "%"},
    "SBP": {"low": 90.0, "unit": "mmHg"},
    "MAP": {"low": 65.0, "unit": "mmHg"},
    "DBP": {"low": 60.0, "unit": "mmHg"},
    "Lactate": {"high": 2.0, "unit": "mmol/L"},
    "WBC": {"low": 4.0, "high": 12.0, "unit": "10^9/L"},
    "Creatinine": {"high": 1.3, "unit": "mg/dL"},
    "Bilirubin_total": {"high": 1.2, "unit": "mg/dL"},
    "Platelets": {"low": 150.0, "unit": "10^9/L"},
    "pH": {"low": 7.35, "high": 7.45, "unit": ""},
}


def _load_patient_frame(path: Path, patient_id: str | None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Patient CSV not found: {path}")

    df = pd.read_csv(path, dtype={"Patient_ID": str})
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    selected_patient_id = patient_id

    if "Patient_ID" in df.columns:
        patient_ids = sorted(df["Patient_ID"].dropna().astype(str).unique())
        if patient_id is None and len(patient_ids) > 1:
            raise ValueError(
                "The CSV contains multiple Patient_ID values. Pass --patient-id to choose one."
            )
        if patient_id is None and len(patient_ids) == 1:
            selected_patient_id = patient_ids[0]
        if patient_id is not None:
            df = df[df["Patient_ID"].astype(str) == str(patient_id)]
            if df.empty:
                raise ValueError(f"No rows found for Patient_ID={patient_id}")

    missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "The patient CSV is missing required clinical columns: "
            + ", ".join(missing_columns)
        )

    for column in FEATURE_COLUMNS:
        original_non_missing = df[column].notna()
        converted = pd.to_numeric(df[column], errors="coerce")
        invalid_mask = original_non_missing & converted.isna()
        if invalid_mask.any():
            bad_values = df.loc[invalid_mask, column].astype(str).unique()[:5]
            raise ValueError(
                f"Column {column!r} contains non-numeric values: "
                + ", ".join(bad_values)
            )
        df[column] = converted

    if "Hour" in df.columns:
        df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce")
        if df["Hour"].notna().all():
            df = df.sort_values("Hour", kind="mergesort")

    if selected_patient_id is not None:
        df.attrs["selected_patient_id"] = selected_patient_id

    return df.reset_index(drop=True)


def _validate_prediction_options(threshold: float, consecutive_windows: int) -> None:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Threshold must be between 0 and 1, got {threshold}")
    if consecutive_windows < 1:
        raise ValueError(f"consecutive_windows must be >= 1, got {consecutive_windows}")


def _patient_score_from_window_probs(probs: np.ndarray, consecutive_windows: int) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    if probs.size == 0:
        raise ValueError("No window probabilities were produced")
    if consecutive_windows <= 1 or probs.size < consecutive_windows:
        return float(np.max(probs))

    scores = [
        float(np.min(probs[start:start + consecutive_windows]))
        for start in range(probs.size - consecutive_windows + 1)
    ]
    return float(max(scores))


def _patient_score_details(probs: np.ndarray, consecutive_windows: int) -> tuple[float, int, int]:
    probs = np.asarray(probs, dtype=np.float64)
    if probs.size == 0:
        raise ValueError("No window probabilities were produced")
    if consecutive_windows <= 1 or probs.size < consecutive_windows:
        idx = int(np.argmax(probs))
        return float(probs[idx]), idx, idx

    best_score = float("-inf")
    best_start = 0
    for start in range(probs.size - consecutive_windows + 1):
        window_scores = probs[start:start + consecutive_windows]
        score = float(np.min(window_scores))
        if score > best_score:
            best_score = score
            best_start = start
    critical_offset = int(np.argmin(probs[best_start:best_start + consecutive_windows]))
    critical_idx = best_start + critical_offset
    return best_score, best_start, critical_idx


def _has_consecutive_alert(probs: np.ndarray, threshold: float, consecutive_windows: int) -> bool:
    if consecutive_windows <= 1 or probs.size < consecutive_windows:
        return bool(np.any(probs >= threshold))

    run = 0
    for prob in probs:
        if prob >= threshold:
            run += 1
            if run >= consecutive_windows:
                return True
        else:
            run = 0
    return False


def _threshold_relative_strength(score: float, threshold: float, alert: bool) -> float:
    if alert:
        if threshold >= 1.0:
            return 100.0
        return float(np.clip((score - threshold) / (1.0 - threshold) * 100.0, 0.0, 100.0))

    if threshold <= 0.0:
        return 100.0
    return float(np.clip((threshold - score) / threshold * 100.0, 0.0, 100.0))


def _map_score_to_display_percent(score: float, threshold: float) -> float:
    score = float(np.clip(score, 0.0, 1.0))
    threshold = float(np.clip(threshold, 1e-8, 1.0 - 1e-8))
    if score <= threshold:
        return float(np.clip(50.0 * score / threshold, 0.0, 50.0))
    return float(np.clip(50.0 + 50.0 * (score - threshold) / (1.0 - threshold), 50.0, 100.0))


def _risk_category(display_percent: float) -> str:
    if display_percent < 30:
        return "low"
    if display_percent < 60:
        return "moderate"
    return "high"


def _clinical_value_phrase(base: str, value: float) -> str | None:
    hint = CLINICAL_REFERENCE_HINTS.get(base)
    if hint is None or not np.isfinite(value):
        return None

    unit = hint.get("unit", "")
    unit_text = f" {unit}" if unit else ""
    low = hint.get("low")
    high = hint.get("high")
    if low is not None and value < low:
        return f"{value:.3g}{unit_text}, below the usual reference range"
    if high is not None and value > high:
        return f"{value:.3g}{unit_text}, above the usual reference range"
    if low is not None or high is not None:
        return f"{value:.3g}{unit_text}, inside the simple reference range used by this report"
    return f"{value:.3g}{unit_text}"


def _parse_feature_name(feature_name: str) -> tuple[str, str | None]:
    for suffix in FEATURE_SUFFIXES:
        marker = f"_{suffix}"
        if feature_name.endswith(marker):
            return feature_name[: -len(marker)], suffix
    return feature_name, None


def _display_feature_name(feature_name: str) -> str:
    base, suffix = _parse_feature_name(feature_name)
    label = CLINICAL_LABELS.get(base, base.replace("_", " "))
    if suffix is None:
        return label
    if suffix == "missing_fraction":
        return f"{label}: missing values"
    if suffix == "max_gap":
        return f"{label}: longest time without measurement"
    if suffix == "last_gap":
        return f"{label}: time since last measurement"
    return f"{label}: {AGGREGATION_LABELS.get(suffix, suffix.replace('_', ' '))}"


def _human_feature_explanation(item: Dict[str, Any]) -> str:
    base, suffix = _parse_feature_name(item["feature"])
    label = CLINICAL_LABELS.get(base, base.replace("_", " "))
    value = float(item["value"])
    direction = "increased" if item["direction"] == "increases_risk" else "reduced"
    clinical_value = _clinical_value_phrase(base, value)

    if suffix == "max_gap":
        reason = f"{label} was not measured for up to {value:.0f} hours in the analyzed window"
    elif suffix == "last_gap":
        reason = f"{label} had not been measured for {value:.0f} hours at the end of the analyzed window"
    elif suffix == "missing_fraction":
        reason = f"{label} was missing in {value * 100:.0f}% of the analyzed window"
    elif suffix == "max":
        value_text = clinical_value or f"{value:.3g}"
        reason = f"{label} reached a maximum value of {value_text}"
    elif suffix == "min":
        value_text = clinical_value or f"{value:.3g}"
        reason = f"{label} reached a minimum value of {value_text}"
    elif suffix == "last":
        value_text = clinical_value or f"{value:.3g}"
        reason = f"{label} had a latest value of {value_text}"
    elif suffix == "mean":
        value_text = clinical_value or f"{value:.3g}"
        reason = f"{label} had an average value of {value_text}"
    elif suffix == "slope":
        trend = "increasing" if value > 0 else "decreasing"
        reason = f"{label} showed a {trend} trend over the analyzed window"
    elif suffix == "delta":
        trend = "increased" if value > 0 else "decreased"
        reason = f"{label} {trend} by {abs(value):.3g} over the analyzed window"
    elif suffix == "deterioration_rate":
        trend = "higher" if value > 0 else "lower"
        reason = f"{label} was {trend} in the second half of the analyzed window"
    else:
        reason = f"{_display_feature_name(item['feature'])} had value {value:.3g}"

    return f"{reason}; this {direction} the model risk score."


def _enrich_local_explanation(local_explanation: Dict[str, Any] | None) -> Dict[str, Any] | None:
    if local_explanation is None:
        return None
    enriched = dict(local_explanation)
    enriched_features = []
    for item in local_explanation.get("top_features", []):
        enriched_item = dict(item)
        enriched_item["display_name"] = _display_feature_name(item["feature"])
        enriched_item["human_explanation"] = _human_feature_explanation(item)
        enriched_features.append(enriched_item)
    enriched["top_features"] = enriched_features
    if "focused_feature_names" in enriched:
        enriched["focused_display_feature_names"] = [
            _display_feature_name(feature)
            for feature in enriched["focused_feature_names"]
        ]
    return enriched


def _format_shap_axis(max_ticks: int = 5) -> None:
    ax = plt.gca()
    ax.xaxis.set_major_locator(MaxNLocator(nbins=max_ticks, prune=None))
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-3, 3))
    ax.xaxis.set_major_formatter(formatter)
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3), useMathText=True)
    ax.tick_params(axis="x", labelsize=10, pad=6)
    ax.tick_params(axis="y", labelsize=11)
    left, right = ax.get_xlim()
    width = right - left
    if np.isfinite(width) and width > 0:
        ax.set_xlim(left - width * 0.08, right + width * 0.08)


def _local_focused_explanation(explanation: Dict[str, Any], top_n: int) -> shap.Explanation | None:
    feature_names = explanation.get("focused_display_feature_names") or explanation.get("focused_feature_names")
    shap_values = explanation.get("focused_shap_values")
    feature_values = explanation.get("focused_feature_values")
    base_values = explanation.get("focused_base_values")
    if not feature_names or shap_values is None or feature_values is None or base_values is None:
        return None

    max_features = min(top_n, len(feature_names))
    return shap.Explanation(
        values=np.asarray(shap_values, dtype=np.float64)[:, :max_features],
        base_values=np.asarray(base_values, dtype=np.float64),
        data=np.asarray(feature_values, dtype=np.float64)[:, :max_features],
        feature_names=list(feature_names[:max_features]),
    )


def _save_interpretability_plots(
    result: Dict[str, Any],
    patient_df: pd.DataFrame,
    output_dir: Path,
    top_n: int,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    explanation = result.get("local_explanation") or {}
    top_features = explanation.get("top_features") or []

    if top_features:
        plot_features = top_features[:top_n]
        labels = [item["display_name"] for item in plot_features]
        values = [float(item["shap_value"]) for item in plot_features]
        colors = ["#c2410c" if value > 0 else "#2563eb" for value in values]
        fig_height = max(4.0, 0.55 * len(values) + 1.5)
        fig, ax = plt.subplots(figsize=(10, fig_height))
        y_pos = np.arange(len(values))
        ax.barh(y_pos, values, color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP contribution")
        ax.set_title("Top local contributors to the model decision")
        fig.tight_layout()
        shap_path = output_dir / "local_shap_contributors.png"
        fig.savefig(shap_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths["local_shap_contributors"] = str(shap_path)

        mean_abs_values = []
        focused_explanation = _local_focused_explanation(explanation, top_n)
        if focused_explanation is not None:
            mean_abs_values = np.mean(np.abs(focused_explanation.values), axis=0)

            focused_bar_path = output_dir / f"patient_focused_global_bar_top_{top_n}_no_other_features.png"
            plt.figure(figsize=(12, max(5, 0.55 * len(focused_explanation.feature_names) + 2)))
            shap.plots.bar(focused_explanation, show=False, max_display=len(focused_explanation.feature_names))
            plt.title(f"Patient SHAP mean impact across windows (focused top {top_n})")
            plt.tight_layout()
            plt.savefig(focused_bar_path, dpi=300, bbox_inches="tight")
            plt.close()
            paths["patient_focused_global_bar"] = str(focused_bar_path)

            focused_beeswarm_path = output_dir / f"patient_focused_beeswarm_top_{top_n}_no_other_features.png"
            plt.figure(figsize=(16, max(7, 0.60 * len(focused_explanation.feature_names) + 3)))
            shap.plots.beeswarm(
                focused_explanation,
                show=False,
                max_display=len(focused_explanation.feature_names),
            )
            plt.title(f"Patient SHAP distribution across analyzed windows (focused top {top_n})")
            _format_shap_axis()
            plt.tight_layout()
            plt.savefig(focused_beeswarm_path, dpi=300, bbox_inches="tight")
            plt.close()
            paths["patient_focused_beeswarm"] = str(focused_beeswarm_path)

            selected_idx = int(explanation.get("explanation_index", 0))
            selected_idx = int(np.clip(selected_idx, 0, focused_explanation.values.shape[0] - 1))
            focused_waterfall_path = output_dir / f"patient_selected_window_waterfall_top_{top_n}_no_other_features.png"
            plt.figure(figsize=(12, max(7, 0.60 * len(focused_explanation.feature_names) + 3)))
            shap.plots.waterfall(
                focused_explanation[selected_idx],
                show=False,
                max_display=len(focused_explanation.feature_names),
            )
            plt.title(f"Selected window SHAP waterfall (focused top {top_n})")
            plt.tight_layout()
            plt.savefig(focused_waterfall_path, dpi=300, bbox_inches="tight")
            plt.close()
            paths["patient_selected_window_waterfall"] = str(focused_waterfall_path)

    base_features = []
    for item in top_features:
        base, _ = _parse_feature_name(item["feature"])
        if base in patient_df.columns and base not in base_features:
            base_features.append(base)
        if len(base_features) >= min(top_n, 6):
            break

    if base_features:
        x_axis = patient_df["Hour"] if "Hour" in patient_df.columns else np.arange(len(patient_df))
        fig, axes = plt.subplots(len(base_features), 1, figsize=(10, max(3, 2.2 * len(base_features))), sharex=True)
        if len(base_features) == 1:
            axes = [axes]
        for ax, feature in zip(axes, base_features):
            ax.plot(x_axis, patient_df[feature], marker="o", linewidth=1.5)
            ax.set_ylabel(CLINICAL_LABELS.get(feature, feature))
            ax.grid(alpha=0.25)
        axes[-1].set_xlabel("Hour" if "Hour" in patient_df.columns else "Row index")
        fig.suptitle("Patient trajectory for top clinical factors")
        fig.tight_layout()
        trends_path = output_dir / "patient_top_feature_trends.png"
        fig.savefig(trends_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths["patient_top_feature_trends"] = str(trends_path)

    return paths


def _infer_run_dir_from_model_artifact(model_artifact_path: Path) -> Path | None:
    model_path = Path(model_artifact_path)
    if model_path.parent.name == "models":
        return model_path.parent.parent
    return None


def _resolve_preprocessing_artifact_path(
    model_artifact_path: Path,
    preprocessing_artifact_path: Path | None,
) -> Path:
    if preprocessing_artifact_path is not None:
        return preprocessing_artifact_path

    run_dir = _infer_run_dir_from_model_artifact(model_artifact_path)
    if run_dir is not None:
        inferred_path = run_dir / "preprocessing" / "tabular_preprocessing.pkl"
        if inferred_path.exists():
            return inferred_path

    fallback_path = Path("Results/with_missingness_indicators/preprocessing/tabular_preprocessing.pkl")
    if fallback_path.exists():
        return fallback_path

    raise FileNotFoundError(
        "Could not infer the preprocessing artifact. Pass --preprocessing explicitly."
    )


def _resolve_unet_checkpoint_path(
    model_artifact_path: Path,
    unet_checkpoint_path: Path | None,
    checkpoint_name: str,
) -> Path:
    if unet_checkpoint_path is not None:
        return unet_checkpoint_path

    run_dir = _infer_run_dir_from_model_artifact(model_artifact_path)
    if run_dir is not None:
        return run_dir / "unet" / "checkpoints" / checkpoint_name

    return Path("Results/with_missingness_indicators/unet/checkpoints") / checkpoint_name


def predict_patient(
    model_artifact_path: Path,
    preprocessing_artifact_path: Path | None,
    patient_csv_path: Path,
    patient_id: str | None = None,
    threshold_override: float | None = None,
    consecutive_windows_override: int | None = None,
    unet_checkpoint_path: Path | None = None,
    device: str = "auto",
    explain_top: int = 10,
) -> Dict[str, Any]:
    preprocessing_artifact_path = _resolve_preprocessing_artifact_path(
        model_artifact_path,
        preprocessing_artifact_path,
    )
    model_artifact = load_model_artifact(model_artifact_path)
    preprocessing_artifact = load_preprocessing_artifact(preprocessing_artifact_path)

    input_kind = model_artifact["input_kind"]
    if input_kind not in {"tabular", "embedding"}:
        raise ValueError(
            "This CLI supports tabular and U-Net embedding model artifacts. "
            f"Artifact '{model_artifact_path}' has input_kind={input_kind!r}."
        )

    model = model_artifact["model"]
    metadata = dict(model_artifact.get("metadata") or {})
    consecutive_windows = int(
        consecutive_windows_override
        if consecutive_windows_override is not None
        else metadata.get("consecutive_windows", 3)
    )
    thresholds_by_rule = {
        str(key): float(value)
        for key, value in dict(metadata.get("thresholds_by_consecutive_windows") or {}).items()
    }
    saved_threshold = thresholds_by_rule.get(str(consecutive_windows), model_artifact["threshold"])
    threshold = float(threshold_override if threshold_override is not None else saved_threshold)
    _validate_prediction_options(threshold, consecutive_windows)

    process = DataPreprocessor(
        window_size=int(preprocessing_artifact["window_size"]),
        prediction_horizon=int(preprocessing_artifact["prediction_horizon"]),
        include_missingness_indicators=bool(
            preprocessing_artifact.get("include_missingness_indicators", True)
        ),
        window_mode=str(preprocessing_artifact.get("window_mode", "fixed")),
        min_history_hours=int(preprocessing_artifact.get("min_history_hours", 6)),
    )

    patient_df = _load_patient_frame(patient_csv_path, patient_id)
    selected_patient_id = patient_df.attrs.get("selected_patient_id", patient_id)
    if input_kind == "tabular":
        X_patient = process.create_prediction_windows_from_dataframe(
            patient_df,
            global_median=preprocessing_artifact["global_median"],
        )
    else:
        checkpoint_name = metadata.get("unet_checkpoint_name") or "unet_fast_patient_regularized.pt"
        checkpoint_path = _resolve_unet_checkpoint_path(
            model_artifact_path,
            unet_checkpoint_path,
            checkpoint_name,
        )
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Embedding prediction requires a U-Net checkpoint, but {checkpoint_path} was not found. "
                "Pass --unet-checkpoint explicitly."
            )

        from DeepLearning.unet_model import UNetModel

        X_sequence = process.create_sequence_prediction_windows_from_dataframe(
            patient_df,
            global_median=preprocessing_artifact["global_median"],
        )
        unet = UNetModel.from_checkpoint(checkpoint_path, device=device)
        X_patient = unet.extract_embeddings(X_sequence)

    expected_features = len(model_artifact["feature_names"])
    if X_patient.shape[1] != expected_features:
        raise ValueError(
            f"Feature mismatch: patient windows have {X_patient.shape[1]} columns, "
            f"model expects {expected_features}."
        )

    probs = model._positive_class_probs(X_patient)
    calibrator_tuple = model_artifact.get("calibrator")
    if calibrator_tuple is not None:
        probs = model._apply_probability_calibrator(probs, calibrator_tuple)

    patient_score, score_window_start, explanation_window_index = _patient_score_details(probs, consecutive_windows)
    alert = _has_consecutive_alert(probs, threshold, consecutive_windows)
    patient_score_percent = float(np.clip(patient_score * 100.0, 0.0, 100.0))
    display_risk_percent = _map_score_to_display_percent(patient_score, threshold)
    threshold_percent = float(np.clip(threshold * 100.0, 0.0, 100.0))
    alert_margin = float(patient_score - threshold)
    alert_margin_percent_points = alert_margin * 100.0
    alert_strength_percent = _threshold_relative_strength(patient_score, threshold, alert)

    local_explanation = None
    if explain_top > 0:
        feature_names = list(model_artifact["feature_names"])
        local_explanation = explain_prediction_windows(
            model=model,
            X_windows=X_patient,
            feature_names=feature_names,
            explanation_index=explanation_window_index,
            top_n_features=explain_top,
        )
        local_explanation = _enrich_local_explanation(local_explanation)
        if input_kind == "embedding":
            local_explanation["clinical_interpretability_note"] = (
                "This model uses U-Net decision embeddings, so the listed features are latent embedding "
                "dimensions rather than direct clinical variables. Use tabular Random Forest/XGBoost for "
                "clinically named SHAP factors."
            )

    return {
        "model": model_artifact["display_name"],
        "input_kind": input_kind,
        "patient_id": selected_patient_id,
        "rows_read": int(len(patient_df)),
        "windows_analyzed": int(X_patient.shape[0]),
        "window_size": int(process.window_size),
        "prediction_horizon": int(process.prediction_horizon),
        "window_mode": process.window_mode,
        "min_history_hours": int(process.min_history_hours),
        "threshold": threshold,
        "threshold_percent": threshold_percent,
        "consecutive_windows": consecutive_windows,
        "latest_window_probability": float(probs[-1]),
        "patient_score": patient_score,
        "patient_score_percent": patient_score_percent,
        "display_risk_percent": display_risk_percent,
        "display_threshold_percent": 50.0,
        "risk_category": _risk_category(display_risk_percent),
        "alert_margin": alert_margin,
        "alert_margin_percent_points": alert_margin_percent_points,
        "alert_strength_percent": alert_strength_percent,
        "sepsis_alert": bool(alert),
        "score_window_start_index": int(score_window_start),
        "explanation_window_index": int(explanation_window_index),
        "verdict": "ALERT: model score is above the learned alert threshold" if alert else "NO ALERT: model score is below the learned alert threshold",
        "interpretation_note": (
            "The displayed risk score is mapped so that the learned alert threshold is shown as 50%. "
            "The raw calibrated model score is kept separately because this task is highly imbalanced "
            "and the learned threshold can be far below 50%."
        ),
        "prediction_statement": (
            "The model estimates early sepsis risk from this patient history with a prediction "
            f"horizon of {int(process.prediction_horizon)} hours. In this dataset, "
            "positive labels are shifted earlier to support warning before the real onset."
        ),
        "top_window_probabilities": [float(value) for value in sorted(probs, reverse=True)[:5]],
        "local_explanation": local_explanation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict early sepsis risk for one patient history using a saved model artifact."
    )
    parser.add_argument("--model", type=Path, required=True, help="Path to Results/models/*.pkl")
    parser.add_argument(
        "--preprocessing",
        type=Path,
        default=None,
        help=(
            "Path to the saved tabular preprocessing artifact. "
            "If omitted, it is inferred from the selected model folder."
        ),
    )
    parser.add_argument("--patient-csv", type=Path, required=True, help="CSV with one patient's clinical history")
    parser.add_argument("--patient-id", type=str, default=None, help="Patient_ID to select if the CSV contains several patients")
    parser.add_argument("--threshold", type=float, default=None, help="Override the saved decision threshold")
    parser.add_argument("--consecutive-windows", type=int, default=None, help="Override the saved consecutive-window rule")
    parser.add_argument(
        "--unet-checkpoint",
        type=Path,
        default=None,
        help="Optional U-Net checkpoint override when the saved model expects U-Net embeddings",
    )
    parser.add_argument("--device", type=str, default="auto", help="Device for U-Net embedding extraction: auto, cpu, cuda")
    parser.add_argument("--explain-top", type=int, default=10, help="Show top N local SHAP contributors; use 0 to disable")
    parser.add_argument("--doctor-mode", action="store_true", help="Show raw SHAP values and engineered feature names")
    parser.add_argument("--save-plots", type=Path, default=None, help="Directory for local SHAP and patient trajectory plots")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")

    args = parser.parse_args()
    try:
        result = predict_patient(
            model_artifact_path=args.model,
            preprocessing_artifact_path=args.preprocessing,
            patient_csv_path=args.patient_csv,
            patient_id=args.patient_id,
            threshold_override=args.threshold,
            consecutive_windows_override=args.consecutive_windows,
            unet_checkpoint_path=args.unet_checkpoint,
            device=args.device,
            explain_top=args.explain_top,
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        else:
            print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    if args.save_plots is not None:
        patient_df_for_plots = _load_patient_frame(args.patient_csv, args.patient_id)
        plot_paths = _save_interpretability_plots(
            result=result,
            patient_df=patient_df_for_plots,
            output_dir=args.save_plots,
            top_n=max(args.explain_top, 1),
        )
        result["plot_paths"] = plot_paths

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("\nEarly sepsis prediction")
    print("=" * 32)
    print(f"Model: {result['model']}")
    print(f"Input kind: {result['input_kind']}")
    print(f"Rows read: {result['rows_read']}")
    print(f"Windows analyzed: {result['windows_analyzed']}")
    print(f"Window size: {result['window_size']} hours")
    print(f"Window mode: {result['window_mode']} (minimum history: {result['min_history_hours']} hours)")
    print(f"Prediction horizon: {result['prediction_horizon']} hours")
    print(f"Consecutive-window rule: {result['consecutive_windows']}")
    print(result["prediction_statement"])
    print(f"Displayed risk score: {result['display_risk_percent']:.2f}% ({result['risk_category']} risk)")
    print("Display scale: 0-30% low | 30-60% moderate | 60-100% high")
    print("On this display scale, the learned alert threshold is fixed at 50%.")
    print(f"Raw calibrated model score: {result['patient_score_percent']:.2f}%")
    print(f"Raw learned threshold: {result['threshold_percent']:.2f}%")
    print(f"Margin vs raw threshold: {result['alert_margin_percent_points']:+.2f} percentage points")
    print(f"Sepsis alert: {'YES' if result['sepsis_alert'] else 'NO'}")
    print(f"Threshold-relative alert strength: {result['alert_strength_percent']:.2f}%")
    print(f"Verdict: {result['verdict']}")
    print("Note: " + result["interpretation_note"])
    print("Top window scores: " + ", ".join(f"{p * 100:.2f}%" for p in result["top_window_probabilities"]))
    if result.get("local_explanation"):
        explanation = result["local_explanation"]
        print(f"\nMain reasons for the decision (window {result['explanation_window_index']}):")
        if explanation.get("clinical_interpretability_note"):
            print("Note: " + explanation["clinical_interpretability_note"])
        for item in explanation["top_features"]:
            print(f"- {item['human_explanation']}")
            if args.doctor_mode:
                direction = "increased risk" if item["direction"] == "increases_risk" else "decreased risk"
                print(
                    f"  technical: {item['feature']}, value={item['value']:.4g}, "
                    f"SHAP={item['shap_value']:+.6f} ({direction})"
                )

    if result.get("plot_paths"):
        print("\nSaved interpretability plots:")
        for name, path in result["plot_paths"].items():
            print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
