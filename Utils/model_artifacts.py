from __future__ import annotations

import pickle
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def save_pickle_artifact(payload: Dict[str, Any], path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(payload, f)
    return output_path


def load_pickle_artifact(path: str | Path) -> Dict[str, Any]:
    input_path = Path(path)
    with input_path.open("rb") as f:
        payload = pickle.load(f)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a dictionary artifact in {input_path}")
    return payload


def save_model_artifact(
    model: Any,
    path: str | Path,
    model_key: str,
    display_name: str,
    feature_names: list[str],
    input_kind: str,
    metadata: Optional[Dict[str, Any]] = None,
    threshold: Optional[float] = None,
    calibrator: Any = None,
) -> Path:
    payload = {
        "artifact_type": "sepsis_ml_model",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_key": model_key,
        "display_name": display_name,
        "input_kind": input_kind,
        "model": model,
        "threshold": float(threshold if threshold is not None else getattr(model, "threshold", 0.5)),
        "calibrator": calibrator,
        "feature_names": list(feature_names),
        "metadata": dict(metadata or {}),
    }
    return save_pickle_artifact(payload, path)


def load_model_artifact(path: str | Path) -> Dict[str, Any]:
    payload = load_pickle_artifact(path)
    if payload.get("artifact_type") != "sepsis_ml_model":
        raise ValueError(f"{path} is not a sepsis model artifact")
    return payload


def save_preprocessing_artifact(
    path: str | Path,
    global_median: Any,
    window_size: int,
    prediction_horizon: int,
    feature_names: list[str],
    include_missingness_indicators: bool = True,
    window_mode: str = "fixed",
    min_history_hours: int = 6,
) -> Path:
    payload = {
        "artifact_type": "sepsis_tabular_preprocessing",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "global_median": global_median,
        "window_size": int(window_size),
        "prediction_horizon": int(prediction_horizon),
        "include_missingness_indicators": bool(include_missingness_indicators),
        "window_mode": str(window_mode),
        "min_history_hours": int(min_history_hours),
        "feature_names": list(feature_names),
    }
    return save_pickle_artifact(payload, path)


def load_preprocessing_artifact(path: str | Path) -> Dict[str, Any]:
    payload = load_pickle_artifact(path)
    if payload.get("artifact_type") != "sepsis_tabular_preprocessing":
        raise ValueError(f"{path} is not a tabular preprocessing artifact")
    return payload
