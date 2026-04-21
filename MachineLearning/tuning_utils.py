from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import optuna
from sklearn.metrics import average_precision_score, roc_auc_score


def validate_param_space(param_space: Mapping[str, Any]) -> None:
    if not isinstance(param_space, Mapping):
        raise TypeError(f"param_space must be a mapping, got {type(param_space)}")

    for param_name, values in param_space.items():
        if isinstance(values, tuple) and len(values) == 2:
            continue

        if isinstance(values, (list, tuple)) and len(values) > 0:
            continue

        if isinstance(values, (list, tuple)) and len(values) == 0:
            raise ValueError(f"Empty candidate list for {param_name}")

        raise ValueError(f"Unsupported search space for {param_name}: {values}")


def suggest_params_from_trial(
    trial: optuna.trial.Trial,
    param_space: Mapping[str, Any],
) -> Dict[str, Any]:
    validate_param_space(param_space)
    params: Dict[str, Any] = {}

    for param_name, values in param_space.items():
        if isinstance(values, tuple) and len(values) == 2:
            low, high = values
            if isinstance(low, int) and isinstance(high, int):
                params[param_name] = trial.suggest_int(param_name, low, high)
            else:
                low_f = float(low)
                high_f = float(high)
                use_log = low_f > 0.0 and (high_f / low_f) >= 10.0
                params[param_name] = trial.suggest_float(param_name, low_f, high_f, log=use_log)
        elif isinstance(values, (list, tuple)):
            params[param_name] = trial.suggest_categorical(param_name, list(values))
        else:
            raise ValueError(f"Unsupported search space for {param_name}: {values}")

    return params


def extract_positive_class_probs(proba_like: Sequence[Any] | np.ndarray) -> np.ndarray:
    proba = np.asarray(proba_like)

    if proba.ndim == 1:
        return proba

    if proba.ndim == 2:
        if proba.shape[1] < 2:
            raise ValueError(f"Expected at least 2 probability columns, got shape {proba.shape}")
        return proba[:, 1]

    raise ValueError(f"Unexpected probability array shape: {proba.shape}")


def compute_patient_level_score(
    y_true_patient: np.ndarray,
    y_score_patient: np.ndarray,
    scoring_metric: str,
) -> Optional[float]:
    if np.unique(y_true_patient).size < 2:
        return None

    if scoring_metric == "average_precision":
        return float(average_precision_score(y_true_patient, y_score_patient))

    if scoring_metric == "roc_auc":
        return float(roc_auc_score(y_true_patient, y_score_patient))

    raise ValueError(f"Unsupported scoring_metric: {scoring_metric}")