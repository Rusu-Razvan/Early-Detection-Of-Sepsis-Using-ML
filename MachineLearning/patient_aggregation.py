from __future__ import annotations

from typing import Tuple

import numpy as np


def build_patient_level_scores_from_probs(
    Y: np.ndarray,
    group_patient_ids: np.ndarray,
    probs: np.ndarray,
    consecutive_windows: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if group_patient_ids is None or len(group_patient_ids) == 0:
        raise ValueError("group_patient_ids is empty; cannot build patient-level arrays")

    if len(Y) != len(group_patient_ids) or len(Y) != len(probs):
        raise ValueError(
            "Y, group_patient_ids, and probs must have the same number of rows; "
            f"got len(Y)={len(Y)}, len(group_patient_ids)={len(group_patient_ids)}, len(probs)={len(probs)}"
        )

    patient_ids = np.unique(group_patient_ids)
    y_true_patient = []
    y_score_patient = []

    for patient_id in patient_ids:
        mask = group_patient_ids == patient_id
        patient_probs = probs[mask]

        y_true_patient.append(int(np.any(Y[mask] == 1)))

        if consecutive_windows <= 1 or patient_probs.size < consecutive_windows:
            patient_score = float(np.max(patient_probs))
        else:
            windows = np.lib.stride_tricks.sliding_window_view(patient_probs, consecutive_windows)
            patient_score = float(np.max(np.min(windows, axis=1)))
        y_score_patient.append(patient_score)

    return (
        patient_ids,
        np.asarray(y_true_patient, dtype=np.int8),
        np.asarray(y_score_patient, dtype=np.float32),
    )