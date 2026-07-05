from __future__ import annotations

from math import erf, sqrt
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import bootstrap
from sklearn.calibration import CalibrationDisplay

from .PhysioNet_evaluate_sepsis_score import compute_prediction_utility


MetricFn = Callable[[np.ndarray, np.ndarray], float]


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> float:
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")

    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins, right=True) - 1
    bin_ids = np.clip(bin_ids, 0, n_bins - 1)

    ece = 0.0
    n = y_true.shape[0]
    for bin_idx in range(n_bins):
        mask = bin_ids == bin_idx
        if not np.any(mask):
            continue

        bin_acc = float(np.mean(y_true[mask]))
        bin_conf = float(np.mean(y_prob[mask]))
        weight = float(np.sum(mask)) / float(n)
        ece += weight * abs(bin_acc - bin_conf)

    return float(ece)


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: MetricFn,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_state: int = 42,
    require_both_classes: bool = False,
) -> Optional[Tuple[float, float, float]]:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError("y_true and y_score must have the same number of rows")

    # For metrics that require both classes in each bootstrap sample (for example AUROC),
    # use explicit resampling so we can skip invalid samples reliably.
    if require_both_classes:
        rng = np.random.default_rng(random_state)
        n = y_true.shape[0]
        metric_values = []

        for _ in range(n_bootstrap):
            sample_idx = rng.integers(0, n, size=n)
            y_true_sample = y_true[sample_idx]
            y_score_sample = y_score[sample_idx]

            if np.unique(y_true_sample).size < 2:
                continue

            try:
                metric_values.append(float(metric_fn(y_true_sample, y_score_sample)))
            except ValueError:
                continue

        if len(metric_values) == 0:
            return None

        values = np.asarray(metric_values, dtype=np.float64)
        alpha = 1.0 - confidence_level
        lower = float(np.percentile(values, 100.0 * (alpha / 2.0)))
        median = float(np.percentile(values, 50.0))
        upper = float(np.percentile(values, 100.0 * (1.0 - alpha / 2.0)))
        return lower, median, upper

    def _statistic(y_true_sample, y_score_sample, axis=-1):
        try:
            return float(metric_fn(np.asarray(y_true_sample), np.asarray(y_score_sample)))
        except ValueError:
            return np.nan

    result = bootstrap(
        data=(y_true, y_score),
        statistic=_statistic,
        n_resamples=n_bootstrap,
        confidence_level=confidence_level,
        paired=True,
        vectorized=False,
        method="percentile",
        random_state=np.random.default_rng(random_state),
    )

    lower = float(result.confidence_interval.low)
    upper = float(result.confidence_interval.high)
    if np.isnan(lower) or np.isnan(upper):
        return None

    # Keep the existing tuple shape (low, center, high).
    median = float(metric_fn(y_true, y_score))
    return lower, median, upper


def save_reliability_plot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: str,
    title: str,
    n_bins: int = 15,
) -> str:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    CalibrationDisplay.from_predictions(
        y_true=y_true,
        y_prob=y_prob,
        n_bins=n_bins,
        strategy="uniform",
        name="Model",
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return str(output)


def compute_physionet_normalized_utility(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_patient_ids: np.ndarray,
) -> Optional[float]:
    if group_patient_ids is None or len(group_patient_ids) == 0:
        return None

    # Challenge constants from PhysioNet 2019 reference scorer.
    dt_early = -12
    dt_optimal = -6
    dt_late = 3
    max_u_tp = 1
    min_u_fn = -2
    u_fp = -0.05
    u_tn = 0

    patient_ids = np.unique(group_patient_ids)
    observed_utilities = []
    best_utilities = []
    inaction_utilities = []

    for patient_id in patient_ids:
        mask = group_patient_ids == patient_id
        labels = np.asarray(y_true[mask], dtype=np.int8)
        preds = np.asarray(y_pred[mask], dtype=np.int8)
        n_rows = labels.shape[0]

        best_preds = np.zeros(n_rows, dtype=np.int8)
        if np.any(labels):
            t_sepsis = int(np.argmax(labels) - dt_optimal)
            start = max(0, t_sepsis + dt_early)
            end = min(t_sepsis + dt_late + 1, n_rows)
            best_preds[start:end] = 1

        inaction_preds = np.zeros(n_rows, dtype=np.int8)

        observed_utilities.append(
            compute_prediction_utility(labels, preds, dt_early, dt_optimal, dt_late, max_u_tp, min_u_fn, u_fp, u_tn)
        )
        best_utilities.append(
            compute_prediction_utility(labels, best_preds, dt_early, dt_optimal, dt_late, max_u_tp, min_u_fn, u_fp, u_tn)
        )
        inaction_utilities.append(
            compute_prediction_utility(labels, inaction_preds, dt_early, dt_optimal, dt_late, max_u_tp, min_u_fn, u_fp, u_tn)
        )

    observed = float(np.sum(observed_utilities))
    best = float(np.sum(best_utilities))
    inaction = float(np.sum(inaction_utilities))

    denom = best - inaction
    if abs(denom) < 1e-12:
        return None

    return float((observed - inaction) / denom)


def _compute_midrank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    n = len(values)

    midranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_values[j] == sorted_values[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j

    restored = np.empty(n, dtype=np.float64)
    restored[order] = midranks
    return restored


def _fast_delong(predictions_sorted: np.ndarray, n_pos: int) -> Tuple[np.ndarray, np.ndarray]:
    n_classifiers, n_examples = predictions_sorted.shape
    n_neg = n_examples - n_pos

    pos = predictions_sorted[:, :n_pos]
    neg = predictions_sorted[:, n_pos:]

    tx = np.empty((n_classifiers, n_pos), dtype=np.float64)
    ty = np.empty((n_classifiers, n_neg), dtype=np.float64)
    tz = np.empty((n_classifiers, n_examples), dtype=np.float64)

    for idx in range(n_classifiers):
        tx[idx] = _compute_midrank(pos[idx])
        ty[idx] = _compute_midrank(neg[idx])
        tz[idx] = _compute_midrank(predictions_sorted[idx])

    aucs = tz[:, :n_pos].sum(axis=1) / (n_pos * n_neg) - (n_pos + 1.0) / (2.0 * n_neg)

    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos

    s01 = np.cov(v01, bias=True)
    s10 = np.cov(v10, bias=True)
    delong_cov = s01 / n_pos + s10 / n_neg
    return aucs, delong_cov


def delong_roc_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    confidence_level: float = 0.95,
) -> Dict[str, float]:
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must be in (0, 1)")

    y_true = np.asarray(y_true, dtype=np.int8)
    pred_a = np.asarray(pred_a, dtype=np.float64)
    pred_b = np.asarray(pred_b, dtype=np.float64)

    if y_true.shape[0] != pred_a.shape[0] or y_true.shape[0] != pred_b.shape[0]:
        raise ValueError("y_true, pred_a, and pred_b must have the same length")
    if np.unique(y_true).size < 2:
        raise ValueError("DeLong test requires both positive and negative classes")

    order = np.argsort(-y_true)
    y_sorted = y_true[order]
    preds_sorted = np.vstack([pred_a[order], pred_b[order]])
    n_pos = int(np.sum(y_sorted == 1))

    aucs, cov = _fast_delong(preds_sorted, n_pos)
    auc_diff = float(aucs[0] - aucs[1])

    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    var = max(var, 0.0)
    if var <= 0.0:
        z_score = 0.0
        p_value = 1.0
        ci_low = auc_diff
        ci_high = auc_diff
    else:
        se = sqrt(var)
        z_score = auc_diff / se
        normal_cdf = 0.5 * (1.0 + erf(abs(z_score) / sqrt(2.0)))
        p_value = max(0.0, min(1.0, 2.0 * (1.0 - normal_cdf)))

        z_crit = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
        ci_low = auc_diff - z_crit * se
        ci_high = auc_diff + z_crit * se

    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "auc_diff": auc_diff,
        "z_score": float(z_score),
        "p_value": float(p_value),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }