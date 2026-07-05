"""
Tune window_size and prediction_horizon without using the test set for selection.

The script runs in two stages:
1. Fast search on a stratified train/validation subset.
2. Full train/validation reevaluation for the best configurations.

Only the best full-validation configuration is evaluated on the test split.
Large window arrays are cached under D:/Thesis Data by default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import zlib
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Data.DataLoader import DataLoader, PatientRecord
from Data.DataPreprocessing import DataPreprocessor, WINDOWING_VERSION
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel

DEFAULT_DATASET = PROJECT_ROOT / "Data" / "Dataset.csv"
DEFAULT_OUTPUT_DIR = Path("D:/Thesis Data/window_horizon_tuning")
DEFAULT_CACHE_DIR = Path("D:/Thesis Data/window_horizon_tuning/cache")


@dataclass(frozen=True)
class TuningSettings:
    dataset: str
    output_dir: str
    cache_dir: str
    window_sizes: tuple[int, ...]
    prediction_horizons: tuple[int, ...]
    subset_fraction: float
    full_fraction: float
    top_k: int
    random_state: int
    model: str
    quick_n_estimators: int
    full_n_estimators: int
    include_missingness_indicators: bool
    primary_rule: int
    evaluation_rules: tuple[int, ...]
    target_recall: float
    use_cache: bool
    resume: bool
    final_test: bool


def _parse_int_list(value: str) -> tuple[int, ...]:
    values = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("At least one integer is required")
    return values


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fast but methodologically clean tuning for window_size and "
            "prediction_horizon. Selection is done on validation; test is final-only."
        )
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--window-sizes", type=_parse_int_list, default=(6, 8, 10, 12, 16, 20, 22))
    parser.add_argument("--prediction-horizons", type=_parse_int_list, default=(1, 3, 6, 9, 12, 15, 18))
    parser.add_argument("--subset-fraction", type=float, default=0.30)
    parser.add_argument("--full-fraction", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--model", choices=("random_forest", "xgboost"), default="random_forest")
    parser.add_argument("--quick-n-estimators", type=int, default=60)
    parser.add_argument("--full-n-estimators", type=int, default=160)
    parser.add_argument("--no-missingness", action="store_true")
    parser.add_argument("--primary-rule", type=int, default=1)
    parser.add_argument("--evaluation-rules", type=_parse_int_list, default=(1, 3))
    parser.add_argument("--target-recall", type=float, default=0.80)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-final-test", action="store_true")
    return parser.parse_args()


def _patient_labels(patients: Iterable[PatientRecord]) -> np.ndarray:
    return np.asarray([bool(patient.has_sepsis()) for patient in patients], dtype=np.int8)


def _stratified_subset(
    patients: list[PatientRecord],
    fraction: float,
    random_state: int,
) -> list[PatientRecord]:
    if fraction >= 1.0:
        return patients
    if fraction <= 0.0:
        raise ValueError("subset_fraction must be > 0")

    labels = _patient_labels(patients)
    subset, _ = train_test_split(
        patients,
        train_size=fraction,
        stratify=labels,
        random_state=random_state,
    )
    return list(subset)


def _cache_file(
    cache_dir: Path,
    split_name: str,
    window_size: int,
    include_missingness: bool,
    prediction_horizons: tuple[int, ...],
) -> Path:
    missingness = "with_missingness" if include_missingness else "without_missingness"
    horizon_signature = "-".join(str(horizon) for horizon in sorted(set(prediction_horizons)))
    filename = (
        f"{split_name}_w{window_size}_horizons_{horizon_signature}_"
        f"{missingness}_windowing_v{WINDOWING_VERSION}.npz"
    )
    return cache_dir / filename


def _create_multi_horizon_windows(
    patients: list[PatientRecord],
    global_median: pd.Series,
    window_size: int,
    prediction_horizons: tuple[int, ...],
    include_missingness: bool,
) -> tuple[np.ndarray, dict[int, np.ndarray], np.ndarray]:
    process = DataPreprocessor(
        window_size=window_size,
        prediction_horizon=max(prediction_horizons),
        include_missingness_indicators=include_missingness,
    )

    X = []
    Y_by_horizon = {horizon: [] for horizon in prediction_horizons}
    group_patient_ids = []

    print(f"Creating reusable windows for window_size={window_size}.")

    for patient in patients:
        features, labels, n_raw = process._prepare_patient_time_series_features(
            patient.data,
            global_median,
            replace_remaining_nan=False,
        )

        n = len(features)
        if n < window_size:
            continue

        onset_indices = np.where(labels == 1)[0]
        first_onset = int(onset_indices[0]) if len(onset_indices) > 0 else None

        for start in range(n - window_size + 1):
            end = start + window_size - 1
            if first_onset is not None and end >= first_onset:
                break

            window = features[start:start + window_size]
            window_raw = window[:, :n_raw]
            window_miss = window[:, n_raw:]

            aggregated_raw = process.compute_features_for_window(window_raw)
            if include_missingness:
                aggregated_miss = process._aggregate_missingness_window(window_miss)
                aggregated = np.concatenate([aggregated_raw, aggregated_miss])
            else:
                aggregated = aggregated_raw

            X.append(aggregated)
            group_patient_ids.append(patient.patient_id)

            for horizon in prediction_horizons:
                if first_onset is not None:
                    window_labels = labels[end + 1:end + 1 + horizon]
                    Y_by_horizon[horizon].append(int(np.any(window_labels == 1)))
                else:
                    Y_by_horizon[horizon].append(0)

    return (
        np.asarray(X, dtype=np.float32),
        {
            horizon: np.asarray(values, dtype=np.int8)
            for horizon, values in Y_by_horizon.items()
        },
        np.asarray(group_patient_ids),
    )


def _load_or_create_windows(
    patients: list[PatientRecord],
    global_median: pd.Series,
    split_name: str,
    window_size: int,
    prediction_horizon: int,
    all_prediction_horizons: tuple[int, ...],
    include_missingness: bool,
    cache_dir: Path,
    use_cache: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_prediction_horizons = tuple(sorted(set(all_prediction_horizons)))
    cache_path = _cache_file(
        cache_dir,
        split_name,
        window_size,
        include_missingness,
        all_prediction_horizons,
    )

    if use_cache and cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                required_key = f"Y_h_{prediction_horizon}"
                if "X" in data and "groups" in data and required_key in data:
                    return data["X"], data[required_key], data["groups"]
                print(f"Cache file is missing expected arrays, rebuilding: {cache_path}")
        except (OSError, EOFError, KeyError, ValueError, zlib.error) as exc:
            print(f"Cache file could not be read and will be rebuilt: {cache_path}")
            print(f"  Cache read error: {exc}")

        try:
            cache_path.unlink()
        except OSError:
            pass

    X, Y_by_horizon, groups = _create_multi_horizon_windows(
        patients,
        global_median,
        window_size,
        all_prediction_horizons,
        include_missingness,
    )

    if use_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "X": X,
            "groups": groups,
            "horizons": np.asarray(all_prediction_horizons, dtype=np.int16),
        }
        for horizon, Y in Y_by_horizon.items():
            payload[f"Y_h_{horizon}"] = Y
        temp_path = cache_path.with_name(f"{cache_path.stem}.tmp{cache_path.suffix}")
        np.savez_compressed(temp_path, **payload)
        os.replace(temp_path, cache_path)

    return X, Y_by_horizon[prediction_horizon], groups


def _positive_class_probs(model, X: np.ndarray) -> np.ndarray:
    return model.predict_probabilities(X)[:, 1]


def _patient_scores(
    Y: np.ndarray,
    groups: np.ndarray,
    probs: np.ndarray,
    consecutive_windows: int,
) -> tuple[np.ndarray, np.ndarray]:
    y_true = []
    y_score = []

    for patient_id in np.unique(groups):
        mask = groups == patient_id
        patient_probs = probs[mask]
        y_true.append(int(np.any(Y[mask] == 1)))

        if consecutive_windows <= 1 or patient_probs.size < consecutive_windows:
            y_score.append(float(np.max(patient_probs)))
        else:
            windows = np.lib.stride_tricks.sliding_window_view(patient_probs, consecutive_windows)
            y_score.append(float(np.max(np.min(windows, axis=1))))

    return np.asarray(y_true, dtype=np.int8), np.asarray(y_score, dtype=np.float32)


def _threshold_for_target_recall(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_recall: float,
) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    precision = precision[:-1]
    recall = recall[:-1]

    if thresholds.size == 0:
        return 0.5

    candidates = np.where(recall >= target_recall)[0]
    if candidates.size == 0:
        return float(thresholds[int(np.argmax(recall))])

    best_idx = max(candidates, key=lambda idx: (precision[idx], recall[idx], -thresholds[idx]))
    return float(thresholds[best_idx])


def _binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    y_pred = (y_score >= threshold).astype(np.int8)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _score_patient_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float | None = None,
) -> dict[str, object]:
    metrics: dict[str, object] = {
        "patients": int(y_true.shape[0]),
        "positive_patients": int(y_true.sum()),
        "negative_patients": int((y_true == 0).sum()),
        "auroc": np.nan,
        "auprc": np.nan,
    }

    if len(np.unique(y_true)) > 1:
        metrics["auroc"] = float(roc_auc_score(y_true, y_score))
        metrics["auprc"] = float(average_precision_score(y_true, y_score))

    if threshold is not None:
        metrics["threshold"] = float(threshold)
        metrics.update(_binary_metrics(y_true, y_score, threshold))

    return metrics


def _build_model(model_name: str, Y_train: np.ndarray, n_estimators: int):
    if model_name == "random_forest":
        return RandomForestModel(
            n_estimators=n_estimators,
            max_depth=30,
            class_weight="balanced_subsample",
            min_samples_split=5,
            min_samples_leaf=20,
            bootstrap=True,
            criterion="entropy",
            max_features="log2",
            random_state=42,
        )

    negatives = int((Y_train == 0).sum())
    positives = int((Y_train == 1).sum())
    scale_pos_weight = float(negatives / max(positives, 1))
    return XgBoostModel(
        n_estimators=n_estimators,
        max_depth=3,
        learning_rate=0.04,
        min_child_weight=7,
        subsample=0.77,
        colsample_bytree=0.67,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
    )


def _evaluate_combo(
    *,
    stage: str,
    model_name: str,
    train_patients: list[PatientRecord],
    eval_patients: list[PatientRecord],
    global_median: pd.Series,
    window_size: int,
    prediction_horizon: int,
    all_prediction_horizons: tuple[int, ...],
    include_missingness: bool,
    cache_dir: Path,
    use_cache: bool,
    primary_rule: int,
    evaluation_rules: tuple[int, ...],
    target_recall: float,
    n_estimators: int,
    thresholds_by_rule: dict[int, float] | None = None,
) -> dict[str, object]:
    started = time.time()

    X_train, Y_train, group_train = _load_or_create_windows(
        train_patients,
        global_median,
        f"{stage}_train",
        window_size,
        prediction_horizon,
        all_prediction_horizons,
        include_missingness,
        cache_dir,
        use_cache,
    )
    X_eval, Y_eval, group_eval = _load_or_create_windows(
        eval_patients,
        global_median,
        f"{stage}_eval",
        window_size,
        prediction_horizon,
        all_prediction_horizons,
        include_missingness,
        cache_dir,
        use_cache,
    )

    if X_train.shape[0] < 100 or X_eval.shape[0] < 20 or len(np.unique(Y_train)) < 2:
        return {
            "stage": stage,
            "status": "skipped",
            "reason": "insufficient window samples or one-class training labels",
            "window_size": window_size,
            "prediction_horizon": prediction_horizon,
            "train_windows": int(X_train.shape[0]),
            "eval_windows": int(X_eval.shape[0]),
            "time_sec": float(time.time() - started),
        }

    model = _build_model(model_name, Y_train, n_estimators)
    model.train(X_train, Y_train)

    eval_probs = _positive_class_probs(model, X_eval)
    rule_metrics: dict[str, object] = {}
    primary_metrics: dict[str, object] | None = None

    for rule in evaluation_rules:
        y_true, y_score = _patient_scores(Y_eval, group_eval, eval_probs, rule)
        if thresholds_by_rule is not None and rule in thresholds_by_rule:
            threshold = float(thresholds_by_rule[rule])
        else:
            threshold = _threshold_for_target_recall(y_true, y_score, target_recall)
        metrics = _score_patient_predictions(y_true, y_score, threshold)
        rule_metrics[f"{rule}_consecutive_windows"] = metrics
        if rule == primary_rule:
            primary_metrics = metrics

    if primary_metrics is None:
        raise ValueError(f"primary_rule={primary_rule} must be included in evaluation_rules={evaluation_rules}")

    return {
        "stage": stage,
        "status": "completed",
        "model": model_name,
        "window_size": int(window_size),
        "prediction_horizon": int(prediction_horizon),
        "train_windows": int(X_train.shape[0]),
        "eval_windows": int(X_eval.shape[0]),
        "train_patients_with_windows": int(np.unique(group_train).shape[0]),
        "eval_patients_with_windows": int(np.unique(group_eval).shape[0]),
        "train_positive_windows": int(Y_train.sum()),
        "eval_positive_windows": int(Y_eval.sum()),
        "primary_rule": int(primary_rule),
        "primary_auroc": primary_metrics["auroc"],
        "primary_auprc": primary_metrics["auprc"],
        "primary_recall": primary_metrics.get("recall", np.nan),
        "primary_precision": primary_metrics.get("precision", np.nan),
        "rule_metrics": rule_metrics,
        "time_sec": float(time.time() - started),
    }


def _result_sort_key(result: dict[str, object]) -> tuple[float, float, float]:
    auprc = result.get("primary_auprc", np.nan)
    auroc = result.get("primary_auroc", np.nan)
    recall = result.get("primary_recall", np.nan)
    return (
        -float(np.nan_to_num(auprc, nan=-1.0)),
        -float(np.nan_to_num(auroc, nan=-1.0)),
        -float(np.nan_to_num(recall, nan=-1.0)),
    )


def _save_results(output_dir: Path, filename: str, results: list[dict[str, object]], quiet: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{filename}.json"
    csv_path = output_dir / f"{filename}.csv"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.json_normalize(results).to_csv(csv_path, index=False)
    if not quiet:
        print(f"Saved {json_path}")
        print(f"Saved {csv_path}")


def _load_results(output_dir: Path, filename: str, resume: bool) -> list[dict[str, object]]:
    if not resume:
        return []
    json_path = output_dir / f"{filename}.json"
    if not json_path.exists():
        return []
    try:
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(loaded, list):
        return []
    print(f"Resuming {filename}: loaded {len(loaded)} previous rows.")
    return loaded


def _combo_key(result: dict[str, object]) -> tuple[int, int]:
    return int(result["window_size"]), int(result["prediction_horizon"])


def _print_top(title: str, results: list[dict[str, object]], limit: int = 10) -> None:
    completed = [result for result in results if result.get("status") == "completed"]
    completed = sorted(completed, key=_result_sort_key)
    print(f"\n{title}\n")
    if not completed:
        print("No completed configurations.")
        return
    columns = [
        "window_size",
        "prediction_horizon",
        "primary_auprc",
        "primary_auroc",
        "primary_recall",
        "primary_precision",
        "train_patients_with_windows",
        "eval_patients_with_windows",
        "time_sec",
    ]
    print(pd.DataFrame(completed).head(limit)[columns].to_string(index=False))


def tune_window_and_horizon() -> None:
    args = _parse_args()
    include_missingness = not args.no_missingness
    evaluation_rules = tuple(sorted(set(args.evaluation_rules + (args.primary_rule,))))

    settings = TuningSettings(
        dataset=str(args.dataset),
        output_dir=str(args.output_dir),
        cache_dir=str(args.cache_dir),
        window_sizes=tuple(args.window_sizes),
        prediction_horizons=tuple(args.prediction_horizons),
        subset_fraction=float(args.subset_fraction),
        full_fraction=float(args.full_fraction),
        top_k=int(args.top_k),
        random_state=int(args.random_state),
        model=str(args.model),
        quick_n_estimators=int(args.quick_n_estimators),
        full_n_estimators=int(args.full_n_estimators),
        include_missingness_indicators=include_missingness,
        primary_rule=int(args.primary_rule),
        evaluation_rules=evaluation_rules,
        target_recall=float(args.target_recall),
        use_cache=not args.no_cache,
        resume=not args.no_resume,
        final_test=not args.skip_final_test,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "settings.json").write_text(
        json.dumps(asdict(settings), indent=2),
        encoding="utf-8",
    )

    print("Loading raw patient data...")
    loader = DataLoader(str(args.dataset))
    patients = loader.load_all_patients()
    print(f"Loaded {len(patients)} patients.")

    splitter = DataPreprocessor(include_missingness_indicators=include_missingness)
    train_patients, val_patients, test_patients = splitter.split_patients_train_val_test(
        patients,
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        random_state=args.random_state,
    )
    print(
        "Split patients: "
        f"train={len(train_patients)}, val={len(val_patients)}, test={len(test_patients)}"
    )

    quick_train = _stratified_subset(train_patients, args.subset_fraction, args.random_state)
    quick_val = _stratified_subset(val_patients, args.subset_fraction, args.random_state)
    full_train = _stratified_subset(train_patients, args.full_fraction, args.random_state)
    full_val = _stratified_subset(val_patients, args.full_fraction, args.random_state)
    quick_median = splitter.compute_global_median(quick_train)

    quick_results = _load_results(args.output_dir, "quick_validation_results", resume=not args.no_resume)
    completed_quick_keys = {
        _combo_key(result)
        for result in quick_results
        if result.get("stage") == "quick" and "window_size" in result and "prediction_horizon" in result
    }
    combos = [(w, h) for w in args.window_sizes for h in args.prediction_horizons]

    print(f"\nStage 1: quick validation search on {args.subset_fraction:.1%} train/val subsets")
    for index, (window_size, prediction_horizon) in enumerate(combos, start=1):
        if (window_size, prediction_horizon) in completed_quick_keys:
            print(f"\n[{index}/{len(combos)}] quick w={window_size}, h={prediction_horizon} already done; skipping")
            continue
        print(f"\n[{index}/{len(combos)}] quick w={window_size}, h={prediction_horizon}")
        result = _evaluate_combo(
            stage="quick",
            model_name=args.model,
            train_patients=quick_train,
            eval_patients=quick_val,
            global_median=quick_median,
            window_size=window_size,
            prediction_horizon=prediction_horizon,
            all_prediction_horizons=tuple(args.prediction_horizons),
            include_missingness=include_missingness,
            cache_dir=args.cache_dir,
            use_cache=not args.no_cache,
            primary_rule=args.primary_rule,
            evaluation_rules=evaluation_rules,
            target_recall=args.target_recall,
            n_estimators=args.quick_n_estimators,
        )
        quick_results.append(result)
        _save_results(args.output_dir, "quick_validation_results", quick_results, quiet=True)
        print(
            f"  {result.get('status')} | "
            f"AUPRC={result.get('primary_auprc', np.nan):.4f} | "
            f"AUROC={result.get('primary_auroc', np.nan):.4f}"
        )

    _save_results(args.output_dir, "quick_validation_results", quick_results)
    _print_top("Top quick-validation configurations", quick_results)

    completed_quick = [result for result in quick_results if result.get("status") == "completed"]
    top_quick = sorted(completed_quick, key=_result_sort_key)[: args.top_k]

    full_results = _load_results(args.output_dir, "full_validation_results", resume=not args.no_resume)
    completed_full_keys = {
        _combo_key(result)
        for result in full_results
        if result.get("stage") == "full" and "window_size" in result and "prediction_horizon" in result
    }
    print(
        f"\nStage 2: validation reevaluation for top {len(top_quick)} configurations "
        f"on {args.full_fraction:.1%} train/val subsets"
    )
    full_median = splitter.compute_global_median(full_train) if top_quick else quick_median
    for index, result in enumerate(top_quick, start=1):
        window_size = int(result["window_size"])
        prediction_horizon = int(result["prediction_horizon"])
        if (window_size, prediction_horizon) in completed_full_keys:
            print(f"\n[{index}/{len(top_quick)}] full w={window_size}, h={prediction_horizon} already done; skipping")
            continue
        print(f"\n[{index}/{len(top_quick)}] full w={window_size}, h={prediction_horizon}")
        full_result = _evaluate_combo(
            stage="full",
            model_name=args.model,
            train_patients=full_train,
            eval_patients=full_val,
            global_median=full_median,
            window_size=window_size,
            prediction_horizon=prediction_horizon,
            all_prediction_horizons=tuple(args.prediction_horizons),
            include_missingness=include_missingness,
            cache_dir=args.cache_dir,
            use_cache=not args.no_cache,
            primary_rule=args.primary_rule,
            evaluation_rules=evaluation_rules,
            target_recall=args.target_recall,
            n_estimators=args.full_n_estimators,
        )
        full_results.append(full_result)
        _save_results(args.output_dir, "full_validation_results", full_results, quiet=True)
        print(
            f"  {full_result.get('status')} | "
            f"AUPRC={full_result.get('primary_auprc', np.nan):.4f} | "
            f"AUROC={full_result.get('primary_auroc', np.nan):.4f}"
        )

    _save_results(args.output_dir, "full_validation_results", full_results)
    _print_top("Top full-validation configurations", full_results)

    completed_full = [result for result in full_results if result.get("status") == "completed"]
    if not completed_full:
        print("No full-validation configuration completed; skipping final test.")
        return

    best = sorted(completed_full, key=_result_sort_key)[0]
    best_window_size = int(best["window_size"])
    best_prediction_horizon = int(best["prediction_horizon"])
    print(
        "\nSelected configuration from validation: "
        f"window_size={best_window_size}, prediction_horizon={best_prediction_horizon}"
    )

    if args.skip_final_test:
        print("Final test skipped by --skip-final-test.")
        return

    print("\nStage 3: final test evaluation for the selected configuration only")
    validation_thresholds = {
        rule: float(best["rule_metrics"][f"{rule}_consecutive_windows"]["threshold"])
        for rule in evaluation_rules
        if f"{rule}_consecutive_windows" in best["rule_metrics"]
    }
    test_result = _evaluate_combo(
        stage="test",
        model_name=args.model,
        train_patients=full_train,
        eval_patients=test_patients,
        global_median=full_median,
        window_size=best_window_size,
        prediction_horizon=best_prediction_horizon,
        all_prediction_horizons=tuple(args.prediction_horizons),
        include_missingness=include_missingness,
        cache_dir=args.cache_dir,
        use_cache=not args.no_cache,
        primary_rule=args.primary_rule,
        evaluation_rules=evaluation_rules,
        target_recall=args.target_recall,
        n_estimators=args.full_n_estimators,
        thresholds_by_rule=validation_thresholds,
    )
    final_payload = [{"selected_from_validation": best, "test_result": test_result}]
    _save_results(args.output_dir, "final_test_result", final_payload)
    print(
        "\nFinal test result: "
        f"AUPRC={test_result.get('primary_auprc', np.nan):.4f}, "
        f"AUROC={test_result.get('primary_auroc', np.nan):.4f}"
    )


if __name__ == "__main__":
    tune_window_and_horizon()
