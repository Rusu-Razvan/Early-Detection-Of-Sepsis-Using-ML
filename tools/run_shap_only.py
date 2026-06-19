from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import CONFIG
from Utils.experiment_runner import _results_subdir
from Utils.interpretability import generate_shap_interpretability_artifacts
from Utils.model_artifacts import load_model_artifact


MODEL_DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "unet_embeddings_random_forest": "U-Net decision embeddings + Random Forest",
    "unet_embeddings_xgboost": "U-Net decision embeddings + XGBoost",
}


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> None:
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _default_results_dir() -> Path:
    return PROJECT_ROOT / "Results" / _results_subdir(CONFIG)


def _load_array_pair(
    candidates: list[Path],
    train_name: str,
    test_name: str,
    expected_features: int,
    label: str,
) -> tuple[np.ndarray, np.ndarray, Path]:
    checked_paths = []
    for directory in candidates:
        train_path = directory / train_name
        test_path = directory / test_name
        checked_paths.extend([train_path, test_path])
        if not train_path.exists() or not test_path.exists():
            continue

        X_train = np.load(train_path).astype(np.float32, copy=False)
        X_test = np.load(test_path).astype(np.float32, copy=False)
        if X_train.ndim != 2 or X_test.ndim != 2:
            raise ValueError(f"{label} arrays in {directory} must be 2D")
        if X_train.shape[1] != expected_features or X_test.shape[1] != expected_features:
            print(
                f"Skipping {label} arrays in {directory}; feature count is "
                f"{X_train.shape[1]}/{X_test.shape[1]}, model expects {expected_features}."
            )
            continue
        return X_train, X_test, directory

    checked = "\n  ".join(str(path) for path in checked_paths)
    raise FileNotFoundError(
        f"Could not find compatible {label} arrays for {expected_features} features. Checked:\n  {checked}"
    )


def _load_tabular_arrays(results_dir: Path, expected_features: int) -> tuple[np.ndarray, np.ndarray, Path]:
    return _load_array_pair(
        candidates=[
            results_dir / "cache" / "tabular",
            PROJECT_ROOT,
        ],
        train_name="X_train.npy",
        test_name="X_test.npy",
        expected_features=expected_features,
        label="tabular",
    )


def _load_embedding_arrays(
    results_dir: Path,
    checkpoint_name: str,
    expected_features: int,
) -> tuple[np.ndarray, np.ndarray, Path]:
    embedding_subdir = Path(checkpoint_name).stem
    return _load_array_pair(
        candidates=[
            results_dir / "unet" / "embeddings" / embedding_subdir,
            PROJECT_ROOT / "Results" / "unet" / "embeddings" / embedding_subdir,
        ],
        train_name="train_decision_embeddings.npy",
        test_name="test_decision_embeddings.npy",
        expected_features=expected_features,
        label="U-Net embedding",
    )


def _run_one_model(results_dir: Path, model_key: str, args: argparse.Namespace) -> dict[str, Any]:
    artifact_path = results_dir / "models" / f"{model_key}.pkl"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Missing model artifact: {artifact_path}")

    artifact = load_model_artifact(artifact_path)
    input_kind = artifact["input_kind"]
    metadata = dict(artifact.get("metadata") or {})
    feature_names = list(artifact["feature_names"])
    expected_features = len(feature_names)

    if input_kind == "tabular":
        X_train, X_test, arrays_dir = _load_tabular_arrays(results_dir, expected_features)
    elif input_kind == "embedding":
        checkpoint_name = metadata.get("unet_checkpoint_name") or CONFIG.unet.checkpoint_name
        X_train, X_test, arrays_dir = _load_embedding_arrays(results_dir, checkpoint_name, expected_features)
    else:
        raise ValueError(f"SHAP-only script does not support input_kind={input_kind!r}")

    display_name = artifact.get("display_name") or MODEL_DISPLAY_NAMES.get(model_key, model_key)
    print(f"\nGenerating SHAP for {display_name}")
    print(f"Model artifact: {artifact_path}")
    print(f"Input kind: {input_kind}")
    print(f"Arrays loaded from: {arrays_dir}")
    print(f"Train shape: {X_train.shape} | Explain shape: {X_test.shape}")

    return generate_shap_interpretability_artifacts(
        model=artifact["model"],
        X_train=X_train,
        X_explain=X_test,
        feature_names=feature_names,
        results_dir=str(results_dir),
        model_tag=model_key,
        model_name=display_name,
        rebuild_shap=args.rebuild,
        shap_version=args.version,
        version_notes=args.notes,
        beeswarm_clip_percentiles=tuple(args.clip_percentiles),
        max_explain_samples=args.max_explain_samples,
        top_n_features=args.top_n_features,
        plot_top_n_features=tuple(args.plot_top_n_features),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SHAP artifacts from saved model/cache files without rerunning training."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Run folder, e.g. Results/without_missingness_indicators. Defaults to current main.CONFIG.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "random_forest",
            "xgboost",
            "unet_embeddings_random_forest",
            "unet_embeddings_xgboost",
        ],
        choices=sorted(MODEL_DISPLAY_NAMES),
        help="Model keys to generate SHAP for.",
    )
    parser.add_argument("--top-n-features", type=int, default=10)
    parser.add_argument("--plot-top-n-features", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--max-explain-samples", type=int, default=300)
    parser.add_argument("--clip-percentiles", nargs=2, type=float, default=[5.0, 95.0])
    parser.add_argument("--version", type=str, default=None, help="Reuse a specific SHAP version if --rebuild is not set.")
    parser.add_argument("--rebuild", action="store_true", help="Create a new SHAP version.")
    parser.add_argument(
        "--notes",
        type=str,
        default="SHAP-only run; generated without rerunning training or touching final_run_console.log.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional log path. Defaults to <results-dir>/shap_only_console.log.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results_dir = args.results_dir or _default_results_dir()
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = args.log or (results_dir / "shap_only_console.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("w", encoding="utf-8") as log_file:
        tee = Tee(sys.stdout, log_file)
        with redirect_stdout(tee), redirect_stderr(tee):
            print(f"Writing SHAP-only log to: {log_path.resolve()}")
            print(f"Using results directory: {results_dir.resolve()}")
            print("This script does not rerun training and does not write final_run_console.log.")

            for model_key in args.models:
                artifacts = _run_one_model(results_dir, model_key, args)
                print("Saved SHAP artifacts:")
                for key, value in artifacts.items():
                    print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
