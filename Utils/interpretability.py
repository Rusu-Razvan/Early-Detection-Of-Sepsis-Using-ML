from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import re

import matplotlib.pyplot as plt
import numpy as np
import shap


def _unwrap_estimator(model: Any) -> Any:
	return getattr(model, "model", model)


def _version_index(version_name: str) -> Optional[int]:
	match = re.fullmatch(r"Version_(\d+)", version_name)
	if not match:
		return None
	return int(match.group(1))


def _list_versions(shap_root: Path) -> list[Tuple[int, str]]:
	if not shap_root.exists():
		return []

	versions = []
	for child in shap_root.iterdir():
		if not child.is_dir():
			continue
		idx = _version_index(child.name)
		if idx is not None:
			versions.append((idx, child.name))

	versions.sort(key=lambda item: item[0])
	return versions


def _latest_version_name(shap_root: Path) -> Optional[str]:
	versions = _list_versions(shap_root)
	if not versions:
		return None
	return versions[-1][1]


def _next_version_name(shap_root: Path) -> str:
	versions = _list_versions(shap_root)
	if not versions:
		return "Version_1"
	return f"Version_{versions[-1][0] + 1}"


def _ensure_dirs(version_dir: Path) -> Tuple[Path, Path]:
	shap_plots_dir = version_dir / "shap_plots"
	shap_values_dir = version_dir / "shap_values"
	shap_plots_dir.mkdir(parents=True, exist_ok=True)
	shap_values_dir.mkdir(parents=True, exist_ok=True)
	return shap_plots_dir, shap_values_dir


def _coerce_base_values(
	base_values: np.ndarray | float,
	n_rows: int,
	class_index: int = 1,
) -> np.ndarray:
	base_values = np.asarray(base_values)
	if base_values.ndim == 0:
		return np.full((n_rows,), float(base_values), dtype=np.float64)

	if base_values.ndim == 1 and base_values.shape[0] == n_rows:
		return base_values.astype(np.float64)

	# Some binary classifiers return one expected value per class, e.g. shape (2,).
	# Use the same class index used for SHAP values (positive class by default).
	if base_values.ndim == 1 and base_values.shape[0] > 1:
		idx = int(np.clip(class_index, 0, base_values.shape[0] - 1))
		return np.full((n_rows,), float(base_values[idx]), dtype=np.float64)

	if base_values.ndim == 2 and base_values.shape == (n_rows, 1):
		return base_values[:, 0].astype(np.float64)

	raise ValueError(f"Unsupported base_values shape: {base_values.shape}")


def _extract_binary_shap_values(shap_values: Any, n_rows: int) -> np.ndarray:
	if isinstance(shap_values, list):
		if len(shap_values) < 2:
			raise ValueError("Expected binary-class SHAP list with at least two elements")
		values = np.asarray(shap_values[1])
	else:
		values = np.asarray(shap_values)

	if values.ndim == 3 and values.shape[-1] == 2:
		values = values[:, :, 1]

	if values.ndim != 2 or values.shape[0] != n_rows:
		raise ValueError(f"Unexpected SHAP values shape: {values.shape}")

	return values.astype(np.float64)


def _compute_shap_values(
	estimator: Any,
	X_train: np.ndarray,
	X_explain: np.ndarray,
	feature_names: list[str],
) -> Tuple[np.ndarray, np.ndarray, str]:
	try:
		explainer = shap.TreeExplainer(estimator, data=X_train, feature_names=feature_names)
		shap_values = _extract_binary_shap_values(explainer.shap_values(X_explain), X_explain.shape[0])
		base_values = _coerce_base_values(explainer.expected_value, X_explain.shape[0])
		return shap_values, base_values, "TreeExplainer"
	except Exception as exc:
		# XGBoost 3.x can fail in SHAP with base_score parsing (for example, "[5E-1]").
		# Fallback to native pred_contribs so interpretability remains available.
		if estimator.__class__.__name__ != "XGBClassifier":
			raise

		try:
			import xgboost as xgb

			dmatrix = xgb.DMatrix(X_explain, feature_names=feature_names)
			contribs = estimator.get_booster().predict(dmatrix, pred_contribs=True)
			contribs = np.asarray(contribs, dtype=np.float64)
			if contribs.ndim != 2 or contribs.shape[1] != (X_explain.shape[1] + 1):
				raise ValueError(f"Unexpected pred_contribs shape: {contribs.shape}")

			shap_values = contribs[:, :-1]
			base_values = contribs[:, -1]
			return shap_values, base_values, "xgboost.pred_contribs fallback (SHAP/XGBoost compatibility issue)"
		except Exception:
			raise RuntimeError(
				"Failed to compute SHAP values via TreeExplainer and XGBoost fallback"
			) from exc


def _limit_explain_instances(
	X_explain: np.ndarray,
	max_explain_samples: Optional[int],
	random_state: int,
) -> np.ndarray:
	if max_explain_samples is None:
		return X_explain

	if max_explain_samples < 1:
		raise ValueError("max_explain_samples must be >= 1")

	if X_explain.shape[0] <= max_explain_samples:
		return X_explain

	rng = np.random.default_rng(random_state)
	idx = rng.choice(X_explain.shape[0], size=max_explain_samples, replace=False)
	return X_explain[idx]


def _write_version_notes(
	version_dir: Path,
	model_name: str,
	model_tag: str,
	used_saved_values: bool,
	created_new_version: bool,
	version_notes: Optional[str],
	previous_version: Optional[str],
	explainer_used: str,
) -> Path:
	notes_path = version_dir / "version_notes.txt"

	notes_lines = [
		f"timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
		f"model_name: {model_name}",
		f"model_tag: {model_tag}",
		f"created_new_version: {created_new_version}",
		f"used_saved_values: {used_saved_values}",
		f"previous_version: {previous_version if previous_version else 'None'}",
		f"explainer_used: {explainer_used}",
		"change_reason:",
		version_notes.strip() if version_notes and version_notes.strip() else "No notes provided.",
		"",
		"-" * 60,
		"",
	]

	with notes_path.open("a", encoding="utf-8") as f:
		f.write("\n".join(notes_lines))

	return notes_path


def generate_shap_interpretability_artifacts(
	model: Any,
	X_train: np.ndarray,
	X_explain: np.ndarray,
	feature_names: list[str],
	results_dir: str,
	model_tag: str,
	model_name: str,
	rebuild_shap: bool = False,
	shap_version: Optional[str] = None,
	version_notes: Optional[str] = None,
	beeswarm_clip_percentiles: Optional[Tuple[float, float]] = None,
	max_explain_samples: Optional[int] = None,
	top_n_features: int = 20,
	random_state: int = 42,
) -> Dict[str, str]:
	if X_explain.shape[1] != len(feature_names):
		raise ValueError(
			f"feature_names length ({len(feature_names)}) does not match X_explain columns ({X_explain.shape[1]})"
		)
	if top_n_features < 1:
		raise ValueError("top_n_features must be >= 1")

	estimator = _unwrap_estimator(model)
	X_explain = _limit_explain_instances(
		X_explain=X_explain,
		max_explain_samples=max_explain_samples,
		random_state=random_state,
	)

	shap_root = Path(results_dir) / "shap interpretability"
	shap_root.mkdir(parents=True, exist_ok=True)

	previous_version = _latest_version_name(shap_root)
	created_new_version = False

	if rebuild_shap:
		version_name = _next_version_name(shap_root)
		created_new_version = True
	else:
		version_name = shap_version or previous_version
		if version_name is None:
			version_name = "Version_1"
			created_new_version = True

	version_dir = shap_root / version_name
	shap_plots_dir, shap_values_dir = _ensure_dirs(version_dir)

	shap_values_path = shap_values_dir / f"{model_tag}_shap_values.npy"
	base_values_path = shap_values_dir / f"{model_tag}_shap_base_values.npy"

	can_load_saved = (
		not rebuild_shap
		and shap_values_path.exists()
		and base_values_path.exists()
	)

	if not rebuild_shap and shap_version is not None and not can_load_saved:
		raise FileNotFoundError(
			f"Requested SHAP version '{shap_version}' for model '{model_tag}', "
			"but files were not found. Check that the version folder exists. "
			"To create a new version, set rebuild_shap=True."
		)

	if can_load_saved:
		shap_values = np.load(shap_values_path)
		base_values = np.load(base_values_path)
		explainer_used = "loaded_saved_values"
	else:
		shap_values, base_values, explainer_used = _compute_shap_values(
			estimator=estimator,
			X_train=X_train,
			X_explain=X_explain,
			feature_names=feature_names,
		)
		np.save(shap_values_path, shap_values)
		np.save(base_values_path, base_values)

	base_values = _coerce_base_values(base_values, X_explain.shape[0])
	shap_values = np.asarray(shap_values, dtype=np.float64)

	if shap_values.shape != X_explain.shape:
		raise ValueError(
			f"SHAP values shape {shap_values.shape} does not match X_explain shape {X_explain.shape}"
		)

	explanation_values = shap_values.copy()
	if beeswarm_clip_percentiles is not None:
		low, high = beeswarm_clip_percentiles
		lower_bound = np.percentile(explanation_values, low)
		upper_bound = np.percentile(explanation_values, high)
		explanation_values = np.clip(explanation_values, lower_bound, upper_bound)

	explanation = shap.Explanation(
		values=explanation_values,
		base_values=base_values,
		data=X_explain,
		feature_names=feature_names,
	)

	beeswarm_path = shap_plots_dir / f"{model_tag}_beeswarm.png"
	plt.figure(figsize=(12, 7))
	max_display = min(top_n_features, X_explain.shape[1])
	shap.plots.beeswarm(explanation, show=False, max_display=max_display)
	plt.title(f"{model_name} SHAP Beeswarm")
	plt.tight_layout()
	plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
	plt.close()

	top_sample_idx = int(np.argmax(np.sum(np.abs(explanation_values), axis=1)))
	waterfall_path = shap_plots_dir / f"{model_tag}_waterfall_top_sample.png"
	plt.figure(figsize=(12, 7))
	shap.plots.waterfall(explanation[top_sample_idx], show=False, max_display=max_display)
	plt.title(f"{model_name} SHAP Waterfall (sample {top_sample_idx})")
	plt.tight_layout()
	plt.savefig(waterfall_path, dpi=300, bbox_inches="tight")
	plt.close()

	notes_path = _write_version_notes(
		version_dir=version_dir,
		model_name=model_name,
		model_tag=model_tag,
		used_saved_values=can_load_saved,
		created_new_version=created_new_version,
		version_notes=version_notes,
		previous_version=previous_version,
		explainer_used=explainer_used,
	)

	return {
		"shap_root": str(shap_root),
		"version": version_name,
		"version_dir": str(version_dir),
		"shap_values_path": str(shap_values_path),
		"base_values_path": str(base_values_path),
		"beeswarm_plot_path": str(beeswarm_path),
		"waterfall_plot_path": str(waterfall_path),
		"notes_path": str(notes_path),
		"used_saved_values": str(can_load_saved),
		"explainer_used": explainer_used,
		"explained_instances": str(X_explain.shape[0]),
		"top_n_features": str(max_display),
	}
