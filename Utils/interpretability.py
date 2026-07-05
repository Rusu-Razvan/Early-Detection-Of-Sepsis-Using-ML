from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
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
	shap_plots_dir = version_dir / "plots"
	shap_values_dir = version_dir / "values"
	shap_plots_dir.mkdir(parents=True, exist_ok=True)
	shap_values_dir.mkdir(parents=True, exist_ok=True)
	return shap_plots_dir, shap_values_dir


def _resolve_max_display(top_n_features: Optional[int], n_features: int) -> int:
	if top_n_features is None or top_n_features <= 0:
		return n_features
	return min(int(top_n_features), n_features)


def _safe_plot_name(model_tag: str, plot_name: str, max_display: int) -> str:
	return f"{model_tag}_{plot_name}_top_{max_display}.png"


def _safe_focused_plot_name(model_tag: str, plot_name: str, max_display: int) -> str:
	return f"{model_tag}_{plot_name}_top_{max_display}_focused_no_other_features.png"


def _plot_display_values(top_n_features: Optional[int], n_features: int) -> list[int]:
	values = {_resolve_max_display(top_n_features, n_features)}
	return sorted(values)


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
		try:
			raw_shap_values = explainer.shap_values(X_explain, check_additivity=False)
		except TypeError:
			raw_shap_values = explainer.shap_values(X_explain)
		shap_values = _extract_binary_shap_values(raw_shap_values, X_explain.shape[0])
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


def explain_single_prediction(
	model: Any,
	X_row: np.ndarray,
	feature_names: list[str],
	top_n_features: int = 10,
) -> Dict[str, Any]:
	estimator = _unwrap_estimator(model)
	X_row = np.asarray(X_row, dtype=np.float64)
	if X_row.ndim == 1:
		X_row = X_row.reshape(1, -1)
	if X_row.ndim != 2 or X_row.shape[0] != 1:
		raise ValueError(f"X_row must have shape (n_features,) or (1, n_features), got {X_row.shape}")
	if X_row.shape[1] != len(feature_names):
		raise ValueError(
			f"feature_names length ({len(feature_names)}) does not match X_row columns ({X_row.shape[1]})"
		)
	if top_n_features < 1:
		raise ValueError("top_n_features must be >= 1")

	shap_values, base_values, explainer_used = _compute_shap_values(
		estimator=estimator,
		X_train=X_row,
		X_explain=X_row,
		feature_names=feature_names,
	)
	shap_values = shap_values[0]
	base_value = float(_coerce_base_values(base_values, 1)[0])
	ranked_idx = np.argsort(np.abs(shap_values))[::-1][: min(top_n_features, len(feature_names))]

	features = []
	for idx in ranked_idx:
		contribution = float(shap_values[idx])
		features.append(
			{
				"feature": feature_names[int(idx)],
				"value": float(X_row[0, idx]),
				"shap_value": contribution,
				"direction": "increases_risk" if contribution > 0 else "decreases_risk",
				"absolute_contribution": abs(contribution),
			}
		)

	return {
		"explainer_used": explainer_used,
		"base_value": base_value,
		"top_features": features,
		"note": "SHAP contributions explain the model score before any external probability calibration.",
	}


def explain_prediction_windows(
	model: Any,
	X_windows: np.ndarray,
	feature_names: list[str],
	explanation_index: int,
	top_n_features: int = 10,
) -> Dict[str, Any]:
	estimator = _unwrap_estimator(model)
	X_windows = np.asarray(X_windows, dtype=np.float64)
	if X_windows.ndim != 2:
		raise ValueError(f"X_windows must be 2D, got {X_windows.shape}")
	if X_windows.shape[1] != len(feature_names):
		raise ValueError(
			f"feature_names length ({len(feature_names)}) does not match X_windows columns ({X_windows.shape[1]})"
		)
	if not 0 <= explanation_index < X_windows.shape[0]:
		raise ValueError(f"explanation_index {explanation_index} is outside 0..{X_windows.shape[0] - 1}")
	if top_n_features < 1:
		raise ValueError("top_n_features must be >= 1")

	shap_values, base_values, explainer_used = _compute_shap_values(
		estimator=estimator,
		X_train=X_windows,
		X_explain=X_windows,
		feature_names=feature_names,
	)
	base_values = _coerce_base_values(base_values, X_windows.shape[0])
	selected_values = shap_values[explanation_index]
	top_idx = np.argsort(np.abs(selected_values))[::-1][: min(top_n_features, len(feature_names))]

	features = []
	for idx in top_idx:
		contribution = float(selected_values[idx])
		features.append(
			{
				"feature": feature_names[int(idx)],
				"value": float(X_windows[explanation_index, idx]),
				"shap_value": contribution,
				"direction": "increases_risk" if contribution > 0 else "decreases_risk",
				"absolute_contribution": abs(contribution),
			}
		)

	return {
		"explainer_used": explainer_used,
		"base_value": float(base_values[explanation_index]),
		"top_features": features,
		"focused_feature_names": [feature_names[int(idx)] for idx in top_idx],
		"focused_feature_values": X_windows[:, top_idx].tolist(),
		"focused_shap_values": shap_values[:, top_idx].tolist(),
		"focused_base_values": base_values.tolist(),
		"explanation_index": int(explanation_index),
		"note": "SHAP contributions explain the model score before any external probability calibration.",
	}


def _predict_positive_probabilities(estimator: Any, X: np.ndarray) -> Optional[np.ndarray]:
	if not hasattr(estimator, "predict_proba"):
		return None
	proba = np.asarray(estimator.predict_proba(X))
	if proba.ndim != 2 or proba.shape[1] < 2:
		return None
	return proba[:, 1].astype(np.float64)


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


def _write_feature_importance_csv(
	shap_values: np.ndarray,
	feature_names: list[str],
	output_path: Path,
) -> Path:
	mean_abs = np.mean(np.abs(shap_values), axis=0)
	ranked_idx = np.argsort(mean_abs)[::-1]

	with output_path.open("w", encoding="utf-8") as f:
		f.write("rank,feature,mean_abs_shap\n")
		for rank, idx in enumerate(ranked_idx, start=1):
			f.write(f"{rank},{feature_names[idx]},{mean_abs[idx]:.10f}\n")

	return output_path


def _top_feature_indices(shap_values: np.ndarray, top_n: int) -> np.ndarray:
	mean_abs = np.mean(np.abs(shap_values), axis=0)
	return np.argsort(mean_abs)[::-1][:top_n]


def _focused_explanation(
	explanation: shap.Explanation,
	ranked_idx: np.ndarray,
) -> shap.Explanation:
	return shap.Explanation(
		values=explanation.values[:, ranked_idx],
		base_values=explanation.base_values,
		data=explanation.data[:, ranked_idx] if explanation.data is not None else None,
		feature_names=[explanation.feature_names[int(idx)] for idx in ranked_idx],
	)


def _focused_sample_explanation(
	explanation: shap.Explanation,
	sample_idx: int,
	ranked_idx: np.ndarray,
) -> shap.Explanation:
	sample = explanation[sample_idx]
	return shap.Explanation(
		values=sample.values[ranked_idx],
		base_values=sample.base_values,
		data=sample.data[ranked_idx] if sample.data is not None else None,
		feature_names=[explanation.feature_names[int(idx)] for idx in ranked_idx],
	)


def _format_shap_x_axis(max_ticks: int = 5) -> None:
	ax = plt.gca()
	ax.xaxis.set_major_locator(MaxNLocator(nbins=max_ticks, prune=None))

	formatter = ScalarFormatter(useMathText=True)
	formatter.set_powerlimits((-3, 3))
	ax.xaxis.set_major_formatter(formatter)
	ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3), useMathText=True)
	ax.tick_params(axis="x", labelsize=11, pad=6)
	ax.tick_params(axis="y", labelsize=13)

	left, right = ax.get_xlim()
	width = right - left
	if np.isfinite(width) and width > 0:
		padding = width * 0.08
		ax.set_xlim(left - padding, right + padding)

	ax.margins(x=0.08)


def _save_manifest(version_dir: Path, metadata: Dict[str, Any]) -> Path:
	manifest_path = version_dir / "manifest.json"
	with manifest_path.open("w", encoding="utf-8") as f:
		json.dump(metadata, f, indent=2)
	return manifest_path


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
	top_n_features: Optional[int] = 20,
	plot_top_n_features: Optional[Sequence[Optional[int]]] = None,
	random_state: int = 42,
) -> Dict[str, str]:
	if X_explain.shape[1] != len(feature_names):
		raise ValueError(
			f"feature_names length ({len(feature_names)}) does not match X_explain columns ({X_explain.shape[1]})"
		)
	if top_n_features is not None and top_n_features < 0:
		raise ValueError("top_n_features must be >= 1, 0 for all features, or None")
	if plot_top_n_features:
		for value in plot_top_n_features:
			if value is not None and value < 0:
				raise ValueError("plot_top_n_features values must be >= 1, 0 for all features, or None")

	estimator = _unwrap_estimator(model)
	X_explain = _limit_explain_instances(
		X_explain=X_explain,
		max_explain_samples=max_explain_samples,
		random_state=random_state,
	)

	shap_root = Path(results_dir) / "shap_interpretability" / model_tag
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
	explained_data_path = shap_values_dir / f"{model_tag}_explained_data.npy"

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
		if explained_data_path.exists():
			X_explain = np.load(explained_data_path)
		elif shap_values.shape[0] != X_explain.shape[0]:
			raise ValueError(
				"Saved SHAP values were computed for a different number of rows, and the saved "
				f"explained data file is missing: {explained_data_path}. Run with --rebuild to "
				"create a fresh SHAP version."
			)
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
		np.save(explained_data_path, X_explain)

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
	full_value_explanation = shap.Explanation(
		values=shap_values,
		base_values=base_values,
		data=X_explain,
		feature_names=feature_names,
	)

	display_values = {
		_resolve_max_display(top_n_features, X_explain.shape[1])
	}
	for value in plot_top_n_features or ():
		display_values.add(_resolve_max_display(value, X_explain.shape[1]))
	display_values = sorted(display_values)
	primary_max_display = _resolve_max_display(top_n_features, X_explain.shape[1])

	importance_csv_path = shap_values_dir / f"{model_tag}_feature_importance.csv"
	_write_feature_importance_csv(
		shap_values=shap_values,
		feature_names=feature_names,
		output_path=importance_csv_path,
	)

	bar_paths: Dict[str, str] = {}
	beeswarm_paths: Dict[str, str] = {}
	focused_bar_paths: Dict[str, str] = {}
	focused_beeswarm_paths: Dict[str, str] = {}
	for max_display in display_values:
		bar_path = shap_plots_dir / _safe_plot_name(model_tag, "global_bar", max_display)
		plt.figure(figsize=(12, max(6, min(14, 0.55 * max_display + 2))))
		shap.plots.bar(explanation, show=False, max_display=max_display)
		plt.title(f"{model_name} SHAP Global Importance (top {max_display})")
		plt.tight_layout()
		plt.savefig(bar_path, dpi=300, bbox_inches="tight")
		plt.close()
		bar_paths[f"top_{max_display}"] = str(bar_path)

		beeswarm_path = shap_plots_dir / _safe_plot_name(model_tag, "beeswarm", max_display)
		plt.figure(figsize=(15, max(7, min(16, 0.60 * max_display + 3))))
		shap.plots.beeswarm(explanation, show=False, max_display=max_display)
		plt.title(f"{model_name} SHAP Beeswarm (top {max_display})")
		_format_shap_x_axis()
		plt.tight_layout()
		plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
		plt.close()
		beeswarm_paths[f"top_{max_display}"] = str(beeswarm_path)

		top_idx = _top_feature_indices(shap_values, max_display)
		focused = _focused_explanation(full_value_explanation, top_idx)

		focused_bar_path = shap_plots_dir / _safe_focused_plot_name(model_tag, "global_bar", max_display)
		plt.figure(figsize=(12, max(6, min(14, 0.55 * max_display + 2))))
		shap.plots.bar(focused, show=False, max_display=max_display)
		plt.title(f"{model_name} SHAP Global Importance (focused top {max_display})")
		plt.tight_layout()
		plt.savefig(focused_bar_path, dpi=300, bbox_inches="tight")
		plt.close()
		focused_bar_paths[f"top_{max_display}"] = str(focused_bar_path)

		focused_beeswarm_path = shap_plots_dir / _safe_focused_plot_name(model_tag, "beeswarm", max_display)
		plt.figure(figsize=(16, max(7, min(16, 0.60 * max_display + 3))))
		shap.plots.beeswarm(focused, show=False, max_display=max_display)
		plt.title(f"{model_name} SHAP Beeswarm (focused top {max_display}, no other-features row)")
		_format_shap_x_axis()
		plt.tight_layout()
		plt.savefig(focused_beeswarm_path, dpi=300, bbox_inches="tight")
		plt.close()
		focused_beeswarm_paths[f"top_{max_display}"] = str(focused_beeswarm_path)

	probs = _predict_positive_probabilities(estimator, X_explain)
	if probs is not None:
		top_sample_idx = int(np.argmax(probs))
		top_sample_reason = "highest_predicted_risk"
		top_sample_score = float(probs[top_sample_idx])
	else:
		top_sample_idx = int(np.argmax(np.sum(np.abs(explanation_values), axis=1)))
		top_sample_reason = "largest_absolute_shap_contribution"
		top_sample_score = float(np.sum(np.abs(explanation_values[top_sample_idx])))

	waterfall_paths: Dict[str, str] = {}
	focused_waterfall_paths: Dict[str, str] = {}
	for max_display in display_values:
		waterfall_path = shap_plots_dir / _safe_plot_name(model_tag, "waterfall_highest_risk_sample", max_display)
		plt.figure(figsize=(12, max(7, min(16, 0.60 * max_display + 3))))
		shap.plots.waterfall(explanation[top_sample_idx], show=False, max_display=max_display)
		plt.title(f"{model_name} SHAP Waterfall (sample {top_sample_idx}, top {max_display})")
		plt.tight_layout()
		plt.savefig(waterfall_path, dpi=300, bbox_inches="tight")
		plt.close()
		waterfall_paths[f"top_{max_display}"] = str(waterfall_path)

		top_idx = _top_feature_indices(shap_values, max_display)
		focused_sample = _focused_sample_explanation(full_value_explanation, top_sample_idx, top_idx)
		focused_waterfall_path = shap_plots_dir / _safe_focused_plot_name(
			model_tag,
			"waterfall_highest_risk_sample",
			max_display,
		)
		plt.figure(figsize=(12, max(7, min(16, 0.60 * max_display + 3))))
		shap.plots.waterfall(focused_sample, show=False, max_display=max_display)
		plt.title(
			f"{model_name} SHAP Waterfall (sample {top_sample_idx}, focused top {max_display})"
		)
		plt.tight_layout()
		plt.savefig(focused_waterfall_path, dpi=300, bbox_inches="tight")
		plt.close()
		focused_waterfall_paths[f"top_{max_display}"] = str(focused_waterfall_path)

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

	manifest_path = _save_manifest(
		version_dir=version_dir,
		metadata={
			"model_name": model_name,
			"model_tag": model_tag,
			"version": version_name,
			"explainer_used": explainer_used,
			"used_saved_values": can_load_saved,
			"explained_instances": int(X_explain.shape[0]),
			"total_features": int(X_explain.shape[1]),
			"displayed_features": [int(value) for value in display_values],
			"primary_displayed_features": int(primary_max_display),
			"top_sample_index": int(top_sample_idx),
			"top_sample_reason": top_sample_reason,
			"top_sample_score": top_sample_score,
			"plots": {
				"global_bar": bar_paths,
				"beeswarm": beeswarm_paths,
				"waterfall": waterfall_paths,
				"focused_global_bar_no_other_features": focused_bar_paths,
				"focused_beeswarm_no_other_features": focused_beeswarm_paths,
				"focused_waterfall_no_other_features": focused_waterfall_paths,
			},
			"focused_plot_note": (
				"Focused plots contain only the selected top-N features. They intentionally do not "
				"show or sum the remaining features, so they are easier to inspect but are not a "
				"complete additive explanation of the full model output."
			),
			"values": {
				"shap_values": str(shap_values_path),
				"base_values": str(base_values_path),
				"explained_data": str(explained_data_path),
				"feature_importance": str(importance_csv_path),
			},
		},
	)

	primary_key = f"top_{primary_max_display}"
	return {
		"shap_root": str(shap_root),
		"version": version_name,
		"version_dir": str(version_dir),
		"shap_values_path": str(shap_values_path),
		"base_values_path": str(base_values_path),
		"feature_importance_path": str(importance_csv_path),
		"global_bar_plot_path": bar_paths[primary_key],
		"beeswarm_plot_path": beeswarm_paths[primary_key],
		"waterfall_plot_path": waterfall_paths[primary_key],
		"focused_global_bar_plot_path": focused_bar_paths[primary_key],
		"focused_beeswarm_plot_path": focused_beeswarm_paths[primary_key],
		"focused_waterfall_plot_path": focused_waterfall_paths[primary_key],
		"global_bar_plot_paths": json.dumps(bar_paths),
		"beeswarm_plot_paths": json.dumps(beeswarm_paths),
		"waterfall_plot_paths": json.dumps(waterfall_paths),
		"focused_global_bar_plot_paths": json.dumps(focused_bar_paths),
		"focused_beeswarm_plot_paths": json.dumps(focused_beeswarm_paths),
		"focused_waterfall_plot_paths": json.dumps(focused_waterfall_paths),
		"notes_path": str(notes_path),
		"manifest_path": str(manifest_path),
		"used_saved_values": str(can_load_saved),
		"explainer_used": explainer_used,
		"explained_instances": str(X_explain.shape[0]),
		"top_n_features": str(primary_max_display),
		"plot_top_n_features": json.dumps([int(value) for value in display_values]),
	}
