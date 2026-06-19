# Early Detection of Sepsis Using Machine Learning

This project implements an experimental pipeline for early sepsis prediction from clinical time-series data.

The project supports:

- tabular machine learning models: Random Forest and XGBoost;
- a 1D U-Net model trained on temporal clinical windows;
- hybrid models that use U-Net decision embeddings as input for Random Forest or XGBoost;
- patient-level and window-level evaluation;
- probability calibration, reliability plots, bootstrap confidence intervals, and SHAP interpretability;
- command-line prediction for a new patient CSV using saved models.

The code is intended for research and educational use. It is not a medical device and must not be used for real clinical decisions without proper validation, clinical approval, and deployment safeguards.

---

## Table of Contents

1. [Dataset](#dataset)
2. [Project Structure](#project-structure)
3. [Requirements](#requirements)
4. [Setup](#setup)
5. [Preparing the Dataset](#preparing-the-dataset)
6. [Running the Full Pipeline](#running-the-full-pipeline)
7. [Changing Experiment Parameters](#changing-experiment-parameters)
8. [Results and Output Files](#results-and-output-files)
9. [Single-Patient Prediction CLI](#single-patient-prediction-cli)
10. [SHAP Interpretability](#shap-interpretability)
11. [Useful Tool Scripts](#useful-tool-scripts)
12. [Troubleshooting](#troubleshooting)
13. [References](#references)

---

## Dataset

This project uses data from the **PhysioNet/Computing in Cardiology Challenge 2019**, a public challenge focused on early sepsis prediction from ICU clinical data.

Official dataset page:

- [Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/)

The challenge data contains hourly clinical records for ICU patients. Each row corresponds to one hour of a patient's stay and includes vital signs, laboratory values, demographic variables, and the target label `SepsisLabel`.

The original challenge task asks algorithms to predict sepsis early using only current and past patient data. In the challenge definition, positive labels are shifted before the clinical onset to reward early warning.

A Kaggle mirror of the dataset may also be available here:

- [Prediction of Sepsis - Kaggle](https://www.kaggle.com/datasets/salikhussaini49/prediction-of-sepsis)

Prefer the official PhysioNet source when possible, especially for academic work, citation, and reproducibility.

---

## Project Structure

```text
Early-Detection-Of-Sepsis-Using-ML/
|-- Data/
|   |-- DataLoader.py
|   |-- DataPreprocessing.py
|   `-- Dataset.csv
|-- DeepLearning/
|   |-- unet1d.py
|   `-- unet_model.py
|-- MachineLearning/
|   |-- BaseMLModel.py
|   |-- RandomForestModel.py
|   |-- XGBoostModel.py
|   |-- evaluation_enhancements.py
|   `-- patient_aggregation.py
|-- Utils/
|   |-- experiment_config.py
|   |-- experiment_runner.py
|   |-- interpretability.py
|   |-- main_helper_functions.py
|   |-- model_artifacts.py
|   `-- sequence_data.py
|-- tools/
|   |-- compare_saved_model_outputs.py
|   |-- create_cli_examples.py
|   |-- run_shap_only.py
|   `-- tune_window_and_horizon.py
|-- Results/
|-- main.py
|-- predict_cli.py
|-- requirements.txt
`-- README.md
```

Important files:

| File | Role |
|---|---|
| `main.py` | Main experiment entry point. Edit the `CONFIG` block here. |
| `Utils/experiment_config.py` | Dataclasses that define all configurable experiment settings. |
| `Utils/experiment_runner.py` | Orchestrates the full experiment flow. |
| `Data/DataLoader.py` | Loads the dataset and groups records by patient. |
| `Data/DataPreprocessing.py` | Handles cleaning, imputation, feature engineering, and window creation. |
| `MachineLearning/BaseMLModel.py` | Shared training, thresholding, calibration, and evaluation logic. |
| `MachineLearning/RandomForestModel.py` | Random Forest wrapper. |
| `MachineLearning/XGBoostModel.py` | XGBoost wrapper. |
| `DeepLearning/unet1d.py` | 1D U-Net architecture. |
| `DeepLearning/unet_model.py` | U-Net training, prediction, checkpointing, and embedding extraction. |
| `predict_cli.py` | Predicts early sepsis risk for one patient CSV using a saved model. |
| `tools/run_shap_only.py` | Regenerates SHAP plots without rerunning training. |

---

## Requirements

Recommended environment:

- Python >= 3.10 and < 3.13
- pip >= 23
- Windows PowerShell commands are shown below because the project was developed on Windows.

Python packages are listed in `requirements.txt`:

```text
matplotlib
numpy
pandas
scikit-learn
scipy
scikit-optimize
optuna
shap
xgboost
torch
```

PyTorch can run on CPU or GPU. If you have an NVIDIA GPU and a CUDA-enabled PyTorch installation, the U-Net part can run faster. If not, it will run on CPU, but training may take longer.

---

## Setup

### 1. Clone the repository

```powershell
git clone <repository-url>
cd Early-Detection-Of-Sepsis-Using-ML
```

If you already have the project folder locally, just open a terminal in the project root.

### 2. Create a virtual environment

```powershell
py -3.12 -m venv .venv
```

If Python 3.12 is not available, use Python 3.10 or 3.11:

```powershell
py -3.11 -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation scripts, run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then activate the environment again.

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

To verify the environment:

```powershell
python --version
python -c "import numpy, pandas, sklearn, xgboost, torch, shap; print('Environment OK')"
```

---

## Preparing the Dataset

The code expects one CSV file at:

```text
Data/Dataset.csv
```

This file should contain all patient records in one table. The required identifier column is:

```text
Patient_ID
```

The expected clinical columns are:

```text
HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2,
BaseExcess, HCO3, FiO2, pH, PaCO2, SaO2, AST, BUN,
Alkalinephos, Calcium, Chloride, Creatinine, Bilirubin_direct,
Glucose, Lactate, Magnesium, Phosphate, Potassium,
Bilirubin_total, TroponinI, Hct, Hgb, PTT, WBC,
Fibrinogen, Platelets, Age, Gender, SepsisLabel
```

For training and evaluation, `SepsisLabel` is required.

For prediction on a new patient, `SepsisLabel` is not required.

The official PhysioNet dataset is distributed as patient-level text files. This project expects those records to be combined into a single CSV with a `Patient_ID` column. If you use a Kaggle mirror, it may already be closer to this format, but always check that the required columns match the names above.

Recommended final layout:

```text
Data/
|-- Dataset.csv
|-- DataLoader.py
`-- DataPreprocessing.py
```

The file `Data/Dataset.csv` is intentionally not something you should commit to a public repository if dataset licensing or file size is a concern.

---

## Running the Full Pipeline

From the project root, run:

```powershell
python main.py
```

or explicitly with the virtual environment:

```powershell
.\.venv\Scripts\python.exe main.py
```

The pipeline will:

1. load `Data/Dataset.csv`;
2. split patients into train, validation, and test sets;
3. compute imputation statistics from train only;
4. create tabular windows for Random Forest and XGBoost;
5. create sequence windows for U-Net;
6. train the selected models;
7. tune patient-level alert thresholds on validation data;
8. evaluate on test data;
9. save models, metrics, plots, caches, and logs under `Results/`.

The full runtime depends on:

- dataset size;
- whether cached windows already exist;
- whether U-Net is enabled;
- whether hyperparameter tuning is enabled;
- CPU vs GPU execution;
- SHAP settings.

For a faster proof-of-concept run, reduce U-Net epochs, disable hyperparameter tuning, and keep `max_explain_samples` small in the SHAP configuration.

---

## Changing Experiment Parameters

Most experiment settings are changed in the `CONFIG` object inside `main.py`.

Example:

```python
CONFIG = ExperimentConfig(
    models=ModelSelection(
        random_forest=True,
        xgboost=True,
        unet_end_to_end=True,
        unet_embeddings_random_forest=True,
        unet_embeddings_xgboost=True,
    ),
    data=DataSettings(
        window_size=22,
        prediction_horizon=18,
        include_missingness_indicators=True,
    ),
    evaluation=EvaluationSettings(
        consecutive_windows_options=(2, 3, 4),
        target_recall=0.80,
        calibration_method="isotonic",
    ),
)
```

Common settings:

| Setting | Meaning |
|---|---|
| `window_size` | Number of historical hours used in each input window. |
| `prediction_horizon` | Number of future hours checked when labeling a window. |
| `include_missingness_indicators` | Adds/removes features that describe missing measurements. |
| `force_recompute_tabular_data` | Rebuilds tabular `.npy` cache files. |
| `force_recompute_sequence_data` | Rebuilds sequence `.npy` cache files for U-Net. |
| `random_forest.hyperparameter_tuning` | Enables Optuna tuning for Random Forest. |
| `xgboost.hyperparameter_tuning` | Enables Optuna tuning for XGBoost. |
| `unet.max_epochs` | Maximum number of U-Net training epochs. |
| `unet.train_from_scratch` | Retrains U-Net instead of loading an existing checkpoint. |
| `evaluation.consecutive_windows_options` | Evaluates patient alerts using multiple consecutive-window rules. |
| `evaluation.target_recall` | Recall target used when choosing the patient-level threshold. |
| `shap.enabled_for` | Selects which models get SHAP explanations. |

### With vs without missingness indicators

To run with missingness indicators:

```python
data=DataSettings(
    include_missingness_indicators=True,
)
```

Results are saved under:

```text
Results/with_missingness_indicators/
```

To run without missingness indicators:

```python
data=DataSettings(
    include_missingness_indicators=False,
)
```

Results are saved under:

```text
Results/without_missingness_indicators/
```

If you change preprocessing options, it is safest to force recomputation:

```python
force_recompute_tabular_data=True
force_recompute_sequence_data=True
force_recompute_sequence_scaler=True
```

After the new cache is created correctly, you can set these flags back to `False`.

---

## Results and Output Files

Each experiment run writes to one folder inside `Results/`.

Typical structure:

```text
Results/
|-- with_missingness_indicators/
|   |-- cache/
|   |   |-- tabular/
|   |   `-- sequence/
|   |-- metrics/
|   |-- models/
|   |-- preprocessing/
|   |-- reliability_plots/
|   |-- shap/
|   |-- unet/
|   |   |-- checkpoints/
|   |   `-- embeddings/
|   |-- final_run_console.log
|   `-- shap_only_console.log
`-- without_missingness_indicators/
    `-- ...
```

Important outputs:

| Output | Description |
|---|---|
| `final_run_console.log` | Complete console log for the full run. |
| `metrics/*.json` | Saved metrics for each model and consecutive-window rule. |
| `models/*.pkl` | Saved Random Forest/XGBoost model artifacts. |
| `preprocessing/tabular_preprocessing.pkl` | Saved preprocessing information needed for inference. |
| `reliability_plots/*.png` | Calibration/reliability diagrams. |
| `shap/` | SHAP values, feature importance files, and plots. |
| `unet/checkpoints/*.pt` | Saved U-Net checkpoints. |
| `unet/embeddings/*.npy` | U-Net embeddings used by hybrid models. |

Do not manually mix files between `with_missingness_indicators` and `without_missingness_indicators`. The feature spaces are different.

---

## Single-Patient Prediction CLI

After a model has been trained and saved, you can use it to predict early sepsis risk for one patient history.

Basic command:

```powershell
python -m predict_cli --model Results\with_missingness_indicators\models\xgboost.pkl --patient-csv path\to\patient.csv
```

Recommended command with explanations and plots:

```powershell
python -m predict_cli `
  --model Results\with_missingness_indicators\models\xgboost.pkl `
  --patient-csv path\to\patient.csv `
  --explain-top 10 `
  --doctor-mode `
  --save-plots Results\patient_reports\patient_001
```

For the no-missingness experiment:

```powershell
python -m predict_cli `
  --model Results\without_missingness_indicators\models\xgboost.pkl `
  --patient-csv path\to\patient.csv `
  --explain-top 10 `
  --doctor-mode `
  --save-plots Results\patient_reports\patient_001_no_missingness
```

### Patient CSV format

The patient CSV should contain one patient's hourly clinical history in chronological order.

It must contain at least `window_size` rows. With the default configuration, this means at least 22 rows.

Required columns:

```text
HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2,
BaseExcess, HCO3, FiO2, pH, PaCO2, SaO2, AST, BUN,
Alkalinephos, Calcium, Chloride, Creatinine, Bilirubin_direct,
Glucose, Lactate, Magnesium, Phosphate, Potassium,
Bilirubin_total, TroponinI, Hct, Hgb, PTT, WBC,
Fibrinogen, Platelets, Age, Gender
```

Optional columns:

```text
Patient_ID, Hour, SepsisLabel
```

Notes:

- Missing clinical values are allowed.
- Non-numeric values in clinical columns are rejected.
- If the CSV contains multiple patients, pass `--patient-id`.
- If an `Hour` column exists, the CLI can use it for chronological ordering.

### CLI options

| Option | Description |
|---|---|
| `--model` | Path to a saved model artifact, usually from `Results/.../models/`. |
| `--patient-csv` | CSV file containing one patient history. |
| `--patient-id` | Selects one patient if the CSV contains several patients. |
| `--threshold` | Overrides the saved decision threshold. Usually not needed. |
| `--consecutive-windows` | Overrides the saved consecutive-window alert rule. |
| `--unet-checkpoint` | Optional checkpoint path for embedding models. |
| `--device` | Device for U-Net embedding extraction: `auto`, `cpu`, or `cuda`. |
| `--explain-top` | Number of local SHAP contributors to show. Use `0` to disable. |
| `--doctor-mode` | Shows raw engineered feature names and SHAP values. |
| `--save-plots` | Directory where patient-level plots are saved. |
| `--json` | Prints machine-readable JSON output. |

### What the prediction output means

The CLI reports:

- the selected model;
- the number of patient rows read;
- the number of windows analyzed;
- the prediction horizon;
- the learned alert threshold;
- a patient risk score;
- a risk category;
- whether a sepsis alert was triggered;
- top SHAP contributors, if enabled.

The displayed risk score is mapped for readability so that the learned alert threshold corresponds to 50%. The raw calibrated model score is also kept internally because early sepsis prediction is highly imbalanced and the learned threshold can be much lower than 50%.

---

## SHAP Interpretability

SHAP explanations are generated automatically during the full pipeline if enabled in `CONFIG.shap`.

You can also regenerate SHAP plots without rerunning training:

```powershell
python -m tools.run_shap_only --results-dir Results\with_missingness_indicators --rebuild
```

or:

```powershell
python -m tools.run_shap_only --results-dir Results\without_missingness_indicators --rebuild
```

Useful options:

```powershell
python -m tools.run_shap_only `
  --results-dir Results\with_missingness_indicators `
  --models random_forest xgboost `
  --top-n-features 10 `
  --plot-top-n-features 5 10 20 `
  --max-explain-samples 300 `
  --rebuild
```

The SHAP-only script writes to:

```text
Results/.../shap_only_console.log
```

It does not overwrite:

```text
Results/.../final_run_console.log
```

---

## Useful Tool Scripts

### Tune window size and prediction horizon

```powershell
python -m tools.tune_window_and_horizon
```

This script tests multiple combinations of `window_size` and `prediction_horizon` and saves the results to:

```text
window_horizon_tuning_results.csv
```

It is an experimental helper script, not part of the main training pipeline.

### Create CLI demo examples

```powershell
python -m tools.create_cli_examples `
  --model Results\with_missingness_indicators\models\xgboost.pkl `
  --output-dir Results\with_missingness_indicators\user_examples
```

This creates example patient CSV files that can be used to test `predict_cli.py`.

### Compare saved Random Forest and XGBoost outputs

```powershell
python -m tools.compare_saved_model_outputs --results-dir Results\with_missingness_indicators
```

This writes:

```text
model_output_comparison.txt
model_output_window_differences.csv
```

Use this script when you want to check whether two saved models are producing very similar or meaningfully different predictions.

---

## Troubleshooting

### `ModuleNotFoundError`

Make sure the virtual environment is activated and dependencies are installed:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### `Feature mismatch`

This usually means the model was trained with a different preprocessing configuration than the patient CSV is being processed with.

Common cause:

- using a model from `with_missingness_indicators` with preprocessing/cache from `without_missingness_indicators`;
- using old cached arrays after changing `include_missingness_indicators`;
- using a model trained with a different `window_size` or feature set.

Fix:

1. Use the model from the correct results folder.
2. Let `predict_cli.py` infer preprocessing automatically from the model folder.
3. If needed, rerun the pipeline with recomputation flags enabled.

### U-Net training is slow

U-Net training is heavier than Random Forest/XGBoost. To make it faster:

- reduce `unet.max_epochs`;
- reduce `unet.max_batches_per_epoch`;
- use `device="cuda"` if a compatible GPU is available;
- disable U-Net models in `ModelSelection` if you only need tabular baselines.

### SHAP plots are slow or too crowded

Reduce:

```python
max_explain_samples=300
top_n_features=10
plot_top_n_features=(5, 10, 20)
```

Focused top-N plots are easier to read than plots containing hundreds of features.

### Results are saved in the wrong folder

If `CONFIG.results_subdir` is `None`, the folder is chosen automatically:

```text
include_missingness_indicators=True  -> Results/with_missingness_indicators
include_missingness_indicators=False -> Results/without_missingness_indicators
```

If you want a custom folder:

```python
CONFIG = ExperimentConfig(
    results_subdir="my_experiment_name",
    ...
)
```

### Running from the wrong directory

Run commands from the project root:

```text
Early-Detection-Of-Sepsis-Using-ML/
```

If you run scripts from another folder, relative paths such as `Data/Dataset.csv` and `Results/...` may not resolve correctly.

---

## References

If you use the PhysioNet/CinC 2019 dataset, cite the official resource:

Reyna, M. A., Josef, C. S., Jeter, R., Shashikumar, S., Moody, B., Westover, M. B., Sharma, A., Nemati, S., & Clifford, G. D. (2019). *Early Prediction of Sepsis from Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019*. PhysioNet. https://doi.org/10.13026/v64v-d857

Official challenge paper:

Reyna, M. A., Josef, C., Jeter, R., Shashikumar, S. P., Westover, M. B., Nemati, S., Clifford, G. D., & Sharma, A. (2020). *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge*. Critical Care Medicine, 48(2), 210-217. https://doi.org/10.1097/CCM.0000000000004145

PhysioNet general citation:

Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. C., Mark, R. G., Mietus, J. E., Moody, G. B., Peng, C. K., & Stanley, H. E. (2000). *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals*. Circulation, 101(23), e215-e220.

---

## License and Disclaimer

This repository is intended for academic research and experimentation.

The models produced by this project are not clinically validated medical devices. Predictions should not be used to diagnose, treat, or manage patients in real clinical settings.
