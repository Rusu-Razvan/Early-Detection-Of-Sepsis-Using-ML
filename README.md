# Early-Detection-Of-Sepsis-Using-ML

## Requirements

- Python: >=3.10, <3.13 (recommended: 3.10.x or 3.11.x)
- pip: >=23.0

## Setup

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

## U-Net (Deep Learning)

The 1D U-Net pipeline trains on sequence windows (raw + clinical + missingness channels) and evaluates using the same patient-level rule.

Run:

python DeepLearning/train_unet.py --epochs 40 --batch-size 256

To also train RF/XGBoost on U-Net embeddings:

python DeepLearning/train_unet.py --train-embedding-models

If torch fails to install from requirements on Windows, install a CPU build first:

python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

# Dataset
The dataset used for training and testing the ML models is the one used for the PhysioNet Computing in Cardiology Challenge 2019 that tackled the problem of early sepsis detection. 

The dataset, aswell as additional information about it, can be found here: https://www.kaggle.com/datasets/salikhussaini49/prediction-of-sepsis
