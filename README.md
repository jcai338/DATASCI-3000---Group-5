# Superconductor Critical Temperature Prediction

This project predicts a material's superconducting critical temperature from
composition-derived features. The main analysis is in
[`DATASCI 3000-Group 5.ipynb`](./DATASCI%203000-Group%205.ipynb).

## Dataset

The notebook uses the [OpenML Superconductor Critical Temperature dataset
(ID 43174)](https://www.openml.org/d/43174). Each row describes a material with
81 elemental and composition-statistic features; the continuous target is
`critical_temp`, measured in Kelvin (K).

The recorded audit starts with 21,263 rows and 82 columns. Removing 66 duplicate
rows leaves 21,197 unique records, with no missing values reported. The
notebook fetches the dataset from OpenML and saves it as `superconduct.csv`;
when that fetch is unavailable, it can read a local CSV backup.

## Models and analysis

The regression models are evaluated on a consistent 60% training, 20%
validation, and 20% test split (`SEED = 42`):

- Mean `DummyRegressor` baseline
- Multiple Linear Regression (MLR)
- Support Vector Regression (SVR, RBF kernel)
- Elastic Net
- Random Forest Regressor
- XGBoost Regressor
- Multi-Layer Perceptron (MLP) Regressor, tuned with grid search

The notebook also uses K-Means clustering and PCA to explore material groups;
these are exploratory analyses, not additional temperature-prediction models.

## Expected results

In the recorded validation comparison, XGBoost was the strongest model
(MAE 5.41 K, RMSE 9.89 K, R² 0.916), slightly ahead of Random Forest
(RMSE 10.05 K). For reference, validation RMSE was 12.07 K for the MLP,
16.96 K for SVR, 17.78 K for MLR, and 34.12 K for the mean baseline.

After model selection, the locked XGBoost model was evaluated once on the
held-out test set. It recorded MAE 5.41 K, RMSE 9.61 K, and R² 0.922.
These are the notebook's recorded results; retraining can produce small
differences across software and hardware environments.

## Setup

Install the Python dependencies in the environment you plan to use as the
notebook kernel:

```bash
python -m pip install -r requirements.txt
```

In VS Code, select that environment as the notebook kernel and run the cells
from the top. `openpyxl` is only needed if loading an Excel backup instead of
`superconduct.csv`.
