# Changelog

All notable changes to this project are documented here.

## [1.0.0] — 2026-12-02

### Added
- Full packaging of the original Colab notebook into a reproducible `src/` package.
- Time-based train/test split with leakage assertions.
- SVR pipeline (`StandardScaler` + `SVR(rbf, C=1, epsilon=0.02, gamma=scale)`).
- Baselines: mean predictor and linear regression.
- Metrics: MSE, RMSE, MAE, R², accuracy-within-5%.
- Hyperparameter sweep over `C` and `epsilon`.
- Six publication-quality figures and machine-readable result tables.
- Streamlit interactive demo with data-aware input ranges.
- CLI scripts: `train.py`, `tune.py`, `predict.py`, `build_notebook.py`.
- 27 pytest tests and GitHub Actions CI (Python 3.10/3.11/3.12).
- Documentation: README, methodology, data dictionary, model card.
- Original Colab notebook preserved in `notebooks/original/`.

### Results
- Test R² = **0.9724**, RMSE = **0.0245**, MAE = **0.0196**.
- Test MSE is **2.8%** of the mean baseline's.
- **97.49%** of test predictions within ±5% of the true surge.