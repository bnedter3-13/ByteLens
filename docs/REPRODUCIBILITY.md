# Reproducibility

## What this repository contains

| Component | Status |
|---|---|
| Feature engineering (`features.py`), metrics (`metrics.py`), imbalance tools (`imbalance.py`), group-aware splitting (`splitting.py`) | Copied from the project's validated code. Only comments and docstrings were edited; the code is unchanged |
| ANN definition, training procedure and saved-model loader (`ann.py`) | Copied from the project's validated code (comments edited only) |
| Hybrid CNN + ANN builder and LightGBM configuration (`models.py`) | Copied verbatim from the project's validated trainer code |
| Synthetic demonstration (`scripts/synthetic_demo.py`) and tests | Written for this repository |

## What is not included, and why

| Missing | Reason | Effect |
|---|---|---|
| Dataset (`sift_512.csv`, 47,482 rows) | Third-party data; redistribution rights are not verified | The reported results cannot be recomputed here |
| Trained models, predictions, per-model figures | Derived from the same data; publication rights unclear | No pretrained inference is possible |
| Research training loops for LightGBM and the Hybrid model, and the experiment history | Tied to the project's private data-access and audit layer | The Hybrid network can be built from `models.py`. LightGBM is represented only by its reference configuration and class-weight function: no LightGBM training or inference code is included, and `lightgbm` is not a dependency |

## If you have authorised access to the dataset

Place the CSV as described in [`data/README.md`](../data/README.md). Expected properties:
- 47,482 rows; columns F0–F511 plus `Class`;
- SHA-256 `8d43b641b52a7741a3c3be603854cc95aa8d27130cdc8d256f4184238ae78b61`.

You can then compute R3 features, rebuild the group-aware splits with `configs/split.json`, and train the ANN with `bytelens.ann.train`. Retraining on another machine or library version may not give bit-identical models. Any result you obtain is a new experiment, not the frozen evaluation reported here.

## Verified environment

Python 3.12.3, macOS arm64, CPU only. Package versions are in `requirements.txt`. The tests use synthetic data only and need neither the dataset nor saved models.
