# ByteLens

**Intelligent File Type Classification** · *Seeing Beyond File Extensions.*

A machine learning and deep learning project exploring byte-level feature engineering, imbalanced classification, and robust evaluation across 20 file types.

> ByteLens is a research prototype, not a production system. Its results come from a single final evaluation on one data split. The dataset and trained models are not included ([details](docs/REPRODUCIBILITY.md)).

## Overview

ByteLens predicts a file's type (pdf, gz, jpg, xls, log, …) from 512 byte values, without using the file name or extension. The project compares three model families on engineered byte-level features:
- a fully connected neural network (ANN);
- a hybrid CNN + ANN;
- class-weighted LightGBM.

It also measures what oversampling (SMOTE) really changes, and evaluates everything with a split that cannot leak duplicate rows into the test set.

## Problem statement

File extensions can be missing, wrong or deliberately misleading. The task is to classify a file from a fixed-length vector of 512 byte values (0–255). Three properties of the data make this harder than it looks:
- **Strong class imbalance:** about 81 : 1 between the largest and smallest class.
- **Exact duplicate vectors:** a naive random split leaks these into the test set.
- **Duplicates with conflicting labels:** these cap the achievable accuracy below 100 %.

## Key features

- **Byte-level feature engineering:** a 256-bin byte histogram plus 58 statistics (entropy, value categories, runs, periodicity, block statistics) gives 314 deterministic features.
- **Group-aware evaluation:** identical feature vectors are grouped and never split across training and test.
- **Three model families:** ANN, hybrid CNN + ANN (raw bytes plus engineered features), class-weighted LightGBM.
- **Imbalance analysis:** class weights and SMOTE, applied to training rows only and compared statistically.
- **Statistical comparison:** paired bootstrap intervals that resample groups of identical rows.
- **Tested library code:** 41 automated tests on synthetic data, and a runnable synthetic demonstration.

## Technology stack

Python 3.12 · NumPy · scikit-learn · imbalanced-learn · TensorFlow / Keras · matplotlib · pytest. LightGBM was used in the research; it is not a dependency of this repository (see [What runs here](#what-runs-here)).

## Dataset characteristics

| | |
|---|---:|
| Samples | 47,482 |
| File types (classes) | 20 |
| Original features (byte values) | 512 |
| Engineered features (R3) | 314 |
| Development / final holdout samples | 37,985 / 9,497 |
| Largest / smallest class | 5,346 (log) / 66 (dbase3), about 81 : 1 |
| Exact-duplicate groups | 88 groups, 779 rows |
| Highest accuracy any model could reach (duplicates with conflicting labels) | 99.64 % |

## Feature engineering

All features are computed row by row and deterministically, so there is nothing to fit and no leakage risk.
- **R1:** a normalised 256-bin byte histogram (256 features).
- **R2:** 58 statistics (value categories, entropy, run lengths, lag similarity, block statistics).
- **R3** = R1 + R2 = **314 features**. All final models use R3.

Implementation: [`src/bytelens/features.py`](src/bytelens/features.py).

## Model architectures

**ANN:** 314 → 3 × Dense 128 (elu, he_uniform, Dropout 0.3, L2 1e-4) → Dense 20 softmax; RMSprop; 75,924 trainable parameters.

![ANN architecture](diagrams/ann_architecture.png)

**Hybrid CNN + ANN:** a byte-sequence branch plus an engineered-feature branch, fused; 92,852 parameters, as built by `bytelens.models.build_hybrid`.

```mermaid
flowchart LR
    S["512 bytes"] --> E["Embedding 256 → 16"] --> C1["Conv1D 32, k=5"] --> P["MaxPool 2"] --> C2["Conv1D 64, k=5"] --> G["Global avg + max pool (128)"]
    R["R3 features (314)"] --> D1["Dense 128 relu"] --> DR["Dropout 0.3"] --> D2["Dense 64 relu"]
    G --> CAT["Concatenate (192)"]
    D2 --> CAT
    CAT --> F["Dense 128 relu → Dropout 0.3"] --> O["Dense 20 softmax"]
```

**LightGBM:** multiclass gradient boosting on R3: up to 600 trees, learning rate 0.1, 63 leaves, class weights N / (20 · n_c) applied as sample weights, early stopping after 30 rounds (96 iterations selected).

## Model performance (final holdout, 9,497 samples, evaluated once)

| Model | Accuracy | Macro-F1 | Minority recall | ROC-AUC (macro OvR) |
|---|---:|---:|---:|---:|
| LightGBM (class-weighted) | **87.79 %** | **87.30 %** | 86.17 % | 0.9919 |
| Hybrid CNN + ANN | 86.42 % | 86.34 % | 86.49 % | 0.9913 |
| ANN, before SMOTE | 83.94 % | 83.87 % | 86.67 % | 0.9888 |
| ANN, after SMOTE | 80.40 % | 80.29 % | **90.37 %** | 0.9853 |

*Minority recall* is the mean recall of the seven classes with fewer than 1,000 samples: csv, dbase3, gif, html, jpg, xls and xml.

**Differences between models** are given as paired grouped-bootstrap 95 % intervals (1,000 resamples, seed 42, whole groups of identical rows resampled together). These are intervals for the *difference*, not uncertainty ranges for an individual model's score.

| Comparison (first − second) | Accuracy | Macro-F1 | Minority recall |
|---|---|---|---|
| ANN after SMOTE − ANN before SMOTE | −4.1 to −3.0 pts | −4.4 to −2.9 pts | **+2.3 to +5.2 pts** |
| LightGBM − Hybrid | +0.8 to +1.9 pts | +0.2 to +1.7 pts | −2.1 to +1.4 pts |
| LightGBM − ANN before SMOTE | +3.2 to +4.4 pts | +2.7 to +4.2 pts | −2.3 to +1.2 pts |
| Hybrid − ANN before SMOTE | +2.0 to +3.0 pts | +1.8 to +3.1 pts | −1.8 to +1.3 pts |

**Key findings:**
- **LightGBM scored highest.** It was also the model recommended internally before the final evaluation. Its lead over the Hybrid model is small, though (macro-F1 interval about +0.2 to +1.7 points), and one evaluation on one split is not a decisive ranking.
- **SMOTE is a trade-off, not an improvement.** Minority recall rose by about 3.7 points while accuracy and macro-F1 fell by about 3.5 points; all three intervals exclude zero.
- **The evaluation design matters.** On this data, a plain random 80/20 split would put an identical copy of 143 test rows into training.

Full results and definitions: [docs/EVALUATION.md](docs/EVALUATION.md).

## Evaluation methodology

```mermaid
flowchart LR
    A["512 byte values<br/>per file"] --> B["Group identical<br/>feature vectors"]
    B --> C["Group-aware 80/20 split<br/>(no group on both sides)"]
    C --> D["Development rows<br/>37,985"]
    C --> E["Final holdout rows<br/>9,497 (used once)"]
    D --> F["R3 features (314)<br/>+ scaler fitted on<br/>development rows only"]
    F --> G["Optional SMOTE<br/>(training rows only)"]
    G --> H["Train with early stopping on a<br/>group-aware subset of training rows"]
    H --> I["Frozen model"]
    E --> J["Same R3 features,<br/>frozen scaler"]
    I --> K["Predictions saved,<br/>then metrics"]
    J --> K
```

- **Model choice:** made on development data only, using a fixed internal validation split and grouped 3-fold cross-validation.
- **Final holdout:** evaluated once. Predictions were saved before any metric was computed.
- **Training length:** selected by early stopping on a separate group-aware subset of the training rows. Each model was then retrained on all training rows for exactly that length (seed 42).

Details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Data leakage safeguards

- **Grouped splits:** identical feature vectors are grouped, and every split (holdout, validation, cross-validation folds) has 0 groups on both sides.
- **Training-only fitting:** the scaler, SMOTE and class weights are fitted on training rows only; holdout rows pass only through frozen transforms.
- **Early stopping:** monitored on training-side rows, never on holdout rows.
- **Fixed before evaluation:** model and configuration choices, and the planned statistical comparisons, were fixed before the final evaluation.

## Class imbalance analysis

- **LightGBM:** class weights w_c = N / (K · n_c).
- **ANN (second variant):** SMOTE (k = 5, seed 42) on the scaled training rows, raising every class to the majority count. The training set grew from 37,985 to 85,540 rows, of which 47,555 are synthetic.
- **Result:** SMOTE raised minority recall but lowered accuracy and macro-F1. Whether it helps depends on whether missing a rare file type costs more than a false alarm.

## Installation and usage

Requires Python 3.12. The versions in `requirements.txt` are those the project was verified with.

```bash
pip install -r requirements.txt
python scripts/synthetic_demo.py                  # features, group-aware split, class weights, metrics (synthetic data)
python scripts/synthetic_demo.py --architectures  # also builds (does not train) the ANN and Hybrid networks
python -m pytest tests/
```

The demonstration uses synthetic data only. It shows how the interfaces work; it is not an experiment and does not reproduce the results above.

**Using the library on your own data** (requires data you are authorised to use):

```python
import sys; sys.path.insert(0, "src")
from bytelens import features, splitting, ann

r3, names = features.build("R3", X)                                   # X: (n, 512) uint8 byte values
groups = splitting.group_index(splitting.feature_group_hashes(X))
model = ann.train(X_train, y_train, smote=False)                      # ANN training procedure
proba = model.predict_proba(X_test)
```

### What runs here

| Component | Executable in this repository? |
|---|---|
| Feature engineering, group-aware splitting, imbalance tools, metrics | Yes |
| ANN: build, train (with your own data) and predict | Yes |
| Hybrid CNN + ANN: build the network | Yes. The research training loop is not included |
| LightGBM | **No.** The repository provides only its reference configuration (`bytelens.models.LGBM_REFERENCE`, `LGBM_STOPPING`) and the class-weight function. There is no LightGBM training or inference code, and `lightgbm` is not in `requirements.txt`. The LightGBM results above are historical research results |
| Reported results | Not reproducible from this repository alone (dataset and models not included) |

## Repository structure

```
ByteLens/
├── src/bytelens/        features, group-aware splitting, imbalance tools, metrics, ANN, model configurations
├── scripts/             synthetic_demo.py: software demonstration on synthetic data
├── configs/split.json   group-aware split settings
├── diagrams/            ANN architecture
├── tests/               automated tests (synthetic data only)
├── data/README.md       how to supply the dataset (not included)
└── docs/                methodology, evaluation, limitations, reproducibility
```

## Reproducibility status

- **Included:** the library code, copied from the project's validated code (code unchanged), plus tests and a synthetic demonstration.
- **Not included:** the dataset (redistribution rights unverified), trained models and predictions (derived from the same data), and the research training loops for LightGBM and the Hybrid model.
- **Consequence:** the reported numbers cannot be reproduced from this repository alone.

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Scientific limitations

- **Dataset provenance.** The origin of the dataset is undocumented. The class names come from the dataset's accompanying materials and cannot be verified from the data itself.
- **Feature count.** The dataset's accompanying task description mentions 255 features, but the data has 512. The data was used unchanged.
- **Grouping scope.** Grouping removes *exact* duplicates across the split, not near-duplicates. It also cannot prove that test files are independent of training files.
- **Comparability.** There was one final split and one model seed. The grouped split is a deliberate design choice, so results are not directly comparable with random-split benchmarks.
- **Prior holdout inspection.** Before the final evaluation, the holdout rows were examined only for split-quality diagnostics (duplicates, groups, near-duplicates), never for model choice. They were then evaluated once.

Full list: [docs/LIMITATIONS.md](docs/LIMITATIONS.md).
