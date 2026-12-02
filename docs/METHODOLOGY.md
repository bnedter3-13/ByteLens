# Methodology

## Data

The dataset has 47,482 rows, each with 512 integer byte values (0–255) and a class label 0–19. The class names are csv, dbase3, doc, eps, gif, gz, html, jpg, kmz, log, pdf, png, ppt, ps, swf, text, txt, unk, xls and xml. Class sizes range from 66 (dbase3) to 5,346 (log).

The data audit found:
- **Exact duplicates:** 88 groups of identical feature vectors cover 779 rows. The two largest groups have 243 rows (an all-zero vector) and 224 rows.
- **Conflicting labels:** 9 of those groups (286 rows) carry more than one label. At least 170 predictions must therefore be wrong, which caps accuracy at 99.64 % on this data.

## Group-aware evaluation (leakage control)

Rows with an identical 512-value vector form one group (`bytelens.splitting`). Every split uses scikit-learn's `StratifiedGroupKFold`, so a group never appears on both sides. A candidate split is accepted only if it passes all hard constraints:
- no group is shared between the two sides;
- every class is present on both sides;
- the evaluation share is 18–22 %.

The settings are in [`configs/split.json`](../configs/split.json).

| Split | Purpose | Seed | Result |
|---|---|---:|---|
| Final test split | 37,985 development / 9,497 final-test rows | 42 | 0 shared groups |
| Internal validation | model comparison inside the development rows | 43 | 0 shared groups |
| Grouped 3-fold CV | confirmation inside the development rows | 44 | 0 shared groups per fold |

For comparison, a conventional stratified random 80/20 split of the same data shares 34 groups, and 143 test rows then have an identical copy in training.

**Other safeguards, all applied in the code and checked in the training records:**
- Everything that is fitted uses training rows only: the feature scaler, SMOTE and the class weights. Test rows only pass through frozen transforms.
- Early stopping monitors a separate group-aware subset of the *training* rows (10 % of them), never test rows.
- Model and configuration choices used development data only. The recommended model was fixed and recorded internally before the final evaluation. This was an internal record, not a formal external preregistration.
- The final test rows were evaluated once. Predictions were saved and checked before any metric was computed.

## Feature engineering (`bytelens.features`)

All features are computed row by row and deterministically; nothing is learned from the data.

| Name | Content | Size |
|---|---|---:|
| R0 | original 512 values | 512 |
| R1 | normalised 256-bin byte histogram | 256 |
| R2 | compact statistics: value categories, entropy, runs, lag similarity, block statistics | 58 |
| **R3** | **R1 + R2 (used by the final models)** | **314** |

This is feature *engineering*, not feature selection. A learned feature selection was explored during development but is not part of the final models, and no feature-selection benefit is claimed.

## Models

| Model | Input | Configuration | Selected training length |
|---|---|---|---|
| ANN ("ANN D") | R3, standardised | 3 × Dense 128 (elu, he_uniform, Dropout 0.3, L2 1e-4) → Dense 20 softmax; RMSprop (lr 0.001); sparse categorical cross-entropy; batch 256; max 60 epochs, early stopping (patience 5, min_delta 0.001) | 13 epochs (before SMOTE), 4 epochs (after SMOTE) |
| Hybrid CNN + ANN | 512 bytes + R3 | byte embedding 16 → Conv1D 32 → MaxPool → Conv1D 64 → global avg + max pooling, fused with an R3 branch (128 → 64) → Dense 128 → 20; Adam 1e-3; batch 128; max 40 epochs | 10 epochs |
| LightGBM | R3 | 600 trees max, learning rate 0.1, 63 leaves, column subsample 0.5, L2 1.0; class weights N / (20 · n_c) as sample weights; early stopping after 30 rounds | 96 iterations |

**Training procedure (all models).** A group-aware 90/10 split of the training rows picks the training length at the first minimum of the stopping loss. The model is then retrained on all training rows for exactly that length, with seed 42. The ANN procedure is `bytelens.ann.train`. The Hybrid and LightGBM configurations are in `bytelens.models`.

## Class imbalance (`bytelens.imbalance`)

- **Class weights:** w_c = N / (K · n_c), used by LightGBM.
- **SMOTE:** imbalanced-learn, k = 5, seed 42. It is applied to the scaled R3 training rows *after* the split, raising every class to the majority count: 37,985 → 85,540 rows, of which 47,555 are synthetic. Stopping rows and test rows are never resampled.

## Extent of hyperparameter tuning (ANN)

This was targeted tuning on development data, not a full hyperparameter optimisation:
- **Tuned:** the number of epochs, by early stopping in every run.
- **Tuned:** the loss function. A one-factor comparison against label-smoothed cross-entropy, categorical hinge and MSE found cross-entropy best supported; label smoothing showed no clear difference.
- **Partially explored:** layer count and size, activation, initializer and optimizer. They were sampled only jointly, in 20 random configurations, and challengers were then confirmed against the incumbent. The incumbent initializer (he_uniform) was not itself among the sampled alternatives.
- **Not tuned:** batch size, dropout, L2, learning rate and seed (fixed by design).

No configuration is claimed to be globally optimal. This repository makes no tuning claim for the LightGBM and Hybrid reference configurations beyond what is listed here.
