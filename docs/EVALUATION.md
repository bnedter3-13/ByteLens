# Evaluation

All numbers below come from one evaluation of four frozen models on the 9,497 final-test rows. Nothing was retrained or re-tuned afterwards.

## Metrics

| Metric | Definition |
|---|---|
| Accuracy | correct predictions / all predictions (multiclass) |
| Macro-F1 | unweighted mean of the 20 per-class F1 scores |
| Minority recall | mean recall of the seven classes with fewer than 1,000 samples: csv, dbase3, gif, html, jpg, xls, xml |
| ROC-AUC | one-vs-rest AUC from predicted probabilities, averaged over the 20 classes (macro) |

Implementation and edge-case conventions: [`src/bytelens/metrics.py`](../src/bytelens/metrics.py).

## Results

| Model | Accuracy | Macro-F1 | Minority recall | Weighted-F1 | ROC-AUC macro | Log loss |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM (class-weighted) | 0.8779 | 0.8730 | 0.8617 | 0.8787 | 0.9919 | 0.364 |
| Hybrid CNN + ANN | 0.8642 | 0.8634 | 0.8649 | 0.8647 | 0.9913 | 0.388 |
| ANN before SMOTE | 0.8394 | 0.8387 | 0.8667 | 0.8405 | 0.9888 | 0.450 |
| ANN after SMOTE | 0.8040 | 0.8029 | 0.9037 | 0.8084 | 0.9853 | 0.574 |

## Statistical comparison

The intervals are paired grouped-bootstrap 95 % intervals for the **difference between two models**:
- the same resampled test rows are used for both models in each resample;
- whole groups of identical rows are resampled together;
- 1,000 resamples, seed 42.

They describe uncertainty about the *difference*, not about either model's own score. The four comparisons were declared before the final evaluation.

| Comparison (first − second) | Accuracy | Macro-F1 | Minority recall |
|---|---|---|---|
| ANN after SMOTE − ANN before SMOTE | [−0.0408, −0.0300] | [−0.0440, −0.0286] | [+0.0225, +0.0523] |
| LightGBM − ANN before SMOTE | [+0.0323, +0.0444] | [+0.0268, +0.0420] | [−0.0228, +0.0116] |
| Hybrid − ANN before SMOTE | [+0.0197, +0.0300] | [+0.0182, +0.0311] | [−0.0180, +0.0134] |
| LightGBM − Hybrid | [+0.0076, +0.0194] | [+0.0020, +0.0167] | [−0.0207, +0.0143] |

## Interpretation

- **SMOTE.** Minority recall rose (+3.7 points) while accuracy (−3.5) and macro-F1 (−3.6) fell. All three intervals exclude zero, so SMOTE traded precision on common classes for recall on rare ones; it is not an overall improvement.
- **LightGBM vs Hybrid.** LightGBM was ahead on accuracy and macro-F1, and both intervals lie above zero. The macro-F1 lead is small, though (+0.2 to +1.7 points), and comes from one split and one seed, so it should not be read as a decisive ranking. LightGBM was not better on minority recall: that interval includes zero.
- **Minority recall** was highest for the ANN after SMOTE.
- **Model size is not comparable across families.** The neural networks have 75,924 (ANN) and 92,852 (Hybrid) parameters; the LightGBM model has 195,492 tree nodes.

## Development evidence (a different protocol)

Before the final evaluation, pooled grouped 3-fold cross-validation inside the development rows gave macro-F1 0.8244 (ANN), 0.8538 (LightGBM) and 0.8485 (Hybrid). These numbers are not directly comparable with the final-test table.
