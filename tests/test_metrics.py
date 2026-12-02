"""Tests for src/metrics.py on small synthetic examples only."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn import metrics as skm
from sklearn.preprocessing import label_binarize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bytelens import metrics as M  # noqa: E402

# 3 classes, hand-checkable
Y_TRUE = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 2])
Y_PRED = np.array([0, 0, 1, 1, 2, 2, 2, 2, 0, 2])


def test_confusion_matrix_fixed_order_and_values():
    cm = M.confusion_matrix(Y_TRUE, Y_PRED, 3)
    assert cm.tolist() == [[2, 1, 0], [0, 1, 1], [1, 0, 4]]
    # fixed order even when a class never occurs
    cm4 = M.confusion_matrix(Y_TRUE, Y_PRED, 4)
    assert cm4.shape == (4, 4) and cm4[3].sum() == 0 and cm4[:, 3].sum() == 0


def test_counts_tpr_fpr_precision_f1():
    r = M.classification_metrics(Y_TRUE, Y_PRED, 3)
    pc = r["per_class"]
    assert pc["tp"].tolist() == [2, 1, 4] and pc["fn"].tolist() == [1, 1, 1]
    assert pc["fp"].tolist() == [1, 1, 1] and pc["tn"].tolist() == [6, 7, 4]
    assert pc["tpr"] == pytest.approx([2 / 3, 1 / 2, 4 / 5])
    assert pc["fpr"] == pytest.approx([1 / 7, 1 / 8, 1 / 5])
    assert pc["precision"] == pytest.approx([2 / 3, 1 / 2, 4 / 5])
    assert pc["f1"] == pytest.approx([2 / 3, 1 / 2, 4 / 5])
    assert r["accuracy"] == pytest.approx(0.7)


def test_matches_sklearn_and_balanced_accuracy_equivalence():
    rng = np.random.default_rng(0)
    yt = rng.integers(0, 5, 300)
    yp = np.where(rng.random(300) < 0.6, yt, rng.integers(0, 5, 300))
    r = M.classification_metrics(yt, yp, 5)
    p, rc, f, _ = skm.precision_recall_fscore_support(yt, yp, labels=range(5), zero_division=0)
    assert r["per_class"]["precision"] == pytest.approx(p)
    assert r["per_class"]["recall"] == pytest.approx(rc)
    assert r["macro_f1"] == pytest.approx(skm.f1_score(yt, yp, average="macro"))
    assert r["weighted_f1"] == pytest.approx(skm.f1_score(yt, yp, average="weighted"))
    assert r["accuracy"] == pytest.approx(skm.accuracy_score(yt, yp))
    assert r["balanced_accuracy"] == r["macro_recall"] == pytest.approx(skm.balanced_accuracy_score(yt, yp))


def test_overall_accuracy_differs_from_mean_ovr_accuracy():
    r = M.classification_metrics(Y_TRUE, Y_PRED, 3)
    assert r["mean_one_vs_rest_accuracy"] == pytest.approx((8 + 8 + 8) / 30)
    assert r["mean_one_vs_rest_accuracy"] != pytest.approx(r["accuracy"])


def test_absent_class_handling():
    # class 3 never occurs and is never predicted; class 2 is predicted but absent from y_true
    yt = np.array([0, 0, 1, 1])
    yp = np.array([0, 2, 1, 1])
    r = M.classification_metrics(yt, yp, 4)
    pc = r["per_class"]
    assert np.isnan(pc["recall"][2]) and np.isnan(pc["recall"][3])
    assert pc["precision"][2] == 0.0 and np.isnan(pc["precision"][3])
    assert pc["f1"][2] == 0.0 and np.isnan(pc["f1"][3])
    assert r["absent_classes"] == [2, 3] and r["classes_averaged_recall"] == 2
    assert r["macro_recall"] == pytest.approx((0.5 + 1.0) / 2)
    # a missed class (support > 0, never predicted) gets precision 0, not NaN
    r2 = M.classification_metrics(np.array([0, 1]), np.array([0, 0]), 2)
    assert r2["per_class"]["precision"][1] == 0.0 and r2["per_class"]["recall"][1] == 0.0


def test_invalid_labels_rejected():
    with pytest.raises(M.MetricError):
        M.confusion_matrix([0, 3], [0, 1], 3)
    with pytest.raises(M.MetricError):
        M.confusion_matrix([0, 1], [0], 3)


def _probs(seed=0, n=200, k=4):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k)) + 2.0 * np.eye(k)[y]
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return y, p


def test_roc_auc_matches_sklearn():
    y, p = _probs()
    r = M.roc_ovr(y, p, 4)
    assert r["macro_auc"] == pytest.approx(skm.roc_auc_score(y, p, multi_class="ovr", average="macro"))
    assert r["micro_auc"] == pytest.approx(skm.roc_auc_score(label_binarize(y, classes=range(4)), p, average="micro"))
    for c in range(4):
        assert r["per_class_auc"][c] == pytest.approx(skm.roc_auc_score(y == c, p[:, c]))


def test_roc_perfect_and_inverted():
    y = np.array([0, 0, 1, 1])
    perfect = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.1, 0.9]])
    assert M.roc_ovr(y, perfect, 2)["macro_auc"] == 1.0
    assert M.roc_ovr(y, perfect[:, ::-1], 2)["macro_auc"] == 0.0


def test_roc_absent_class_is_undefined():
    y, p = _probs(k=3)
    y = np.where(y == 2, 0, y)                       # class 2 has no positives
    r = M.roc_ovr(y, p, 3)
    assert np.isnan(r["per_class_auc"][2]) and r["undefined"][2] == "no positive samples"
    assert r["macro_classes_averaged"] == 2


def test_roc_rejects_hard_labels_and_bad_scores():
    y = np.array([0, 1, 2, 1])
    with pytest.raises(M.MetricError, match="shape"):
        M.roc_ovr(y, y, 3)                                   # 1-D hard label vector
    with pytest.raises(M.MetricError, match="hard"):
        M.roc_ovr(y, np.eye(3, dtype=int)[y], 3)             # integer one-hot = hard labels
    with pytest.raises(M.MetricError, match="hard"):
        M.roc_ovr(y, np.eye(3, dtype=bool)[y], 3, kind="score")
    with pytest.raises(M.MetricError, match="sum to 1"):
        M.roc_ovr(y, np.full((4, 3), 0.5), 3)
    with pytest.raises(M.MetricError, match="kind"):
        M.roc_ovr(y, np.full((4, 3), 1 / 3), 3, kind="logits")


def test_saturated_probabilities_are_valid():
    # a confident model may output exact 0/1 probabilities, even one-hot rows: valid input
    y = np.array([0, 1, 2, 1, 0, 2])
    p = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [0.2, 0.8, 0], [0.6, 0.4, 0], [0, 0.3, 0.7]])
    r = M.roc_ovr(y, p, 3)
    assert r["macro_auc"] == pytest.approx(skm.roc_auc_score(y, p, multi_class="ovr"))
    assert M.saturation(p)["one_hot_rows"] == 3
    assert M.roc_ovr(y, np.eye(3)[y].astype(float), 3)["macro_auc"] == 1.0   # float one-hot accepted


def test_decision_scores_interface():
    y = np.array([0, 1, 2, 1, 0, 2])
    scores = np.random.default_rng(0).normal(size=(6, 3)) * 10        # unnormalised, negative values
    r = M.roc_ovr(y, scores, 3, kind="score")
    assert r["per_class_auc"][0] == pytest.approx(skm.roc_auc_score(y == 0, scores[:, 0]))
    with pytest.raises(M.MetricError, match="outside"):
        M.roc_ovr(y, scores, 3)                                       # not probabilities


def test_zero_prediction_class_counts_in_macro_f1():
    yt = np.array([0, 0, 1, 1, 2, 2])
    yp = np.array([0, 0, 1, 1, 1, 0])                 # class 2 has support 2, never predicted
    r = M.classification_metrics(yt, yp, 3)
    assert r["per_class"]["f1"][2] == 0.0 and r["per_class"]["precision"][2] == 0.0
    assert r["classes_averaged_f1"] == 3
    assert r["macro_f1"] == pytest.approx(skm.f1_score(yt, yp, labels=range(3), average="macro", zero_division=0))


def test_nan_handling_never_inflates_vs_sklearn_present_labels():
    rng = np.random.default_rng(5)
    yt = rng.integers(0, 4, 50)                       # classes 4..5 absent from y_true
    yp = np.where(rng.random(50) < 0.5, yt, rng.integers(0, 6, 50))
    r = M.classification_metrics(yt, yp, 6)
    present = sorted(set(yt) | set(yp))
    assert r["macro_f1"] == pytest.approx(skm.f1_score(yt, yp, labels=present, average="macro", zero_division=0))


def test_weighted_cm_equals_row_duplication():
    yt = np.array([0, 1, 1, 2])
    yp = np.array([0, 1, 2, 2])
    w = np.array([2, 1, 3, 1])
    cm_w = np.bincount(yt * 3 + yp, weights=w, minlength=9).reshape(3, 3)
    r_w = M.metrics_from_cm(cm_w)
    r_d = M.classification_metrics(np.repeat(yt, w), np.repeat(yp, w), 3)
    assert r_w["macro_f1"] == pytest.approx(r_d["macro_f1"]) and r_w["accuracy"] == pytest.approx(r_d["accuracy"])


def test_average_precision_matches_sklearn():
    y, p = _probs(seed=3)
    r = M.average_precision_ovr(y, p, 4)
    assert r["macro_ap"] == pytest.approx(skm.average_precision_score(label_binarize(y, classes=range(4)), p, average="macro"))
    assert r["micro_ap"] == pytest.approx(skm.average_precision_score(label_binarize(y, classes=range(4)), p, average="micro"))


def test_plot_roc_and_report(tmp_path):
    y, p = _probs()
    names = ["a", "b", "c", "d"]
    out = M.plot_roc_curves(M.roc_ovr(y, p, 4), names, tmp_path / "roc.png")
    assert Path(out).stat().st_size > 1000
    text = M.format_report(M.classification_metrics(y, p.argmax(1), 4), names)
    assert "Overall multiclass accuracy" in text and "NOT the multiclass accuracy" in text
