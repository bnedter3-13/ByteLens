"""Evaluation metrics for the 20-class task. Pure functions; no data loading.

Conventions (fixed before any training):
  * Classes are always the fixed label set 0..K-1 (K = 20 for the project); the confusion matrix
    rows/columns follow this order regardless of which classes occur.
  * Undefined per-class values are NaN, never silently 0:
      recall/TPR  undefined if support == 0
      precision   undefined if the class is never predicted AND support == 0;
                  0.0 if never predicted but support > 0 (all positives missed)
      F1          2TP / (2TP + FP + FN); undefined only if TP + FP + FN == 0
      FPR         undefined if FP + TN == 0
    Macro averages are the mean over classes where the value is defined; the number of classes
    averaged is reported. With all classes present (the project's evaluation partitions are
    constructed so) this equals the standard definition.
  * accuracy = overall multiclass accuracy = trace(CM) / N. The mean of per-class one-vs-rest
    accuracies is reported only as `mean_one_vs_rest_accuracy` and is NOT a headline metric.
  * balanced_accuracy == macro_recall (identical by definition for unadjusted multiclass balanced
    accuracy with all classes present). Both names exist for compatibility; they are one metric.
  * Absent classes in secondary subsets: a class with support 0 that is never predicted has
    F1 = NaN and is excluded from macro averages (it carries no information); a class with
    support 0 that IS predicted has F1 = 0 and is included (false positives are penalised);
    a class with support > 0 that is never predicted has F1 = 0 and precision = 0 and is
    included. NaN handling can therefore never raise Macro-F1 above the sklearn value computed
    with labels = classes present in y_true or y_pred and zero_division = 0.
  * ROC-AUC / Average Precision have two explicit interfaces:
      kind="probability": (n, K) float matrix, values in [0, 1], rows summing to 1. Saturated
        values (exact 0 / 1, even one-hot rows) are VALID and only counted, never rejected.
      kind="score": (n, K) float matrix of continuous decision scores, finite; no range or
        normalisation requirement.
    Hard labels are rejected by the interface: 1-D label vectors, integer or boolean arrays.
"""
import numpy as np


class MetricError(ValueError):
    pass


def _check_labels(y, n_classes, name):
    y = np.asarray(y)
    if y.ndim != 1:
        raise MetricError("%s must be 1-D" % name)
    if len(y) and (y.min() < 0 or y.max() >= n_classes or not np.issubdtype(y.dtype, np.integer)):
        raise MetricError("%s must contain integer labels in 0..%d" % (name, n_classes - 1))
    return y.astype(np.int64)


def confusion_matrix(y_true, y_pred, n_classes):
    """Rows = true class, columns = predicted class, fixed order 0..n_classes-1."""
    yt = _check_labels(y_true, n_classes, "y_true")
    yp = _check_labels(y_pred, n_classes, "y_pred")
    if len(yt) != len(yp):
        raise MetricError("y_true and y_pred differ in length")
    return np.bincount(yt * n_classes + yp, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def _div(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    out = np.full(num.shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def per_class_counts(cm):
    tp = np.diag(cm)
    fn = cm.sum(1) - tp
    fp = cm.sum(0) - tp
    tn = cm.sum() - tp - fn - fp
    return tp, fp, tn, fn


def classification_metrics(y_true, y_pred, n_classes, class_names=None):
    """Overall and per-class metrics. Returns a dict with overall values and per-class arrays."""
    res = metrics_from_cm(confusion_matrix(y_true, y_pred, n_classes))
    if class_names is not None:
        if len(class_names) != n_classes:
            raise MetricError("class_names length != n_classes")
        res["class_names"] = list(class_names)
    return res


def metrics_from_cm(cm):
    """Metrics from a (possibly weighted) confusion matrix; same conventions as above."""
    cm = np.asarray(cm)
    n = cm.sum()
    if n == 0:
        raise MetricError("no samples")
    tp, fp, tn, fn = per_class_counts(cm)
    support = tp + fn
    n = float(n) if not np.issubdtype(cm.dtype, np.integer) else int(n)
    recall = _div(tp, support)
    precision = _div(tp, tp + fp)
    precision[(tp + fp == 0) & (support > 0)] = 0.0
    f1 = _div(2 * tp, 2 * tp + fp + fn)
    fpr = _div(fp, fp + tn)
    ovr_acc = (tp + tn) / n
    w = support / support.sum() if support.sum() else np.zeros(len(support))
    res = {
        "n_samples": n,
        "accuracy": float(tp.sum() / n),
        "macro_precision": float(np.nanmean(precision)),
        "macro_recall": float(np.nanmean(recall)),
        "macro_f1": float(np.nanmean(f1)),
        "macro_fpr": float(np.nanmean(fpr)),
        "weighted_f1": float(np.nansum(np.nan_to_num(f1) * w)) if support.sum() else float("nan"),
        "classes_averaged_recall": int(np.isfinite(recall).sum()),
        "classes_averaged_f1": int(np.isfinite(f1).sum()),
        "absent_classes": [int(c) for c in np.flatnonzero(support == 0)],
        "mean_one_vs_rest_accuracy": float(ovr_acc.mean()),
        "confusion_matrix": cm,
        "per_class": {"support": support, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                      "precision": precision, "recall": recall, "tpr": recall, "fpr": fpr, "f1": f1,
                      "one_vs_rest_accuracy": ovr_acc},
    }
    res["balanced_accuracy"] = res["macro_recall"]   # same metric, documented alias
    return res


def format_report(res, class_names):
    """Plain-text report (per-class table + overall), with support next to every per-class value."""
    pc = res["per_class"]
    lines = ["%-8s %7s %5s %5s %6s %5s %9s %9s %9s %9s" %
             ("class", "support", "TP", "FN", "FP", "TN", "TPR", "FPR", "precision", "F1")]
    for i, name in enumerate(class_names):
        lines.append("%-8s %7d %5d %5d %6d %5d %9.4f %9.4f %9.4f %9.4f" %
                     (name, pc["support"][i], pc["tp"][i], pc["fn"][i], pc["fp"][i], pc["tn"][i],
                      pc["tpr"][i], pc["fpr"][i], pc["precision"][i], pc["f1"][i]))
    lines += ["Overall multiclass accuracy = %.4f  (N = %d)" % (res["accuracy"], res["n_samples"]),
              "Macro precision = %.4f | Macro recall (= balanced accuracy) = %.4f | Macro-F1 = %.4f | "
              "Weighted-F1 = %.4f | Macro FPR = %.4f" % (res["macro_precision"], res["macro_recall"],
                                                         res["macro_f1"], res["weighted_f1"], res["macro_fpr"]),
              "(Mean one-vs-rest accuracy = %.4f is NOT the multiclass accuracy)" % res["mean_one_vs_rest_accuracy"]]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------
# Score-based metrics: ROC-AUC (One-vs-Rest) and Average Precision
# ------------------------------------------------------------------------------------------------
def validate_scores(scores, n_samples, n_classes, kind="probability", atol=1e-4):
    """Validate an (n_samples, n_classes) score matrix in label order. See module docstring."""
    if kind not in ("probability", "score"):
        raise MetricError("kind must be 'probability' or 'score'")
    raw = np.asarray(scores)
    if raw.ndim != 2 or raw.shape != (n_samples, n_classes):
        raise MetricError("scores must have shape (n_samples, n_classes) = (%d, %d) in label order, got %s "
                          "(hard label vectors are not valid ROC inputs)" % (n_samples, n_classes, raw.shape))
    if raw.dtype == bool or np.issubdtype(raw.dtype, np.integer):
        raise MetricError("integer/boolean matrix looks like hard predictions; pass float probabilities or scores")
    s = raw.astype(float)
    if not np.isfinite(s).all():
        raise MetricError("scores contain NaN or inf")
    if kind == "probability":
        if s.min() < -atol or s.max() > 1 + atol:
            raise MetricError("probabilities outside [0, 1]")
        if not np.allclose(s.sum(1), 1.0, atol=atol):
            raise MetricError("probability rows do not sum to 1")
    return s


def saturation(scores):
    """Diagnostic only: share of exact 0/1 entries and of one-hot rows (valid, never rejected)."""
    s = np.asarray(scores, float)
    return {"exact_0_or_1_share": float(np.isin(s, (0.0, 1.0)).mean()),
            "one_hot_rows": int(((s == 1.0).sum(1) == 1).sum())}


def roc_ovr(y_true, scores, n_classes, kind="probability"):
    """One-vs-Rest ROC per class + macro and micro ROC-AUC.

    per-class AUC: class c positive vs all others, using column c of `scores`; NaN (with reason)
      if the class has no positives or no negatives in y_true.
    macro AUC: unweighted mean of the defined per-class AUCs (count reported).
    micro AUC: ROC of all (sample, class) pairs pooled (one-hot y_true vs scores, flattened).
    """
    from sklearn.metrics import roc_auc_score, roc_curve
    yt = _check_labels(y_true, n_classes, "y_true")
    s = validate_scores(scores, len(yt), n_classes, kind)
    onehot = np.eye(n_classes, dtype=np.int8)[yt]
    curves, auc, undefined = {}, np.full(n_classes, np.nan), {}
    for c in range(n_classes):
        pos = int(onehot[:, c].sum())
        if pos == 0 or pos == len(yt):
            undefined[c] = "no positive samples" if pos == 0 else "no negative samples"
            continue
        fpr, tpr, _ = roc_curve(onehot[:, c], s[:, c])
        curves[c] = (fpr, tpr)
        auc[c] = roc_auc_score(onehot[:, c], s[:, c])
    fpr_m, tpr_m, _ = roc_curve(onehot.ravel(), s.ravel())
    return {"per_class_auc": auc, "macro_auc": float(np.nanmean(auc)) if np.isfinite(auc).any() else float("nan"),
            "macro_classes_averaged": int(np.isfinite(auc).sum()),
            "micro_auc": float(roc_auc_score(onehot.ravel(), s.ravel())),
            "curves": curves, "micro_curve": (fpr_m, tpr_m), "undefined": undefined}


def average_precision_ovr(y_true, scores, n_classes, kind="probability"):
    """Per-class / macro / micro Average Precision (step-wise sum of precision * recall increments,
    sklearn.average_precision_score). This is NOT the trapezoidal area under the PR curve."""
    from sklearn.metrics import average_precision_score, precision_recall_curve
    yt = _check_labels(y_true, n_classes, "y_true")
    s = validate_scores(scores, len(yt), n_classes, kind)
    onehot = np.eye(n_classes, dtype=np.int8)[yt]
    ap, curves, undefined = np.full(n_classes, np.nan), {}, {}
    for c in range(n_classes):
        if onehot[:, c].sum() == 0:
            undefined[c] = "no positive samples"
            continue
        ap[c] = average_precision_score(onehot[:, c], s[:, c])
        p, r, _ = precision_recall_curve(onehot[:, c], s[:, c])
        curves[c] = (r, p)
    return {"per_class_ap": ap, "macro_ap": float(np.nanmean(ap)) if np.isfinite(ap).any() else float("nan"),
            "micro_ap": float(average_precision_score(onehot.ravel(), s.ravel())),
            "curves": curves, "undefined": undefined}


def plot_roc_curves(roc, class_names, path, title="One-vs-Rest ROC curves"):
    """Display/save per-class ROC curves with AUC in the legend, plus the micro-average curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.get_cmap("tab20")
    for c, (fpr, tpr) in roc["curves"].items():
        ax.plot(fpr, tpr, lw=1, color=cmap(c % 20), label="%s (AUC %.3f)" % (class_names[c], roc["per_class_auc"][c]))
    fpr, tpr = roc["micro_curve"]
    ax.plot(fpr, tpr, "k--", lw=2, label="micro-average (AUC %.3f)" % roc["micro_auc"])
    ax.plot([0, 1], [0, 1], color="gray", lw=0.6, ls=":")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("%s — macro AUC %.3f (%d classes)" % (title, roc["macro_auc"], roc["macro_classes_averaged"]))
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
