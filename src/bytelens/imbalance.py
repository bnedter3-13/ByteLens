"""Class-imbalance interventions (training-only). Nothing here sees evaluation rows.

All functions operate on the labels / features of ONE authorized training subset (a stopping-fit
fitting subset, a full-training refit partition or a CV fold's training rows) and must be called
again, independently, for every such subset.

    class_weights(y)                 w_c = N / (K * n_c) from the subset's original labels
    full_balance_targets(y)          every class raised to the subset's majority count (majority unchanged)
    capped_targets(y, max_factor)    deterministic water-filling: raise the smallest classes to a common
                                     level L (largest integer with sum max(n_c, L) <= floor(max_factor*N))
    ros_indices(y, targets, seed)    original rows first, then per-class duplicates drawn with replacement
    smote_resample(Xs, y, targets, seed, k)   imblearn SMOTE on an already-scaled R3 matrix
    smote_k(y, targets, k=5)         frozen neighbour fallback: min(k, smallest oversampled class - 1)
    make_focal_loss(gamma, alpha)    multiclass focal loss on softmax probabilities (sparse labels)
    StoppingCE                       unweighted CE (+ model regularization penalty, the Keras val_loss
                                     convention) on untouched stopping rows, with EarlyStopping semantics
    audit_r3(...)                    numerical / constraint audit of inverse-transformed synthetic R3 vectors
"""
import numpy as np

N_CLASSES = 20
FORBIDDEN_HYBRID_INTERVENTIONS = ("smote",)


class InterventionError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------
def class_counts(y, k=N_CLASSES):
    return np.bincount(np.asarray(y, dtype=int), minlength=k)


def class_weights(y, k=N_CLASSES):
    n = class_counts(y, k)
    if (n == 0).any():
        raise InterventionError("class absent from training subset: %s" % np.flatnonzero(n == 0).tolist())
    w = len(y) / (k * n.astype(np.float64))
    return {int(c): float(w[c]) for c in range(k)}


def weight_summary(y, w):
    n = class_counts(y)
    arr = np.array([w[c] for c in range(N_CLASSES)])
    applied = arr[np.asarray(y, dtype=int)]
    return {"counts": n.tolist(), "weights": arr.round(6).tolist(), "min": float(arr.min()), "max": float(arr.max()),
            "ratio": float(arr.max() / arr.min()), "mean_applied_sample_weight": float(applied.mean()), "n": int(len(y))}


def full_balance_targets(y, k=N_CLASSES):
    n = class_counts(y, k)
    return {int(c): int(max(n[c], n.max())) for c in range(k)}


def capped_targets(y, max_factor=2.0, k=N_CLASSES):
    n = class_counts(y, k)
    budget = int(np.floor(max_factor * len(y)))
    if np.maximum(n, n.max()).sum() <= budget:
        return full_balance_targets(y, k)
    lo, hi = int(n.min()), int(n.max())
    while lo < hi:                                     # largest L with sum(max(n, L)) <= budget
        mid = (lo + hi + 1) // 2
        if np.maximum(n, mid).sum() <= budget:
            lo = mid
        else:
            hi = mid - 1
    return {int(c): int(max(n[c], lo)) for c in range(k)}


def ros_indices(y, targets, seed):
    """Indices INTO the given subset: all original rows (in order) + duplicates drawn with replacement."""
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    extra = []
    for c in range(N_CLASSES):
        members = np.flatnonzero(y == c)
        need = int(targets[c]) - len(members)
        if need < 0:
            raise InterventionError("target below original count for class %d" % c)
        if need:
            extra.append(rng.choice(members, size=need, replace=True))
    return np.concatenate([np.arange(len(y))] + extra).astype(np.int64)


def smote_k(y, targets, k=5):
    n = class_counts(y)
    over = [c for c in range(N_CLASSES) if targets[c] > n[c]]
    if not over:
        return k
    kk = min(k, int(min(n[c] for c in over)) - 1)
    if kk < 1:
        raise InterventionError("SMOTE impossible: an oversampled class has fewer than two samples")
    return kk


def smote_resample(Xs, y, targets, seed, k=5):
    from imblearn.over_sampling import SMOTE
    kk = smote_k(y, targets, k)
    sm = SMOTE(sampling_strategy={int(c): int(t) for c, t in targets.items()}, k_neighbors=kk, random_state=seed)
    Xr, yr = sm.fit_resample(Xs, y)
    if not np.array_equal(Xr[:len(Xs)], Xs) or not np.array_equal(yr[:len(y)], y):
        raise InterventionError("SMOTE did not preserve original rows first")
    if not np.isfinite(Xr).all():
        raise InterventionError("non-finite synthetic vectors")
    return Xr.astype(np.float32), np.asarray(yr), kk


def resample_record(y_before, y_after, n_synthetic=0, n_duplicated=0):
    b, a = class_counts(y_before), class_counts(y_after)
    return {"before": b.tolist(), "after": a.tolist(), "n_before": int(b.sum()), "n_after": int(a.sum()),
            "expansion_factor": round(a.sum() / b.sum(), 4), "n_synthetic": int(n_synthetic), "n_duplicated": int(n_duplicated),
            "imbalance_ratio_before": round(b.max() / b.min(), 3), "imbalance_ratio_after": round(a.max() / a.min(), 3)}


# ------------------------------------------------------------------------------------------------
def make_focal_loss(gamma=2.0, alpha=None, eps=1e-7):
    """FL = -alpha_y (1 - p_y)^gamma log p_y on SOFTMAX PROBABILITIES (no second softmax).
    Probabilities are clipped to [eps, 1 - eps] exactly as Keras' probability cross-entropy, so
    gamma = 0, alpha = 1 reproduces sparse categorical cross-entropy. Mean reduction over the batch."""
    import tensorflow as tf
    a = None if alpha is None else tf.constant(np.asarray(alpha, dtype=np.float32))

    def focal_loss(y_true, y_pred):
        yt = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        p = y_pred / tf.reduce_sum(y_pred, axis=-1, keepdims=True)
        p = tf.clip_by_value(p, eps, 1.0 - eps)
        py = tf.gather(p, yt[:, None], axis=1, batch_dims=1)[:, 0]
        loss = -tf.pow(1.0 - py, gamma) * tf.math.log(py)
        if a is not None:
            loss = loss * tf.gather(a, yt)
        return loss
    focal_loss.__name__ = "focal_loss"
    return focal_loss


def sparse_ce(proba, y, eps=1e-7):
    p = proba / proba.sum(1, keepdims=True)
    p = np.clip(p, eps, 1 - eps)
    return float(-np.log(p[np.arange(len(y)), np.asarray(y, dtype=int)]).mean())


def stopping_ce_callback(x_stop, y_stop, patience, min_delta):
    """Unweighted CE on the untouched stopping rows + model regularization penalty (= the Keras val_loss
    of a CE-compiled model), with keras.callbacks.EarlyStopping semantics (mode min, baseline inf)."""
    from tensorflow import keras

    class StoppingCE(keras.callbacks.Callback):
        def on_train_begin(self, logs=None):
            self.history, self.best, self.wait = [], np.inf, 0

        def on_epoch_end(self, epoch, logs=None):
            p = self.model.predict(x_stop, verbose=0, batch_size=2048).astype(np.float64)
            reg = float(sum(float(v) for v in self.model.losses)) if self.model.losses else 0.0
            ce = sparse_ce(p, y_stop) + reg
            self.history.append(ce)
            if logs is not None:
                logs["val_ce"] = ce
            if ce < self.best - min_delta:
                self.best, self.wait = ce, 0
            else:
                self.wait += 1
                if self.wait >= patience:
                    self.model.stop_training = True
    return StoppingCE()


# ------------------------------------------------------------------------------------------------
def audit_r3(V, names, ref=None, tol=1e-4):
    """Audit (inverse-transformed) R3 vectors. Returns per-check violation counts / fractions.
    No clipping, rounding or renormalisation is applied. `ref` = original vectors, for reference tolerances."""
    V = np.asarray(V, dtype=np.float64)
    names = list(names)
    ix = {n: i for i, n in enumerate(names)}
    H = V[:, :256]
    out = {"n": int(len(V)), "shape": list(V.shape), "finite": bool(np.isfinite(V).all()),
           "feature_order_ok": names[:256] == ["hist_%03d" % v for v in range(256)] and len(names) == 314}

    def frac(mask):
        return {"count": int(mask.sum()), "fraction": round(float(mask.mean()), 6)}
    out["hist_negative"] = frac((H < -tol).any(1))
    out["hist_sum_not_1"] = frac(np.abs(H.sum(1) - 1) > 1e-3)
    out["hist_not_multiple_of_1_512"] = frac((np.abs(H * 512 - np.round(H * 512)) > 1e-2).any(1))
    props = ["distinct_values_frac", "max_byte_prop", "zero_prop", "printable_ascii_prop", "whitespace_prop", "high_byte_prop",
             "control_prop", "ff_prop", "digit_prop", "alpha_prop", "entropy_bits_over8", "concentration_sum_p2",
             "repeated_value_prop", "mean", "std", "min", "max", "median", "q10", "q25", "q75", "q90",
             "max_run_frac", "mean_run_frac", "n_runs_frac", "small_diff_le8_prop"] + [n for n in names if n.startswith("eq_lag")]
    props = [p for p in props if p in ix]
    out["proportion_out_of_0_1"] = {p: int(((V[:, ix[p]] < -tol) | (V[:, ix[p]] > 1 + tol)).sum()) for p in props}
    out["proportion_out_of_0_1_any"] = frac(np.column_stack([(V[:, ix[p]] < -tol) | (V[:, ix[p]] > 1 + tol) for p in props]).any(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        Hp = np.clip(H, 0, None)
        ent = -np.where(Hp > 0, Hp * np.log2(np.where(Hp > 0, Hp, 1)), 0).sum(1) / 8
    checks = {"zero_prop==hist_000 (linear)": np.abs(V[:, ix["zero_prop"]] - H[:, 0]),
              "ff_prop==hist_255 (linear)": np.abs(V[:, ix["ff_prop"]] - H[:, 255]),
              "max_byte_prop==max(hist) (nonlinear)": np.abs(V[:, ix["max_byte_prop"]] - H.max(1)),
              "distinct_values_frac==(hist>0)/256 (nonlinear)": np.abs(V[:, ix["distinct_values_frac"]] - (H > 1e-6).sum(1) / 256),
              "entropy_over8==H(hist)/8 (nonlinear)": np.abs(V[:, ix["entropy_bits_over8"]] - ent),
              "concentration==sum(hist^2) (nonlinear)": np.abs(V[:, ix["concentration_sum_p2"]] - (H ** 2).sum(1)),
              "min<=q10<=q25<=median<=q75<=q90<=max (order)": None}
    order = ["min", "q10", "q25", "median", "q75", "q90", "max"]
    cons = {}
    for k, dev in checks.items():
        if dev is None:
            viol = (np.diff(V[:, [ix[o] for o in order]], axis=1) < -tol).any(1)
        else:
            viol = dev > 1e-3
        cons[k] = frac(viol)
    out["cross_feature_consistency_violations"] = cons
    out["any_individual_constraint_violation"] = frac((H < -tol).any(1) | (np.abs(H.sum(1) - 1) > 1e-3) |
                                                      np.column_stack([(V[:, ix[p]] < -tol) | (V[:, ix[p]] > 1 + tol) for p in props]).any(1))
    out["min_max_per_feature"] = {"min": V.min(0).round(6).tolist(), "max": V.max(0).round(6).tolist()}
    if ref is not None:
        R = np.asarray(ref, dtype=np.float64)
        lo, hi = R.min(0), R.max(0)
        outside = (V < lo - tol) | (V > hi + tol)
        out["outside_original_training_range"] = frac(outside.any(1))
        out["features_ever_outside_original_range"] = int(outside.any(0).sum())
    return out
