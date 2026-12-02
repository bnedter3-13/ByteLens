"""Reference configurations of the Hybrid CNN + ANN and the class-weighted LightGBM models, copied verbatim from
the project's validated trainer module (constants, build_hybrid, alpha_weights). The research training loops
depend on the project's data-access layer and are not part of this package; see docs/REPRODUCIBILITY.md.

The final LightGBM model used LGBM_REFERENCE with class weights alpha = 1 (w_c = N / (K n_c), sample weights)
and early stopping (LGBM_STOPPING); the final Hybrid used HYBRID_REFERENCE with build_hybrid."""
import numpy as np

from . import imbalance as I

N_CLASSES = 20


HYBRID_REFERENCE = {"embedding_dim": 16, "filters1": 32, "filters2": 64, "kernel": 5, "r3_width": 128, "fusion_width": 128,
                    "dropout": 0.3, "learning_rate": 1e-3, "batch_size": 128, "l2": 0.0, "max_epochs": 40,
                    "patience": 5, "min_delta": 1e-3, "stopping_n_splits": 10, "stopping_seed": 42}

def build_hybrid(c):
    from tensorflow import keras
    L = keras.layers
    reg = (lambda: keras.regularizers.l2(c["l2"])) if c["l2"] else (lambda: None)
    si = keras.Input(shape=(512,), dtype="int32", name="bytes")
    x = L.Embedding(256, c["embedding_dim"], mask_zero=False, name="byte_embedding")(si)
    x = L.Conv1D(c["filters1"], c["kernel"], activation="relu", padding="same", name="seq_conv1", kernel_regularizer=reg())(x)
    x = L.MaxPooling1D(2, name="seq_pool1")(x)
    x = L.Conv1D(c["filters2"], c["kernel"], activation="relu", padding="same", name="seq_conv2", kernel_regularizer=reg())(x)
    sz = L.Concatenate(name="seq_pooled")([L.GlobalAveragePooling1D(name="seq_gap")(x), L.GlobalMaxPooling1D(name="seq_gmp")(x)])
    ri = keras.Input(shape=(314,), dtype="float32", name="r3")
    r = L.Dense(c["r3_width"], activation="relu", name="r3_dense1", kernel_regularizer=reg())(ri)
    r = L.Dropout(c["dropout"], name="r3_dropout")(r)
    rz = L.Dense(c["r3_width"] // 2, activation="relu", name="r3_dense2", kernel_regularizer=reg())(r)
    z = L.Concatenate(name="fusion_concat")([sz, rz])
    z = L.Dense(c["fusion_width"], activation="relu", name="fusion_dense", kernel_regularizer=reg())(z)
    z = L.Dropout(c["dropout"], name="fusion_dropout")(z)
    out = L.Dense(N_CLASSES, activation="softmax", name="probabilities")(z)
    m = keras.Model([si, ri], out, name="hybrid_embedding")
    m.compile(optimizer=keras.optimizers.Adam(c["learning_rate"]), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


LGBM_REFERENCE = {"objective": "multiclass", "n_estimators": 600, "learning_rate": 0.1, "num_leaves": 63, "max_depth": -1,
                  "min_child_samples": 20, "subsample": 1.0, "colsample_bytree": 0.5, "reg_lambda": 1.0,
                  "class_weight": None, "n_jobs": 4, "random_state": 42, "verbose": -1}

LGBM_STOPPING = {"n_splits": 10, "seed": 42, "early_stopping_rounds": 30}

def alpha_weights(y, alpha):
    """Per-class weights (N / (K n_c)) ** alpha from THIS label vector only. No normalisation."""
    base = I.class_weights(np.asarray(y))                      # raises if a class is absent
    return {c: float(base[c] ** float(alpha)) for c in base}
