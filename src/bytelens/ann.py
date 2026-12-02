"""ANN D (the project's reference ANN): build, train with the frozen procedure, save/load, predict.

Adapted line for line (no numerical change) from this project's validated research code (baseline, split,
trainer and final-pipeline modules), without its research-only dependencies.
  train(smote=False) reproduces the before-SMOTE model procedure (F1); train(smote=True) the after-SMOTE one (F2).
Only numpy, scikit-learn, imbalanced-learn and TensorFlow/Keras are used.

Frozen procedure (training rows only):
  group-aware fitting/stopping split (StratifiedGroupKFold(10, shuffle, seed 42), fold 0 = stopping rows)
  -> StandardScaler on the fitting rows -> [F2: SMOTE on the scaled fitting rows] -> ANN, early stopping on the
  untouched stopping rows (val_loss, patience 5, min_delta 1e-3, max 60) -> selected epoch = first minimum
  -> re-seed -> StandardScaler on all training rows -> [F2: SMOTE on all scaled training rows]
  -> refit for exactly the selected number of epochs.
"""
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from . import features as F
from . import imbalance as I

N_CLASSES = 20
MODEL_SEED = 42
ANN_REFERENCE = {"hidden_layers": 3, "units": 128, "activation": "elu", "initializer": "he_uniform",
                 "optimizer": "rmsprop", "learning_rate": None, "dropout": 0.3, "l2": 1e-4, "batch_size": 256,
                 "max_epochs": 60, "loss": "sparse_categorical_crossentropy", "patience": 5, "min_delta": 1e-3,
                 "stopping_n_splits": 10, "stopping_seed": 42}


class ANNError(Exception):
    pass


def configure_tf_threads(intra=4, inter=2):
    import tensorflow as tf
    try:
        tf.config.threading.set_intra_op_parallelism_threads(intra)
        tf.config.threading.set_inter_op_parallelism_threads(inter)
    except RuntimeError:
        pass
    return (tf.config.threading.get_intra_op_parallelism_threads(), tf.config.threading.get_inter_op_parallelism_threads())


def deterministic_tf(threads=(4, 2)):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    configure_tf_threads(*threads)
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    return tf


def r3(X):
    """Deterministic per-row engineered features (256-bin byte histogram + 58 compact statistics = 314 columns)."""
    return F.build("R3", X)[0]


def sgkf_folds(y, groups, n_splits, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    fold = np.full(len(y), -1, dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[te] = k
    return fold


def stopping_split(y_tr, g_tr, n_splits=10, seed=42):
    f = sgkf_folds(y_tr, g_tr, n_splits, seed)
    stop, fit = np.flatnonzero(f == 0), np.flatnonzero(f != 0)
    if len(np.intersect1d(g_tr[fit], g_tr[stop])):
        raise ANNError("stopping split shares exact-feature groups")
    return fit, stop


def exact_feature_groups(X):
    """Group id per row: rows with identical 512-byte feature vectors share a group (order-preserving)."""
    X = np.ascontiguousarray(np.asarray(X, dtype=np.uint8))
    return np.unique(X.view(np.dtype((np.void, X.shape[1]))).ravel(), return_inverse=True)[1].ravel().astype(np.int64)


def build_ann(c, d):
    from tensorflow import keras
    reg = keras.regularizers.l2(c["l2"]) if c["l2"] else None
    m = keras.Sequential([keras.layers.Input(shape=(d,))])
    for _ in range(c["hidden_layers"]):
        m.add(keras.layers.Dense(c["units"], activation=c["activation"], kernel_initializer=c["initializer"], kernel_regularizer=reg))
        m.add(keras.layers.Dropout(c["dropout"]))
    m.add(keras.layers.Dense(N_CLASSES, activation="softmax"))
    opt = c["optimizer"] if c["learning_rate"] is None else {"rmsprop": keras.optimizers.RMSprop, "adam": keras.optimizers.Adam}[c["optimizer"]](learning_rate=float(c["learning_rate"]))
    m.compile(optimizer=opt, loss=c["loss"], metrics=["accuracy"])
    return m


def data_fingerprint(X, y):
    X = np.ascontiguousarray(np.asarray(X, dtype=np.uint8)); y = np.asarray(y, dtype=np.int64)
    return hashlib.sha256(X.tobytes() + b"|" + y.tobytes()).hexdigest()


def train(X, y, smote, groups=None, seed=MODEL_SEED, threads=(4, 2), config=None):
    """Train ANN D on ALL given rows (they are the training set). smote=False -> F1 procedure, True -> F2."""
    if seed != MODEL_SEED:
        raise ANNError("only model seed 42 is used in this project")
    deterministic_tf(threads)
    from tensorflow import keras
    from sklearn.preprocessing import StandardScaler
    c = dict(config or ANN_REFERENCE)
    X = np.asarray(X); y = np.asarray(y, dtype=np.int64)
    g = exact_feature_groups(X) if groups is None else np.asarray(groups)
    tr = np.arange(len(y))
    Xrep = r3(X)
    t0 = time.time()
    fi, si = stopping_split(y[tr], g[tr], c["stopping_n_splits"], c["stopping_seed"])
    fi, si = tr[fi], tr[si]
    keras.utils.set_random_seed(seed)
    sc = StandardScaler().fit(Xrep[fi])
    Xf = sc.transform(Xrep[fi]).astype(np.float32); yf = y[fi]
    smote_meta = {}
    if smote:
        tg = I.full_balance_targets(yf)
        Xf, yf, kk = I.smote_resample(Xf, yf, tg, seed, 5)
        smote_meta["stopping_fit"] = I.resample_record(y[fi], yf, n_synthetic=len(yf) - len(fi))
    Xstop = sc.transform(Xrep[si]).astype(np.float32)
    m = build_ann(c, Xf.shape[1])
    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=c["patience"], min_delta=c["min_delta"], restore_best_weights=False)
    h = m.fit(Xf, yf, validation_data=(Xstop, y[si]), epochs=c["max_epochs"], batch_size=c["batch_size"], shuffle=True, verbose=0, callbacks=[cb])
    vl = np.array(h.history["val_loss"]); epochs = int(vl.argmin() + 1)
    keras.utils.set_random_seed(seed)
    sc = StandardScaler().fit(Xrep[tr])
    Xt = sc.transform(Xrep[tr]).astype(np.float32); yt = y[tr]
    if smote:
        tg = I.full_balance_targets(yt)
        Xt, yt, kk = I.smote_resample(Xt, yt, tg, seed, 5)
        smote_meta["refit"] = I.resample_record(y[tr], yt, n_synthetic=len(yt) - len(tr))
        smote_meta["k_neighbors"] = kk
    m = build_ann(c, Xt.shape[1])
    m.fit(Xt, yt, epochs=epochs, batch_size=c["batch_size"], shuffle=True, verbose=0)
    info = {"config": c, "seed": seed, "selected_duration": epochs, "early_stopping": {"selected_epoch": epochs, "epochs_run": int(len(vl)),
            "monitored_values": vl.round(6).tolist(), "fit_rows": int(len(fi)), "stop_rows": int(len(si))},
            "n_parameters": int(m.count_params()), "smote": smote_meta or None, "train_rows": int(len(y)),
            "training_data_fingerprint": data_fingerprint(X, y), "seconds": round(time.time() - t0, 2)}
    return FrozenANN(m, sc, info, cid="F2" if smote else "F1")


class FrozenANN:
    """A trained ANN D plus its fitted StandardScaler. Prediction never fits anything."""

    def __init__(self, model, scaler, info, cid="F1"):
        self.model, self.scaler, self.info, self.cid = model, scaler, info, cid

    def predict_proba(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != 512:
            raise ANNError("expected (n, 512) byte features, got %s" % (X.shape,))
        p = self.model.predict(self.scaler.transform(r3(X)).astype(np.float32), verbose=0, batch_size=2048).astype(np.float64)
        return p / p.sum(1, keepdims=True)

    @classmethod
    def load(cls, d, verify=True):
        """Load a frozen pipeline directory; every file is checked against the hashes in its pipeline.json."""
        d = Path(d)
        meta = json.loads((d / "pipeline.json").read_text())
        if verify:
            bad = [k for k, f in meta["files"].items() if hashlib.sha256((d / f).read_bytes()).hexdigest() != meta["sha256"][k]]
            if bad:
                raise ANNError("frozen artifact hash mismatch in %s: %s" % (d.name, bad))
        deterministic_tf()
        from tensorflow import keras
        model = keras.models.load_model(d / meta["files"]["model"])
        scaler = pickle.loads((d / meta["files"]["preprocessing"]).read_bytes())
        info = json.loads((d / meta["files"]["record"]).read_text())
        return cls(model, scaler, info, cid=meta["cid"])
