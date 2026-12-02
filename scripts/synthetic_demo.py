"""ByteLens software demonstration on SYNTHETIC data.

This script shows how the package's interfaces fit together. It does not use the real dataset or any saved model,
trains nothing, and does not reproduce any reported result.

    python scripts/synthetic_demo.py                 # features, group-aware split, class weights, metrics
    python scripts/synthetic_demo.py --architectures # also build (not train) the ANN and Hybrid networks
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from bytelens import features as F  # noqa: E402
from bytelens import imbalance as I  # noqa: E402
from bytelens import metrics as M  # noqa: E402
from bytelens import splitting as S  # noqa: E402

N_CLASSES = 20
BANNER = "SOFTWARE DEMONSTRATION ON SYNTHETIC DATA - not a scientific experiment and not a reproduction of reported results"


def synthetic_rows(n_per_class=12, n_duplicates=40, seed=0):
    """Random 512-byte rows with a class-dependent byte bias, plus exact duplicate rows (to exercise grouping)."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(N_CLASSES):
        base = rng.integers(0, 256, size=(n_per_class, 512))
        mask = rng.random((n_per_class, 512)) < 0.5
        base[mask] = (12 * c + rng.integers(0, 6, size=int(mask.sum()))) % 256
        X.append(base)
        y += [c] * n_per_class
    X, y = np.vstack(X).astype(np.uint8), np.array(y, dtype=np.int64)
    dup = rng.choice(len(y), size=n_duplicates, replace=True)            # identical copies of existing rows
    return np.vstack([X, X[dup]]), np.concatenate([y, y[dup]])


def run(architectures=False):
    print(BANNER)
    X, y = synthetic_rows()
    print("\n1. Data: %d synthetic rows x %d byte values, %d classes" % (X.shape[0], X.shape[1], N_CLASSES))

    R3, names = F.build("R3", X)
    print("2. Feature engineering: R3 matrix %s (256-bin byte histogram + 58 statistics), all finite: %s"
          % (R3.shape, bool(np.isfinite(R3).all())))

    cfg = json.loads((REPO / "configs" / "split.json").read_text())["final_test_split"]
    groups = S.group_index(S.feature_group_hashes(X))
    S.verify_groups(X, groups)
    dev, test, seed, attempts = S.grouped_split_with_fallback(
        y, groups, cfg["n_splits"], [cfg["seed"]] + cfg["fallback_seeds"], cfg["evaluation_fold"], (0.10, 0.30), N_CLASSES)
    shared = S.shared_groups(groups, dev, test)
    print("3. Group-aware split: %d groups for %d rows; development %d / test %d rows (seed %d); groups on both sides: %d"
          % (len(np.unique(groups)), len(y), len(dev), len(test), seed, len(shared)))

    w = I.class_weights(y[dev])
    targets = I.full_balance_targets(y[dev])
    print("4. Imbalance tools (development rows only): class-weight range %.3f-%.3f; full-balance target per class %d"
          % (min(w.values()), max(w.values()), int(max(targets.values()))))

    rng = np.random.default_rng(1)
    y_pred = np.where(rng.random(len(test)) < 0.7, y[test], rng.integers(0, N_CLASSES, size=len(test)))
    m = M.classification_metrics(y[test], y_pred, N_CLASSES)
    print("5. Metrics API on placeholder predictions (70%% copied labels, 30%% random): accuracy %.3f, macro-F1 %.3f"
          % (m["accuracy"], m["macro_f1"]))

    if architectures:
        from bytelens import ann as A
        from bytelens import models as MD
        print("6. Architectures (built, not trained): ANN %d parameters; Hybrid CNN + ANN %d parameters"
              % (A.build_ann(A.ANN_REFERENCE, 314).count_params(), MD.build_hybrid(MD.HYBRID_REFERENCE).count_params()))
    print("\n" + BANNER)
    return {"r3_shape": R3.shape, "shared_groups": int(len(shared)), "n_test": int(len(test))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--architectures", action="store_true", help="also build the ANN and Hybrid networks (needs TensorFlow)")
    run(p.parse_args().architectures)
