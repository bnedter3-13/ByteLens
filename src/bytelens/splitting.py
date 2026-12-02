"""Group-aware data splitting: rows with identical 512-value feature vectors form one group, and a group is
never split across partitions. Functions are copied verbatim from the project's validated split module;
only the module docstring and imports are new. The published configuration is in configs/split.json."""
import hashlib

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


class SplitError(Exception):
    """Invalid inputs, failed constraints or incompatible artifacts."""


def feature_group_hashes(X):
    """SHA-256 hex digest of each row's uint8 bytes. Labels are not part of the key."""
    X = np.ascontiguousarray(X, dtype=np.uint8)
    return np.array([hashlib.sha256(row.tobytes()).hexdigest() for row in X])


def group_index(hashes):
    """Deterministic integer group id = rank of the hash among the sorted unique hashes."""
    _, inv = np.unique(hashes, return_inverse=True)
    return inv.ravel().astype(np.int64)


def verify_groups(X, gid):
    """Hash grouping must equal exact-equality grouping (a bijection between the two partitions)."""
    X = np.ascontiguousarray(X, dtype=np.uint8)
    _, eq = np.unique(X.view(np.dtype((np.void, X.shape[1]))).ravel(), return_inverse=True)
    eq = eq.ravel()
    pairs = np.unique(np.column_stack([gid, eq]), axis=0)
    ok = len(pairs) == len(np.unique(gid)) == len(np.unique(eq))
    if not ok:
        raise SplitError("hash grouping disagrees with exact feature equality (collision or bug)")
    return True


def sgkf_folds(y, groups, n_splits, seed):
    """Fold number per element (0..n_splits-1) from StratifiedGroupKFold(shuffle=True)."""
    fold = np.full(len(y), -1, dtype=np.int64)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        fold[te] = k
    return fold


def shared_groups(groups, a_idx, b_idx):
    return np.intersect1d(groups[a_idx], groups[b_idx])


def check_constraints(y, groups, a_idx, b_idx, n_total, frac_range, n_classes):
    """Hard constraints for an (a = train/dev, b = evaluation) split. Returns a list of failures."""
    fails = []
    shared = shared_groups(groups, a_idx, b_idx)
    if len(shared):
        fails.append("%d feature groups cross the boundary" % len(shared))
    for name, idx in (("first", a_idx), ("second", b_idx)):
        missing = sorted(set(range(n_classes)) - set(np.unique(y[idx]).tolist()))
        if missing:
            fails.append("classes %s absent from %s partition" % (missing, name))
    frac = len(b_idx) / n_total
    if frac_range and not (frac_range[0] <= frac <= frac_range[1]):
        fails.append("evaluation fraction %.4f outside %s" % (frac, frac_range))
    both = np.concatenate([a_idx, b_idx])
    if len(both) != n_total or len(np.unique(both)) != n_total:
        fails.append("partition does not assign every row exactly once")
    return fails


def grouped_split_with_fallback(y, groups, n_splits, seeds, fold, frac_range, n_classes):
    """Try seeds in order; first fold `fold` of each; accept the first split passing all hard
    constraints. Selection never looks at model performance. Returns (a_idx, b_idx, seed, attempts)."""
    attempts = []
    for seed in seeds:
        f = sgkf_folds(y, groups, n_splits, seed)
        b = np.flatnonzero(f == fold)
        a = np.flatnonzero(f != fold)
        fails = check_constraints(y, groups, a, b, len(y), frac_range, n_classes)
        attempts.append({"seed": int(seed), "evaluation_fraction": round(len(b) / len(y), 5),
                         "accepted": not fails, "failures": fails})
        if not fails:
            return a, b, int(seed), attempts
    raise SplitError("no split satisfied the hard constraints: %s" % attempts)
