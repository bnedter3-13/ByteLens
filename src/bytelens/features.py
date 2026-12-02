"""Byte-level feature engineering (deterministic, row-wise; nothing is fitted on data).

Representations (dimensions fixed before model development):
  R0  original 512 values                                   512
  R1  normalised 256-bin byte histogram                      256
  R2  compact category + statistical + sequential + block     58
  R3  R1 + R2                                                314
  R4  R0 + R3                                                826
  R5  R4 + 512 hashed bigram frequencies                    1338
  R6  training-only SelectKBest(f_classif) of a parent representation (implemented in the research training runner, which is not part of this package,
      because it is LEARNED and must be fitted on training rows only)

The interpretation of values as file bytes is an evidence-supported hypothesis, not confirmed provenance.
All features are finite for every input row in 0..255 (constant and all-zero rows included).
"""
import numpy as np

N = 512
LAGS = (1, 2, 4, 8, 16, 32)            # powers of two: exploratory (unsupervised) evidence of 2-/4-byte periodicity
BLOCKS = (64, 128)                     # divide 512 exactly: 8 and 4 blocks
BIGRAM_BINS = 512
_PRINT = np.zeros(256, bool); _PRINT[[9, 10, 13]] = True; _PRINT[32:127] = True
_WS = np.zeros(256, bool); _WS[[9, 10, 13, 32]] = True
_CTRL = np.zeros(256, bool); _CTRL[1:32] = True; _CTRL[[9, 10, 13]] = False; _CTRL[127] = True
_DIGIT = np.zeros(256, bool); _DIGIT[48:58] = True
_ALPHA = np.zeros(256, bool); _ALPHA[65:91] = True; _ALPHA[97:123] = True


def _check(X):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != N:
        raise ValueError("expected (n, 512) array")
    if X.min() < 0 or X.max() > 255:
        raise ValueError("values outside 0..255")
    return X.astype(np.uint8, copy=False)


def histogram(X):
    """(n, 256) normalised counts; each row sums to 1."""
    X = _check(X)
    n = len(X)
    idx = X.astype(np.int64) + 256 * np.arange(n)[:, None]
    return (np.bincount(idx.ravel(), minlength=n * 256).reshape(n, 256) / N).astype(np.float32)


def entropy_bits(p):
    """Shannon entropy, log base 2, of probability rows (0 * log 0 := 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0.0)
    return -t.sum(1)


def _runs(X):
    """Per row: number of runs, maximum run length, mean run length."""
    change = np.diff(X.astype(np.int16), axis=1) != 0
    n_runs = change.sum(1) + 1
    max_run = np.empty(len(X))
    for i, c in enumerate(change):
        b = np.flatnonzero(c)
        max_run[i] = np.diff(np.r_[-1, b, N - 1]).max()
    return n_runs, max_run, N / n_runs


def compact(X, H=None):
    """R2: 58 compact features (names from compact_names())."""
    X = _check(X)
    H = histogram(X) if H is None else H
    Xf = X.astype(np.float64)
    cols = []
    # --- 10 byte-category proportions
    cols += [(H > 0).sum(1) / 256, H.max(1), H[:, 0], H[:, _PRINT].sum(1), H[:, _WS].sum(1), H[:, 128:].sum(1),
             H[:, _CTRL].sum(1), H[:, 255], H[:, _DIGIT].sum(1), H[:, _ALPHA].sum(1)]
    # --- 14 statistical
    mu, sd = Xf.mean(1), Xf.std(1)
    q = np.percentile(Xf, [10, 25, 50, 75, 90], axis=1)
    z = (Xf - mu[:, None]) / np.where(sd > 0, sd, 1)[:, None]
    skew = np.where(sd > 0, (z ** 3).mean(1), 0.0)
    kurt = np.where(sd > 0, (z ** 4).mean(1) - 3.0, 0.0)
    cols += [mu / 255, sd / 255, Xf.min(1) / 255, Xf.max(1) / 255, q[2] / 255, q[0] / 255, q[1] / 255, q[3] / 255,
             q[4] / 255, skew, kurt, entropy_bits(H) / 8, (H ** 2).sum(1), 1 - (H > 0).sum(1) / N]
    # --- 18 sequential
    xc = Xf - mu[:, None]
    den = (xc ** 2).sum(1)
    for k in LAGS:
        cols.append((X[:, k:] == X[:, :-k]).mean(1))
    for k in LAGS:
        cols.append(np.where(den > 0, (xc[:, k:] * xc[:, :-k]).sum(1) / np.where(den > 0, den, 1), 0.0))
    n_runs, max_run, mean_run = _runs(X)
    d = np.abs(np.diff(Xf, axis=1))
    cols += [max_run / N, mean_run / N, n_runs / N, d.mean(1) / 255, d.std(1) / 255, (d <= 8).mean(1)]
    # --- 16 block-level (8 per block size)
    for b in BLOCKS:
        nb = N // b
        Xb = X.reshape(len(X), nb, b)
        idx = Xb.astype(np.int64) + 256 * np.arange(len(X) * nb).reshape(len(X), nb)[:, :, None]
        Hb = np.bincount(idx.ravel(), minlength=len(X) * nb * 256).reshape(len(X), nb, 256) / b
        ent = entropy_bits(Hb.reshape(-1, 256)).reshape(len(X), nb) / 8
        bmean = Xb.mean(2) / 255
        bsd = Xb.std(2) / 255
        bzero = (Xb == 0).mean(2)
        bprint = _PRINT[Xb].mean(2)
        cols += [ent.mean(1), ent.std(1), ent.min(1), ent.max(1), bmean.std(1), bsd.mean(1), bzero.std(1), bprint.std(1)]
    out = np.column_stack(cols).astype(np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite compact feature")
    return out


def compact_names():
    n = ["distinct_values_frac", "max_byte_prop", "zero_prop", "printable_ascii_prop", "whitespace_prop",
         "high_byte_prop", "control_prop", "ff_prop", "digit_prop", "alpha_prop",
         "mean", "std", "min", "max", "median", "q10", "q25", "q75", "q90", "skewness", "excess_kurtosis",
         "entropy_bits_over8", "concentration_sum_p2", "repeated_value_prop"]
    n += ["eq_lag%d" % k for k in LAGS] + ["autocorr_lag%d" % k for k in LAGS]
    n += ["max_run_frac", "mean_run_frac", "n_runs_frac", "mean_absdiff", "std_absdiff", "small_diff_le8_prop"]
    for b in BLOCKS:
        n += ["b%d_%s" % (b, s) for s in ("entropy_mean", "entropy_std", "entropy_min", "entropy_max",
                                          "mean_std", "std_mean", "zero_std", "printable_std")]
    return n


def bigram_hash(a, b):
    """Deterministic multiplicative hash of the pair (a, b) -> bin in [0, 512)."""
    code = (a.astype(np.uint64) << np.uint64(8)) | b.astype(np.uint64)
    return ((code * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) >> np.uint64(32 - 9)


def bigrams(X):
    """(n, 512) hashed bigram frequencies over the 511 adjacent pairs; each row sums to 1."""
    X = _check(X)
    n = len(X)
    bins = bigram_hash(X[:, :-1], X[:, 1:]).astype(np.int64) + BIGRAM_BINS * np.arange(n)[:, None]
    return (np.bincount(bins.ravel(), minlength=n * BIGRAM_BINS).reshape(n, BIGRAM_BINS) / (N - 1)).astype(np.float32)


DIMS = {"R0": 512, "R1": 256, "R2": 58, "R3": 314, "R4": 826, "R5": 1338}


def build(rep, X):
    """Deterministic representation matrix (float32) and its column names."""
    X = _check(X)
    if rep == "R0":
        return X.astype(np.float32), ["F%d" % i for i in range(N)]
    H = histogram(X)
    hn = ["hist_%03d" % v for v in range(256)]
    if rep == "R1":
        return H, hn
    C = compact(X, H)
    if rep == "R2":
        return C, compact_names()
    if rep == "R3":
        return np.hstack([H, C]), hn + compact_names()
    R4 = np.hstack([X.astype(np.float32), H, C])
    r4n = ["F%d" % i for i in range(N)] + hn + compact_names()
    if rep == "R4":
        return R4, r4n
    if rep == "R5":
        return np.hstack([R4, bigrams(X)]), r4n + ["bigram_hash_%03d" % i for i in range(BIGRAM_BINS)]
    raise ValueError("unknown deterministic representation %s" % rep)
