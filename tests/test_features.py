"""Feature tests on small synthetic byte rows (copied from the research test suite; imports adapted)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bytelens import features as F  # noqa: E402


def rows():
    rng = np.random.default_rng(0)
    r_rand = rng.integers(0, 256, 512)
    r_zero = np.zeros(512, int)
    r_const = np.full(512, 65)
    r_alt = np.tile([0, 255], 256)
    r_text = np.frombuffer((b"hello world 0123 " * 31)[:512], dtype=np.uint8).astype(int)
    return np.vstack([r_rand, r_zero, r_const, r_alt, r_text]).astype(np.uint8)


def test_histogram_known_and_normalised():
    H = F.histogram(rows())
    np.testing.assert_allclose(H.sum(1), 1.0, rtol=1e-6)
    assert H[1, 0] == 1.0 and H[2, 65] == 1.0
    assert H[3, 0] == pytest.approx(0.5) and H[3, 255] == pytest.approx(0.5)


def test_entropy_known_values():
    H = F.histogram(rows())
    e = F.entropy_bits(H.astype(np.float64))
    assert e[1] == 0.0 and e[2] == 0.0 and e[3] == pytest.approx(1.0)
    uni = np.full((1, 256), 1 / 256)
    assert F.entropy_bits(uni)[0] == pytest.approx(8.0)


def test_compact_dimensions_names_finite_and_constant_rows():
    C = F.compact(rows())
    names = F.compact_names()
    assert C.shape == (5, 58) == (5, len(names)) and len(set(names)) == 58
    assert np.isfinite(C).all()
    i = {n: k for k, n in enumerate(names)}
    for r in (1, 2):                                    # constant rows: safe zeros, no NaN
        assert C[r, i["std"]] == 0 and C[r, i["skewness"]] == 0 and C[r, i["autocorr_lag1"]] == 0
        assert C[r, i["max_run_frac"]] == 1.0 and C[r, i["n_runs_frac"]] == pytest.approx(1 / 512)
    assert C[1, i["zero_prop"]] == 1.0 and C[2, i["printable_ascii_prop"]] == 1.0
    assert C[3, i["high_byte_prop"]] == pytest.approx(0.5) and C[3, i["ff_prop"]] == pytest.approx(0.5)


def test_lag_and_run_features():
    C = F.compact(rows())
    i = {n: k for k, n in enumerate(F.compact_names())}
    assert C[3, i["eq_lag1"]] == 0.0 and C[3, i["eq_lag2"]] == 1.0          # alternating 0/255
    assert C[3, i["autocorr_lag1"]] == pytest.approx(-511 / 512, abs=1e-6)   # biased ACF: (n-k)/n
    assert C[3, i["autocorr_lag2"]] == pytest.approx(510 / 512, abs=1e-6)
    assert C[3, i["n_runs_frac"]] == 1.0 and C[3, i["max_run_frac"]] == pytest.approx(1 / 512)
    n_runs, max_run, mean_run = F._runs(np.array([[1] * 10 + [2] * 500 + [3, 3]], dtype=np.uint8))
    assert n_runs[0] == 3 and max_run[0] == 500 and mean_run[0] == pytest.approx(512 / 3)


def test_block_features():
    X = np.zeros((1, 512), np.uint8)
    X[0, 64:128] = np.arange(64)                         # one high-entropy 64-block among zero blocks
    C = F.compact(X)
    i = {n: k for k, n in enumerate(F.compact_names())}
    assert C[0, i["b64_entropy_max"]] == pytest.approx(6 / 8) and C[0, i["b64_entropy_min"]] == 0.0
    assert C[0, i["b64_entropy_mean"]] == pytest.approx(6 / 8 / 8)
    assert C[0, i["b64_zero_std"]] > 0


def test_bigrams_dimension_normalisation_determinism():
    B1, B2 = F.bigrams(rows()), F.bigrams(rows())
    assert B1.shape == (5, 512) and np.array_equal(B1, B2)
    np.testing.assert_allclose(B1.sum(1), 1.0, rtol=1e-6)
    assert B1[1].max() == 1.0                            # all-zero row: one bigram (0,0) only
    h = F.bigram_hash(np.array([0, 255]), np.array([0, 255]))
    assert ((0 <= h) & (h < 512)).all()
    counts = np.bincount(F.bigram_hash(np.arange(65536) >> 8, np.arange(65536) & 255).astype(int), minlength=512)
    assert counts.sum() == 65536 and counts.min() > 0   # every bin used (collisions documented)


@pytest.mark.parametrize("rep", ["R0", "R1", "R2", "R3", "R4", "R5"])
def test_build_dims_order_and_determinism(rep):
    X = rows()
    M, names = F.build(rep, X)
    assert M.shape == (5, F.DIMS[rep]) == (5, len(names)) and M.dtype == np.float32
    M2, names2 = F.build(rep, X)
    assert np.array_equal(M, M2) and names == names2
    if rep == "R4":
        assert names[:512] == ["F%d" % i for i in range(512)] and names[512] == "hist_000"


def test_row_alignment_is_rowwise():
    X = rows()
    full, _ = F.build("R3", X)
    part, _ = F.build("R3", X[[4, 0]])
    np.testing.assert_array_equal(part, full[[4, 0]])


def test_invalid_inputs():
    with pytest.raises(ValueError):
        F.build("R1", np.zeros((2, 10)))
    with pytest.raises(ValueError):
        F.build("R1", np.full((1, 512), 300))
    with pytest.raises(ValueError):
        F.build("R9", rows())
