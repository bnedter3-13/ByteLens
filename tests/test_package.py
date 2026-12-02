"""Tests for the ByteLens package interfaces, the published configuration and the synthetic demonstration.
Synthetic data only; nothing is trained. Expected parameter counts are the counts recorded for the final models."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from bytelens import features as F  # noqa: E402
from bytelens import imbalance as I  # noqa: E402
from bytelens import splitting as S  # noqa: E402


def demo_module():
    spec = importlib.util.spec_from_file_location("synthetic_demo", REPO / "scripts" / "synthetic_demo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_r3_has_314_finite_features():
    X = np.random.default_rng(0).integers(0, 256, size=(30, 512)).astype(np.uint8)
    R3, names = F.build("R3", np.vstack([X, np.zeros((1, 512), np.uint8)]))
    assert R3.shape == (31, 314) and len(names) == 314 and np.isfinite(R3).all()


def test_exact_feature_groups_agree_between_modules():
    from bytelens import ann as A
    X = np.random.default_rng(1).integers(0, 256, size=(20, 512)).astype(np.uint8)
    X = np.vstack([X, X[:5], X[:2]])
    g_hash = S.group_index(S.feature_group_hashes(X))
    assert S.verify_groups(X, g_hash)
    g_eq = A.exact_feature_groups(X)
    pairs = np.unique(np.column_stack([g_hash, g_eq]), axis=0)
    assert len(pairs) == len(np.unique(g_hash)) == len(np.unique(g_eq)) == 20


def test_group_aware_split_never_shares_groups():
    demo = demo_module()
    X, y = demo.synthetic_rows()
    groups = S.group_index(S.feature_group_hashes(X))
    cfg = json.loads((REPO / "configs" / "split.json").read_text())["final_test_split"]
    a, b, seed, _ = S.grouped_split_with_fallback(y, groups, cfg["n_splits"], [cfg["seed"]] + cfg["fallback_seeds"],
                                                  cfg["evaluation_fold"], (0.10, 0.30), 20)
    assert len(S.shared_groups(groups, a, b)) == 0
    assert sorted(np.concatenate([a, b]).tolist()) == list(range(len(y)))


def test_split_constraints_report_shared_groups():
    y = np.repeat(np.arange(2), 4); g = np.arange(8); g[4] = g[0]           # group 0 appears in both partitions below
    fails = S.check_constraints(y, g, np.array([0, 1, 2, 5]), np.array([3, 4, 6, 7]), 8, None, 2)
    assert any("cross the boundary" in f for f in fails)


def test_class_weights_and_balance_targets():
    y = np.array([0] * 6 + [1] * 2 + list(range(2, 20)))
    w = I.class_weights(y)
    assert w[1] == pytest.approx(len(y) / (20 * 2)) and w[0] < w[1]
    assert set(I.full_balance_targets(y).values()) == {6}
    with pytest.raises(I.InterventionError):
        I.class_weights(np.zeros(10, dtype=int))


def test_split_config_matches_documented_protocol():
    cfg = json.loads((REPO / "configs" / "split.json").read_text())
    assert cfg["final_test_split"]["seed"] == 42 and cfg["final_test_split"]["n_splits"] == 5
    assert cfg["internal_validation_split"]["seed"] == 43 and cfg["grouped_cross_validation"]["seed"] == 44


def test_synthetic_demo_runs(capsys):
    out = demo_module().run(architectures=False)
    text = capsys.readouterr().out
    assert out["r3_shape"][1] == 314 and out["shared_groups"] == 0
    assert text.count("SOFTWARE DEMONSTRATION ON SYNTHETIC DATA") == 2


def test_reference_configurations():
    from bytelens import ann as A
    from bytelens import models as MD
    assert A.ANN_REFERENCE["hidden_layers"] == 3 and A.ANN_REFERENCE["units"] == 128 and A.ANN_REFERENCE["activation"] == "elu"
    assert MD.LGBM_REFERENCE["n_estimators"] == 600 and MD.LGBM_STOPPING["early_stopping_rounds"] == 30
    w = MD.alpha_weights(np.array([0] * 4 + list(range(1, 20))), 1.0)
    assert w == pytest.approx(I.class_weights(np.array([0] * 4 + list(range(1, 20)))))


def test_architecture_parameter_counts():
    pytest.importorskip("tensorflow")
    from bytelens import ann as A
    from bytelens import models as MD
    assert A.build_ann(A.ANN_REFERENCE, 314).count_params() == 75924          # recorded for the final ANN models
    assert MD.build_hybrid(MD.HYBRID_REFERENCE).count_params() == 92852      # recorded for the final Hybrid model


def test_frozen_model_loading_needs_artifacts(tmp_path):
    from bytelens import ann as A
    with pytest.raises(FileNotFoundError):
        A.FrozenANN.load(tmp_path / "no_model_here")
