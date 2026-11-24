import numpy as np
import pytest
from crossbot.roboharness.ranksvm import build_pairs, fit_pairwise, fit_pairwise_pg, fit_ranksvm, normalize_offsets, pairwise_accuracy, primal_objective


def test_normalize_offsets_range_and_zero():
    y = normalize_offsets(np.array([-3.0, 0.0, 6.0]))
    assert y.tolist() == [-0.5, 0.0, 1.0]
    assert normalize_offsets(np.zeros(3)).tolist() == [0, 0, 0]


def test_pairs_are_strict_order():
    P = build_pairs(np.array([0.0, 1.0, 1.0, -1.0]))
    assert len(P) == 5                     # ties produce no pair
    assert all(a != b for a, b in P)


def test_recovers_linear_progress_direction():
    rng = np.random.default_rng(0)
    w_true = np.array([1.0, -2.0, 0.5])
    S = rng.normal(size=(60, 3)); y = S @ w_true
    res = fit_ranksvm(S, y, C=10.0)
    acc, n = pairwise_accuracy(res.score(S), y)
    assert n > 1000 and acc > 0.97
    cos = res.w @ w_true / np.linalg.norm(res.w) / np.linalg.norm(w_true)
    assert cos > 0.95


def test_dual_cd_matches_primal_optimality():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 4)) + np.array([0.3, 0, 0, 0])
    res = fit_pairwise(X, C=0.5, max_iter=5000, tol=1e-8)
    assert res.converged
    # duality gap ~ 0 at the optimum; primal never below the dual
    assert res.primal >= res.dual - 1e-6
    assert res.primal - res.dual < 1e-3 * max(1.0, abs(res.primal))
    # random perturbations do not improve the primal objective
    for _ in range(20):
        assert primal_objective(res.w + 1e-3 * rng.normal(size=4), X, 0.5) >= res.primal - 1e-9


def test_score_has_no_bias_and_anchor_label_not_forced_zero():
    S = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]); y = np.array([-1.0, 0.0, 1.0])
    res = fit_ranksvm(S, y)
    f = res.score(S)
    assert f[0] < f[1] < f[2]
    assert abs(f[1]) > 1e-6                # anchor's score is not constrained to 0 (paper App. C.2)


def test_against_sklearn_if_available():
    sk = pytest.importorskip("sklearn.svm")
    rng = np.random.default_rng(2)
    S = rng.normal(size=(40, 3)); y = S @ np.array([0.5, 1.0, -1.0]) + 0.3 * rng.normal(size=40)
    res = fit_ranksvm(S, y, C=1.0, max_iter=5000, tol=1e-8)
    P = build_pairs(normalize_offsets(y)); X = S[P[:, 0]] - S[P[:, 1]]
    m = sk.LinearSVC(loss="hinge", C=1.0, fit_intercept=False, dual=True, max_iter=200000, tol=1e-8)
    Xs = np.vstack([X, -X]); ys = np.r_[np.ones(len(X)), -np.ones(len(X))]
    m.fit(Xs, ys)                           # symmetric pairs: same optimum direction, objective counts each pair twice
    w = m.coef_.ravel()
    assert w @ res.w / np.linalg.norm(w) / np.linalg.norm(res.w) > 0.99


def test_projected_gradient_solver_matches_coordinate_descent():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 6)) + 0.2
    a = fit_pairwise(X, C=1.0, max_iter=5000, tol=1e-9)
    b = fit_pairwise_pg(X, C=1.0, max_iter=20000, tol=1e-7)
    assert b.converged
    assert abs(a.primal - b.primal) < 1e-3 * max(1.0, a.primal)
    assert b.w @ a.w / np.linalg.norm(a.w) / np.linalg.norm(b.w) > 0.999
