"""Linear pairwise ranking SVM used as the Memory Bridge progress estimator f_score,t (paper App. C.2).

    min_w  1/2 ||w||^2 + C_svm * sum_{(a,b) in P} xi_ab
    s.t.   w^T (s_a - s_b) >= 1 - xi_ab,  xi_ab >= 0,   P = {(a,b) | y^_a > y^_b}
    f_score(s) = w^T s          (no bias: the score is an ordering, not a probability or elapsed time)

Labels y = signed temporal offsets from the anchor, normalised to [-1, 1] by the largest |offset| before pair
construction (they only define the ordering). Solved exactly in the dual with coordinate descent for the L1-loss linear
SVM (Hsieh et al., ICML 2008): every pair is a sample x_ab = s_a - s_b with label +1 and no bias term, so
    min_alpha 1/2 alpha^T Q alpha - 1^T alpha,  0 <= alpha <= C,  Q_ij = x_i^T x_j,  w = sum alpha_i x_i.
Pure numpy, deterministic, no scikit-learn needed at run time (tests cross-check against the primal objective).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import numpy as np


def normalize_offsets(y: np.ndarray) -> np.ndarray:
    """y^ = y / max|y| (paper App. C.2). An all-zero label vector stays zero (no pairs can be built)."""
    y = np.asarray(y, dtype=np.float64)
    m = float(np.max(np.abs(y))) if y.size else 0.0
    return y / m if m > 0 else y.copy()


def build_pairs(y_hat: np.ndarray, max_pairs: Optional[int] = None, seed: int = 0, groups: Optional[np.ndarray] = None,
                within_groups_only: bool = False) -> np.ndarray:
    """All ordered pairs (a, b) with y^_a > y^_b. The paper uses every pair across the retrieved segments (anchors are
    treated as aligned progress points, so cross-segment pairs are included). `within_groups_only` is an ablation switch.
    `max_pairs` subsamples uniformly without replacement (deterministic seed) to bound the O(n^2) pair set."""
    y_hat = np.asarray(y_hat, dtype=np.float64)
    a, b = np.nonzero(y_hat[:, None] > y_hat[None, :])
    if within_groups_only and groups is not None:
        keep = groups[a] == groups[b]
        a, b = a[keep], b[keep]
    P = np.stack([a, b], axis=1)
    if max_pairs is not None and len(P) > max_pairs:
        idx = np.random.default_rng(seed).choice(len(P), size=max_pairs, replace=False)
        P = P[np.sort(idx)]
    return P


@dataclass
class RankSVMResult:
    w: np.ndarray
    n_pairs: int
    iterations: int
    converged: bool
    primal: float
    dual: float
    stats: Dict[str, float] = field(default_factory=dict)

    def score(self, S: np.ndarray) -> np.ndarray:
        return np.asarray(S, dtype=np.float64) @ self.w


def primal_objective(w: np.ndarray, X: np.ndarray, C: float) -> float:
    m = X @ w
    return float(0.5 * w @ w + C * np.maximum(0.0, 1.0 - m).sum())


def fit_pairwise(X: np.ndarray, C: float = 1.0, max_iter: int = 1000, tol: float = 1e-4, seed: int = 0) -> RankSVMResult:
    """Dual coordinate descent on pair differences X (n_pairs x d), all labels +1, no bias."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if n == 0:
        return RankSVMResult(np.zeros(d), 0, 0, True, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    alpha = np.zeros(n)
    w = np.zeros(d)
    Qii = np.einsum("ij,ij->i", X, X)
    it, converged = 0, False
    for it in range(1, max_iter + 1):
        pg_max, pg_min = -np.inf, np.inf
        for i in rng.permutation(n):
            if Qii[i] <= 0:
                continue
            G = X[i] @ w - 1.0
            if alpha[i] == 0.0:
                PG = min(G, 0.0)
            elif alpha[i] == C:
                PG = max(G, 0.0)
            else:
                PG = G
            pg_max, pg_min = max(pg_max, PG), min(pg_min, PG)
            if abs(PG) > 1e-12:
                a_old = alpha[i]
                alpha[i] = min(max(a_old - G / Qii[i], 0.0), C)
                w += (alpha[i] - a_old) * X[i]
        if pg_max - pg_min < tol:
            converged = True
            break
    dual = float(0.5 * w @ w - alpha.sum())
    return RankSVMResult(w=w, n_pairs=n, iterations=it, converged=converged, primal=primal_objective(w, X, C), dual=-dual)


def fit_pairwise_pg(X: np.ndarray, C: float = 1.0, max_iter: int = 3000, tol: float = 1e-4) -> RankSVMResult:
    """Same dual QP solved with accelerated projected gradient (FISTA), fully vectorised:
    grad = X (X^T alpha) - 1, step 1/L with L = ||X||_2^2, projection onto [0, C]. Stops when the relative duality gap
    (primal(w) - dual(alpha)) / max(1, |primal|) < tol. Used by default (fast for 10^4-10^5 pairs)."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    if n == 0:
        return RankSVMResult(np.zeros(d), 0, 0, True, 0.0, 0.0)
    L = float(np.linalg.norm(X, 2) ** 2) or 1.0
    a = np.zeros(n); z = a.copy(); tk = 1.0; it = 0; converged = False; best = None
    for it in range(1, max_iter + 1):
        g = X @ (X.T @ z) - 1.0
        a_new = np.clip(z - g / L, 0.0, C)
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * tk * tk))
        z = a_new + ((tk - 1) / t_new) * (a_new - a)
        a, tk = a_new, t_new
        if it % 25 == 0 or it == max_iter:
            w = X.T @ a
            pr = primal_objective(w, X, C); du = float(a.sum() - 0.5 * w @ w)
            if best is None or pr < best[0]:
                best = (pr, w.copy(), du)
            if (pr - du) / max(1.0, abs(pr)) < tol:
                converged = True
                break
    pr, w, du = best
    return RankSVMResult(w=w, n_pairs=n, iterations=it, converged=converged, primal=pr, dual=du)


def fit_ranksvm(S: np.ndarray, y: np.ndarray, C: float = 1.0, max_pairs: Optional[int] = 20000, seed: int = 0,
                groups: Optional[np.ndarray] = None, within_groups_only: bool = False, max_iter: int = 3000,
                tol: float = 1e-4, solver: str = "pg") -> RankSVMResult:
    """Fit f_score on normalised states S (n x d) with signed temporal offsets y (n,)."""
    S = np.asarray(S, dtype=np.float64)
    y_hat = normalize_offsets(y)
    P = build_pairs(y_hat, max_pairs=max_pairs, seed=seed, groups=groups, within_groups_only=within_groups_only)
    X = S[P[:, 0]] - S[P[:, 1]] if len(P) else np.zeros((0, S.shape[1]))
    res = fit_pairwise_pg(X, C=C, max_iter=max_iter, tol=tol) if solver == "pg" else fit_pairwise(X, C=C, max_iter=max_iter, tol=tol, seed=seed)
    if len(P):
        res.stats["train_pair_accuracy"] = float(np.mean(X @ res.w > 0))
    return res


def pairwise_accuracy(scores: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray] = None) -> Tuple[float, int]:
    """Fraction of ordered pairs (y_a > y_b) ranked correctly (score_a > score_b); within groups if given.
    Used for offline validation of the progress estimator on held-out trajectories."""
    scores, y = np.asarray(scores, float), np.asarray(y, float)
    a, b = np.nonzero(y[:, None] > y[None, :])
    if groups is not None:
        keep = groups[a] == groups[b]
        a, b = a[keep], b[keep]
    if len(a) == 0:
        return float("nan"), 0
    return float(np.mean(scores[a] > scores[b])), int(len(a))
