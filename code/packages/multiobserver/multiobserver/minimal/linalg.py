"""Linear-algebra primitives for Minimal Core Algebra (`minimal_core.pdf`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..backend.base import ArrayBackend
from ..units import Observer, encode_observer_matrix


def as_2d_backend(B: ArrayBackend, x: Any, name: str) -> Any:
    """Validate 1D/2D finite observer matrix (and encode `Periodic` channels if wrapped in `Observer`)."""
    if isinstance(x, Observer):
        mat = B.to_2d(x.data, name, allow_nan=False)
        mat_enc, _ = encode_observer_matrix(B, mat, x.units)
        return mat_enc
    arr = B.to_1d_or_2d(x, name, allow_nan=False)
    return arr[:, None] if arr.ndim == 1 else arr


def truncated_pinv(M: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank-`rank` Moore-Penrose `{1}`-generalized inverse via SVD; returns `(G, singular_values)`."""
    u, s, vt = np.linalg.svd(M, full_matrices=False)
    r = min(int(rank), len(s))
    if r <= 0:
        return np.zeros((M.shape[1], M.shape[0]), dtype=np.float64), s
    s_top = s[:r]
    tol = max(1e-12 * (float(s_top[0]) if len(s_top) else 1.0), 1e-15)
    inv_s = np.where(s_top > tol, 1.0 / s_top, 0.0)
    G = (vt[:r].T * inv_s[None, :]) @ u[:, :r].T
    return G, s


def select_anchor_rows(P_b: np.ndarray, k: int) -> np.ndarray:
    """Select `k` maximally well-conditioned independent row indices of PSD `P_b` via greedy pivoted Cholesky."""
    d = P_b.shape[0]
    if k > d:
        raise ValueError(f"Anchor observer dimension {d} < latent rank k={k}.")
    R = 0.5 * (P_b + P_b.T).copy()
    chosen: list[int] = []
    for _ in range(k):
        diag = np.diag(R).copy()
        for idx in chosen:
            diag[idx] = -np.inf
        piv = int(np.argmax(diag))
        val = float(diag[piv])
        if val <= 1e-14:
            raise ValueError(
                f"Anchor observer shared-signal covariance P_b has numerical rank < {k} "
                f"(residual pivot {val:.3e})."
            )
        chosen.append(piv)
        col = R[:, piv].copy()
        R = R - np.outer(col, col) / val
    return np.asarray(chosen, dtype=np.int64)


def sym_pd_project(M: np.ndarray, floor: float = 1e-9) -> np.ndarray:
    """Symmetrize and clamp eigenvalues to `>= floor` so dense `Psi_m` is strictly SPD."""
    S = 0.5 * (M + M.T)
    vals, vecs = np.linalg.eigh(S)
    vals = np.maximum(vals, float(floor))
    return (vecs * vals[None, :]) @ vecs.T
