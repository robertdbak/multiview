"""Pure-NumPy linear algebra, shrinkage LDA, and orthogonal subspace projection (`unbundle.linalg`).

Delegates canonical orthogonal subspace projection (`project_off`) directly to `multiobserver`.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

try:
    from multiobserver import project_off as _mo_project_off
except ImportError:  # pragma: no cover - fallback when running uninstalled from monorepo source
    _sibling_mo = Path(__file__).resolve().parents[2] / "multiobserver"
    if _sibling_mo.is_dir() and str(_sibling_mo) not in sys.path:
        sys.path.insert(0, str(_sibling_mo))
    from multiobserver import project_off as _mo_project_off


def project_off(vec: np.ndarray, protected_basis: np.ndarray) -> np.ndarray:
    """Project 1D/2D `vec` strictly orthogonal to the row-span of `protected_basis` via `multiobserver.project_off`."""
    v = np.asarray(vec, dtype=np.float64)
    B = np.atleast_2d(np.asarray(protected_basis, dtype=np.float64))
    if B.size == 0:
        return v.copy()
    return _mo_project_off(v, B, assume_orthonormal=False)


def unit_vec(v: np.ndarray, *, eps: float = 1e-12) -> np.ndarray:
    """Normalize a 1D vector to unit Euclidean norm."""
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    if nrm <= eps:
        out = np.zeros_like(arr)
        if out.size > 0:
            out[0] = 1.0
        return out
    return arr / nrm


def shrunk_lda_axis(
    X_neg: np.ndarray,
    X_pos: np.ndarray,
    *,
    shrinkage: float = 0.25,
) -> np.ndarray:
    """Fit unit linear discriminant axis `w` (`+` = `X_pos`, `-` = `X_neg`) safe in both `N > D` and HDLSS `N << D`."""
    Xn = np.atleast_2d(np.asarray(X_neg, dtype=np.float64))
    Xp = np.atleast_2d(np.asarray(X_pos, dtype=np.float64))
    if Xn.shape[1] != Xp.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {Xn.shape[1]} vs {Xp.shape[1]}.")
    diff = Xp.mean(axis=0) - Xn.mean(axis=0)
    n_tot, d_dim = Xn.shape[0] + Xp.shape[0], Xn.shape[1]
    if n_tot <= 2 * d_dim:
        # HDLSS regime (`N << D`): regularized centroid-difference avoids within-class nullspace collapse
        return unit_vec(diff)
    Cn = Xn - Xn.mean(axis=0, keepdims=True)
    Cp = Xp - Xp.mean(axis=0, keepdims=True)
    Sw = (Cn.T @ Cn + Cp.T @ Cp) / max(float(n_tot - 2), 1.0)
    lam = float(np.clip(shrinkage, 1e-4, 1.0))
    tr_mean = max(float(np.trace(Sw)) / max(float(d_dim), 1.0), 1e-8)
    Sw_reg = (1.0 - lam) * Sw + lam * tr_mean * np.eye(d_dim, dtype=np.float64)
    w = np.linalg.solve(Sw_reg, diff)
    if float(w @ diff) < 0.0:
        w = -w
    return unit_vec(w)


def binary_choice_entropy(logp_a: np.ndarray | float, logp_b: np.ndarray | float) -> np.ndarray | float:
    """Two-alternative Shannon entropy `H_2 in [0, 1]` bits from unnormalized log-scores `(logp_a, logp_b)`."""
    a = np.asarray(logp_a, dtype=np.float64)
    b = np.asarray(logp_b, dtype=np.float64)
    m = np.maximum(a, b)
    ea = np.exp(a - m)
    eb = np.exp(b - m)
    pa = np.clip(ea / np.maximum(ea + eb, 1e-12), 1e-12, 1.0 - 1e-12)
    pb = 1.0 - pa
    h2 = -(pa * np.log2(pa) + pb * np.log2(pb))
    return float(h2) if np.ndim(logp_a) == 0 and np.ndim(logp_b) == 0 else h2
