"""Algebraic Helices (`minimal_core.pdf`, Appendix B): Cayley Screws, Crystallization Stencil & S-Helices.

Supports exact `fractions.Fraction` arithmetic in `cayley_cd` and `cayley_compose` as well as
floating-point arrays and tensors in `crystallize_screw`.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np

from ..units import is_torch_tensor


def cayley_cd(t: Any) -> tuple[Any, Any]:
    """Rational Cayley unit-circle map `(c(t), d(t)) = ((1 - t^2)/(1 + t^2), 2t/(1 + t^2))` (Eq. 2)."""
    denom = 1 + t * t
    return (1 - t * t) / denom, (2 * t) / denom


def cayley_compose(t1: Any, t2: Any) -> Any:
    """Exact Brahmagupta-Fibonacci Cayley composition `R(t1) R(t2) = R((t1 + t2) / (1 - t1 t2))`."""
    denom = 1 - t1 * t2
    if denom == 0:
        raise ZeroDivisionError("Cayley composition hits the antipodal half-turn (t1 * t2 == 1).")
    return (t1 + t2) / denom


def cayley_rotation(t: float) -> np.ndarray:
    """2x2 orthogonal Cayley rotation matrix `R(t) in SO(2)` (zero trig / zero square roots)."""
    c, d = cayley_cd(float(t))
    return np.array([[c, -d], [d, c]], dtype=np.float64)


def generate_screw(
    slopes: Union[float, Sequence[float]],
    pitch: float,
    steps: int,
    *,
    radii: Optional[Sequence[float]] = None,
    z0: float = 0.0,
) -> np.ndarray:
    """Generate an exact `(steps, 1 + 2r)` multi-gear Cayley screw `[z_n, x_{1,n}, y_{1,n}, ...]` (Eq. 3)."""
    slope_list = [float(slopes)] if np.isscalar(slopes) else [float(s) for s in slopes]  # type: ignore[arg-type,union-attr]
    r_gears = len(slope_list)
    if r_gears < 1 or int(steps) < 1:
        raise ValueError("Require at least 1 gear slope and steps >= 1.")
    rad_list = [1.0] * r_gears if radii is None else [float(r) for r in radii]
    if len(rad_list) != r_gears:
        raise ValueError("Length of `radii` must match number of `slopes`.")

    k = 1 + 2 * r_gears
    pts = np.zeros((int(steps), k), dtype=np.float64)
    pts[0, 0] = float(z0)
    rots = [cayley_rotation(t) for t in slope_list]
    for g in range(r_gears):
        pts[0, 1 + 2 * g] = rad_list[g]
        pts[0, 2 + 2 * g] = 0.0

    for n in range(1, int(steps)):
        pts[n, 0] = pts[n - 1, 0] + float(pitch)
        for g, Rg in enumerate(rots):
            pts[n, 1 + 2 * g : 3 + 2 * g] = Rg @ pts[n - 1, 1 + 2 * g : 3 + 2 * g]
    return pts


def stencil_eigenvalue(c: float, d: float, c_prime: float, d_prime: float) -> float:
    """Exact sum-of-squares damped-stencil multiplier `lambda = (1 + c c' + d d') / 2 in [0, 1]` (Eq. 5)."""
    return float(0.5 * (1.0 + c * c_prime + d * d_prime))


def crystallize_screw(
    Z0: Any,
    *,
    slope: float,
    pitch: float,
    steps: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the damped 3D screw relaxation stencil (Eq. 4) on `Z0` `(N, 3)` -> `(Z_final, energy_history)`."""
    raw = Z0.detach().cpu().numpy() if is_torch_tensor(Z0) else Z0
    Z = np.asarray(raw, dtype=np.float64).copy()
    if Z.ndim != 2 or Z.shape[1] != 3 or Z.shape[0] < 2:
        raise ValueError(f"Expected Z0 of shape (N>=2, 3), got {Z.shape}.")
    n = Z.shape[0]
    R = np.eye(3, dtype=np.float64)
    R[1:, 1:] = cayley_rotation(float(slope))
    Rt = R.T
    b = np.array([float(pitch), 0.0, 0.0], dtype=np.float64)

    def _energy(arr: np.ndarray) -> float:
        pred = arr[:-1] @ Rt + b[None, :]
        return float(np.mean(np.sum((arr[1:] - pred) ** 2, axis=1)))

    energies = np.empty(int(steps) + 1, dtype=np.float64)
    energies[0] = _energy(Z)
    for t in range(1, int(steps) + 1):
        Zn = np.empty_like(Z)
        Zn[0] = 0.5 * Z[0] + 0.5 * ((Z[1] - b) @ R)
        Zn[-1] = 0.5 * Z[-1] + 0.5 * (Z[-2] @ Rt + b)
        if n > 2:
            fwd = Z[:-2] @ Rt + b[None, :]
            bwd = (Z[2:] - b[None, :]) @ R
            Zn[1:-1] = 0.5 * Z[1:-1] + 0.25 * fwd + 0.25 * bwd
        Z = Zn
        energies[t] = _energy(Z)
    return Z, energies


def discrete_walk_covariance(n: int) -> np.ndarray:
    """Discrete `N`-step random-walk covariance `K_{ij} = min(i, j)` for `i, j in {0, ..., N-1}`."""
    idx = np.arange(int(n), dtype=np.float64)
    return np.minimum(idx[:, None], idx[None, :])


def neumann_laplacian(n: int) -> np.ndarray:
    """Discrete Neumann second-difference matrix `L_N` satisfying `P_0 K L_N = P_0` (Theorem 3.1)."""
    n_i = int(n)
    if n_i < 2:
        raise ValueError("n must be >= 2.")
    L = np.zeros((n_i, n_i), dtype=np.float64)
    for i in range(n_i):
        if i == 0:
            L[0, 0], L[0, 1] = 1.0, -1.0
        elif i == n_i - 1:
            L[i, i], L[i, i - 1] = 1.0, -1.0
        else:
            L[i, i - 1], L[i, i], L[i, i + 1] = -1.0, 2.0, -1.0
    return L


def discrete_walk_s_helix(n: int, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Top-`k` eigenvectors & eigenvalues of centered discrete walk `tilde_K = P_0 K P_0` (Theorem 3.1)."""
    n_i = int(n)
    k_i = min(int(k), n_i - 1)
    K = discrete_walk_covariance(n_i)
    P0 = np.eye(n_i, dtype=np.float64) - np.ones((n_i, n_i), dtype=np.float64) / float(n_i)
    K_tilde = 0.5 * (P0 @ K @ P0 + (P0 @ K @ P0).T)
    vals, vecs = np.linalg.eigh(K_tilde)
    order = np.argsort(vals)[::-1][:k_i]
    top_vals = vals[order]
    top_vecs = vecs[:, order].copy()
    for j in range(k_i):
        if j == 0:
            if top_vecs[-1, j] < top_vecs[0, j]:
                top_vecs[:, j] *= -1.0
        elif top_vecs[0, j] < 0:
            top_vecs[:, j] *= -1.0
    return top_vecs, top_vals


def vernier_precision_bound(
    gamma_tot: float,
    k: int,
    *,
    span: float = 1.0,
    c_safe: float = 2.0,
) -> dict[str, float]:
    """Multi-gear Vernier Fisher precision and MSE scaling in `K = 1 + 2r` dimensions (`minimal_core.pdf`, Appendix B; radian-unit `c_safe` normalization `gear_ratio_sq = Gamma_tot / (c_safe^2 K)`)."""
    if k < 1 or k % 2 == 0:
        raise ValueError(f"Screw dimension K = 1 + 2r must be odd >= 1, got K={k}.")
    r = (k - 1) // 2
    g = float(gamma_tot)
    L = float(span)
    cs = float(c_safe)
    gear_ratio_sq = g / (cs * cs * float(k))
    fisher_1d = 12.0 * g / (L * L)
    fisher_rippled = (g / (float(k) * L * L)) * (gear_ratio_sq ** r)
    mse_bound = (L * L) * ((cs * cs * float(k)) / g) ** ((k + 1) / 2.0)
    return {
        "k": float(k),
        "r_gears": float(r),
        "gear_ratio_sq": float(gear_ratio_sq),
        "fisher_1d": float(fisher_1d),
        "fisher_rippled": float(fisher_rippled),
        "mse_bound": float(mse_bound),
        "exponential_regime": float(gear_ratio_sq > 1.0),
    }
