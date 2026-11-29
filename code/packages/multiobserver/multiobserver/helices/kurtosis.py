"""Algebraic Helices (`minimal_core.pdf`, Appendix B, Proposition B.2): Radial Kurtosis & Hollow-Shell Test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np

from ..units import is_torch_tensor


def radial_kurtosis_law(snr: Union[float, np.ndarray], kappa0: float = 1.0) -> Union[float, np.ndarray]:
    """Exact rational radial kurtosis law `kappa_rad(Gamma) = 2 + (kappa_0 - 2) * (Gamma / (Gamma + 1))^2` (Eq. 8)."""
    g = np.asarray(snr, dtype=np.float64)
    val = 2.0 + (float(kappa0) - 2.0) * (g / (g + 1.0)) ** 2
    return float(val) if np.isscalar(snr) else val


def five_point_rational_null(sigma: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact 5-point rational solid-tube null distribution `(points, weights)` with `Cov = sigma^2 I_2`, `kappa_0 = 2`."""
    s = float(sigma)
    pts = np.array(
        [[0.0, 0.0], [2.0 * s, 0.0], [-2.0 * s, 0.0], [0.0, 2.0 * s], [0.0, -2.0 * s]],
        dtype=np.float64,
    )
    w = np.array([0.5, 0.125, 0.125, 0.125, 0.125], dtype=np.float64)
    return pts, w


@dataclass
class HollowShellReport:
    """Result of the planar radial-kurtosis hollow-shell test (`kappa_rad < 2` vs. filtered-noise null)."""

    kappa_rad: float
    null_kappa: float
    deficit: float
    implied_snr: float
    se_boot: Optional[float]
    z_score: Optional[float]
    verdict: str  # "hollow_shell" | "solid_tube_null" | "heavy_tailed"
    n_samples: int


def hollow_shell_test(
    Z_2d: Any,
    *,
    whiten: bool = True,
    n_boot: int = 200,
    seed: int = 0,
    null_tol: float = 0.05,
) -> HollowShellReport:
    """Audit whether a 2D planar projection forms a genuine hollow screw shell (`kappa_rad < 2`) vs. solid-tube noise."""
    raw = Z_2d.detach().cpu().numpy() if is_torch_tensor(Z_2d) else Z_2d
    X = np.asarray(raw, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 2 or X.shape[0] < 4:
        raise ValueError(f"Expected Z_2d of shape (N>=4, 2), got {X.shape}.")
    Xc = X - X.mean(axis=0, keepdims=True)
    if whiten:
        cov = (Xc.T @ Xc) / float(Xc.shape[0])
        vals, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
        inv_sqrt = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-12))) @ vecs.T
        Z = Xc @ inv_sqrt
    else:
        Z = Xc

    r2 = np.sum(Z * Z, axis=1)
    mean_r2 = float(np.mean(r2))
    kappa = float(np.mean(r2 * r2) / max(mean_r2 * mean_r2, 1e-24))
    deficit = 2.0 - kappa

    if deficit <= 0.0:
        implied_snr = 0.0
    elif deficit >= 1.0:
        implied_snr = float("inf")
    else:
        ratio = float(np.sqrt(deficit))
        implied_snr = ratio / max(1.0 - ratio, 1e-12)

    se_boot: Optional[float] = None
    z_score: Optional[float] = None
    if int(n_boot) > 0:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, len(r2), size=(int(n_boot), len(r2)))
        r2_b = r2[idx]
        m2 = np.mean(r2_b, axis=1)
        m4 = np.mean(r2_b * r2_b, axis=1)
        kb = m4 / np.maximum(m2 * m2, 1e-24)
        se_boot = float(np.std(kb, ddof=1))
        if se_boot > 1e-12:
            z_score = float((kappa - 2.0) / se_boot)

    if z_score is not None:
        if z_score < -2.0 and deficit > null_tol:
            verdict = "hollow_shell"
        elif z_score > 2.0 and kappa > 2.0 + null_tol:
            verdict = "heavy_tailed"
        else:
            verdict = "solid_tube_null"
    else:
        if deficit > null_tol:
            verdict = "hollow_shell"
        elif kappa > 2.0 + null_tol:
            verdict = "heavy_tailed"
        else:
            verdict = "solid_tube_null"

    return HollowShellReport(
        kappa_rad=kappa,
        null_kappa=2.0,
        deficit=deficit,
        implied_snr=implied_snr,
        se_boot=se_boot,
        z_score=z_score,
        verdict=verdict,
        n_samples=int(X.shape[0]),
    )
