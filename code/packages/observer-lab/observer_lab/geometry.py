"""Pure-Algebraic Geometry & Hollow-Shell Diagnostics (`minimal_core.pdf`, Appendix B).

Wraps `multiobserver.helices` to test whether extracted shared latent states exhibit genuine
hollow-shell / rotational / helical geometry (`kappa_rad < 2`) versus filtered random-walk
or isotropic Gaussian noise (`kappa_rad >= 2`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from multiobserver.helices import (
    crystallize_screw,
    discrete_walk_s_helix,
    hollow_shell_test,
    radial_kurtosis_law,
)


def analyze_latent_geometry(
    latent: np.ndarray,
    *,
    timestamps: np.ndarray | None = None,
    n_boot: int = 160,
    seed: int = 42,
) -> dict[str, Any]:
    """Run planar hollow-shell kurtosis test (`kappa_rad < 2`) and spectral rotation diagnostics on `latent (N, K)`."""
    Z = np.asarray(latent, dtype=np.float64)
    if Z.ndim == 1:
        Z = Z[:, None]
    n_rows, k_dim = Z.shape
    if n_rows < 12 or k_dim < 2:
        return {
            "available": False,
            "reason": f"Need N >= 12 and K >= 2 shared dimensions for planar helix geometry (got N={n_rows}, K={k_dim}).",
            "k_dim": int(k_dim),
        }

    if timestamps is not None and len(timestamps) == n_rows:
        order = np.argsort(np.asarray(timestamps, dtype=np.float64).ravel(), kind="mergesort")
        Z = Z[order]

    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, svals, vt = np.linalg.svd(Zc, full_matrices=False)
    plane_xy = Zc @ vt[:2].T

    # Proposition B.2: Hollow-shell radial kurtosis test (`kappa_rad < 2` vs solid-tube null `kappa_rad = 2`)
    rep = hollow_shell_test(plane_xy, whiten=True, n_boot=n_boot, seed=seed)

    radii = np.linalg.norm(plane_xy, axis=1)
    r_med = float(np.median(radii))
    r_norm = radii / max(r_med, 1e-12)
    hist_counts, hist_edges = np.histogram(r_norm, bins=16, range=(0.0, min(3.0, float(np.max(r_norm) + 0.05))))

    angles = np.arctan2(plane_xy[:, 1], plane_xy[:, 0])
    dtheta = np.angle(np.exp(1j * np.diff(angles)))
    mean_vec_len = float(np.abs(np.mean(np.exp(1j * dtheta)))) if dtheta.size >= 4 else 0.0
    mean_step_rad = float(np.angle(np.mean(np.exp(1j * dtheta)))) if dtheta.size >= 4 else 0.0

    screw_energy_drop: float | None = None
    if n_rows >= 16 and 1e-3 < abs(mean_step_rad) < (np.pi - 0.05):
        slope = float(np.tan(0.5 * mean_step_rad))
        if abs(slope) < 50.0:
            z_ramp = np.linspace(0.0, 1.0, n_rows)
            z3 = np.column_stack([z_ramp, plane_xy / max(r_med, 1e-12)])
            _, energies = crystallize_screw(z3, slope=slope, pitch=1.0 / max(n_rows - 1, 1), steps=40)
            if energies[0] > 1e-12:
                screw_energy_drop = round(float(1.0 - energies[-1] / energies[0]), 4)

    n_ref = min(n_rows, 48)
    _, s_helix_eigs = discrete_walk_s_helix(n_ref, k=min(8, max(2, k_dim)))
    emp_var = (svals**2) / max(float(np.sum(svals**2)), 1e-12)
    ref_var = s_helix_eigs / max(float(np.sum(s_helix_eigs)), 1e-12)

    is_hollow = rep.verdict == "hollow_shell"
    z_val = rep.z_score
    p_approx = round(float(0.5 * math.erfc(-z_val / math.sqrt(2.0))), 4) if z_val is not None else None
    snr_out = round(float(rep.implied_snr), 3) if np.isfinite(rep.implied_snr) else None

    verdict_text = (
        f"Hollow-shell / rotational geometry detected (kappa_rad={rep.kappa_rad:.3f} < 2.0, z={z_val:.2f})."
        if (is_hollow and z_val is not None)
        else (
            f"Hollow-shell geometry detected (kappa_rad={rep.kappa_rad:.3f} < 2.0)."
            if is_hollow
            else f"Solid / Gaussian-like distribution (kappa_rad={rep.kappa_rad:.3f} vs hollow threshold 2.0, verdict={rep.verdict})."
        )
    )

    return {
        "available": True,
        "k_dim": int(k_dim),
        "kappa_rad": round(float(rep.kappa_rad), 4),
        "null_kappa": round(float(rep.null_kappa), 4),
        "deficit": round(float(rep.deficit), 4),
        "z_score": round(float(z_val), 3) if z_val is not None else None,
        "p_value": p_approx,
        "verdict_code": rep.verdict,
        "is_hollow_shell": is_hollow,
        "implied_snr": snr_out,
        "phase_coherence": round(mean_vec_len, 4),
        "mean_step_deg": round(float(np.rad2deg(mean_step_rad)), 2),
        "screw_crystallization_drop": screw_energy_drop,
        "verdict": verdict_text,
        "radial_hist": {
            "counts": [int(c) for c in hist_counts],
            "edges": [round(float(e), 3) for e in hist_edges],
        },
        "empirical_spectrum": [round(float(v), 4) for v in emp_var[:8]],
        "s_helix_null_spectrum": [round(float(v), 4) for v in ref_var[:8]],
        "theoretical_kappa_at_snr3": round(float(radial_kurtosis_law(3.0, kappa0=1.0)), 4),
    }
