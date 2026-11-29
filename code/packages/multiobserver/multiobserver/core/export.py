"""Closed-form single-matrix linear operator export (`export_linear_weights`) for deployment."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np

from ..units import Log1p, Periodic

if TYPE_CHECKING:
    from .calculus import MultiObserverCalculus


def export_linear_weights(
    calc: "MultiObserverCalculus",
    subset: Sequence[str],
    *,
    target: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse fixed-subset inference/reconstruction into one linear map `y = X @ W^T + b` + `std`."""
    if not calc.A_:
        raise RuntimeError("Call `.fit()` before `.export_linear()`.")
    sub_names = tuple(subset)
    if not sub_names:
        raise ValueError("`subset` must contain at least 1 observer name.")
    if len(set(sub_names)) != len(sub_names):
        raise ValueError(f"Duplicate observer names in `export_linear` subset: {sub_names!r}.")
    for n in sub_names:
        if n not in calc._name_to_idx:
            raise KeyError(f"Unknown observer {n!r}; fitted observers are {calc.observer_names_}.")
        if any(isinstance(u, (Periodic, Log1p)) for u in calc.units_[n]):
            raise ValueError(f"`export_linear` requires purely Linear channels; {n!r} has Periodic/Log1p channels.")
        if calc.exposure_policies_.get(n, "none") != "none":
            raise ValueError(f"`export_linear` requires `exposure='none'`; {n!r} uses row exposure.")
    if target is not None:
        if target not in calc._name_to_idx:
            raise KeyError(f"Unknown target {target!r}; fitted observers are {calc.observer_names_}.")
        if any(isinstance(u, (Periodic, Log1p)) for u in calc.units_[target]):
            raise ValueError(f"`export_linear` requires purely Linear target; {target!r} has Periodic/Log1p channels.")

    if calc.psi_B_ is not None and calc.Sigma_B_ is not None:
        eff_psi = [pb + pw for pb, pw in zip(calc.psi_B_, calc.psi_W_)]
        prior_cov = calc.Sigma_B_ + np.eye(calc.k_, dtype=np.float64)
    else:
        eff_psi = calc.psi_W_
        prior_cov = np.eye(calc.k_, dtype=np.float64)

    prec = np.linalg.inv(prior_cov)
    for n in sub_names:
        idx = calc._name_to_idx[n]
        p = np.where(np.isfinite(eff_psi[idx]), 1.0 / eff_psi[idx], 0.0)
        a = calc.A_[idx]
        prec += a.T @ (p[:, None] * a)
    cov_s = np.linalg.inv(prec)

    k_blocks = []
    b_s = np.zeros(calc.k_, dtype=np.float64)
    for n in sub_names:
        idx = calc._name_to_idx[n]
        p = np.where(np.isfinite(eff_psi[idx]), 1.0 / eff_psi[idx], 0.0)
        ap = calc.A_[idx].T * p[None, :]
        vc = calc._compressors[idx]
        if vc is None:
            m_mat = np.eye(len(calc.units_[n]), dtype=np.float64)
            c_vec = -calc.means_[idx]
        else:
            inv_sc = np.where(vc.act0, 1.0 / vc.sc0, 0.0)
            m_mat = vc.V_r.T * inv_sc[None, :]
            c_vec = -(m_mat @ vc.mu0) - calc.means_[idx]
        k_blocks.append((cov_s @ ap) @ m_mat)
        b_s += (cov_s @ ap) @ c_vec
    w_s = np.hstack(k_blocks)

    if target is None:
        return w_s, b_s, np.sqrt(np.maximum(1e-12, np.diag(cov_s)))

    t_idx = calc._name_to_idx[target]
    vc_t = calc._compressors[t_idx]
    if vc_t is None:
        a_out = calc.A_[t_idx]
        mu_out = calc.means_[t_idx]
    else:
        a_out = (vc_t.V_r * vc_t.sc0[:, None]) @ calc.A_[t_idx]
        mu_out = vc_t.mu0 + vc_t.sc0 * (vc_t.V_r @ calc.means_[t_idx])
    w_eff = a_out @ w_s
    b_eff = a_out @ b_s + mu_out
    var_out = np.einsum("ja,ab,jb->j", a_out, cov_s, a_out)
    return w_eff, b_eff, np.sqrt(np.maximum(1e-12, var_out))
