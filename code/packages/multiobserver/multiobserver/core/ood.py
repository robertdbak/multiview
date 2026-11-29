"""Elliptical-t OOD posterior scale inflation (single-level & Cochran two-level).

Separates on-manifold latent regime shift (`K` dof) from off-manifold observer residual (`D_obs` dof)
so high-dimensional clean channels (`D_O >> K`) never dilute a `K`-dimensional regime shift.
"""

from __future__ import annotations

from typing import Any

from ..backend.base import ArrayBackend, GroupIndex


def elliptical_t_scale(
    B: ArrayBackend,
    obs_centered: dict[int, Any],
    mean: Any,
    a_list: list[Any],
    prior_cov: Any,
    psi_eff: list[Any],
    nu0: float = 4.0,
) -> Any:
    """Single-level elliptical-t OOD scale separating `K`-dof latent shift from `D_obs`-dof residual."""
    prior_prec = B.inv(prior_cov)
    k_lat = float(prior_cov.shape[0])
    q_lat = B.sum((mean @ prior_prec) * mean, axis=1)
    scale_lat = B.sqrt(B.clip((nu0 + q_lat) / (nu0 + max(1.0, k_lat)), min_val=0.0))

    n_rows = int(mean.shape[0])
    q_obs = B.zeros(n_rows)
    any_nan = any(not B.all(B.isfinite(xc)) for xc in obs_centered.values())
    if not any_nan:
        d_obs = 0.0
        for idx, xc in obs_centered.items():
            pe = psi_eff[idx]
            pinv = B.where(B.isfinite(pe) & (pe > 0.0), 1.0 / pe, 0.0)
            res = xc - mean @ a_list[idx].T
            q_obs = q_obs + B.sum((res * res) * pinv[None, :], axis=1)
            d_obs += B.scalar(B.sum(B.to_float(pinv > 0.0)))
        scale_obs = B.sqrt(B.clip((nu0 + q_obs) / (nu0 + max(1.0, d_obs)), min_val=0.0))
        return B.maximum(scale_lat, scale_obs)

    d_obs_n = B.zeros(n_rows)
    for idx, xc in obs_centered.items():
        pe = psi_eff[idx]
        pinv = B.where(B.isfinite(pe) & (pe > 0.0), 1.0 / pe, 0.0)
        m_fin = B.isfinite(xc)
        res = B.where(m_fin, xc - mean @ a_list[idx].T, 0.0)
        q_obs = q_obs + B.sum((res * res) * pinv[None, :], axis=1)
        d_obs_n = d_obs_n + B.to_float(m_fin) @ B.to_float(pinv > 0.0)
    scale_obs = B.where(
        d_obs_n > 0.0,
        B.sqrt(B.clip((nu0 + q_obs) / (nu0 + B.clip(d_obs_n, min_val=1.0)), min_val=0.0)),
        1.0,
    )
    return B.maximum(scale_lat, scale_obs)


def elliptical_t_scale_two_level(
    B: ArrayBackend,
    obs_centered: dict[int, Any],
    mean: Any,
    g_idx: GroupIndex,
    a_list: list[Any],
    psi_w_list: list[Any],
    psi_b_list: list[Any],
    sigma_b: Any,
    nu0: float = 4.0,
) -> Any:
    """Cochran two-level elliptical-t OOD scale separating `K`-dof shift from `D_obs`-dof residual."""
    k = int(sigma_b.shape[0])
    k_lat = float(k)
    eye_k = B.eye(k)
    pinv_w = {
        idx: B.where(B.isfinite(psi_w_list[idx]) & (psi_w_list[idx] > 0.0), 1.0 / psi_w_list[idx], 0.0)
        for idx in obs_centered
    }
    ds, sb = g_idx.center_within(mean)
    inv_ng = 1.0 / g_idx.counts
    wg = B.inv(sigma_b[None, :, :] + eye_k[None, :, :] * inv_ng[:, None, None])
    q_prior_b = B.sum(B.bmm_vec(wg, sb) * sb, axis=1) * inv_ng
    q_lat = q_prior_b[g_idx.codes] + B.sum(ds * ds, axis=1)
    scale_lat = B.sqrt(B.clip((nu0 + q_lat) / (nu0 + max(1.0, k_lat)), min_val=0.0))

    q_obs = B.zeros(g_idx.n_rows)
    qb_tot_g = B.zeros(g_idx.n_groups)
    any_nan = any(not B.all(B.isfinite(xc)) for xc in obs_centered.values())
    if not any_nan:
        d_obs = sum(B.scalar(B.sum(B.to_float(pinv_w[idx] > 0.0))) for idx in obs_centered)
        for idx, xc in obs_centered.items():
            a = a_list[idx]
            dy, ybar = g_idx.center_within(xc)
            vg = psi_b_list[idx][None, :] + psi_w_list[idx][None, :] * inv_ng[:, None]
            vg_inv = B.where(B.isfinite(vg) & (vg > 0.0), 1.0 / vg, 0.0)
            rb = ybar - sb @ a.T
            qb_tot_g = qb_tot_g + B.sum((rb * rb) * vg_inv, axis=1) * inv_ng
            rw = dy - ds @ a.T
            q_obs = q_obs + B.sum((rw * rw) * pinv_w[idx][None, :], axis=1)
        q_obs = q_obs + qb_tot_g[g_idx.codes]
        scale_obs = B.sqrt(B.clip((nu0 + q_obs) / (nu0 + max(1.0, d_obs)), min_val=0.0))
        return B.maximum(scale_lat, scale_obs)

    d_obs_n = B.zeros(g_idx.n_rows)
    for idx, xc in obs_centered.items():
        a = a_list[idx]
        m_fin = B.isfinite(xc)
        m_flt = B.to_float(m_fin)
        n_gm = g_idx.group_sums(m_flt)
        n_gm_safe = B.clip(n_gm, min_val=1.0)
        x_zero = B.where(m_fin, xc, 0.0)
        ybar = B.where(n_gm > 0.0, g_idx.group_sums(x_zero) / n_gm_safe, 0.0)
        dy = B.where(m_fin, xc - ybar[g_idx.codes], 0.0)
        vg = psi_b_list[idx][None, :] + psi_w_list[idx][None, :] / n_gm_safe
        vg_inv = B.where((n_gm > 0.0) & B.isfinite(vg) & (vg > 0.0), 1.0 / vg, 0.0)
        rb = B.where(n_gm > 0.0, ybar - sb @ a.T, 0.0)
        qb_tot_g = qb_tot_g + B.sum((rb * rb) * vg_inv, axis=1) * inv_ng
        rw = B.where(m_fin, dy - ds @ a.T, 0.0)
        q_obs = q_obs + B.sum((rw * rw) * pinv_w[idx][None, :], axis=1)
        d_obs_n = d_obs_n + m_flt @ B.to_float(pinv_w[idx] > 0.0)

    q_obs = q_obs + qb_tot_g[g_idx.codes]
    scale_obs = B.where(
        d_obs_n > 0.0,
        B.sqrt(B.clip((nu0 + q_obs) / (nu0 + B.clip(d_obs_n, min_val=1.0)), min_val=0.0)),
        1.0,
    )
    return B.maximum(scale_lat, scale_obs)
