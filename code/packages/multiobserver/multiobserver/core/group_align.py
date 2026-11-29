"""Closed-form Fisher-metric & Product-of-Experts Bures-Wasserstein multi-group frame calibration.

Resolves two geometric distortions in unsupervised multi-observer state inference (`groups=batch`):
  1. Unit-prior spherical whitening (`s ~ N(0, I_K)`): restores physical cross-observer Fisher
     information amplitude `u = delta_s @ Lambda_W^{1/2}` where `Lambda_W = sum_m A_m^T Psi_{W,m}^{-1} A_m`.
  2. Single-environment variance bursts & group gain/tilt (`C_g = Sigma_bio + Omega_g`): recovers
     shared biological covariance via Product-of-Experts precision pooling `Sigma_PoE = (mean_g C_g^{-1})^{-1}`
     and aligns each group `g` via minimum-L2-distortion Bures-Wasserstein optimal transport `T_g`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np

from ..backend.base import ArrayBackend, GroupIndex
from ..results import InferenceResult
from ..units import ObserverInput

if TYPE_CHECKING:
    from .calculus import MultiObserverCalculus


def sym_sqrt_and_invsqrt_2d(B: ArrayBackend, mat: Any, floor: float = 1e-8) -> tuple[Any, Any]:
    """Symmetric PSD square root and inverse square root of a 2D `(K, K)` matrix on backend `B`."""
    sym = 0.5 * (mat + mat.T)
    vals, vecs = B.eigh(sym)
    vals_c = B.clip(vals, min_val=floor)
    s_vals = B.sqrt(vals_c)
    inv_s_vals = 1.0 / s_vals
    sqrt_m = (vecs * s_vals[None, :]) @ vecs.T
    invsqrt_m = (vecs * inv_s_vals[None, :]) @ vecs.T
    return 0.5 * (sqrt_m + sqrt_m.T), 0.5 * (invsqrt_m + invsqrt_m.T)


def compute_fisher_info_and_sqrt(
    B: ArrayBackend, a_list: Sequence[Any], psi_w_list: Sequence[Any]
) -> tuple[Any, Any]:
    """Compute `(Lambda_W, Lambda_W^{1/2})` where `Lambda_W = sum_m A_m^T Psi_{W,m}^{-1} A_m`."""
    k = int(a_list[0].shape[1])
    info_w = B.zeros((k, k))
    for a_m, pw_m in zip(a_list, psi_w_list):
        pinv = B.where(B.isfinite(pw_m) & (pw_m > 0.0), 1.0 / pw_m, 0.0)
        info_w = info_w + a_m.T @ (a_m * pinv[:, None])
    sqrt_info, _ = sym_sqrt_and_invsqrt_2d(B, info_w, floor=1e-8)
    return info_w, sqrt_info


def compute_fisher_sqrt(B: ArrayBackend, a_list: Sequence[Any], psi_w_list: Sequence[Any]) -> Any:
    """Compute `Lambda_W^{1/2}` where `Lambda_W = sum_m A_m^T Psi_{W,m}^{-1} A_m`."""
    _, sqrt_info = compute_fisher_info_and_sqrt(B, a_list, psi_w_list)
    return sqrt_info


def fit_group_poe_calibration(
    B: ArrayBackend,
    s_lat: Any,
    g_idx: GroupIndex,
    lambda_sqrt: Any,
) -> tuple[Optional[Any], Optional[Any]]:
    """Estimate reference `(Sigma_PoE, Cov_Prior)` in Fisher coordinates across `G >= 2` training groups."""
    k = int(s_lat.shape[1])
    ds_c, _ = g_idx.center_within(s_lat)
    mult = (g_idx.counts >= 2.0)[g_idx.codes][:, None]
    ds = B.where(mult, ds_c, 0.0)
    u = ds @ lambda_sqrt

    eye_k = B.eye(k)
    counts_np = B.to_numpy(g_idx.counts)
    emp_covs: list[tuple[int, Any]] = []
    diags_np: list[np.ndarray] = []
    for g_code in range(g_idx.n_groups):
        n_g = int(counts_np[g_code])
        if n_g < 2:
            continue
        ug = u[g_idx.codes == g_code]
        cg_emp = (ug.T @ ug) / float(max(1, n_g - 1))
        cg_emp = 0.5 * (cg_emp + cg_emp.T)
        emp_covs.append((n_g, cg_emp))
        diags_np.append(B.to_numpy(B.diag_vec(cg_emp)))

    if len(emp_covs) < 2:
        return None, None

    med_diag = np.maximum(np.median(np.stack(diags_np, axis=0), axis=0), 1e-6)
    cov_prior = B.diag_mat(B.asarray(med_diag))

    prec_sum = B.zeros((k, k))
    for n_g, cg_emp in emp_covs:
        alpha = float(n_g) / float(n_g + k)
        cg = alpha * cg_emp + (1.0 - alpha) * cov_prior
        cg = 0.5 * (cg + cg.T) + 1e-6 * eye_k
        prec_sum = prec_sum + B.inv(cg)

    sigma_poe = B.inv(prec_sum / float(len(emp_covs)))
    sigma_poe = 0.5 * (sigma_poe + sigma_poe.T)
    return sigma_poe, cov_prior


def _group_poe_bures_core(
    B: ArrayBackend,
    s_lat: Any,
    g_idx: Optional[GroupIndex],
    lambda_sqrt: Optional[Any],
    *,
    sigma_poe: Optional[Any] = None,
    cov_pool: Optional[Any] = None,
) -> tuple[Any, Optional[Any], Optional[dict[int, Any]]]:
    """Return `(z_out, r_global, r_by_group)` where right-multiplying `R` maps latent -> aligned frame."""
    k = int(s_lat.shape[1])
    eye_k = B.eye(k)
    r_base = lambda_sqrt if lambda_sqrt is not None else eye_k
    if g_idx is None:
        z = (s_lat @ lambda_sqrt) if lambda_sqrt is not None else s_lat
        return z, r_base, None

    ds_c, _ = g_idx.center_within(s_lat)
    mult = (g_idx.counts >= 2.0)[g_idx.codes][:, None]
    ds = B.where(mult, ds_c, s_lat)
    u = (ds @ lambda_sqrt) if lambda_sqrt is not None else ds

    counts_np = B.to_numpy(g_idx.counts)
    emp_by_g: dict[int, tuple[int, Any]] = {}
    diags_np: list[np.ndarray] = []
    for g_code in range(g_idx.n_groups):
        n_g = int(counts_np[g_code])
        if n_g < 2:
            continue
        ug = u[g_idx.codes == g_code]
        cg_emp = (ug.T @ ug) / float(max(1, n_g - 1))
        cg_emp = 0.5 * (cg_emp + cg_emp.T)
        emp_by_g[g_code] = (n_g, cg_emp)
        diags_np.append(B.to_numpy(B.diag_vec(cg_emp)))

    if not emp_by_g or (sigma_poe is None and len(emp_by_g) < 2):
        return u, r_base, None

    if cov_pool is not None:
        eff_prior = cov_pool
    elif sigma_poe is not None:
        eff_prior = sigma_poe
    else:
        med_diag = np.maximum(np.median(np.stack(diags_np, axis=0), axis=0), 1e-6)
        eff_prior = B.diag_mat(B.asarray(med_diag))

    cov_by_g: dict[int, Any] = {}
    prec_sum = B.zeros((k, k))
    for g_code, (n_g, cg_emp) in emp_by_g.items():
        alpha = float(n_g) / float(n_g + k)
        cg = alpha * cg_emp + (1.0 - alpha) * eff_prior
        cg = 0.5 * (cg + cg.T) + 1e-6 * eye_k
        cov_by_g[g_code] = cg
        if sigma_poe is None:
            prec_sum = prec_sum + B.inv(cg)

    eff_poe = sigma_poe
    if eff_poe is None:
        eff_poe = B.inv(prec_sum / float(len(cov_by_g)))
        eff_poe = 0.5 * (eff_poe + eff_poe.T)

    z_out = B.clone(u)
    r_by_g: dict[int, Any] = {g_code: r_base for g_code in range(g_idx.n_groups)}
    for g_code, cg in cov_by_g.items():
        mask_g = g_idx.codes == g_code
        cg_sqrt, cg_invsqrt = sym_sqrt_and_invsqrt_2d(B, cg, floor=1e-8)
        mid_sqrt, _ = sym_sqrt_and_invsqrt_2d(B, cg_sqrt @ eff_poe @ cg_sqrt, floor=1e-10)
        t_g = cg_invsqrt @ mid_sqrt @ cg_invsqrt
        z_out[mask_g] = u[mask_g] @ t_g.T
        r_by_g[g_code] = r_base @ t_g.T
    return z_out, None, r_by_g


def apply_group_poe_bures(
    B: ArrayBackend,
    s_lat: Any,
    g_idx: Optional[GroupIndex],
    lambda_sqrt: Optional[Any],
    *,
    sigma_poe: Optional[Any] = None,
    cov_pool: Optional[Any] = None,
) -> Any:
    """Apply optional Fisher metric scaling and PoE Bures-Wasserstein group transport to `s_lat`."""
    z_out, _, _ = _group_poe_bures_core(
        B, s_lat, g_idx, lambda_sqrt, sigma_poe=sigma_poe, cov_pool=cov_pool
    )
    return z_out


def _transform_posterior_uncertainty(
    B: ArrayBackend,
    cov: Any,
    std: Any,
    infl: Any,
    eff_df: Optional[float],
    g_idx: Optional[GroupIndex],
    r_global: Optional[Any],
    r_by_g: Optional[dict[int, Any]],
) -> tuple[Any, Any]:
    """Congruence-transform `(cov, std)` into the Fisher + PoE Bures-aligned coordinate frame."""
    n_rows = int(std.shape[0])
    k = int(std.shape[1])
    if cov.ndim == 2:
        base_d = B.sqrt(B.clip(B.diag_vec(cov), min_val=1e-12))
        sc_nk = std / base_d[None, :]
        if r_global is not None:
            c_al = 0.5 * ((r_global.T @ cov @ r_global) + (r_global.T @ cov @ r_global).T)
            std_al = B.empty((n_rows, k))
            chunk = B.chunk_size(n_rows, max(1, k * k))
            for s0 in range(0, n_rows, chunk):
                e0 = min(n_rows, s0 + chunk)
                m_b = sc_nk[s0:e0, :, None] * r_global[None, :, :]
                cm = B.matmul(cov[None, :, :], m_b)
                std_al[s0:e0] = B.sqrt(B.clip(B.sum(m_b * cm, axis=1), min_val=1e-12))
            return c_al, std_al
        assert g_idx is not None and r_by_g is not None
        counts_np = B.to_numpy(g_idx.counts)
        c_acc = B.zeros((k, k))
        std_al = B.empty((n_rows, k))
        for g_code, r_g in r_by_g.items():
            n_g = int(counts_np[g_code])
            if n_g == 0:
                continue
            cg_al = 0.5 * ((r_g.T @ cov @ r_g) + (r_g.T @ cov @ r_g).T)
            c_acc = c_acc + float(n_g) * cg_al
            mask_g = g_idx.codes == g_code
            sc_g = sc_nk[mask_g]
            chunk = B.chunk_size(n_g, max(1, k * k))
            std_g = B.empty((n_g, k))
            for s0 in range(0, n_g, chunk):
                e0 = min(n_g, s0 + chunk)
                m_b = sc_g[s0:e0, :, None] * r_g[None, :, :]
                cm = B.matmul(cov[None, :, :], m_b)
                std_g[s0:e0] = B.sqrt(B.clip(B.sum(m_b * cm, axis=1), min_val=1e-12))
            std_al[mask_g] = std_g
        c_avg = c_acc / float(max(1, n_rows))
        return 0.5 * (c_avg + c_avg.T), std_al

    cov_al = B.empty((n_rows, k, k))
    if r_global is not None:
        rt_b, r_b = r_global.T[None, :, :], r_global[None, :, :]
        chunk = B.chunk_size(n_rows, max(1, k * k))
        for s0 in range(0, n_rows, chunk):
            e0 = min(n_rows, s0 + chunk)
            blk = B.matmul(B.matmul(rt_b, cov[s0:e0]), r_b)
            cov_al[s0:e0] = 0.5 * (blk + B.swapaxes(blk, 1, 2))
    else:
        assert g_idx is not None and r_by_g is not None
        for g_code, r_g in r_by_g.items():
            mask_g = g_idx.codes == g_code
            if not B.any(mask_g):
                continue
            rt_b, r_b = r_g.T[None, :, :], r_g[None, :, :]
            cg_rows = cov[mask_g]
            n_g = int(cg_rows.shape[0])
            chunk = B.chunk_size(n_g, max(1, k * k))
            out_g = B.empty((n_g, k, k))
            for s0 in range(0, n_g, chunk):
                e0 = min(n_g, s0 + chunk)
                blk = B.matmul(B.matmul(rt_b, cg_rows[s0:e0]), r_b)
                out_g[s0:e0] = 0.5 * (blk + B.swapaxes(blk, 1, 2))
            cov_al[mask_g] = out_g
    base_sd3 = B.sqrt(B.clip(B.batch_diag(cov_al), min_val=1e-12))
    std_al = base_sd3 if eff_df is not None else (base_sd3 * infl[:, None])
    return cov_al, std_al


def infer_aligned_calculus(
    calc: "MultiObserverCalculus",
    subset_views: Mapping[str, ObserverInput],
    *,
    groups: Optional[Sequence[object]] = None,
    fisher_metric: bool = True,
    student_t_df: Optional[float] = None,
    ood_scale: bool = True,
    nan_policy: Optional[str] = None,
    as_tensor: bool = False,
) -> InferenceResult:
    """Infer group-aligned shared state in Fisher information coordinates via PoE Bures transport."""
    from .posteriors import infer_calculus_backend

    if not calc.A_:
        raise RuntimeError("Call `.fit()` before `.infer_aligned()`.")
    B = calc._active_backend(subset_views, as_tensor=as_tensor)
    with B.context():
        mean, cov, std, infl, sub, named_w = infer_calculus_backend(
            calc,
            B,
            subset_views,
            groups=groups,
            ungrouped=(groups is None and calc._psi_B_b is not None),
            student_t_df=student_t_df,
            ood_scale=ood_scale,
            nan_policy=nan_policy,
        )
        n_rows = int(mean.shape[0])
        g_idx = B.group_index(groups, n_rows) if groups is not None else None
        sub_indices = [calc._name_to_idx[n] for n in sub]
        lam_sqrt = (
            compute_fisher_sqrt(B, [calc._A_b[i] for i in sub_indices], [calc._psi_W_b[i] for i in sub_indices])
            if fisher_metric
            else None
        )
        ref_poe: Optional[Any] = None
        ref_pool: Optional[Any] = None
        if fisher_metric and calc._Sigma_PoE_b is not None:
            if len(sub_indices) == len(calc.observer_names_):
                ref_poe = calc._Sigma_PoE_b
                ref_pool = calc._Cov_Pool_b
            else:
                assert lam_sqrt is not None
                info_full, _ = compute_fisher_info_and_sqrt(B, calc._A_b, calc._psi_W_b)
                _, full_invsqrt = sym_sqrt_and_invsqrt_2d(B, info_full, floor=1e-8)
                q_sub = full_invsqrt @ lam_sqrt
                ref_poe = 0.5 * ((q_sub.T @ calc._Sigma_PoE_b @ q_sub) + (q_sub.T @ calc._Sigma_PoE_b @ q_sub).T)
                if calc._Cov_Pool_b is not None:
                    ref_pool = 0.5 * ((q_sub.T @ calc._Cov_Pool_b @ q_sub) + (q_sub.T @ calc._Cov_Pool_b @ q_sub).T)

        aligned, r_global, r_by_g = _group_poe_bures_core(
            B,
            mean,
            g_idx,
            lam_sqrt,
            sigma_poe=ref_poe,
            cov_pool=ref_pool,
        )
        eff_df = student_t_df if student_t_df is not None else calc.student_t_df
        cov_al, std_al = _transform_posterior_uncertainty(
            B, cov, std, infl, eff_df, g_idx, r_global, r_by_g
        )
        nw_out = (
            {k_n: B.to_output(v_w, as_tensor=as_tensor) for k_n, v_w in named_w.items()}
            if named_w is not None
            else None
        )
        return InferenceResult(
            latent=B.to_output(aligned, as_tensor=as_tensor),
            cov=B.to_output(cov_al, as_tensor=as_tensor),
            std=B.to_output(std_al, as_tensor=as_tensor),
            ood_inflation=B.to_output(infl, as_tensor=as_tensor),
            subset=sub,
            observer_weights=nw_out,
        )
