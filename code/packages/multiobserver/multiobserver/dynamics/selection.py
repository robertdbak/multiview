"""Schwarz BIC SINDy-vs-Linear model selection, CT generator fit, and Jacobian coupling."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from ..backend import NumPyBackend
from .kalman import fit_kalman_em
from .poe import compute_poe_info, decode_latent_to_observer
from .sindy import build_sindy_library, build_weak_integral_system, eval_sindy_rhs, rk4_rollout, stlsq_solve

__all__ = [
    "compute_coupling_matrix",
    "compute_poe_info",
    "decode_latent_to_observer",
    "fit_linear_ct_generator",
    "select_sindy_and_mode",
]


def _prepare_weak_system(
    z_sub: np.ndarray,
    u_sub: Optional[np.ndarray],
    t_sub: np.ndarray,
    dt: float,
    slices_sub: Sequence[np.ndarray],
    poly_degree: int,
    include_trig: bool,
    n_subwindows: int,
    state_names: Sequence[str],
    control_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], np.ndarray, np.ndarray]:
    n_controls = len(control_names)
    z_scales = np.maximum(1e-15, np.sqrt(np.mean(z_sub * z_sub, axis=0)))
    u_scales = (
        np.maximum(1e-15, np.sqrt(np.mean(u_sub * u_sub, axis=0)))
        if u_sub is not None and n_controls > 0
        else np.empty(0, dtype=np.float64)
    )
    th_int, dz_rate, labels, g_scales = build_weak_integral_system(
        z_sub / z_scales[None, :],
        (u_sub / u_scales[None, :]) if (u_sub is not None and n_controls > 0) else None,
        t_sub / float(dt),
        slices_sub,
        poly_degree,
        state_names,
        control_names,
        z_scales,
        u_scales,
        include_trig=include_trig,
        n_subwindows=n_subwindows,
    )
    return th_int, dz_rate, tuple(labels), z_scales, g_scales


def fit_linear_ct_generator(
    z_smooth: np.ndarray,
    u_arr: Optional[np.ndarray],
    t_arr: np.ndarray,
    dt: float,
    run_slices: Sequence[np.ndarray],
    state_names: Sequence[str],
    control_names: Sequence[str],
    *,
    n_subwindows: int = 60,
) -> np.ndarray:
    """Fit continuous-time linear generator via degree-1 weak integral OLS."""
    th_int, dz_rate, _, z_scales, g_scales = _prepare_weak_system(
        z_smooth, u_arr, t_arr, dt, run_slices, 1, False, n_subwindows, state_names, control_names
    )
    xi_tilde, _ = stlsq_solve(th_int, dz_rate, threshold=0.0, alpha_ridge=1e-6, n_rounds=1)
    return xi_tilde * (z_scales[None, :] / (float(dt) * g_scales[:, None]))


def select_sindy_and_mode(
    *,
    j_obs: np.ndarray,
    h_obs: np.ndarray,
    z_smooth: np.ndarray,
    u_arr: Optional[np.ndarray],
    t_arr: np.ndarray,
    dt: float,
    run_slices: Sequence[np.ndarray],
    mode: str,
    poly_degree: int,
    include_trig: bool,
    stlsq_thresholds: Optional[Sequence[float]],
    sindy_threshold: Optional[float],
    sindy_alpha: float,
    n_subwindows: int,
    em_iter: int,
    state_names: Sequence[str],
    control_names: Sequence[str],
    state_mean_offset: np.ndarray,
    state_loading: np.ndarray,
    state_inv: np.ndarray,
    state_bound_radius: float,
) -> tuple[str, np.ndarray, tuple[str, ...], float, np.ndarray, dict[str, float], dict[str, float]]:
    """Select SINDy threshold and `'sindy'` vs `'linear'` via Mangan et al. (2017) Schwarz BIC."""
    cpu_b = NumPyBackend(dtype=np.float64)
    d_state = z_smooth.shape[1]
    n_controls = len(control_names)
    tr_idx_list: list[np.ndarray] = []
    tr_slices: list[np.ndarray] = []
    val_tasks: list[tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = []

    long_runs = [ix for ix in run_slices if len(ix) >= 20]
    if long_runs:
        pos = 0
        for ix in run_slices:
            if len(ix) >= 20:
                split = max(8, int(round(0.8 * len(ix))))
                tr_part = ix[:split]
                va_part = ix[split - 1 :]
                tr_idx_list.append(tr_part)
                tr_slices.append(np.arange(pos, pos + len(tr_part), dtype=np.int64))
                pos += len(tr_part)
                u_va = u_arr[va_part[:-1]] if u_arr is not None else None
                val_tasks.append((z_smooth[va_part], t_arr[va_part], u_va))
            else:
                tr_idx_list.append(ix)
                tr_slices.append(np.arange(pos, pos + len(ix), dtype=np.int64))
                pos += len(ix)
    elif len(run_slices) >= 4:
        n_tr_runs = max(2, int(round(0.8 * len(run_slices))))
        pos = 0
        for ix in run_slices[:n_tr_runs]:
            tr_idx_list.append(ix)
            tr_slices.append(np.arange(pos, pos + len(ix), dtype=np.int64))
            pos += len(ix)
        for ix in run_slices[n_tr_runs:]:
            if len(ix) >= 3:
                u_va = u_arr[ix[:-1]] if u_arr is not None else None
                val_tasks.append((z_smooth[ix], t_arr[ix], u_va))

    z_std_scale = np.maximum(1e-15, np.std(z_smooth, axis=0))
    z_mean_all = np.mean(z_smooth, axis=0)

    def _rollout_r2_and_bic(preds_list: list[np.ndarray], n_params: int) -> tuple[float, float]:
        errs_all: list[np.ndarray] = []
        err_sq_std = 0.0
        tot_sq_std = 0.0
        for pred, (z_va, _, _) in zip(preds_list, val_tasks):
            target = z_va[1:]
            diff = target - pred
            errs_all.append(diff)
            e_s = diff / z_std_scale[None, :]
            t_s = (target - z_mean_all[None, :]) / z_std_scale[None, :]
            err_sq_std += float(np.sum(e_s * e_s))
            tot_sq_std += float(np.sum(t_s * t_s))
        e_mat = np.vstack(errs_all)
        m_val = e_mat.shape[0]
        mse_per_dim = np.maximum(1e-30, np.mean(e_mat * e_mat, axis=0))
        # Exact Schwarz (1978) / Mangan et al. (2017) Gaussian log-likelihood BIC
        bic = float(m_val) * float(np.sum(np.log(mse_per_dim))) + float(n_params) * math.log(
            max(2.0, float(m_val * d_state))
        )
        r2 = 1.0 - err_sq_std / max(1e-12, tot_sq_std)
        return r2, bic

    r2_linear = float("nan")
    bic_linear = float("inf")
    r2_sindy = float("nan")
    bic_sindy = float("inf")
    best_thresh = 0.0
    best_diverged = False
    n_lin_rows = 1 + d_state + n_controls

    if val_tasks and tr_idx_list:
        tr_cat = np.concatenate(tr_idx_list)
        z_tr = z_smooth[tr_cat]
        u_tr = u_arr[tr_cat] if u_arr is not None else None
        t_tr = t_arr[tr_cat]

        f_cv, b_cv, c_cv, _, _, _ = fit_kalman_em(
            j_obs[tr_cat], h_obs[tr_cat], tr_slices, u_tr, em_iter=max(10, em_iter // 2)
        )
        lin_preds: list[np.ndarray] = []
        for z_va, t_va, u_va in val_tasks:
            s_cur = (z_va[0] - state_mean_offset) @ state_inv.T
            h_v = len(t_va) - 1
            s_roll = np.zeros((h_v, len(s_cur)), dtype=np.float64)
            for step in range(h_v):
                u_step = (b_cv @ u_va[step]) if (u_va is not None and b_cv.shape[1] > 0) else 0.0
                s_cur = f_cv @ s_cur + u_step + c_cv
                s_roll[step] = s_cur
            lin_preds.append(state_mean_offset[None, :] + s_roll @ state_loading.T)
        k_lin = d_state * (d_state + n_controls + 1)
        r2_linear, bic_linear = _rollout_r2_and_bic(lin_preds, k_lin)

        th_tr, dz_tr, _, z_sc_tr, g_sc_tr = _prepare_weak_system(
            z_tr, u_tr, t_tr, dt, tr_slices, poly_degree, include_trig, n_subwindows, state_names, control_names
        )
        if sindy_threshold is not None:
            cands = [float(sindy_threshold)]
        elif stlsq_thresholds is not None:
            cands = [float(x) for x in stlsq_thresholds]
        else:
            _, xi_ols_norm = stlsq_solve(th_tr, dz_tr, threshold=0.0, alpha_ridge=sindy_alpha)
            mags = np.sort(np.abs(xi_ols_norm).ravel())
            pos_mags = mags[mags > 1e-8]
            if len(pos_mags) <= 20:
                midpoints = 0.5 * (pos_mags[:-1] + pos_mags[1:]) if len(pos_mags) >= 2 else pos_mags
                cands = [0.0, *[float(x) for x in midpoints]]
            else:
                qs = np.linspace(0.05, 0.90, 18)
                cands = [0.0, *[float(x) for x in np.quantile(pos_mags, qs)]]
        best_thresh = float(cands[0])

        def _eval_cand(th_val: float) -> tuple[float, float, int, bool]:
            xi_t, _ = stlsq_solve(th_tr, dz_tr, threshold=th_val, alpha_ridge=sindy_alpha)
            n_act = int(np.sum(np.abs(xi_t) > 0.0))
            xi_phys_c = xi_t * (z_sc_tr[None, :] / (dt * g_sc_tr[:, None]))
            preds_c: list[np.ndarray] = []
            div_c = False
            for z_va, t_va, u_va in val_tasks:
                pred_v, div = rk4_rollout(
                    cpu_b, z_va[0], t_va, xi_phys_c, poly_degree, u_va, state_bound_radius, include_trig=include_trig
                )
                if div:
                    div_c = True
                preds_c.append(pred_v)
            r2_c, bic_c = _rollout_r2_and_bic(preds_c, n_act)
            return r2_c, bic_c, n_act, div_c

        seen_supports: set[bytes] = set()
        for th in cands:
            xi_tilde, _ = stlsq_solve(th_tr, dz_tr, threshold=th, alpha_ridge=sindy_alpha)
            supp_key = (np.abs(xi_tilde) > 0.0).tobytes()
            if supp_key in seen_supports and len(cands) > 1:
                continue
            seen_supports.add(supp_key)
            if int(np.sum(np.abs(xi_tilde) > 0.0)) == 0 and len(cands) > 1:
                continue
            r2_c, bic_c, _, any_div = _eval_cand(th)
            if any_div and len(cands) > 1:
                continue
            if bic_c < bic_sindy:
                bic_sindy = bic_c
                r2_sindy = r2_c
                best_thresh = th
                best_diverged = any_div

        if not np.isfinite(bic_sindy):
            r2_sindy, bic_sindy, _, best_diverged = _eval_cand(best_thresh)
    else:
        th_full, dz_full, _, _, _ = _prepare_weak_system(
            z_smooth, u_arr, t_arr, dt, run_slices, poly_degree, include_trig, n_subwindows, state_names, control_names
        )
        if sindy_threshold is not None:
            cands_in = [float(sindy_threshold)]
        elif stlsq_thresholds is not None:
            cands_in = [float(x) for x in stlsq_thresholds]
        else:
            _, xi_ols_norm = stlsq_solve(th_full, dz_full, threshold=0.0, alpha_ridge=sindy_alpha)
            pos_mags = np.sort(np.abs(xi_ols_norm).ravel())
            pos_mags = pos_mags[pos_mags > 1e-8]
            cands_in = [0.0, *[float(x) for x in pos_mags[:16]]]
        best_thresh = float(cands_in[0])
        n_w = th_full.shape[0]
        tot_sq_w = float(np.sum((dz_full - np.mean(dz_full, axis=0)[None, :]) ** 2))

        xi_lin_w, _ = stlsq_solve(th_full[:, :n_lin_rows], dz_full, threshold=0.0, alpha_ridge=sindy_alpha, n_rounds=1)
        res_lin_w = dz_full - th_full[:, :n_lin_rows] @ xi_lin_w
        mse_lin_w = np.maximum(1e-24, np.mean(res_lin_w * res_lin_w, axis=0))
        bic_linear = float(n_w) * float(np.sum(np.log(mse_lin_w))) + float(n_lin_rows * d_state) * math.log(
            max(2.0, float(n_w * d_state))
        )
        r2_linear = 1.0 - float(np.sum(res_lin_w * res_lin_w)) / max(1e-24, tot_sq_w)

        for th in cands_in:
            xi_t, _ = stlsq_solve(th_full, dz_full, threshold=th, alpha_ridge=sindy_alpha)
            res_w = dz_full - th_full @ xi_t
            mse_w = np.maximum(1e-24, np.mean(res_w * res_w, axis=0))
            k_act = int(np.sum(np.abs(xi_t) > 0.0))
            bic_in = float(n_w) * float(np.sum(np.log(mse_w))) + float(k_act) * math.log(
                max(2.0, float(n_w * d_state))
            )
            if bic_in < bic_sindy:
                bic_sindy = bic_in
                r2_sindy = 1.0 - float(np.sum(res_w * res_w)) / max(1e-24, tot_sq_w)
                best_thresh = th

    th_all, dz_all, terms, z_sc_all, g_sc_all = _prepare_weak_system(
        z_smooth, u_arr, t_arr, dt, run_slices, poly_degree, include_trig, n_subwindows, state_names, control_names
    )
    xi_tilde_full, _ = stlsq_solve(th_all, dz_all, threshold=best_thresh, alpha_ridge=sindy_alpha)
    xi_full = xi_tilde_full * (z_sc_all[None, :] / (dt * g_sc_all[:, None]))

    innovs: list[np.ndarray] = []
    for ix in run_slices:
        for i in range(len(ix) - 1):
            t_pair = t_arr[ix[i : i + 2]]
            dt_i = float(t_pair[1] - t_pair[0])
            if dt_i <= 1e-12:
                continue
            u_i = u_arr[ix[i : i + 1]] if u_arr is not None else None
            z_next_hat, _ = rk4_rollout(
                cpu_b, z_smooth[ix[i]], t_pair, xi_full, poly_degree, u_i, state_bound_radius, include_trig=include_trig
            )
            innovs.append((z_smooth[ix[i + 1]] - z_next_hat[0]) / math.sqrt(dt_i))
    dt_safe = max(1e-12, float(dt))
    if innovs:
        inn_mat = np.vstack(innovs)
        q_rate = (inn_mat.T @ inn_mat) / float(len(innovs))
        q_floor = np.maximum(1e-18, (z_sc_all * z_sc_all) * 1e-8 / dt_safe)
        q_rate = 0.5 * (q_rate + q_rate.T) + np.diag(q_floor)
    else:
        q_rate = np.diag(np.maximum(1e-18, (z_sc_all * z_sc_all) * 1e-3 / dt_safe))

    rollout_r2 = {"linear": r2_linear, "sindy": r2_sindy}
    rollout_bic = {"linear": bic_linear, "sindy": bic_sindy}
    if mode == "sindy":
        selected_mode = "sindy"
    elif (not best_diverged) and np.isfinite(bic_sindy) and np.isfinite(bic_linear) and (bic_sindy < bic_linear):
        selected_mode = "sindy"
    else:
        selected_mode = "linear"

    return selected_mode, xi_full, terms, best_thresh, q_rate, rollout_r2, rollout_bic


def compute_coupling_matrix(
    z_smooth: np.ndarray,
    state_loading: np.ndarray,
    f_mat: np.ndarray,
    state_inv: np.ndarray,
    selected_mode: str,
    sindy_xi: Optional[np.ndarray],
    poly_degree: int,
    include_trig: bool,
    n_controls: int,
    state_names: Sequence[str],
    control_names: Sequence[str],
    u_arr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute `(D, D)` standardized directed Jacobian coupling matrix `coup[src, dst]`."""
    d = z_smooth.shape[1]
    std_z = np.maximum(1e-15, np.std(z_smooth, axis=0))
    if selected_mode == "sindy" and sindy_xi is not None:
        cpu_b = NumPyBackend(dtype=np.float64)
        eps = 1e-6 * std_z
        u_eval = (
            u_arr
            if (u_arr is not None and n_controls > 0)
            else (np.zeros((len(z_smooth), n_controls), dtype=np.float64) if n_controls > 0 else None)
        )
        ones_z = np.ones(d, dtype=np.float64)
        ones_u = np.ones(n_controls, dtype=np.float64)
        rates0 = eval_sindy_rhs(cpu_b, z_smooth, u_eval, sindy_xi, poly_degree, include_trig=include_trig)
        std_rate = np.maximum(1e-15, np.std(rates0, axis=0))
        coup = np.zeros((d, d), dtype=np.float64)
        for src in range(d):
            zp = z_smooth.copy()
            zm = z_smooth.copy()
            zp[:, src] += eps[src]
            zm[:, src] -= eps[src]
            phi_p, _, _ = build_sindy_library(
                zp, u_eval, poly_degree, state_names, control_names, ones_z, ones_u, include_trig=include_trig
            )
            phi_m, _, _ = build_sindy_library(
                zm, u_eval, poly_degree, state_names, control_names, ones_z, ones_u, include_trig=include_trig
            )
            dep_terms = np.any(phi_p != phi_m, axis=0)
            jac_src = ((phi_p - phi_m) @ sindy_xi) / (2.0 * eps[src])
            raw_c = np.sqrt(np.mean(jac_src * jac_src, axis=0)) * (std_z[src] / std_rate)
            active_dst = np.any((np.abs(sindy_xi) > 0.0) & dep_terms[:, None], axis=0)
            coup[src, :] = np.where(active_dst, raw_c, 0.0)
        return coup

    f_z = state_loading @ f_mat @ state_inv
    return np.abs(f_z.T) * (std_z[:, None] / std_z[None, :])
