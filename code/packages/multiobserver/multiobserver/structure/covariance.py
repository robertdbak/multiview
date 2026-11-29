"""Backend-agnostic Berkson projection, Three-Cornered Hat EIV covariance, and CPDAG orientation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np

from ..backend import ArrayBackend, GroupIndex
from ..core import MultiObserverCalculus
from ..core.infer_hier import infer_two_level
from ..units import encode_observer_matrix
from .causal import (
    apply_meek_rules,
    cochran_invariance_z,
    lingam_wald_z,
    pc_stable_conservative,
    try_orient,
)
from .glasso import (
    graphical_lasso_corr,
    norm_ppf,
    partial_corr_subset,
    select_glasso_ebic,
)

if TYPE_CHECKING:
    from .estimator import MultiObserverStructure


def within_group_posterior_cov(
    B: ArrayBackend,
    calc: MultiObserverCalculus,
    in_views: dict[str, Any],
    g_idx: Optional[GroupIndex],
    exclude: Optional[str],
) -> np.ndarray:
    """Analytical within-group latent posterior covariance `Cov(s | views_{-exclude})`."""
    sub_has_nan = any(not B.all(B.isfinite(v)) for n, v in in_views.items() if n != exclude)
    if (
        g_idx is not None
        and calc._psi_B_b is not None
        and calc._Sigma_B_b is not None
        and (sub_has_nan or calc.student_t_df is not None)
    ):
        obs_centered: dict[int, Any] = {}
        for m_i, m_n in enumerate(calc.observer_names_):
            if m_n == exclude:
                continue
            mat_int, _ = encode_observer_matrix(B, in_views[m_n], calc.units_[m_n])
            vc = calc._compressors_b[m_i] if m_i < len(calc._compressors_b) else None
            if vc is not None:
                mat_int = vc.encode(B, mat_int)
            obs_centered[m_i] = mat_int - calc._means_b[m_i][None, :]
        _, _, _, _, _, cov_w_raw = infer_two_level(
            B, obs_centered, g_idx, calc._A_b, calc._psi_W_b, calc._psi_B_b, calc._Sigma_B_b, calc.student_t_df
        )
        if cov_w_raw.ndim == 2:
            cw = np.asarray(B.to_numpy(cov_w_raw), dtype=np.float64)
            return 0.5 * (cw + cw.T)
        cnt_r = g_idx.counts[g_idx.codes]
        w_r = B.where(cnt_r >= 2.0, (cnt_r - 1.0) / B.clip(cnt_r, min_val=1.0), 0.0)
        dof = max(1.0, B.scalar(B.sum(B.clip(g_idx.counts - 1.0, min_val=0.0))))
        cw = np.asarray(B.to_numpy(B.sum(cov_w_raw * w_r[:, None, None], axis=0) / dof), dtype=np.float64)
        return 0.5 * (cw + cw.T)

    j_w = np.zeros((calc.k_, calc.k_), dtype=np.float64)
    for m_i, m_n in enumerate(calc.observer_names_):
        if m_n == exclude:
            continue
        pinv_m = np.where(np.isfinite(calc.psi_W_[m_i]) & (calc.psi_W_[m_i] > 0.0), 1.0 / calc.psi_W_[m_i], 0.0)
        j_w += (calc.A_[m_i] * pinv_m[:, None]).T @ calc.A_[m_i]
    cov_w = np.linalg.inv(np.eye(calc.k_, dtype=np.float64) + j_w)
    return 0.5 * (cov_w + cov_w.T)


def berkson_loading(
    B: ArrayBackend,
    x_targ: Any,
    s_hat: Any,
    g_idx: Optional[GroupIndex],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Berkson orthogonal projection `A_z = Cov(x_targ, s_hat) Cov(s_hat)^+` on `ArrayBackend`."""
    n = int(x_targ.shape[0])
    if g_idx is not None:
        row_mult = (g_idx.counts >= 2.0)[g_idx.codes][:, None]
        ds = B.where(row_mult, g_idx.center_within(s_hat)[0], 0.0)
        dx = B.where(row_mult, g_idx.center_within(x_targ)[0], 0.0)
        dof = max(1.0, B.scalar(B.sum(B.clip(g_idx.counts - 1.0, min_val=0.0))))
        cov_sh = (ds.T @ ds) / dof
        cov_xs = (dx.T @ ds) / dof
    else:
        ds = s_hat - B.mean(s_hat, axis=0, keepdims=True)
        dx = x_targ - B.mean(x_targ, axis=0, keepdims=True)
        denom = float(max(1, n - 1))
        cov_sh = (ds.T @ ds) / denom
        cov_xs = (dx.T @ ds) / denom

    vals, vecs = B.eigh(0.5 * (cov_sh + cov_sh.T))
    tol = max(1e-12, B.scalar(B.amax(vals)) * 1e-10)
    inv_cov_sh = (vecs * B.where(vals > tol, 1.0 / vals, 0.0)[None, :]) @ vecs.T
    a_z_b = cov_xs @ inv_cov_sh
    mu_z_b = B.mean(x_targ, axis=0) - a_z_b @ B.mean(s_hat, axis=0)
    return np.asarray(B.to_numpy(mu_z_b), dtype=np.float64), np.asarray(B.to_numpy(a_z_b), dtype=np.float64)


def fit_clean_moments_and_graph(
    est: "MultiObserverStructure",
    B: ArrayBackend,
    calc: MultiObserverCalculus,
    in_views: dict[str, Any],
    mats_v_b: list[Any],
    s_hat_b: Any,
    cov_post_global: np.ndarray,
    cov_w_post: np.ndarray,
    g_idx: Optional[GroupIndex],
    clean_groups: Optional[list[object]],
    has_multirow_groups: bool,
    is_homogeneous_panel: bool,
    any_nan_v: bool,
    eff_ref: Optional[str],
    known_roots: Optional[Sequence[str]],
    known_sinks: Optional[Sequence[str]],
) -> None:
    """Compute Three-Cornered Hat clean covariance, EBIC Graphical Lasso, PC-Stable, and orientations."""
    p = len(est.variable_names_)
    n_rows = int(s_hat_b.shape[0])
    mu_z = est.var_mean_
    a_z = est.var_loading_
    var_mean_b = B.asarray(mu_z)
    var_loading_b = B.asarray(a_z)
    g_lists = g_idx.host_lists if g_idx is not None else None
    raw_homog_ok = is_homogeneous_panel and len(mats_v_b) >= 2 and not any_nan_v and est.student_t_df is None

    def _project_clean_cov(s_cov_k: np.ndarray) -> np.ndarray:
        if is_homogeneous_panel and len(calc.A_) >= 2:
            m_cnt = len(calc.A_)
            acc = np.zeros((p, p), dtype=np.float64)
            n_pairs = 0
            for i_m in range(m_cnt):
                for j_m in range(i_m + 1, m_cnt):
                    c_ij = calc.A_[i_m] @ s_cov_k @ calc.A_[j_m].T
                    acc += 0.5 * (c_ij + c_ij.T)
                    n_pairs += 1
            return acc / float(max(1, n_pairs))
        c_raw = a_z @ s_cov_k @ a_z.T
        return 0.5 * (c_raw + c_raw.T)

    s_bar_b = B.mean(s_hat_b, axis=0)
    s_bar = np.asarray(B.to_numpy(s_bar_b), dtype=np.float64)
    group_sizes = np.empty(0, dtype=np.float64)
    if has_multirow_groups and g_idx is not None:
        row_mult = (g_idx.counts >= 2.0)[g_idx.codes][:, None]
        ds_w = B.where(row_mult, g_idx.center_within(s_hat_b)[0], 0.0)
        dof_acc = B.scalar(B.sum(B.clip(g_idx.counts - 1.0, min_val=0.0)))
        n_dof = max(4.0, dof_acc)
        s_shat_cov = np.asarray(B.to_numpy((ds_w.T @ ds_w) / max(1.0, dof_acc)), dtype=np.float64)
        s_ss_clean = s_shat_cov + cov_w_post
        group_sizes = np.asarray(B.to_numpy(g_idx.counts), dtype=np.float64)
    else:
        ds_b = s_hat_b - s_bar_b[None, :]
        n_dof = float(max(4, n_rows - 1))
        s_shat_cov = np.asarray(B.to_numpy((ds_b.T @ ds_b) / float(max(1, n_rows - 1))), dtype=np.float64)
        s_ss_clean = s_shat_cov + cov_post_global

    s_ss_clean = 0.5 * (s_ss_clean + s_ss_clean.T)
    dmats_b: list[Any] = []
    if raw_homog_ok:
        if has_multirow_groups and g_idx is not None:
            row_mult = (g_idx.counts >= 2.0)[g_idx.codes][:, None]
            dmats_b = [B.where(row_mult, g_idx.center_within(m_b)[0], 0.0) for m_b in mats_v_b]
        else:
            dmats_b = [m_b - B.mean(m_b, axis=0, keepdims=True) for m_b in mats_v_b]
        acc_cov_b = B.zeros((p, p))
        n_pairs = 0
        for i_m in range(len(dmats_b)):
            for j_m in range(i_m + 1, len(dmats_b)):
                c_ij_b = (dmats_b[i_m].T @ dmats_b[j_m]) / n_dof
                acc_cov_b = acc_cov_b + 0.5 * (c_ij_b + c_ij_b.T)
                n_pairs += 1
        clean_cov = np.asarray(B.to_numpy(acc_cov_b / float(max(1, n_pairs))), dtype=np.float64)
    else:
        clean_cov = _project_clean_cov(s_ss_clean)

    e_vals, e_vecs = np.linalg.eigh(clean_cov)
    floor = max(1e-12, float(np.max(e_vals)) * 1e-6)
    if float(np.min(e_vals)) < floor:
        clean_cov = (e_vecs * np.maximum(e_vals, floor)[None, :]) @ e_vecs.T
        clean_cov = 0.5 * (clean_cov + clean_cov.T)

    est.clean_mean_ = mu_z + s_bar @ a_z.T
    est.clean_cov_ = clean_cov
    std_z = np.sqrt(np.maximum(1e-12, np.diag(clean_cov)))
    clean_corr = clean_cov / (std_z[:, None] * std_z[None, :])
    np.fill_diagonal(clean_corr, 1.0)
    est.clean_corr_ = clean_corr

    if raw_homog_ok and len(dmats_b) >= 2:
        bar_dm_b = B.mean(B.stack(dmats_b, axis=0), axis=0)
        var_bar_b = B.sum(bar_dm_b * bar_dm_b, axis=0) / n_dof
        var_bar = np.asarray(B.to_numpy(var_bar_b), dtype=np.float64)
        est.reliabilities_ = np.clip(np.diag(clean_cov) / np.maximum(1e-12, var_bar), 1e-3, 1.0)
        z_std_w_b = bar_dm_b / B.clip(B.sqrt(var_bar_b), min_val=1e-12)[None, :]
    else:
        var_zhat = np.maximum(0.0, np.diag(_project_clean_cov(0.5 * (s_shat_cov + s_shat_cov.T))))
        est.reliabilities_ = np.clip(var_zhat / np.maximum(1e-12, np.diag(clean_cov)), 1e-3, 1.0)
        z_within_b = var_mean_b[None, :] + s_hat_b @ var_loading_b.T
        if has_multirow_groups and g_idx is not None:
            row_mult = (g_idx.counts >= 2.0)[g_idx.codes][:, None]
            z_within_b = B.where(row_mult, g_idx.center_within(z_within_b)[0], z_within_b)
        else:
            z_within_b = z_within_b - B.mean(z_within_b, axis=0, keepdims=True)
        z_std_w_b = z_within_b / B.clip(B.std(z_within_b, axis=0, ddof=0), min_val=1e-12)[None, :]

    kurt_scale = max(1.0, B.scalar(B.amax(B.mean(z_std_w_b ** 4, axis=0))) / 3.0)
    n_dof_eff = n_dof / kurt_scale
    n_eff_ebic = n_dof_eff * float(np.mean(est.reliabilities_) ** 2)

    if est.sparsity_alpha == "auto":
        alpha_sel, theta_std = select_glasso_ebic(clean_corr, n_eff_ebic, gamma=est.ebic_gamma)
    else:
        alpha_sel = float(est.sparsity_alpha)
        _, theta_std = graphical_lasso_corr(clean_corr, alpha_sel)
    est.sparsity_alpha_ = alpha_sel
    est.precision_ = theta_std / (std_z[:, None] * std_z[None, :])

    if est.mode == "glasso":
        d_th = np.sqrt(np.maximum(1e-12, np.diag(theta_std)))
        gl_pcorr = -theta_std / (d_th[:, None] * d_th[None, :])
        skel = np.abs(gl_pcorr) > 1e-5
        np.fill_diagonal(skel, False)
        v_structs: list[tuple[int, int, int]] = []
    else:
        skel, v_structs = pc_stable_conservative(
            clean_corr,
            n_dof_eff,
            est.reliabilities_,
            n_observers=len(calc.observer_names_),
            alpha=est.alpha,
            edge_threshold=est.edge_threshold,
            max_cond_size=est.max_cond_set,
        )
        if est.sparsity_alpha != "auto" and float(est.sparsity_alpha) > 0.0:
            d_th = np.sqrt(np.maximum(1e-12, np.diag(theta_std)))
            gl_pcorr = -theta_std / (d_th[:, None] * d_th[None, :])
            skel &= np.abs(gl_pcorr) > 1e-5
            np.fill_diagonal(skel, False)

    pcorr_mat = np.eye(p, dtype=np.float64)
    for i in range(p):
        for j in range(i + 1, p):
            if skel[i, j]:
                cond_set = tuple(sorted((set(np.where(skel[i])[0]) | set(np.where(skel[j])[0])) - {i, j}))
                pcorr_mat[i, j] = pcorr_mat[j, i] = partial_corr_subset(clean_corr, i, j, cond_set)
    est.partial_corr_ = pcorr_mat
    est.skeleton_ = skel

    adj = skel.astype(np.int8)
    sources_used: list[str] = []
    name_to_var = {n: i for i, n in enumerate(est.variable_names_)}
    if known_roots:
        did_root = False
        for r_name in known_roots:
            if r_name not in name_to_var:
                raise KeyError(f"Unknown variable {r_name!r} in `known_roots`.")
            did_root = any(try_orient(adj, name_to_var[r_name], j) for j in range(p)) or did_root
        if did_root:
            sources_used.append("known_roots")
    if known_sinks:
        did_sink = False
        for s_name in known_sinks:
            if s_name not in name_to_var:
                raise KeyError(f"Unknown variable {s_name!r} in `known_sinks`.")
            did_sink = any(try_orient(adj, i, name_to_var[s_name]) for i in range(p)) or did_sink
        if did_sink:
            sources_used.append("known_sinks")

    if est.mode not in ("none", "undirected", "glasso"):
        did_v = False
        for i, k_col, j in v_structs:
            o1, o2 = try_orient(adj, i, k_col), try_orient(adj, j, k_col)
            did_v = did_v or o1 or o2
        if did_v:
            sources_used.append("v_structures")
        apply_meek_rules(adj)

        allow_inv = est.mode in ("auto", "invariance", "do", "conditional")
        if allow_inv and bool(np.any((adj == 1) & (adj.T == 1))) and has_multirow_groups and g_lists is not None and len(group_sizes) >= 3:
            if raw_homog_ok:
                z_panels = [np.asarray(B.to_numpy(m_b), dtype=np.float64) for m_b in mats_v_b]
            else:
                z_panels = []
                eye_k_b = B.eye(calc.k_)
                for m_i, m_n in enumerate(calc.observer_names_):
                    if m_n == eff_ref:
                        continue
                    if B.all(B.isfinite(in_views[m_n])) and est.student_t_df is None:
                        arr_int, _ = encode_observer_matrix(B, in_views[m_n], calc.units_[m_n])
                        vc = calc._compressors_b[m_i] if m_i < len(calc._compressors_b) else None
                        arr_c = vc.encode(B, arr_int) if vc is not None else arr_int
                        a_m = calc._A_b[m_i]
                        pw_m = calc._psi_W_b[m_i]
                        pinv_m = B.where(B.isfinite(pw_m) & (pw_m > 0.0), 1.0 / pw_m, 0.0)
                        wa_m = a_m * pinv_m[:, None]
                        l_m = B.solve(a_m.T @ wa_m + 1e-6 * eye_k_b, wa_m.T)
                        s_m_b = (arr_c - calc._means_b[m_i][None, :]) @ l_m.T
                    else:
                        s_m_b, _, _, _, _, _ = calc._infer_backend(
                            B,
                            {m_n: in_views[m_n]},
                            groups=clean_groups,
                            ungrouped=(clean_groups is None),
                            ood_scale=False,
                            nan_policy=est.nan_policy,
                        )
                    zp_b = var_mean_b[None, :] + s_m_b @ var_loading_b.T
                    z_panels.append(np.asarray(B.to_numpy(zp_b), dtype=np.float64))
            z_crit_inv = (
                float(est.invariance_threshold)
                if est.invariance_threshold is not None
                else norm_ppf(1.0 - 0.25 * est.alpha)
            )
            inv_cands: list[tuple[float, int, int]] = []
            for u in range(p):
                for v in range(u + 1, p):
                    if adj[u, v] == 1 and adj[v, u] == 1:
                        zw, zb = cochran_invariance_z(u, v, z_panels, g_lists, clean_cov)
                        best_inv = zw if abs(zw) >= abs(zb) else zb
                        if best_inv > z_crit_inv:
                            inv_cands.append((best_inv, u, v))
                        elif best_inv < -z_crit_inv:
                            inv_cands.append((-best_inv, v, u))
            inv_cands.sort(reverse=True)
            did_inv = False
            for _zv, u, v in inv_cands:
                if try_orient(adj, u, v):
                    did_inv = True
                    apply_meek_rules(adj)
            if did_inv:
                sources_used.append("group_invariance")

        allow_lg = est.mode in ("auto", "lingam", "do", "conditional")
        if allow_lg and bool(np.any((adj == 1) & (adj.T == 1))):
            z_hat_w_b = var_mean_b[None, :] + s_hat_b @ var_loading_b.T
            if has_multirow_groups and g_idx is not None:
                row_mult = (g_idx.counts >= 2.0)[g_idx.codes][:, None]
                z_hat_w_b = B.where(row_mult, g_idx.center_within(z_hat_w_b)[0], z_hat_w_b)
            z_hat_within = np.asarray(B.to_numpy(z_hat_w_b), dtype=np.float64)
            z_crit_lg = (
                float(est.lingam_threshold)
                if est.lingam_threshold is not None
                else norm_ppf(1.0 - 0.25 * est.alpha)
            )
            lg_cands: list[tuple[float, int, int]] = []
            for u in range(p):
                for v in range(u + 1, p):
                    if adj[u, v] == 1 and adj[v, u] == 1:
                        z3, z4 = lingam_wald_z(z_hat_within, clean_corr, u, v)
                        best_z = z3 if abs(z3) >= abs(z4) else z4
                        if best_z > z_crit_lg:
                            lg_cands.append((best_z, u, v))
                        elif best_z < -z_crit_lg:
                            lg_cands.append((-best_z, v, u))
            lg_cands.sort(reverse=True)
            did_lg = False
            for _zl, u, v in lg_cands:
                if try_orient(adj, u, v):
                    did_lg = True
                    apply_meek_rules(adj)
            if did_lg:
                sources_used.append("lingam")

    est.adjacency_ = adj
    est.orientation_sources_ = tuple(sources_used)
