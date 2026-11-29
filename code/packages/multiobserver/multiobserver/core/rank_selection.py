"""Automatic cross-observer latent rank selection (`k=None` -> held-out Leave-One-Observer-Out R^2)
and closed-form Bayesian Errors-in-Variables (EIV) linear readout fitting.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..backend.base import ArrayBackend
from ..units import LazyMatrix2D, compute_internal_mean_and_scale, slice_rows_2d
from .compression import MaxDimSpec, fit_panel_view_compressors
from .fit_hier import fit_two_level_mpcca_core
from .fit_lazy import fit_single_level_from_ops, fit_two_level_from_ops, infer_and_ood_lazy
from .fit_single import fit_mpcca_core
from .infer_hier import infer_two_level
from .infer_single import infer_single_level
from .lazy_ops import LazyViewOp


def fit_eiv_linear_readout(
    B: ArrayBackend,
    s_hat: Any,
    cov_s: Any,
    y_int: Any,
) -> tuple[Any, Any, Any]:
    """Closed-form Bayesian Errors-in-Variables (EIV) readout `y = C @ s + mu_y + eps_y`."""
    n_rows = float(s_hat.shape[0])
    s_bar = B.mean(s_hat, axis=0)
    if isinstance(y_int, LazyViewOp):
        y_bar = y_int.mean
    else:
        y_bar = B.mean(y_int, axis=0)
    ds = s_hat - s_bar[None, :]
    cov_mean = cov_s if cov_s.ndim == 2 else B.mean(cov_s, axis=0)
    cov_mean = 0.5 * (cov_mean + cov_mean.T)
    s_ss = (ds.T @ ds) / n_rows + cov_mean
    vals, vecs = B.eigh(0.5 * (s_ss + s_ss.T))
    floor = max(1e-12, B.scalar(B.amax(vals)) * 1e-12)
    inv_vals = B.where(vals > floor, 1.0 / vals, 0.0)
    s_ss_inv = (vecs * inv_vals[None, :]) @ vecs.T
    if isinstance(y_int, LazyViewOp):
        dy_t_ds = y_int.raw_rmv(ds)
        c_mat = (dy_t_ds / n_rows) @ s_ss_inv
        mu_y = y_bar - c_mat @ s_bar
        psi_y = B.ones(y_int.d_cols)
        return mu_y, c_mat, psi_y
    dy = y_int - y_bar[None, :]
    c_mat = ((dy.T @ ds) / n_rows) @ s_ss_inv
    mu_y = y_bar - c_mat @ s_bar
    d_out = int(y_int.shape[1])
    chunk_c = 2048
    if d_out <= chunk_c:
        resid = y_int - (s_hat @ c_mat.T + mu_y[None, :])
        mse_y = B.mean(resid * resid, axis=0)
    else:
        mse_parts: list[Any] = []
        for j0 in range(0, d_out, chunk_c):
            j1 = min(d_out, j0 + chunk_c)
            r_blk = y_int[:, j0:j1] - (s_hat @ c_mat[j0:j1].T + mu_y[None, j0:j1])
            mse_parts.append(B.mean(r_blk * r_blk, axis=0))
        mse_y = B.cat(mse_parts, axis=0)
    lat_var = B.sum((c_mat @ cov_mean) * c_mat, axis=1)
    psi_y = B.clip(mse_y + lat_var, min_val=1e-12)
    return mu_y, c_mat, psi_y


def _lazy_va_r2(B: ArrayBackend, va_op: LazyViewOp, tr_op: LazyViewOp, s_va: Any, c_mat: Any, mu_pred: Any) -> float:
    """Exact validation `R^2` on `va_op` without allocating `(N_va, D)`."""
    act = tr_op.active
    if not B.any(act):
        return 0.0
    inv_sc = B.where(act, 1.0 / tr_op.scale, 0.0)
    inv_sq = inv_sc * inv_sc
    n_va = float(va_op.n_rows)
    tot_sq = B.scalar(B.sum(va_op.centered_col_sq * (va_op.scale * va_op.scale) * inv_sq))
    if tot_sq <= 1e-12:
        return 0.0
    # Need err = (X_va - (s_va @ C^T + mu_pred)) * inv_sc, tot = (X_va - mu_tr) * inv_sc
    # Wait: va_op was constructed with fixed_mean = tr_op.mean and scale = va_op.scale!
    # Recompute exact tot_sq and err_sq against tr_op.mean and inv_sc directly:
    x2_w = B.scalar(B.sum(va_op.raw_sq_mv_1d(inv_sq)))
    x_sum_w = va_op.raw_col_sum * inv_sq
    mu_tr = tr_op.mean
    tot_exact = max(1e-12, x2_w - 2.0 * B.scalar(B.sum(x_sum_w * mu_tr)) + n_va * B.scalar(B.sum((mu_tr * mu_tr) * inv_sq)))

    cw = c_mat * inv_sc[:, None]
    xw_c = va_op.raw_mv(c_mat * inv_sq[:, None])  # (N_va, K)
    s_gram = s_va.T @ s_va
    s_sum = B.sum(s_va, axis=0)
    err_sq = (
        x2_w
        - 2.0 * B.scalar(B.sum(xw_c * s_va))
        - 2.0 * B.scalar(B.sum(x_sum_w * mu_pred))
        + B.scalar(B.sum((cw @ s_gram) * cw))
        + 2.0 * B.scalar(B.sum((mu_pred * inv_sq) * (c_mat @ s_sum)))
        + n_va * B.scalar(B.sum((mu_pred * mu_pred) * inv_sq))
    )
    return round(1.0 - max(0.0, err_sq) / tot_exact, 6)


def select_k_loo_r2(
    B: ArrayBackend,
    mats_int: list[Any],
    pairs_list: list[tuple[tuple[int, int], ...]],
    clean_groups: Optional[list[object]],
    reg: float,
    k_candidates: Optional[Sequence[int]],
    target_idx: Optional[int],
    max_dim: MaxDimSpec,
    same_unit_flags: Optional[Sequence[bool]] = None,
    scale_policies: Optional[Sequence[str]] = None,
) -> tuple[int, dict[int, float]]:
    """Select latent rank `k` maximizing held-out Leave-One-Observer-Out (or target EIV) R^2."""
    n_observers = len(mats_int)
    n_rows = int(mats_int[0].shape[0])
    su_flags = list(same_unit_flags) if same_unit_flags is not None else [False] * n_observers
    sp_list = (
        list(scale_policies)
        if scale_policies is not None
        else [("isotropic" if f else "per_channel") for f in su_flags]
    )
    rng_split = np.random.default_rng(0)

    if clean_groups is not None:
        g_tmp = B.group_index(clean_groups, n_rows)
        if g_tmp.n_groups >= 4:
            g_perm = rng_split.permutation(g_tmp.n_groups)
            half_g = g_tmp.n_groups // 2
            tr_np = np.concatenate([g_tmp.host_lists[int(i)] for i in g_perm[:half_g]])
            va_np = np.concatenate([g_tmp.host_lists[int(i)] for i in g_perm[half_g:]])
            g_tr = B.group_index([clean_groups[int(i)] for i in tr_np], len(tr_np))
            g_va = B.group_index([clean_groups[int(i)] for i in va_np], len(va_np))
        else:
            perm = rng_split.permutation(n_rows)
            tr_np, va_np = perm[: n_rows // 2], perm[n_rows // 2 :]
            g_tr, g_va = None, None
    else:
        perm = rng_split.permutation(n_rows)
        tr_np, va_np = perm[: n_rows // 2], perm[n_rows // 2 :]
        g_tr, g_va = None, None

    tr_idx = B.as_int(tr_np)
    va_idx = B.as_int(va_np)
    n_tr = len(tr_np)
    use_hier = g_tr is not None and g_va is not None and g_tr.n_groups >= 2 and n_tr > g_tr.n_groups
    n_dof_tr = (n_tr - g_tr.n_groups) if (use_hier and g_tr is not None) else (n_tr - 1)
    n_eff_tr = max(2, n_dof_tr)

    tr_sub_raw = [slice_rows_2d(B, m, tr_np, tr_idx) for m in mats_int]
    va_sub_raw = [slice_rows_2d(B, m, va_np, va_idx) for m in mats_int]
    any_nan = any(
        (m.has_nan if isinstance(m, LazyMatrix2D) else (not B.all(B.isfinite(m))))
        for m in mats_int
    )
    use_lazy_uncompressed = (max_dim is None) and (not any_nan) and any(isinstance(m, LazyMatrix2D) for m in tr_sub_raw)

    if use_lazy_uncompressed:
        d_dims = [int(m.shape[1]) for m in tr_sub_raw]
    else:
        min_k_req = max(k_candidates) if k_candidates else None
        vcs = fit_panel_view_compressors(B, tr_sub_raw, pairs_list, n_eff_tr, max_dim, target_idx, min_k=min_k_req)
        tr_mats, va_mats, cv_pairs, cv_sp = [], [], [], []
        for tr_r, va_r, pairs, vc, sp_m in zip(tr_sub_raw, va_sub_raw, pairs_list, vcs, sp_list):
            if vc is not None:
                tr_mats.append(vc.encode(B, tr_r))
                va_mats.append(vc.encode(B, va_r))
                cv_pairs.append(())
                cv_sp.append("per_channel")
            else:
                tr_mats.append(tr_r.to_dense_backend(B) if isinstance(tr_r, LazyMatrix2D) else tr_r)
                va_mats.append(va_r.to_dense_backend(B) if isinstance(va_r, LazyMatrix2D) else va_r)
                cv_pairs.append(pairs)
                cv_sp.append(sp_m)
        d_dims = [int(m.shape[1]) for m in tr_mats]

    in_dims = [d_dims[i] for i in range(n_observers) if i != target_idx] if target_idx is not None else d_dims
    k_ident = (sum(in_dims) - max(in_dims)) if len(in_dims) >= 2 else sum(d_dims)
    k_max = max(1, min(k_ident, sum(d_dims) - max(d_dims), max(1, n_dof_tr // 2)))
    if k_candidates is not None:
        cands = sorted({int(kc) for kc in k_candidates if 1 <= int(kc) <= k_max})
        if not cands:
            raise ValueError(f"No valid candidate `k` in [1, {k_max}] from `k_candidates={k_candidates!r}`.")
    elif k_max <= 16:
        cands = list(range(1, k_max + 1))
    else:
        grid = list(range(1, 9))
        step_k = 8
        while step_k < k_max:
            mid_step = (3 * step_k) // 2
            if mid_step <= k_max:
                grid.append(mid_step)
            dbl_step = 2 * step_k
            if dbl_step <= k_max:
                grid.append(dbl_step)
            step_k = dbl_step
        if grid[-1] != k_max:
            grid.append(k_max)
        cands = sorted(set(grid))

    def _dof_adj(k_c: int, r2_val: float) -> float:
        return round(1.0 - (1.0 - r2_val) * (float(n_dof_tr) / float(max(1, n_dof_tr - k_c))), 6)

    if use_lazy_uncompressed:
        tr_ops, va_ops = [], []
        for tr_r, va_r, pairs, sp_m in zip(tr_sub_raw, va_sub_raw, pairs_list, sp_list):
            tr_ops.append(LazyViewOp(B, tr_r, pairs, scale_policy=sp_m, g_idx=(g_tr if use_hier else None), need_transpose=True))
            va_ops.append(LazyViewOp(B, va_r, pairs, scale_policy=sp_m, g_idx=(g_va if use_hier else None), need_transpose=False))

        def _eval_k_lazy(k_c: int) -> float:
            if use_hier and g_tr is not None and g_va is not None:
                means, a_l, pw, pb, sb, _ = fit_two_level_from_ops(
                    B, tr_ops, g_tr, k_c, n_iter=18, reg=reg, release_transpose=False
                )
            else:
                means, a_l, pw = fit_single_level_from_ops(
                    B, tr_ops, k_c, n_iter=18, reg=reg, release_transpose=False
                )
                pb, sb = None, None

            if target_idx is not None:
                obs_tr = {m_i: tr_ops[m_i] for m_i in range(n_observers) if m_i != target_idx}
                obs_va = {m_i: va_ops[m_i] for m_i in range(n_observers) if m_i != target_idx}
                s_tr, cov_tr, _, _ = infer_and_ood_lazy(B, obs_tr, means, a_l, pw, pb, sb, g_tr if use_hier else None, ood_scale=False)
                s_va, _, _, _ = infer_and_ood_lazy(B, obs_va, means, a_l, pw, pb, sb, g_va if use_hier else None, ood_scale=False)
                mu_y, c_y, _ = fit_eiv_linear_readout(B, s_tr, cov_tr, tr_ops[target_idx])
                raw_r2 = _lazy_va_r2(B, va_ops[target_idx], tr_ops[target_idx], s_va, c_y, mu_y)
                if k_c >= 64:
                    B.empty_cache()
                return _dof_adj(k_c, raw_r2)

            r2_sum = 0.0
            for t_i in range(n_observers):
                obs_va = {m_i: va_ops[m_i] for m_i in range(n_observers) if m_i != t_i}
                s_hat, _, _, _ = infer_and_ood_lazy(B, obs_va, means, a_l, pw, pb, sb, g_va if use_hier else None, ood_scale=False)
                r2_sum += _lazy_va_r2(B, va_ops[t_i], tr_ops[t_i], s_hat, a_l[t_i], means[t_i])
            if k_c >= 64:
                B.empty_cache()
            return _dof_adj(k_c, round(r2_sum / float(n_observers), 6))

        try:
            scores_l: dict[int, float] = {}
            best_sc = -math.inf
            dec_l = 0
            for k_c in cands:
                val = _eval_k_lazy(k_c)
                scores_l[k_c] = val
                if val > best_sc:
                    best_sc = val
                    dec_l = 0
                elif k_candidates is None and k_c > 12:
                    dec_l += 1
                    if dec_l >= 2:
                        break
            if k_candidates is None and k_max > 16:
                ek = sorted(scores_l.keys())
                bi = ek.index(max(ek, key=lambda kc: scores_l[kc]))
                lo_k, hi_k = ek[max(0, bi - 1)], ek[min(len(ek) - 1, bi + 1)]
                for mid_k in {(lo_k + ek[bi]) // 2, (ek[bi] + hi_k) // 2}:
                    if 1 <= mid_k <= k_max and mid_k not in scores_l:
                        scores_l[mid_k] = _eval_k_lazy(mid_k)
        finally:
            for op in (*tr_ops, *va_ops):
                op.release_all()
            B.empty_cache()

        scores_l = dict(sorted(scores_l.items()))
        return max(scores_l, key=lambda kc: scores_l[kc]), scores_l

    mu_tr_l, sc_tr_l, act_tr_l = [], [], []
    for m_tr, pairs, sp_m in zip(tr_mats, cv_pairs, cv_sp):
        mu, sc, act = compute_internal_mean_and_scale(B, m_tr, pairs, scale_policy=sp_m)
        mu_tr_l.append(mu)
        sc_tr_l.append(sc)
        act_tr_l.append(act)

    def _eval_k(k_c: int) -> float:
        if use_hier and g_tr is not None and g_va is not None:
            means, a_l, pw, pb, sb, _ = fit_two_level_mpcca_core(
                B, tr_mats, cv_pairs, g_tr, k_c, n_iter=25, reg=reg, scale_policies=cv_sp
            )
        else:
            means, a_l, pw = fit_mpcca_core(B, tr_mats, cv_pairs, k_c, n_iter=25, reg=reg, scale_policies=cv_sp)
            pb, sb = None, None

        if target_idx is not None:
            obs_tr = {m_i: tr_mats[m_i] - means[m_i][None, :] for m_i in range(n_observers) if m_i != target_idx}
            obs_va = {m_i: va_mats[m_i] - means[m_i][None, :] for m_i in range(n_observers) if m_i != target_idx}
            if use_hier and pb is not None and sb is not None and g_tr is not None and g_va is not None:
                s_tr, cov_tr, _, _, _, _ = infer_two_level(B, obs_tr, g_tr, a_l, pw, pb, sb, None)
                s_va, _, _, _, _, _ = infer_two_level(B, obs_va, g_va, a_l, pw, pb, sb, None)
            else:
                eye_c = B.eye(k_c)
                s_tr, cov_tr, _, _, _ = infer_single_level(B, obs_tr, a_l, pw, eye_c, None)
                s_va, _, _, _, _ = infer_single_level(B, obs_va, a_l, pw, eye_c, None)
            mu_y, c_y, _ = fit_eiv_linear_readout(B, s_tr, cov_tr, tr_mats[target_idx])
            pred_t = s_va @ c_y.T + mu_y[None, :]
            act = act_tr_l[target_idx]
            sc = sc_tr_l[target_idx][act]
            va_sub = va_mats[target_idx][:, act]
            fin_va = B.isfinite(va_sub)
            if not B.any(fin_va):
                return 0.0
            err = B.where(fin_va, (va_sub - pred_t[:, act]) / sc[None, :], 0.0)
            tot = B.where(fin_va, (va_sub - mu_tr_l[target_idx][act][None, :]) / sc[None, :], 0.0)
            return _dof_adj(k_c, round(1.0 - B.scalar(B.sum(err * err)) / max(1e-12, B.scalar(B.sum(tot * tot))), 6))

        r2_sum = 0.0
        eye_c = B.eye(k_c)
        for t_i in range(n_observers):
            obs_va = {m_i: va_mats[m_i] - means[m_i][None, :] for m_i in range(n_observers) if m_i != t_i}
            if use_hier and pb is not None and sb is not None and g_va is not None:
                s_hat, _, _, _, _, _ = infer_two_level(B, obs_va, g_va, a_l, pw, pb, sb, None)
            else:
                s_hat, _, _, _, _ = infer_single_level(B, obs_va, a_l, pw, eye_c, None)
            pred_t = s_hat @ a_l[t_i].T + means[t_i][None, :]
            act = act_tr_l[t_i]
            sc = sc_tr_l[t_i][act]
            va_sub = va_mats[t_i][:, act]
            fin_va = B.isfinite(va_sub)
            if B.any(fin_va):
                err = B.where(fin_va, (va_sub - pred_t[:, act]) / sc[None, :], 0.0)
                tot = B.where(fin_va, (va_sub - mu_tr_l[t_i][act][None, :]) / sc[None, :], 0.0)
                r2_sum += 1.0 - B.scalar(B.sum(err * err)) / max(1e-12, B.scalar(B.sum(tot * tot)))
        return _dof_adj(k_c, round(r2_sum / float(n_observers), 6))

    scores: dict[int, float] = {}
    best_score = -math.inf
    declines = 0
    for k_c in cands:
        val = _eval_k(k_c)
        scores[k_c] = val
        if val > best_score:
            best_score = val
            declines = 0
        elif k_candidates is None and k_c > 12:
            declines += 1
            if declines >= 2:
                break

    if k_candidates is None and k_max > 16:
        eval_keys = sorted(scores.keys())
        best_i = eval_keys.index(max(eval_keys, key=lambda kc: scores[kc]))
        lo_k = eval_keys[max(0, best_i - 1)]
        hi_k = eval_keys[min(len(eval_keys) - 1, best_i + 1)]
        for mid_k in {(lo_k + eval_keys[best_i]) // 2, (eval_keys[best_i] + hi_k) // 2}:
            if 1 <= mid_k <= k_max and mid_k not in scores:
                scores[mid_k] = _eval_k(mid_k)

    scores = dict(sorted(scores.items()))
    return max(scores, key=lambda kc: scores[kc]), scores
