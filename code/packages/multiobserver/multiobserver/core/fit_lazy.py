"""Exact matrix-free Two-Level Laird-Ware EM, Single-Level EM-MPCCA, PoE Inference, and OOD scale.

Activated automatically when `max_dim=None` with `LazyMatrix2D` / sparse observers (finite, Gaussian),
avoiding any `(N, D)` dense allocation while matching dense EM & inference to machine precision.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ..backend.base import ArrayBackend, GroupIndex
from ..units import isotropize_pairs
from .lazy_ops import LazyViewOp


def _subspace_init_latent(
    B: ArrayBackend,
    ops: list[LazyViewOp],
    k: int,
    g_idx: Optional[GroupIndex] = None,
) -> Any:
    """Randomized subspace iteration (`4` power steps) initializing `z0` `(N, K)` in `O(nnz * K)`."""
    n_rows = ops[0].n_rows
    rng = np.random.default_rng(0)
    k_sub = min(k + 16, n_rows - 1)
    u_cur = B.asarray(rng.standard_normal((n_rows, k_sub)))
    if g_idx is not None:
        u_cur, _ = g_idx.center_within(u_cur)
    else:
        u_cur = u_cur - B.mean(u_cur, axis=0, keepdims=True)
    u_cur, _ = B.qr(u_cur)

    for _ in range(4):
        v_next = B.zeros((n_rows, k_sub))
        for op in ops:
            inv_d = 1.0 / float(max(1, op.d_cols))
            if g_idx is not None:
                v_next = v_next + op.dev_mv(op.dev_rmv(u_cur) * inv_d, g_idx)
            else:
                v_next = v_next + op.std_mv(op.std_rmv(u_cur) * inv_d)
        if g_idx is not None:
            v_next, _ = g_idx.center_within(v_next)
        else:
            v_next = v_next - B.mean(v_next, axis=0, keepdims=True)
        u_cur, _ = B.qr(v_next)

    z0 = B.zeros((n_rows, k))
    k_eff = min(k, int(u_cur.shape[1]))
    z0[:, :k_eff] = u_cur[:, :k_eff] * math.sqrt(float(max(1, n_rows)))
    return z0


def fit_two_level_from_ops(
    B: ArrayBackend,
    ops: list[LazyViewOp],
    g_idx: GroupIndex,
    k: int,
    *,
    n_iter: int = 40,
    reg: float = 1e-4,
    release_transpose: bool = True,
) -> tuple[list[Any], list[Any], list[Any], list[Any], Any, list[float]]:
    """Exact matrix-free Two-Level Laird-Ware EM over prebuilt `LazyViewOp`s."""
    n_rows = ops[0].n_rows
    n_groups = g_idx.n_groups
    n_dof = float(max(1, n_rows - n_groups))
    eye_k = B.eye(k)

    z0 = _subspace_init_latent(B, ops, k, g_idx=g_idx)
    z0_c, _ = g_idx.center_within(z0)
    z0_gram = z0_c.T @ z0_c
    z0_inv = B.inv(z0_gram + 1e-8 * eye_k)

    a_std: list[Any] = []
    psi_w_std: list[Any] = []
    for op in ops:
        assert op.within_dev_col_sq is not None
        xt_z0 = op.dev_rmv(z0_c)
        a0 = (xt_z0 @ z0_inv) * B.to_float(op.active)[:, None]
        rss0 = B.clip(
            op.within_dev_col_sq - 2.0 * B.sum(xt_z0 * a0, axis=1) + B.sum((a0 @ z0_gram) * a0, axis=1),
            min_val=0.0,
        )
        a_std.append(a0)
        psi_w_std.append(B.clip(isotropize_pairs(B, rss0 / n_dof, op.pairs), min_val=reg))

    for _ in range(n_iter):
        prec_w = B.clone(eye_k)
        rhs_w = B.zeros((n_rows, k))
        for op, a, pw in zip(ops, a_std, psi_w_std):
            wa = a / pw[:, None]
            prec_w = prec_w + a.T @ wa
            rhs_w = rhs_w + op.dev_mv(wa, g_idx)
        cov_w = B.inv(prec_w)
        ds_hat = rhs_w @ cov_w
        ds_c, _ = g_idx.center_within(ds_hat)
        ds_gram = ds_c.T @ ds_c
        ezz_w_inv = B.inv(ds_gram + n_dof * cov_w + eye_k * reg)
        for m, op in enumerate(ops):
            assert op.within_dev_col_sq is not None
            xt_ds = op.dev_rmv(ds_c)
            a_new = (xt_ds @ ezz_w_inv) * B.to_float(op.active)[:, None]
            rss = B.clip(
                op.within_dev_col_sq - 2.0 * B.sum(xt_ds * a_new, axis=1) + B.sum((a_new @ ds_gram) * a_new, axis=1),
                min_val=0.0,
            )
            pw_raw = (rss + n_dof * B.sum((a_new @ cov_w) * a_new, axis=1)) / n_dof
            a_std[m] = a_new
            psi_w_std[m] = B.clip(isotropize_pairs(B, pw_raw, op.pairs), min_val=reg)

    if release_transpose:
        for op in ops:
            op.release_transpose()

    info_w = B.zeros((k, k))
    for a, pw in zip(a_std, psi_w_std):
        info_w = info_w + a.T @ (a / pw[:, None])
    _, q_rot = B.eigh(0.5 * (info_w + info_w.T))
    a_std = [a @ q_rot for a in a_std]

    sigma_b_sq = B.ones(k)
    psi_b_std = [
        B.clip(isotropize_pairs(B, B.var(op.group_means_std, axis=0, ddof=0), op.pairs), min_val=reg)
        for op in ops
    ]

    pw_cat = B.cat(psi_w_std, axis=0)
    d_tot = float(B.size(pw_cat))
    prec_w = B.clone(eye_k)
    rhs_w_all = B.zeros((n_rows, k))
    quad_w_tot = 0.0
    for op, a, pw in zip(ops, a_std, psi_w_std):
        assert op.within_dev_col_sq is not None
        wa = a / pw[:, None]
        prec_w = prec_w + a.T @ wa
        rhs_w_all = rhs_w_all + op.dev_mv(wa, g_idx)
        quad_w_tot += B.scalar(B.sum(op.within_dev_col_sq / pw))
    cov_w = B.inv(prec_w)
    ds_all = rhs_w_all @ cov_w
    quad_w_tot -= B.scalar(B.sum(rhs_w_all * ds_all))
    _, ld_prec_w = B.slogdet(prec_w)
    logdet_sw = B.scalar(B.sum(B.log(pw_cat)) + ld_prec_w)
    dof_groups = B.scalar(B.sum(B.clip(g_idx.counts - 1.0, min_val=0.0)))
    ll_within = -0.5 * dof_groups * (d_tot * math.log(2.0 * math.pi) + logdet_sw) - 0.5 * quad_w_tot

    inv_ng = 1.0 / g_idx.counts
    ll_history: list[float] = []
    df_b = max(1, n_groups - 1)

    for _ in range(n_iter):
        sb_prior_diag = sigma_b_sq[None, :] + inv_ng[:, None]
        wg_diag = 1.0 / sb_prior_diag
        prec_bg = B.batch_diag_embed(wg_diag)
        rhs_b = B.zeros((n_groups, k))
        vg_list: list[Any] = []
        log_vg_sum = B.zeros(n_groups)
        yb_quad_sum = B.zeros(n_groups)

        for m, op in enumerate(ops):
            assert op.group_means_std is not None
            a = a_std[m]
            yb = op.group_means_std
            vg = psi_b_std[m][None, :] + psi_w_std[m][None, :] * inv_ng[:, None]
            vg_list.append(vg)
            inv_vg = 1.0 / vg
            prec_bg = prec_bg + B.matmul(a.T[None, :, :] * inv_vg[:, None, :], a[None, :, :])
            rhs_b = rhs_b + (yb * inv_vg) @ a
            log_vg_sum = log_vg_sum + B.sum(B.log(vg), axis=1)
            yb_quad_sum = yb_quad_sum + B.sum((yb * yb) * inv_vg, axis=1)

        cs_g = B.inv(prec_bg)
        sb_hat = B.bmm_vec(cs_g, rhs_b)
        _, ld_prec_bg = B.slogdet(prec_bg)
        logdet_sbg = log_vg_sum + B.sum(B.log(sb_prior_diag), axis=1) + ld_prec_bg
        quad_b = yb_quad_sum - B.sum(rhs_b * sb_hat, axis=1)
        ll_b = B.scalar(B.sum(-0.5 * (d_tot * math.log(2.0 * math.pi) + logdet_sbg + quad_b)))
        ll_history.append(ll_within + ll_b)

        mw_diag = sigma_b_sq[None, :] * wg_diag
        sbar_hat = mw_diag * sb_hat
        cov_sbar_diag = sigma_b_sq[None, :] - mw_diag * sigma_b_sq[None, :] + (mw_diag * mw_diag) * B.batch_diag(cs_g)
        sigma_b_sq = B.clip(B.sum(sbar_hat * sbar_hat + B.clip(cov_sbar_diag, min_val=0.0), axis=0) / float(n_groups), min_val=reg)

        for m, op in enumerate(ops):
            assert op.group_means_std is not None
            a = a_std[m]
            pb = psi_b_std[m]
            vg = vg_list[m]
            gain_b = B.where(B.isfinite(vg) & (vg > 0.0), pb[None, :] / vg, 0.0)
            b_hat = gain_b * (op.group_means_std - sb_hat @ a.T)
            aca = B.sum(B.matmul(cs_g, a.T[None, :, :]) * a.T[None, :, :], axis=1)
            b2_g = b_hat * b_hat + pb[None, :] * (1.0 - gain_b) + (gain_b * gain_b) * aca
            pb_raw = isotropize_pairs(B, B.mean(b2_g, axis=0), op.pairs)
            d_m_b = B.size(pb_raw)
            if d_m_b > df_b and not op.same_unit:
                sh_b = float(d_m_b - df_b) / float(d_m_b + df_b)
                pb_raw = (1.0 - sh_b) * pb_raw + sh_b * B.mean(pb_raw)
            psi_b_std[m] = B.clip(pb_raw, min_val=reg)

    sigma_b = B.diag_mat(sigma_b_sq)
    means_out, a_list, psi_w_list, psi_b_list = [], [], [], []
    for op, a_s, pw_s, pb_s in zip(ops, a_std, psi_w_std, psi_b_std):
        sc = op.scale
        act = op.active
        means_out.append(op.mean)
        a_list.append((sc[:, None] * a_s) * B.to_float(act)[:, None])
        psi_w_list.append(B.where(act, (sc * sc) * pw_s, float("inf")))
        psi_b_list.append(B.where(act, (sc * sc) * pb_s, 0.0))
    return means_out, a_list, psi_w_list, psi_b_list, sigma_b, ll_history


def fit_single_level_from_ops(
    B: ArrayBackend,
    ops: list[LazyViewOp],
    k: int,
    *,
    n_iter: int = 30,
    reg: float = 1e-4,
    release_transpose: bool = True,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Exact matrix-free Single-Level EM-MPCCA over prebuilt `LazyViewOp`s."""
    n_rows = ops[0].n_rows
    n_f = float(max(1, n_rows))
    eye_k = B.eye(k)

    z0 = _subspace_init_latent(B, ops, k, g_idx=None)
    z0_c = z0 - B.mean(z0, axis=0, keepdims=True)
    z0_gram = z0_c.T @ z0_c
    z0_inv = B.inv(z0_gram + 1e-8 * eye_k)

    a_std: list[Any] = []
    psi_std: list[Any] = []
    for op in ops:
        xt_z0 = op.std_rmv(z0_c)
        a0 = (xt_z0 @ z0_inv) * B.to_float(op.active)[:, None]
        rss0 = B.clip(
            op.centered_col_sq - 2.0 * B.sum(xt_z0 * a0, axis=1) + B.sum((a0 @ z0_gram) * a0, axis=1),
            min_val=0.0,
        )
        a_std.append(a0)
        psi_std.append(B.clip(isotropize_pairs(B, rss0 / n_f, op.pairs), min_val=reg))

    for _ in range(n_iter):
        prec = B.clone(eye_k)
        rhs = B.zeros((n_rows, k))
        for op, a, p in zip(ops, a_std, psi_std):
            wa = a / p[:, None]
            prec = prec + a.T @ wa
            rhs = rhs + op.std_mv(wa)
        cov_z = B.inv(prec)
        ez = rhs @ cov_z
        ez_gram = ez.T @ ez
        ezz_inv = B.inv(ez_gram + n_f * cov_z + eye_k * reg)
        for m_idx, op in enumerate(ops):
            xt_ez = op.std_rmv(ez)
            a_new = (xt_ez @ ezz_inv) * B.to_float(op.active)[:, None]
            rss = B.clip(
                op.centered_col_sq - 2.0 * B.sum(xt_ez * a_new, axis=1) + B.sum((a_new @ ez_gram) * a_new, axis=1),
                min_val=0.0,
            )
            psi_raw = rss / n_f + B.sum((a_new @ cov_z) * a_new, axis=1)
            a_std[m_idx] = a_new
            psi_std[m_idx] = B.clip(isotropize_pairs(B, psi_raw, op.pairs), min_val=reg)

    if release_transpose:
        for op in ops:
            op.release_transpose()

    means_out, a_list, psi_w_list = [], [], []
    for op, a_s, p_s in zip(ops, a_std, psi_std):
        sc = op.scale
        act = op.active
        means_out.append(op.mean)
        a_list.append((sc[:, None] * a_s) * B.to_float(act)[:, None])
        psi_w_list.append(B.where(act, (sc * sc) * p_s, float("inf")))
    return means_out, a_list, psi_w_list


def infer_and_ood_lazy(
    B: ArrayBackend,
    sub_ops: dict[int, LazyViewOp],
    means_b: list[Any],
    a_b: list[Any],
    psi_w_b: list[Any],
    psi_b_b: Optional[list[Any]],
    sigma_b_b: Optional[Any],
    g_idx: Optional[GroupIndex],
    *,
    ood_scale: bool = True,
    nu0: float = 4.0,
) -> tuple[Any, Any, Any, Any]:
    """Exact matrix-free PoE inference + elliptical-t OOD scale for `LazyViewOp` subsets."""
    k = int(a_b[0].shape[1])
    eye_k = B.eye(k)
    first_op = next(iter(sub_ops.values()))
    n_rows = first_op.n_rows

    if psi_b_b is not None and sigma_b_b is not None and g_idx is not None:
        n_groups = g_idx.n_groups
        pinv_w = {
            idx: B.where(B.isfinite(psi_w_b[idx]) & (psi_w_b[idx] > 0.0), 1.0 / psi_w_b[idx], 0.0)
            for idx in sub_ops
        }
        prec_w = B.clone(eye_k)
        for idx in sub_ops:
            prec_w = prec_w + a_b[idx].T @ (a_b[idx] * pinv_w[idx][:, None])
        cov_w = B.inv(prec_w)

        inv_ng = 1.0 / g_idx.counts
        wg_all = B.inv(sigma_b_b[None, :, :] + eye_k[None, :, :] * inv_ng[:, None, None])
        prec_bg = B.clone(wg_all)
        rhs_bg = B.zeros((n_groups, k))
        rhs_w = B.zeros((n_rows, k))
        xw_cache: dict[int, Any] = {}

        for idx, op in sub_ops.items():
            assert op.raw_group_means is not None
            a = a_b[idx]
            ybar = op.raw_group_means - means_b[idx][None, :]
            vg = psi_b_b[idx][None, :] + psi_w_b[idx][None, :] * inv_ng[:, None]
            vg_inv = B.where(B.isfinite(vg) & (vg > 0.0), 1.0 / vg, 0.0)
            prec_bg = prec_bg + B.matmul(a.T[None, :, :] * vg_inv[:, None, :], a[None, :, :])
            rhs_bg = rhs_bg + (ybar * vg_inv) @ a
            wa = a * pinv_w[idx][:, None]
            xw = op.raw_mv(wa)
            xw_cache[idx] = xw
            rhs_w = rhs_w + (xw - (op.raw_group_means @ wa)[g_idx.codes])

        cs_groups = B.inv(prec_bg)
        sb_hat = B.bmm_vec(cs_groups, rhs_bg)
        ds_hat = rhs_w @ cov_w
        mean = sb_hat[g_idx.codes] + ds_hat

        frac_g = ((g_idx.counts - 1.0) / g_idx.counts)[:, None, None]
        cov_per_g = cs_groups + frac_g * cov_w[None, :, :]
        std_out = B.sqrt(B.clip(B.batch_diag(cov_per_g), min_val=1e-12))[g_idx.codes]
        cov_avg = B.sum(cov_per_g * g_idx.counts[:, None, None], axis=0) / float(n_rows)

        if not ood_scale:
            return mean, cov_avg, std_out, B.ones(n_rows)

        ds_c, sb_m = g_idx.center_within(mean)
        q_prior_b = B.sum(B.bmm_vec(wg_all, sb_m) * sb_m, axis=1) * inv_ng
        q_lat = q_prior_b[g_idx.codes] + B.sum(ds_c * ds_c, axis=1)
        scale_lat = B.sqrt(B.clip((nu0 + q_lat) / (nu0 + float(max(1, k))), min_val=0.0))

        q_obs = B.zeros(n_rows)
        qb_tot_g = B.zeros(n_groups)
        d_obs = 0.0
        row_ix = B.arange(n_rows, as_int=True)
        for idx, op in sub_ops.items():
            assert op.raw_group_means is not None
            a = a_b[idx]
            pw_i = pinv_w[idx]
            d_obs += B.scalar(B.sum(B.to_float(pw_i > 0.0)))
            g_raw = op.raw_group_means
            ybar = g_raw - means_b[idx][None, :]
            vg = psi_b_b[idx][None, :] + psi_w_b[idx][None, :] * inv_ng[:, None]
            vg_inv = B.where(B.isfinite(vg) & (vg > 0.0), 1.0 / vg, 0.0)
            rb = ybar - sb_m @ a.T
            qb_tot_g = qb_tot_g + B.sum((rb * rb) * vg_inv, axis=1) * inv_ng

            atpa = a.T @ (a * pw_i[:, None])
            q_rw = op.raw_sq_mv_1d(pw_i) + ((g_raw * g_raw) @ pw_i)[g_idx.codes]
            q_rw = q_rw + B.sum((ds_c @ atpa) * ds_c, axis=1)
            q_rw = q_rw - 2.0 * B.sum(xw_cache[idx] * ds_c, axis=1)
            gw_a = (g_raw * pw_i[None, :]) @ a
            q_rw = q_rw + 2.0 * B.sum(gw_a[g_idx.codes] * ds_c, axis=1)
            for g0 in range(0, n_groups, 128):
                g1 = min(n_groups, g0 + 128)
                xg_blk = op.raw_mv((g_raw[g0:g1] * pw_i[None, :]).T)
                in_b = (g_idx.codes >= g0) & (g_idx.codes < g1)
                if B.any(in_b):
                    q_rw[in_b] = q_rw[in_b] - 2.0 * xg_blk[row_ix[in_b], g_idx.codes[in_b] - g0]
            q_obs = q_obs + B.clip(q_rw, min_val=0.0)

        q_obs = q_obs + qb_tot_g[g_idx.codes]
        scale_obs = B.sqrt(B.clip((nu0 + q_obs) / (nu0 + max(1.0, d_obs)), min_val=0.0))
        infl = B.maximum(scale_lat, scale_obs)
        return mean, cov_avg, std_out * infl[:, None], infl

    eff_psi = [pb + pw for pb, pw in zip(psi_b_b, psi_w_b)] if psi_b_b is not None else psi_w_b
    prior_cov = (sigma_b_b + eye_k) if sigma_b_b is not None else eye_k
    prior_prec = B.inv(prior_cov)
    prec = B.clone(prior_prec)
    rhs = B.zeros((n_rows, k))
    pinv_s: dict[int, Any] = {}
    xwa_s: dict[int, Any] = {}
    for idx, op in sub_ops.items():
        pe = eff_psi[idx]
        pinv = B.where(B.isfinite(pe) & (pe > 0.0), 1.0 / pe, 0.0)
        pinv_s[idx] = pinv
        wa = a_b[idx] * pinv[:, None]
        prec = prec + a_b[idx].T @ wa
        xw_raw = op.raw_mv(wa)
        xc_wa = xw_raw - (means_b[idx] @ wa)[None, :]
        xwa_s[idx] = xc_wa
        rhs = rhs + xc_wa

    cov = B.inv(prec)
    mean = rhs @ cov
    base_std = B.broadcast_to(B.sqrt(B.clip(B.diag_vec(cov), min_val=1e-12))[None, :], (n_rows, k))
    if not ood_scale:
        return mean, cov, base_std, B.ones(n_rows)

    q_lat = B.sum((mean @ prior_prec) * mean, axis=1)
    scale_lat = B.sqrt(B.clip((nu0 + q_lat) / (nu0 + float(max(1, k))), min_val=0.0))
    q_obs = B.zeros(n_rows)
    d_obs = 0.0
    for idx, op in sub_ops.items():
        pinv = pinv_s[idx]
        mu_m = means_b[idx]
        a = a_b[idx]
        d_obs += B.scalar(B.sum(B.to_float(pinv > 0.0)))
        atpa = a.T @ (a * pinv[:, None])
        xc_sq = (
            op.raw_sq_mv_1d(pinv)
            - 2.0 * op.raw_mv((mu_m * pinv)[:, None])[:, 0]
            + B.scalar(B.sum((mu_m * mu_m) * pinv))
        )
        q_m = xc_sq - 2.0 * B.sum(xwa_s[idx] * mean, axis=1) + B.sum((mean @ atpa) * mean, axis=1)
        q_obs = q_obs + B.clip(q_m, min_val=0.0)

    scale_obs = B.sqrt(B.clip((nu0 + q_obs) / (nu0 + max(1.0, d_obs)), min_val=0.0))
    infl = B.maximum(scale_lat, scale_obs)
    return mean, cov, base_std * infl[:, None], infl
