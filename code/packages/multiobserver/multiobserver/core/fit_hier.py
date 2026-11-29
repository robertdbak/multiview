"""Two-Level Hierarchical Laird-Ware EM fitting across `G` groups (`GroupIndex` + batched `(G, K, K)` solve)."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from ..backend.base import ArrayBackend, GroupIndex
from ..units import compute_internal_mean_and_scale, isotropize_pairs
from .fit_single import svd_init_latent


def fit_two_level_mpcca_core(
    B: ArrayBackend,
    mats_int: list[Any],
    pairs_list: list[tuple[tuple[int, int], ...]],
    g_idx: GroupIndex,
    k: int,
    n_iter: int = 40,
    reg: float = 1e-4,
    student_t_df: Optional[float] = None,
    same_unit_flags: Optional[Sequence[bool]] = None,
    scale_policies: Optional[Sequence[str]] = None,
) -> tuple[list[Any], list[Any], list[Any], list[Any], Any, list[float]]:
    """Fully vectorized Two-Level Laird-Ware EM (`GroupIndex` + batched `(G, K, K)` solve)."""
    n_views = len(mats_int)
    n_rows = int(mats_int[0].shape[0])
    n_groups = g_idx.n_groups
    if n_groups < 2:
        raise ValueError("Hierarchical `groups` requires at least 2 distinct groups.")
    if n_rows <= n_groups:
        raise ValueError("Hierarchical `groups` requires N > G (at least one group with >= 2 rows).")

    any_nan_hier = any(not B.all(B.isfinite(m)) for m in mats_int)
    means, scales, actives = [], [], []
    within_devs: list[Any] = []
    group_means_std: list[Any] = []
    masks_w: list[Any] = []
    group_counts: list[Any] = []

    su_flags = list(same_unit_flags) if same_unit_flags is not None else [False] * n_views
    sp_list = (
        list(scale_policies)
        if scale_policies is not None
        else [("isotropic" if f else "per_channel") for f in su_flags]
    )

    for m_int, pairs, sp_m in zip(mats_int, pairs_list, sp_list):
        mu, sc, act = compute_internal_mean_and_scale(B, m_int, pairs, scale_policy=sp_m)
        if any_nan_hier:
            mask = B.isfinite(m_int) & act[None, :]
            zm = B.where(mask, (m_int - mu[None, :]) / sc[None, :], 0.0)
            g_cnt = g_idx.group_sums(B.to_float(mask))
            g_bars = g_idx.group_sums(zm) / B.clip(g_cnt, min_val=1.0)
            mw = mask & (g_cnt >= 2.0)[g_idx.codes]
            dev_m = B.where(mw, zm - g_bars[g_idx.codes], 0.0)
            masks_w.append(mw)
            group_counts.append(g_cnt)
        else:
            zm = ((m_int - mu[None, :]) / sc[None, :]) * B.to_float(act)[None, :]
            dev_m, g_bars = g_idx.center_within(zm)
        means.append(mu)
        scales.append(sc)
        actives.append(act)
        within_devs.append(dev_m)
        group_means_std.append(g_bars)

    z0 = svd_init_latent(B, within_devs, k)
    z0_pinv = B.pinv(z0)
    a_std = [((z0_pinv @ dev_m).T) * B.to_float(act)[:, None] for dev_m, act in zip(within_devs, actives)]
    n_dof = float(max(1, n_rows - n_groups))
    if any_nan_hier:
        dof_cols = [
            B.clip(B.sum(B.clip(gc - 1.0, min_val=0.0), axis=0), min_val=1.0)
            for gc in group_counts
        ]
        psi_w_std = [
            B.clip(
                isotropize_pairs(B, B.sum(B.where(mw, (dev_m - z0 @ a.T) ** 2, 0.0), axis=0) / dof_c, pairs),
                min_val=reg,
            )
            for dev_m, mw, dof_c, a, pairs in zip(within_devs, masks_w, dof_cols, a_std, pairs_list)
        ]
    else:
        dof_cols = []
        psi_w_std = [
            B.clip(isotropize_pairs(B, B.sum((dev_m - z0 @ a.T) ** 2, axis=0) / n_dof, pairs), min_val=reg)
            for dev_m, a, pairs in zip(within_devs, a_std, pairs_list)
        ]
    eye_k = B.eye(k)

    if any_nan_hier:
        nu_w_opt = float(student_t_df) if student_t_df is not None else None
        m_w = B.clone(z0)
        p_w = B.broadcast_to(eye_k[None, :, :], (n_rows, k, k))
        chunk_h = B.chunk_size(n_rows, k * k)
        for _ in range(n_iter):
            if nu_w_opt is not None:
                w_views_h: list[Any] = []
                for dev_m, mw, a, pw, act in zip(within_devs, masks_w, a_std, psi_w_std, actives):
                    pinv = B.where(act, 1.0 / B.clip(pw, min_val=reg), 0.0)
                    d_r = B.to_float(mw) @ B.to_float(pinv > 0.0)
                    w_m = B.empty(n_rows)
                    for s0 in range(0, n_rows, chunk_h):
                        e0 = min(n_rows, s0 + chunk_h)
                        mk_b = mw[s0:e0]
                        res_b = B.where(mk_b, dev_m[s0:e0] - m_w[s0:e0] @ a.T, 0.0)
                        pa_b = B.matmul(p_w[s0:e0], a.T)
                        lat_v_b = B.where(mk_b, B.sum(pa_b * a.T[None, :, :], axis=1), 0.0)
                        quad_b = B.sum((res_b * res_b + lat_v_b) * pinv[None, :], axis=1)
                        db = d_r[s0:e0]
                        w_m[s0:e0] = B.where(
                            db > 0.0, (nu_w_opt + db) / B.clip(nu_w_opt + quad_b, min_val=1e-12), float("nan")
                        )
                    w_views_h.append(w_m)
                w_stack = B.stack(w_views_h, axis=1)
                has_w = B.any_axis(B.isfinite(w_stack), axis=1)
                w_pr_h = B.ones(n_rows)
                if len(w_views_h) >= 2 and B.any(has_w):
                    w_pr_h[has_w] = B.clip(B.nanmedian(w_stack[has_w], axis=1), min_val=1e-6, max_val=1.0)
                w_clean_h: Optional[list[Any]] = [B.where(B.isfinite(wm), wm, 0.0) for wm in w_views_h]
            else:
                w_pr_h = B.ones(n_rows)
                w_clean_h = None

            was_h, aa_f_h = [], []
            for a, pw, act in zip(a_std, psi_w_std, actives):
                pinv = B.where(act, 1.0 / B.clip(pw, min_val=reg), 0.0)
                wa = a * pinv[:, None]
                was_h.append(wa)
                aa_f_h.append((a[:, :, None] * wa[:, None, :]).reshape(int(a.shape[0]), k * k))

            for s0 in range(0, n_rows, chunk_h):
                e0 = min(n_rows, s0 + chunk_h)
                b_l = e0 - s0
                p_b = w_pr_h[s0:e0, None, None] * eye_k[None, :, :]
                rhs_b = B.zeros((b_l, k))
                for m_i, (dev_m, mw, wa, aaf) in enumerate(zip(within_devs, masks_w, was_h, aa_f_h)):
                    mf = B.to_float(mw[s0:e0])
                    if w_clean_h is not None:
                        wb = w_clean_h[m_i][s0:e0]
                        p_b = p_b + ((mf * wb[:, None]) @ aaf).reshape(b_l, k, k)
                        rhs_b = rhs_b + wb[:, None] * (dev_m[s0:e0] @ wa)
                    else:
                        p_b = p_b + (mf @ aaf).reshape(b_l, k, k)
                        rhs_b = rhs_b + dev_m[s0:e0] @ wa
                cb = B.inv(p_b)
                cb = 0.5 * (cb + B.swapaxes(cb, 1, 2))
                p_w[s0:e0] = cb
                m_w[s0:e0] = B.bmm_vec(cb, rhs_b)

            for m in range(n_views):
                mw = masks_w[m]
                d_m = int(mw.shape[1])
                w_mk = B.to_float(mw) if w_clean_h is None else (B.to_float(mw) * w_clean_h[m][:, None])
                has_c = (B.sum(w_mk, axis=0) > 1e-12) & actives[m]
                gram_flat = B.zeros((d_m, k * k))
                for s0 in range(0, n_rows, chunk_h):
                    e0 = min(n_rows, s0 + chunk_h)
                    ss_b = (m_w[s0:e0][:, :, None] * m_w[s0:e0][:, None, :] + p_w[s0:e0]).reshape(e0 - s0, k * k)
                    gram_flat = gram_flat + w_mk[s0:e0].T @ ss_b
                gram_m = gram_flat.reshape(d_m, k, k) + reg * eye_k[None, :, :]
                rhs_m = (within_devs[m] * w_mk).T @ m_w
                bad_c = ~has_c
                if B.any(bad_c):
                    gram_m[bad_c] = eye_k[None, :, :]
                    rhs_m[bad_c] = 0.0
                a_new = B.solve(gram_m, rhs_m[..., None])[..., 0] * B.to_float(has_c)[:, None]
                pw_acc = B.zeros(d_m)
                for s0 in range(0, n_rows, chunk_h):
                    e0 = min(n_rows, s0 + chunk_h)
                    res_b = within_devs[m][s0:e0] - m_w[s0:e0] @ a_new.T
                    pa_b = B.matmul(p_w[s0:e0], a_new.T)
                    lat_v_b = B.sum(pa_b * a_new.T[None, :, :], axis=1)
                    pw_acc = pw_acc + B.sum(w_mk[s0:e0] * (res_b * res_b + lat_v_b), axis=0)
                pw_raw = B.where(has_c, pw_acc / dof_cols[m], 1.0)
                a_std[m] = a_new
                psi_w_std[m] = B.clip(isotropize_pairs(B, pw_raw, pairs_list[m]), min_val=reg)
    elif student_t_df is not None:
        nu_w = float(student_t_df)
        d_acts_w = [max(1.0, B.scalar(B.sum(B.to_float(act)))) for act in actives]
        m_w = B.clone(z0)
        p_w = B.broadcast_to(eye_k[None, :, :], (n_rows, k, k))
        chunk_w = B.chunk_size(n_rows, k * k, budget_elems=4_096_000)
        for _ in range(n_iter):
            w_views_w: list[Any] = []
            for dev_m, a, pw, act, d_a in zip(within_devs, a_std, psi_w_std, actives, d_acts_w):
                pinv = B.where(act, 1.0 / B.clip(pw, min_val=reg), 0.0)
                w_m = B.empty(n_rows)
                for s0 in range(0, n_rows, chunk_w):
                    e0 = min(n_rows, s0 + chunk_w)
                    res_b = dev_m[s0:e0] - m_w[s0:e0] @ a.T
                    pa_b = B.matmul(p_w[s0:e0], a.T)
                    lat_v_b = B.sum(pa_b * a.T[None, :, :], axis=1)
                    quad_b = B.sum(((res_b * res_b) + lat_v_b) * pinv[None, :], axis=1)
                    w_m[s0:e0] = (nu_w + d_a) / B.clip(nu_w + quad_b, min_val=1e-12)
                w_views_w.append(w_m)

            w_pr = (
                B.clip(B.median(B.stack(w_views_w, axis=1), axis=1), min_val=1e-6, max_val=1.0)
                if len(w_views_w) >= 2
                else B.ones(n_rows)
            )
            was_w, grams_w = [], []
            for a, pw, act in zip(a_std, psi_w_std, actives):
                pinv = B.where(act, 1.0 / B.clip(pw, min_val=reg), 0.0)
                wa = a * pinv[:, None]
                was_w.append(wa)
                grams_w.append(a.T @ wa)

            for s0 in range(0, n_rows, chunk_w):
                e0 = min(n_rows, s0 + chunk_w)
                p_b = w_pr[s0:e0, None, None] * eye_k[None, :, :]
                rhs_b = B.zeros((e0 - s0, k))
                for dev_m, wa, gram, w_m in zip(within_devs, was_w, grams_w, w_views_w):
                    wb = w_m[s0:e0]
                    p_b = p_b + wb[:, None, None] * gram[None, :, :]
                    rhs_b = rhs_b + wb[:, None] * (dev_m[s0:e0] @ wa)
                cov_b = B.inv(p_b)
                cov_b = 0.5 * (cov_b + B.swapaxes(cov_b, 1, 2))
                p_w[s0:e0] = cov_b
                m_w[s0:e0] = B.bmm_vec(cov_b, rhs_b)

            for m in range(n_views):
                w_m = w_views_w[m]
                w_sum = max(1e-12, B.scalar(B.sum(w_m)))
                wp_sum = B.sum(p_w * w_m[:, None, None], axis=0)
                s_ss = ((m_w * w_m[:, None]).T @ m_w + wp_sum) / w_sum
                s_ss_inv = B.inv(s_ss + reg * eye_k)
                act_f = B.to_float(actives[m])
                a_new = ((((within_devs[m] * w_m[:, None]).T @ m_w) / w_sum) @ s_ss_inv) * act_f[:, None]
                pw_acc = B.zeros(int(within_devs[m].shape[1]))
                for s0 in range(0, n_rows, chunk_w):
                    e0 = min(n_rows, s0 + chunk_w)
                    res_b = within_devs[m][s0:e0] - m_w[s0:e0] @ a_new.T
                    pa_b = B.matmul(p_w[s0:e0], a_new.T)
                    lat_v_b = B.sum(pa_b * a_new.T[None, :, :], axis=1)
                    pw_acc = pw_acc + B.sum(w_m[s0:e0][:, None] * (res_b * res_b + lat_v_b), axis=0)
                a_std[m] = a_new
                psi_w_std[m] = B.clip(isotropize_pairs(B, pw_acc / n_dof, pairs_list[m]), min_val=reg)
    else:
        for _ in range(n_iter):
            prec_w = B.clone(eye_k)
            rhs_w = B.zeros((n_rows, k))
            for dev_m, a, pw in zip(within_devs, a_std, psi_w_std):
                wa = a / pw[:, None]
                prec_w = prec_w + a.T @ wa
                rhs_w = rhs_w + dev_m @ wa
            cov_w = B.inv(prec_w)
            ds_hat = rhs_w @ cov_w
            ezz_w_inv = B.inv(ds_hat.T @ ds_hat + n_dof * cov_w + eye_k * reg)
            for m in range(n_views):
                a_new = (within_devs[m].T @ ds_hat) @ ezz_w_inv
                res = within_devs[m] - ds_hat @ a_new.T
                pw_raw = (B.sum(res * res, axis=0) + n_dof * B.sum((a_new @ cov_w) * a_new, axis=1)) / n_dof
                a_std[m] = a_new
                psi_w_std[m] = B.clip(isotropize_pairs(B, pw_raw, pairs_list[m]), min_val=reg)

    info_w = B.zeros((k, k))
    for a, pw in zip(a_std, psi_w_std):
        info_w = info_w + a.T @ (a / pw[:, None])
    _, q_rot = B.eigh(0.5 * (info_w + info_w.T))
    a_std = [a @ q_rot for a in a_std]

    sigma_b_sq = B.ones(k)
    psi_b_std = [
        B.clip(isotropize_pairs(B, B.var(gb, axis=0, ddof=0), pairs), min_val=reg)
        for gb, pairs in zip(group_means_std, pairs_list)
    ]

    pw_cat = B.cat(psi_w_std, axis=0)
    d_tot = float(B.size(pw_cat))
    prec_w = B.clone(eye_k)
    rhs_w_all = B.zeros((n_rows, k))
    quad_w_tot = 0.0
    for dev_m, a, pw in zip(within_devs, a_std, psi_w_std):
        wa = a / pw[:, None]
        prec_w = prec_w + a.T @ wa
        rhs_w_all = rhs_w_all + dev_m @ wa
        quad_w_tot += B.scalar(B.sum((dev_m * dev_m) / pw[None, :]))
    cov_w = B.inv(prec_w)
    ds_all = rhs_w_all @ cov_w
    quad_w_tot -= B.scalar(B.sum(rhs_w_all * ds_all))
    _, ld_prec_w = B.slogdet(prec_w)
    logdet_sw = B.scalar(B.sum(B.log(pw_cat)) + ld_prec_w)
    dof_groups = B.scalar(B.sum(B.clip(g_idx.counts - 1.0, min_val=0.0)))
    ll_within = -0.5 * dof_groups * (d_tot * math.log(2.0 * math.pi) + logdet_sw) - 0.5 * quad_w_tot

    inv_ng = 1.0 / g_idx.counts
    ll_history: list[float] = []

    for _ in range(n_iter):
        sb_prior_diag = sigma_b_sq[None, :] + inv_ng[:, None]
        wg_diag = 1.0 / sb_prior_diag
        prec_bg = B.batch_diag_embed(wg_diag)
        rhs_b = B.zeros((n_groups, k))
        vg_list: list[Any] = []
        log_vg_sum = B.zeros(n_groups)
        yb_quad_sum = B.zeros(n_groups)
        d_obs_g = B.zeros(n_groups) if any_nan_hier else None

        for m in range(n_views):
            a = a_std[m]
            yb = group_means_std[m]
            if any_nan_hier:
                gc_m = group_counts[m]
                has_gc = gc_m > 0.0
                vg = B.where(
                    has_gc,
                    psi_b_std[m][None, :] + psi_w_std[m][None, :] / B.clip(gc_m, min_val=1.0),
                    float("inf"),
                )
                vg_list.append(vg)
                inv_vg = B.where(has_gc, 1.0 / vg, 0.0)
                prec_bg = prec_bg + B.matmul(a.T[None, :, :] * inv_vg[:, None, :], a[None, :, :])
                rhs_b = rhs_b + (yb * inv_vg) @ a
                log_vg_sum = log_vg_sum + B.sum(B.where(has_gc, B.log(vg), 0.0), axis=1)
                yb_quad_sum = yb_quad_sum + B.sum((yb * yb) * inv_vg, axis=1)
                assert d_obs_g is not None
                d_obs_g = d_obs_g + B.sum(B.to_float(has_gc), axis=1)
            else:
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
        d_term = d_obs_g if d_obs_g is not None else d_tot
        ll_b = B.scalar(B.sum(-0.5 * (d_term * math.log(2.0 * math.pi) + logdet_sbg + quad_b)))
        ll_history.append(ll_within + ll_b)

        mw_diag = sigma_b_sq[None, :] * wg_diag
        sbar_hat = mw_diag * sb_hat
        cs_diag = B.batch_diag(cs_g)
        cov_sbar_diag = sigma_b_sq[None, :] - mw_diag * sigma_b_sq[None, :] + (mw_diag * mw_diag) * cs_diag
        sb_sq_acc = B.sum(sbar_hat * sbar_hat + B.clip(cov_sbar_diag, min_val=0.0), axis=0)
        sigma_b_sq = B.clip(sb_sq_acc / float(n_groups), min_val=reg)

        df_b = max(1, n_groups - 1)
        for m in range(n_views):
            a = a_std[m]
            pb = psi_b_std[m]
            vg = vg_list[m]
            gain_b = B.where(B.isfinite(vg) & (vg > 0.0), pb[None, :] / vg, 0.0)
            b_hat = gain_b * (group_means_std[m] - sb_hat @ a.T)
            aca = B.sum(B.matmul(cs_g, a.T[None, :, :]) * a.T[None, :, :], axis=1)
            b2_g = b_hat * b_hat + pb[None, :] * (1.0 - gain_b) + (gain_b * gain_b) * aca
            pb_raw = isotropize_pairs(B, B.mean(b2_g, axis=0), pairs_list[m])
            d_m_b = B.size(pb_raw)
            if d_m_b > df_b and not su_flags[m]:
                sh_b = float(d_m_b - df_b) / float(d_m_b + df_b)
                pb_raw = (1.0 - sh_b) * pb_raw + sh_b * B.mean(pb_raw)
            psi_b_std[m] = B.clip(pb_raw, min_val=reg)

    sigma_b = B.diag_mat(sigma_b_sq)
    a_list, psi_w_list, psi_b_list = [], [], []
    for a_s, pw_s, pb_s, sc, act in zip(a_std, psi_w_std, psi_b_std, scales, actives):
        a_phys = (sc[:, None] * a_s) * B.to_float(act)[:, None]
        pw_phys = B.where(act, (sc * sc) * pw_s, float("inf"))
        pb_phys = B.where(act, (sc * sc) * pb_s, 0.0)
        a_list.append(a_phys)
        psi_w_list.append(pw_phys)
        psi_b_list.append(pb_phys)
    return means, a_list, psi_w_list, psi_b_list, sigma_b, ll_history
