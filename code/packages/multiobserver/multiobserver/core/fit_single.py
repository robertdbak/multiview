"""Single-level EM-MPCCA fitting (+ cross-observer SVD init, Student-t_nu IRLS, and Rubin MAR)."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from ..backend.base import ArrayBackend
from ..units import compute_internal_mean_and_scale, isotropize_pairs


def svd_init_latent(B: ArrayBackend, std_views: list[Any], k: int) -> Any:
    """Initialize shared latent `z0` from off-diagonal cross-observer covariance (`i != j`) when
    `sum(D_m) <= 2048`, preserving weak shared signals against loud single-observer private noise.
    """
    n_rows = int(std_views[0].shape[0])
    normed = [zm / math.sqrt(float(max(1, int(zm.shape[1])))) for zm in std_views]
    d_dims = [int(zm.shape[1]) for zm in normed]
    d_tot = sum(d_dims)

    if len(normed) >= 2 and d_tot <= 2048:
        cat = B.cat(normed, axis=1)
        c_off = (cat.T @ cat) / float(max(1, n_rows))
        off = 0
        for d_m in d_dims:
            c_off[off : off + d_m, off : off + d_m] = 0.0
            off += d_m
        evals, evecs = B.eigh(0.5 * (c_off + c_off.T))
        pos = evals > 1e-9
        if B.any(pos):
            idx_desc = B.flip(B.nonzero_1d(pos), axis=0)
            k_c = min(k, B.size(idx_desc))
            v_top = evecs[:, idx_desc[:k_c]]
            u_sum = B.zeros((n_rows, k_c))
            off = 0
            for zm, d_m in zip(normed, d_dims):
                v_m = v_top[off : off + d_m, :]
                proj_m = zm @ v_m
                sc_m = B.clip(B.norm(proj_m, axis=0, keepdims=True), min_val=1e-12)
                u_sum = u_sum + proj_m / sc_m
                off += d_m
            q_orth, _ = B.qr(u_sum)
            z0 = B.zeros((n_rows, k))
            k_q = min(k, int(q_orth.shape[1]))
            z0[:, :k_q] = q_orth[:, :k_q] * math.sqrt(float(max(1, n_rows)))
            return z0

    cat = B.cat(normed, axis=1)
    u_top, _, _ = B.fast_left_svd_u(cat, k)
    k_eff = int(u_top.shape[1])
    z0 = B.zeros((n_rows, k))
    z0[:, :k_eff] = u_top * math.sqrt(float(max(1, n_rows)))
    return z0


def mar_m_step_single_level(
    B: ArrayBackend,
    zm_obs: Any,
    mask_m: Any,
    ez: Any,
    cov_n: Any,
    pairs: tuple[tuple[int, int], ...],
    act: Any,
    reg: float,
    weights: Optional[Any] = None,
    row_obs: Optional[Any] = None,
) -> tuple[Any, Any, Any]:
    """Exact Rubin MAR M-step for a single observer (fast row-wise path + general per-entry path)."""
    n_rows, d_m = int(zm_obs.shape[0]), int(zm_obs.shape[1])
    k = int(ez.shape[1])
    kp1 = k + 1

    if row_obs is not None and not pairs:
        w_row = B.to_float(row_obs) if weights is None else (B.to_float(row_obs) * weights)
        w_sum_s = B.scalar(B.sum(w_row))
        if w_sum_s > 1e-12 and B.any(act):
            ez_w = ez * w_row[:, None]
            gram_s = B.empty((kp1, kp1))
            gram_s[:k, :k] = ez_w.T @ ez + B.sum(w_row[:, None, None] * cov_n, axis=0) + reg * B.eye(k)
            ez_w_sum = B.sum(ez_w, axis=0)
            gram_s[:k, k] = ez_w_sum
            gram_s[k, :k] = ez_w_sum
            gram_s[k, k] = w_sum_s + 1e-8
            rhs_s = zm_obs.T @ B.cat([ez_w, w_row[:, None]], axis=1)
            sol_s = B.solve(gram_s, rhs_s.T).T
            act_f = B.to_float(act)
            a_new = sol_s[:, :k] * act_f[:, None]
            dmu = sol_s[:, k] * act_f
            res_o = zm_obs[row_obs] - (ez[row_obs] @ a_new.T + dmu[None, :])
            w_o = w_row[row_obs]
            cov_sum_w = B.sum(w_o[:, None, None] * cov_n[row_obs], axis=0)
            psi_acc = (w_o @ (res_o * res_o)) + B.sum((a_new @ cov_sum_w) * a_new, axis=1)
            denom_s = max(1.0, w_sum_s if weights is None else B.scalar(B.sum(B.to_float(row_obs))))
            psi_new = B.clip(B.where(act, psi_acc / denom_s, 1.0), min_val=reg)
            return a_new, dmu, psi_new

    mf_all = B.to_float(mask_m)
    w_mask = mf_all if weights is None else (mf_all * weights[:, None])
    w_col_sum = B.sum(w_mask, axis=0)
    has_obs = (w_col_sum > 1e-12) & act

    ez1 = B.cat([ez, B.ones((n_rows, 1))], axis=1)
    gram_flat = B.zeros((d_m, kp1 * kp1))
    chunk = B.chunk_size(n_rows, kp1 * kp1)
    for s0 in range(0, n_rows, chunk):
        e0 = min(n_rows, s0 + chunk)
        ez1_b = ez1[s0:e0]
        ss1_b = ez1_b[:, :, None] * ez1_b[:, None, :]
        ss1_b[:, :k, :k] = ss1_b[:, :k, :k] + cov_n[s0:e0]
        gram_flat = gram_flat + w_mask[s0:e0].T @ ss1_b.reshape(e0 - s0, kp1 * kp1)

    gram1 = gram_flat.reshape(d_m, kp1, kp1)
    gram1[:, :k, :k] = gram1[:, :k, :k] + reg * B.eye(k)[None, :, :]
    gram1[:, k, k] = gram1[:, k, k] + 1e-8
    rhs1 = (zm_obs * w_mask).T @ ez1

    pair_cols = [c for p in pairs for c in p]
    if pair_cols:
        pc_idx = B.as_int(pair_cols)
        gram1[pc_idx, :k, k] = 0.0
        gram1[pc_idx, k, :k] = 0.0
        gram1[pc_idx, k, k] = 1.0
        rhs1[pc_idx, k] = 0.0

    bad_obs = ~has_obs
    if B.any(bad_obs):
        gram1[bad_obs] = B.eye(kp1)[None, :, :]
        rhs1[bad_obs] = 0.0
    sol = B.solve(gram1, rhs1[..., None])[..., 0]
    has_f = B.to_float(has_obs)
    a_new = sol[:, :k] * has_f[:, None]
    dmu = sol[:, k] * has_f

    psi_acc = B.zeros(d_m)
    for s0 in range(0, n_rows, chunk):
        e0 = min(n_rows, s0 + chunk)
        res_b = zm_obs[s0:e0] - (ez[s0:e0] @ a_new.T + dmu[None, :])
        pa_b = B.matmul(cov_n[s0:e0], a_new.T)
        lat_v_b = B.sum(pa_b * a_new.T[None, :, :], axis=1)
        psi_acc = psi_acc + B.sum(w_mask[s0:e0] * (res_b * res_b + lat_v_b), axis=0)

    denom = B.clip(w_col_sum, min_val=1.0) if weights is None else B.clip(B.sum(mf_all, axis=0), min_val=1.0)
    psi_raw = B.where(has_obs, psi_acc / denom, 1.0)
    psi_new = B.clip(isotropize_pairs(B, psi_raw, pairs), min_val=reg)
    return a_new, dmu, psi_new


def fit_mpcca_core(
    B: ArrayBackend,
    mats_int: list[Any],
    pairs_list: list[tuple[tuple[int, int], ...]],
    k: int,
    n_iter: int = 30,
    reg: float = 1e-4,
    student_t_df: Optional[float] = None,
    same_unit_flags: Optional[Sequence[bool]] = None,
    scale_policies: Optional[Sequence[str]] = None,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Single-level EM-MPCCA (+ Student-t_nu consensus IRLS and Rubin MAR missingness)."""
    n_rows = int(mats_int[0].shape[0])
    su_flags = list(same_unit_flags) if same_unit_flags is not None else [False] * len(mats_int)
    sp_list = (
        list(scale_policies)
        if scale_policies is not None
        else [("isotropic" if f else "per_channel") for f in su_flags]
    )
    any_nan = any(not B.all(B.isfinite(m)) for m in mats_int)

    if any_nan:
        eye_k = B.eye(k)
        means_m, scales_m, actives_m, masks_m, zm_obs_l, dmus = [], [], [], [], [], []
        for m_int, pairs, sp_m in zip(mats_int, pairs_list, sp_list):
            mu, sc, act = compute_internal_mean_and_scale(B, m_int, pairs, scale_policy=sp_m)
            mask = B.isfinite(m_int) & act[None, :]
            zm_o = B.where(mask, (m_int - mu[None, :]) / sc[None, :], 0.0)
            means_m.append(mu)
            scales_m.append(sc)
            actives_m.append(act)
            masks_m.append(mask)
            zm_obs_l.append(zm_o)
            dmus.append(B.zeros(int(m_int.shape[1])))

        z0 = svd_init_latent(B, zm_obs_l, k)
        z0_pinv = B.pinv(z0)
        a_std_m, psi_std_m = [], []
        for zm_o, mask, pairs, act in zip(zm_obs_l, masks_m, pairs_list, actives_m):
            a0 = ((z0_pinv @ zm_o).T) * B.to_float(act)[:, None]
            res0 = B.where(mask, zm_o - z0 @ a0.T, 0.0)
            n_obs_c = B.clip(B.sum(B.to_float(mask), axis=0), min_val=1.0)
            p0 = B.clip(isotropize_pairs(B, B.sum(res0 * res0, axis=0) / n_obs_c, pairs), min_val=reg)
            a_std_m.append(a0)
            psi_std_m.append(p0)

        ez = B.clone(z0)
        cov_n = B.broadcast_to(eye_k[None, :, :], (n_rows, k, k))
        chunk = B.chunk_size(n_rows, k * k)
        nu_opt = float(student_t_df) if student_t_df is not None else None

        row_obs_m: list[Optional[Any]] = []
        for mask, act in zip(masks_m, actives_m):
            if B.any(act):
                sub_m = mask[:, act]
                row_obs_m.append(B.as_bool(sub_m[:, 0]) if B.equal(sub_m, sub_m[:, :1]) else None)
            else:
                row_obs_m.append(None)

        for _ in range(n_iter):
            if nu_opt is not None:
                w_views_m: list[Any] = []
                for zm_o, mask, a_s, p_s, dm, act, r_obs in zip(
                    zm_obs_l, masks_m, a_std_m, psi_std_m, dmus, actives_m, row_obs_m
                ):
                    pinv = B.where(act, 1.0 / B.clip(p_s, min_val=reg), 0.0)
                    d_row = B.to_float(mask) @ B.to_float(pinv > 0.0)
                    w_m = B.empty(n_rows)
                    atpa_flat = ((a_s.T * pinv[None, :]) @ a_s).reshape(k * k) if r_obs is not None else None
                    for s0 in range(0, n_rows, chunk):
                        e0 = min(n_rows, s0 + chunk)
                        mk_b = mask[s0:e0]
                        res_b = B.where(mk_b, zm_o[s0:e0] - dm[None, :] - ez[s0:e0] @ a_s.T, 0.0)
                        if atpa_flat is not None and r_obs is not None:
                            tr_b = B.where(r_obs[s0:e0], cov_n[s0:e0].reshape(e0 - s0, k * k) @ atpa_flat, 0.0)
                            quad_b = B.sum((res_b * res_b) * pinv[None, :], axis=1) + tr_b
                        else:
                            pa_b = B.matmul(cov_n[s0:e0], a_s.T)
                            lat_v_b = B.where(mk_b, B.sum(pa_b * a_s.T[None, :, :], axis=1), 0.0)
                            quad_b = B.sum((res_b * res_b + lat_v_b) * pinv[None, :], axis=1)
                        db = d_row[s0:e0]
                        w_m[s0:e0] = B.where(db > 0.0, (nu_opt + db) / B.clip(nu_opt + quad_b, min_val=1e-12), float("nan"))
                    w_views_m.append(w_m)
                if len(w_views_m) >= 2:
                    w_stack = B.stack(w_views_m, axis=1)
                    has_w = B.any_axis(B.isfinite(w_stack), axis=1)
                    w_pr = B.ones(n_rows)
                    if B.any(has_w):
                        w_pr[has_w] = B.clip(B.nanmedian(w_stack[has_w], axis=1), min_val=1e-6, max_val=1.0)
                else:
                    w_pr = B.ones(n_rows)
                w_clean_m: Optional[list[Any]] = [B.where(B.isfinite(wm), wm, 0.0) for wm in w_views_m]
            else:
                w_pr = B.ones(n_rows)
                w_clean_m = None

            was_m = []
            atpa_m: list[Optional[Any]] = []
            aa_flats_m: list[Optional[Any]] = []
            for a_s, p_s, act, r_obs in zip(a_std_m, psi_std_m, actives_m, row_obs_m):
                pinv = B.where(act, 1.0 / B.clip(p_s, min_val=reg), 0.0)
                wa = a_s * pinv[:, None]
                was_m.append(wa)
                if r_obs is not None:
                    atpa_m.append(a_s.T @ wa)
                    aa_flats_m.append(None)
                else:
                    atpa_m.append(None)
                    aa_flats_m.append((a_s[:, :, None] * wa[:, None, :]).reshape(int(a_s.shape[0]), k * k))

            for s0 in range(0, n_rows, chunk):
                e0 = min(n_rows, s0 + chunk)
                b_len = e0 - s0
                p_b = w_pr[s0:e0, None, None] * eye_k[None, :, :]
                rhs_b = B.zeros((b_len, k))
                for m_i, (zm_o, mask, wa, aa_f, atpa_s, r_obs, dm) in enumerate(
                    zip(zm_obs_l, masks_m, was_m, aa_flats_m, atpa_m, row_obs_m, dmus)
                ):
                    mk_b = mask[s0:e0]
                    zc_b = B.where(mk_b, zm_o[s0:e0] - dm[None, :], 0.0)
                    if r_obs is not None and atpa_s is not None:
                        rf = B.to_float(r_obs[s0:e0])
                        if w_clean_m is not None:
                            wb = w_clean_m[m_i][s0:e0]
                            p_b = p_b + (rf * wb)[:, None, None] * atpa_s[None, :, :]
                            rhs_b = rhs_b + wb[:, None] * (zc_b @ wa)
                        else:
                            p_b = p_b + rf[:, None, None] * atpa_s[None, :, :]
                            rhs_b = rhs_b + zc_b @ wa
                    else:
                        assert aa_f is not None
                        mf = B.to_float(mk_b)
                        if w_clean_m is not None:
                            wb = w_clean_m[m_i][s0:e0]
                            p_b = p_b + ((mf * wb[:, None]) @ aa_f).reshape(b_len, k, k)
                            rhs_b = rhs_b + wb[:, None] * (zc_b @ wa)
                        else:
                            p_b = p_b + (mf @ aa_f).reshape(b_len, k, k)
                            rhs_b = rhs_b + zc_b @ wa
                cov_b = B.inv(p_b)
                cov_b = 0.5 * (cov_b + B.swapaxes(cov_b, 1, 2))
                cov_n[s0:e0] = cov_b
                ez[s0:e0] = B.bmm_vec(cov_b, rhs_b)

            for m_i, (zm_o, mask, pairs, act, r_obs) in enumerate(
                zip(zm_obs_l, masks_m, pairs_list, actives_m, row_obs_m)
            ):
                wm_arg = w_clean_m[m_i] if w_clean_m is not None else None
                a_new, dmu_new, p_new = mar_m_step_single_level(
                    B, zm_o, mask, ez, cov_n, pairs, act, reg, weights=wm_arg, row_obs=r_obs
                )
                a_std_m[m_i] = a_new
                dmus[m_i] = dmu_new
                psi_std_m[m_i] = p_new

        a_out_m, psi_out_m, means_out_m = [], [], []
        for mu, dm, a_s, p_s, sc, act in zip(means_m, dmus, a_std_m, psi_std_m, scales_m, actives_m):
            act_f = B.to_float(act)
            means_out_m.append(mu + dm * sc * act_f)
            a_out_m.append((sc[:, None] * a_s) * act_f[:, None])
            psi_out_m.append(B.where(act, (sc * sc) * p_s, float("inf")))
        return means_out_m, a_out_m, psi_out_m

    if student_t_df is not None:
        nu = float(student_t_df)
        means_r, scales_r, actives_r, std_views_r, z_init_blocks = [], [], [], [], []
        for m_int, pairs in zip(mats_int, pairs_list):
            d_m = int(m_int.shape[1])
            pair_cols = {c for p in pairs for c in p}
            pair_mask = B.as_bool([c in pair_cols for c in range(d_m)])
            sd_col = B.std(m_int, axis=0, ddof=0)
            act = sd_col > 1e-12
            med = B.median(m_int, axis=0)
            mad = 1.4826 * B.median(B.abs(m_int - med[None, :]), axis=0)
            mu = B.where(~act, B.mean(m_int, axis=0), B.where(pair_mask, 0.0, med))
            sc_lin = B.where(mad > 1e-8, mad, B.clip(sd_col, min_val=1e-8))
            sc = B.where(~act, 1.0, B.where(pair_mask, sd_col, sc_lin))
            for c0, c1 in pairs:
                rms = B.scalar(B.sqrt(0.5 * B.mean(m_int[:, c0] ** 2 + m_int[:, c1] ** 2)))
                if rms > 1e-8:
                    sc[c0] = rms
                    sc[c1] = rms
            act_f = B.to_float(act)
            zm = ((m_int - mu[None, :]) / sc[None, :]) * act_f[None, :]
            d_act = max(1.0, B.scalar(B.sum(act_f)))
            q0 = B.sum(zm * zm, axis=1)
            w0 = (nu + d_act) / B.clip(nu + q0, min_val=1e-12)
            means_r.append(mu)
            scales_r.append(sc)
            actives_r.append(act)
            std_views_r.append(zm)
            z_init_blocks.append((zm * B.sqrt(w0)[:, None]) / math.sqrt(d_act))

        z_cat = B.cat(z_init_blocks, axis=1)
        u_svd, _, _ = B.fast_left_svd_u(z_cat, k)
        k_eff = int(u_svd.shape[1])
        m_post = B.zeros((n_rows, k))
        m_post[:, :k_eff] = u_svd[:, :k_eff] * math.sqrt(float(max(1, n_rows)))
        eye_k = B.eye(k)
        p_post = B.broadcast_to(eye_k[None, :, :], (n_rows, k, k))
        z0_pinv = B.pinv(m_post)
        a_std_r, psi_std_r = [], []
        for zm, pairs, act in zip(std_views_r, pairs_list, actives_r):
            a0 = ((z0_pinv @ zm).T) * B.to_float(act)[:, None]
            res0 = zm - m_post @ a0.T
            med_sq = B.median(res0 * res0, axis=0) / 0.4549364231
            a_std_r.append(a0)
            psi_std_r.append(B.clip(isotropize_pairs(B, med_sq, pairs), min_val=reg))

        d_acts = [max(1.0, B.scalar(B.sum(B.to_float(act)))) for act in actives_r]
        chunk_fit = B.chunk_size(n_rows, k * k, budget_elems=8_000_000)
        for _ in range(n_iter):
            w_views: list[Any] = []
            for zm, a_s, p_s, act, d_a in zip(std_views_r, a_std_r, psi_std_r, actives_r, d_acts):
                pinv = B.where(act, 1.0 / B.clip(p_s, min_val=reg), 0.0)
                w_m = B.empty(n_rows)
                for s0 in range(0, n_rows, chunk_fit):
                    e0 = min(n_rows, s0 + chunk_fit)
                    res_b = zm[s0:e0] - m_post[s0:e0] @ a_s.T
                    pa_b = B.matmul(p_post[s0:e0], a_s.T)
                    lat_v_b = B.sum(pa_b * a_s.T[None, :, :], axis=1)
                    quad_b = B.sum(((res_b * res_b) + lat_v_b) * pinv[None, :], axis=1)
                    w_m[s0:e0] = (nu + d_a) / B.clip(nu + quad_b, min_val=1e-12)
                w_views.append(w_m)

            w_pr = (
                B.clip(B.median(B.stack(w_views, axis=1), axis=1), min_val=1e-6, max_val=1.0)
                if len(w_views) >= 2
                else B.ones(n_rows)
            )
            grams = []
            was = []
            for a_s, p_s, act in zip(a_std_r, psi_std_r, actives_r):
                pinv = B.where(act, 1.0 / B.clip(p_s, min_val=reg), 0.0)
                wa = a_s * pinv[:, None]
                was.append(wa)
                grams.append(a_s.T @ wa)

            for s0 in range(0, n_rows, chunk_fit):
                e0 = min(n_rows, s0 + chunk_fit)
                p_b = w_pr[s0:e0, None, None] * eye_k[None, :, :]
                rhs_b = B.zeros((e0 - s0, k))
                for zm, wa, gram, w_m in zip(std_views_r, was, grams, w_views):
                    wb = w_m[s0:e0]
                    p_b = p_b + wb[:, None, None] * gram[None, :, :]
                    rhs_b = rhs_b + wb[:, None] * (zm[s0:e0] @ wa)
                cov_b = B.inv(p_b)
                cov_b = 0.5 * (cov_b + B.swapaxes(cov_b, 1, 2))
                p_post[s0:e0] = cov_b
                m_post[s0:e0] = B.bmm_vec(cov_b, rhs_b)

            for m_i, (m_int, sc, act, pairs, w_m) in enumerate(
                zip(mats_int, scales_r, actives_r, pairs_list, w_views)
            ):
                w_sum = max(1e-12, B.scalar(B.sum(w_m)))
                s_bar = (w_m @ m_post) / w_sum
                ds = m_post - s_bar[None, :]
                wp_sum = B.sum(p_post * w_m[:, None, None], axis=0)
                s_ss = ((ds * w_m[:, None]).T @ ds + wp_sum) / w_sum
                s_ss_inv = B.inv(s_ss + reg * eye_k)

                act_f = B.to_float(act)
                zm_cur = ((m_int - means_r[m_i][None, :]) / sc[None, :]) * act_f[None, :]
                z_bar = (w_m @ zm_cur) / w_sum
                for p0, p1 in pairs:
                    z_bar[p0] = 0.0
                    z_bar[p1] = 0.0
                dz = zm_cur - z_bar[None, :]
                a_new = ((((dz * w_m[:, None]).T @ ds) / w_sum) @ s_ss_inv) * act_f[:, None]
                dmu_std = z_bar - a_new @ s_bar
                for p0, p1 in pairs:
                    dmu_std[p0] = 0.0
                    dmu_std[p1] = 0.0
                means_r[m_i] = means_r[m_i] + dmu_std * sc * act_f

                zm_up = ((m_int - means_r[m_i][None, :]) / sc[None, :]) * act_f[None, :]
                std_views_r[m_i] = zm_up
                psi_acc = B.zeros(int(m_int.shape[1]))
                for s0 in range(0, n_rows, chunk_fit):
                    e0 = min(n_rows, s0 + chunk_fit)
                    res_b = zm_up[s0:e0] - m_post[s0:e0] @ a_new.T
                    pa_b = B.matmul(p_post[s0:e0], a_new.T)
                    lat_v_b = B.sum(pa_b * a_new.T[None, :, :], axis=1)
                    psi_acc = psi_acc + B.sum(w_m[s0:e0][:, None] * (res_b * res_b + lat_v_b), axis=0)
                a_std_r[m_i] = a_new
                psi_std_r[m_i] = B.clip(isotropize_pairs(B, psi_acc / float(n_rows), pairs), min_val=reg)

        a_out, psi_out = [], []
        for a_s, p_s, sc, act in zip(a_std_r, psi_std_r, scales_r, actives_r):
            a_out.append((sc[:, None] * a_s) * B.to_float(act)[:, None])
            psi_out.append(B.where(act, (sc * sc) * p_s, float("inf")))
        return means_r, a_out, psi_out

    means, scales, actives, std_views = [], [], [], []
    for m_int, pairs, sp_m in zip(mats_int, pairs_list, sp_list):
        mu, sc, act = compute_internal_mean_and_scale(B, m_int, pairs, scale_policy=sp_m)
        zm = ((m_int - mu[None, :]) / sc[None, :]) * B.to_float(act)[None, :]
        means.append(mu)
        scales.append(sc)
        actives.append(act)
        std_views.append(zm)

    z0 = svd_init_latent(B, std_views, k)
    z0_pinv = B.pinv(z0)
    a_std = [(z0_pinv @ zm).T for zm in std_views]
    psi_std = [
        isotropize_pairs(B, B.clip(B.var(zm - z0 @ a.T, axis=0, ddof=0), min_val=reg), pairs)
        for zm, a, pairs in zip(std_views, a_std, pairs_list)
    ]
    eye_k = B.eye(k)

    for _ in range(n_iter):
        prec = B.clone(eye_k)
        rhs = B.zeros((n_rows, k))
        for zm, a, p in zip(std_views, a_std, psi_std):
            wa = a / p[:, None]
            prec = prec + a.T @ wa
            rhs = rhs + zm @ wa
        cov_z = B.inv(prec)
        ez = rhs @ cov_z
        ezz_inv = B.inv(ez.T @ ez + float(n_rows) * cov_z + eye_k * reg)
        for m_idx, (zm, pairs) in enumerate(zip(std_views, pairs_list)):
            a_new = (zm.T @ ez) @ ezz_inv
            resid = zm - ez @ a_new.T
            psi_raw = B.mean(resid * resid, axis=0) + B.sum((a_new @ cov_z) * a_new, axis=1)
            a_std[m_idx] = a_new
            psi_std[m_idx] = B.clip(isotropize_pairs(B, psi_raw, pairs), min_val=reg)

    a_list, psi_w_list = [], []
    for a_s, p_s, sc, act in zip(a_std, psi_std, scales, actives):
        a_phys = (sc[:, None] * a_s) * B.to_float(act)[:, None]
        p_phys = B.where(act, (sc * sc) * p_s, float("inf"))
        a_list.append(a_phys)
        psi_w_list.append(p_phys)
    return means, a_list, psi_w_list
