"""Batched Two-Level Laird-Ware posterior inference across `G` groups (`GroupIndex` + `(G, K, K)` solve)."""

from __future__ import annotations

import math
from typing import Any, Optional

from ..backend.base import ArrayBackend, GroupIndex


def infer_two_level(
    B: ArrayBackend,
    obs_centered: dict[int, Any],
    g_idx: GroupIndex,
    a_list: list[Any],
    psi_w_list: list[Any],
    psi_b_list: list[Any],
    sigma_b: Any,
    student_t_df: Optional[float],
    n_irls: int = 8,
) -> tuple[Any, Any, Any, Optional[dict[int, Any]], Any, Any]:
    """Batched Two-Level Laird-Ware posterior across all `G` groups simultaneously."""
    k = int(a_list[0].shape[1])
    eye_k = B.eye(k)
    n_rows = g_idx.n_rows
    n_groups = g_idx.n_groups
    pinv_w = {
        idx: B.where(B.isfinite(psi_w_list[idx]) & (psi_w_list[idx] > 0.0), 1.0 / psi_w_list[idx], 0.0)
        for idx in obs_centered
    }
    any_nan = any(not B.all(B.isfinite(xc)) for xc in obs_centered.values())

    if any_nan:
        was_w = {idx: a_list[idx] * pinv_w[idx][:, None] for idx in obs_centered}
        aa_flats_w = {
            idx: (a_list[idx][:, :, None] * was_w[idx][:, None, :]).reshape(int(a_list[idx].shape[0]), k * k)
            for idx in obs_centered
        }
        masks_all = {idx: B.isfinite(xc) for idx, xc in obs_centered.items()}
        obs_z_all = {idx: B.where(masks_all[idx], xc, 0.0) for idx, xc in obs_centered.items()}
        inv_ng = 1.0 / g_idx.counts
        wg_all = B.inv(sigma_b[None, :, :] + eye_k[None, :, :] * inv_ng[:, None, None])
        frac_all = ((g_idx.counts - 1.0) / g_idx.counts)[g_idx.codes]
        chunk = B.chunk_size(n_rows, k * k)

        if student_t_df is None:
            prec_bg = B.clone(wg_all)
            rhs_bg = B.zeros((n_groups, k))
            dys_m: dict[int, Any] = {}
            for idx in obs_centered:
                a = a_list[idx]
                mk = masks_all[idx]
                n_gm = g_idx.group_sums(B.to_float(mk))
                has_gm = n_gm > 0.0
                ybar = g_idx.group_sums(obs_z_all[idx]) / B.clip(n_gm, min_val=1.0)
                dys_m[idx] = B.where(mk, obs_z_all[idx] - ybar[g_idx.codes], 0.0)
                vg = B.where(
                    has_gm,
                    psi_b_list[idx][None, :] + psi_w_list[idx][None, :] / B.clip(n_gm, min_val=1.0),
                    float("inf"),
                )
                vg_inv = B.where(has_gm & B.isfinite(vg) & (vg > 0.0), 1.0 / vg, 0.0)
                prec_bg = prec_bg + B.matmul(a.T[None, :, :] * vg_inv[:, None, :], a[None, :, :])
                rhs_bg = rhs_bg + (B.where(has_gm, ybar, 0.0) * vg_inv) @ a

            cs_groups = B.inv(prec_bg)
            sb_hat = B.bmm_vec(cs_groups, rhs_bg)

            cov_w_n = B.empty((n_rows, k, k))
            ds_raw = B.empty((n_rows, k))
            for s0 in range(0, n_rows, chunk):
                e0 = min(n_rows, s0 + chunk)
                b_l = e0 - s0
                p_b = B.broadcast_to(eye_k[None, :, :], (b_l, k, k))
                rhs_b = B.zeros((b_l, k))
                for idx in obs_centered:
                    mf = B.to_float(masks_all[idx][s0:e0])
                    p_b = p_b + (mf @ aa_flats_w[idx]).reshape(b_l, k, k)
                    rhs_b = rhs_b + dys_m[idx][s0:e0] @ was_w[idx]
                c_wb = B.inv(p_b)
                c_wb = 0.5 * (c_wb + B.swapaxes(c_wb, 1, 2))
                cov_w_n[s0:e0] = c_wb
                ds_raw[s0:e0] = B.bmm_vec(c_wb, rhs_b)

            ds_c, _ = g_idx.center_within(ds_raw)
            mult_mask = (g_idx.counts > 1.0)[g_idx.codes][:, None]
            ds_hat = B.where(mult_mask, ds_c, 0.0)
            mean = sb_hat[g_idx.codes] + ds_hat

            cov_tot_n = B.empty((n_rows, k, k))
            std_out = B.empty((n_rows, k))
            for s0 in range(0, n_rows, chunk):
                e0 = min(n_rows, s0 + chunk)
                codes_b = g_idx.codes[s0:e0]
                ct_b = cs_groups[codes_b] + frac_all[s0:e0, None, None] * cov_w_n[s0:e0]
                cov_tot_n[s0:e0] = ct_b
                std_out[s0:e0] = B.sqrt(B.clip(B.batch_diag(ct_b), min_val=1e-12))
            return mean, cov_tot_n, std_out, None, cs_groups, cov_w_n

        nu = float(student_t_df)
        if nu <= 0.0 or not math.isfinite(nu):
            raise ValueError(f"`student_t_df` must be finite and > 0, got {student_t_df!r}.")

        d_act_all = {idx: B.to_float(masks_all[idx]) @ B.to_float(pinv_w[idx] > 0.0) for idx in obs_centered}
        dys_init: dict[int, Any] = {}
        for idx in obs_centered:
            mk = masks_all[idx]
            n_gm = B.clip(g_idx.group_sums(B.to_float(mk)), min_val=1.0)
            ybar = g_idx.group_sums(obs_z_all[idx]) / n_gm
            dys_init[idx] = B.where(mk, obs_z_all[idx] - ybar[g_idx.codes], 0.0)

        ds_raw0 = B.empty((n_rows, k))
        for s0 in range(0, n_rows, chunk):
            e0 = min(n_rows, s0 + chunk)
            b_l = e0 - s0
            p_b = B.broadcast_to(eye_k[None, :, :], (b_l, k, k))
            rhs_b = B.zeros((b_l, k))
            for idx in obs_centered:
                mf = B.to_float(masks_all[idx][s0:e0])
                p_b = p_b + (mf @ aa_flats_w[idx]).reshape(b_l, k, k)
                rhs_b = rhs_b + dys_init[idx][s0:e0] @ was_w[idx]
            ds_raw0[s0:e0] = B.bmm_vec(B.inv(p_b), rhs_b)

        ds_c0, _ = g_idx.center_within(ds_raw0)
        mult_mask = (g_idx.counts > 1.0)[g_idx.codes][:, None]
        ds_hat = B.where(mult_mask, ds_c0, 0.0)

        weights_raw: dict[int, Any] = {}
        for idx in obs_centered:
            mk = masks_all[idx]
            res = B.where(mk, dys_init[idx] - ds_hat @ a_list[idx].T, 0.0)
            q = B.sum((res * res) * pinv_w[idx][None, :], axis=1)
            weights_raw[idx] = B.where(
                d_act_all[idx] > 0.0, (nu + d_act_all[idx]) / B.clip(nu + q, min_val=1e-12), float("nan")
            )

        cs_groups = B.broadcast_to(eye_k[None, :, :], (n_groups, k, k))
        sb_hat = B.zeros((n_groups, k))
        cov_w_n = B.empty((n_rows, k, k))
        ds_raw = B.empty((n_rows, k))

        for _ in range(n_irls):
            prec_bg = B.clone(wg_all)
            rhs_bg = B.zeros((n_groups, k))
            vg_store_m: dict[int, tuple[Any, Any, Any]] = {}
            for idx in obs_centered:
                a = a_list[idx]
                mk = masks_all[idx]
                w_clean = B.where(B.isfinite(weights_raw[idx]), weights_raw[idx], 0.0)
                eff_w = w_clean[:, None] * B.to_float(mk)
                w_g_sum = g_idx.group_sums(eff_w)
                has_c = w_g_sum > 1e-12
                u_mn = B.where(mk, obs_z_all[idx] - ds_hat @ a.T, 0.0)
                ubar = g_idx.group_sums(eff_w * u_mn) / B.clip(w_g_sum, min_val=1e-12)
                vg = B.where(
                    has_c,
                    psi_b_list[idx][None, :] + psi_w_list[idx][None, :] / B.clip(w_g_sum, min_val=1e-12),
                    float("inf"),
                )
                vg_inv = B.where(has_c & B.isfinite(vg) & (vg > 0.0), 1.0 / vg, 0.0)
                vg_store_m[idx] = (ubar, vg, has_c)
                prec_bg = prec_bg + B.matmul(a.T[None, :, :] * vg_inv[:, None, :], a[None, :, :])
                rhs_bg = rhs_bg + (B.where(has_c, ubar, 0.0) * vg_inv) @ a

            cs_groups = B.inv(prec_bg)
            sb_hat = B.bmm_vec(cs_groups, rhs_bg)
            b_hats_m = {}
            for idx in obs_centered:
                ubar, vg, has_c = vg_store_m[idx]
                gain_b = B.where(has_c & B.isfinite(vg) & (vg > 0.0), psi_b_list[idx][None, :] / vg, 0.0)
                b_hats_m[idx] = gain_b * (ubar - sb_hat @ a_list[idx].T)

            w_stack = B.stack([weights_raw[idx] for idx in obs_centered], axis=1)
            ge2 = B.sum(B.to_float(B.isfinite(w_stack)), axis=1) >= 2.0
            w_pr_all = B.ones(n_rows)
            if B.any(ge2):
                w_pr_all[ge2] = B.clip(B.nanmedian(w_stack[ge2], axis=1), min_val=1e-6, max_val=1.0)

            for s0 in range(0, n_rows, chunk):
                e0 = min(n_rows, s0 + chunk)
                b_l = e0 - s0
                codes_b = g_idx.codes[s0:e0]
                sb_b = sb_hat[codes_b]
                p_b = w_pr_all[s0:e0, None, None] * eye_k[None, :, :]
                rhs_b = B.zeros((b_l, k))
                for idx in obs_centered:
                    a = a_list[idx]
                    mk_b = masks_all[idx][s0:e0]
                    w_b = B.where(B.isfinite(weights_raw[idx][s0:e0]), weights_raw[idx][s0:e0], 0.0)
                    p_b = p_b + ((B.to_float(mk_b) * w_b[:, None]) @ aa_flats_w[idx]).reshape(b_l, k, k)
                    dy_clean = B.where(mk_b, obs_z_all[idx][s0:e0] - b_hats_m[idx][codes_b] - sb_b @ a.T, 0.0)
                    rhs_b = rhs_b + w_b[:, None] * (dy_clean @ was_w[idx])
                cov_wb = B.inv(p_b)
                cov_wb = 0.5 * (cov_wb + B.swapaxes(cov_wb, 1, 2))
                cov_w_n[s0:e0] = cov_wb
                ds_raw[s0:e0] = B.bmm_vec(cov_wb, rhs_b)

            ds_c, _ = g_idx.center_within(ds_raw)
            ds_hat = B.where(mult_mask, ds_c, 0.0)
            s_cur = sb_hat[g_idx.codes] + ds_hat

            for s0 in range(0, n_rows, chunk):
                e0 = min(n_rows, s0 + chunk)
                b_l = e0 - s0
                codes_b = g_idx.codes[s0:e0]
                cov_tot_b = cs_groups[codes_b] + frac_all[s0:e0, None, None] * cov_w_n[s0:e0]
                cov_flat = cov_tot_b.reshape(b_l, k * k)
                s_b = s_cur[s0:e0]
                for idx in obs_centered:
                    mk_b = masks_all[idx][s0:e0]
                    res = B.where(mk_b, obs_z_all[idx][s0:e0] - b_hats_m[idx][codes_b] - s_b @ a_list[idx].T, 0.0)
                    quad = B.sum((res * res) * pinv_w[idx][None, :], axis=1)
                    tr_c = B.sum((cov_flat @ aa_flats_w[idx].T) * B.to_float(mk_b), axis=1)
                    d_b = d_act_all[idx][s0:e0]
                    weights_raw[idx][s0:e0] = B.where(
                        d_b > 0.0, (nu + d_b) / B.clip(nu + quad + tr_c, min_val=1e-12), float("nan")
                    )

        mean = sb_hat[g_idx.codes] + ds_hat
        cov_tot_n = B.empty((n_rows, k, k))
        std_out = B.empty((n_rows, k))
        for s0 in range(0, n_rows, chunk):
            e0 = min(n_rows, s0 + chunk)
            codes_b = g_idx.codes[s0:e0]
            ct_b = cs_groups[codes_b] + frac_all[s0:e0, None, None] * cov_w_n[s0:e0]
            cov_tot_n[s0:e0] = ct_b
            std_out[s0:e0] = B.sqrt(B.clip(B.batch_diag(ct_b), min_val=1e-12))
        weights_out = {idx: B.where(B.isfinite(w_t), w_t, 1.0) for idx, w_t in weights_raw.items()}
        return mean, cov_tot_n, std_out, weights_out, cs_groups, cov_w_n

    if student_t_df is None:
        prec_w = B.clone(eye_k)
        for idx in obs_centered:
            a = a_list[idx]
            prec_w = prec_w + a.T @ (a * pinv_w[idx][:, None])
        cov_w = B.inv(prec_w)

        inv_ng = 1.0 / g_idx.counts
        wg_all = B.inv(sigma_b[None, :, :] + eye_k[None, :, :] * inv_ng[:, None, None])
        prec_bg = B.clone(wg_all)
        rhs_bg = B.zeros((n_groups, k))
        rhs_w = B.zeros((n_rows, k))

        for idx, xc in obs_centered.items():
            a = a_list[idx]
            dy, ybar = g_idx.center_within(xc)
            vg = psi_b_list[idx][None, :] + psi_w_list[idx][None, :] * inv_ng[:, None]
            vg_inv = B.where(B.isfinite(vg) & (vg > 0.0), 1.0 / vg, 0.0)
            prec_bg = prec_bg + B.matmul(a.T[None, :, :] * vg_inv[:, None, :], a[None, :, :])
            rhs_bg = rhs_bg + (ybar * vg_inv) @ a
            rhs_w = rhs_w + dy @ (a * pinv_w[idx][:, None])

        cs_groups = B.inv(prec_bg)
        sb_hat = B.bmm_vec(cs_groups, rhs_bg)
        ds_hat = rhs_w @ cov_w
        mean = sb_hat[g_idx.codes] + ds_hat

        frac_g = ((g_idx.counts - 1.0) / g_idx.counts)[:, None, None]
        cov_per_g = cs_groups + frac_g * cov_w[None, :, :]
        std_per_g = B.sqrt(B.clip(B.batch_diag(cov_per_g), min_val=1e-12))
        std_out = std_per_g[g_idx.codes]
        cov_avg = B.sum(cov_per_g * g_idx.counts[:, None, None], axis=0) / float(n_rows)
        return mean, cov_avg, std_out, None, cs_groups, cov_w

    nu = float(student_t_df)
    if nu <= 0.0 or not math.isfinite(nu):
        raise ValueError(f"`student_t_df` must be finite and > 0, got {student_t_df!r}.")

    base_wa = {idx: a_list[idx] * pinv_w[idx][:, None] for idx in obs_centered}
    base_atpa = {idx: a_list[idx].T @ base_wa[idx] for idx in obs_centered}
    base_atpa_flat = {idx: base_atpa[idx].reshape(k * k) for idx in obs_centered}
    d_active = {idx: B.scalar(B.sum(B.to_float(pinv_w[idx] > 0.0))) for idx in obs_centered}

    dys_all = {idx: g_idx.center_within(obs_centered[idx])[0] for idx in obs_centered}
    prec_all = B.clone(eye_k)
    for atpa in base_atpa.values():
        prec_all = prec_all + atpa
    inv_prec_all = B.inv(prec_all)
    inv_prec_single = {idx: B.inv(eye_k + base_atpa[idx]) for idx in obs_centered}

    chunk = B.chunk_size(n_rows, k * k)
    ds_hat = B.empty((n_rows, k))
    weights = {idx: B.empty(n_rows) for idx in obs_centered}

    for s0 in range(0, n_rows, chunk):
        e0 = min(n_rows, s0 + chunk)
        b_len = e0 - s0
        dys_b = {idx: dys_all[idx][s0:e0] for idx in obs_centered}
        dwa_b = {idx: dys_b[idx] @ base_wa[idx] for idx in obs_centered}
        rhs_all_b = B.zeros((b_len, k))
        for val_b in dwa_b.values():
            rhs_all_b = rhs_all_b + val_b
        cands_b = [rhs_all_b @ inv_prec_all]
        if len(obs_centered) >= 2:
            for idx in obs_centered:
                cands_b.append(dwa_b[idx] @ inv_prec_single[idx])
        lps_b = []
        for c_arr in cands_b:
            lp = -0.5 * B.sum(c_arr * c_arr, axis=1)
            for idx in obs_centered:
                res = dys_b[idx] - c_arr @ a_list[idx].T
                q = B.sum((res * res) * pinv_w[idx][None, :], axis=1)
                lp = lp - 0.5 * (nu + d_active[idx]) * B.log1p(q / nu)
            lps_b.append(lp)
        cand_stack = B.stack(cands_b, axis=0)
        best = B.argmax(B.stack(lps_b, axis=1), axis=1)
        ds_b = cand_stack[best, B.arange(b_len, as_int=True)]
        ds_hat[s0:e0] = ds_b
        for idx in obs_centered:
            res = dys_b[idx] - ds_b @ a_list[idx].T
            q = B.sum((res * res) * pinv_w[idx][None, :], axis=1)
            weights[idx][s0:e0] = (nu + d_active[idx]) / (nu + q)

    inv_ng = 1.0 / g_idx.counts
    wg_all = B.inv(sigma_b[None, :, :] + eye_k[None, :, :] * inv_ng[:, None, None])
    cs_groups = B.broadcast_to(eye_k[None, :, :], (n_groups, k, k))
    sb_hat = B.zeros((n_groups, k))
    cov_w_n = B.empty((n_rows, k, k))
    ds_raw = B.empty((n_rows, k))
    frac_all = ((g_idx.counts - 1.0) / g_idx.counts)[g_idx.codes]

    for _ in range(n_irls):
        prec_bg = B.clone(wg_all)
        rhs_bg = B.zeros((n_groups, k))
        vg_store: dict[int, tuple[Any, Any]] = {}
        for idx in obs_centered:
            a = a_list[idx]
            w_col = weights[idx][:, None]
            w_g_sum = B.clip(g_idx.group_sums(w_col), min_val=1e-12)
            u_mn = obs_centered[idx] - ds_hat @ a.T
            ubar = g_idx.group_sums(w_col * u_mn) / w_g_sum
            vg = psi_b_list[idx][None, :] + psi_w_list[idx][None, :] / w_g_sum
            vg_inv = B.where(B.isfinite(vg) & (vg > 0.0), 1.0 / vg, 0.0)
            vg_store[idx] = (ubar, vg)
            prec_bg = prec_bg + B.matmul(a.T[None, :, :] * vg_inv[:, None, :], a[None, :, :])
            rhs_bg = rhs_bg + (ubar * vg_inv) @ a

        cs_groups = B.inv(prec_bg)
        sb_hat = B.bmm_vec(cs_groups, rhs_bg)
        b_hats = {}
        for idx in obs_centered:
            ubar, vg = vg_store[idx]
            gain_b = B.where(B.isfinite(vg) & (vg > 0.0), psi_b_list[idx][None, :] / vg, 0.0)
            b_hats[idx] = gain_b * (ubar - sb_hat @ a_list[idx].T)

        w_pr_all = (
            B.clip(B.median(B.stack([weights[idx] for idx in obs_centered], axis=1), axis=1), min_val=1e-6, max_val=1.0)
            if len(obs_centered) >= 2
            else B.ones(n_rows)
        )
        for s0 in range(0, n_rows, chunk):
            e0 = min(n_rows, s0 + chunk)
            b_len = e0 - s0
            codes_b = g_idx.codes[s0:e0]
            sb_b = sb_hat[codes_b]
            p_b = w_pr_all[s0:e0, None, None] * eye_k[None, :, :]
            rhs_b = B.zeros((b_len, k))
            for idx in obs_centered:
                a = a_list[idx]
                w_b = weights[idx][s0:e0]
                p_b = p_b + w_b[:, None, None] * base_atpa[idx][None, :, :]
                dy_clean = obs_centered[idx][s0:e0] - b_hats[idx][codes_b] - sb_b @ a.T
                rhs_b = rhs_b + w_b[:, None] * (dy_clean @ base_wa[idx])
            cov_wb = B.inv(p_b)
            cov_w_n[s0:e0] = cov_wb
            ds_raw[s0:e0] = B.bmm_vec(cov_wb, rhs_b)

        ds_hat, _ = g_idx.center_within(ds_raw)
        s_cur = sb_hat[g_idx.codes] + ds_hat

        for s0 in range(0, n_rows, chunk):
            e0 = min(n_rows, s0 + chunk)
            b_len = e0 - s0
            codes_b = g_idx.codes[s0:e0]
            cov_tot_b = cs_groups[codes_b] + frac_all[s0:e0, None, None] * cov_w_n[s0:e0]
            cov_flat = cov_tot_b.reshape(b_len, k * k)
            s_b = s_cur[s0:e0]
            for idx in obs_centered:
                res = obs_centered[idx][s0:e0] - b_hats[idx][codes_b] - s_b @ a_list[idx].T
                quad = B.sum((res * res) * pinv_w[idx][None, :], axis=1)
                tr_c = cov_flat @ base_atpa_flat[idx]
                weights[idx][s0:e0] = (nu + d_active[idx]) / (nu + quad + tr_c)

    mean = sb_hat[g_idx.codes] + ds_hat
    cov_tot_n = B.empty((n_rows, k, k))
    std_out = B.empty((n_rows, k))
    for s0 in range(0, n_rows, chunk):
        e0 = min(n_rows, s0 + chunk)
        codes_b = g_idx.codes[s0:e0]
        ct_b = cs_groups[codes_b] + frac_all[s0:e0, None, None] * cov_w_n[s0:e0]
        cov_tot_n[s0:e0] = ct_b
        std_out[s0:e0] = B.sqrt(B.clip(B.batch_diag(ct_b), min_val=1e-12))
    return mean, cov_tot_n, std_out, weights, cs_groups, cov_w_n
