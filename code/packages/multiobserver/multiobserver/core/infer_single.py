"""Single-level Product-of-Experts (PoE) posterior inference (+ chunked Student-t_nu IRLS & Rubin MAR)."""

from __future__ import annotations

import math
from typing import Any, Optional

from ..backend.base import ArrayBackend


def infer_single_level(
    B: ArrayBackend,
    obs_centered: dict[int, Any],
    a_list: list[Any],
    psi_w_list: list[Any],
    prior_cov: Any,
    student_t_df: Optional[float],
    n_irls: int = 8,
) -> tuple[Any, Any, Optional[Any], Any, Optional[dict[int, Any]]]:
    """Single-level PoE posterior (+ chunked Student-t_nu consensus IRLS and Rubin MAR)."""
    k = int(a_list[0].shape[1])
    n_rows = int(next(iter(obs_centered.values())).shape[0])
    prior_prec = B.inv(prior_cov)
    any_nan = any(not B.all(B.isfinite(xc)) for xc in obs_centered.values())

    if any_nan:
        chunk = B.chunk_size(n_rows, k * k)
        masks = {idx: B.isfinite(xc) for idx, xc in obs_centered.items()}
        obs_z = {idx: B.where(masks[idx], xc, 0.0) for idx, xc in obs_centered.items()}
        pinvs_m = {
            idx: B.where(B.isfinite(psi_w_list[idx]) & (psi_w_list[idx] > 0.0), 1.0 / psi_w_list[idx], 0.0)
            for idx in obs_centered
        }
        was_m = {idx: a_list[idx] * pinvs_m[idx][:, None] for idx in obs_centered}
        row_obs_d: dict[int, Optional[Any]] = {}
        atpa_d: dict[int, Optional[Any]] = {}
        aa_flats: dict[int, Optional[Any]] = {}
        for idx in obs_centered:
            mk_i = masks[idx]
            if int(mk_i.shape[1]) >= 1 and B.equal(mk_i, mk_i[:, :1]):
                row_obs_d[idx] = mk_i[:, 0]
                atpa_d[idx] = a_list[idx].T @ was_m[idx]
                aa_flats[idx] = None
            else:
                row_obs_d[idx] = None
                atpa_d[idx] = None
                aa_flats[idx] = (a_list[idx][:, :, None] * was_m[idx][:, None, :]).reshape(
                    int(a_list[idx].shape[0]), k * k
                )

        if student_t_df is None:
            mean_out = B.empty((n_rows, k))
            cov_n = B.empty((n_rows, k, k))
            std_out = B.empty((n_rows, k))
            cov_sum = B.zeros((k, k))
            for s0 in range(0, n_rows, chunk):
                e0 = min(n_rows, s0 + chunk)
                b_len = e0 - s0
                p_b = B.broadcast_to(prior_prec[None, :, :], (b_len, k, k))
                rhs_b = B.zeros((b_len, k))
                for idx in obs_centered:
                    ro_i, at_i = row_obs_d[idx], atpa_d[idx]
                    if ro_i is not None and at_i is not None:
                        p_b = p_b + B.to_float(ro_i[s0:e0])[:, None, None] * at_i[None, :, :]
                    else:
                        af_i = aa_flats[idx]
                        assert af_i is not None
                        mf = B.to_float(masks[idx][s0:e0])
                        p_b = p_b + (mf @ af_i).reshape(b_len, k, k)
                    rhs_b = rhs_b + obs_z[idx][s0:e0] @ was_m[idx]
                cov_b = B.inv(p_b)
                cov_b = 0.5 * (cov_b + B.swapaxes(cov_b, 1, 2))
                cov_n[s0:e0] = cov_b
                mean_out[s0:e0] = B.bmm_vec(cov_b, rhs_b)
                std_out[s0:e0] = B.sqrt(B.clip(B.batch_diag(cov_b), min_val=1e-12))
                cov_sum = cov_sum + B.sum(cov_b, axis=0)
            return mean_out, cov_sum / float(n_rows), cov_n, std_out, None

        nu = float(student_t_df)
        if nu <= 0.0 or not math.isfinite(nu):
            raise ValueError(f"`student_t_df` must be finite and > 0, got {student_t_df!r}.")

        d_act_rows = {
            idx: B.to_float(masks[idx]) @ B.to_float(pinvs_m[idx] > 0.0)
            for idx in obs_centered
        }
        mean_out = B.empty((n_rows, k))
        cov_n = B.empty((n_rows, k, k))
        std_out = B.empty((n_rows, k))
        cov_sum = B.zeros((k, k))
        weights_out = {idx: B.ones(n_rows) for idx in obs_centered}

        for s0 in range(0, n_rows, chunk):
            e0 = min(n_rows, s0 + chunk)
            b_len = e0 - s0
            xwa_b = {idx: obs_z[idx][s0:e0] @ was_m[idx] for idx in obs_centered}
            p_all_b = B.broadcast_to(prior_prec[None, :, :], (b_len, k, k))
            rhs_all_b = B.zeros((b_len, k))
            for idx in obs_centered:
                ro_i, at_i = row_obs_d[idx], atpa_d[idx]
                if ro_i is not None and at_i is not None:
                    p_all_b = p_all_b + B.to_float(ro_i[s0:e0])[:, None, None] * at_i[None, :, :]
                else:
                    af_i = aa_flats[idx]
                    assert af_i is not None
                    mf = B.to_float(masks[idx][s0:e0])
                    p_all_b = p_all_b + (mf @ af_i).reshape(b_len, k, k)
                rhs_all_b = rhs_all_b + xwa_b[idx]
            cands_b = [B.bmm_vec(B.inv(p_all_b), rhs_all_b)]
            if len(obs_centered) >= 2:
                for idx in obs_centered:
                    ro_i, at_i = row_obs_d[idx], atpa_d[idx]
                    if ro_i is not None and at_i is not None:
                        p_one = prior_prec[None, :, :] + B.to_float(ro_i[s0:e0])[:, None, None] * at_i[None, :, :]
                    else:
                        af_i = aa_flats[idx]
                        assert af_i is not None
                        mf = B.to_float(masks[idx][s0:e0])
                        p_one = prior_prec[None, :, :] + (mf @ af_i).reshape(b_len, k, k)
                    cands_b.append(B.bmm_vec(B.inv(p_one), xwa_b[idx]))

            lps_b = []
            for s_c in cands_b:
                lp = -0.5 * B.sum((s_c @ prior_prec) * s_c, axis=1)
                for idx in obs_centered:
                    mk_b = masks[idx][s0:e0]
                    res = B.where(mk_b, obs_z[idx][s0:e0] - s_c @ a_list[idx].T, 0.0)
                    q = B.sum((res * res) * pinvs_m[idx][None, :], axis=1)
                    d_b = d_act_rows[idx][s0:e0]
                    lp = lp - B.where(d_b > 0.0, 0.5 * (nu + d_b) * B.log1p(q / nu), 0.0)
                lps_b.append(lp)

            cand_stack = B.stack(cands_b, axis=0)
            best_idx = B.argmax(B.stack(lps_b, axis=1), axis=1)
            mean_b = cand_stack[best_idx, B.arange(b_len, as_int=True)]

            w_b: dict[int, Any] = {}
            for idx in obs_centered:
                mk_b = masks[idx][s0:e0]
                res = B.where(mk_b, obs_z[idx][s0:e0] - mean_b @ a_list[idx].T, 0.0)
                q = B.sum((res * res) * pinvs_m[idx][None, :], axis=1)
                d_b = d_act_rows[idx][s0:e0]
                w_b[idx] = B.where(d_b > 0.0, (nu + d_b) / B.clip(nu + q, min_val=1e-12), float("nan"))

            cov_b = B.broadcast_to(prior_cov[None, :, :], (b_len, k, k))
            for _ in range(n_irls):
                w_stack = B.stack([w_b[idx] for idx in obs_centered], axis=1)
                ge2 = B.sum(B.to_float(B.isfinite(w_stack)), axis=1) >= 2.0
                w_pr_b = B.ones(b_len)
                if B.any(ge2):
                    w_pr_b[ge2] = B.clip(B.nanmedian(w_stack[ge2], axis=1), min_val=1e-6, max_val=1.0)
                p_b = w_pr_b[:, None, None] * prior_prec[None, :, :]
                rhs_b = B.zeros((b_len, k))
                for idx in obs_centered:
                    wb_clean = B.where(B.isfinite(w_b[idx]), w_b[idx], 0.0)
                    ro_i, at_i = row_obs_d[idx], atpa_d[idx]
                    if ro_i is not None and at_i is not None:
                        p_b = p_b + (B.to_float(ro_i[s0:e0]) * wb_clean)[:, None, None] * at_i[None, :, :]
                    else:
                        af_i = aa_flats[idx]
                        assert af_i is not None
                        mf = B.to_float(masks[idx][s0:e0])
                        p_b = p_b + ((mf * wb_clean[:, None]) @ af_i).reshape(b_len, k, k)
                    rhs_b = rhs_b + wb_clean[:, None] * xwa_b[idx]
                cov_b = B.inv(p_b)
                cov_b = 0.5 * (cov_b + B.swapaxes(cov_b, 1, 2))
                mean_b = B.bmm_vec(cov_b, rhs_b)
                cov_flat = cov_b.reshape(b_len, k * k)
                for idx in obs_centered:
                    mk_b = masks[idx][s0:e0]
                    res = B.where(mk_b, obs_z[idx][s0:e0] - mean_b @ a_list[idx].T, 0.0)
                    quad = B.sum((res * res) * pinvs_m[idx][None, :], axis=1)
                    ro_i, at_i = row_obs_d[idx], atpa_d[idx]
                    if ro_i is not None and at_i is not None:
                        tr_c = B.where(ro_i[s0:e0], cov_flat @ at_i.reshape(k * k), 0.0)
                    else:
                        af_i = aa_flats[idx]
                        assert af_i is not None
                        tr_c = B.sum((cov_flat @ af_i.T) * B.to_float(mk_b), axis=1)
                    d_b = d_act_rows[idx][s0:e0]
                    w_b[idx] = B.where(d_b > 0.0, (nu + d_b) / B.clip(nu + quad + tr_c, min_val=1e-12), float("nan"))

            mean_out[s0:e0] = mean_b
            cov_n[s0:e0] = cov_b
            std_out[s0:e0] = B.sqrt(B.clip(B.batch_diag(cov_b), min_val=1e-12))
            cov_sum = cov_sum + B.sum(cov_b, axis=0)
            for idx in obs_centered:
                weights_out[idx][s0:e0] = B.where(B.isfinite(w_b[idx]), w_b[idx], 1.0)

        return mean_out, cov_sum / float(n_rows), cov_n, std_out, weights_out

    if student_t_df is None:
        prec = B.clone(prior_prec)
        rhs = B.zeros((n_rows, k))
        for idx, xc in obs_centered.items():
            a = a_list[idx]
            pw = psi_w_list[idx]
            pinv = B.where(B.isfinite(pw) & (pw > 0.0), 1.0 / pw, 0.0)
            wa = a * pinv[:, None]
            prec = prec + a.T @ wa
            rhs = rhs + xc @ wa
        cov = B.inv(prec)
        mean = rhs @ cov
        base_std = B.broadcast_to(B.sqrt(B.clip(B.diag_vec(cov), min_val=1e-12))[None, :], (n_rows, k))
        return mean, cov, None, base_std, None

    nu = float(student_t_df)
    if nu <= 0.0 or not math.isfinite(nu):
        raise ValueError(f"`student_t_df` must be finite and > 0, got {student_t_df!r}.")

    base_atpa, base_atpa_flat, base_wa, d_active, pinvs = {}, {}, {}, {}, {}
    prec_all = B.clone(prior_prec)
    for idx in obs_centered:
        a = a_list[idx]
        pw = psi_w_list[idx]
        pinv = B.where(B.isfinite(pw) & (pw > 0.0), 1.0 / pw, 0.0)
        wa = a * pinv[:, None]
        atpa = a.T @ wa
        base_wa[idx] = wa
        base_atpa[idx] = atpa
        base_atpa_flat[idx] = atpa.reshape(k * k)
        pinvs[idx] = pinv
        d_active[idx] = B.scalar(B.sum(B.to_float(pinv > 0.0)))
        prec_all = prec_all + atpa

    inv_prec_all = B.inv(prec_all)
    inv_prec_single = {idx: B.inv(prior_prec + base_atpa[idx]) for idx in obs_centered}

    mean_out = B.empty((n_rows, k))
    cov_n = B.empty((n_rows, k, k))
    std_out = B.empty((n_rows, k))
    cov_sum = B.zeros((k, k))
    weights_out = {idx: B.empty(n_rows) for idx in obs_centered}

    chunk = B.chunk_size(n_rows, k * k)
    for s0 in range(0, n_rows, chunk):
        e0 = min(n_rows, s0 + chunk)
        b_len = e0 - s0
        obs_b = {idx: obs_centered[idx][s0:e0] for idx in obs_centered}
        xwa_b = {idx: obs_b[idx] @ base_wa[idx] for idx in obs_centered}
        rhs_all_b = B.zeros((b_len, k))
        for val_b in xwa_b.values():
            rhs_all_b = rhs_all_b + val_b
        cands_b = [rhs_all_b @ inv_prec_all]
        if len(obs_centered) >= 2:
            for idx in obs_centered:
                cands_b.append(xwa_b[idx] @ inv_prec_single[idx])

        lps_b = []
        for s_c in cands_b:
            lp = -0.5 * B.sum((s_c @ prior_prec) * s_c, axis=1)
            for idx in obs_centered:
                res = obs_b[idx] - s_c @ a_list[idx].T
                q = B.sum((res * res) * pinvs[idx][None, :], axis=1)
                lp = lp - 0.5 * (nu + d_active[idx]) * B.log1p(q / nu)
            lps_b.append(lp)

        cand_stack = B.stack(cands_b, axis=0)
        best_idx = B.argmax(B.stack(lps_b, axis=1), axis=1)
        mean_b = cand_stack[best_idx, B.arange(b_len, as_int=True)]

        w_b = {}
        for idx in obs_centered:
            res = obs_b[idx] - mean_b @ a_list[idx].T
            q = B.sum((res * res) * pinvs[idx][None, :], axis=1)
            w_b[idx] = (nu + d_active[idx]) / (nu + q)

        cov_b = B.broadcast_to(prior_cov[None, :, :], (b_len, k, k))
        for _ in range(n_irls):
            w_pr_b = (
                B.clip(B.median(B.stack([w_b[idx] for idx in obs_centered], axis=1), axis=1), min_val=1e-6, max_val=1.0)
                if len(obs_centered) >= 2
                else B.ones(b_len)
            )
            p_b = w_pr_b[:, None, None] * prior_prec[None, :, :]
            rhs_b = B.zeros((b_len, k))
            for idx in obs_centered:
                wb_i = w_b[idx]
                p_b = p_b + wb_i[:, None, None] * base_atpa[idx][None, :, :]
                rhs_b = rhs_b + wb_i[:, None] * xwa_b[idx]
            cov_b = B.inv(p_b)
            mean_b = B.bmm_vec(cov_b, rhs_b)
            cov_flat = cov_b.reshape(b_len, k * k)
            for idx in obs_centered:
                res = obs_b[idx] - mean_b @ a_list[idx].T
                quad = B.sum((res * res) * pinvs[idx][None, :], axis=1)
                tr_c = cov_flat @ base_atpa_flat[idx]
                w_b[idx] = (nu + d_active[idx]) / (nu + quad + tr_c)

        mean_out[s0:e0] = mean_b
        cov_n[s0:e0] = cov_b
        std_out[s0:e0] = B.sqrt(B.clip(B.batch_diag(cov_b), min_val=1e-12))
        cov_sum = cov_sum + B.sum(cov_b, axis=0)
        for idx in obs_centered:
            weights_out[idx][s0:e0] = w_b[idx]

    return mean_out, cov_sum / float(n_rows), cov_n, std_out, weights_out
