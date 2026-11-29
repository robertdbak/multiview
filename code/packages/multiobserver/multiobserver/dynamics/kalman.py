"""Kalman-RTS smoother, Shumway-Stoffer EM, and backend-agnostic Student-t MPCCA EM."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..backend import ArrayBackend
from ..units import isotropize_pairs


def expm(mat: np.ndarray) -> np.ndarray:
    """Scaling-and-squaring order-(6, 6) Pade matrix exponential (Higham 2005)."""
    m = np.asarray(mat, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"`expm` expects a square 2D matrix, got shape {m.shape}.")
    if not np.all(np.isfinite(m)):
        raise ValueError("`expm` expects a strictly finite matrix.")
    n = m.shape[0]
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)
    max_abs = float(np.max(np.abs(m)))
    if max_abs == 0.0:
        return np.eye(n, dtype=np.float64)
    norm_est = float(np.max(np.sum(np.abs(m), axis=1)))
    log2_norm = math.log2(norm_est) if math.isfinite(norm_est) else (math.log2(max_abs) + math.log2(float(n)))
    s = max(0, int(math.ceil(log2_norm + 1.0)))
    a = np.ldexp(m, -s)
    eye = np.eye(n, dtype=np.float64)
    a2 = a @ a
    a4 = a2 @ a2
    a6 = a4 @ a2
    b0, b1, b2, b3, b4, b5, b6 = (
        1.0,
        0.5,
        5.0 / 44.0,
        1.0 / 66.0,
        1.0 / 792.0,
        1.0 / 15840.0,
        1.0 / 665280.0,
    )
    v = b0 * eye + b2 * a2 + b4 * a4 + b6 * a6
    u = a @ (b1 * eye + b3 * a2 + b5 * a4)
    r = np.linalg.solve(v - u, v + u)
    for _ in range(s):
        r = r @ r
    return r


def normalize_runs(runs: Optional[Sequence[object]], n_rows: int) -> Optional[list[object]]:
    """Normalize `runs` (including 1D arrays or scalar-tensor sequences) to hashable Python keys."""
    if runs is None:
        return None
    if isinstance(runs, (str, bytes, bytearray)):
        raise ValueError("`runs` must be a 1D sequence of run identifiers, not a string.")
    seq: Any = runs.detach().cpu().numpy() if (hasattr(runs, "detach") and hasattr(runs, "cpu")) else runs
    if isinstance(seq, np.ndarray) and seq.ndim != 1:
        raise ValueError(f"`runs` must be 1D, got shape {seq.shape}.")
    if len(seq) != n_rows:
        raise ValueError(f"`runs` length {len(seq)} does not match row count {n_rows}.")
    out: list[object] = []
    for g in seq:
        if isinstance(g, np.ndarray):
            if g.ndim != 0:
                raise ValueError("`runs` elements must be scalar identifiers.")
            out.append(g.item())
        elif isinstance(g, np.generic) or (hasattr(g, "item") and not isinstance(g, (str, bytes, bytearray))):
            out.append(g.item())  # type: ignore[union-attr]
        else:
            out.append(g)
    return out


def parse_run_slices(runs: Optional[Sequence[object]], n_rows: int) -> list[np.ndarray]:
    """Split row indices into contiguous trajectory segments, rejecting interleaved run IDs."""
    if n_rows < 0:
        raise ValueError(f"`n_rows` must be >= 0, got {n_rows}.")
    clean = normalize_runs(runs, n_rows)
    if clean is None:
        return [np.arange(n_rows, dtype=np.int64)] if n_rows > 0 else []
    if n_rows == 0:
        return []
    segs: list[np.ndarray] = []
    start = 0
    seen_completed: set[object] = set()
    cur_key = clean[0]
    for i in range(1, n_rows):
        k_i = clean[i]
        if k_i != cur_key:
            if k_i in seen_completed:
                raise ValueError(
                    f"Non-contiguous run ID {k_i!r} at row {i}; sort rows by `(run, time)` first."
                )
            segs.append(np.arange(start, i, dtype=np.int64))
            seen_completed.add(cur_key)
            cur_key = k_i
            start = i
    segs.append(np.arange(start, n_rows, dtype=np.int64))
    return segs


def fit_student_t_mpcca(
    B: ArrayBackend,
    mats_int: list[Any],
    pairs_list: Sequence[tuple[tuple[int, int], ...]],
    k: int,
    student_t_df: float,
    *,
    n_iter: int = 40,
    reg: float = 1e-4,
) -> tuple[list[Any], list[Any], list[Any], list[float]]:
    """Liu & Rubin (1995) Multivariate Student-t_nu MPCCA EM on `ArrayBackend`."""
    df = float(student_t_df)
    n_rows = int(mats_int[0].shape[0])
    eye_k = B.eye(k)

    means: list[Any] = []
    scales: list[Any] = []
    z_blocks: list[Any] = []

    for arr, pairs in zip(mats_int, pairs_list):
        d_m = int(arr.shape[1])
        pair_cols = {c for p in pairs for c in p}
        med = B.median(arr, axis=0)
        mad = 1.4826 * B.median(B.abs(arr - med[None, :]), axis=0)
        sd = B.std(arr, axis=0, ddof=0)

        mu_np = B.to_numpy(med).copy()
        mad_np = B.to_numpy(mad)
        sd_np = B.to_numpy(sd)
        sc_np = np.ones(d_m, dtype=np.float64)
        for c in range(d_m):
            if c in pair_cols:
                mu_np[c] = 0.0
                sc_np[c] = float(sd_np[c]) if sd_np[c] > 1e-15 else 1.0
            elif mad_np[c] > max(1e-15, 1e-6 * float(sd_np[c])):
                sc_np[c] = float(mad_np[c])
            elif sd_np[c] > 1e-15:
                sc_np[c] = float(sd_np[c])
            else:
                sc_np[c] = 1.0
        for c0, c1 in pairs:
            rms = B.scalar(B.sqrt(0.5 * B.mean(arr[:, c0] ** 2 + arr[:, c1] ** 2)))
            if rms > 1e-15:
                sc_np[c0] = sc_np[c1] = rms

        mu = B.asarray(mu_np)
        sc = B.asarray(sc_np)
        z = (arr - mu[None, :]) / sc[None, :]
        quad0 = B.sum(z * z, axis=1)
        w0 = (df + float(d_m)) / B.clip(df + quad0, min_val=1e-12)
        means.append(mu)
        scales.append(sc)
        z_blocks.append(z * B.sqrt(w0)[:, None])

    z_concat = B.cat(z_blocks, axis=1)
    u_top, s_svd, vt_svd = B.fast_left_svd_u(z_concat, k)
    r_avail = int(u_top.shape[1])

    a_list: list[Any] = []
    psi_list: list[Any] = []
    col_off = 0
    s_top = s_svd[:r_avail] / math.sqrt(float(max(1, n_rows)))
    for arr, sc, pairs in zip(mats_int, scales, pairs_list):
        d_m = int(arr.shape[1])
        a_init = B.zeros((d_m, k))
        a_sub = (vt_svd[:r_avail, col_off : col_off + d_m].T * s_top[None, :]) * (0.7 * sc[:, None])
        a_init[:, :r_avail] = a_sub
        psi_init = isotropize_pairs(B, 0.5 * (sc * sc), pairs)
        a_list.append(a_init)
        psi_list.append(B.clip(psi_init, min_val=1e-30))
        col_off += d_m

    m_post = B.zeros((n_rows, k))
    m_post[:, :r_avail] = u_top * math.sqrt(float(n_rows))
    p_post = B.broadcast_to(eye_k[None, :, :], (n_rows, k, k))
    ll_hist: list[float] = []

    for _ in range(max(1, int(n_iter))):
        j_all = B.zeros((n_rows, k, k))
        h_all = B.zeros((n_rows, k))
        w_views: list[Any] = []

        for arr, mu, a_m, psi in zip(mats_int, means, a_list, psi_list):
            d_m = int(arr.shape[1])
            pinv = 1.0 / B.clip(psi, min_val=1e-30)
            xc = arr - mu[None, :]
            res = xc - m_post @ a_m.T
            pa_t = B.matmul(p_post, a_m.T)
            lat_v = B.sum(pa_t * a_m.T[None, :, :], axis=1)
            quad = B.sum(((res * res) + lat_v) * pinv[None, :], axis=1)
            w_row = (df + float(d_m)) / B.clip(df + quad, min_val=1e-12)
            w_views.append(w_row)

            prec_mat = pinv[None, :] * w_row[:, None]
            h_all = h_all + (xc * prec_mat) @ a_m
            aa_flat = (a_m[:, :, None] * a_m[:, None, :]).reshape(d_m, k * k)
            j_all = j_all + (prec_mat @ aa_flat).reshape(n_rows, k, k)

        post_prec = eye_k[None, :, :] + j_all
        p_post = B.inv(post_prec)
        p_post = 0.5 * (p_post + B.swapaxes(p_post, 1, 2))
        m_post = B.bmm_vec(p_post, h_all)
        _, ld_post = B.slogdet(post_prec)
        ll_hist.append(-0.5 * B.scalar(B.sum(ld_post)))

        for m_i, (arr, pairs, w_row) in enumerate(zip(mats_int, pairs_list, w_views)):
            w_sum = max(1e-12, B.scalar(B.sum(w_row)))
            s_bar = (w_row @ m_post) / w_sum
            ds = m_post - s_bar[None, :]
            wp_sum = B.sum(p_post * w_row[:, None, None], axis=0)
            s_ss = ((ds * w_row[:, None]).T @ ds + wp_sum) / w_sum
            s_ss_inv = B.inv(s_ss + float(reg) * eye_k)
            x_bar = B.clone((w_row @ arr) / w_sum)
            for p0, p1 in pairs:
                x_bar[p0] = 0.0
                x_bar[p1] = 0.0
            dx = arr - x_bar[None, :]
            a_new = (((dx * w_row[:, None]).T @ ds) / w_sum) @ s_ss_inv
            mu_new = B.clone(x_bar - a_new @ s_bar)
            for p0, p1 in pairs:
                mu_new[p0] = 0.0
                mu_new[p1] = 0.0

            res_obs = arr - (mu_new[None, :] + m_post @ a_new.T)
            pa_new_t = B.matmul(p_post, a_new.T)
            lat_v = B.sum(pa_new_t * a_new.T[None, :, :], axis=1)
            psi_raw = B.sum(w_row[:, None] * (res_obs * res_obs + lat_v), axis=0) / float(n_rows)
            sc_floor = B.clip((scales[m_i] * scales[m_i]) * 1e-6, min_val=1e-30)
            psi_new = isotropize_pairs(B, B.maximum(sc_floor, psi_raw), pairs)

            means[m_i] = mu_new
            a_list[m_i] = a_new
            psi_list[m_i] = psi_new

    return means, a_list, psi_list, ll_hist


def kalman_rts_segment(
    j_obs: np.ndarray,
    h_obs: np.ndarray,
    f_mat: np.ndarray,
    b_mat: np.ndarray,
    c_vec: np.ndarray,
    q_mat: np.ndarray,
    mu0: np.ndarray,
    p0: np.ndarray,
    u_seg: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Information-form forward Kalman filter + backward RTS smoother on one trajectory `(T, K)`."""
    t_len, k = h_obs.shape
    eye_k = np.eye(k, dtype=np.float64)

    m_pred = np.zeros((t_len, k), dtype=np.float64)
    p_pred = np.zeros((t_len, k, k), dtype=np.float64)
    m_filt = np.zeros((t_len, k), dtype=np.float64)
    p_filt = np.zeros((t_len, k, k), dtype=np.float64)

    cur_m = mu0.copy()
    cur_p = 0.5 * (p0 + p0.T) + 1e-9 * eye_k
    ll_acc = 0.0

    for t in range(t_len):
        m_pred[t] = cur_m
        p_pred[t] = cur_p

        p_pred_inv = np.linalg.inv(cur_p + 1e-9 * eye_k)
        post_prec = 0.5 * (p_pred_inv + p_pred_inv.T) + j_obs[t]
        p_t = np.linalg.inv(post_prec + 1e-10 * eye_k)
        p_t = 0.5 * (p_t + p_t.T)
        m_t = p_t @ (p_pred_inv @ cur_m + h_obs[t])

        m_filt[t] = m_t
        p_filt[t] = p_t

        sign, ld = np.linalg.slogdet(eye_k + cur_p @ j_obs[t])
        if sign > 0:
            ll_acc -= 0.5 * float(ld)

        if t + 1 < t_len:
            u_term = (b_mat @ u_seg[t]) if (u_seg is not None and b_mat.shape[1] > 0) else 0.0
            cur_m = f_mat @ m_t + u_term + c_vec
            cur_p = f_mat @ p_t @ f_mat.T + q_mat
            cur_p = 0.5 * (cur_p + cur_p.T) + 1e-9 * eye_k

    if t_len <= 1:
        return m_filt, p_filt, np.zeros((0, k, k), dtype=np.float64), ll_acc

    m_smooth = m_filt.copy()
    p_smooth = p_filt.copy()
    p_lag1 = np.zeros((t_len - 1, k, k), dtype=np.float64)

    for t in range(t_len - 2, -1, -1):
        p_next_inv = np.linalg.inv(p_pred[t + 1] + 1e-9 * eye_k)
        g_t = p_filt[t] @ f_mat.T @ p_next_inv
        m_smooth[t] = m_filt[t] + g_t @ (m_smooth[t + 1] - m_pred[t + 1])
        p_s = p_filt[t] + g_t @ (p_smooth[t + 1] - p_pred[t + 1]) @ g_t.T
        p_smooth[t] = 0.5 * (p_s + p_s.T) + 1e-10 * eye_k
        p_lag1[t] = p_smooth[t + 1] @ g_t.T

    return m_smooth, p_smooth, p_lag1, ll_acc


def run_rts_full(
    j_obs: np.ndarray,
    h_obs: np.ndarray,
    run_slices: Sequence[np.ndarray],
    controls: Optional[np.ndarray],
    f_mat: np.ndarray,
    b_mat: np.ndarray,
    c_vec: np.ndarray,
    q_mat: np.ndarray,
    mu0: np.ndarray,
    p0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run `kalman_rts_segment` independently across all trajectory runs."""
    n_rows, k = h_obs.shape
    ms_out = np.zeros((n_rows, k), dtype=np.float64)
    ps_out = np.zeros((n_rows, k, k), dtype=np.float64)
    for ix in run_slices:
        u_seg = controls[ix] if controls is not None else None
        ms, ps, _, _ = kalman_rts_segment(
            j_obs[ix], h_obs[ix], f_mat, b_mat, c_vec, q_mat, mu0, p0, u_seg
        )
        ms_out[ix] = ms
        ps_out[ix] = ps
    return ms_out, ps_out


def fit_kalman_em(
    j_obs: np.ndarray,
    h_obs: np.ndarray,
    run_slices: Sequence[np.ndarray],
    controls: Optional[np.ndarray] = None,
    *,
    em_iter: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Shumway & Stoffer (1982) EM for linear state-space `s_{t+1} = F s_t + B u_t + c + w_t`."""
    k = h_obs.shape[1]
    d_u = controls.shape[1] if controls is not None else 0
    eye_k = np.eye(k, dtype=np.float64)

    f_mat = 0.90 * eye_k
    b_mat = np.zeros((k, d_u), dtype=np.float64)
    c_vec = np.zeros(k, dtype=np.float64)
    q_mat = 0.10 * eye_k
    mu0 = np.zeros(k, dtype=np.float64)
    p0 = eye_k.copy()

    dim_aug = k + d_u + 1
    reg_aug = np.eye(dim_aug, dtype=np.float64) * 1e-8

    for _ in range(max(1, int(em_iter))):
        m10 = np.zeros((k, dim_aug), dtype=np.float64)
        m00 = np.zeros((dim_aug, dim_aug), dtype=np.float64)
        s11 = np.zeros((k, k), dtype=np.float64)
        n_trans = 0

        m0_sum = np.zeros(k, dtype=np.float64)
        p0_sum = np.zeros((k, k), dtype=np.float64)

        for ix in run_slices:
            if len(ix) == 0:
                continue
            u_seg = controls[ix] if controls is not None else None
            ms, ps, plag, _ = kalman_rts_segment(
                j_obs[ix], h_obs[ix], f_mat, b_mat, c_vec, q_mat, mu0, p0, u_seg
            )
            m0_sum += ms[0]
            d0 = ms[0] - mu0
            p0_sum += ps[0] + np.outer(d0, d0)

            t_len = len(ix)
            if t_len < 2:
                continue
            n_trans += t_len - 1
            ms_prev = ms[:-1]
            ms_next = ms[1:]
            ps_prev_sum = np.sum(ps[:-1], axis=0)
            ps_next_sum = np.sum(ps[1:], axis=0)
            plag_sum = np.sum(plag, axis=0)

            s11 += ms_next.T @ ms_next + ps_next_sum
            m10[:, :k] += ms_next.T @ ms_prev + plag_sum
            m00[:k, :k] += ms_prev.T @ ms_prev + ps_prev_sum

            ones_col = np.ones((t_len - 1, 1), dtype=np.float64)
            tail = np.hstack([u_seg[:-1], ones_col]) if (u_seg is not None and d_u > 0) else ones_col

            m10[:, k:] += ms_next.T @ tail
            st_tail = ms_prev.T @ tail
            m00[:k, k:] += st_tail
            m00[k:, :k] += st_tail.T
            m00[k:, k:] += tail.T @ tail

        n_runs = max(1, sum(1 for ix in run_slices if len(ix) > 0))
        mu0 = m0_sum / float(n_runs)
        p0_avg = p0_sum / float(n_runs)
        p0 = 0.5 * (p0_avg + p0_avg.T) + 1e-6 * eye_k

        if n_trans < 1:
            break

        theta = np.linalg.solve(m00 + reg_aug, m10.T).T
        f_mat = theta[:, :k]
        b_mat = theta[:, k : k + d_u]
        c_vec = theta[:, -1]

        q_raw = (s11 - theta @ m10.T - m10 @ theta.T + theta @ m00 @ theta.T) / float(n_trans)
        q_sym = 0.5 * (q_raw + q_raw.T)
        vals_q, vecs_q = np.linalg.eigh(q_sym)
        q_mat = (vecs_q * np.maximum(vals_q, 1e-6)[None, :]) @ vecs_q.T
        q_mat = 0.5 * (q_mat + q_mat.T)

    return f_mat, b_mat, c_vec, q_mat, mu0, p0
