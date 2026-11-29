"""Streamed Gram (`N >= D`), Sparse Gram, and Dual-Gram (`D > N`) cross-observer CCA compression.

Computes exact full-dimensional SI-standardization, Gram/Dual-Gram eigenspectra, Wachter-gated
cross-observer `CCA(Z_m, Z_{-m})`, and orthogonal residual eigen-modes in bounded memory chunks
on `ArrayBackend` — supporting sparse CSR/CSC views and `LazyMatrix2D` without ever pre-truncating
raw channels or allocating `(N, D)` `float64` workspaces on GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

from ..backend.base import ArrayBackend
from ..units import LazyMatrix2D
from .lazy_ops import LazyViewOp


@dataclass
class _ViewSpectralState:
    mat: Any
    sp_raw: Optional[Any]
    n_rows: int
    d_m: int
    mu0: Any
    sc0: Any
    act0: Any
    tall_gram: Optional[Any]  # (d_m, d_m) when n_rows >= d_m
    dual_gram: Optional[Any]  # (n_rows, n_rows) when d_m > n_rows
    s_desc: Any  # all singular values descending
    v_desc: Optional[Any]  # (d_m, d_m) all right singular vectors when tall
    u_desc: Optional[Any]  # (n_rows, n_rows) all left singular vectors when wide
    n_keep: int
    s2_keep: Any
    sx_keep: Any
    v_keep: Optional[Any]
    u_keep: Optional[Any]
    proj_w: Optional[Any]  # (d_m, n_keep) = v_keep / sqrt(s2 + lam) when tall
    u_whitened: Optional[Any]  # (n_rows, n_keep) when wide or small


def _row_chunk_z(B: ArrayBackend, mat: Any, mu0: Any, sc0: Any, act_f: Any, s0: int, e0: int) -> Any:
    blk = mat.row_chunk(B, s0, e0) if isinstance(mat, LazyMatrix2D) else mat[s0:e0]
    return ((blk - mu0[None, :]) / sc0[None, :]) * act_f[None, :]


def _col_chunk_z(B: ArrayBackend, mat: Any, mu0: Any, sc0: Any, act_f: Any, c0: int, c1: int) -> Any:
    blk = mat.col_chunk(B, c0, c1) if isinstance(mat, LazyMatrix2D) else mat[:, c0:c1]
    return ((blk - mu0[c0:c1][None, :]) / sc0[c0:c1][None, :]) * act_f[c0:c1][None, :]


def _wachter_cca_edge(n_keep: int, q_peer_dim: int, n_rows: int) -> float:
    denom = float(max(2, n_rows))
    p = n_keep / denom
    q = q_peer_dim / denom
    if p <= 0.0 or q <= 0.0:
        return 1.0
    if p + q >= 0.98:
        scale = 0.98 / (p + q)
        p *= scale
        q *= scale
    p = min(0.979, p)
    q = min(0.979, q)
    return min(0.9999, math.sqrt(p * max(0.0, 1.0 - q)) + math.sqrt(q * max(0.0, 1.0 - p)))


def _cca_left_svd(B: ArrayBackend, cca_op: Any) -> tuple[Any, Any]:
    """Return `(u_cca_desc, s_cca_desc)` of `cca_op` `(P, Q)` via symmetric Gram `eigh`."""
    p_dim, q_dim = int(cca_op.shape[0]), int(cca_op.shape[1])
    if max(p_dim, q_dim) <= 256:
        u_c, s_c, _ = B.svd(cca_op)
        return u_c, s_c
    if p_dim <= q_dim:
        g_c = cca_op @ cca_op.T
        evals, evecs = B.eigh(0.5 * (g_c + g_c.T))
        s_desc = B.sqrt(B.clip(B.flip(evals, 0), min_val=0.0))
        u_desc = B.flip(evecs, 1)
        return u_desc, s_desc
    g_c = cca_op.T @ cca_op
    evals, v_eig = B.eigh(0.5 * (g_c + g_c.T))
    s_desc = B.sqrt(B.clip(B.flip(evals, 0), min_val=0.0))
    v_desc = B.flip(v_eig, 1)
    k_pos = min(p_dim, int(v_desc.shape[1]))
    u_top = (cca_op @ v_desc[:, :k_pos]) / B.clip(s_desc[:k_pos], min_val=1e-12)[None, :]
    q_u, _ = B.qr(u_top)
    return q_u[:, :k_pos], s_desc[:k_pos]


def _build_spectral_state(B: ArrayBackend, mat: Any) -> _ViewSpectralState:
    n_rows, d_m = int(mat.shape[0]), int(mat.shape[1])
    is_lazy = isinstance(mat, LazyMatrix2D)
    sp_raw = mat.sparse_raw_matrix() if is_lazy else None

    if not is_lazy and max(n_rows, d_m) <= 512 and n_rows * d_m <= 262_144:
        mu0 = B.mean(mat, axis=0)
        sd0 = B.std(mat - mu0[None, :], axis=0, ddof=0)
        act0 = sd0 > 1e-12
        act_f = B.to_float(act0)
        sc0 = B.where(act0, sd0, 1.0)
        z = ((mat - mu0[None, :]) / sc0[None, :]) * act_f[None, :]
        ux, sx, vtx = B.svd(z)
        s2 = sx * sx
        floor = max(1e-10, 1e-3 * B.scalar(B.amax(s2))) if B.size(s2) > 0 else 1.0
        keep = s2 > floor
        if B.any(keep):
            s2_k, sx_k = s2[keep], sx[keep]
            v_k = vtx[keep, :].T
            lam = 0.05 * B.scalar(B.median(s2_k))
            uw = ux[:, keep] * (sx_k / B.sqrt(s2_k + lam))[None, :]
            pw = v_k * (1.0 / B.sqrt(s2_k + lam))[None, :]
            uk = ux[:, keep]
        else:
            s2_k, sx_k = B.zeros(0), B.zeros(0)
            v_k, uk, uw, pw = B.zeros((d_m, 0)), B.zeros((n_rows, 0)), B.zeros((n_rows, 0)), B.zeros((d_m, 0))
        return _ViewSpectralState(
            mat=mat, sp_raw=None, n_rows=n_rows, d_m=d_m, mu0=mu0, sc0=sc0, act0=act0,
            tall_gram=(z.T @ z if n_rows >= d_m else None),
            dual_gram=(z @ z.T if d_m > n_rows else None),
            s_desc=sx, v_desc=vtx.T, u_desc=ux, n_keep=int(s2_k.shape[0]),
            s2_keep=s2_k, sx_keep=sx_k, v_keep=v_k, u_keep=uk, proj_w=pw, u_whitened=uw,
        )

    if n_rows >= d_m:
        r_step = max(512, min(n_rows, 33_554_432 // max(1, d_m)))
        if sp_raw is not None:
            mu0 = B.asarray(np.asarray(sp_raw.mean(axis=0), dtype=np.float64).ravel())
        else:
            sum_x = B.zeros(d_m)
            for s0 in range(0, n_rows, r_step):
                e0 = min(n_rows, s0 + r_step)
                blk = mat.row_chunk(B, s0, e0) if is_lazy else mat[s0:e0]
                sum_x = sum_x + B.sum(blk, axis=0)
            mu0 = sum_x / float(n_rows)
        raw_g = B.zeros((d_m, d_m))
        for s0 in range(0, n_rows, r_step):
            e0 = min(n_rows, s0 + r_step)
            blk = mat.row_chunk(B, s0, e0) if is_lazy else mat[s0:e0]
            dx = blk - mu0[None, :]
            raw_g = raw_g + dx.T @ dx
        sd0 = B.sqrt(B.clip(B.diag_vec(raw_g) / float(n_rows), min_val=0.0))
        act0 = sd0 > 1e-12
        inv_sc = B.to_float(act0) / B.where(act0, sd0, 1.0)
        sc0 = B.where(act0, sd0, 1.0)
        gram = 0.5 * ((raw_g * (inv_sc[:, None] * inv_sc[None, :])) + (raw_g * (inv_sc[:, None] * inv_sc[None, :])).T)
        evals, evecs = B.eigh(gram)
        s2_desc = B.clip(B.flip(evals, 0), min_val=0.0)
        s_desc = B.sqrt(s2_desc)
        v_desc = B.flip(evecs, 1)
        floor = max(1e-10, 1e-3 * B.scalar(s2_desc[0])) if B.size(s2_desc) > 0 else 1.0
        keep = s2_desc > floor
        if B.any(keep):
            s2_k, sx_k = s2_desc[keep], s_desc[keep]
            v_k = v_desc[:, keep]
            lam = 0.05 * B.scalar(B.median(s2_k))
            pw = v_k * (1.0 / B.sqrt(s2_k + lam))[None, :]
        else:
            s2_k, sx_k, v_k, pw = B.zeros(0), B.zeros(0), B.zeros((d_m, 0)), B.zeros((d_m, 0))
        return _ViewSpectralState(
            mat=mat, sp_raw=sp_raw, n_rows=n_rows, d_m=d_m, mu0=mu0, sc0=sc0, act0=act0,
            tall_gram=gram, dual_gram=None, s_desc=s_desc, v_desc=v_desc, u_desc=None,
            n_keep=int(s2_k.shape[0]), s2_keep=s2_k, sx_keep=sx_k, v_keep=v_k, u_keep=None,
            proj_w=pw, u_whitened=None,
        )

    # Wide regime: d_m > n_rows -> Dual Gram K = Z @ Z^T of shape (n_rows, n_rows)
    if sp_raw is not None:
        mu_np = np.asarray(sp_raw.mean(axis=0), dtype=np.float64).ravel()
        sq_mean_np = np.asarray(sp_raw.multiply(sp_raw).mean(axis=0), dtype=np.float64).ravel()
        sd_np = np.sqrt(np.maximum(0.0, sq_mean_np - mu_np * mu_np))
        act_np = sd_np > 1e-12
        sc_np = np.where(act_np, sd_np, 1.0)
        mu0, sc0, act0 = B.asarray(mu_np), B.asarray(sc_np), B.as_bool(act_np)
    else:
        r_step = max(512, min(n_rows, 33_554_432 // max(1, d_m)))
        sum_x = B.zeros(d_m)
        for s0 in range(0, n_rows, r_step):
            e0 = min(n_rows, s0 + r_step)
            blk = mat.row_chunk(B, s0, e0) if is_lazy else mat[s0:e0]
            sum_x = sum_x + B.sum(blk, axis=0)
        mu0 = sum_x / float(n_rows)
        sq_sum = B.zeros(d_m)
        for s0 in range(0, n_rows, r_step):
            e0 = min(n_rows, s0 + r_step)
            blk = mat.row_chunk(B, s0, e0) if is_lazy else mat[s0:e0]
            dx = blk - mu0[None, :]
            sq_sum = sq_sum + B.sum(dx * dx, axis=0)
        sd0 = B.sqrt(B.clip(sq_sum / float(n_rows), min_val=0.0))
        act0 = sd0 > 1e-12
        sc0 = B.where(act0, sd0, 1.0)
    act_f = B.to_float(act0)
    c_step = max(512, min(d_m, 33_554_432 // max(1, n_rows)))
    k_dual = B.zeros((n_rows, n_rows))
    for c0 in range(0, d_m, c_step):
        c1 = min(d_m, c0 + c_step)
        zc = _col_chunk_z(B, mat, mu0, sc0, act_f, c0, c1)
        k_dual = k_dual + zc @ zc.T
    k_dual = 0.5 * (k_dual + k_dual.T)

    evals, u_eig = B.eigh(k_dual)
    s2_desc = B.clip(B.flip(evals, 0), min_val=0.0)
    s_desc = B.sqrt(s2_desc)
    u_desc = B.flip(u_eig, 1)
    floor = max(1e-10, 1e-3 * B.scalar(s2_desc[0])) if B.size(s2_desc) > 0 else 1.0
    keep = s2_desc > floor
    if B.any(keep):
        s2_k, sx_k = s2_desc[keep], s_desc[keep]
        u_k = u_desc[:, keep]
        lam = 0.05 * B.scalar(B.median(s2_k))
        uw = u_k * (sx_k / B.sqrt(s2_k + lam))[None, :]
    else:
        s2_k, sx_k, u_k, uw = B.zeros(0), B.zeros(0), B.zeros((n_rows, 0)), B.zeros((n_rows, 0))
    return _ViewSpectralState(
        mat=mat, sp_raw=sp_raw, n_rows=n_rows, d_m=d_m, mu0=mu0, sc0=sc0, act0=act0,
        tall_gram=None, dual_gram=k_dual, s_desc=s_desc, v_desc=None, u_desc=u_desc,
        n_keep=int(s2_k.shape[0]), s2_keep=s2_k, sx_keep=sx_k, v_keep=None, u_keep=u_k,
        proj_w=None, u_whitened=uw,
    )


def _whitened_row_chunk(B: ArrayBackend, st: _ViewSpectralState, s0: int, e0: int) -> Any:
    if st.n_keep == 0:
        return B.zeros((e0 - s0, 0))
    if st.u_whitened is not None:
        return st.u_whitened[s0:e0]
    assert st.proj_w is not None
    zb = _row_chunk_z(B, st.mat, st.mu0, st.sc0, B.to_float(st.act0), s0, e0)
    return zb @ st.proj_w


def _pairwise_whitened_cross(B: ArrayBackend, si: _ViewSpectralState, sj: _ViewSpectralState) -> Any:
    """Compute `(U_{i,w})^T @ U_{j,w}` via sparse-times-dense when sparse tall, else chunked GEMM."""
    if si.u_whitened is not None and sj.u_whitened is not None:
        return si.u_whitened.T @ sj.u_whitened
    r_step = max(512, min(si.n_rows, 33_554_432 // max(1, max(si.d_m, sj.d_m))))
    acc = B.zeros((si.n_keep, sj.n_keep))
    for s0 in range(0, si.n_rows, r_step):
        e0 = min(si.n_rows, s0 + r_step)
        acc = acc + _whitened_row_chunk(B, si, s0, e0).T @ _whitened_row_chunk(B, sj, s0, e0)
    return acc


def _top_right_vectors_from_state(B: ArrayBackend, st: _ViewSpectralState, r_target: int) -> Any:
    s0 = B.scalar(st.s_desc[0]) if B.size(st.s_desc) > 0 else 0.0
    pos = int(B.scalar(B.sum(B.to_float(st.s_desc > max(1e-12, s0 * 1e-7))))) if B.size(st.s_desc) > 0 else 1
    if st.v_desc is not None:
        r = max(1, min(int(r_target), pos, int(st.v_desc.shape[1])))
        return B.clone(st.v_desc[:, :r])

    assert st.u_desc is not None
    r = max(1, min(int(r_target), pos, int(st.u_desc.shape[1])))
    u_top = st.u_desc[:, :r] / B.clip(st.s_desc[:r], min_val=1e-12)[None, :]
    if st.sp_raw is not None:
        u_np = B.to_numpy(u_top)
        u_cent = u_np - np.mean(u_np, axis=0, keepdims=True)
        inv_sc = B.to_numpy(B.to_float(st.act0) / st.sc0)
        v_np = np.asarray(st.sp_raw.T @ u_cent, dtype=np.float64) * inv_sc[:, None]
        q_v, _ = B.qr(B.asarray(v_np))
        return B.clone(q_v[:, :r])
    v_out = B.empty((st.d_m, r))
    act_f = B.to_float(st.act0)
    c_step = max(512, min(st.d_m, 33_554_432 // max(1, st.n_rows)))
    for c0 in range(0, st.d_m, c_step):
        c1 = min(st.d_m, c0 + c_step)
        zc = _col_chunk_z(B, st.mat, st.mu0, st.sc0, act_f, c0, c1)
        v_out[c0:c1] = zc.T @ u_top
    q_v, _ = B.qr(v_out)
    return B.clone(q_v[:, :r])


def _finish_compressor_from_cca(
    B: ArrayBackend,
    st: _ViewSpectralState,
    r_target: int,
    cca_op: Optional[Any],
    q_peer_dim: int,
) -> Any:
    if cca_op is not None and st.n_keep > 0 and q_peer_dim > 0:
        r_cross_cap = min(max(4, (3 * int(r_target)) // 4), int(r_target))
        u_cca, s_cca = _cca_left_svd(B, cca_op)
        edge_cca = _wachter_cca_edge(st.n_keep, q_peer_dim, st.n_rows)
        n_s_cca = B.size(s_cca)
        sig_c = int(B.scalar(B.sum(B.to_float(s_cca > edge_cca)))) if n_s_cca > 0 else 0
        s_c0 = B.scalar(s_cca[0]) if n_s_cca > 0 else 0.0
        pos_c = int(B.scalar(B.sum(B.to_float(s_cca > max(1e-12, s_c0 * 1e-9))))) if n_s_cca > 0 else 0
        r_c = min(r_cross_cap, sig_c if sig_c > 0 else min(4, pos_c), int(u_cca.shape[1]))
        if r_c > 0:
            lam_x = 0.05 * B.scalar(B.median(st.s2_keep))
            wx = st.sx_keep / B.sqrt(st.s2_keep + lam_x)
            inv_sx = wx / B.clip(st.sx_keep, min_val=1e-12)
            act_f = B.to_float(st.act0)
            coeff_k = inv_sx[:, None] * u_cca[:, :r_c]
            if st.v_keep is not None:
                raw_dirs = st.v_keep @ coeff_k
            else:
                assert st.u_keep is not None
                u_lift = st.u_keep @ (coeff_k / B.clip(st.sx_keep, min_val=1e-12)[:, None])
                if st.sp_raw is not None:
                    ul_np = B.to_numpy(u_lift)
                    ul_c = ul_np - np.mean(ul_np, axis=0, keepdims=True)
                    inv_sc = B.to_numpy(act_f / st.sc0)
                    raw_dirs = B.asarray(np.asarray(st.sp_raw.T @ ul_c, dtype=np.float64) * inv_sc[:, None])
                else:
                    raw_dirs = B.empty((st.d_m, r_c))
                    c_step = max(512, min(st.d_m, 33_554_432 // max(1, st.n_rows)))
                    for c0 in range(0, st.d_m, c_step):
                        c1 = min(st.d_m, c0 + c_step)
                        zc = _col_chunk_z(B, st.mat, st.mu0, st.sc0, act_f, c0, c1)
                        raw_dirs[c0:c1] = zc.T @ u_lift
            basis_c, _ = B.qr(raw_dirs)
            if r_c >= int(r_target):
                return B.clone(basis_c[:, : int(r_target)])

            r_need = int(r_target) - r_c
            if st.v_desc is not None:
                # Project within top subspace `m_sub = min(d_m, max(n_keep, r_target + 64))` where `basis_c` lives!
                m_sub = min(st.d_m, max(st.n_keep, int(r_target) + 64))
                v_sub = st.v_desc[:, :m_sub]
                s2_sub = st.s_desc[:m_sub] * st.s_desc[:m_sub]
                q_k, _ = B.qr(v_sub.T @ basis_c)
                d_sub = B.diag_mat(s2_sub)
                dq = d_sub @ q_k
                mid = q_k @ (q_k.T @ dq)
                g_sub_rem = d_sub - dq @ q_k.T - q_k @ dq.T + mid @ q_k.T
                evals_r, evecs_r = B.eigh(0.5 * (g_sub_rem + g_sub_rem.T))
                s_rem = B.sqrt(B.clip(B.flip(evals_r, 0), min_val=0.0))
                v_rem_sub = B.flip(evecs_r, 1)
                sr0 = B.scalar(s_rem[0]) if B.size(s_rem) > 0 else 0.0
                pos_r = int(B.scalar(B.sum(B.to_float(s_rem > max(1e-12, sr0 * 1e-7))))) if B.size(s_rem) > 0 else 0
                r_extra = min(r_need, pos_r, int(v_rem_sub.shape[1]))
                if r_extra > 0:
                    v_extra = v_sub @ v_rem_sub[:, :r_extra]
                    q_comb, _ = B.qr(B.cat([basis_c, v_extra], axis=1))
                    return B.clone(q_comb[:, : r_c + r_extra])
                return B.clone(basis_c)

            assert st.dual_gram is not None
            if st.sp_raw is not None:
                bc_np = B.to_numpy(basis_c)
                inv_sc = B.to_numpy(act_f / st.sc0)
                bs_np = bc_np * inv_sc[:, None]
                mu_np = B.to_numpy(st.mu0)
                q_c = B.asarray(np.asarray(st.sp_raw @ bs_np, dtype=np.float64) - (mu_np @ bs_np)[None, :])
            else:
                q_c = B.zeros((st.n_rows, r_c))
                c_step = max(512, min(st.d_m, 33_554_432 // max(1, st.n_rows)))
                for c0 in range(0, st.d_m, c_step):
                    c1 = min(st.d_m, c0 + c_step)
                    zc = _col_chunk_z(B, st.mat, st.mu0, st.sc0, act_f, c0, c1)
                    q_c = q_c + zc @ basis_c[c0:c1]
            k_rem = st.dual_gram - q_c @ q_c.T
            evals_r, u_rem_all = B.eigh(0.5 * (k_rem + k_rem.T))
            s_rem = B.sqrt(B.clip(B.flip(evals_r, 0), min_val=0.0))
            u_rem_desc = B.flip(u_rem_all, 1)
            sr0 = B.scalar(s_rem[0]) if B.size(s_rem) > 0 else 0.0
            pos_r = int(B.scalar(B.sum(B.to_float(s_rem > max(1e-12, sr0 * 1e-7))))) if B.size(s_rem) > 0 else 0
            r_extra = min(r_need, pos_r, int(u_rem_desc.shape[1]))
            if r_extra > 0:
                u_r = u_rem_desc[:, :r_extra] / B.clip(s_rem[:r_extra], min_val=1e-12)[None, :]
                if st.sp_raw is not None:
                    ur_np = B.to_numpy(u_r)
                    ur_c = ur_np - np.mean(ur_np, axis=0, keepdims=True)
                    inv_sc = B.to_numpy(act_f / st.sc0)
                    v_extra = B.asarray(np.asarray(st.sp_raw.T @ ur_c, dtype=np.float64) * inv_sc[:, None])
                else:
                    v_extra = B.empty((st.d_m, r_extra))
                    c_step = max(512, min(st.d_m, 33_554_432 // max(1, st.n_rows)))
                    for c0 in range(0, st.d_m, c_step):
                        c1 = min(st.d_m, c0 + c_step)
                        zc = _col_chunk_z(B, st.mat, st.mu0, st.sc0, act_f, c0, c1)
                        v_extra[c0:c1] = zc.T @ u_r
                v_extra = v_extra - basis_c @ (basis_c.T @ v_extra)
                q_comb, _ = B.qr(B.cat([basis_c, v_extra], axis=1))
                return B.clone(q_comb[:, : r_c + r_extra])
            return B.clone(basis_c)

    return _top_right_vectors_from_state(B, st, r_target)


def fit_single_compressor_gram(
    B: ArrayBackend,
    mat_int: Any,
    r_target: int,
    other_mats: Optional[Sequence[Any]] = None,
) -> tuple[Any, Any, Any, Any]:
    """Return `(mu0, sc0, act0, V_r)` for one observer (+ optional peers)."""
    n_rows, d_m = int(mat_int.shape[0]), int(mat_int.shape[1])
    if not other_mats and 0 < int(r_target) * 4 < min(n_rows, d_m):
        op = LazyViewOp(B, mat_int, (), scale_policy="per_channel", need_transpose=True)
        try:
            act_f = B.to_float(op.active)
            n_act = int(B.scalar(B.sum(act_f)))
            if n_act == 0:
                return op.mean, op.scale, op.active, B.clone(B.eye(d_m)[:, :1])
            q = min(n_act, n_rows, max(int(r_target) + 16, int(r_target) * 2))
            rng = np.random.default_rng(0)
            q_v, _ = B.qr(B.asarray(rng.standard_normal((d_m, q))) * act_f[:, None])
            for _ in range(5):
                u_q, _ = B.qr(op.std_mv(q_v))
                q_v, _ = B.qr(op.std_rmv(u_q) * act_f[:, None])
            z_q = op.std_mv(q_v)
            g_sub = z_q.T @ z_q
            evals, evecs = B.eigh(0.5 * (g_sub + g_sub.T))
            s_desc = B.sqrt(B.clip(B.flip(evals, 0), min_val=0.0))
            v_sub = B.flip(evecs, 1)
            s0 = B.scalar(s_desc[0]) if B.size(s_desc) > 0 else 0.0
            pos = int(B.scalar(B.sum(B.to_float(s_desc > max(1e-12, s0 * 1e-7))))) if B.size(s_desc) > 0 else 1
            r_keep = max(1, min(int(r_target), pos, int(v_sub.shape[1])))
            return op.mean, op.scale, op.active, B.clone(q_v @ v_sub[:, :r_keep])
        finally:
            op.release_all()

    st = _build_spectral_state(B, mat_int)
    if not other_mats or r_target >= st.d_m or st.n_keep == 0:
        return st.mu0, st.sc0, st.act0, _top_right_vectors_from_state(B, st, r_target)

    peer_states = [_build_spectral_state(B, om) for om in other_mats]
    active_peers = [ps for ps in peer_states if ps.n_keep > 0]
    if not active_peers:
        return st.mu0, st.sc0, st.act0, _top_right_vectors_from_state(B, st, r_target)

    cross_blocks = [_pairwise_whitened_cross(B, st, ps) for ps in active_peers]
    cca_op = B.cat(cross_blocks, axis=1) / math.sqrt(float(len(active_peers)))
    return st.mu0, st.sc0, st.act0, _finish_compressor_from_cca(B, st, r_target, cca_op, int(cca_op.shape[1]))


def fit_panel_compressors_gram(
    B: ArrayBackend,
    mats: Sequence[Any],
    r_targets: Sequence[Optional[int]],
    eligible_peer_flags: Sequence[bool],
) -> list[Optional[tuple[Any, Any, Any, Any]]]:
    """Jointly fit `(mu0, sc0, act0, V_r)` across a finite observer panel."""
    m_tot = len(mats)
    need_idx = [i for i in range(m_tot) if r_targets[i] is not None or eligible_peer_flags[i]]
    if not need_idx:
        return [None] * m_tot

    states: dict[int, _ViewSpectralState] = {i: _build_spectral_state(B, mats[i]) for i in need_idx}
    pair_cross: dict[tuple[int, int], Any] = {}
    for idx_a, i in enumerate(need_idx):
        if states[i].n_keep == 0:
            continue
        for j in need_idx[idx_a + 1 :]:
            if states[j].n_keep > 0 and (
                (r_targets[i] is not None and eligible_peer_flags[j])
                or (r_targets[j] is not None and eligible_peer_flags[i])
            ):
                pair_cross[(i, j)] = B.zeros((states[i].n_keep, states[j].n_keep))

    if pair_cross:
        n_rows = states[need_idx[0]].n_rows
        max_d = max(states[i].d_m for i in need_idx)
        r_step = max(512, min(n_rows, 33_554_432 // max(1, max_d)))
        active_ids = sorted({k for pair in pair_cross for k in pair})
        for s0 in range(0, n_rows, r_step):
            e0 = min(n_rows, s0 + r_step)
            w_b = {i: _whitened_row_chunk(B, states[i], s0, e0) for i in active_ids}
            for (i, j), acc in list(pair_cross.items()):
                pair_cross[(i, j)] = acc + w_b[i].T @ w_b[j]

    out: list[Optional[tuple[Any, Any, Any, Any]]] = [None] * m_tot
    for i in range(m_tot):
        rt = r_targets[i]
        if rt is None:
            continue
        st = states[i]
        if rt >= st.d_m or st.n_keep == 0:
            out[i] = (st.mu0, st.sc0, st.act0, _top_right_vectors_from_state(B, st, rt))
            continue
        peer_ids = [j for j in range(m_tot) if j != i and eligible_peer_flags[j] and states[j].n_keep > 0]
        if not peer_ids:
            out[i] = (st.mu0, st.sc0, st.act0, _top_right_vectors_from_state(B, st, rt))
            continue
        blocks = [pair_cross[(i, j)] if i < j else pair_cross[(j, i)].T for j in peer_ids]
        cca_op = B.cat(blocks, axis=1) / math.sqrt(float(len(peer_ids)))
        out[i] = (st.mu0, st.sc0, st.act0, _finish_compressor_from_cca(B, st, rt, cca_op, int(cca_op.shape[1])))
    return out
