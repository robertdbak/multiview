"""Stein second-order canonical O(K) gauge fix (Li 1992) and MacKay (1992) Empirical-Bayes readout."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Union

import numpy as np

from ..backend.base import ArrayBackend
from ..units import LazyMatrix2D


def _stream_y_moments_and_proj(
    B: ArrayBackend,
    y_int: Any,
    left_zero_mean: Any,
) -> tuple[Any, Any, Any, Any]:
    """Compute `(y_bar, y_sc, act_y, left_zero_mean.T @ dy_std)` via two-pass centered chunks."""
    n_rows, d_y = int(y_int.shape[0]), int(y_int.shape[1])
    p_cols = int(left_zero_mean.shape[1])
    is_lazy = isinstance(y_int, LazyMatrix2D)
    step = max(512, min(n_rows, 16_777_216 // max(1, d_y)))
    sum_y = B.zeros(d_y)
    for s0 in range(0, n_rows, step):
        e0 = min(n_rows, s0 + step)
        yb = y_int.row_chunk(B, s0, e0) if is_lazy else y_int[s0:e0]
        sum_y = sum_y + B.sum(yb, axis=0)
    inv_n = 1.0 / float(max(1, n_rows))
    y_bar = sum_y * inv_n
    sum_dy2 = B.zeros(d_y)
    lt_dy = B.zeros((p_cols, d_y))
    for s0 in range(0, n_rows, step):
        e0 = min(n_rows, s0 + step)
        yb = y_int.row_chunk(B, s0, e0) if is_lazy else y_int[s0:e0]
        dy_b = yb - y_bar[None, :]
        sum_dy2 = sum_dy2 + B.sum(dy_b * dy_b, axis=0)
        lt_dy = lt_dy + left_zero_mean[s0:e0].T @ dy_b
    var_y = B.clip(sum_dy2 * inv_n, min_val=0.0)
    y_sc = B.sqrt(var_y)
    act_y = y_sc > 1e-12
    y_sc_safe = B.where(act_y, y_sc, 1.0)
    lt_dy_std = (lt_dy / y_sc_safe[None, :]) * B.to_float(act_y)[None, :]
    return y_bar, y_sc, act_y, lt_dy_std


def validate_harmonics_spec(
    harmonics: Union[int, str],
    harmonics_candidates: Optional[Sequence[int]] = None,
) -> tuple[Union[int, str], Optional[tuple[int, ...]]]:
    """Validate `harmonics` (`'auto'` or non-negative integer) and optional candidate sequence."""
    if isinstance(harmonics, str):
        if harmonics != "auto":
            raise ValueError(f"`harmonics` must be 'auto' or an int >= 0, got {harmonics!r}.")
        if harmonics_candidates is None:
            return "auto", None
        cands = tuple(sorted({int(h) for h in harmonics_candidates}))
        if not cands or any(h < 0 for h in cands):
            raise ValueError(
                f"`harmonics_candidates` must be None or a non-empty sequence of non-negative integers, got {harmonics_candidates!r}."
            )
        return "auto", cands
    if isinstance(harmonics, (int, np.integer)) and not isinstance(harmonics, bool) and int(harmonics) >= 0:
        h_val = int(harmonics)
        return h_val, (h_val,)
    raise ValueError(f"`harmonics` must be 'auto' or an integer >= 0, got {harmonics!r}.")


def transform_cov(B: ArrayBackend, cov: Any, mat: Any) -> Any:
    """Compute `mat^T @ cov @ mat` via chunked batched GEMM (`O(N K^3)`)."""
    if isinstance(cov, PosteriorCovSpec):
        return cov.with_proj(mat)
    if cov.ndim == 2:
        out = mat.T @ cov @ mat
        return 0.5 * (out + out.T)
    n, k = int(cov.shape[0]), int(mat.shape[1])
    mt_b = mat.T[None, :, :]
    m_b = mat[None, :, :]
    if n * k * k <= 8_000_000:
        out = B.matmul(B.matmul(mt_b, cov), m_b)
        return 0.5 * (out + B.swapaxes(out, 1, 2))
    chunk = max(1, 8_000_000 // max(1, k * k))
    out = B.empty((n, k, k))
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        blk = B.matmul(B.matmul(mt_b, cov[s:e]), m_b)
        out[s:e] = 0.5 * (blk + B.swapaxes(blk, 1, 2))
    return out


@dataclass(frozen=True)
class PosteriorCovSpec:
    """Factored heteroskedastic posterior covariance avoiding global `(N, K, K)` allocations."""

    base_cov: Any  # (K, K) symmetric or (N, K, K)
    scale_nk: Optional[Any]  # (N, K) per-row scale, or None
    proj: Optional[Any] = None  # optional (K, K_out) right projection

    @property
    def ndim(self) -> int:
        return 3

    def n_rows(self) -> int:
        if self.scale_nk is not None:
            return int(self.scale_nk.shape[0])
        return int(self.base_cov.shape[0])

    def dim(self) -> int:
        if self.proj is not None:
            return int(self.proj.shape[1])
        return int(self.base_cov.shape[-1])

    def with_proj(self, mat: Any) -> "PosteriorCovSpec":
        new_p = mat if self.proj is None else (self.proj @ mat)
        return PosteriorCovSpec(base_cov=self.base_cov, scale_nk=self.scale_nk, proj=new_p)

    def subset_rows(self, sel: Any) -> "PosteriorCovSpec":
        b_sub = self.base_cov if self.base_cov.ndim == 2 else self.base_cov[sel]
        s_sub = self.scale_nk[sel] if self.scale_nk is not None else None
        return PosteriorCovSpec(base_cov=b_sub, scale_nk=s_sub, proj=self.proj)

    def materialize_slice(self, B: ArrayBackend, s0: int, e0: int) -> Any:
        if self.base_cov.ndim == 2:
            assert self.scale_nk is not None
            sc = self.scale_nk[s0:e0]
            blk = self.base_cov[None, :, :] * (sc[:, :, None] * sc[:, None, :])
        else:
            blk = self.base_cov[s0:e0]
            if self.scale_nk is not None:
                sc = self.scale_nk[s0:e0]
                blk = blk * (sc[:, :, None] * sc[:, None, :])
        blk = 0.5 * (blk + B.swapaxes(blk, 1, 2))
        if self.proj is not None:
            blk = transform_cov(B, blk, self.proj)
        return blk

    def materialize_indices(self, B: ArrayBackend, idx: Any) -> Any:
        if self.base_cov.ndim == 2:
            assert self.scale_nk is not None
            sc = self.scale_nk[idx]
            blk = self.base_cov[None, :, :] * (sc[:, :, None] * sc[:, None, :])
        else:
            blk = self.base_cov[idx]
            if self.scale_nk is not None:
                sc = self.scale_nk[idx]
                blk = blk * (sc[:, :, None] * sc[:, None, :])
        blk = 0.5 * (blk + B.swapaxes(blk, 1, 2))
        if self.proj is not None:
            blk = transform_cov(B, blk, self.proj)
        return blk

    def mean_cov(self, B: ArrayBackend) -> Any:
        n = self.n_rows()
        if self.base_cov.ndim == 2 and self.scale_nk is not None:
            c_m = self.base_cov * ((self.scale_nk.T @ self.scale_nk) / float(max(1, n)))
            c_m = 0.5 * (c_m + c_m.T)
            return transform_cov(B, c_m, self.proj) if self.proj is not None else c_m
        k = self.dim()
        chunk = B.chunk_size(n, k * k)
        acc = B.zeros((k, k))
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            acc = acc + B.sum(self.materialize_slice(B, s0, e0), axis=0)
        c_m = acc / float(max(1, n))
        return 0.5 * (c_m + c_m.T)


def build_posterior_cov(B: ArrayBackend, cov: Any, std: Any) -> Any:
    """Return 2D `(K, K)` covariance when row-homogeneous, else lazy `PosteriorCovSpec`."""
    if cov.ndim == 3:
        base_sd3 = B.sqrt(B.clip(B.batch_diag(cov), min_val=1e-12))
        if B.scalar(B.amax(B.abs(std - base_sd3))) <= 1e-12:
            return PosteriorCovSpec(base_cov=cov, scale_nk=None)
        return PosteriorCovSpec(base_cov=cov, scale_nk=std / base_sd3)
    base_cov = 0.5 * (cov + cov.T)
    base_sd = B.sqrt(B.clip(B.diag_vec(base_cov), min_val=1e-12))
    if B.scalar(B.amax(B.abs(std - base_sd[None, :]))) <= 1e-12:
        return base_cov
    return PosteriorCovSpec(base_cov=base_cov, scale_nk=std / base_sd[None, :])


def per_row_posterior_cov(B: ArrayBackend, cov: Any, std: Any) -> Any:
    """Return `(K, K)` posterior covariance when row-homogeneous, or `(N, K, K)` when heteroskedastic."""
    spec = build_posterior_cov(B, cov, std)
    if isinstance(spec, PosteriorCovSpec):
        return spec.materialize_slice(B, 0, spec.n_rows())
    return spec


def slice_cov_rows(B: ArrayBackend, cov_any: Any, s0: int, e0: int) -> Any:
    """Return 2D `(K, K)` or 3D `(e0 - s0, K, K)` posterior covariance for chunk `[s0:e0]`."""
    if isinstance(cov_any, PosteriorCovSpec):
        return cov_any.materialize_slice(B, s0, e0)
    return cov_any if cov_any.ndim == 2 else cov_any[s0:e0]


def fit_stein_canonical_frame(
    B: ArrayBackend,
    s_hat: Any,
    cov_n: Any,
    y_int: Any,
) -> tuple[Any, Any]:
    """Fit exact EIV whitening + Li (1992) Stein second-order canonical O(K) transform `(mu_s, P)`."""
    if not isinstance(y_int, LazyMatrix2D) and getattr(y_int, "ndim", 2) == 1:
        y_int = y_int[:, None]
    n, k = int(s_hat.shape[0]), int(s_hat.shape[1])
    mu_s = B.mean(s_hat, axis=0)
    ds = s_hat - mu_s[None, :]
    if isinstance(cov_n, PosteriorCovSpec):
        mean_cov = cov_n.mean_cov(B)
    else:
        mean_cov = cov_n if cov_n.ndim == 2 else B.mean(cov_n, axis=0)
    cov_clean = (ds.T @ ds) / float(max(1, n)) + mean_cov
    vals, vecs = B.eigh(0.5 * (cov_clean + cov_clean.T))
    floor = max(1e-12, B.scalar(B.amax(vals)) * 1e-10)
    w_whiten = (vecs * (1.0 / B.sqrt(B.clip(vals, min_val=floor)))[None, :]) @ vecs.T
    if k == 1:
        return mu_s, w_whiten

    z_hat = ds @ w_whiten
    is_lazy_y = isinstance(y_int, LazyMatrix2D)
    stream_y = is_lazy_y or (n * int(y_int.shape[1]) > 33_554_432)

    if stream_y:
        z_zc = z_hat - B.mean(z_hat, axis=0, keepdims=True)
        y_bar, y_sc, act_y, zt_dy_std = _stream_y_moments_and_proj(B, y_int, z_zc)
        if not B.any(act_y):
            return mu_s, w_whiten
        zz_hat = z_hat.T @ z_hat + 1e-8 * B.eye(k)
        beta_lin = B.solve(zz_hat, zt_dy_std[:, act_y])
        d_y_act = int(beta_lin.shape[1])
        inv_n = 1.0 / float(max(1, n))
        step = max(64, min(n, 4_194_304 // max(1, int(y_int.shape[1]), k * k)))
        zz_sum = B.zeros(k * k)
        for s0 in range(0, n, step):
            e0 = min(n, s0 + step)
            zb = z_hat[s0:e0]
            zz_b = (zb[:, :, None] * zb[:, None, :]).reshape(e0 - s0, k * k)
            if isinstance(cov_n, PosteriorCovSpec):
                zz_b = zz_b + transform_cov(B, cov_n.materialize_slice(B, s0, e0), w_whiten).reshape(e0 - s0, k * k)
            elif cov_n.ndim == 3:
                zz_b = zz_b + transform_cov(B, cov_n[s0:e0], w_whiten).reshape(e0 - s0, k * k)
            zz_sum = zz_sum + B.sum(zz_b, axis=0)
        zz_mean = (zz_sum * inv_n)[None, :]

        stein_op = B.zeros((k, k))
        c_step = max(64, min(d_y_act, 4_194_304 // max(1, k * k)))
        act_idx = B.to_numpy(act_y).nonzero()[0]
        for j0 in range(0, d_y_act, c_step):
            j1 = min(d_y_act, j0 + c_step)
            dj = j1 - j0
            cols_j = B.as_int(act_idx[j0:j1])
            mu_j = y_bar[cols_j][None, :]
            inv_sc_j = (1.0 / y_sc[cols_j])[None, :]
            h_f = B.zeros((dj, k * k))
            m_f = B.zeros((dj, k * k))
            for s0 in range(0, n, step):
                e0 = min(n, s0 + step)
                yb_raw = y_int.row_chunk(B, s0, e0) if is_lazy_y else y_int[s0:e0]
                yn_b = (yb_raw[:, cols_j] - mu_j) * inv_sc_j
                ry_b = yn_b - z_zc[s0:e0] @ beta_lin[:, j0:j1]
                r2_b = ry_b * ry_b
                zb = z_hat[s0:e0]
                zz_b = (zb[:, :, None] * zb[:, None, :]).reshape(e0 - s0, k * k)
                if isinstance(cov_n, PosteriorCovSpec):
                    zz_b = zz_b + transform_cov(B, cov_n.materialize_slice(B, s0, e0), w_whiten).reshape(e0 - s0, k * k)
                elif cov_n.ndim == 3:
                    zz_b = zz_b + transform_cov(B, cov_n[s0:e0], w_whiten).reshape(e0 - s0, k * k)
                zz_c = zz_b - zz_mean
                h_f = h_f + ry_b.T @ zz_c
                m_f = m_f + r2_b.T @ zz_c
            h_s = (0.5 * inv_n) * (h_f.reshape(dj, k, k) + B.swapaxes(h_f.reshape(dj, k, k), 1, 2))
            m_s = (0.5 * inv_n) * (m_f.reshape(dj, k, k) + B.swapaxes(m_f.reshape(dj, k, k), 1, 2))
            h_2 = h_s.reshape(dj * k, k)
            m_2 = m_s.reshape(dj * k, k)
            stein_op = stein_op + (h_2.T @ h_2) + (m_2.T @ m_2)
        _, q_stein = B.eigh(0.5 * (stein_op + stein_op.T))
        q_desc = B.flip(q_stein, axis=1)
        idx_max = B.argmax(B.abs(q_desc), axis=0)
        signs = B.where(q_desc[idx_max, B.arange(k, as_int=True)] < 0.0, -1.0, 1.0)
        q_desc = q_desc * signs[None, :]
        return mu_s, w_whiten @ q_desc

    yc = y_int - B.mean(y_int, axis=0, keepdims=True)
    y_sc = B.std(yc, axis=0, ddof=0)
    act_y = y_sc > 1e-12
    if not B.any(act_y):
        return mu_s, w_whiten
    yn = yc[:, act_y] / y_sc[act_y][None, :]

    zz_hat = z_hat.T @ z_hat + 1e-8 * B.eye(k)
    beta_lin = B.solve(zz_hat, z_hat.T @ yn)
    ry = yn - z_hat @ beta_lin
    ry = ry - B.mean(ry, axis=0, keepdims=True)

    inv_n = 1.0 / float(max(1, n))
    r2_all = ry * ry
    r2_all = r2_all - B.mean(r2_all, axis=0, keepdims=True)

    d_y_act = int(ry.shape[1])
    chunk = max(1, min(n, 4_000_000 // max(1, k * k)))
    col_step = max(64, min(d_y_act, 8_000_000 // max(1, k * k)))
    stein_op = B.zeros((k, k))

    if d_y_act <= col_step:
        h2_flat = B.zeros((d_y_act, k * k))
        m2_flat = B.zeros((d_y_act, k * k))
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            zb = z_hat[s0:e0]
            zz_b = (zb[:, :, None] * zb[:, None, :]).reshape(e0 - s0, k * k)
            if isinstance(cov_n, PosteriorCovSpec):
                cz_b = transform_cov(B, cov_n.materialize_slice(B, s0, e0), w_whiten).reshape(e0 - s0, k * k)
                zz_b = zz_b + cz_b
            elif cov_n.ndim == 3:
                cz_b = transform_cov(B, cov_n[s0:e0], w_whiten).reshape(e0 - s0, k * k)
                zz_b = zz_b + cz_b
            h2_flat = h2_flat + ry[s0:e0].T @ zz_b
            m2_flat = m2_flat + r2_all[s0:e0].T @ zz_b
        h2_sym = (0.5 * inv_n) * (h2_flat.reshape(d_y_act, k, k) + B.swapaxes(h2_flat.reshape(d_y_act, k, k), 1, 2))
        m2_sym = (0.5 * inv_n) * (m2_flat.reshape(d_y_act, k, k) + B.swapaxes(m2_flat.reshape(d_y_act, k, k), 1, 2))
        h2_2d = h2_sym.reshape(d_y_act * k, k)
        m2_2d = m2_sym.reshape(d_y_act * k, k)
        stein_op = h2_2d.T @ h2_2d + m2_2d.T @ m2_2d
    else:
        zz_chunks: list[tuple[int, int, Any]] = []
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            zb = z_hat[s0:e0]
            zz_b = (zb[:, :, None] * zb[:, None, :]).reshape(e0 - s0, k * k)
            if isinstance(cov_n, PosteriorCovSpec):
                zz_b = zz_b + transform_cov(B, cov_n.materialize_slice(B, s0, e0), w_whiten).reshape(e0 - s0, k * k)
            elif cov_n.ndim == 3:
                zz_b = zz_b + transform_cov(B, cov_n[s0:e0], w_whiten).reshape(e0 - s0, k * k)
            zz_chunks.append((s0, e0, zz_b))
        for j0 in range(0, d_y_act, col_step):
            j1 = min(d_y_act, j0 + col_step)
            dj = j1 - j0
            h_f = B.zeros((dj, k * k))
            m_f = B.zeros((dj, k * k))
            for s0, e0, zz_b in zz_chunks:
                h_f = h_f + ry[s0:e0, j0:j1].T @ zz_b
                m_f = m_f + r2_all[s0:e0, j0:j1].T @ zz_b
            h_s = (0.5 * inv_n) * (h_f.reshape(dj, k, k) + B.swapaxes(h_f.reshape(dj, k, k), 1, 2))
            m_s = (0.5 * inv_n) * (m_f.reshape(dj, k, k) + B.swapaxes(m_f.reshape(dj, k, k), 1, 2))
            h_2 = h_s.reshape(dj * k, k)
            m_2 = m_s.reshape(dj * k, k)
            stein_op = stein_op + (h_2.T @ h_2) + (m_2.T @ m_2)

    _, q_stein = B.eigh(0.5 * (stein_op + stein_op.T))
    q_desc = B.flip(q_stein, axis=1)
    idx_max = B.argmax(B.abs(q_desc), axis=0)
    signs = B.where(q_desc[idx_max, B.arange(k, as_int=True)] < 0.0, -1.0, 1.0)
    q_desc = q_desc * signs[None, :]
    return mu_s, w_whiten @ q_desc


def apply_canonical_frame(
    B: ArrayBackend,
    s_hat: Any,
    cov_n: Any,
    mu_s: Any,
    proj_p: Any,
) -> tuple[Any, Any]:
    return (s_hat - mu_s[None, :]) @ proj_p, transform_cov(B, cov_n, proj_p)


def fit_harmonic_eb_readout(
    B: ArrayBackend,
    phi_mean: Any,
    mean_phi_cov: Any,
    y_int: Any,
) -> tuple[Any, Any, Any, float, float, float, float]:
    """MacKay (1992) Empirical-Bayes Gaussian evidence maximization + exact PRESS LOO R^2."""
    if not isinstance(y_int, LazyMatrix2D) and getattr(y_int, "ndim", 2) == 1:
        y_int = y_int[:, None]
    n_rows, d_phi = int(phi_mean.shape[0]), int(phi_mean.shape[1])
    d_y = int(y_int.shape[1])
    phi_bar = B.mean(phi_mean, axis=0)
    tall_phi = n_rows > 2 * d_phi
    dphi = None if tall_phi else (phi_mean - phi_bar[None, :])
    is_lazy_y = isinstance(y_int, LazyMatrix2D)
    stream_y = is_lazy_y or ((n_rows * d_y > 33_554_432) and tall_phi)

    gram: Optional[Any] = None
    if stream_y and tall_phi:
        step_m = max(512, min(n_rows, 16_777_216 // max(1, max(d_y, d_phi))))
        sum_y = B.zeros(d_y)
        for s0 in range(0, n_rows, step_m):
            e0 = min(n_rows, s0 + step_m)
            yb = y_int.row_chunk(B, s0, e0) if is_lazy_y else y_int[s0:e0]
            sum_y = sum_y + B.sum(yb, axis=0)
        y_bar = sum_y / float(max(1, n_rows))
        sum_dy2 = B.zeros(d_y)
        lt_centered = B.zeros((d_phi, d_y))
        gram = B.zeros((d_phi, d_phi))
        for s0 in range(0, n_rows, step_m):
            e0 = min(n_rows, s0 + step_m)
            yb = y_int.row_chunk(B, s0, e0) if is_lazy_y else y_int[s0:e0]
            dy_b = yb - y_bar[None, :]
            dphi_b = phi_mean[s0:e0] - phi_bar[None, :]
            sum_dy2 = sum_dy2 + B.sum(dy_b * dy_b, axis=0)
            lt_centered = lt_centered + dphi_b.T @ dy_b
            gram = gram + dphi_b.T @ dphi_b
        y_sc = B.sqrt(B.clip(sum_dy2 / float(max(1, n_rows)), min_val=0.0))
        act_y = y_sc > 1e-12
        y_sc_safe = B.where(act_y, y_sc, 1.0)
        dphi_t_dy_std = (lt_centered / y_sc_safe[None, :]) * B.to_float(act_y)[None, :]
        dy_std = None
        d_y_act_cnt = B.scalar(B.sum(B.to_float(act_y)))
        dy_tot_sq = float(n_rows) * d_y_act_cnt
        d_y_act = max(1.0, d_y_act_cnt)
    else:
        if is_lazy_y:
            y_int = y_int.to_dense_backend(B)
        y_bar = B.mean(y_int, axis=0)
        dy = y_int - y_bar[None, :]
        y_sc = B.std(dy, axis=0, ddof=0)
        act_y = y_sc > 1e-12
        y_sc_safe = B.where(act_y, y_sc, 1.0)
        dy_std = (dy / y_sc_safe[None, :]) * B.to_float(act_y)[None, :]
        if tall_phi:
            step_g = max(512, min(n_rows, 16_777_216 // max(1, max(d_phi, d_y))))
            gram = B.zeros((d_phi, d_phi))
            dphi_t_dy_std = B.zeros((d_phi, d_y))
            for s0 in range(0, n_rows, step_g):
                e0 = min(n_rows, s0 + step_g)
                dphi_b = phi_mean[s0:e0] - phi_bar[None, :]
                gram = gram + dphi_b.T @ dphi_b
                dphi_t_dy_std = dphi_t_dy_std + dphi_b.T @ dy_std[s0:e0]
        else:
            dphi_t_dy_std = None
        dy_tot_sq = B.scalar(B.sum(dy_std * dy_std))
        d_y_act = max(1.0, B.scalar(B.sum(B.to_float(act_y))))

    if tall_phi:
        assert dphi_t_dy_std is not None and gram is not None
        evals, v_eig = B.eigh(0.5 * (gram + gram.T))
        e_max = B.scalar(B.amax(evals)) if B.size(evals) > 0 else 0.0
        keep = evals > max(1e-12, e_max * 1e-12)
        if B.any(keep):
            s2 = B.flip(evals[keep], axis=0)
            s_svd = B.sqrt(s2)
            vt_svd = B.flip(v_eig[:, keep], axis=1).T
            uty = (vt_svd @ dphi_t_dy_std) / s_svd[:, None]
        else:
            s2 = B.zeros(1)
            s_svd = B.zeros(1)
            vt_svd = B.zeros((1, d_phi))
            uty = B.zeros((1, d_y))
        u_svd = None
    else:
        assert dy_std is not None
        u_svd, s_svd, vt_svd = B.svd(dphi)
        s2 = s_svd * s_svd
        uty = u_svd.T @ dy_std

    uty_sq_row = B.sum(uty * uty, axis=1)
    n_eff = max(1.0, float(n_rows - 1))

    s2_cpu = B.to_numpy(s2)
    uty2_cpu = B.to_numpy(uty_sq_row)
    alpha, beta = 1.0, 1.0
    for _ in range(40):
        lam = alpha / max(1e-12, beta)
        denom_np = np.maximum(1e-12, s2_cpu + lam)
        gamma = float(np.sum(s2_cpu / denom_np))
        c_sq = max(1e-12, float(np.sum((s2_cpu / (denom_np * denom_np)) * uty2_cpu)))
        rss = max(1e-12, dy_tot_sq - float(np.sum((s2_cpu / denom_np) * uty2_cpu)))
        alpha_new = float(np.clip((max(1e-6, gamma) * d_y_act) / c_sq, 1e-8, 1e8))
        dof = max(1.0, n_eff * d_y_act - gamma * d_y_act)
        beta_new = float(np.clip(dof / rss, 1e-8, 1e8))
        if abs(alpha_new - alpha) <= 1e-6 * alpha and abs(beta_new - beta) <= 1e-6 * beta:
            alpha, beta = alpha_new, beta_new
            break
        alpha, beta = alpha_new, beta_new

    lam = alpha / max(1e-12, beta)
    denom = B.clip(s2 + lam, min_val=1e-12)
    denom_np = np.maximum(1e-12, s2_cpu + lam)
    rss_std = max(1e-12, dy_tot_sq - float(np.sum((s2_cpu / denom_np) * uty2_cpu)))
    log_ev = (
        0.5
        * d_y_act
        * (
            n_eff * math.log(max(1e-30, beta / (2.0 * math.pi)))
            - float(np.sum(np.log1p((beta / max(1e-12, alpha)) * s2_cpu)))
        )
        - 0.5 * beta * rss_std
    )

    c_std = (vt_svd.T @ ((s_svd / denom)[:, None] * uty)).T
    c_std = c_std * B.to_float(act_y)[:, None]
    c_phys = c_std * y_sc_safe[:, None]
    mu_y = y_bar - c_phys @ phi_bar

    lat_var = B.sum((c_phys @ mean_phi_cov) * c_phys, axis=1)
    dof_row = max(1.0, float(n_rows) - float(np.sum(s2_cpu / denom_np)) - 1.0)
    var_floor = 1e-8 * B.clip(y_sc_safe * y_sc_safe, min_val=1e-6)

    if stream_y and tall_phi:
        w_h = vt_svd.T / B.sqrt(denom)[None, :]
        step = max(512, min(n_rows, 16_777_216 // max(1, max(d_y, d_phi))))
        res_sq_col = B.zeros(d_y)
        press_sq_sum = 0.0
        has_act = B.any(act_y)
        c_std_act_t = c_std[act_y].T if has_act else None
        mu_act = y_bar[act_y][None, :] if has_act else None
        inv_sc_act = (1.0 / y_sc_safe[act_y])[None, :] if has_act else None
        for s0 in range(0, n_rows, step):
            e0 = min(n_rows, s0 + step)
            yb = y_int.row_chunk(B, s0, e0) if is_lazy_y else y_int[s0:e0]
            res_b = yb - (phi_mean[s0:e0] @ c_phys.T + mu_y[None, :])
            res_sq_col = res_sq_col + B.sum(res_b * res_b, axis=0)
            if has_act and c_std_act_t is not None and mu_act is not None and inv_sc_act is not None:
                dphi_b = phi_mean[s0:e0] - phi_bar[None, :]
                proj_b = dphi_b @ w_h
                h_b = (1.0 / float(n_rows)) + B.sum(proj_b * proj_b, axis=1)
                one_minus_b = B.clip(1.0 - h_b, min_val=1e-12)[:, None]
                dy_s_b = (yb[:, act_y] - mu_act) * inv_sc_act
                r_std_b = (dy_s_b - dphi_b @ c_std_act_t) / one_minus_b
                press_sq_sum += B.scalar(B.sum(r_std_b * r_std_b))
        tot_res_var = res_sq_col / dof_row
        psi_y = B.where(act_y, B.maximum(var_floor, tot_res_var - lat_var), 1e-12)
        loo_r2 = (1.0 - press_sq_sum / max(1.0, float(n_rows) * d_y_act)) if has_act else 0.0
        return mu_y, c_phys, psi_y, float(log_ev), float(loo_r2), float(alpha), float(beta)

    resid = y_int - (phi_mean @ c_phys.T + mu_y[None, :])
    tot_res_var = B.sum(resid * resid, axis=0) / dof_row
    psi_y = B.where(act_y, B.maximum(var_floor, tot_res_var - lat_var), 1e-12)

    if u_svd is not None:
        assert dy_std is not None
        h_diag = (1.0 / float(n_rows)) + B.sum((u_svd * u_svd) * (s2 / denom)[None, :], axis=1)
        resid_std = dy_std - u_svd @ ((s2 / denom)[:, None] * uty)
        one_minus_h = B.clip(1.0 - h_diag, min_val=1e-12)[:, None]
        loo_r2 = 1.0 - B.scalar(B.mean((resid_std[:, act_y] / one_minus_h) ** 2)) if B.any(act_y) else 0.0
        return mu_y, c_phys, psi_y, float(log_ev), float(loo_r2), float(alpha), float(beta)

    assert dy_std is not None
    w_h = vt_svd.T / B.sqrt(denom)[None, :]
    step_h = max(512, min(n_rows, 16_777_216 // max(1, max(d_y, d_phi))))
    press_sq = 0.0
    has_act = B.any(act_y)
    if has_act:
        c_act_t = c_std[act_y].T
        for s0 in range(0, n_rows, step_h):
            e0 = min(n_rows, s0 + step_h)
            dphi_b = phi_mean[s0:e0] - phi_bar[None, :]
            proj_b = dphi_b @ w_h
            h_b = (1.0 / float(n_rows)) + B.sum(proj_b * proj_b, axis=1)
            om_b = B.clip(1.0 - h_b, min_val=1e-12)[:, None]
            r_b = (dy_std[s0:e0, act_y] - dphi_b @ c_act_t) / om_b
            press_sq += B.scalar(B.sum(r_b * r_b))
    loo_r2 = (1.0 - press_sq / max(1.0, float(n_rows) * d_y_act)) if has_act else 0.0
    return mu_y, c_phys, psi_y, float(log_ev), float(loo_r2), float(alpha), float(beta)
