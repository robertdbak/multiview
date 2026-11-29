"""Matrix-free linear operators for uncompressed (`max_dim=None`) `LazyMatrix2D` and sparse views.

Provides exact column moments, group means, standardized forward/transpose matvecs, and row-wise
weighted squared norms on `ArrayBackend` (using `B.prepare_sparse_op` / `B.sparse_mm` for CSR/CSC
matrices and bounded row-chunk streaming for large host arrays) with ZERO `(N, D)` dense memory.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..backend.base import ArrayBackend, GroupIndex
from ..units import (
    LazyMatrix2D,
    NormalizedUnit,
    compute_internal_mean_and_scale,
    compute_poisson_shot_scale_np,
    encode_observer_matrix,
    resolve_observer_exposure_policy,
    validate_exposure_policy,
    validate_scale_policy,
)


def compute_row_inv_exposure(
    B: ArrayBackend,
    mat: Any,
    exposure: str = "none",
    *,
    ref_mean: Optional[float] = None,
) -> tuple[Optional[Any], float]:
    """Compute generative row inverse-exposure `1 / L_n` (`L_n = row_sum / ref_mean`) without modifying `mat`."""
    pol = validate_exposure_policy(exposure)
    if pol == "none":
        return None, 1.0

    is_lazy = isinstance(mat, LazyMatrix2D)
    sp_raw = mat.sparse_raw_matrix() if is_lazy else None
    n_rows, d_cols = int(mat.shape[0]), int(mat.shape[1])

    if sp_raw is not None:
        rs_np = np.asarray(sp_raw.sum(axis=1), dtype=np.float64).ravel()
    elif is_lazy:
        rs_b = B.zeros(n_rows)
        step = max(512, min(n_rows, 33_554_432 // max(1, d_cols)))
        for s0 in range(0, n_rows, step):
            e0 = min(n_rows, s0 + step)
            rs_b[s0:e0] = B.sum(mat.row_chunk(B, s0, e0), axis=1)
        rs_np = B.to_numpy(rs_b)
    else:
        rs_np = B.to_numpy(B.sum(mat, axis=1))

    if pol == "cp10k":
        return B.asarray(10000.0 / np.maximum(np.maximum(rs_np, 0.0), 1.0)), 10000.0

    ref = float(ref_mean) if (ref_mean is not None and ref_mean > 0.0) else max(float(np.mean(np.maximum(rs_np, 0.0))), 1e-8)
    l_np = np.maximum(np.maximum(rs_np, 0.0) / ref, 1e-3)
    return B.asarray(1.0 / l_np), ref


def prepare_encoded_view(
    B: ArrayBackend,
    mat_raw: Any,
    unit_tuple: tuple[NormalizedUnit, ...],
    exposure: Optional[str] = None,
    *,
    ref_mean: Optional[float] = None,
) -> tuple[Any, tuple[tuple[int, int], ...], str, float]:
    """Transform `mat_raw` ONCE on ingest (`exposure` + `Log1p` + `Periodic`, `O(nnz)` sparse-preserving)."""
    ep = resolve_observer_exposure_policy(unit_tuple, exposure)
    inv_e, ref_e = compute_row_inv_exposure(B, mat_raw, ep, ref_mean=ref_mean)
    mat_int, pairs = encode_observer_matrix(B, mat_raw, unit_tuple, inv_exposure=inv_e)
    return mat_int, pairs, ep, ref_e


def _sparse_group_means_raw(
    B: ArrayBackend,
    sp_handle: Any,
    g_idx: GroupIndex,
    n_rows: int,
    d_cols: int,
    *,
    sp_raw: Optional[Any] = None,
) -> Any:
    """Compute exact `(G, D)` raw group means for a sparse handle in bounded `(N, <=128)` chunks."""
    n_groups = g_idx.n_groups
    out = B.empty((n_groups, d_cols))
    g_step = 128
    row_ix = B.arange(n_rows, as_int=True)
    for g0 in range(0, n_groups, g_step):
        g1 = min(n_groups, g0 + g_step)
        ind = B.zeros((n_rows, g1 - g0))
        in_blk = (g_idx.codes >= g0) & (g_idx.codes < g1)
        if B.any(in_blk):
            ind[row_ix[in_blk], g_idx.codes[in_blk] - g0] = 1.0
        if sp_raw is not None and not B.is_torch:
            sums_T = B.asarray(sp_raw.T @ B.to_numpy(ind))
        else:
            try:
                sums_T = B.sparse_mm(sp_handle, ind, transpose=True)
            except RuntimeError:
                assert sp_raw is not None
                sums_T = B.asarray(sp_raw.T @ B.to_numpy(ind))
        out[g0:g1] = sums_T.T / g_idx.counts[g0:g1, None]
    return out


class LazyViewOp:
    """Matrix-free operator over a single ingested observer (`LazyMatrix2D` or backend 2D tensor)."""

    def __init__(
        self,
        B: ArrayBackend,
        mat: Any,
        pairs: tuple[tuple[int, int], ...],
        *,
        same_unit: bool = False,
        scale_policy: Optional[str] = None,
        g_idx: Optional[GroupIndex] = None,
        need_transpose: bool = True,
        fixed_mean: Optional[Any] = None,
    ) -> None:
        self.B = B
        self.pairs = pairs
        pol = validate_scale_policy(scale_policy) if scale_policy is not None else ("isotropic" if same_unit else "per_channel")
        self.scale_policy = pol
        self.same_unit = pol == "isotropic"
        self.n_rows = int(mat.shape[0])
        self.d_cols = int(mat.shape[1])
        self.is_lazy = isinstance(mat, LazyMatrix2D)
        self._mat = mat
        self._sp_raw = mat.sparse_raw_matrix() if self.is_lazy else None
        self._sp_handle = (
            B.prepare_sparse_op(self._sp_raw, need_transpose=need_transpose)
            if self._sp_raw is not None
            else None
        )

        if self._sp_raw is not None:
            mu_np = np.asarray(self._sp_raw.mean(axis=0), dtype=np.float64).ravel()
            sq_np = np.asarray(self._sp_raw.multiply(self._sp_raw).mean(axis=0), dtype=np.float64).ravel()
            var_np = np.maximum(0.0, sq_np - mu_np * mu_np)
            sd_np = np.sqrt(var_np)
            act_np = sd_np > 1e-12
            if pol == "isotropic" and not pairs and np.any(act_np):
                rms = max(float(np.sqrt(np.mean(var_np[act_np]))), 1e-12)
                sc_np = np.where(act_np, rms, 1.0)
            elif pol == "poisson_shot" and not pairs and np.any(act_np):
                sc_np = compute_poisson_shot_scale_np(mu_np, var_np, act_np)
            else:
                sc_np = np.where(act_np, sd_np, 1.0)
            self.mean = fixed_mean if fixed_mean is not None else B.asarray(mu_np)
            self.raw_col_sum = B.asarray(float(self.n_rows) * mu_np)
            self.scale = B.asarray(sc_np)
            self.active = B.as_bool(act_np)
            self.inv_scale = B.where(self.active, 1.0 / self.scale, 0.0)
            diff_mu = (B.to_numpy(self.mean) - mu_np) if fixed_mean is not None else np.zeros_like(mu_np)
            tot_raw_sq = float(self.n_rows) * (var_np + diff_mu * diff_mu)
            self.centered_col_sq = B.asarray(tot_raw_sq) * (self.inv_scale * self.inv_scale)
            self.raw_group_means: Optional[Any] = (
                _sparse_group_means_raw(B, self._sp_handle, g_idx, self.n_rows, self.d_cols, sp_raw=self._sp_raw)
                if g_idx is not None
                else None
            )
        elif self.is_lazy:
            step = max(512, min(self.n_rows, 33_554_432 // max(1, self.d_cols)))
            s1 = B.zeros(self.d_cols)
            s2 = B.zeros(self.d_cols)
            g_sum = B.zeros((g_idx.n_groups, self.d_cols)) if g_idx is not None else None
            for s0 in range(0, self.n_rows, step):
                e0 = min(self.n_rows, s0 + step)
                blk = mat.row_chunk(B, s0, e0)
                s1 = s1 + B.sum(blk, axis=0)
                s2 = s2 + B.sum(blk * blk, axis=0)
                if g_idx is not None and g_sum is not None:
                    ind_b = B.zeros((e0 - s0, g_idx.n_groups))
                    ind_b[B.arange(e0 - s0, as_int=True), g_idx.codes[s0:e0]] = 1.0
                    g_sum = g_sum + ind_b.T @ blk
            mu_emp = s1 / float(self.n_rows)
            var_b = B.clip(s2 / float(self.n_rows) - mu_emp * mu_emp, min_val=0.0)
            sd_b = B.sqrt(var_b)
            act_b = sd_b > 1e-12
            if pol == "isotropic" and not pairs and B.any(act_b):
                rms_b = max(B.scalar(B.sqrt(B.mean(var_b[act_b]))), 1e-12)
                sc_b = B.where(act_b, rms_b, 1.0)
            elif pol == "poisson_shot" and not pairs and B.any(act_b):
                sc_b = B.asarray(compute_poisson_shot_scale_np(B.to_numpy(mu_emp), B.to_numpy(var_b), B.to_numpy(act_b)))
            else:
                sc_b = B.where(act_b, sd_b, 1.0)
            self.mean = fixed_mean if fixed_mean is not None else mu_emp
            self.raw_col_sum = s1
            self.scale = sc_b
            self.active = act_b
            self.inv_scale = B.where(act_b, 1.0 / sc_b, 0.0)
            d_mu = (self.mean - mu_emp) if fixed_mean is not None else B.zeros(self.d_cols)
            self.centered_col_sq = float(self.n_rows) * (var_b + d_mu * d_mu) * (self.inv_scale * self.inv_scale)
            self.raw_group_means = (g_sum / g_idx.counts[:, None]) if (g_idx is not None and g_sum is not None) else None
        else:
            mu_d, sc_d, act_d = compute_internal_mean_and_scale(B, mat, pairs, scale_policy=pol)
            self.mean = fixed_mean if fixed_mean is not None else mu_d
            self.raw_col_sum = float(self.n_rows) * mu_d
            self.scale = sc_d
            self.active = act_d
            self.inv_scale = B.where(act_d, 1.0 / sc_d, 0.0)
            xc = (mat - self.mean[None, :]) * self.inv_scale[None, :]
            self._dense_std: Optional[Any] = xc
            self.centered_col_sq = B.sum(xc * xc, axis=0)
            self.raw_group_means = g_idx.group_means(mat) if g_idx is not None else None

        if g_idx is not None and self.raw_group_means is not None:
            self.group_means_std: Optional[Any] = (
                self.raw_group_means - self.mean[None, :]
            ) * self.inv_scale[None, :]
            between_sq = B.sum(g_idx.counts[:, None] * (self.group_means_std * self.group_means_std), axis=0)
            self.within_dev_col_sq: Optional[Any] = B.clip(self.centered_col_sq - between_sq, min_val=0.0)
            if not self.is_lazy:
                self._dense_dev: Optional[Any] = self._dense_std - self.group_means_std[g_idx.codes]  # type: ignore[index]
            else:
                self._dense_dev = None
        else:
            self.group_means_std = None
            self.within_dev_col_sq = None
            self._dense_dev = None

    def release_transpose(self) -> None:
        if self._sp_handle is not None:
            self.B.release_sparse_transpose(self._sp_handle)

    def release_all(self) -> None:
        self._sp_handle = None

    def raw_mv(self, w_dk: Any) -> Any:
        """Compute `X_ingested @ w_dk` `(N, K)` without allocating `(N, D)`."""
        B = self.B
        if self._sp_handle is not None:
            return B.sparse_mm(self._sp_handle, w_dk, transpose=False)
        if self.is_lazy:
            k_cols = int(w_dk.shape[1])
            out = B.empty((self.n_rows, k_cols))
            step = max(512, min(self.n_rows, 33_554_432 // max(1, self.d_cols)))
            for s0 in range(0, self.n_rows, step):
                e0 = min(self.n_rows, s0 + step)
                out[s0:e0] = self._mat.row_chunk(B, s0, e0) @ w_dk
            return out
        return self._mat @ w_dk

    def raw_rmv(self, u_nk: Any) -> Any:
        """Compute `X_ingested.T @ u_nk` `(D, K)` without allocating `(N, D)`."""
        B = self.B
        if self._sp_handle is not None:
            return B.sparse_mm(self._sp_handle, u_nk, transpose=True)
        if self.is_lazy:
            k_cols = int(u_nk.shape[1])
            acc = B.zeros((self.d_cols, k_cols))
            step = max(512, min(self.n_rows, 33_554_432 // max(1, self.d_cols)))
            for s0 in range(0, self.n_rows, step):
                e0 = min(self.n_rows, s0 + step)
                acc = acc + self._mat.row_chunk(B, s0, e0).T @ u_nk[s0:e0]
            return acc
        return self._mat.T @ u_nk

    def std_mv(self, w_dk: Any) -> Any:
        """Compute `((X - mean) * inv_scale) @ w_dk` `(N, K)`."""
        if not self.is_lazy:
            return self._dense_std @ w_dk
        ws = w_dk * self.inv_scale[:, None]
        return self.raw_mv(ws) - (self.mean @ ws)[None, :]

    def std_rmv(self, u_nk: Any) -> Any:
        """Compute `((X - mean) * inv_scale).T @ u_nk` `(D, K)`."""
        if not self.is_lazy:
            return self._dense_std.T @ u_nk
        u_sum = self.B.sum(u_nk, axis=0)
        return (self.raw_rmv(u_nk) - self.mean[:, None] * u_sum[None, :]) * self.inv_scale[:, None]

    def dev_mv(self, w_dk: Any, g_idx: GroupIndex) -> Any:
        """Compute `(Z_std - group_means_std[codes]) @ w_dk` `(N, K)`."""
        if not self.is_lazy and self._dense_dev is not None:
            return self._dense_dev @ w_dk
        assert self.raw_group_means is not None
        ws = w_dk * self.inv_scale[:, None]
        return self.raw_mv(ws) - (self.raw_group_means @ ws)[g_idx.codes]

    def dev_rmv(self, u_within_centered: Any) -> Any:
        """Compute `(Z_std - group_means_std[codes]).T @ u` assuming `u` is within-group centered."""
        if not self.is_lazy and self._dense_dev is not None:
            return self._dense_dev.T @ u_within_centered
        return self.raw_rmv(u_within_centered) * self.inv_scale[:, None]

    def raw_sq_mv_1d(self, w_d: Any) -> Any:
        """Compute `(X_ingested ** 2) @ w_d` `(N,)` without allocating `(N, D)`."""
        B = self.B
        if self._sp_raw is not None:
            sq_sp = self._sp_raw.multiply(self._sp_raw)
            return B.asarray(np.asarray(sq_sp @ B.to_numpy(w_d), dtype=np.float64).ravel())
        if self.is_lazy:
            out = B.empty(self.n_rows)
            step = max(512, min(self.n_rows, 33_554_432 // max(1, self.d_cols)))
            for s0 in range(0, self.n_rows, step):
                e0 = min(self.n_rows, s0 + step)
                blk = self._mat.row_chunk(B, s0, e0)
                out[s0:e0] = (blk * blk) @ w_d
            return out
        return (self._mat * self._mat) @ w_d
