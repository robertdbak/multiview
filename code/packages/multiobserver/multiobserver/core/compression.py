"""High-dimensional (`D_m >> N` or large `D_m`) SI-standardized + canonical cross-observer compression.

When `r_target < D_m` and peer observers are passed, `fit_view_compressor` constructs a hybrid
canonical cross-observer subspace (`CCA(Z_m, Z_{-m})` + orthogonal residual SVD eigen-modes) on
`ArrayBackend`, ensuring `<1%`-variance shared signals buried behind loud private modes are
never discarded while diagonalizing correlated private blocks in `Psi_m`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import numpy as np

from ..backend.base import ArrayBackend
from ..units import LazyMatrix2D
from .compression_gram import fit_panel_compressors_gram, fit_single_compressor_gram

MaxDimSpec = Optional[Union[int, str]]


def validate_max_dim(max_dim: MaxDimSpec) -> MaxDimSpec:
    """Validate `max_dim` (`None`, `'auto'`, or integer `>= 2`)."""
    if max_dim is None:
        return None
    if isinstance(max_dim, str):
        if max_dim != "auto":
            raise ValueError(f"`max_dim` string must be 'auto' (or pass None / int >= 2), got {max_dim!r}.")
        return "auto"
    if isinstance(max_dim, (int, np.integer)) and not isinstance(max_dim, bool):
        val = int(max_dim)
        if val < 2:
            raise ValueError(f"`max_dim` integer must be >= 2, got {max_dim!r}.")
        return val
    raise TypeError(f"`max_dim` must be None, 'auto', or int >= 2, got {type(max_dim).__name__}.")


def target_compressed_rank(
    d_int: int,
    has_periodic: bool,
    n_eff: int,
    max_dim: MaxDimSpec,
    min_k: Optional[int] = None,
) -> Optional[int]:
    """Compute target compression rank for an observer (`None` if no compression should run)."""
    if max_dim is None or has_periodic:
        return None
    if max_dim == "auto":
        if d_int <= 64:
            return None
        auto_cap = max(384, (int(min_k) + 32) if min_k is not None else 384)
        return max(4, min(auto_cap, d_int - 1, int(0.55 * n_eff), max(4, n_eff - 2)))
    cap = int(max_dim)
    if d_int <= cap:
        return None
    return max(2, min(cap, d_int, max(2, n_eff - 1)))


@dataclass(frozen=True)
class ViewCompressor:
    """Backend-agnostic SI-standardized + canonical subspace compressor."""

    mu0: Any
    sc0: Any
    act0: Any  # bool array/tensor (D_m,)
    V_r: Any  # (D_m, r) with V_r^T @ V_r = I_r

    @property
    def n_components(self) -> int:
        return int(self.V_r.shape[1])

    def encode(self, B: ArrayBackend, mat_int: Any) -> Any:
        """Project `mat_int` `(N, D_m)` onto `(N, r)` (streaming bounded chunks + MAR support)."""
        n_rows, d_m = int(mat_int.shape[0]), int(mat_int.shape[1])
        r = self.n_components
        act_f = B.to_float(self.act0)

        if isinstance(mat_int, LazyMatrix2D):
            sp_r = mat_int.sparse_raw_matrix()
            if sp_r is not None:
                vr_np = B.to_numpy(self.V_r)
                inv_sc_np = B.to_numpy(act_f / self.sc0)
                w_np = vr_np * inv_sc_np[:, None]
                mu_np = B.to_numpy(self.mu0)
                z_np = np.asarray(sp_r @ w_np, dtype=np.float64) - (mu_np @ w_np)[None, :]
                return B.asarray(z_np)
            if not mat_int.has_nan:
                out_l = B.empty((n_rows, r))
                step = max(512, min(n_rows, 33_554_432 // max(1, d_m)))
                for s0 in range(0, n_rows, step):
                    e0 = min(n_rows, s0 + step)
                    blk = mat_int.row_chunk(B, s0, e0)
                    out_l[s0:e0] = (((blk - self.mu0[None, :]) / self.sc0[None, :]) * act_f[None, :]) @ self.V_r
                return out_l
            mat_int = mat_int.to_dense_backend(B)

        if B.all(B.isfinite(mat_int)):
            if n_rows * d_m > 33_554_432:
                out_c = B.empty((n_rows, r))
                step = max(512, min(n_rows, 33_554_432 // max(1, d_m)))
                for s0 in range(0, n_rows, step):
                    e0 = min(n_rows, s0 + step)
                    out_c[s0:e0] = (((mat_int[s0:e0] - self.mu0[None, :]) / self.sc0[None, :]) * act_f[None, :]) @ self.V_r
                return out_c
            x_std = ((mat_int - self.mu0[None, :]) / self.sc0[None, :]) * act_f[None, :]
            return x_std @ self.V_r

        row_fin = B.isfinite(mat_int)
        obs = row_fin & B.as_bool(self.act0)[None, :]
        x_zero = B.where(obs, (mat_int - self.mu0[None, :]) / self.sc0[None, :], 0.0)
        out = B.full((n_rows, r), float("nan"))

        full_rows = B.all_axis(row_fin, axis=1)
        if B.any(full_rows):
            out[full_rows] = x_zero[full_rows] @ self.V_r

        part_rows = (~full_rows) & B.any_axis(obs, axis=1)
        if B.any(part_rows):
            vv_flat = (self.V_r[:, :, None] * self.V_r[:, None, :]).reshape(d_m, r * r)
            eye_r = B.eye(r)
            idx_p = B.nonzero_1d(part_rows)
            n_p = B.size(idx_p)
            chunk = B.chunk_size(n_p, r * r)
            for s0 in range(0, n_p, chunk):
                sl = idx_p[s0 : min(n_p, s0 + chunk)]
                b_len = B.size(sl)
                g_b = (B.to_float(obs[sl]) @ vv_flat).reshape(b_len, r, r) + 1e-4 * eye_r[None, :, :]
                rhs_b = (x_zero[sl] @ self.V_r)[..., None]
                out[sl] = B.solve(g_b, rhs_b)[..., 0]
        return out

    def decode(self, z_mat: Any) -> Any:
        """Lift compressed coordinates `(N, r)` back to `(N, D_m)` internal coordinates."""
        return (z_mat @ self.V_r.T) * self.sc0[None, :] + self.mu0[None, :]

    def lift_loadings(self, a_comp: Any) -> Any:
        """Lift compressed loading matrix `(r, K)` to `(D_m, K)` in native units."""
        return (self.V_r * self.sc0[:, None]) @ a_comp

    def to_numpy_compressor(self, B: ArrayBackend) -> "ViewCompressor":
        return ViewCompressor(
            mu0=B.to_numpy(self.mu0),
            sc0=B.to_numpy(self.sc0),
            act0=np.asarray(B.to_numpy(self.act0), dtype=bool),
            V_r=B.to_numpy(self.V_r),
        )

    @classmethod
    def from_numpy_compressor(cls, B: ArrayBackend, vc: "ViewCompressor") -> "ViewCompressor":
        return cls(
            mu0=B.asarray(vc.mu0),
            sc0=B.asarray(vc.sc0),
            act0=B.as_bool(vc.act0),
            V_r=B.asarray(vc.V_r),
        )


def fit_view_compressor(
    B: ArrayBackend,
    mat_int: Any,
    r_target: int,
    other_mats: Optional[Sequence[Any]] = None,
) -> ViewCompressor:
    """Fit a train-only `ViewCompressor` on backend `B`."""
    mu0, sc0, act0, v_r = fit_single_compressor_gram(B, mat_int, r_target, other_mats=other_mats)
    return ViewCompressor(mu0=mu0, sc0=sc0, act0=act0, V_r=v_r)


def fit_panel_view_compressors(
    B: ArrayBackend,
    all_mats: Sequence[Any],
    all_pairs: Sequence[tuple[tuple[int, int], ...]],
    n_eff_base: int,
    max_dim: MaxDimSpec,
    target_idx: Optional[int],
    min_k: Optional[int] = None,
) -> list[Optional[ViewCompressor]]:
    """Fit `ViewCompressor` across all observers in `all_mats` (single-pass Gram/CCA when finite,
    or exact row-wise MAR fallback when any observer contains NaNs)."""
    m_tot = len(all_mats)
    if max_dim is None:
        return [None] * m_tot

    any_nan = any(
        (m.has_nan if isinstance(m, LazyMatrix2D) else (not B.all(B.isfinite(m))))
        for m in all_mats
    )
    if not any_nan:
        r_targets: list[Optional[int]] = []
        peer_flags: list[bool] = []
        for m_i, (m_sub, pairs) in enumerate(zip(all_mats, all_pairs)):
            is_elig = (m_i != target_idx) and not bool(pairs)
            peer_flags.append(is_elig)
            if not is_elig:
                r_targets.append(None)
            else:
                r_targets.append(target_compressed_rank(int(m_sub.shape[1]), False, n_eff_base, max_dim, min_k=min_k))
        tuples = fit_panel_compressors_gram(B, all_mats, r_targets, peer_flags)
        return [
            ViewCompressor(mu0=t[0], sc0=t[1], act0=t[2], V_r=t[3]) if t is not None else None
            for t in tuples
        ]

    dense_mats = [m.to_dense_backend(B) if isinstance(m, LazyMatrix2D) else m for m in all_mats]
    out_vcs: list[Optional[ViewCompressor]] = []
    for m_i, (m_sub, pairs) in enumerate(zip(dense_mats, all_pairs)):
        comp_in = prepare_rowwise_mar_compressor_inputs(
            B, m_sub, pairs, n_eff_base, max_dim, m_i, target_idx, dense_mats, all_pairs, min_k=min_k
        )
        if comp_in is not None:
            m_fit, r_comp, peers = comp_in
            out_vcs.append(fit_view_compressor(B, m_fit, r_comp, other_mats=peers))
        else:
            out_vcs.append(None)
    return out_vcs


def prepare_rowwise_mar_compressor_inputs(
    B: ArrayBackend,
    m_sub: Any,
    pairs: tuple[tuple[int, int], ...],
    n_eff_base: int,
    max_dim: MaxDimSpec,
    m_i: int,
    target_idx: Optional[int],
    all_sub_mats: Sequence[Any],
    all_pairs: Sequence[tuple[tuple[int, int], ...]],
    min_k: Optional[int] = None,
) -> Optional[tuple[Any, int, list[Any]]]:
    """Return `(m_fit, r_comp, peers)` for `fit_view_compressor` on finite or row-wise MAR observers."""
    if m_i == target_idx or bool(pairs):
        return None
    if isinstance(m_sub, LazyMatrix2D):
        m_sub = m_sub.to_dense_backend(B)
    fin_m = B.isfinite(m_sub)
    has_nan_m = not B.all(fin_m)
    if not has_nan_m:
        r_comp = target_compressed_rank(int(m_sub.shape[1]), False, n_eff_base, max_dim, min_k=min_k)
        if r_comp is None:
            return None
        row_sel = B.as_bool(B.ones(int(m_sub.shape[0])))
        m_fit = m_sub
    else:
        row_all = B.all_axis(fin_m, axis=1)
        row_any = B.any_axis(fin_m, axis=1)
        n_obs_m = int(B.scalar(B.sum(B.to_float(row_all))))
        if n_obs_m < 6 or not B.equal(row_all, row_any):
            return None
        n_eff_m = min(n_eff_base, max(2, n_obs_m - 1))
        r_comp = target_compressed_rank(int(m_sub.shape[1]), False, n_eff_m, max_dim, min_k=min_k)
        if r_comp is None:
            return None
        row_sel = row_all
        m_fit = m_sub[row_sel]

    n_fit = int(m_fit.shape[0])
    peers: list[Any] = []
    for j, (pj_raw, pj_pairs) in enumerate(zip(all_sub_mats, all_pairs)):
        if j == m_i or j == target_idx or bool(pj_pairs):
            continue
        pj_full = pj_raw.to_dense_backend(B) if isinstance(pj_raw, LazyMatrix2D) else pj_raw
        pj = pj_full if not has_nan_m else pj_full[row_sel]
        fin_j = B.isfinite(pj)
        if B.all(fin_j):
            peers.append(pj)
        else:
            rj_all = B.all_axis(fin_j, axis=1)
            rj_any = B.any_axis(fin_j, axis=1)
            n_obs_j = int(B.scalar(B.sum(B.to_float(rj_all))))
            if n_obs_j >= max(6, n_fit // 2) and B.equal(rj_all, rj_any):
                mu_j = B.mean(pj[rj_all], axis=0)
                pj_fill = B.where(rj_all[:, None], pj, mu_j[None, :])
                peers.append(pj_fill)
    return m_fit, r_comp, peers
