"""Abstract `ArrayBackend` and `GroupIndex` interfaces + shared backend-agnostic linear algebra.

Every estimator in `multiobserver` expresses its closed-form linear algebra against `ArrayBackend`
once — eliminating any duplication between CPU (`NumPyBackend`) and GPU (`TorchBackend`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
import math
from typing import Any, Optional, Sequence

import numpy as np


class GroupIndex(ABC):
    """Vectorized group scatter/gather index (`np.add.at` on CPU, `index_add_` on GPU)."""

    codes: Any
    counts: Any
    n_groups: int
    n_rows: int
    host_lists: list[np.ndarray]

    @abstractmethod
    def group_sums(self, x: Any) -> Any:
        """Sum rows of 2D `x` `(N, D)` within each group -> `(G, D)`."""

    def group_means(self, x: Any) -> Any:
        """Average rows of 2D `x` `(N, D)` within each group -> `(G, D)`."""
        return self.group_sums(x) / self.counts[:, None]

    def center_within(self, x: Any) -> tuple[Any, Any]:
        """Return `(x - group_means[codes], group_means)`."""
        g_means = self.group_means(x)
        return x - g_means[self.codes], g_means


class ArrayBackend(ABC):
    """Minimal, zero-overhead linear-algebra backend shared by NumPy CPU and PyTorch CUDA."""

    name: str
    is_torch: bool
    device_str: str

    @abstractmethod
    def context(self) -> AbstractContextManager[None]:
        """Execution context (`nullcontext` on NumPy, `torch.inference_mode()` on PyTorch)."""

    # --- Array construction & conversion ---
    @abstractmethod
    def asarray(self, x: Any) -> Any: ...

    @abstractmethod
    def as_bool(self, x: Any) -> Any: ...

    @abstractmethod
    def as_int(self, x: Any) -> Any: ...

    @abstractmethod
    def to_float(self, x: Any) -> Any: ...

    @abstractmethod
    def to_2d(self, raw: Any, name: str, *, allow_nan: bool = False) -> Any: ...

    @abstractmethod
    def to_1d_or_2d(self, raw: Any, name: str, *, allow_nan: bool = False) -> Any: ...

    @abstractmethod
    def to_numpy(self, x: Any) -> np.ndarray: ...

    @abstractmethod
    def to_output(self, x: Any, *, as_tensor: bool = False) -> Any: ...

    @abstractmethod
    def zeros(self, shape: tuple[int, ...] | int) -> Any: ...

    @abstractmethod
    def ones(self, shape: tuple[int, ...] | int) -> Any: ...

    @abstractmethod
    def empty(self, shape: tuple[int, ...] | int) -> Any: ...

    @abstractmethod
    def full(self, shape: tuple[int, ...] | int, fill_value: float) -> Any: ...

    @abstractmethod
    def eye(self, n: int) -> Any: ...

    @abstractmethod
    def arange(self, n: int, *, as_int: bool = False) -> Any: ...

    @abstractmethod
    def linspace_int(self, start: int, stop: int, num: int) -> Any: ...

    @abstractmethod
    def clone(self, x: Any) -> Any: ...

    @abstractmethod
    def broadcast_to(self, x: Any, shape: tuple[int, ...]) -> Any: ...

    # --- Structural & indexing ops ---
    @abstractmethod
    def size(self, x: Any) -> int: ...

    @abstractmethod
    def swapaxes(self, x: Any, axis1: int, axis2: int) -> Any: ...

    @abstractmethod
    def cat(self, arrays: Sequence[Any], axis: int = 0) -> Any: ...

    @abstractmethod
    def stack(self, arrays: Sequence[Any], axis: int = 0) -> Any: ...

    @abstractmethod
    def diag_vec(self, mat: Any) -> Any: ...

    @abstractmethod
    def diag_mat(self, vec: Any) -> Any: ...

    @abstractmethod
    def batch_diag(self, mat3: Any) -> Any: ...

    @abstractmethod
    def batch_diag_embed(self, vec2: Any) -> Any: ...

    @abstractmethod
    def flip(self, x: Any, axis: int) -> Any: ...

    @abstractmethod
    def nonzero_1d(self, mask: Any) -> Any: ...

    @abstractmethod
    def equal(self, a: Any, b: Any) -> bool: ...

    # --- Elementwise math & reductions ---
    @abstractmethod
    def where(self, cond: Any, x: Any, y: Any) -> Any: ...

    @abstractmethod
    def clip(self, x: Any, min_val: Optional[float] = None, max_val: Optional[float] = None) -> Any: ...

    @abstractmethod
    def maximum(self, x: Any, y: Any) -> Any: ...

    @abstractmethod
    def minimum(self, x: Any, y: Any) -> Any: ...

    @abstractmethod
    def abs(self, x: Any) -> Any: ...

    @abstractmethod
    def sqrt(self, x: Any) -> Any: ...

    @abstractmethod
    def exp(self, x: Any) -> Any: ...

    @abstractmethod
    def log(self, x: Any) -> Any: ...

    @abstractmethod
    def log1p(self, x: Any) -> Any: ...

    @abstractmethod
    def expm1(self, x: Any) -> Any: ...

    @abstractmethod
    def cos(self, x: Any) -> Any: ...

    @abstractmethod
    def sin(self, x: Any) -> Any: ...

    @abstractmethod
    def atan2(self, y: Any, x: Any) -> Any: ...

    @abstractmethod
    def hypot(self, x: Any, y: Any) -> Any: ...

    @abstractmethod
    def tanh(self, x: Any) -> Any: ...

    @abstractmethod
    def softmax(self, logits: Any, axis: int = -1) -> Any: ...

    @abstractmethod
    def isfinite(self, x: Any) -> Any: ...

    @abstractmethod
    def isnan(self, x: Any) -> Any: ...

    @abstractmethod
    def isinf(self, x: Any) -> Any: ...

    @abstractmethod
    def all(self, x: Any) -> bool: ...

    @abstractmethod
    def any(self, x: Any) -> bool: ...

    @abstractmethod
    def all_axis(self, x: Any, axis: int) -> Any: ...

    @abstractmethod
    def any_axis(self, x: Any, axis: int) -> Any: ...

    @abstractmethod
    def sum(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any: ...

    @abstractmethod
    def mean(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any: ...

    @abstractmethod
    def std(self, x: Any, axis: Optional[int] = None, ddof: int = 0, keepdims: bool = False) -> Any: ...

    @abstractmethod
    def var(self, x: Any, axis: Optional[int] = None, ddof: int = 0, keepdims: bool = False) -> Any: ...

    @abstractmethod
    def amax(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any: ...

    @abstractmethod
    def amin(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any: ...

    @abstractmethod
    def argmax(self, x: Any, axis: Optional[int] = None) -> Any: ...

    @abstractmethod
    def norm(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any: ...

    @abstractmethod
    def quantile(self, x: Any, q: float, axis: Optional[int] = None) -> Any: ...

    @abstractmethod
    def median(self, x: Any, axis: Optional[int] = None) -> Any: ...

    @abstractmethod
    def nanmedian(self, x: Any, axis: Optional[int] = None) -> Any: ...

    @abstractmethod
    def scalar(self, x: Any) -> float: ...

    # --- Linear algebra ---
    @abstractmethod
    def matmul(self, a: Any, b: Any) -> Any: ...

    @abstractmethod
    def bmm_vec(self, mat3: Any, vec2: Any) -> Any: ...

    @abstractmethod
    def inv(self, a: Any) -> Any: ...

    @abstractmethod
    def solve(self, a: Any, b: Any) -> Any: ...

    @abstractmethod
    def solve_triangular(self, a: Any, b: Any, *, upper: bool = False) -> Any: ...

    @abstractmethod
    def pinv(self, a: Any, rcond: float = 1e-12) -> Any: ...

    @abstractmethod
    def eigh(self, a: Any) -> tuple[Any, Any]: ...

    @abstractmethod
    def svd(self, a: Any) -> tuple[Any, Any, Any]: ...

    @abstractmethod
    def qr(self, a: Any) -> tuple[Any, Any]: ...

    @abstractmethod
    def cholesky(self, a: Any) -> Any: ...

    @abstractmethod
    def slogdet(self, a: Any) -> tuple[Any, Any]: ...

    @abstractmethod
    def cond(self, a: Any) -> float: ...

    @abstractmethod
    def group_index(self, groups: Sequence[object], n_rows: int) -> GroupIndex: ...

    def prepare_sparse_op(self, sp_raw: Any, *, need_transpose: bool = False) -> Any:
        """Prepare an opaque backend handle for a duck-typed 2D sparse matrix `sp_raw`."""
        _ = need_transpose
        return sp_raw

    def sparse_mm(self, handle: Any, dense_rhs: Any, *, transpose: bool = False) -> Any:
        """Compute `(sp_raw.T if transpose else sp_raw) @ dense_rhs` returning a backend 2D array."""
        mat = handle.T if transpose else handle
        return self.asarray(mat @ self.to_numpy(dense_rhs))

    def release_sparse_transpose(self, handle: Any) -> None:
        """Release any cached transpose buffer held by `handle` once M-steps finish."""
        _ = handle

    def empty_cache(self) -> None:
        """Release unused backend allocator cache blocks (no-op on CPU)."""
        return None

    # --- Shared backend-agnostic composite helpers ---
    def fast_right_svd(self, x: Any) -> tuple[Any, Any]:
        """Return `(s_vals_desc, vt_rows_desc)` via Gram `eigh` when `N > 2*D` or economy SVD."""
        n, d = int(x.shape[0]), int(x.shape[1])
        if n > 2 * d:
            gram = x.T @ x
            evals, evecs = self.eigh(0.5 * (gram + gram.T))
            s_vals = self.sqrt(self.clip(self.flip(evals, 0), min_val=0.0))
            vt = self.flip(evecs, 1).T
            return s_vals, vt
        _, s_vals, vt = self.svd(x)
        return s_vals, vt

    def fast_left_svd_u(self, x: Any, k: int) -> tuple[Any, Any, Any]:
        """Return top-`k_eff` `(u_top, s_top, vt_top)` using Gram `eigh` when `N > 2*D`."""
        n, d = int(x.shape[0]), int(x.shape[1])
        if n > 2 * d:
            gram = x.T @ x
            evals, evecs = self.eigh(0.5 * (gram + gram.T))
            s_desc = self.sqrt(self.clip(self.flip(evals, 0), min_val=1e-18))
            v_desc = self.flip(evecs, 1)
            k_eff = min(k, int(v_desc.shape[1]))
            u_top = (x @ v_desc[:, :k_eff]) / s_desc[:k_eff][None, :]
            return u_top, s_desc[:k_eff], v_desc[:, :k_eff].T
        u_svd, s_svd, vt_svd = self.svd(x)
        k_eff = min(k, int(u_svd.shape[1]))
        return u_svd[:, :k_eff], s_svd[:k_eff], vt_svd[:k_eff, :]

    def sym_psd_sqrt(self, mat: Any) -> Any:
        """Symmetric PSD matrix square root `L` satisfying `L @ L^T == sym(mat)` (2D or 3D)."""
        sym = 0.5 * (mat + self.swapaxes(mat, -1, -2))
        vals, vecs = self.eigh(sym)
        return vecs * self.sqrt(self.clip(vals, min_val=0.0))[..., None, :]

    def ledoit_wolf_cov(self, x: Any, *, extra_cov: Optional[Any] = None) -> tuple[Any, Any]:
        """Analytical Oracle/Ledoit-Wolf shrinkage covariance (+ optional EIV `extra_cov`)."""
        n, d = int(x.shape[0]), int(x.shape[1])
        mu = self.mean(x, axis=0)
        xc = x - mu[None, :]
        emp = (xc.T @ xc) / float(max(1, n))
        mu_trace = self.scalar(self.sum(self.diag_vec(emp))) / float(max(1, d))
        target = self.eye(d) * max(mu_trace, 1e-12)
        if n <= 1 or d == 1:
            shrink = 0.0 if n > 4 else 0.5
        else:
            diff_mat = emp - target
            denom = self.scalar(self.sum(diff_mat * diff_mat))
            if denom <= 1e-24:
                shrink = 0.0
            else:
                row_sq_norms = self.sum(xc * xc, axis=1)
                numer = (
                    self.scalar(self.mean(row_sq_norms * row_sq_norms))
                    - self.scalar(self.sum(emp * emp))
                ) / float(n)
                shrink = float(min(1.0, max(0.0, numer / denom)))

        cov = (1.0 - shrink) * emp + shrink * target
        if extra_cov is not None:
            ec = extra_cov if extra_cov.ndim == 2 else self.mean(extra_cov, axis=0)
            cov = cov + 0.5 * (ec + ec.T)
        cov = 0.5 * (cov + cov.T) + self.eye(d) * max(1e-10, mu_trace * 1e-8)
        return mu, cov

    @staticmethod
    def chunk_size(n_rows: int, elem_per_row: int, budget_elems: int = 2_097_152) -> int:
        """Bounded memory chunk size keeping temporary `(chunk, K, K)` buffers <= ~16 MB."""
        return max(256, min(int(n_rows), budget_elems // max(1, int(elem_per_row))))

    @staticmethod
    def safe_radius(k: int) -> float:
        return math.sqrt(float(k)) + 2.0
