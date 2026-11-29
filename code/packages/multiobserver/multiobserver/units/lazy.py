"""Zero-dependency lazy 2D matrix wrapper for sparse (`toarray`) and large host arrays.

Allows `multiobserver` to ingest high-dimensional `scipy.sparse`-like matrices (via pure
Python duck-typing `hasattr(x, 'toarray')`, with zero `scipy` imports) and multi-gigabyte
host `numpy.ndarray` views on GPU without materializing full `(N, D)` `float64` tensors in
VRAM at once. All exact Gram, cross-observer CCA, and projection operations stream bounded
row/column chunks onto `ArrayBackend`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from .types import is_torch_tensor, reject_nonfinite_numpy

if TYPE_CHECKING:
    from ..backend.base import ArrayBackend

LAZY_HOST_ELEM_THRESHOLD = 64_000_000  # >= ~512 MB in float64 per observer


def is_sparse_2d(x: object) -> bool:
    """Return True iff `x` is a duck-typed 2D sparse matrix (`hasattr(x, 'toarray')`)."""
    if isinstance(x, np.ndarray) or is_torch_tensor(x) or hasattr(x, "units"):
        return False
    if not (hasattr(x, "toarray") and hasattr(x, "shape")):
        return False
    shp = getattr(x, "shape", ())
    return isinstance(shp, tuple) and len(shp) == 2


def validate_sparse_2d(raw: Any, name: str, *, allow_nan: bool = False) -> bool:
    """Validate shape and finiteness of a duck-typed 2D sparse matrix; return `has_nan`."""
    n_rows, n_cols = int(raw.shape[0]), int(raw.shape[1])
    if n_rows < 1 or n_cols < 1:
        raise ValueError(
            f"Observer {name!r} must be a non-empty 2D matrix (N, D), got shape {(n_rows, n_cols)}."
        )
    if hasattr(raw, "data"):
        nz = np.asarray(raw.data)
        if nz.size == 0 or not np.issubdtype(nz.dtype, np.number):
            return False
        has_inf = bool(np.isinf(nz).any())
        has_nan = bool(np.isnan(nz).any())
        if not has_inf and (allow_nan or not has_nan):
            return has_nan
    # Fall back to chunked row scan to report exact offending column indices
    found_nan = False
    step = max(256, min(n_rows, 16_777_216 // max(1, n_cols)))
    for s0 in range(0, n_rows, step):
        sub = np.asarray(raw[s0 : min(n_rows, s0 + step)].toarray(), dtype=np.float64)
        reject_nonfinite_numpy(sub, name, allow_nan=allow_nan)
        if allow_nan and not found_nan and bool(np.isnan(sub).any()):
            found_nan = True
    return found_nan


def validate_large_numpy_2d(arr: np.ndarray, name: str, *, allow_nan: bool = False) -> bool:
    """Validate finiteness of a large 2D NumPy array in bounded row chunks; return `has_nan`."""
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(
            f"Observer {name!r} must be a non-empty 2D array (N, D), got shape {arr.shape}."
        )
    if not np.issubdtype(arr.dtype, np.number):
        arr_f = np.asarray(arr, dtype=np.float64)
        reject_nonfinite_numpy(arr_f, name, allow_nan=allow_nan)
        return bool(np.isnan(arr_f).any()) if allow_nan else False
    n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    step = max(512, min(n_rows, 33_554_432 // max(1, n_cols)))
    found_nan = False
    for s0 in range(0, n_rows, step):
        sub = arr[s0 : min(n_rows, s0 + step)]
        reject_nonfinite_numpy(sub, name, allow_nan=allow_nan)
        if allow_nan and not found_nan and np.issubdtype(sub.dtype, np.floating) and bool(np.isnan(sub).any()):
            found_nan = True
    return found_nan


class LazyMatrix2D:
    """Bounded-memory 2D matrix view over a sparse matrix or large host `np.ndarray`."""

    def __init__(
        self,
        raw: Any,
        *,
        has_nan: bool = False,
        row_idx: Optional[np.ndarray] = None,
        log1p: bool = False,
        inv_exp: Optional[np.ndarray] = None,
    ) -> None:
        self._raw = raw
        self._is_sparse = is_sparse_2d(raw)
        self._row_idx = np.asarray(row_idx, dtype=np.int64) if row_idx is not None else None
        self._log1p = bool(log1p)
        self._inv_exp = np.asarray(inv_exp, dtype=np.float64) if inv_exp is not None else None
        n_r = len(self._row_idx) if self._row_idx is not None else int(raw.shape[0])
        self.shape: tuple[int, int] = (n_r, int(raw.shape[1]))
        self.ndim: int = 2
        self.has_nan: bool = bool(has_nan)
        self._csc_cache: Any = None

    def _finish_chunk(self, B: "ArrayBackend", sub: Any, row_exp: Optional[np.ndarray]) -> Any:
        arr = B.asarray(sub)
        if row_exp is not None:
            arr = arr * B.asarray(row_exp)[:, None]
        if self._log1p:
            arr = B.where(B.isnan(arr), arr, B.log1p(B.clip(arr, min_val=0.0)))
        return arr

    def slice_rows(self, row_idx: np.ndarray) -> "LazyMatrix2D":
        idx = np.asarray(row_idx, dtype=np.int64)
        sub_exp = self._inv_exp[idx] if self._inv_exp is not None else None
        if self._is_sparse and not self._log1p and sub_exp is None:
            base = self._raw[self._row_idx[idx]] if self._row_idx is not None else self._raw[idx]
            has_n = self.has_nan
            if has_n and hasattr(base, "data"):
                nz = np.asarray(base.data)
                has_n = bool(np.isnan(nz).any()) if (nz.size > 0 and np.issubdtype(nz.dtype, np.floating)) else False
            return LazyMatrix2D(base, has_nan=has_n)
        composed = self._row_idx[idx] if self._row_idx is not None else idx
        return LazyMatrix2D(
            self._raw, has_nan=self.has_nan, row_idx=composed, log1p=self._log1p, inv_exp=sub_exp
        )

    def row_chunk(self, B: "ArrayBackend", s0: int, e0: int) -> Any:
        sub = self._raw[self._row_idx[s0:e0]] if self._row_idx is not None else self._raw[s0:e0]
        if hasattr(sub, "toarray"):
            sub = sub.toarray()
        return self._finish_chunk(B, sub, self._inv_exp[s0:e0] if self._inv_exp is not None else None)

    def gather_rows_dense(self, B: "ArrayBackend", idx_np: np.ndarray) -> Any:
        ix = np.asarray(idx_np, dtype=np.int64)
        eff = self._row_idx[ix] if self._row_idx is not None else ix
        sub = self._raw[eff]
        if hasattr(sub, "toarray"):
            sub = sub.toarray()
        return self._finish_chunk(B, sub, self._inv_exp[ix] if self._inv_exp is not None else None)

    def col_chunk(self, B: "ArrayBackend", c0: int, c1: int) -> Any:
        if self._is_sparse:
            if self._csc_cache is None:
                base = self._raw[self._row_idx] if self._row_idx is not None else self._raw
                self._csc_cache = base.tocsc() if hasattr(base, "tocsc") else base
            sub = self._csc_cache[:, c0:c1]
            if hasattr(sub, "toarray"):
                sub = sub.toarray()
            return self._finish_chunk(B, sub, self._inv_exp)
        sub = self._raw[self._row_idx, c0:c1] if self._row_idx is not None else self._raw[:, c0:c1]
        return self._finish_chunk(B, sub, self._inv_exp)

    def to_dense_backend(self, B: "ArrayBackend") -> Any:
        return self.row_chunk(B, 0, self.shape[0])

    def sparse_raw_matrix(self) -> Optional[Any]:
        """Return underlying sliced 2D sparse matrix when `not has_nan` and algebra-capable, else `None`."""
        if not self._is_sparse or self.has_nan or self._log1p or self._inv_exp is not None:
            return None
        if not (hasattr(self._raw, "multiply") and hasattr(self._raw, "mean") and hasattr(self._raw, "T")):
            return None
        return self._raw[self._row_idx] if self._row_idx is not None else self._raw

    def transform_ingest(
        self,
        B: "ArrayBackend",
        *,
        use_log1p: bool = False,
        inv_exposure: Optional[Any] = None,
    ) -> "LazyMatrix2D":
        """Apply one-time `x * inv_exposure` and/or `log1p` on ingest while preserving 100% CSR sparsity."""
        if not use_log1p and inv_exposure is None:
            return self
        inv_np = B.to_numpy(inv_exposure) if inv_exposure is not None else None
        sp_raw = self.sparse_raw_matrix()
        if sp_raw is not None and hasattr(sp_raw, "tocsr") and hasattr(sp_raw, "astype"):
            csr = sp_raw.astype(np.float64, copy=True).tocsr()
            if use_log1p and csr.data.size > 0 and float(np.min(csr.data)) < -1e-9:
                raise ValueError("`Log1p` channels require non-negative values (>= 0).")
            vals = np.asarray(csr.data, dtype=np.float64)
            if inv_np is not None:
                vals = vals * np.repeat(inv_np, np.diff(csr.indptr))
            csr.data = np.log1p(np.maximum(0.0, vals)) if use_log1p else vals
            return LazyMatrix2D(csr, has_nan=False)

        if use_log1p:
            step = max(512, min(self.shape[0], 33_554_432 // max(1, self.shape[1])))
            for s0 in range(0, self.shape[0], step):
                blk = self.row_chunk(B, s0, min(self.shape[0], s0 + step))
                if B.scalar(B.amin(B.where(B.isfinite(blk), blk, 0.0))) < -1e-9:
                    raise ValueError("`Log1p` channels require non-negative values (>= 0).")
        comb_exp = (self._inv_exp * inv_np) if (self._inv_exp is not None and inv_np is not None) else (inv_np if inv_np is not None else self._inv_exp)
        return LazyMatrix2D(
            self._raw, has_nan=self.has_nan, row_idx=self._row_idx,
            log1p=(self._log1p or use_log1p), inv_exp=comb_exp,
        )


def is_lazy_matrix(x: object) -> bool:
    return isinstance(x, LazyMatrix2D)


def maybe_wrap_lazy_2d(
    B: "ArrayBackend",
    raw: Any,
    name: str,
    *,
    allow_nan: bool = False,
    allow_lazy: bool = False,
) -> Any:
    """Convert `raw` via `B.to_2d` or wrap in `LazyMatrix2D` when sparse / huge on GPU."""
    if isinstance(raw, LazyMatrix2D):
        if not allow_nan and raw.has_nan:
            validate_sparse_2d(raw._raw, name, allow_nan=False) if raw._is_sparse else validate_large_numpy_2d(raw._raw, name, allow_nan=False)
        return raw if allow_lazy else raw.to_dense_backend(B)
    if is_sparse_2d(raw):
        has_nan = validate_sparse_2d(raw, name, allow_nan=allow_nan)
        if allow_lazy:
            return LazyMatrix2D(raw, has_nan=has_nan)
        return B.to_2d(raw.toarray(), name, allow_nan=allow_nan)
    if allow_lazy and B.is_torch and isinstance(raw, np.ndarray) and raw.ndim == 2 and raw.size >= LAZY_HOST_ELEM_THRESHOLD:
        has_nan = validate_large_numpy_2d(raw, name, allow_nan=allow_nan)
        return LazyMatrix2D(raw, has_nan=has_nan)
    return B.to_2d(raw, name, allow_nan=allow_nan)


def slice_rows_2d(B: "ArrayBackend", mat: Any, idx_np: np.ndarray, idx_b: Any) -> Any:
    """Slice rows of either a `LazyMatrix2D` or a backend 2D tensor."""
    if isinstance(mat, LazyMatrix2D):
        return mat.slice_rows(idx_np)
    return mat[idx_b]
