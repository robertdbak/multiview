"""Pure-NumPy `ArrayBackend` and `GroupIndex` implementation (zero external imports)."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any, Optional, Sequence

import numpy as np

from ..units import is_sparse_2d, is_torch_tensor, reject_nonfinite_numpy
from .base import ArrayBackend, GroupIndex


def _unwrap_to_numpy(x: Any) -> np.ndarray:
    if is_torch_tensor(x):
        return x.detach().cpu().numpy()
    if is_sparse_2d(x):
        return np.asarray(x.toarray())
    return np.asarray(x)


class _NumPySparseOp:
    """Duck-typed 2D sparse forward/transpose pair for `NumPyBackend` (zero `scipy` imports)."""

    __slots__ = ("fwd", "rev")

    def __init__(self, sp_raw: Any, *, need_transpose: bool = False) -> None:
        self.fwd = sp_raw.tocsr() if hasattr(sp_raw, "tocsr") else sp_raw
        if need_transpose:
            tr = self.fwd.T
            self.rev: Optional[Any] = tr.tocsr() if hasattr(tr, "tocsr") else tr
        else:
            self.rev = None


class NumPyGroupIndex(GroupIndex):
    """Vectorized pure-NumPy group scatter/gather index (`np.add.at`)."""

    def __init__(self, groups: Sequence[object], n_rows: int, dtype: np.dtype[Any]) -> None:
        if len(groups) != n_rows:
            raise ValueError(f"`groups` length {len(groups)} does not match row count {n_rows}.")
        seen: dict[object, int] = {}
        codes_np = np.empty(n_rows, dtype=np.int64)
        buckets: list[list[int]] = []
        for idx, g in enumerate(groups):
            key = g.item() if (isinstance(g, np.generic) or is_torch_tensor(g)) else g
            c = seen.get(key)
            if c is None:
                c = len(seen)
                seen[key] = c
                buckets.append([])
            codes_np[idx] = c
            buckets[c].append(idx)
        self.codes = codes_np
        self.n_groups = len(buckets)
        self.n_rows = n_rows
        self.counts = np.array([len(b) for b in buckets], dtype=dtype)
        self.host_lists = [np.asarray(b, dtype=np.int64) for b in buckets]

    def group_sums(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_groups, x.shape[1]), dtype=x.dtype)
        np.add.at(out, self.codes, x)
        return out


class NumPyBackend(ArrayBackend):
    """100% pure-NumPy linear-algebra backend (`numpy` + stdlib only)."""

    def __init__(self, dtype: Any = np.float64) -> None:
        self.name = "numpy"
        self.is_torch = False
        self.device_str = "cpu"
        if dtype in ("float32", "fp32", "float", np.float32):
            self.dtype = np.dtype(np.float32)
        elif dtype in ("float64", "fp64", "double", np.float64, None):
            self.dtype = np.dtype(np.float64)
        else:
            raise ValueError(f"Unsupported NumPy `dtype={dtype!r}`; use 'float64' or 'float32'.")

    def context(self) -> AbstractContextManager[None]:
        return nullcontext()

    def asarray(self, x: Any) -> np.ndarray:
        if isinstance(x, np.ndarray) and x.dtype == self.dtype:
            return x
        return np.asarray(_unwrap_to_numpy(x), dtype=self.dtype)

    def as_bool(self, x: Any) -> np.ndarray:
        return np.asarray(_unwrap_to_numpy(x), dtype=bool)

    def as_int(self, x: Any) -> np.ndarray:
        return np.asarray(_unwrap_to_numpy(x), dtype=np.int64)

    def to_float(self, x: Any) -> np.ndarray:
        return np.asarray(_unwrap_to_numpy(x), dtype=self.dtype)

    def to_2d(self, raw: Any, name: str, *, allow_nan: bool = False) -> np.ndarray:
        arr = np.asarray(_unwrap_to_numpy(raw), dtype=self.dtype)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(
                f"Observer {name!r} must be a non-empty 2D array (N, D), got shape {arr.shape}."
            )
        reject_nonfinite_numpy(arr, name, allow_nan=allow_nan)
        return arr

    def to_1d_or_2d(self, raw: Any, name: str, *, allow_nan: bool = False) -> np.ndarray:
        arr = np.asarray(_unwrap_to_numpy(raw), dtype=self.dtype)
        if arr.ndim not in (1, 2) or arr.size < 1:
            raise ValueError(f"`{name}` must be a non-empty 1D or 2D array, got shape {arr.shape}.")
        chk = arr[None, :] if arr.ndim == 1 else arr
        reject_nonfinite_numpy(chk, name, allow_nan=allow_nan)
        return arr

    def to_numpy(self, x: Any) -> np.ndarray:
        arr = _unwrap_to_numpy(x)
        if np.issubdtype(arr.dtype, np.floating):
            return np.asarray(arr, dtype=np.float64)
        return np.asarray(arr)

    def to_output(self, x: Any, *, as_tensor: bool = False) -> Any:
        out_np = self.to_numpy(x)
        if not as_tensor:
            return out_np
        import importlib

        torch_mod = importlib.import_module("torch")
        with torch_mod.inference_mode():
            return torch_mod.as_tensor(out_np).clone()

    def zeros(self, shape: tuple[int, ...] | int) -> np.ndarray:
        return np.zeros(shape, dtype=self.dtype)

    def ones(self, shape: tuple[int, ...] | int) -> np.ndarray:
        return np.ones(shape, dtype=self.dtype)

    def empty(self, shape: tuple[int, ...] | int) -> np.ndarray:
        return np.empty(shape, dtype=self.dtype)

    def full(self, shape: tuple[int, ...] | int, fill_value: float) -> np.ndarray:
        return np.full(shape, fill_value, dtype=self.dtype)

    def eye(self, n: int) -> np.ndarray:
        return np.eye(n, dtype=self.dtype)

    def arange(self, n: int, *, as_int: bool = False) -> np.ndarray:
        return np.arange(n, dtype=np.int64 if as_int else self.dtype)

    def linspace_int(self, start: int, stop: int, num: int) -> np.ndarray:
        return np.linspace(start, stop, num, dtype=np.int64)

    def clone(self, x: Any) -> np.ndarray:
        return np.array(x, copy=True)

    def broadcast_to(self, x: Any, shape: tuple[int, ...]) -> np.ndarray:
        return np.broadcast_to(x, shape).copy()

    def size(self, x: Any) -> int:
        return int(np.size(x))

    def swapaxes(self, x: Any, axis1: int, axis2: int) -> np.ndarray:
        return np.swapaxes(x, axis1, axis2)

    def cat(self, arrays: Sequence[Any], axis: int = 0) -> np.ndarray:
        return np.concatenate(arrays, axis=axis)

    def stack(self, arrays: Sequence[Any], axis: int = 0) -> np.ndarray:
        return np.stack(arrays, axis=axis)

    def diag_vec(self, mat: Any) -> np.ndarray:
        return np.diag(mat)

    def diag_mat(self, vec: Any) -> np.ndarray:
        return np.diag(vec)

    def batch_diag(self, mat3: Any) -> np.ndarray:
        return np.diagonal(mat3, axis1=1, axis2=2)

    def batch_diag_embed(self, vec2: Any) -> np.ndarray:
        g, k = vec2.shape
        out = np.zeros((g, k, k), dtype=vec2.dtype)
        idx = np.arange(k)
        out[:, idx, idx] = vec2
        return out

    def flip(self, x: Any, axis: int) -> np.ndarray:
        return np.flip(x, axis=axis).copy()

    def nonzero_1d(self, mask: Any) -> np.ndarray:
        return np.where(mask)[0]

    def equal(self, a: Any, b: Any) -> bool:
        return bool(np.array_equal(a, b))

    def where(self, cond: Any, x: Any, y: Any) -> np.ndarray:
        return np.where(cond, x, y)

    def clip(self, x: Any, min_val: Optional[float] = None, max_val: Optional[float] = None) -> np.ndarray:
        return np.clip(x, min_val, max_val)

    def maximum(self, x: Any, y: Any) -> np.ndarray:
        return np.maximum(x, y)

    def minimum(self, x: Any, y: Any) -> np.ndarray:
        return np.minimum(x, y)

    def abs(self, x: Any) -> np.ndarray:
        return np.abs(x)

    def sqrt(self, x: Any) -> np.ndarray:
        return np.sqrt(x)

    def exp(self, x: Any) -> np.ndarray:
        return np.exp(x)

    def log(self, x: Any) -> np.ndarray:
        return np.log(x)

    def log1p(self, x: Any) -> np.ndarray:
        return np.log1p(x)

    def expm1(self, x: Any) -> np.ndarray:
        return np.expm1(x)

    def cos(self, x: Any) -> np.ndarray:
        return np.cos(x)

    def sin(self, x: Any) -> np.ndarray:
        return np.sin(x)

    def atan2(self, y: Any, x: Any) -> np.ndarray:
        return np.arctan2(y, x)

    def hypot(self, x: Any, y: Any) -> np.ndarray:
        return np.hypot(x, y)

    def tanh(self, x: Any) -> np.ndarray:
        return np.tanh(x)

    def softmax(self, logits: Any, axis: int = -1) -> np.ndarray:
        shifted = logits - np.max(logits, axis=axis, keepdims=True)
        ex = np.exp(shifted)
        return ex / np.maximum(np.sum(ex, axis=axis, keepdims=True), 1e-15)

    def isfinite(self, x: Any) -> np.ndarray:
        return np.isfinite(x)

    def isnan(self, x: Any) -> np.ndarray:
        return np.isnan(x)

    def isinf(self, x: Any) -> np.ndarray:
        return np.isinf(x)

    def all(self, x: Any) -> bool:
        return bool(np.all(x))

    def any(self, x: Any) -> bool:
        return bool(np.any(x))

    def all_axis(self, x: Any, axis: int) -> np.ndarray:
        return np.all(x, axis=axis)

    def any_axis(self, x: Any, axis: int) -> np.ndarray:
        return np.any(x, axis=axis)

    def sum(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        return np.sum(x, axis=axis, keepdims=keepdims)

    def mean(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        return np.mean(x, axis=axis, keepdims=keepdims)

    def std(self, x: Any, axis: Optional[int] = None, ddof: int = 0, keepdims: bool = False) -> Any:
        return np.std(x, axis=axis, ddof=ddof, keepdims=keepdims)

    def var(self, x: Any, axis: Optional[int] = None, ddof: int = 0, keepdims: bool = False) -> Any:
        return np.var(x, axis=axis, ddof=ddof, keepdims=keepdims)

    def amax(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        return np.amax(x, axis=axis, keepdims=keepdims)

    def amin(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        return np.amin(x, axis=axis, keepdims=keepdims)

    def argmax(self, x: Any, axis: Optional[int] = None) -> Any:
        return np.argmax(x, axis=axis)

    def norm(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> Any:
        return np.linalg.norm(x, axis=axis, keepdims=keepdims)

    def quantile(self, x: Any, q: float, axis: Optional[int] = None) -> Any:
        return np.quantile(x, q, axis=axis)

    def median(self, x: Any, axis: Optional[int] = None) -> Any:
        return np.median(x, axis=axis)

    def nanmedian(self, x: Any, axis: Optional[int] = None) -> Any:
        return np.nanmedian(x, axis=axis)

    def scalar(self, x: Any) -> float:
        return float(np.asarray(x).item())

    def matmul(self, a: Any, b: Any) -> np.ndarray:
        return np.matmul(a, b)

    def bmm_vec(self, mat3: Any, vec2: Any) -> np.ndarray:
        return np.matmul(mat3, vec2[..., None])[..., 0]

    def inv(self, a: Any) -> np.ndarray:
        return np.linalg.inv(a)

    def solve(self, a: Any, b: Any) -> np.ndarray:
        return np.linalg.solve(a, b)

    def solve_triangular(self, a: Any, b: Any, *, upper: bool = False) -> np.ndarray:
        _ = upper
        return np.linalg.solve(a, b)

    def pinv(self, a: Any, rcond: float = 1e-12) -> np.ndarray:
        return np.linalg.pinv(a, rcond=rcond)

    def eigh(self, a: Any) -> tuple[np.ndarray, np.ndarray]:
        return np.linalg.eigh(a)

    def svd(self, a: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return np.linalg.svd(a, full_matrices=False)

    def qr(self, a: Any) -> tuple[np.ndarray, np.ndarray]:
        return np.linalg.qr(a, mode="reduced")

    def cholesky(self, a: Any) -> np.ndarray:
        return np.linalg.cholesky(a)

    def slogdet(self, a: Any) -> tuple[Any, Any]:
        res = np.linalg.slogdet(a)
        return res[0], res[1]

    def cond(self, a: Any) -> float:
        return float(np.linalg.cond(a))

    def group_index(self, groups: Sequence[object], n_rows: int) -> GroupIndex:
        return NumPyGroupIndex(groups, n_rows, self.dtype)

    def prepare_sparse_op(self, sp_raw: Any, *, need_transpose: bool = False) -> Any:
        return _NumPySparseOp(sp_raw, need_transpose=need_transpose)

    def sparse_mm(self, handle: Any, dense_rhs: Any, *, transpose: bool = False) -> np.ndarray:
        rhs = self.asarray(dense_rhs)
        if transpose:
            op = handle.rev if (isinstance(handle, _NumPySparseOp) and handle.rev is not None) else (
                handle.fwd.T if isinstance(handle, _NumPySparseOp) else handle.T
            )
        else:
            op = handle.fwd if isinstance(handle, _NumPySparseOp) else handle
        return np.asarray(op @ rhs, dtype=self.dtype)

    def release_sparse_transpose(self, handle: Any) -> None:
        if isinstance(handle, _NumPySparseOp):
            handle.rev = None
