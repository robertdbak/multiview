"""PyTorch / CUDA `ArrayBackend` and `GroupIndex` implementation.

This is the ONLY module in `multiobserver` that imports `torch`, and it is loaded lazily
only when `device='cuda'`, `device='torch-cpu'`, `torch.device`, or `torch.Tensor` inputs
are used. All operations execute strictly inside `torch.inference_mode()` (cuBLAS/cuSOLVER,
zero autograd graph overhead, zero SGD).
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Optional, Sequence, Union
import warnings

import numpy as np
import torch

from .base import ArrayBackend, GroupIndex


def resolve_torch_device(device: Union[str, torch.device] = "cuda") -> torch.device:
    """Resolve target `torch.device` (`'cuda'` requires CUDA; `'torch-cpu'` -> CPU)."""
    if isinstance(device, torch.device):
        dev = device
    elif device == "torch-cpu":
        dev = torch.device("cpu")
    elif device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested for `multiobserver`, but `torch.cuda.is_available()` is False. "
            "Pass `device='auto'` or `device='cpu'`."
        )
    return dev


def resolve_torch_dtype(dtype: Any = torch.float64) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f"`dtype` must be float32 or float64, got {dtype!r}.")
        return dtype
    if dtype in ("float64", "fp64", "double", np.float64, None):
        return torch.float64
    if dtype in ("float32", "fp32", "float", np.float32):
        return torch.float32
    raise ValueError(f"Unsupported `dtype={dtype!r}`; use 'float64' or 'float32'.")


def reject_nonfinite_tensor(t: torch.Tensor, name: str, *, allow_nan: bool = False) -> None:
    """Enforce the finite-observer contract in a single GPU reduction."""
    if bool(torch.isfinite(t).all()):
        return
    if bool(torch.isinf(t).any()):
        bad_cols = torch.where(torch.isinf(t).any(dim=0))[0].detach().cpu().tolist()
        raise ValueError(f"Observer {name!r} contains +/-inf values in column(s) {bad_cols}.")
    if not allow_nan and bool(torch.isnan(t).any()):
        bad_cols = torch.where(torch.isnan(t).any(dim=0))[0].detach().cpu().tolist()
        n_bad = int(torch.isnan(t).sum().item())
        raise ValueError(
            f"Observer {name!r} contains {n_bad} NaN value(s) in column(s) {bad_cols}; "
            f"all observers must be finite (or opt into `nan_policy='marginalize'`)."
        )


def _csr_nbytes(csr: Any, dtype: torch.dtype, idx_bytes: int) -> int:
    nnz = int(len(csr.data))
    elem_bytes = 8 if dtype == torch.float64 else 4
    return (int(csr.shape[0]) + 1 + nnz) * idx_bytes + nnz * elem_bytes


def _duck_to_torch_csr(sp_mat: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    csr = sp_mat.tocsr() if hasattr(sp_mat, "tocsr") else sp_mat
    use_i32 = int(len(csr.data)) < 2_000_000_000 and max(int(csr.shape[0]), int(csr.shape[1])) < 2_000_000_000
    np_idx = np.int32 if use_i32 else np.int64
    th_idx = torch.int32 if use_i32 else torch.int64
    crow = torch.as_tensor(np.asarray(csr.indptr, dtype=np_idx), device=device, dtype=th_idx)
    col = torch.as_tensor(np.asarray(csr.indices, dtype=np_idx), device=device, dtype=th_idx)
    val = torch.as_tensor(np.asarray(csr.data), device=device, dtype=dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.sparse_csr_tensor(crow, col, val, size=tuple(int(x) for x in csr.shape), device=device, dtype=dtype)


class _TorchSparseOp:
    """cuSPARSE / PyTorch CSR forward and optional transpose handle with host-CSR spillover."""

    __slots__ = ("fwd", "rev", "cpu_fwd", "cpu_rev")

    def __init__(self, sp_raw: Any, device: torch.device, dtype: torch.dtype, *, need_transpose: bool) -> None:
        csr = sp_raw.tocsr() if hasattr(sp_raw, "tocsr") else sp_raw
        use_i32 = int(len(csr.data)) < 2_000_000_000 and max(int(csr.shape[0]), int(csr.shape[1])) < 2_000_000_000
        need_b = _csr_nbytes(csr, dtype, 4 if use_i32 else 8)
        self.fwd: Optional[torch.Tensor] = None
        self.rev: Optional[torch.Tensor] = None
        self.cpu_fwd: Any = None
        self.cpu_rev: Any = None

        def _can_fit_csr(req_b: int) -> bool:
            if device.type != "cuda":
                return True
            free_b, total_b = torch.cuda.mem_get_info(device)
            headroom_b = max(768 << 20, min(1536 << 20, total_b // 10))
            threshold_b = int(req_b * 1.10) + headroom_b
            if free_b < threshold_b:
                torch.cuda.empty_cache()
                free_b, _ = torch.cuda.mem_get_info(device)
            return free_b >= threshold_b

        if _can_fit_csr(need_b):
            try:
                self.fwd = _duck_to_torch_csr(csr, device, dtype)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.fwd = None
        if self.fwd is None:
            self.cpu_fwd = csr

        if need_transpose:
            csr_t = csr.T.tocsr() if hasattr(csr.T, "tocsr") else csr.T
            if _can_fit_csr(need_b):
                try:
                    self.rev = _duck_to_torch_csr(csr_t, device, dtype)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    self.rev = None
            if self.rev is None:
                self.cpu_rev = csr_t


class TorchGroupIndex(GroupIndex):
    """Zero-loop GPU scatter/gather group indexer (`index_add_` across arbitrary `G` groups)."""

    def __init__(
        self,
        groups: Sequence[object],
        n_rows: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if len(groups) != n_rows:
            raise ValueError(f"`groups` length {len(groups)} does not match row count {n_rows}.")
        seen: dict[object, int] = {}
        codes_np = np.empty(n_rows, dtype=np.int64)
        buckets: list[list[int]] = []
        for i, g in enumerate(groups):
            key = g.item() if isinstance(g, (np.generic, torch.Tensor)) else g
            c = seen.get(key)
            if c is None:
                c = len(seen)
                seen[key] = c
                buckets.append([])
            codes_np[i] = c
            buckets[c].append(i)
        self.n_groups = len(buckets)
        self.n_rows = n_rows
        counts_np = np.array([len(b) for b in buckets], dtype=np.float64)
        self.codes = torch.as_tensor(codes_np, dtype=torch.long, device=device)
        self.counts = torch.as_tensor(counts_np, dtype=dtype, device=device)
        self.host_lists = [np.asarray(b, dtype=np.int64) for b in buckets]

    def group_sums(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((self.n_groups, x.shape[1]), device=x.device, dtype=x.dtype)
        out.index_add_(0, self.codes, x)
        return out


class TorchBackend(ArrayBackend):
    """cuBLAS/cuSOLVER PyTorch backend executing inside `torch.inference_mode()`."""

    def __init__(
        self,
        device: Union[str, torch.device] = "cuda",
        dtype: Any = torch.float64,
    ) -> None:
        self.name = "torch"
        self.is_torch = True
        self.device = resolve_torch_device(device)
        self.dtype = resolve_torch_dtype(dtype)
        self.device_str = str(self.device)

    def context(self) -> AbstractContextManager[None]:
        return torch.inference_mode()  # type: ignore[return-value]

    def asarray(self, x: Any) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.detach().to(device=self.device, dtype=self.dtype)
        if hasattr(x, "toarray") and not isinstance(x, np.ndarray):
            x = x.toarray()
        return torch.as_tensor(x, device=self.device, dtype=self.dtype)

    def as_bool(self, x: Any) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.detach().to(device=self.device, dtype=torch.bool)
        return torch.as_tensor(np.asarray(x, dtype=bool), device=self.device, dtype=torch.bool)

    def as_int(self, x: Any) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.detach().to(device=self.device, dtype=torch.long)
        return torch.as_tensor(np.asarray(x, dtype=np.int64), device=self.device, dtype=torch.long)

    def to_float(self, x: Any) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.detach().to(device=self.device, dtype=self.dtype)
        return torch.as_tensor(x, device=self.device, dtype=self.dtype)

    def to_2d(self, raw: Any, name: str, *, allow_nan: bool = False) -> torch.Tensor:
        if isinstance(raw, torch.Tensor):
            t = raw.detach().to(device=self.device, dtype=self.dtype)
        else:
            if hasattr(raw, "toarray") and not isinstance(raw, np.ndarray):
                raw = raw.toarray()
            arr = np.asarray(raw)
            if not np.issubdtype(arr.dtype, np.number) and not np.issubdtype(arr.dtype, np.bool_):
                arr = np.asarray(raw, dtype=np.float64)
            t = torch.as_tensor(arr, device=self.device, dtype=self.dtype)
        if t.ndim != 2 or int(t.shape[0]) < 1 or int(t.shape[1]) < 1:
            raise ValueError(
                f"Observer {name!r} must be a non-empty 2D tensor/array (N, D), got shape {tuple(t.shape)}."
            )
        reject_nonfinite_tensor(t, name, allow_nan=allow_nan)
        return t

    def to_1d_or_2d(self, raw: Any, name: str, *, allow_nan: bool = False) -> torch.Tensor:
        if isinstance(raw, torch.Tensor):
            t = raw.detach().to(device=self.device, dtype=self.dtype)
        else:
            if hasattr(raw, "toarray") and not isinstance(raw, np.ndarray):
                raw = raw.toarray()
            t = torch.as_tensor(np.asarray(raw, dtype=np.float64), device=self.device, dtype=self.dtype)
        if t.ndim not in (1, 2) or int(t.numel()) < 1:
            raise ValueError(f"`{name}` must be a non-empty 1D or 2D tensor/array, got {tuple(t.shape)}.")
        reject_nonfinite_tensor(t.unsqueeze(0) if t.ndim == 1 else t, name, allow_nan=allow_nan)
        return t

    def to_numpy(self, x: Any) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            t = x.detach().cpu()
            if t.is_floating_point():
                return t.to(torch.float64).numpy()
            return t.numpy()
        arr = np.asarray(x)
        if np.issubdtype(arr.dtype, np.floating):
            return np.asarray(arr, dtype=np.float64)
        return arr

    def to_output(self, x: Any, *, as_tensor: bool = False) -> Any:
        if as_tensor:
            if isinstance(x, torch.Tensor):
                return x.detach()
            return torch.as_tensor(x, device=self.device, dtype=self.dtype)
        return self.to_numpy(x)

    def zeros(self, shape: tuple[int, ...] | int) -> torch.Tensor:
        return torch.zeros(shape, device=self.device, dtype=self.dtype)

    def ones(self, shape: tuple[int, ...] | int) -> torch.Tensor:
        return torch.ones(shape, device=self.device, dtype=self.dtype)

    def empty(self, shape: tuple[int, ...] | int) -> torch.Tensor:
        return torch.empty(shape, device=self.device, dtype=self.dtype)

    def full(self, shape: tuple[int, ...] | int, fill_value: float) -> torch.Tensor:
        s_tup = (shape,) if isinstance(shape, int) else shape
        return torch.full(s_tup, float(fill_value), device=self.device, dtype=self.dtype)

    def eye(self, n: int) -> torch.Tensor:
        return torch.eye(n, device=self.device, dtype=self.dtype)

    def arange(self, n: int, *, as_int: bool = False) -> torch.Tensor:
        return torch.arange(n, device=self.device, dtype=torch.long if as_int else self.dtype)

    def linspace_int(self, start: int, stop: int, num: int) -> torch.Tensor:
        return torch.as_tensor(np.linspace(start, stop, num, dtype=np.int64), device=self.device, dtype=torch.long)

    def _preserve_tensor(self, x: Any) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            if x.is_floating_point():
                return x.detach().to(device=self.device, dtype=self.dtype)
            return x.detach().to(device=self.device)
        arr = np.asarray(x)
        if np.issubdtype(arr.dtype, np.bool_):
            return torch.as_tensor(arr, device=self.device, dtype=torch.bool)
        if np.issubdtype(arr.dtype, np.integer):
            return torch.as_tensor(arr, device=self.device, dtype=torch.long)
        return torch.as_tensor(arr, device=self.device, dtype=self.dtype)

    def clone(self, x: Any) -> torch.Tensor:
        return self._preserve_tensor(x).clone()

    def broadcast_to(self, x: Any, shape: tuple[int, ...]) -> torch.Tensor:
        return self._preserve_tensor(x).expand(*shape).clone()

    def size(self, x: Any) -> int:
        return int(x.numel()) if isinstance(x, torch.Tensor) else int(np.size(x))

    def swapaxes(self, x: Any, axis1: int, axis2: int) -> torch.Tensor:
        return x.transpose(axis1, axis2)

    def cat(self, arrays: Sequence[Any], axis: int = 0) -> torch.Tensor:
        return torch.cat(list(arrays), dim=axis)

    def stack(self, arrays: Sequence[Any], axis: int = 0) -> torch.Tensor:
        return torch.stack(list(arrays), dim=axis)

    def diag_vec(self, mat: Any) -> torch.Tensor:
        return torch.diagonal(mat, dim1=0, dim2=1)

    def diag_mat(self, vec: Any) -> torch.Tensor:
        return torch.diag(vec)

    def batch_diag(self, mat3: Any) -> torch.Tensor:
        return torch.diagonal(mat3, dim1=1, dim2=2)

    def batch_diag_embed(self, vec2: Any) -> torch.Tensor:
        return torch.diag_embed(vec2)

    def flip(self, x: Any, axis: int) -> torch.Tensor:
        return torch.flip(x, dims=(axis,))

    def nonzero_1d(self, mask: Any) -> torch.Tensor:
        return torch.nonzero(mask, as_tuple=False).squeeze(1)

    def equal(self, a: Any, b: Any) -> bool:
        return bool(torch.equal(a, b.expand_as(a) if a.shape != b.shape else b))

    def _match_scalar_or_tensor(self, val: Any, ref: Optional[torch.Tensor]) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            return val
        dt = ref.dtype if ref is not None else self.dtype
        return torch.tensor(val, device=self.device, dtype=dt)

    def where(self, cond: Any, x: Any, y: Any) -> torch.Tensor:
        ref = x if isinstance(x, torch.Tensor) else (y if isinstance(y, torch.Tensor) else None)
        xt = self._match_scalar_or_tensor(x, ref)
        yt = self._match_scalar_or_tensor(y, ref)
        return torch.where(cond, xt, yt)

    def clip(self, x: Any, min_val: Optional[float] = None, max_val: Optional[float] = None) -> torch.Tensor:
        return torch.clamp(x, min=min_val, max=max_val)

    def maximum(self, x: Any, y: Any) -> torch.Tensor:
        ref = x if isinstance(x, torch.Tensor) else (y if isinstance(y, torch.Tensor) else None)
        return torch.maximum(self._match_scalar_or_tensor(x, ref), self._match_scalar_or_tensor(y, ref))

    def minimum(self, x: Any, y: Any) -> torch.Tensor:
        ref = x if isinstance(x, torch.Tensor) else (y if isinstance(y, torch.Tensor) else None)
        return torch.minimum(self._match_scalar_or_tensor(x, ref), self._match_scalar_or_tensor(y, ref))

    def abs(self, x: Any) -> torch.Tensor:
        return torch.abs(x)

    def sqrt(self, x: Any) -> torch.Tensor:
        return torch.sqrt(x)

    def exp(self, x: Any) -> torch.Tensor:
        return torch.exp(x)

    def log(self, x: Any) -> torch.Tensor:
        return torch.log(x)

    def log1p(self, x: Any) -> torch.Tensor:
        return torch.log1p(x)

    def expm1(self, x: Any) -> torch.Tensor:
        return torch.expm1(x)

    def cos(self, x: Any) -> torch.Tensor:
        return torch.cos(x)

    def sin(self, x: Any) -> torch.Tensor:
        return torch.sin(x)

    def atan2(self, y: Any, x: Any) -> torch.Tensor:
        return torch.atan2(y, x)

    def hypot(self, x: Any, y: Any) -> torch.Tensor:
        return torch.hypot(x, y)

    def tanh(self, x: Any) -> torch.Tensor:
        return torch.tanh(x)

    def softmax(self, logits: Any, axis: int = -1) -> torch.Tensor:
        return torch.softmax(logits, dim=axis)

    def isfinite(self, x: Any) -> torch.Tensor:
        return torch.isfinite(x)

    def isnan(self, x: Any) -> torch.Tensor:
        return torch.isnan(x)

    def isinf(self, x: Any) -> torch.Tensor:
        return torch.isinf(x)

    def all(self, x: Any) -> bool:
        return bool(torch.all(x).item())

    def any(self, x: Any) -> bool:
        return bool(torch.any(x).item())

    def all_axis(self, x: Any, axis: int) -> torch.Tensor:
        return torch.all(x, dim=axis)

    def any_axis(self, x: Any, axis: int) -> torch.Tensor:
        return torch.any(x, dim=axis)

    def sum(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.sum(x)
        return torch.sum(x, dim=axis, keepdim=keepdims)

    def mean(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.mean(x)
        return torch.mean(x, dim=axis, keepdim=keepdims)

    def std(self, x: Any, axis: Optional[int] = None, ddof: int = 0, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.std(x, correction=ddof)
        return torch.std(x, dim=axis, correction=ddof, keepdim=keepdims)

    def var(self, x: Any, axis: Optional[int] = None, ddof: int = 0, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.var(x, correction=ddof)
        return torch.var(x, dim=axis, correction=ddof, keepdim=keepdims)

    def amax(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.amax(x)
        return torch.amax(x, dim=axis, keepdim=keepdims)

    def amin(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.amin(x)
        return torch.amin(x, dim=axis, keepdim=keepdims)

    def argmax(self, x: Any, axis: Optional[int] = None) -> torch.Tensor:
        if axis is None:
            return torch.argmax(x)
        return torch.argmax(x, dim=axis)

    def norm(self, x: Any, axis: Optional[int] = None, keepdims: bool = False) -> torch.Tensor:
        if axis is None:
            return torch.linalg.norm(x)
        return torch.linalg.norm(x, dim=axis, keepdim=keepdims)

    def quantile(self, x: Any, q: float, axis: Optional[int] = None) -> torch.Tensor:
        if axis is None:
            return torch.quantile(x, float(q))
        return torch.quantile(x, float(q), dim=axis)

    def median(self, x: Any, axis: Optional[int] = None) -> torch.Tensor:
        return self.quantile(x, 0.5, axis=axis)

    def nanmedian(self, x: Any, axis: Optional[int] = None) -> torch.Tensor:
        if axis is None:
            return torch.nanquantile(x, 0.5)
        return torch.nanquantile(x, 0.5, dim=axis)

    def scalar(self, x: Any) -> float:
        if isinstance(x, torch.Tensor):
            return float(x.detach().item())
        return float(x)

    def matmul(self, a: Any, b: Any) -> torch.Tensor:
        return torch.matmul(a, b)

    def bmm_vec(self, mat3: Any, vec2: Any) -> torch.Tensor:
        return torch.bmm(mat3, vec2.unsqueeze(2)).squeeze(2)

    def inv(self, a: Any) -> torch.Tensor:
        return torch.linalg.inv(a)

    def solve(self, a: Any, b: Any) -> torch.Tensor:
        return torch.linalg.solve(a, b)

    def solve_triangular(self, a: Any, b: Any, *, upper: bool = False) -> torch.Tensor:
        return torch.linalg.solve_triangular(a, b, upper=upper)

    def pinv(self, a: Any, rcond: float = 1e-12) -> torch.Tensor:
        if a.is_cuda and not a.requires_grad and a.dtype == torch.float64 and a.ndim == 2 and min(a.shape) >= 512:
            return torch.linalg.pinv(a.cpu(), rcond=rcond).to(a.device)
        return torch.linalg.pinv(a, rcond=rcond)

    def eigh(self, a: Any) -> tuple[torch.Tensor, torch.Tensor]:
        res = torch.linalg.eigh(a)
        return res[0], res[1]

    def svd(self, a: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if a.is_cuda and not a.requires_grad and a.dtype == torch.float64 and a.ndim == 2 and min(a.shape) >= 32:
            a_cpu = a.cpu()
            try:
                u_c, s_c, vt_c = torch.linalg.svd(a_cpu, full_matrices=False)
            except RuntimeError:
                m, n = a_cpu.shape
                if m >= n:
                    evals, v = torch.linalg.eigh(a_cpu.T @ a_cpu)
                    s_c = torch.sqrt(evals.clamp_min(0.0)).flip(0)
                    v_desc = v.flip(1)
                    vt_c = v_desc.T.contiguous()
                    u_c = a_cpu @ (v_desc / s_c.clamp_min(1e-30).unsqueeze(0))
                else:
                    evals, u = torch.linalg.eigh(a_cpu @ a_cpu.T)
                    s_c = torch.sqrt(evals.clamp_min(0.0)).flip(0)
                    u_c = u.flip(1).contiguous()
                    vt_c = (u_c / s_c.clamp_min(1e-30).unsqueeze(0)).T @ a_cpu
            return u_c.to(a.device), s_c.to(a.device), vt_c.to(a.device)
        res = torch.linalg.svd(a, full_matrices=False)
        return res[0], res[1], res[2]

    def qr(self, a: Any) -> tuple[torch.Tensor, torch.Tensor]:
        res = torch.linalg.qr(a, mode="reduced")
        return res[0], res[1]

    def cholesky(self, a: Any) -> torch.Tensor:
        return torch.linalg.cholesky(a)

    def slogdet(self, a: Any) -> tuple[torch.Tensor, torch.Tensor]:
        res = torch.linalg.slogdet(a)
        return res[0], res[1]

    def cond(self, a: Any) -> float:
        return float(torch.linalg.cond(a).item())

    def group_index(self, groups: Sequence[object], n_rows: int) -> GroupIndex:
        return TorchGroupIndex(groups, n_rows, self.device, self.dtype)

    def prepare_sparse_op(self, sp_raw: Any, *, need_transpose: bool = False) -> Any:
        if hasattr(sp_raw, "tocsr") or (
            hasattr(sp_raw, "indptr") and hasattr(sp_raw, "indices") and hasattr(sp_raw, "data")
        ):
            return _TorchSparseOp(sp_raw, self.device, self.dtype, need_transpose=need_transpose)
        return sp_raw

    def _spmm_chunked(self, sp_t: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        if rhs.ndim == 2 and int(rhs.shape[1]) > 128 and int( sp_t.shape[0]) * int(rhs.shape[1]) > 16_777_216:
            n_out, k_cols = int(sp_t.shape[0]), int(rhs.shape[1])
            out = torch.empty((n_out, k_cols), device=self.device, dtype=self.dtype)
            for c0 in range(0, k_cols, 128):
                c1 = min(k_cols, c0 + 128)
                out[:, c0:c1] = torch.matmul(sp_t, rhs[:, c0:c1])
            return out
        try:
            return torch.matmul(sp_t, rhs)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if rhs.ndim == 2 and int(rhs.shape[1]) > 32:
                n_out, k_cols = int(sp_t.shape[0]), int(rhs.shape[1])
                out = torch.empty((n_out, k_cols), device=self.device, dtype=self.dtype)
                for c0 in range(0, k_cols, 32):
                    c1 = min(k_cols, c0 + 32)
                    out[:, c0:c1] = torch.matmul(sp_t, rhs[:, c0:c1])
                return out
            raise

    def sparse_mm(self, handle: Any, dense_rhs: Any, *, transpose: bool = False) -> torch.Tensor:
        rhs = self.asarray(dense_rhs)
        if isinstance(handle, _TorchSparseOp):
            if transpose:
                if handle.rev is not None:
                    return self._spmm_chunked(handle.rev, rhs)
                if handle.cpu_rev is not None:
                    return torch.as_tensor(
                        np.asarray(handle.cpu_rev @ self.to_numpy(rhs)),
                        device=self.device,
                        dtype=self.dtype,
                    )
                raise RuntimeError("Transpose CSR handle was not requested or already released.")
            if handle.fwd is not None:
                return self._spmm_chunked(handle.fwd, rhs)
            return torch.as_tensor(
                np.asarray(handle.cpu_fwd @ self.to_numpy(rhs)),
                device=self.device,
                dtype=self.dtype,
            )
        mat = handle.T if transpose else handle
        return torch.as_tensor(np.asarray(mat @ self.to_numpy(rhs)), device=self.device, dtype=self.dtype)

    def release_sparse_transpose(self, handle: Any) -> None:
        if isinstance(handle, _TorchSparseOp):
            handle.rev = None
            handle.cpu_rev = None

    def empty_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
