"""Backend factory (`resolve_backend`) with lazy PyTorch/CUDA loading.

Pure-NumPy callers never import `torch`. Passing `device='cuda'`, `device='auto'` (on a CUDA
machine), a `torch.device`, or `torch.Tensor` payloads seamlessly dispatches to `TorchBackend`.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Mapping, Optional

from ..units import Observer, is_torch_tensor
from .base import ArrayBackend, GroupIndex
from .numpy_ops import NumPyBackend


def _first_torch_tensor(inputs: Any) -> Any:
    if inputs is None:
        return None
    if is_torch_tensor(inputs):
        return inputs
    if isinstance(inputs, Observer):
        return inputs.data if is_torch_tensor(inputs.data) else None
    if isinstance(inputs, Mapping):
        for v in inputs.values():
            found = _first_torch_tensor(v)
            if found is not None:
                return found
        return None
    if isinstance(inputs, (list, tuple)):
        for v in inputs:
            found = _first_torch_tensor(v)
            if found is not None:
                return found
    return None


def _is_torch_device_or_dtype(obj: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or obj is None:
        return False
    return isinstance(obj, (torch_mod.device, torch_mod.dtype))


def _load_torch_backend_cls() -> Any:
    try:
        mod = importlib.import_module(".torch_ops", package=__package__)
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (`torch>=2.2`) is required for CUDA/Torch backend execution; "
            "install with `pip install 'multiobserver[cuda]'` or pass `device='cpu'`."
        ) from exc
    return mod.TorchBackend


def resolve_backend(
    device: Optional[Any] = None,
    dtype: Any = "float64",
    *,
    inputs: Optional[Any] = None,
    as_tensor: Optional[bool] = None,
) -> ArrayBackend:
    """Resolve the execution `ArrayBackend` (`NumPyBackend` or `TorchBackend`).

    Resolution rules:
    1. `device` is a `torch.device` or `'torch-cpu'` or `'cuda*'` -> `TorchBackend`.
    2. `device == 'auto'`: uses `TorchBackend('cuda')` if PyTorch + CUDA are available, else `NumPyBackend`.
    3. `device == 'cpu'`: uses `NumPyBackend` (unless `dtype` is a `torch.dtype` or `as_tensor=True`).
    4. `device is None` (default): if `inputs` contain any `torch.Tensor` (or `as_tensor=True`),
       uses `TorchBackend` on that tensor's device; otherwise uses zero-overhead `NumPyBackend`.
    """
    if _is_torch_device_or_dtype(device):
        cls = _load_torch_backend_cls()
        return cls(device=device, dtype=dtype)

    if isinstance(device, str):
        dev_str = device.strip().lower()
        if dev_str == "cpu":
            if _is_torch_device_or_dtype(dtype) or as_tensor is True:
                cls = _load_torch_backend_cls()
                return cls(device="cpu", dtype=dtype)
            return NumPyBackend(dtype=dtype)
        if dev_str == "torch-cpu":
            cls = _load_torch_backend_cls()
            return cls(device="torch-cpu", dtype=dtype)
        if dev_str == "auto":
            try:
                torch_mod = importlib.import_module("torch")
                if bool(torch_mod.cuda.is_available()):
                    free_bytes, _ = torch_mod.cuda.mem_get_info()
                    if int(free_bytes) >= 512 * 1024 * 1024:
                        cls = _load_torch_backend_cls()
                        return cls(device="cuda", dtype=dtype)
            except Exception:
                pass
            return NumPyBackend(dtype=dtype)
        # e.g. 'cuda', 'cuda:0', etc.
        cls = _load_torch_backend_cls()
        return cls(device=device, dtype=dtype)

    if device is not None:
        raise ValueError(
            f"Unsupported `device={device!r}`; expected None, 'cpu', 'cuda', 'auto', or torch.device."
        )

    t_in = _first_torch_tensor(inputs)
    if t_in is not None:
        cls = _load_torch_backend_cls()
        return cls(device=t_in.device, dtype=dtype)
    if _is_torch_device_or_dtype(dtype) or as_tensor is True:
        cls = _load_torch_backend_cls()
        return cls(device="cpu", dtype=dtype)
    return NumPyBackend(dtype=dtype)


__all__ = [
    "ArrayBackend",
    "GroupIndex",
    "NumPyBackend",
    "resolve_backend",
]
