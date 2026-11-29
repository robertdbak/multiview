"""Canonical Multi-Observer & StateDrive Backend Selector (`llm_cartography._mw_backend`).

Uses unified `multiobserver` (`TorchBackend` on `cuBLAS`/`cuSOLVER` inside `torch.inference_mode()`
whenever an NVIDIA GPU is present, and pure-NumPy `NumPyBackend` on CPU) and wires `statedrive`
linear-algebraic and prosodic clause primitives.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

# Ensure sibling workspace packages (`multiobserver`, `statedrive`) are importable from source checkouts
_PACKAGES_ROOT = Path(__file__).resolve().parents[2]
for _sib_name in ("multiobserver", "statedrive"):
    _sib_path = _PACKAGES_ROOT / _sib_name
    if _sib_path.is_dir() and str(_sib_path) not in sys.path:
        sys.path.insert(0, str(_sib_path))

import multiobserver as _mo  # noqa: E402
from multiobserver import (  # noqa: E402, F401
    AuditReport,
    ClassificationMultiObserver,
    ClassificationResult,
    HollowShellReport,
    ManifoldGuard,
    MultiObserverCalculus,
    SinkScrubber,
    SupervisedMultiObserver,
    audit_observers,
    cayley_rotation,
    hollow_shell_test,
    orthonormal_basis,
    project_off,
    scrub_observer_sinks,
    split_groups,
)
from statedrive import (  # noqa: E402, F401
    binary_auroc,
    polar_orthonormalize,
    pool_token_spans,
    r2_score,
    ridge_regression,
    split_clauses,
)

MW_USING_CUDA: bool = False
MW_BACKEND_NAME: str = "multiobserver"
_mw_active: Any = _mo

try:
    import torch as _torch

    if bool(_torch.cuda.is_available()):
        MW_USING_CUDA = True
        MW_BACKEND_NAME = "multiobserver_cuda"
except Exception:
    MW_USING_CUDA = False
    MW_BACKEND_NAME = "multiobserver"


def make_calculus(*args: Any, **kwargs: Any) -> Any:
    """Instantiates `multiobserver.MultiObserverCalculus(device='cuda', ...)` when CUDA is active,
    falling back to CPU `NumPyBackend` otherwise.
    """
    if MW_USING_CUDA and "device" not in kwargs:
        kwargs["device"] = "cuda"
    return MultiObserverCalculus(*args, **kwargs)


def make_supervised_mw(*args: Any, **kwargs: Any) -> Any:
    """Instantiates `multiobserver.SupervisedMultiObserver(device='cuda', ...)` when CUDA is active,
    falling back to CPU `NumPyBackend` otherwise.
    """
    if MW_USING_CUDA and "device" not in kwargs:
        kwargs["device"] = "cuda"
    return SupervisedMultiObserver(*args, **kwargs)


def make_classification_mw(*args: Any, **kwargs: Any) -> Any:
    """Instantiates `multiobserver.ClassificationMultiObserver(device='cuda', ...)` when CUDA is active,
    falling back to CPU `NumPyBackend` otherwise.
    """
    if MW_USING_CUDA and "device" not in kwargs:
        kwargs["device"] = "cuda"
    return ClassificationMultiObserver(*args, **kwargs)


def make_manifold_guard(*args: Any, **kwargs: Any) -> Any:
    """Instantiates `multiobserver.ManifoldGuard(device='cuda', ...)` when CUDA is active, else CPU."""
    if MW_USING_CUDA and "device" not in kwargs:
        return ManifoldGuard(*args, device="cuda", **kwargs)
    return ManifoldGuard(*args, **kwargs)


def to_numpy(arr: Any) -> Any:
    """Converts a CUDA `torch.Tensor` output to `np.ndarray` if needed."""
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return arr
