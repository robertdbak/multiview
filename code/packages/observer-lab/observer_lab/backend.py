"""Unified CPU / MinimalCore / Harmonic / CUDA backend dispatcher for Observer Lab (`multiobserver`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import multiobserver as mo
import numpy as np

from .io.loaders import probe_format_readers


@dataclass(frozen=True)
class EnvironmentCapabilities:
    """Installed algebra backends, GPU accelerator, and scientific file format readers."""

    cpu_available: bool
    minimal_core_available: bool
    helices_available: bool
    harmonic_available: bool
    cuda_pkg_available: bool
    cuda_gpu_available: bool
    cuda_device_name: str | None
    resolved_default: str
    format_readers: dict[str, bool]


def probe_environment() -> EnvironmentCapabilities:
    harmonic_ok = hasattr(mo, "HarmonicSupervisedMultiObserver")

    cuda_pkg_ok = False
    cuda_gpu_ok = False
    device_name: str | None = None
    try:
        import torch

        cuda_pkg_ok = True
        cuda_gpu_ok = bool(torch.cuda.is_available())
        if cuda_gpu_ok:
            device_name = str(torch.cuda.get_device_name(0))
    except ImportError:
        pass

    resolved = "cuda" if (cuda_pkg_ok and cuda_gpu_ok) else "cpu"
    return EnvironmentCapabilities(
        cpu_available=True,
        minimal_core_available=hasattr(mo, "MinimalCoreAlgebra"),
        helices_available=hasattr(mo, "hollow_shell_test"),
        harmonic_available=harmonic_ok,
        cuda_pkg_available=cuda_pkg_ok,
        cuda_gpu_available=cuda_gpu_ok,
        cuda_device_name=device_name,
        resolved_default=resolved,
        format_readers=probe_format_readers(),
    )


def _norm_k(k_shared: int | str | None) -> int | None:
    if k_shared is None or k_shared == "auto":
        return None
    return int(k_shared)


class ObserverDispatcher:
    """Transparently dispatches `multiobserver` estimators across CPU, MinimalCore, Harmonic, and CUDA."""

    def __init__(self, backend: str = "auto") -> None:
        self.capabilities = probe_environment()
        if backend == "auto":
            self.active = self.capabilities.resolved_default
        elif backend == "cuda":
            if not self.capabilities.cuda_pkg_available:
                raise RuntimeError("backend='cuda' requested, but PyTorch (`multiobserver[cuda]`) is not installed.")
            self.active = "cuda"
        elif backend == "cpu":
            self.active = "cpu"
        else:
            raise ValueError(f"Unknown backend {backend!r}; expected 'auto', 'cpu', or 'cuda'.")

    @property
    def mod(self) -> Any:
        return mo

    def _device_kwargs(self) -> dict[str, Any]:
        if self.active == "cuda":
            dev = "cuda" if self.capabilities.cuda_gpu_available else "torch-cpu"
            return {"device": dev}
        return {"device": "cpu"}

    def default_linear_unit(self, label: str = "raw") -> Any:
        return mo.Linear(label)

    def make_sink_scrubber(self, max_sinks: int = 1) -> Any:
        return mo.SinkScrubber(max_sinks=max_sinks, **self._device_kwargs())

    def fit_minimal_core(
        self,
        observers: dict[str, np.ndarray],
        *,
        k_shared: int | None = None,
        psi_floor: float = 1e-8,
    ) -> mo.MinimalCoreAlgebra:
        return mo.MinimalCoreAlgebra(k=k_shared, psi_floor=psi_floor).fit(observers)

    def fit_calculus(
        self,
        observers: dict[str, np.ndarray],
        *,
        units: dict[str, Any],
        k_shared: int | str | None = "auto",
        student_t_df: float | None = None,
        groups: Any | None = None,
        nan_policy: str = "raise",
    ) -> Any:
        est = mo.MultiObserverCalculus(
            k=_norm_k(k_shared),
            max_dim=None,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
            **self._device_kwargs(),
        )
        return est.fit(observers, units=units, groups=groups, allow_monotonic=True, warn_underdetermined=False)

    def fit_supervised(
        self,
        observers: dict[str, np.ndarray],
        y: np.ndarray,
        *,
        units: dict[str, Any],
        y_units: Any | None = None,
        y_exposure: str = "none",
        k_shared: int | str | None = "auto",
        joint: bool = False,
        student_t_df: float | None = None,
        groups: Any | None = None,
        nan_policy: str = "raise",
    ) -> Any:
        y_2d = y[:, None] if y.ndim == 1 else y
        est = mo.SupervisedMultiObserver(
            k=_norm_k(k_shared),
            joint=joint,
            max_dim=None,
            y_exposure=y_exposure,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
            **self._device_kwargs(),
        )
        return est.fit(
            observers,
            y_2d,
            units=units,
            y_units=(y_units if y_units is not None else self.default_linear_unit("target")),
            groups=groups,
            allow_monotonic=True,
            warn_underdetermined=False,
        )

    def fit_harmonic_supervised(
        self,
        observers: dict[str, np.ndarray],
        y: np.ndarray,
        *,
        units: dict[str, Any],
        y_units: Any | None = None,
        y_exposure: str = "none",
        k_shared: int | str | None = "auto",
        joint: bool = False,
        student_t_df: float | None = None,
        groups: Any | None = None,
        nan_policy: str = "raise",
    ) -> Any:
        y_2d = y[:, None] if y.ndim == 1 else y
        est = mo.HarmonicSupervisedMultiObserver(
            k=_norm_k(k_shared),
            joint=joint,
            max_dim=None,
            y_exposure=y_exposure,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
            **self._device_kwargs(),
        )
        return est.fit(
            observers,
            y_2d,
            units=units,
            y_units=(y_units if y_units is not None else self.default_linear_unit("target")),
            groups=groups,
            allow_monotonic=True,
            warn_underdetermined=False,
        )

    def fit_classifier(
        self,
        observers: dict[str, np.ndarray],
        y: np.ndarray,
        *,
        units: dict[str, Any],
        k_shared: int | str | None = "auto",
        joint: bool = False,
        student_t_df: float | None = None,
        groups: Any | None = None,
        nan_policy: str = "raise",
    ) -> Any:
        est = mo.ClassificationMultiObserver(
            k=_norm_k(k_shared),
            joint=joint,
            max_dim=None,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
            **self._device_kwargs(),
        )
        return est.fit(
            observers,
            np.asarray(y).ravel(),
            units=units,
            groups=groups,
            allow_monotonic=True,
            warn_underdetermined=False,
        )

    def fit_harmonic_classifier(
        self,
        observers: dict[str, np.ndarray],
        y: np.ndarray,
        *,
        units: dict[str, Any],
        k_shared: int | str | None = "auto",
        joint: bool = False,
        student_t_df: float | None = None,
        groups: Any | None = None,
        nan_policy: str = "raise",
    ) -> Any:
        est = mo.HarmonicClassificationMultiObserver(
            k=_norm_k(k_shared),
            harmonics="auto",
            joint=joint,
            max_dim=None,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
            **self._device_kwargs(),
        )
        return est.fit(
            observers,
            np.asarray(y).ravel(),
            units=units,
            groups=groups,
            allow_monotonic=True,
            warn_underdetermined=False,
        )

    def fit_structure(
        self,
        observers: dict[str, np.ndarray],
        *,
        units: dict[str, Any],
        k_shared: int | str | None = "auto",
        environments: Any | None = None,
        nan_policy: str = "raise",
    ) -> Any:
        est = mo.MultiObserverStructure(
            k=_norm_k(k_shared),
            max_dim=None,
            nan_policy=nan_policy,
            **self._device_kwargs(),
        )
        return est.fit(observers, units=units, groups=environments, allow_monotonic=True)

    def fit_dynamics(
        self,
        observers: dict[str, np.ndarray],
        *,
        units: dict[str, Any],
        k_shared: int | str | None = "auto",
        student_t_df: float | None = None,
        time: Any | None = None,
        nan_policy: str = "raise",
    ) -> Any:
        est = mo.MultiObserverDynamics(
            k=_norm_k(k_shared),
            max_dim=None,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
            **self._device_kwargs(),
        )
        return est.fit(observers, units=units, time=time, allow_monotonic=True)

    @staticmethod
    def to_numpy(arr: Any) -> np.ndarray:
        if hasattr(arr, "detach"):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)
