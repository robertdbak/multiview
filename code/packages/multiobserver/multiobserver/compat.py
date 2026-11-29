"""Backward-compatibility aliases and CUDA-default subclasses for `multiwitness*` callers.

Provides zero-overhead aliases (`Witness = Observer`, `MultiWitness* = MultiObserver*`, etc.)
and `Cuda*` subclasses defaulting `device='cuda'` in `__init__` and `load_npz` without
importing `torch` at module import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

from .core import MultiObserverCalculus, audit_observers
from .dynamics import MultiObserverDynamics
from .harmonic import (
    HarmonicClassificationMultiObserver,
    HarmonicMultiObserverCalculus,
    HarmonicSupervisedMultiObserver,
)
from .prep import ManifoldGuard, SinkScrubber, scrub_observer_sinks
from .readouts import ClassificationMultiObserver, SupervisedMultiObserver
from .structure import MultiObserverStructure
from .units import Observer, is_torch_tensor

_UNSET = object()

# --- Direct CPU/auto `Witness` aliases (`multiwitness` & `multiwitness_harmonic`) ---
Witness = Observer
audit_witnesses = audit_observers
scrub_witness_sinks = scrub_observer_sinks

MultiWitnessCalculus = MultiObserverCalculus
MultiWitnessAlgebra = MultiObserverCalculus
SupervisedMultiWitness = SupervisedMultiObserver
ClassificationMultiWitness = ClassificationMultiObserver

HarmonicMultiWitnessCalculus = HarmonicMultiObserverCalculus
HarmonicMultiWitnessAlgebra = HarmonicMultiObserverCalculus
HarmonicSupervisedMultiWitness = HarmonicSupervisedMultiObserver
HarmonicClassificationMultiWitness = HarmonicClassificationMultiObserver

MultiWitnessStructure = MultiObserverStructure
MultiWitnessDynamics = MultiObserverDynamics


class _CudaDefaultMixin:
    """Default `device='cuda'` in `__init__` and `load_npz` with lazy PyTorch resolution."""

    def __init__(self, *args: Any, device: Any = "cuda", **kwargs: Any) -> None:
        super().__init__(*args, device=device, **kwargs)  # type: ignore[call-arg]

    @classmethod
    def load_npz(
        cls,
        path: Union[str, Path],
        *,
        device: Any = "cuda",
        **kwargs: Any,
    ) -> Any:
        obj = super().load_npz(path, device=device, **kwargs)  # type: ignore[misc]
        if not isinstance(obj, cls) and issubclass(cls, type(obj)):
            obj.__class__ = cls
        return obj


class CudaMultiWitnessCalculus(_CudaDefaultMixin, MultiObserverCalculus):
    """CUDA-default (`device='cuda'`) compatibility subclass of `MultiObserverCalculus`."""

    @staticmethod
    def steer(
        x: Any,
        direction: Any,
        *,
        protect_basis: Optional[Any] = None,
        guard: Optional[ManifoldGuard] = None,
        alpha: float = 1.0,
        device: Any = _UNSET,
        dtype: Any = "float64",
        as_tensor: Optional[bool] = None,
    ) -> Any:
        eff_dev = (None if is_torch_tensor(x) else "cuda") if device is _UNSET else device
        return MultiObserverCalculus.steer(
            x,
            direction,
            protect_basis=protect_basis,
            guard=guard,
            alpha=alpha,
            device=eff_dev,
            dtype=dtype,
            as_tensor=as_tensor,
        )


CudaMultiWitnessAlgebra = CudaMultiWitnessCalculus


class CudaSupervisedMultiWitness(_CudaDefaultMixin, SupervisedMultiObserver):
    """CUDA-default (`device='cuda'`) compatibility subclass of `SupervisedMultiObserver`."""


class CudaClassificationMultiWitness(_CudaDefaultMixin, ClassificationMultiObserver):
    """CUDA-default (`device='cuda'`) compatibility subclass of `ClassificationMultiObserver`."""


class CudaHarmonicMultiWitnessCalculus(_CudaDefaultMixin, HarmonicMultiObserverCalculus):
    """CUDA-default (`device='cuda'`) compatibility subclass of `HarmonicMultiObserverCalculus`."""


CudaHarmonicMultiWitnessAlgebra = CudaHarmonicMultiWitnessCalculus


class CudaHarmonicSupervisedMultiWitness(_CudaDefaultMixin, HarmonicSupervisedMultiObserver):
    """CUDA-default (`device='cuda'`) compatibility subclass of `HarmonicSupervisedMultiObserver`."""


class CudaHarmonicClassificationMultiWitness(_CudaDefaultMixin, HarmonicClassificationMultiObserver):
    """CUDA-default (`device='cuda'`) compatibility subclass of `HarmonicClassificationMultiObserver`."""


class CudaMultiWitnessStructure(_CudaDefaultMixin, MultiObserverStructure):
    """CUDA-default (`device='cuda'`) compatibility subclass of `MultiObserverStructure`."""


class CudaMultiWitnessDynamics(_CudaDefaultMixin, MultiObserverDynamics):
    """CUDA-default (`device='cuda'`) compatibility subclass of `MultiObserverDynamics`."""


class CudaSinkScrubber(SinkScrubber):
    """CUDA-default (`device='cuda'`) compatibility subclass of `SinkScrubber`."""

    def __init__(self, *args: Any, device: Any = "cuda", **kwargs: Any) -> None:
        super().__init__(*args, device=device, **kwargs)


@dataclass
class CudaManifoldGuard(ManifoldGuard):
    """CUDA-default (`device='cuda'`) compatibility subclass of `ManifoldGuard`."""

    quantile: float = 0.99
    device: Optional[Any] = "cuda"
    dtype: Any = "float64"


__all__ = [
    "ClassificationMultiWitness",
    "CudaClassificationMultiWitness",
    "CudaHarmonicClassificationMultiWitness",
    "CudaHarmonicMultiWitnessAlgebra",
    "CudaHarmonicMultiWitnessCalculus",
    "CudaHarmonicSupervisedMultiWitness",
    "CudaManifoldGuard",
    "CudaMultiWitnessAlgebra",
    "CudaMultiWitnessCalculus",
    "CudaMultiWitnessDynamics",
    "CudaMultiWitnessStructure",
    "CudaSinkScrubber",
    "CudaSupervisedMultiWitness",
    "HarmonicClassificationMultiWitness",
    "HarmonicMultiWitnessAlgebra",
    "HarmonicMultiWitnessCalculus",
    "HarmonicSupervisedMultiWitness",
    "MultiWitnessAlgebra",
    "MultiWitnessCalculus",
    "MultiWitnessDynamics",
    "MultiWitnessStructure",
    "SupervisedMultiWitness",
    "Witness",
    "audit_witnesses",
    "scrub_witness_sinks",
]
