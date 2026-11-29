"""Minimal Core Algebra (`minimal_core.pdf`): Closed-Form Full-Covariance Three-Cornered Hat."""

from __future__ import annotations

from .algebra import MinimalCoreAlgebra, fit_minimal_core
from .results import (
    MinimalCoreFusionResult,
    MinimalCoreInference,
    MinimalCorePrediction,
    MinimalCoreReadout,
    MinimalCoreReport,
)

# Compatibility / naming alias
MinimalCoreObserver = MinimalCoreAlgebra

__all__ = [
    "MinimalCoreAlgebra",
    "MinimalCoreFusionResult",
    "MinimalCoreInference",
    "MinimalCoreObserver",
    "MinimalCorePrediction",
    "MinimalCoreReadout",
    "MinimalCoreReport",
    "fit_minimal_core",
]
