"""Immutable result dataclasses returned across `multiobserver` estimators.

Result containers hold `numpy.ndarray` payloads by default (`as_tensor=False`) or
zero-copy `torch.Tensor` payloads on the target device when `as_tensor=True`.
Legacy `witness_*` / `n_views` property aliases are provided for smooth migration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

import numpy as np

from .units import NormalizedUnit, is_torch_tensor


@dataclass(frozen=True)
class AuditReport:
    """Step 1 epistemic independence audit across observers (Wachter Jacobi-ensemble edge)."""

    n_observers: int
    m_eff: int
    max_residual_rho: float
    coupled_pairs: tuple[tuple[str, str, float], ...]
    warnings: tuple[str, ...]
    units: Mapping[str, tuple[NormalizedUnit, ...]] = field(default_factory=dict)

    @property
    def n_views(self) -> int:
        """Compatibility alias for `n_observers`."""
        return self.n_observers

    @property
    def identifiable(self) -> bool:
        """True iff `m_eff >= 3` (Matrix Three-Cornered Hat label-free noise separation holds)."""
        return self.m_eff >= 3

    def summary(self) -> str:
        """Human- and agent-readable diagnostic scorecard with actionable fixes."""
        status = "IDENTIFIABLE (M_eff >= 3)" if self.identifiable else "UNDERDETERMINED (M_eff < 3)"
        lines = [
            f"MultiObserver Audit: M_eff={self.m_eff}/{self.n_observers} [{status}], "
            f"max_residual_rho={self.max_residual_rho:.4f}"
        ]
        if self.coupled_pairs:
            pairs_str = ", ".join(f"({a} <-> {b}: rho1={r:.3f})" for a, b, r in self.coupled_pairs)
            lines.append(f"  Coupled echo-chamber pairs: {pairs_str}")
        if not self.identifiable:
            lines.append(
                "  Action: add >= 1 mechanistically independent observer (different physics, assay, "
                "or model architecture) or collapse coupled clones so M_eff >= 3."
            )
        return "\n".join(lines)


@dataclass(frozen=True)
class InferenceResult:
    """Step 3 Product-of-Experts (PoE) latent posterior and elliptical-t calibrated uncertainty."""

    latent: Any
    cov: Any
    std: Any
    ood_inflation: Any
    subset: tuple[str, ...]
    observer_weights: Optional[Mapping[str, Any]] = None

    @property
    def witness_weights(self) -> Optional[Mapping[str, Any]]:
        """Compatibility alias for `observer_weights`."""
        return self.observer_weights


@dataclass(frozen=True)
class PredictionResult:
    """Supervised Bayesian EIV posterior predictive distribution for a target observable."""

    mean: Any
    std: Any
    ood_inflation: Any
    latent: Any
    subset: tuple[str, ...]
    units: tuple[NormalizedUnit, ...]


@dataclass(frozen=True)
class ClassificationResult:
    """Bayesian EIV posterior predictive class probabilities moderated by latent & OOD uncertainty."""

    probs: Any
    pred: np.ndarray
    classes: np.ndarray
    entropy: Any
    ood_inflation: Any
    latent: Any
    subset: tuple[str, ...]


@dataclass(frozen=True)
class EdgeConnection:
    """Discovered direct structural or dynamical connection between two variables."""

    source: str
    target: str
    directed: bool
    partial_corr: float
    structural_weight: Optional[float] = None
    standardized_weight: Optional[float] = None


@dataclass(frozen=True)
class InterventionResult:
    """Predictive distribution across variables under Pearl `do(z_S = v_S)` or `E[z | z_S = v_S]`."""

    mean: Any
    std: Any
    variable_names: tuple[str, ...]
    units: tuple[NormalizedUnit, ...]
    intervened: tuple[str, ...]
    mode_used: str
    ood_mahalanobis: Any
    warnings: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        """Map predicted variable means to `{name: float}` (if 1 query) or `{name: 1D array/tensor}`."""
        if int(self.mean.shape[0]) == 1:
            return {name: float(self.mean[0, j]) for j, name in enumerate(self.variable_names)}
        if is_torch_tensor(self.mean):
            return {name: self.mean[:, j].clone() for j, name in enumerate(self.variable_names)}
        return {name: self.mean[:, j].copy() for j, name in enumerate(self.variable_names)}


@dataclass(frozen=True)
class SmoothResult:
    """Rauch-Tung-Striebel (RTS) smoothed latent and physical state trajectories."""

    latent_mean: Any
    latent_cov: Any
    state_mean: Any
    state_std: Any
    state_names: tuple[str, ...]
    state_units: tuple[NormalizedUnit, ...]


@dataclass(frozen=True)
class ForecastResult:
    """Multi-step future extrapolation across state coordinates and native observers."""

    time: Any
    latent_mean: Any
    latent_std: Any
    state_mean: Any
    state_std: Any
    state_names: tuple[str, ...]
    state_units: tuple[NormalizedUnit, ...]
    observer_mean: dict[str, Any]
    observer_std: dict[str, Any]
    observer_obs_std: dict[str, Any]
    ood_mahalanobis: Any
    guard_radius: float
    mode_used: str
    warnings: tuple[str, ...] = ()

    @property
    def witness_mean(self) -> dict[str, Any]:
        """Compatibility alias for `observer_mean`."""
        return self.observer_mean

    @property
    def witness_std(self) -> dict[str, Any]:
        """Compatibility alias for `observer_std`."""
        return self.observer_std

    @property
    def witness_obs_std(self) -> dict[str, Any]:
        """Compatibility alias for `observer_obs_std`."""
        return self.observer_obs_std
