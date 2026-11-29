"""Result dataclasses for Minimal Core Algebra (`minimal_core.pdf`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MinimalCoreFusionResult:
    """Precision-weighted fusion output and exact Woodbury `Delta^2 = regime + conflict` split (Eqs. 4-5)."""

    state: Any                     # (N, K) fused state hat_s_O
    posterior_cov: Any             # (K, K) exact error covariance Lambda_O^{-1}
    precision: Any                 # (K, K) posterior precision Lambda_O
    delta_sq: Any                  # (N,) joint precision quadratic form Delta^2(h_O)
    regime_sq: Any                 # (N,) shared-subspace regime shift (rank <= K)
    conflict_sq: Any               # (N,) cross-observer conflict residual (rank D_O - q_rk)
    observed: tuple[str, ...]      # observer names included in O


@dataclass
class MinimalCoreReadout:
    """Closed-form EIV target readout `y = mu_y + A_y s + eps_y` (Eq. 7)."""

    A_y: Any                       # (D_y, K)
    mu_y: Any                      # (D_y,)
    Psi_y: Any                     # (D_y, D_y)
    train_subset: tuple[str, ...]
    method: str                    # "fused_eiv" | "joint_observer"


@dataclass
class MinimalCorePrediction:
    """Deployed target readout prediction and exact error covariance (Section 3.3)."""

    mean: Any                      # (N, D_y)
    cov: Any                       # (D_y, D_y) A_y Lambda_O^{-1} A_y^T + Psi_y
    std: Any                       # (D_y,) sqrt(diag(cov))
    fusion: MinimalCoreFusionResult


# Naming aliases
MinimalCoreInference = MinimalCoreFusionResult
MinimalCoreReport = MinimalCoreReadout
