"""Core Multi-Observer Calculus (`audit_observers`, `MultiObserverCalculus`, compression, EM, rank selection)."""

from __future__ import annotations

from .audit import audit_observers
from .calculus import MultiObserverCalculus
from .compression import (
    MaxDimSpec,
    ViewCompressor,
    fit_panel_view_compressors,
    fit_view_compressor,
    prepare_rowwise_mar_compressor_inputs,
    target_compressed_rank,
    validate_max_dim,
)
from .rank_selection import fit_eiv_linear_readout, select_k_loo_r2
from .serialization import pack_calculus_state, unpack_calculus_state

__all__ = [
    "MaxDimSpec",
    "MultiObserverCalculus",
    "ViewCompressor",
    "audit_observers",
    "fit_eiv_linear_readout",
    "fit_panel_view_compressors",
    "fit_view_compressor",
    "pack_calculus_state",
    "prepare_rowwise_mar_compressor_inputs",
    "select_k_loo_r2",
    "target_compressed_rank",
    "unpack_calculus_state",
    "validate_max_dim",
]
