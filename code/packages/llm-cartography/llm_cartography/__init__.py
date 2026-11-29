"""`llm_cartography`: Category-Blind Manifold Discovery, Symplectic Pontryagin
Transversality, Long-Context Operator Calculus, Visualization Suite, and Interactive Workbench.
"""

from __future__ import annotations

from pathlib import Path as _Path
import sys as _sys

# Auto-discover sibling workspace packages (`multiobserver`, `statedrive`) when running from source
_PKG_PARENT = _Path(__file__).resolve().parents[2]
for _sib in ("multiobserver", "statedrive"):
    _sib_dir = _PKG_PARENT / _sib
    if _sib_dir.is_dir() and str(_sib_dir) not in _sys.path:
        _sys.path.insert(0, str(_sib_dir))

from .alignment import (
    ALIGNMENT_GAUGE_SPECS,
    align_multiobserver_views,
    build_alignment_safety_battery,
    build_alignment_scanner_demos,
    evaluate_manifold_vs_linear_steering,
    fit_alignment_radar_weights,
    split_into_diagnostic_clauses,
    summarize_alignment_verdict,
)
from .battery import (
    build_28_concept_space_battery,
    build_book_demo_passages,
    build_custom_concept_presets,
)
from .engine import LLMCartography
from .glasses import Eq1ExternalGlassesBank, ObserverPrescription
from .long_context import (
    fit_sink_entropy_law,
    fit_sink_scrubber_subspace,
    koopman_layer_innovation,
    manifold_guard_scores,
    project_off_subspace,
    solo_layer_tch_curve,
    summarize_pontryagin_density,
)
from .pontryagin import (
    PontryaginManifoldFlow,
    PontryaginTransverseAtlas,
    TransversalityAudit,
)
from .tomography import (
    FastDualZCA,
    align_witness_to_shared_frame,
    auroc_batched,
    auroc_binary,
    batched_3witness_bases_torch,
    batched_3witness_shared_triad_torch,
    batched_dual_ridge_torch,
    batched_dual_zca_torch,
    blind_3witness_basis,
    blind_3witness_shared_triad,
    blind_partition_wild_atlas,
    canonical_real_skew_schur,
    compose_linear_blind_lens,
    dual_ridge_predict,
    planar_radial_kurtosis,
    r2_multi,
    standardize_cols,
)
from .viz import (
    export_standalone_html_report,
    plot_book_entity_trace,
    plot_concept_probe,
    plot_concept_tomogram,
    plot_long_context_dashboard,
    plot_passage_audit,
    plot_pontryagin_horizon,
    plot_shapes_and_helices_dashboard,
)

__version__ = "0.2.0"

__all__ = [
    "ALIGNMENT_GAUGE_SPECS",
    "Eq1ExternalGlassesBank",
    "FastDualZCA",
    "LLMCartography",
    "ObserverPrescription",
    "PontryaginManifoldFlow",
    "PontryaginTransverseAtlas",
    "TransversalityAudit",
    "align_multiobserver_views",
    "align_witness_to_shared_frame",
    "auroc_batched",
    "auroc_binary",
    "batched_3witness_bases_torch",
    "batched_3witness_shared_triad_torch",
    "batched_dual_ridge_torch",
    "batched_dual_zca_torch",
    "blind_3witness_basis",
    "blind_3witness_shared_triad",
    "blind_partition_wild_atlas",
    "build_28_concept_space_battery",
    "build_alignment_safety_battery",
    "build_alignment_scanner_demos",
    "build_book_demo_passages",
    "build_custom_concept_presets",
    "canonical_real_skew_schur",
    "compose_linear_blind_lens",
    "dual_ridge_predict",
    "evaluate_manifold_vs_linear_steering",
    "export_standalone_html_report",
    "fit_alignment_radar_weights",
    "fit_sink_entropy_law",
    "fit_sink_scrubber_subspace",
    "koopman_layer_innovation",
    "manifold_guard_scores",
    "planar_radial_kurtosis",
    "plot_book_entity_trace",
    "plot_concept_probe",
    "plot_concept_tomogram",
    "plot_long_context_dashboard",
    "plot_passage_audit",
    "plot_pontryagin_horizon",
    "plot_shapes_and_helices_dashboard",
    "project_off_subspace",
    "r2_multi",
    "solo_layer_tch_curve",
    "split_into_diagnostic_clauses",
    "standardize_cols",
    "summarize_alignment_verdict",
    "summarize_pontryagin_density",
]
