"""`statedrive` — State & Manifold Algebra for LLM, Voice, and Vision Steering, Transfer, and Driving.

Layered directly on top of `multiobserver` (plus optional `unbundle` and `torch`), covering:
  1. **Curved-Manifold Core, Layer Views & Chart Mixing (`SharedCore`, `FactorisedCore`, `ModelLayerViews`, `ChartPlan`, `compile_chart_plan`, `FlowManifoldGuard`, `ImagePerceiver`)**:
     Composes multi-axis emotional, prosodic, and visual shifts inside intrinsic chart space `R^d` before
     evaluating curved immersion `G_theta(u)`, with Riemannian pullback metric orthogonalization (`g(u) = J_G^T J_G`),
     `RealNVPFlow` density guarding, and content-nullspace (`v_phon` / lexemes / 3D geometry) protection.
  2. **Automatic Layer Selection & Calibration (`select_tts_layers`, `frame_synchronous_layers`, `TTSProfile`, `fit_jacobian_weights`, `fit_pullback_dirs`, `vjps`, `relative_sensitivity`)**:
     Measured closed-loop layer selection and dimensionless VJP pullback sensitivity weights — zero heuristic layer guesses.
  3. **Proper Multi-Axis Mixing (`SteerPlan`, `suggest_ortho_mode`, `OrthoSuggestion`, `inspect_steer_plan`, `DialBank`)**:
     Automatic `'none' | 'sequential' | 'symmetric'` (Löwdin polar) mixing, exact biorthogonal dials (`W^T D_bio = I`),
     `floor=True` top-ups, `SlowHold` EMA pins, spherical norm-preserving rotations, and `<bos>`/`<cls>` sink protection.
  4. **Affect vs. Speech-Pattern Decomposition (`decompose_affect_vs_speech_patterns`, `SpeechPatternEnactor`)**:
     Separates universal internal emotions from embodied acoustic speech patterns via `multiobserver` and resolves
     MSE melody flattening via seed-locked realization commitment.
  5. **Moving & Driving States Across Models (`StateBus`, `ProcrustesBridge`, `CrossModalStanceBridge`, `LLMToVoiceDriver`, `TrajectoryDriver`, `ClosedLoopDriver`, `TorchSteerPlug`)**:
     `multiobserver`-backed multi-model bus (`M >= 3` + `O(1)` onboarding + `realize='sample'`), clause-crossfaded
     LLM-to-voice driving, and subspace-protected weight compression (`compress_weight_with_unbundle`).
"""

from __future__ import annotations

from .calibrate import (
    DEFAULT_CALIBRATION_TEXTS,
    ImageProfile,
    LayerStats,
    PromptGate,
    TTSProfile,
    TrustRegion,
    build_layer_stats,
    estimate_retention,
    fit_jacobian_weights,
    fit_pullback_dirs,
    fit_states,
    fit_trust_region,
    frame_synchronous_layers,
    front_mult,
    late_step_schedule,
    load_pickle_compat,
    load_stats,
    rebase_stats,
    relative_sensitivity,
    save_stats,
    select_image_layers,
    select_llm_layers_for_axis,
    select_steer_layers,
    select_tts_layers,
    stats_from_direction,
    vjps,
)
from .cloning import (
    ClonedState,
    apply_state_clone,
    extract_state_clone,
)
from .driving import (
    ClosedLoopDriver,
    LLMToVoiceDriver,
    TrajectoryDriver,
    VoiceDrivePlan,
    split_clauses,
)
from .epistemic import (
    CalibratedScale,
    EpistemicReaderBank,
    classify_epistemic_state,
    cv_auroc,
    cv_scores,
    find_answer_token_index,
    fit_calibrated_scale,
    fit_gauss,
    fit_lda,
    fit_maha,
    fit_meandiff,
    fit_null,
    format_prompt_tokens,
    stream_epistemic_probe,
    within_group_auroc,
)
from .linalg import (
    AuditReport,
    Linear,
    ManifoldGuard,
    Observer,
    Periodic,
    SinkProfile,
    SinkScrubber,
    SubspaceOT,
    audit_observers,
    binary_auroc,
    build_neural_observers,
    dynamics_nullspace,
    fit_subspace_ot,
    orthonormal_basis,
    pool_token_spans,
    project_off,
    r2_score,
    ridge_regression,
    rotate_level,
    scrub_observer_sinks,
    scrub_sinks,
    split_groups,
    unit_vec,
    woodbury_wls_decoder,
)
from .modality import (
    DEFAULT_SPEECH_CONTOUR_PROFILES,
    AffectVsSpeechReport,
    SpeechPatternEnactor,
    decompose_affect_vs_speech_patterns,
    shape_speech_contour,
)
from .stances import (
    DialBank,
    StanceBank,
    rdm_agreement,
)
from .steering import (
    AxisSpec,
    CompiledSteerHook,
    FeedbackRegime,
    NormRegime,
    OrthoSuggestion,
    PinSpec,
    StateGuard,
    SteerPlan,
    apply_displacement,
    compile_rms_sheet_hook,
    compile_steer_plan,
    inspect_steer_plan,
    keyframes,
    polar_orthonormalize,
    ramp,
    suggest_ortho_mode,
    window,
)
from .torch_hooks import (
    CaptureBuffer,
    HFSteer,
    TorchPlug,
    TorchSteerPlug,
    REPLY_TEMPLATE,
    capture_reply_mean,
    capture_reply_mean_all,
    capture_text_clauses,
    find_transformer_layers,
)
from .transfer import (
    ContrastGeometry,
    CrossModalStanceBridge,
    ModelAxisAdapter,
    ModelPort,
    ProcrustesBridge,
    StateBus,
    compress_weight_with_unbundle,
)

_TORCH_EXPORTS: list[str] = []

try:
    from .adapters import (
        CHATTERBOX_VOICES,
        QWEN3_VOICES,
        ImageAdapter,
        ModelAdapter,
        TTSAdapter,
        TextAdapter,
        estimate_clean_latents,
        get_adapter,
        list_adapters,
        register_adapter,
        register_chatterbox_voice,
        register_qwen3_voice,
    )
    from .manifold import (
        DEFAULT_IMAGE_SUBJECTS,
        AdditiveArcMap,
        BiorthogonalDialBank,
        CameraLayerStats,
        ChartAxis,
        ChartDirection,
        ChartPin,
        ChartPlan,
        EditWrapper,
        FactorisedCore,
        FlowManifoldGuard,
        ImagePerceiver,
        ImagePerceptionResult,
        ModelCamera,
        ModelLayerViews,
        RealNVPFlow,
        SharedCore,
        StreamingLayerViewFitter,
        ViewLayerStats,
        align_layers_across_models,
        apply_layer_displacement,
        center_crop_512,
        compile_chart_plan,
        extract_patch_dsp,
        fit_model_camera,
        fit_model_layer_views,
        intrinsic_layer_geometry,
        layer_fisher_information,
        select_intrinsic_layers,
        sobel_edge_correlation,
        subspace_basis,
        suggest_chart_ortho_mode,
        teach_image_direction,
    )
    from .cross_atlas import (
        DEFAULT_SINK_CALIBRATION_PROMPTS,
        CrossModelLayerBridge,
        LayerGaugeMap,
        SpatialSlotBank,
        SpatialSlotGate,
        calibrate_views_spatial_sinks,
        capture_unsteered_patch_grid,
        fit_layer_gauge_map,
        fit_spatial_sink_basis,
        pair_semantic_layers,
    )

    _TORCH_EXPORTS = [
        "CHATTERBOX_VOICES",
        "QWEN3_VOICES",
        "ImageAdapter",
        "ModelAdapter",
        "TTSAdapter",
        "TextAdapter",
        "estimate_clean_latents",
        "get_adapter",
        "list_adapters",
        "register_adapter",
        "register_chatterbox_voice",
        "register_qwen3_voice",
        "DEFAULT_IMAGE_SUBJECTS",
        "AdditiveArcMap",
        "BiorthogonalDialBank",
        "CameraLayerStats",
        "ChartAxis",
        "ChartDirection",
        "ChartPin",
        "ChartPlan",
        "EditWrapper",
        "FactorisedCore",
        "FlowManifoldGuard",
        "ImagePerceiver",
        "ImagePerceptionResult",
        "ModelCamera",
        "ModelLayerViews",
        "RealNVPFlow",
        "SharedCore",
        "StreamingLayerViewFitter",
        "ViewLayerStats",
        "align_layers_across_models",
        "apply_layer_displacement",
        "center_crop_512",
        "compile_chart_plan",
        "extract_patch_dsp",
        "fit_model_camera",
        "fit_model_layer_views",
        "intrinsic_layer_geometry",
        "layer_fisher_information",
        "select_intrinsic_layers",
        "sobel_edge_correlation",
        "subspace_basis",
        "suggest_chart_ortho_mode",
        "teach_image_direction",
        "DEFAULT_SINK_CALIBRATION_PROMPTS",
        "CrossModelLayerBridge",
        "LayerGaugeMap",
        "SpatialSlotBank",
        "SpatialSlotGate",
        "calibrate_views_spatial_sinks",
        "capture_unsteered_patch_grid",
        "fit_layer_gauge_map",
        "fit_spatial_sink_basis",
        "pair_semantic_layers",
    ]
except ImportError:  # pragma: no cover — pure-NumPy environments without torch/scipy
    from dataclasses import dataclass as _dataclass
    import io as _io
    from pathlib import Path as _Path
    from typing import (
        Any as _Any,
        Callable as _Callable,
        Mapping as _Mapping,
        Optional as _Optional,
        Sequence as _Sequence,
    )
    import numpy as _np

    @_dataclass
    class ChartAxis:
        direction: _Optional[str] = None
        delta_u: _Optional[_np.ndarray] = None
        layers: _Optional[_Sequence[int]] = None
        strength: float = 1.0
        schedule: _Optional[_Callable[[int], float]] = None
        priority: int = 0
        dial_mode: str = "biorthogonal"
        dial_unit: str = "sd"
        floor: _Optional[bool] = None
        band: float = 0.0
        start: int = 0

    @_dataclass
    class ChartPin:
        name: _Optional[str] = None
        free: bool = True
        band: float = 0.25
        readout_w: _Optional[_np.ndarray] = None
        ambient_subspace: _Optional[_np.ndarray] = None

    @_dataclass
    class ChartPlan:
        axes: _Sequence[ChartAxis] = ()
        pins: _Sequence[ChartPin] = ()
        protect_content: bool = True
        ortho_mode: str = "auto"
        ortho_metric: str = "pullback"
        baseline: _Optional[_Mapping[int, _np.ndarray]] = None
        chart_baseline: _Optional[_np.ndarray] = None
        guard: _Optional[_Any] = None
        cluster_guard: _Optional[_Any] = None
        read: _Sequence[str] = ()
        read_mode: str = "wls"
        feedback_regime: _Optional[FeedbackRegime] = None
        norm_regime: _Optional[NormRegime] = None
        floor: bool = True
        band: float = 0.0
        pull: float = 1.0
        schedule: _Optional[_Callable[[int], float]] = None
        start: int = 0
        total_steps: _Optional[int] = None
        apply_camera_scale: bool = True
        apply_camera_tail: bool = True

    def center_crop_512(img: _Any) -> _Any:
        from PIL import Image

        if isinstance(img, (str, _Path)):
            pil = Image.open(img).convert("RGB")
        elif isinstance(img, (bytes, bytearray)):
            pil = Image.open(_io.BytesIO(img)).convert("RGB")
        elif isinstance(img, _np.ndarray):
            arr = _np.asarray(img)
            if arr.dtype != _np.uint8:
                arr = _np.clip(arr * (255.0 if arr.max() <= 1.5 else 1.0), 0.0, 255.0).astype(_np.uint8)
            pil = Image.fromarray(arr).convert("RGB")
        elif isinstance(img, Image.Image):
            pil = img.convert("RGB")
        else:
            raise TypeError(f"Unsupported image input type: {type(img).__name__}")
        w, h = pil.size
        if w == 512 and h == 512:
            return pil
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        return pil.crop((left, top, left + s, top + s)).resize((512, 512), Image.Resampling.BICUBIC)

    def sobel_edge_correlation(img_a: _Any, img_b: _Any) -> float:
        import scipy.ndimage as _ndi

        vecs = []
        for im in (center_crop_512(img_a), center_crop_512(img_b)):
            arr = _np.asarray(im, dtype=_np.float32) / 255.0
            gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
            gray_norm = (gray - gray.mean()) / max(float(gray.std()), 1e-4)
            gx = _ndi.sobel(gray_norm, axis=1)
            gy = _ndi.sobel(gray_norm, axis=0)
            gmag = _np.hypot(gx, gy)
            ang = _np.arctan2(gy, gx)
            c2 = _np.cos(2.0 * ang) * gmag
            s2 = _np.sin(2.0 * ang) * gmag
            gray_coarse = gray_norm.reshape(128, 4, 128, 4).mean(axis=(1, 3))
            gxc = _np.repeat(_np.repeat(_ndi.sobel(gray_coarse, axis=1), 4, axis=0), 4, axis=1)
            gyc = _np.repeat(_np.repeat(_ndi.sobel(gray_coarse, axis=0), 4, axis=0), 4, axis=1)
            stack4 = _np.stack([gmag, c2, s2, _np.hypot(gxc, gyc)], axis=-1)
            vecs.append(
                stack4.reshape(16, 32, 16, 32, 4).transpose(0, 2, 1, 3, 4).mean(axis=(2, 3)).reshape(-1).astype(_np.float64)
            )
        e0, e1 = vecs
        if float(e0.std()) < 1e-8 or float(e1.std()) < 1e-8:
            return 0.0
        return float(_np.corrcoef(e0, e1)[0, 1])

    _TORCH_EXPORTS = [
        "ChartAxis",
        "ChartPin",
        "ChartPlan",
        "center_crop_512",
        "sobel_edge_correlation",
    ]

__version__ = "0.2.0"

__all__ = [
    "__version__",
    # multiobserver primitives & neural sequence adapters
    "AuditReport",
    "Linear",
    "ManifoldGuard",
    "Periodic",
    "SinkProfile",
    "SinkScrubber",
    "SubspaceOT",
    "Observer",
    "audit_observers",
    "binary_auroc",
    "build_neural_observers",
    "dynamics_nullspace",
    "fit_subspace_ot",
    "orthonormal_basis",
    "pool_token_spans",
    "project_off",
    "r2_score",
    "ridge_regression",
    "rotate_level",
    "scrub_sinks",
    "scrub_observer_sinks",
    "split_groups",
    "unit_vec",
    "woodbury_wls_decoder",
    # Automatic Layer Selection, Calibration & LayerStats
    "DEFAULT_CALIBRATION_TEXTS",
    "ImageProfile",
    "LayerStats",
    "PromptGate",
    "TTSProfile",
    "TrustRegion",
    "build_layer_stats",
    "estimate_retention",
    "fit_jacobian_weights",
    "fit_pullback_dirs",
    "fit_states",
    "fit_trust_region",
    "frame_synchronous_layers",
    "front_mult",
    "late_step_schedule",
    "load_pickle_compat",
    "load_stats",
    "rebase_stats",
    "relative_sensitivity",
    "save_stats",
    "select_image_layers",
    "select_llm_layers_for_axis",
    "select_steer_layers",
    "select_tts_layers",
    "stats_from_direction",
    "vjps",
    # Stances & Biorthogonal Dials
    "DialBank",
    "StanceBank",
    "rdm_agreement",
    # Emotion vs. Speech-Pattern Decomposition & Enactment
    "DEFAULT_SPEECH_CONTOUR_PROFILES",
    "AffectVsSpeechReport",
    "SpeechPatternEnactor",
    "decompose_affect_vs_speech_patterns",
    "shape_speech_contour",
    # Cross-Model State & Emotion Transfer + unbundle Seam
    "ContrastGeometry",
    "CrossModalStanceBridge",
    "ModelAxisAdapter",
    "ModelPort",
    "ProcrustesBridge",
    "StateBus",
    "compress_weight_with_unbundle",
    # Emotion & State Cloning
    "ClonedState",
    "apply_state_clone",
    "extract_state_clone",
    # Steering & Automatic Multi-Axis Mixing
    "AxisSpec",
    "CompiledSteerHook",
    "FeedbackRegime",
    "NormRegime",
    "OrthoSuggestion",
    "PinSpec",
    "StateGuard",
    "SteerPlan",
    "apply_displacement",
    "compile_rms_sheet_hook",
    "compile_steer_plan",
    "inspect_steer_plan",
    "keyframes",
    "polar_orthonormalize",
    "ramp",
    "suggest_ortho_mode",
    "window",
    # Driving & PyTorch Hooks
    "CaptureBuffer",
    "ClosedLoopDriver",
    "HFSteer",
    "LLMToVoiceDriver",
    "TorchPlug",
    "TorchSteerPlug",
    "TrajectoryDriver",
    "VoiceDrivePlan",
    "REPLY_TEMPLATE",
    "capture_reply_mean",
    "capture_reply_mean_all",
    "capture_text_clauses",
    "find_transformer_layers",
    "split_clauses",
    # Epistemic "Known / Unknown" Measurement & Read-Side Detector Algebra
    "CalibratedScale",
    "EpistemicReaderBank",
    "classify_epistemic_state",
    "cv_auroc",
    "cv_scores",
    "find_answer_token_index",
    "fit_calibrated_scale",
    "fit_gauss",
    "fit_lda",
    "fit_maha",
    "fit_meandiff",
    "fit_null",
    "format_prompt_tokens",
    "stream_epistemic_probe",
    "within_group_auroc",
    *_TORCH_EXPORTS,
]
