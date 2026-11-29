"""Regime-Aware Activation Steering & Metric Multi-Axis Mixing (`SteerPlan`, `suggest_ortho_mode`, `compile_steer_plan`).

Unifies production-critical steering mechanics and automatic multi-axis orthogonalization:
  1. `FeedbackRegime`:
     - `CLOSED_LOOP`: subtracts existing projection above `baseline` so continuous-latent loopbacks
       (e.g. flow-LM TTS) never compound shifts over long utterances.
     - `TRAJECTORY_SHIFT`: shifts parallel to the natural token/frame trajectory.
  2. `NormRegime`:
     - `RADIAL_AMPLITUDE`: additive shift for models where `||h||` encodes energy/contrast.
     - `SPHERICAL`: exact 2-D planar rotation preserving `||h||` for RMSNorm/LayerNorm Transformers.
     - `SINK_AWARE_SPHERICAL`: skips `<bos>`/`<cls>` norm-sink tokens (`||h_i|| > sink_mult * median(||h||)`).
  3. Automatic Multi-Axis Mixing (`ortho_mode='auto'`, `suggest_ortho_mode`, `inspect_steer_plan`):
     - `'none'` when single axis, already orthogonal (`max |cos| < 0.15`), or strongly allied (`max |cos| >= 0.70`),
     - `'sequential'` priority-ordered Gram-Schmidt when pins or distinct `priority` tiers are present,
     - `'symmetric'` order-independent Löwdin polar orthogonalization (`U @ V^T`) for equal-priority overlapping axes.
  4. Per-layer `layer_weights` (e.g. from `fit_jacobian_weights`), `front_load` (`front_mult`), `floor=True`,
     `SlowHold` EMA corridors, and `ManifoldGuard` clamping.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .linalg import ManifoldGuard, orthonormal_basis, polar_orthonormalize, project_off, unit_vec
from .stances import DialBank, StanceBank
from .transfer import ModelPort, StateBus

StateGuard = ManifoldGuard


class FeedbackRegime(str, Enum):
    CLOSED_LOOP = "closed_loop"
    TRAJECTORY_SHIFT = "trajectory_shift"


class NormRegime(str, Enum):
    RADIAL_AMPLITUDE = "radial_amplitude"
    SPHERICAL = "spherical"
    SINK_AWARE_SPHERICAL = "sink_aware_spherical"


def keyframes(points: Sequence[Tuple[int, float]]) -> Callable[[int], float]:
    """Piecewise-linear envelope `step -> multiplier` interpolated over `(step, value)` keyframes."""
    pts = sorted((int(t), float(v)) for t, v in points)
    if not pts:
        raise ValueError("`keyframes` requires at least one `(step, value)` pair.")
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    return lambda step: float(np.interp(float(step), xs, ys))


def ramp(start: int, end: int, v0: float = 0.0, v1: float = 1.0) -> Callable[[int], float]:
    """Linear ramp from `v0` at `start` to `v1` at `end` (clamped outside `[start, end]`)."""
    return keyframes([(start, v0), (end, v1)])


def window(start: int, end: int, value: float = 1.0, fade: int = 0) -> Callable[[int], float]:
    """Active envelope over `[start, end]` with optional `fade`-step linear fade-in/out."""
    if int(fade) <= 0:
        return lambda step: float(value) if int(start) <= int(step) <= int(end) else 0.0
    f = int(fade)
    return keyframes([(start - f, 0.0), (start, value), (end, value), (end + f, 0.0)])


def _front_mult_step(step: int, head: float = 1.50, tail: float = 0.72, tau: float = 12.5) -> float:
    return float(tail + (head - tail) * math.exp(-max(int(step), 0) / float(tau)))


def _lowdin_cols(M: np.ndarray) -> np.ndarray:
    """Closest orthonormal columns `(d, m)` to `M` `(d, m)` via polar/Löwdin SVD decomposition."""
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def _gram_schmidt_vec(vec: np.ndarray, basis: Sequence[np.ndarray]) -> Tuple[np.ndarray, float]:
    """Project `basis` out of `vec` (unit or non-unit); returns `(unit_orth_dir, retained_cos)`."""
    v_orig = np.asarray(vec, dtype=np.float64).reshape(-1)
    n0 = float(np.linalg.norm(v_orig))
    if n0 <= 1e-12:
        return np.zeros_like(v_orig), 0.0
    u_orig = v_orig / n0
    v = u_orig.copy()
    cols = []
    for b in basis:
        bn = np.asarray(b, dtype=np.float64).reshape(-1)
        nb = float(np.linalg.norm(bn))
        if nb > 1e-12:
            cols.append(bn / nb)
    if cols:
        B = np.column_stack(cols)
        Q, R = np.linalg.qr(B, mode="reduced")
        keep = np.abs(np.diag(R)) > 1e-8
        if np.any(keep):
            Qk = Q[:, keep]
            v = v - Qk @ (Qk.T @ v)
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-8:
        return u_orig, 0.0
    return v / nrm, nrm


def _apply_displacement_numpy(
    rows: np.ndarray,
    dh: np.ndarray,
    *,
    feedback_regime: FeedbackRegime,
    norm_regime: NormRegime,
    baseline: Optional[np.ndarray],
    floor: bool,
    band: float,
    pull: float,
    sink_mult: float,
) -> np.ndarray:
    was_1d = rows.ndim == 1
    rf = np.atleast_2d(np.asarray(rows, dtype=np.float64))
    df = np.atleast_2d(np.asarray(dh, dtype=np.float64))
    if len(df) == 1 and len(rf) > 1:
        df = np.repeat(df, len(rf), axis=0)

    sz = np.linalg.norm(df, axis=1)
    active = sz > 1e-8
    if not np.any(active):
        return rf[0] if was_1d else rf

    if norm_regime == NormRegime.SINK_AWARE_SPHERICAL and len(rf) >= 3 and sink_mult > 0.0:
        norms_all = np.linalg.norm(rf, axis=1)
        med = max(float(np.median(norms_all)), 1e-8)
        sink_mask = norms_all > (float(sink_mult) * med)
    else:
        sink_mask = np.zeros(len(rf), dtype=bool)

    use_sph = norm_regime in (NormRegime.SPHERICAL, NormRegime.SINK_AWARE_SPHERICAL)

    if feedback_regime == FeedbackRegime.CLOSED_LOOP and baseline is not None:
        v_hat = df / np.maximum(sz[:, None], 1e-8)
        base_2d = np.atleast_2d(np.asarray(baseline, dtype=np.float64))
        r_par = np.sum(rf * v_hat, axis=1)
        b_par = np.sum(base_2d * v_hat, axis=1)
        gap = (b_par + sz) - r_par
        if band > 0.0:
            lim_b = float(band) * sz
            gap = gap - np.clip(gap, -lim_b, lim_b)
        if floor:
            gap = np.maximum(gap, 0.0)
        if float(pull) < 1.0:
            gap = float(pull) * gap
        gap = np.clip(gap, -sz, sz)

        if use_sph:
            norm = np.linalg.norm(rf, axis=1)
            lim = 0.99 * norm
            t_par = np.clip(r_par + gap, -lim, lim)
            r_perp = rf - r_par[:, None] * v_hat
            perp_norm = np.linalg.norm(r_perp, axis=1)
            t_perp = np.sqrt(np.maximum(norm * norm - t_par * t_par, 0.0))
            scale = np.where(perp_norm > 1e-7, t_perp / np.maximum(perp_norm, 1e-7), 0.0)
            moved = t_par[:, None] * v_hat + scale[:, None] * r_perp
        else:
            moved = rf + gap[:, None] * v_hat
    else:
        eff_df = float(pull) * df if float(pull) < 1.0 else df
        eff_sz = np.linalg.norm(eff_df, axis=1)
        v_hat = eff_df / np.maximum(eff_sz[:, None], 1e-8)
        step_amt = eff_sz.copy()
        if baseline is not None and (floor or band > 0.0):
            base_2d = np.atleast_2d(np.asarray(baseline, dtype=np.float64))
            cur_excess = np.sum((rf - base_2d) * v_hat, axis=1)
            gap = eff_sz - cur_excess
            if band > 0.0:
                lim_b = float(band) * eff_sz
                gap = gap - np.clip(gap, -lim_b, lim_b)
            if floor:
                step_amt = np.clip(gap, 0.0, eff_sz)
            else:
                step_amt = np.clip(gap, -eff_sz, eff_sz)

        if use_sph:
            r_par = np.sum(rf * v_hat, axis=1)
            norm = np.linalg.norm(rf, axis=1)
            lim = 0.99 * norm
            t_par = np.clip(r_par + step_amt, -lim, lim)
            r_perp = rf - r_par[:, None] * v_hat
            perp_norm = np.linalg.norm(r_perp, axis=1)
            t_perp = np.sqrt(np.maximum(norm * norm - t_par * t_par, 0.0))
            scale = np.where(perp_norm > 1e-7, t_perp / np.maximum(perp_norm, 1e-7), 0.0)
            moved = t_par[:, None] * v_hat + scale[:, None] * r_perp
        else:
            moved = rf + step_amt[:, None] * v_hat

    apply_m = active & (~sink_mask)
    out = np.where(apply_m[:, None], moved, rf)
    return out[0] if was_1d else out


def apply_displacement(
    rows: Any,
    dh: Any,
    *,
    feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT,
    norm_regime: NormRegime = NormRegime.RADIAL_AMPLITUDE,
    baseline: Optional[Any] = None,
    floor: bool = False,
    band: float = 0.0,
    pull: float = 1.0,
    sink_mult: float = 2.5,
) -> Any:
    """Apply displacement `dh` to `rows` (supports both `np.ndarray` and GPU/CPU `torch.Tensor`)."""
    if not hasattr(rows, "detach"):
        return _apply_displacement_numpy(
            np.asarray(rows, dtype=np.float64),
            np.asarray(dh, dtype=np.float64),
            feedback_regime=feedback_regime,
            norm_regime=norm_regime,
            baseline=None if baseline is None else np.asarray(baseline, dtype=np.float64),
            floor=floor,
            band=band,
            pull=pull,
            sink_mult=sink_mult,
        )

    import torch

    was_1d = rows.dim() == 1
    rf = rows.float().unsqueeze(0) if was_1d else rows.float()
    df = torch.as_tensor(dh, dtype=torch.float32, device=rf.device)
    if df.dim() == 1:
        df = df.unsqueeze(0)
    if df.shape[0] == 1 and rf.shape[0] > 1:
        df = df.expand(rf.shape[0], -1)

    sz = df.norm(dim=-1)
    active = sz > 1e-8
    if not bool(active.any()):
        return rows

    if norm_regime == NormRegime.SINK_AWARE_SPHERICAL and rf.shape[0] >= 3 and sink_mult > 0.0:
        norms_all = rf.norm(dim=-1)
        med = torch.median(norms_all).clamp(min=1e-8)
        sink_mask = norms_all > (float(sink_mult) * med)
    else:
        sink_mask = torch.zeros(rf.shape[0], dtype=torch.bool, device=rf.device)

    use_sph = norm_regime in (NormRegime.SPHERICAL, NormRegime.SINK_AWARE_SPHERICAL)

    if feedback_regime == FeedbackRegime.CLOSED_LOOP and baseline is not None:
        v_hat = df / sz[:, None].clamp(min=1e-8)
        base_t = torch.as_tensor(baseline, dtype=torch.float32, device=rf.device)
        if base_t.dim() == 1:
            base_t = base_t.unsqueeze(0)
        r_par = (rf * v_hat).sum(dim=-1)
        b_par = (base_t * v_hat).sum(dim=-1)
        gap = (b_par + sz) - r_par
        if band > 0.0:
            lim_b = float(band) * sz
            gap = gap - torch.clamp(gap, min=-lim_b, max=lim_b)
        if floor:
            gap = gap.clamp(min=0.0)
        if float(pull) < 1.0:
            gap = float(pull) * gap
        gap = torch.clamp(gap, min=-sz, max=sz)
        if use_sph:
            norm = rf.norm(dim=-1)
            lim = 0.99 * norm
            t_par = torch.clamp(r_par + gap, min=-lim, max=lim)
            r_perp = rf - r_par[:, None] * v_hat
            perp_norm = r_perp.norm(dim=-1)
            t_perp = torch.sqrt((norm * norm - t_par * t_par).clamp(min=0.0))
            scale = torch.where(perp_norm > 1e-7, t_perp / perp_norm.clamp(min=1e-7), torch.zeros_like(perp_norm))
            moved = t_par[:, None] * v_hat + scale[:, None] * r_perp
        else:
            moved = rf + gap[:, None] * v_hat
    else:
        eff_df = float(pull) * df if float(pull) < 1.0 else df
        eff_sz = eff_df.norm(dim=-1)
        v_hat = eff_df / eff_sz[:, None].clamp(min=1e-8)
        step_amt = eff_sz
        if baseline is not None and (floor or band > 0.0):
            base_t = torch.as_tensor(baseline, dtype=torch.float32, device=rf.device)
            if base_t.dim() == 1:
                base_t = base_t.unsqueeze(0)
            cur_excess = ((rf - base_t) * v_hat).sum(dim=-1)
            gap = eff_sz - cur_excess
            if band > 0.0:
                lim_b = float(band) * eff_sz
                gap = gap - torch.clamp(gap, min=-lim_b, max=lim_b)
            step_amt = torch.clamp(gap, min=0.0, max=eff_sz) if floor else torch.clamp(gap, min=-eff_sz, max=eff_sz)
        if use_sph:
            r_par = (rf * v_hat).sum(dim=-1)
            norm = rf.norm(dim=-1)
            lim = 0.99 * norm
            t_par = torch.clamp(r_par + step_amt, min=-lim, max=lim)
            r_perp = rf - r_par[:, None] * v_hat
            perp_norm = r_perp.norm(dim=-1)
            t_perp = torch.sqrt((norm * norm - t_par * t_par).clamp(min=0.0))
            scale = torch.where(perp_norm > 1e-7, t_perp / perp_norm.clamp(min=1e-7), torch.zeros_like(perp_norm))
            moved = t_par[:, None] * v_hat + scale[:, None] * r_perp
        else:
            moved = rf + step_amt[:, None] * v_hat

    apply_m = active & (~sink_mask)
    out = torch.where(apply_m[:, None], moved, rf).to(rows.dtype)
    return out[0] if was_1d else out


@dataclass
class OrthoSuggestion:
    """Geometry-based recommendation for `ortho_mode` and per-axis retained norms."""

    mode: str
    reason: str
    max_abs_cos: float
    pairwise_cos: Dict[Tuple[str, str], float]
    retained_sequential: Dict[str, float]
    retained_symmetric: Dict[str, float]


@dataclass
class AxisSpec:
    """Declarative steering axis (`name` in `DialBank`/`StanceBank`, `stats`, or explicit `vector`)."""

    name: Optional[str] = None
    vector: Optional[Union[np.ndarray, Mapping[int, np.ndarray]]] = None
    stats: Optional[Mapping[int, Any]] = None
    strength: float = 1.0
    priority: int = 0
    layer_weights: Optional[Mapping[int, float]] = None
    front_load: bool = False
    schedule: Optional[Callable[[int], float]] = None
    layers: Optional[Sequence[int]] = None
    dial_mode: str = "biorthogonal"
    space: str = "null"  # "null" | "whole" when `stats` is supplied
    floor: Optional[bool] = None
    band: float = 0.0
    start: int = 0


@dataclass
class PinSpec:
    """Attribute or subspace to hold invariant during steering (`slow_decay` enables `SlowHold` EMA corridor)."""

    name: Optional[str] = None
    direction: Optional[np.ndarray] = None
    subspace: Optional[Union[np.ndarray, Mapping[int, np.ndarray]]] = None
    stats: Optional[Mapping[int, Any]] = None
    band: float = 0.25
    slow_decay: Optional[float] = None
    clamp_corridor: bool = False


@dataclass
class SteerPlan:
    """Unified multi-axis steering specification with automatic orthogonalization (`ortho_mode='auto'`)."""

    axes: Sequence[AxisSpec] = ()
    pins: Sequence[PinSpec] = ()
    ortho_mode: str = "auto"  # "auto" | "symmetric" | "sequential" | "none"
    protect_basis: Optional[Union[np.ndarray, Mapping[int, np.ndarray]]] = None
    baseline: Optional[Union[np.ndarray, Mapping[int, np.ndarray]]] = None
    guard: Optional[Union[StateGuard, Mapping[int, StateGuard]]] = None
    feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT
    norm_regime: NormRegime = NormRegime.RADIAL_AMPLITUDE
    floor: bool = False
    band: float = 0.0
    pull: float = 1.0
    sink_mult: float = 2.5
    read: Sequence[str] = ()
    read_layer: Optional[int] = None


class CompiledSteerHook:
    """Callable `(step, layer, rows) -> steered_rows` hook with `.history`, `.summary()`, and `.ortho_suggestion`."""

    def __init__(
        self,
        fn: Callable[[int, int, Any], Any],
        *,
        active_layers: Sequence[int],
        history: Dict[int, Dict[str, float]],
        reset_fn: Callable[[], None],
        ortho_suggestion: Optional[OrthoSuggestion] = None,
    ):
        self._fn = fn
        self.active_layers = sorted(set(int(l) for l in active_layers))
        self.history = history
        self._reset_fn = reset_fn
        self.ortho_suggestion = ortho_suggestion

    def __call__(self, step: int, layer: int, rows: Any) -> Any:
        return self._fn(int(step), int(layer), rows)

    def reset(self) -> None:
        self._reset_fn()

    def summary(self) -> List[Dict[str, float]]:
        return [dict(self.history[k]) for k in sorted(self.history)]


def _compute_ortho_suggestion_and_vectors(
    axes: Sequence[AxisSpec],
    raw_layer_maps: Sequence[Dict[int, np.ndarray]],
    prot_by_layer: Mapping[int, np.ndarray],
    *,
    has_pins: bool,
    requested_mode: str = "auto",
) -> Tuple[OrthoSuggestion, List[Dict[int, np.ndarray]]]:
    if requested_mode not in ("auto", "symmetric", "sequential", "none"):
        raise ValueError(f"Unknown `ortho_mode={requested_mode!r}` (expected 'auto', 'symmetric', 'sequential', or 'none').")

    names = [ax.name or f"axis_{i}" for i, ax in enumerate(axes)]
    # 1. Project protected bases / pins out of every axis first
    depinned: List[Dict[int, np.ndarray]] = []
    for lmap in raw_layer_maps:
        clean_l: Dict[int, np.ndarray] = {}
        for l, vec in lmap.items():
            v = np.asarray(vec, dtype=np.float64).reshape(-1)
            if l in prot_by_layer and len(prot_by_layer[l]) > 0:
                v = project_off(v, prot_by_layer[l])
            clean_l[int(l)] = v
        depinned.append(clean_l)

    pairwise: Dict[Tuple[str, str], float] = {}
    max_cos = 0.0
    for i in range(len(depinned)):
        for j in range(i + 1, len(depinned)):
            common = sorted(set(depinned[i].keys()) & set(depinned[j].keys()))
            vals = []
            for l in common:
                va, vb = depinned[i][l], depinned[j][l]
                na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
                if na > 1e-12 and nb > 1e-12:
                    vals.append(abs(float((va / na) @ (vb / nb))))
            c = float(np.mean(vals)) if vals else 0.0
            pairwise[(names[i], names[j])] = round(c, 4)
            max_cos = max(max_cos, c)

    # 2. Sequential Gram-Schmidt ordered by priority descending
    order = sorted(range(len(axes)), key=lambda i: -int(axes[i].priority))
    seq_maps: Dict[int, Dict[int, np.ndarray]] = {}
    prior_by_layer: Dict[int, List[np.ndarray]] = {}
    ret_seq: Dict[str, float] = {}
    for idx in order:
        in_map = raw_layer_maps[idx]
        dp_map = depinned[idx]
        out_l: Dict[int, np.ndarray] = {}
        ratios = []
        for l, v_dp in dp_map.items():
            in_sz = max(float(np.linalg.norm(in_map[l])), 1e-12)
            dp_sz = float(np.linalg.norm(v_dp))
            if dp_sz <= 1e-12:
                out_l[l] = np.zeros_like(v_dp)
                ratios.append(0.0)
                continue
            u_orth, c_keep = _gram_schmidt_vec(v_dp, prior_by_layer.get(l, ()))
            new_vec = u_orth * (dp_sz * max(c_keep, 0.0))
            out_l[l] = new_vec
            ratios.append(float(np.linalg.norm(new_vec)) / in_sz)
            if c_keep > 1e-8:
                prior_by_layer.setdefault(l, []).append(u_orth)
        seq_maps[idx] = out_l
        ret_seq[names[idx]] = round(float(np.mean(ratios)) if ratios else 1.0, 4)

    # 3. Symmetric Löwdin polar orthogonalization across common layers
    sym_maps: List[Dict[int, np.ndarray]] = [{l: v.copy() for l, v in m.items()} for m in depinned]
    if len(depinned) > 1:
        all_layers = sorted({l for m in depinned for l in m})
        for l in all_layers:
            present = [i for i in range(len(depinned)) if l in depinned[i] and float(np.linalg.norm(depinned[i][l])) > 1e-12]
            if len(present) < 2:
                continue
            U_in = np.column_stack([depinned[i][l] / float(np.linalg.norm(depinned[i][l])) for i in present])
            U_orth = _lowdin_cols(U_in)
            for col_k, i in enumerate(present):
                u_o = U_orth[:, col_k]
                u_orig = U_in[:, col_k]
                c_keep = max(0.0, float(u_o @ u_orig))
                sym_maps[i][l] = u_o * (float(np.linalg.norm(depinned[i][l])) * c_keep)

    ret_sym: Dict[str, float] = {}
    for idx in range(len(axes)):
        in_map = raw_layer_maps[idx]
        ratios = [
            float(np.linalg.norm(sym_maps[idx][l])) / max(float(np.linalg.norm(in_map[l])), 1e-12)
            for l in in_map
        ]
        ret_sym[names[idx]] = round(float(np.mean(ratios)) if ratios else 1.0, 4)

    has_priority_diff = len({int(ax.priority) for ax in axes}) > 1
    if len(axes) <= 1 and not has_pins:
        auto_mode = "none"
        reason = "single axis with no pins — no orthogonalization needed"
    elif max_cos >= 0.70:
        auto_mode = "none"
        reason = f"max |cos|={max_cos:.2f} >= 0.70 (strongly allied); using 'none' so axes reinforce instead of canceling"
    elif max_cos < 0.15 and not has_pins:
        auto_mode = "none"
        reason = f"max |cos|={max_cos:.2f} < 0.15 (already nearly orthogonal)"
    elif has_pins or has_priority_diff:
        auto_mode = "sequential"
        reason = f"max |cos|={max_cos:.2f}; using 'sequential' to protect pins/higher-priority axes"
    else:
        auto_mode = "symmetric"
        reason = f"max |cos|={max_cos:.2f} with equal-priority axes; using 'symmetric' (Löwdin)"

    suggestion = OrthoSuggestion(
        mode=auto_mode,
        reason=reason,
        max_abs_cos=round(max_cos, 4),
        pairwise_cos=pairwise,
        retained_sequential=ret_seq,
        retained_symmetric=ret_sym,
    )
    eff_mode = auto_mode if requested_mode == "auto" else requested_mode
    if eff_mode == "none":
        return suggestion, depinned
    if eff_mode == "sequential":
        return suggestion, [seq_maps[i] for i in range(len(axes))]
    return suggestion, sym_maps


def _resolve_plan_vectors(
    plan: SteerPlan,
    *,
    dial_bank: Optional[DialBank] = None,
    stance_bank: Optional[StanceBank] = None,
    bus: Optional[StateBus] = None,
    port: Optional[Union[str, ModelPort]] = None,
    default_layers: Sequence[int] = (0,),
) -> Tuple[Optional[ModelPort], Optional[DialBank], List[Tuple[AxisSpec, Dict[int, np.ndarray]]], Dict[int, np.ndarray], bool]:
    active_port: Optional[ModelPort] = None
    if isinstance(port, ModelPort):
        active_port = port
    elif isinstance(port, str) and bus is not None:
        active_port = bus.ports[port]

    eff_dials = dial_bank if dial_bank is not None else (bus.dials if bus is not None else None)
    dial_pin_names = [p.name for p in plan.pins if p.name is not None and eff_dials is not None and p.name in eff_dials.names]

    extra_prot_global: List[np.ndarray] = []
    extra_prot_by_layer: Dict[int, List[np.ndarray]] = {}
    if isinstance(plan.protect_basis, Mapping):
        for l, b in plan.protect_basis.items():
            if np.asarray(b).size > 0:
                extra_prot_by_layer.setdefault(int(l), []).append(np.atleast_2d(np.asarray(b, dtype=np.float64)))
    elif plan.protect_basis is not None and np.asarray(plan.protect_basis).size > 0:
        extra_prot_global.append(np.atleast_2d(np.asarray(plan.protect_basis, dtype=np.float64)))

    has_pins = bool(plan.pins)
    for p in plan.pins:
        if isinstance(p.subspace, Mapping):
            for l, sub in p.subspace.items():
                if np.asarray(sub).size > 0:
                    extra_prot_by_layer.setdefault(int(l), []).append(np.atleast_2d(np.asarray(sub, dtype=np.float64)))
        elif p.subspace is not None and np.asarray(p.subspace).size > 0:
            extra_prot_global.append(np.atleast_2d(np.asarray(p.subspace, dtype=np.float64)))
        if p.stats is not None:
            for l, st in p.stats.items():
                extra_prot_by_layer.setdefault(int(l), []).append(unit_vec(st.whole_dir)[None, :])
        if p.direction is not None and not p.clamp_corridor and p.slow_decay is None:
            extra_prot_global.append(unit_vec(p.direction)[None, :])

    def _resolve_axis_layer_vecs(ax: AxisSpec) -> Dict[int, np.ndarray]:
        if ax.stats is not None:
            ls_use = [int(l) for l in ax.layers] if ax.layers is not None else [int(l) for l in ax.stats.keys()]
            out_s: Dict[int, np.ndarray] = {}
            for l in ls_use:
                if l in ax.stats:
                    st = ax.stats[l]
                    d_v = st.null_dir * float(st.null_size) if ax.space == "null" else st.whole_dir * float(st.whole_size)
                    out_s[l] = np.asarray(d_v, dtype=np.float64).reshape(-1)
            return out_s
        ls = [int(l) for l in (ax.layers if ax.layers is not None else default_layers)]
        if isinstance(ax.vector, Mapping):
            return {int(l): np.asarray(v, dtype=np.float64).reshape(-1) for l, v in ax.vector.items()}
        if ax.vector is not None:
            v_raw = np.asarray(ax.vector, dtype=np.float64).reshape(-1)
            if active_port is not None and len(v_raw) == active_port.k_bus and active_port.obs_dim != active_port.k_bus:
                cb = bus.content_basis if bus is not None else None
                v_model = active_port.decode_delta(v_raw, use_nullspace=True, protect_content_basis=cb)
                return {l: v_model.copy() for l in ls}
            return {l: v_raw.copy() for l in ls}
        if ax.name is not None:
            if eff_dials is not None and ax.name in eff_dials.names:
                du = eff_dials.direction(ax.name, mode=ax.dial_mode, unit="sd")
                if dial_pin_names:
                    du = eff_dials.decouple(du, [nm for nm in dial_pin_names if nm != ax.name])
                if active_port is not None and eff_dials.dim == active_port.k_bus and active_port.obs_dim != active_port.k_bus:
                    cb = bus.content_basis if bus is not None else None
                    v_model = active_port.decode_delta(du, use_nullspace=True, protect_content_basis=cb)
                    return {l: v_model.copy() for l in ls}
                return {l: du.copy() for l in ls}
            if stance_bank is not None and ax.name in stance_bank.stances:
                ds = stance_bank.direction(ax.name, normalized=False)
                if active_port is not None and stance_bank.dim == active_port.k_bus and active_port.obs_dim != active_port.k_bus:
                    cb = bus.content_basis if bus is not None else None
                    v_model = active_port.decode_delta(ds, use_nullspace=True, protect_content_basis=cb)
                    return {l: v_model.copy() for l in ls}
                return {l: ds.copy() for l in ls}
        raise KeyError(f"Could not resolve `AxisSpec(name={ax.name!r})`.")

    active_axes = [ax for ax in plan.axes if ax.schedule is not None or abs(float(ax.strength)) > 1e-8]
    raw_pairs = [(ax, _resolve_axis_layer_vecs(ax)) for ax in active_axes]
    steered_layers = {l for _, lmap in raw_pairs for l in lmap}

    prot_by_layer: Dict[int, np.ndarray] = {}
    for l in steered_layers | {int(x) for x in default_layers}:
        blocks = list(extra_prot_global) + extra_prot_by_layer.get(l, [])
        if blocks:
            prot_by_layer[l] = orthonormal_basis(np.vstack(blocks))

    return active_port, eff_dials, raw_pairs, prot_by_layer, has_pins


def suggest_ortho_mode(
    plan_or_axes: Union[SteerPlan, Sequence[AxisSpec]],
    pins: Sequence[PinSpec] = (),
    *,
    dial_bank: Optional[DialBank] = None,
    stance_bank: Optional[StanceBank] = None,
    bus: Optional[StateBus] = None,
    port: Optional[Union[str, ModelPort]] = None,
    default_layers: Sequence[int] = (0,),
) -> OrthoSuggestion:
    """Inspect pairwise cosines of `SteerPlan` (or `axes` + `pins`) and recommend `'none'`, `'sequential'`, or `'symmetric'`."""
    plan = plan_or_axes if isinstance(plan_or_axes, SteerPlan) else SteerPlan(axes=plan_or_axes, pins=pins)
    _, _, raw_pairs, prot_by_layer, has_pins = _resolve_plan_vectors(
        plan,
        dial_bank=dial_bank,
        stance_bank=stance_bank,
        bus=bus,
        port=port,
        default_layers=default_layers,
    )
    sug, _ = _compute_ortho_suggestion_and_vectors(
        [ax for ax, _ in raw_pairs],
        [lmap for _, lmap in raw_pairs],
        prot_by_layer,
        has_pins=has_pins,
        requested_mode="auto",
    )
    return sug


inspect_steer_plan = suggest_ortho_mode


def compile_steer_plan(
    plan: SteerPlan,
    *,
    dial_bank: Optional[DialBank] = None,
    stance_bank: Optional[StanceBank] = None,
    bus: Optional[StateBus] = None,
    port: Optional[Union[str, ModelPort]] = None,
    default_layers: Sequence[int] = (0,),
) -> CompiledSteerHook:
    """Compile a declarative `SteerPlan` into a fast `(step, layer, rows) -> rows` hook with automatic mixing."""
    active_port, eff_dials, raw_pairs, prot_by_layer, has_pins = _resolve_plan_vectors(
        plan,
        dial_bank=dial_bank,
        stance_bank=stance_bank,
        bus=bus,
        port=port,
        default_layers=default_layers,
    )
    ortho_sug, ortho_maps = _compute_ortho_suggestion_and_vectors(
        [ax for ax, _ in raw_pairs],
        [lmap for _, lmap in raw_pairs],
        prot_by_layer,
        has_pins=has_pins,
        requested_mode=plan.ortho_mode,
    )
    resolved_axes: List[Tuple[AxisSpec, Dict[int, np.ndarray]]] = [
        (raw_pairs[i][0], ortho_maps[i]) for i in range(len(raw_pairs))
    ]
    steered_layers = sorted({l for _, lmap in resolved_axes for l in lmap})
    rl = int(plan.read_layer) if plan.read_layer is not None else (steered_layers[-1] if steered_layers else int(default_layers[0]))

    corridor_pins: List[Tuple[str, np.ndarray, float, float, Optional[float]]] = []
    for idx_p, p in enumerate(plan.pins):
        if not p.clamp_corridor and p.slow_decay is None:
            continue
        p_vec: Optional[np.ndarray] = None
        p_step = 1.0
        if p.direction is not None:
            raw_d = np.asarray(p.direction, dtype=np.float64).reshape(-1)
            p_step = max(float(np.linalg.norm(raw_d)), 1e-6)
            p_vec = raw_d / p_step
        elif p.name is not None and stance_bank is not None and p.name in stance_bank.stances:
            p_vec = stance_bank.direction(p.name, normalized=True)
            p_step = float(stance_bank.step_norms[stance_bank.index(p.name)])
        elif p.name is not None and eff_dials is not None and p.name in eff_dials.names:
            d_raw = eff_dials.direction(p.name, mode="haufe", unit="sd")
            p_step = max(float(np.linalg.norm(d_raw)), 1e-6)
            p_vec = d_raw / p_step
        if p_vec is not None:
            corridor_pins.append((p.name or f"pin_{idx_p}", p_vec, p_step, float(p.band), p.slow_decay))

    history: Dict[int, Dict[str, float]] = {}
    ema_state: Dict[Tuple[int, str], float] = {}

    def _get_baseline(layer: int) -> Optional[np.ndarray]:
        if isinstance(plan.baseline, Mapping):
            return None if layer not in plan.baseline else np.asarray(plan.baseline[layer], dtype=np.float64)
        if plan.baseline is not None:
            return np.asarray(plan.baseline, dtype=np.float64)
        if active_port is not None:
            return active_port.mu
        return None

    def _get_guard(layer: int) -> Optional[StateGuard]:
        if isinstance(plan.guard, Mapping):
            return plan.guard.get(layer)
        return plan.guard

    def reset_fn() -> None:
        history.clear()
        ema_state.clear()

    def hook_fn(step: int, layer: int, rows: Any) -> Any:
        if step == 0:
            for k_ema in [k for k in list(ema_state.keys()) if k[0] == layer]:
                del ema_state[k_ema]

        base_l = _get_baseline(layer)
        out = rows

        # 1. Sum orthogonalized & layer-weighted displacements at `layer`
        dh_sum: Optional[np.ndarray] = None
        grp_floor = bool(plan.floor)
        grp_band = float(plan.band)
        for ax, lmap in resolved_axes:
            if layer not in lmap or step < int(ax.start):
                continue
            lw = float(ax.layer_weights.get(layer, 1.0)) if ax.layer_weights is not None else 1.0
            fm = _front_mult_step(step - int(ax.start)) if ax.front_load else 1.0
            mult = float(ax.strength) * lw * fm * (float(ax.schedule(step)) if ax.schedule is not None else 1.0)
            if abs(mult) <= 1e-9:
                continue
            vec = mult * lmap[layer]
            dh_sum = vec if dh_sum is None else (dh_sum + vec)
            grp_floor = grp_floor or (plan.floor if ax.floor is None else bool(ax.floor))
            grp_band = max(grp_band, float(ax.band))

        if dh_sum is not None:
            if layer in prot_by_layer and len(prot_by_layer[layer]) > 0:
                dh_sum = project_off(dh_sum, prot_by_layer[layer])
            out = apply_displacement(
                out,
                dh_sum,
                feedback_regime=plan.feedback_regime,
                norm_regime=plan.norm_regime,
                baseline=base_l,
                floor=grp_floor,
                band=grp_band,
                pull=plan.pull,
                sink_mult=plan.sink_mult,
            )

        # 2. Apply Corridor & SlowHold EMA pins
        if corridor_pins and layer in steered_layers:
            is_torch = hasattr(out, "detach")
            arr_np = out.detach().float().cpu().numpy().astype(np.float64) if is_torch else np.asarray(out, dtype=np.float64).copy()
            was_1d = arr_np.ndim == 1
            arr_2d = np.atleast_2d(arr_np)
            origin_proj_vec = np.zeros(arr_2d.shape[1]) if base_l is None else np.asarray(base_l, dtype=np.float64).reshape(-1)

            modified = False
            for pname, u_pin, step_sz, bnd, decay in corridor_pins:
                if len(u_pin) != arr_2d.shape[1]:
                    continue
                b0 = float(origin_proj_vec @ u_pin)
                rel = (arr_2d @ u_pin - b0) / step_sz
                if decay is not None:
                    key = (layer, pname)
                    cur_mean = float(np.mean(rel))
                    ema = cur_mean if key not in ema_state else (float(decay) * ema_state[key] + (1.0 - float(decay)) * cur_mean)
                    ema_state[key] = ema
                    if abs(ema) > bnd:
                        shift = (np.clip(ema, -bnd, bnd) - ema) * step_sz
                        arr_2d = arr_2d + shift * u_pin[None, :]
                        ema_state[key] = float(np.clip(ema, -bnd, bnd))
                        modified = True
                else:
                    clamped = np.clip(rel, -bnd, bnd)
                    if not np.allclose(clamped, rel):
                        arr_2d = arr_2d + ((clamped - rel) * step_sz)[:, None] * u_pin[None, :]
                        modified = True

            if modified:
                res_np = arr_2d[0] if was_1d else arr_2d
                if is_torch:
                    import torch

                    out = torch.as_tensor(res_np, dtype=out.dtype, device=out.device)
                else:
                    out = res_np

        # 3. Apply StateGuard if configured
        guard_l = _get_guard(layer)
        if guard_l is not None:
            if hasattr(out, "detach"):
                import torch

                clamped_np = guard_l.clamp(out.detach().float().cpu().numpy())
                out = torch.as_tensor(clamped_np, dtype=out.dtype, device=out.device)
            else:
                out = guard_l.clamp(out)

        # 4. Record requested live meter readings at `read_layer`
        if plan.read and layer == rl:
            arr_r = out.detach().float().cpu().numpy() if hasattr(out, "detach") else np.asarray(out, dtype=np.float64)
            row_last = arr_r[-1] if arr_r.ndim >= 2 else arr_r
            rec = history.setdefault(step, {})
            if active_port is not None and eff_dials is not None and eff_dials.dim == active_port.k_bus:
                s_now = active_port.encode(row_last, baseline=base_l)
                d_vals = eff_dials.read(eff_dials.global_mean + s_now)
                for m_nm in plan.read:
                    if m_nm in d_vals:
                        rec[m_nm] = round(float(d_vals[m_nm]), 5)
            elif eff_dials is not None and eff_dials.dim == len(row_last):
                d_vals = eff_dials.read(row_last, baseline=base_l)
                for m_nm in plan.read:
                    if m_nm in d_vals:
                        rec[m_nm] = round(float(d_vals[m_nm]), 5)
            if stance_bank is not None and stance_bank.dim == len(row_last):
                s_vals = stance_bank.read(row_last, baseline=base_l)
                for m_nm in plan.read:
                    if m_nm in s_vals and m_nm not in rec:
                        rec[m_nm] = round(float(s_vals[m_nm]), 5)

        return out

    active_ls = set(steered_layers) | ({rl} if plan.read else set())
    if isinstance(plan.guard, Mapping):
        active_ls |= {int(k) for k in plan.guard.keys()}
    elif plan.guard is not None:
        active_ls |= {int(x) for x in default_layers}

    return CompiledSteerHook(
        hook_fn,
        active_layers=sorted(active_ls),
        history=history,
        reset_fn=reset_fn,
        ortho_suggestion=ortho_sug,
    )


def compile_rms_sheet_hook(
    u_vec: Sequence[float] | np.ndarray,
    dirs: Union[np.ndarray, Mapping[int, np.ndarray]],
    *,
    mode: str = "curved",
    curved_layers: Optional[Sequence[int]] = None,
    tangent_layers: Optional[Sequence[int]] = None,
    max_gain: float = 0.24,
    sat_rate: float = 0.65,
    linear_gain: float = 0.30,
    ext_vec: Optional[Union[np.ndarray, Mapping[int, np.ndarray]]] = None,
    quad_gain: float = 0.0,
    protect_basis: Optional[Union[np.ndarray, Mapping[int, np.ndarray]]] = None,
    min_rms: float = 0.10,
    schedule: Optional[Callable[[int], float]] = None,
    start: int = 0,
    preserve_norm: bool = False,
) -> CompiledSteerHook:
    """Compile an activation-RMS-scaled curved trust-region sheet (`mode='curved'`) or straight tangent
    (`mode='linear_tangent'`) hook for DiT / causal decoder backbones (`Sana`, `MusicGen`, etc.).

    Supports both a shared `(d_axes, D)` matrix and per-layer `{layer: (d_axes, D_l)}` native direction maps
    (essential when steering final appearance blocks such as `Sana` `[26, 27]` whose directions rotate ~50°
    away from mid-stack block `14`), plus optional `schedule` (e.g. `late_step_schedule(steps)`) and
    `preserve_norm=True` spherical norm preservation.
    """
    if mode not in ("curved", "linear_tangent"):
        raise ValueError(f"Expected `mode` in ('curved', 'linear_tangent'), got {mode!r}.")

    u_arr = np.asarray(u_vec, dtype=np.float64).reshape(-1)
    is_layer_map = isinstance(dirs, Mapping)

    if is_layer_map:
        default_ls = tuple(sorted(int(k) for k in dirs.keys()))
    else:
        default_ls = (9, 12, 14, 17)

    eff_curved = default_ls if curved_layers is None else tuple(int(l) for l in curved_layers)
    act_layers = sorted(
        int(l)
        for l in (
            eff_curved
            if mode == "curved"
            else (tangent_layers if tangent_layers is not None else eff_curved)
        )
    )

    def _build_layer_vec(l_idx: int, d_raw: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        d_mat = np.asarray(d_raw, dtype=np.float64)
        if d_mat.ndim != 2 or d_mat.shape[0] != len(u_arr):
            raise ValueError(f"`dirs` shape {d_mat.shape} at layer {l_idx} incompatible with `u_vec` length {len(u_arr)}.")
        dv = u_arr @ d_mat
        if mode == "curved" and ext_vec is not None and abs(float(quad_gain)) > 1e-12:
            ev_l = ext_vec.get(l_idx) if isinstance(ext_vec, Mapping) else ext_vec
            if ev_l is not None:
                dv = dv + (float(quad_gain) * float(np.sum(u_arr ** 2))) * np.asarray(ev_l, dtype=np.float64).reshape(-1)
        if protect_basis is not None:
            pb_raw = protect_basis.get(l_idx) if isinstance(protect_basis, Mapping) else protect_basis
            if pb_raw is not None and np.asarray(pb_raw).size > 0:
                pb = orthonormal_basis(pb_raw)
                if len(pb) > 0:
                    dv = project_off(dv, pb)
        nrm_l = float(np.linalg.norm(dv))
        if nrm_l <= 1e-8:
            return None, 0.0
        if mode == "curved":
            sc_l = float(max_gain) * math.tanh(float(sat_rate) * nrm_l)
            return (dv / nrm_l).astype(np.float32), sc_l
        return dv.astype(np.float32), float(linear_gain)

    dir_by_layer: Dict[int, np.ndarray] = {}
    scale_by_layer: Dict[int, float] = {}
    if is_layer_map:
        for l in act_layers:
            if l in dirs:
                v_l, sc_l = _build_layer_vec(l, dirs[l])
                if v_l is not None:
                    dir_by_layer[l] = v_l
                    scale_by_layer[l] = sc_l
    else:
        v_shared, sc_shared = _build_layer_vec(-1, dirs)
        if v_shared is not None:
            for l in act_layers:
                dir_by_layer[l] = v_shared
                scale_by_layer[l] = sc_shared

    eff_active = sorted(dir_by_layer.keys())
    act_set = set(eff_active)
    if not eff_active:
        return CompiledSteerHook(
            lambda _s, _l, rows: rows,
            active_layers=[],
            history={},
            reset_fn=lambda: None,
        )

    tensor_cache: Dict[Tuple[int, Any, Any], Any] = {}
    history: Dict[int, Dict[str, float]] = {}
    start_step = int(start)
    use_preserve = bool(preserve_norm)

    def _hook(step: int, layer: int, rows: Any) -> Any:
        il = int(layer)
        istep = int(step)
        if il not in act_set or istep < start_step:
            return rows
        s_mult = float(schedule(istep)) if schedule is not None else 1.0
        eff_scale = scale_by_layer[il] * s_mult
        if abs(eff_scale) <= 1e-9:
            return rows

        if hasattr(rows, "pow"):
            key = (il, rows.device, rows.dtype)
            dv_t = tensor_cache.get(key)
            if dv_t is None:
                import torch

                dv_t = torch.as_tensor(dir_by_layer[il], device=rows.device, dtype=rows.dtype)[None, :]
                tensor_cache[key] = dv_t
            rf = rows.float()
            rms = rf.pow(2).mean().sqrt().clamp(min=float(min_rms))
            history.setdefault(istep, {})[f"rms_L{il}"] = round(float(rms.item()), 4)
            moved = rf + (eff_scale * rms) * dv_t.float()
            if use_preserve:
                moved = moved * (rf.norm(dim=-1, keepdim=True) / moved.norm(dim=-1, keepdim=True).clamp(min=1e-8))
            return moved.to(rows.dtype)

        arr = np.asarray(rows, dtype=np.float64)
        rms_np = max(math.sqrt(float(np.mean(arr * arr))), float(min_rms))
        history.setdefault(istep, {})[f"rms_L{il}"] = round(rms_np, 4)
        moved_np = arr + (eff_scale * rms_np) * dir_by_layer[il][None, :].astype(np.float64)
        if use_preserve:
            n_orig = np.linalg.norm(arr, axis=-1, keepdims=True)
            n_new = np.maximum(np.linalg.norm(moved_np, axis=-1, keepdims=True), 1e-8)
            moved_np = moved_np * (n_orig / n_new)
        return moved_np

    return CompiledSteerHook(
        _hook,
        active_layers=eff_active,
        history=history,
        reset_fn=history.clear,
    )
