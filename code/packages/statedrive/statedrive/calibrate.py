"""Automatic Layer Selection, Pullback Sensitivity, & Closed-Loop TTS Calibration (`statedrive.calibrate`).

Replaces manual layer guessing (`round(0.68 * n_layers)`) and arbitrary gain tuning with measured geometry:
  1. **TTS Layer Selection & Profile Calibration (`TTSProfile`, `frame_synchronous_layers`, `select_tts_layers`)**:
     - Drops phoneme/text encoder blocks whose sequence lengths differ from output acoustic frames,
     - Sets `read_layer` downstream of steered layers,
     - Scores candidate blocks by `cos(null_dir, whole_dir)^2 * null_snr * downstream_read_coherence`.
  2. **Transformer / LLM Pullback Sensitivity (`vjps`, `relative_sensitivity`, `fit_jacobian_weights`, `fit_pullback_dirs`)**:
     - Computes exact Vector-Jacobian Products `J^T v` of `read_layer` with respect to candidate layers (cutting
       autograd below `min(candidate_layers)`),
     - Ranks layers by dimensionless `relative_sensitivity = ||J^T v|| * ||h_l|| / ||h_read||` and returns
       normalized `layer_weights` (`mean == 1.0`).
  3. **Per-Layer `LayerStats`, `TrustRegion`, `PromptGate`, & Bundle Serialization (`load_stats`, `save_stats`, `rebase_stats`)**:
     - Compatible with `.npz` stats bundles (`cleangrid_pocket/bundles_commercial/*_stats.npz`) and `.pkl` presets.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
import io
import json
import math
from pathlib import Path
import pickle
from typing import Any, BinaryIO, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .linalg import SubspaceOT, dynamics_nullspace, fit_subspace_ot, project_off
from .torch_hooks import find_transformer_layers


def front_mult(step: int, head: float = 1.50, tail: float = 0.72, tau: float = 12.5) -> float:
    """Exponential front-loaded schedule: high at step 0 to overcome neutral KV prefix, easing to `tail`."""
    return float(tail + (head - tail) * math.exp(-max(int(step), 0) / float(tau)))


@dataclass
class PromptGate:
    """1-D prompt-last linear gate returning `sigmoid(scale * (h @ dir - thresh))` in `[0, 1]`."""

    layer: int
    dir: np.ndarray
    thresh: float
    scale: float = 2.0


@dataclass
class TrustRegion:
    """One-class Mahalanobis ellipsoid + orthogonal residual-norm guardrail fitted on natural states."""

    m0: np.ndarray
    V: np.ndarray
    sigma: np.ndarray
    r_max: float
    resid_max: float

    def clamp_numpy(self, rows: np.ndarray, strength: float = 1.0) -> np.ndarray:
        arr = np.asarray(rows, dtype=np.float64)
        was_1d = arr.ndim == 1
        rf = np.atleast_2d(arr)
        c = rf - self.m0[None, :]
        z = c @ self.V.T
        c_perp = c - z @ self.V
        u = z / np.maximum(self.sigma[None, :], 1e-12)
        u_norm = np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        p_norm = np.maximum(np.linalg.norm(c_perp, axis=-1, keepdims=True), 1e-12)
        inside = (u_norm <= self.r_max) & (p_norm <= self.resid_max)
        if np.all(inside):
            return arr.copy()
        s = float(strength)
        u_scale = (1.0 - s) + s * np.minimum(self.r_max / u_norm, 1.0)
        p_scale = (1.0 - s) + s * np.minimum(self.resid_max / p_norm, 1.0)
        rebuilt = self.m0[None, :] + ((u * u_scale) * self.sigma[None, :]) @ self.V + c_perp * p_scale
        out = np.where(inside, rf, rebuilt)
        return out[0] if was_1d else out

    def to(self, ref: Any) -> "TorchTrustRegion":
        import torch

        t_fn = lambda a: torch.as_tensor(a, dtype=ref.dtype, device=ref.device)
        return TorchTrustRegion(
            m0=t_fn(self.m0),
            V=t_fn(self.V),
            sigma=t_fn(self.sigma),
            r_max=float(self.r_max),
            resid_max=float(self.resid_max),
        )


@dataclass
class TorchTrustRegion:
    """Device-resident PyTorch mirror of `TrustRegion` for per-step hidden-state clamping."""

    m0: Any
    V: Any
    sigma: Any
    r_max: float
    resid_max: float

    def clamp(self, rows: Any, strength: float = 1.0) -> Any:
        import torch

        wd = torch.float64 if rows.dtype == torch.float64 else torch.float32
        rf = rows.to(wd)
        m0 = self.m0.to(device=rf.device, dtype=wd)
        V = self.V.to(device=rf.device, dtype=wd)
        sigma = self.sigma.to(device=rf.device, dtype=wd)
        c = rf - m0
        z = c @ V.T
        c_perp = c - z @ V
        u = z / sigma.clamp(min=1e-12)
        u_norm = u.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        p_norm = c_perp.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        inside = (u_norm <= self.r_max) & (p_norm <= self.resid_max)
        if bool(inside.all()):
            return rows
        s = float(strength)
        u_scale = (1.0 - s) + s * (self.r_max / u_norm).clamp(max=1.0)
        p_scale = (1.0 - s) + s * (self.resid_max / p_norm).clamp(max=1.0)
        rebuilt = m0 + ((u * u_scale) * sigma) @ V + c_perp * p_scale
        return torch.where(inside, rows, rebuilt.to(rows.dtype))


def fit_trust_region(X0: np.ndarray, k: int = 16, q: float = 0.98, reg: float = 1e-4) -> TrustRegion:
    X0 = np.asarray(X0, dtype=np.float64)
    m0 = X0.mean(0)
    C = X0 - m0
    _, sv, vt = np.linalg.svd(C, full_matrices=False)
    k_eff = min(int(k), max(len(sv) - 1, 1))
    V = vt[:k_eff]
    sigma = np.sqrt(np.maximum(sv[:k_eff] ** 2 / max(len(X0) - 1, 1), reg))
    z = C @ V.T
    u_norms = np.linalg.norm(z / sigma, axis=1)
    c_perp = C - z @ V
    p_norms = np.linalg.norm(c_perp, axis=1)
    return TrustRegion(
        m0=m0,
        V=V,
        sigma=sigma,
        r_max=max(float(np.quantile(u_norms, q)), 1e-6),
        resid_max=max(float(np.quantile(p_norms, q)), 1e-6),
    )


@dataclass
class LayerStats:
    """1-D whole, dynamics-nullspace, and Bures-Wasserstein `SubspaceOT` stats at one layer."""

    whole_dir: np.ndarray
    whole_size: float
    whole_base: float
    null_dir: np.ndarray
    null_size: float
    null_base: float
    ot: SubspaceOT
    ot_null: SubspaceOT
    mean0: Optional[np.ndarray] = None
    dyn_basis: Optional[np.ndarray] = None


def stats_from_direction(
    direction: np.ndarray,
    mean0: np.ndarray,
    size: Optional[float] = None,
    dyn_basis: Optional[np.ndarray] = None,
) -> LayerStats:
    d = np.asarray(direction, dtype=np.float64)
    m0 = np.asarray(mean0, dtype=np.float64)
    norm = float(np.linalg.norm(d))
    if norm < 1e-12:
        raise ValueError("direction has zero length")
    sz = norm if size is None else float(size)
    w = d / norm
    n, n_size = w, sz
    if dyn_basis is not None and len(dyn_basis) > 0:
        dn = project_off(w, dyn_basis)
        kept = float(np.linalg.norm(dn))
        if kept > 1e-6:
            n, n_size = dn / kept, sz * kept

    def _shift(u: np.ndarray, s_val: float) -> SubspaceOT:
        b = float(m0 @ u)
        return SubspaceOT(
            U=u[None, :],
            mu0=np.array([b]),
            mu1=np.array([b + s_val]),
            A_map=np.ones((1, 1)),
            size=s_val,
            A_perp=np.empty((0, 0)),
        )

    return LayerStats(
        whole_dir=w,
        whole_size=sz,
        whole_base=float(m0 @ w),
        null_dir=n,
        null_size=n_size,
        null_base=float(m0 @ n),
        ot=_shift(w, sz),
        ot_null=_shift(n, n_size),
        mean0=m0,
        dyn_basis=dyn_basis,
    )


def build_layer_stats(
    X0: np.ndarray,
    X1: np.ndarray,
    trajs: Sequence[np.ndarray],
    *,
    k_dyn: int = 16,
    k_ot: int = 16,
    reg: float = 1e-3,
    ot_shrink: float = 0.50,
    dyn_basis: Optional[np.ndarray] = None,
) -> LayerStats:
    X0 = np.asarray(X0, dtype=np.float64)
    X1 = np.asarray(X1, dtype=np.float64)
    m0, m1 = X0.mean(0), X1.mean(0)
    diff = m1 - m0
    whole_size = float(np.linalg.norm(diff))
    whole_dir = diff / max(whole_size, 1e-12)
    whole_base = float(m0 @ whole_dir)

    basis = dynamics_nullspace(trajs, k=k_dyn) if dyn_basis is None else np.asarray(dyn_basis, dtype=np.float64)
    if int(k_ot) <= 0:
        return stats_from_direction(diff, m0, size=whole_size, dyn_basis=basis)
    diff_n = project_off(diff, basis) if len(basis) > 0 else diff
    null_size = float(np.linalg.norm(diff_n))
    null_dir = diff_n / max(null_size, 1e-12)
    null_base = float(m0 @ null_dir)

    ot = fit_subspace_ot(X0, X1, k=k_ot, reg=reg, shrink=ot_shrink)
    ot_null = fit_subspace_ot(X0, X1, k=k_ot, reg=reg, null_basis=basis, shrink=ot_shrink)
    return LayerStats(
        whole_dir=whole_dir,
        whole_size=whole_size,
        whole_base=whole_base,
        null_dir=null_dir,
        null_size=null_size,
        null_base=null_base,
        ot=ot,
        ot_null=ot_null,
        mean0=m0,
        dyn_basis=basis,
    )


def rebase_stats(stats: Mapping[int, LayerStats], baseline: Mapping[int, np.ndarray]) -> Dict[int, LayerStats]:
    """Re-anchor `LayerStats` zero onto a speaking voice or prompt's unsteered per-layer `baseline`."""
    out: Dict[int, LayerStats] = {}
    for l, st in stats.items():
        m = baseline.get(int(l))
        if m is None:
            out[int(l)] = st
            continue
        m_arr = np.asarray(m, dtype=np.float64)
        mu0_w = m_arr @ st.ot.U.T
        mu0_n = m_arr @ st.ot_null.U.T
        out[int(l)] = replace(
            st,
            mean0=m_arr,
            whole_base=float(m_arr @ st.whole_dir),
            null_base=float(m_arr @ st.null_dir),
            ot=replace(st.ot, mu0=mu0_w, mu1=mu0_w + (st.ot.mu1 - st.ot.mu0)),
            ot_null=replace(st.ot_null, mu0=mu0_n, mu1=mu0_n + (st.ot_null.mu1 - st.ot_null.mu0)),
        )
    return out


def _pack_ot(prefix: str, ot: SubspaceOT, buf: Dict[str, np.ndarray]) -> None:
    buf[f"{prefix}_U"] = np.asarray(ot.U)
    buf[f"{prefix}_mu0"] = np.asarray(ot.mu0)
    buf[f"{prefix}_mu1"] = np.asarray(ot.mu1)
    buf[f"{prefix}_A"] = np.asarray(ot.A)
    buf[f"{prefix}_A_perp"] = np.asarray(ot.A_perp)
    buf[f"{prefix}_size"] = np.array(float(ot.size), dtype=np.float64)


def _unpack_ot(prefix: str, data: Any) -> SubspaceOT:
    return SubspaceOT(
        U=data[f"{prefix}_U"],
        mu0=data[f"{prefix}_mu0"],
        mu1=data[f"{prefix}_mu1"],
        A_map=data[f"{prefix}_A"],
        size=float(data[f"{prefix}_size"]),
        A_perp=data[f"{prefix}_A_perp"],
    )


def save_stats(
    path: Union[str, Path],
    stats: Mapping[int, LayerStats],
    gate: Optional[PromptGate] = None,
    layer_weights: Optional[Mapping[int, float]] = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    layers = sorted(int(l) for l in stats)
    buf: Dict[str, np.ndarray] = {"layers": np.array(layers, dtype=np.int64)}
    for l in layers:
        st = stats[l]
        pre = f"l{l}"
        buf[f"{pre}_whole_dir"] = np.asarray(st.whole_dir)
        buf[f"{pre}_whole_size"] = np.array(float(st.whole_size), dtype=np.float64)
        buf[f"{pre}_whole_base"] = np.array(float(st.whole_base), dtype=np.float64)
        buf[f"{pre}_null_dir"] = np.asarray(st.null_dir)
        buf[f"{pre}_null_size"] = np.array(float(st.null_size), dtype=np.float64)
        buf[f"{pre}_null_base"] = np.array(float(st.null_base), dtype=np.float64)
        _pack_ot(f"{pre}_ot", st.ot, buf)
        _pack_ot(f"{pre}_ot_null", st.ot_null, buf)
        if st.mean0 is not None:
            buf[f"{pre}_mean0"] = np.asarray(st.mean0)
        if st.dyn_basis is not None:
            buf[f"{pre}_dyn_basis"] = np.asarray(st.dyn_basis)
    if gate is not None:
        buf["gate_layer"] = np.array(int(gate.layer), dtype=np.int64)
        buf["gate_dir"] = np.asarray(gate.dir)
        buf["gate_thresh"] = np.array(float(gate.thresh), dtype=np.float64)
        buf["gate_scale"] = np.array(float(gate.scale), dtype=np.float64)
    if layer_weights:
        lw_layers = sorted(int(l) for l in layer_weights)
        buf["lw_layers"] = np.array(lw_layers, dtype=np.int64)
        buf["lw_values"] = np.array([float(layer_weights[l]) for l in lw_layers], dtype=np.float64)
    np.savez_compressed(p, **buf)
    return p


def load_stats(path: Union[str, Path]) -> Tuple[Dict[int, LayerStats], Optional[PromptGate], Optional[Dict[int, float]]]:
    with np.load(Path(path), allow_pickle=False) as data:
        stats: Dict[int, LayerStats] = {}
        for l in [int(x) for x in data["layers"]]:
            pre = f"l{l}"
            stats[l] = LayerStats(
                whole_dir=data[f"{pre}_whole_dir"],
                whole_size=float(data[f"{pre}_whole_size"]),
                whole_base=float(data[f"{pre}_whole_base"]),
                null_dir=data[f"{pre}_null_dir"],
                null_size=float(data[f"{pre}_null_size"]),
                null_base=float(data[f"{pre}_null_base"]),
                ot=_unpack_ot(f"{pre}_ot", data),
                ot_null=_unpack_ot(f"{pre}_ot_null", data),
                mean0=data[f"{pre}_mean0"] if f"{pre}_mean0" in data else None,
                dyn_basis=data[f"{pre}_dyn_basis"] if f"{pre}_dyn_basis" in data else None,
            )
        gate = (
            PromptGate(
                layer=int(data["gate_layer"]),
                dir=data["gate_dir"],
                thresh=float(data["gate_thresh"]),
                scale=float(data["gate_scale"]),
            )
            if "gate_layer" in data
            else None
        )
        layer_weights = (
            {int(l): float(v) for l, v in zip(data["lw_layers"], data["lw_values"])}
            if "lw_layers" in data
            else None
        )
    return stats, gate, layer_weights


# ---------------------------------------------------------------------------
# 2. Automatic TTS Layer Selection & TTSProfile
# ---------------------------------------------------------------------------

DEFAULT_CALIBRATION_TEXTS: Tuple[str, ...] = (
    "The package was delivered to the front desk this morning.",
    "We should probably leave a little earlier tomorrow.",
    "I left the keys on the kitchen table beside the window.",
    "The train arrived right on schedule despite the rain.",
    "Let me know once you have finished reading the report.",
    "There is a small bakery just around the corner.",
    "She opened the letter and read it twice before answering.",
    "Everything looks ready for the meeting this afternoon.",
)


@dataclass
class TTSProfile:
    """Measured steering profile for a TTS backbone (layers, closed-loop regime, gain, & tail decay)."""

    steer_layers: List[int]
    read_layer: int
    end_layers: List[int]
    sheet_read_layer: int
    scale_layers: List[int]
    fps: float = 12.5
    settle: int = 6
    one_shot: bool = False
    strength_scale: float = 1.0
    open_loop: Optional[float] = None
    tail_share: float = 1.0
    tail_tau: float = 14.0
    preserve_norm: bool = False
    max_radius: Optional[float] = None
    onset_ramp_steps: int = 0
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def read_reduce(self) -> str:
        return "mean" if self.one_shot else "last"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TTSProfile":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "TTSProfile":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def apply(self, adapter: Any) -> Any:
        return replace(adapter, strength_scale=float(self.strength_scale))


def frame_synchronous_layers(trajs: Mapping[int, Sequence[np.ndarray]]) -> List[int]:
    """Return layers whose sequence lengths match output acoustic frames (drops phoneme/text encoders)."""
    all_l = sorted(int(l) for l in trajs.keys())
    if not all_l:
        return []
    ref_l = all_l[-1]
    ref_lens = [int(len(a)) for a in trajs[ref_l]]
    if not ref_lens or all(n == 0 for n in ref_lens):
        return all_l
    kept = [l for l in all_l if [int(len(a)) for a in trajs[l]] == ref_lens]
    return kept or all_l


def select_tts_layers(
    n_layers: int,
    trajs: Optional[Mapping[int, Sequence[np.ndarray]]] = None,
    stats: Optional[Mapping[int, Any]] = None,
    *,
    one_shot: bool = False,
    settle: int = 6,
    max_steer_layers: Optional[int] = None,
) -> Tuple[List[int], int, List[int], int, Dict[str, Any]]:
    """Choose `(steer_layers, read_layer, end_layers, sheet_read_layer, diagnostics)` from measured geometry.

    1. Drops text/phoneme encoder blocks whose row counts differ from output acoustic frames.
    2. Sets `read_layer` to the final frame block (strictly downstream of steered blocks).
    3. Scores candidate blocks by `cos(null_dir, whole_dir)^2 * null_snr * downstream_read_coherence`.
    """
    frame_layers = frame_synchronous_layers(trajs) if trajs else list(range(int(n_layers)))
    excluded_encoder = sorted(set(range(int(n_layers))) - set(frame_layers))
    read_layer = int(frame_layers[-1])
    cands = [int(l) for l in frame_layers if int(l) < read_layer]
    if not cands:
        return [read_layer], read_layer, ([] if one_shot else [read_layer]), read_layer, {"excluded_encoder_layers": excluded_encoder}

    if one_shot and max_steer_layers is None and len(cands) <= 8:
        if stats:
            good = [l for l in cands if l in stats and float(np.dot(stats[l].null_dir, stats[l].whole_dir)) > 0.1]
            steer = good or cands
        else:
            steer = list(cands)
        return steer, read_layer, [], steer[0], {"excluded_encoder_layers": excluded_encoder, "mode": "one_shot_stack"}

    min_idx = max(1, int(0.20 * len(frame_layers))) if (not one_shot and len(frame_layers) >= 6) else 0
    pool = [l for i, l in enumerate(frame_layers) if i >= min_idx and l < read_layer] or list(cands)
    k = min(len(pool), int(max_steer_layers or (2 if len(frame_layers) <= 10 else 4)))
    trim = 0 if one_shot else max(int(settle), 0)

    scores: Dict[int, float] = {}
    aligns: Dict[int, float] = {}
    snrs: Dict[int, float] = {}
    corrs: Dict[int, float] = {}
    if stats:
        read_proj: Optional[np.ndarray] = None
        if trajs and read_layer in trajs and read_layer in stats:
            r_parts = [a[trim:] if len(a) > trim + 1 else a for a in trajs[read_layer] if len(a) > 0]
            if r_parts:
                r_cat = np.concatenate(r_parts, axis=0).astype(np.float64)
                read_proj = (r_cat - r_cat.mean(axis=0)) @ stats[read_layer].whole_dir

        for l in pool:
            if l not in stats:
                continue
            st = stats[l]
            align = max(0.0, float(np.dot(st.null_dir, st.whole_dir)))
            aligns[l] = round(align, 4)
            if trajs and l in trajs:
                parts = [a[trim:] if len(a) > trim + 1 else a for a in trajs[l] if len(a) > 0]
                cat = np.concatenate(parts, axis=0).astype(np.float64) if parts else None
            else:
                cat = None
            if cat is not None and len(cat) > 1:
                centered = cat - cat.mean(axis=0)
                p = centered @ st.null_dir
                rms_dev = max(float(np.sqrt(np.mean(np.sum(centered * centered, axis=-1)))), 1e-6)
                snr = float(st.null_size) / rms_dev
                if read_proj is not None and len(p) == len(read_proj):
                    denom = float(np.linalg.norm(p) * np.linalg.norm(read_proj))
                    c = max(0.0, abs(float(np.dot(p, read_proj)) / denom)) if denom > 1e-12 else 0.5
                else:
                    c = 0.5
            else:
                norm_m0 = float(np.linalg.norm(st.mean0)) if getattr(st, "mean0", None) is not None else 1.0
                snr = float(st.null_size) / max(norm_m0, 1e-6)
                c = 0.5
            snrs[l] = round(snr, 4)
            corrs[l] = round(c, 4)
            scores[l] = (align ** 2) * snr * (0.25 + 0.75 * c)

    if scores and max(scores.values()) > 0:
        peak = max(scores.values())
        viable = [l for l in pool if scores.get(l, 0.0) >= 0.20 * peak]
        if len(viable) < min(2, len(pool)):
            viable = sorted(scores, key=scores.get, reverse=True)[: min(2, len(pool))]
        ranked = sorted(viable, key=lambda l: scores.get(l, 0.0), reverse=True)[:k]
        steer = sorted(ranked)
    else:
        lo = max(1, int(round(0.35 * len(frame_layers))))
        hi = max(lo, len(frame_layers) - 2)
        idxs = sorted({int(round(x)) for x in np.linspace(lo, hi, num=k)})
        steer = [frame_layers[min(i, len(frame_layers) - 2)] for i in idxs]

    end_layers = [] if one_shot else [int(l) for l in frame_layers[-min(3, len(frame_layers)) :]]
    diag = {
        "excluded_encoder_layers": excluded_encoder,
        "layer_scores": {int(l): round(float(v), 4) for l, v in scores.items()},
        "null_whole_cos": aligns,
        "null_snr": snrs,
        "read_coherence": corrs,
    }
    return steer, read_layer, end_layers, steer[0], diag


select_steer_layers = select_tts_layers


def estimate_retention(trajs: Sequence[np.ndarray], direction: np.ndarray, lag: int = 6) -> float:
    """Estimate per-direction temporal retention `lambda_d` in `[0.10, 0.90]` from dry lag-`lag` autocorrelation."""
    nd = np.asarray(direction, dtype=np.float64).reshape(-1)
    nd = nd / max(float(np.linalg.norm(nd)), 1e-12)
    a_parts, b_parts = [], []
    for arr in trajs:
        if len(arr) > lag + 2:
            p = np.asarray(arr, dtype=np.float64) @ nd
            a_parts.append(p[:-lag])
            b_parts.append(p[lag:])
    if not a_parts:
        return 0.5
    a = np.concatenate(a_parts)
    b = np.concatenate(b_parts)
    a, b = a - a.mean(), b - b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    r = float(np.dot(a, b) / denom) if denom > 1e-12 else 0.0
    return float(min(max(2.0 * r, 0.10), 0.90))


# ---------------------------------------------------------------------------
# 3. Pullback VJP Sensitivity & Automatic Transformer Layer Weights
# ---------------------------------------------------------------------------


def relative_sensitivity(grad_norm: float, h_norm: float, read_norm: float) -> float:
    """Dimensionless pullback sensitivity: fractional read-layer change per fractional nudge at layer `l`."""
    return float(grad_norm) * float(h_norm) / max(float(read_norm), 1e-12)


@contextmanager
def _layer_hooks(layers_seq: Sequence[Any], fns: Mapping[int, Callable[[Any], Any]]):
    def _wrap(fn: Callable[[Any], Any]):
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            new = fn(h)
            if new is None:
                return None
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new

        return _hook

    handles = [layers_seq[int(l)].register_forward_hook(_wrap(fn)) for l, fn in fns.items()]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def vjps(
    model_or_runner: Any,
    ids: Sequence[int],
    start: int,
    layers: Sequence[int],
    read_layer: int,
    probes: Any,
) -> Tuple[Dict[int, Any], Dict[int, Any], Any]:
    """Vector-Jacobian products of the last-position state at `read_layer` with respect to `layers`."""
    import torch

    if hasattr(model_or_runner, "model") and hasattr(model_or_runner, "layers"):
        model = model_or_runner.model
        layer_mods = model_or_runner.layers
        dev = getattr(model_or_runner, "dev", next(model.parameters()).device)
    else:
        model = model_or_runner
        layer_mods = find_transformer_layers(model)
        dev = next(model.parameters()).device

    ls = sorted(int(l) for l in layers)
    rl = int(read_layer)
    if not ls or ls[-1] >= rl:
        raise ValueError("all layers must lie strictly below read_layer")
    lo = ls[0]
    acts: Dict[int, torch.Tensor] = {}

    def _keep(l_idx: int):
        def _fn(h: torch.Tensor):
            if l_idx == lo:
                h = h.detach().requires_grad_(True)
                acts[l_idx] = h
                return h
            acts[l_idx] = h
            return None

        return _fn

    x = torch.as_tensor([list(ids)], device=dev, dtype=torch.long)
    emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    had_emb_grad = bool(emb.weight.requires_grad) if (emb is not None and hasattr(emb, "weight")) else False
    if emb is not None and hasattr(emb, "weight") and not had_emb_grad:
        emb.weight.requires_grad_(True)
    try:
        with torch.enable_grad(), _layer_hooks(layer_mods, {l: _keep(l) for l in ls + [rl]}):
            model(input_ids=x, use_cache=False)
            y = acts[rl][0, -1].float()
            V = torch.as_tensor(probes, dtype=torch.float32, device=y.device)
            if V.ndim == 1:
                V = V[None, :]
            ins = [acts[l] for l in ls]
            rows = {l: [] for l in ls}
            for i in range(V.shape[0]):
                gs = torch.autograd.grad(y @ V[i], ins, retain_graph=(i + 1 < V.shape[0]))
                for l, g in zip(ls, gs):
                    rows[l].append(g[0, start:].float().cpu())
    finally:
        if emb is not None and hasattr(emb, "weight") and not had_emb_grad:
            emb.weight.requires_grad_(False)
            emb.weight.grad = None

    G = {l: torch.stack(rows[l], 0) for l in ls}
    H = {l: acts[l][0, start:].detach().float().cpu() for l in ls}
    return G, H, y.detach().cpu()


def _tokenize_pair(model_or_runner: Any, tokenizer: Any, prompt: str, reply: str) -> Tuple[List[int], List[int]]:
    if hasattr(model_or_runner, "tokenize") and hasattr(model_or_runner, "chat_text"):
        pids = list(model_or_runner.tokenize(model_or_runner.chat_text(prompt)))
        rids = list(model_or_runner.tokenize(reply))
        return pids, rids
    if tokenizer is None:
        raise ValueError("tokenizer is required when passing a raw HuggingFace model")
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        p_txt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    else:
        p_txt = f"Prompt: {prompt}\nResponse: "
    pids = list(tokenizer.encode(p_txt, add_special_tokens=True))
    rids = list(tokenizer.encode(reply, add_special_tokens=False))
    return pids, rids


def fit_jacobian_weights(
    model_or_runner: Any,
    pairs: Sequence[Tuple[str, str]],
    candidate_layers: Sequence[int],
    read_layer: int,
    read_dir: np.ndarray,
    *,
    tokenizer: Any = None,
    top_k: int = 4,
    mode: str = "relative",
    stats: Optional[Mapping[int, LayerStats]] = None,
    offset: Optional[int] = None,
) -> Dict[int, float]:
    """Rank `candidate_layers` by pullback sensitivity (`relative`, `raw`, or `eff`) and return `top_k` normalized weights."""
    import torch

    if mode not in ("relative", "raw", "eff"):
        raise ValueError(f"unknown sensitivity mode: {mode}")
    cand = sorted(int(l) for l in candidate_layers if int(l) < int(read_layer))
    d_read = torch.as_tensor(read_dir, dtype=torch.float32).reshape(-1)
    d_read = d_read / d_read.norm().clamp(min=1e-12)

    g_sum: Dict[int, List[torch.Tensor]] = {l: [] for l in cand}
    h_norms: Dict[int, List[float]] = {l: [] for l in cand}
    read_norms: List[float] = []

    model_obj = getattr(model_or_runner, "model", model_or_runner)
    for pr, rp in pairs:
        pids, rids = _tokenize_pair(model_or_runner, tokenizer, pr, rp)
        if (offset is None or offset > 0) and len(rids) < 3:
            continue
        q = (len(rids) - 1) if offset is None else (min(int(offset), len(rids) - 1) if offset > 0 else 0)
        G, H, y = vjps(model_or_runner, pids + rids[:q], max(len(pids) - 1, 0), cand, read_layer, d_read[None, :])
        read_norms.append(float(y.norm().item()))
        for l in cand:
            g_sum[l].append(G[l][0].sum(0))
            h_norms[l].append(float(H[l].norm(dim=-1).mean().item()))
        if hasattr(model_obj, "zero_grad"):
            model_obj.zero_grad(set_to_none=True)

    scores: Dict[int, float] = {}
    for l in cand:
        if not g_sum[l]:
            continue
        gs = torch.stack(g_sum[l], 0)
        if mode == "raw":
            scores[l] = float(gs.norm(dim=-1).mean().item())
        elif mode == "relative":
            vals = [
                relative_sensitivity(float(g.norm().item()), hn, rn)
                for g, hn, rn in zip(g_sum[l], h_norms[l], read_norms)
            ]
            scores[l] = float(np.mean(vals))
        else:
            if stats is None or l not in stats:
                raise ValueError(f"mode='eff' requires stats for layer {l}")
            d_vec = torch.as_tensor(stats[l].whole_dir * stats[l].whole_size, dtype=torch.float32)
            scores[l] = float((gs @ d_vec).abs().mean().item())

    picked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: int(top_k)]
    if not picked:
        return {}
    mean_s = max(float(np.mean([v for _, v in picked])), 1e-8)
    return {l: float(v / mean_s) for l, v in sorted(picked)}


def fit_pullback_dirs(
    model_or_runner: Any,
    pairs: Sequence[Tuple[str, str]],
    base_stats: Mapping[int, LayerStats],
    read_layer: int,
    read_dir: np.ndarray,
    *,
    tokenizer: Any = None,
    offset: Optional[int] = 10,
    equal_norm_budget: bool = True,
) -> Tuple[Dict[int, LayerStats], Dict[int, Dict[str, float]]]:
    """Compute context-averaged readout pullback gradients `g = E[J^T d_read]` for each layer in `base_stats`."""
    import torch

    layers = sorted(int(l) for l in base_stats if int(l) < int(read_layer))
    d_read = torch.as_tensor(read_dir, dtype=torch.float32).reshape(-1)
    d_read = d_read / d_read.norm().clamp(min=1e-12)

    g_sum: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    h_norms: Dict[int, List[float]] = {l: [] for l in layers}
    read_norms: List[float] = []
    model_obj = getattr(model_or_runner, "model", model_or_runner)

    for pr, rp in pairs:
        pids, rids = _tokenize_pair(model_or_runner, tokenizer, pr, rp)
        if (offset is None or offset > 0) and len(rids) < 3:
            continue
        q = (len(rids) - 1) if offset is None else (min(int(offset), len(rids) - 1) if offset > 0 else 0)
        G, H, y = vjps(model_or_runner, pids + rids[:q], max(len(pids) - 1, 0), layers, read_layer, d_read[None, :])
        read_norms.append(float(y.norm().item()))
        for l in layers:
            g_sum[l].append(G[l][0].sum(0))
            h_norms[l].append(float(H[l].norm(dim=-1).mean().item()))
        if hasattr(model_obj, "zero_grad"):
            model_obj.zero_grad(set_to_none=True)

    out: Dict[int, LayerStats] = {}
    diag: Dict[int, Dict[str, float]] = {}
    mean_rn = max(float(np.mean(read_norms)), 1e-12)
    for l in layers:
        st = base_stats[l]
        gs = torch.stack(g_sum[l], 0)
        g_vec = gs.mean(0).double().numpy()
        g_norm_mean = float(gs.norm(dim=-1).mean().item())
        g_dir = g_vec / max(float(np.linalg.norm(g_vec)), 1e-12)
        g_null_raw = project_off(g_dir, st.dyn_basis) if (st.dyn_basis is not None and len(st.dyn_basis)) else g_dir
        g_null = g_null_raw / max(float(np.linalg.norm(g_null_raw)), 1e-12)
        m0 = st.mean0 if st.mean0 is not None else np.zeros_like(g_dir)
        whole_size = float(st.whole_size if equal_norm_budget else max(float(g_vec @ st.whole_dir), 1e-4))
        null_size = float(st.null_size if equal_norm_budget else max(float(g_vec @ st.null_dir), 1e-4))
        out[l] = LayerStats(
            whole_dir=g_dir,
            whole_size=whole_size,
            whole_base=float(m0 @ g_dir),
            null_dir=g_null,
            null_size=null_size,
            null_base=float(m0 @ g_null),
            ot=st.ot,
            ot_null=st.ot_null,
            mean0=st.mean0,
            dyn_basis=st.dyn_basis,
        )
        diag[l] = {
            "raw": g_norm_mean,
            "rel": relative_sensitivity(g_norm_mean, float(np.mean(h_norms[l])), mean_rn),
            "cos_delta": float(g_dir @ st.whole_dir),
            "cos_null": float(g_null @ st.null_dir),
        }
    return out, diag


# ---------------------------------------------------------------------------
# 4. Diffusion / Image Layer & Step Crystallisation Calibration + Per-Axis LLM Depth
# ---------------------------------------------------------------------------


def late_step_schedule(
    total_steps: int,
    *,
    start_frac: float = 0.55,
    ramp_frac: float = 0.15,
    peak: float = 1.0,
) -> Callable[[int], float]:
    """Diffusion step schedule holding `0.0` while global 3D geometry & silhouettes crystallize
    (`step < start_frac * (total_steps - 1)`), then ramping linearly over `ramp_frac` to `peak`.

    Counterpart to `front_mult`: in iterative diffusion/flow-matching, step `0` is pure noise (`tau = 1.0`)
    where spatial layout is decided, whereas photometric palette and surface medium lock in the second half
    of denoising (`tau <= 0.45`).
    """
    n_s = int(total_steps)
    if n_s <= 0:
        raise ValueError(f"`total_steps` must be positive, got {total_steps}.")
    sf = float(np.clip(start_frac, 0.0, 1.0))
    rf = max(float(ramp_frac), 0.0)
    pk = float(peak)
    if n_s == 1 or sf <= 0.0:
        if rf <= 0.0 or n_s == 1:
            return lambda _step: pk
        s_end0 = max(rf * float(n_s - 1), 1e-6)
        return lambda step: float(pk * np.clip(float(step) / s_end0, 0.0, 1.0))

    last_idx = float(n_s - 1)
    s0 = sf * last_idx
    s1 = min(last_idx, (sf + rf) * last_idx)

    def _sched(step: int) -> float:
        st = float(step)
        if st < s0 - 1e-9:
            return 0.0
        if s1 <= s0 + 1e-9 or st >= s1:
            return pk
        return float(pk * (st - s0) / (s1 - s0))

    return _sched


@dataclass
class ImageProfile:
    """Measured steering profile for a Diffusion DiT, U-Net, or one-shot Vision/Image-LLM generator.

    Separates the two orthogonal decision-depth axes of image generation:
      1. `steer_layers`: which transformer/U-Net blocks to edit (`goal='look_keep_shapes'` selects the
         final 1–2 appearance readout blocks where effect SNR surges after spatial attention is done;
         `goal='semantic_keep_shapes'` selects mid-stack semantic lighting blocks).
      2. `start_frac` & `ramp_frac`: which denoising steps to edit (`0.55` skips early high-noise shape
         crystallisation steps so silhouettes/mountains stay locked and late blocks never compound ODE
         velocity across early noise steps; `0.0` for single-pass `one_shot_decoder=True` models).
    """

    steer_layers: List[int]
    read_layer: int
    scale_layers: List[int]
    goal: str = "look_keep_shapes"
    one_shot_decoder: bool = False
    start_frac: float = 0.55
    ramp_frac: float = 0.15
    strength_scale: float = 1.0
    preserve_norm: bool = True
    sink_mult: float = 2.5
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def step_schedule(self, total_steps: int, *, peak: float = 1.0) -> Callable[[int], float]:
        """Build the calibrated `step -> multiplier` schedule for a `total_steps`-step generation."""
        if self.one_shot_decoder or self.start_frac <= 0.0 and self.ramp_frac <= 0.0:
            return lambda _step: float(peak)
        return late_step_schedule(
            total_steps,
            start_frac=self.start_frac,
            ramp_frac=self.ramp_frac,
            peak=peak,
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ImageProfile":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ImageProfile":
        return cls.from_dict(json.loads(Path(path).read_text()))


def select_image_layers(
    n_layers: int,
    trajs: Optional[Mapping[int, Sequence[np.ndarray]]] = None,
    stats: Optional[Mapping[int, Any]] = None,
    *,
    goal: str = "look_keep_shapes",
    one_shot_decoder: bool = False,
    max_steer_layers: int = 2,
) -> ImageProfile:
    """Calibrate `ImageProfile` (`steer_layers`, `read_layer`, step schedule, & rotation diagnostics).

    Parameters
    ----------
    n_layers : total number of blocks in the DiT / U-Net / Image-LLM backbone.
    trajs : optional `{layer: [patch_or_step_arrays]}` for computing centered activation spread `rms_dev`.
    stats : optional `{layer: LayerStats}` (or per-axis `{axis: {layer: LayerStats}}`) for measuring per-layer
        `effect_snr = null_size / rms_dev` and `mid_cos = cos(whole_dir_l, whole_dir_mid)`.
    goal :
      - `'look_keep_shapes'` (default): steers the final `1–2` readout blocks (`>= 80%` depth) where
        surface appearance/medium SNR peaks after global spatial attention, paired with `start_frac=0.55`
        for iterative diffusion (`0.0` if `one_shot_decoder=True`).
      - `'semantic_keep_shapes'`: steers peak mid-stack semantic blocks (`30%–65%` depth, e.g. scene lighting
        cues) paired with `start_frac=0.45` so shapes crystallize first.
      - `'full_restyle'`: steers peak effect-SNR blocks across all steps (`start_frac=0.0`).
    """
    if goal not in ("look_keep_shapes", "semantic_keep_shapes", "full_restyle"):
        raise ValueError(
            f"Unknown `goal={goal!r}` (expected 'look_keep_shapes', 'semantic_keep_shapes', or 'full_restyle')."
        )
    n_tot = int(n_layers)
    if n_tot <= 0:
        raise ValueError(f"`n_layers` must be positive, got {n_layers}.")

    # Unpack either `{layer: LayerStats}` or `{axis_name: {layer: LayerStats}}`
    axis_stats_list: List[Mapping[int, Any]] = []
    if stats:
        first_val = next(iter(stats.values()))
        if hasattr(first_val, "whole_dir"):
            axis_stats_list = [stats]
        elif isinstance(first_val, Mapping):
            axis_stats_list = [m for m in stats.values() if m]

    avail_layers = sorted(
        {int(l) for m in axis_stats_list for l in m.keys()}
        | ({int(l) for l in trajs.keys()} if trajs else set())
    )
    if not avail_layers:
        avail_layers = list(range(n_tot))
    avail_layers = [l for l in avail_layers if 0 <= l < n_tot] or [n_tot - 1]

    k_pick = max(1, min(int(max_steer_layers), len(avail_layers)))
    read_layer = int(avail_layers[-1])

    rms_by_l: Dict[int, float] = {}
    if trajs:
        for l in avail_layers:
            if l in trajs:
                chunks = [np.asarray(a, dtype=np.float64) for a in trajs[l] if len(a) > 0]
                if chunks:
                    cat = np.concatenate(chunks, axis=0)
                    centered = cat - cat.mean(axis=0, keepdims=True)
                    rms_by_l[l] = max(float(np.sqrt(np.mean(np.sum(centered * centered, axis=-1)))), 1e-6)

    # Intrinsic directional coordinates across `avail_layers`:
    # Instead of arbitrary `%`-depth slices (`0.50 * L`, `0.28..0.68 * L`, `0.78 * L`), measure:
    #   - `stack_coherence[l]`: mean cosine agreement of layer `l`'s direction with all captured layers (peaks in
    #     the interior semantic plateau before readout rotation).
    #   - `in_cos[l]` & `out_cos[l]`: cosine alignment with the input-most (`avail_layers[0]`) and output-most
    #     (`avail_layers[-1]`) blocks when dimensions match (identifying the output readout cone `out_cos -> 1`).
    #   - `effect_snr[l]`: true centered SNR `null_size / rms_dev` when `trajs` is given, or median-normalized
    #     `null_size` (avoiding uncentered DC bias `||mean0||` distortion when only `.pkl` `LayerStats` exist).
    effect_snr: Dict[int, float] = {}
    mid_cos: Dict[int, float] = {}
    out_cos_map: Dict[int, float] = {}
    stack_coh_map: Dict[int, float] = {}
    null_align: Dict[int, float] = {}
    whole_sizes: Dict[int, float] = {}
    sem_scores: Dict[int, float] = {}
    ro_scores: Dict[int, float] = {}

    if axis_stats_list:
        for l in avail_layers:
            snrs_l, nalign_l, wsz_l = [], [], []
            for st_map in axis_stats_list:
                if l not in st_map:
                    continue
                st = st_map[l]
                if l in rms_by_l:
                    snrs_l.append(float(st.null_size) / rms_by_l[l])
                else:
                    med_nsz = max(float(np.median([ float(v.null_size) for v in st_map.values() ])), 1e-6)
                    snrs_l.append(float(st.null_size) / med_nsz)
                nalign_l.append(max(0.0, float(np.dot(st.null_dir, st.whole_dir))))
                wsz_l.append(float(st.whole_size))
            if snrs_l:
                effect_snr[l] = round(float(np.mean(snrs_l)), 4)
                null_align[l] = round(float(np.mean(nalign_l)), 4)
                whole_sizes[l] = round(float(np.mean(wsz_l)), 4)

        # Compute cross-layer directional Gram statistics `(stack_coherence, in_cos, out_cos)` on same-width layers
        l_first, l_last = avail_layers[0], avail_layers[-1]
        in_cos_map: Dict[int, float] = {}
        adj_cos_vals: List[float] = []
        same_width = True
        for st_map in axis_stats_list:
            present = [l for l in avail_layers if l in st_map]
            if len(present) < 2:
                continue
            dims = [np.asarray(st_map[l].whole_dir).shape[0] for l in present]
            if len(set(dims)) > 1:
                same_width = False
                continue
            U_mat = np.stack(
                [
                    np.asarray(st_map[l].whole_dir, dtype=np.float64)
                    / max(float(np.linalg.norm(st_map[l].whole_dir)), 1e-12)
                    for l in present
                ],
                axis=0,
            )
            G_pos = np.maximum(0.0, U_mat @ U_mat.T)
            c_stk = G_pos.mean(axis=1)
            for idx_p, l in enumerate(present):
                stack_coh_map[l] = stack_coh_map.get(l, 0.0) + float(c_stk[idx_p]) / len(axis_stats_list)
                in_cos_map[l] = in_cos_map.get(l, 0.0) + float(G_pos[idx_p, 0]) / len(axis_stats_list)
                out_cos_map[l] = out_cos_map.get(l, 0.0) + float(G_pos[idx_p, -1]) / len(axis_stats_list)
                if idx_p > 0:
                    adj_cos_vals.append(float(np.dot(U_mat[idx_p], U_mat[idx_p - 1])))

        is_res_stream = bool(same_width and (not adj_cos_vals or float(np.median(adj_cos_vals)) >= 0.50))

        # Locate the intrinsic semantic consensus reference layer `mid_ref_l` (zero `0.50 * L` heuristic!):
        # Maximal stack-wide directional consensus decoupled from input (`l_first`) and output (`l_last`) boundaries.
        for l in avail_layers:
            if l not in effect_snr:
                continue
            c_st = stack_coh_map.get(l, 1.0)
            c_in = in_cos_map.get(l, 0.0) if len(avail_layers) >= 4 else 0.0
            c_ou = out_cos_map.get(l, 0.0) if len(avail_layers) >= 4 else 0.0
            snr_factor = math.sqrt(max(effect_snr[l], 1e-6)) if rms_by_l else 1.0
            if is_res_stream:
                sem_scores[l] = (
                    (c_st ** 4)
                    * (1.0 - 0.50 * (c_in ** 4))
                    * (1.0 - 0.85 * (c_ou ** 2))
                    * snr_factor
                    * (max(null_align.get(l, 1.0), 0.1) ** 2)
                )
            else:
                sem_scores[l] = effect_snr[l] * (max(null_align.get(l, 1.0), 0.1) ** 2)

        mid_ref_l = max(sem_scores, key=sem_scores.get) if sem_scores else avail_layers[len(avail_layers) // 2]

        for l in avail_layers:
            mcos_l = []
            for st_map in axis_stats_list:
                if l in st_map and mid_ref_l in st_map:
                    d_l = np.asarray(st_map[l].whole_dir, dtype=np.float64)
                    d_m = np.asarray(st_map[mid_ref_l].whole_dir, dtype=np.float64)
                    if d_l.shape == d_m.shape:
                        nl = max(float(np.linalg.norm(d_l)), 1e-12)
                        nm = max(float(np.linalg.norm(d_m)), 1e-12)
                        mcos_l.append(float(np.dot(d_l, d_m) / (nl * nm)))
            if mcos_l:
                mid_cos[l] = round(float(np.mean(mcos_l)), 4)

        ref_idx = avail_layers.index(mid_ref_l)
        post_layers = avail_layers[ref_idx:] or avail_layers
        for rank_i, l in enumerate(post_layers):
            if l not in effect_snr:
                continue
            if is_res_stream:
                # Output Readout Cone: aligned with output frame `out_cos^3` * effect SNR * nullspace alignment
                ro_scores[l] = (
                    (max(out_cos_map.get(l, 1.0 if l == l_last else 0.0), 0.0) ** 3)
                    * effect_snr[l]
                    * (max(null_align.get(l, 1.0), 0.1) ** 2)
                )
            else:
                # Multi-scale U-Net / non-residual stack: post-peak SNR (automatically rejects skip-diluted tails!)
                ro_scores[l] = (
                    effect_snr[l]
                    * (max(null_align.get(l, 1.0), 0.1) ** 2)
                    * (1.0 + 0.02 * float(rank_i))
                )
    else:
        # Blind fallback ONLY when neither `stats` nor `trajs` was supplied (caller passed an integer `n_layers` alone)
        mid_ref_l = avail_layers[len(avail_layers) // 2]

    if goal == "look_keep_shapes":
        if ro_scores:
            steer = sorted(sorted(ro_scores, key=lambda l: (ro_scores[l], l), reverse=True)[:k_pick])
            read_layer = int(max(steer[-1], avail_layers[-1] if out_cos_map else steer[-1]))
        else:
            steer = sorted(avail_layers[-k_pick:])
        start_frac = 0.0 if one_shot_decoder else 0.55
        ramp_frac = 0.0 if one_shot_decoder else 0.15
    elif goal == "semantic_keep_shapes":
        if sem_scores:
            steer = sorted(sorted(sem_scores, key=sem_scores.get, reverse=True)[:k_pick])
        else:
            mid_pool = avail_layers[len(avail_layers) // 3 : max(len(avail_layers) // 3 + 1, (2 * len(avail_layers)) // 3)] or avail_layers
            idxs = sorted({int(round(x)) for x in np.linspace(0, len(mid_pool) - 1, num=min(k_pick, len(mid_pool)))})
            steer = [mid_pool[i] for i in idxs]
        start_frac = 0.0 if one_shot_decoder else 0.45
        ramp_frac = 0.0 if one_shot_decoder else 0.15
    else:
        if effect_snr:
            scores = {l: effect_snr.get(l, 0.0) * (max(null_align.get(l, 1.0), 0.1) ** 2) for l in avail_layers}
            steer = sorted(sorted(avail_layers, key=lambda l: scores[l], reverse=True)[:k_pick])
        else:
            steer = sorted(avail_layers[-k_pick:])
        start_frac = 0.0
        ramp_frac = 0.0

    # Warn in diagnostics if late blocks rotated >30 deg away from semantic core (`mid_cos < 0.85`):
    # callers must use per-layer native directions or late `A_layers` rather than broadcasting a mid-layer vector!
    min_sel_cos = min((mid_cos.get(l, 1.0) for l in steer), default=1.0)
    requires_per_layer_dirs = bool(min_sel_cos < 0.85)

    diag = {
        "mid_reference_layer": int(mid_ref_l),
        "effect_snr": effect_snr,
        "whole_size": whole_sizes,
        "cos_with_mid_layer": mid_cos,
        "cos_with_output_layer": {l: round(v, 4) for l, v in out_cos_map.items()},
        "stack_coherence": {l: round(v, 4) for l, v in stack_coh_map.items()},
        "null_whole_cos": null_align,
        "min_selected_mid_cos": round(float(min_sel_cos), 4),
        "requires_native_late_directions": requires_per_layer_dirs,
    }
    return ImageProfile(
        steer_layers=[int(l) for l in steer],
        read_layer=int(read_layer),
        scale_layers=[int(l) for l in avail_layers],
        goal=goal,
        one_shot_decoder=bool(one_shot_decoder),
        start_frac=float(start_frac),
        ramp_frac=float(ramp_frac),
        preserve_norm=True,
        diagnostics=diag,
    )


def select_llm_layers_for_axis(
    stats: Mapping[int, LayerStats],
    trajs: Optional[Mapping[int, Sequence[np.ndarray]]] = None,
    *,
    model_or_runner: Any = None,
    pairs: Optional[Sequence[Tuple[str, str]]] = None,
    tokenizer: Any = None,
    top_k: int = 4,
    offset: Optional[int] = None,
) -> Tuple[List[int], int, Dict[int, float], Dict[str, Any]]:
    """Select per-axis `(steer_layers, decision_layer, layer_weights, diagnostics)` for a causal LLM.

    Implements Decision Depth: different properties hang their readouts from
    different depths `tau_k` (e.g. refusal/epistemic routing mid-stack vs. surface phrasing/ending late).
    Finds `decision_layer = tau_k` where normalized separation SNR saturates (`>= 0.90 * peak_snr` with
    earliest commitment depth when plateaus occur) and selects the `top_k` layers strictly below `tau_k`
    (via VJP pullback `fit_jacobian_weights` when `model_or_runner` + `pairs` are provided, or offline
    coherence-weighted SNR `snr_l * cos(d_l, d_tau)^2` otherwise).
    """
    layers = sorted(int(l) for l in stats.keys())
    if not layers:
        raise ValueError("`stats` must contain at least one layer.")
    if len(layers) == 1:
        l0 = layers[0]
        return [l0], l0, {l0: 1.0}, {"decision_layer": l0, "snr_by_layer": {l0: 1.0}}

    snr_by_l: Dict[int, float] = {}
    for l in layers:
        st = stats[l]
        denom = 1.0
        if trajs and l in trajs:
            chunks = [np.asarray(a, dtype=np.float64) for a in trajs[l] if len(a) > 0]
            if chunks:
                cat = np.concatenate(chunks, axis=0)
                centered = cat - cat.mean(axis=0, keepdims=True)
                denom = max(float(np.sqrt(np.mean(np.sum(centered * centered, axis=-1)))), 1e-6)
        elif getattr(st, "mean0", None) is not None:
            denom = max(float(np.linalg.norm(st.mean0)), 1e-6)
        align = max(0.0, float(np.dot(st.null_dir, st.whole_dir)))
        snr_by_l[l] = float(st.null_size / denom) * (0.25 + 0.75 * align)

    # Decision depth `tau_k`: earliest layer after index 0 reaching >= 90% of peak separation SNR
    # (so properties decided mid-network commit at `tau_k` instead of drifting to the final layer,
    # while late-emerging properties like `end` or surface register place `tau_k` near the top).
    cand_tau = layers[1:]
    peak_snr = max(snr_by_l[l] for l in cand_tau)
    thresh = 0.90 * peak_snr
    tau_k = next((l for l in cand_tau if snr_by_l[l] >= thresh), layers[-1])

    below = [l for l in layers if l < tau_k] or [layers[0]]
    k_eff = max(1, min(int(top_k), len(below)))

    if model_or_runner is not None and pairs:
        weights = fit_jacobian_weights(
            model_or_runner,
            pairs,
            below,
            tau_k,
            stats[tau_k].whole_dir,
            tokenizer=tokenizer,
            top_k=k_eff,
            mode="relative",
            stats=stats,
            offset=offset,
        )
        if weights:
            steer = sorted(weights.keys())
            return steer, int(tau_k), weights, {
                "decision_layer": int(tau_k),
                "mode": "vjp_relative",
                "snr_by_layer": {l: round(v, 4) for l, v in snr_by_l.items()},
            }

    d_tau = np.asarray(stats[tau_k].whole_dir, dtype=np.float64)
    n_tau = max(float(np.linalg.norm(d_tau)), 1e-12)
    raw_scores: Dict[int, float] = {}
    cos_to_tau: Dict[int, float] = {}
    for idx_b, l in enumerate(below):
        d_l = np.asarray(stats[l].whole_dir, dtype=np.float64)
        nl = max(float(np.linalg.norm(d_l)), 1e-12)
        c_tau = max(0.0, float(np.dot(d_l, d_tau) / (nl * n_tau)))
        cos_to_tau[l] = round(c_tau, 4)
        # Mild proximity preference just before `tau_k` (edits immediately upstream of decision depth have highest leverage)
        prox = 0.65 + 0.35 * (float(idx_b + 1) / float(len(below)))
        raw_scores[l] = snr_by_l[l] * (0.20 + 0.80 * (c_tau ** 2)) * prox

    picked = sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)[:k_eff]
    mean_s = max(float(np.mean([v for _, v in picked])), 1e-8)
    weights = {int(l): round(float(v / mean_s), 4) for l, v in sorted(picked)}
    steer = sorted(weights.keys())
    return steer, int(tau_k), weights, {
        "decision_layer": int(tau_k),
        "mode": "offline_decision_depth",
        "snr_by_layer": {l: round(v, 4) for l, v in snr_by_l.items()},
        "cos_to_decision_layer": cos_to_tau,
    }


def _match_kinds(
    X0: np.ndarray,
    X1: np.ndarray,
    y0: np.ndarray,
    y1: np.ndarray,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Balance two sample pools so every shared discrete kind `k` has equal representation."""
    rng = np.random.default_rng(int(seed))
    k0 = np.asarray(y0).reshape(-1)
    k1 = np.asarray(y1).reshape(-1)
    common = sorted(set(k0.tolist()) & set(k1.tolist()))
    if not common:
        return X0, X1
    i0_parts: List[np.ndarray] = []
    i1_parts: List[np.ndarray] = []
    for k in common:
        idx0 = np.flatnonzero(k0 == k)
        idx1 = np.flatnonzero(k1 == k)
        m = min(len(idx0), len(idx1))
        if m <= 0:
            continue
        i0_parts.append(idx0 if len(idx0) == m else rng.choice(idx0, size=m, replace=False))
        i1_parts.append(idx1 if len(idx1) == m else rng.choice(idx1, size=m, replace=False))
    if not i0_parts:
        return X0, X1
    return X0[np.concatenate(i0_parts)], X1[np.concatenate(i1_parts)]


def fit_states(
    neu_trajs: Mapping[int, Sequence[np.ndarray]],
    tgt_trajs: Mapping[int, Sequence[np.ndarray]],
    *,
    layers: Optional[Sequence[int]] = None,
    k_dyn: int = 16,
    k_ot: int = 16,
    reg: float = 1e-3,
    settle: int = 2,
    ot_shrink: float = 0.50,
    neu_kinds: Optional[Sequence[np.ndarray]] = None,
    tgt_kinds: Optional[Sequence[np.ndarray]] = None,
    seed: int = 0,
    dyn_bases: Optional[Mapping[int, np.ndarray]] = None,
) -> Dict[int, LayerStats]:
    """Fit `LayerStats` directly from pre-captured `(T, d)` trajectories."""
    ls = sorted(int(l) for l in neu_trajs.keys()) if layers is None else [int(l) for l in layers]
    out: Dict[int, LayerStats] = {}
    if (neu_kinds is None) != (tgt_kinds is None):
        raise ValueError("give both neu_kinds and tgt_kinds, or neither")
    for il in ls:
        keep0 = [i for i, a in enumerate(neu_trajs[il]) if len(a) > settle + 1]
        keep1 = [i for i, a in enumerate(tgt_trajs[il]) if len(a) > settle + 1]
        t0 = [neu_trajs[il][i][settle:] for i in keep0]
        t1 = [tgt_trajs[il][i][settle:] for i in keep1]
        if t0 and t1:
            X0, X1 = np.concatenate(t0, axis=0), np.concatenate(t1, axis=0)
            if neu_kinds is not None and tgt_kinds is not None:
                y0 = np.concatenate([np.asarray(neu_kinds[i])[settle:] for i in keep0])
                y1 = np.concatenate([np.asarray(tgt_kinds[i])[settle:] for i in keep1])
                X0, X1 = _match_kinds(X0, X1, y0, y1, seed=seed)
            out[il] = build_layer_stats(
                X0,
                X1,
                t0,
                k_dyn=k_dyn,
                k_ot=k_ot,
                reg=reg,
                ot_shrink=ot_shrink,
                dyn_basis=dyn_bases.get(il) if dyn_bases else None,
            )
    return out


class ClusterGuard:
    """Legacy multi-centroid hidden-state guardrail compatibility container for `.pkl` caches."""

    def __init__(self, centers: Optional[Dict[int, np.ndarray]] = None, radii: Optional[Dict[int, np.ndarray]] = None, **kwargs: Any):
        self.centers = centers or {}
        self.radii = radii or {}
        for k, v in kwargs.items():
            setattr(self, k, v)

    def wrap(self, fn: Callable[..., Any], device: str = "cpu") -> Callable[..., Any]:
        return fn


class _StateDriveCompatUnpickler(pickle.Unpickler):
    """Maps legacy `.pkl` direction/calibration cache classes onto native `statedrive` dataclasses."""

    _MAP: Dict[str, Any] = {
        "SubspaceOT": SubspaceOT,
        "TrustRegion": TrustRegion,
        "LayerStats": LayerStats,
        "PromptGate": PromptGate,
        "ClusterGuard": ClusterGuard,
    }

    def find_class(self, module: str, name: str) -> Any:
        if name in self._MAP:
            return self._MAP[name]
        return super().find_class(module, name)


def load_pickle_compat(source: Union[str, Path, bytes, BinaryIO]) -> Any:
    """Load a `.pkl` direction/calibration cache file or byte buffer into native `statedrive` types."""
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as f:
            return _StateDriveCompatUnpickler(f).load()
    if isinstance(source, (bytes, bytearray, memoryview)):
        return _StateDriveCompatUnpickler(io.BytesIO(source)).load()
    return _StateDriveCompatUnpickler(source).load()
