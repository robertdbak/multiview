"""Cross-Architecture Vision/DiT Atlas: 2D Sink Scrubbing, Stiefel-Procrustes Layer Bridge & Spatial Slot Steering.

Implements Tiers 1 & 2 of the cross-architecture neural atlas for `statedrive`:
  1. **2D Spatial / Positional Sink Scrubbing (`fit_spatial_sink_basis`, `calibrate_views_spatial_sinks`)**:
     Isolates prompt-invariant `(step, y, x)` RoPE, border, and register-token subspaces `U_sink[l]`
     from unsteered patch grids and attaches them to `ModelLayerViews.sink_basis` so WLS readers,
     core-to-layer maps, taught directions, and slot probes stop leaking patch-coordinate bias.
  2. **Stiefel + Orthogonal Procrustes Cross-Model Layer Bridge (`LayerGaugeMap`, `CrossModelLayerBridge`)**:
     Pairs semantic blocks across disparate layer counts (`L_src != L_dst`) and hidden dimensions
     (`D_src != D_dst`), extracts Stiefel orthonormal bases `(U_src, U_dst)`, and recovers the
     orthogonal gauge transition `R = U_p V_p^T in O(r)` via SVD on anchor simplices — enabling
     direct cross-architecture lift of off-core taught directions and spatially varying patch fields
     without retraining.
  3. **Spatial Object-Slot Simplex Bank & Selective Slot Steering (`SpatialSlotBank`, `SpatialSlotGate`)**:
     Calibrates deconfounded, sink-scrubbed concept/object slot prototypes forming an anchor simplex,
     transports unseen object slots across architectures via orthogonal Procrustes `R in O(r)`, and
     produces smooth 2D-feathered `[0, 1]` patch gates pluggable directly into `ChartPlan(spatial_mask=...)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage as ndi
import torch
import torch.nn.functional as F

from .linalg import ensure_finite_2d, orthonormal_basis, project_off, unit_vec
from .manifold import ModelLayerViews, SharedCore, subspace_basis
from .torch_hooks import find_transformer_layers

DEFAULT_SINK_CALIBRATION_PROMPTS: Tuple[str, ...] = (
    "a wooden cabin beside a calm mountain lake",
    "a red vintage car parked on a cobblestone street",
    "a ceramic bowl of fresh fruit on a linen table",
    "an astronaut standing on a rocky desert ridge",
    "a tabby cat sleeping on a sunlit armchair",
    "a sailboat crossing open ocean waves under clouds",
    "a stone lighthouse on a coastal cliff",
    "a bicycle leaning against a brick bookstore wall",
)


# ---------------------------------------------------------------------------
# 1. Pillar 1 — 2D Spatial / Positional Sink Scrubbing
# ---------------------------------------------------------------------------
def fit_spatial_sink_basis(
    patch_batches_by_layer: Mapping[int, np.ndarray],
    *,
    max_rank: int = 6,
    min_sv_ratio: float = 0.08,
    protect_basis_by_layer: Optional[Mapping[int, np.ndarray]] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[int, Dict[str, Any]]]:
    """Fit orthonormal `(r_l, D_l)` positional/register sink bases from unsteered patch grids.

    Parameters
    ----------
    patch_batches_by_layer:
        Mapping `layer -> array` of shape `(N_prompts, ..., P_patches, D_l)` with `N_prompts >= 2`
        captured across diverse prompts at identical spatial grid resolution.Averaging across axis 0
        cancels prompt semantics and isolates deterministic `(step, y, x)` positional/register sinks.
    """
    sink_map: Dict[int, np.ndarray] = {}
    diagnostics: Dict[int, Dict[str, Any]] = {}

    for raw_l, raw_arr in patch_batches_by_layer.items():
        il = int(raw_l)
        arr = np.asarray(raw_arr, dtype=np.float64)
        if arr.ndim < 3 or arr.shape[0] < 2:
            raise ValueError(
                f"patch_batches_by_layer[{il}] must have shape (N_prompts >= 2, ..., P, D), got {arr.shape}."
            )
        d_l = int(arr.shape[-1])
        flat_all = arr.reshape(-1, d_l)
        global_mu = flat_all.mean(axis=0, keepdims=True)
        total_var = float(np.mean(np.sum((flat_all - global_mu) ** 2, axis=1)))

        # Prompt-invariant mean field across (step, patch) positions
        pos_field = arr.mean(axis=0).reshape(-1, d_l) - global_mu
        raw_pos_var = float(np.mean(np.sum(pos_field ** 2, axis=1)))

        work = pos_field.copy()
        if protect_basis_by_layer is not None and il in protect_basis_by_layer:
            prot = np.asarray(protect_basis_by_layer[il], dtype=np.float64)
            if prot.size > 0:
                q_prot = orthonormal_basis(prot)
                work = project_off(work, q_prot)

        if int(max_rank) <= 0 or float(np.linalg.norm(work)) <= 1e-10:
            sink_map[il] = np.zeros((0, d_l), dtype=np.float64)
            diagnostics[il] = {
                "rank": 0,
                "raw_pos_var_share": round(raw_pos_var / max(total_var, 1e-12), 4),
                "captured_sink_var_share": 0.0,
                "singular_values": [],
            }
            continue

        _, sv, vt = np.linalg.svd(work, full_matrices=False)
        r_cap = min(int(max_rank), len(sv), max(1, d_l - 1))
        thresh = float(min_sv_ratio) * float(sv[0])
        keep = [i for i in range(r_cap) if float(sv[i]) >= thresh]
        if not keep:
            keep = [0]
        U_sink = vt[keep].astype(np.float64)

        # Measure fraction of total activation variance carried by U_sink
        proj_all = (flat_all - global_mu) @ U_sink.T
        captured_var = float(np.mean(np.sum(proj_all ** 2, axis=1)))

        sink_map[il] = U_sink
        diagnostics[il] = {
            "rank": int(len(keep)),
            "raw_pos_var_share": round(raw_pos_var / max(total_var, 1e-12), 4),
            "captured_sink_var_share": round(captured_var / max(total_var, 1e-12), 4),
            "singular_values": [round(float(sv[i]), 4) for i in keep],
        }

    return sink_map, diagnostics


def capture_unsteered_patch_grid(
    pipe: Any,
    adapter: Any = None,
    *,
    layers: Sequence[int],
    prompts: Sequence[str] = DEFAULT_SINK_CALIBRATION_PROMPTS,
    steps: int = 8,
    height: int = 512,
    width: int = 512,
    seed_base: int = 300,
    batch_size: int = 4,
) -> Dict[int, np.ndarray]:
    """Capture full `(N_prompts, T_steps, P_patches, D_l)` conditional patch activations on a UNet or DiT."""
    backbone = getattr(pipe, "unet", None) if hasattr(pipe, "unet") else getattr(pipe, "transformer", pipe)
    blocks = find_transformer_layers(backbone)
    ch_first = hasattr(pipe, "unet") and not hasattr(pipe, "transformer")
    is_lumina = type(pipe).__name__.startswith("Lumina")
    b_idx = int(getattr(adapter, "batch_idx", 0 if is_lumina else 1))
    guidance = 4.0 if is_lumina else (6.5 if ch_first else 4.5)
    exec_dev = getattr(pipe, "_execution_device", None) or getattr(pipe, "device", "cuda")

    cap_layers = sorted({int(l) for l in layers if 0 <= int(l) < len(blocks)})
    if not cap_layers:
        raise ValueError("No valid transformer/UNet block indices in `layers`.")

    prompt_list = [str(p).strip() for p in prompts if str(p).strip()]
    if len(prompt_list) < 2:
        raise ValueError("Provide at least 2 prompts to isolate prompt-invariant spatial sinks.")

    per_layer_batches: Dict[int, List[np.ndarray]] = {l: [] for l in cap_layers}
    bs = max(1, min(int(batch_size), len(prompt_list)))
    extra_kw = {"clean_caption": False} if is_lumina else {}

    for s0 in range(0, len(prompt_list), bs):
        s1 = min(s0 + bs, len(prompt_list))
        B = s1 - s0
        sub_p = prompt_list[s0:s1]
        gens = [torch.Generator(device=exec_dev).manual_seed(int(seed_base) + i) for i in range(s0, s1)]
        step_buf: Dict[int, List[np.ndarray]] = {l: [] for l in cap_layers}

        def _make_hk(l_idx: int):
            def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                tot_b = int(h.shape[0])
                hc = h[tot_b // 2 : tot_b // 2 + B] if (b_idx == 1 and tot_b >= 2 * B) else h[:B]
                if hc.dim() == 4 and ch_first:
                    bsz, c_d, h_sp, w_sp = hc.shape
                    flat = hc.detach().float().permute(0, 2, 3, 1).reshape(bsz, h_sp * w_sp, c_d)
                elif hc.dim() == 4:
                    bsz, h_sp, w_sp, c_d = hc.shape
                    flat = hc.detach().float().reshape(bsz, h_sp * w_sp, c_d)
                else:
                    flat = hc.detach().float()
                    if is_lumina and flat.shape[1] > 1024:
                        flat = flat[:, -1024:, :]
                step_buf[l_idx].append(flat.cpu().numpy())

            return _hk

        handles = [blocks[l].register_forward_hook(_make_hk(l)) for l in cap_layers]
        try:
            with torch.no_grad():
                _ = pipe(
                    sub_p,
                    num_inference_steps=int(steps),
                    guidance_scale=float(guidance),
                    height=int(height),
                    width=int(width),
                    generator=gens,
                    output_type="latent",
                    **extra_kw,
                )
        finally:
            for h in handles:
                h.remove()

        for l in cap_layers:
            # (B, T, P, D)
            per_layer_batches[l].append(np.stack(step_buf[l], axis=1))

    return {l: np.concatenate(per_layer_batches[l], axis=0) for l in cap_layers}


def calibrate_views_spatial_sinks(
    views: ModelLayerViews,
    pipe: Any,
    adapter: Any = None,
    *,
    core: Optional[SharedCore] = None,
    layers: Optional[Sequence[int]] = None,
    prompts: Sequence[str] = DEFAULT_SINK_CALIBRATION_PROMPTS,
    steps: int = 8,
    max_rank: int = 6,
    protect_style: bool = True,
    seed_base: int = 300,
) -> Dict[int, Dict[str, Any]]:
    """Capture unsteered patch grids on `pipe`, fit 2D `sink_basis`, and attach in-place to `views`."""
    target_layers = sorted(
        int(l) for l in (layers if layers is not None else views.A_layers.keys()) if int(l) in views.A_layers
    )
    grids = capture_unsteered_patch_grid(
        pipe,
        adapter,
        layers=target_layers,
        prompts=prompts,
        steps=steps,
        seed_base=seed_base,
    )
    prot_map: Dict[int, np.ndarray] = {}
    if protect_style and core is not None:
        cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
        for il in target_layers:
            A_l = np.asarray(views.A_layers[il], dtype=np.float64)
            A_sty = (A_l - (A_l @ cb.T) @ cb) if cb.size > 0 else A_l
            if float(np.linalg.norm(A_sty)) > 1e-10:
                prot_map[il] = orthonormal_basis(A_sty.T, max_rank=min(12, core.d_latent))

    sinks, diag = fit_spatial_sink_basis(
        grids,
        max_rank=max_rank,
        protect_basis_by_layer=prot_map if prot_map else None,
    )
    views.sink_basis.update(sinks)
    return diag


# ---------------------------------------------------------------------------
# 2. Pillars 2 & 3 — Stiefel + Orthogonal Procrustes Cross-Model Layer Bridge
# ---------------------------------------------------------------------------
def pair_semantic_layers(
    core: SharedCore,
    src_views: ModelLayerViews,
    dst_views: ModelLayerViews,
    *,
    dst_layers: Optional[Sequence[int]] = None,
) -> Dict[int, int]:
    """Map each `l_dst` in `dst_views` to its anatomically matched `l_src` in `src_views` across different block counts."""
    src_ls = sorted(int(l) for l in src_views.A_layers.keys())
    dst_ls = sorted(int(l) for l in (dst_layers if dst_layers is not None else dst_views.A_layers.keys()) if int(l) in dst_views.A_layers)
    if not src_ls or not dst_ls:
        raise ValueError("Both `src_views` and `dst_views` must contain calibrated `A_layers`.")

    src_geom = src_views.layer_geometry(core)
    dst_geom = dst_views.layer_geometry(core)

    def _semantic_cdf(ls: Sequence[int], geom: Mapping[str, Any], n_tot: int) -> np.ndarray:
        r2 = geom.get("style_r2", {})
        fish = geom.get("style_fisher_trace", {})
        weights = []
        for l in ls:
            w = max(float(r2.get(l, 0.0)), 0.0) * math.sqrt(max(float(fish.get(l, 1.0)), 1e-8)) + 0.05
            weights.append(w)
        w_arr = np.asarray(weights, dtype=np.float64)
        cdf = np.cumsum(w_arr) / max(float(np.sum(w_arr)), 1e-12)
        rel_depth = np.asarray([float(l) / max(n_tot - 1, 1) for l in ls], dtype=np.float64)
        return 0.65 * cdf + 0.35 * rel_depth

    n_src_tot = max(src_ls) + 1
    n_dst_tot = max(sorted(int(l) for l in dst_views.A_layers.keys())) + 1
    c_src = _semantic_cdf(src_ls, src_geom, n_src_tot)
    all_dst_ls = sorted(int(l) for l in dst_views.A_layers.keys())
    c_dst_all = _semantic_cdf(all_dst_ls, dst_geom, n_dst_tot)
    c_dst_map = {l: c_dst_all[i] for i, l in enumerate(all_dst_ls)}

    mapping: Dict[int, int] = {}
    for ld in dst_ls:
        target_pos = c_dst_map[ld]
        best_i = int(np.argmin(np.abs(c_src - target_pos)))
        mapping[int(ld)] = int(src_ls[best_i])
    return mapping


@dataclass
class LayerGaugeMap:
    """Stiefel bases + SVD orthogonal Procrustes gauge transition `R in O(r)` between `src_layer` and `dst_layer`."""

    src_layer: int
    dst_layer: int
    U_src: np.ndarray               # (r, D_src) Stiefel rows: U_src @ U_src.T == I_r
    U_dst: np.ndarray               # (r, D_dst) Stiefel rows: U_dst @ U_dst.T == I_r
    rotation: np.ndarray            # (r, r) orthogonal Procrustes transition R = U_p @ V_p.T
    scale_ratio: float              # median(||y_i||_2 / ||x_i||_2)
    unrotated_cosine: float         # mean cosine in unrotated SVD coordinates (typically near 0!)
    procrustes_cosine: float        # mean cosine after orthogonal Procrustes R
    loocv_cosine: float             # leave-one-anchor-out cross-validated cosine on unseen anchors

    @property
    def rank(self) -> int:
        return int(self.rotation.shape[0])

    def lift(self, delta_src: np.ndarray) -> np.ndarray:
        """Map `(..., D_src)` displacement into `(..., D_dst)` via Stiefel projection -> R -> Stiefel lift."""
        raw = np.asarray(delta_src, dtype=np.float64)
        orig_shape = raw.shape
        X = raw.reshape(-1, orig_shape[-1])
        coords_src = X @ self.U_src.T               # (N, r)
        coords_dst = coords_src @ self.rotation     # (N, r)
        lifted = (float(self.scale_ratio) * coords_dst) @ self.U_dst  # (N, D_dst)
        return lifted.reshape(*orig_shape[:-1], self.U_dst.shape[1])


def fit_layer_gauge_map(
    X_src: np.ndarray,
    Y_dst: np.ndarray,
    *,
    src_layer: int = 0,
    dst_layer: int = 0,
    rank: int = 16,
    deconfound_common: bool = True,
) -> LayerGaugeMap:
    """Fit `LayerGaugeMap` between paired `(M, D_src)` and `(M, D_dst)` anchor contrasts via SVD Procrustes."""
    X = ensure_finite_2d(np.asarray(X_src, dtype=np.float64), name="X_src")
    Y = ensure_finite_2d(np.asarray(Y_dst, dtype=np.float64), name="Y_dst")
    if X.shape[0] != Y.shape[0] or X.shape[0] < 3:
        raise ValueError(f"Need >= 3 paired anchors with matching row count; got {X.shape} vs {Y.shape}.")

    M = X.shape[0]
    if deconfound_common and M >= 4:
        X_use = X - X.mean(axis=0, keepdims=True)
        Y_use = Y - Y.mean(axis=0, keepdims=True)
    else:
        X_use, Y_use = X.copy(), Y.copy()

    x_norms = np.linalg.norm(X_use, axis=1)
    y_norms = np.linalg.norm(Y_use, axis=1)
    valid = (x_norms > 1e-10) & (y_norms > 1e-10)
    if int(np.sum(valid)) < 3:
        raise ValueError("Fewer than 3 non-zero paired anchors after deconfounding.")
    X_v = X_use[valid]
    Y_v = Y_use[valid]
    xn = x_norms[valid]
    yn = y_norms[valid]
    scale_ratio = float(np.median(yn / xn))

    X_hat = X_v / xn[:, None]
    Y_hat = Y_v / yn[:, None]

    max_r = min(int(rank), len(X_hat) - 1 if (deconfound_common and len(X_hat) > 3) else len(X_hat), X_hat.shape[1], Y_hat.shape[1])
    max_r = max(1, max_r)
    U_src = orthonormal_basis(X_hat, max_rank=max_r)
    U_dst = orthonormal_basis(Y_hat, max_rank=max_r)
    r_use = min(len(U_src), len(U_dst))
    U_src = U_src[:r_use].astype(np.float64)
    U_dst = U_dst[:r_use].astype(np.float64)

    Z_src = X_hat @ U_src.T  # (M_v, r)
    Z_dst = Y_hat @ U_dst.T  # (M_v, r)

    def _mean_row_cos(A: np.ndarray, B: np.ndarray) -> float:
        an = np.maximum(np.linalg.norm(A, axis=1), 1e-12)
        bn = np.maximum(np.linalg.norm(B, axis=1), 1e-12)
        return float(np.mean(np.sum(A * B, axis=1) / (an * bn)))

    unrot_cos = _mean_row_cos(Z_src, Z_dst)

    u_p, _, vt_p = np.linalg.svd(Z_src.T @ Z_dst, full_matrices=False)
    R = (u_p @ vt_p).astype(np.float64)
    proc_cos = _mean_row_cos(Z_src @ R, Z_dst)

    # Leave-one-anchor-out cross-validated cosine (measures true generalization to unseen concepts!)
    M_v = len(X_hat)
    loocv_list: List[float] = []
    if M_v >= 5:
        r_cv = min(r_use, M_v - 2)
        for hold_i in range(M_v):
            mask = np.ones(M_v, dtype=bool)
            mask[hold_i] = False
            u_s_cv = orthonormal_basis(X_hat[mask], max_rank=r_cv)
            u_d_cv = orthonormal_basis(Y_hat[mask], max_rank=r_cv)
            rc = min(len(u_s_cv), len(u_d_cv))
            u_s_cv, u_d_cv = u_s_cv[:rc], u_d_cv[:rc]
            up_c, _, vtp_c = np.linalg.svd((X_hat[mask] @ u_s_cv.T).T @ (Y_hat[mask] @ u_d_cv.T), full_matrices=False)
            R_cv = up_c @ vtp_c
            pred_y = ((X_hat[hold_i] @ u_s_cv.T) @ R_cv) @ u_d_cv
            p_nrm = float(np.linalg.norm(pred_y))
            if p_nrm > 1e-12:
                loocv_list.append(float(np.dot(pred_y / p_nrm, Y_hat[hold_i])))
    loocv_cos = float(np.mean(loocv_list)) if loocv_list else proc_cos

    return LayerGaugeMap(
        src_layer=int(src_layer),
        dst_layer=int(dst_layer),
        U_src=U_src,
        U_dst=U_dst,
        rotation=R,
        scale_ratio=scale_ratio,
        unrotated_cosine=round(unrot_cos, 4),
        procrustes_cosine=round(proc_cos, 4),
        loocv_cosine=round(loocv_cos, 4),
    )


@dataclass
class CrossModelLayerBridge:
    """Cross-architecture Stiefel + Procrustes translation bridge across disparate `(D_m, L_m)`."""

    src_model_tag: str
    dst_model_tag: str
    layer_maps: Dict[int, LayerGaugeMap]      # keyed by `dst_layer`
    anchor_names: Tuple[str, ...] = ()

    @property
    def dst_layers(self) -> List[int]:
        return sorted(self.layer_maps.keys())

    def diagnostics(self) -> Dict[str, Any]:
        unrot = [m.unrotated_cosine for m in self.layer_maps.values()]
        proc = [m.procrustes_cosine for m in self.layer_maps.values()]
        loocv = [m.loocv_cosine for m in self.layer_maps.values()]
        return {
            "src_model": self.src_model_tag,
            "dst_model": self.dst_model_tag,
            "num_anchors": len(self.anchor_names),
            "layer_pairs": {int(ld): int(m.src_layer) for ld, m in sorted(self.layer_maps.items())},
            "mean_unrotated_cosine": round(float(np.mean(unrot)) if unrot else 0.0, 4),
            "mean_procrustes_cosine": round(float(np.mean(proc)) if proc else 0.0, 4),
            "mean_loocv_cosine": round(float(np.mean(loocv)) if loocv else 0.0, 4),
        }

    @classmethod
    def fit_from_anchor_contrasts(
        cls,
        src_contrasts_by_layer: Mapping[int, np.ndarray],
        dst_contrasts_by_layer: Mapping[int, np.ndarray],
        layer_pairing: Mapping[int, int],
        *,
        src_views: Optional[ModelLayerViews] = None,
        dst_views: Optional[ModelLayerViews] = None,
        anchor_names: Sequence[str] = (),
        rank: int = 16,
        deconfound_common: bool = True,
    ) -> "CrossModelLayerBridge":
        maps: Dict[int, LayerGaugeMap] = {}
        for ld_raw, ls_raw in sorted(layer_pairing.items()):
            ld, ls = int(ld_raw), int(ls_raw)
            if ls not in src_contrasts_by_layer or ld not in dst_contrasts_by_layer:
                continue
            X = np.asarray(src_contrasts_by_layer[ls], dtype=np.float64)
            Y = np.asarray(dst_contrasts_by_layer[ld], dtype=np.float64)
            if src_views is not None:
                if ls in src_views.dyn_basis and len(src_views.dyn_basis[ls]):
                    X = project_off(X, src_views.dyn_basis[ls])
                if ls in src_views.sink_basis and len(src_views.sink_basis[ls]):
                    X = project_off(X, src_views.sink_basis[ls])
            if dst_views is not None:
                if ld in dst_views.dyn_basis and len(dst_views.dyn_basis[ld]):
                    Y = project_off(Y, dst_views.dyn_basis[ld])
                if ld in dst_views.sink_basis and len(dst_views.sink_basis[ld]):
                    Y = project_off(Y, dst_views.sink_basis[ld])
            maps[ld] = fit_layer_gauge_map(
                X,
                Y,
                src_layer=ls,
                dst_layer=ld,
                rank=rank,
                deconfound_common=deconfound_common,
            )
        if not maps:
            raise ValueError("No overlapping `(dst_layer, src_layer)` pairs found in anchor contrasts.")
        return cls(
            src_model_tag=src_views.model_tag if src_views is not None else "src",
            dst_model_tag=dst_views.model_tag if dst_views is not None else "dst",
            layer_maps=maps,
            anchor_names=tuple(str(a) for a in anchor_names),
        )

    @classmethod
    def fit_from_views(
        cls,
        core: SharedCore,
        src_views: ModelLayerViews,
        dst_views: ModelLayerViews,
        *,
        dst_layers: Optional[Sequence[int]] = None,
        extra_src_contrasts: Optional[Mapping[int, np.ndarray]] = None,
        extra_dst_contrasts: Optional[Mapping[int, np.ndarray]] = None,
        extra_anchor_names: Sequence[str] = (),
        rank: int = 16,
        deconfound_common: bool = True,
    ) -> "CrossModelLayerBridge":
        """Fit `CrossModelLayerBridge` directly from `(core, src_views, dst_views)` + optional extra anchors."""
        pairing = pair_semantic_layers(core, src_views, dst_views, dst_layers=dst_layers)
        needed_src = sorted(set(pairing.values()))
        needed_dst = sorted(pairing.keys())

        cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
        P_sty = (np.eye(core.k_ambient, dtype=np.float64) - cb.T @ cb) if cb.size > 0 else np.eye(core.k_ambient, dtype=np.float64)

        ds_rows: List[np.ndarray] = []
        a_names: List[str] = []
        for d_name in sorted(core.directions.keys()):
            ds = P_sty @ np.asarray(core.directions[d_name].delta_s, dtype=np.float64)
            if float(np.linalg.norm(ds)) > 1e-10:
                ds_rows.append(ds)
                a_names.append(d_name)

        if core.dials is not None and len(core.dials.names) > 0:
            u0 = core.dials.global_mean.astype(np.float32)
            with torch.no_grad():
                s0 = core.immerse(torch.as_tensor(u0[None, :], dtype=torch.float32))[0].detach().cpu().numpy().astype(np.float64)
                for dn in core.dials.names:
                    du = core.dials.direction(dn, unit="sd")
                    s1 = core.immerse(torch.as_tensor((u0 + du)[None, :], dtype=torch.float32))[0].detach().cpu().numpy().astype(np.float64)
                    ds = P_sty @ (s1 - s0)
                    if float(np.linalg.norm(ds)) > 1e-10:
                        ds_rows.append(ds)
                        a_names.append(f"dial:{dn}")

        if len(ds_rows) < 3 and not extra_src_contrasts:
            raise ValueError("Need at least 3 shared directions/dials or `extra_src_contrasts` to fit Procrustes bridge.")

        S_anc = np.stack(ds_rows, axis=0) if ds_rows else None
        src_c: Dict[int, np.ndarray] = {}
        dst_c: Dict[int, np.ndarray] = {}
        for ls in needed_src:
            parts = [S_anc @ src_views.A_layers[ls].T] if S_anc is not None else []
            if extra_src_contrasts and ls in extra_src_contrasts:
                parts.append(np.asarray(extra_src_contrasts[ls], dtype=np.float64))
            src_c[ls] = np.vstack(parts)
        for ld in needed_dst:
            parts = [S_anc @ dst_views.A_layers[ld].T] if S_anc is not None else []
            if extra_dst_contrasts and ld in extra_dst_contrasts:
                parts.append(np.asarray(extra_dst_contrasts[ld], dtype=np.float64))
            dst_c[ld] = np.vstack(parts)

        if extra_anchor_names:
            a_names.extend(str(x) for x in extra_anchor_names)

        return cls.fit_from_anchor_contrasts(
            src_c,
            dst_c,
            pairing,
            src_views=src_views,
            dst_views=dst_views,
            anchor_names=a_names,
            rank=rank,
            deconfound_common=deconfound_common,
        )

    def lift_layer_delta(
        self,
        dst_layer: int,
        delta_h_src: np.ndarray,
        *,
        src_views: Optional[ModelLayerViews] = None,
        dst_views: Optional[ModelLayerViews] = None,
        core: Optional[SharedCore] = None,
        protect_content: bool = True,
    ) -> np.ndarray:
        """Scrub `delta_h_src`, apply Stiefel-Procrustes lift into `dst_layer`, and scrub target sinks/nullspace."""
        ld = int(dst_layer)
        if ld not in self.layer_maps:
            raise KeyError(f"dst_layer {ld} not in CrossModelLayerBridge (available: {self.dst_layers}).")
        gmap = self.layer_maps[ld]
        ls = gmap.src_layer

        work = np.asarray(delta_h_src, dtype=np.float64)
        was_1d = work.ndim == 1
        X = np.atleast_2d(work)
        if src_views is not None:
            if ls in src_views.dyn_basis and len(src_views.dyn_basis[ls]):
                X = project_off(X, src_views.dyn_basis[ls])
            if ls in src_views.sink_basis and len(src_views.sink_basis[ls]):
                X = project_off(X, src_views.sink_basis[ls])

        Y = gmap.lift(X)
        if dst_views is not None:
            if ld in dst_views.dyn_basis and len(dst_views.dyn_basis[ld]):
                Y = project_off(Y, dst_views.dyn_basis[ld])
            if ld in dst_views.sink_basis and len(dst_views.sink_basis[ld]):
                Y = project_off(Y, dst_views.sink_basis[ld])
            if protect_content and core is not None and core.content_basis.numel() > 0 and ld in dst_views.A_layers:
                cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
                pushed = (cb @ np.linalg.pinv(dst_views.A_layers[ld])).astype(np.float32)
                if float(np.linalg.norm(pushed)) > 1e-6:
                    Y = project_off(Y, subspace_basis(list(pushed)).astype(np.float64))

        return Y[0] if was_1d else Y

    def lift_spatial_field(
        self,
        dst_layer: int,
        field_src: np.ndarray,
        *,
        src_hw: Optional[Tuple[int, int]] = None,
        dst_hw: Optional[Tuple[int, int]] = None,
        src_views: Optional[ModelLayerViews] = None,
        dst_views: Optional[ModelLayerViews] = None,
        core: Optional[SharedCore] = None,
        protect_content: bool = True,
    ) -> np.ndarray:
        """Lift a spatially varying `(P_src, D_src)` or `(H_s, W_s, D_src)` patch delta field into `dst_layer`."""
        arr = np.asarray(field_src, dtype=np.float64)
        was_3d = arr.ndim == 3
        if was_3d:
            hs, ws, d_s = arr.shape
            flat = arr.reshape(hs * ws, d_s)
            eff_src_hw = (hs, ws)
        else:
            flat = ensure_finite_2d(arr, name="field_src")
            if src_hw is not None:
                eff_src_hw = (int(src_hw[0]), int(src_hw[1]))
            else:
                side = int(round(math.sqrt(flat.shape[0])))
                eff_src_hw = (side, side)

        if dst_hw is not None and eff_src_hw != (int(dst_hw[0]), int(dst_hw[1])):
            t_grid = torch.as_tensor(flat.T.reshape(1, flat.shape[1], eff_src_hw[0], eff_src_hw[1]), dtype=torch.float32)
            t_up = F.interpolate(t_grid, size=(int(dst_hw[0]), int(dst_hw[1])), mode="bilinear", align_corners=False)
            flat = t_up.reshape(flat.shape[1], -1).T.numpy().astype(np.float64)
            out_hw = (int(dst_hw[0]), int(dst_hw[1]))
        else:
            out_hw = eff_src_hw

        lifted = self.lift_layer_delta(
            dst_layer,
            flat,
            src_views=src_views,
            dst_views=dst_views,
            core=core,
            protect_content=protect_content,
        )
        return lifted.reshape(out_hw[0], out_hw[1], -1) if was_3d else lifted

    def transfer_direction(
        self,
        core: SharedCore,
        src_views: ModelLayerViews,
        dst_views: ModelLayerViews,
        name: str,
        *,
        blend_shared: float = 0.35,
    ) -> Dict[int, float]:
        """Transfer a taught `ChartDirection` (including its off-core `q_free` fiber!) from `src_views` onto `dst_views.A_layers`.

        Without this bridge, partner models only receive `du_shared` inside the pre-calibrated `SharedCore`
        chart and lose the orthogonal `q_free` component stored in `src_views.A_layers`. Here we lift the
        teacher's exact empirical contrast `dh_src = src_views.A_layers[l_src] @ ds_new` through the
        orthogonal Procrustes Stiefel bridge into `dst_views.A_layers` via a rank-1 outer product that
        leaves all existing directions, dials, and `content_basis` invariant (`< 1e-13`).
        """
        if name not in core.directions:
            raise KeyError(f"Direction {name!r} not found in SharedCore.")
        cd = core.directions[name]
        K = int(core.k_ambient)
        cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
        P_sty = (np.eye(K, dtype=np.float64) - cb.T @ cb) if cb.size > 0 else np.eye(K, dtype=np.float64)

        u0 = core.dials.global_mean.astype(np.float32) if core.dials is not None else np.zeros(core.d_latent, dtype=np.float32)
        with torch.no_grad():
            s0_raw = core.immerse(torch.as_tensor(u0[None, :], dtype=torch.float32))[0].detach().cpu().numpy().astype(np.float64)
        s0_sty = P_sty @ s0_raw
        ds_new = P_sty @ np.asarray(cd.delta_s, dtype=np.float64)

        # Build protected subspace of all OTHER directions + dials + content_basis
        lock_rows: List[np.ndarray] = []
        if cb.size > 0:
            lock_rows.append(cb)
        if core.dials is not None and len(core.dials.names) > 0:
            with torch.no_grad():
                for dn in core.dials.names:
                    s1_d = (
                        core.immerse(torch.as_tensor((u0 + core.dials.direction(dn, unit="sd"))[None, :], dtype=torch.float32))[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    lock_rows.append((P_sty @ (s1_d - s0_raw))[None, :])
        for k_other, cd_other in core.directions.items():
            if k_other != name:
                lock_rows.append((P_sty @ np.asarray(cd_other.delta_s, dtype=np.float64))[None, :])

        B_used = orthonormal_basis(np.vstack(lock_rows)) if lock_rows else np.zeros((0, K), dtype=np.float64)
        P_unused = np.eye(K, dtype=np.float64) - (B_used.T @ B_used if B_used.size > 0 else 0.0)
        ds_free = P_unused @ ds_new
        free_n2 = float(np.dot(ds_free, ds_free))
        if free_n2 <= 1e-8:
            return {}

        updated_norms: Dict[int, float] = {}
        w_sh = float(np.clip(blend_shared, 0.0, 1.0))
        for ld, gmap in sorted(self.layer_maps.items()):
            if ld not in dst_views.A_layers or gmap.src_layer not in src_views.A_layers:
                continue
            ls = gmap.src_layer
            dh_src = src_views.A_layers[ls] @ ds_new
            dh_lifted = self.lift_layer_delta(
                ld,
                dh_src,
                src_views=src_views,
                dst_views=dst_views,
                core=core,
                protect_content=True,
            )
            A_old = dst_views.A_layers[ld]
            dh_shared_only = A_old @ ds_new
            dh_target = (1.0 - w_sh) * dh_lifted + w_sh * dh_shared_only

            h_mean0 = A_old @ s0_sty + dst_views.mu_layers[ld]
            A_upd = A_old + np.outer(dh_target - dh_shared_only, ds_free / free_n2)
            dst_views.A_layers[ld] = A_upd
            dst_views.mu_layers[ld] = h_mean0 - A_upd @ s0_sty
            updated_norms[ld] = round(float(np.linalg.norm(dh_target)), 4)

        return updated_norms

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, Any] = {}
        meta_layers: List[Dict[str, Any]] = []
        for ld, gm in sorted(self.layer_maps.items()):
            arrays[f"L{ld}_U_src"] = gm.U_src.astype(np.float32)
            arrays[f"L{ld}_U_dst"] = gm.U_dst.astype(np.float32)
            arrays[f"L{ld}_R"] = gm.rotation.astype(np.float32)
            meta_layers.append(
                {
                    "dst_layer": int(gm.dst_layer),
                    "src_layer": int(gm.src_layer),
                    "scale_ratio": float(gm.scale_ratio),
                    "unrotated_cosine": float(gm.unrotated_cosine),
                    "procrustes_cosine": float(gm.procrustes_cosine),
                    "loocv_cosine": float(gm.loocv_cosine),
                }
            )
        meta = {
            "kind": "CrossModelLayerBridge",
            "src_model_tag": self.src_model_tag,
            "dst_model_tag": self.dst_model_tag,
            "anchor_names": list(self.anchor_names),
            "layers": meta_layers,
        }
        arrays["meta_json"] = np.array(json.dumps(meta))
        np.savez_compressed(p, **arrays)
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "CrossModelLayerBridge":
        z = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        maps: Dict[int, LayerGaugeMap] = {}
        for item in meta["layers"]:
            ld = int(item["dst_layer"])
            maps[ld] = LayerGaugeMap(
                src_layer=int(item["src_layer"]),
                dst_layer=ld,
                U_src=np.asarray(z[f"L{ld}_U_src"], dtype=np.float64),
                U_dst=np.asarray(z[f"L{ld}_U_dst"], dtype=np.float64),
                rotation=np.asarray(z[f"L{ld}_R"], dtype=np.float64),
                scale_ratio=float(item["scale_ratio"]),
                unrotated_cosine=float(item["unrotated_cosine"]),
                procrustes_cosine=float(item["procrustes_cosine"]),
                loocv_cosine=float(item["loocv_cosine"]),
            )
        return cls(
            src_model_tag=str(meta["src_model_tag"]),
            dst_model_tag=str(meta["dst_model_tag"]),
            layer_maps=maps,
            anchor_names=tuple(meta.get("anchor_names", ())),
        )


# ---------------------------------------------------------------------------
# 3. Tier 2 — Spatial Object-Slot Simplex Bank, Procrustes Slot Gauge & Gate
# ---------------------------------------------------------------------------
class SpatialSlotGate:
    """Live callable spatial mask `(step, layer, rows) -> (P,)` in `[0, 1]` for `ChartPlan(spatial_mask=...)`."""

    needs_read_layer: bool = True

    def __init__(
        self,
        bank: "SpatialSlotBank",
        slot_name: str,
        *,
        smooth_sigma: float = 0.65,
        quantile_lo: float = 0.55,
        quantile_hi: float = 0.90,
        invert: bool = False,
    ) -> None:
        if slot_name not in bank.slot_names:
            raise KeyError(f"Unknown slot {slot_name!r} (available: {list(bank.slot_names)}).")
        self.bank = bank
        self.slot_name = str(slot_name)
        self.smooth_sigma = float(smooth_sigma)
        self.quantile_lo = float(quantile_lo)
        self.quantile_hi = float(quantile_hi)
        self.invert = bool(invert)
        self.last_mask: Optional[np.ndarray] = None

    def __call__(self, step: int, layer: int, rows: torch.Tensor) -> torch.Tensor:
        _ = (step, layer)
        mask_np = self.bank.score_patches(
            rows,
            self.slot_name,
            smooth_sigma=self.smooth_sigma,
            quantile_lo=self.quantile_lo,
            quantile_hi=self.quantile_hi,
        )
        if self.invert:
            mask_np = 1.0 - mask_np
        self.last_mask = mask_np
        return torch.as_tensor(mask_np, dtype=torch.float32, device=rows.device)


@dataclass
class SpatialSlotBank:
    """Deconfounded, sink-scrubbed object/entity slot simplex bank for localized patch steering & cross-model Procrustes transfer."""

    model_tag: str
    read_layer: int
    slot_names: Tuple[str, ...]
    prototypes: np.ndarray                      # (M_slots, D_l) unit-norm deconfounded slot directions
    sink_basis: Optional[np.ndarray] = None     # (r_sink, D_l) spatial sink scrubber
    common_centroid: Optional[np.ndarray] = None

    def index(self, slot_name: str) -> int:
        try:
            return self.slot_names.index(str(slot_name))
        except ValueError as exc:
            raise KeyError(f"Unknown slot {slot_name!r}; available={list(self.slot_names)}") from exc

    @classmethod
    def fit_from_prototypes(
        cls,
        raw_vectors: Mapping[str, np.ndarray],
        *,
        model_tag: str,
        read_layer: int,
        sink_basis: Optional[np.ndarray] = None,
        deconfound_common: bool = True,
    ) -> "SpatialSlotBank":
        names = tuple(raw_vectors.keys())
        if len(names) < 3:
            raise ValueError(f"SpatialSlotBank requires >= 3 concept slots to form a simplex; got {len(names)}.")
        mat = np.stack([np.asarray(raw_vectors[n], dtype=np.float64).reshape(-1) for n in names], axis=0)
        if sink_basis is not None and len(sink_basis) > 0:
            mat = project_off(mat, np.asarray(sink_basis, dtype=np.float64))
        centroid = mat.mean(axis=0)
        if deconfound_common:
            mat = mat - centroid[None, :]
        protos = np.stack([unit_vec(row) for row in mat], axis=0)
        return cls(
            model_tag=str(model_tag),
            read_layer=int(read_layer),
            slot_names=names,
            prototypes=protos,
            sink_basis=np.asarray(sink_basis, dtype=np.float64) if (sink_basis is not None and len(sink_basis)) else None,
            common_centroid=centroid,
        )

    @classmethod
    def calibrate_on_pipe(
        cls,
        pipe: Any,
        views: ModelLayerViews,
        slot_prompts: Mapping[str, Sequence[str]],
        *,
        adapter: Any = None,
        read_layer: Optional[int] = None,
        steps: int = 8,
        seed_base: int = 500,
    ) -> "SpatialSlotBank":
        """Calibrate `SpatialSlotBank` on `pipe` from `{slot_name: [prompt_1, prompt_2, ...]}` in ~2s on GPU."""
        rl = int(read_layer if read_layer is not None else views.chart_read_layer)
        raw_vecs: Dict[str, np.ndarray] = {}
        sb = views.sink_basis.get(rl)

        for idx, (s_name, p_list) in enumerate(slot_prompts.items()):
            grid = capture_unsteered_patch_grid(
                pipe,
                adapter,
                layers=[rl],
                prompts=list(p_list),
                steps=steps,
                seed_base=int(seed_base) + 31 * idx,
            )[rl]  # (N_p, T, P, D)
            # Use mid-to-late denoising steps where semantic object layout is sharpest
            t_lo = max(0, grid.shape[1] // 3)
            sub = grid[:, t_lo:, :, :].reshape(-1, grid.shape[-1]).astype(np.float64)
            if sb is not None and len(sb) > 0:
                sub = project_off(sub, sb)
            raw_vecs[str(s_name)] = sub.mean(axis=0)

        return cls.fit_from_prototypes(
            raw_vecs,
            model_tag=views.model_tag,
            read_layer=rl,
            sink_basis=sb,
            deconfound_common=True,
        )

    def score_patches(
        self,
        rows: Union[np.ndarray, torch.Tensor],
        slot_name: str,
        *,
        smooth_sigma: float = 0.65,
        quantile_lo: float = 0.55,
        quantile_hi: float = 0.90,
    ) -> np.ndarray:
        """Compute smooth `[0, 1]` per-patch spatial mask `(P,)` for `slot_name` via simplex margin."""
        s_idx = self.index(slot_name)
        arr = rows.detach().float().cpu().numpy().astype(np.float64) if isinstance(rows, torch.Tensor) else np.asarray(rows, dtype=np.float64)
        X = ensure_finite_2d(arr, name="rows")
        if self.sink_basis is not None and len(self.sink_basis) > 0:
            X = project_off(X, self.sink_basis)

        # Center across patches so uniform image-wide timestep/style offsets cancel out
        Xc = X - X.mean(axis=0, keepdims=True)
        norms = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-8)
        X_unit = Xc / norms

        sims = X_unit @ self.prototypes.T  # (P, M_slots)
        tgt_sim = sims[:, s_idx]
        other_cols = [j for j in range(sims.shape[1]) if j != s_idx]
        comp_sim = np.max(sims[:, other_cols], axis=1) if other_cols else np.zeros_like(tgt_sim)
        margin = tgt_sim - 0.5 * comp_sim

        P = len(margin)
        side = int(round(math.sqrt(P)))
        if float(smooth_sigma) > 0.0 and side * side == P and side >= 3:
            margin_2d = ndi.gaussian_filter(margin.reshape(side, side), sigma=float(smooth_sigma), mode="nearest")
            margin = margin_2d.reshape(P)

        lo = float(np.quantile(margin, float(np.clip(quantile_lo, 0.0, 0.95))))
        hi = float(np.quantile(margin, float(np.clip(quantile_hi, quantile_lo + 0.02, 1.0))))
        if hi - lo <= 1e-8:
            return np.zeros(P, dtype=np.float32)
        gate = np.clip((margin - lo) / (hi - lo), 0.0, 1.0)
        # Smoothstep S-curve `3t^2 - 2t^3` for artifact-free spatial transitions
        gate = gate * gate * (3.0 - 2.0 * gate)
        return gate.astype(np.float32)

    def make_gate(
        self,
        slot_name: str,
        *,
        smooth_sigma: float = 0.65,
        quantile_lo: float = 0.55,
        quantile_hi: float = 0.90,
        invert: bool = False,
    ) -> SpatialSlotGate:
        return SpatialSlotGate(
            self,
            slot_name,
            smooth_sigma=smooth_sigma,
            quantile_lo=quantile_lo,
            quantile_hi=quantile_hi,
            invert=invert,
        )

    def transfer_procrustes(
        self,
        dst_anchor_bank: "SpatialSlotBank",
        *,
        anchors: Optional[Sequence[str]] = None,
        rank: int = 8,
    ) -> Tuple["SpatialSlotBank", Dict[str, Any]]:
        """Transport ALL slots (including unseen slots absent from `dst_anchor_bank`!) into `dst_anchor_bank`'s model via SVD Procrustes.

        Directly resolves the orthogonal slot gauge transition `R = U_p V_p^T in O(r)` between disparate
        architectures where raw unrotated SVD slot similarity fails near zero.
        """
        shared = (
            [s for s in self.slot_names if s in dst_anchor_bank.slot_names]
            if anchors is None
            else [str(a) for a in anchors]
        )
        if len(shared) < 3:
            raise ValueError(f"Need >= 3 shared anchor slots for Procrustes gauge alignment; got {shared}.")

        X_anc = np.stack([self.prototypes[self.index(s)] for s in shared], axis=0)
        Y_anc = np.stack([dst_anchor_bank.prototypes[dst_anchor_bank.index(s)] for s in shared], axis=0)
        gmap = fit_layer_gauge_map(
            X_anc,
            Y_anc,
            src_layer=self.read_layer,
            dst_layer=dst_anchor_bank.read_layer,
            rank=rank,
            deconfound_common=False,  # prototypes are already common-mode-deconfounded unit vectors
        )

        # Lift every slot in `self` (both shared anchors and held-out unseen slots!) into dst space
        lifted_all = gmap.lift(self.prototypes)
        if dst_anchor_bank.sink_basis is not None and len(dst_anchor_bank.sink_basis) > 0:
            lifted_all = project_off(lifted_all, dst_anchor_bank.sink_basis)

        new_protos: List[np.ndarray] = []
        heldout_cosines: Dict[str, float] = {}
        for i, s_name in enumerate(self.slot_names):
            v_lifted = unit_vec(lifted_all[i])
            if s_name in dst_anchor_bank.slot_names and s_name not in shared:
                v_true = dst_anchor_bank.prototypes[dst_anchor_bank.index(s_name)]
                heldout_cosines[s_name] = round(float(np.dot(v_lifted, v_true)), 4)
            new_protos.append(v_lifted)

        transferred_bank = SpatialSlotBank(
            model_tag=dst_anchor_bank.model_tag,
            read_layer=dst_anchor_bank.read_layer,
            slot_names=self.slot_names,
            prototypes=np.stack(new_protos, axis=0),
            sink_basis=dst_anchor_bank.sink_basis,
            common_centroid=dst_anchor_bank.common_centroid,
        )
        report = {
            "src_model": self.model_tag,
            "dst_model": dst_anchor_bank.model_tag,
            "anchors_used": shared,
            "rank": gmap.rank,
            "unrotated_slot_cosine": gmap.unrotated_cosine,
            "procrustes_slot_cosine": gmap.procrustes_cosine,
            "loocv_slot_cosine": gmap.loocv_cosine,
            "heldout_slot_cosines": heldout_cosines,
        }
        return transferred_bank, report

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "kind": "SpatialSlotBank",
            "model_tag": self.model_tag,
            "read_layer": int(self.read_layer),
            "slot_names": list(self.slot_names),
        }
        payload: Dict[str, Any] = {
            "meta_json": np.array(json.dumps(meta)),
            "prototypes": self.prototypes.astype(np.float32),
        }
        if self.sink_basis is not None and len(self.sink_basis) > 0:
            payload["sink_basis"] = self.sink_basis.astype(np.float32)
        if self.common_centroid is not None:
            payload["common_centroid"] = self.common_centroid.astype(np.float32)
        np.savez_compressed(p, **payload)
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "SpatialSlotBank":
        z = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        return cls(
            model_tag=str(meta["model_tag"]),
            read_layer=int(meta["read_layer"]),
            slot_names=tuple(meta["slot_names"]),
            prototypes=np.asarray(z["prototypes"], dtype=np.float64),
            sink_basis=np.asarray(z["sink_basis"], dtype=np.float64) if "sink_basis" in z.files else None,
            common_centroid=np.asarray(z["common_centroid"], dtype=np.float64) if "common_centroid" in z.files else None,
        )
