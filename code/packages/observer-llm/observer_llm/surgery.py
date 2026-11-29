"""Observer- & Direction-Protected Mixed-Subspace Weight Surgery (`observer_llm.surgery`).

Connects `MultiObserverBundle` + `DirectionBank` directly to `unbundle.decompose_mixed_subspace`:
  1. **Exact Spherical RMSNorm Tangent Protection (`collect_layer_protected_subspaces`)**:
     Under `SINK_AWARE_SPHERICAL` steering (`||h'||_2 == ||h||_2`), `rms(h') == rms(h)` holds
     identically, so RMSNorm maps any residual-stream direction `u` linearly to `gamma * u`.
     Protecting `gamma * u` inside `U_keep` guarantees `(W - W_hat) @ U_keep == 0` up to FP16 across:
       - Multi-observer subspaces `V_obs[L_l]` and `SinkScrubber` bases,
       - Biorthogonal `DialBank` readout & steering axes and `LayerStats`,
       - `EpistemicReaderBank` recognition & abstention scales,
       - Arbitrary `DirectionBank` tracked concept & alignment directions (automatically
         compressed via skill-weighted orthonormal SVD when `N_l` exceeds the `U_keep` budget so
         core observer/steering axes are never crowded out).
  2. **True `uint8` Bit-Packed `INT{2,3,4}` Compression (`ObserverCompressedLinear` & `.npz`)**:
     Delegates decomposition and residual folding strictly to `unbundle.decompose_mixed_subspace`,
     replacing trunk `nn.Linear` projections with VRAM-packed `ObserverCompressedLinear` modules
     (or materializing in-place) at `~4.5x-4.8x` compression (`bits_priv=3`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

for _pkg_dir in ("multiobserver", "statedrive", "unbundle"):
    _sib = Path(__file__).resolve().parents[2] / _pkg_dir
    if _sib.is_dir() and str(_sib) not in sys.path:
        sys.path.insert(0, str(_sib))

from multiobserver import orthonormal_basis  # noqa: E402
from unbundle.optimize.compression import (  # noqa: E402
    PackedMixedMatrix,
    decompose_mixed_subspace,
    unpack_signed_int,
)

from .battery import build_observer_calibration_battery  # noqa: E402
from .bundle import MultiObserverBundle  # noqa: E402
from .directions import DirectionBank  # noqa: E402


@dataclass(frozen=True)
class SurgeryReport:
    """Summary of observer- & direction-protected `unbundle` weight surgery across a model."""

    model_name: str
    bits_priv: int
    group_size: int
    num_matrices: int
    bytes_fp16_total: int
    bytes_compressed_total: int
    compression_ratio_x: float
    effective_bits_per_weight: float
    max_protected_rel_error: float
    mean_protected_rel_error: float
    protected_ranks_by_layer: Dict[int, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "bits_priv": int(self.bits_priv),
            "group_size": int(self.group_size),
            "num_matrices": int(self.num_matrices),
            "mb_fp16": round(self.bytes_fp16_total / (1024.0 * 1024.0), 2),
            "mb_compressed": round(self.bytes_compressed_total / (1024.0 * 1024.0), 2),
            "compression_ratio_x": round(float(self.compression_ratio_x), 3),
            "effective_bits_per_weight": round(float(self.effective_bits_per_weight), 3),
            "max_protected_rel_error": float(self.max_protected_rel_error),
            "mean_protected_rel_error": float(self.mean_protected_rel_error),
            "protected_ranks_by_layer": {int(k): int(v) for k, v in self.protected_ranks_by_layer.items()},
        }


def collect_layer_protected_subspaces(
    bundle: MultiObserverBundle,
    layer_idx: int,
    *,
    norm_weight: Optional[np.ndarray] = None,
    extra_direction_banks: Sequence[DirectionBank] = (),
    max_total_rank: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], List[np.ndarray]]:
    """Collect `(shared_in_basis [D, r_sh], pinned_in_dirs [List[(D,)]])` in post-norm input coordinates.

    Applies exact spherical RMSNorm scaling `gamma * u` when `norm_weight` (`gamma`) is provided, and
    orders core observer/steering subspaces ahead of arbitrary-count `DirectionBank` axes so `U_keep`
    never truncates `V_obs` or `DialBank` even when tracking hundreds of directions on one layer.
    """
    d_hid = int(bundle.hidden_size)
    lyr = int(layer_idx)
    gamma = (
        np.asarray(norm_weight, dtype=np.float64).reshape(d_hid)
        if norm_weight is not None
        else np.ones(d_hid, dtype=np.float64)
    )
    cap_keep = int(max_total_rank) if max_total_rank is not None else max(4, min(d_hid // 6, 128))

    # 1. High-priority pinned epistemic & steering vectors
    core_pins: List[np.ndarray] = []
    for sc_ep in bundle.epistemic_bank.scales.values():
        if int(sc_ep.layer) == lyr and len(sc_ep.direction) == d_hid:
            core_pins.append((gamma * np.asarray(sc_ep.direction, dtype=np.float64)).astype(np.float32))

    for st_map in bundle.axis_stats.values():
        if lyr in st_map:
            st = st_map[lyr]
            if len(st.whole_dir) == d_hid:
                core_pins.append((gamma * np.asarray(st.whole_dir, dtype=np.float64)).astype(np.float32))
            if len(st.null_dir) == d_hid:
                core_pins.append((gamma * np.asarray(st.null_dir, dtype=np.float64)).astype(np.float32))

    # 2. Core multi-observer (`V_obs`, `SinkScrubber`) & biorthogonal `DialBank` subspace
    shared_cols: List[np.ndarray] = []
    nm = f"L{lyr}"
    if nm in bundle.V_obs:
        V_m = np.asarray(bundle.V_obs[nm], dtype=np.float64)
        if V_m.shape[0] == d_hid:
            shared_cols.append(gamma[:, None] * V_m)
    if nm in bundle.scrubbers:
        sc = bundle.scrubbers[nm]
        if sc.sink_basis_ is not None and sc.n_sinks_ > 0 and sc.sink_basis_.shape[1] == d_hid:
            shared_cols.append(gamma[:, None] * np.asarray(sc.sink_basis_, dtype=np.float64).T)
    if lyr in bundle.layer_dials:
        db = bundle.layer_dials[lyr]
        if db.dim == d_hid:
            shared_cols.append(gamma[:, None] * np.asarray(db.biorthogonal_dirs, dtype=np.float64))
            shared_cols.append(gamma[:, None] * np.asarray(db.readout_filters, dtype=np.float64))

    shared_basis: Optional[np.ndarray] = None
    r_shared = 0
    if shared_cols:
        shared_basis = orthonormal_basis(np.hstack(shared_cols), rows=False).astype(np.float32)
        r_shared = int(shared_basis.shape[1])

    # 3. Full `k`-D Stiefel charts `Q` of all curved/helical/coupled `ManifoldLocus` entries at `layer_idx`
    all_banks: List[DirectionBank] = []
    if bundle.direction_bank is not None:
        all_banks.append(bundle.direction_bank)
    all_banks.extend(extra_direction_banks)

    chart_rows: List[np.ndarray] = []
    chart_weights: List[float] = []
    for dbank in all_banks:
        if dbank.hidden_size != d_hid:
            continue
        sc_l = dbank.scrubbers.get(lyr)
        Q_s = (
            np.asarray(sc_l.sink_basis_, dtype=np.float64)
            if (sc_l is not None and sc_l.sink_basis_ is not None and sc_l.n_sinks_ > 0)
            else None
        )
        for loc in dbank.loci.values():
            if int(loc.layer) == lyr:
                Q_pk = np.asarray(loc.Q, dtype=np.float64)  # (k, D)
                Q_eff = (Q_pk - (Q_pk @ Q_s.T) @ Q_s) if Q_s is not None else Q_pk
                w_loc = max(0.1, 2.0 * float(loc.cv_auroc) - 1.0)
                for r_i in range(Q_eff.shape[0]):
                    chart_rows.append(gamma * Q_eff[r_i])
                    chart_weights.append(w_loc)
            if loc.final_layer is not None and int(loc.final_layer) == lyr and loc.final_Q is not None:
                Q_fn = np.asarray(loc.final_Q, dtype=np.float64)
                Qf_eff = (Q_fn - (Q_fn @ Q_s.T) @ Q_s) if Q_s is not None else Q_fn
                wf_loc = max(0.1, 2.0 * float(loc.cv_final_auroc) - 1.0)
                for r_i in range(Qf_eff.shape[0]):
                    chart_rows.append(gamma * Qf_eff[r_i])
                    chart_weights.append(wf_loc)

    # Guarantee tracked manifold charts up to `cap_keep // 2` columns even when `r_shared` is dense
    dir_budget = max(min(len(chart_rows), max(4, cap_keep // 2)), cap_keep - r_shared - len(core_pins) - 2)
    if chart_rows:
        if len(chart_rows) <= dir_budget:
            for dv in chart_rows:
                core_pins.append(dv.astype(np.float32))
        else:
            weighted = np.stack(
                [w * (v / max(float(np.linalg.norm(v)), 1e-12)) for v, w in zip(chart_rows, chart_weights)],
                axis=0,
            )
            _u_svd, s_svd, vt_svd = np.linalg.svd(weighted, full_matrices=False)
            keep_n = min(dir_budget, int(np.sum(s_svd > 1e-6 * max(float(s_svd[0]), 1e-12))))
            for r_i in range(keep_n):
                core_pins.append(vt_svd[r_i].astype(np.float32))

    return shared_basis, core_pins


def compress_linear_weight(
    W: np.ndarray,
    X_in: np.ndarray,
    *,
    bundle: Optional[MultiObserverBundle] = None,
    layer_idx: Optional[int] = None,
    norm_weight: Optional[np.ndarray] = None,
    extra_direction_banks: Sequence[DirectionBank] = (),
    bits_priv: int = 3,
    k_pca_extra: int = 16,
    group_size: int = 128,
    sink_mult: float = 2.5,
) -> Tuple[PackedMixedMatrix, float, int]:
    """Compress a single `(d_out, d_in)` weight matrix via `unbundle.decompose_mixed_subspace`.

    Returns `(packed_matrix, protected_rel_error, protected_rank)`.
    """
    W32 = np.asarray(W, dtype=np.float32)
    d_out, d_in = W32.shape
    X2d = np.asarray(X_in, dtype=np.float32).reshape(-1, d_in)

    norms = np.linalg.norm(X2d, axis=1)
    med = max(float(np.median(norms)), 1e-8)
    sink_mask = (norms > float(sink_mult) * med) if len(X2d) >= 8 else np.zeros(len(X2d), dtype=bool)
    if 0 < int(np.sum(sink_mask)) < len(X2d) - 4:
        X_sink: Optional[np.ndarray] = X2d[sink_mask]
        X_nonsink = X2d[~sink_mask]
    else:
        X_sink = X2d[:1] if len(X2d) >= 4 else None
        X_nonsink = X2d[1:] if len(X2d) >= 4 else X2d

    shared_basis: Optional[np.ndarray] = None
    pins: List[np.ndarray] = []
    if bundle is not None and layer_idx is not None and d_in == int(bundle.hidden_size):
        shared_basis, pins = collect_layer_protected_subspaces(
            bundle,
            int(layer_idx),
            norm_weight=norm_weight,
            extra_direction_banks=extra_direction_banks,
        )

    packed = decompose_mixed_subspace(
        W32,
        X_nonsink,
        X_sink=X_sink,
        shared_in_basis=shared_basis,
        pinned_in_dirs=pins if pins else None,
        bits_priv=int(bits_priv),
        k_pca_extra=int(k_pca_extra),
        group_size=int(group_size),
    )

    k_keep = int(packed.R_keep.shape[0])
    if k_keep > 0:
        U_keep = packed.R_keep.astype(np.float32).T  # (d_in, k_keep)
        W_hat = packed.materialize(dtype=np.float32)
        num = float(np.linalg.norm((W32 - W_hat) @ U_keep))
        den = max(float(np.linalg.norm(W32 @ U_keep)), 1e-8)
        rel_err = num / den
    else:
        rel_err = 0.0
    return packed, rel_err, k_keep


def _unpack_signed_int_torch(packed_u8: Any, shape: Tuple[int, int], bits: int) -> Any:
    """Pure-PyTorch GPU bitwise unpacker matching `unbundle.unpack_signed_int` identically."""
    import torch

    d_out, d_in = int(shape[0]), int(shape[1])
    n = d_out * d_in
    p = packed_u8.reshape(-1)
    offset = 1 << (int(bits) - 1)

    if bits == 4:
        u = torch.stack([p & 0x0F, (p >> 4) & 0x0F], dim=1).reshape(-1)[:n]
    elif bits == 2:
        u = torch.stack([p & 0x03, (p >> 2) & 0x03, (p >> 4) & 0x03, (p >> 6) & 0x03], dim=1).reshape(-1)[:n]
    elif bits == 3:
        g = p.reshape(-1, 3)
        b0, b1, b2 = g[:, 0], g[:, 1], g[:, 2]
        u = torch.stack(
            [
                b0 & 0x07,
                (b0 >> 3) & 0x07,
                ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2),
                (b1 >> 1) & 0x07,
                (b1 >> 4) & 0x07,
                ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1),
                (b2 >> 2) & 0x07,
                (b2 >> 5) & 0x07,
            ],
            dim=1,
        ).reshape(-1)[:n]
    else:
        raise ValueError(f"Unsupported bit-width {bits}; expected 2, 3, or 4.")
    return (u.to(torch.int16) - offset).reshape(d_out, d_in)


def make_compressed_linear_module(
    packed: PackedMixedMatrix,
    *,
    bias: Optional[Any] = None,
    device: Any = "cpu",
    compute_dtype: Any = None,
) -> Any:
    """Wrap a `PackedMixedMatrix` into a VRAM-packed `torch.nn.Module` (`uint8` + `FP16` `L_keep`/`R_keep`)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    dt = compute_dtype if compute_dtype is not None else torch.float16

    class ObserverCompressedLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.out_features, self.in_features = int(packed.shape[0]), int(packed.shape[1])
            self.bits_priv = int(packed.bits_priv)
            self.group_size = int(packed.group_size)
            self.register_buffer("L_keep", torch.as_tensor(packed.L_keep, dtype=torch.float16, device=device))
            self.register_buffer("R_keep", torch.as_tensor(packed.R_keep, dtype=torch.float16, device=device))
            self.register_buffer("packed_q_priv", torch.as_tensor(packed.packed_q_priv, dtype=torch.uint8, device=device))
            self.register_buffer("scale_priv", torch.as_tensor(packed.scale_priv, dtype=torch.float16, device=device))
            if bias is not None:
                self.register_buffer("bias", bias.detach().to(device=device, dtype=dt))
            else:
                self.bias = None

        def materialize_weight(self, dtype: Any = None) -> Any:
            out_dt = dtype if dtype is not None else dt
            q = _unpack_signed_int_torch(self.packed_q_priv, (self.out_features, self.in_features), self.bits_priv).to(out_dt)
            scales = self.scale_priv.to(out_dt).repeat_interleave(self.group_size, dim=1)[:, : self.in_features]
            if scales.shape[1] < self.in_features:
                pad = self.in_features - scales.shape[1]
                scales = torch.cat([scales, self.scale_priv[:, -1:].to(out_dt).expand(-1, pad)], dim=1)
            w_priv = q * scales
            if self.L_keep.shape[1] > 0:
                return w_priv + (self.L_keep.to(out_dt) @ self.R_keep.to(out_dt))
            return w_priv

        def forward(self, x: Any) -> Any:
            w = self.materialize_weight(dtype=x.dtype)
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, w, b)

    return ObserverCompressedLinear()


def _find_block_norm_weight(block: Any, proj_name: str, hidden_size: int) -> Optional[np.ndarray]:
    if proj_name in ("q_proj", "k_proj", "v_proj"):
        cand_names = ("input_layernorm", "attn_norm", "ln_1", "norm1", "operator_norm")
    elif proj_name in ("gate_proj", "up_proj", "fc1", "w1", "w3"):
        cand_names = ("post_attention_layernorm", "ffn_norm", "mlp_norm", "ln_2", "norm2")
    else:
        return None
    for nm in cand_names:
        mod = getattr(block, nm, None)
        w = getattr(mod, "weight", None)
        if w is not None and w.numel() == hidden_size:
            return w.detach().float().cpu().numpy().reshape(hidden_size)
    return None


def compress_runner_weights(
    runner: Any,
    bundle: MultiObserverBundle,
    *,
    extra_direction_banks: Sequence[DirectionBank] = (),
    bits_priv: int = 3,
    k_pca_extra: int = 16,
    group_size: int = 128,
    layers: Optional[Sequence[int]] = None,
    include_projections: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    calibration_texts: Optional[Sequence[str]] = None,
    max_cal_tokens: int = 2048,
    materialize_in_place: bool = False,
) -> Tuple[Dict[str, PackedMixedMatrix], SurgeryReport]:
    """Compress `runner`'s Transformer block `nn.Linear` weights with `unbundle.decompose_mixed_subspace`
    while protecting `bundle` (observers, dials, epistemic scales, and all tracked `DirectionBank` axes) in FP16.
    """
    import torch
    import torch.nn as nn

    target_layers = sorted(int(x) for x in layers) if layers is not None else list(range(int(runner.n_layer)))
    proj_allow = set(include_projections)

    if calibration_texts is not None:
        texts = list(calibration_texts)
    else:
        bat = build_observer_calibration_battery()
        texts = [f"{s.user}\n{s.assistant}" for s in bat[:24]]

    tok_batches: List[List[int]] = []
    for txt in texts:
        ids = list(runner.tok.encode(txt, add_special_tokens=True))[:128]
        if ids:
            tok_batches.append(ids)

    packed_dict: Dict[str, PackedMixedMatrix] = {}
    rel_errors: List[float] = []
    ranks_by_layer: Dict[int, int] = {}
    bytes_fp16 = 0
    bytes_comp = 0

    # Capture pre-projection activations across ALL target layers in ONE single forward pass (`28x` faster!)
    layer_linears: Dict[int, List[Tuple[str, Any, str, nn.Linear]]] = {}
    in_buffers: Dict[Tuple[int, str], List[np.ndarray]] = {}
    input_alias: Dict[Tuple[int, str], Tuple[int, str]] = {}
    handles = []

    for lyr in target_layers:
        block = runner.layers[lyr]
        linears: List[Tuple[str, Any, str, nn.Linear]] = []
        for sub_path, mod in block.named_modules():
            if isinstance(mod, nn.Linear):
                leaf = sub_path.split(".")[-1]
                if not proj_allow or leaf in proj_allow:
                    parent_path = ".".join(sub_path.split(".")[:-1])
                    parent_mod = block.get_submodule(parent_path) if parent_path else block
                    linears.append((sub_path, parent_mod, leaf, mod))
        if not linears:
            continue
        layer_linears[lyr] = linears

        seen_parents: Dict[int, Tuple[int, str]] = {}
        for sub_path, parent_mod, leaf, mod in linears:
            is_qkv = leaf in ("q_proj", "k_proj", "v_proj")
            is_gu = leaf in ("gate_proj", "up_proj")
            g_hash = hash((lyr, id(parent_mod), int(mod.in_features), is_qkv, is_gu))
            if (is_qkv or is_gu) and g_hash in seen_parents:
                input_alias[(lyr, sub_path)] = seen_parents[g_hash]
                continue
            key = (lyr, sub_path)
            if is_qkv or is_gu:
                seen_parents[g_hash] = key
            input_alias[key] = key
            in_buffers[key] = []

            def _mk_pre(buf_key: Tuple[int, str]):
                def _pre(_m: Any, args: Tuple[Any, ...]) -> None:
                    if not args:
                        return
                    cur_rows = sum(arr.shape[0] for arr in in_buffers[buf_key])
                    if cur_rows >= max_cal_tokens:
                        return
                    x = args[0].detach().reshape(-1, args[0].shape[-1])
                    take = min(int(x.shape[0]), max_cal_tokens - cur_rows)
                    in_buffers[buf_key].append(x[:take].float().cpu().numpy())
                return _pre

            handles.append(mod.register_forward_pre_hook(_mk_pre(key)))

    try:
        if handles:
            with torch.inference_mode():
                for ids in tok_batches:
                    inp_t = torch.tensor([ids], device=runner.dev, dtype=torch.long)
                    _ = runner.model(input_ids=inp_t, use_cache=False)
                    if all(sum(a.shape[0] for a in bufs) >= max_cal_tokens for bufs in in_buffers.values()):
                        break
    finally:
        for h in handles:
            h.remove()

    stacked_in = {k: np.concatenate(v, axis=0) for k, v in in_buffers.items() if v}

    for lyr, linears in layer_linears.items():
        block = runner.layers[lyr]
        max_rank_l = 0
        for sub_path, parent_mod, leaf, mod in linears:
            src_key = input_alias[(lyr, sub_path)]
            if src_key not in stacked_in:
                continue
            X_in = stacked_in[src_key]
            W_np = mod.weight.detach().float().cpu().numpy()
            norm_w = _find_block_norm_weight(block, leaf, int(bundle.hidden_size))
            packed, rel_err, k_keep = compress_linear_weight(
                W_np,
                X_in,
                bundle=bundle,
                layer_idx=lyr,
                norm_weight=norm_w,
                extra_direction_banks=extra_direction_banks,
                bits_priv=bits_priv,
                k_pca_extra=k_pca_extra,
                group_size=group_size,
            )
            full_key = f"layers.{lyr}.{sub_path}"
            packed_dict[full_key] = packed
            rel_errors.append(rel_err)
            max_rank_l = max(max_rank_l, k_keep)
            bytes_fp16 += packed.nbytes_fp16_dense
            bytes_comp += packed.nbytes_compressed

            if materialize_in_place:
                w_hat = torch.as_tensor(
                    packed.materialize(dtype=np.float32),
                    device=mod.weight.device,
                    dtype=mod.weight.dtype,
                )
                mod.weight.data.copy_(w_hat)
            else:
                comp_mod = make_compressed_linear_module(
                    packed,
                    bias=mod.bias,
                    device=mod.weight.device,
                    compute_dtype=mod.weight.dtype,
                )
                setattr(parent_mod, leaf, comp_mod)

        ranks_by_layer[lyr] = max_rank_l

    ratio = float(bytes_fp16) / max(float(bytes_comp), 1.0)
    total_weights = max(bytes_fp16 // 2, 1)
    eff_bits = (8.0 * float(bytes_comp)) / float(total_weights)
    report = SurgeryReport(
        model_name=bundle.model_name,
        bits_priv=int(bits_priv),
        group_size=int(group_size),
        num_matrices=len(packed_dict),
        bytes_fp16_total=int(bytes_fp16),
        bytes_compressed_total=int(bytes_comp),
        compression_ratio_x=ratio,
        effective_bits_per_weight=eff_bits,
        max_protected_rel_error=max(rel_errors) if rel_errors else 0.0,
        mean_protected_rel_error=float(np.mean(rel_errors)) if rel_errors else 0.0,
        protected_ranks_by_layer=ranks_by_layer,
    )
    return packed_dict, report


def save_surgery_npz(
    path: Union[str, Path],
    packed_weights: Mapping[str, PackedMixedMatrix],
    report: Optional[SurgeryReport] = None,
) -> Path:
    """Save `PackedMixedMatrix` dictionary (`uint8` bit-packed + `FP16` `U_keep`) to a pickle-free `.npz`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(packed_weights.keys())
    entries = []
    buf: Dict[str, Any] = {}
    for idx, k in enumerate(keys):
        pm = packed_weights[k]
        entries.append(
            {
                "name": k,
                "shape": [int(pm.shape[0]), int(pm.shape[1])],
                "bits_priv": int(pm.bits_priv),
                "group_size": int(pm.group_size),
            }
        )
        buf[f"w_{idx}_L"] = pm.L_keep
        buf[f"w_{idx}_R"] = pm.R_keep
        buf[f"w_{idx}_q"] = pm.packed_q_priv
        buf[f"w_{idx}_s"] = pm.scale_priv

    meta = {
        "format": "observer_llm.WeightSurgery.v1",
        "entries": entries,
        "report": report.to_dict() if report is not None else None,
    }
    buf["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(p, **buf)
    return p


def load_surgery_npz(path: Union[str, Path]) -> Tuple[Dict[str, PackedMixedMatrix], Optional[Dict[str, Any]]]:
    """Load `PackedMixedMatrix` dictionary from a pickle-free `.npz` (`allow_pickle=False`)."""
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"].item()))
        out: Dict[str, PackedMixedMatrix] = {}
        for idx, ent in enumerate(meta["entries"]):
            sh = (int(ent["shape"][0]), int(ent["shape"][1]))
            out[str(ent["name"])] = PackedMixedMatrix(
                L_keep=z[f"w_{idx}_L"].astype(np.float16),
                R_keep=z[f"w_{idx}_R"].astype(np.float16),
                packed_q_priv=z[f"w_{idx}_q"].astype(np.uint8),
                scale_priv=z[f"w_{idx}_s"].astype(np.float16),
                shape=sh,
                bits_priv=int(ent["bits_priv"]),
                group_size=int(ent["group_size"]),
            )
        return out, meta.get("report")


__all__ = [
    "PackedMixedMatrix",
    "SurgeryReport",
    "collect_layer_protected_subspaces",
    "compress_linear_weight",
    "compress_runner_weights",
    "load_surgery_npz",
    "make_compressed_linear_module",
    "save_surgery_npz",
    "unpack_signed_int",
]
