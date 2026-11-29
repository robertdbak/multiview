"""Long-Context Operator Calculus & Pontryagin Adjoint Horizon (`observer_llm.long_context`).

Bridges `llm_cartography.long_context` directly into `MultiObserverLLMEngine` with zero duplicated
linear/spectral algebra, zero synthetic needles, and zero model-specific lens tables:

  1. **Continuous Pontryagin Adjoint Co-State Horizon (`compute_pontryagin_horizon_on_engine`)**:
     Evaluates `P_l(T, s) = E_v[ || d <v, W_l^T h_l(T-1)> / d x_0(s) ||_2^2 ]` across all prompt
     positions `s in [0 .. T-1]`, reporting Shannon effective horizon `H_eff`, Primacy Sink `<64t`
     mass, Interior Middle-50% mass, Local Recency `256t` mass, and per-segment relative attention
     gain (flagging neglected `"dead_zone"` middle segments ready for `0`-token `KVCartridge` baking).
  2. **Single-Pass Unlabeled Passage Dynamics Audit (`audit_passage_dynamics_on_engine`)**:
     Slices `n_windows` token bands across all `L` transformer blocks in one early-exit forward pass
     (skipping `lm_head` logit materialization) and computes:
       - `ManifoldGuard` off-manifold Mahalanobis OOD z-scores (`catches RoPE cliffs & context blowups`),
       - Analytical Softmax `Sink+Entropy` drift law (`fit_sink_entropy_law`) & `SinkScrubber` removal,
       - Cross-layer `Koopman` step innovation (`1 - R^2_OOF(H_{l-1} -> H_l)`),
       - Single-model Theorem 1 Three-Cornered Hat layer identifiability (`solo_layer_tch_curve`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

for _pkg_dir in ("multiobserver", "statedrive", "llm-cartography"):
    _sib = Path(__file__).resolve().parents[2] / _pkg_dir
    if _sib.is_dir() and str(_sib) not in sys.path:
        sys.path.insert(0, str(_sib))

from llm_cartography.long_context import (  # noqa: E402
    fit_sink_entropy_law,
    fit_sink_scrubber_subspace,
    koopman_layer_innovation,
    manifold_guard_scores,
    project_off_subspace,
    solo_layer_tch_curve,
    summarize_pontryagin_density,
)
from multiobserver import orthonormal_basis  # noqa: E402
from statedrive.torch_hooks import find_transformer_layers  # noqa: E402


class _EarlyLayerExit(Exception):
    """Internal control-flow signal aborting forward execution right after capturing the target layer."""


def infer_layer_operator_types(runner: Any) -> List[str]:
    """Infer per-layer operator kind (`full_attention`, `linear_attention`, `sliding_attention`, `short_conv`)."""
    layers = getattr(runner, "layers", None)
    if layers is None and getattr(runner, "model", None) is not None:
        layers = find_transformer_layers(runner.model)
    n_layers = len(layers) if layers is not None else 0
    if n_layers == 0:
        return []

    mdl = getattr(runner, "model", None)
    cfg = getattr(mdl, "config", None)
    txt_cfg = getattr(cfg, "text_config", None) or cfg
    cfg_types = getattr(txt_cfg, "layer_types", None)
    if isinstance(cfg_types, (list, tuple)) and len(cfg_types) == n_layers:
        return [str(t) for t in cfg_types]

    sliding_win = getattr(txt_cfg, "sliding_window", None)
    out: List[str] = []
    for idx, blk in enumerate(layers):
        child_names = " ".join(nm.lower() for nm, _ in blk.named_children())
        cls_name = type(blk).__name__.lower()
        joined = f"{cls_name} {child_names}"
        if any(k in joined for k in ("linear_attn", "deltanet", "gated_delta", "mamba", "rwkv", "gla")):
            out.append("linear_attention")
        elif any(k in joined for k in ("shortconv", "short_conv", "conv_mixer", "hyena")):
            out.append("short_conv")
        elif "sliding" in joined or (
            sliding_win is not None
            and getattr(getattr(blk, "self_attn", None), "is_sliding", False)
        ):
            out.append("sliding_attention")
        else:
            _ = idx
            out.append("full_attention")
    return out


def select_default_horizon_layer(bundle: Any, operator_types: Sequence[str], n_layers: int) -> int:
    """Pick an interior `full_attention` observer layer for global horizon probing."""
    obs_layers = [int(l) for l in getattr(bundle, "observer_layers", ()) if 0 <= int(l) < n_layers]
    full_attn_obs = [
        l for l in obs_layers if l < len(operator_types) and operator_types[l] == "full_attention"
    ]
    if full_attn_obs:
        return full_attn_obs[len(full_attn_obs) // 2]
    full_attn_all = [
        i for i, op in enumerate(operator_types[:n_layers]) if op == "full_attention"
    ]
    if full_attn_all:
        return full_attn_all[(2 * len(full_attn_all)) // 3]
    if obs_layers:
        return obs_layers[len(obs_layers) // 2]
    return max(0, min(n_layers - 1, (2 * n_layers) // 3))


def _resolve_input_embedding_module(model: Any) -> Any:
    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        emb = get_emb()
        if emb is not None:
            return emb
    for path in ("model.embed_tokens", "model.language_model.embed_tokens", "embed_tokens", "transformer.wte"):
        cur = model
        ok = True
        for attr in path.split("."):
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and cur is not None:
            return cur
    raise RuntimeError(f"Could not locate input embedding module on {type(model).__name__}.")


def _encode_text_with_spans(
    tok: Any,
    text: str,
    *,
    max_len: int,
) -> Tuple[List[int], Optional[np.ndarray]]:
    """Encode `text` up to `max_len` tokens, returning `(token_ids, char_offsets_or_None)`."""
    try:
        enc = tok(
            text,
            truncation=True,
            max_length=int(max_len),
            return_offsets_mapping=True,
            add_special_tokens=True,
        )
        ids = [int(x) for x in enc["input_ids"]]
        offs = np.asarray(enc["offset_mapping"], dtype=np.int64)
        if len(offs) == len(ids):
            return ids, offs
        return ids, None
    except Exception:
        try:
            ids = [int(x) for x in tok.encode(text, add_special_tokens=True)][: int(max_len)]
        except TypeError:
            ids = [int(x) for x in tok.encode(text)][: int(max_len)]
        return ids, None


def _build_layer_readout_subspace(
    bundle: Any,
    layer_idx: int,
    hidden_size: int,
    *,
    n_probes: int = 4,
    bos_vec: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build an orthonormal `(D, m_probes)` sink-scrubbed readout matrix `P_l` at `layer_idx`."""
    nm = f"L{layer_idx}"
    rng = np.random.default_rng(104729 + int(layer_idx) * 131)
    m_req = max(1, min(int(n_probes), int(hidden_size)))

    if bundle is not None and nm in getattr(bundle, "V_obs", {}):
        V_m = np.asarray(bundle.V_obs[nm], dtype=np.float64)
        sc = bundle.scrubbers.get(nm)
        if sc is not None and getattr(sc, "sink_basis_", None) is not None and getattr(sc, "n_sinks_", 0) > 0:
            Q_s = np.asarray(sc.sink_basis_, dtype=np.float64)
            V_m = V_m - Q_s.T @ (Q_s @ V_m)
        Q_v = orthonormal_basis(V_m.T, rows=True)  # (r, D)
        if Q_v.shape[0] >= 1:
            m_use = min(m_req, Q_v.shape[0])
            rand_mix, _ = np.linalg.qr(rng.standard_normal((Q_v.shape[0], m_use)))
            return np.ascontiguousarray((Q_v.T @ rand_mix[:, :m_use]), dtype=np.float64)

    raw_dirs = rng.standard_normal((hidden_size, m_req + 2))
    db = getattr(bundle, "direction_bank", None) if bundle is not None else None
    if db is not None and int(layer_idx) in getattr(db, "scrubbers", {}):
        sc_d = db.scrubbers[int(layer_idx)]
        if getattr(sc_d, "sink_basis_", None) is not None and getattr(sc_d, "n_sinks_", 0) > 0:
            Q_sd = np.asarray(sc_d.sink_basis_, dtype=np.float64)
            raw_dirs = raw_dirs - Q_sd.T @ (Q_sd @ raw_dirs)
    if bos_vec is not None:
        b_v = np.asarray(bos_vec, dtype=np.float64).reshape(-1)
        bn = float(np.linalg.norm(b_v))
        if bn > 1e-12:
            u_b = b_v / bn
            raw_dirs = raw_dirs - np.outer(u_b, u_b @ raw_dirs)

    Q_cols, _ = np.linalg.qr(raw_dirs)
    return np.ascontiguousarray(Q_cols[:, :m_req], dtype=np.float64)


def summarize_segment_sensitivity(
    text: str,
    token_ids: Sequence[int],
    energy_by_token: np.ndarray,
    *,
    offsets: Optional[np.ndarray] = None,
    tok: Any = None,
    max_segments: int = 10,
) -> List[Dict[str, Any]]:
    """Partition `0 .. T-1` into contiguous text segments and flag neglected `"dead_zone"` interior spans."""
    e = np.maximum(np.asarray(energy_by_token, dtype=np.float64).reshape(-1), 0.0)
    T_len = len(e)
    if T_len == 0:
        return []

    p_s = e / max(float(np.sum(e)), 1e-30)
    n_seg = max(1, min(int(max_segments), max(1, T_len // 4)))
    edges = np.linspace(0, T_len, n_seg + 1, dtype=int)

    segments: List[Dict[str, Any]] = []
    for i in range(n_seg):
        t0, t1 = int(edges[i]), int(edges[i + 1])
        if t1 <= t0:
            continue
        tok_share = float(t1 - t0) / float(T_len)
        mass_share = float(np.sum(p_s[t0:t1]))
        rel_gain = mass_share / max(tok_share, 1e-9)

        c0, c1 = 0, len(text)
        seg_text = ""
        if offsets is not None and len(offsets) == T_len:
            sub_offs = offsets[t0:t1]
            valid = sub_offs[sub_offs[:, 1] > sub_offs[:, 0]]
            if len(valid) > 0:
                c0 = int(valid[0, 0])
                c1 = int(valid[-1, 1])
                seg_text = text[c0:c1].strip()
        if not seg_text and tok is not None:
            try:
                seg_text = str(tok.decode(list(token_ids[t0:t1]), skip_special_tokens=True)).strip()
            except Exception:
                seg_text = ""
        if not seg_text:
            c0 = int(round(t0 * len(text) / max(1, T_len)))
            c1 = int(round(t1 * len(text) / max(1, T_len)))
            seg_text = text[c0:c1].strip()

        is_interior = (i > 0) and (i < n_seg - 1) and (T_len >= 24)
        if is_interior and rel_gain < 0.28:
            status = "dead_zone"
        elif rel_gain >= 1.35:
            status = "strong"
        else:
            status = "normal"

        preview = seg_text.replace("\n", " ").strip()
        if len(preview) > 140:
            preview = preview[:137] + "..."

        segments.append(
            {
                "segment_idx": len(segments),
                "token_start": t0,
                "token_end": t1,
                "char_start": c0,
                "char_end": c1,
                "mass_share": round(mass_share, 4),
                "token_share": round(tok_share, 4),
                "relative_gain": round(rel_gain, 3),
                "status": status,
                "preview": preview,
                "text": seg_text,
            }
        )
    return segments


@dataclass
class PontryaginHorizonReport:
    """Continuous Pontryagin Adjoint Co-State sensitivity report on unlabeled text."""

    model_name: str
    layer: int
    operator: str
    seq_tokens: int
    shannon_effective_horizon_tokens: float
    effective_horizon_ratio: float
    primacy_sink_64tok_mass: float
    middle_50pct_doc_mass: float
    local_recency_256tok_mass: float
    nonlocal_mass_beyond_256tok: float
    primacy_vs_middle_density_ratio: float
    binned_normalized_density: List[float]
    segments: List[Dict[str, Any]] = field(default_factory=list)
    dead_zone_count: int = 0
    verdict: str = "healthy"
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "layer": int(self.layer),
            "operator": self.operator,
            "seq_tokens": int(self.seq_tokens),
            "shannon_effective_horizon_tokens": round(float(self.shannon_effective_horizon_tokens), 2),
            "effective_horizon_ratio": round(float(self.effective_horizon_ratio), 4),
            "primacy_sink_64tok_mass": round(float(self.primacy_sink_64tok_mass), 5),
            "middle_50pct_doc_mass": round(float(self.middle_50pct_doc_mass), 5),
            "local_recency_256tok_mass": round(float(self.local_recency_256tok_mass), 5),
            "nonlocal_mass_beyond_256tok": round(float(self.nonlocal_mass_beyond_256tok), 5),
            "primacy_vs_middle_density_ratio": round(float(self.primacy_vs_middle_density_ratio), 2),
            "binned_normalized_density": list(self.binned_normalized_density),
            "segments": list(self.segments),
            "dead_zone_count": int(self.dead_zone_count),
            "verdict": self.verdict,
            "elapsed_ms": round(float(self.elapsed_ms), 1),
        }


@dataclass
class PassageDynamicsReport:
    """Single-pass unlabeled long-passage geometric & spectral operator audit."""

    model_name: str
    n_layers: int
    mid_layer: int
    seq_tokens: int
    n_windows: int
    tokens_per_window: int
    window_token_centers: List[int]
    layer_operator_types: List[str]
    mid_layer_manifold_guard_zscore: List[float]
    max_layer_manifold_guard_zscore: List[float]
    overall_max_manifold_guard_zscore: float
    rope_cliff_detected: bool
    sink_entropy_law_mid_layer: Dict[str, Any]
    raw_drift_l2_by_window: List[float]
    scrubbed_drift_l2_by_window: List[float]
    mean_sink_norm_removed: float
    koopman_step_innovation_by_layer: List[float]
    solo_layer_tch_by_layer: List[float]
    verdict: str = "in_distribution"
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "n_layers": int(self.n_layers),
            "mid_layer": int(self.mid_layer),
            "seq_tokens": int(self.seq_tokens),
            "n_windows": int(self.n_windows),
            "tokens_per_window": int(self.tokens_per_window),
            "window_token_centers": list(self.window_token_centers),
            "layer_operator_types": list(self.layer_operator_types),
            "mid_layer_manifold_guard_zscore": list(self.mid_layer_manifold_guard_zscore),
            "max_layer_manifold_guard_zscore": list(self.max_layer_manifold_guard_zscore),
            "overall_max_manifold_guard_zscore": round(float(self.overall_max_manifold_guard_zscore), 3),
            "rope_cliff_detected": bool(self.rope_cliff_detected),
            "sink_entropy_law_mid_layer": dict(self.sink_entropy_law_mid_layer),
            "raw_drift_l2_by_window": list(self.raw_drift_l2_by_window),
            "scrubbed_drift_l2_by_window": list(self.scrubbed_drift_l2_by_window),
            "mean_sink_norm_removed": round(float(self.mean_sink_norm_removed), 4),
            "koopman_step_innovation_by_layer": list(self.koopman_step_innovation_by_layer),
            "solo_layer_tch_by_layer": list(self.solo_layer_tch_by_layer),
            "verdict": self.verdict,
            "elapsed_ms": round(float(self.elapsed_ms), 1),
        }


@dataclass
class LongContextConfig:
    """Configuration for optional prefill / on-demand long-context auditing."""

    mode: str = "both"  # "both" | "horizon" | "audit"
    layer: Optional[int] = None
    n_probes: int = 4
    n_windows: int = 8
    tokens_per_window: int = 16
    max_len: int = 16384
    min_tokens_for_chat: int = 16


def coerce_long_context_config(spec: Any) -> Optional[LongContextConfig]:
    """Normalize `bool | str | Mapping | LongContextConfig` into `LongContextConfig`."""
    if spec is None or spec is False:
        return None
    if isinstance(spec, LongContextConfig):
        return spec
    if spec is True:
        return LongContextConfig(mode="both")
    if isinstance(spec, str):
        m = spec.strip().lower()
        if m in ("off", "none", "false"):
            return None
        if m in ("both", "horizon", "audit"):
            return LongContextConfig(mode=m)
        raise ValueError(f"Unknown `long_context` mode {spec!r}; expected 'both', 'horizon', or 'audit'.")
    if isinstance(spec, Mapping):
        raw_l = spec.get("layer")
        return LongContextConfig(
            mode=str(spec.get("mode", "both")).strip().lower(),
            layer=int(raw_l) if raw_l is not None and raw_l != "" else None,
            n_probes=max(1, int(spec.get("n_probes", 4))),
            n_windows=max(3, int(spec.get("n_windows", 8))),
            tokens_per_window=max(4, int(spec.get("tokens_per_window", 16))),
            max_len=max(32, int(spec.get("max_len", 16384))),
            min_tokens_for_chat=max(4, int(spec.get("min_tokens_for_chat", 16))),
        )
    raise TypeError(f"Unsupported `long_context` specification: {type(spec)!r}")


def audit_layer_window_states(
    H_win: np.ndarray,
    window_token_centers: Sequence[int],
    *,
    seq_tokens: int,
    model_name: str = "model",
    mid_layer: Optional[int] = None,
    layer_operator_types: Optional[Sequence[str]] = None,
    proj_dim: int = 64,
    elapsed_ms: float = 0.0,
) -> PassageDynamicsReport:
    """Pure-NumPy worker computing all 4 `llm_cartography.long_context` diagnostics on `(L, n_w, k_tok, D)`."""
    Hw = np.asarray(H_win, dtype=np.float64)
    if Hw.ndim != 4:
        raise ValueError(f"`H_win` must have shape `(L, n_w, k_tok, D)`, got {Hw.shape}.")
    L_cnt, n_w, k_tok, D = Hw.shape
    op_types = (
        list(layer_operator_types)
        if layer_operator_types is not None and len(layer_operator_types) == L_cnt
        else ["full_attention"] * L_cnt
    )
    l_mid = (
        max(0, min(int(mid_layer), L_cnt - 1))
        if mid_layer is not None
        else max(0, min(L_cnt - 1, (2 * L_cnt) // 3))
    )

    # 1. ManifoldGuard off-manifold OOD z-scores relative to opening short-context window 0
    mg = manifold_guard_scores(Hw[:, 0, :, :], Hw)
    z_mat = np.asarray(mg["zscore_by_layer_band"], dtype=np.float64)  # (L, n_w)
    overall_max_z = float(np.max(z_mat)) if z_mat.size > 0 else 0.0
    late_max_z = float(np.max(z_mat[:, 1:])) if n_w > 1 else overall_max_z

    # 2. Zero-PCA orthonormal subspace projection + `SinkScrubber` + `Sink+Entropy` analytical law
    k_proj = min(int(proj_dim), D)
    Z_win_raw = np.zeros((L_cnt, n_w, k_tok, k_proj), dtype=np.float64)
    stride_tok = max(1, (n_w * k_tok) // max(1, k_proj))
    for l_i in range(L_cnt):
        flat_l = Hw[l_i].reshape(n_w * k_tok, D)
        mu_l = flat_l.mean(axis=0, keepdims=True)
        win_means_c = Hw[l_i].mean(axis=1) - mu_l
        strided_c = flat_l[::stride_tok] - mu_l
        Q_rows = orthonormal_basis(np.vstack([win_means_c, strided_c]), rows=True)
        r_use = min(k_proj, Q_rows.shape[0])
        if r_use > 0:
            Z_win_raw[l_i, :, :, :r_use] = ((flat_l - mu_l) @ Q_rows[:r_use].T).reshape(n_w, k_tok, r_use)

    U_sink, _ = fit_sink_scrubber_subspace(Z_win_raw, window_token_centers, rank=min(3, k_proj))
    Z_flat_raw = Z_win_raw.reshape(L_cnt, n_w * k_tok, k_proj)
    Z_flat_clean, rem_norm = project_off_subspace(Z_flat_raw, U_sink, orthonormal=True)
    Z_win_clean = Z_flat_clean.reshape(L_cnt, n_w, k_tok, k_proj)

    law_mid = fit_sink_entropy_law(window_token_centers, Z_win_raw[l_mid].mean(axis=1))
    raw_drift = np.linalg.norm(
        Z_win_raw[l_mid].mean(axis=1) - Z_win_raw[l_mid, 0].mean(axis=0, keepdims=True), axis=-1
    )
    clean_drift = np.linalg.norm(
        Z_win_clean[l_mid].mean(axis=1) - Z_win_clean[l_mid, 0].mean(axis=0, keepdims=True), axis=-1
    )

    # 3. Cross-layer Koopman innovation & Solo-Model Theorem 1 TCH on tail windows (`N >= 12` when available)
    n_tail = min(n_w, max(1, (12 + k_tok - 1) // max(1, k_tok)))
    H_tail = Hw[:, -n_tail:, :, :].reshape(L_cnt, n_tail * k_tok, D)
    Z_tail = Z_win_clean[:, -n_tail:, :, :].reshape(L_cnt, n_tail * k_tok, k_proj)
    innov = koopman_layer_innovation(H_tail)
    solo_tch = solo_layer_tch_curve(Z_tail, stride=max(1, min(3, L_cnt // 4)))

    cliff = bool(late_max_z >= 8.0)
    verdict = "rope_or_ood_cliff" if cliff else ("elevated_drift" if late_max_z >= 3.5 else "in_distribution")

    return PassageDynamicsReport(
        model_name=str(model_name),
        n_layers=L_cnt,
        mid_layer=l_mid,
        seq_tokens=int(seq_tokens),
        n_windows=n_w,
        tokens_per_window=k_tok,
        window_token_centers=[int(x) for x in window_token_centers],
        layer_operator_types=op_types,
        mid_layer_manifold_guard_zscore=np.round(z_mat[l_mid], 3).tolist(),
        max_layer_manifold_guard_zscore=np.round(z_mat.max(axis=0), 3).tolist(),
        overall_max_manifold_guard_zscore=round(overall_max_z, 3),
        rope_cliff_detected=cliff,
        sink_entropy_law_mid_layer=law_mid,
        raw_drift_l2_by_window=np.round(raw_drift, 4).tolist(),
        scrubbed_drift_l2_by_window=np.round(clean_drift, 4).tolist(),
        mean_sink_norm_removed=round(float(rem_norm), 4),
        koopman_step_innovation_by_layer=innov,
        solo_layer_tch_by_layer=solo_tch,
        verdict=verdict,
        elapsed_ms=elapsed_ms,
    )


def compute_pontryagin_horizon_on_engine(
    engine: Any,
    text: str,
    *,
    layer: Optional[int] = None,
    n_probes: int = 4,
    max_len: int = 16384,
) -> PontryaginHorizonReport:
    """Compute exact Pontryagin Adjoint Co-State sensitivity density `P_l(T, s)` on `engine.runner`."""
    if getattr(engine, "runner", None) is None:
        raise RuntimeError("Attach an `HFSteer` `runner` to call `compute_pontryagin_horizon`.")
    import torch

    t0 = time.perf_counter()
    clean_text = str(text or "").strip()
    if not clean_text:
        raise ValueError("`compute_pontryagin_horizon` requires non-empty `text`.")

    runner = engine.runner
    layers = getattr(runner, "layers", None) or find_transformer_layers(runner.model)
    n_layers = len(layers)
    op_types = infer_layer_operator_types(runner)
    target_l = (
        max(0, min(int(layer), n_layers - 1))
        if layer is not None
        else select_default_horizon_layer(getattr(engine, "bundle", None), op_types, n_layers)
    )

    ids_list, offs = _encode_text_with_spans(runner.tok, clean_text, max_len=max_len)
    T_len = len(ids_list)
    if T_len < 4:
        raise ValueError(f"Provide a text with at least 4 tokens for Pontryagin horizon analysis (got {T_len}).")

    embed_mod = _resolve_input_embedding_module(runner.model)
    emb_dev = next(embed_mod.parameters()).device
    ids_t = torch.tensor([ids_list], device=emb_dev, dtype=torch.long)
    with torch.no_grad():
        base_embeds = embed_mod(ids_t).detach()
    del ids_t

    D = int(base_embeds.shape[-1])
    bos_np = base_embeds[0, 0].detach().float().cpu().numpy()
    P_mat = _build_layer_readout_subspace(
        getattr(engine, "bundle", None), target_l, D, n_probes=n_probes, bos_vec=bos_np
    )  # (D, m_probes)

    captured: List[Any] = []
    allow_early_exit = True

    def _capture_hook(_mod: Any, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        last_tok = h[:, -1, :] if h.dim() == 3 else h[-1:, :]
        captured.append(last_tok)
        if allow_early_exit:
            raise _EarlyLayerExit()

    handle = layers[target_l].register_forward_hook(_capture_hook)
    orig_req = [p.requires_grad for p in runner.model.parameters()]
    for p in runner.model.parameters():
        p.requires_grad_(False)

    use_ckpt = bool(T_len >= 2048 and hasattr(runner.model, "gradient_checkpointing_enable"))
    orig_training = bool(runner.model.training)
    if use_ckpt:
        try:
            runner.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            runner.model.train(True)
        except Exception:
            use_ckpt = False

    energy = np.zeros(T_len, dtype=np.float64)
    m_cols = int(P_mat.shape[1])
    try:
        for m_i in range(m_cols):
            inp_e = base_embeds.clone().detach().requires_grad_(True)
            captured.clear()
            try:
                _ = runner.model(inputs_embeds=inp_e, use_cache=False)
            except _EarlyLayerExit:
                pass
            if not captured or captured[-1].grad_fn is None:
                allow_early_exit = False
                captured.clear()
                _ = runner.model(inputs_embeds=inp_e, use_cache=False)

            h_last = captured[-1][0].float()
            v_col = torch.as_tensor(P_mat[:, m_i], dtype=torch.float32, device=h_last.device)
            sc_obj = torch.sum(h_last * v_col)
            grad_e = torch.autograd.grad(sc_obj, inp_e, retain_graph=False, create_graph=False)[0]
            energy += torch.sum(grad_e[0].float() ** 2, dim=-1).detach().cpu().numpy() / float(m_cols)
            del inp_e, h_last, v_col, sc_obj, grad_e
    finally:
        handle.remove()
        if use_ckpt:
            try:
                runner.model.gradient_checkpointing_disable()
            except Exception:
                pass
            runner.model.train(orig_training)
        for p, rq in zip(runner.model.parameters(), orig_req):
            p.requires_grad_(rq)
        del base_embeds

    summary = summarize_pontryagin_density(energy, n_bins=min(128, T_len))
    segments = summarize_segment_sensitivity(clean_text, ids_list, energy, offsets=offs, tok=runner.tok)
    dead_zones = sum(1 for seg in segments if seg["status"] == "dead_zone")
    h_eff = float(summary["shannon_effective_horizon_tokens"])
    h_ratio = h_eff / float(max(1, T_len))
    mid_mass = float(summary["middle_50pct_doc_mass"])

    if T_len >= 64 and (mid_mass < 0.12 or dead_zones >= 2):
        verdict = "middle_attention_starved"
    elif T_len >= 64 and float(summary["primacy_sink_64tok_mass"]) > 0.68:
        verdict = "sink_dominated"
    else:
        verdict = "healthy"

    model_label = str(getattr(engine, "model_id", None) or getattr(engine.bundle, "model_name", "model"))
    op_name = op_types[target_l] if target_l < len(op_types) else "full_attention"
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return PontryaginHorizonReport(
        model_name=model_label,
        layer=target_l,
        operator=op_name,
        seq_tokens=T_len,
        shannon_effective_horizon_tokens=h_eff,
        effective_horizon_ratio=h_ratio,
        primacy_sink_64tok_mass=float(summary["primacy_sink_64tok_mass"]),
        middle_50pct_doc_mass=mid_mass,
        local_recency_256tok_mass=float(summary["local_recency_256tok_mass"]),
        nonlocal_mass_beyond_256tok=float(summary["nonlocal_mass_beyond_256tok"]),
        primacy_vs_middle_density_ratio=float(summary["primacy_vs_middle_density_ratio"]),
        binned_normalized_density=list(summary["binned_normalized_density"]),
        segments=segments,
        dead_zone_count=dead_zones,
        verdict=verdict,
        elapsed_ms=dt_ms,
    )


def audit_passage_dynamics_on_engine(
    engine: Any,
    passage: str,
    *,
    n_windows: int = 8,
    tokens_per_window: int = 16,
    max_len: int = 32768,
) -> PassageDynamicsReport:
    """Run ONE early-exit forward pass over `passage` and compute all 4 long-context operator diagnostics."""
    if getattr(engine, "runner", None) is None:
        raise RuntimeError("Attach an `HFSteer` `runner` to call `audit_passage_dynamics`.")
    import torch

    t0 = time.perf_counter()
    clean_text = str(passage or "").strip()
    if not clean_text:
        raise ValueError("`audit_passage_dynamics` requires non-empty `passage`.")

    runner = engine.runner
    ids_list, _ = _encode_text_with_spans(runner.tok, clean_text, max_len=max_len)
    seq_len = len(ids_list)
    if seq_len < 12:
        raise ValueError(f"Passage needs at least 12 tokens for multi-window dynamics auditing (got {seq_len}).")

    n_w = max(3, min(int(n_windows), seq_len // 4))
    start_tok = 4 if seq_len >= 32 else 1
    k_tok = max(3, min(int(tokens_per_window), max(3, (seq_len - start_tok) // n_w)))
    edges = np.linspace(start_tok, seq_len, n_w + 1, dtype=int)
    win_indices: List[np.ndarray] = []
    win_centers: List[int] = []
    for w_i in range(n_w):
        lo = int(edges[w_i])
        hi = min(seq_len, max(lo + k_tok, int(edges[w_i + 1])))
        lo = max(start_tok if seq_len >= 32 else 0, hi - k_tok)
        idxs = np.linspace(lo, max(lo, hi - 1), k_tok, dtype=int)
        win_indices.append(idxs)
        win_centers.append(int(round(float(np.mean(idxs)))))

    flat_idx = np.concatenate(win_indices, axis=0)
    layers = getattr(runner, "layers", None) or find_transformer_layers(runner.model)
    n_layers = len(layers)
    op_types = infer_layer_operator_types(runner)
    l_mid = select_default_horizon_layer(getattr(engine, "bundle", None), op_types, n_layers)

    captured_by_l: Dict[int, np.ndarray] = {}
    handles = []
    last_l = n_layers - 1

    for l_idx in range(n_layers):
        def _make_win_hook(il: int):
            def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                seq_t = h[0] if h.dim() == 3 else h
                idx_t = torch.as_tensor(flat_idx, device=seq_t.device, dtype=torch.long)
                captured_by_l[il] = seq_t.index_select(0, idx_t).detach().float().cpu().numpy()
                if il == last_l:
                    raise _EarlyLayerExit()

            return _hk

        handles.append(layers[l_idx].register_forward_hook(_make_win_hook(l_idx)))

    embed_mod = _resolve_input_embedding_module(runner.model)
    inp_dev = next(embed_mod.parameters()).device
    inp_t = torch.tensor([ids_list], device=inp_dev, dtype=torch.long)
    try:
        with torch.no_grad():
            try:
                _ = runner.model(input_ids=inp_t, use_cache=False)
            except _EarlyLayerExit:
                pass
    finally:
        for h in handles:
            h.remove()

    D = int(captured_by_l[0].shape[-1])
    H_win = np.stack([captured_by_l[l_i].reshape(n_w, k_tok, D) for l_i in range(n_layers)], axis=0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    model_label = str(getattr(engine, "model_id", None) or getattr(engine.bundle, "model_name", "model"))
    return audit_layer_window_states(
        H_win,
        win_centers,
        seq_tokens=seq_len,
        model_name=model_label,
        mid_layer=l_mid,
        layer_operator_types=op_types,
        elapsed_ms=dt_ms,
    )


def analyze_long_context_on_engine(
    engine: Any,
    text: str,
    config: Union[bool, str, Mapping[str, Any], LongContextConfig] = True,
) -> Dict[str, Any]:
    """Run Pontryagin horizon, multi-window passage dynamics audit, or both (`mode='both'`)."""
    cfg = coerce_long_context_config(config) or LongContextConfig(mode="both")
    out: Dict[str, Any] = {"mode": cfg.mode}
    if cfg.mode in ("both", "horizon"):
        hor = compute_pontryagin_horizon_on_engine(
            engine,
            text,
            layer=cfg.layer,
            n_probes=cfg.n_probes,
            max_len=cfg.max_len,
        )
        out["horizon"] = hor.to_dict()
    if cfg.mode in ("both", "audit"):
        try:
            aud = audit_passage_dynamics_on_engine(
                engine,
                text,
                n_windows=cfg.n_windows,
                tokens_per_window=cfg.tokens_per_window,
                max_len=cfg.max_len,
            )
            out["audit"] = aud.to_dict()
        except ValueError as exc:
            if cfg.mode == "audit":
                raise
            out["audit"] = None
            out["audit_skipped_reason"] = str(exc)
    return out


__all__ = [
    "LongContextConfig",
    "PassageDynamicsReport",
    "PontryaginHorizonReport",
    "analyze_long_context_on_engine",
    "audit_layer_window_states",
    "audit_passage_dynamics_on_engine",
    "coerce_long_context_config",
    "compute_pontryagin_horizon_on_engine",
    "fit_sink_entropy_law",
    "fit_sink_scrubber_subspace",
    "infer_layer_operator_types",
    "koopman_layer_innovation",
    "manifold_guard_scores",
    "project_off_subspace",
    "select_default_horizon_layer",
    "solo_layer_tch_curve",
    "summarize_pontryagin_density",
    "summarize_segment_sensitivity",
]
