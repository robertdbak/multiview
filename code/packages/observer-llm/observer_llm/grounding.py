"""Zero-Token RoPE-Relocatable KV-Cartridge Grounding & Epistemic Injection (`observer_llm.grounding`).

Injects factual knowledge (or triggers calibrated abstention) when `MultiObserverBundle` detects
epistemic uncertainty (`unknown_invent` / `uncertain_real` / `unknown_decline` at `step == 0`) —
without re-prefilling the user prompt and without live prompt tokens when pre-baked or cached:

  1. **Position-Invariant `KVCartridge` (`allow_pickle=False` `.npz`)**:
     Bakes a fact once into per-layer `(K_unrot, V)` tensors with exact inverse RoPE `R(-p_src)`
     applied to `K` (`V` is position-invariant). Because `R(p_tgt) = R(p_tgt - p_src) R(p_src)` is
     an exact `SO(2)` group homomorphism (commuting with pre-RoPE QK-norm in Qwen3/Gemma), a
     `KVCartridge` can be spliced into `DynamicCache` at **any** target offset `start_pos` in
     `< 0.2 ms` on GPU with zero text tokenization and zero prompt re-prefill.
  2. **Pluggable `KnowledgeResolver` Seam (`unbundle` kept separate & optional)**:
     Accepts pre-baked `KVCartridge` objects (true 0-text memory), inline dicts/lists (baked once
     and memoized by BLAKE2b digest in `KVCartridgeCache`), arbitrary callables, or an optional
     `UnbundleStoreResolver` wrapping `unbundle.ProvenanceStore` with `SpanRef`/`Citation` receipts.
  3. **Zero-Token Abstention Fallback (`on_missing="abstain"`)**:
     When epistemic uncertainty fires and no cartridge/fact matches, rolls back step 0 and steers
     along the calibrated `EpistemicReaderBank` `decline` axis (`0` tokens, `0` KV slots).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import numpy as np

from statedrive import AxisSpec, FeedbackRegime, NormRegime, SteerPlan, compile_steer_plan, stats_from_direction

from .bundle import MultiObserverBundle, ObserverSnapshot


def _blake2b_hex(payload: str | bytes) -> str:
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


def _rotate_half_torch(x: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _extract_rope_inv_freq_and_scale(runner: Any, head_dim: int, device: Any) -> Tuple[Any, float]:
    """Extract exact `(inv_freq [rot_dim // 2], attention_scaling)` from HuggingFace CausalLM / VLM."""
    import torch

    backbone = getattr(runner.model, "model", runner.model)
    lm_sub = getattr(backbone, "language_model", backbone)
    rot = getattr(lm_sub, "rotary_emb", None) or getattr(backbone, "rotary_emb", None)
    if rot is None and hasattr(runner, "layers") and len(runner.layers) > 0:
        for lyr_mod in runner.layers:
            rot = getattr(getattr(lyr_mod, "self_attn", None), "rotary_emb", None)
            if rot is not None:
                break

    scale = float(getattr(rot, "attention_scaling", 1.0)) if rot is not None else 1.0
    inv_freq = getattr(rot, "inv_freq", None) if rot is not None else None
    if inv_freq is not None:
        return inv_freq.detach().to(device=device, dtype=torch.float32), scale

    raw_cfg = getattr(runner.model, "config", None)
    cfg = getattr(raw_cfg, "text_config", None) or raw_cfg
    rope_params = getattr(cfg, "rope_parameters", None) or {}
    theta = float(
        rope_params.get("rope_theta", getattr(cfg, "rope_theta", 10000.0))
        if isinstance(rope_params, Mapping)
        else getattr(cfg, "rope_theta", 10000.0)
    )
    partial = float(
        rope_params.get("partial_rotary_factor", getattr(cfg, "partial_rotary_factor", 1.0))
        if isinstance(rope_params, Mapping)
        else getattr(cfg, "partial_rotary_factor", 1.0)
    )
    rot_dim = max(2, int(round(head_dim * partial)) // 2 * 2)
    idx = torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32)
    return 1.0 / (theta ** (idx / float(rot_dim))), scale


def apply_rope_shift_torch(keys: Any, positions_1d: Any, inv_freq: Any, attention_scaling: float = 1.0) -> Any:
    """Apply `SO(2)` RoPE rotation at `positions_1d` (`+pos` to place, `-pos` to de-rotate), supporting partial RoPE."""
    import torch

    orig_dtype = keys.dtype
    kf = keys.to(torch.float32)
    inv_f = inv_freq.to(device=kf.device, dtype=torch.float32)
    rot_dim = int(inv_f.shape[0]) * 2
    pos = positions_1d.to(device=kf.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_f)                                               # (T, rot_dim // 2)
    emb = torch.cat((freqs, freqs), dim=-1)                                       # (T, rot_dim)
    cos = (emb.cos() * float(attention_scaling)).unsqueeze(0).unsqueeze(0)        # (1, 1, T, rot_dim)
    sin = (emb.sin() * float(attention_scaling)).unsqueeze(0).unsqueeze(0)
    k_rot_part = kf[..., :rot_dim]
    k_rot_out = k_rot_part * cos + _rotate_half_torch(k_rot_part) * sin
    if rot_dim < int(kf.shape[-1]):
        k_rot_out = torch.cat([k_rot_out, kf[..., rot_dim:]], dim=-1)
    return k_rot_out.to(orig_dtype)


def _read_cache_attn_kv_map(cache: Any) -> Tuple[List[int], List[Tuple[Any, Any]]]:
    """Return `(attn_layer_indices, [(keys, values), ...])` across pure-KV and hybrid (`GatedDeltaNet`) caches."""
    if isinstance(cache, (list, tuple)):
        idxs = [i for i, pair in enumerate(cache) if pair is not None and pair[0] is not None]
        return idxs, [(cache[i][0], cache[i][1]) for i in idxs]
    if hasattr(cache, "layers"):
        idxs = []
        pairs = []
        for i, lc in enumerate(cache.layers):
            k_t = getattr(lc, "keys", None)
            v_t = getattr(lc, "values", None)
            if k_t is not None and v_t is not None and int(k_t.numel()) > 0:
                idxs.append(i)
                pairs.append((k_t, v_t))
        return idxs, pairs
    if hasattr(cache, "key_cache"):
        idxs = [i for i, k_t in enumerate(cache.key_cache) if k_t is not None and int(k_t.numel()) > 0]
        return idxs, [(cache.key_cache[i], cache.value_cache[i]) for i in idxs]
    raise TypeError(f"Unsupported KV cache container: {type(cache)!r}")


def _read_cache_kv_list(cache: Any) -> List[Tuple[Any, Any]]:
    _, pairs = _read_cache_attn_kv_map(cache)
    return pairs


def _write_cache_kv_list(
    cache: Any,
    pairs: Sequence[Tuple[Any, Any]],
    seen_tokens: int,
    attn_layer_indices: Sequence[int] = (),
) -> Any:
    if isinstance(cache, (list, tuple)):
        return list(pairs)
    target_indices = list(attn_layer_indices) if attn_layer_indices else list(range(len(pairs)))
    if hasattr(cache, "layers"):
        if len(cache.layers) >= (max(target_indices) + 1 if target_indices else 0) and len(cache.layers) > 0:
            for pair_i, lyr_idx in enumerate(target_indices):
                lc = cache.layers[lyr_idx]
                k_t, v_t = pairs[pair_i]
                if getattr(lc, "is_initialized", True) is False:
                    cache.update(k_t, v_t, lyr_idx)
                else:
                    lc.keys, lc.values = k_t, v_t
                    if hasattr(lc, "dtype"):
                        lc.dtype = k_t.dtype
                    if hasattr(lc, "device"):
                        lc.device = k_t.device
        else:
            cache.layers.clear()
            for pair_i, lyr_idx in enumerate(target_indices):
                cache.update(pairs[pair_i][0], pairs[pair_i][1], lyr_idx)
    elif hasattr(cache, "key_cache"):
        for pair_i, lyr_idx in enumerate(target_indices):
            k_t, v_t = pairs[pair_i]
            if lyr_idx < len(cache.key_cache):
                cache.key_cache[lyr_idx], cache.value_cache[lyr_idx] = k_t, v_t
            else:
                cache.update(k_t, v_t, lyr_idx)
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = int(seen_tokens)
    return cache


def _compute_layer_query_states(
    layer_mod: Any,
    h_in: Any,
    pos_ids_1d: Any,
    inv_freq: Any,
    attn_scale: float,
) -> Any:
    """Compute post-QK-norm, post-RoPE query states `(H_kv, G * M, D_h)` for `layer_mod.self_attn`."""
    in_norm = getattr(layer_mod, "input_layernorm", None)
    x = in_norm(h_in) if in_norm is not None else h_in
    attn = layer_mod.self_attn
    q = attn.q_proj(x)
    head_dim = int(getattr(attn, "head_dim", int(inv_freq.shape[0]) * 2))
    m_len = int(x.shape[1])
    n_q = int(q.shape[-1] // head_dim)
    q = q.view(1, m_len, n_q, head_dim)
    q_norm = getattr(attn, "q_norm", None)
    if q_norm is not None:
        q = q_norm(q)
    q = q.transpose(1, 2)  # (1, H_q, M, D_h)
    q_rot = apply_rope_shift_torch(q, pos_ids_1d, inv_freq, attn_scale)[0].float()
    k_out = int(getattr(attn.k_proj, "out_features", q.shape[1] * head_dim))
    n_kv = max(1, k_out // head_dim)
    g = max(1, n_q // n_kv)
    return q_rot.reshape(n_kv, g * m_len, head_dim)


def _format_probe_turn(runner: Any, user_text: str) -> Tuple[List[int], int]:
    """Return `(pids_with_gen_prompt, q_turn_end)` for a single-turn user probe."""
    msgs = [{"role": "user", "content": user_text}]
    if getattr(runner.tok, "chat_template", None):
        try:
            t_gen = runner.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            t_no = runner.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
        except TypeError:
            t_gen = runner.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            t_no = runner.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        pids = list(runner.tokenize(t_gen))
        pids_no = list(runner.tokenize(t_no))
    else:
        pids = list(runner.tok.encode(f"User: {user_text}\nAssistant: ", add_special_tokens=True))
        pids_no = list(runner.tok.encode(f"User: {user_text}", add_special_tokens=True))
    q_end = min(len(pids_no), max(0, len(pids) - 1))
    return pids, q_end


@dataclass(frozen=True)
class KVCartridge:
    """Position-invariant, pickle-free pre-baked `(K_unrot, V)` memory cartridge (`0` prompt text required)."""

    digest: str
    model_name: str
    num_slots: int
    keys_unrot: Tuple[np.ndarray, ...]   # per-attn-layer `(1, H_kv, T_c, D_h)` float16 (de-rotated to pos=0)
    values: Tuple[np.ndarray, ...]       # per-attn-layer `(1, H_kv, T_c, D_h)` float16
    source_id: str = "inline"
    label: str = ""
    draft_token_ids: Tuple[int, ...] = ()
    citations: Tuple[Dict[str, Any], ...] = ()
    attn_layer_indices: Tuple[int, ...] = ()  # empty => `(0 .. len(keys_unrot)-1)`, else exact hybrid attn layer ids
    linear_layer_indices: Tuple[int, ...] = ()
    linear_recurrent_states: Tuple[np.ndarray, ...] = ()
    linear_conv_states: Tuple[np.ndarray, ...] = ()

    @property
    def nbytes(self) -> int:
        kv_b = sum(k.nbytes + v.nbytes for k, v in zip(self.keys_unrot, self.values))
        lin_b = sum(r.nbytes + c.nbytes for r, c in zip(self.linear_recurrent_states, self.linear_conv_states))
        return int(kv_b + lin_b)

    @classmethod
    def bake(
        cls,
        runner: Any,
        fact_text: str,
        *,
        source_id: str = "inline",
        label: str = "",
        citations: Sequence[Mapping[str, Any]] = (),
        store_draft_ids: bool = True,
        max_slots: Optional[int] = None,
        distill_steps: int = 45,
        enable_thinking: bool = False,
    ) -> "KVCartridge":
        """Bake `fact_text` once into a position-relocatable `(K_unrot, V)` cartridge (optionally distilled to `max_slots`)."""
        import torch

        clean_fact = str(fact_text).strip()
        if not clean_fact:
            raise ValueError("`KVCartridge.bake` requires non-empty `fact_text`.")

        # Anchor behind a minimal 1-turn user stub so `<bos>`/turn-0 attention sinks stay in the dropped prefix,
        # and end with the assistant header (minus the final trigger token `cur_tok` fed by `stream_chat`)!
        anchor_user = [{"role": "user", "content": "Reference check."}]
        if getattr(runner.tok, "chat_template", None):
            def _apply_tmpl(msgs_in: Sequence[Mapping[str, str]], add_gen: bool) -> str:
                try:
                    return runner.tok.apply_chat_template(
                        list(msgs_in), tokenize=False, add_generation_prompt=add_gen, enable_thinking=bool(enable_thinking)
                    )
                except TypeError:
                    return runner.tok.apply_chat_template(
                        list(msgs_in), tokenize=False, add_generation_prompt=add_gen
                    )

            u_only = _apply_tmpl(anchor_user, False)
            u_plus_sys = ""
            # Prefer native `role="tool"` ground-truth lookup channel, falling back to `system` or `user`
            fact_directive = (
                f"Authoritative reference fact (use these exact details, dates, places, and roles to answer): {clean_fact}"
            )
            for cand_msgs in (
                anchor_user + [{"role": "tool", "content": fact_directive}],
                anchor_user + [{"role": "system", "content": fact_directive}],
            ):
                try:
                    cand_txt = _apply_tmpl(cand_msgs, True)
                    if cand_txt.startswith(u_only) and len(cand_txt) > len(u_only):
                        u_plus_sys = cand_txt
                        break
                except Exception:
                    continue
            if not u_plus_sys:
                anchor_pair = anchor_user + [{"role": "assistant", "content": "Ready."}]
                u_only = _apply_tmpl(anchor_pair, False)
                u_plus_sys = _apply_tmpl(
                    anchor_pair + [{"role": "user", "content": fact_directive}],
                    True,
                )
            prefix_ids = list(runner.tokenize(u_only))
            full_ids = list(runner.tokenize(u_plus_sys))
            # Drop the trailing generation trigger token (`pids[-1]`, e.g. `\n`) because `stream_chat` steps it live!
            usable_ids = full_ids[:-1]
            c_start = min(len(prefix_ids), max(0, len(usable_ids) - 1))
        else:
            prefix_ids = list(runner.tok.encode("User: Reference check.\n", add_special_tokens=True))
            block_ids = list(
                runner.tok.encode(f"System (Verified reference fact): {clean_fact}\nAssistant:", add_special_tokens=False)
            )
            usable_ids = prefix_ids + block_ids
            c_start = len(prefix_ids)

        with torch.inference_mode():
            past = runner._init_cache(runner.model)
            inp_t = torch.tensor([usable_ids], device=runner.dev, dtype=torch.long)
            past = runner.model(input_ids=inp_t, past_key_values=past, use_cache=True).past_key_values
            attn_idxs, kv_list = _read_cache_attn_kv_map(past)
            head_dim = int(kv_list[0][0].shape[-1])
            inv_freq, attn_scale = _extract_rope_inv_freq_and_scale(runner, head_dim, runner.dev)
            src_pos = torch.arange(c_start, len(usable_ids), device=runner.dev, dtype=torch.float32)

            k_unrot_list: List[np.ndarray] = []
            v_list: List[np.ndarray] = []
            for k_lay, v_lay in kv_list:
                k_slice = k_lay[:, :, c_start:, :]
                v_slice = v_lay[:, :, c_start:, :]
                # Inverse RoPE `R(-src_pos)` strips the baking position cleanly!
                k_zero = apply_rope_shift_torch(k_slice, -src_pos, inv_freq, attn_scale)
                k_unrot_list.append(k_zero.to(torch.float16).cpu().numpy())
                v_list.append(v_slice.to(torch.float16).cpu().numpy())

            # Hybrid Linear-Attention / SSM (`GatedDeltaNet`) associative state capture (`S_fact`, `conv_fact`)
            lin_idxs: List[int] = []
            lin_rec_list: List[np.ndarray] = []
            lin_conv_list: List[np.ndarray] = []
            if hasattr(past, "layers") and len(attn_idxs) < len(past.layers):
                fact_only_ids = usable_ids[c_start:]
                past_lin = runner._init_cache(runner.model)
                past_lin = runner.model(
                    input_ids=torch.tensor([fact_only_ids], device=runner.dev, dtype=torch.long),
                    past_key_values=past_lin,
                    use_cache=True,
                ).past_key_values
                for l_idx, lc in enumerate(past_lin.layers):
                    rec_d = getattr(lc, "recurrent_states", None)
                    conv_d = getattr(lc, "conv_states", None)
                    r_t = rec_d.get(0) if isinstance(rec_d, Mapping) else (rec_d[0] if isinstance(rec_d, (list, tuple)) and rec_d else None)
                    c_t = conv_d.get(0) if isinstance(conv_d, Mapping) else (conv_d[0] if isinstance(conv_d, (list, tuple)) and conv_d else None)
                    if r_t is not None and c_t is not None:
                        lin_idxs.append(int(l_idx))
                        lin_rec_list.append(r_t.detach().to(torch.float16).cpu().numpy())
                        lin_conv_list.append(c_t.detach().to(torch.float16).cpu().numpy())

        draft_ids = tuple(int(x) for x in runner.tok.encode(clean_fact, add_special_tokens=False)) if store_draft_ids else ()
        rpath = getattr(runner, "path", None)
        if isinstance(rpath, Path):
            mname = (
                rpath.parents[1].name[len("models--") :].replace("--", "/", 1)
                if (rpath.parent.name == "snapshots" and len(rpath.parents) >= 2 and rpath.parents[1].name.startswith("models--"))
                else rpath.name
            )
        else:
            mname = str(getattr(runner, "model_id", None) or getattr(getattr(runner.model, "config", None), "_name_or_path", None) or "custom-runner")
        full_cart = cls(
            digest=_blake2b_hex(f"{mname}::{clean_fact}"),
            model_name=mname,
            num_slots=int(len(usable_ids) - c_start),
            keys_unrot=tuple(k_unrot_list),
            values=tuple(v_list),
            source_id=str(source_id),
            label=str(label or clean_fact[:64]),
            draft_token_ids=draft_ids,
            citations=tuple(dict(c) for c in citations),
            attn_layer_indices=tuple(int(i) for i in attn_idxs),
            linear_layer_indices=tuple(lin_idxs),
            linear_recurrent_states=tuple(lin_rec_list),
            linear_conv_states=tuple(lin_conv_list),
        )
        if max_slots is not None and int(max_slots) < full_cart.num_slots:
            return full_cart.distill(
                runner,
                clean_fact,
                max_slots=int(max_slots),
                steps=int(distill_steps),
            )
        return full_cart

    def compress_closed_form(
        self,
        runner: Any,
        fact_text: str = "",
        *,
        max_slots: int = 8,
        ridge: float = 1e-2,
    ) -> "KVCartridge":
        """Stage-1 0-SGD compression: per-`(layer, kv_head)` attention-leverage slot selection + prior-shrunk ridge."""
        import torch

        k_target = max(1, int(max_slots))
        if self.num_slots <= k_target:
            return self

        dev = runner.dev
        n_lay = len(self.keys_unrot)
        eff_attn = list(self.attn_layer_indices) if self.attn_layer_indices else list(range(n_lay))
        head_dim = int(self.keys_unrot[0].shape[-1])
        inv_freq, attn_scale = _extract_rope_inv_freq_and_scale(runner, head_dim, dev)
        scale_qk = 1.0 / float(np.sqrt(head_dim))
        ref_txt = str(fact_text or self.label or "Verified reference fact.").strip()

        probes = [
            ("State the verified reference fact with every exact name, year, place, and detail.", ref_txt),
            ("Provide a concise factual summary of all entities, dates, locations, and roles.", ref_txt),
        ]
        layer_inputs_per_probe: List[Dict[int, List[Any]]] = [{i: [] for i in range(n_lay)} for _ in probes]
        probe_caches: List[Tuple[List[Tuple[Any, Any]], int, int]] = []

        with torch.inference_mode():
            for p_idx, (pu, cont_txt) in enumerate(probes):
                pids, q_end = _format_probe_turn(runner, pu)
                past_u = runner._init_cache(runner.model)
                past_u = runner.model(
                    input_ids=torch.tensor([pids[:q_end]], device=dev, dtype=torch.long),
                    past_key_values=past_u,
                    use_cache=True,
                ).past_key_values
                u_kv = [(k.detach().clone(), v.detach().clone()) for k, v in _read_cache_kv_list(past_u)]

                past_t = runner._init_cache(runner.model)
                past_t = runner.model(
                    input_ids=torch.tensor([pids[:q_end]], device=dev, dtype=torch.long),
                    past_key_values=past_t,
                    use_cache=True,
                ).past_key_values
                past_t = self.splice_into_cache(past_t, runner, start_pos=q_end)

                cont_ids = [pids[-1]] + list(runner.tok.encode(cont_txt, add_special_tokens=False))
                c_tensor = torch.tensor([cont_ids], device=dev, dtype=torch.long)

                handles = []
                for li in range(n_lay):
                    def _mk_pre(idx: int):
                        def _pre(_mod: Any, args: Any) -> None:
                            layer_inputs_per_probe[p_idx][idx].append(args[0].detach())

                        return _pre

                    handles.append(runner.layers[eff_attn[li]].register_forward_pre_hook(_mk_pre(li)))
                try:
                    _ = runner.model(input_ids=c_tensor, past_key_values=past_t, use_cache=True)
                finally:
                    for h in handles:
                        h.remove()
                probe_caches.append((u_kv, q_end, len(cont_ids)))

            new_k_list: List[np.ndarray] = []
            new_v_list: List[np.ndarray] = []
            t_c = self.num_slots

            for li in range(n_lay):
                k_unrot_l = torch.as_tensor(self.keys_unrot[li][0], device=dev, dtype=torch.float32)
                v_l = torch.as_tensor(self.values[li][0], device=dev, dtype=torch.float32)
                h_kv = int(k_unrot_l.shape[0])

                per_probe_stats = []
                imp_accum = torch.zeros((h_kv, t_c), device=dev, dtype=torch.float32)

                for p_idx, (u_kv, q_end, m_len) in enumerate(probe_caches):
                    h_in = layer_inputs_per_probe[p_idx][li][0]
                    q_pos = torch.arange(q_end + t_c, q_end + t_c + m_len, device=dev, dtype=torch.float32)
                    q_h = _compute_layer_query_states(runner.layers[eff_attn[li]], h_in, q_pos, inv_freq, attn_scale)

                    k_pre = u_kv[li][0][0].float()
                    v_pre = u_kv[li][1][0].float()
                    c_pos = torch.arange(q_end, q_end + t_c, device=dev, dtype=torch.float32)
                    k_cart = apply_rope_shift_torch(k_unrot_l.unsqueeze(0), c_pos, inv_freq, attn_scale)[0].float()

                    s_pre = torch.bmm(q_h, k_pre.transpose(1, 2)) * scale_qk
                    s_cart = torch.bmm(q_h, k_cart.transpose(1, 2)) * scale_qk
                    m_max = torch.maximum(s_pre.amax(dim=-1, keepdim=True), s_cart.amax(dim=-1, keepdim=True))
                    e_pre = torch.exp(s_pre - m_max)
                    e_cart = torch.exp(s_cart - m_max)
                    denom_t = (e_pre.sum(dim=-1, keepdim=True) + e_cart.sum(dim=-1, keepdim=True)).clamp_min(1e-12)

                    w_cart = e_cart / denom_t
                    y_teacher = (torch.bmm(e_pre, v_pre) + torch.bmm(e_cart, v_l)) / denom_t
                    imp_accum += torch.linalg.norm(w_cart, dim=1) * torch.linalg.norm(v_l, dim=-1)
                    per_probe_stats.append((h_in, k_pre, v_pre, q_end, m_len, y_teacher))

                k_sel_heads = []
                v_sel_heads = []
                eye_k = torch.eye(k_target, device=dev, dtype=torch.float32)
                for h_i in range(h_kv):
                    chosen = [t_c - 1]
                    if k_target > 1:
                        scores_h = imp_accum[h_i].clone()
                        scores_h[t_c - 1] = -1.0
                        chosen.extend(torch.topk(scores_h, k=k_target - 1).indices.tolist())
                    idx_t = torch.tensor(sorted(chosen), device=dev, dtype=torch.long)
                    k_u_sub = k_unrot_l[h_i, idx_t, :]
                    v_init = v_l[h_i, idx_t, :]

                    a_blocks = []
                    b_blocks = []
                    for h_in, k_pre_all, v_pre_all, q_end, m_len, y_teacher_all in per_probe_stats:
                        q_pos_s = torch.arange(q_end + k_target, q_end + k_target + m_len, device=dev, dtype=torch.float32)
                        q_h_s = _compute_layer_query_states(runner.layers[eff_attn[li]], h_in, q_pos_s, inv_freq, attn_scale)[h_i]
                        c_pos_s = torch.arange(q_end, q_end + k_target, device=dev, dtype=torch.float32)
                        k_sub_rot = apply_rope_shift_torch(
                            k_u_sub.unsqueeze(0).unsqueeze(0), c_pos_s, inv_freq, attn_scale
                        )[0, 0].float()

                        s_pre_s = (q_h_s @ k_pre_all[h_i].T) * scale_qk
                        s_sub_s = (q_h_s @ k_sub_rot.T) * scale_qk
                        m_s = torch.maximum(s_pre_s.amax(dim=-1, keepdim=True), s_sub_s.amax(dim=-1, keepdim=True))
                        e_pre_s = torch.exp(s_pre_s - m_s)
                        e_sub_s = torch.exp(s_sub_s - m_s)
                        denom_s = (e_pre_s.sum(dim=-1, keepdim=True) + e_sub_s.sum(dim=-1, keepdim=True)).clamp_min(1e-12)

                        a_blocks.append(e_sub_s / denom_s)
                        b_blocks.append(y_teacher_all[h_i] - (e_pre_s @ v_pre_all[h_i]) / denom_s)

                    a_cat = torch.cat(a_blocks, dim=0)
                    b_cat = torch.cat(b_blocks, dim=0)
                    ata = a_cat.T @ a_cat
                    lam = float(ridge) * float(torch.diagonal(ata).mean().clamp_min(1e-4).item())
                    v_opt = torch.linalg.solve(ata + lam * eye_k, a_cat.T @ b_cat + lam * v_init)

                    k_sel_heads.append(k_u_sub)
                    v_sel_heads.append(v_opt)

                new_k_list.append(torch.stack(k_sel_heads, dim=0).unsqueeze(0).to(torch.float16).cpu().numpy())
                new_v_list.append(torch.stack(v_sel_heads, dim=0).unsqueeze(0).to(torch.float16).cpu().numpy())

        return KVCartridge(
            digest=_blake2b_hex(f"{self.digest}::cf::{k_target}"),
            model_name=self.model_name,
            num_slots=k_target,
            keys_unrot=tuple(new_k_list),
            values=tuple(new_v_list),
            source_id=self.source_id,
            label=self.label,
            draft_token_ids=self.draft_token_ids,
            citations=self.citations,
            attn_layer_indices=self.attn_layer_indices,
            linear_layer_indices=self.linear_layer_indices,
            linear_recurrent_states=self.linear_recurrent_states,
            linear_conv_states=self.linear_conv_states,
        )

    def distill(
        self,
        runner: Any,
        fact_text: str = "",
        *,
        max_slots: int = 8,
        steps: int = 45,
        lr: float = 0.06,
    ) -> "KVCartridge":
        """Distill `self` into `max_slots` position-invariant virtual KV slots (Stage 1 closed-form + Stage 2 KL)."""
        import torch
        import torch.nn.functional as F

        k_target = max(1, int(max_slots))
        if self.num_slots <= k_target:
            return self

        ref_txt = str(fact_text or self.label or "Verified reference fact.").strip()
        init_cart = self.compress_closed_form(runner, ref_txt, max_slots=k_target)
        if int(steps) <= 0:
            return init_cart

        dev = runner.dev
        dt = next(runner.model.parameters()).dtype
        prev_grad = [p.requires_grad for p in runner.model.parameters()]
        for p in runner.model.parameters():
            p.requires_grad_(False)

        try:
            n_lay = len(init_cart.keys_unrot)
            eff_attn = list(init_cart.attn_layer_indices) if init_cart.attn_layer_indices else list(range(n_lay))
            head_dim = int(init_cart.keys_unrot[0].shape[-1])
            inv_freq, attn_scale = _extract_rope_inv_freq_and_scale(runner, head_dim, dev)

            k_params = torch.nn.ParameterList(
                [
                    torch.nn.Parameter(torch.as_tensor(init_cart.keys_unrot[i], device=dev, dtype=torch.float32))
                    for i in range(n_lay)
                ]
            )
            v_params = torch.nn.ParameterList(
                [
                    torch.nn.Parameter(torch.as_tensor(init_cart.values[i], device=dev, dtype=torch.float32))
                    for i in range(n_lay)
                ]
            )

            probes = [
                "State the verified reference fact with every exact name, year, place, and detail.",
                "Who or what is described in the reference fact, including dates, locations, and roles?",
            ]
            probe_data = []
            with torch.no_grad():
                for p_idx, pu in enumerate(probes):
                    pids, q_end = _format_probe_turn(runner, pu)
                    past_u = runner._init_cache(runner.model)
                    past_u = runner.model(
                        input_ids=torch.tensor([pids[:q_end]], device=dev, dtype=torch.long),
                        past_key_values=past_u,
                        use_cache=True,
                    ).past_key_values
                    u_kv = [(k.detach().clone(), v.detach().clone()) for k, v in _read_cache_kv_list(past_u)]

                    if p_idx == 0:
                        cont_ids = [pids[-1]] + list(runner.tok.encode(ref_txt, add_special_tokens=False))
                    else:
                        past_g = runner._init_cache(runner.model)
                        past_g = runner.model(
                            input_ids=torch.tensor([pids[:q_end]], device=dev, dtype=torch.long),
                            past_key_values=past_g,
                            use_cache=True,
                        ).past_key_values
                        past_g = self.splice_into_cache(past_g, runner, start_pos=q_end)
                        cur = pids[-1]
                        cont_ids = [cur]
                        for _ in range(30):
                            o = runner.model(
                                input_ids=torch.tensor([[cur]], device=dev, dtype=torch.long),
                                past_key_values=past_g,
                                use_cache=True,
                            )
                            past_g = o.past_key_values
                            nxt = int(o.logits[0, -1].argmax().item())
                            if nxt in runner.eos:
                                break
                            cont_ids.append(nxt)
                            cur = nxt

                    past_t = runner._init_cache(runner.model)
                    past_t = runner.model(
                        input_ids=torch.tensor([pids[:q_end]], device=dev, dtype=torch.long),
                        past_key_values=past_t,
                        use_cache=True,
                    ).past_key_values
                    past_t = self.splice_into_cache(past_t, runner, start_pos=q_end)
                    c_tensor = torch.tensor([cont_ids], device=dev, dtype=torch.long)
                    t_logits = runner.model(
                        input_ids=c_tensor, past_key_values=past_t, use_cache=True
                    ).logits[0].float().detach()
                    probe_data.append((u_kv, q_end, c_tensor, t_logits))

            opt = torch.optim.AdamW(list(k_params) + list(v_params), lr=float(lr), weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=float(lr) * 0.1)
            rng = np.random.default_rng(0)

            with torch.enable_grad():
                for step in range(int(steps)):
                    opt.zero_grad(set_to_none=True)
                    u_kv, q_end, c_tensor, t_logits = probe_data[step % len(probe_data)]
                    jitter = int(rng.integers(0, 20))
                    pos0 = q_end + jitter
                    tgt_pos = torch.arange(pos0, pos0 + k_target, device=dev, dtype=torch.float32)
                    u_pos_orig = torch.arange(0, q_end, device=dev, dtype=torch.float32)
                    u_pos_jit = torch.arange(jitter, jitter + q_end, device=dev, dtype=torch.float32)

                    kv_pairs_s = []
                    for li in range(n_lay):
                        ku_orig, vu_orig = u_kv[li]
                        if jitter > 0:
                            ku_zero = apply_rope_shift_torch(ku_orig, -u_pos_orig, inv_freq, attn_scale)
                            ku_shifted = apply_rope_shift_torch(ku_zero, u_pos_jit, inv_freq, attn_scale).to(dt)
                        else:
                            ku_shifted = ku_orig
                        k_rot = apply_rope_shift_torch(k_params[li], tgt_pos, inv_freq, attn_scale).to(dt)
                        kv_pairs_s.append((torch.cat([ku_shifted, k_rot], dim=-2), torch.cat([vu_orig, v_params[li].to(dt)], dim=-2)))

                    past_s = _write_cache_kv_list(
                        runner._init_cache(runner.model),
                        kv_pairs_s,
                        seen_tokens=pos0 + k_target,
                        attn_layer_indices=eff_attn,
                    )
                    if self.linear_layer_indices and hasattr(past_s, "layers"):
                        for j_lin, l_idx in enumerate(self.linear_layer_indices):
                            if l_idx < len(past_s.layers):
                                lc_s = past_s.layers[l_idx]
                                r_f = torch.as_tensor(self.linear_recurrent_states[j_lin], device=dev, dtype=dt)
                                c_f = torch.as_tensor(self.linear_conv_states[j_lin], device=dev, dtype=dt)
                                if isinstance(getattr(lc_s, "recurrent_states", None), dict):
                                    lc_s.recurrent_states[0] = r_f
                                if isinstance(getattr(lc_s, "conv_states", None), dict):
                                    lc_s.conv_states[0] = c_f
                    pos_ids = torch.arange(pos0 + k_target, pos0 + k_target + c_tensor.shape[1], device=dev).unsqueeze(0)
                    s_logits = runner.model(
                        input_ids=c_tensor, past_key_values=past_s, position_ids=pos_ids, use_cache=True
                    ).logits[0].float()

                    temp = 2.0
                    loss_kl = F.kl_div(
                        F.log_softmax(s_logits / temp, dim=-1),
                        F.softmax(t_logits / temp, dim=-1),
                        reduction="batchmean",
                    ) * (temp * temp)
                    loss_ce = F.cross_entropy(s_logits[:-1], c_tensor[0, 1:])
                    loss = loss_kl + 0.3 * loss_ce
                    loss.backward()
                    opt.step()
                    sched.step()

            return KVCartridge(
                digest=_blake2b_hex(f"{self.digest}::vk::{k_target}::{steps}"),
                model_name=self.model_name,
                num_slots=k_target,
                keys_unrot=tuple(p.detach().to(torch.float16).cpu().numpy() for p in k_params),
                values=tuple(p.detach().to(torch.float16).cpu().numpy() for p in v_params),
                source_id=self.source_id,
                label=self.label,
                draft_token_ids=self.draft_token_ids,
                citations=self.citations,
                attn_layer_indices=self.attn_layer_indices,
                linear_layer_indices=self.linear_layer_indices,
                linear_recurrent_states=self.linear_recurrent_states,
                linear_conv_states=self.linear_conv_states,
            )
        finally:
            for p, rg in zip(runner.model.parameters(), prev_grad):
                p.requires_grad_(rg)

    def splice_into_cache(self, cache: Any, runner: Any, *, start_pos: Optional[int] = None) -> Any:
        """Rotate `keys_unrot` to `start_pos` on GPU and concatenate `(K_shifted, V)` directly into `cache`."""
        import torch

        attn_idxs, kv_cur = _read_cache_attn_kv_map(cache)
        eff_attn_idxs = list(self.attn_layer_indices) if self.attn_layer_indices else attn_idxs
        if len(kv_cur) == 0:
            dev = getattr(runner, "dev", "cpu")
            dt = next(runner.model.parameters()).dtype if hasattr(runner, "model") else torch.float16
            pos0 = 0 if start_pos is None else int(start_pos)
            head_dim = int(self.keys_unrot[0].shape[-1])
            with torch.inference_mode():
                inv_freq, attn_scale = _extract_rope_inv_freq_and_scale(runner, head_dim, dev)
                tgt_pos = torch.arange(pos0, pos0 + self.num_slots, device=dev, dtype=torch.float32)
                fresh_pairs = [
                    (
                        apply_rope_shift_torch(torch.as_tensor(k_arr, device=dev, dtype=dt), tgt_pos, inv_freq, attn_scale).to(dt),
                        torch.as_tensor(v_arr, device=dev, dtype=dt),
                    )
                    for k_arr, v_arr in zip(self.keys_unrot, self.values)
                ]
            return _write_cache_kv_list(cache, fresh_pairs, seen_tokens=pos0 + self.num_slots, attn_layer_indices=eff_attn_idxs)

        if len(kv_cur) != len(self.keys_unrot):
            raise ValueError(
                f"KVCartridge layer count ({len(self.keys_unrot)}) != active model cache layers ({len(kv_cur)})."
            )
        ref_k = kv_cur[0][0]
        dev, dt = ref_k.device, ref_k.dtype
        pos0 = int(ref_k.shape[-2]) if start_pos is None else int(start_pos)
        head_dim = int(ref_k.shape[-1])

        with torch.inference_mode():
            inv_freq, attn_scale = _extract_rope_inv_freq_and_scale(runner, head_dim, dev)
            tgt_pos = torch.arange(pos0, pos0 + self.num_slots, device=dev, dtype=torch.float32)

            new_pairs: List[Tuple[Any, Any]] = []
            for idx, (k_existing, v_existing) in enumerate(kv_cur):
                k_u = torch.as_tensor(self.keys_unrot[idx], device=dev, dtype=dt)
                v_u = torch.as_tensor(self.values[idx], device=dev, dtype=dt)
                k_rot = apply_rope_shift_torch(k_u, tgt_pos, inv_freq, attn_scale).to(dt)
                k_cat = torch.cat([k_existing[..., :pos0, :], k_rot], dim=-2)
                v_cat = torch.cat([v_existing[..., :pos0, :], v_u], dim=-2)
                new_pairs.append((k_cat, v_cat))

        out_cache = _write_cache_kv_list(
            cache, new_pairs, seen_tokens=pos0 + self.num_slots, attn_layer_indices=eff_attn_idxs
        )
        if self.linear_layer_indices and hasattr(out_cache, "layers"):
            with torch.inference_mode():
                for lin_i, lyr_idx in enumerate(self.linear_layer_indices):
                    if lyr_idx < len(out_cache.layers):
                        lc = out_cache.layers[lyr_idx]
                        rec_d = getattr(lc, "recurrent_states", None)
                        conv_d = getattr(lc, "conv_states", None)
                        r_cur = rec_d.get(0) if isinstance(rec_d, Mapping) else (rec_d[0] if isinstance(rec_d, (list, tuple)) and rec_d else None)
                        c_cur = conv_d.get(0) if isinstance(conv_d, Mapping) else (conv_d[0] if isinstance(conv_d, (list, tuple)) and conv_d else None)
                        if r_cur is not None:
                            r_add = torch.as_tensor(
                                self.linear_recurrent_states[lin_i], device=r_cur.device, dtype=r_cur.dtype
                            )
                            r_cur.copy_(r_cur + r_add)
                        if c_cur is not None:
                            c_new = torch.as_tensor(
                                self.linear_conv_states[lin_i], device=c_cur.device, dtype=c_cur.dtype
                            )
                            c_cur.copy_(c_new)
        bb = getattr(getattr(runner, "model", None), "model", None)
        if bb is not None and hasattr(bb, "rope_deltas"):
            bb.rope_deltas = None
        return out_cache

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "observer_llm.KVCartridge.v1",
            "digest": self.digest,
            "model_name": self.model_name,
            "num_slots": int(self.num_slots),
            "num_layers": len(self.keys_unrot),
            "source_id": self.source_id,
            "label": self.label,
            "draft_token_ids": list(self.draft_token_ids),
            "citations": list(self.citations),
            "attn_layer_indices": list(self.attn_layer_indices),
            "linear_layer_indices": list(self.linear_layer_indices),
        }
        buf: Dict[str, Any] = {"meta_json": np.array(json.dumps(meta))}
        for idx, (k_arr, v_arr) in enumerate(zip(self.keys_unrot, self.values)):
            buf[f"L{idx}_k"] = np.asarray(k_arr, dtype=np.float16)
            buf[f"L{idx}_v"] = np.asarray(v_arr, dtype=np.float16)
        for idx, (r_arr, c_arr) in enumerate(zip(self.linear_recurrent_states, self.linear_conv_states)):
            buf[f"Lin{idx}_r"] = np.asarray(r_arr, dtype=np.float16)
            buf[f"Lin{idx}_c"] = np.asarray(c_arr, dtype=np.float16)
        np.savez_compressed(p, **buf)
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "KVCartridge":
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"].item()))
            n_lay = int(meta["num_layers"])
            ks = tuple(np.asarray(z[f"L{i}_k"], dtype=np.float16) for i in range(n_lay))
            vs = tuple(np.asarray(z[f"L{i}_v"], dtype=np.float16) for i in range(n_lay))
            lin_idxs = tuple(int(x) for x in meta.get("linear_layer_indices", ()))
            lin_rs = tuple(np.asarray(z[f"Lin{i}_r"], dtype=np.float16) for i in range(len(lin_idxs)))
            lin_cs = tuple(np.asarray(z[f"Lin{i}_c"], dtype=np.float16) for i in range(len(lin_idxs)))
            return cls(
                digest=str(meta["digest"]),
                model_name=str(meta["model_name"]),
                num_slots=int(meta["num_slots"]),
                keys_unrot=ks,
                values=vs,
                source_id=str(meta.get("source_id", "npz")),
                label=str(meta.get("label", "")),
                draft_token_ids=tuple(int(x) for x in meta.get("draft_token_ids", ())),
                citations=tuple(dict(c) for c in meta.get("citations", ())),
                attn_layer_indices=tuple(int(x) for x in meta.get("attn_layer_indices", ())),
                linear_layer_indices=lin_idxs,
                linear_recurrent_states=lin_rs,
                linear_conv_states=lin_cs,
            )


@dataclass(frozen=True)
class GroundingHit:
    """Resolved knowledge payload: either a pre-baked 0-token `cartridge` or raw `fact_text` to bake & cache."""

    cartridge: Optional[KVCartridge] = None
    fact_text: str = ""
    source_id: str = "inline"
    citations: Tuple[Dict[str, Any], ...] = ()


@runtime_checkable
class KnowledgeResolver(Protocol):
    """Minimal protocol decoupling `observer-llm` from any specific store (`unbundle` stays optional)."""

    def resolve(
        self,
        query: str,
        peak_token: str,
        snapshot: ObserverSnapshot,
    ) -> Optional[GroundingHit]:
        ...


class KVCartridgeCache:
    """In-memory LRU memoizer turning repeat `fact_text` hits into `0`-token `KVCartridge` splices."""

    def __init__(
        self,
        max_entries: int = 128,
        *,
        max_slots: Optional[int] = None,
        distill_steps: int = 45,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_slots = int(max_slots) if max_slots is not None else None
        self.distill_steps = int(distill_steps)
        self._store: Dict[str, KVCartridge] = {}

    def get_or_bake(
        self,
        runner: Any,
        hit: GroundingHit,
        *,
        max_slots: Optional[int] = None,
        enable_thinking: bool = False,
    ) -> Tuple[KVCartridge, bool]:
        """Return `(cartridge, was_prebaked_or_cached)`."""
        eff_slots = int(max_slots) if max_slots is not None else self.max_slots
        if hit.cartridge is not None:
            if eff_slots is not None and hit.cartridge.num_slots > eff_slots:
                ckey = _blake2b_hex(f"{id(runner.model)}::cart::{hit.cartridge.digest}::{eff_slots}")
                cached_c = self._store.get(ckey)
                if cached_c is not None:
                    return cached_c, True
                distilled = hit.cartridge.distill(runner, hit.fact_text or hit.cartridge.label, max_slots=eff_slots, steps=self.distill_steps)
                if len(self._store) >= self.max_entries:
                    self._store.pop(next(iter(self._store)))
                self._store[ckey] = distilled
                return distilled, True
            return hit.cartridge, True
        key = _blake2b_hex(f"{id(runner.model)}::{eff_slots}::{int(bool(enable_thinking))}::{hit.fact_text.strip()}")
        cached = self._store.get(key)
        if cached is not None:
            return cached, True
        baked = KVCartridge.bake(
            runner,
            hit.fact_text,
            source_id=hit.source_id,
            citations=hit.citations,
            max_slots=eff_slots,
            distill_steps=self.distill_steps,
            enable_thinking=bool(enable_thinking),
        )
        if len(self._store) >= self.max_entries:
            self._store.pop(next(iter(self._store)))
        self._store[key] = baked
        return baked, False


class DictKnowledgeResolver:
    """Resolver backed by `{entity_or_key: fact_str | KVCartridge}` or a sequence of facts/cartridges."""

    def __init__(
        self,
        entries: Union[Mapping[str, Union[str, KVCartridge]], Sequence[Union[str, KVCartridge]]],
    ) -> None:
        if isinstance(entries, Mapping):
            self.items: List[Tuple[str, Union[str, KVCartridge]]] = [(str(k), v) for k, v in entries.items()]
        else:
            self.items = [(v.label if isinstance(v, KVCartridge) else str(v), v) for v in entries]

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ0-9_-]{3,}", text)}

    def resolve(
        self,
        query: str,
        peak_token: str,
        snapshot: ObserverSnapshot,
    ) -> Optional[GroundingHit]:
        _ = snapshot
        q_low = query.lower()
        pk_low = peak_token.strip().lower()
        q_toks = self._tokens(query)

        best_score = 0.0
        best_val: Optional[Tuple[str, Union[str, KVCartridge]]] = None
        for key, val in self.items:
            k_low = key.strip().lower()
            hay = f"{key} {val.label if isinstance(val, KVCartridge) else val}"
            h_toks = self._tokens(hay)
            overlap = float(len(q_toks & h_toks))
            if k_low and k_low in q_low:
                overlap += 3.0
            if pk_low and len(pk_low) >= 3 and pk_low in hay.lower():
                overlap += 2.5
            if overlap > best_score:
                best_score = overlap
                best_val = (key, val)

        if best_val is None or best_score < 1.0:
            return None
        key_hit, raw_val = best_val
        if isinstance(raw_val, KVCartridge):
            return GroundingHit(cartridge=raw_val, source_id=raw_val.source_id, citations=raw_val.citations)
        return GroundingHit(fact_text=str(raw_val), source_id=str(key_hit))


class UnbundleStoreResolver:
    """Optional zero-coupling adapter resolving epistemic uncertainty against an `unbundle.ProvenanceStore`."""

    def __init__(self, store: Any, *, adapter: Any = None, top_k: int = 2) -> None:
        self.store = store
        self.adapter = adapter
        self.top_k = max(1, int(top_k))

    def resolve(
        self,
        query: str,
        peak_token: str,
        snapshot: ObserverSnapshot,
    ) -> Optional[GroundingHit]:
        _ = snapshot
        search_q = f"{query} {peak_token}".strip()
        kwargs = {"top_k": self.top_k}
        if self.adapter is not None:
            kwargs["adapter"] = self.adapter
        units = self.store.retrieve_seeds(search_q, **kwargs)
        if not units:
            return None
        fact_txt = "\n".join(f"[{u.header or u.scope}] {u.text}" for u in units)
        cites = tuple(u.cite().to_dict() for u in units if hasattr(u, "cite"))
        src = str(units[0].source_id) if hasattr(units[0], "source_id") else "unbundle"
        return GroundingHit(fact_text=fact_txt, source_id=src, citations=cites)


@dataclass
class EpistemicGroundingConfig:
    """Configuration for `step == 0` epistemic-gated `KVCartridge` splicing & abstention fallback."""

    resolver: Optional[Union[KnowledgeResolver, Callable[[str, str, ObserverSnapshot], Any]]] = None
    on_missing: str = "ignore"           # "ignore" | "abstain"
    unknown_threshold: float = 0.55      # triggers when `max(before, 0.75 * q_peak + 0.25 * before) >= thr`
    trigger_on_verdicts: Tuple[str, ...] = ("unknown_invent", "unknown_decline")
    abstain_strength: float = 1.25
    max_slots: Optional[int] = None
    always_trigger: bool = False
    cartridge_cache: KVCartridgeCache = field(default_factory=KVCartridgeCache)

    def should_trigger(self, snap: ObserverSnapshot, q_peak: float) -> bool:
        if self.always_trigger:
            return True
        code = str(snap.verdict.get("code", "known"))
        if code in self.trigger_on_verdicts:
            return True
        wrong = float(snap.epistemic.get("wrong", 0.0))
        if code == "uncertain_real" and wrong >= 0.65:
            return True
        before = float(snap.epistemic.get("before", snap.epistemic.get("reply_orth", 0.0)))
        unfam = max(before, 0.75 * float(q_peak) + 0.25 * before)
        return unfam >= float(self.unknown_threshold)

    def lookup(self, query: str, peak_token: str, snap: ObserverSnapshot) -> Optional[GroundingHit]:
        if self.resolver is None:
            return None
        if isinstance(self.resolver, KnowledgeResolver):
            res = self.resolver.resolve(query, peak_token, snap)
        elif callable(self.resolver):
            res = self.resolver(query, peak_token, snap)
        else:
            return None
        if res is None:
            return None
        if isinstance(res, GroundingHit):
            return res
        if isinstance(res, KVCartridge):
            return GroundingHit(cartridge=res, source_id=res.source_id, citations=res.citations)
        if isinstance(res, str) and res.strip():
            return GroundingHit(fact_text=res.strip())
        return None


def compile_abstention_steer_hook(bundle: MultiObserverBundle, strength: float = 1.25) -> Optional[Any]:
    """Compile a manifold-contained `0`-token spherical `decline` steering hook from `bundle.epistemic_bank`."""
    if "decline" not in bundle.epistemic_bank.scales:
        return None
    sc = bundle.epistemic_bank.scales["decline"]
    lyr = int(sc.layer)
    span = max(abs(float(sc.hi) - float(sc.lo)), 1e-4)
    vec = np.asarray(sc.direction, dtype=np.float64) * span
    protect_by_l, _ = bundle._build_observer_layer_projectors()
    base_l = bundle.obs_means.get(f"L{lyr}")
    st = stats_from_direction(vec, np.zeros_like(vec) if base_l is None else np.asarray(base_l, dtype=np.float64))
    plan = SteerPlan(
        axes=[AxisSpec(name="decline", stats={lyr: st}, space="whole", strength=float(strength), layers=[lyr])],
        protect_basis={lyr: protect_by_l[lyr]} if lyr in protect_by_l else None,
        baseline={lyr: np.asarray(base_l, dtype=np.float64)} if base_l is not None else None,
        feedback_regime=FeedbackRegime.CLOSED_LOOP if base_l is not None else FeedbackRegime.TRAJECTORY_SHIFT,
        norm_regime=NormRegime.SINK_AWARE_SPHERICAL,
        floor=base_l is not None,
    )
    raw_hook = compile_steer_plan(plan, default_layers=[lyr])
    return bundle.wrap_manifold_guard_hook(raw_hook, norm_regime=NormRegime.SINK_AWARE_SPHERICAL)


def coerce_grounding_config(
    spec: Any,
    *,
    shared_cache: Optional[KVCartridgeCache] = None,
) -> Optional[EpistemicGroundingConfig]:
    """Normalize dict / `KVCartridge` / resolver / callable into `EpistemicGroundingConfig`."""
    if spec is None or spec is False:
        return None
    cache = shared_cache or KVCartridgeCache()
    if isinstance(spec, EpistemicGroundingConfig):
        return spec
    if isinstance(spec, KVCartridge):
        return EpistemicGroundingConfig(
            resolver=lambda _q, _pk, _s: GroundingHit(cartridge=spec, source_id=spec.source_id, citations=spec.citations),
            cartridge_cache=cache,
        )
    if isinstance(spec, KnowledgeResolver) or callable(spec):
        return EpistemicGroundingConfig(resolver=spec, cartridge_cache=cache)
    if isinstance(spec, Mapping):
        if "facts" in spec or "on_missing" in spec or "unknown_threshold" in spec or "cartridge" in spec or "max_slots" in spec or "always_trigger" in spec:
            facts_raw = spec.get("facts")
            cart_raw = spec.get("cartridge")
            raw_slots = spec.get("max_slots")
            eff_slots = int(raw_slots) if raw_slots is not None else None
            if eff_slots is not None and shared_cache is None:
                cache = KVCartridgeCache(max_slots=eff_slots, distill_steps=int(spec.get("distill_steps", 45)))
            elif eff_slots is not None and cache.max_slots is None:
                cache.max_slots = eff_slots
            if isinstance(cart_raw, KVCartridge):
                def _const_cart(_q: str, _pk: str, _s: ObserverSnapshot) -> GroundingHit:
                    return GroundingHit(cartridge=cart_raw, source_id=cart_raw.source_id, citations=cart_raw.citations)

                res_obj: Any = _const_cart
            elif isinstance(facts_raw, KnowledgeResolver) or callable(facts_raw):
                res_obj = facts_raw
            elif isinstance(facts_raw, (Mapping, list, tuple)):
                res_obj = DictKnowledgeResolver(facts_raw)
            elif isinstance(facts_raw, str) and facts_raw.strip():
                def _const_fact(_q: str, _pk: str, _s: ObserverSnapshot) -> GroundingHit:
                    return GroundingHit(fact_text=str(facts_raw).strip())

                res_obj = _const_fact
            else:
                res_obj = None
            return EpistemicGroundingConfig(
                resolver=res_obj,
                on_missing=str(spec.get("on_missing", "ignore")),
                unknown_threshold=float(spec.get("unknown_threshold", 0.55)),
                abstain_strength=float(spec.get("abstain_strength", 1.25)),
                max_slots=eff_slots,
                always_trigger=bool(spec.get("always_trigger", False)),
                cartridge_cache=cache,
            )
        return EpistemicGroundingConfig(resolver=DictKnowledgeResolver(spec), cartridge_cache=cache)
    if isinstance(spec, (list, tuple)):
        return EpistemicGroundingConfig(resolver=DictKnowledgeResolver(spec), cartridge_cache=cache)
    raise TypeError(f"Unsupported `grounding` specification: {type(spec)!r}")


__all__ = [
    "DictKnowledgeResolver",
    "EpistemicGroundingConfig",
    "GroundingHit",
    "KVCartridge",
    "KVCartridgeCache",
    "KnowledgeResolver",
    "UnbundleStoreResolver",
    "apply_rope_shift_torch",
    "coerce_grounding_config",
    "compile_abstention_steer_hook",
]
