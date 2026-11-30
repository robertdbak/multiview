"""PyTorch / HuggingFace / TTS / DiT Forward-Hook Adapter (`TorchSteerPlug`).

Supports causal & bidirectional LLMs (`Llama`, `Qwen`, `SmolLM`, `LFM`, `MiniCPM`, `Mistral`, `Gemma`, `RoBERTa`),
speech backbones (`Pocket-TTS`, `Qwen3-TTS`, `Maya1`, `Chatterbox`), and diffusion `DiT` / `U-Net` blocks.
"""

from __future__ import annotations

from contextlib import contextmanager
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .driving import split_clauses
from .linalg import pool_token_spans


_COMMON_LAYER_PATHS: Tuple[str, ...] = (
    "model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
    "language_model.layers",
    "model.model.layers",
    "layers",
    "talker.model.layers",
    "model.talker.model.layers",
    "flow_lm.transformer.layers",
    "lm.transformer.layers",
    "t3.tfmr.layers",
    "tfmr.layers",
    "transformer.layers",
    "transformer.h",
    "encoder.layer",
    "roberta.encoder.layer",
    "model.decoder.layers",
    "decoder.layers",
    "transformer_blocks",
    "single_transformer_blocks",
    "joint_blocks",
    "blocks",
    "model.diffusion_model.blocks",
)


def _is_unet_backbone(root: Any) -> bool:
    return hasattr(root, "down_blocks") and hasattr(root, "up_blocks")


def find_transformer_layers(model_or_layers: Any) -> List[Any]:
    """Locate sequential transformer/decoder or U-Net blocks on any PyTorch backbone."""
    import torch.nn as nn

    if isinstance(model_or_layers, (list, tuple, nn.ModuleList)):
        return list(model_or_layers)
    if _is_unet_backbone(model_or_layers):
        raw_blocks = [
            *list(model_or_layers.down_blocks),
            getattr(model_or_layers, "mid_block", None),
            *list(model_or_layers.up_blocks),
        ]
        layers = [m for m in raw_blocks if m is not None]
        if layers:
            return layers
    for path in _COMMON_LAYER_PATHS:
        obj = model_or_layers
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            layers = list(obj)
            if layers:
                return layers
        except (AttributeError, TypeError):
            continue
    if hasattr(model_or_layers, "unet") and _is_unet_backbone(model_or_layers.unet):
        return find_transformer_layers(model_or_layers.unet)
    if hasattr(model_or_layers, "transformer"):
        return find_transformer_layers(model_or_layers.transformer)
    raise RuntimeError(f"Could not auto-discover transformer layers on {type(model_or_layers).__name__}.")


class CaptureBuffer(dict):
    """Per-layer list of captured numpy arrays with `.merged(skip_prefill=..., drop_first_token=...)`."""

    def merged(self, *, skip_prefill: bool = False, drop_first_token: bool = False) -> Dict[int, np.ndarray]:
        out: Dict[int, np.ndarray] = {}
        for layer, chunks in self.items():
            parts = chunks[1:] if (skip_prefill and len(chunks) > 1 and chunks[0].shape[0] > 1) else chunks
            if not parts:
                out[int(layer)] = np.zeros((0, 0), dtype=np.float32)
                continue
            cat = np.concatenate(parts, axis=0)
            if drop_first_token and len(cat) >= 2:
                cat = cat[1:]
            out[int(layer)] = cat
        return out


class TorchSteerPlug:
    """Zero-wrapper PyTorch forward-hook plug-in for capturing states and applying `statedrive` hooks."""

    def __init__(
        self,
        model_or_layers: Any,
        dev: Optional[Any] = None,
        one_shot: bool = False,
        channels_first: Optional[bool] = None,
    ):
        import torch

        if channels_first is None:
            channels_first = _is_unet_backbone(model_or_layers) or (
                hasattr(model_or_layers, "unet") and _is_unet_backbone(model_or_layers.unet)
            )
        self.channels_first = bool(channels_first)
        self.layers = find_transformer_layers(model_or_layers)
        self.n_layers = len(self.layers)
        self.one_shot = bool(one_shot)
        if dev is None:
            p = next((p for ly in self.layers for p in ly.parameters()), None)
            self.dev = p.device if p is not None else torch.device("cpu")
        else:
            self.dev = torch.device(dev)

    @property
    def n_layer(self) -> int:
        return self.n_layers

    @contextmanager
    def capture(self, layers: Iterable[int], start: int = 0, batch_idx: Optional[int] = 0):
        """Record hidden states `(T, D)` at `layers` without mutating the forward pass."""
        buf = CaptureBuffer({int(l): [] for l in layers})
        handles = []
        ch_first = self.channels_first
        for il in list(buf.keys()):
            def _make_hook(layer_idx: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    if h.dim() == 2:
                        sub = h[start:]
                    elif h.dim() == 4 and ch_first:
                        bsz, c_dim, h_sp, w_sp = h.shape
                        flat = h.permute(0, 2, 3, 1).reshape(bsz, h_sp * w_sp, c_dim)
                        if batch_idx is None:
                            sub = flat[:, start:].reshape(-1, c_dim)
                        else:
                            b_i = min(int(batch_idx), bsz - 1)
                            sub = flat[b_i, start:]
                    elif h.dim() == 4:
                        bsz, h_sp, w_sp, c_dim = h.shape
                        flat = h.reshape(bsz, h_sp * w_sp, c_dim)
                        if batch_idx is None:
                            sub = flat[:, start:].reshape(-1, c_dim)
                        else:
                            b_i = min(int(batch_idx), bsz - 1)
                            sub = flat[b_i, start:]
                    else:
                        if batch_idx is None:
                            sub = h[:, start:].reshape(-1, h.shape[-1])
                        else:
                            b_i = min(int(batch_idx), h.shape[0] - 1)
                            sub = h[b_i, start:]
                    buf[layer_idx].append(sub.detach().float().cpu().numpy())
                return _hk

            handles.append(self.layers[il].register_forward_hook(_make_hook(il)))
        try:
            yield buf
        finally:
            for h in handles:
                h.remove()

    @contextmanager
    def steer(
        self,
        hook_fn: Callable[[int, int, Any], Any],
        steer_prefill: bool = False,
        start: int = 0,
        layers: Optional[Iterable[int]] = None,
        batch_idx: Optional[int] = 0,
    ):
        """Apply `hook_fn(step, layer, rows)` across decode steps (or single-pass `one_shot=True`)."""
        import torch

        if hasattr(hook_fn, "reset_step_state"):
            hook_fn.reset_step_state()
        elif hasattr(hook_fn, "reset"):
            hook_fn.reset()

        state = {"step": 0}
        do_prefill = bool(steer_prefill or self.one_shot)
        ch_first = self.channels_first
        if layers is not None:
            target_ls = {int(l) for l in layers}
        elif getattr(hook_fn, "active_layers", None) is not None:
            target_ls = {int(l) for l in hook_fn.active_layers if 0 <= int(l) < self.n_layers}
        else:
            target_ls = set(range(self.n_layers))

        step_sentinel = max(target_ls) if (self.one_shot and target_ls) else (self.n_layers - 1)
        handles = []

        for il in range(self.n_layers):
            if il not in target_ls and il != step_sentinel:
                continue

            def _make_hook(layer_idx: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    step = state["step"]
                    is_2d = h.dim() == 2
                    is_4d_cf = h.dim() == 4 and ch_first
                    if is_2d:
                        is_prefill = h.shape[0] > 1
                    elif is_4d_cf:
                        is_prefill = (h.shape[2] * h.shape[3]) > 1
                    elif h.dim() == 4:
                        is_prefill = (h.shape[1] * h.shape[2]) > 1
                    else:
                        is_prefill = h.shape[1] > 1
                    new_out = None

                    if layer_idx in target_ls and (do_prefill or not is_prefill):
                        if is_2d:
                            sub = h[start:]
                            if sub.shape[0] > 0:
                                edited = hook_fn(step, layer_idx, sub.float()).to(h.dtype)
                                h2 = torch.cat([h[:start], edited], dim=0) if start > 0 else edited
                                new_out = (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
                        elif is_4d_cf:
                            bsz, c_dim, h_sp, w_sp = h.shape
                            n_sp = h_sp * w_sp
                            if batch_idx is None:
                                flat = h.permute(0, 2, 3, 1).reshape(bsz, n_sp, c_dim)
                                sub = flat[:, start:]
                                if sub.numel() > 0:
                                    rows_in = sub.reshape(-1, c_dim).float()
                                    rows = hook_fn(step, layer_idx, rows_in).to(h.dtype).reshape(bsz, n_sp - start, c_dim)
                                    full = torch.cat([flat[:, :start], rows], dim=1) if start > 0 else rows
                                    h2 = full.reshape(bsz, h_sp, w_sp, c_dim).permute(0, 3, 1, 2).contiguous()
                                    new_out = (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
                            else:
                                bi = min(int(batch_idx), bsz - 1)
                                flat_b = h[bi].permute(1, 2, 0).reshape(n_sp, c_dim)
                                sub = flat_b[start:]
                                if sub.numel() > 0:
                                    rows = hook_fn(step, layer_idx, sub.float()).to(h.dtype)
                                    full_b = torch.cat([flat_b[:start], rows], dim=0) if start > 0 else rows
                                    h2 = h.clone()
                                    h2[bi] = full_b.reshape(h_sp, w_sp, c_dim).permute(2, 0, 1)
                                    new_out = (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
                        elif h.dim() == 4:
                            bsz, h_sp, w_sp, c_dim = h.shape
                            n_sp = h_sp * w_sp
                            if batch_idx is None:
                                flat = h.reshape(bsz, n_sp, c_dim)
                                sub = flat[:, start:]
                                if sub.numel() > 0:
                                    rows_in = sub.reshape(-1, c_dim).float()
                                    rows = hook_fn(step, layer_idx, rows_in).to(h.dtype).reshape(bsz, n_sp - start, c_dim)
                                    full = torch.cat([flat[:, :start], rows], dim=1) if start > 0 else rows
                                    h2 = full.reshape(bsz, h_sp, w_sp, c_dim)
                                    new_out = (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
                            else:
                                bi = min(int(batch_idx), bsz - 1)
                                flat_b = h[bi].reshape(n_sp, c_dim)
                                sub = flat_b[start:]
                                if sub.numel() > 0:
                                    rows = hook_fn(step, layer_idx, sub.float()).to(h.dtype)
                                    full_b = torch.cat([flat_b[:start], rows], dim=0) if start > 0 else rows
                                    h2 = h.clone()
                                    h2[bi] = full_b.reshape(h_sp, w_sp, c_dim)
                                    new_out = (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
                        elif batch_idx is None:
                            bsz = h.shape[0]
                            h2 = h.clone()
                            for bi in range(bsz):
                                sub = h[bi, start:]
                                if sub.shape[0] > 0:
                                    edited = hook_fn(step, layer_idx, sub.float()).to(h.dtype)
                                    h2[bi] = torch.cat([h[bi, :start], edited], dim=0) if start > 0 else edited
                            new_out = (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
                        else:
                            bi = min(int(batch_idx), h.shape[0] - 1)
                            sub = h[bi, start:]
                            if sub.shape[0] > 0:
                                edited = hook_fn(step, layer_idx, sub.float()).to(h.dtype)
                                full_b = torch.cat([h[bi, :start], edited], dim=0) if start > 0 else edited
                                h2 = h.clone()
                                h2[bi] = full_b
                                new_out = (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2

                    if layer_idx == step_sentinel and (do_prefill or not is_prefill):
                        state["step"] += 1
                    return new_out

                return _hk

            handles.append(self.layers[il].register_forward_hook(_make_hook(il)))

        try:
            yield state
        finally:
            for h in handles:
                h.remove()

    active = steer


TorchPlug = TorchSteerPlug


def capture_text_clauses(
    model: Any,
    tokenizer: Any,
    text: str,
    *,
    layer: Optional[int] = None,
    layers: Optional[Sequence[int]] = None,
    min_clause_words: int = 3,
    drop_first_token: bool = True,
) -> Union[Tuple[List[str], np.ndarray, List[np.ndarray]], List[Dict[str, Any]]]:
    """Run 1 forward pass of an HF LLM on `text` and pool word-final states across clauses.

    - If `layer: int` is passed: returns `(words, word_states, clause_states)` (backwards compatible).
    - If `layers: Sequence[int]` is passed: returns `[{'text': ..., 'word_span': (w0, w1), 'states': {l: (W_c, D)}}, ...]`.
    """
    import torch

    if layer is None and not layers:
        raise ValueError("Provide either `layer` or `layers` to `capture_text_clauses`.")

    clean = text.strip()
    word_matches = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", clean)]
    if not word_matches:
        raise ValueError("`text` must contain at least one whitespace-delimited word.")

    enc = tokenizer(clean, return_offsets_mapping=True, return_tensors="pt", add_special_tokens=True)
    dev = next(model.parameters()).device
    input_ids = enc["input_ids"].to(dev)
    offsets = enc["offset_mapping"][0].cpu().numpy()

    req_layers = [int(layer)] if layer is not None else [int(x) for x in layers]  # type: ignore[arg-type]
    plug = TorchSteerPlug(model, one_shot=True)
    with torch.no_grad(), plug.capture(req_layers) as buf:
        _ = model(input_ids=input_ids, use_cache=False)

    merged = buf.merged()
    w_spans = [(a, b) for a, b, _ in word_matches]
    words = [w for _, _, w in word_matches]
    clauses = split_clauses(clean, min_words=min_clause_words)

    word_states_by_l = {
        il: pool_token_spans(merged[il], offsets, w_spans, reduce="last", drop_first_token_sink=bool(drop_first_token))
        for il in req_layers
    }
    if layer is not None:
        ws = word_states_by_l[int(layer)]
        clause_states = [ws[w0:w1] for _, _, (w0, w1) in clauses]
        return words, ws, clause_states

    return [
        {
            "text": c_txt,
            "char_span": c_sp,
            "word_span": w_sp,
            "states": {il: word_states_by_l[il][w_sp[0] : w_sp[1]] for il in req_layers},
        }
        for c_txt, c_sp, w_sp in clauses
    ]


REPLY_TEMPLATE = "Message: {context}\nReply: {reply}"


def _reply_hidden_states(model: Any, tokenizer: Any, reply: str, context: str):
    """One forward pass of `REPLY_TEMPLATE`; returns (HF hidden_states tuple, reply token indices)."""
    import torch

    reply = reply.strip()
    if not reply:
        raise ValueError("`reply` must be non-empty.")
    head = REPLY_TEMPLATE.format(context=context.strip(), reply="")
    full = head + reply
    c0, c1 = len(head), len(full)
    enc = tokenizer(full, return_offsets_mapping=True, return_tensors="pt")
    dev = next(model.parameters()).device
    with torch.no_grad():
        out = model(input_ids=enc["input_ids"].to(dev), output_hidden_states=True, use_cache=False)
    offs = enc["offset_mapping"][0].cpu().numpy()
    sel = np.nonzero((offs[:, 1] > c0) & (offs[:, 0] < c1))[0]
    if len(sel) == 0:
        raise ValueError(f"no tokens fall inside the reply span for {reply[:40]!r}")
    return out.hidden_states, torch.as_tensor(sel, device=dev)


def capture_reply_mean(
    model: Any,
    tokenizer: Any,
    reply: str,
    *,
    context: str = "",
    hidden_index: int,
) -> np.ndarray:
    """Mean `hidden_states[hidden_index]` over the reply's tokens, with `context` as the message.

    This is the one capture used both to fit text StanceBanks on the Stance-21 corpus
    (`context` = prompt, `reply` = reply) and to read them at inference (`context` = preceding
    text, `reply` = the passage being read), so the bank is always read the way it was fitted.
    `hidden_index` indexes HF `output_hidden_states` (0 = embeddings, `i` = after block `i-1`).
    """
    hs, sel = _reply_hidden_states(model, tokenizer, reply, context)
    return hs[int(hidden_index)][0, sel].float().mean(dim=0).cpu().numpy().astype(np.float64)


def capture_reply_mean_all(model: Any, tokenizer: Any, reply: str, *, context: str = "") -> np.ndarray:
    """`capture_reply_mean` for every hidden index at once: `(n_layers + 1, D)` (row 0 = embeddings)."""
    import torch

    hs, sel = _reply_hidden_states(model, tokenizer, reply, context)
    return torch.stack([h[0, sel].float().mean(dim=0) for h in hs]).cpu().numpy().astype(np.float64)


def _load_hf_tokenizer(path: Any) -> Any:
    import json
    from pathlib import Path
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    p = Path(path)
    for loc_only in (True, False):
        try:
            return AutoTokenizer.from_pretrained(str(path), local_files_only=loc_only, trust_remote_code=True)
        except Exception:
            continue
    cfg_p = p / "tokenizer_config.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
    tmpl_p = p / "chat_template.jinja"
    return PreTrainedTokenizerFast(
        tokenizer_file=str(p / "tokenizer.json"),
        bos_token=cfg.get("bos_token"),
        eos_token=cfg.get("eos_token"),
        pad_token=cfg.get("pad_token"),
        chat_template=tmpl_p.read_text() if tmpl_p.exists() else None,
    )


class HFSteer:
    """HuggingFace CausalLM runner with layer hooks for state capture and per-token geometric steering."""

    def __init__(self, model_path: Union[str, Any], device: str = "cuda", dtype: Any = None):
        import os
        from pathlib import Path
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        if dtype is None:
            dtype = torch.bfloat16
        if not os.environ.get("HF_HOME") and Path("/mnt/Data2/second_home/.cache/huggingface").is_dir():
            os.environ["HF_HOME"] = "/mnt/Data2/second_home/.cache/huggingface"
        self.path = Path(model_path)
        self.dev = device if (str(device) != "cpu" and torch.cuda.is_available()) else "cpu"
        self.tok = _load_hf_tokenizer(model_path)
        hf_cfg = None
        for loc_only in (True, False):
            try:
                hf_cfg = AutoConfig.from_pretrained(str(model_path), local_files_only=loc_only, trust_remote_code=True)
                local_only = loc_only
                break
            except Exception:
                continue
        if hf_cfg is None:
            raise RuntimeError(f"Could not load HuggingFace config for {model_path!r}.")
        txt_cfg = getattr(hf_cfg, "text_config", None) or hf_cfg
        loaded_mdl = None
        use_vlm_loader = getattr(hf_cfg, "text_config", None) is not None

        def _load_with_kwargs(**extra_kw: Any) -> Any:
            mdl_out = None
            if use_vlm_loader:
                try:
                    from transformers import AutoModelForImageTextToText

                    mdl_out = AutoModelForImageTextToText.from_pretrained(
                        str(model_path),
                        config=hf_cfg,
                        dtype=dtype,
                        low_cpu_mem_usage=True,
                        local_files_only=local_only,
                        trust_remote_code=True,
                        **extra_kw,
                    )
                    if hasattr(getattr(mdl_out, "model", None), "visual"):
                        mdl_out.model.visual = None
                except Exception:
                    mdl_out = None
            if mdl_out is None:
                mdl_out = AutoModelForCausalLM.from_pretrained(
                    str(model_path),
                    config=txt_cfg,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=local_only,
                    trust_remote_code=True,
                    **extra_kw,
                )
            return mdl_out

        loaded_mdl = _load_with_kwargs()
        try:
            self.model = loaded_mdl.to(self.dev).eval()
        except torch.OutOfMemoryError:
            del loaded_mdl
            torch.cuda.empty_cache()
            free_b, _ = torch.cuda.mem_get_info()
            gpu_mib = max(1024, int(free_b // (1024 * 1024)) - 1536)
            self.model = _load_with_kwargs(
                device_map="auto",
                max_memory={0: f"{gpu_mib}MiB", "cpu": "24GiB"},
            ).eval()
            self.dev = str(next(self.model.parameters()).device)
        self.layers = find_transformer_layers(self.model)
        self.n_layer = len(self.layers)
        self.n_embd = int(getattr(self.model.config, "hidden_size", None) or getattr(txt_cfg, "hidden_size", 0))
        eos = (
            getattr(self.model.generation_config, "eos_token_id", None)
            or getattr(self.model.config, "eos_token_id", None)
            or getattr(txt_cfg, "eos_token_id", None)
        )
        self.eos = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
        tok_eos = getattr(self.tok, "eos_token_id", None)
        if tok_eos is not None:
            self.eos.update(tok_eos if isinstance(tok_eos, list) else [int(tok_eos)])
        if hasattr(self.tok, "convert_tokens_to_ids"):
            im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
            if isinstance(im_end, int) and im_end >= 0 and im_end != getattr(self.tok, "unk_token_id", None):
                self.eos.add(int(im_end))
        self._hook_ctx: Dict[str, Any] = {}
        self._handles = [layer.register_forward_hook(self._make_hook(i)) for i, layer in enumerate(self.layers)]

    def close(self) -> None:
        """Detach all registered PyTorch forward hooks."""
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles.clear()
        self._hook_ctx.clear()

    def __enter__(self) -> "HFSteer":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _make_hook(self, layer_idx: int):
        import torch

        def hook(_mod: Any, _inp: Any, out: Any) -> Any:
            ctx = self._hook_ctx
            if not ctx:
                return None
            h = out[0] if isinstance(out, tuple) else out
            start = ctx["start"]
            if ctx["edit"] is not None:
                rows = ctx["edit"](ctx["step"], layer_idx, h[0, start:].float()).to(h.dtype)
                h = torch.cat([h[:, :start], rows[None]], dim=1)
            if layer_idx in ctx["rec"]:
                ctx["rec"][layer_idx].append(h[0, start:].detach().float().cpu().numpy())
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        return hook

    def chat_text(self, user: str, thinking: bool = False, system: Optional[str] = None) -> str:
        msgs: List[Dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        if not thinking:
            try:
                return self.tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                pass
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def tokenize(self, text: str) -> List[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        return self.tok.decode(list(tokens), skip_special_tokens=True)

    def capture(self, prompt_ids: Sequence[int], reply_ids: Sequence[int], layers: Iterable[int]) -> Dict[int, np.ndarray]:
        """Capture states at the positions that predict `reply_ids[0..T-1]` (`prompt[-1] + reply[:-1]`)."""
        import torch

        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        ls = [int(i) for i in layers]
        if not reply_ids:
            return {i: np.zeros((0, self.n_embd), dtype=np.float32) for i in ls}
        ids = torch.tensor([list(prompt_ids) + list(reply_ids[:-1])], device=self.dev, dtype=torch.long)
        prev_ctx = self._hook_ctx
        self._hook_ctx = {"start": len(prompt_ids) - 1, "step": 0, "edit": None, "rec": {i: [] for i in ls}}
        try:
            with torch.no_grad():
                self.model(input_ids=ids, use_cache=False)
            return {i: np.concatenate(self._hook_ctx["rec"][i], axis=0) for i in ls}
        finally:
            self._hook_ctx = prev_ctx

    @staticmethod
    def _init_cache(model: Any) -> Any:
        from transformers import DynamicCache

        try:
            cfg = getattr(model.config, "text_config", None) or model.config
            cache = DynamicCache(config=cfg)
        except Exception:
            return None
        for ly in getattr(cache, "layers", []):
            cs = getattr(ly, "conv_states", None)
            if isinstance(cs, dict):
                n = int(getattr(ly, "number_of_states", len(cs)))
                ly.conv_states = [cs.get(i) for i in range(n)]
        return cache

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_tokens: int = 128,
        temp: float = 0.0,
        seed: int = 0,
        edit_fn: Optional[Callable[[int, int, Any], Any]] = None,
    ) -> List[int]:
        import torch

        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        gen = torch.Generator(device=self.dev).manual_seed(int(seed))
        if edit_fn is not None and hasattr(edit_fn, "prescore"):
            edit_fn.prescore(self, prompt_ids)
        self._hook_ctx = {}
        with torch.no_grad():
            past = self._init_cache(self.model)
            if len(prompt_ids) > 1:
                inp = torch.tensor([list(prompt_ids[:-1])], device=self.dev, dtype=torch.long)
                past = self.model(input_ids=inp, past_key_values=past, use_cache=True).past_key_values

            cur_tok = int(prompt_ids[-1])
            tokens: List[int] = []
            try:
                for step in range(int(max_tokens)):
                    self._hook_ctx = {"start": 0, "step": step, "edit": edit_fn, "rec": {}}
                    step_in = torch.tensor([[cur_tok]], device=self.dev, dtype=torch.long)
                    out = self.model(input_ids=step_in, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    logits = out.logits[0, -1].float()
                    if float(temp) <= 1e-6:
                        tok = int(logits.argmax())
                    else:
                        probs = torch.softmax(logits / float(temp), dim=-1)
                        tok = int(torch.multinomial(probs, 1, generator=gen))
                    if tok in self.eos:
                        break
                    tokens.append(tok)
                    cur_tok = tok
            finally:
                self._hook_ctx = {}
        return tokens
