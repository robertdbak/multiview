"""Pure-NumPy Quantized Causal Transformer Runner (`llm_cartography.numpy_backbone`).

Loads the bundled `Q8/Q4` quantized model shards in `llm_cartography/ui/web_models/` (`Qwen2.5-0.5B`,
`SmolLM-135M`) using **only `numpy`** and Python's standard library. Enables 100% live all-layer
probing, book coreference tracing, passage dynamics auditing, alignment scanning, and JVP Pontryagin
horizons even in lightweight CPU environments without `torch` or `transformers` installed.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

WEB_MODELS_DIR = Path(__file__).resolve().parent / "ui" / "web_models"


def _build_byte_to_unicode() -> Tuple[List[str], Dict[str, int]]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_char = [""] * 256
    char_to_byte: Dict[str, int] = {}
    for b_val, c_val in zip(bs, cs):
        ch = chr(c_val)
        byte_to_char[b_val] = ch
        char_to_byte[ch] = b_val
    return byte_to_char, char_to_byte


_BYTE_TO_CHAR, _CHAR_TO_BYTE = _build_byte_to_unicode()

# Python stdlib `re` Unicode pretokenizer patterns (`[^\W\d_]` == `\p{L}`, `\d` == `\p{N}`)
_QWEN2_RE = re.compile(
    r"(?:'s|'t|'re|'ve|'m|'ll|'d|'S|'T|'RE|'VE|'M|'LL|'D)"
    r"|[^\r\n^\W\d_]?(?:[^\W\d_])+"
    r"|\d"
    r"| ?[^\s\w]+[\r\n]*| ?_[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+",
    flags=re.UNICODE,
)
# Refined Qwen2 pretokenizer handling punctuation + letters accurately without PCRE `\p{L}`:
_QWEN2_PRE_RE = re.compile(
    r"(?:'s|'t|'re|'ve|'m|'ll|'d|'S|'T|'RE|'VE|'M|'LL|'D)"
    r"|(?:[^\r\n0-9A-Za-zÀ-ÖØ-öø-ÿĀ-žͰ-ϿЀ-ӿ])?[A-Za-zÀ-ÖØ-öø-ÿĀ-žͰ-ϿЀ-ӿ]+"
    r"|[0-9]"
    r"| ?[^\s0-9A-Za-zÀ-ÖØ-öø-ÿĀ-žͰ-ϿЀ-ӿ]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_GPT2_PRE_RE = re.compile(
    r"(?:'s|'t|'re|'ve|'m|'ll|'d)"
    r"| ?[A-Za-zÀ-ÖØ-öø-ÿĀ-žͰ-ϿЀ-ӿ]+"
    r"| ?[0-9]+"
    r"| ?[^\s0-9A-Za-zÀ-ÖØ-öø-ÿĀ-žͰ-ϿЀ-ӿ]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_DIGIT_SPLIT_RE = re.compile(r"[0-9]|[^0-9]+")


class PureNumpyBPETokenizer:
    """Pure-Python byte-level BPE tokenizer for bundled Qwen2 and Llama/GPT-2 vocabularies."""

    def __init__(self, tok_json: Dict[str, Any]) -> None:
        self.family: str = str(tok_json.get("family", "qwen2"))
        self.use_nfc: bool = bool(tok_json.get("nfc", False))
        self.vocab: Dict[str, int] = {str(k): int(v) for k, v in (tok_json.get("vocab") or {}).items()}
        self.id_to_token: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.ranks: Dict[Tuple[str, str], int] = {}
        for idx, m in enumerate(tok_json.get("merges") or []):
            if isinstance(m, list) and len(m) == 2:
                self.ranks[(str(m[0]), str(m[1]))] = idx
            else:
                s = str(m)
                sp = s.find(" ")
                if sp >= 0:
                    self.ranks[(s[:sp], s[sp + 1 :])] = idx
        self._cache: Dict[str, List[str]] = {}
        self.pad_token_id: int = int(self.vocab.get("<|endoftext|>", 0))
        self.eos_token_id: int = self.pad_token_id
        self.padding_side: str = "right"
        self.is_fast: bool = True

    def _bpe(self, word_encoded: str) -> List[str]:
        hit = self._cache.get(word_encoded)
        if hit is not None:
            return hit
        syms = list(word_encoded)
        if len(syms) <= 1:
            self._cache[word_encoded] = syms
            return syms

        ranks = self.ranks
        while len(syms) > 1:
            best_rk = 1_000_000_000
            best_pair: Optional[Tuple[str, str]] = None
            for i in range(len(syms) - 1):
                pair = (syms[i], syms[i + 1])
                rk = ranks.get(pair)
                if rk is not None and rk < best_rk:
                    best_rk = rk
                    best_pair = pair
            if best_pair is None:
                break
            pa, pb = best_pair
            merged = pa + pb
            nxt: List[str] = []
            i = 0
            n_s = len(syms)
            while i < n_s:
                if i < n_s - 1 and syms[i] == pa and syms[i + 1] == pb:
                    nxt.append(merged)
                    i += 2
                else:
                    nxt.append(syms[i])
                    i += 1
            syms = nxt

        self._cache[word_encoded] = syms
        return syms

    def _pretokenize_with_spans(self, text: str) -> List[Tuple[str, int, int]]:
        spans: List[Tuple[str, int, int]] = []
        if self.family == "qwen2":
            for m in _QWEN2_PRE_RE.finditer(text):
                spans.append((m.group(0), m.start(), m.end()))
            return spans
        for dm in _DIGIT_SPLIT_RE.finditer(text):
            sub = dm.group(0)
            base = dm.start()
            for gm in _GPT2_PRE_RE.finditer(sub):
                spans.append((gm.group(0), base + gm.start(), base + gm.end()))
        return spans

    def encode_with_offsets(self, raw_text: str, max_len: int = 8192) -> Tuple[List[int], List[Tuple[int, int]]]:
        text = unicodedata.normalize("NFC", raw_text) if self.use_nfc else raw_text
        spans = self._pretokenize_with_spans(text)
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []

        for sub_str, start, end in spans:
            if len(ids) >= max_len:
                break
            raw_bytes = sub_str.encode("utf-8")
            mapped = "".join(_BYTE_TO_CHAR[b] for b in raw_bytes)
            bpe_toks = self._bpe(mapped)
            byte_cursor = 0
            total_bytes = max(1, len(raw_bytes))
            span_len = end - start

            for t_i, tok_str in enumerate(bpe_toks):
                if len(ids) >= max_len:
                    break
                tok_id = self.vocab.get(tok_str)
                tok_bytes = len(tok_str)
                c0 = start + (byte_cursor * span_len) // total_bytes
                byte_cursor += tok_bytes
                c1 = end if t_i == len(bpe_toks) - 1 else start + max(c0 - start + 1, (byte_cursor * span_len) // total_bytes)
                if tok_id is not None:
                    ids.append(tok_id)
                    offsets.append((c0, min(end, c1)))
                else:
                    for ch in tok_str:
                        b_val = _CHAR_TO_BYTE.get(ch, 0)
                        b_tok = _BYTE_TO_CHAR[b_val]
                        if b_tok in self.vocab and len(ids) < max_len:
                            ids.append(self.vocab[b_tok])
                            offsets.append((c0, min(end, c1)))
        return ids, offsets

    def encode(self, raw_text: str, *, truncation: bool = True, max_length: int = 8192, add_special_tokens: bool = True) -> List[int]:
        _ = truncation, add_special_tokens
        ids, _ = self.encode_with_offsets(raw_text, max_len=max_length)
        return ids or [self.pad_token_id]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        out_bytes = bytearray()
        for tid in ids:
            t_str = self.id_to_token.get(int(tid), "")
            if skip_special_tokens and t_str.startswith("<|") and t_str.endswith("|>"):
                continue
            for ch in t_str:
                b_val = _CHAR_TO_BYTE.get(ch)
                if b_val is not None:
                    out_bytes.append(b_val)
                else:
                    out_bytes.extend(ch.encode("utf-8"))
        return out_bytes.decode("utf-8", errors="replace")


def _dequant_2d_f32(raw_bytes: bytes, dtype: str, shape: Sequence[int]) -> np.ndarray:
    rows, cols = int(shape[0]), int(shape[1])
    if dtype == "q8":
        u32 = np.frombuffer(raw_bytes, dtype=np.uint32).reshape(-1, 9)
        scales = u32[:, 0].view(np.float32)[:, None]
        q_vals = u32[:, 1:].view(np.uint8).astype(np.float32) - 128.0
        return np.ascontiguousarray((q_vals * scales).reshape(rows, cols), dtype=np.float32)

    u32 = np.frombuffer(raw_bytes, dtype=np.uint32).reshape(-1, 5)
    scales = u32[:, 0].view(np.float32)[:, None]
    words = u32[:, 1:]
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]
    nibbles = ((words[:, :, None] >> shifts) & np.uint32(0xF)).astype(np.float32) - 8.0
    return np.ascontiguousarray((nibbles.reshape(-1, 32) * scales).reshape(rows, cols), dtype=np.float32)


def has_bundled_web_model(alias: str) -> bool:
    norm = resolve_web_model_alias(alias)
    return norm is not None and (WEB_MODELS_DIR / norm / "config.json").is_file()


def resolve_web_model_alias(alias_or_repo: str) -> Optional[str]:
    key = alias_or_repo.strip()
    low = key.lower()
    if key == "Qwen2.5-0.5B" or "qwen2.5-0.5b" in low:
        return "Qwen2.5-0.5B"
    if key == "SmolLM-135M" or "smollm-135m" in low:
        return "SmolLM-135M"
    if (WEB_MODELS_DIR / key / "config.json").is_file():
        return key
    return None


class PureNumpyCausalLM:
    """Vectorized pure-NumPy causal transformer matching `BrowserCausalTransformer`."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self.manifest: Dict[str, Any] = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        with gzip.open(self.model_dir / self.manifest["tokenizer_file"], "rt", encoding="utf-8") as fh:
            self.tokenizer = PureNumpyBPETokenizer(json.load(fh))

        shards = [(self.model_dir / s["file"]).read_bytes() for s in self.manifest["shards"]]

        def _get_f32_1d(name: str) -> Optional[np.ndarray]:
            meta = self.manifest["tensors"].get(name)
            if meta is None:
                return None
            raw = shards[meta["shard"]][meta["offset"] : meta["offset"] + meta["bytes"]]
            return np.frombuffer(raw, dtype=np.float32).copy()

        def _get_w_transposed(name: str) -> np.ndarray:
            meta = self.manifest["tensors"][name]
            raw = shards[meta["shard"]][meta["offset"] : meta["offset"] + meta["bytes"]]
            w_out_in = _dequant_2d_f32(raw, meta["dtype"], meta["shape"])
            # Pre-transpose into contiguous `(in_dim, out_dim)` for fast BLAS `X @ W_T`
            return np.ascontiguousarray(w_out_in.T, dtype=np.float32)

        emb_meta = self.manifest["tensors"]["embed_tokens.weight"]
        emb_raw = shards[emb_meta["shard"]][emb_meta["offset"] : emb_meta["offset"] + emb_meta["bytes"]]
        self._emb_raw = emb_raw
        self._emb_dtype = str(emb_meta["dtype"])
        self.vocab_size = int(self.manifest["vocab_size"])
        self.hidden_size = int(self.manifest["hidden_size"])
        self.intermediate_size = int(self.manifest["intermediate_size"])
        self.num_hidden_layers = int(self.manifest["num_hidden_layers"])
        self.num_states = int(self.manifest["num_states"])
        self.num_heads = int(self.manifest["num_attention_heads"])
        self.num_kv_heads = int(self.manifest["num_key_value_heads"])
        self.head_dim = int(self.manifest["head_dim"])
        self.rms_eps = float(self.manifest["rms_norm_eps"])
        self.rope_theta = float(self.manifest["rope_theta"])
        self.layer_operator_types: List[str] = list(
            self.manifest.get("layer_operator_types") or (["embed"] + ["full_attention"] * self.num_hidden_layers)
        )

        half = self.head_dim // 2
        self.inv_freq = (1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32)[:half] / float(self.head_dim)))).astype(np.float32)
        self.final_norm = _get_f32_1d("norm.weight")

        self.layers: List[Dict[str, Any]] = []
        for l_i in range(self.num_hidden_layers):
            pfx = f"layers.{l_i}"
            q_wt = _get_w_transposed(f"{pfx}.self_attn.q_proj.weight")
            k_wt = _get_w_transposed(f"{pfx}.self_attn.k_proj.weight")
            v_wt = _get_w_transposed(f"{pfx}.self_attn.v_proj.weight")
            q_b = _get_f32_1d(f"{pfx}.self_attn.q_proj.bias")
            k_b = _get_f32_1d(f"{pfx}.self_attn.k_proj.bias")
            v_b = _get_f32_1d(f"{pfx}.self_attn.v_proj.bias")
            qkv_b = (
                np.concatenate([
                    q_b if q_b is not None else np.zeros(q_wt.shape[1], dtype=np.float32),
                    k_b if k_b is not None else np.zeros(k_wt.shape[1], dtype=np.float32),
                    v_b if v_b is not None else np.zeros(v_wt.shape[1], dtype=np.float32),
                ])
                if (q_b is not None or k_b is not None or v_b is not None)
                else None
            )
            gate_wt = _get_w_transposed(f"{pfx}.mlp.gate_proj.weight")
            up_wt = _get_w_transposed(f"{pfx}.mlp.up_proj.weight")
            self.layers.append({
                "in_norm": _get_f32_1d(f"{pfx}.input_layernorm.weight"),
                "post_norm": _get_f32_1d(f"{pfx}.post_attention_layernorm.weight"),
                "qkv_wt": np.ascontiguousarray(np.concatenate([q_wt, k_wt, v_wt], axis=1), dtype=np.float32),
                "qkv_b": qkv_b,
                "o_wt": _get_w_transposed(f"{pfx}.self_attn.o_proj.weight"),
                "gate_up_wt": np.ascontiguousarray(np.concatenate([gate_wt, up_wt], axis=1), dtype=np.float32),
                "down_wt": _get_w_transposed(f"{pfx}.mlp.down_proj.weight"),
            })

    def lookup_embeds(self, token_ids_2d: np.ndarray) -> np.ndarray:
        """Dequantizes only the requested `(B, T)` token rows from `embed_tokens`."""
        ids = np.clip(np.asarray(token_ids_2d, dtype=np.int64), 0, self.vocab_size - 1)
        B, T = ids.shape
        D = self.hidden_size
        flat_ids = ids.reshape(-1)
        n_blocks_per_row = D // 32
        bytes_per_row = n_blocks_per_row * (36 if self._emb_dtype == "q8" else 20)
        row_chunks = [self._emb_raw[int( idx * bytes_per_row ) : int( (idx + 1) * bytes_per_row )] for idx in flat_ids]
        joined = b"".join(row_chunks)
        emb = _dequant_2d_f32(joined, self._emb_dtype, (B * T, D))
        return emb.reshape(B, T, D)

    def _rms_norm(self, x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        ms = np.mean(x * x, axis=-1, keepdims=True)
        return (x * (1.0 / np.sqrt(ms + self.rms_eps))) * weight

    def forward_from_embeds(self, embeds_bt_d: np.ndarray, *, max_layer: Optional[int] = None) -> List[np.ndarray]:
        """Runs batched right-padded causal forward pass on `(B, T, D)` float32 embeddings.
        Because causal self-attention only attends to `s <= t`, right-padded tokens at `s >= valid_len`
        never influence any valid position `t < valid_len`!
        """
        x = np.asarray(embeds_bt_d, dtype=np.float32).copy()
        single_seq = x.ndim == 2
        if single_seq:
            x = x[None, :, :]
        B, T, D = x.shape
        stop_l = self.num_hidden_layers if max_layer is None else max(0, min(self.num_hidden_layers, int(max_layer)))

        states: List[np.ndarray] = [x[0].copy() if single_seq else x.copy()]
        if stop_l == 0:
            return states

        half = self.head_dim // 2
        pos = np.arange(T, dtype=np.float32)[:, None] * self.inv_freq[None, :]  # (T, half)
        cos_t = np.cos(pos)[None, :, None, :]  # (1, T, 1, half)
        sin_t = np.sin(pos)[None, :, None, :]  # (1, T, 1, half)
        causal_mask = np.triu(np.full((T, T), -1.0e30, dtype=np.float32), k=1)[None, None, :, :]
        scale = np.float32(1.0 / math.sqrt(float(self.head_dim)))
        kv_rep = self.num_heads // self.num_kv_heads

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        inter = self.intermediate_size

        for l_i in range(stop_l):
            L = self.layers[l_i]
            h_norm = self._rms_norm(x, L["in_norm"]).reshape(B * T, D)

            qkv = h_norm @ L["qkv_wt"]
            if L["qkv_b"] is not None:
                qkv = qkv + L["qkv_b"]
            q = qkv[:, :q_dim].reshape(B, T, self.num_heads, self.head_dim)
            k = qkv[:, q_dim : q_dim + kv_dim].reshape(B, T, self.num_kv_heads, self.head_dim)
            v = qkv[:, q_dim + kv_dim :].reshape(B, T, self.num_kv_heads, self.head_dim)

            q1, q2 = q[..., :half], q[..., half:]
            q = np.concatenate([q1 * cos_t - q2 * sin_t, q2 * cos_t + q1 * sin_t], axis=-1)
            k1, k2 = k[..., :half], k[..., half:]
            k = np.concatenate([k1 * cos_t - k2 * sin_t, k2 * cos_t + k1 * sin_t], axis=-1)

            if kv_rep > 1:
                k = np.repeat(k, kv_rep, axis=2)
                v = np.repeat(v, kv_rep, axis=2)

            # (B, H, T, head_dim)
            qh = np.transpose(q, (0, 2, 1, 3))
            kh = np.transpose(k, (0, 2, 1, 3))
            vh = np.transpose(v, (0, 2, 1, 3))

            scores = np.matmul(qh, np.swapaxes(kh, -1, -2)) * scale + causal_mask
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1.0e-20)

            attn_out = np.transpose(np.matmul(probs, vh), (0, 2, 1, 3)).reshape(B * T, q_dim)
            x = x + (attn_out @ L["o_wt"]).reshape(B, T, D)

            h_post = self._rms_norm(x, L["post_norm"]).reshape(B * T, D)
            gu = h_post @ L["gate_up_wt"]
            gate = gu[:, :inter]
            up = gu[:, inter:]
            swiglu = (gate / (1.0 + np.exp(-np.clip(gate, -40.0, 40.0)))) * up
            x = x + (swiglu @ L["down_wt"]).reshape(B, T, D)

            if l_i == self.num_hidden_layers - 1 and self.final_norm is not None:
                normed = self._rms_norm(x, self.final_norm)
                states.append(normed[0] if single_seq else normed)
            else:
                states.append(x[0].copy() if single_seq else x.copy())

        return states

    def forward_ids(self, token_ids_2d: np.ndarray, *, max_layer: Optional[int] = None) -> List[np.ndarray]:
        arr = np.asarray(token_ids_2d, dtype=np.int64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        embeds = self.lookup_embeds(arr)
        states = self.forward_from_embeds(embeds, max_layer=max_layer)
        if single:
            return [s[0] for s in states]
        return states

    def next_token_id(self, last_normed_vec: np.ndarray, *, temperature: float = 0.0, rng: Any = None) -> int:
        """Compute next-token ID from `last_normed_vec` `(D,)` against tied quantized `embed_tokens` in chunks."""
        if not hasattr(self, "_lm_head_f32"):
            self._lm_head_f32 = _dequant_2d_f32(self._emb_raw, self._emb_dtype, (self.vocab_size, self.hidden_size))
        logits = self._lm_head_f32 @ np.asarray(last_normed_vec, dtype=np.float32)
        if temperature <= 1e-5:
            return int(np.argmax(logits))
        scaled = (logits - float(np.max(logits))) / float(temperature)
        probs = np.exp(np.clip(scaled, -40.0, 0.0)).astype(np.float64)
        probs /= max(float(np.sum(probs)), 1e-12)
        gen = rng if rng is not None else np.random.default_rng(0)
        return int(gen.choice(self.vocab_size, p=probs))
