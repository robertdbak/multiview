"""Native `llama.cpp` (`steer-geom` / `libsteer.so`) GGUF + `.npz` Runner (`observer_llm.llamacpp`).

Provides zero-overhead `ctypes` bindings to `/mnt/Data2/ollama/llamacpp_variants/steer-geom/build/bin/libsteer.so`,
enabling GGUF models in `llama.cpp` to directly load and execute pickle-free `.npz` artifacts produced by
`llm-cartography` (`Eq1ExternalGlassesBank`), `observer-llm` (`MultiObserverBundle`, `DirectionBank`),
`statedrive` (`StanceBank`, `DialBank`, `StateBus`), and `multiobserver` (`MultiObserverCalculus`).
"""

from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

DEFAULT_LIBSTEER_PATH = "/mnt/Data2/ollama/llamacpp_variants/steer-geom/build/bin/libsteer.so"


def resolve_libsteer_path(lib_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve `libsteer.so` from explicit `lib_path`, `OBSERVER_LIBSTEER`, `GEOMSTEER_LIBSTEER`, or default."""
    cand = (
        str(lib_path)
        if lib_path is not None
        else (os.environ.get("OBSERVER_LIBSTEER") or os.environ.get("GEOMSTEER_LIBSTEER") or DEFAULT_LIBSTEER_PATH)
    )
    return Path(cand)


def _bind_libsteer(path: Union[str, Path]) -> C.CDLL:
    lib = C.CDLL(str(path))
    P, I, F, S = C.c_void_p, C.c_int, C.c_float, C.c_char_p
    PF, PI = C.POINTER(F), C.POINTER(I)
    sigs = {
        "steer_open": (P, [S, I, I]),
        "steer_close": (None, [P]),
        "steer_n_embd": (I, [P]),
        "steer_n_layer": (I, [P]),
        "steer_n_vocab": (I, [P]),
        "steer_n_past": (I, [P]),
        "steer_tokenize": (I, [P, S, PI, I, I, I]),
        "steer_piece": (I, [P, I, S, I, I]),
        "steer_eot": (I, [P]),
        "steer_is_eog": (I, [P, I]),
        "steer_chat": (I, [P, S, S, I]),
        "steer_decode": (I, [P, PI, I, I]),
        "steer_logits": (PF, [P, PI]),
        "steer_mark": (I, [P]),
        "steer_rewind": (I, [P, I]),
        "steer_cvec": (I, [P, PF, I, I, I]),
        "steer_cvec_clear": (None, [P]),
        "steer_tunnel": (I, [P, I, PF, F, F, F]),
        "steer_tunnel_clear": (None, [P]),
        "steer_ot": (I, [P, I, I, PF, PF, PF, F, F, F]),
        "steer_ot_clear": (None, [P]),
        "steer_subspace": (I, [P, I, I, PF, PF, PF, F, F, I, I]),
        "steer_subspace_clear": (None, [P]),
        "steer_watch": (None, [P, I]),
        "steer_readings": (PF, [P, PI]),
        "steer_watch_subspace": (None, [P, I]),
        "steer_subspace_readings": (PF, [P, PI, PI]),
        "steer_capture": (None, [P, I]),
        "steer_capture_layers": (None, [P, PI, I]),
        "steer_state": (PF, [P, I, PI]),
        "steer_npz_last_error": (S, []),
        "steer_npz_load": (P, [S]),
        "steer_npz_free": (None, [P]),
        "steer_npz_summary": (S, [P]),
        "steer_npz_apply": (I, [P, P, S, S, I, F, F, I, I, S, S]),
        "steer_npz_clear": (None, [P]),
        "steer_npz_capture_enable": (I, [P, P, I]),
        "steer_npz_read_json": (S, [P, P, S, I, I]),
        "steer_npz_encode": (I, [P, S, PF, I, I, PF, I]),
        "steer_npz_translate": (I, [P, S, S, PF, I, I, I, PF, I]),
    }
    for fn_name, (res, argtypes) in sigs.items():
        fn = getattr(lib, fn_name)
        fn.restype = res
        fn.argtypes = argtypes
    return lib


def _format_steer_spec(steer: Optional[Union[str, Mapping[str, float], Sequence[Tuple[str, float]]]]) -> bytes:
    if steer is None:
        return b""
    if isinstance(steer, str):
        return steer.encode("utf-8")
    items = steer.items() if isinstance(steer, Mapping) else steer
    return ",".join(f"{k}:{float(v)}" for k, v in items).encode("utf-8")


def _format_pin_spec(pins: Optional[Union[str, Sequence[str]]]) -> bytes:
    if pins is None:
        return b""
    if isinstance(pins, str):
        return pins.encode("utf-8")
    return ",".join(str(p) for p in pins).encode("utf-8")


class LlamaCppNpzHandle:
    """Loaded C++ `steer_npz` handle (`Eq1ExternalGlassesBank`, `MultiObserverBundle`, `StateBus`, etc.)."""

    def __init__(self, npz_path: Union[str, Path], *, lib_path: Optional[Union[str, Path]] = None) -> None:
        self.path = Path(npz_path)
        self.lib = _bind_libsteer(resolve_libsteer_path(lib_path))
        self._h = self.lib.steer_npz_load(str(self.path).encode("utf-8"))
        if not self._h:
            err = (self.lib.steer_npz_last_error() or b"unknown error").decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to load .npz '{self.path}' in libsteer: {err}")

    def close(self) -> None:
        if getattr(self, "_h", None):
            self.lib.steer_npz_free(self._h)
            self._h = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "LlamaCppNpzHandle":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    @property
    def summary(self) -> Dict[str, Any]:
        raw = self.lib.steer_npz_summary(self._h)
        return json.loads(raw.decode("utf-8")) if raw else {}

    @property
    def kind(self) -> str:
        return str(self.summary.get("kind", "Unknown"))

    def encode(self, h: np.ndarray, *, model_name: str = "") -> np.ndarray:
        """Encode `(D,)` or `(N, D)` hidden states into shared `K`-dim coordinates via C++ `steer_npz_encode`."""
        arr = np.asarray(h, dtype=np.float32)
        single = arr.ndim == 1
        mat = np.ascontiguousarray(arr[None, :] if single else arr, dtype=np.float32)
        n_rows, n_embd = mat.shape
        m_bytes = model_name.encode("utf-8")
        p_in = mat.ctypes.data_as(C.POINTER(C.c_float))
        k = int(self.lib.steer_npz_encode(self._h, m_bytes, p_in, n_rows, n_embd, None, 0))
        if k <= 0:
            err = (self.lib.steer_npz_last_error() or b"encode failed").decode("utf-8", errors="replace")
            raise RuntimeError(f"steer_npz_encode failed: {err}")
        out = np.empty((n_rows, k), dtype=np.float32)
        p_out = out.ctypes.data_as(C.POINTER(C.c_float))
        rc = int(self.lib.steer_npz_encode(self._h, m_bytes, p_in, n_rows, n_embd, p_out, out.size))
        if rc != k:
            raise RuntimeError("steer_npz_encode shape mismatch")
        return out[0] if single else out

    def translate(
        self,
        src_model: str,
        dst_model: str,
        h_src: np.ndarray,
        *,
        as_delta: bool = False,
    ) -> np.ndarray:
        """Translate `(D_src,)` or `(N, D_src)` hidden states from `src_model` into `dst_model` via C++ `libsteer`."""
        arr = np.asarray(h_src, dtype=np.float32)
        single = arr.ndim == 1
        mat = np.ascontiguousarray(arr[None, :] if single else arr, dtype=np.float32)
        n_rows, src_embd = mat.shape
        sb, db = src_model.encode("utf-8"), dst_model.encode("utf-8")
        p_in = mat.ctypes.data_as(C.POINTER(C.c_float))
        d_dst = int(self.lib.steer_npz_translate(self._h, sb, db, p_in, n_rows, src_embd, int(as_delta), None, 0))
        if d_dst <= 0:
            err = (self.lib.steer_npz_last_error() or b"translate failed").decode("utf-8", errors="replace")
            raise RuntimeError(f"steer_npz_translate failed: {err}")
        out = np.empty((n_rows, d_dst), dtype=np.float32)
        p_out = out.ctypes.data_as(C.POINTER(C.c_float))
        rc = int(self.lib.steer_npz_translate(self._h, sb, db, p_in, n_rows, src_embd, int(as_delta), p_out, out.size))
        if rc != d_dst:
            raise RuntimeError("steer_npz_translate shape mismatch")
        return out[0] if single else out


class LlamaCppRunner:
    """GGUF model runner backed by `steer-geom` (`libsteer.so`) with native `.npz` steering & reading."""

    def __init__(
        self,
        model_path: Union[str, Path],
        *,
        n_ctx: int = 4096,
        n_gpu_layers: int = 99,
        allow_cpu_fallback: bool = True,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.h = None
        self._owned_npz: Dict[str, LlamaCppNpzHandle] = {}
        self.model_path = Path(model_path)
        self.lib_path = resolve_libsteer_path(lib_path)
        self.lib = _bind_libsteer(self.lib_path)
        mp_b = str(self.model_path).encode("utf-8")
        cands = [int(n_gpu_layers)]
        if allow_cpu_fallback and int(n_gpu_layers) > 0:
            for fb in (12, 0):
                if fb < int(n_gpu_layers) and fb not in cands:
                    cands.append(fb)
        for ngl in cands:
            self.h = self.lib.steer_open(mp_b, int(n_ctx), ngl)
            if self.h:
                self.n_gpu_layers = ngl
                break
        if not self.h:
            raise RuntimeError(f"Failed to open GGUF model: {self.model_path}")
        self.n_embd = int(self.lib.steer_n_embd(self.h))
        self.n_layer = int(self.lib.steer_n_layer(self.h))
        self.n_vocab = int(self.lib.steer_n_vocab(self.h))
        self.eot = int(self.lib.steer_eot(self.h))
        self._tokens: List[int] = []
        self._active_npz_ref: Optional[LlamaCppNpzHandle] = None

    def close(self) -> None:
        if getattr(self, "h", None):
            self.lib.steer_npz_clear(self.h)
            self.lib.steer_close(self.h)
            self.h = None
        self._active_npz_ref = None
        self._owned_npz.clear()

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "LlamaCppRunner":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _coerce_npz(self, npz_or_path: Union[LlamaCppNpzHandle, str, Path]) -> LlamaCppNpzHandle:
        if isinstance(npz_or_path, LlamaCppNpzHandle):
            self._active_npz_ref = npz_or_path
            return npz_or_path
        key = str(Path(npz_or_path).resolve())
        if key not in self._owned_npz:
            self._owned_npz[key] = LlamaCppNpzHandle(key, lib_path=self.lib_path)
        self._active_npz_ref = self._owned_npz[key]
        return self._owned_npz[key]

    def chat_text(self, user: str, *, thinking: bool = False) -> str:
        u = user.encode("utf-8")
        buf = C.create_string_buffer(max(4096, len(u) * 2))
        n = int(self.lib.steer_chat(self.h, u, buf, len(buf)))
        if n >= len(buf):
            buf = C.create_string_buffer(n + 16)
            n = int(self.lib.steer_chat(self.h, u, buf, len(buf)))
        if n < 0:
            return user
        text = buf.raw[:n].decode("utf-8", errors="replace")
        if not thinking and text.endswith("<|im_start|>assistant\n"):
            text += "<think></think>"
        return text

    def tokenize(self, text: str, *, add_special: bool = True, parse_special: bool = True) -> List[int]:
        b = text.encode("utf-8")
        cap = max(256, len(b) + 32)
        arr = (C.c_int * cap)()
        n = int(self.lib.steer_tokenize(self.h, b, arr, cap, int(add_special), int(parse_special)))
        if n < 0:
            arr = (C.c_int * (-n + 8))()
            n = int(self.lib.steer_tokenize(self.h, b, arr, -n + 8, int(add_special), int(parse_special)))
        return [int(arr[i]) for i in range(max(n, 0))]

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        out = []
        buf = C.create_string_buffer(256)
        for tok in tokens:
            n = int(self.lib.steer_piece(self.h, int(tok), buf, len(buf), 0))
            if n < 0:
                buf = C.create_string_buffer(-n + 8)
                n = int(self.lib.steer_piece(self.h, int(tok), buf, len(buf), 0))
            if n > 0:
                out.append(buf.raw[:n])
        return b"".join(out).decode("utf-8", errors="replace")

    def is_eog(self, tok: int) -> bool:
        return bool(self.lib.steer_is_eog(self.h, int(tok)))

    def mark(self) -> int:
        return int(self.lib.steer_mark(self.h))

    def reset(self, keep: int = 0) -> int:
        actual = int(self.lib.steer_rewind(self.h, int(keep)))
        if actual < 0:
            raise RuntimeError("steer_rewind failed")
        self._tokens = self._tokens[:actual]
        return actual

    def decode(self, tokens: Sequence[int], *, all_mode: int = 0) -> np.ndarray:
        self._tokens = [int(t) for t in tokens]
        arr = (C.c_int * len(self._tokens))(*self._tokens)
        rc = int(self.lib.steer_decode(self.h, arr, len(self._tokens), int(all_mode)))
        if rc != 0:
            raise RuntimeError(f"steer_decode failed with code {rc}")
        n_out = C.c_int()
        ptr = self.lib.steer_logits(self.h, C.byref(n_out))
        return np.ctypeslib.as_array(ptr, shape=(n_out.value, self.n_vocab)).copy()

    def _prefill_shared(self, prompt_ids: Sequence[int]) -> None:
        common = 0
        for a, b in zip(self._tokens, prompt_ids):
            if int(a) != int(b):
                break
            common += 1
        actual = self.reset(common)
        if actual < len(prompt_ids):
            self.decode(prompt_ids, all_mode=0)

    def clear_steering(self) -> None:
        self.lib.steer_npz_clear(self.h)

    def set_subspace(
        self,
        layer: int,
        W: np.ndarray,
        A: np.ndarray,
        *,
        mu: Optional[np.ndarray] = None,
        keep_res: float = 1.0,
        scale: float = 1.0,
        preserve_norm: bool = False,
        skip_bos: bool = True,
    ) -> None:
        """Install low-rank affine subspace operator `keep_res*h + (1-keep_res)*mu + scale*(A @ (W @ (h - mu)))`."""
        W_c = np.ascontiguousarray(W, dtype=np.float32)
        A_c = np.ascontiguousarray(A, dtype=np.float32)
        if W_c.ndim != 2 or A_c.ndim != 2 or W_c.shape[1] != self.n_embd or A_c.shape[0] != self.n_embd or W_c.shape[0] != A_c.shape[1]:
            raise ValueError(f"Expected W=(r, {self.n_embd}) and A=({self.n_embd}, r); got W={W_c.shape}, A={A_c.shape}")
        r = int(W_c.shape[0])
        mu_c = None if mu is None else np.ascontiguousarray(mu, dtype=np.float32)
        mu_p = None if mu_c is None else mu_c.ctypes.data_as(C.POINTER(C.c_float))
        rc = int(
            self.lib.steer_subspace(
                self.h,
                int(layer),
                r,
                mu_p,
                W_c.ctypes.data_as(C.POINTER(C.c_float)),
                A_c.ctypes.data_as(C.POINTER(C.c_float)),
                float(keep_res),
                float(scale),
                int(preserve_norm),
                int(skip_bos),
            )
        )
        if rc != 0:
            raise RuntimeError(f"steer_subspace(layer={layer}, r={r}) failed")

    def watch_subspace(self, layer: int = -1) -> None:
        """Record GPU `subspace_z` `[n_tokens, r]` projections at `layer` (`layer < 0` disables)."""
        self.lib.steer_watch_subspace(self.h, int(layer))

    def subspace_readings(self) -> np.ndarray:
        """Return `(n_tokens, r)` `float32` `subspace_z` projections from the last decode."""
        r_out = C.c_int()
        n_tok = C.c_int()
        ptr = self.lib.steer_subspace_readings(self.h, C.byref(r_out), C.byref(n_tok))
        if not ptr or r_out.value <= 0 or n_tok.value <= 0:
            return np.zeros((0, 0), dtype=np.float32)
        return np.ctypeslib.as_array(ptr, shape=(n_tok.value, r_out.value)).copy()

    def apply_npz(
        self,
        npz_or_path: Union[LlamaCppNpzHandle, str, Path],
        *,
        model_name: str = "",
        mode: str = "auto",
        layer: int = -1,
        strength: float = 1.0,
        band: float = 0.0,
        preserve_norm: bool = False,
        skip_bos: bool = True,
        steer: Optional[Union[str, Mapping[str, float], Sequence[Tuple[str, float]]]] = None,
        pins: Optional[Union[str, Sequence[str]]] = None,
    ) -> LlamaCppNpzHandle:
        """Apply any `.npz` glasses / observer bundle / stance bank / dial bank / StateBus directly to `llama.cpp`."""
        bnd = self._coerce_npz(npz_or_path)
        rc = int(
            self.lib.steer_npz_apply(
                self.h,
                bnd._h,
                model_name.encode("utf-8"),
                mode.encode("utf-8"),
                int(layer),
                float(strength),
                float(band),
                int(preserve_norm),
                int(skip_bos),
                _format_steer_spec(steer),
                _format_pin_spec(pins),
            )
        )
        if rc != 0:
            err = (self.lib.steer_npz_last_error() or b"apply failed").decode("utf-8", errors="replace")
            raise RuntimeError(f"steer_npz_apply failed: {err}")
        return bnd

    def capture_states(
        self,
        tokens: Sequence[int],
        *,
        layers: Optional[Iterable[int]] = None,
        reset_before: bool = True,
    ) -> Dict[int, np.ndarray]:
        """Decode `tokens` while selectively capturing `[n_tokens, n_embd]` layer outputs."""
        if reset_before:
            self.reset(0)
        ls = sorted({int(x) for x in layers}) if layers is not None else list(range(self.n_layer))
        if layers is not None:
            l_arr = (C.c_int * len(ls))(*ls)
            self.lib.steer_capture_layers(self.h, l_arr, len(ls))
        else:
            self.lib.steer_capture(self.h, 1)
        try:
            self.decode(tokens, all_mode=2)
        finally:
            self.lib.steer_capture(self.h, 0)
        out: Dict[int, np.ndarray] = {}
        n_tok = C.c_int()
        for il in ls:
            ptr = self.lib.steer_state(self.h, il, C.byref(n_tok))
            if ptr and n_tok.value > 0:
                out[il] = np.ctypeslib.as_array(ptr, shape=(n_tok.value, self.n_embd)).copy()
        return out

    def observe_prompt(
        self,
        prompt: Union[str, Sequence[int]],
        npz_or_path: Union[LlamaCppNpzHandle, str, Path],
        *,
        model_name: str = "",
        default_layer: int = -1,
        token_idx: int = -1,
        use_chat_template: bool = False,
    ) -> Dict[str, Any]:
        """Run selective C++ observer-layer capture on `prompt` and decode the `.npz` snapshot JSON."""
        bnd = self._coerce_npz(npz_or_path)
        if isinstance(prompt, str):
            txt = self.chat_text(prompt) if use_chat_template else prompt
            toks = self.tokenize(txt, add_special=not use_chat_template, parse_special=True)
        else:
            toks = [int(t) for t in prompt]
        self.reset(0)
        self.lib.steer_npz_capture_enable(self.h, bnd._h, int(default_layer))
        try:
            self.decode(toks, all_mode=2)
        finally:
            self.lib.steer_capture(self.h, 0)
        raw = self.lib.steer_npz_read_json(
            self.h, bnd._h, model_name.encode("utf-8"), int(default_layer), int(token_idx)
        )
        return json.loads(raw.decode("utf-8")) if raw else {}

    def generate(
        self,
        prompt: Union[str, Sequence[int]],
        *,
        max_tokens: int = 128,
        temp: float = 0.0,
        seed: int = 0,
        use_chat_template: bool = True,
        npz: Optional[Union[LlamaCppNpzHandle, str, Path]] = None,
        npz_kwargs: Optional[Mapping[str, Any]] = None,
        apply_during_prefill: bool = False,
        edit_fn: Optional[Callable[[int, "LlamaCppRunner"], None]] = None,
    ) -> str:
        """Generate text with optional `.npz` sidecar steering / drift scrubbing."""
        if isinstance(prompt, str):
            txt = self.chat_text(prompt) if use_chat_template else prompt
            prompt_ids = self.tokenize(txt, add_special=not use_chat_template, parse_special=True)
        else:
            prompt_ids = [int(t) for t in prompt]
        if not prompt_ids:
            raise ValueError("prompt must tokenize to >= 1 token")

        rng = np.random.default_rng(seed)
        kw = dict(npz_kwargs or {})

        self.clear_steering()
        if npz is not None and apply_during_prefill:
            self.apply_npz(npz, **kw)
            self.reset(0)
            if len(prompt_ids) > 1:
                self.decode(prompt_ids[:-1], all_mode=0)
        else:
            self._prefill_shared(prompt_ids[:-1])

        self.mark()
        if npz is not None and not apply_during_prefill:
            self.apply_npz(npz, **kw)

        seq = list(prompt_ids)
        gen: List[int] = []
        try:
            for step in range(int(max_tokens)):
                if edit_fn is not None:
                    edit_fn(step, self)
                logits = self.decode(seq, all_mode=0)[-1]
                if temp <= 1e-6:
                    tok = int(np.argmax(logits))
                else:
                    z = (logits - logits.max()) / float(temp)
                    p = np.exp(z)
                    p /= p.sum()
                    tok = int(rng.choice(len(p), p=p))
                if self.is_eog(tok):
                    break
                gen.append(tok)
                seq.append(tok)
        finally:
            self.clear_steering()
        return self.decode_tokens(gen)
