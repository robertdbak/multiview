"""Unified Model Adapter Registry for Text LLMs, Speech/TTS, and Image Diffusion (`statedrive.adapters`).

Provides `ModelAdapter`, `TextAdapter`, `TTSAdapter`, `ImageAdapter`, `estimate_clean_latents`,
and built-in backbone adapters (`hf_text`, `pocket_tts`, `qwen3_tts`, `tiny_voca`, `maya1`,
`chatterbox`, `sana_0_6b`, `sana_1_6b`, `sd_1_5`, `sdxl_ssd_1b`, `lumina_next`, `instruct_pix2pix`)
built directly on `statedrive.torch_hooks.TorchSteerPlug` and `statedrive.manifold.compile_chart_plan`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch

from .manifold import compile_chart_plan
from .torch_hooks import HFSteer, TorchSteerPlug


@dataclass
class ModelAdapter:
    """Shared base for modality adapters (`TTSAdapter`, `TextAdapter`, `ImageAdapter`)."""

    name: str
    modality: str = "generic"
    make_plug_fn: Optional[Callable[[Any, str], TorchSteerPlug]] = None
    load_fn: Optional[Callable[..., Any]] = None
    strength_scale: float = 1.0
    default_floor: bool = False

    def scale_plan(self, plan: Any) -> Any:
        """Adapt an `EditPlan` or `ChartPlan` for this model without double-scaling `camera.strength_scale`."""
        if hasattr(plan, "apply_camera_scale"):
            can_scale = bool(plan.apply_camera_scale) and abs(float(self.strength_scale) - 1.0) > 1e-6
            need_floor = bool(self.default_floor) and (
                any(ax.floor is None for ax in plan.axes) or not bool(plan.floor)
            )
            if not can_scale and not need_floor:
                return plan
            mult = float(self.strength_scale) if can_scale else 1.0
            new_axes = [
                replace(
                    ax,
                    strength=float(ax.strength) * mult,
                    floor=self.default_floor if ax.floor is None else ax.floor,
                )
                for ax in plan.axes
            ]
            return replace(
                plan,
                axes=new_axes,
                floor=bool(plan.floor or self.default_floor),
                apply_camera_scale=False if can_scale else bool(plan.apply_camera_scale),
            )

        need_scale = abs(float(self.strength_scale) - 1.0) > 1e-6
        need_floor = bool(self.default_floor) and any(ax.floor is None for ax in plan.axes)
        if not need_scale and not need_floor:
            return plan
        return replace(
            plan,
            axes=[
                replace(
                    ax,
                    strength=float(ax.strength) * float(self.strength_scale),
                    floor=self.default_floor if ax.floor is None else ax.floor,
                )
                for ax in plan.axes
            ],
        )

    def compile_chart(self, core: Any, camera: Any, plan: Any, device: str = "cuda") -> Any:
        if bool(self.default_floor) and any(ax.floor is None for ax in plan.axes):
            plan = replace(
                plan,
                axes=[replace(ax, floor=self.default_floor if ax.floor is None else ax.floor) for ax in plan.axes],
            )
        return compile_chart_plan(core, camera, plan, device=device)

    def load(self, *args: Any, device: str = "cuda", **kwargs: Any) -> Any:
        if self.load_fn is None:
            raise NotImplementedError(f"Adapter {self.name!r} has no load_fn")
        return self.load_fn(*args, device=device, **kwargs)

    def make_plug(self, model: Any, device: str = "cuda") -> TorchSteerPlug:
        return self.make_plug_fn(model, device) if self.make_plug_fn else TorchSteerPlug(model, dev=device)


@dataclass
class TTSAdapter(ModelAdapter):
    """Normalized interface for PyTorch TTS backbones (`Pocket-TTS`, `Qwen3-TTS`, `Maya1`, `Chatterbox`, etc.)."""

    modality: str = "tts"
    sample_rate_fn: Optional[Callable[[Any], int]] = None
    get_voice_state_fn: Optional[Callable[[Any, str], Any]] = None
    generate_audio_fn: Optional[Callable[..., Any]] = None
    generate_audio_stream_fn: Optional[Callable[..., Any]] = None

    def sample_rate(self, model: Any) -> int:
        if self.sample_rate_fn is None:
            raise NotImplementedError(f"Adapter {self.name!r} has no sample_rate_fn")
        return int(self.sample_rate_fn(model))

    def get_voice_state(self, model: Any, voice: str) -> Any:
        if self.get_voice_state_fn is None:
            raise NotImplementedError(f"Adapter {self.name!r} has no get_voice_state_fn")
        return self.get_voice_state_fn(model, voice)

    def generate_audio(self, model: Any, voice_state: Any, text: str, **gen: Any) -> np.ndarray:
        if self.generate_audio_fn is None:
            raise NotImplementedError(f"Adapter {self.name!r} has no generate_audio_fn")
        w = self.generate_audio_fn(model, voice_state, text, **gen) if gen else self.generate_audio_fn(model, voice_state, text)
        if isinstance(w, tuple):
            w = w[0]
        if isinstance(w, list):
            w = w[0]
        if isinstance(w, torch.Tensor):
            return w.detach().float().cpu().numpy().reshape(-1)
        return np.asarray(w, dtype=np.float32).reshape(-1)

    def generate_audio_stream(
        self,
        model: Any,
        voice_state: Any,
        text: str,
        edit_fn: Any = None,
        device: str = "cuda",
        **gen: Any,
    ):
        """Yield 1D `np.float32` PCM chunks as they decode, optionally steered via `edit_fn`."""
        import threading

        def _to_np(chunk: Any) -> np.ndarray:
            if isinstance(chunk, tuple):
                chunk = chunk[0]
            if isinstance(chunk, torch.Tensor):
                return chunk.detach().float().cpu().numpy().reshape(-1)
            return np.asarray(chunk, dtype=np.float32).reshape(-1)

        if self.generate_audio_stream_fn is None:
            if edit_fn is not None:
                with self.make_plug(model, device=device).steer(edit_fn):
                    yield self.generate_audio(model, voice_state, text, **gen)
            else:
                yield self.generate_audio(model, voice_state, text, **gen)
            return

        stop = gen.get("stop")
        own_stop = stop is None
        if own_stop:
            stop = threading.Event()
            gen = {**gen, "stop": stop}

        def _iter_chunks():
            it = self.generate_audio_stream_fn(model, voice_state, text, **gen)
            exhausted = False
            try:
                with torch.no_grad():
                    for ch in it:
                        arr = _to_np(ch)
                        if arr.size > 0:
                            yield arr
                    exhausted = True
            finally:
                if own_stop and stop is not None:
                    stop.set()
                if not exhausted and stop is not None and stop.is_set():
                    try:
                        for _ in it:
                            pass
                    except Exception:
                        pass
                close = getattr(it, "close", None)
                if callable(close):
                    close()

        if edit_fn is not None:
            with self.make_plug(model, device=device).steer(edit_fn):
                yield from _iter_chunks()
        else:
            yield from _iter_chunks()


@dataclass
class TextAdapter(ModelAdapter):
    """Normalized interface for causal text LMs."""

    modality: str = "text"
    format_prompt_fn: Optional[Callable[[Any, str, Optional[str]], str]] = None
    generate_fn: Optional[Callable[..., str]] = None

    def format_prompt(self, model: Any, prompt: str, system: Optional[str] = None) -> str:
        if self.format_prompt_fn is not None:
            return self.format_prompt_fn(model, prompt, system)
        if hasattr(model, "chat_text"):
            return model.chat_text(prompt, system=system) if system else model.chat_text(prompt)
        return f"{system}\n\n{prompt}" if system else prompt

    def generate_text(self, model: Any, prompt: str, system: Optional[str] = None, edit_fn: Any = None, **gen: Any) -> str:
        if self.generate_fn is not None:
            return self.generate_fn(model, self.format_prompt(model, prompt, system), edit_fn=edit_fn, **gen)
        formatted = self.format_prompt(model, prompt, system)
        toks = model.generate(model.tokenize(formatted), edit_fn=edit_fn, **gen)
        return model.decode_tokens(toks)


@dataclass
class ImageAdapter(ModelAdapter):
    """Normalized interface for Image / DiT / U-Net diffusion backbones."""

    modality: str = "image"
    generate_image_fn: Optional[Callable[..., Any]] = None
    batch_idx: Optional[int] = 1
    steer_prefill: bool = True

    def generate_image(self, model: Any, prompt: str, edit_fn: Any = None, device: str = "cuda", **gen: Any) -> Any:
        if self.generate_image_fn is None:
            raise NotImplementedError(f"Adapter {self.name!r} has no generate_image_fn")
        if edit_fn is not None:
            with self.make_plug(model, device=device).active(
                edit_fn, steer_prefill=self.steer_prefill, batch_idx=self.batch_idx
            ):
                return self.generate_image_fn(model, prompt, **gen)
        return self.generate_image_fn(model, prompt, **gen)


def estimate_clean_latents(
    scheduler: Any,
    latents_before: torch.Tensor,
    model_output: torch.Tensor,
    timestep: Union[int, float, torch.Tensor],
    latents_after: torch.Tensor,
    step_idx: int = 0,
) -> torch.Tensor:
    """Solver-aware clean latent `z0_hat` estimate at `step_idx` for Flow-Matching & DDPM/DPM-Solver."""
    outs = [m for m in getattr(scheduler, "model_outputs", []) if m is not None]
    if outs:
        return outs[-1]
    sigmas = getattr(scheduler, "sigmas", None)
    if sigmas is not None and len(sigmas) > int(step_idx):
        sigma_t = float(sigmas[int(step_idx)])
        return latents_before.float() - sigma_t * model_output.float()
    alphas = getattr(scheduler, "alphas_cumprod", None)
    if alphas is not None:
        t_idx = int(round(float(timestep.item() if isinstance(timestep, torch.Tensor) else timestep)))
        t_idx = min(max(t_idx, 0), len(alphas) - 1)
        a_bar = float(alphas[t_idx])
        if a_bar > 1e-6:
            return (latents_before.float() - ((1.0 - a_bar) ** 0.5) * model_output.float()) / (a_bar ** 0.5)
    return latents_after


_ADAPTERS: Dict[str, ModelAdapter] = {}


def register_adapter(adapter: ModelAdapter) -> ModelAdapter:
    _ADAPTERS[adapter.name] = adapter
    return adapter


def get_adapter(name: str) -> ModelAdapter:
    if name not in _ADAPTERS:
        raise KeyError(f"unknown adapter {name!r} (available: {sorted(_ADAPTERS)})")
    return _ADAPTERS[name]


def list_adapters(modality: Optional[str] = None) -> List[str]:
    if modality is None:
        return sorted(_ADAPTERS)
    return sorted(k for k, v in _ADAPTERS.items() if v.modality == modality)


# ---------------------------------------------------------------------------
# Built-in Text & Speech Adapters
# ---------------------------------------------------------------------------


HFTextAdapter = register_adapter(
    TextAdapter(
        name="hf_text",
        load_fn=lambda model_id, device="cuda", **kw: HFSteer(model_id, device=device, **kw),
        make_plug_fn=lambda m, dev: TorchSteerPlug(getattr(m, "model", m), dev=dev),
        strength_scale=1.0,
        default_floor=False,
    )
)


def _load_pocket_tts(device: str = "cuda", **_kwargs: Any) -> Any:
    from pocket_tts import TTSModel

    return TTSModel.load_model().to(device).eval()


PocketTTSAdapter = register_adapter(
    TTSAdapter(
        name="pocket_tts",
        load_fn=_load_pocket_tts,
        sample_rate_fn=lambda m: getattr(m, "sample_rate", 24000),
        get_voice_state_fn=lambda m, v: m.get_state_for_audio_prompt(v),
        generate_audio_fn=lambda m, vs, text: m.generate_audio(vs, text),
        generate_audio_stream_fn=lambda m, vs, text, **kw: m.generate_audio_stream(vs, text, **kw),
        strength_scale=2.5,
        default_floor=True,
    )
)


QWEN3_VOICES: Dict[str, Dict[str, str]] = {}


def register_qwen3_voice(name: str, ref: str, text: str = "") -> None:
    QWEN3_VOICES[str(name)] = {"ref": str(ref), "text": str(text or "").strip()}


def _load_qwen3_tts(
    model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    **kwargs: Any,
) -> Any:
    from qwen_tts import Qwen3TTSModel

    return Qwen3TTSModel.from_pretrained(model_id, device_map=device, dtype=dtype, **kwargs)


def _qwen3_voice_state(m: Any, voice: str) -> Dict[str, Any]:
    if getattr(getattr(m, "model", None), "tts_model_type", None) != "base":
        return {"speaker": voice, "language": "English"}
    if voice not in QWEN3_VOICES:
        raise KeyError(f"unknown Qwen3-TTS base voice {voice!r}; register via register_qwen3_voice")
    ref = QWEN3_VOICES[voice]
    prompt = m.create_voice_clone_prompt(
        ref_audio=ref["ref"],
        ref_text=ref["text"] or None,
        x_vector_only_mode=not ref["text"],
    )
    return {"clone": prompt, "language": "English"}


def _qwen3_generate(m: Any, vs: Any, text: str, **gen: Any) -> Any:
    if "clone" in vs:
        wavs, sr = m.generate_voice_clone(text=text, language=vs.get("language", "English"), voice_clone_prompt=vs["clone"], **gen)
        m._statedrive_sr = sr
        return wavs[0]
    if hasattr(m, "generate_custom_voice"):
        wavs, sr = m.generate_custom_voice(text=text, speaker=vs["speaker"], language=vs.get("language", "English"), **gen)
        m._statedrive_sr = sr
        return wavs[0]
    if hasattr(m, "generate_audio"):
        return m.generate_audio(vs, text)
    raise AttributeError("Qwen3-TTS model has neither generate_custom_voice nor generate_audio")


Qwen3TTSAdapter = register_adapter(
    TTSAdapter(
        name="qwen3_tts",
        load_fn=_load_qwen3_tts,
        sample_rate_fn=lambda m: getattr(m, "_statedrive_sr", getattr(m, "sample_rate", 24000)),
        get_voice_state_fn=_qwen3_voice_state,
        generate_audio_fn=_qwen3_generate,
        strength_scale=1.0,
        default_floor=True,
    )
)


def _load_tiny_voca(checkpoint: Optional[str] = None, device: str = "cuda", **_kwargs: Any) -> Any:
    import os
    from tiny_voca.infer import load_model, match_frontend

    if checkpoint is None:
        from huggingface_hub import snapshot_download

        checkpoint = os.path.join(
            snapshot_download("n4ze3m/tiny-voca", allow_patterns=["tiny-voca.pt", "phonemizer/*"]),
            "tiny-voca.pt",
        )
    data = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "phonemizer")
    if os.path.isdir(data):
        os.environ.setdefault("DIZIONE_DATA", data)
    match_frontend(checkpoint)
    return load_model(checkpoint, device)


def tiny_voca_blocks(m: Any) -> List[torch.nn.Module]:
    return list(m.encoder.blocks) + list(m.prosody_stack.blocks) + list(m.acoustic_stack.blocks)


TinyVocaAdapter = register_adapter(
    TTSAdapter(
        name="tiny_voca",
        load_fn=_load_tiny_voca,
        make_plug_fn=lambda m, dev: TorchSteerPlug(tiny_voca_blocks(m), dev=dev, one_shot=True),
        sample_rate_fn=lambda m: m.config.sample_rate,
        get_voice_state_fn=lambda m, v: v if v in m.config.speakers else next(iter(m.config.speakers)),
        generate_audio_fn=lambda m, vs, text, **gen: __import__("tiny_voca.infer", fromlist=["speak"]).speak(m, text, vs, **gen)[0].numpy(),
        strength_scale=1.0,
    )
)


_MAYA1_DEFAULT_DESC = (
    "Realistic male voice in the 30s age with american accent. Normal pitch, "
    "warm timbre, conversational pacing, neutral tone delivery at medium intensity."
)


def _load_maya1(model_id: str = "maya-research/maya1", device: str = "cuda", **_kwargs: Any) -> Any:
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map=device).eval()
    snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    model._maya_tok = tok
    model._maya_snac = snac
    return model


@torch.no_grad()
def _maya1_generate(m: Any, voice_desc: str, text: str, max_new_tokens: int = 1400, temperature: float = 0.4, **_gen: Any) -> Any:
    SOH, EOH, SOA, BOS, EOT, SOS, EOS, CODE0 = 128259, 128260, 128261, 128000, 128009, 128257, 128258, 128266
    tok, snac = m._maya_tok, m._maya_snac
    dev = next(m.parameters()).device
    full = tok(f'<description="{voice_desc}"> {text}', add_special_tokens=False)["input_ids"]
    ids = torch.tensor([[SOH, BOS] + full + [EOT, EOH, SOA, SOS]], device=dev)
    out = m.generate(
        input_ids=ids,
        max_new_tokens=int(max_new_tokens),
        min_new_tokens=28,
        temperature=float(temperature),
        top_p=0.9,
        repetition_penalty=1.1,
        do_sample=True,
        eos_token_id=EOS,
        pad_token_id=EOS,
    )
    row = out[0, ids.shape[1] :].tolist()
    if EOS in row:
        row = row[: row.index(EOS)]
    codes = [t for t in row if t >= CODE0]
    codes = codes[: (len(codes) // 7) * 7]
    if not codes:
        return np.zeros(0, dtype=np.float32), 24000
    c = (np.asarray(codes).reshape(-1, 7) - CODE0) % 4096
    t_fn = lambda a: torch.as_tensor(a.reshape(1, -1), device=dev)
    wav = snac.decode([t_fn(c[:, [0]]), t_fn(c[:, [1, 4]]), t_fn(c[:, [2, 3, 5, 6]])])[0, 0].float().cpu().numpy()
    return wav, 24000


Maya1Adapter = register_adapter(
    TTSAdapter(
        name="maya1",
        load_fn=_load_maya1,
        make_plug_fn=lambda m, dev: TorchSteerPlug(m, dev=dev),
        sample_rate_fn=lambda _m: 24000,
        get_voice_state_fn=lambda _m, voice: _MAYA1_DEFAULT_DESC if voice in ("default", "male", "") else str(voice),
        generate_audio_fn=_maya1_generate,
        strength_scale=1.0,
    )
)


CHATTERBOX_VOICES: Dict[str, Dict[str, Any]] = {}


def register_chatterbox_voice(name: str, ref: str, exaggeration: float = 0.45) -> None:
    CHATTERBOX_VOICES[str(name)] = {"ref": str(ref), "exaggeration": float(exaggeration)}


def _load_chatterbox(model_id: Optional[str] = None, device: str = "cuda", **_kwargs: Any) -> Any:
    import perth

    if getattr(perth, "PerthImplicitWatermarker", None) is None:
        perth.PerthImplicitWatermarker = perth.DummyWatermarker
    from chatterbox.tts import ChatterboxTTS, Conditionals

    dev = device if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    if model_id and Path(str(model_id)).is_dir():
        m = ChatterboxTTS.from_local(Path(str(model_id)), dev)
    else:
        m = ChatterboxTTS.from_pretrained(dev)
    m._default_conds = Conditionals(m.conds.t3, dict(m.conds.gen)) if getattr(m, "conds", None) is not None else None
    m._voice_cache = {}
    return m


def _chatterbox_voice_state(m: Any, voice: str) -> Any:
    from chatterbox.tts import Conditionals

    v = str(voice or "default")
    cache = getattr(m, "_voice_cache", None)
    if cache is None:
        cache = {}
        m._voice_cache = cache
    if v in cache:
        return cache[v]
    if v in ("default", "") and getattr(m, "_default_conds", None) is not None:
        return m._default_conds
    if v in CHATTERBOX_VOICES:
        spec = CHATTERBOX_VOICES[v]
        m.prepare_conditionals(spec["ref"], exaggeration=float(spec.get("exaggeration", 0.45)))
    elif Path(v).is_file():
        m.prepare_conditionals(v, exaggeration=0.45)
    elif getattr(m, "_default_conds", None) is not None:
        return m._default_conds
    else:
        raise KeyError(f"unknown Chatterbox voice {v!r}")
    cond = Conditionals(m.conds.t3, dict(m.conds.gen))
    cache[v] = cond
    return cond


@torch.no_grad()
def _chatterbox_generate(
    m: Any,
    vs: Any,
    text: str,
    exaggeration: float = 0.45,
    cfg_weight: float = 0.50,
    temperature: float = 0.68,
    repetition_penalty: float = 1.2,
    min_p: float = 0.05,
    top_p: float = 1.0,
    **_gen: Any,
) -> Any:
    from chatterbox.tts import Conditionals

    if vs is not None:
        m.conds = Conditionals(vs.t3, dict(vs.gen))
    wav = m.generate(
        text=text,
        audio_prompt_path=None,
        exaggeration=float(exaggeration),
        cfg_weight=float(cfg_weight),
        temperature=float(temperature),
        repetition_penalty=float(repetition_penalty),
        min_p=float(min_p),
        top_p=float(top_p),
    )
    return wav.squeeze(0).detach().float().cpu().numpy()


ChatterboxAdapter = register_adapter(
    TTSAdapter(
        name="chatterbox",
        load_fn=_load_chatterbox,
        make_plug_fn=lambda m, dev: TorchSteerPlug(m.t3.tfmr, dev=dev),
        sample_rate_fn=lambda m: int(getattr(m, "sr", 24000)),
        get_voice_state_fn=_chatterbox_voice_state,
        generate_audio_fn=_chatterbox_generate,
        strength_scale=1.0,
        default_floor=True,
    )
)


# ---------------------------------------------------------------------------
# Built-in Image Diffusion Adapters (`Sana`, `SD-1.5`, `SDXL`, `Lumina-Next`, `InstructPix2Pix`)
# ---------------------------------------------------------------------------


_DEFAULT_SANA_06B_LOCAL_DIR = "/mnt/Data2/data/models/sana-600m-512"
_DEFAULT_SANA_06B_HF = "Efficient-Large-Model/Sana_600M_512px_diffusers"
_DEFAULT_SANA_16B_HF = "Efficient-Large-Model/Sana_1600M_512px_diffusers"
_DEFAULT_SD15_HF = "sd-legacy/stable-diffusion-v1-5"
_DEFAULT_SDXL_SSD1B_HF = "segmind/SSD-1B"
_DEFAULT_LUMINA_NEXT_HF = "Alpha-VLLM/Lumina-Next-SFT-diffusers"
_DEFAULT_INSTRUCT_PIX2PIX_HF = "timbrooks/instruct-pix2pix"

if not os.environ.get("HF_HOME") and Path("/mnt/Data2/second_home/.cache/huggingface").is_dir():
    os.environ["HF_HOME"] = "/mnt/Data2/second_home/.cache/huggingface"


def _resolve_sana_local_dir() -> Optional[Path]:
    env_dir = os.environ.get("STATEDRIVE_SANA_DIR", "").strip()
    if env_dir and Path(env_dir).is_dir():
        return Path(env_dir)
    cand = Path(_DEFAULT_SANA_06B_LOCAL_DIR)
    return cand if cand.is_dir() else None


def _from_pretrained_prefer_local(cls: Any, src: str, **kwargs: Any) -> Any:
    if Path(src).is_dir() or "local_files_only" in kwargs:
        return cls.from_pretrained(src, **kwargs)
    try:
        return cls.from_pretrained(src, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(src, **kwargs)


def _pin_text_encoder_to_cpu(te: torch.nn.Module, target_dev: torch.device) -> None:
    te.to("cpu")
    orig_fwd = te.forward

    def _to_cpu(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return x.to("cpu")
        if isinstance(x, tuple):
            return tuple(_to_cpu(v) for v in x)
        if isinstance(x, list):
            return [_to_cpu(v) for v in x]
        if isinstance(x, dict):
            return {k: _to_cpu(v) for k, v in x.items()}
        return x

    def _to_target(x: Any) -> Any:
        if isinstance(x, torch.Tensor):
            return x.to(target_dev)
        if isinstance(x, tuple):
            return tuple(_to_target(v) for v in x)
        if isinstance(x, list):
            return [_to_target(v) for v in x]
        if hasattr(x, "items") and hasattr(x, "__setitem__"):
            for k, v in list(x.items()):
                v_new = _to_target(v)
                x[k] = v_new
                if hasattr(x, k):
                    setattr(x, k, v_new)
            return x
        return x

    def _wrapped_fwd(*args: Any, **kwargs: Any) -> Any:
        return _to_target(orig_fwd(*_to_cpu(args), **_to_cpu(kwargs)))

    te.forward = _wrapped_fwd
    te._cpu_pinned = True


def _place_diffusers_pipe(pipe: Any, dev: str, min_full_gpu_gib: float = 8.5) -> Any:
    if str(dev).startswith("cuda") and torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info(dev)
        target_dev = torch.device(dev)
        if free_b < 6.5 * (1024 ** 3):
            pinned_any = False
            for te_attr in ("text_encoder", "text_encoder_2"):
                te = getattr(pipe, te_attr, None)
                if isinstance(te, torch.nn.Module) and sum(p.numel() for p in te.parameters()) > 300_000_000:
                    _pin_text_encoder_to_cpu(te, target_dev)
                    pinned_any = True
            if pinned_any:
                tr = getattr(pipe, "transformer", None)
                if (
                    free_b < 5.2 * (1024 ** 3)
                    and isinstance(tr, torch.nn.Module)
                    and sum(p.numel() for p in tr.parameters()) > 1_200_000_000
                ):
                    from diffusers.hooks import apply_group_offloading

                    apply_group_offloading(
                        tr,
                        onload_device=target_dev,
                        offload_device=torch.device("cpu"),
                        offload_type="block_level",
                        num_blocks_per_group=4,
                    )
                    vae = getattr(pipe, "vae", None)
                    if isinstance(vae, torch.nn.Module):
                        vae.to(target_dev)
                    return pipe
                for attr in ("transformer", "unet", "vae", "text_encoder"):
                    sub = getattr(pipe, attr, None)
                    if isinstance(sub, torch.nn.Module) and not getattr(sub, "_cpu_pinned", False):
                        sub.to(target_dev)
                return pipe
        if free_b < min_full_gpu_gib * (1024 ** 3) and hasattr(pipe, "enable_model_cpu_offload"):
            gpu_id = int(str(dev).split(":")[1]) if ":" in str(dev) else 0
            pipe.enable_model_cpu_offload(gpu_id=gpu_id)
            return pipe
    pipe.to(dev)
    return pipe


def _load_sana_06b(model_id: Optional[str] = None, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, **kwargs: Any) -> Any:
    from diffusers import SanaPipeline

    dev = device if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    local_sana = _resolve_sana_local_dir()
    src = str(model_id or (local_sana if local_sana is not None else _DEFAULT_SANA_06B_HF))
    pipe = _from_pretrained_prefer_local(SanaPipeline, src, variant=kwargs.pop("variant", "fp16"), torch_dtype=dtype, **kwargs)
    _place_diffusers_pipe(pipe, dev, min_full_gpu_gib=8.5)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _load_sana_16b(model_id: Optional[str] = None, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, **kwargs: Any) -> Any:
    from diffusers import SanaPipeline, SanaTransformer2DModel

    dev = device if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    src = str(model_id or _DEFAULT_SANA_16B_HF)
    base_dir = _resolve_sana_local_dir()
    if base_dir is not None and not Path(src).is_dir():
        tr = _from_pretrained_prefer_local(
            SanaTransformer2DModel,
            src,
            subfolder="transformer",
            variant=kwargs.pop("variant", "fp16"),
            torch_dtype=dtype,
            **kwargs,
        )
        pipe = SanaPipeline.from_pretrained(str(base_dir), transformer=tr, variant="fp16", torch_dtype=dtype)
    else:
        pipe = _from_pretrained_prefer_local(SanaPipeline, src, variant=kwargs.pop("variant", "fp16"), torch_dtype=dtype, **kwargs)
    _place_diffusers_pipe(pipe, dev, min_full_gpu_gib=11.0)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _load_sd15(model_id: Optional[str] = None, device: str = "cuda", dtype: torch.dtype = torch.float16, **kwargs: Any) -> Any:
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    dev = device if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    use_dtype = dtype if dev != "cpu" else torch.float32
    src = str(model_id or _DEFAULT_SD15_HF)
    pipe = _from_pretrained_prefer_local(
        StableDiffusionPipeline,
        src,
        torch_dtype=use_dtype,
        safety_checker=None,
        requires_safety_checker=False,
        **kwargs,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    _place_diffusers_pipe(pipe, dev, min_full_gpu_gib=2.8)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _load_sdxl_ssd1b(model_id: Optional[str] = None, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, **kwargs: Any) -> Any:
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline

    dev = device if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    use_dtype = dtype if dev != "cpu" else torch.float32
    src = str(model_id or _DEFAULT_SDXL_SSD1B_HF)
    var = kwargs.pop("variant", "fp16")
    try:
        pipe = _from_pretrained_prefer_local(StableDiffusionXLPipeline, src, torch_dtype=use_dtype, variant=var, **kwargs)
    except Exception:
        pipe = _from_pretrained_prefer_local(StableDiffusionXLPipeline, src, torch_dtype=use_dtype, **kwargs)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    if use_dtype == torch.float16 and hasattr(pipe, "upcast_vae"):
        pipe.upcast_vae()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    _place_diffusers_pipe(pipe, dev, min_full_gpu_gib=8.5)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _load_lumina_next(model_id: Optional[str] = None, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, **kwargs: Any) -> Any:
    from diffusers import LuminaPipeline

    dev = device if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    use_dtype = dtype if dev != "cpu" else torch.float32
    src = str(model_id or _DEFAULT_LUMINA_NEXT_HF)
    pipe = _from_pretrained_prefer_local(LuminaPipeline, src, torch_dtype=use_dtype, **kwargs)
    if use_dtype == torch.float16 and hasattr(pipe, "upcast_vae"):
        pipe.upcast_vae()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    _place_diffusers_pipe(pipe, dev, min_full_gpu_gib=10.5)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _load_instruct_pix2pix(model_id: Optional[str] = None, device: str = "cuda", dtype: torch.dtype = torch.float16, **kwargs: Any) -> Any:
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline

    dev = device if (device != "cpu" and torch.cuda.is_available()) else "cpu"
    use_dtype = dtype if dev != "cpu" else torch.float32
    src = str(model_id or _DEFAULT_INSTRUCT_PIX2PIX_HF)
    var = kwargs.pop("variant", "fp16")
    try:
        pipe = _from_pretrained_prefer_local(
            StableDiffusionInstructPix2PixPipeline, src, torch_dtype=use_dtype, variant=var, safety_checker=None, **kwargs
        )
    except Exception:
        pipe = _from_pretrained_prefer_local(
            StableDiffusionInstructPix2PixPipeline, src, torch_dtype=use_dtype, safety_checker=None, **kwargs
        )
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    _place_diffusers_pipe(pipe, dev, min_full_gpu_gib=2.8)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def _diffusers_generate_image(
    pipe: Any,
    prompt: str,
    *,
    num_inference_steps: int = 20,
    guidance_scale: float = 4.5,
    height: int = 512,
    width: int = 512,
    seed: Optional[int] = 0,
    **gen: Any,
) -> Any:
    dev = getattr(pipe, "_execution_device", None) or getattr(pipe, "device", "cpu")
    generator = torch.Generator(device=dev).manual_seed(int(seed)) if seed is not None else None
    return pipe(
        prompt,
        num_inference_steps=int(num_inference_steps),
        guidance_scale=float(guidance_scale),
        height=int(height),
        width=int(width),
        generator=generator,
        **gen,
    ).images[0]


Sana06BAdapter = register_adapter(
    ImageAdapter(
        name="sana_0_6b",
        load_fn=_load_sana_06b,
        make_plug_fn=lambda pipe, dev: TorchSteerPlug(getattr(pipe, "transformer", pipe), dev=dev, one_shot=True),
        generate_image_fn=_diffusers_generate_image,
        strength_scale=1.0,
        default_floor=False,
        batch_idx=1,
        steer_prefill=True,
    )
)

Sana16BAdapter = register_adapter(
    ImageAdapter(
        name="sana_1_6b",
        load_fn=_load_sana_16b,
        make_plug_fn=lambda pipe, dev: TorchSteerPlug(getattr(pipe, "transformer", pipe), dev=dev, one_shot=True),
        generate_image_fn=_diffusers_generate_image,
        strength_scale=1.0,
        default_floor=False,
        batch_idx=1,
        steer_prefill=True,
    )
)

SD15Adapter = register_adapter(
    ImageAdapter(
        name="sd_1_5",
        load_fn=_load_sd15,
        make_plug_fn=lambda pipe, dev: TorchSteerPlug(getattr(pipe, "unet", pipe), dev=dev, one_shot=True, channels_first=True),
        generate_image_fn=lambda pipe, prompt, **gen: _diffusers_generate_image(
            pipe, prompt, guidance_scale=float(gen.pop("guidance_scale", 6.5)), **gen
        ),
        strength_scale=1.0,
        default_floor=False,
        batch_idx=1,
        steer_prefill=True,
    )
)

SDXLAdapter = register_adapter(
    ImageAdapter(
        name="sdxl_ssd_1b",
        load_fn=_load_sdxl_ssd1b,
        make_plug_fn=lambda pipe, dev: TorchSteerPlug(getattr(pipe, "unet", pipe), dev=dev, one_shot=True, channels_first=True),
        generate_image_fn=lambda pipe, prompt, **gen: _diffusers_generate_image(
            pipe, prompt, guidance_scale=float(gen.pop("guidance_scale", 6.5)), **gen
        ),
        strength_scale=1.0,
        default_floor=False,
        batch_idx=1,
        steer_prefill=True,
    )
)

LuminaNextAdapter = register_adapter(
    ImageAdapter(
        name="lumina_next",
        load_fn=_load_lumina_next,
        make_plug_fn=lambda pipe, dev: TorchSteerPlug(getattr(pipe, "transformer", pipe), dev=dev, one_shot=True),
        generate_image_fn=lambda pipe, prompt, **gen: _diffusers_generate_image(
            pipe, prompt, guidance_scale=float(gen.pop("guidance_scale", 4.0)), **gen
        ),
        strength_scale=1.0,
        default_floor=False,
        batch_idx=0,
        steer_prefill=True,
    )
)

InstructPix2PixAdapter = register_adapter(
    ImageAdapter(
        name="instruct_pix2pix",
        load_fn=_load_instruct_pix2pix,
        make_plug_fn=lambda pipe, dev: TorchSteerPlug(getattr(pipe, "unet", pipe), dev=dev, one_shot=True, channels_first=True),
        generate_image_fn=lambda pipe, prompt, **gen: _diffusers_generate_image(
            pipe,
            prompt,
            guidance_scale=float(gen.pop("guidance_scale", 7.5)),
            image_guidance_scale=float(gen.pop("image_guidance_scale", 1.35)),
            **gen,
        ),
        strength_scale=1.0,
        default_floor=False,
        batch_idx=0,
        steer_prefill=True,
    )
)
