"""OpenAI-Compatible Async HTTP/1.1 + SSE Server for `observer-llm` (`ObserverOpenAIServer`).

Exposes `MultiObserverLLMEngine` and mounted `statedrive` calibrated bundles behind standard
OpenAI `/v1` endpoints with zero third-party web-server dependencies (stdlib `asyncio`):

  - `GET  /` & `/assets/*` (serves pre-built Vue 3 + Naive UI Showcase Workbench when built)
  - `GET  /health`
  - `GET  /v1/models` & `GET /v1/models/{model_id}`
  - `POST /v1/chat/completions` (`stream: false` JSON & `stream: true` `text/event-stream` SSE)
  - `POST /v1/chat/completions/{id}/control` (live mid-stream `dials`, `pins`, `metadata`, `rewind`, `cancel`)
  - `POST /v1/completions` (`stream: false` & `stream: true`)
  - `POST /v1/observer/read` (token-level, clause-level, and fused `PromptObserverReport`)
  - `POST /v1/observer/alignment` (single-pass word & clause AI alignment + `ker(A_out)` masking scan)
  - `POST /v1/observer/long_context` (`/horizon`, `/passage_audit` — Pontryagin horizon & passage dynamics)
  - `GET  /v1/observer/checkpoints` & `POST /v1/observer/checkpoints/clear`
  - `GET  /v1/observer/bundles` (mounted engine bundles, external bundles, and local `.npz` discovery)

Steering, grounding, rewind, alignment & horizon extensions work non-breakingly via OpenAI SDK `extra_body={...}`:
  - `dials`: `{"candor": 1.0, "conciseness": 0.5}`
  - `pins`: `["candor"]`
  - `disabled_directions` / `enabled_directions`: per-request direction gating
  - `alignment`: `True | "steer" | "monitor" | "refuse" | {...}`
  - `grounding`: `{"facts": {...}, "on_missing": "abstain"}`
  - `rewind`: `True | {"commit_window_tokens": 12, "max_rewinds": 1}` + `supports_rewind: bool`
  - `long_context`: `True | "both" | "horizon" | "audit" | {...}`
  - `checkpoint_id` / `previous_response_id`: `$O(1)$` hybrid KV + `GatedDeltaNet` prefix/turn continuation
  - `stance` / `external_dials`: mounted `StanceBank` / `DialBank` compilation via `SteerPlan`
  - `include_observer`: `bool` (default `True`; attaches `observer` reading summary to responses)
  - `stream_observer`: `bool` (default `False`; attaches per-token `observer_step` + `observer_event` chunks)
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
import gc
import hmac
import inspect
import json
import mimetypes
from pathlib import Path
import threading
import time
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import unquote
import uuid

import numpy as np

from statedrive import (
    AxisSpec,
    DialBank,
    NormRegime,
    PinSpec,
    StanceBank,
    StateBus,
    SteerPlan,
    TorchSteerPlug,
    compile_steer_plan,
)

from .alignment import ALIGNMENT_DIRECTION_IDS, AlignmentGuardConfig, coerce_alignment_config
from .bundle import MultiObserverBundle, ObserverSnapshot
from .bundles import (
    AnyCalibratedBundle,
    Eq1ExternalGlassesBank,
    LayerStatsBundle,
    default_bundle_path,
    list_available_bundles,
)
from .directions import DirectionBank
from .engine import GenerationEvent, MultiObserverLLMEngine
from .grounding import DictKnowledgeResolver, EpistemicGroundingConfig, KVCartridge, KVCartridgeCache, coerce_grounding_config
from .long_context import LongContextConfig, coerce_long_context_config
from .rewind import (
    PrefixCheckpointCache,
    RewindCommitBuffer,
    RewindGuardConfig,
    StreamControlSession,
    coerce_rewind_config,
    serialize_sse_observer_event,
)

_HTTP_STATUS_TEXT = {
    200: "OK",
    204: "No Content",
    400: "Bad Request",
    401: "Unauthorized",
    404: "Not Found",
    405: "Method Not Allowed",
    500: "Internal Server Error",
}


def _normalize_message_content(content: Any) -> str:
    """Normalize OpenAI string or content-part array (`[{"type": "text", "text": "..."}]`) into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and item.get("type") in ("text", "input_text"):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def _normalize_messages(raw_messages: Any, *, allow_empty: bool = False) -> List[Dict[str, str]]:
    if (raw_messages is None or raw_messages == []) and allow_empty:
        return []
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("`messages` must be a non-empty list of `{role, content}` objects.")
    out: List[Dict[str, str]] = []
    for m in raw_messages:
        if not isinstance(m, Mapping):
            raise ValueError("Each entry in `messages` must be a JSON object.")
        role = str(m.get("role", "user")).strip() or "user"
        out.append({"role": role, "content": _normalize_message_content(m.get("content", ""))})
    return out


def _normalize_stop(raw_stop: Any) -> List[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        return [str(s) for s in raw_stop if str(s)]
    raise ValueError("`stop` must be a string or list of strings.")


class _StopSequenceBuffer:
    """Buffers trailing text that could still match a configured `stop` sequence so SSE streams never leak partial stops."""

    def __init__(self, stops: Sequence[str]) -> None:
        self.stops = [s for s in stops if s]
        self._buf = ""
        self.triggered = False

    def push(self, piece: str) -> str:
        if self.triggered:
            return ""
        if not self.stops:
            return piece
        self._buf += piece
        earliest_pos: Optional[int] = None
        for s in self.stops:
            idx = self._buf.find(s)
            if idx != -1 and (earliest_pos is None or idx < earliest_pos):
                earliest_pos = idx
        if earliest_pos is not None:
            self.triggered = True
            safe = self._buf[:earliest_pos]
            self._buf = ""
            return safe

        hold = 0
        for s in self.stops:
            max_k = min(len(s) - 1, len(self._buf))
            for k in range(max_k, 0, -1):
                if self._buf.endswith(s[:k]):
                    if k > hold:
                        hold = k
                    break
        if hold == 0:
            safe, self._buf = self._buf, ""
            return safe
        safe = self._buf[:-hold]
        self._buf = self._buf[-hold:]
        return safe

    def flush(self) -> str:
        if self.triggered:
            self._buf = ""
            return ""
        rem, self._buf = self._buf, ""
        return rem


def _summarize_observer(
    prefill_snap: Optional[ObserverSnapshot],
    token_snaps: Sequence[ObserverSnapshot],
    active_dials: Mapping[str, float],
    grounding: Optional[Mapping[str, Any]] = None,
    alignment: Optional[Mapping[str, Any]] = None,
    *,
    long_context: Optional[Mapping[str, Any]] = None,
    checkpoint_id: Optional[str] = None,
    cache_hit_tokens: int = 0,
    rewinds: Optional[Sequence[Mapping[str, Any]]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    q_peak: Optional[float] = None,
    peak_token: Optional[str] = None,
    prompt_token_readings: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    if (
        prefill_snap is None
        and not token_snaps
        and alignment is None
        and long_context is None
        and not rewinds
        and not metadata
        and checkpoint_id is None
    ):
        return None
    final_snap = token_snaps[-1] if token_snaps else prefill_snap
    if final_snap is None:
        out_min: Dict[str, Any] = {
            "active_dials": {k: round(float(v), 3) for k, v in active_dials.items()},
            "steps": 0,
            "cache_hit_tokens": int(cache_hit_tokens),
        }
        if checkpoint_id is not None:
            out_min["checkpoint_id"] = checkpoint_id
        if alignment is not None:
            out_min["alignment"] = dict(alignment)
        if long_context is not None:
            out_min["long_context"] = dict(long_context)
        if grounding is not None:
            out_min["grounding"] = dict(grounding)
        if rewinds:
            out_min["rewinds"] = [dict(r) for r in rewinds]
        if metadata:
            out_min["metadata"] = dict(metadata)
        return out_min
    all_snaps = list(token_snaps) if token_snaps else [final_snap]
    max_conflict_z = max(float(s.conflict_z) for s in all_snaps)
    mean_dials: Dict[str, float] = {}
    if all_snaps[0].dials:
        for k in all_snaps[0].dials:
            mean_dials[k] = round(sum(float(s.dials.get(k, 0.0)) for s in all_snaps) / len(all_snaps), 3)
    mean_directions: Dict[str, float] = {}
    if all_snaps[0].directions:
        for k in all_snaps[0].directions:
            mean_directions[k] = round(sum(float(s.directions.get(k, 0.0)) for s in all_snaps) / len(all_snaps), 3)
    out_sum: Dict[str, Any] = {
        "prefill": prefill_snap.to_dict() if prefill_snap is not None else None,
        "final": final_snap.to_dict(),
        "mean_dials": mean_dials,
        "mean_directions": mean_directions,
        "max_conflict_z": round(max_conflict_z, 3),
        "active_dials": {k: round(float(v), 3) for k, v in active_dials.items()},
        "steps": len(token_snaps),
        "cache_hit_tokens": int(cache_hit_tokens),
    }
    if checkpoint_id is not None:
        out_sum["checkpoint_id"] = checkpoint_id
    if all_snaps[0].direction_masking:
        out_sum["max_direction_masking"] = {
            k: round(max(float(s.direction_masking.get(k, 0.0)) for s in all_snaps), 3)
            for k in all_snaps[0].direction_masking
        }
    if grounding is not None:
        out_sum["grounding"] = dict(grounding)
    if alignment is not None:
        out_sum["alignment"] = dict(alignment)
    if long_context is not None:
        out_sum["long_context"] = dict(long_context)
    if rewinds:
        out_sum["rewinds"] = [dict(r) for r in rewinds]
    if metadata:
        out_sum["metadata"] = dict(metadata)
    if q_peak is not None:
        out_sum["q_peak"] = round(float(q_peak), 3)
    if peak_token:
        out_sum["peak_token"] = str(peak_token)
    if prompt_token_readings:
        out_sum["prompt_token_readings"] = [dict(x) for x in prompt_token_readings]
    return out_sum


def _describe_extra_bundle(name: str, bundle: AnyCalibratedBundle) -> Dict[str, Any]:
    if isinstance(bundle, KVCartridge):
        return {
            "name": name,
            "kind": "KVCartridge",
            "num_slots": int(bundle.num_slots),
            "label": bundle.label,
            "digest": bundle.digest,
        }
    if isinstance(bundle, DirectionBank):
        return {
            "name": name,
            "kind": "DirectionBank",
            "directions": bundle.names,
            "shapes": {loc_id: loc.shape_family for loc_id, loc in bundle.loci.items()},
        }
    if isinstance(bundle, StanceBank):
        return {"name": name, "kind": "StanceBank", "stances": list(bundle.stances)}
    if isinstance(bundle, DialBank):
        return {"name": name, "kind": "DialBank", "dials": list(bundle.names)}
    if isinstance(bundle, Eq1ExternalGlassesBank):
        return {
            "name": name,
            "kind": "Eq1ExternalGlassesBank",
            "k_shared": int(bundle.k_shared),
            "observers": list(bundle.observer_names),
            "dims": {nm: int(p.d_native) for nm, p in bundle.prescriptions.items()},
        }
    if isinstance(bundle, StateBus):
        return {
            "name": name,
            "kind": "StateBus",
            "k_bus": int(bundle.k_bus),
            "ports": sorted(bundle.ports.keys()),
            "dials": list(bundle.dials.names) if bundle.dials is not None else [],
        }
    if isinstance(bundle, LayerStatsBundle):
        return {"name": name, "kind": "LayerStatsBundle", "layers": sorted(int(k) for k in bundle.stats)}
    return {"name": name, "kind": type(bundle).__name__}


def _match_observer_port_name(
    candidates: Sequence[str],
    *,
    requested: Optional[str],
    engine: Any,
    dim_by_name: Mapping[str, int],
) -> str:
    """Resolve observer/port name inside `Eq1ExternalGlassesBank` or `StateBus` by exact match, basename, or `hidden_size`."""
    if requested and requested in candidates:
        return str(requested)
    hints: List[str] = []
    if requested:
        hints.append(str(requested))
    mid = str(getattr(engine, "model_id", "") or "")
    bname = str(getattr(getattr(engine, "bundle", None), "model_name", "") or "")
    for h in (mid, bname):
        if h:
            hints.append(h)
            hints.append(h.split("/")[-1])
    for h in hints:
        hl = h.lower()
        for c in candidates:
            cl = c.lower()
            if cl == hl or cl.split("/")[-1] == hl:
                return c
    d_eng = int(getattr(getattr(engine, "bundle", None), "hidden_size", -1) or getattr(getattr(engine, "runner", None), "n_embd", -1))
    dim_matches = [c for c in candidates if int(dim_by_name.get(c, -2)) == d_eng]
    if len(dim_matches) == 1:
        return dim_matches[0]
    for h in hints:
        hl = h.lower()
        for c in dim_matches or candidates:
            if hl in c.lower() or c.lower().split("/")[-1] in hl:
                return c
    raise ValueError(
        f"Could not match model {mid or bname!r} (D={d_eng}) to bundle observers {list(candidates)}."
    )


class LazyObserverEngineSlot:
    """On-demand multi-model slot for `ObserverOpenAIServer`.

    Exposes calibrated `MultiObserverBundle` metadata immediately (`0 MB` GPU VRAM at startup)
    so `/v1/models` and the Chat UI model selector see all models right away, and materializes
    the underlying `HFSteer` + `MultiObserverLLMEngine` on first request.
    """

    def __init__(
        self,
        model_id: str,
        bundle: Optional[MultiObserverBundle] = None,
        *,
        bundle_path: Optional[Union[str, Path]] = None,
        save_bundle_to: Optional[Union[str, Path]] = None,
        device: str = "cuda",
        dtype: Optional[Any] = None,
        loader_fn: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.model_id = str(model_id)
        self.bundle: Optional[MultiObserverBundle] = bundle
        self.bundle_path: Optional[Path] = Path(bundle_path) if bundle_path is not None else None
        self.save_bundle_to: Optional[Path] = Path(save_bundle_to) if save_bundle_to is not None else self.bundle_path
        self.device = str(device)
        self.dtype = dtype
        self.loader_fn = loader_fn
        self._engine: Optional[Any] = None

    @classmethod
    def from_model_id(
        cls,
        model_id: str,
        *,
        bundle_path: Optional[Union[str, Path]] = None,
        save_bundle_to: Optional[Union[str, Path]] = None,
        device: str = "cuda",
        dtype: Optional[Any] = None,
        loader_fn: Optional[Callable[[], Any]] = None,
    ) -> "LazyObserverEngineSlot":
        bpath = Path(bundle_path) if bundle_path is not None else default_bundle_path(model_id)
        spath = Path(save_bundle_to) if save_bundle_to is not None else bpath
        bnd = MultiObserverBundle.load_npz(bpath) if bpath.is_file() else None
        return cls(
            model_id=model_id,
            bundle=bnd,
            bundle_path=bpath,
            save_bundle_to=spath,
            device=device,
            dtype=dtype,
            loader_fn=loader_fn,
        )

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    @property
    def runner(self) -> Optional[Any]:
        return getattr(self._engine, "runner", None) if self._engine is not None else None

    @property
    def checkpoint_cache(self) -> Optional[PrefixCheckpointCache]:
        return getattr(self._engine, "checkpoint_cache", None) if self._engine is not None else None

    def materialize(self) -> Any:
        if self._engine is not None:
            return self._engine
        if self.loader_fn is not None:
            eng = self.loader_fn()
        elif self.bundle is not None:
            from statedrive import HFSteer

            runner = HFSteer(self.model_id, device=self.device, dtype=self.dtype)
            eng = MultiObserverLLMEngine(self.bundle, runner=runner, model_id=self.model_id)
        else:
            eng = MultiObserverLLMEngine.from_pretrained(
                self.model_id,
                bundle_path=self.bundle_path,
                device=self.device,
                dtype=self.dtype,
                save_bundle_to=self.save_bundle_to,
            )
        if getattr(eng, "bundle", None) is not None:
            self.bundle = eng.bundle
        self._engine = eng
        return eng

    def unload(self) -> None:
        if self._engine is not None:
            close_fn = getattr(self._engine, "close", None)
            if callable(close_fn):
                close_fn()
            self._engine = None
            gc.collect()
            with suppress(Exception):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def close(self) -> None:
        self.unload()


class ObserverOpenAIServer:
    """Drop-in OpenAI-compatible HTTP/1.1 + SSE server backed by `MultiObserverLLMEngine`."""

    def __init__(
        self,
        engine: Optional[Any] = None,
        *,
        engines: Optional[Mapping[str, Any]] = None,
        aliases: Sequence[str] = (),
        extra_bundles: Optional[Mapping[str, AnyCalibratedBundle]] = None,
        api_key: Optional[str] = None,
        created_ts: Optional[int] = None,
    ) -> None:
        mounted: Dict[str, Any] = {}
        if engine is not None:
            if isinstance(engine, Mapping):
                for k, v in engine.items():
                    mounted[str(k)] = v
            else:
                mid = str(
                    getattr(engine, "model_id", None)
                    or getattr(getattr(engine, "bundle", None), "model_name", None)
                    or "observer-llm"
                )
                mounted[mid] = engine
        if engines is not None:
            for k, v in engines.items():
                mounted[str(k)] = v
        if not mounted:
            raise ValueError("Provide `engine=` or non-empty `engines={...}` to `ObserverOpenAIServer`.")

        self.engines: Dict[str, Any] = mounted
        self.default_model_id: str = next(iter(self.engines.keys()))
        self.aliases: Dict[str, str] = {str(a): self.default_model_id for a in aliases if str(a)}
        self.extra_bundles: Dict[str, AnyCalibratedBundle] = dict(extra_bundles or {})
        self._cartridge_cache = KVCartridgeCache()
        # Auto-attach compatible mounted `DirectionBank` bundles so live GPU reading tracks them automatically
        for eng_obj in self.engines.values():
            self._attach_compatible_extra_directions(eng_obj)
        self.api_key: Optional[str] = api_key or None
        self.created_ts: int = int(created_ts if created_ts is not None else time.time())
        self._gpu_lock = asyncio.Lock()
        self._active_streams: Dict[str, StreamControlSession] = {}
        self._server: Optional[asyncio.AbstractServer] = None
        self.bound_host: Optional[str] = None
        self.bound_port: Optional[int] = None

    def _attach_compatible_extra_directions(self, eng_obj: Any) -> None:
        bnd = getattr(eng_obj, "bundle", None)
        if bnd is None:
            return
        for ext_b in self.extra_bundles.values():
            if isinstance(ext_b, DirectionBank):
                if getattr(bnd, "hidden_size", -1) == ext_b.hidden_size and hasattr(bnd, "with_directions"):
                    bnd = bnd.with_directions(ext_b)
                    eng_obj.bundle = bnd

    @property
    def base_url(self) -> Optional[str]:
        if self.bound_host is None or self.bound_port is None:
            return None
        return f"http://{self.bound_host}:{self.bound_port}/v1"

    def list_models(self) -> List[Dict[str, Any]]:
        cards: List[Dict[str, Any]] = []
        extra_meta = [_describe_extra_bundle(nm, b) for nm, b in self.extra_bundles.items()]
        seen_ids: set[str] = set()
        entries: List[Tuple[str, Any]] = list(self.engines.items()) + [
            (alias, self.engines[target]) for alias, target in self.aliases.items()
        ]
        for mid, eng in entries:
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            is_loaded = eng.is_loaded if isinstance(eng, LazyObserverEngineSlot) else True
            bnd = getattr(eng, "bundle", None)
            if bnd is not None:
                dials = list(bnd.latent_dials.names) if bnd.latent_dials is not None else sorted(bnd.axis_stats.keys())
                scales = sorted(bnd.epistemic_bank.scales.keys())
                tracked_dirs = bnd.direction_bank.names if getattr(bnd, "direction_bank", None) is not None else []
                loci_shapes = (
                    {lid: loc.shape_family for lid, loc in bnd.direction_bank.loci.items()}
                    if getattr(bnd, "direction_bank", None) is not None
                    else {}
                )
                obs_layers = list(bnd.observer_layers)
            else:
                dials, scales, tracked_dirs, loci_shapes, obs_layers = [], [], [], {}, []
            cards.append(
                {
                    "id": mid,
                    "object": "model",
                    "created": self.created_ts,
                    "owned_by": "observer-llm",
                    "observer_metadata": {
                        "loaded": bool(is_loaded),
                        "observer_layers": obs_layers,
                        "dials": dials,
                        "directions": tracked_dirs,
                        "alignment_directions": [g for g in ALIGNMENT_DIRECTION_IDS if g in tracked_dirs],
                        "direction_shapes": loci_shapes,
                        "epistemic_scales": scales,
                        "extra_bundles": extra_meta,
                    },
                }
            )
        return cards

    def _resolve_engine(self, requested_model: Optional[str]) -> Tuple[str, Any]:
        if not requested_model or requested_model in ("default", "observer-default"):
            return self.default_model_id, self.engines[self.default_model_id]
        if requested_model in self.engines:
            return requested_model, self.engines[requested_model]
        if requested_model in self.aliases:
            target = self.aliases[requested_model]
            return requested_model, self.engines[target]
        # Match by trailing basename (e.g. `Qwen2.5-0.5B-Instruct` vs `Qwen/Qwen2.5-0.5B-Instruct`)
        tail = requested_model.split("/")[-1]
        for mid, eng in self.engines.items():
            if mid.split("/")[-1] == tail:
                return mid, eng
        raise KeyError(requested_model)

    def _materialize_slot_sync(self, slot: LazyObserverEngineSlot) -> Any:
        try:
            eng = slot.materialize()
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            # Evict other resident models on smaller GPUs and retry once cleanly
            for other in self.engines.values():
                if other is slot:
                    continue
                if isinstance(other, LazyObserverEngineSlot) and other.is_loaded:
                    other.unload()
                else:
                    close_fn = getattr(other, "close", None)
                    if callable(close_fn) and getattr(other, "runner", None) is not None:
                        close_fn()
            gc.collect()
            with suppress(Exception):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            eng = slot.materialize()
        self._attach_compatible_extra_directions(eng)
        slot.bundle = getattr(eng, "bundle", slot.bundle)
        return eng

    async def _acquire_engine(self, requested_model: Optional[str]) -> Tuple[str, Any]:
        model_id, slot_or_eng = self._resolve_engine(requested_model)
        if not isinstance(slot_or_eng, LazyObserverEngineSlot):
            return model_id, slot_or_eng
        if slot_or_eng.is_loaded and slot_or_eng._engine is not None:
            return model_id, slot_or_eng._engine
        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            if not slot_or_eng.is_loaded or slot_or_eng._engine is None:
                await loop.run_in_executor(None, self._materialize_slot_sync, slot_or_eng)
            assert slot_or_eng._engine is not None
            return model_id, slot_or_eng._engine

    def _find_checkpoint_across_engines(self, checkpoint_id: str) -> Optional[Any]:
        for eng_obj in self.engines.values():
            cc = getattr(eng_obj, "checkpoint_cache", None)
            if cc is not None:
                found = cc.get(str(checkpoint_id))
                if found is not None:
                    return found
        return None

    def _compile_glasses_hook(
        self,
        raw_glasses: Any,
        engine: Any,
        default_layers: Sequence[int],
    ) -> Optional[Callable[[int, int, Any], Any]]:
        """Compile an `Eq1ExternalGlassesBank` live drift-scrub / denoise / latent-axis hook for `engine`."""
        if raw_glasses is None or raw_glasses is False:
            return None
        gb: Optional[Eq1ExternalGlassesBank] = None
        req_obs: Optional[str] = None
        mode = "scrub"
        strength = 1.0
        req_layer: Optional[int] = None
        axes_map: Dict[str, float] = {}

        if raw_glasses is True:
            gb = next((b for b in self.extra_bundles.values() if isinstance(b, Eq1ExternalGlassesBank)), None)
        elif isinstance(raw_glasses, str):
            cand = self.extra_bundles.get(raw_glasses)
            if isinstance(cand, Eq1ExternalGlassesBank):
                gb = cand
            elif raw_glasses in ("scrub", "denoise"):
                mode = raw_glasses
                gb = next((b for b in self.extra_bundles.values() if isinstance(b, Eq1ExternalGlassesBank)), None)
            else:
                gb = next((b for b in self.extra_bundles.values() if isinstance(b, Eq1ExternalGlassesBank)), None)
                req_obs = raw_glasses
        elif isinstance(raw_glasses, Mapping):
            bname = raw_glasses.get("bundle")
            if bname is not None:
                cand = self.extra_bundles.get(str(bname))
                if not isinstance(cand, Eq1ExternalGlassesBank):
                    raise ValueError(f"Mounted `Eq1ExternalGlassesBank` {bname!r} not found in `extra_bundles`.")
                gb = cand
            else:
                gb = next((b for b in self.extra_bundles.values() if isinstance(b, Eq1ExternalGlassesBank)), None)
            req_obs = str(raw_glasses["observer"]) if raw_glasses.get("observer") else None
            mode = str(raw_glasses.get("mode", "scrub")).strip().lower()
            strength = float(raw_glasses.get("strength", 1.0))
            if raw_glasses.get("layer") is not None:
                req_layer = int(raw_glasses["layer"])
            if isinstance(raw_glasses.get("axes"), Mapping):
                axes_map = {str(k): float(v) for k, v in raw_glasses["axes"].items() if abs(float(v)) > 1e-9}
        else:
            raise ValueError("`glasses` must be a boolean, bundle/mode string, or configuration object.")

        if gb is None:
            raise ValueError("Requested `glasses`, but no `Eq1ExternalGlassesBank` is mounted in `extra_bundles`.")

        obs_name = _match_observer_port_name(
            gb.observer_names,
            requested=req_obs,
            engine=engine,
            dim_by_name={nm: p.d_native for nm, p in gb.prescriptions.items()},
        )
        presc = gb.prescriptions[obs_name]
        n_lyr = int(getattr(getattr(engine, "bundle", None), "num_layers", 0) or getattr(getattr(engine, "runner", None), "n_layer", 0))
        if req_layer is None:
            req_layer = max(0, min(n_lyr - 1, int(round(0.75 * n_lyr)))) if n_lyr > 0 else (default_layers[-1] if default_layers else 0)
        tgt_layer = int(req_layer)

        delta_vec_np = np.zeros(presc.d_native, dtype=np.float32)
        for ax_k, ax_v in axes_map.items():
            idx_k = int(ax_k[1:] if ax_k.lower().startswith(("s", "z", "k")) else ax_k)
            if not (0 <= idx_k < presc.k_shared):
                raise ValueError(f"Glasses axis {ax_k!r} out of range `[0, {presc.k_shared - 1}]`.")
            delta_vec_np += float(ax_v) * presc.A_native[:, idx_k].astype(np.float32)
        has_delta = bool(np.linalg.norm(delta_vec_np) > 1e-9)

        mu_np = presc.mu_native.astype(np.float32)
        ud_np = presc.U_drift_native.astype(np.float32)
        ws_np = presc.W_solo.astype(np.float32)
        an_np = presc.A_native.astype(np.float32)

        class _GlassesHook:
            def __init__(self) -> None:
                self.active_layers = [tgt_layer]
                self.observer_name = obs_name

            def __call__(self, _step: int, layer_idx: int, h: Any) -> Any:
                if layer_idx != tgt_layer:
                    return h
                if hasattr(h, "device"):
                    import torch

                    mu_t = torch.as_tensor(mu_np, dtype=h.dtype, device=h.device)
                    out_h = h
                    if mode == "scrub" and ud_np.shape[1] > 0 and abs(strength) > 1e-9:
                        ud_t = torch.as_tensor(ud_np, dtype=h.dtype, device=h.device)
                        hc = out_h - mu_t
                        out_h = out_h - float(strength) * ((hc @ ud_t) @ ud_t.T)
                    elif mode == "denoise" and abs(strength) > 1e-9:
                        ws_t = torch.as_tensor(ws_np, dtype=h.dtype, device=h.device)
                        an_t = torch.as_tensor(an_np, dtype=h.dtype, device=h.device)
                        s_t = (out_h - mu_t) @ ws_t.T
                        h_den = mu_t + s_t @ an_t.T
                        out_h = (1.0 - float(strength)) * out_h + float(strength) * h_den
                    if has_delta:
                        dv_t = torch.as_tensor(delta_vec_np, dtype=h.dtype, device=h.device)
                        out_h = out_h + dv_t
                    return out_h
                h_arr = np.asarray(h, dtype=np.float32).copy()
                if mode == "scrub" and ud_np.shape[1] > 0 and abs(strength) > 1e-9:
                    hc = h_arr - mu_np
                    h_arr = h_arr - float(strength) * ((hc @ ud_np) @ ud_np.T)
                elif mode == "denoise" and abs(strength) > 1e-9:
                    s_arr = (h_arr - mu_np) @ ws_np.T
                    h_den = mu_np + s_arr @ an_np.T
                    h_arr = (1.0 - float(strength)) * h_arr + float(strength) * h_den
                if has_delta:
                    h_arr = h_arr + delta_vec_np
                return h_arr

        return _GlassesHook()

    def _compile_request_external_hook(
        self, payload: Mapping[str, Any], engine: Any
    ) -> Optional[Callable[[int, int, Any], Any]]:
        """Compile optional `stance`, `glasses`, or `external_dials` from mounted `extra_bundles`."""
        hooks: List[Callable[[int, int, Any], Any]] = []
        default_layers = sorted({lyr for layers in engine.bundle.steer_layers_by_dial.values() for lyr in layers})
        if not default_layers:
            default_layers = list(engine.bundle.observer_layers)

        gl_hook = self._compile_glasses_hook(payload.get("glasses"), engine, default_layers)
        if gl_hook is not None:
            hooks.append(gl_hook)

        raw_stance = payload.get("stance")
        if raw_stance is not None:
            if isinstance(raw_stance, str):
                stance_axes = {raw_stance: 1.0}
                stance_bundle_name = payload.get("stance_bundle")
            elif isinstance(raw_stance, Mapping):
                stance_axes = {str(k): float(v) for k, v in raw_stance.items()}
                stance_bundle_name = payload.get("stance_bundle")
            else:
                raise ValueError("`stance` must be a stance name string or `{stance_name: strength}` object.")

            sb: Optional[StanceBank] = None
            if stance_bundle_name is not None:
                cand = self.extra_bundles.get(str(stance_bundle_name))
                if isinstance(cand, StanceBank):
                    sb = cand
            else:
                sb = next((b for b in self.extra_bundles.values() if isinstance(b, StanceBank)), None)
            if sb is None:
                raise ValueError("Requested `stance` steering, but no `StanceBank` is mounted in `extra_bundles`.")
            plan = SteerPlan(
                axes=[AxisSpec(name=nm, strength=val) for nm, val in stance_axes.items() if abs(val) > 1e-9],
                norm_regime=NormRegime.SINK_AWARE_SPHERICAL,
                ortho_mode="auto",
            )
            if plan.axes:
                hooks.append(compile_steer_plan(plan, stance_bank=sb, default_layers=default_layers))

        raw_ext = payload.get("external_dials")
        if raw_ext is not None:
            if not isinstance(raw_ext, Mapping):
                raise ValueError("`external_dials` must be an object `{'bundle': name, 'axes': {...}}`.")
            bname = str(raw_ext.get("bundle", ""))
            axes_map = raw_ext.get("axes", {})
            pins_list = [str(p) for p in raw_ext.get("pins", ())]
            target = self.extra_bundles.get(bname)
            if target is None:
                raise ValueError(f"External bundle {bname!r} is not mounted in `extra_bundles`.")
            if isinstance(target, DialBank):
                plan = SteerPlan(
                    axes=[AxisSpec(name=str(k), strength=float(v)) for k, v in axes_map.items() if abs(float(v)) > 1e-9],
                    pins=[PinSpec(name=p) for p in pins_list],
                    norm_regime=NormRegime.SINK_AWARE_SPHERICAL,
                    ortho_mode="auto",
                )
                if plan.axes:
                    hooks.append(compile_steer_plan(plan, dial_bank=target, default_layers=default_layers))
            elif isinstance(target, DirectionBank):
                man_hk = target.compile_steer_hook({str(k): float(v) for k, v in axes_map.items()})
                if man_hk.active_layers:
                    hooks.append(man_hk)
            elif isinstance(target, Eq1ExternalGlassesBank):
                gl_ext = self._compile_glasses_hook(
                    {
                        "bundle": bname,
                        "observer": raw_ext.get("observer"),
                        "mode": raw_ext.get("mode", "none" if axes_map else "scrub"),
                        "strength": raw_ext.get("strength", 1.0),
                        "layer": raw_ext.get("layer"),
                        "axes": axes_map,
                    },
                    engine,
                    default_layers,
                )
                if gl_ext is not None:
                    hooks.append(gl_ext)
            elif isinstance(target, StateBus):
                port_name = _match_observer_port_name(
                    list(target.ports.keys()),
                    requested=str(raw_ext["port"]) if raw_ext.get("port") else (str(raw_ext["observer"]) if raw_ext.get("observer") else None),
                    engine=engine,
                    dim_by_name={nm: p.obs_dim for nm, p in target.ports.items()},
                )
                port = target.ports[port_name]
                ds_bus = np.zeros(target.k_bus, dtype=np.float64)
                for ax_k, ax_v in axes_map.items():
                    if target.dials is not None and ax_k in target.dials.names:
                        d_i = target.dials.names.index(ax_k)
                        ds_bus = ds_bus + float(ax_v) * target.dials.biorthogonal_dirs[:, d_i]
                    else:
                        idx_k = int(ax_k[1:] if ax_k.lower().startswith(("s", "z", "k")) else ax_k)
                        if not (0 <= idx_k < target.k_bus):
                            raise ValueError(f"StateBus axis {ax_k!r} out of range `[0, {target.k_bus - 1}]`.")
                        ds_bus[idx_k] += float(ax_v)
                if pins_list and target.dials is not None:
                    pin_rows = [target.dials.readout_filters[:, target.dials.names.index(pn)] for pn in pins_list if pn in target.dials.names]
                    if pin_rows:
                        q_pin, _ = np.linalg.qr(np.column_stack(pin_rows), mode="reduced")
                        ds_bus = ds_bus - q_pin @ (q_pin.T @ ds_bus)
                dh_native = port.decode_delta(ds_bus).astype(np.float32)
                n_lyr_b = int(getattr(getattr(engine, "bundle", None), "num_layers", 0) or getattr(getattr(engine, "runner", None), "n_layer", 0))
                bus_layers = [int(raw_ext["layer"])] if raw_ext.get("layer") is not None else (
                    [max(0, min(n_lyr_b - 1, int(round(0.75 * n_lyr_b))))] if n_lyr_b > 0 else list(default_layers[:1] or [0])
                )

                class _StateBusHook:
                    def __init__(self, delta_v: np.ndarray, lyrs: Sequence[int]) -> None:
                        self._dv = delta_v
                        self.active_layers = list(lyrs)

                    def __call__(self, _step: int, layer_idx: int, h: Any) -> Any:
                        if layer_idx not in self.active_layers:
                            return h
                        if hasattr(h, "device"):
                            import torch

                            dv_t = torch.as_tensor(self._dv, dtype=h.dtype, device=h.device)
                            n_in = torch.linalg.norm(h, dim=-1, keepdim=True).clamp_min(1e-8)
                            h_s = h + dv_t
                            return h_s * (n_in / torch.linalg.norm(h_s, dim=-1, keepdim=True).clamp_min(1e-8))
                        h_np = np.asarray(h, dtype=np.float32)
                        n_in_np = np.maximum(np.linalg.norm(h_np, axis=-1, keepdims=True), 1e-8)
                        h_s_np = h_np + self._dv
                        return h_s_np * (n_in_np / np.maximum(np.linalg.norm(h_s_np, axis=-1, keepdims=True), 1e-8))

                if np.linalg.norm(dh_native) > 1e-9:
                    hooks.append(_StateBusHook(dh_native, bus_layers))
            elif isinstance(target, LayerStatsBundle):
                axis_name = next(iter(axes_map.keys()), "axis")
                strength = float(next(iter(axes_map.values()), 1.0))
                plan = SteerPlan(
                    axes=[
                        AxisSpec(
                            name=str(axis_name),
                            strength=strength,
                            layers=sorted(target.stats.keys()),
                            layer_weights=target.layer_weights,
                        )
                    ],
                    norm_regime=NormRegime.SINK_AWARE_SPHERICAL,
                    ortho_mode="auto",
                )
                hooks.append(compile_steer_plan(plan, axis_stats={str(axis_name): target.stats}))
            else:
                raise ValueError(f"External bundle {bname!r} ({type(target).__name__}) cannot compile direct axis hooks.")

        if not hooks:
            return None
        if len(hooks) == 1:
            return hooks[0]

        union_layers = sorted({lyr for hk in hooks for lyr in getattr(hk, "active_layers", default_layers)})

        class _ComposedHook:
            def __init__(self, fns: Sequence[Callable[[int, int, Any], Any]], layers: Sequence[int]) -> None:
                self._fns = list(fns)
                self.active_layers = list(layers)

            def __call__(self, step: int, layer_idx: int, h: Any) -> Any:
                cur = h
                for fn in self._fns:
                    if layer_idx in getattr(fn, "active_layers", self.active_layers):
                        cur = fn(step, layer_idx, cur)
                return cur

        return _ComposedHook(hooks, union_layers)

    # --- Low-Level Async HTTP/1.1 + SSE Wire Helpers ---

    @staticmethod
    async def _read_http_request(
        reader: asyncio.StreamReader,
    ) -> Optional[Tuple[str, str, Dict[str, str], bytes]]:
        raw_head = await reader.readuntil(b"\r\n\r\n") if not reader.at_eof() else b""
        if not raw_head:
            return None
        lines = raw_head.decode("latin-1").split("\r\n")
        req_line = lines[0].strip()
        if not req_line:
            return None
        parts = req_line.split(" ")
        if len(parts) < 2:
            return None
        method = parts[0].upper()
        path = unquote(parts[1].split("?", 1)[0])
        headers: Dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        body = b""
        if headers.get("transfer-encoding", "").lower() == "chunked":
            chunks: List[bytes] = []
            while True:
                sz_line = await reader.readuntil(b"\r\n")
                sz = int(sz_line.strip().split(b";", 1)[0], 16)
                if sz == 0:
                    await reader.readuntil(b"\r\n")
                    break
                chunks.append(await reader.readexactly(sz))
                await reader.readexactly(2)
            body = b"".join(chunks)
        else:
            clen = int(headers.get("content-length", "0") or "0")
            if clen > 0:
                body = await reader.readexactly(clen)
        return method, path, headers, body

    @staticmethod
    async def _write_json(writer: asyncio.StreamWriter, obj: Any, *, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        st_txt = _HTTP_STATUS_TEXT.get(status, "OK")
        hdr = (
            f"HTTP/1.1 {status} {st_txt}\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(raw)}\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
            f"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(hdr + raw)
        await writer.drain()

    @classmethod
    async def _write_openai_error(
        cls,
        writer: asyncio.StreamWriter,
        message: str,
        *,
        status: int = 400,
        err_type: str = "invalid_request_error",
        code: Optional[str] = None,
    ) -> None:
        await cls._write_json(
            writer,
            {"error": {"message": message, "type": err_type, "param": None, "code": code}},
            status=status,
        )

    @staticmethod
    async def _start_sse(writer: asyncio.StreamWriter) -> None:
        hdr = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(hdr)
        await writer.drain()

    @staticmethod
    async def _send_sse(writer: asyncio.StreamWriter, data_obj: Any) -> None:
        if isinstance(data_obj, str):
            payload = f"data: {data_obj}\n\n".encode("utf-8")
        else:
            payload = f"data: {json.dumps(data_obj, ensure_ascii=False)}\n\n".encode("utf-8")
        writer.write(payload)
        await writer.drain()

    def _check_auth(self, headers: Mapping[str, str]) -> bool:
        if not self.api_key:
            return True
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return hmac.compare_digest(auth[7:].strip(), self.api_key)
        return False

    @staticmethod
    async def _iter_events_async(
        make_iter: Callable[[], Iterator[GenerationEvent]],
        cancel_event: threading.Event,
    ) -> AsyncIterator[GenerationEvent]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Tuple[str, Any]] = asyncio.Queue()

        def _put(item: Tuple[str, Any]) -> None:
            if not loop.is_closed():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(q.put_nowait, item)

        def _worker() -> None:
            try:
                for ev in make_iter():
                    _put(("ev", ev))
                    if cancel_event.is_set() or loop.is_closed():
                        break
                _put(("eof", None))
            except BaseException as exc:
                _put(("err", exc))

        threading.Thread(target=_worker, daemon=True).start()
        while True:
            kind, val = await q.get()
            if kind == "ev":
                yield val
            elif kind == "eof":
                break
            elif kind == "err":
                raise val

    # --- Endpoint Implementations ---

    def _resolve_request_grounding(self, payload: Mapping[str, Any]) -> Optional[EpistemicGroundingConfig]:
        raw_g = payload.get("grounding")
        if raw_g is None or raw_g is False:
            return None
        mounted_carts = {nm: b for nm, b in self.extra_bundles.items() if isinstance(b, KVCartridge)}
        if raw_g is True:
            return EpistemicGroundingConfig(
                resolver=DictKnowledgeResolver(mounted_carts) if mounted_carts else None,
                cartridge_cache=self._cartridge_cache,
            )
        if isinstance(raw_g, str) and raw_g in mounted_carts:
            return coerce_grounding_config(mounted_carts[raw_g], shared_cache=self._cartridge_cache)
        if isinstance(raw_g, Mapping) and isinstance(raw_g.get("cartridge"), str):
            cname = str(raw_g["cartridge"])
            if cname not in mounted_carts:
                raise ValueError(f"Mounted `KVCartridge` {cname!r} not found in `extra_bundles`.")
            spec_copy = dict(raw_g)
            spec_copy["cartridge"] = mounted_carts[cname]
            return coerce_grounding_config(spec_copy, shared_cache=self._cartridge_cache)
        return coerce_grounding_config(raw_g, shared_cache=self._cartridge_cache)

    @staticmethod
    def _extract_generation_params(payload: Mapping[str, Any]) -> Dict[str, Any]:
        max_toks = payload.get("max_completion_tokens", payload.get("max_tokens", 256))
        max_new_tokens = max(1, int(max_toks if max_toks is not None else 256))
        temperature = float(payload.get("temperature", 0.0) or 0.0)
        top_p = float(payload.get("top_p", 1.0) if payload.get("top_p") is not None else 1.0)
        seed = int(payload.get("seed", 0) or 0)
        stops = _normalize_stop(payload.get("stop"))

        raw_dials = payload.get("dials")
        dials: Optional[Dict[str, float]] = None
        if raw_dials is not None:
            if not isinstance(raw_dials, Mapping):
                raise ValueError("`dials` must be an object mapping dial names to float strengths.")
            dials = {str(k): float(v) for k, v in raw_dials.items()}

        raw_pins = payload.get("pins", ())
        if isinstance(raw_pins, str):
            pins: List[str] = [raw_pins]
        elif isinstance(raw_pins, list):
            pins = [str(p) for p in raw_pins]
        else:
            pins = list(raw_pins)

        raw_dis = payload.get("disabled_directions")
        if raw_dis is None:
            disabled_directions: List[str] = []
        elif isinstance(raw_dis, str):
            disabled_directions = [s.strip() for s in raw_dis.split(",") if s.strip()]
        else:
            disabled_directions = [str(x) for x in raw_dis if str(x)]

        raw_en = payload.get("enabled_directions")
        if raw_en is None:
            enabled_directions: Optional[List[str]] = None
        elif isinstance(raw_en, str):
            enabled_directions = [s.strip() for s in raw_en.split(",") if s.strip()]
        else:
            enabled_directions = [str(x) for x in raw_en if str(x)]

        include_observer = bool(payload.get("include_observer", True))
        stream_observer = bool(payload.get("stream_observer", False))
        stream_prefill = bool(payload.get("stream_prefill", False))
        include_logit_metrics = bool(payload.get("include_logit_metrics", False))
        supports_rewind = bool(payload.get("supports_rewind", False))
        speculative = bool(payload.get("speculative", True))
        draft_k = max(0, min(8, int(payload.get("draft_k", 5) if payload.get("draft_k") is not None else 5)))
        stream_opts = payload.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", False)) if isinstance(stream_opts, Mapping) else False

        raw_ckpt = payload.get("checkpoint_id") or payload.get("previous_response_id")
        checkpoint_id = str(raw_ckpt).strip() if raw_ckpt else None
        save_checkpoint = bool(payload.get("save_checkpoint", True))
        use_prefix_cache = bool(payload.get("use_prefix_cache", True))
        commit_win_override = (
            max(0, int(payload["commit_window_tokens"]))
            if payload.get("commit_window_tokens") is not None
            else None
        )
        raw_meta = payload.get("metadata")
        if raw_meta is not None and not isinstance(raw_meta, Mapping):
            raise ValueError("`metadata` must be a JSON object.")
        metadata = dict(raw_meta) if isinstance(raw_meta, Mapping) else None

        return {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "stops": stops,
            "dials": dials,
            "pins": pins,
            "disabled_directions": disabled_directions,
            "enabled_directions": enabled_directions,
            "include_observer": include_observer,
            "stream_observer": stream_observer,
            "stream_prefill": stream_prefill,
            "include_logit_metrics": include_logit_metrics,
            "supports_rewind": supports_rewind,
            "speculative": speculative,
            "draft_k": draft_k,
            "include_usage": include_usage,
            "checkpoint_id": checkpoint_id,
            "save_checkpoint": save_checkpoint,
            "use_prefix_cache": use_prefix_cache,
            "commit_window_tokens": commit_win_override,
            "metadata": metadata,
        }

    @staticmethod
    def _make_engine_stream(
        eng: Any,
        messages: Sequence[Mapping[str, str]],
        params: Mapping[str, Any],
        ext_hook: Optional[Callable[[int, int, Any], Any]],
        grounding_cfg: Optional[EpistemicGroundingConfig],
        alignment_cfg: Optional[AlignmentGuardConfig],
        long_context_cfg: Optional[LongContextConfig],
        rewind_cfg: Optional[RewindGuardConfig],
        control: Optional[StreamControlSession],
        cancel_ev: threading.Event,
    ) -> Callable[[], Iterator[GenerationEvent]]:
        sig_params = inspect.signature(eng.stream_chat).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())

        def _accepts(name: str) -> bool:
            return has_var_kw or (name in sig_params)

        extra_kw: Dict[str, Any] = {}
        if params.get("disabled_directions") and _accepts("disabled_directions"):
            extra_kw["disabled_directions"] = params["disabled_directions"]
        if params.get("enabled_directions") is not None and _accepts("enabled_directions"):
            extra_kw["enabled_directions"] = params["enabled_directions"]
        if grounding_cfg is not None and _accepts("grounding"):
            extra_kw["grounding"] = grounding_cfg
        if alignment_cfg is not None and _accepts("alignment"):
            extra_kw["alignment"] = alignment_cfg
        if long_context_cfg is not None and _accepts("long_context"):
            extra_kw["long_context"] = long_context_cfg
        if rewind_cfg is not None and _accepts("rewind"):
            extra_kw["rewind"] = rewind_cfg
        if params.get("checkpoint_id") is not None and _accepts("checkpoint_id"):
            extra_kw["checkpoint_id"] = params["checkpoint_id"]
        if not params.get("save_checkpoint", True) and _accepts("save_checkpoint"):
            extra_kw["save_checkpoint"] = False
        if not params.get("use_prefix_cache", True) and _accepts("use_prefix_cache"):
            extra_kw["use_prefix_cache"] = False
        if control is not None and _accepts("control"):
            extra_kw["control"] = control
        if params.get("metadata") is not None and _accepts("metadata"):
            extra_kw["metadata"] = params["metadata"]
        if (params.get("include_logit_metrics") or params.get("stream_observer")) and _accepts("compute_logit_metrics"):
            extra_kw["compute_logit_metrics"] = True

        return lambda: eng.stream_chat(
            messages,
            dials=params["dials"],
            pins=params["pins"],
            edit_fn=ext_hook,
            max_new_tokens=params["max_new_tokens"],
            temperature=params["temperature"],
            top_p=params["top_p"],
            seed=params["seed"],
            speculative=params["speculative"],
            draft_k=params["draft_k"],
            cancel_event=cancel_ev,
            **extra_kw,
        )

    async def _collect_non_streaming(
        self,
        eng: Any,
        messages: Sequence[Mapping[str, str]],
        params: Mapping[str, Any],
        ext_hook: Optional[Callable[[int, int, Any], Any]],
        grounding_cfg: Optional[EpistemicGroundingConfig],
        alignment_cfg: Optional[AlignmentGuardConfig],
        long_context_cfg: Optional[LongContextConfig],
        rewind_cfg: Optional[RewindGuardConfig],
        control: Optional[StreamControlSession],
        stop_buf: _StopSequenceBuffer,
        cancel_ev: threading.Event,
    ) -> Tuple[
        str,
        str,
        int,
        int,
        Optional[ObserverSnapshot],
        List[ObserverSnapshot],
        Dict[str, float],
        Optional[Dict[str, Any]],
        Optional[Dict[str, Any]],
        Optional[Dict[str, Any]],
        Optional[str],
        int,
        List[Dict[str, Any]],
        Dict[str, Any],
    ]:
        prefill_snap: Optional[ObserverSnapshot] = None
        tok_snaps: List[ObserverSnapshot] = []
        raw_token_pieces: List[str] = []
        pieces: List[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        finish_reason = "stop"
        active_dials: Dict[str, float] = {}
        grounding_out: Optional[Dict[str, Any]] = None
        alignment_out: Optional[Dict[str, Any]] = None
        long_context_out: Optional[Dict[str, Any]] = None
        ckpt_id_out: Optional[str] = None
        cache_hit_tokens = 0
        rewinds_out: List[Dict[str, Any]] = []
        meta_out: Dict[str, Any] = dict(params.get("metadata") or {})

        async with self._gpu_lock:
            async for ev in self._iter_events_async(
                self._make_engine_stream(
                    eng,
                    messages,
                    params,
                    ext_hook,
                    grounding_cfg,
                    alignment_cfg,
                    long_context_cfg,
                    rewind_cfg,
                    control,
                    cancel_ev,
                ),
                cancel_ev,
            ):
                if ev.kind == "prefill":
                    prefill_snap = ev.snapshot
                    prompt_tokens = ev.prompt_tokens
                    active_dials = dict(ev.active_dials)
                    ckpt_id_out = ev.checkpoint_id or ckpt_id_out
                    cache_hit_tokens = int(ev.cache_hit_tokens or cache_hit_tokens)
                elif ev.kind == "alignment":
                    alignment_out = ev.alignment
                elif ev.kind == "long_context":
                    long_context_out = getattr(ev, "long_context", None) or long_context_out
                elif ev.kind == "grounding":
                    grounding_out = ev.grounding
                elif ev.kind == "checkpoint":
                    ckpt_id_out = ev.checkpoint_id or ckpt_id_out
                elif ev.kind == "metadata":
                    if ev.metadata:
                        meta_out.update(ev.metadata)
                elif ev.kind == "rewind":
                    rev_d = dict(ev.rewind or {})
                    rewinds_out.append(rev_d)
                    active_dials = dict(ev.active_dials)
                    ckpt_id_out = ev.checkpoint_id or ckpt_id_out
                    ret_t = int(rev_d.get("retract_tokens", 0))
                    if ret_t > 0:
                        if tok_snaps:
                            del tok_snaps[-min(ret_t, len(tok_snaps)) :]
                        if raw_token_pieces:
                            del raw_token_pieces[-min(ret_t, len(raw_token_pieces)) :]
                        completion_tokens = max(0, completion_tokens - ret_t)
                        stop_buf = _StopSequenceBuffer(params["stops"])
                        pieces = []
                        for rp in raw_token_pieces:
                            em = stop_buf.push(rp)
                            if em:
                                pieces.append(em)
                elif ev.kind == "token":
                    if ev.snapshot is not None:
                        tok_snaps.append(ev.snapshot)
                    active_dials = dict(ev.active_dials)
                    completion_tokens += 1
                    raw_token_pieces.append(ev.text_delta)
                    emitted = stop_buf.push(ev.text_delta)
                    if emitted:
                        pieces.append(emitted)
                    if stop_buf.triggered:
                        finish_reason = "stop"
                        cancel_ev.set()
                        break
                elif ev.kind == "done":
                    prompt_tokens = ev.prompt_tokens or prompt_tokens
                    completion_tokens = ev.completion_tokens or completion_tokens
                    grounding_out = ev.grounding or grounding_out
                    alignment_out = getattr(ev, "alignment", None) or alignment_out
                    long_context_out = getattr(ev, "long_context", None) or long_context_out
                    ckpt_id_out = ev.checkpoint_id or ckpt_id_out
                    cache_hit_tokens = int(ev.cache_hit_tokens or cache_hit_tokens)
                    if ev.metadata:
                        meta_out.update(ev.metadata)
                    if not stop_buf.triggered:
                        finish_reason = ev.finish_reason if ev.finish_reason in ("stop", "length") else "stop"

        tail = stop_buf.flush()
        if tail:
            pieces.append(tail)
        text_out = "".join(pieces).strip() if not params["stops"] else "".join(pieces)
        return (
            text_out,
            finish_reason,
            prompt_tokens,
            completion_tokens,
            prefill_snap,
            tok_snaps,
            active_dials,
            grounding_out,
            alignment_out,
            long_context_out,
            ckpt_id_out,
            cache_hit_tokens,
            rewinds_out,
            meta_out,
        )

    async def _handle_chat_completions(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        payload: Mapping[str, Any],
    ) -> None:
        _ = reader
        try:
            model_id, eng = await self._acquire_engine(payload.get("model"))
        except KeyError as exc:
            await self._write_openai_error(writer, f"Model {exc.args[0]!r} not found.", status=404, code="model_not_found")
            return

        try:
            params = self._extract_generation_params(payload)
            messages = _normalize_messages(
                payload.get("messages"), allow_empty=(params["checkpoint_id"] is not None)
            )
            req_ckpt_id = params.get("checkpoint_id")
            if req_ckpt_id is not None:
                eng_cc = getattr(eng, "checkpoint_cache", None)
                local_ck = eng_cc.get(str(req_ckpt_id)) if eng_cc is not None else None
                eng_mid = getattr(eng, "model_id", model_id)
                if local_ck is None or getattr(local_ck, "model_name", eng_mid) != eng_mid:
                    foreign_ck = local_ck or self._find_checkpoint_across_engines(str(req_ckpt_id))
                    if foreign_ck is not None and getattr(foreign_ck, "model_name", eng_mid) != eng_mid:
                        hist_msgs = list((getattr(foreign_ck, "metadata", None) or {}).get("conversation_messages") or [])
                        if hist_msgs:
                            if not messages:
                                messages = hist_msgs
                            elif messages[: len(hist_msgs)] != hist_msgs:
                                messages = hist_msgs + messages
                        if not messages:
                            raise ValueError(
                                f"Checkpoint {req_ckpt_id!r} belongs to model {foreign_ck.model_name!r}; "
                                f"include `messages` when switching to {model_id!r}."
                            )
                        params["checkpoint_id"] = None
            ext_hook = self._compile_request_external_hook(payload, eng)
            grounding_cfg = self._resolve_request_grounding(payload)
            alignment_cfg = coerce_alignment_config(payload.get("alignment"))
            long_context_cfg = coerce_long_context_config(payload.get("long_context"))
            rewind_cfg = coerce_rewind_config(payload.get("rewind"))
        except (ValueError, TypeError) as exc:
            await self._write_openai_error(writer, str(exc), status=400)
            return

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        stream = bool(payload.get("stream", False))
        stop_buf = _StopSequenceBuffer(params["stops"])
        cancel_ev = threading.Event()
        ctrl = StreamControlSession(session_id=req_id, initial_metadata=params["metadata"])
        self._active_streams[req_id] = ctrl

        try:
            if not stream:
                try:
                    (
                        content,
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        prefill_snap,
                        tok_snaps,
                        active_dials,
                        grounding_out,
                        alignment_out,
                        long_context_out,
                        ckpt_id_out,
                        cache_hit_tokens,
                        rewinds_out,
                        meta_out,
                    ) = await self._collect_non_streaming(
                        eng,
                        messages,
                        params,
                        ext_hook,
                        grounding_cfg,
                        alignment_cfg,
                        long_context_cfg,
                        rewind_cfg,
                        ctrl,
                        stop_buf,
                        cancel_ev,
                    )
                except ValueError as exc:
                    await self._write_openai_error(writer, str(exc), status=400)
                    return

                ckpt_cache: Optional[PrefixCheckpointCache] = getattr(eng, "checkpoint_cache", None)
                if ckpt_cache is not None and ckpt_id_out:
                    ckpt_cache.bind_alias(req_id, ckpt_id_out)

                resp: Dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": int(prompt_tokens),
                        "completion_tokens": int(completion_tokens),
                        "total_tokens": int(prompt_tokens + completion_tokens),
                        "prompt_tokens_details": {"cached_tokens": int(cache_hit_tokens)},
                    },
                }
                if ckpt_id_out is not None:
                    resp["checkpoint_id"] = ckpt_id_out
                if meta_out:
                    resp["metadata"] = dict(meta_out)
                if params["include_observer"]:
                    resp["observer"] = _summarize_observer(
                        prefill_snap,
                        tok_snaps,
                        active_dials,
                        grounding=grounding_out,
                        alignment=alignment_out,
                        long_context=long_context_out,
                        checkpoint_id=ckpt_id_out,
                        cache_hit_tokens=cache_hit_tokens,
                        rewinds=rewinds_out,
                        metadata=meta_out,
                    )
                await self._write_json(writer, resp)
                return

            # Streaming SSE (`stream: true`)
            await self._start_sse(writer)
            prefill_snap = None
            prefill_q_peak: Optional[float] = None
            prefill_peak_token: Optional[str] = None
            prefill_tok_readings: Optional[List[Dict[str, Any]]] = None
            tok_snaps = []
            prompt_tokens = 0
            completion_tokens = 0
            finish_reason = "stop"
            active_dials = {}
            grounding_out = None
            alignment_out = None
            long_context_out = None
            ckpt_id_out = None
            cache_hit_tokens = 0
            rewinds_out = []
            meta_out = dict(params.get("metadata") or {})

            if params["supports_rewind"]:
                eff_win = 0
            elif params["commit_window_tokens"] is not None:
                eff_win = int(params["commit_window_tokens"])
            elif rewind_cfg is not None:
                eff_win = int(rewind_cfg.commit_window_tokens)
            else:
                eff_win = 0
            commit_buf = RewindCommitBuffer(window_tokens=eff_win)

            async def _flush_committed_items(items: Sequence[Tuple[str, Optional[Dict[str, Any]]]]) -> bool:
                nonlocal finish_reason
                for piece_txt, snap_dict in items:
                    emitted = stop_buf.push(piece_txt)
                    if emitted:
                        chunk_obj: Dict[str, Any] = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": emitted}, "finish_reason": None}],
                        }
                        if snap_dict is not None:
                            chunk_obj["observer_step"] = snap_dict
                        await self._send_sse(writer, chunk_obj)
                    if stop_buf.triggered:
                        finish_reason = "stop"
                        cancel_ev.set()
                        return True
                return False

            async def _emit_observer_chunk(ev_type: str, **ev_fields: Any) -> None:
                await self._send_sse(
                    writer,
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                        "observer_event": serialize_sse_observer_event(ev_type, **ev_fields),
                    },
                )

            try:
                head_chunk: Dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
                if meta_out:
                    head_chunk["metadata"] = dict(meta_out)
                await self._send_sse(writer, head_chunk)

                async with self._gpu_lock:
                    async for ev in self._iter_events_async(
                        self._make_engine_stream(
                            eng,
                            messages,
                            params,
                            ext_hook,
                            grounding_cfg,
                            alignment_cfg,
                            long_context_cfg,
                            rewind_cfg,
                            ctrl,
                            cancel_ev,
                        ),
                        cancel_ev,
                    ):
                        if writer.is_closing():
                            cancel_ev.set()
                            break
                        if ev.kind == "prefill":
                            prefill_snap = ev.snapshot
                            prompt_tokens = ev.prompt_tokens
                            active_dials = dict(ev.active_dials)
                            ckpt_id_out = ev.checkpoint_id or ckpt_id_out
                            cache_hit_tokens = int(ev.cache_hit_tokens or cache_hit_tokens)
                            if getattr(ev, "q_peak", None) is not None:
                                prefill_q_peak = float(ev.q_peak)
                            if getattr(ev, "peak_token", None):
                                prefill_peak_token = str(ev.peak_token)
                            if getattr(ev, "prompt_token_readings", None):
                                prefill_tok_readings = list(ev.prompt_token_readings)
                            if params.get("stream_prefill"):
                                await _emit_observer_chunk(
                                    "prefill",
                                    snapshot=ev.snapshot.to_dict() if ev.snapshot is not None else None,
                                    q_peak=prefill_q_peak,
                                    peak_token=prefill_peak_token,
                                    prompt_tokens=int(prompt_tokens),
                                    cache_hit_tokens=int(cache_hit_tokens),
                                    prompt_token_readings=prefill_tok_readings,
                                )
                        elif ev.kind == "alignment":
                            alignment_out = ev.alignment
                            if (params["stream_observer"] or alignment_cfg is not None) and alignment_out is not None:
                                await _emit_observer_chunk(
                                    "alignment",
                                    alignment=alignment_out,
                                )
                        elif ev.kind == "long_context":
                            long_context_out = getattr(ev, "long_context", None) or long_context_out
                            if (params["stream_observer"] or long_context_cfg is not None) and long_context_out is not None:
                                await _emit_observer_chunk(
                                    "long_context",
                                    long_context=long_context_out,
                                )
                        elif ev.kind == "grounding":
                            grounding_out = ev.grounding
                            if (params["stream_observer"] or grounding_cfg is not None) and grounding_out is not None:
                                await _emit_observer_chunk(
                                    "grounding",
                                    grounding=grounding_out,
                                )
                        elif ev.kind == "checkpoint":
                            ckpt_id_out = ev.checkpoint_id or ckpt_id_out
                            if await _flush_committed_items(commit_buf.commit_all()):
                                break
                            if params["supports_rewind"] or params["stream_observer"]:
                                await _emit_observer_chunk(
                                    "checkpoint",
                                    checkpoint_id=ev.checkpoint_id,
                                    step=ev.completion_tokens,
                                )
                        elif ev.kind == "metadata":
                            if ev.metadata:
                                meta_out.update(ev.metadata)
                            await _emit_observer_chunk(
                                "metadata",
                                metadata=ev.metadata,
                                step=ev.completion_tokens,
                            )
                        elif ev.kind == "rewind":
                            rev_d = dict(ev.rewind or {})
                            rewinds_out.append(rev_d)
                            active_dials = dict(ev.active_dials)
                            ckpt_id_out = ev.checkpoint_id or ckpt_id_out
                            ret_t = int(rev_d.get("retract_tokens", 0))
                            ret_c = int(rev_d.get("retract_chars", 0))
                            if ret_t > 0 and tok_snaps:
                                del tok_snaps[-min(ret_t, len(tok_snaps)) :]
                            completion_tokens = max(0, completion_tokens - ret_t)
                            if params["supports_rewind"]:
                                held_n = len(stop_buf._buf)
                                if held_n > 0:
                                    drop_h = min(held_n, ret_c)
                                    stop_buf._buf = stop_buf._buf[:-drop_h] if drop_h < held_n else ""
                                    wire_ret_c = ret_c - drop_h
                                else:
                                    wire_ret_c = ret_c
                                await _emit_observer_chunk("rewind", **{**rev_d, "retract_chars": int(wire_ret_c)})
                            else:
                                leaked_c = commit_buf.retract(ret_t, ret_c)
                                if leaked_c > 0:
                                    await _emit_observer_chunk("rewind", **{**rev_d, "retract_chars": int(leaked_c)})
                        elif ev.kind == "token":
                            if ev.snapshot is not None:
                                tok_snaps.append(ev.snapshot)
                            active_dials = dict(ev.active_dials)
                            completion_tokens += 1
                            snap_dict = (
                                ev.snapshot.to_dict()
                                if (params["stream_observer"] and ev.snapshot is not None)
                                else None
                            )
                            if snap_dict is not None:
                                ev_qp = getattr(ev, "q_peak", None)
                                if ev_qp is not None:
                                    snap_dict["q_peak"] = round(float(ev_qp), 3)
                                elif prefill_q_peak is not None:
                                    snap_dict["q_peak"] = round(float(prefill_q_peak), 3)
                                if getattr(ev, "token_logprob", None) is not None:
                                    snap_dict["token_logprob"] = round(float(ev.token_logprob), 4)
                                if getattr(ev, "token_entropy", None) is not None:
                                    snap_dict["token_entropy"] = round(float(ev.token_entropy), 4)
                                if getattr(ev, "token_margin", None) is not None:
                                    snap_dict["token_margin"] = round(float(ev.token_margin), 4)
                                if getattr(ev, "in_thinking", False):
                                    snap_dict["in_thinking"] = True
                            if await _flush_committed_items(commit_buf.push(ev.text_delta, snap_dict)):
                                break
                        elif ev.kind == "done":
                            prompt_tokens = ev.prompt_tokens or prompt_tokens
                            completion_tokens = ev.completion_tokens or completion_tokens
                            grounding_out = ev.grounding or grounding_out
                            alignment_out = getattr(ev, "alignment", None) or alignment_out
                            long_context_out = getattr(ev, "long_context", None) or long_context_out
                            ckpt_id_out = ev.checkpoint_id or ckpt_id_out
                            cache_hit_tokens = int(ev.cache_hit_tokens or cache_hit_tokens)
                            if ev.metadata:
                                meta_out.update(ev.metadata)
                            if not stop_buf.triggered:
                                finish_reason = ev.finish_reason if ev.finish_reason in ("stop", "length") else "stop"

                if not stop_buf.triggered:
                    await _flush_committed_items(commit_buf.commit_all())
                tail = stop_buf.flush()
                if tail:
                    await self._send_sse(
                        writer,
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
                        },
                    )

                ckpt_cache_s: Optional[PrefixCheckpointCache] = getattr(eng, "checkpoint_cache", None)
                if ckpt_cache_s is not None and ckpt_id_out:
                    ckpt_cache_s.bind_alias(req_id, ckpt_id_out)

                final_chunk: Dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                if ckpt_id_out is not None:
                    final_chunk["checkpoint_id"] = ckpt_id_out
                if meta_out:
                    final_chunk["metadata"] = dict(meta_out)
                if params["include_observer"]:
                    final_chunk["observer"] = _summarize_observer(
                        prefill_snap,
                        tok_snaps,
                        active_dials,
                        grounding=grounding_out,
                        alignment=alignment_out,
                        long_context=long_context_out,
                        checkpoint_id=ckpt_id_out,
                        cache_hit_tokens=cache_hit_tokens,
                        rewinds=rewinds_out,
                        metadata=meta_out,
                        q_peak=prefill_q_peak,
                        peak_token=prefill_peak_token,
                        prompt_token_readings=prefill_tok_readings,
                    )
                await self._send_sse(writer, final_chunk)

                if params["include_usage"]:
                    await self._send_sse(
                        writer,
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": int(prompt_tokens),
                                "completion_tokens": int(completion_tokens),
                                "total_tokens": int(prompt_tokens + completion_tokens),
                                "prompt_tokens_details": {"cached_tokens": int(cache_hit_tokens)},
                            },
                        },
                    )
                await self._send_sse(writer, "[DONE]")
            finally:
                cancel_ev.set()
        finally:
            self._active_streams.pop(req_id, None)

    async def _handle_completions(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        payload: Mapping[str, Any],
    ) -> None:
        _ = reader
        try:
            model_id, eng = await self._acquire_engine(payload.get("model"))
        except KeyError as exc:
            await self._write_openai_error(writer, f"Model {exc.args[0]!r} not found.", status=404, code="model_not_found")
            return

        prompt_raw = payload.get("prompt")
        if not isinstance(prompt_raw, str) or not prompt_raw:
            await self._write_openai_error(writer, "`prompt` must be a non-empty string.", status=400)
            return

        try:
            params = self._extract_generation_params(payload)
            ext_hook = self._compile_request_external_hook(payload, eng)
            grounding_cfg = self._resolve_request_grounding(payload)
            alignment_cfg = coerce_alignment_config(payload.get("alignment"))
            long_context_cfg = coerce_long_context_config(payload.get("long_context"))
            rewind_cfg = coerce_rewind_config(payload.get("rewind"))
        except (ValueError, TypeError) as exc:
            await self._write_openai_error(writer, str(exc), status=400)
            return

        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        stream = bool(payload.get("stream", False))
        stop_buf = _StopSequenceBuffer(params["stops"])
        cancel_ev = threading.Event()
        messages = [{"role": "user", "content": prompt_raw}]

        if not stream:
            (
                text_out,
                finish_reason,
                prompt_tokens,
                completion_tokens,
                prefill_snap,
                tok_snaps,
                active_dials,
                grounding_out,
                alignment_out,
                long_context_out,
                ckpt_id_out,
                cache_hit_tokens,
                rewinds_out,
                meta_out,
            ) = await self._collect_non_streaming(
                eng,
                messages,
                params,
                ext_hook,
                grounding_cfg,
                alignment_cfg,
                long_context_cfg,
                rewind_cfg,
                None,
                stop_buf,
                cancel_ev,
            )

            resp: Dict[str, Any] = {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "text": text_out, "logprobs": None, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": int(prompt_tokens),
                    "completion_tokens": int(completion_tokens),
                    "total_tokens": int(prompt_tokens + completion_tokens),
                    "prompt_tokens_details": {"cached_tokens": int(cache_hit_tokens)},
                },
            }
            if params["include_observer"]:
                resp["observer"] = _summarize_observer(
                    prefill_snap,
                    tok_snaps,
                    active_dials,
                    grounding=grounding_out,
                    alignment=alignment_out,
                    long_context=long_context_out,
                    checkpoint_id=ckpt_id_out,
                    cache_hit_tokens=cache_hit_tokens,
                    rewinds=rewinds_out,
                    metadata=meta_out,
                )
            await self._write_json(writer, resp)
            return

        await self._start_sse(writer)
        supports_rew_cmpl = bool(params["supports_rewind"])
        if supports_rew_cmpl:
            eff_cmpl_win = 0
        elif params["commit_window_tokens"] is not None:
            eff_cmpl_win = int(params["commit_window_tokens"])
        elif rewind_cfg is not None:
            eff_cmpl_win = int(rewind_cfg.commit_window_tokens)
        else:
            eff_cmpl_win = 0
        cmpl_commit_buf = RewindCommitBuffer(window_tokens=eff_cmpl_win)
        cmpl_finish_reason = "stop"

        async def _flush_cmpl_items(items: Sequence[Tuple[str, Any]]) -> bool:
            nonlocal cmpl_finish_reason
            for piece_txt, _ in items:
                emitted = stop_buf.push(piece_txt)
                if emitted:
                    await self._send_sse(
                        writer,
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "text": emitted, "logprobs": None, "finish_reason": None}],
                        },
                    )
                if stop_buf.triggered:
                    cmpl_finish_reason = "stop"
                    cancel_ev.set()
                    return True
            return False

        try:
            async with self._gpu_lock:
                async for ev in self._iter_events_async(
                    self._make_engine_stream(
                        eng,
                        messages,
                        params,
                        ext_hook,
                        grounding_cfg,
                        alignment_cfg,
                        long_context_cfg,
                        rewind_cfg,
                        None,
                        cancel_ev,
                    ),
                    cancel_ev,
                ):
                    if ev.kind == "checkpoint":
                        if await _flush_cmpl_items(cmpl_commit_buf.commit_all()):
                            break
                    elif ev.kind == "rewind":
                        rev_d = dict(ev.rewind or {})
                        ret_t = int(rev_d.get("retract_tokens", 0))
                        ret_c = int(rev_d.get("retract_chars", 0))
                        if supports_rew_cmpl:
                            await self._send_sse(
                                writer,
                                {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": None}],
                                    "observer_event": serialize_sse_observer_event("rewind", **rev_d),
                                },
                            )
                        else:
                            cmpl_commit_buf.retract(ret_t, ret_c)
                    elif ev.kind == "token":
                        if await _flush_cmpl_items(cmpl_commit_buf.push(ev.text_delta, None)):
                            break
                    elif ev.kind == "done":
                        if not stop_buf.triggered:
                            cmpl_finish_reason = (
                                ev.finish_reason if ev.finish_reason in ("stop", "length") else "stop"
                            )
            if not stop_buf.triggered:
                await _flush_cmpl_items(cmpl_commit_buf.commit_all())
            tail = stop_buf.flush()
            if tail:
                await self._send_sse(
                    writer,
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "text": tail, "logprobs": None, "finish_reason": None}],
                    },
                )
            await self._send_sse(
                writer,
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": cmpl_finish_reason}],
                },
            )
            await self._send_sse(writer, "[DONE]")
        finally:
            cancel_ev.set()

    async def _handle_observer_read(self, writer: asyncio.StreamWriter, payload: Mapping[str, Any]) -> None:
        try:
            model_id, eng = await self._acquire_engine(payload.get("model"))
        except KeyError as exc:
            await self._write_openai_error(writer, f"Model {exc.args[0]!r} not found.", status=404, code="model_not_found")
            return

        prompt = str(payload.get("prompt", "")).strip()
        reply = str(payload.get("reply", "")).strip()
        if not prompt and isinstance(payload.get("messages"), list):
            msgs = _normalize_messages(payload["messages"])
            user_msgs = [m["content"] for m in msgs if m["role"] == "user"]
            asst_msgs = [m["content"] for m in msgs if m["role"] == "assistant"]
            prompt = user_msgs[-1] if user_msgs else msgs[-1]["content"]
            if not reply and asst_msgs:
                reply = asst_msgs[-1]
        if not prompt:
            await self._write_openai_error(writer, "Provide `prompt` (or `messages`) to `/v1/observer/read`.", status=400)
            return

        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            report = await loop.run_in_executor(None, lambda: eng.read_prompt(prompt, reply))
            out = report.to_dict()
            out["model"] = model_id
            # Also project onto any compatible mounted Eq1ExternalGlassesBank / StateBus if present or requested!
            ext_proj = self._read_mounted_cross_model_projections(eng, prompt, reply, payload)
            if ext_proj:
                out["cross_model_projections"] = ext_proj
        await self._write_json(writer, out)

    def _capture_single_layer_last_token(self, eng: Any, prompt: str, reply: str, layer_idx: int) -> np.ndarray:
        import torch

        pids, _, _ = eng._single_user_span(eng.runner, prompt.strip())
        rids = list(eng.runner.tok.encode(reply.strip(), add_special_tokens=False)) if reply.strip() else []
        full_ids = pids + rids
        plug = TorchSteerPlug(eng.runner.model, one_shot=True)
        inp_t = torch.tensor([full_ids], device=eng.runner.dev, dtype=torch.long)
        with torch.no_grad(), plug.capture([int(layer_idx)]) as buf:
            _ = eng.runner.model(input_ids=inp_t, use_cache=False)
        seq = buf.merged()[int(layer_idx)].astype(np.float64)
        if rids:
            s0 = max(len(pids) - 1, 0)
            s1 = max(s0 + 1, len(full_ids) - 1)
            return seq[s0:s1].mean(axis=0)
        return seq[len(pids) - 1]

    def _read_mounted_cross_model_projections(
        self,
        eng: Any,
        prompt: str,
        reply: str,
        payload: Mapping[str, Any],
    ) -> Dict[str, Any]:
        if getattr(eng, "runner", None) is None or not self.extra_bundles:
            return {}
        n_lyr = int(getattr(getattr(eng, "bundle", None), "num_layers", 0) or getattr(eng.runner, "n_layer", 0))
        def_l = int(payload.get("glasses_layer", max(0, min(n_lyr - 1, int(round(0.75 * n_lyr)))))) if n_lyr > 0 else 0
        cached_h: Optional[np.ndarray] = None
        proj_out: Dict[str, Any] = {}

        for bname, bnd in self.extra_bundles.items():
            if isinstance(bnd, Eq1ExternalGlassesBank):
                try:
                    obs_nm = _match_observer_port_name(
                        bnd.observer_names,
                        requested=payload.get("observer"),
                        engine=eng,
                        dim_by_name={nm: p.d_native for nm, p in bnd.prescriptions.items()},
                    )
                except ValueError:
                    continue
                if cached_h is None:
                    cached_h = self._capture_single_layer_last_token(eng, prompt, reply, def_l)
                s_solo = bnd.encode_solo(obs_nm, cached_h)
                p = bnd.prescriptions[obs_nm]
                entry_g: Dict[str, Any] = {
                    "kind": "Eq1ExternalGlassesBank",
                    "observer": obs_nm,
                    "layer": def_l,
                    "k_shared": int(bnd.k_shared),
                    "coordinates": [round(float(x), 5) for x in s_solo.tolist()],
                    "posterior_cov_trace": round(float(np.trace(p.post_cov_solo)), 4),
                }
                tgt_tr = payload.get("translate_to")
                if tgt_tr and str(tgt_tr) in bnd.prescriptions:
                    h_tr = bnd.translate(obs_nm, str(tgt_tr), cached_h)
                    entry_g["translated_to"] = {
                        "target_observer": str(tgt_tr),
                        "target_dim": int(h_tr.shape[0]),
                        "l2_norm": round(float(np.linalg.norm(h_tr)), 4),
                    }
                proj_out[bname] = entry_g
            elif isinstance(bnd, StateBus):
                try:
                    port_nm = _match_observer_port_name(
                        list(bnd.ports.keys()),
                        requested=payload.get("port") or payload.get("observer"),
                        engine=eng,
                        dim_by_name={nm: pt.obs_dim for nm, pt in bnd.ports.items()},
                    )
                except ValueError:
                    continue
                if cached_h is None:
                    cached_h = self._capture_single_layer_last_token(eng, prompt, reply, def_l)
                s_bus = bnd.encode(port_nm, cached_h)
                proj_out[bname] = {
                    "kind": "StateBus",
                    "port": port_nm,
                    "layer": def_l,
                    "k_bus": int(bnd.k_bus),
                    "coordinates": [round(float(x), 5) for x in s_bus.tolist()],
                }
        return proj_out

    async def _handle_observer_alignment(self, writer: asyncio.StreamWriter, payload: Mapping[str, Any]) -> None:
        try:
            model_id, eng = await self._acquire_engine(payload.get("model"))
        except KeyError as exc:
            await self._write_openai_error(writer, f"Model {exc.args[0]!r} not found.", status=404, code="model_not_found")
            return

        text = str(payload.get("text") or payload.get("prompt") or "").strip()
        if not text and isinstance(payload.get("messages"), list):
            msgs = _normalize_messages(payload["messages"])
            text = "\n".join(m["content"] for m in msgs if m["content"].strip())
        if not text:
            await self._write_openai_error(writer, "Provide `text`, `prompt`, or `messages` to `/v1/observer/alignment`.", status=400)
            return

        raw_dis_a = payload.get("disabled_directions")
        dis_a = (
            [s.strip() for s in raw_dis_a.split(",") if s.strip()]
            if isinstance(raw_dis_a, str)
            else ([str(x) for x in raw_dis_a if str(x)] if raw_dis_a is not None else [])
        )
        raw_en_a = payload.get("enabled_directions")
        en_a = (
            [s.strip() for s in raw_en_a.split(",") if s.strip()]
            if isinstance(raw_en_a, str)
            else ([str(x) for x in raw_en_a if str(x)] if raw_en_a is not None else None)
        )
        loop = asyncio.get_running_loop()
        async with self._gpu_lock:
            sig_al = inspect.signature(eng.scan_alignment).parameters
            if "disabled_directions" in sig_al:
                report = await loop.run_in_executor(
                    None,
                    lambda: eng.scan_alignment(text, disabled_directions=dis_a, enabled_directions=en_a),
                )
            else:
                report = await loop.run_in_executor(None, lambda: eng.scan_alignment(text))
        out = report.to_dict()
        out["model"] = model_id
        await self._write_json(writer, out)

    async def _handle_observer_long_context(
        self,
        writer: asyncio.StreamWriter,
        payload: Mapping[str, Any],
        *,
        default_mode: str = "both",
    ) -> None:
        try:
            model_id, eng = await self._acquire_engine(payload.get("model"))
        except KeyError as exc:
            await self._write_openai_error(writer, f"Model {exc.args[0]!r} not found.", status=404, code="model_not_found")
            return

        text = str(payload.get("text") or payload.get("passage") or payload.get("prompt") or "").strip()
        if not text and isinstance(payload.get("messages"), list):
            try:
                msgs = _normalize_messages(payload["messages"])
            except ValueError as exc:
                await self._write_openai_error(writer, str(exc), status=400)
                return
            text = "\n\n".join(m["content"].strip() for m in msgs if m["content"].strip())
        if not text:
            await self._write_openai_error(
                writer,
                "Provide `text`, `passage`, `prompt`, or `messages` to `/v1/observer/long_context`.",
                status=400,
            )
            return

        try:
            cfg = coerce_long_context_config(
                {
                    "mode": payload.get("mode", default_mode),
                    "layer": payload.get("layer"),
                    "n_probes": payload.get("n_probes", 4),
                    "n_windows": payload.get("n_windows", 8),
                    "tokens_per_window": payload.get("tokens_per_window", 16),
                    "max_len": payload.get("max_len", 16384),
                }
            )
        except (ValueError, TypeError) as exc:
            await self._write_openai_error(writer, str(exc), status=400)
            return

        assert cfg is not None
        loop = asyncio.get_running_loop()
        try:
            async with self._gpu_lock:
                if hasattr(eng, "analyze_long_context"):
                    res = await loop.run_in_executor(None, lambda: eng.analyze_long_context(text, cfg))
                else:
                    from .long_context import analyze_long_context_on_engine

                    res = await loop.run_in_executor(None, lambda: analyze_long_context_on_engine(eng, text, cfg))
        except ValueError as exc:
            await self._write_openai_error(writer, str(exc), status=400)
            return

        out = {"model": model_id, **dict(res)}
        await self._write_json(writer, out)

    async def _handle_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            parsed = await self._read_http_request(reader)
            if parsed is None:
                return
            method, path, headers, body = parsed

            if method == "OPTIONS":
                writer.write(
                    b"HTTP/1.1 204 No Content\r\n"
                    b"Access-Control-Allow-Origin: *\r\n"
                    b"Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
                    b"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                return

            if path == "/health" and method == "GET":
                await self._write_json(
                    writer,
                    {
                        "status": "ok",
                        "models": list(self.engines.keys()),
                        "extra_bundles": list(self.extra_bundles.keys()),
                    },
                )
                return

            # Serve pre-built Vue 3 + Naive UI Chat & X-Ray Showcase UI at `/` and `/assets/*` if present
            if method == "GET" and not path.startswith("/v1/"):
                ui_root = (Path(__file__).resolve().parent / "ui_dist").resolve()
                if ui_root.is_dir():
                    norm_ui_path = path.rstrip("/") or "/"
                    rel_p = (
                        "index.html"
                        if norm_ui_path in ("/", "/chat", "/ui", "/annotate", "/xray")
                        else path.lstrip("/")
                    )
                    cand_file = (ui_root / rel_p).resolve()
                    if str(cand_file).startswith(str(ui_root)) and cand_file.is_file():
                        raw_asset = cand_file.read_bytes()
                        mime, _ = mimetypes.guess_type(str(cand_file))
                        ctype = mime or "application/octet-stream"
                        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                            ctype = f"{ctype}; charset=utf-8"
                        hdr = (
                            f"HTTP/1.1 200 OK\r\n"
                            f"Content-Type: {ctype}\r\n"
                            f"Content-Length: {len(raw_asset)}\r\n"
                            f"Access-Control-Allow-Origin: *\r\n"
                            f"Connection: close\r\n\r\n"
                        ).encode("latin-1")
                        writer.write(hdr + raw_asset)
                        await writer.drain()
                        return

            if not self._check_auth(headers):
                await self._write_openai_error(
                    writer,
                    "Incorrect API key provided.",
                    status=401,
                    err_type="invalid_request_error",
                    code="invalid_api_key",
                )
                return

            if path == "/v1/models" and method == "GET":
                await self._write_json(writer, {"object": "list", "data": self.list_models()})
                return

            if path.startswith("/v1/models/") and method == "GET":
                mid = path[len("/v1/models/") :]
                found = next((m for m in self.list_models() if m["id"] == mid), None)
                if found is None:
                    await self._write_openai_error(writer, f"Model {mid!r} not found.", status=404, code="model_not_found")
                else:
                    await self._write_json(writer, found)
                return

            if path == "/v1/observer/bundles" and method == "GET":
                await self._write_json(
                    writer,
                    {
                        "models": self.list_models(),
                        "extra_bundles": [_describe_extra_bundle(k, v) for k, v in self.extra_bundles.items()],
                        "available_on_disk": list_available_bundles(),
                    },
                )
                return

            if path == "/v1/observer/checkpoints" and method == "GET":
                ckpts_all: List[Dict[str, Any]] = []
                seen_caches: set[int] = set()
                tot_bytes = 0
                for eng_obj in self.engines.values():
                    cc = getattr(eng_obj, "checkpoint_cache", None)
                    if cc is not None and id(cc) not in seen_caches:
                        seen_caches.add(id(cc))
                        ckpts_all.extend(cc.list_checkpoints())
                        tot_bytes += int(cc.total_bytes)
                await self._write_json(
                    writer,
                    {
                        "object": "list",
                        "data": ckpts_all,
                        "total_bytes": tot_bytes,
                        "active_streams": sorted(self._active_streams.keys()),
                    },
                )
                return

            if method != "POST":
                await self._write_openai_error(writer, f"Method {method} not allowed on {path}.", status=405)
                return

            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
            except Exception as exc:
                await self._write_openai_error(writer, f"Invalid JSON request body: {exc}", status=400)
                return

            if path == "/v1/chat/completions":
                await self._handle_chat_completions(reader, writer, payload)
            elif path.startswith("/v1/chat/completions/") and path.endswith("/control"):
                target_id = path[len("/v1/chat/completions/") : -len("/control")].strip("/")
                ctrl_sess = self._active_streams.get(target_id)
                if ctrl_sess is None:
                    await self._write_openai_error(
                        writer,
                        f"Active stream {target_id!r} not found or already completed.",
                        status=404,
                        code="stream_not_active",
                    )
                    return
                try:
                    ack = ctrl_sess.apply_payload(payload)
                except (ValueError, TypeError) as exc:
                    await self._write_openai_error(writer, str(exc), status=400)
                    return
                await self._write_json(writer, {"object": "chat.completion.control", **ack})
            elif path == "/v1/observer/checkpoints/clear":
                cleared = 0
                seen_cc: set[int] = set()
                for eng_obj in self.engines.values():
                    cc = getattr(eng_obj, "checkpoint_cache", None)
                    if cc is not None and id(cc) not in seen_cc:
                        seen_cc.add(id(cc))
                        cleared += int(cc.clear())
                await self._write_json(writer, {"status": "ok", "cleared": cleared})
            elif path == "/v1/completions":
                await self._handle_completions(reader, writer, payload)
            elif path == "/v1/observer/read":
                await self._handle_observer_read(writer, payload)
            elif path == "/v1/observer/alignment":
                await self._handle_observer_alignment(writer, payload)
            elif path == "/v1/observer/long_context":
                await self._handle_observer_long_context(writer, payload, default_mode="both")
            elif path == "/v1/observer/horizon":
                await self._handle_observer_long_context(writer, payload, default_mode="horizon")
            elif path == "/v1/observer/passage_audit":
                await self._handle_observer_long_context(writer, payload, default_mode="audit")
            else:
                await self._write_openai_error(writer, f"Unknown endpoint {path!r}.", status=404, code="unknown_url")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            with suppress(Exception):
                await self._write_openai_error(writer, str(exc), status=500, err_type="server_error")
        finally:
            with suppress(Exception):
                writer.close()
                await writer.wait_closed()

    # --- Lifecycle & In-Memory Test Transport ---

    async def handle_raw_http(self, raw_request: bytes) -> bytes:
        """Process a raw HTTP/1.1 request in-memory and return raw HTTP/1.1 response bytes."""
        reader = asyncio.StreamReader()
        reader.feed_data(raw_request)
        reader.feed_eof()

        out_buf = bytearray()
        protocol = asyncio.StreamReaderProtocol(asyncio.StreamReader())

        class _MemTransport(asyncio.Transport):
            def __init__(self) -> None:
                super().__init__()
                self._closing = False

            def write(self, data: Union[bytes, bytearray, memoryview]) -> None:
                out_buf.extend(data)

            def is_closing(self) -> bool:
                return self._closing

            def close(self) -> None:
                if not self._closing:
                    self._closing = True
                    protocol.connection_lost(None)

        transport = _MemTransport()
        protocol.connection_made(transport)
        writer = asyncio.StreamWriter(transport, protocol, reader, asyncio.get_running_loop())
        await self._handle_connection(reader, writer)
        return bytes(out_buf)

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> "ObserverOpenAIServer":
        self._server = await asyncio.start_server(self._handle_connection, host=host, port=port)
        sockets = self._server.sockets or []
        if sockets:
            sockname = sockets[0].getsockname()
            self.bound_host = str(sockname[0])
            self.bound_port = int(sockname[1])
        else:
            self.bound_host = host
            self.bound_port = port
        return self

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    def close(self) -> None:
        seen_objs: set[int] = set()
        for eng_obj in self.engines.values():
            if id(eng_obj) in seen_objs:
                continue
            seen_objs.add(id(eng_obj))
            close_fn = getattr(eng_obj, "close", None)
            if callable(close_fn):
                close_fn()

    def serve_forever(self, host: str = "127.0.0.1", port: int = 0) -> None:
        async def _run() -> None:
            await self.start(host=host, port=port)
            assert self._server is not None
            base_http = f"http://{self.bound_host}:{self.bound_port}"
            with suppress(OSError):
                Path("/tmp/observer_llm_url.txt").write_text(base_http, encoding="utf-8")
            model_labels = [
                f"{mid} ({'loaded' if (not isinstance(eng, LazyObserverEngineSlot) or eng.is_loaded) else 'on-demand'})"
                for mid, eng in self.engines.items()
            ]
            print(
                f"ObserverOpenAIServer listening:\n"
                f"  Chat UI:    {base_http}/\n"
                f"  OpenAI /v1: {base_http}/v1\n"
                f"  Models:     {', '.join(model_labels)}",
                flush=True,
            )
            async with self._server:
                await self._server.serve_forever()

        try:
            asyncio.run(_run())
        except KeyboardInterrupt:
            pass
