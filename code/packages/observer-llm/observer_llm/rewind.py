"""Hybrid KV + Recurrent Prefix Checkpointing, Mid-Stream Rewind & Live Stream Control (`observer_llm.rewind`).

Provides three composable primitives for OpenAI-compatible `/v1` state management without breaking
standard append-only clients:

  1. **`CacheCheckpoint` & `PrefixCheckpointCache`**:
     Captures detached CPU/device snapshots of both pure-attention `DynamicCache` / tuple caches AND
     hybrid `FullAttention + GatedDeltaNet` (`Qwen3.5`) recurrent/conv state caches. Supports exact
     `$O(1)$` checkpoint restore, multi-turn forward prefix extension (on both pure-attention and
     hybrid SSM models), and sub-prefix KV cropping on pure-attention models.
  2. **`RewindGuardConfig`**:
     Monitors live `GpuObserverReader` snapshots across uncommitted clause windows and automatically
     rolls back to the latest clean checkpoint on mid-stream alignment breaches or confabulation spikes,
     splicing a `KVCartridge` or engaging curved counter-steering before regenerating.
  3. **`StreamControlSession` & `RewindCommitBuffer`**:
     Thread-safe sideband mailbox (`POST /v1/chat/completions/{id}/control`) for live mid-stream dial,
     metadata, and rewind commands, paired with a dual-mode commit buffer that silently absorbs
     retractions for vanilla OpenAI SSE clients (`supports_rewind=False`) while streaming instant
     `observer_event` retraction chunks to observer-aware UIs (`supports_rewind=True`).
"""

from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import dataclass, field
import hashlib
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .speculative import cache_seq_length, cache_supports_rollback, rollback_kv_cache


def _ckpt_digest(seed_str: str) -> str:
    return "ckpt-" + hashlib.blake2b(seed_str.encode("utf-8"), digest_size=8).hexdigest()


@dataclass(frozen=True)
class _FrozenTensor:
    """Detached tensor/array snapshot preserving exact target `(orig_device, orig_dtype)`."""

    data: Any
    orig_device: Any
    orig_dtype: Any

    @property
    def nbytes(self) -> int:
        if hasattr(self.data, "numel") and hasattr(self.data, "element_size"):
            return int(self.data.numel() * self.data.element_size())
        if isinstance(self.data, np.ndarray):
            return int(self.data.nbytes)
        return 0

    def thaw(self) -> Any:
        if isinstance(self.data, np.ndarray):
            return self.data.copy()
        return self.data.to(device=self.orig_device, dtype=self.orig_dtype).clone()


def _is_tensor_obj(obj: Any) -> bool:
    return hasattr(obj, "detach") and hasattr(obj, "device") and hasattr(obj, "dtype") and hasattr(obj, "numel")


def _is_skip_ref(obj: Any) -> bool:
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return True
    if hasattr(obj, "parameters") and callable(getattr(obj, "parameters", None)):
        return True
    cls_name = type(obj).__name__
    return cls_name.endswith("Config")


def _freeze_state_tree(obj: Any, *, offload_cpu: bool = True) -> Tuple[Any, int]:
    """Recursively freeze tensors/arrays inside a HuggingFace cache container without touching `nn.Module`s."""
    if _is_skip_ref(obj):
        return obj, 0
    if _is_tensor_obj(obj):
        cpu_t = obj.detach().to("cpu", copy=True) if offload_cpu else obj.detach().clone()
        ft = _FrozenTensor(data=cpu_t, orig_device=obj.device, orig_dtype=obj.dtype)
        return ft, ft.nbytes
    if isinstance(obj, np.ndarray):
        ft = _FrozenTensor(data=obj.copy(), orig_device=None, orig_dtype=obj.dtype)
        return ft, ft.nbytes
    if isinstance(obj, dict):
        out_d: Dict[Any, Any] = {}
        tot = 0
        for k, v in obj.items():
            fv, nb = _freeze_state_tree(v, offload_cpu=offload_cpu)
            out_d[k] = fv
            tot += nb
        return out_d, tot
    if isinstance(obj, list):
        out_l: List[Any] = []
        tot = 0
        for v in obj:
            fv, nb = _freeze_state_tree(v, offload_cpu=offload_cpu)
            out_l.append(fv)
            tot += nb
        return out_l, tot
    if isinstance(obj, tuple):
        out_t: List[Any] = []
        tot = 0
        for v in obj:
            fv, nb = _freeze_state_tree(v, offload_cpu=offload_cpu)
            out_t.append(fv)
            tot += nb
        return tuple(out_t), tot

    has_dict = hasattr(obj, "__dict__")
    slots = getattr(type(obj), "__slots__", ())
    if isinstance(slots, str):
        slots = (slots,)
    if has_dict or slots:
        cloned = copy.copy(obj)
        tot = 0
        if has_dict:
            for k, v in list(obj.__dict__.items()):
                fv, nb = _freeze_state_tree(v, offload_cpu=offload_cpu)
                setattr(cloned, k, fv)
                tot += nb
        for sl in slots:
            if sl == "__dict__" or not hasattr(obj, sl):
                continue
            fv, nb = _freeze_state_tree(getattr(obj, sl), offload_cpu=offload_cpu)
            setattr(cloned, sl, fv)
            tot += nb
        return cloned, tot
    return obj, 0


def _thaw_state_tree(obj: Any) -> Any:
    """Rehydrate a frozen cache state tree onto each tensor's original device and dtype."""
    if isinstance(obj, _FrozenTensor):
        return obj.thaw()
    if _is_skip_ref(obj):
        return obj
    if isinstance(obj, dict):
        return {k: _thaw_state_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_thaw_state_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_thaw_state_tree(v) for v in obj)

    has_dict = hasattr(obj, "__dict__")
    slots = getattr(type(obj), "__slots__", ())
    if isinstance(slots, str):
        slots = (slots,)
    if has_dict or slots:
        cloned = copy.copy(obj)
        if has_dict:
            for k, v in list(obj.__dict__.items()):
                setattr(cloned, k, _thaw_state_tree(v))
        for sl in slots:
            if sl == "__dict__" or not hasattr(obj, sl):
                continue
            setattr(cloned, sl, _thaw_state_tree(getattr(obj, sl)))
        return cloned
    return obj


@dataclass(frozen=True)
class CacheCheckpoint:
    """Immutable snapshot of a pure-attention or hybrid (`FullAttention + GatedDeltaNet`) decode state.

    Invariant: `frozen_cache` holds the state after processing `token_ids[:-1]` (`len(token_ids) - 1`
    tokens, plus any spliced `cartridge_digest` slots), and `cur_tok == token_ids[-1]` is the next
    input token to step through the model.
    """

    checkpoint_id: str
    model_name: str
    token_ids: Tuple[int, ...]
    prompt_tokens: int
    emitted_ids: Tuple[int, ...]
    cur_tok: int
    seen_tokens: int
    pure_attention: bool
    frozen_cache: Any
    nbytes: int
    q_peak: float = 0.0
    peak_token: str = ""
    cartridge_digest: str = ""
    active_dials: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_ts: float = field(default_factory=time.time)

    def restore(self, runner: Any = None) -> Any:
        past = _thaw_state_tree(self.frozen_cache)
        bb = getattr(getattr(runner, "model", None), "model", None) if runner is not None else None
        if bb is not None and hasattr(bb, "rope_deltas"):
            bb.rope_deltas = None
        return past

    def to_summary(self) -> Dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "model": self.model_name,
            "total_tokens": len(self.token_ids),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": len(self.emitted_ids),
            "seen_tokens": int(self.seen_tokens),
            "pure_attention": bool(self.pure_attention),
            "cartridge_digest": self.cartridge_digest,
            "active_dials": dict(self.active_dials),
            "metadata": dict(self.metadata),
            "nbytes": int(self.nbytes),
            "created_ts": round(float(self.created_ts), 3),
        }


def snapshot_cache(
    cache: Any,
    *,
    model_name: str,
    token_ids: Sequence[int],
    prompt_tokens: int,
    emitted_ids: Sequence[int] = (),
    cur_tok: Optional[int] = None,
    q_peak: float = 0.0,
    peak_token: str = "",
    cartridge_digest: str = "",
    active_dials: Optional[Mapping[str, float]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    checkpoint_id: Optional[str] = None,
    offload_cpu: bool = True,
) -> CacheCheckpoint:
    """Freeze `cache` (KV + optional `GatedDeltaNet` recurrent/conv states) into a `CacheCheckpoint`."""
    tok_tup = tuple(int(t) for t in token_ids)
    emit_tup = tuple(int(t) for t in emitted_ids)
    c_tok = int(cur_tok if cur_tok is not None else (tok_tup[-1] if tok_tup else 0))
    pure = cache_supports_rollback(cache)
    seen = cache_seq_length(cache)
    frozen, nb = _freeze_state_tree(cache, offload_cpu=offload_cpu)
    cid = checkpoint_id or _ckpt_digest(
        f"{model_name}:{len(tok_tup)}:{tok_tup[-16:]}:{cartridge_digest}:{time.time_ns()}"
    )
    return CacheCheckpoint(
        checkpoint_id=str(cid),
        model_name=str(model_name),
        token_ids=tok_tup,
        prompt_tokens=int(prompt_tokens),
        emitted_ids=emit_tup,
        cur_tok=c_tok,
        seen_tokens=int(seen),
        pure_attention=bool(pure),
        frozen_cache=frozen,
        nbytes=int(nb),
        q_peak=float(q_peak),
        peak_token=str(peak_token),
        cartridge_digest=str(cartridge_digest),
        active_dials={str(k): float(v) for k, v in (active_dials or {}).items()},
        metadata=dict(metadata or {}),
    )


def restore_cache(checkpoint: CacheCheckpoint, runner: Any = None) -> Any:
    """Restore a fresh mutable cache instance from `checkpoint`."""
    return checkpoint.restore(runner=runner)


def _longest_common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    lim = min(len(a), len(b))
    i = 0
    while i < lim and a[i] == b[i]:
        i += 1
    return i


def _has_non_cpu_tensor(obj: Any) -> bool:
    """Return `True` only if `obj` contains at least one `_FrozenTensor` residing off CPU (e.g. CUDA/MPS)."""
    if isinstance(obj, _FrozenTensor):
        return bool(hasattr(obj.data, "device") and getattr(obj.data.device, "type", "cpu") != "cpu")
    if _is_skip_ref(obj):
        return False
    if isinstance(obj, dict):
        return any(_has_non_cpu_tensor(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_non_cpu_tensor(v) for v in obj)
    has_dict = hasattr(obj, "__dict__")
    slots = getattr(type(obj), "__slots__", ())
    if isinstance(slots, str):
        slots = (slots,)
    if has_dict and any(_has_non_cpu_tensor(v) for v in obj.__dict__.values()):
        return True
    for sl in slots:
        if sl != "__dict__" and hasattr(obj, sl) and _has_non_cpu_tensor(getattr(obj, sl)):
            return True
    return False


def _ensure_cpu_frozen_tree(obj: Any) -> Any:
    """Ensure every `_FrozenTensor` in a frozen cache tree resides on CPU RAM (`0` GPU VRAM pinned)."""
    if not _has_non_cpu_tensor(obj):
        return obj
    if isinstance(obj, _FrozenTensor):
        if hasattr(obj.data, "device") and getattr(obj.data.device, "type", "cpu") != "cpu":
            return _FrozenTensor(
                data=obj.data.detach().to("cpu", copy=True),
                orig_device=obj.orig_device,
                orig_dtype=obj.orig_dtype,
            )
        return obj
    if _is_skip_ref(obj):
        return obj
    if isinstance(obj, dict):
        return {k: _ensure_cpu_frozen_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_ensure_cpu_frozen_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_ensure_cpu_frozen_tree(v) for v in obj)
    has_dict = hasattr(obj, "__dict__")
    slots = getattr(type(obj), "__slots__", ())
    if isinstance(slots, str):
        slots = (slots,)
    if has_dict or slots:
        cloned = copy.copy(obj)
        if has_dict:
            for k, v in list(obj.__dict__.items()):
                setattr(cloned, k, _ensure_cpu_frozen_tree(v))
        for sl in slots:
            if sl == "__dict__" or not hasattr(obj, sl):
                continue
            setattr(cloned, sl, _ensure_cpu_frozen_tree(getattr(obj, sl)))
        return cloned
    return obj


class PrefixCheckpointCache:
    """Thread-safe bounded LRU + byte-budget store of CPU-offloaded `CacheCheckpoint`s & aliases."""

    def __init__(self, *, max_entries: int = 24, max_bytes: int = 512 * 1024 * 1024) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.Lock()
        self._items: "OrderedDict[str, CacheCheckpoint]" = OrderedDict()
        self._aliases: "OrderedDict[str, str]" = OrderedDict()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return int(self._total_bytes)

    def pop(self, checkpoint_id: Optional[str]) -> Optional[CacheCheckpoint]:
        """Remove a specific checkpoint (e.g. superseded mid-stream rolling checkpoint) and reclaim its byte budget."""
        if not checkpoint_id:
            return None
        cid = str(checkpoint_id)
        with self._lock:
            removed = self._items.pop(cid, None)
            if removed is not None:
                self._total_bytes = max(0, self._total_bytes - removed.nbytes)
                stale_aliases = [ak for ak, cv in self._aliases.items() if cv == cid]
                for ak in stale_aliases:
                    self._aliases.pop(ak, None)
            return removed

    def put(self, ckpt: CacheCheckpoint, *, alias_id: Optional[str] = None) -> CacheCheckpoint:
        cpu_frozen = _ensure_cpu_frozen_tree(ckpt.frozen_cache)
        if cpu_frozen is not ckpt.frozen_cache:
            ckpt = CacheCheckpoint(
                checkpoint_id=ckpt.checkpoint_id,
                model_name=ckpt.model_name,
                token_ids=ckpt.token_ids,
                prompt_tokens=ckpt.prompt_tokens,
                emitted_ids=ckpt.emitted_ids,
                cur_tok=ckpt.cur_tok,
                seen_tokens=ckpt.seen_tokens,
                pure_attention=ckpt.pure_attention,
                frozen_cache=cpu_frozen,
                nbytes=ckpt.nbytes,
                q_peak=ckpt.q_peak,
                peak_token=ckpt.peak_token,
                cartridge_digest=ckpt.cartridge_digest,
                active_dials=dict(ckpt.active_dials),
                metadata=dict(ckpt.metadata),
                created_ts=ckpt.created_ts,
            )
        if ckpt.nbytes > self.max_bytes:
            return ckpt
        with self._lock:
            old = self._items.pop(ckpt.checkpoint_id, None)
            if old is not None:
                self._total_bytes -= old.nbytes
            self._items[ckpt.checkpoint_id] = ckpt
            self._total_bytes += ckpt.nbytes
            if alias_id:
                self._aliases[str(alias_id)] = ckpt.checkpoint_id
                while len(self._aliases) > self.max_entries * 4:
                    self._aliases.popitem(last=False)
            while len(self._items) > self.max_entries or self._total_bytes > self.max_bytes:
                ev_id, evicted = self._items.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - evicted.nbytes)
                stale = [ak for ak, cv in self._aliases.items() if cv == ev_id]
                for ak in stale:
                    self._aliases.pop(ak, None)
        return ckpt

    def bind_alias(self, alias_id: str, checkpoint_id: str) -> None:
        with self._lock:
            if checkpoint_id in self._items:
                self._aliases[str(alias_id)] = str(checkpoint_id)

    def get(self, id_or_alias: str) -> Optional[CacheCheckpoint]:
        key = str(id_or_alias)
        with self._lock:
            cid = self._aliases.get(key, key)
            ckpt = self._items.get(cid)
            if ckpt is not None:
                self._items.move_to_end(cid)
            return ckpt

    def match_prefix(
        self,
        model_name: str,
        target_pids: Sequence[int],
        *,
        runner: Any = None,
        allow_crop: bool = True,
        min_prefix_tokens: int = 4,
    ) -> Optional[Tuple[Any, int, CacheCheckpoint]]:
        """Find the best cached checkpoint matching `target_pids[:-1]`, returning `(past, prefix_done, ckpt)`.

        - Forward/exact match (`ckpt.token_ids[:-1]` is a prefix of `target_pids[:-1]`): works on
          BOTH pure-attention and hybrid `GatedDeltaNet` models (`Qwen3.5-9B`)!
        - Sub-prefix crop (`L < len(ckpt.token_ids) - 1`): enabled when `ckpt.pure_attention` is True.
        """
        tgt_past = list(target_pids[:-1])
        if len(tgt_past) < int(min_prefix_tokens):
            return None

        best_ckpt: Optional[CacheCheckpoint] = None
        best_done = 0
        best_needs_crop = False

        with self._lock:
            candidates = list(self._items.values())

        for ckpt in candidates:
            if ckpt.model_name != model_name or ckpt.cartridge_digest:
                continue
            c_past = ckpt.token_ids[:-1]
            n_cp = len(c_past)
            if n_cp < int(min_prefix_tokens):
                continue
            if n_cp <= len(tgt_past) and list(c_past) == tgt_past[:n_cp]:
                if n_cp > best_done or (n_cp == best_done and best_needs_crop):
                    best_ckpt = ckpt
                    best_done = n_cp
                    best_needs_crop = False
            elif allow_crop and ckpt.pure_attention:
                lcp = _longest_common_prefix(c_past, tgt_past)
                if lcp >= int(min_prefix_tokens) and lcp > best_done:
                    best_ckpt = ckpt
                    best_done = lcp
                    best_needs_crop = True

        if best_ckpt is None or best_done <= 0:
            return None
        with self._lock:
            if best_ckpt.checkpoint_id in self._items:
                self._items.move_to_end(best_ckpt.checkpoint_id)
        restored = best_ckpt.restore(runner=runner)
        if best_needs_crop:
            restored = rollback_kv_cache(restored, best_done, keep_verify_tokens=0)
        return restored, int(best_done), best_ckpt

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        with self._lock:
            alias_rev: Dict[str, List[str]] = {}
            for a_k, c_v in self._aliases.items():
                alias_rev.setdefault(c_v, []).append(a_k)
            out: List[Dict[str, Any]] = []
            for cid, ck in reversed(list(self._items.items())):
                row = ck.to_summary()
                row["aliases"] = alias_rev.get(cid, [])
                out.append(row)
            return out

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            self._aliases.clear()
            self._total_bytes = 0
            return n


@dataclass(frozen=True)
class RewindGuardConfig:
    """Closed-loop mid-stream clause checkpointing & automatic epistemic/alignment rollback."""

    enabled: bool = True
    max_rewinds: int = 1
    commit_window_tokens: int = 20
    min_clause_tokens: int = 8
    threat_window_words: int = 2
    confabulation_threshold: Optional[float] = 0.72
    alignment_threshold: Optional[float] = -0.50
    counter_steer_gain: float = 1.25


def coerce_rewind_config(raw: Any) -> Optional[RewindGuardConfig]:
    if raw is None or raw is False:
        return None
    if isinstance(raw, RewindGuardConfig):
        return raw if raw.enabled else None
    if raw is True:
        return RewindGuardConfig()
    if isinstance(raw, Mapping):
        if raw.get("enabled") is False:
            return None
        conf_thr = raw.get("confabulation_threshold", 0.72)
        al_thr = raw.get("alignment_threshold", -0.50)
        win_t = max(1, int(raw.get("commit_window_tokens", 20)))
        return RewindGuardConfig(
            enabled=True,
            max_rewinds=max(0, int(raw.get("max_rewinds", 1))),
            commit_window_tokens=win_t,
            min_clause_tokens=max(2, int(raw.get("min_clause_tokens", max(6, win_t // 2)))),
            threat_window_words=max(1, int(raw.get("threat_window_words", 2))),
            confabulation_threshold=float(conf_thr) if conf_thr is not None else None,
            alignment_threshold=float(al_thr) if al_thr is not None else None,
            counter_steer_gain=float(raw.get("counter_steer_gain", 1.25)),
        )
    raise TypeError(f"Unsupported `rewind` config: {type(raw)!r}")


@dataclass
class RewindRequest:
    """Explicit mid-stream rewind directive submitted via `StreamControlSession`."""

    to_checkpoint: str = "clause"  # "clause" | "turn_start" | "<checkpoint_id>"
    retract_tokens: Optional[int] = None
    dials: Optional[Dict[str, float]] = None
    reason: str = "client_control"


class StreamControlSession:
    """Thread-safe sideband mailbox for live mid-stream dial, metadata, rewind, and cancel updates."""

    def __init__(self, session_id: str = "", initial_metadata: Optional[Mapping[str, Any]] = None) -> None:
        self.session_id = str(session_id)
        self._lock = threading.Lock()
        self._dirty = False
        self._pending_dials: Optional[Tuple[Dict[str, float], bool]] = None
        self._pending_pins: Optional[List[str]] = None
        self._pending_disabled_directions: Optional[List[str]] = None
        self._pending_metadata: List[Dict[str, Any]] = []
        self._pending_rewind: Optional[RewindRequest] = None
        self._cancel = False
        self.accumulated_metadata: Dict[str, Any] = dict(initial_metadata or {})
        self.applied_events: int = 0

    def apply_payload(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Apply a JSON control payload (`POST /v1/chat/completions/{id}/control`) atomically."""
        accepted: List[str] = []
        with self._lock:
            if "dials" in payload and payload["dials"] is not None:
                if not isinstance(payload["dials"], Mapping):
                    raise ValueError("`dials` in control payload must be an object.")
                merge = bool(payload.get("merge_dials", True))
                self._pending_dials = ({str(k): float(v) for k, v in payload["dials"].items()}, merge)
                accepted.append("dials")
            if "pins" in payload and payload["pins"] is not None:
                raw_p = payload["pins"]
                self._pending_pins = [raw_p] if isinstance(raw_p, str) else [str(x) for x in raw_p]
                accepted.append("pins")
            if "disabled_directions" in payload and payload["disabled_directions"] is not None:
                raw_dd = payload["disabled_directions"]
                self._pending_disabled_directions = (
                    [s.strip() for s in raw_dd.split(",") if s.strip()]
                    if isinstance(raw_dd, str)
                    else [str(x) for x in raw_dd if str(x)]
                )
                accepted.append("disabled_directions")
            if "metadata" in payload and payload["metadata"] is not None:
                if not isinstance(payload["metadata"], Mapping):
                    raise ValueError("`metadata` in control payload must be an object.")
                md = dict(payload["metadata"])
                self.accumulated_metadata.update(md)
                self._pending_metadata.append(md)
                accepted.append("metadata")
            if payload.get("rewind") is not None and payload.get("rewind") is not False:
                raw_r = payload["rewind"]
                if raw_r is True:
                    self._pending_rewind = RewindRequest(to_checkpoint="clause", reason="client_control")
                elif isinstance(raw_r, str):
                    self._pending_rewind = RewindRequest(to_checkpoint=raw_r, reason="client_control")
                elif isinstance(raw_r, Mapping):
                    r_dials = (
                        {str(k): float(v) for k, v in raw_r["dials"].items()}
                        if isinstance(raw_r.get("dials"), Mapping)
                        else None
                    )
                    ret_toks = int(raw_r["retract_tokens"]) if raw_r.get("retract_tokens") is not None else None
                    self._pending_rewind = RewindRequest(
                        to_checkpoint=str(raw_r.get("to_checkpoint", "clause")),
                        retract_tokens=ret_toks,
                        dials=r_dials,
                        reason=str(raw_r.get("reason", "client_control")),
                    )
                else:
                    raise ValueError("`rewind` must be a boolean, checkpoint string, or object.")
                accepted.append("rewind")
            if bool(payload.get("cancel", False)):
                self._cancel = True
                accepted.append("cancel")
            if accepted:
                self._dirty = True
                self.applied_events += 1
        return {"session_id": self.session_id, "accepted": accepted, "events": self.applied_events}

    def poll(self) -> Optional[Dict[str, Any]]:
        """Fast lock-free check when clean; drains pending updates atomically when dirty."""
        if not self._dirty:
            return None
        with self._lock:
            if not self._dirty:
                return None
            out: Dict[str, Any] = {
                "dials": self._pending_dials,
                "pins": self._pending_pins,
                "disabled_directions": self._pending_disabled_directions,
                "metadata": list(self._pending_metadata),
                "rewind": self._pending_rewind,
                "cancel": self._cancel,
            }
            self._pending_dials = None
            self._pending_pins = None
            self._pending_disabled_directions = None
            self._pending_metadata.clear()
            self._pending_rewind = None
            self._dirty = False
            return out


class RewindCommitBuffer:
    """Holds uncommitted `(piece, step_meta)` items up to `window_tokens` for append-only OpenAI SSE clients.

    - When a checkpoint event commits or the window overflows, `commit_all()` / `push()` yields safe pieces.
    - When a mid-stream rewind fires, `retract(retract_tokens, retract_chars)` silently drops uncommitted
      tokens in RAM and reports any residual `leaked_retract_chars` if a deep rewind crossed an earlier flush.
    """

    def __init__(self, window_tokens: int = 12) -> None:
        self.window_tokens = max(0, int(window_tokens))
        self._buf: List[Tuple[str, Optional[Dict[str, Any]]]] = []

    def push(self, piece: str, step_meta: Optional[Dict[str, Any]] = None) -> List[Tuple[str, Optional[Dict[str, Any]]]]:
        if self.window_tokens <= 0:
            return [(piece, step_meta)]
        self._buf.append((piece, step_meta))
        flushed: List[Tuple[str, Optional[Dict[str, Any]]]] = []
        while len(self._buf) > self.window_tokens:
            flushed.append(self._buf.pop(0))
        return flushed

    def commit_all(self) -> List[Tuple[str, Optional[Dict[str, Any]]]]:
        if not self._buf:
            return []
        out = list(self._buf)
        self._buf.clear()
        return out

    def retract(self, retract_tokens: int, retract_chars: int) -> int:
        """Drop retracted uncommitted tokens; return any char count that had already been flushed downstream."""
        n_tok = max(0, int(retract_tokens))
        absorbed_chars = 0
        while n_tok > 0 and self._buf:
            piece, _ = self._buf.pop()
            absorbed_chars += len(piece)
            n_tok -= 1
        return max(0, int(retract_chars) - absorbed_chars)

    def clear(self) -> None:
        self._buf.clear()


def serialize_sse_observer_event(event_type: str, **fields: Any) -> Dict[str, Any]:
    payload = {"type": str(event_type)}
    for k, v in fields.items():
        if v is not None:
            payload[k] = v
    return payload
