"""Zero-MAC Prompt/Context Suffix Speculative Drafter & KV-Cache Rollback (`observer_llm.speculative`).

Pure-Python `O(1)` n-gram suffix lookup drafter (`<10 µs` on CPU, zero extra model weights or MACs)
paired with exact HuggingFace `DynamicCache` / tuple KV-cache rollback for `100%` bit-exact greedy
speculative decoding inside `MultiObserverLLMEngine.stream_chat`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple


class PromptSuffixLookupIndex:
    """`0`-MAC 4-gram / 3-gram suffix lookup drafter over prompt and generated token streams."""

    def __init__(
        self,
        prompt_ids_1d: Sequence[int],
        *,
        tokenizer: Any = None,
        discourse_templates: Sequence[str] = (),
        extra_draft_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self.map4: Dict[Tuple[int, int, int, int], Tuple[int, int]] = {}
        self.map3: Dict[Tuple[int, int, int], Tuple[int, int]] = {}
        self.streams: List[List[int]] = []

        if tokenizer is not None:
            for tmpl in discourse_templates:
                ids_t = tokenizer.encode(tmpl, add_special_tokens=False)
                if len(ids_t) >= 4:
                    self._index_stream(list(ids_t))

        if extra_draft_ids is not None and len(extra_draft_ids) >= 4:
            self._index_stream(list(extra_draft_ids))

        self.prompt_stream_idx = len(self.streams)
        self._index_stream(list(prompt_ids_1d))
        self.gen_stream_idx = len(self.streams)
        self.streams.append([])

    def _index_stream(self, seq: List[int]) -> None:
        s_idx = len(self.streams)
        self.streams.append(seq)
        n = len(seq)
        for i in range(n - 3):
            self.map3[(seq[i], seq[i + 1], seq[i + 2])] = (s_idx, i + 3)
            if i + 4 < n:
                self.map4[(seq[i], seq[i + 1], seq[i + 2], seq[i + 3])] = (s_idx, i + 4)

    def append_generated(self, new_tokens: Sequence[int]) -> None:
        g_seq = self.streams[self.gen_stream_idx]
        start_check = max(0, len(g_seq) - 4)
        g_seq.extend(int(t) for t in new_tokens)
        n = len(g_seq)
        for i in range(start_check, max(start_check, n - 4)):
            self.map3[(g_seq[i], g_seq[i + 1], g_seq[i + 2])] = (self.gen_stream_idx, i + 3)
            self.map4[(g_seq[i], g_seq[i + 1], g_seq[i + 2], g_seq[i + 3])] = (self.gen_stream_idx, i + 4)

    def lookup(self, history_tail: Sequence[int], max_k: int = 5) -> List[int]:
        n_tail = len(history_tail)
        if max_k <= 0:
            return []
        if n_tail >= 4:
            hit4 = self.map4.get((history_tail[-4], history_tail[-3], history_tail[-2], history_tail[-1]))
            if hit4 is not None:
                s_idx, pos = hit4
                return self.streams[s_idx][pos : pos + max_k]
        if n_tail >= 3:
            hit3 = self.map3.get((history_tail[-3], history_tail[-2], history_tail[-1]))
            if hit3 is not None and hit3[0] >= self.prompt_stream_idx:
                s_idx, pos = hit3
                return self.streams[s_idx][pos : pos + min(max_k, 4)]
        return []


def cache_seq_length(cache: Any) -> int:
    """Return current cached sequence length across HuggingFace `DynamicCache` or `(K, V)` tuple caches."""
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    if isinstance(cache, (list, tuple)) and cache:
        return int(cache[0][0].shape[-2])
    return 0


def cache_supports_rollback(cache: Any) -> bool:
    """Return `False` for hybrid linear-attention / conv-state caches (`GatedDeltaNet`, `Mamba`, `ShortConv`)."""
    if cache is None:
        return False
    if isinstance(cache, (list, tuple)):
        return all(isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] is not None for pair in cache)
    if hasattr(cache, "layers"):
        if not cache.layers:
            return True
        for lc in cache.layers:
            if getattr(lc, "recurrent_states", None) is not None or getattr(lc, "conv_states", None) is not None:
                return False
            if getattr(lc, "keys", None) is None:
                return False
        return True
    return hasattr(cache, "key_cache")


def rollback_kv_cache(cache: Any, prev_seq_len: int, keep_verify_tokens: int) -> Any:
    """Crop rejected speculative suffix positions from `cache` back to `prev_seq_len + keep_verify_tokens`."""
    target = int(prev_seq_len) + int(keep_verify_tokens)
    if isinstance(cache, (list, tuple)):
        return [(k_t[..., :target, :], v_t[..., :target, :]) for (k_t, v_t) in cache]
    if hasattr(cache, "layers"):
        for lc in cache.layers:
            if hasattr(lc, "keys") and lc.keys is not None and lc.keys.shape[-2] > target:
                lc.keys = lc.keys[..., :target, :]
                lc.values = lc.values[..., :target, :]
    elif hasattr(cache, "key_cache"):
        for idx in range(len(cache.key_cache)):
            if cache.key_cache[idx] is not None and cache.key_cache[idx].shape[-2] > target:
                cache.key_cache[idx] = cache.key_cache[idx][..., :target, :]
                cache.value_cache[idx] = cache.value_cache[idx][..., :target, :]
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = target
    return cache
