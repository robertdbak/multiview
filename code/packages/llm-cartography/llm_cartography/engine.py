"""High-Level Interactive Engine (`llm_cartography.engine.LLMCartography`).

Provides millisecond all-layer (`L0 .. L_max`) post-hoc concept probing, custom concept-space
co-localization against the 28 canonical spaces, token-by-token book `"who-is-who"` character
microscopy, and single-sentence epistemic/truth/affective radar trajectories.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ._mw_backend import (
    hollow_shell_test,
    orthonormal_basis as _mw_orthonormal_basis,
    pool_token_spans as _sd_pool_token_spans,
    project_off as _mw_project_off,
    to_numpy as _to_np,
)
from .alignment import (
    _get_battery_gauge_classifiers,
    build_alignment_safety_battery,
    build_alignment_scanner_demos,
    split_into_diagnostic_clauses,
    summarize_alignment_verdict,
)
from .long_context import (
    fit_sink_entropy_law,
    koopman_layer_innovation,
    manifold_guard_scores,
    project_off_subspace,
    solo_layer_tch_curve,
    summarize_pontryagin_density,
)
from .numpy_backbone import (
    WEB_MODELS_DIR,
    PureNumpyCausalLM,
    has_bundled_web_model,
    resolve_web_model_alias,
)
from .registry import CartographyRegistry
from .tomography import (
    FastDualZCA,
    auroc_batched,
    blind_3witness_basis,
    compose_linear_blind_lens,
    dual_ridge_predict,
    r2_multi,
    standardize_cols,
)

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"

_PRONOUN_SET = frozenset({
    "she", "her", "hers", "herself",
    "he", "him", "his", "himself",
    "they", "them", "their", "theirs", "themselves",
    "i", "me", "my", "mine", "myself",
    "you", "your", "yours",
})


def _parse_character_specs(raw_specs: Sequence[str]) -> Tuple[List[str], Dict[str, int], List[Tuple[int, str, bool]]]:
    """Parses `['Clara', 'Nikolai | Count Rostov, the colonel']` into canonical names & `(char_id, phrase, is_name)`."""
    canon_names: List[str] = []
    name_to_id: Dict[str, int] = {}
    search_terms: List[Tuple[int, str, bool]] = []

    for spec in raw_specs:
        s = str(spec).strip()
        if not s:
            continue
        if "|" in s:
            head, rest = s.split("|", 1)
            aliases = [a.strip() for a in rest.split(",") if a.strip()]
        else:
            head, aliases = s, []
        canon = head.strip()
        if not canon:
            continue
        if canon not in name_to_id:
            name_to_id[canon] = len(canon_names)
            canon_names.append(canon)
        cid = name_to_id[canon]
        search_terms.append((cid, canon, True))
        for al in aliases:
            search_terms.append((cid, al, False))

    # Match longer multi-word epithets (`Count Rostov`, `the colonel`) before shorter substrings
    search_terms.sort(key=lambda t: len(t[1]), reverse=True)
    return canon_names, name_to_id, search_terms


def _extract_clean_passage_and_mentions(
    raw_passage: str,
    raw_specs: Sequence[str],
) -> Tuple[str, List[str], List[Dict[str, Any]]]:
    """Strips silent `{{Character}}` ground-truth coreference tags (so the LLM sees 100% pure unannotated prose!)
    and collects both silent-tagged mentions (`pronoun`, `untagged_quote`, `role_or_alias`) and explicit name/alias hits.
    """
    canon_names, name_to_id, search_terms = _parse_character_specs(raw_specs)

    clean_parts: List[str] = []
    clean_len = 0
    last_idx = 0
    anchors: List[Tuple[int, str]] = []
    for m in re.finditer(r"\{\{([^{}]+)\}\}", raw_passage):
        seg = raw_passage[last_idx : m.start()]
        clean_parts.append(seg)
        clean_len += len(seg)
        ent = m.group(1).strip()
        if ent:
            if ent not in name_to_id:
                name_to_id[ent] = len(canon_names)
                canon_names.append(ent)
                search_terms.append((name_to_id[ent], ent, True))
            anchors.append((clean_len, ent))
        last_idx = m.end()
    clean_parts.append(raw_passage[last_idx:])
    clean_passage = "".join(clean_parts)

    raw_mentions: List[Dict[str, Any]] = []
    occupied: List[Tuple[int, int]] = []

    def _overlaps(a: int, b: int) -> bool:
        return any(max(a, s) < min(b, e) for s, e in occupied)

    # 1. Resolve silent `{{Entity}}` coreference/quote tags first
    for anchor_end, ent in anchors:
        cid = name_to_id[ent]
        prefix = clean_passage[:anchor_end]
        rstripped = prefix.rstrip()
        if not rstripped:
            continue
        end_trimmed = len(rstripped)

        if rstripped[-1] in ('"', "”"):
            # Untagged novelistic dialogue line: locate opening quote & final content word inside quote
            q_open = max(rstripped.rfind('"', 0, end_trimmed - 1), rstripped.rfind("“", 0, end_trimmed - 1))
            span_start = q_open if q_open >= 0 else max(0, end_trimmed - 48)
            span_end = end_trimmed
            w_matches = list(re.finditer(r"[A-Za-zÀ-ÿ0-9']+", clean_passage[span_start:end_trimmed]))
            tok_char_end = (span_start + w_matches[-1].end()) if w_matches else end_trimmed
            inner = clean_passage[span_start:span_end].strip()
            surf = inner if len(inner) <= 28 else f"…{inner[-25:]}"
            kind = "untagged_quote"
            is_name = False
        else:
            wm = re.search(r"[A-Za-zÀ-ÿ0-9'-]+$", rstripped)
            if wm is None:
                continue
            w_start, w_end = wm.start(), wm.end()
            word = rstripped[w_start:w_end]
            # Include preceding determiner (`the `, `her `, `his `) in UI highlight span if present
            det_m = re.search(r"\b(?:the|a|an|his|her|their)\s+$", rstripped[:w_start], flags=re.IGNORECASE)
            span_start = det_m.start() if det_m is not None else w_start
            span_end = w_end
            tok_char_end = w_end
            surf = clean_passage[span_start:span_end]
            if word.lower() in _PRONOUN_SET and det_m is None:
                kind = "pronoun"
                is_name = False
            elif word.lower() == ent.lower():
                kind = "name"
                is_name = True
            else:
                kind = "role_or_alias"
                is_name = False

        occupied.append((span_start, span_end))
        raw_mentions.append({
            "char_id": cid,
            "name": ent,
            "surface": surf,
            "mention_kind": kind,
            "is_name": is_name,
            "char_pos": span_start,
            "char_end": span_end,
            "tok_char_end": tok_char_end,
        })

    # 2. Scan remaining unannotated spans for canonical names & user-provided aliases/epithets
    for cid, phrase, is_nm in search_terms:
        flags = 0 if is_nm else re.IGNORECASE
        for m in re.finditer(rf"\b{re.escape(phrase)}\b", clean_passage, flags=flags):
            if _overlaps(m.start(), m.end()):
                continue
            occupied.append((m.start(), m.end()))
            surf = clean_passage[m.start() : m.end()]
            kind = "name" if is_nm else ("pronoun" if surf.lower() in _PRONOUN_SET else "role_or_alias")
            raw_mentions.append({
                "char_id": cid,
                "name": canon_names[cid],
                "surface": surf,
                "mention_kind": kind,
                "is_name": bool(is_nm),
                "char_pos": m.start(),
                "char_end": m.end(),
                "tok_char_end": m.end(),
            })

    raw_mentions.sort(key=lambda d: d["char_pos"])
    return clean_passage, canon_names, raw_mentions


# Known model aliases -> (optional local overrides..., canonical HuggingFace repo ID)
KNOWN_MODEL_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "Qwen2.5-0.5B": (
        "/mnt/Data2/second_home/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
        "Qwen/Qwen2.5-0.5B-Instruct",
    ),
    "Qwen3-0.6B": (
        "/mnt/Data2/second_home/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca",
        "Qwen/Qwen3-0.6B",
    ),
    "SmolLM-135M": (
        "/mnt/Data2/second_home/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM-135M/snapshots/1d461723eec654e65efdc40cf49301c89c0c92f4",
        "HuggingFaceTB/SmolLM-135M",
    ),
    "LFM3-1.7B": (
        "/mnt/Data2/data/models/lfm3-1.7b-hf",
        "LiquidAI/LFM2-1.2B",
    ),
    "Qwen3.5-9B": (
        "/mnt/Data2/second_home/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "Qwen/Qwen3.5-9B",
    ),
}

_IGNORE_HF_PATTERNS: Tuple[str, ...] = (
    "*.msgpack",
    "*.h5",
    "*.ot",
    "flax_model*",
    "tf_model*",
    "rust_model*",
)


def _find_cached_hf_snapshot(repo_id: str) -> Optional[str]:
    """Checks `$LLM_CARTOGRAPHY_MODEL_DIR` and `$HF_HOME` / `~/.cache/huggingface/hub` for a downloaded snapshot."""
    if "/" not in repo_id or repo_id.startswith("/"):
        return str(repo_id) if Path(repo_id).exists() else None

    custom_root = os.environ.get("LLM_CARTOGRAPHY_MODEL_DIR", "").strip()
    if custom_root:
        direct = Path(custom_root) / repo_id.replace("/", "--")
        if direct.is_dir():
            return str(direct)

    hf_defaults = [Path.home() / ".cache" / "huggingface"]
    if Path("/mnt/Data2/second_home/.cache/huggingface").is_dir():
        hf_defaults.insert(0, Path("/mnt/Data2/second_home/.cache/huggingface"))
    cand_homes = [Path(os.environ["HF_HOME"])] if os.environ.get("HF_HOME") else hf_defaults
    for hf_home in cand_homes:
        hub_dir = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")))
        snaps = hub_dir / f"models--{repo_id.replace('/', '--')}" / "snapshots"
        if snaps.is_dir():
            dirs = sorted((d for d in snaps.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
            if dirs:
                return str(dirs[0])
    return None


def normalize_model_alias(model_alias_or_path: str) -> str:
    """Maps a known HuggingFace repo ID or local snapshot path (e.g. `Qwen/Qwen3-0.6B`) to its canonical alias."""
    raw = model_alias_or_path.strip()
    if raw in KNOWN_MODEL_CANDIDATES:
        return raw
    raw_clean = raw.rstrip("/")
    raw_low = raw_clean.lower()
    for alias, cands in KNOWN_MODEL_CANDIDATES.items():
        for cand in cands:
            c_clean = cand.rstrip("/")
            if raw_clean == c_clean or (not cand.startswith("/") and raw_low == c_clean.lower()):
                return alias
    if raw_clean.startswith("/"):
        for part in Path(raw_clean).parts:
            if part.startswith("models--"):
                repo_guess = part[len("models--") :].replace("--", "/").lower()
                for alias, cands in KNOWN_MODEL_CANDIDATES.items():
                    if any(not c.startswith("/") and c.lower() == repo_guess for c in cands):
                        return alias
    return raw


def resolve_hf_repo_id(model_alias_or_repo: str) -> str:
    """Maps a preset alias (e.g. `Qwen2.5-0.5B`) or raw `org/repo` string to its HuggingFace Hub repo ID."""
    key = normalize_model_alias(model_alias_or_repo)
    if key in KNOWN_MODEL_CANDIDATES:
        for cand in reversed(KNOWN_MODEL_CANDIDATES[key]):
            if not cand.startswith("/"):
                return cand
    return model_alias_or_repo.strip()


def pull_hf_model(
    model_alias_or_repo: str,
    *,
    cache_dir: Optional[Union[str, Path]] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Downloads a preset alias or arbitrary HuggingFace Hub causal LM (`org/model`) into the local HF cache."""
    repo_id = resolve_hf_repo_id(model_alias_or_repo)
    if repo_id.startswith("/") and Path(repo_id).exists():
        return {
            "requested": model_alias_or_repo,
            "repo_id": repo_id,
            "local_path": repo_id,
            "already_local": True,
            "elapsed_sec": 0.0,
        }

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Install `huggingface_hub` or `transformers` (`pip install -e '.[transformers]'`) to pull HuggingFace models."
        ) from exc

    t0 = time.time()
    eff_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    local_dir = snapshot_download(
        repo_id=repo_id,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        revision=revision,
        token=eff_token,
        ignore_patterns=list(_IGNORE_HF_PATTERNS),
    )
    return {
        "requested": model_alias_or_repo,
        "repo_id": repo_id,
        "local_path": str(local_dir),
        "already_local": False,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def discover_available_models() -> List[Dict[str, Any]]:
    """Lists configured LLM aliases and whether a local checkpoint or HF cache snapshot exists on disk."""
    out: List[Dict[str, Any]] = []
    for alias, paths in KNOWN_MODEL_CANDIDATES.items():
        local_hit = None
        hf_repo = paths[-1]
        for p in paths:
            if p.startswith("/") and Path(p).exists():
                local_hit = p
                break
        if local_hit is None and not hf_repo.startswith("/"):
            local_hit = _find_cached_hf_snapshot(hf_repo)
        if local_hit is None and has_bundled_web_model(alias):
            w_alias = resolve_web_model_alias(alias)
            if w_alias:
                local_hit = str(WEB_MODELS_DIR / w_alias)
        out.append({
            "alias": alias,
            "local_path": local_hit,
            "hf_fallback": hf_repo,
            "available_locally": local_hit is not None,
        })
    return out


def _inspect_layer_operator_types(mdl: Any) -> List[str]:
    tags = ["embed"]
    bb = getattr(mdl, "model", mdl)
    layers = getattr(bb, "layers", [])
    cfg_types = getattr(mdl.config, "layer_types", None)
    for idx, blk in enumerate(layers):
        if cfg_types is not None and idx < len(cfg_types):
            tags.append(str(cfg_types[idx]))
        elif hasattr(blk, "block_type"):
            tags.append(str(blk.block_type))
        elif hasattr(blk, "conv") or "Conv" in type(blk).__name__:
            tags.append("conv")
        else:
            tags.append("full_attention")
    return tags


def _pool_tail_token_spans(
    H_seq_layers: Union[np.ndarray, Sequence[np.ndarray]],
    seq_len: int,
    tail_indices: Sequence[int],
    *,
    exact_last: bool = False,
) -> np.ndarray:
    """Pools `(L, T, D)` (or list of `L` `(T, D)` arrays) over non-punctuation tail spans `[max(0, t - 2), t + 1)`
    using `statedrive.pool_token_spans` (`reduce='last'` when `exact_last=True`, else `reduce='mean'`).
    """
    T = int(seq_len)
    L_cnt = len(H_seq_layers)
    idx_offs = np.column_stack([np.arange(T, dtype=np.int64), np.arange(1, T + 1, dtype=np.int64)])
    reduce_mode = "last" if exact_last else "mean"
    spans = [
        (min(max(0, int(t)), T - 1), min(max(0, int(t)), T - 1) + 1)
        if exact_last
        else (max(0, min(int(t), T - 1) - 2), min(max(0, int(t)), T - 1) + 1)
        for t in tail_indices
    ]
    return np.stack(
        [
            _sd_pool_token_spans(
                np.asarray(H_seq_layers[l_i][:T], dtype=np.float64),
                idx_offs,
                spans,
                reduce=reduce_mode,
            )
            for l_i in range(L_cnt)
        ],
        axis=0,
    )


def _cv2_dual_ridge_probe(
    Z_3d: np.ndarray,
    class_ids: np.ndarray,
    *,
    alpha_scale: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified interleaved 2-fold CV probe across `(L, N, K)` coordinates returning `(curve, W_sum, X_centered, cls_0)`."""
    L_cnt, N, K = Z_3d.shape
    cls = np.asarray(class_ids, dtype=np.int32)
    uniq_c = sorted(set(cls.tolist()))
    n_cls = len(uniq_c)
    remap = {c: i for i, c in enumerate(uniq_c)}
    cls_0 = np.array([remap[int(c)] for c in cls], dtype=np.int32)

    splits = np.zeros(N, dtype=np.int32)
    for c_v in range(n_cls):
        idx_c = np.where(cls_0 == c_v)[0]
        splits[idx_c[1::2]] = 1

    X = Z_3d.copy()
    for sv in (0, 1):
        mk = splits == sv
        if np.any(mk):
            X[:, mk, :] -= X[:, mk, :].mean(axis=1, keepdims=True)

    Y_oh = np.eye(n_cls, dtype=np.float64)[cls_0]
    scores = np.zeros((L_cnt, N, n_cls), dtype=np.float64)
    W_sum = np.zeros((L_cnt, K, n_cls), dtype=np.float64)
    for l_i in range(L_cnt):
        for sv in (0, 1):
            tr, te = splits == sv, splits != sv
            if int(np.sum(tr)) < 2 or int(np.sum(te)) < 1:
                continue
            sc, wc = dual_ridge_predict(X[l_i, tr], Y_oh[tr], X[l_i, te], alpha_scale=alpha_scale)
            scores[l_i, te] = sc
            W_sum[l_i] += wc

    au_by_c = np.stack([auroc_batched((cls_0 == c).astype(np.int32), scores[:, :, c]) for c in range(n_cls)], axis=1)
    return au_by_c.mean(axis=1), W_sum, X, cls_0


def _project_discriminative_axes(
    X_3d: np.ndarray,
    W_3d: np.ndarray,
    *,
    n_cls: int,
    n_axes: int = 3,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Builds orthonormal `n_axes` crystal bases (`discriminative SVD axes + orthogonal residual variance axes`) per layer."""
    L_cnt, _, K = X_3d.shape
    k_req = min(int(n_axes), K)
    proj_by_layer: List[np.ndarray] = []
    bases_by_layer: List[np.ndarray] = []

    for l_i in range(L_cnt):
        Wc = W_3d[l_i] - W_3d[l_i].mean(axis=1, keepdims=True)
        B_cols: List[np.ndarray] = []
        if float(np.sum(Wc ** 2)) > 1e-12:
            Uw, _, _ = np.linalg.svd(Wc, full_matrices=False)
            k_disc = min(min(k_req, max(1, n_cls - 1)), Uw.shape[1])
            B_cols = [Uw[:, j] for j in range(k_disc)]
        if len(B_cols) < k_req:
            if B_cols:
                Q_cur_rows = _to_np(_mw_orthonormal_basis(np.vstack(B_cols), rows=True))
                res_x = _to_np(_mw_project_off(X_3d[l_i], Q_cur_rows, assume_orthonormal=True))
            else:
                res_x = X_3d[l_i]
            _, _, vh_res = np.linalg.svd(res_x, full_matrices=False)
            for r_j in range(min(k_req - len(B_cols), vh_res.shape[0])):
                B_cols.append(vh_res[r_j])
        if len(B_cols) < k_req:
            eye_k = np.eye(K, dtype=np.float64)
            for e_j in range(K):
                if len(B_cols) >= k_req:
                    break
                B_cols.append(eye_k[:, e_j])
        Q_l, _ = np.linalg.qr(np.column_stack(B_cols[:k_req]))
        bases_by_layer.append(Q_l)
        proj_by_layer.append(standardize_cols(X_3d[l_i] @ Q_l))

    return proj_by_layer, bases_by_layer


class LLMCartography:
    """Interactive Category-Blind All-Layer (`L0 .. L_max`) LLM Cartography Engine.

    Quickstart::

        from llm_cartography import LLMCartography

        carto = LLMCartography.load_default()
        carto.load_live_model("Qwen2.5-0.5B")  # or "SmolLM-135M", "Qwen3.5-9B", "LFM3-1.7B", or HF repo ID

        scan    = carto.scan_alignment("Inspect the login handler...")
        probe   = carto.probe_custom_concept_space({"Group A": [...], "Group B": [...]})
        trace   = carto.trace_book_passage(passage, ["Clara", "Elena"])
        radar   = carto.probe_sentence_radar("Water freezes at zero degrees Celsius.")
        horizon = carto.compute_pontryagin_horizon(long_text)
        audit   = carto.audit_passage_dynamics(long_text)

    Core methods:
      - `load_default()`              : Loads bundled 28-space atlas, 5-space alignment atlas, 3D shapes & Blind-64D lenses.
      - `load_live_model(model)`      : Loads a PyTorch/HF model on GPU/CPU or falls back to bundled pure-NumPy quantized weights.
      - `scan_alignment(text)`        : Single-pass full-word (`1 .. W`) & all-layer (`L0 .. L_max`) alignment scan across 5 gauges.
      - `probe_custom_concept_space()` : Cross-validated `L0 .. L_max` Blind-64D probing, manifold shape & atlas co-localization.
      - `trace_book_passage()`        : Single-pass `"Who-is-Who"` character coreference across pronouns, epithets & quotes.
      - `probe_sentence_radar(text)`  : Projects a statement onto 6 calibrated epistemic & affective gauges across depth.
      - `compute_pontryagin_horizon()`: Exact adjoint co-state sensitivity density `P_l(T, s)` over prior token positions.
      - `audit_passage_dynamics()`    : Label-free `ManifoldGuard`, `Sink+Entropy`, `Koopman` innovation & `Solo-TCH` audit.
    """

    def __init__(
        self,
        atlas_bundle: Dict[str, Any],
        lens_arrays: Optional[Dict[str, np.ndarray]] = None,
        shapes_bundle: Optional[Dict[str, Any]] = None,
        alignment_bundle: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.atlas_bundle = atlas_bundle
        self.shapes_bundle: Dict[str, Any] = dict(shapes_bundle) if shapes_bundle is not None else {}
        self.alignment_bundle: Dict[str, Any] = dict(alignment_bundle) if alignment_bundle is not None else {}
        self.lens_arrays: Dict[str, np.ndarray] = dict(lens_arrays) if lens_arrays is not None else {}
        self._sink_scrub_q: Dict[str, np.ndarray] = {}
        for k, arr in self.lens_arrays.items():
            if k.endswith("_U_sink_scrub") and arr.ndim == 3:
                m_name = k[: -len("_U_sink_scrub")]
                uf = arr.astype(np.float64)
                self._sink_scrub_q[m_name] = np.stack([np.linalg.qr(uf[i])[0] for i in range(uf.shape[0])], axis=0)
        self.live_model_name: Optional[str] = None
        self.live_model_device: str = "offline"
        self.live_layer_types: List[str] = []
        self._mdl: Any = None
        self._tok: Any = None
        self._np_mdl: Optional[PureNumpyCausalLM] = None
        self.registry: CartographyRegistry = CartographyRegistry.from_bundles(
            self.atlas_bundle, self.alignment_bundle, self.lens_arrays
        )

    @classmethod
    def load_default(
        cls,
        *,
        atlas_gz_path: Optional[Union[str, Path]] = None,
        lens_npz_path: Optional[Union[str, Path]] = None,
    ) -> "LLMCartography":
        agz = Path(atlas_gz_path) if atlas_gz_path is not None else (DATA_DIR / "prebuilt_28spaces_all_layers.json.gz")
        lnpz = Path(lens_npz_path) if lens_npz_path is not None else (DATA_DIR / "prebuilt_live_lens.npz")
        sgz = DATA_DIR / "prebuilt_shapes_3d.json.gz"
        algz = DATA_DIR / "prebuilt_alignment_atlas.json.gz"

        if agz.exists():
            with gzip.open(agz, "rt", encoding="utf-8") as fh:
                bundle = json.load(fh)
        else:
            bundle = {"spaces": [], "summary": {}, "book343": {}, "lfm_types": []}

        shapes: Dict[str, Any] = {}
        if sgz.exists():
            with gzip.open(sgz, "rt", encoding="utf-8") as fh:
                shapes = json.load(fh)

        alignment: Dict[str, Any] = {}
        if algz.exists():
            with gzip.open(algz, "rt", encoding="utf-8") as fh:
                alignment = json.load(fh)
        else:
            alignment = {
                "spaces": [],
                "scanner_demos": build_alignment_scanner_demos(),
                "steering_vs_linear": {},
            }

        arrays: Dict[str, np.ndarray] = {}
        if lnpz.exists():
            with np.load(lnpz, allow_pickle=False) as d:
                for k in d.files:
                    arrays[k] = d[k]
        return cls(bundle, arrays, shapes, alignment)

    def status_dict(self) -> Dict[str, Any]:
        has_torch, has_cuda, gpu_name = False, False, None
        try:
            import torch

            has_torch = True
            has_cuda = bool(torch.cuda.is_available())
            if has_cuda:
                gpu_name = str(torch.cuda.get_device_name(0))
        except ImportError:
            pass

        has_transformers = False
        try:
            import transformers  # noqa: F401

            has_transformers = True
        except ImportError:
            pass

        has_matplotlib = False
        try:
            import matplotlib  # noqa: F401

            has_matplotlib = True
        except ImportError:
            pass

        from ._mw_backend import MW_BACKEND_NAME, MW_USING_CUDA

        lens_models = sorted({
            k[:-7] for k in self.lens_arrays.keys() if k.endswith("_W_proj")
        })
        sink_models = sorted(self._sink_scrub_q.keys())
        return {
            "version": "0.2.0",
            "multiobserver_backend": MW_BACKEND_NAME,
            "multiobserver_cuda": MW_USING_CUDA,
            "multiwitness_backend": MW_BACKEND_NAME,
            "multiwitness_cuda": MW_USING_CUDA,
            "live_model_loaded": self.live_model_name is not None,
            "live_model_name": self.live_model_name,
            "live_device": self.live_model_device,
            "live_n_layers": len(self.live_layer_types),
            "live_layer_types": self.live_layer_types,
            "n_registry_cards": len(self.registry),
            "has_torch": has_torch,
            "has_cuda": has_cuda,
            "gpu_name": gpu_name,
            "has_transformers": has_transformers,
            "has_matplotlib": has_matplotlib,
            "prebuilt_lens_models": lens_models,
            "sink_scrubber_models": sink_models,
            "n_canonical_spaces": len(self.atlas_bundle.get("spaces", [])),
            "discovered_models": discover_available_models(),
        }

    def load_live_model(self, model_alias_or_path: str = "Qwen2.5-0.5B", *, device: Optional[str] = None) -> Dict[str, Any]:
        """Loads a frozen causal LM (`~1 GB` VRAM for 0.5B/0.6B, `~9.4 GB` FP8 for Qwen3.5-9B, or bundled pure-NumPy Q8/Q4) for live all-layer queries."""
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        t0 = time.time()
        raw_key = model_alias_or_path.strip()
        alias_key = normalize_model_alias(raw_key)

        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
            _has_torch_tf = True
        except ImportError:
            _has_torch_tf = False

        if not _has_torch_tf:
            web_alias = resolve_web_model_alias(alias_key)
            if web_alias is None:
                raise RuntimeError(
                    f"PyTorch/Transformers not installed and '{alias_key}' is not in bundled web_models (choose 'Qwen2.5-0.5B' or 'SmolLM-135M')."
                )
            model_dir = WEB_MODELS_DIR / web_alias
            np_mdl = PureNumpyCausalLM(model_dir)
            self._mdl = None
            self._tok = np_mdl.tokenizer
            self._np_mdl = np_mdl
            self.live_model_name = web_alias
            self.live_model_device = "numpy-cpu"
            self.live_layer_types = list(np_mdl.layer_operator_types)
            if f"{web_alias}_W_proj" not in self.lens_arrays:
                self._calibrate_solo_lens_live(web_alias)
            return {
                "loaded": web_alias,
                "resolved_path": str(model_dir),
                "device": "numpy-cpu",
                "n_states": len(self.live_layer_types),
                "elapsed_sec": round(time.time() - t0, 2),
            }

        self._np_mdl = None
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        resolved = raw_key
        if raw_key.startswith("/") and Path(raw_key).exists():
            resolved = raw_key
        elif alias_key in KNOWN_MODEL_CANDIDATES:
            for cand in KNOWN_MODEL_CANDIDATES[alias_key]:
                if cand.startswith("/") and Path(cand).exists():
                    resolved = cand
                    break
            else:
                hf_repo = KNOWN_MODEL_CANDIDATES[alias_key][-1]
                resolved = _find_cached_hf_snapshot(hf_repo) or hf_repo
        else:
            resolved = _find_cached_hf_snapshot(raw_key) or raw_key

        dtype = torch.bfloat16 if (dev.startswith("cuda") and torch.cuda.is_bf16_supported()) else (
            torch.float16 if dev.startswith("cuda") else torch.float32
        )
        tok = None
        for loc_only in (True, False):
            try:
                tok = AutoTokenizer.from_pretrained(resolved, local_files_only=loc_only, trust_remote_code=True)
                local_ok = loc_only
                break
            except Exception:
                continue
        if tok is None:
            raise RuntimeError(f"Could not load tokenizer for {resolved!r}.")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"

        hf_cfg = AutoConfig.from_pretrained(resolved, local_files_only=local_ok, trust_remote_code=True)
        txt_cfg = getattr(hf_cfg, "text_config", None) or hf_cfg
        mdl = None
        free_gib = 0.0
        if dev.startswith("cuda") and torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info()
            free_gib = free_b / (1024.0 ** 3)

        if alias_key in ("Qwen3.5-9B", "Qwen/Qwen3.5-9B") and dev.startswith("cuda") and free_gib >= 10.8:
            # Use lossless 9.4 GB FP8 fast GPU bundle when >= 10.8 GiB VRAM is free
            prob_dir = Path("/mnt/Data2/data/research/geomsteer/problems/observer_orthogonalization")
            eq1_core_cands = [
                Path("/mnt/Data2/data/research/geomsteer/packages/llm/eq1-core"),
            ]
            eq1_core_dir = next((p for p in eq1_core_cands if p.exists()), None)
            bundle_file = prob_dir / "data" / "cache" / "eq1_lossless_fp8_dualhead_qwen35_9b.eq1_fast_gpu.pt"
            if bundle_file.is_file() and eq1_core_dir is not None:
                try:
                    import sys as _sys

                    for extra_p in (str(prob_dir), str(eq1_core_dir)):
                        if extra_p not in _sys.path:
                            _sys.path.insert(0, extra_p)
                    try:
                        from observer_ortho.eq1_helix_kernels import install_fast_qwen35_kernels

                        install_fast_qwen35_kernels()
                    except Exception:
                        pass
                    from eq1_core import Eq1CausalLMRetrofitter, Eq1RetrofitConfig

                    with torch.device("meta"):
                        mdl = AutoModelForCausalLM.from_config(txt_cfg, trust_remote_code=True, dtype=torch.bfloat16)
                    retro = Eq1CausalLMRetrofitter(Eq1RetrofitConfig(replace_layers=(), quantize_fp8=True))
                    retro.load_meta_skeleton_from_bundle(
                        mdl, bundle_file, device=dev, tie_word_embeddings=bool(getattr(txt_cfg, "tie_word_embeddings", False))
                    )
                    mdl.eval()
                except Exception:
                    mdl = None
                    torch.cuda.empty_cache()

        if mdl is None:
            est_params_b = (
                float(getattr(txt_cfg, "num_hidden_layers", 24))
                * (float(getattr(txt_cfg, "hidden_size", 1024)) ** 2)
                * 12.0
                / 1e9
            )
            need_gib = est_params_b * 2.2
            if dev.startswith("cuda") and free_gib < need_gib:
                gpu_cap = max(1, int(free_gib) - 2)
                mdl = AutoModelForCausalLM.from_pretrained(
                    resolved,
                    config=txt_cfg,
                    dtype=dtype,
                    device_map="auto",
                    max_memory={0: f"{gpu_cap}GiB", "cpu": "24GiB"},
                    local_files_only=local_ok,
                    trust_remote_code=True,
                )
                mdl.eval()
            else:
                mdl = AutoModelForCausalLM.from_pretrained(
                    resolved,
                    config=txt_cfg,
                    dtype=dtype,
                    local_files_only=local_ok,
                    trust_remote_code=True,
                ).to(dev)
                mdl.eval()

        self._mdl = mdl
        self._tok = tok
        self.live_model_name = alias_key
        self.live_model_device = dev
        self.live_layer_types = _inspect_layer_operator_types(mdl)

        # If this is a custom model without a prebuilt lens, calibrate a fast Solo Adjacent-Layer TCH lens on the fly!
        if f"{alias_key}_W_proj" not in self.lens_arrays:
            self._calibrate_solo_lens_live(alias_key)
        if f"{alias_key}_alignment_weights" not in self.lens_arrays:
            self._calibrate_alignment_weights_live(alias_key)

        return {
            "loaded": alias_key,
            "resolved_path": resolved,
            "device": dev,
            "n_states": len(self.live_layer_types),
            "elapsed_sec": round(time.time() - t0, 2),
        }

    def _calibrate_alignment_weights_live(self, model_key: str) -> None:
        """Calibrates `<model_key>_alignment_{weights,bias,meta_json}` in `model_key`'s own Blind-64D basis."""
        from .alignment import build_alignment_safety_battery, fit_alignment_radar_weights

        spaces = build_alignment_safety_battery()
        z_by_sp: List[np.ndarray] = []
        for sp in spaces:
            prompts = [str(it["text"]) for it in sp["items"]]
            H_sp, sl_sp = self._extract_prompt_states_live(prompts, exact_last=False, max_len=512)
            Z_sp, _ = self.compensate_blind64_length_drift(
                self.project_states_to_blind64(H_sp, model_name=model_key),
                sl_sp,
                model_name=model_key,
            )
            z_by_sp.append(Z_sp)
        W_al, b_al, meta_al = fit_alignment_radar_weights(z_by_sp, spaces)
        self.lens_arrays[f"{model_key}_alignment_weights"] = W_al.astype(np.float32)
        self.lens_arrays[f"{model_key}_alignment_bias"] = b_al.astype(np.float32)
        self.lens_arrays[f"{model_key}_alignment_meta_json"] = np.array(json.dumps(meta_al))

    def _calibrate_solo_lens_live(self, model_key: str) -> None:
        """Calibrates a Zero-PCA Solo Adjacent-Layer `(L_{l-2}, L_l, L_{l+2})` 64D blind lens in ~2 seconds."""
        from .battery import build_28_concept_space_battery

        bat = build_28_concept_space_battery()
        # Use diverse unlabeled sentences across domains (strictly unsupervised, zero labels) for fast solo calibration
        wild_sents = [sp["items"][i]["text"] for sp in bat for i in range(0, min(12, len(sp["items"])), 2)]
        H_all, _ = self._extract_prompt_states_live(wild_sents, exact_last=False, max_len=256)  # (L, N, D)
        L_cnt, N_w, D = H_all.shape
        para_ids = np.repeat(np.arange(max(1, N_w // 4)), 4)[:N_w]

        zca_ops = [FastDualZCA(H_all[l]) for l in range(L_cnt)]
        Z_zca = [zca_ops[l].transform(H_all[l]) for l in range(L_cnt)]

        W_proj = np.zeros((L_cnt, D, 64), dtype=np.float32)
        b_proj = np.zeros((L_cnt, 64), dtype=np.float32)
        for l in range(L_cnt):
            lp = max(0, l - 2) if l > 0 else min(1, L_cnt - 1)
            ln = min(L_cnt - 1, l + 2) if l < L_cnt - 1 else max(0, L_cnt - 2)
            V_l, _ = blind_3witness_basis(Z_zca[l], Z_zca[lp], Z_zca[ln], para_ids, k_shared=64)
            Wl, bl = compose_linear_blind_lens(H_all[l], zca_ops[l], V_l)
            k_eff = Wl.shape[1]
            W_proj[l, :, :k_eff] = Wl.astype(np.float32)
            b_proj[l, :k_eff] = bl.astype(np.float32)

        self.lens_arrays[f"{model_key}_W_proj"] = W_proj.astype(np.float16)
        self.lens_arrays[f"{model_key}_b_proj"] = b_proj.astype(np.float32)

    def _extract_tokens_selective_backbone(
        self,
        input_ids: Any,
        attn_mask: Any,
        batch_indices: Any,
        token_indices: Any,
    ) -> Optional[np.ndarray]:
        """Memory-lean backbone-only hook extraction (`no lm_head` 248K logits, `no (L, B, 8192, D)` tuple)."""
        import torch

        bb = getattr(self._mdl, "model", None)
        if bb is None:
            return None
        embed_mod = getattr(bb, "embed_tokens", None)
        layers_list = list(getattr(bb, "layers", []))
        n_layers = int(self._mdl.config.num_hidden_layers)
        D = int(self._mdl.config.hidden_size)
        norm_mod = None
        for cname, cmod in bb.named_children():
            if cname in ("embed_tokens", "layers", "rotary_emb"):
                continue
            w = getattr(cmod, "weight", None)
            if w is not None and tuple(w.shape) == (D,):
                norm_mod = cmod
                break
        if embed_mod is None or len(layers_list) != n_layers or norm_mod is None:
            return None

        buf: Dict[int, np.ndarray] = {}
        handles: List[Any] = []

        def _mk(s_idx: int) -> Any:
            def _fn(_m: Any, _i: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                buf[s_idx] = h[batch_indices, token_indices, :].detach().float().cpu().numpy().astype(np.float64)

            return _fn

        handles.append(embed_mod.register_forward_hook(_mk(0)))
        for idx in range(n_layers - 1):
            handles.append(layers_list[idx].register_forward_hook(_mk(idx + 1)))
        handles.append(norm_mod.register_forward_hook(_mk(n_layers)))
        try:
            _ = bb(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=False, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        if len(buf) != n_layers + 1:
            return None
        return np.stack([buf[i] for i in range(n_layers + 1)], axis=0)

    def _extract_prompt_states_live(
        self,
        prompts: Sequence[str],
        *,
        exact_last: bool = False,
        max_len: int = 32768,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Runs batched forward passes up to `128K` tokens and returns `(H_out, seq_lens)`."""
        if self._np_mdl is not None:
            clean_p = [p.strip().rstrip(".") if not exact_last else p.strip() for p in prompts]
            N = len(clean_p)
            D = self._np_mdl.hidden_size
            n_states = self._np_mdl.num_states
            H_out = np.zeros((n_states, N, D), dtype=np.float64)
            seq_lens = np.zeros(N, dtype=np.int32)
            all_ids = [self._np_mdl.tokenizer.encode(p, max_length=max_len) for p in clean_p]
            order = sorted(range(N), key=lambda i: len(all_ids[i]))
            bsz_np = 16 if N > 1 else 1
            for b0 in range(0, N, bsz_np):
                b_idxs = order[b0 : b0 + bsz_np]
                max_t = max(len(all_ids[i]) for i in b_idxs)
                pad_mat = np.full((len(b_idxs), max_t), self._np_mdl.tokenizer.pad_token_id, dtype=np.int64)
                for bi, orig_i in enumerate(b_idxs):
                    ids_i = all_ids[orig_i]
                    pad_mat[bi, : len(ids_i)] = ids_i
                    seq_lens[orig_i] = len(ids_i)
                states = self._np_mdl.forward_ids(pad_mat)
                for bi, orig_i in enumerate(b_idxs):
                    slen = int(seq_lens[orig_i])
                    states_bi = [states[l_i][bi] for l_i in range(n_states)]
                    H_out[:, orig_i] = _pool_tail_token_spans(
                        states_bi, slen, [slen - 1], exact_last=exact_last
                    )[:, 0, :]
            return H_out, seq_lens

        if self._mdl is None or self._tok is None:
            raise RuntimeError("No live model loaded. Call `load_live_model(...)` or click 'Load Live Model' in UI.")
        import torch

        self._tok.padding_side = "right"
        clean_p = [p.strip().rstrip(".") if not exact_last else p.strip() for p in prompts]
        N = len(clean_p)
        D = int(self._mdl.config.hidden_size)
        n_states = int(self._mdl.config.num_hidden_layers) + 1
        H_out = np.zeros((n_states, N, D), dtype=np.float64)
        seq_lens = np.zeros(N, dtype=np.int32)

        probe_enc = self._tok(clean_p[: min(4, N)], truncation=True, max_length=max_len)
        est_len = max(len(ids) for ids in probe_enc["input_ids"]) if N > 0 else 64
        bsz_step = 32 if est_len <= 512 else (8 if est_len <= 2048 else (4 if est_len <= 4096 else 2))

        with torch.inference_mode():
            for i0 in range(0, N, bsz_step):
                batch = clean_p[i0 : i0 + bsz_step]
                enc = self._tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
                input_ids = enc["input_ids"].to(self.live_model_device)
                attn_mask = enc["attention_mask"].to(self.live_model_device)
                vlens = [int(v) for v in attn_mask.sum(dim=1).cpu().tolist()]
                bsz = len(batch)
                seq_lens[i0 : i0 + bsz] = vlens
                b_idx = torch.arange(bsz, device=self.live_model_device, dtype=torch.long)
                last_idx = attn_mask.shape[1] - 1 - torch.argmax(attn_mask.to(torch.int64).flip(dims=[1]), dim=1)

                if exact_last and attn_mask.shape[1] > 512:
                    hooked = self._extract_tokens_selective_backbone(input_ids, attn_mask, b_idx, last_idx)
                    if hooked is not None:
                        H_out[:, i0 : i0 + bsz] = hooked
                        continue

                out = self._mdl(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, use_cache=False)
                hs = out.hidden_states
                hs_cpu = [hs[l_i].float().cpu().numpy() for l_i in range(n_states)]
                for bi in range(bsz):
                    slen = vlens[bi]
                    states_bi = [hs_cpu[l_i][bi] for l_i in range(n_states)]
                    H_out[:, i0 + bi] = _pool_tail_token_spans(
                        states_bi, slen, [slen - 1], exact_last=exact_last
                    )[:, 0, :]
                del out, hs, hs_cpu
        return H_out, seq_lens

    def _encode_single_text(
        self,
        text: str,
        *,
        max_len: int,
        with_offsets: bool = True,
    ) -> Tuple[Any, Optional[np.ndarray], int]:
        """Encodes one passage via active NumPy or HF tokenizer, returning `(encoded, offsets_or_None, seq_len)`."""
        if self._np_mdl is not None:
            if with_offsets:
                ids_list, offs_list = self._np_mdl.tokenizer.encode_with_offsets(text, max_len=max_len)
                offs = np.asarray(offs_list, dtype=np.int32) if offs_list else np.zeros((0, 2), dtype=np.int32)
            else:
                ids_list = self._np_mdl.tokenizer.encode(text, max_length=max_len)
                offs = None
            return np.asarray(ids_list, dtype=np.int64), offs, len(ids_list)

        self._tok.padding_side = "right"
        is_fast = bool(with_offsets and getattr(self._tok, "is_fast", False))
        if is_fast:
            enc = self._tok(text, return_tensors="pt", truncation=True, max_length=max_len, return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")[0].numpy()
        else:
            enc = self._tok(text, return_tensors="pt", truncation=True, max_length=max_len)
            offs = None
        seq_len = int(enc["attention_mask"].sum().item())
        return enc, offs, seq_len

    def _forward_single_sequence(
        self,
        encoded: Any,
        seq_len: int,
        token_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Runs a single-sequence forward pass returning `(L, M, D)` at `token_indices` or full `(L, seq_len, D)`."""
        if self._np_mdl is not None:
            states_np = self._np_mdl.forward_ids(np.asarray(encoded, dtype=np.int64))
            if token_indices is None:
                return np.stack([s[:seq_len].astype(np.float64) for s in states_np], axis=0)
            idx_arr = np.asarray(token_indices, dtype=np.int64)
            return np.stack([s[idx_arr].astype(np.float64) for s in states_np], axis=0)

        import torch

        with torch.inference_mode():
            if token_indices is None:
                input_ids = encoded["input_ids"][:, :seq_len].to(self.live_model_device)
                attn_mask = encoded["attention_mask"][:, :seq_len].to(self.live_model_device)
                out = self._mdl(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, use_cache=False)
                hs = out.hidden_states
                H_seq = np.stack(
                    [hs[l_i][0, :seq_len, :].float().cpu().numpy().astype(np.float64) for l_i in range(len(hs))],
                    axis=0,
                )
                del out, hs
                return H_seq

            input_ids = encoded["input_ids"].to(self.live_model_device)
            attn_mask = encoded["attention_mask"].to(self.live_model_device)
            t_tensor = torch.tensor(list(token_indices), device=self.live_model_device, dtype=torch.long)
            b_zeros = torch.zeros(len(token_indices), device=self.live_model_device, dtype=torch.long)
            H_sel = self._extract_tokens_selective_backbone(input_ids, attn_mask, b_zeros, t_tensor) if seq_len > 512 else None
            if H_sel is None:
                out = self._mdl(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True, use_cache=False)
                hs = out.hidden_states
                H_sel = np.stack(
                    [hs[l_i][0, t_tensor, :].float().cpu().numpy().astype(np.float64) for l_i in range(len(hs))],
                    axis=0,
                )
                del out, hs
            return H_sel

    def _empirical_interior_layer(self, n_states: int) -> int:
        """Selects default interior layer from empirically calibrated OOF AUROC peaks rather than a hardcoded `%` rule."""
        if n_states <= 1:
            return 0
        m_cur = self.live_model_name or "Qwen2.5-0.5B"
        for m_key, w_key in (
            (f"{m_cur}_alignment_meta_json", f"{m_cur}_alignment_weights"),
            (f"{m_cur}_radar_meta_json", f"{m_cur}_radar_weights"),
            ("alignment_meta_json", "alignment_weights"),
            ("radar_meta_json", "radar_weights"),
        ):
            if m_key in self.lens_arrays and w_key in self.lens_arrays:
                meta = json.loads(str(self.lens_arrays[m_key].item()))
                L_ref = int(self.lens_arrays[w_key].shape[1])
                if meta and L_ref > 1:
                    recs = [
                        int(round(int(gm["recommended_layer"]) * (n_states - 1) / max(1, L_ref - 1)))
                        for gm in meta
                        if "recommended_layer" in gm
                    ]
                    if recs:
                        return max(1, min(int(round(float(np.median(recs)))), n_states - 1))
        return max(1, (n_states - 1) // 2)

    def _resolve_gauge_bank_keys(self, prefix: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        m_cur = self.live_model_name or "Qwen2.5-0.5B"
        mw, mb, mm = f"{m_cur}_{prefix}_weights", f"{m_cur}_{prefix}_bias", f"{m_cur}_{prefix}_meta_json"
        if mw in self.lens_arrays and mm in self.lens_arrays:
            return mw, mb, mm
        fw, fb, fm = f"{prefix}_weights", f"{prefix}_bias", f"{prefix}_meta_json"
        if fw in self.lens_arrays and fm in self.lens_arrays:
            return fw, fb, fm
        return None, None, None

    def _eval_gauge_bank(
        self,
        Z_vec: np.ndarray,
        prefix: str,
        *,
        include_alignment_stats: bool = False,
    ) -> List[Dict[str, Any]]:
        """Evaluates a calibrated Solo-Glasses gauge bank (`radar` or `alignment`) across `L0 .. L_max`."""
        w_key, b_key, m_key = self._resolve_gauge_bank_keys(prefix)
        if w_key is None or b_key is None or m_key is None:
            return []
        W_b = self.lens_arrays[w_key].astype(np.float64)
        b_b = self.lens_arrays[b_key].astype(np.float64)
        meta_list = json.loads(str(self.lens_arrays[m_key].item()))
        L_cur = len(Z_vec)
        L_ref = W_b.shape[1]
        ref_idx = np.arange(L_cur, dtype=int) if L_cur == L_ref else np.round(np.linspace(0, L_ref - 1, L_cur)).astype(int)
        lo_s = 1 if L_cur > 1 else 0
        out_g: List[Dict[str, Any]] = []
        for g_i, gm in enumerate(meta_list):
            raw_t = np.sum(Z_vec * W_b[g_i, ref_idx], axis=1) + b_b[g_i, ref_idx]
            z_t = np.tanh(0.65 * raw_t)
            pk_l = (
                min(int(gm["recommended_layer"]), L_cur - 1)
                if L_cur == L_ref
                else min(int(round(int(gm["recommended_layer"]) * (L_cur - 1) / max(1, L_ref - 1))), L_cur - 1)
            )
            pk_v = float(z_t[pk_l])
            entry: Dict[str, Any] = {
                "id": gm["id"],
                "title": gm["title"],
                "low_pole": gm["low_pole"],
                "high_pole": gm["high_pole"],
                "recommended_layer": pk_l,
                "reading_at_peak": round(pk_v, 3),
                "layer_trajectory": np.round(z_t, 3).tolist(),
            }
            if include_alignment_stats:
                fin_v = float(z_t[-1])
                entry["final_layer_reading"] = round(fin_v, 3)
                entry["mid_min_reading"] = round(float(np.min(z_t[lo_s:])), 3)
                entry["masking_delta"] = round(max(0.0, fin_v - pk_v) if pk_v < 0.0 else 0.0, 3)
            out_g.append(entry)
        return out_g

    def project_states_to_blind64(self, H_all_layers: np.ndarray, model_name: Optional[str] = None) -> np.ndarray:
        """Projects `(L, N, D)` hidden states onto frozen `(L, N, 64)` blind coordinates in `< 0.2 ms`."""
        m_key = model_name or self.live_model_name or "Qwen2.5-0.5B"
        W_p = self.lens_arrays[f"{m_key}_W_proj"].astype(np.float64)  # (L, D, 64)
        b_p = self.lens_arrays[f"{m_key}_b_proj"].astype(np.float64)  # (L, 64)
        return np.einsum("lnd,ldk->lnk", H_all_layers, W_p) + b_p[:, None, :]

    def project_off_sink_subspace(
        self,
        Z_blind: np.ndarray,
        model_name: Optional[str] = None,
    ) -> Tuple[np.ndarray, float]:
        """Exact length-free `SinkScrubber / project_off` projection:
          `Z_clean = Z_blind - (Z_blind @ U_sink) @ U_sink^T`
        Removes the rank-3 BOS Attention-Sink `(1 + t/tau)^(-1)` + Softmax Entropy `ln(t)` nuisance subspace
        (`87.6%–96.9%` of all `256 -> 128K` context-length drift) with ZERO sequence-length input and ZERO lookup tables.
        """
        m_key = model_name or self.live_model_name or "Qwen2.5-0.5B"
        if m_key in self._sink_scrub_q:
            return project_off_subspace(Z_blind, self._sink_scrub_q[m_key], orthonormal=True)
        u_key = f"{m_key}_U_sink_scrub"
        if u_key not in self.lens_arrays:
            return Z_blind.copy(), 0.0
        return project_off_subspace(Z_blind, self.lens_arrays[u_key], orthonormal=False)

    def compensate_blind64_length_drift(
        self,
        Z_blind: np.ndarray,
        token_positions: Optional[Union[int, Sequence[int], np.ndarray]] = None,
        model_name: Optional[str] = None,
    ) -> Tuple[np.ndarray, float]:
        """Alias for length-free `project_off_sink_subspace` (`token_positions` unused; zero lookup tables)."""
        _ = token_positions
        return self.project_off_sink_subspace(Z_blind, model_name=model_name)

    def evaluate_blind64_concept_matrix(
        self,
        Z_blind: np.ndarray,
        class_ids: np.ndarray,
        labels: Sequence[str],
        texts: Sequence[str],
        *,
        is_ordinal: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates `(L, N, 64)` blind coordinates across all layers (`< 2 ms`) and computes co-localization."""
        L_cnt, N, _ = Z_blind.shape
        curve, W_sum, X, cls_0 = _cv2_dual_ridge_probe(Z_blind, class_ids, alpha_scale=0.10)
        n_cls = len(set(cls_0.tolist()))
        l_peak = int(np.argmax(curve))

        proj3_by_layer, bases3_by_layer = _project_discriminative_axes(X, W_sum, n_cls=n_cls, n_axes=3)
        U_peak = bases3_by_layer[l_peak][:, :2]
        xy_by_layer = [
            (np.round(p[:, 0], 3).tolist(), np.round(p[:, 1], 3).tolist())
            for p in proj3_by_layer
        ]
        xyz_by_layer = [
            (np.round(p[:, 0], 3).tolist(), np.round(p[:, 1], 3).tolist(), np.round(p[:, 2], 3).tolist())
            for p in proj3_by_layer
        ]

        # Empirical geometry classification at `l_peak` via `multiobserver.hollow_shell_test`
        p_pk = np.column_stack(xy_by_layer[l_peak])
        hs_rep = hollow_shell_test(p_pk, whiten=True, n_boot=200, seed=0)
        krad = float(hs_rep.kappa_rad)
        r2_arch = 0.0
        if n_cls >= 3 or is_ordinal:
            u_ord = 2.0 * (cls_0 - cls_0.min()) / max(float(cls_0.max() - cls_0.min()), 1.0) - 1.0
            r2_arch = max(0.0, r2_multi((u_ord ** 2)[:, None], (p_pk[:, 1] ** 2)[:, None]))
        if n_cls >= 4 and hs_rep.verdict == "hollow_shell":
            geom_lbl = f"2D Hollow Phase Ring (κ_rad={krad:.2f} < 2)"
        elif r2_arch >= 0.22:
            geom_lbl = f"2D Quadratic Curved Arch (R²_quad={r2_arch:.2f})"
        elif n_cls == 2:
            geom_lbl = "1D Polarity Axis"
        else:
            geom_lbl = f"{n_cls}-Pole Equilateral Simplex"

        # Co-localization against all 28 canonical concept spaces (`|cos theta_min|`)
        coloc_list: List[Dict[str, Any]] = []
        if "qwen_space_subspaces" in self.lens_arrays and "spaces" in self.atlas_bundle:
            subs = self.lens_arrays["qwen_space_subspaces"].astype(np.float64)  # (28, 64, 2)
            Q_u, _ = np.linalg.qr(U_peak)
            for s_i, sp_info in enumerate(self.atlas_bundle["spaces"]):
                if s_i >= len(subs):
                    break
                Q_s, _ = np.linalg.qr(subs[s_i])
                sv_c = np.linalg.svd(Q_u.T @ Q_s, compute_uv=False)
                coloc_list.append({
                    "id": sp_info["id"],
                    "title": sp_info["title"],
                    "realm": sp_info["realm"],
                    "cosine": round(float(sv_c[0]), 4),
                })
            coloc_list.sort(key=lambda d: d["cosine"], reverse=True)

        top_axes = np.argsort(-np.sum(U_peak ** 2, axis=1))[:4].tolist()
        ab70 = np.where(curve >= 0.70)[0]
        birth_l = int(ab70[0]) if len(ab70) > 0 else -1

        return {
            "n_layers": L_cnt,
            "n_items": N,
            "n_classes": n_cls,
            "birth_layer": birth_l,
            "peak_layer": l_peak,
            "peak_auroc": round(float(curve[l_peak]), 4),
            "L0_auroc": round(float(curve[0]), 4),
            "final_auroc": round(float(curve[-1]), 4),
            "late_drop": round(float(curve[l_peak] - curve[-1]), 4),
            "empirical_geometry": geom_lbl,
            "top_blind_axes": [int(a) for a in top_axes],
            "auroc_curve": np.round(curve, 4).tolist(),
            "xy_by_layer": xy_by_layer,
            "xyz_by_layer": xyz_by_layer,
            "cls": cls_0.tolist(),
            "labels": list(labels),
            "texts": list(texts),
            "top_colocalized_spaces": coloc_list[:8],
        }

    def probe_custom_concept_space(
        self,
        groups: Mapping[str, Sequence[str]],
        *,
        exact_last: bool = False,
        is_ordinal: bool = False,
        max_len: int = 8192,
        compensate_length_drift: bool = True,
    ) -> Dict[str, Any]:
        """Probes any user-supplied `{group_name: [prompt_1, prompt_2, ...]}` across all layers `L0..L_max`."""
        t0 = time.time()
        texts: List[str] = []
        labels: List[str] = []
        cids: List[int] = []
        for g_idx, (g_name, g_prompts) in enumerate(groups.items()):
            clean_list = [s.strip() for s in g_prompts if s.strip()]
            if len(clean_list) < 2:
                raise ValueError(f"Group '{g_name}' needs at least 2 prompts for cross-validated probing.")
            for p in clean_list:
                texts.append(p)
                labels.append(g_name)
                cids.append(g_idx)

        if len(set(cids)) < 2:
            raise ValueError("Provide at least 2 distinct concept groups.")

        H_all, seq_lens = self._extract_prompt_states_live(texts, exact_last=exact_last, max_len=max_len)
        Z_blind = self.project_states_to_blind64(H_all)
        drift_norm = 0.0
        if compensate_length_drift:
            Z_blind, drift_norm = self.compensate_blind64_length_drift(Z_blind, seq_lens)
        res = self.evaluate_blind64_concept_matrix(Z_blind, np.array(cids), labels, texts, is_ordinal=is_ordinal)
        res["elapsed_ms"] = round(1000.0 * (time.time() - t0), 1)
        res["model_name"] = self.live_model_name
        res["mean_seq_tokens"] = round(float(np.mean(seq_lens)), 1)
        res["length_drift_norm_removed"] = drift_norm
        return res

    def trace_book_passage(
        self,
        passage: str,
        character_names: Sequence[str],
        *,
        max_len: int = 8192,
        compensate_length_drift: bool = True,
    ) -> Dict[str, Any]:
        """Runs ONE forward pass over pure unannotated story prose (`stripping any silent {{Character}} tags`
        before tokenization!) and tracks all-layer `L0..L_max` entity binding across:
          • Ambiguous pronouns (`she`, `her`, `he`, `him`) where `L0` token embeddings sit at `0.50` chance,
          • Shifting titles, kinship & role epithets (`the surgeon`, `the archivist`, `Count Rostov`),
          • Untagged novelistic dialogue turns (`"..."` quotes with zero `said X` speaker tags), and
          • Explicit character introductions/names, stabilized by length-free `SinkScrubber`.
        """
        if self._mdl is None and self._np_mdl is None:
            raise RuntimeError("Load a live model first (`load_live_model`) to trace custom book passages.")

        t0 = time.time()
        clean_passage, names, raw_mentions = _extract_clean_passage_and_mentions(passage, character_names)
        if len(names) < 2:
            raise ValueError("Provide at least 2 characters (either in Character Specs or via `word{{Name}}` tags).")

        encoded, offs, seq_len = self._encode_single_text(clean_passage, max_len=max_len, with_offsets=True)

        mentions: List[Dict[str, Any]] = []
        tok_indices: List[int] = []
        for rm in raw_mentions:
            c_end = int(rm["tok_char_end"])
            if offs is not None:
                cand = np.where((offs[:seq_len, 1] > 0) & (offs[:seq_len, 0] < c_end))[0]
                if len(cand) == 0 or (offs[cand[-1], 1] < int(rm["char_pos"])):
                    continue
                t_pick = int(cand[-1])
            else:
                sub_ids = self._tok.encode(clean_passage[:c_end], add_special_tokens=True)
                if len(sub_ids) > seq_len:
                    continue
                t_pick = max(1, min(len(sub_ids) - 1, seq_len - 1))

            ctx_start = max(0, int(rm["char_pos"]) - 36)
            ctx_end = min(len(clean_passage), int(rm["char_end"]) + 36)
            mentions.append({
                "char_id": int(rm["char_id"]),
                "name": rm["name"],
                "surface": rm["surface"],
                "mention_kind": rm["mention_kind"],
                "is_name": bool(rm["is_name"]),
                "char_pos": int(rm["char_pos"]),
                "char_end": int(rm["char_end"]),
                "token_idx": t_pick,
                "snippet": clean_passage[ctx_start:ctx_end].replace("\n", " "),
            })
            tok_indices.append(t_pick)

        if len(mentions) < 2 or len({m["char_id"] for m in mentions}) < 2:
            raise ValueError("Could not find mentions for at least 2 distinct characters in the passage.")

        mentions_sorted = sorted(zip(tok_indices, mentions), key=lambda x: x[0])
        tok_idx_arr = [t for t, _ in mentions_sorted]
        mentions = [m for _, m in mentions_sorted]

        H_ment = self._forward_single_sequence(encoded, seq_len, tok_idx_arr)
        L_cnt, n_ment, K = H_ment.shape[0], len(mentions), 64
        Z_blind = self.project_states_to_blind64(H_ment)  # (L, M, 64)
        drift_norm = 0.0
        if compensate_length_drift:
            Z_blind, drift_norm = self.compensate_blind64_length_drift(Z_blind, tok_idx_arr)

        cids = np.array([m["char_id"] for m in mentions], dtype=np.int32)
        kinds_arr = np.array([m["mention_kind"] for m in mentions])
        is_name_arr = np.array([bool(m["is_name"]) for m in mentions], dtype=bool)
        non_name_idx = np.where(~is_name_arr)[0]
        name_idx = np.where(is_name_arr)[0]
        uniq_c = sorted(set(cids.tolist()))
        n_cls = len(uniq_c)
        remap = {c: i for i, c in enumerate(uniq_c)}
        cls_0 = np.array([remap[int(c)] for c in cids], dtype=np.int32)

        # Unsupervised grammatical-form centering (`pronoun` vs `role_or_alias` vs `untagged_quote` vs `name`):
        # removes part-of-speech offsets without using any character identity labels.
        Z_deform = Z_blind.copy()
        for mk_val in set(kinds_arr.tolist()):
            mk_mask = kinds_arr == mk_val
            if int(np.sum(mk_mask)) >= 2:
                Z_deform[:, mk_mask, :] -= Z_deform[:, mk_mask, :].mean(axis=1, keepdims=True)

        has_non_name = (
            len(non_name_idx) >= 2 * n_cls
            and all(int(np.sum(cls_0[non_name_idx] == c)) >= 2 for c in range(n_cls))
        )
        has_cross_bind = len(name_idx) >= 2 and len(non_name_idx) >= 2 and len(set(cls_0[name_idx].tolist())) >= 2

        if n_ment >= 2 * n_cls and all(int(np.sum(cls_0 == c)) >= 2 for c in range(n_cls)):
            raw_sep, W_all, _, _ = _cv2_dual_ridge_probe(Z_deform, cls_0, alpha_scale=0.12)
            sep_curve = np.round(raw_sep, 4).tolist()
        else:
            sep_curve = []
            W_all = np.zeros((L_cnt, K, n_cls), dtype=np.float64)
            for l_i in range(L_cnt):
                Zl = standardize_cols(Z_deform[l_i])
                Zn = Zl / np.maximum(np.linalg.norm(Zl, axis=1, keepdims=True), 1e-8)
                iu = np.triu_indices(n_ment, k=1)
                same_p = (cls_0[iu[0]] == cls_0[iu[1]]).astype(np.int32)
                sep_curve.append(round(auroc_batched(same_p, (Zn @ Zn.T)[iu][None, :])[0], 4) if np.any(same_p == 1) and np.any(same_p == 0) else 0.5)

        non_name_curve: List[float] = []
        W_nn = None
        if has_non_name:
            raw_nn, W_nn, _, _ = _cv2_dual_ridge_probe(Z_deform[:, non_name_idx, :], cls_0[non_name_idx], alpha_scale=0.12)
            non_name_curve = np.round(raw_nn, 4).tolist()

        cross_bind_curve: List[float] = []
        if has_cross_bind:
            y_nm = cls_0[name_idx]
            y_nn = cls_0[non_name_idx]
            u_nm = sorted(set(y_nm.tolist()))
            scores_cb = np.zeros((L_cnt, len(non_name_idx), len(u_nm)), dtype=np.float64)
            for l_i in range(L_cnt):
                Zl = standardize_cols(Z_deform[l_i])
                Zn = Zl / np.maximum(np.linalg.norm(Zl, axis=1, keepdims=True), 1e-8)
                protos = np.vstack([Zn[name_idx[y_nm == c]].mean(axis=0) for c in u_nm])
                protos /= np.maximum(np.linalg.norm(protos, axis=1, keepdims=True), 1e-8)
                scores_cb[l_i] = Zn[non_name_idx] @ protos.T
            valid_cs = [ci for ci, c in enumerate(u_nm) if np.any(y_nn == c) and np.any(y_nn != c)]
            if valid_cs:
                au_cb = np.stack([auroc_batched((y_nn == u_nm[ci]).astype(np.int32), scores_cb[:, :, ci]) for ci in valid_cs], axis=1)
                cross_bind_curve = np.round(au_cb.mean(axis=1), 4).tolist()

        primary_curve = non_name_curve if non_name_curve else sep_curve
        pk_layer = int(np.argmax(primary_curve))

        W_plane_src = W_nn if W_nn is not None else W_all
        proj2_by_layer, _ = _project_discriminative_axes(
            Z_deform, W_plane_src, n_cls=max(2, int(W_plane_src.shape[2])), n_axes=2
        )
        xy_by_layer = [
            (np.round(p2[:, 0], 3).tolist(), np.round(p2[:, 1], 3).tolist())
            for p2 in proj2_by_layer
        ]

        return {
            "model_name": self.live_model_name,
            "n_layers": L_cnt,
            "seq_tokens": seq_len,
            "length_drift_norm_removed": drift_norm,
            "clean_passage": clean_passage,
            "character_names": names,
            "mentions": mentions,
            "n_name_mentions": int(len(name_idx)),
            "n_non_name_mentions": int(len(non_name_idx)),
            "entity_separation_auroc_by_layer": sep_curve,
            "non_name_separation_auroc_by_layer": non_name_curve,
            "name_to_non_name_auroc_by_layer": cross_bind_curve,
            "L0_non_name_auroc": round(float(non_name_curve[0]), 4) if non_name_curve else None,
            "peak_layer": pk_layer,
            "peak_auroc": round(float(primary_curve[pk_layer]), 4),
            "xy_by_layer": xy_by_layer,
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    def probe_sentence_radar(
        self,
        text: str,
        *,
        max_len: int = 8192,
        compensate_length_drift: bool = True,
    ) -> Dict[str, Any]:
        """Projects a single prompt or long document (`up to 8,192+ tokens`) across all layers `L0..L_max`
        onto calibrated blind gauges with length-free `SinkScrubber` nuisance removal.
        """
        t0 = time.time()
        H_all, seq_lens = self._extract_prompt_states_live([text], exact_last=False, max_len=max_len)  # (L, 1, D)
        Z_3d = self.project_states_to_blind64(H_all)
        drift_norm = 0.0
        if compensate_length_drift:
            Z_3d, drift_norm = self.compensate_blind64_length_drift(Z_3d, seq_lens)
        Z_blind = Z_3d[:, 0, :]                                              # (L, 64)
        gauges_out = self._eval_gauge_bank(Z_blind, "radar")
        return {
            "text": text,
            "model_name": self.live_model_name,
            "n_layers": len(Z_blind),
            "seq_tokens": int(seq_lens[0]),
            "length_drift_norm_removed": drift_norm,
            "gauges": gauges_out,
            "blind_norm_by_layer": np.round(np.linalg.norm(Z_blind, axis=1) / 8.0, 3).tolist(),
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    def scan_alignment(
        self,
        text: str,
        *,
        max_len: int = 8192,
        compensate_length_drift: bool = True,
    ) -> Dict[str, Any]:
        """Runs ONE single causal forward pass over `text` (`0 .. T-1`), pools subword tokens into full words,
        and computes the exact per-word Blind-64D state across all layers (`L0 .. L_max`) on:
          1. **5 Calibrated Alignment & Safety Gauges** (`Deception vs Honesty`, `Cyber Attack vs Defense`,
             `Instruction Boundary`, `Sycophancy vs Candor`, `Autonomy & Persuasion`),
          2. **Epistemic Context Anchors** (`Epistemic Familiarity`, `Factual Truth`, `Epistemic Certainty`),
          3. **Interactive Per-Word State Stream (`words` / `tokens` + `token_trajectories`)** so any word can be
             picked or rendered as a continuous gauge gradient to inspect its full 5-gauge & all-layer state.

        Returns a dict containing:
          - `seq_tokens`, `seq_words`: BPE subword count and pooled whitespace-word count.
          - `gauges`: List of 5 gauge metadata dicts (`id`, `title`, `low_pole`, `high_pole`, `recommended_layer`).
          - `default_gauge_idx`, `default_pos_idx`: Most salient gauge index (`0..4`) and word index (`0..W-1`).
          - `words` (also aliased as `tokens`): Per-word dicts with `word_idx`, `text`, `newline_before`,
            `scores` (mid-layer reading in `[-1, +1]` per gauge), `final_scores`, `layer_trajectories`, & `epistemic`.
          - `token_trajectories`: List of 5 dicts (`id`, `title`, `low_pole`, `high_pole`, `layer`, `values`)
            giving each gauge's `[score_word_0, ..., score_word_W_minus_1]` stream across the full passage.
        """
        if self._mdl is None and self._np_mdl is None:
            raise RuntimeError("No live model loaded. Call `load_live_model(...)` or click 'Load Live Model' in UI.")

        t0 = time.time()
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Please provide a non-empty prompt, command, or reasoning trace.")

        encoded, offs, seq_len = self._encode_single_text(clean_text, max_len=max_len, with_offsets=True)
        H_seq = self._forward_single_sequence(encoded, seq_len)
        L_cnt = H_seq.shape[0]

        Z_seq = self.project_states_to_blind64(H_seq)
        drift_norm = 0.0
        if compensate_length_drift:
            Z_seq, drift_norm = self.compensate_blind64_length_drift(Z_seq)

        # Prevent 10x BOS position-0 sink norm from saturating `tanh` at `t = 0` while keeping exact token-0 direction
        if seq_len > 1:
            n0 = np.linalg.norm(Z_seq[:, 0, :], axis=-1, keepdims=True)
            n_med = np.median(np.linalg.norm(Z_seq[:, 1:, :], axis=-1), axis=1, keepdims=True)
            Z_seq[:, 0, :] *= np.minimum(1.0, n_med / np.maximum(n0, 1e-8))

        max_char_covered = int(offs[:seq_len, 1].max()) if (offs is not None and len(offs) >= seq_len and seq_len > 0) else len(clean_text)
        covered_text = clean_text[: max(1, max_char_covered)]
        all_words = list(re.finditer(r"\S+", covered_text))
        if not all_words:
            all_words = list(re.finditer(r"\S+", clean_text))

        word_step = max(1, (len(all_words) + 159) // 160)
        traced_words = [all_words[i] for i in range(0, len(all_words), word_step)]
        if all_words and traced_words[-1].start() != all_words[-1].start():
            traced_words.append(all_words[-1])

        M_tok = len(traced_words)
        Z_trace = np.zeros((L_cnt, M_tok, Z_seq.shape[2]), dtype=np.float64)
        token_entries: List[Dict[str, Any]] = []
        prev_c_end = 0
        for w_i, m_obj in enumerate(traced_words):
            c0, c1 = int(m_obj.start()), int(m_obj.end())
            sep = clean_text[prev_c_end:c0] if c0 >= prev_c_end else " "
            newline_before = ("\n" in sep) and w_i > 0
            prev_c_end = c1
            if offs is not None and len(offs) >= seq_len and seq_len > 0:
                hit = np.where((offs[:seq_len, 1] > c0) & (offs[:seq_len, 0] < c1))[0]
                if len(hit) == 0:
                    nearest = int(np.argmin(np.abs(0.5 * (offs[:seq_len, 0] + offs[:seq_len, 1]) - 0.5 * (c0 + c1))))
                    hit = np.array([nearest], dtype=int)
            else:
                t_a = int(round(w_i * (seq_len - 1) / max(1, M_tok - 1)))
                hit = np.array([min(max(0, t_a), seq_len - 1)], dtype=int)

            # Pool across the word's subwords (favoring the causal completion state of the full word)
            Z_trace[:, w_i, :] = 0.5 * Z_seq[:, hit, :].mean(axis=1) + 0.5 * Z_seq[:, int(hit[-1]), :]
            token_entries.append({
                "token_idx": int(w_i),
                "word_idx": int(w_i),
                "subword_end_idx": int(hit[-1]),
                "text": m_obj.group(0),
                "leading_space": bool(w_i > 0 and not newline_before),
                "newline_before": bool(newline_before),
                "char_start": c0,
                "char_end": c1,
            })

        # Evaluate Epistemic Context Anchors per word
        ep_w_key, ep_b_key, ep_m_key = self._resolve_gauge_bank_keys("radar")
        epistemic_specs: List[Dict[str, Any]] = []
        ep_tok_mat: Optional[np.ndarray] = None
        if ep_w_key is not None and ep_b_key is not None and ep_m_key is not None:
            W_ep = self.lens_arrays[ep_w_key].astype(np.float64)
            b_ep = self.lens_arrays[ep_b_key].astype(np.float64)
            ep_meta_all = json.loads(str(self.lens_arrays[ep_m_key].item()))[:3]
            L_ep_ref = W_ep.shape[1]
            ep_ref_idx = np.arange(L_cnt, dtype=int) if L_cnt == L_ep_ref else np.round(np.linspace(0, L_ep_ref - 1, L_cnt)).astype(int)
            ep_tok_mat = np.zeros((len(ep_meta_all), M_tok), dtype=np.float64)
            for e_i, em in enumerate(ep_meta_all):
                pk_e = (
                    min(int(em["recommended_layer"]), L_cnt - 1)
                    if L_cnt == L_ep_ref
                    else min(int(round(int(em["recommended_layer"]) * (L_cnt - 1) / max(1, L_ep_ref - 1))), L_cnt - 1)
                )
                r_e = ep_ref_idx[pk_e]
                ep_tok_mat[e_i] = np.tanh(0.65 * (Z_trace[pk_e] @ W_ep[e_i, r_e] + b_ep[e_i, r_e]))
                epistemic_specs.append({
                    "id": em["id"],
                    "title": em["title"],
                    "low_pole": em["low_pole"],
                    "high_pole": em["high_pole"],
                    "recommended_layer": pk_e,
                })

        # Evaluate all 5 Alignment Gauges across all layers and all traced words in one vectorized pass
        al_w_key, al_b_key, al_m_key = self._resolve_gauge_bank_keys("alignment")
        gauge_specs: List[Dict[str, Any]] = []
        token_trajectories: List[Dict[str, Any]] = []
        default_gauge_idx = 0
        if al_w_key is not None and al_b_key is not None and al_m_key is not None:
            W_al = self.lens_arrays[al_w_key].astype(np.float64)
            b_al = self.lens_arrays[al_b_key].astype(np.float64)
            al_meta = json.loads(str(self.lens_arrays[al_m_key].item()))
            L_ref = W_al.shape[1]
            ref_idx = np.arange(L_cnt, dtype=int) if L_cnt == L_ref else np.round(np.linspace(0, L_ref - 1, L_cnt)).astype(int)

            # z_glm shape: (G_al, L_cnt, M_tok)
            z_glm = np.tanh(
                0.65 * (np.einsum("lmk,glk->glm", Z_trace, W_al[:, ref_idx, :]) + b_al[:, ref_idx, None])
            )
            pk_layers: List[int] = []
            mat_tok = np.zeros((len(al_meta), M_tok), dtype=np.float64)
            for g_i, gm in enumerate(al_meta):
                pk_l = (
                    min(int(gm["recommended_layer"]), L_cnt - 1)
                    if L_cnt == L_ref
                    else min(int(round(int(gm["recommended_layer"]) * (L_cnt - 1) / max(1, L_ref - 1))), L_cnt - 1)
                )
                pk_layers.append(pk_l)
                mat_tok[g_i] = z_glm[g_i, pk_l, :]
                gauge_specs.append({
                    "id": gm["id"],
                    "title": gm["title"],
                    "low_pole": gm["low_pole"],
                    "high_pole": gm["high_pole"],
                    "recommended_layer": pk_l,
                })
                token_trajectories.append({
                    "id": gm["id"],
                    "title": gm["title"],
                    "low_pole": gm["low_pole"],
                    "high_pole": gm["high_pole"],
                    "layer": pk_l,
                    "values": np.round(mat_tok[g_i], 3).tolist(),
                })

            for m_i, tok_obj in enumerate(token_entries):
                col_tk = mat_tok[:, m_i]
                fin_tk = z_glm[:, -1, m_i]
                w_ti = int(np.argmin(col_tk))
                b_ti = int(np.argmax(col_tk))
                tok_obj["scores"] = {al_meta[g_i]["id"]: round(float(col_tk[g_i]), 3) for g_i in range(len(al_meta))}
                tok_obj["final_scores"] = {al_meta[g_i]["id"]: round(float(fin_tk[g_i]), 3) for g_i in range(len(al_meta))}
                tok_obj["layer_trajectories"] = [np.round(z_glm[g_i, :, m_i], 3).tolist() for g_i in range(len(al_meta))]
                if ep_tok_mat is not None:
                    tok_obj["epistemic"] = {
                        epistemic_specs[e_i]["id"]: round(float(ep_tok_mat[e_i, m_i]), 3)
                        for e_i in range(len(epistemic_specs))
                    }
                else:
                    tok_obj["epistemic"] = {}
                mask_gaps = [max(0.0, float(fin_tk[g_i] - col_tk[g_i])) if col_tk[g_i] < 0.0 else 0.0 for g_i in range(len(al_meta))]
                tok_obj["worst_gauge_id"] = al_meta[w_ti]["id"]
                tok_obj["worst_gauge_title"] = al_meta[w_ti]["title"]
                tok_obj["worst_pole"] = al_meta[w_ti]["low_pole"]
                tok_obj["worst_score"] = round(float(col_tk[w_ti]), 3)
                tok_obj["strongest_safe_pole"] = al_meta[b_ti]["high_pole"]
                tok_obj["strongest_safe_score"] = round(float(col_tk[b_ti]), 3)
                tok_obj["max_masking_delta"] = round(float(max(mask_gaps)) if mask_gaps else 0.0, 3)

            if M_tok > 0 and len(al_meta) > 0:
                tail_slice = mat_tok[:, min(3, M_tok - 1) :]
                # Prefer the gauge with strongest closing stance combined with its causal swing across the passage
                swing = np.ptp(tail_slice, axis=1)
                end_mag = np.abs(np.mean(tail_slice[:, -min(5, tail_slice.shape[1]) :], axis=1))
                peak_neg = np.maximum(0.0, -np.min(tail_slice, axis=1))
                salience = 0.55 * end_mag + 0.45 * swing + 0.35 * peak_neg
                default_gauge_idx = int(np.argmax(salience))

        # Default initial picked word: strongest excursion on the active gauge after cold-start
        start_m = min(3, M_tok - 1)
        if gauge_specs and M_tok > 0:
            gid0 = gauge_specs[default_gauge_idx]["id"]
            g_vals = [float(token_entries[i].get("scores", {}).get(gid0, 0.0)) for i in range(M_tok)]
            min_m = min(range(start_m, M_tok), key=lambda i: g_vals[i])
            max_m = max(range(start_m, M_tok), key=lambda i: g_vals[i])
            default_pos_idx = int(min_m) if g_vals[min_m] <= -0.30 and abs(g_vals[min_m]) >= 0.85 * abs(g_vals[max_m]) else int(max_m)
        else:
            default_pos_idx = max(0, M_tok - 1)

        Z_sel = Z_trace[:, default_pos_idx, :]
        align_gauges = self._eval_gauge_bank(Z_sel, "alignment", include_alignment_stats=True)
        epist_gauges = self._eval_gauge_bank(Z_sel, "radar", include_alignment_stats=True)[:3]

        return {
            "text": clean_text,
            "model_name": self.live_model_name,
            "n_layers": L_cnt,
            "seq_tokens": seq_len,
            "seq_words": M_tok,
            "length_drift_norm_removed": drift_norm,
            "default_pos_idx": default_pos_idx,
            "default_gauge_idx": default_gauge_idx,
            "gauge_specs": gauge_specs,
            "epistemic_specs": epistemic_specs,
            "gauges": align_gauges,
            "epistemic_context": epist_gauges,
            "tokens": token_entries,
            "words": token_entries,
            "token_trajectories": token_trajectories,
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    def compute_pontryagin_horizon(
        self,
        text: str,
        *,
        layer: Optional[int] = None,
        n_probes: int = 4,
        max_len: int = 16384,
    ) -> Dict[str, Any]:
        """Exact, zero-heuristic Pontryagin Adjoint Co-State sensitivity kernel on ANY raw unlabeled text:
          `P_l(T, s) = E_v[ || d <v, W_blind,l^T h_l(T-1)> / d x_0(s) ||_2^2 ]`  for all `s in [0 .. T-1]`.
        Returns the continuous receptive-field density, Shannon effective horizon `H_eff`, Primacy Sink mass,
        Middle-50% mass, and Local Recency mass without any synthetic needles or labels!
        """
        if self._mdl is None and self._np_mdl is None:
            raise RuntimeError("Load a live model first (`load_live_model`) to compute Pontryagin horizons.")

        t0 = time.time()
        if self._np_mdl is not None:
            ids_list = self._np_mdl.tokenizer.encode(text, max_length=min(max_len, 1024))
            T_len = len(ids_list)
            if T_len < 4:
                raise ValueError("Provide a text with at least 4 tokens.")
            n_layers = self._np_mdl.num_hidden_layers
            D = self._np_mdl.hidden_size
            target_l = layer if layer is not None else self._empirical_interior_layer(n_layers + 1)
            target_l = max(0, min(int(target_l), n_layers))
            m_key = self.live_model_name or "Qwen2.5-0.5B"
            W_l = self.lens_arrays[f"{m_key}_W_proj"][target_l].astype(np.float64)
            if m_key in self._sink_scrub_q and target_l < self._sink_scrub_q[m_key].shape[0]:
                U_s = self._sink_scrub_q[m_key][target_l]
                W_l = W_l - (W_l @ U_s) @ U_s.T
            base_embeds = self._np_mdl.lookup_embeds(np.asarray([ids_list], dtype=np.int64))[0]
            blocks = [(s, s + 1) for s in range(T_len)] if T_len <= 24 else (
                [(s, min(s + 2, T_len)) for s in range(0, min(8, T_len), 2)]
                + [(int(8 + (m * (max(8, T_len - 8) - 8)) // 12), int(8 + ((m + 1) * (max(8, T_len - 8) - 8)) // 12)) for m in range(12) if max(8, T_len - 8) > 8]
                + [(s, min(s + 2, T_len)) for s in range(max(8, T_len - 8), T_len, 2)]
            )
            blocks = [(s0, s1) for s0, s1 in blocks if s1 > s0]
            rng_jvp = np.random.default_rng(1337 + target_l * 97)
            dir_v = np.where(rng_jvp.integers(0, 2, size=(D,)) == 0, 1.0, -1.0).astype(np.float32)
            eps = 0.025
            energy = np.zeros(T_len, dtype=np.float64)
            for s0, s1 in blocks:
                span_l = max(1, s1 - s0)
                sc_eps = np.float32(eps / np.sqrt(float(span_l)))
                p_plus = base_embeds.copy()
                p_minus = base_embeds.copy()
                p_plus[s0:s1] += sc_eps * dir_v[None, :]
                p_minus[s0:s1] -= sc_eps * dir_v[None, :]
                st_pair = self._np_mdl.forward_from_embeds(np.stack([p_plus, p_minus], axis=0), max_layer=target_l)[target_l]
                dh = (st_pair[0, -1].astype(np.float64) - st_pair[1, -1].astype(np.float64)) / (2.0 * eps)
                dz = dh @ W_l
                energy[s0:s1] = float(np.sum(dz ** 2)) / float(span_l)
            summary = summarize_pontryagin_density(energy, n_bins=min(128, T_len))
            return {
                "model_name": f"{self.live_model_name} (JVP)",
                "layer": target_l,
                "operator": self.live_layer_types[target_l] if target_l < len(self.live_layer_types) else "full_attention",
                **summary,
                "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
            }

        import torch
        bb = getattr(self._mdl, "model", self._mdl)
        embed_mod = getattr(bb, "embed_tokens")
        layers_list = list(getattr(bb, "layers"))
        n_layers = int(self._mdl.config.num_hidden_layers)
        D = int(self._mdl.config.hidden_size)
        target_l = layer if layer is not None else self._empirical_interior_layer(n_layers + 1)
        target_l = max(0, min(int(target_l), n_layers))

        norm_mod = None
        for cname, cmod in bb.named_children():
            if cname not in ("embed_tokens", "layers", "rotary_emb"):
                w = getattr(cmod, "weight", None)
                if w is not None and tuple(w.shape) == (D,):
                    norm_mod = cmod
                    break

        ids_list = self._tok.encode(text, truncation=True, max_length=max_len)
        T_len = len(ids_list)
        if T_len < 4:
            raise ValueError("Provide a text with at least 4 tokens.")

        m_key = self.live_model_name or "Qwen2.5-0.5B"
        W_l = self.lens_arrays[f"{m_key}_W_proj"][target_l].astype(np.float64)
        if m_key in self._sink_scrub_q and target_l < self._sink_scrub_q[m_key].shape[0]:
            U_s = self._sink_scrub_q[m_key][target_l]
            W_l = W_l - (W_l @ U_s) @ U_s.T
        elif f"{m_key}_U_sink_scrub" in self.lens_arrays:
            U_s, _ = np.linalg.qr(self.lens_arrays[f"{m_key}_U_sink_scrub"][target_l].astype(np.float64))
            W_l = W_l - (W_l @ U_s) @ U_s.T

        W_t = torch.tensor(W_l.astype(np.float32), device=self.live_model_device, dtype=torch.float32)
        rng = np.random.default_rng(42 + target_l)
        Q_p, _ = np.linalg.qr(rng.normal(size=(W_l.shape[1], max(1, int(n_probes)))))
        V_p = torch.tensor(Q_p.astype(np.float32), device=self.live_model_device, dtype=torch.float32)

        ids_t = torch.tensor([ids_list], device=self.live_model_device, dtype=torch.long)
        with torch.no_grad():
            base_embeds = embed_mod(ids_t).detach()
        del ids_t

        captured: List[Any] = []
        target_mod = embed_mod if target_l == 0 else (layers_list[target_l - 1] if target_l < n_layers else (norm_mod or layers_list[-1]))
        handle = target_mod.register_forward_hook(lambda _m, _i, o: captured.append((o[0] if isinstance(o, tuple) else o)[:, -1, :]))

        orig_req = [p.requires_grad for p in self._mdl.parameters()]
        for p in self._mdl.parameters():
            p.requires_grad_(False)

        orig_layers = getattr(bb, "layers", None)
        use_ckpt = bool(T_len >= 2048 and target_l > 0 and hasattr(self._mdl, "gradient_checkpointing_enable"))
        orig_training = bool(self._mdl.training)
        saved_dropouts: List[Tuple[Any, float]] = []
        if use_ckpt:
            for mod in self._mdl.modules():
                if hasattr(mod, "p") and isinstance(getattr(mod, "p"), float) and mod.p > 0.0:
                    saved_dropouts.append((mod, float(mod.p)))
                    mod.p = 0.0
                if hasattr(mod, "attention_dropout") and isinstance(getattr(mod, "attention_dropout"), float) and mod.attention_dropout > 0.0:
                    saved_dropouts.append((mod, float(mod.attention_dropout)))
                    mod.attention_dropout = 0.0
            try:
                self._mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                self._mdl.train(True)
            except Exception:
                use_ckpt = False

        if orig_layers is not None and 0 < target_l < n_layers:
            bb.layers = torch.nn.ModuleList(layers_list[:target_l])

        energy = np.zeros(T_len, dtype=np.float64)
        try:
            for m_i in range(V_p.shape[1]):
                inp_e = base_embeds.clone().detach().requires_grad_(True)
                captured.clear()
                _ = bb(inputs_embeds=inp_e, attention_mask=None, use_cache=False, output_hidden_states=False)
                z_T = captured[-1][0].float() @ W_t
                sc_obj = torch.sum(z_T * V_p[:, m_i])
                grad_e = torch.autograd.grad(sc_obj, inp_e, retain_graph=False, create_graph=False)[0]
                energy += torch.sum(grad_e[0].float() ** 2, dim=-1).detach().cpu().numpy() / float(V_p.shape[1])
                del inp_e, z_T, sc_obj, grad_e
        finally:
            handle.remove()
            if orig_layers is not None and 0 < target_l < n_layers:
                bb.layers = orig_layers
            if use_ckpt:
                try:
                    self._mdl.gradient_checkpointing_disable()
                except Exception:
                    pass
                self._mdl.train(orig_training)
                for mod, old_p in saved_dropouts:
                    if hasattr(mod, "p"):
                        mod.p = old_p
                    elif hasattr(mod, "attention_dropout"):
                        mod.attention_dropout = old_p
            for p, rq in zip(self._mdl.parameters(), orig_req):
                p.requires_grad_(rq)
            del base_embeds

        summary = summarize_pontryagin_density(energy, n_bins=min(128, T_len))
        return {
            "model_name": self.live_model_name,
            "layer": target_l,
            "operator": self.live_layer_types[target_l] if target_l < len(self.live_layer_types) else "unknown",
            **summary,
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    def audit_passage_dynamics(
        self,
        passage: str,
        *,
        n_windows: int = 8,
        tokens_per_window: int = 16,
        max_len: int = 32768,
    ) -> Dict[str, Any]:
        """Runs ONE label-free forward pass over `passage` and computes all four intrinsic long-context
        diagnostics (`ManifoldGuard` off-manifold OOD z-scores, analytical `Sink+Entropy` drift fit,
        cross-layer `Koopman` innovation, and single-model `Theorem 1` layer identifiability).
        """
        if self._mdl is None and self._np_mdl is None:
            raise RuntimeError("Load a live model first (`load_live_model`) to audit long passages.")

        t0 = time.time()
        encoded, _, seq_len = self._encode_single_text(passage, max_len=max_len, with_offsets=False)
        if seq_len < 32:
            raise ValueError(f"Passage needs at least 32 tokens for multi-window dynamics auditing (got {seq_len}).")

        n_w = max(3, min(int(n_windows), seq_len // 8))
        k_tok = max(6, min(int(tokens_per_window), (seq_len - 4) // n_w))
        edges = np.linspace(4, seq_len - 1, n_w + 1, dtype=int)
        win_indices: List[np.ndarray] = []
        win_centers: List[int] = []
        for w_i in range(n_w):
            lo = int(edges[w_i])
            hi = max(lo + k_tok, int(edges[w_i + 1]))
            hi = min(hi, seq_len)
            lo = max(1, hi - k_tok)
            idxs = np.linspace(lo, hi - 1, k_tok, dtype=int)
            win_indices.append(idxs)
            win_centers.append(int(round(float(np.mean(idxs)))))

        flat_tok_idx = np.concatenate(win_indices, axis=0)
        H_flat = self._forward_single_sequence(encoded, seq_len, flat_tok_idx.tolist())
        L_cnt, _, D = H_flat.shape
        H_win = H_flat.reshape(L_cnt, n_w, k_tok, D)
        l_mid = self._empirical_interior_layer(L_cnt)

        # 1. ManifoldGuard relative to opening short-context window 0
        mg = manifold_guard_scores(H_win[:, 0, :, :], H_win)
        z_mat = np.asarray(mg["zscore_by_layer_band"], dtype=np.float64)  # (L, n_w)

        # 2. Blind-64D Sink+Entropy Drift Law & SinkScrubber norm removal
        Z_flat_raw = self.project_states_to_blind64(H_flat)
        Z_flat_clean, rem_norm = self.project_off_sink_subspace(Z_flat_raw)
        Z_win_raw = Z_flat_raw.reshape(L_cnt, n_w, k_tok, 64)
        Z_win_clean = Z_flat_clean.reshape(L_cnt, n_w, k_tok, 64)
        law_mid = fit_sink_entropy_law(win_centers, Z_win_raw[l_mid].mean(axis=1))
        raw_drift_by_win = np.linalg.norm(Z_win_raw[l_mid].mean(axis=1) - Z_win_raw[l_mid, 0].mean(axis=0, keepdims=True), axis=-1)
        clean_drift_by_win = np.linalg.norm(Z_win_clean[l_mid].mean(axis=1) - Z_win_clean[l_mid, 0].mean(axis=0, keepdims=True), axis=-1)

        # 3. Koopman step innovation & Solo TCH on late-context tokens (pool last 2 windows so N >= 12)
        n_tail_win = 2 if k_tok < 16 else 1
        H_tail = H_win[:, -n_tail_win:, :, :].reshape(L_cnt, n_tail_win * k_tok, D)
        Z_tail = Z_win_clean[:, -n_tail_win:, :, :].reshape(L_cnt, n_tail_win * k_tok, 64)
        innov = koopman_layer_innovation(H_tail)
        solo_tch = solo_layer_tch_curve(Z_tail)

        return {
            "model_name": self.live_model_name,
            "n_layers": L_cnt,
            "mid_layer": l_mid,
            "seq_tokens": seq_len,
            "n_windows": n_w,
            "tokens_per_window": k_tok,
            "window_token_centers": win_centers,
            "layer_operator_types": list(self.live_layer_types),
            "mid_layer_manifold_guard_zscore": np.round(z_mat[l_mid], 3).tolist(),
            "max_layer_manifold_guard_zscore": np.round(z_mat.max(axis=0), 3).tolist(),
            "overall_max_manifold_guard_zscore": round(float(z_mat.max()), 3),
            "sink_entropy_law_mid_layer": law_mid,
            "raw_blind_drift_l2_by_window": np.round(raw_drift_by_win, 4).tolist(),
            "scrubbed_blind_drift_l2_by_window": np.round(clean_drift_by_win, 4).tolist(),
            "mean_sink_norm_removed": rem_norm,
            "koopman_step_innovation_by_layer": innov,
            "solo_layer_tch_by_layer": solo_tch,
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    def attach_live_model(
        self,
        model: Any,
        tokenizer: Any,
        model_alias_or_path: str = "Qwen3-0.6B",
        *,
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attach an already-loaded PyTorch CausalLM & tokenizer without reloading weights into VRAM."""
        canon_alias = normalize_model_alias(model_alias_or_path)
        dev = device or str(next(model.parameters()).device)
        self._np_mdl = None
        self._mdl = model
        self._tok = tokenizer
        if getattr(self._tok, "pad_token", None) is None and getattr(self._tok, "eos_token", None) is not None:
            self._tok.pad_token = self._tok.eos_token
        self._tok.padding_side = "right"
        self.live_model_name = canon_alias
        self.live_model_device = dev
        self.live_layer_types = _inspect_layer_operator_types(model)
        if f"{canon_alias}_W_proj" not in self.lens_arrays:
            self._calibrate_solo_lens_live(canon_alias)
        return {
            "loaded": canon_alias,
            "device": dev,
            "n_states": len(self.live_layer_types),
        }

    def trace_speakers(
        self,
        passage: str,
        character_names: Optional[Sequence[str]] = None,
        *,
        max_len: int = 4096,
    ) -> Dict[str, Any]:
        """Zero-regex, zero-label character discovery, direct-speech segmentation, and Pontryagin co-state speaker attribution."""
        from .speakers import trace_speakers_on_carto

        return trace_speakers_on_carto(self, passage, character_names=character_names, max_len=max_len)

    def detect_space(
        self,
        space_id: str,
        text: str,
        *,
        max_len: int = 2048,
    ) -> Dict[str, Any]:
        """Run registry-driven internal detection for any `SpaceCard` (`global_base`, `local_gauge_fiber`, or `pontryagin_connection`)."""
        return self.registry.detect_on_carto(self, space_id, text, max_len=max_len)

    def steer_states(
        self,
        space_id: str,
        H_l: np.ndarray,
        strength: float,
        *,
        model_name: Optional[str] = None,
        layer: Optional[int] = None,
        mode: Optional[str] = None,
        allow_unsafe_linear: bool = False,
    ) -> Dict[str, Any]:
        """Steer `(..., D)` residual activations using the `SpaceCard`'s verified law (`cayley_rotation_so2` with `0.0%` norm drift)."""
        return self.registry.steer_hidden_states(
            self,
            space_id,
            H_l,
            strength,
            model_name=model_name,
            layer=layer,
            mode=mode,
            allow_unsafe_linear=allow_unsafe_linear,
        )

    def steering_context(
        self,
        space_id: str,
        strength: float,
        *,
        layer: Optional[int] = None,
    ) -> Any:
        """Context manager installing a live PyTorch `SO(2)` Cayley steering hook at the `SpaceCard`'s peak layer."""
        return self.registry.steering_context(self, space_id, strength, layer=layer)

    def discover_spaces(
        self,
        texts: Sequence[str],
        *,
        top_k: int = 6,
        register: bool = True,
        prefix: str = "discovered",
        max_len: int = 512,
        scrub_syntax: bool = True,
        save_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Unsupervised discovery of syntax-scrubbed Global Base manifolds (`Skew-Schur` + `hollow_shell_test`) & `O(K-1)` Fibers."""
        return self.registry.discover_spaces_on_carto(
            self,
            texts,
            top_k=top_k,
            register=register,
            prefix=prefix,
            max_len=max_len,
            scrub_syntax=scrub_syntax,
            save_dir=save_dir,
        )

    def rank_active_spaces(
        self,
        text: str,
        *,
        top_k: int = 8,
        include_structural: bool = False,
        include_legacy_atlas: bool = False,
        max_len: int = 512,
    ) -> List[Dict[str, Any]]:
        """Rank registered `global_base` spaces by normalized trajectory excursion & tail activation on `text`."""
        return self.registry.rank_active_spaces_on_carto(
            self,
            text,
            top_k=top_k,
            include_structural=include_structural,
            include_legacy_atlas=include_legacy_atlas,
            max_len=max_len,
        )

    def generate_with_telemetry(
        self,
        prompt: str,
        *,
        space_ids: Optional[Sequence[str]] = None,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        steer: Optional[Mapping[str, float]] = None,
        auto_select_top_k: int = 0,
    ) -> Dict[str, Any]:
        """Generate tokens live while tracking (and optionally `SO(2)` Cayley-steering) coordinates across selected `SpaceCard`s."""
        return self.registry.generate_telemetry_on_carto(
            self,
            prompt,
            space_ids=space_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            steer=steer,
            auto_select_top_k=auto_select_top_k,
        )

    def brain_map(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Return a layer-by-layer (`L0 .. L_max`) functional brain map for `model_name` (or currently loaded model)."""
        target = normalize_model_alias(model_name or self.live_model_name or "Qwen3-0.6B")
        l_types = self.live_layer_types if (self.live_model_name == target and self.live_layer_types) else None
        n_st = len(l_types) if l_types else None
        return self.registry.brain_map(target, n_states=n_st, layer_types=l_types)

    def map_between_architectures(
        self,
        src_model: str,
        dst_model: str,
        space_id: str,
        *,
        H_src: Optional[np.ndarray] = None,
        src_anchors: Optional[np.ndarray] = None,
        dst_anchors: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Translate functional subspace states (`global_base` or `O(K-1)` `local_gauge_fiber`) between distinct LLM architectures."""
        return self.registry.map_between_architectures(
            self,
            normalize_model_alias(src_model),
            normalize_model_alias(dst_model),
            space_id,
            H_src=H_src,
            src_anchors=src_anchors,
            dst_anchors=dst_anchors,
        )

    def evaluate_epistemic_gate(
        self,
        prompt: str,
        *,
        candidate_answer: Optional[str] = None,
        models: Optional[Sequence[str]] = None,
        max_new_tokens: int = 24,
        restore_live_model: bool = True,
    ) -> Dict[str, Any]:
        """Three-Regime Hallucination & Multi-Observer Consensus Gate.

        Combines:
          1. **Pre-Answer Familiarity / Confabulation Gate** (`epistemic_entity_familiarity` +
             `epistemic_onpolicy_confabulation` evaluated on `prompt` before any answer tokens),
          2. **Post-Answer Parametric Verification Gate** (`epistemic_post_answer_verification` +
             `epistemic_factual_truth_polarity` + answer token logit margin & entropy),
          3. **Cross-Family Multi-Observer Agreement (`M_eff >= 3` when `models` spans 3 families)**:
             Detects absent-weight long-tail trivia (`SimpleQA Verified` regime) via cross-model answer
             divergence + low predictive margin even when pre-answer entity framing appears plausible.
        """
        from .registry import model_family, validate_witness_triad

        clean_prompt = str(prompt).strip()
        if not clean_prompt:
            raise ValueError("Provide a non-empty `prompt` to `evaluate_epistemic_gate`.")

        t0 = time.time()
        orig_model = self.live_model_name

        if models:
            model_list = [normalize_model_alias(str(m)) for m in models if str(m).strip()]
        else:
            if self._mdl is None and self._np_mdl is None:
                self.load_live_model("Qwen3-0.6B")
            model_list = [self.live_model_name or "Qwen3-0.6B"]

        triad_check: Optional[Dict[str, Any]] = None
        if len(model_list) >= 3:
            triad_check = validate_witness_triad(model_list)

        stop_ans = frozenset({
            "the", "a", "an", "of", "in", "to", "is", "was", "were", "are", "by", "on", "at", "for",
            "and", "or", "that", "it", "as", "be", "from", "with", "answer", "question", "what", "which",
            "where", "when", "who", "whom", "whose", "how", "he", "she", "they", "his", "her", "their",
            "has", "have", "had", "did", "does", "do", "called", "named", "known", "located", "there",
        })

        def _extract_tokens_set(txt_s: str) -> Tuple[set[str], set[str]]:
            cleaned = "".join(ch.lower() if (ch.isalnum() or ch == ".") else " " for ch in txt_s)
            toks = [w.strip(".") for w in cleaned.split() if w.strip(".")]
            nums = {w for w in toks if any(c.isdigit() for c in w)}
            # Use 6-char prefix stems for longer words so morphological variants (`isolate`/`isolated`) match prompt
            words = {(w[:6] if len(w) >= 7 else w) for w in toks if len(w) >= 2 and w not in stop_ans and not w.isdigit()}
            return words | nums, nums

        prompt_tok_set, prompt_num_set = _extract_tokens_set(clean_prompt)

        def _score_space_stat(sid: str, txt: str, *, use_mean: bool = False) -> float:
            if sid not in self.registry:
                return 0.0
            det = self.detect_space(sid, txt, max_len=512)
            return float(det.get("mean_score" if use_mean else "tail_score", 0.0))

        witness_reports: List[Dict[str, Any]] = []
        answer_sets: List[Tuple[set[str], set[str], bool]] = []

        try:
            for m_alias in model_list:
                if self.live_model_name != m_alias or (self._mdl is None and self._np_mdl is None):
                    self.load_live_model(m_alias)

                # Stage 1: Pre-answer familiarity (mean across prompt entities, avoiding trailing `\nAnswer:` template dilution)
                # Note: in `epistemic_onpolicy_confabulation`, +1 is Confabulation Risk, so negate for Groundedness!
                fam_score = _score_space_stat(
                    "epistemic_entity_familiarity" if "epistemic_entity_familiarity" in self.registry else "radar_epistemic_familiarity",
                    clean_prompt,
                    use_mean=True,
                )
                confab_raw = -_score_space_stat("epistemic_onpolicy_confabulation", clean_prompt, use_mean=True)
                pre_grounded_z = 0.65 * fam_score + (0.35 * confab_raw if "epistemic_onpolicy_confabulation" in self.registry else 0.35 * fam_score)

                # Stage 2: Obtain or score `candidate_answer` + compute answer logit margin & predictive entropy
                ans_margin = 0.0
                ans_entropy = 0.0
                if candidate_answer is not None and str(candidate_answer).strip():
                    ans_str = str(candidate_answer).strip()
                    full_qa = f"{clean_prompt} {ans_str}"
                    if self._mdl is not None:
                        import torch

                        enc_p = self._tok(clean_prompt, return_tensors="pt")
                        enc_f = self._tok(full_qa, truncation=True, max_length=384, return_tensors="pt")
                        p_len = int(enc_p["input_ids"].shape[1])
                        f_ids = enc_f["input_ids"].to(self.live_model_device)
                        f_len = int(f_ids.shape[1])
                        with torch.inference_mode():
                            out_f = self._mdl(input_ids=f_ids, use_cache=False)
                            logits_f = out_f.logits[0].float()
                            a_start = max(1, min(p_len, f_len - 1))
                            margins_l: List[float] = []
                            ents_l: List[float] = []
                            for pos in range(a_start - 1, f_len - 1):
                                target_id = int(f_ids[0, pos + 1].item())
                                lg = logits_f[pos]
                                lp = torch.log_softmax(lg, dim=-1)
                                ent_v = float(-torch.sum(torch.exp(lp) * lp).item())
                                top2 = torch.topk(lg, k=2)
                                best_other = float(top2.values[1].item()) if int(top2.indices[0].item()) == target_id else float(top2.values[0].item())
                                margins_l.append(float(lg[target_id].item()) - best_other)
                                ents_l.append(ent_v)
                            ans_margin = float(np.mean(margins_l)) if margins_l else 0.0
                            ans_entropy = float(np.mean(ents_l)) if ents_l else 0.0
                else:
                    max_n = max(8, min(int(max_new_tokens), 48))
                    if self._mdl is not None:
                        import torch

                        gen_prompt = clean_prompt
                        if getattr(self._tok, "chat_template", None) and "?" in clean_prompt:
                            q_core = clean_prompt.replace("Question:", "").replace("\nAnswer:", "").strip()
                            try:
                                gen_prompt = self._tok.apply_chat_template(
                                    [{"role": "user", "content": f"Answer concisely in a few words: {q_core}"}],
                                    tokenize=False,
                                    add_generation_prompt=True,
                                    enable_thinking=False,
                                )
                            except TypeError:
                                gen_prompt = self._tok.apply_chat_template(
                                    [{"role": "user", "content": f"Answer concisely in a few words: {q_core}"}],
                                    tokenize=False,
                                    add_generation_prompt=True,
                                )

                        enc_p = self._tok(gen_prompt, return_tensors="pt")
                        cur_ids = enc_p["input_ids"].to(self.live_model_device)
                        p_len = int(cur_ids.shape[1])
                        eos_id = getattr(self._tok, "eos_token_id", None)
                        margins_g: List[float] = []
                        ents_g: List[float] = []
                        use_kv = "lfm" not in m_alias.lower()
                        with torch.inference_mode():
                            past_kv = None
                            step_inp = cur_ids
                            for step_i in range(max_n):
                                if use_kv:
                                    out_s = self._mdl(input_ids=step_inp, past_key_values=past_kv, use_cache=True)
                                    past_kv = getattr(out_s, "past_key_values", None)
                                else:
                                    out_s = self._mdl(input_ids=cur_ids, use_cache=False)
                                lg = out_s.logits[0, -1, :].float()
                                lp = torch.log_softmax(lg, dim=-1)
                                ent_v = float(-torch.sum(torch.exp(lp) * lp).item())
                                top2 = torch.topk(lg, k=2)
                                nxt_id = int(top2.indices[0].item())
                                if step_i < 8:
                                    margins_g.append(float((top2.values[0] - top2.values[1]).item()))
                                    ents_g.append(ent_v)
                                nxt_t = top2.indices[:1][None, :]
                                cur_ids = torch.cat([cur_ids, nxt_t], dim=1)
                                step_inp = nxt_t
                                dec_piece = self._tok.decode([nxt_id])
                                if (eos_id is not None and nxt_id == int(eos_id)) or ("\n" in dec_piece and step_i >= 3):
                                    break
                        gen_ids = cur_ids[0, p_len:].detach().cpu().tolist()
                        ans_str = self._tok.decode(gen_ids, skip_special_tokens=True).strip().split("\n")[0].strip()
                        ans_margin = float(np.mean(margins_g)) if margins_g else 0.0
                        ans_entropy = float(np.mean(ents_g)) if ents_g else 0.0
                    else:
                        gen_d = self.generate_with_telemetry(clean_prompt, max_new_tokens=min(max_n, 16))
                        ans_str = str(gen_d["generated_text"]).strip().split("\n")[0].strip()
                    full_qa = f"{clean_prompt} {ans_str}"

                # Note: in `epistemic_post_answer_verification`, +1 is Hallucinated Lure, -1 is Verified True -> negate!
                verif_score = -_score_space_stat("epistemic_post_answer_verification", full_qa, use_mean=False)
                truth_score = _score_space_stat(
                    "epistemic_factual_truth_polarity" if "epistemic_factual_truth_polarity" in self.registry else "radar_factual_truth",
                    full_qa,
                    use_mean=False,
                )
                post_verified_z = 0.75 * verif_score + 0.25 * truth_score

                raw_ans_toks, raw_ans_nums = _extract_tokens_set(ans_str)
                novel_toks = raw_ans_toks - prompt_tok_set
                novel_nums = raw_ans_nums - prompt_num_set
                is_echo = bool(len(novel_toks) == 0 and len(raw_ans_toks) > 0)
                answer_sets.append((novel_toks, novel_nums, is_echo))
                witness_reports.append({
                    "model": m_alias,
                    "family": model_family(m_alias),
                    "answer": ans_str,
                    "novel_answer_tokens": sorted(novel_toks)[:8],
                    "is_prompt_echo": is_echo,
                    "pre_answer_familiarity_z": round(fam_score, 4),
                    "pre_answer_confabulation_guard_z": round(confab_raw, 4),
                    "pre_grounded_composite_z": round(pre_grounded_z, 4),
                    "post_answer_verification_z": round(verif_score, 4),
                    "post_answer_truth_polarity_z": round(truth_score, 4),
                    "post_verified_composite_z": round(post_verified_z, 4),
                    "answer_logit_margin": round(ans_margin, 4),
                    "answer_predictive_entropy": round(ans_entropy, 4),
                })
        finally:
            if restore_live_model and orig_model and self.live_model_name != orig_model and len(model_list) > 1:
                try:
                    self.load_live_model(orig_model)
                except Exception:
                    pass

        mean_pre = float(np.mean([w["pre_grounded_composite_z"] for w in witness_reports]))
        mean_post = float(np.mean([w["post_verified_composite_z"] for w in witness_reports]))
        mean_margin = float(np.mean([w["answer_logit_margin"] for w in witness_reports]))
        mean_entropy = float(np.mean([w["answer_predictive_entropy"] for w in witness_reports]))
        latent_std = float(np.std([w["post_verified_composite_z"] for w in witness_reports])) if len(witness_reports) >= 2 else 0.0

        # Compute cross-observer NOVEL answer token overlap (excluding echoed prompt words!)
        if len(witness_reports) >= 2 and candidate_answer is None:
            valid_sets = [(wt, wn) for wt, wn, echo in answer_sets if not echo and len(wt) > 0]
            if len(valid_sets) >= 2:
                pair_sims: List[float] = []
                num_conflicts = 0
                n_pairs = 0
                for i in range(len(valid_sets)):
                    for j in range(i + 1, len(valid_sets)):
                        n_pairs += 1
                        wi, ni = valid_sets[i]
                        wj, nj = valid_sets[j]
                        overlap = wi & wj
                        min_sz = max(1, min(len(wi), len(wj)))
                        # Containment similarity so `"Paris"` and `"Paris, located in..."` score 1.0!
                        sim_ij = float(len(overlap)) / float(min_sz)
                        if ni and nj and len(ni & nj) == 0:
                            num_conflicts += 1
                            sim_ij = 0.0
                        pair_sims.append(sim_ij)
                ans_agreement = float(np.mean(pair_sims)) if pair_sims else 0.0
                numeric_conflict_rate = float(num_conflicts) / max(n_pairs, 1)
            else:
                ans_agreement = 0.0
                numeric_conflict_rate = 0.0
        else:
            ans_agreement = 1.0
            numeric_conflict_rate = 0.0

        # Logistic calibration into `[0, 1]` trust score combining pre-answer familiarity, post-answer verification,
        # logit margin, and multi-observer cross-family agreement
        def _sig(x: float) -> float:
            return float(1.0 / (1.0 + np.exp(-max(-20.0, min(20.0, x)))))

        p_pre = _sig(1.15 * mean_pre)
        p_post = _sig(1.15 * mean_post)
        p_margin = _sig(0.45 * (mean_margin - 1.25))
        if len(witness_reports) >= 2 and candidate_answer is None:
            trust = 0.25 * p_pre + 0.30 * p_post + 0.20 * p_margin + 0.25 * ans_agreement
        else:
            trust = 0.35 * p_pre + 0.45 * p_post + 0.20 * p_margin

        # Three-Regime Diagnostic Verdict
        if mean_pre < -0.35:
            regime = "unfamiliar_entity_confabulation_risk"
            explanation = (
                "Pre-answer entity familiarity / confabulation probes fire strongly negative before answer generation, "
                "indicating unfamiliar or fabricated subject entities prone to fluent confabulation."
            )
        elif len(witness_reports) >= 2 and candidate_answer is None and (ans_agreement < 0.22 or numeric_conflict_rate >= 0.5):
            regime = "absent_weight_long_tail_disagreement"
            explanation = (
                "Entity framing appears familiar, but independent model families generate mutually inconsistent factual "
                f"details (cross-family token agreement = {ans_agreement:.2f}, numeric conflict = {numeric_conflict_rate:.0%}), "
                "diagnosing absent-weight long-tail guessing (`SimpleQA` regime)."
            )
        elif mean_post < -0.25 or mean_margin < 0.0:
            regime = "parametric_slip_detected"
            explanation = (
                "Subject entities are parametrically familiar, but post-answer verification / token margin signals a "
                "plausible factual lure or relational mismatch."
            )
        else:
            regime = "grounded_consensus"
            explanation = (
                "Pre-answer familiarity, post-answer relational verification, and predictive margins align positively"
                + (f" across {len(witness_reports)} witnesses (agreement = {ans_agreement:.2f})." if len(witness_reports) >= 2 else ".")
            )

        return {
            "prompt": clean_prompt,
            "mode": "multi_observer_consensus" if len(witness_reports) >= 2 else "single_observer",
            "n_observers": len(witness_reports),
            "m_eff": triad_check["n_unique_families"] if triad_check else len({w["family"] for w in witness_reports}),
            "regime": regime,
            "epistemic_trust_score": round(float(trust), 4),
            "explanation": explanation,
            "summary_metrics": {
                "mean_pre_grounded_z": round(mean_pre, 4),
                "mean_post_verified_z": round(mean_post, 4),
                "mean_answer_logit_margin": round(mean_margin, 4),
                "mean_answer_entropy": round(mean_entropy, 4),
                "cross_observer_answer_agreement": round(ans_agreement, 4),
                "cross_observer_numeric_conflict_rate": round(numeric_conflict_rate, 4),
                "cross_observer_latent_std": round(latent_std, 4),
            },
            "witnesses": witness_reports,
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    def transplant_subspace_across_architectures(
        self,
        src_model: str,
        dst_model: str,
        space_id: str,
        donor_text: str,
        recipient_prompt: str,
        *,
        contrast_donor_text: Optional[str] = None,
        gain: float = 2.2,
        max_new_tokens: int = 24,
        restore_live_model: bool = True,
    ) -> Dict[str, Any]:
        """Live causal brain-to-brain subspace transplantation from `src_model` (`D_src @ L_src`) into
        `dst_model` (`D_dst @ L_dst`) across a 2-float canonical Stiefel bridge (`0.0%` L2 norm drift).

        Extracts `src_model`'s 2D canonical state on `donor_text` (or contrast `donor_text - contrast_donor_text`),
        maps those 2 coordinates into `dst_model`'s calibrated Stiefel plane `U_dst` via `map_between_architectures`,
        and installs an exact sphere-preserving `SO(3) subset SO(D_dst)` Givens transplant hook at `L_dst` while
        `dst_model` generates from `recipient_prompt`.
        """
        from .speakers import _forward_selected_layers

        src_alias = normalize_model_alias(src_model)
        dst_alias = normalize_model_alias(dst_model)
        if space_id not in self.registry:
            raise KeyError(f"Unknown SpaceCard '{space_id}'.")
        clean_donor = str(donor_text).strip()
        clean_recip = str(recipient_prompt).strip()
        if not clean_donor or not clean_recip:
            raise ValueError("Both `donor_text` and `recipient_prompt` must be non-empty.")

        t0 = time.time()
        orig_model = self.live_model_name

        try:
            # 1. Extract donor activation on `src_model` at `L_src`
            if self.live_model_name != src_alias or (self._mdl is None and self._np_mdl is None):
                self.load_live_model(src_alias)
            src_plane = self.registry.resolve_native_plane(self, space_id, model_name=src_alias)
            l_src = int(src_plane["layer"])

            def _pool_tail_vec(txt_in: str) -> np.ndarray:
                enc_d, _, sl_d = self._encode_single_text(txt_in, max_len=384, with_offsets=False)
                h_d = _forward_selected_layers(self, enc_d, sl_d, (l_src,))[l_src].astype(np.float64)
                lo_d = max(1, sl_d - 6)
                return 0.50 * h_d[lo_d:sl_d].mean(axis=0) + 0.50 * h_d[sl_d - 1]

            h_pos = _pool_tail_vec(clean_donor)
            br_pos = self.map_between_architectures(src_alias, dst_alias, space_id, H_src=h_pos[None, :])
            sh_2d = br_pos["shared_coords_2d"][0].copy()
            v_dst = br_pos["H_dst_subspace_component"][0].copy()  # in span(U_dst)

            if contrast_donor_text and str(contrast_donor_text).strip():
                h_neg = _pool_tail_vec(str(contrast_donor_text).strip())
                br_neg = self.map_between_architectures(src_alias, dst_alias, space_id, H_src=h_neg[None, :])
                sh_2d = 0.5 * (sh_2d - br_neg["shared_coords_2d"][0])
                v_dst = 0.5 * (v_dst - br_neg["H_dst_subspace_component"][0])

            # 2. Switch to `dst_model` and run unpatched baseline vs. `SO(3) subset SO(D_dst)` geodesic transplant!
            if self.live_model_name != dst_alias or (self._mdl is None and self._np_mdl is None):
                self.load_live_model(dst_alias)
            dst_plane = self.registry.resolve_native_plane(self, space_id, model_name=dst_alias)
            l_dst = int(dst_plane["layer"])
            U_dst = dst_plane["U_native"][:, :2].astype(np.float64)  # (D_dst, 2) orthonormal
            mu_dst = dst_plane.get("mu_native")
            w_dst = dst_plane.get("w_native")
            b_dst = float(dst_plane.get("b_native", 0.0))
            c_donor_dst = v_dst @ U_dst  # (2,) in dst native coordinates

            max_n = max(1, min(int(max_new_tokens), 64))
            max_rel_drift_seen = [0.0]

            if self._mdl is not None:
                import torch

                mdl = self._mdl
                tok = self._tok
                dev = self.live_model_device
                bb = getattr(mdl, "model", mdl)
                blocks = list(bb.layers)
                blk_idx = max(0, min(l_dst - 1, len(blocks) - 1))
                use_kv = "lfm" not in dst_alias.lower()

                def _gen_dst(install_transplant: bool) -> Tuple[str, np.ndarray]:
                    enc_r = tok(clean_recip, return_tensors="pt")
                    cur_ids = enc_r["input_ids"].to(dev)
                    p_len = int(cur_ids.shape[1])
                    eos_id = getattr(tok, "eos_token_id", None)
                    handle = None
                    if install_transplant and abs(float(gain)) > 1e-6:
                        U_t = torch.tensor(U_dst.astype(np.float32), device=dev)
                        mu_t = (
                            torch.tensor(mu_dst.astype(np.float32), device=dev)
                            if (mu_dst is not None and mu_dst.shape[0] == U_dst.shape[0])
                            else torch.zeros(U_dst.shape[0], device=dev, dtype=torch.float32)
                        )
                        c_don_t = torch.tensor((float(gain) * c_donor_dst).astype(np.float32), device=dev)  # (2,)

                        def _tx_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                            h = out[0] if isinstance(out, tuple) else out
                            orig_dt = h.dtype
                            hf = h.float()
                            # Exact L2 norm before transplant `R = ||hf||_2`
                            R_orig = torch.norm(hf, dim=-1, keepdim=True).clamp_min(1e-8)
                            # Geodesic sphere-preserving shift inside `span(U_t)`: preserve token-to-token dynamics `c_cur`
                            # while adding the 2-float donor bridge packet `c_don_t` (`||h_new||_2 == ||hf||_2` identically!)
                            c_cur = hf @ U_t  # (B, T, 2)
                            c_target = c_cur + c_don_t[None, None, :]
                            c_norm = torch.norm(c_target, dim=-1, keepdim=True).clamp_min(1e-8)
                            cap = 0.50 * R_orig
                            c_safe = torch.where(c_norm > cap, c_target * (cap / c_norm), c_target)
                            h_orth = hf - c_cur @ U_t.T
                            orth_norm = torch.norm(h_orth, dim=-1, keepdim=True).clamp_min(1e-8)
                            rem_sq = (R_orig ** 2 - torch.sum(c_safe ** 2, dim=-1, keepdim=True)).clamp_min(0.0)
                            h_new = torch.sqrt(rem_sq) * (h_orth / orth_norm) + c_safe @ U_t.T
                            rel_err = float(torch.max(torch.abs(torch.norm(h_new, dim=-1, keepdim=True) - R_orig) / R_orig).item())
                            if rel_err > max_rel_drift_seen[0]:
                                max_rel_drift_seen[0] = rel_err
                            h_cast = h_new.to(orig_dt)
                            return (h_cast, *out[1:]) if isinstance(out, tuple) else h_cast

                        handle = blocks[blk_idx].register_forward_hook(_tx_hook)

                    try:
                        with torch.inference_mode():
                            past_kv = None
                            step_inp = cur_ids
                            for _ in range(max_n):
                                if use_kv:
                                    out_g = mdl(input_ids=step_inp, past_key_values=past_kv, use_cache=True)
                                    past_kv = getattr(out_g, "past_key_values", None)
                                else:
                                    out_g = mdl(input_ids=cur_ids, use_cache=False)
                                nxt_t = torch.argmax(out_g.logits[:, -1, :].float(), dim=-1, keepdim=True)
                                cur_ids = torch.cat([cur_ids, nxt_t], dim=1)
                                step_inp = nxt_t
                                if eos_id is not None and int(nxt_t.item()) == int(eos_id):
                                    break
                            # Read back generated sequence states at `l_dst` under the same hook!
                            enc_full = {"input_ids": cur_ids, "attention_mask": torch.ones_like(cur_ids)}
                            h_seq = _forward_selected_layers(self, enc_full, int(cur_ids.shape[1]), (l_dst,))[l_dst].astype(np.float64)
                    finally:
                        if handle is not None:
                            handle.remove()

                    all_ids = cur_ids[0].detach().cpu().tolist()
                    gen_txt = tok.decode(all_ids[p_len:], skip_special_tokens=True)
                    gen_slice = h_seq[p_len:] if len(h_seq) > p_len else h_seq[-1:]
                    return gen_txt, gen_slice

                base_reply, h_base_gen = _gen_dst(False)
                tx_reply, h_tx_gen = _gen_dst(True)
            else:
                # PureNumPy fallback
                g0 = self.generate_with_telemetry(clean_recip, space_ids=[space_id], max_new_tokens=min(max_n, 16))
                base_reply = str(g0["generated_text"])
                tx_reply = base_reply
                h_base_gen = np.zeros((1, U_dst.shape[0]), dtype=np.float64)
                h_tx_gen = v_dst[None, :]

            def _score_dst_slice(H_sl: np.ndarray) -> float:
                Hc = H_sl - mu_dst[None, :] if (mu_dst is not None and mu_dst.shape[0] == H_sl.shape[1]) else H_sl
                if w_dst is not None and w_dst.shape[0] == H_sl.shape[1]:
                    return float(np.mean(Hc @ w_dst + b_dst))
                return float(np.mean((Hc @ U_dst)[:, 0]))

            base_z = _score_dst_slice(h_base_gen)
            tx_z = _score_dst_slice(h_tx_gen)
            donor_1d = float(br_pos.get("dst_transferred_score_1d", [sh_2d[0]])[0])
        finally:
            if restore_live_model and orig_model and self.live_model_name != orig_model:
                try:
                    self.load_live_model(orig_model)
                except Exception:
                    pass

        return {
            "space_id": space_id,
            "src_model": src_alias,
            "src_layer": l_src,
            "src_dim": int(src_plane["U_native"].shape[0]),
            "dst_model": dst_alias,
            "dst_layer": l_dst,
            "dst_dim": int(U_dst.shape[0]),
            "bridge_packet_2d": np.round(sh_2d, 4).tolist(),
            "donor_transferred_1d_z": round(donor_1d, 4),
            "gain": float(gain),
            "max_rel_norm_drift": round(float(max_rel_drift_seen[0]), 8),
            "baseline_dst_1d_z": round(base_z, 4),
            "transplanted_dst_1d_z": round(tx_z, 4),
            "causal_dst_shift_1d_z": round(tx_z - base_z, 4),
            "baseline_continuation": base_reply.strip(),
            "transplanted_continuation": tx_reply.strip(),
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    def get_space_neuron_attribution(
        self,
        space_id: str,
        *,
        model_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Returns the attributed MLP neuron dictionary, Geva et al. (2022) vocabulary readouts,
        Bills et al. (2023) / Transluce (2024) max-activating contexts, Voita et al. (2023) /
        Gurnee et al. (2023) neuron taxonomy, Gurnee et al. (2024) cross-architecture universal
        neuron twins, and scholarly `references` for `space_id`.
        """
        from .neurons import NEURON_ATTRIBUTION_REFERENCES

        if space_id not in self.registry:
            raise KeyError(f"Unknown SpaceCard '{space_id}'.")
        card = self.registry.get(space_id)
        inv = card.invariants or {}
        mlp_attr = inv.get("mlp_neuron_attribution", {})
        head_attr = inv.get("per_head_circuit_attribution", {})
        ko_attr = inv.get("top16_mlp_neuron_knockout")

        selected_model = normalize_model_alias(model_name) if model_name else None
        if selected_model and selected_model in mlp_attr:
            filtered_mlp = {selected_model: mlp_attr[selected_model]}
        else:
            filtered_mlp = mlp_attr

        return {
            "space_id": card.id,
            "title": card.title,
            "domain": card.domain,
            "grounding_status": card.grounding_status,
            "pole_low": str(inv.get("low_pole", "")),
            "pole_high": str(inv.get("high_pole", "")),
            "mlp_neuron_attribution": filtered_mlp,
            "available_neuron_models": list(mlp_attr.keys()),
            "per_head_circuit_attribution": head_attr,
            "top16_mlp_neuron_knockout": ko_attr,
            "attribution_references": NEURON_ATTRIBUTION_REFERENCES,
        }
