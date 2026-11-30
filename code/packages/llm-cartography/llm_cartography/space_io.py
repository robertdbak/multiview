"""Pickle-Free Modular `.carto.npz` Space Archive Format (`llm_cartography.space_io`).

Stores each mapped conceptual space, gauge fiber, Pontryagin connection, structural manifold,
or unidentified emergent geometric structure in its own standalone `.carto.npz` archive
(`allow_pickle=False`, `format_version="carto.space.v1"`):

  1. **`manifest_json`** (UTF-8 JSON scalar array):
     - Full `SpaceCard` metadata including `grounding_status`
       (`"verified_concept"` | `"partially_characterized"` | `"unidentified_structure"` | `"structural_manifold"`),
     - Rich, non-oversimplified scientific notes (`detailed_description`, `empirical_notes`,
       `observed_exemplars`, `confound_profile`, `open_questions`),
     - Per-model `ModelLayerCard` layer/operator tomograms (`birth_layer`, `peak_layer`,
       `named_peaks`, `operator_gate`, `ker_aout_drop`, `peak_auroc`, `final_auroc`),
     - Topological & witness verification receipts (`invariants`, `witness_receipt`).
  2. **Shared Cross-Architecture Geometry (`shared_*`)**:
     - `shared_V_blind64`: `(64, k)` `float32` orthonormal `Blind-64D` basis fallback for unseen models,
     - `shared_w_blind64`: `(64,)` `float32` + `shared_b_blind64`: `(1,)` `float32`,
     - `class_centroids_xy`: `(C, 2)` `float32` + `class_labels_json`,
     - `landmarks_xy`: `(M, 2)` `float32` + `landmark_cls`: `(M,)` `int32` + `landmark_labels_json`,
     - `sample_cloud_xy`: `(S, 2)` `float16` (+ optional `sample_cloud_3d`: `(S, 3)` `float16`)
       preserving empirical point-cloud geometry even when outside conceptual meaning is unknown.
  3. **Per-Model Gauge-Aligned Native Operators (`model__{alias}__*`)**:
     - `model__{alias}__U_native`: `(D_m, k)` `float16` Stiefel basis (`U^T U = I_k`) at `peak_layer`,
       scrubbed of `U_sink_scrub` (and `U_syntax` for conceptual spaces) and Procrustes-aligned to
       the shared canonical 2D/kD frame across all calibrated architectures,
     - `model__{alias}__w_native`: `(D_m,)` `float16` + `model__{alias}__b_native`: `(1,)` `float32`,
     - `model__{alias}__mu_native`: `(D_m,)` `float16` + `model__{alias}__coord_scale`: `(k,)` `float32`,
     - `model__{alias}__oof_curve`: `(L_m,)` `float32` + `model__{alias}__syntax_leak_curve`: `(L_m,)` `float32`,
     - Optional harmonic manifold chart arrays (`wavevectors`, `fwd_C`, `fwd_b`).

Lazy Header Design:
  `np.load(..., allow_pickle=False)` opens `.npz` zip members lazily, so `load_space_manifest_only`
  reads ONLY `manifest_json` (`< 0.2 ms` per file) without decompressing `(D_m, k)` weight matrices
  until `load_space_model_payload` or `load_space_shared_payload` is explicitly requested.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .registry import ModelLayerCard, SpaceCard

FORMAT_VERSION = "carto.space.v1"

VALID_GROUNDING_STATUSES: Tuple[str, ...] = (
    "verified_concept",
    "partially_characterized",
    "unidentified_structure",
    "structural_manifold",
)


def _model_prefix(model_alias: str) -> str:
    clean = str(model_alias).strip().replace("/", "__").replace(" ", "_")
    return f"model__{clean}__"


def _reorthonormalize_columns(U: np.ndarray) -> np.ndarray:
    """Re-orthonormalizes `float16`-stored Stiefel columns in `float64` while preserving column signs."""
    arr = np.asarray(U, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.size == 0:
        return arr
    Q, R = np.linalg.qr(arr, mode="reduced")
    diag = np.diag(R)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    return Q * signs[None, :]


def space_card_from_dict(d: Mapping[str, Any], *, source_path: Optional[str] = None) -> SpaceCard:
    """Reconstructs a typed `SpaceCard` (and nested `ModelLayerCard`s) from a parsed JSON manifest."""
    models_map: Dict[str, ModelLayerCard] = {}
    for m_name, mc_raw in (d.get("models") or {}).items():
        if isinstance(mc_raw, ModelLayerCard):
            models_map[str(m_name)] = mc_raw
            continue
        models_map[str(m_name)] = ModelLayerCard(
            model=str(mc_raw.get("model", m_name)),
            n_states=int(mc_raw.get("n_states", 1)),
            birth_layer=int(mc_raw.get("birth_layer", 1)),
            peak_layer=int(mc_raw.get("peak_layer", 1)),
            operator_gate=str(mc_raw.get("operator_gate", "any")),
            named_peaks={str(k): int(v) for k, v in (mc_raw.get("named_peaks") or {}).items()},
            peak_weights={str(k): float(v) for k, v in (mc_raw.get("peak_weights") or {}).items()},
            tap_layers=tuple(int(x) for x in (mc_raw.get("tap_layers") or ())),
            lookahead_offsets=tuple(int(x) for x in (mc_raw.get("lookahead_offsets") or (0,))),
            peak_auroc=float(mc_raw["peak_auroc"]) if mc_raw.get("peak_auroc") is not None else None,
            final_auroc=float(mc_raw["final_auroc"]) if mc_raw.get("final_auroc") is not None else None,
            ker_aout_drop=float(mc_raw["ker_aout_drop"]) if mc_raw.get("ker_aout_drop") is not None else None,
        )

    g_status = str(d.get("grounding_status", "verified_concept"))
    if g_status not in VALID_GROUNDING_STATUSES:
        g_status = "partially_characterized"

    raw_exemplars = d.get("observed_exemplars") or {}
    obs_ex: Dict[str, List[str]] = {
        str(k): [str(x) for x in v] for k, v in raw_exemplars.items() if isinstance(v, (list, tuple))
    }

    return SpaceCard(
        id=str(d["id"]),
        title=str(d["title"]),
        domain=str(d["domain"]),
        bundle_role=str(d.get("bundle_role", "global_base")),
        ambient_carrier=str(d.get("ambient_carrier", "Blind-64D")),
        gauge_group=str(d.get("gauge_group", "trivial_anchored")),
        topology=str(d.get("topology", "polarity_ray_1d")),
        steering_law=str(d.get("steering_law", "cayley_rotation_so2")),
        required_scrubbers=tuple(str(x) for x in (d.get("required_scrubbers") or ("U_sink_scrub",))),
        forbidden_actions=tuple(str(x) for x in (d.get("forbidden_actions") or ())),
        subspace_keys=tuple(str(x) for x in (d.get("subspace_keys") or ())),
        invariants=dict(d.get("invariants") or {}),
        witness_receipt=dict(d.get("witness_receipt") or {}),
        models=models_map,
        notes=str(d.get("notes", "")),
        grounding_status=g_status,
        detailed_description=str(d.get("detailed_description", "")),
        empirical_notes=tuple(str(x) for x in (d.get("empirical_notes") or ())),
        observed_exemplars=obs_ex,
        confound_profile=dict(d.get("confound_profile") or {}),
        open_questions=tuple(str(x) for x in (d.get("open_questions") or ())),
        source_path=source_path or (str(d["source_path"]) if d.get("source_path") else None),
    )


def save_space_carto_npz(
    path: Union[str, Path],
    card: SpaceCard,
    *,
    shared_payload: Optional[Mapping[str, Any]] = None,
    model_payloads: Optional[Mapping[str, Mapping[str, Any]]] = None,
    compressed: bool = True,
) -> Path:
    """Writes a standalone, pickle-free `.carto.npz` space archive (`allow_pickle=False`)."""
    out_path = Path(path)
    if not str(out_path).endswith(".carto.npz"):
        out_path = out_path.with_name(out_path.stem + ".carto.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = card.to_dict()
    manifest["format_version"] = FORMAT_VERSION
    manifest["calibrated_native_models"] = sorted((model_payloads or {}).keys())
    # Never bake volatile absolute build paths into portable manifests
    manifest.pop("source_path", None)

    arrays: Dict[str, np.ndarray] = {
        "format_version": np.asarray(FORMAT_VERSION, dtype=np.str_),
        "manifest_json": np.asarray(json.dumps(manifest, ensure_ascii=False, sort_keys=True), dtype=np.str_),
    }

    sp = dict(shared_payload or {})
    if "V_blind64" in sp and sp["V_blind64"] is not None:
        arrays["shared_V_blind64"] = _reorthonormalize_columns(np.asarray(sp["V_blind64"], dtype=np.float64)).astype(np.float32)
    if "w_blind64" in sp and sp["w_blind64"] is not None:
        arrays["shared_w_blind64"] = np.asarray(sp["w_blind64"], dtype=np.float32).reshape(-1)
    if "b_blind64" in sp and sp["b_blind64"] is not None:
        arrays["shared_b_blind64"] = np.asarray([float(sp["b_blind64"])], dtype=np.float32)

    if "class_centroids" in sp and sp["class_centroids"]:
        cc_list = list(sp["class_centroids"])
        xy_c = np.array([[float(c["x"]), float(c["y"])] for c in cc_list], dtype=np.float32)
        lbl_c = [str(c.get("label", f"Class {i}")) for i, c in enumerate(cc_list)]
        cls_c = np.array([int(c.get("cls", i)) for i, c in enumerate(cc_list)], dtype=np.int32)
        arrays["class_centroids_xy"] = xy_c
        arrays["class_centroid_ids"] = cls_c
        arrays["class_labels_json"] = np.asarray(json.dumps(lbl_c, ensure_ascii=False), dtype=np.str_)

    if "landmarks_2d" in sp and sp["landmarks_2d"]:
        lm_list = list(sp["landmarks_2d"])
        xy_l = np.array([[float(p["x"]), float(p["y"])] for p in lm_list], dtype=np.float32)
        cls_l = np.array([int(p.get("cls", 0)) for p in lm_list], dtype=np.int32)
        lbl_l = [str(p.get("label", "")) for p in lm_list]
        arrays["landmarks_xy"] = xy_l
        arrays["landmark_cls"] = cls_l
        arrays["landmark_labels_json"] = np.asarray(json.dumps(lbl_l, ensure_ascii=False), dtype=np.str_)

    if "sample_cloud_xy" in sp and sp["sample_cloud_xy"] is not None:
        arrays["sample_cloud_xy"] = np.asarray(sp["sample_cloud_xy"], dtype=np.float16)
    if "sample_cloud_3d" in sp and sp["sample_cloud_3d"] is not None:
        arrays["sample_cloud_3d"] = np.asarray(sp["sample_cloud_3d"], dtype=np.float16)

    for m_alias, mp in (model_payloads or {}).items():
        pfx = _model_prefix(m_alias)
        if "U_native" in mp and mp["U_native"] is not None:
            u_orth = _reorthonormalize_columns(np.asarray(mp["U_native"], dtype=np.float64))
            arrays[f"{pfx}U_native"] = u_orth.astype(np.float16)
        if "w_native" in mp and mp["w_native"] is not None:
            arrays[f"{pfx}w_native"] = np.asarray(mp["w_native"], dtype=np.float16).reshape(-1)
        if "b_native" in mp and mp["b_native"] is not None:
            arrays[f"{pfx}b_native"] = np.asarray([float(mp["b_native"])], dtype=np.float32)
        if "mu_native" in mp and mp["mu_native"] is not None:
            arrays[f"{pfx}mu_native"] = np.asarray(mp["mu_native"], dtype=np.float16).reshape(-1)
        if "coord_scale" in mp and mp["coord_scale"] is not None:
            arrays[f"{pfx}coord_scale"] = np.asarray(mp["coord_scale"], dtype=np.float32).reshape(-1)
        if "coord_shift" in mp and mp["coord_shift"] is not None:
            arrays[f"{pfx}coord_shift"] = np.asarray(mp["coord_shift"], dtype=np.float32).reshape(-1)
        if "layer" in mp and mp["layer"] is not None:
            arrays[f"{pfx}layer"] = np.asarray([int(mp["layer"])], dtype=np.int32)
        if "oof_curve" in mp and mp["oof_curve"] is not None:
            arrays[f"{pfx}oof_curve"] = np.asarray(mp["oof_curve"], dtype=np.float32).reshape(-1)
        if "syntax_leak_curve" in mp and mp["syntax_leak_curve"] is not None:
            arrays[f"{pfx}syntax_leak_curve"] = np.asarray(mp["syntax_leak_curve"], dtype=np.float32).reshape(-1)
        if "wavevectors" in mp and mp["wavevectors"] is not None:
            arrays[f"{pfx}wavevectors"] = np.asarray(mp["wavevectors"], dtype=np.float32)
        if "fwd_C" in mp and mp["fwd_C"] is not None:
            arrays[f"{pfx}fwd_C"] = np.asarray(mp["fwd_C"], dtype=np.float32)
        if "fwd_b" in mp and mp["fwd_b"] is not None:
            arrays[f"{pfx}fwd_b"] = np.asarray(mp["fwd_b"], dtype=np.float32)
        u_syn_arr = mp.get("U_syntax_all_layers") if mp.get("U_syntax_all_layers") is not None else mp.get("U_syntax_layer")
        if u_syn_arr is not None:
            # Used by `structural/surface_syntax_pos.carto.npz` to store all-layer `(L_m, D_m, r)` syntax bases
            arrays[f"{pfx}U_syntax_all_layers"] = np.asarray(u_syn_arr, dtype=np.float16)

    # Atomic write via temporary file in the same directory so live servers never read half-written `.npz`
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    with tmp_path.open("wb") as fh:
        if compressed:
            np.savez_compressed(fh, **arrays)
        else:
            np.savez(fh, **arrays)
    tmp_path.replace(out_path)
    return out_path


def load_space_manifest_only(path: Union[str, Path]) -> Tuple[SpaceCard, Dict[str, Any]]:
    """Fast header-only read (`allow_pickle=False`): loads `manifest_json` without touching tensor arrays."""
    p = Path(path).resolve()
    with np.load(p, allow_pickle=False) as zf:
        raw_json = str(zf["manifest_json"].item())
    manifest = json.loads(raw_json)
    card = space_card_from_dict(manifest, source_path=str(p))
    return card, manifest


def load_space_shared_payload(path: Union[str, Path]) -> Dict[str, Any]:
    """Loads shared `Blind-64D` fallback axes, landmarks, class centroids, and sample clouds from `<space>.carto.npz`."""
    p = Path(path).resolve()
    out: Dict[str, Any] = {}
    with np.load(p, allow_pickle=False) as zf:
        files = set(zf.files)
        if "shared_V_blind64" in files:
            out["V_blind64"] = _reorthonormalize_columns(zf["shared_V_blind64"].astype(np.float64))
        if "shared_w_blind64" in files:
            out["w_blind64"] = zf["shared_w_blind64"].astype(np.float64)
        if "shared_b_blind64" in files:
            out["b_blind64"] = float(zf["shared_b_blind64"].reshape(-1)[0])
        if "class_centroids_xy" in files and "class_labels_json" in files:
            xy_c = zf["class_centroids_xy"].astype(np.float64)
            lbls = json.loads(str(zf["class_labels_json"].item()))
            cids = zf["class_centroid_ids"].astype(np.int32) if "class_centroid_ids" in files else np.arange(len(lbls))
            out["class_centroids"] = [
                {"cls": int(cids[i]), "label": str(lbls[i]), "x": round(float(xy_c[i, 0]), 4), "y": round(float(xy_c[i, 1]), 4)}
                for i in range(min(len(lbls), len(xy_c)))
            ]
        if "landmarks_xy" in files and "landmark_labels_json" in files:
            xy_l = zf["landmarks_xy"].astype(np.float64)
            lbls_l = json.loads(str(zf["landmark_labels_json"].item()))
            cls_l = zf["landmark_cls"].astype(np.int32) if "landmark_cls" in files else np.zeros(len(lbls_l), dtype=np.int32)
            out["landmarks_2d"] = [
                {"x": round(float(xy_l[i, 0]), 4), "y": round(float(xy_l[i, 1]), 4), "label": str(lbls_l[i]), "cls": int(cls_l[i])}
                for i in range(min(len(lbls_l), len(xy_l)))
            ]
        if "sample_cloud_xy" in files:
            out["sample_cloud_xy"] = zf["sample_cloud_xy"].astype(np.float32)
        if "sample_cloud_3d" in files:
            out["sample_cloud_3d"] = zf["sample_cloud_3d"].astype(np.float32)
    return out


def load_space_model_payload(path: Union[str, Path], model_alias: str) -> Optional[Dict[str, Any]]:
    """Loads calibrated native operators (`U_native`, `w_native`, `mu_native`, curves) for `model_alias` if present."""
    p = Path(path).resolve()
    pfx = _model_prefix(model_alias)
    out: Dict[str, Any] = {}
    with np.load(p, allow_pickle=False) as zf:
        files = set(zf.files)
        has_any = any(f.startswith(pfx) for f in files)
        if not has_any:
            return None
        if f"{pfx}U_native" in files:
            out["U_native"] = _reorthonormalize_columns(zf[f"{pfx}U_native"].astype(np.float64))
        if f"{pfx}w_native" in files:
            out["w_native"] = zf[f"{pfx}w_native"].astype(np.float64).reshape(-1)
        if f"{pfx}b_native" in files:
            out["b_native"] = float(zf[f"{pfx}b_native"].reshape(-1)[0])
        if f"{pfx}mu_native" in files:
            out["mu_native"] = zf[f"{pfx}mu_native"].astype(np.float64).reshape(-1)
        if f"{pfx}coord_scale" in files:
            out["coord_scale"] = zf[f"{pfx}coord_scale"].astype(np.float64).reshape(-1)
        if f"{pfx}coord_shift" in files:
            out["coord_shift"] = zf[f"{pfx}coord_shift"].astype(np.float64).reshape(-1)
        if f"{pfx}layer" in files:
            out["layer"] = int(zf[f"{pfx}layer"].reshape(-1)[0])
        if f"{pfx}oof_curve" in files:
            out["oof_curve"] = zf[f"{pfx}oof_curve"].astype(np.float64).reshape(-1)
        if f"{pfx}syntax_leak_curve" in files:
            out["syntax_leak_curve"] = zf[f"{pfx}syntax_leak_curve"].astype(np.float64).reshape(-1)
        if f"{pfx}wavevectors" in files:
            out["wavevectors"] = zf[f"{pfx}wavevectors"].astype(np.float64)
        if f"{pfx}fwd_C" in files:
            out["fwd_C"] = zf[f"{pfx}fwd_C"].astype(np.float64)
        if f"{pfx}fwd_b" in files:
            out["fwd_b"] = zf[f"{pfx}fwd_b"].astype(np.float64)
        if f"{pfx}U_syntax_all_layers" in files:
            out["U_syntax_all_layers"] = zf[f"{pfx}U_syntax_all_layers"].astype(np.float64)
    return out


def load_space_carto_npz(path: Union[str, Path]) -> Dict[str, Any]:
    """Full loader returning `{'card': SpaceCard, 'manifest': dict, 'shared': dict, 'models': dict}`."""
    card, manifest = load_space_manifest_only(path)
    shared = load_space_shared_payload(path)
    models: Dict[str, Dict[str, Any]] = {}
    for m_alias in manifest.get("calibrated_native_models") or list(card.models.keys()):
        mp = load_space_model_payload(path, str(m_alias))
        if mp is not None:
            models[str(m_alias)] = mp
    return {
        "card": card,
        "manifest": manifest,
        "shared": shared,
        "models": models,
    }


def discover_space_files(spaces_dir: Union[str, Path]) -> List[Path]:
    """Recursively discovers all `*.carto.npz` archives under `spaces_dir` in deterministic sorted order."""
    root = Path(spaces_dir)
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*.carto.npz") if p.is_file() and not p.name.startswith("."))
