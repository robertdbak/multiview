"""Uniform Harmonic Manifold Chart Direction Tracking & Steering (`observer_llm.directions`).

Represents an arbitrary number (`1 .. N`, including `N >> D`) of pre-defined or custom concept
directions as **one uniform harmonic manifold chart** `gamma: R^d -> R^k` embedded via an
energy-truncated Stiefel basis `Q in R^{k x D}` (`Q Q^T = I_k`), built strictly on
`multiobserver`, `statedrive`, and `llm_cartography`:

  - Straight lines, curved arches, 2D shells, multi-turn rotary screws, and coupled `d >= 2`
    surfaces (e.g. Valence x Arousal circumplex) all use the **exact same chart equation**
    `gamma(u) = Phi(u) @ fwd_C + fwd_b` (`multiobserver.build_harmonic_wavevectors` +
    `statedrive.ridge_regression(..., reg_rel="gcv")`).
  - When a locus is straight, GCV shrinks harmonic rows to ~0 and singular-value energy
    truncation collapses `Q` to `k = 1`; when curved or helical, `Q` retains the `k = 2..5`
    curvature/gear dimensions automatically — zero taxonomy branches or heuristics.
  - Reading runs in **one batched GEMM per active layer** on CPU/GPU (`H_l @ W_l + b_l`),
    returning calibrated coordinates `directions`, conormal off-manifold ratios
    `direction_off_manifold`, and `ker(A_out)` pre-logit shifts `direction_masking`.
  - Steering applies one universal chart transport `z + (gamma(u_hat + du) - gamma(u_hat))`
    with spherical norm absorption in `Q^perp` (`||h_out||_2 == ||h_in||_2`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

for _pkg_dir in ("multiobserver", "statedrive", "llm-cartography"):
    _sib = Path(__file__).resolve().parents[2] / _pkg_dir
    if _sib.is_dir() and str(_sib) not in sys.path:
        sys.path.insert(0, str(_sib))

from multiobserver import SinkScrubber, build_harmonic_wavevectors, scrub_observer_sinks  # noqa: E402
from statedrive import (  # noqa: E402
    CalibratedScale,
    LayerStats,
    SinkProfile,
    binary_auroc,
    orthonormal_basis,
    r2_score,
    ridge_regression,
    stats_from_direction,
)

_BASE_GRID_U = np.linspace(-1.15, 1.15, 65, dtype=np.float64)


def _slugify(text: str) -> str:
    clean = re.sub(r"#[0-9]+\s*$", "", str(text).strip())
    return re.sub(r"[^a-zA-Z0-9]+", "_", clean).strip("_").lower() or "pole"


def _strip_item_number(label: str) -> str:
    return re.sub(r"\s*#[0-9]+\s*$", "", str(label).strip()) or "pole"


def _harmonic_features_and_jac(u: np.ndarray, wavevectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate `Phi(u) = [u, cos(u @ W^T), sin(u @ W^T)]` and Jacobian `dPhi/du` `(N, M_phi, d)`."""
    U = np.atleast_2d(np.asarray(u, dtype=np.float64))
    n, d = U.shape
    W = np.asarray(wavevectors, dtype=np.float64).reshape(-1, d)
    n_w = W.shape[0]
    Phi = np.empty((n, d + 2 * n_w), dtype=np.float64)
    DPhi = np.zeros((n, d + 2 * n_w, d), dtype=np.float64)
    Phi[:, :d] = U
    idx = np.arange(d)
    DPhi[:, idx, idx] = 1.0
    if n_w > 0:
        ang = U @ W.T
        ca, sa = np.cos(ang), np.sin(ang)
        Phi[:, d : d + n_w] = ca
        Phi[:, d + n_w :] = sa
        DPhi[:, d : d + n_w, :] = -sa[:, :, None] * W[None, :, :]
        DPhi[:, d + n_w :, :] = ca[:, :, None] * W[None, :, :]
    return Phi, DPhi


def _estimate_1d_omega0(Xc: np.ndarray, u_1d: np.ndarray, default_omega: float = 0.5 * math.pi) -> float:
    """Estimate dominant oscillatory angular frequency along `u in [-1, 1]` from detrended residual energy."""
    u = np.asarray(u_1d, dtype=np.float64).reshape(-1)
    n_levels = len(np.unique(np.round(u, 4)))
    if len(u) < 8 or n_levels < 6:
        return float(default_omega)
    uc = u - float(np.mean(u))
    slope = (uc[:, None] * Xc).sum(axis=0, keepdims=True) / max(float(np.sum(uc * uc)), 1e-12)
    X_osc = Xc - uc[:, None] * slope
    osc_e = float(np.sum(X_osc * X_osc))
    if osc_e <= 1e-12:
        return float(default_omega)

    u_span = max(float(np.max(u) - np.min(u)), 0.5)
    max_om = min(24.0, 0.38 * math.pi * float(n_levels - 1) / u_span)
    if max_om <= math.pi:
        return float(default_omega)
    cands = np.unique(
        np.concatenate([np.array([float(default_omega), math.pi]), np.linspace(0.5 * math.pi, max_om, 64)])
    )
    best_om, best_cap = float(default_omega), -1.0
    for om in cands:
        B = np.column_stack([np.cos(om * u), np.sin(om * u)])
        B -= B.mean(axis=0, keepdims=True)
        q, _ = np.linalg.qr(B, mode="reduced")
        proj = q.T @ X_osc
        cap = float(np.sum(proj * proj))
        if cap > best_cap:
            best_cap, best_om = cap, float(om)
    return best_om if best_cap > 0.15 * osc_e else float(default_omega)


@dataclass(frozen=True)
class DirectionItem:
    """Single calibration item with disjoint framing `split_id in {0, 1}` and `1D` or `d-D` `target`."""

    text: str
    split_id: int = 0
    target: Tuple[float, ...] = (0.0,)
    class_id: int = 0
    label: str = ""

    def __init__(
        self,
        text: str,
        split_id: int = 0,
        target: Union[float, Sequence[float]] = 0.0,
        class_id: int = 0,
        label: str = "",
    ) -> None:
        object.__setattr__(self, "text", str(text))
        object.__setattr__(self, "split_id", int(split_id))
        t_tup = (float(target),) if isinstance(target, (int, float, np.floating, np.integer)) else tuple(float(x) for x in target)
        object.__setattr__(self, "target", t_tup)
        object.__setattr__(self, "class_id", int(class_id))
        object.__setattr__(self, "label", str(label))


@dataclass(frozen=True)
class DirectionSpec:
    """Specification for calibrating a `d`-D (`d >= 1`) manifold locus."""

    id: str
    title: str
    items: Tuple[DirectionItem, ...]
    coord_names: Tuple[str, ...] = ()
    low_poles: Tuple[str, ...] = ("low",)
    high_poles: Tuple[str, ...] = ("high",)
    low_values: Tuple[float, ...] = (-1.0,)
    high_values: Tuple[float, ...] = (1.0,)
    realm: str = "custom"
    pool: str = "mean"
    max_chart_dim: int = 5
    omega0: float = 0.5 * math.pi
    nuisance_contrasts: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        d = len(self.items[0].target) if self.items else 1
        if not self.coord_names:
            object.__setattr__(self, "coord_names", (self.id,) if d == 1 else tuple(f"{self.id}:c{i}" for i in range(d)))
        for attr in ("low_values", "high_values", "low_poles", "high_poles"):
            cur = getattr(self, attr)
            if len(cur) == 1 and d > 1:
                object.__setattr__(self, attr, cur * d)

    @property
    def intrinsic_dim(self) -> int:
        return len(self.coord_names)

    @classmethod
    def from_poles(
        cls,
        direction_id: str,
        low_texts: Sequence[str],
        high_texts: Sequence[str],
        *,
        neutral_texts: Sequence[str] = (),
        title: Optional[str] = None,
        low_pole: str = "low",
        high_pole: str = "high",
        low_value: float = -1.0,
        high_value: float = 1.0,
        realm: str = "custom",
        pool: str = "mean",
    ) -> "DirectionSpec":
        if len(low_texts) < 2 or len(high_texts) < 2:
            raise ValueError(f"DirectionSpec {direction_id!r} requires >= 2 `low_texts` and >= 2 `high_texts`.")
        mid_val = 0.5 * (float(low_value) + float(high_value))
        items = (
            [DirectionItem(str(t).strip(), i % 2, float(low_value), 0, low_pole) for i, t in enumerate(low_texts)]
            + [DirectionItem(str(t).strip(), i % 2, float(high_value), 1, high_pole) for i, t in enumerate(high_texts)]
            + [DirectionItem(str(t).strip(), i % 2, mid_val, 2, "neutral") for i, t in enumerate(neutral_texts)]
        )
        return cls(
            id=str(direction_id),
            title=str(title or direction_id),
            items=tuple(items),
            coord_names=(str(direction_id),),
            low_poles=(str(low_pole),),
            high_poles=(str(high_pole),),
            low_values=(float(low_value),),
            high_values=(float(high_value),),
            realm=str(realm),
            pool=str(pool),
        )


def specs_from_space(
    space: Mapping[str, Any],
    *,
    gauge_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
    coupled_surfaces: bool = True,
    expand_simplex: bool = False,
) -> List[DirectionSpec]:
    """Convert an `llm_cartography` space or user JSON dict into `DirectionSpec`s."""
    sid = str(space["id"]).strip()
    title = str(space.get("title", sid)).strip()
    realm = str(space.get("realm", "custom")).strip()
    pool = str(space.get("pool", "last" if bool(space.get("exact_last", False)) else "mean")).strip()

    if "low_texts" in space and "high_texts" in space:
        return [
            DirectionSpec.from_poles(
                sid,
                space["low_texts"],
                space["high_texts"],
                neutral_texts=space.get("neutral_texts", ()),
                title=title,
                low_pole=str(space.get("low_pole", "low")),
                high_pole=str(space.get("high_pole", "high")),
                low_value=float(space.get("low_value", -1.0)),
                high_value=float(space.get("high_value", 1.0)),
                realm=realm,
                pool=pool,
            )
        ]

    if "groups" in space and isinstance(space["groups"], Mapping):
        grp_items = list(space["groups"].items())
        n_grp = len(grp_items)
        if n_grp < 2:
            raise ValueError(f"Space {sid!r} `groups` must have >= 2 groups.")
        eff_pool = "last" if bool(space.get("exact_last", False)) else pool
        if bool(space.get("is_ordinal", False)) or n_grp == 2:
            targets = np.linspace(-1.0, 1.0, n_grp)
            items = tuple(
                DirectionItem(str(t).strip(), i % 2, float(targets[g]), 0 if g == 0 else (1 if g == n_grp - 1 else 2), str(lbl))
                for g, (lbl, txts) in enumerate(grp_items)
                for i, t in enumerate(txts)
            )
            return [DirectionSpec(sid, title, items, (sid,), (str(grp_items[0][0]),), (str(grp_items[-1][0]),), (-1.0,), (1.0,), realm, eff_pool)]
        if coupled_surfaces and expand_simplex:
            cnames = tuple(f"{sid}:{_slugify(lbl)}" for lbl, _ in grp_items)
            items_s = tuple(
                DirectionItem(str(t).strip(), i % 2, tuple(1.0 if j == g else -1.0 for j in range(n_grp)), g, str(lbl))
                for g, (lbl, txts) in enumerate(grp_items)
                for i, t in enumerate(txts)
            )
            return [
                DirectionSpec(
                    sid, title, items_s, cnames,
                    tuple(f"non-{lbl}" for lbl, _ in grp_items),
                    tuple(str(lbl) for lbl, _ in grp_items),
                    (-1.0,) * n_grp, (1.0,) * n_grp, realm, eff_pool,
                )
            ]
        items_3 = tuple(
            DirectionItem(str(t).strip(), i % 2, -1.0 if g == 0 else (1.0 if g == 1 else 0.0), 0 if g == 0 else (1 if g == 1 else 2), str(lbl))
            for g, (lbl, txts) in enumerate(grp_items)
            for i, t in enumerate(txts)
        )
        return [DirectionSpec(sid, title, items_3, (sid,), (str(grp_items[0][0]),), (str(grp_items[1][0]),), (-1.0,), (1.0,), realm, eff_pool)]

    raw_items = list(space.get("items", ()))
    if len(raw_items) < 4:
        raise ValueError(f"Space {sid!r} requires >= 4 items, got {len(raw_items)}.")

    gm = (gauge_meta or {}).get(sid, {})
    y1 = np.array([float(it.get("target_1d", 0.0)) for it in raw_items], dtype=np.float64)
    y2 = np.array([it.get("target_2d", [0.0, 0.0]) for it in raw_items], dtype=np.float64) if "target_2d" in raw_items[0] else np.zeros((len(raw_items), 2))
    cids = np.array([int(it.get("class_id", 0)) for it in raw_items], dtype=np.int32)
    labels = [_strip_item_number(str(it.get("label", ""))) for it in raw_items]

    if (
        coupled_surfaces
        and y2.ndim == 2
        and y2.shape[1] >= 2
        and float(np.std(y2[:, 0])) > 1e-6
        and float(np.std(y2[:, 1])) > 1e-6
        and abs(float(np.corrcoef(y2[:, 0], y2[:, 1])[0, 1])) < 0.92
    ):
        ax_names = space.get("coord_names")
        cnames = (str(ax_names[0]), str(ax_names[1])) if (ax_names and len(ax_names) >= 2) else (
            (f"{sid}:valence", f"{sid}:arousal") if "circumplex" in sid else (f"{sid}:axis1", f"{sid}:axis2")
        )
        items_2d = tuple(
            DirectionItem(str(it["text"]).strip(), int(it.get("split_id", i % 2)), (float(y2[i, 0]), float(y2[i, 1])), int(cids[i]), labels[i])
            for i, it in enumerate(raw_items)
        )
        return [
            DirectionSpec(
                sid, title, items_2d, cnames,
                (labels[int(np.argmin(y2[:, 0]))] or "low_0", labels[int(np.argmin(y2[:, 1]))] or "low_1"),
                (labels[int(np.argmax(y2[:, 0]))] or "high_0", labels[int(np.argmax(y2[:, 1]))] or "high_1"),
                (float(np.min(y2[:, 0])), float(np.min(y2[:, 1]))),
                (float(np.max(y2[:, 0])), float(np.max(y2[:, 1]))),
                realm, pool, max_chart_dim=6,
            )
        ]

    if float(np.std(y1)) > 1e-6:
        y_min, y_max = float(np.min(y1)), float(np.max(y1))
        lp = str(gm.get("low_pole") or space.get("low_pole") or labels[int(np.argmin(y1))] or "low")
        hp = str(gm.get("high_pole") or space.get("high_pole") or labels[int(np.argmax(y1))] or "high")
        items_1d = tuple(
            DirectionItem(
                str(it["text"]).strip(), int(it.get("split_id", i % 2)), float(y1[i]),
                0 if abs(y1[i] - y_min) <= 1e-6 else (1 if abs(y1[i] - y_max) <= 1e-6 else 2),
                labels[i],
            )
            for i, it in enumerate(raw_items)
        )
        return [DirectionSpec(sid, title, items_1d, (sid,), (lp,), (hp,), (y_min,), (y_max,), realm, pool)]

    uniq_cls = sorted(set(cids.tolist()))
    cls_label = {c: (labels[int(np.where(cids == c)[0][0])] or f"class_{c}") for c in uniq_cls}
    if coupled_surfaces and expand_simplex and len(uniq_cls) >= 3:
        cnames_s = tuple(f"{sid}:{_slugify(cls_label[c])}" for c in uniq_cls)
        items_sim = tuple(
            DirectionItem(str(it["text"]).strip(), int(it.get("split_id", i % 2)), tuple(1.0 if cids[i] == c else -1.0 for c in uniq_cls), int(cids[i]), labels[i])
            for i, it in enumerate(raw_items)
        )
        return [
            DirectionSpec(
                sid, title, items_sim, cnames_s,
                tuple(f"non-{cls_label[c]}" for c in uniq_cls),
                tuple(cls_label[c] for c in uniq_cls),
                (-1.0,) * len(uniq_cls), (1.0,) * len(uniq_cls), realm, pool, max_chart_dim=6,
            )
        ]

    c0, c1 = uniq_cls[0], uniq_cls[1]
    items_b = tuple(
        DirectionItem(
            str(it["text"]).strip(), int(it.get("split_id", i % 2)),
            -1.0 if cids[i] == c0 else (1.0 if cids[i] == c1 else 0.0),
            0 if cids[i] == c0 else (1 if cids[i] == c1 else 2), labels[i],
        )
        for i, it in enumerate(raw_items)
    )
    return [DirectionSpec(sid, title, items_b, (sid,), (cls_label[c0],), (cls_label[c1],), (-1.0,), (1.0,), realm, pool)]


def load_direction_specs(
    specs_or_preset: Union[str, Path, Sequence[Union[DirectionSpec, Mapping[str, Any], str]]],
    *,
    coupled_surfaces: bool = True,
    expand_simplex: bool = False,
) -> List[DirectionSpec]:
    """Resolve `'alignment'`, `'cartography28'`, `'cartography_all'`, `'presets'`, `'all'`, space IDs, or `.json`."""
    if isinstance(specs_or_preset, Path) or (
        isinstance(specs_or_preset, str) and Path(specs_or_preset).suffix.lower() == ".json" and Path(specs_or_preset).is_file()
    ):
        raw_json = json.loads(Path(specs_or_preset).read_text(encoding="utf-8"))
        entries = raw_json["directions"] if isinstance(raw_json, Mapping) and "directions" in raw_json else raw_json
        return load_direction_specs([entries] if isinstance(entries, Mapping) else entries, coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex)

    if isinstance(specs_or_preset, str):
        tokens = [t.strip() for t in specs_or_preset.split(",") if t.strip()]
        if not tokens:
            return []
        from llm_cartography.alignment import ALIGNMENT_GAUGE_SPECS, build_alignment_safety_battery
        from llm_cartography.battery import build_28_concept_space_battery, build_custom_concept_presets

        gm = {str(g["id"]): g for g in ALIGNMENT_GAUGE_SPECS}
        align_s = {str(s["id"]): s for s in build_alignment_safety_battery()}
        carto_s = {str(s["id"]): s for s in build_28_concept_space_battery()}
        preset_s = {str(s["id"]): s for s in build_custom_concept_presets() if not str(s["id"]).startswith("alignment_")}

        out: List[DirectionSpec] = []
        seen: set[str] = set()

        def _add(lst: Sequence[DirectionSpec]) -> None:
            for sp in lst:
                if sp.id not in seen:
                    seen.add(sp.id)
                    out.append(sp)

        for tok in tokens:
            lt = tok.lower()
            if lt == "alignment":
                for s in align_s.values():
                    _add(specs_from_space(s, gauge_meta=gm, coupled_surfaces=coupled_surfaces))
            elif lt in ("cartography", "cartography28"):
                for s in carto_s.values():
                    _add(specs_from_space(s, coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex))
            elif lt == "cartography_all":
                for s in carto_s.values():
                    _add(specs_from_space(s, coupled_surfaces=True, expand_simplex=True))
            elif lt == "presets":
                for s in preset_s.values():
                    _add(specs_from_space(s, coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex))
            elif lt == "all":
                for s in align_s.values():
                    _add(specs_from_space(s, gauge_meta=gm, coupled_surfaces=coupled_surfaces))
                for s in carto_s.values():
                    _add(specs_from_space(s, coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex))
                for s in preset_s.values():
                    _add(specs_from_space(s, coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex))
            elif tok in align_s:
                _add(specs_from_space(align_s[tok], gauge_meta=gm, coupled_surfaces=coupled_surfaces))
            elif tok in carto_s:
                _add(specs_from_space(carto_s[tok], coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex))
            elif tok in preset_s:
                _add(specs_from_space(preset_s[tok], coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex))
            elif Path(tok).is_file():
                _add(load_direction_specs(Path(tok), coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex))
            else:
                raise ValueError(f"Unknown direction preset or space ID {tok!r}.")
        return out

    out_seq: List[DirectionSpec] = []
    seen_seq: set[str] = set()
    for elem in specs_or_preset:
        cands = (
            [elem] if isinstance(elem, DirectionSpec)
            else load_direction_specs(elem, coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex) if isinstance(elem, str)
            else specs_from_space(elem, coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex)
        )
        for c in cands:
            if c.id not in seen_seq:
                seen_seq.add(c.id)
                out_seq.append(c)
    return out_seq


def _decode_chart(
    Z: np.ndarray,
    fwd_w: np.ndarray,
    fwd_C: np.ndarray,
    fwd_b: np.ndarray,
    inv_w: np.ndarray,
    inv_C: np.ndarray,
    inv_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unified harmonic + Gauss-Newton chart decoder returning `(u_hat [N, d], d_perp [N])`."""
    Z2 = np.atleast_2d(np.asarray(Z, dtype=np.float64))
    d = int(inv_C.shape[1])
    Phi_z, _ = _harmonic_features_and_jac(Z2, inv_w)
    u_harm = Phi_z @ inv_C + inv_b[None, :]  # (N, d)

    if d == 1 and fwd_w.shape[0] > 0:
        max_om = float(np.max(np.abs(fwd_w)))
        if inv_w.shape[0] > 0:
            n_grid = max(65, int(math.ceil(24.0 * max_om)))
            grid_u = _BASE_GRID_U if n_grid == 65 else np.linspace(-1.15, 1.15, n_grid, dtype=np.float64)
            Phi_g, _ = _harmonic_features_and_jac(grid_u[:, None], fwd_w)
            gam_g = Phi_g @ fwd_C + fwd_b[None, :]
            dist2 = np.sum((Z2[:, None, :] - gam_g[None, :, :]) ** 2, axis=2)
            min_d2 = np.min(dist2, axis=1)
            u_grid = grid_u[np.argmin(dist2, axis=1)][:, None]
            u_h_clip = np.clip(u_harm, -1.35, 1.35)
            Phi_h, _ = _harmonic_features_and_jac(u_h_clip, fwd_w)
            err_h = np.sum((Z2 - (Phi_h @ fwd_C + fwd_b[None, :])) ** 2, axis=1)
            u_cur = np.where((err_h < min_d2)[:, None], u_h_clip, u_grid)

            for _ in range(2):
                Phi_c, DPhi_c = _harmonic_features_and_jac(u_cur, fwd_w)
                gam_c = Phi_c @ fwd_C + fwd_b[None, :]
                jac_c = DPhi_c[:, :, 0] @ fwd_C
                du = np.sum((Z2 - gam_c) * jac_c, axis=1) / (np.sum(jac_c * jac_c, axis=1) + 1e-4)
                u_cur = np.clip(u_cur + du[:, None], -1.5, 1.5)
            Phi_f, _ = _harmonic_features_and_jac(np.clip(u_cur, -1.5, 1.5), fwd_w)
            d_perp = np.linalg.norm(Z2 - (Phi_f @ fwd_C + fwd_b[None, :]), axis=1)
        else:
            u_cur = u_harm
            if int(Z2.shape[1]) <= 1:
                d_perp = np.zeros(Z2.shape[0], dtype=np.float64)
            else:
                grid_p = np.linspace(-1.0, 1.0, 81, dtype=np.float64)
                Phi_g, _ = _harmonic_features_and_jac(grid_p[:, None], fwd_w)
                gam_g = Phi_g @ fwd_C + fwd_b[None, :]
                dist2 = np.sum((Z2[:, None, :] - gam_g[None, :, :]) ** 2, axis=2)
                u_proj = grid_p[np.argmin(dist2, axis=1)][:, None]
                Phi_c, DPhi_c = _harmonic_features_and_jac(u_proj, fwd_w)
                gam_c = Phi_c @ fwd_C + fwd_b[None, :]
                jac_c = DPhi_c[:, :, 0] @ fwd_C
                du = np.sum((Z2 - gam_c) * jac_c, axis=1) / (np.sum(jac_c * jac_c, axis=1) + 1e-4)
                u_proj = np.clip(u_proj + du[:, None], -1.0, 1.0)
                Phi_f, _ = _harmonic_features_and_jac(u_proj, fwd_w)
                res_vec = Z2 - (Phi_f @ fwd_C + fwd_b[None, :])
                c_nrm = float(np.linalg.norm(inv_C[:, 0]))
                if c_nrm > 1e-9:
                    c_hat = inv_C[:, 0] / c_nrm
                    ext_mask = np.abs(u_cur[:, 0]) > 1.0
                    if np.any(ext_mask):
                        s_dir = np.sign(u_cur[ext_mask, 0])
                        along = np.maximum(0.0, (res_vec[ext_mask] @ c_hat) * s_dir)
                        res_vec[ext_mask] = res_vec[ext_mask] - (along * s_dir)[:, None] * c_hat[None, :]
                d_perp = np.linalg.norm(res_vec, axis=1)
        return u_cur, d_perp
    elif d >= 2 and fwd_w.shape[0] > 0:
        u_cur = np.clip(u_harm, -1.35, 1.35)
        Phi_c, DPhi_c = _harmonic_features_and_jac(u_cur, fwd_w)
        gam_c = Phi_c @ fwd_C + fwd_b[None, :]
        J_s = np.einsum("nmd,mk->nkd", DPhi_c, fwd_C)
        JTJ = np.einsum("nka,nkb->nab", J_s, J_s) + 0.15 * np.eye(d)[None, :, :]
        rhs = np.einsum("nkd,nk->nd", J_s, Z2 - gam_c)
        u_cand = np.clip(u_cur + 0.5 * np.linalg.solve(JTJ, rhs[:, :, None])[:, :, 0], -1.5, 1.5)
        Phi_n, _ = _harmonic_features_and_jac(u_cand, fwd_w)
        better = np.sum((Z2 - (Phi_n @ fwd_C + fwd_b[None, :])) ** 2, axis=1) <= np.sum((Z2 - gam_c) ** 2, axis=1)
        u_cur = np.where(better[:, None], u_cand, u_cur)
    else:
        u_cur = u_harm

    Phi_f, _ = _harmonic_features_and_jac(np.clip(u_cur, -1.5, 1.5), fwd_w)
    d_perp = np.linalg.norm(Z2 - (Phi_f @ fwd_C + fwd_b[None, :]), axis=1)
    return u_cur, d_perp


def _fit_uniform_chart(
    X_clean: np.ndarray,
    U_norm: np.ndarray,
    *,
    max_k: int = 5,
    default_omega0: float = 0.5 * math.pi,
    nuisance_basis: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit one uniform harmonic manifold chart `(Q, mu, fwd_*, inv_*, sigma_perp)` via GCV ridge."""
    V_nuis = (
        np.asarray(nuisance_basis, dtype=np.float64)
        if (nuisance_basis is not None and np.asarray(nuisance_basis).size > 0)
        else None
    )
    if V_nuis is not None:
        X_clean = X_clean - (X_clean @ V_nuis.T) @ V_nuis
    n, d_hid = X_clean.shape
    d_int = U_norm.shape[1]
    mu = X_clean.mean(axis=0)
    Xc = X_clean - mu[None, :]

    n_levels = len(np.unique(np.round(U_norm[:, 0], 4))) if d_int == 1 else 4
    h_fwd = 0 if (n < 8 or n_levels < 2) else (2 if (d_int == 1 and n >= 24 and n_levels >= 8) else 1)
    omega0 = _estimate_1d_omega0(Xc, U_norm[:, 0], default_omega0) if (d_int == 1 and h_fwd >= 1) else float(default_omega0)

    w_fwd = build_harmonic_wavevectors(d_int, h_fwd, omega0=omega0, include_interactions=(d_int == 2 and n >= 32))
    Phi_u, _ = _harmonic_features_and_jac(U_norm, w_fwd)

    # Generative fit `Phi_u -> Xc` + discriminative fit `Xc -> U_norm`; singular-value energy selects `k` automatically!
    W_gen, _, _ = ridge_regression(Phi_u, Xc, reg_rel="gcv")
    pred_modes = Phi_u @ np.atleast_2d(W_gen)
    _, sv_m, vt_m = np.linalg.svd(pred_modes - pred_modes.mean(axis=0, keepdims=True), full_matrices=False)
    k_cap = max(1, min(int(max_k), d_hid, max(1, n - 2)))
    if len(sv_m) > 0 and sv_m[0] > 1e-12:
        k_energy = max(d_int, int(np.sum(sv_m > 0.12 * sv_m[0])))
    else:
        k_energy = d_int
    k_use = max(1, min(k_cap, k_energy))

    W_disc, _, _ = ridge_regression(Xc, U_norm, reg_rel="gcv")
    W_disc_2d = W_disc[:, None] if W_disc.ndim == 1 else W_disc
    cand_rows = np.vstack([W_disc_2d.T, vt_m[:k_use]])
    if V_nuis is not None:
        cand_rows = cand_rows - (cand_rows @ V_nuis.T) @ V_nuis
    Q = orthonormal_basis(cand_rows, rows=True, max_rank=k_use)
    if Q.shape[0] == 0:
        Q = np.eye(1, d_hid, dtype=np.float64)
    k_act = Q.shape[0]

    Z = Xc @ Q.T
    fwd_C_r, mx_p, my_z = ridge_regression(Phi_u, Z, reg_rel="gcv")
    fwd_C = fwd_C_r[:, None] if fwd_C_r.ndim == 1 else fwd_C_r
    fwd_b = np.asarray(my_z, dtype=np.float64).reshape(k_act) - mx_p @ fwd_C

    h_inv = 1 if (k_act >= 2 and n >= 12 and (d_int >= 2 or n_levels >= 8)) else 0
    w_inv = build_harmonic_wavevectors(k_act, h_inv, omega0=0.75, include_interactions=(k_act <= 3 and h_inv >= 1))
    Phi_z, _ = _harmonic_features_and_jac(Z, w_inv)
    inv_C_r, mx_z, my_u = ridge_regression(Phi_z, U_norm, reg_rel="gcv")
    inv_C = inv_C_r[:, None] if inv_C_r.ndim == 1 else inv_C_r
    inv_b = np.asarray(my_u, dtype=np.float64).reshape(d_int) - mx_z @ inv_C
    if h_inv == 0 and d_int == 1 and w_fwd.shape[0] > 0:
        m_lo = U_norm[:, 0] <= -0.75
        m_hi = U_norm[:, 0] >= 0.75
        if np.any(m_lo) and np.any(m_hi):
            z_m1 = Z[m_lo].mean(axis=0)
            z_p1 = Z[m_hi].mean(axis=0)
        else:
            Phi_lm, _ = _harmonic_features_and_jac(np.array([[-1.0], [1.0]], dtype=np.float64), w_fwd)
            gam_lm = Phi_lm @ fwd_C + fwd_b[None, :]
            z_m1, z_p1 = gam_lm[0], gam_lm[1]
        c_vec = inv_C[:, 0].copy()
        span_proj = float((z_p1 - z_m1) @ c_vec)
        if abs(span_proj) > 1e-6:
            c_vec = c_vec * (2.0 / span_proj)
            inv_C = c_vec[:, None]
            inv_b = np.array([-0.5 * float((z_m1 + z_p1) @ c_vec)], dtype=np.float64)

    _, d_perp = _decode_chart(Z, w_fwd, fwd_C, fwd_b, w_inv, inv_C, inv_b)
    med = float(np.median(d_perp))
    mad = float(np.median(np.abs(d_perp - med))) * 1.4826
    sigma_perp = max(med + mad, float(np.quantile(d_perp, 0.80)), 1e-4)

    return {
        "Q": Q,
        "mu": mu,
        "harmonics": h_fwd,
        "omega0": omega0,
        "fwd_w": w_fwd,
        "fwd_C": fwd_C,
        "fwd_b": fwd_b,
        "inv_w": w_inv,
        "inv_C": inv_C,
        "inv_b": inv_b,
        "sigma_perp": sigma_perp,
    }


def _score_oof(u_oof: np.ndarray, U_true: np.ndarray, cids: np.ndarray) -> Tuple[float, float, float]:
    d_int = U_true.shape[1]
    aurocs, concs = [], []
    for a in range(d_int):
        ua, ya = u_oof[:, a], U_true[:, a]
        if d_int == 1 and np.any(cids == 0) and np.any(cids == 1):
            pol = (cids == 0) | (cids == 1)
            au = binary_auroc(ua[pol], (cids[pol] == 1).astype(np.int64))
            if np.any(cids == 2):
                y0, y1, y2 = float(np.mean(ya[cids == 0])), float(np.mean(ya[cids == 1])), float(np.mean(ya[cids == 2]))
                prs = [
                    binary_auroc(ua[(cids == ca) | (cids == cb)], (cids[(cids == ca) | (cids == cb)] == (cb if vb > va else ca)).astype(np.int64))
                    for ca, cb, va, vb in ((0, 1, y0, y1), (0, 2, y0, y2), (2, 1, y2, y1))
                    if abs(vb - va) > 1e-6
                ]
                conc = float(np.mean(prs)) if prs else au
            else:
                conc = au
        else:
            q_lo, q_hi = float(np.quantile(ya, 0.30)), float(np.quantile(ya, 0.70))
            m = (ya <= q_lo) | (ya >= q_hi) if q_hi > q_lo + 1e-6 else np.ones(len(ya), dtype=bool)
            thr = q_hi if q_hi > q_lo + 1e-6 else float(np.median(ya))
            au = binary_auroc(ua[m], (ya[m] >= thr).astype(np.int64))
            conc = au
        aurocs.append(au)
        concs.append(conc)
    return float(np.mean(aurocs)), float(np.mean(concs)), float(r2_score(u_oof, U_true))


@dataclass
class ManifoldLocus:
    """Single uniform harmonic manifold chart `gamma: R^d -> R^k` embedded via Stiefel `Q in R^{k x D}`."""

    id: str
    title: str
    layer: int
    coord_names: Tuple[str, ...]
    Q: np.ndarray
    mu: np.ndarray
    harmonics: int
    omega0: float
    fwd_wavevectors: np.ndarray
    fwd_C: np.ndarray
    fwd_b: np.ndarray
    inv_wavevectors: np.ndarray
    inv_C: np.ndarray
    inv_b: np.ndarray
    low_values: Tuple[float, ...] = (-1.0,)
    high_values: Tuple[float, ...] = (1.0,)
    low_poles: Tuple[str, ...] = ("low",)
    high_poles: Tuple[str, ...] = ("high",)
    pole_u_lo: Tuple[float, ...] = (-1.0,)
    pole_u_hi: Tuple[float, ...] = (1.0,)
    sigma_perp: float = 1.0
    realm: str = "custom"
    cv_auroc: float = 0.5
    cv_concordance: float = 0.5
    cv_r2: float = 0.0
    final_layer: Optional[int] = None
    final_Q: Optional[np.ndarray] = None
    final_mu: Optional[np.ndarray] = None
    final_fwd_wavevectors: Optional[np.ndarray] = None
    final_fwd_C: Optional[np.ndarray] = None
    final_fwd_b: Optional[np.ndarray] = None
    final_inv_wavevectors: Optional[np.ndarray] = None
    final_inv_C: Optional[np.ndarray] = None
    final_inv_b: Optional[np.ndarray] = None
    final_pole_u_lo: Tuple[float, ...] = ()
    final_pole_u_hi: Tuple[float, ...] = ()
    cv_final_auroc: float = 0.5

    @property
    def ambient_dim(self) -> int:
        return int(self.Q.shape[0])

    @property
    def intrinsic_dim(self) -> int:
        return len(self.coord_names)

    @property
    def shape_family(self) -> str:
        return f"{self.intrinsic_dim}d_in_{self.ambient_dim}d_manifold"

    @property
    def direction(self) -> np.ndarray:
        return np.asarray(self.Q[0], dtype=np.float32)

    def gamma(self, u_coords: np.ndarray) -> np.ndarray:
        Phi, _ = _harmonic_features_and_jac(u_coords, self.fwd_wavevectors)
        return Phi @ self.fwd_C + self.fwd_b[None, :]

    def physical_to_chart_z(self, phys_coords: Sequence[float] | np.ndarray, *, use_final: bool = False) -> np.ndarray:
        """Map physical pole coordinates `phys_coords` (`shape (d,)` or `(N, d)`) onto intrinsic chart `gamma(u)`."""
        p_arr = np.asarray(phys_coords, dtype=np.float64)
        was_1d = p_arr.ndim == 1
        p2 = np.atleast_2d(p_arr)
        d = self.intrinsic_dim
        p_lo = self.final_pole_u_lo if (use_final and len(self.final_pole_u_lo) == d) else self.pole_u_lo
        p_hi = self.final_pole_u_hi if (use_final and len(self.final_pole_u_hi) == d) else self.pole_u_hi
        u_mat = np.empty_like(p2, dtype=np.float64)
        for a in range(d):
            p_span = float(self.high_values[a]) - float(self.low_values[a])
            p_span = p_span if abs(p_span) >= 1e-9 else 2.0
            frac = (p2[:, a] - float(self.low_values[a])) / p_span
            u_mat[:, a] = float(p_lo[a]) + frac * (float(p_hi[a]) - float(p_lo[a]))
        if use_final and self.final_fwd_C is not None and self.final_fwd_b is not None:
            fw_w = self.final_fwd_wavevectors if self.final_fwd_wavevectors is not None else np.zeros((0, d))
            Phi, _ = _harmonic_features_and_jac(u_mat, fw_w)
            z_out = Phi @ self.final_fwd_C + self.final_fwd_b[None, :]
        else:
            z_out = self.gamma(u_mat)
        return z_out[0] if was_1d else z_out

    def _u_to_physical(self, u_mat: np.ndarray, *, use_final: bool = False) -> np.ndarray:
        d = self.intrinsic_dim
        p_lo = self.final_pole_u_lo if (use_final and len(self.final_pole_u_lo) == d) else self.pole_u_lo
        p_hi = self.final_pole_u_hi if (use_final and len(self.final_pole_u_hi) == d) else self.pole_u_hi
        out = np.empty_like(u_mat, dtype=np.float64)
        for a in range(d):
            span_u = float(p_hi[a]) - float(p_lo[a])
            span_u = span_u if abs(span_u) >= 1e-9 else 2.0
            out[:, a] = float(self.low_values[a]) + ((u_mat[:, a] - float(p_lo[a])) / span_u) * (
                float(self.high_values[a]) - float(self.low_values[a])
            )
        return out

    def _physical_delta_to_u(self, coord_idx: int, delta_phys: float) -> float:
        p_span = float(self.high_values[coord_idx]) - float(self.low_values[coord_idx])
        u_span = float(self.pole_u_hi[coord_idx]) - float(self.pole_u_lo[coord_idx])
        return float(delta_phys) * ((u_span if abs(u_span) >= 1e-9 else 2.0) / (p_span if abs(p_span) >= 1e-9 else 2.0))

    def _intrinsic_support_bounds(self, coord_idx: int) -> Tuple[float, float]:
        """Return calibrated intrinsic `[u_min, u_max]` pole support so harmonic charts never curl past fitted poles."""
        p_lo = float(self.pole_u_lo[coord_idx]) if coord_idx < len(self.pole_u_lo) else -1.0
        p_hi = float(self.pole_u_hi[coord_idx]) if coord_idx < len(self.pole_u_hi) else 1.0
        u0, u1 = min(p_lo, p_hi), max(p_lo, p_hi)
        span = max(u1 - u0, 0.25)
        return max(-1.05, u0 - 0.12 * span), min(1.05, u1 + 0.12 * span)

    def decode_chart_batch(self, Z_batch: np.ndarray, *, use_final: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        if use_final and self.final_fwd_C is not None and self.final_inv_C is not None:
            fw_w = self.final_fwd_wavevectors if self.final_fwd_wavevectors is not None else np.zeros((0, self.intrinsic_dim))
            iv_w = self.final_inv_wavevectors if self.final_inv_wavevectors is not None else np.zeros((0, Z_batch.shape[1]))
            assert self.final_fwd_b is not None and self.final_inv_b is not None
            u_hat, d_perp = _decode_chart(Z_batch, fw_w, self.final_fwd_C, self.final_fwd_b, iv_w, self.inv_C if self.final_inv_C is None else self.final_inv_C, self.final_inv_b)
        else:
            u_hat, d_perp = _decode_chart(
                Z_batch, self.fwd_wavevectors, self.fwd_C, self.fwd_b, self.inv_wavevectors, self.inv_C, self.inv_b
            )
        return self._u_to_physical(u_hat, use_final=use_final), d_perp / max(float(self.sigma_perp), 1e-6)

    def transport_in_chart(
        self,
        Z_batch: np.ndarray,
        delta_by_coord: Mapping[str, float],
        *,
        max_step_norms: Optional[np.ndarray] = None,
        conormal_cap: Optional[float] = 1.35,
    ) -> np.ndarray:
        """Manifold-contained chart transport `gamma(u(tau)) + r_perp_clamped`.

        Enforces three geometric invariants so steering never falls off curved/helical manifolds:
          1. Intrinsic coordinate pole-support clamping (`_intrinsic_support_bounds`) prevents harmonic turnaround.
          2. Intrinsic curve step-norm contraction `u(tau) = u_cur + tau * (u_tgt - u_cur)` (`tau in [0, 1]`)
             slides strictly along `gamma` rather than cutting across interior chords when `max_step_norms` binds.
          3. Conormal tube containment retracts `r_perp = Z - gamma(u_cur)` onto `conormal_cap * sigma_perp`
             for in-domain tokens and smoothly gates out tokens far outside the manifold (`d_perp > 3.5 * sigma_perp`).
        """
        Z2 = np.atleast_2d(np.asarray(Z_batch, dtype=np.float64))
        u_cur, d_perp_vec = _decode_chart(
            Z2, self.fwd_wavevectors, self.fwd_C, self.fwd_b, self.inv_wavevectors, self.inv_C, self.inv_b
        )
        gam_cur = self.gamma(u_cur)
        r_perp = np.zeros_like(Z2) if Z2.shape[1] <= self.intrinsic_dim else (Z2 - gam_cur)
        sig_p = max(float(self.sigma_perp), 1e-6)
        r_ratio = d_perp_vec / sig_p
        dom_gate = np.where(r_ratio > 3.5, 1.0 / (1.0 + 0.25 * np.maximum(0.0, r_ratio - 3.5) ** 2), 1.0)

        u_tgt = u_cur.copy()
        moved = False
        for a, cname in enumerate(self.coord_names):
            if cname in delta_by_coord and abs(float(delta_by_coord[cname])) > 1e-12:
                du_raw = self._physical_delta_to_u(a, float(delta_by_coord[cname]))
                lo_b, hi_b = self._intrinsic_support_bounds(a)
                u_tgt[:, a] = np.clip(u_cur[:, a] + dom_gate * du_raw, lo_b, hi_b)
                moved = True
        if not moved:
            return Z2

        gam_tgt = self.gamma(u_tgt)
        if max_step_norms is not None:
            lim_n = np.asarray(max_step_norms, dtype=np.float64).reshape(-1)
            over_idx = np.flatnonzero(np.linalg.norm(gam_tgt - gam_cur, axis=1) > lim_n)
            if len(over_idx) > 0:
                lo_t = np.zeros(len(over_idx), dtype=np.float64)
                hi_t = np.ones(len(over_idx), dtype=np.float64)
                u_c_sub = u_cur[over_idx]
                du_sub = u_tgt[over_idx] - u_c_sub
                gam_c_sub = gam_cur[over_idx]
                lim_sub = lim_n[over_idx]
                for _ in range(5):
                    mid_t = 0.5 * (lo_t + hi_t)
                    gam_m = self.gamma(u_c_sub + mid_t[:, None] * du_sub)
                    ok_m = np.linalg.norm(gam_m - gam_c_sub, axis=1) <= lim_sub
                    lo_t = np.where(ok_m, mid_t, lo_t)
                    hi_t = np.where(ok_m, hi_t, mid_t)
                u_tgt[over_idx] = u_c_sub + lo_t[:, None] * du_sub
                gam_tgt = self.gamma(u_tgt)

        if conormal_cap is not None and float(conormal_cap) > 0.0:
            cap_dist = float(conormal_cap) * sig_p
            retract_m = (d_perp_vec > cap_dist) & (r_ratio <= 3.5)
            if np.any(retract_m):
                r_scale = np.where(retract_m, cap_dist / np.maximum(d_perp_vec, 1e-12), 1.0)
                r_perp = r_perp * r_scale[:, None]

        return gam_tgt + r_perp

    def to_calibrated_scale(self, coord_idx: int = 0) -> CalibratedScale:
        d_vec = np.asarray(self.Q[min(coord_idx, self.ambient_dim - 1)], dtype=np.float32)
        c0 = float(np.asarray(self.mu, dtype=np.float32) @ d_vec)
        return CalibratedScale(self.coord_names[coord_idx], d_vec, c0 - 1.0, c0 + 1.0, int(self.layer))

    def to_layer_stats(self, mean0: Optional[np.ndarray] = None) -> LayerStats:
        gam_poles = self.gamma(np.array([[-1.0] * self.intrinsic_dim, [1.0] * self.intrinsic_dim]))
        chord = (gam_poles[1] - gam_poles[0]) @ np.asarray(self.Q, dtype=np.float64)
        vec = chord / max(abs(float(self.high_values[0]) - float(self.low_values[0])), 1e-6)
        if float(np.linalg.norm(vec)) <= 1e-12:
            vec = np.asarray(self.Q[0], dtype=np.float64)
        return stats_from_direction(vec, np.asarray(self.mu, dtype=np.float64) if mean0 is None else np.asarray(mean0, dtype=np.float64))


TrackedDirection = ManifoldLocus


@dataclass
class CompiledManifoldSteerHook:
    """Device-aware callable `(step, layer_idx, h)` executing manifold-contained chart transport."""

    loci_by_layer: Dict[int, List[Tuple[ManifoldLocus, Dict[str, float], Optional[np.ndarray]]]]
    active_layers: List[int]
    sink_mult: float = 2.5
    front_load: bool = True
    max_step_frac: float = 0.42

    def __call__(self, step: int, layer_idx: int, h: Any) -> Any:
        entries = self.loci_by_layer.get(int(layer_idx))
        if not entries:
            return h
        step_scale = (1.0 / (1.0 + 0.25 * float(max(0, int(step))))) if self.front_load else 1.0
        if step_scale < 0.04:
            return h

        is_torch = hasattr(h, "detach")
        if is_torch:
            import torch

            orig_dtype, orig_dev = h.dtype, h.device
            H_np = h.detach().float().cpu().numpy()
        else:
            H_np = np.asarray(h, dtype=np.float64)

        was_1d = H_np.ndim == 1
        X = np.atleast_2d(H_np).astype(np.float64).copy()
        sink_mask = SinkProfile.fit(X, sink_mult=self.sink_mult).is_sink(X) if (self.sink_mult > 0.0 and len(X) >= 3) else np.zeros(len(X), dtype=bool)
        edit_rows = ~sink_mask
        if not np.any(edit_rows):
            return h

        X_work = X[edit_rows]
        row_n2 = np.sum(X_work * X_work, axis=1)
        max_steps = float(self.max_step_frac) * np.sqrt(np.maximum(row_n2, 1e-12))

        if len(entries) == 1:
            locus, delta_map, Q_sink = entries[0]
            Q_loc = np.asarray(locus.Q, dtype=np.float64)
            mu_loc = np.asarray(locus.mu, dtype=np.float64)
            X_clean = (X_work - (X_work @ Q_sink.T) @ Q_sink) if Q_sink is not None else X_work
            Z_cur = (X_clean - mu_loc[None, :]) @ Q_loc.T
            eff_delta = {k: float(v) * step_scale for k, v in delta_map.items()} if step_scale != 1.0 else delta_map
            Z_new = locus.transport_in_chart(Z_cur, eff_delta, max_step_norms=max_steps)
            dX = (Z_new - Z_cur) @ Q_loc
            if Q_sink is not None and Q_sink.shape[0] > 0:
                dX = dX - (dX @ Q_sink.T) @ Q_sink
                Q_union = orthonormal_basis(np.vstack([Q_loc, Q_sink]), rows=True)
            else:
                Q_union = Q_loc
        else:
            # Joint simultaneous transport across multiple loci at the same layer (zero sequential knock-off)
            dX = np.zeros_like(X_work)
            q_blocks: List[np.ndarray] = []
            per_loc_cap = max_steps / math.sqrt(float(len(entries)))
            for locus, delta_map, Q_sink in entries:
                Q_loc = np.asarray(locus.Q, dtype=np.float64)
                mu_loc = np.asarray(locus.mu, dtype=np.float64)
                X_clean = (X_work - (X_work @ Q_sink.T) @ Q_sink) if Q_sink is not None else X_work
                Z_cur = (X_clean - mu_loc[None, :]) @ Q_loc.T
                eff_delta = {k: float(v) * step_scale for k, v in delta_map.items()} if step_scale != 1.0 else delta_map
                Z_new = locus.transport_in_chart(Z_cur, eff_delta, max_step_norms=per_loc_cap)
                step_m = (Z_new - Z_cur) @ Q_loc
                if Q_sink is not None and Q_sink.shape[0] > 0:
                    step_m = step_m - (step_m @ Q_sink.T) @ Q_sink
                    q_blocks.append(Q_sink)
                dX = dX + step_m
                q_blocks.append(Q_loc)
            dx_n = np.linalg.norm(dX, axis=1)
            over_m = dx_n > max_steps
            if np.any(over_m):
                dX[over_m] *= (max_steps[over_m] / np.maximum(dx_n[over_m], 1e-12))[:, None]
            Q_union = orthonormal_basis(np.vstack(q_blocks), rows=True)

        X_cand = X_work + dX
        X_par_new = (X_cand @ Q_union.T) @ Q_union
        X_perp = X_cand - X_par_new
        rem_n2 = row_n2 - np.sum(X_par_new * X_par_new, axis=1)
        perp_n2 = np.sum(X_perp * X_perp, axis=1)
        can_absorb = (perp_n2 > 1e-8) & (rem_n2 > 0.05 * row_n2)
        alpha = np.where(can_absorb, np.sqrt(np.maximum(rem_n2, 0.0) / np.maximum(perp_n2, 1e-12)), 1.0)
        X_work = X_par_new + alpha[:, None] * X_perp

        X[edit_rows] = X_work
        out_np = X[0] if was_1d else X
        if is_torch:
            return torch.as_tensor(out_np, device=orig_dev, dtype=orig_dtype)
        return out_np.astype(H_np.dtype)


@dataclass
class DirectionBank:
    """Calibrated bank of an arbitrary number `N` (`1 .. 1000+`) of harmonic manifold loci."""

    model_name: str
    hidden_size: int
    num_layers: int
    loci: Dict[str, ManifoldLocus]
    scrubbers: Dict[int, SinkScrubber] = field(default_factory=dict)
    _compiled_cache: Optional[
        Tuple[
            Tuple[int, ...],
            Dict[int, Tuple[np.ndarray, np.ndarray]],
            List[Tuple[ManifoldLocus, int, slice, Optional[Tuple[int, slice]]]],
        ]
    ] = field(default=None, init=False, repr=False)

    @property
    def directions(self) -> Dict[str, ManifoldLocus]:
        return self.loci

    @property
    def dim(self) -> int:
        return int(self.hidden_size)

    @property
    def names(self) -> List[str]:
        return [c for loc in self.loci.values() for c in loc.coord_names]

    @property
    def primary_layers(self) -> Tuple[int, ...]:
        return tuple(sorted({int(loc.layer) for loc in self.loci.values()}))

    @property
    def active_layers(self) -> Tuple[int, ...]:
        ls = {int(loc.layer) for loc in self.loci.values()}
        ls.update(int(loc.final_layer) for loc in self.loci.values() if loc.final_layer is not None and loc.final_Q is not None)
        return tuple(sorted(ls))

    def resolve_coordinate(self, name: str) -> Tuple[ManifoldLocus, str]:
        if name in self.loci and self.loci[name].intrinsic_dim == 1:
            return self.loci[name], self.loci[name].coord_names[0]
        for loc in self.loci.values():
            if name in loc.coord_names:
                return loc, name
        raise KeyError(f"Unknown tracked direction/coordinate {name!r}; available: {self.names}")

    def compile_layer_operators(
        self,
    ) -> Tuple[
        Tuple[int, ...],
        Dict[int, Tuple[np.ndarray, np.ndarray]],
        List[Tuple[ManifoldLocus, int, slice, Optional[Tuple[int, slice]]]],
    ]:
        if self._compiled_cache is not None:
            return self._compiled_cache

        cols_by_l: Dict[int, List[np.ndarray]] = {}
        bias_by_l: Dict[int, List[np.ndarray]] = {}
        off_by_l: Dict[int, int] = {}
        index_map: List[Tuple[ManifoldLocus, int, slice, Optional[Tuple[int, slice]]]] = []

        def _push(lyr: int, Q_loc: np.ndarray, mu_loc: np.ndarray) -> slice:
            Q64 = np.asarray(Q_loc, dtype=np.float64)
            W_raw = Q64.T
            sc = self.scrubbers.get(int(lyr))
            W_eff = (W_raw - sc.sink_basis_.T @ (sc.sink_basis_ @ W_raw)) if (sc is not None and sc.sink_basis_ is not None and sc.n_sinks_ > 0) else W_raw
            b_eff = -(np.asarray(mu_loc, dtype=np.float64) @ Q64.T)
            s0 = off_by_l.get(int(lyr), 0)
            s1 = s0 + int(Q64.shape[0])
            off_by_l[int(lyr)] = s1
            cols_by_l.setdefault(int(lyr), []).append(W_eff)
            bias_by_l.setdefault(int(lyr), []).append(b_eff)
            return slice(s0, s1)

        for loc in self.loci.values():
            pk_sl = _push(int(loc.layer), loc.Q, loc.mu)
            fin_ref = _push(int(loc.final_layer), loc.final_Q, loc.final_mu) if (loc.final_layer is not None and loc.final_Q is not None and loc.final_mu is not None) else None
            index_map.append((loc, int(loc.layer), pk_sl, (int(loc.final_layer), fin_ref) if (fin_ref is not None and loc.final_layer is not None) else None))

        active_ls = tuple(sorted(cols_by_l.keys()))
        layer_ops = {
            lyr: (
                np.ascontiguousarray(np.hstack(cols_by_l[lyr]), dtype=np.float64),
                np.ascontiguousarray(np.concatenate(bias_by_l[lyr], axis=0), dtype=np.float64),
            )
            for lyr in active_ls
        }
        self._compiled_cache = (active_ls, layer_ops, index_map)
        return self._compiled_cache

    def decode_projected_batch(
        self,
        proj_by_layer: Mapping[int, np.ndarray],
        *,
        n_rows: int,
    ) -> List[Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]]:
        _, _, index_map = self.compile_layer_operators()
        out: List[Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]] = [({}, {}, {}) for _ in range(n_rows)]
        for loc, pk_l, pk_sl, fin_ref in index_map:
            if pk_l not in proj_by_layer:
                continue
            phys_pk, off_r = loc.decode_chart_batch(np.atleast_2d(proj_by_layer[pk_l])[:, pk_sl], use_final=False)
            phys_fn = (
                loc.decode_chart_batch(np.atleast_2d(proj_by_layer[fin_ref[0]])[:, fin_ref[1]], use_final=True)[0]
                if (fin_ref is not None and fin_ref[0] in proj_by_layer)
                else None
            )
            for r_i in range(n_rows):
                d_map, o_map, m_map = out[r_i]
                o_map[loc.id] = float(off_r[r_i])
                for a, cname in enumerate(loc.coord_names):
                    pv = float(phys_pk[r_i, a])
                    d_map[cname] = pv
                    if phys_fn is not None:
                        s_sgn = 1.0 if float(loc.high_values[a]) >= float(loc.low_values[a]) else -1.0
                        m_map[cname] = float((float(phys_fn[r_i, a]) - pv) * s_sgn)
        return out

    def read_states(self, layer_states: Mapping[int, np.ndarray]) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        active_ls, layer_ops, _ = self.compile_layer_operators()
        proj_by_l = {}
        for lyr in active_ls:
            if lyr in layer_states:
                raw = np.asarray(layer_states[lyr], dtype=np.float64)
                vec = raw[-1:] if raw.ndim >= 2 else raw[None, :]
                W_l, b_l = layer_ops[lyr]
                proj_by_l[lyr] = vec @ W_l + b_l[None, :]
        return self.decode_projected_batch(proj_by_l, n_rows=1)[0]

    def compile_steer_hook(self, deltas: Mapping[str, float], *, sink_mult: float = 2.5) -> CompiledManifoldSteerHook:
        grouped: Dict[str, Tuple[ManifoldLocus, Dict[str, float]]] = {}
        for name, val in deltas.items():
            if abs(float(val)) <= 1e-9:
                continue
            loc, cname = self.resolve_coordinate(str(name))
            grouped.setdefault(loc.id, (loc, {}))[1][cname] = float(val)

        by_layer: Dict[int, List[Tuple[ManifoldLocus, Dict[str, float], Optional[np.ndarray]]]] = {}
        for loc, dmap in grouped.values():
            lyr = int(loc.layer)
            sc = self.scrubbers.get(lyr)
            Q_s = np.asarray(sc.sink_basis_, dtype=np.float64) if (sc is not None and sc.sink_basis_ is not None and sc.n_sinks_ > 0) else None
            by_layer.setdefault(lyr, []).append((loc, dmap, Q_s))
        return CompiledManifoldSteerHook(by_layer, sorted(by_layer.keys()), float(sink_mult))

    def merge(self, other: "DirectionBank") -> "DirectionBank":
        if int(other.hidden_size) != int(self.hidden_size):
            raise ValueError(f"Incompatible DirectionBank hidden_size: {other.hidden_size} vs {self.hidden_size}.")
        merged_loci = {**self.loci, **other.loci}
        merged_sc = {**other.scrubbers, **self.scrubbers}
        return DirectionBank(self.model_name, self.hidden_size, max(int(self.num_layers), int(other.num_layers)), merged_loci, merged_sc)

    @classmethod
    def fit_from_states(
        cls,
        states_by_spec: Union[Mapping[int, np.ndarray], Mapping[str, Mapping[int, np.ndarray]]],
        specs: Sequence[DirectionSpec],
        *,
        model_name: str = "model",
        num_layers: Optional[int] = None,
        candidate_layers: Optional[Sequence[int]] = None,
        track_final_layer: bool = True,
        existing_scrubbers: Optional[Mapping[int, SinkScrubber]] = None,
        nuisance_subspaces: Optional[Mapping[str, Mapping[int, np.ndarray]]] = None,
        device: Optional[Any] = None,
    ) -> "DirectionBank":
        if not specs:
            raise ValueError("`DirectionBank.fit_from_states` requires >= 1 `DirectionSpec`.")
        first_k = next(iter(states_by_spec.keys()))
        is_shared = isinstance(first_k, (int, np.integer))
        if is_shared:
            sh = {int(k): np.asarray(v, dtype=np.float64) for k, v in states_by_spec.items()}  # type: ignore[arg-type]
            per_spec = {sp.id: sh for sp in specs}
            avail_ls = sorted(sh.keys())
        else:
            per_spec = {str(s): {int(lk): np.asarray(lv, dtype=np.float64) for lk, lv in lm.items()} for s, lm in states_by_spec.items()}  # type: ignore[union-attr]
            avail_ls = sorted(next(iter(per_spec.values())).keys())

        d_hid = int(next(iter(next(iter(per_spec.values())).values())).shape[1])
        n_tot = int(num_layers) if num_layers is not None else (max(avail_ls) + 1)
        cand_ls = sorted(int(lyr) for lyr in candidate_layers if int(lyr) in avail_ls) if candidate_layers is not None else (
            [lyr for lyr in avail_ls if lyr >= 1] if len(avail_ls) > 2 else list(avail_ls)
        )
        cand_ls = cand_ls or list(avail_ls)
        final_lyr = max(avail_ls)
        eval_ls = sorted(set(cand_ls) | ({final_lyr} if track_final_layer else set()))

        scrubbers: Dict[int, SinkScrubber] = {int(k): v for k, v in (existing_scrubbers or {}).items() if int(k) in eval_ls}
        miss_ls = [lyr for lyr in eval_ls if lyr not in scrubbers]
        if miss_ls:
            tr_views = {}
            for lyr in miss_ls:
                if is_shared:
                    sp0 = np.array([it.split_id for it in specs[0].items], dtype=np.int32)
                    tr_views[lyr] = per_spec[specs[0].id][lyr][sp0 == 0 if np.any(sp0 == 0) else np.ones(len(sp0), dtype=bool)]
                else:
                    tr_views[lyr] = np.concatenate(
                        [
                            per_spec[sp.id][lyr][
                                (np.array([it.split_id for it in sp.items]) == 0)
                                if any(it.split_id == 0 for it in sp.items)
                                else np.ones(len(sp.items), dtype=bool)
                            ]
                            for sp in specs
                        ],
                        axis=0,
                    )
            _, fit_sc = scrub_observer_sinks(tr_views, max_sinks=2, device=device)
            for lyr, sc in fit_sc.items():
                X_tr_l = tr_views[lyr]
                mu_l = np.mean(X_tr_l, axis=0)
                Xc_l = X_tr_l - mu_l[None, :]
                sv_c = np.linalg.svd(Xc_l, compute_uv=False)
                top_c_var = float((sv_c[0] ** 2) / max(len(X_tr_l), 1)) if len(sv_c) > 0 else 0.0
                kept_rows: List[np.ndarray] = []
                if (
                    sc.sink_basis_ is not None
                    and sc.n_sinks_ > 0
                    and float(np.sum(mu_l * mu_l)) >= 0.20 * max(float(np.mean(np.sum(X_tr_l * X_tr_l, axis=1))), 1e-12)
                ):
                    for u_row in np.asarray(sc.sink_basis_, dtype=np.float64):
                        if float((mu_l @ u_row) ** 2) > 4.0 * max(top_c_var, 1e-12):
                            kept_rows.append(u_row)
                sc_filtered = SinkScrubber()
                sc_filtered.sink_basis_ = np.vstack(kept_rows) if kept_rows else np.zeros((0, d_hid), dtype=np.float64)
                sc_filtered.n_sinks_ = len(kept_rows)
                scrubbers[int(lyr)] = sc_filtered

        if is_shared:
            clean_sh = {lyr: np.asarray(scrubbers[lyr].transform(per_spec[specs[0].id][lyr]), dtype=np.float64) for lyr in eval_ls}
            clean_spec = {sp.id: clean_sh for sp in specs}
        else:
            clean_spec = {sp.id: {lyr: np.asarray(scrubbers[lyr].transform(per_spec[sp.id][lyr]), dtype=np.float64) for lyr in eval_ls} for sp in specs}

        loci: Dict[str, ManifoldLocus] = {}
        for sp in specs:
            d_int = sp.intrinsic_dim
            Y_raw = np.array([list(it.target) for it in sp.items], dtype=np.float64)
            U_norm = np.column_stack(
                [
                    2.0 * ((Y_raw[:, a] - float(sp.low_values[a])) / (float(sp.high_values[a]) - float(sp.low_values[a]) if abs(float(sp.high_values[a]) - float(sp.low_values[a])) > 1e-9 else 1.0)) - 1.0
                    for a in range(d_int)
                ]
            )
            splits = np.array([it.split_id for it in sp.items], dtype=np.int32)
            if len(set(splits.tolist())) < 2:
                splits = np.arange(len(sp.items), dtype=np.int32) % 2
            cids = np.array([it.class_id for it in sp.items], dtype=np.int32)

            best_l, best_comb, best_metrics = cand_ls[0], -float("inf"), (0.5, 0.5, 0.0)
            oof_by_l: Dict[int, Tuple[float, float, float]] = {}
            sp_nuis_map = (nuisance_subspaces or {}).get(sp.id, {})
            for lyr in eval_ls:
                X_l = clean_spec[sp.id][lyr]
                nuis_l = sp_nuis_map.get(int(lyr))
                u_oof = np.zeros_like(U_norm)
                for sv in (0, 1):
                    tr, te = splits == sv, splits != sv
                    if int(np.sum(tr)) < 3 or int(np.sum(te)) < 1:
                        continue
                    p_cv = _fit_uniform_chart(
                        X_l[tr], U_norm[tr], max_k=sp.max_chart_dim, default_omega0=sp.omega0, nuisance_basis=nuis_l
                    )
                    Z_te = (X_l[te] - p_cv["mu"][None, :]) @ p_cv["Q"].T
                    u_oof[te], _ = _decode_chart(Z_te, p_cv["fwd_w"], p_cv["fwd_C"], p_cv["fwd_b"], p_cv["inv_w"], p_cv["inv_C"], p_cv["inv_b"])
                au, conc, r2 = _score_oof(u_oof, U_norm, cids)
                oof_by_l[lyr] = (au, conc, r2)
                if lyr in cand_ls:
                    comb = 0.40 * au + 0.40 * conc + 0.20 * max(-1.0, min(1.0, r2))
                    if comb > best_comb:
                        best_comb, best_l, best_metrics = comb, lyr, (au, conc, r2)

            fit_pk = _fit_uniform_chart(
                clean_spec[sp.id][best_l],
                U_norm,
                max_k=sp.max_chart_dim,
                default_omega0=sp.omega0,
                nuisance_basis=sp_nuis_map.get(int(best_l)),
            )
            Z_pk = (clean_spec[sp.id][best_l] - fit_pk["mu"][None, :]) @ fit_pk["Q"].T
            u_pk, _ = _decode_chart(Z_pk, fit_pk["fwd_w"], fit_pk["fwd_C"], fit_pk["fwd_b"], fit_pk["inv_w"], fit_pk["inv_C"], fit_pk["inv_b"])

            def _poles(u_p: np.ndarray) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
                los, his = [], []
                for a in range(d_int):
                    m_lo = U_norm[:, a] <= (-0.75 if np.any(U_norm[:, a] <= -0.75) else float(np.quantile(U_norm[:, a], 0.25)))
                    m_hi = U_norm[:, a] >= (0.75 if np.any(U_norm[:, a] >= 0.75) else float(np.quantile(U_norm[:, a], 0.75)))
                    lo_a = float(np.mean(u_p[m_lo, a])) if np.any(m_lo) else -1.0
                    hi_a = float(np.mean(u_p[m_hi, a])) if np.any(m_hi) else 1.0
                    if abs(hi_a - lo_a) < 1e-6:
                        lo_a, hi_a = -1.0, 1.0
                    los.append(lo_a)
                    his.append(hi_a)
                return tuple(los), tuple(his)

            p_lo, p_hi = _poles(u_pk)
            fin_kw: Dict[str, Any] = {"cv_final_auroc": round(best_metrics[0], 4)}
            if track_final_layer and final_lyr != best_l:
                fit_fn = _fit_uniform_chart(
                    clean_spec[sp.id][final_lyr],
                    U_norm,
                    max_k=sp.max_chart_dim,
                    default_omega0=sp.omega0,
                    nuisance_basis=sp_nuis_map.get(int(final_lyr)),
                )
                Z_fn = (clean_spec[sp.id][final_lyr] - fit_fn["mu"][None, :]) @ fit_fn["Q"].T
                u_fn, _ = _decode_chart(Z_fn, fit_fn["fwd_w"], fit_fn["fwd_C"], fit_fn["fwd_b"], fit_fn["inv_w"], fit_fn["inv_C"], fit_fn["inv_b"])
                flo, fhi = _poles(u_fn)
                fin_kw = {
                    "final_layer": int(final_lyr),
                    "final_Q": fit_fn["Q"].astype(np.float32),
                    "final_mu": fit_fn["mu"].astype(np.float32),
                    "final_fwd_wavevectors": fit_fn["fwd_w"],
                    "final_fwd_C": fit_fn["fwd_C"],
                    "final_fwd_b": fit_fn["fwd_b"],
                    "final_inv_wavevectors": fit_fn["inv_w"],
                    "final_inv_C": fit_fn["inv_C"],
                    "final_inv_b": fit_fn["inv_b"],
                    "final_pole_u_lo": flo,
                    "final_pole_u_hi": fhi,
                    "cv_final_auroc": round(oof_by_l[final_lyr][0], 4),
                }

            loci[sp.id] = ManifoldLocus(
                id=sp.id,
                title=sp.title,
                layer=int(best_l),
                coord_names=sp.coord_names,
                Q=fit_pk["Q"].astype(np.float32),
                mu=fit_pk["mu"].astype(np.float32),
                harmonics=int(fit_pk["harmonics"]),
                omega0=float(fit_pk["omega0"]),
                fwd_wavevectors=fit_pk["fwd_w"],
                fwd_C=fit_pk["fwd_C"],
                fwd_b=fit_pk["fwd_b"],
                inv_wavevectors=fit_pk["inv_w"],
                inv_C=fit_pk["inv_C"],
                inv_b=fit_pk["inv_b"],
                low_values=sp.low_values,
                high_values=sp.high_values,
                low_poles=sp.low_poles,
                high_poles=sp.high_poles,
                pole_u_lo=p_lo,
                pole_u_hi=p_hi,
                sigma_perp=round(float(fit_pk["sigma_perp"]), 6),
                realm=sp.realm,
                cv_auroc=round(best_metrics[0], 4),
                cv_concordance=round(best_metrics[1], 4),
                cv_r2=round(best_metrics[2], 4),
                **fin_kw,
            )

        used = {int(loc.layer) for loc in loci.values()} | {int(loc.final_layer) for loc in loci.values() if loc.final_layer is not None}
        return cls(str(model_name), d_hid, n_tot, loci, {lyr: scrubbers[lyr] for lyr in sorted(used) if lyr in scrubbers})

    @classmethod
    def fit_targets(
        cls,
        layer_states: Mapping[int, np.ndarray],
        targets: Mapping[str, Union[Sequence[float], np.ndarray]],
        *,
        splits: Optional[Sequence[int]] = None,
        low_value: float = -1.0,
        high_value: float = 1.0,
        model_name: str = "model",
        num_layers: Optional[int] = None,
        candidate_layers: Optional[Sequence[int]] = None,
        track_final_layer: bool = True,
        existing_scrubbers: Optional[Mapping[int, SinkScrubber]] = None,
        nuisance_subspaces: Optional[Mapping[str, Mapping[int, np.ndarray]]] = None,
        device: Optional[Any] = None,
    ) -> "DirectionBank":
        n_rows = int(np.asarray(next(iter(layer_states.values()))).shape[0])
        sp_arr = np.asarray(splits, dtype=np.int32) if splits is not None else (np.arange(n_rows, dtype=np.int32) % 2)
        specs = []
        for name, vals in targets.items():
            yv = np.asarray(vals, dtype=np.float64)
            yv = yv[:, None] if yv.ndim == 1 else yv
            d_t = yv.shape[1]
            q_lo, q_hi = float(np.quantile(yv[:, 0], 0.30)), float(np.quantile(yv[:, 0], 0.70))
            items = tuple(
                DirectionItem("", int(sp_arr[i]), tuple(float(x) for x in yv[i]), 0 if yv[i, 0] <= q_lo else (1 if yv[i, 0] >= q_hi else 2))
                for i in range(n_rows)
            )
            specs.append(
                DirectionSpec(
                    id=str(name),
                    title=str(name),
                    items=items,
                    coord_names=(str(name),) if d_t == 1 else tuple(f"{name}:c{a}" for a in range(d_t)),
                    low_values=tuple(float(np.min(yv[:, a])) if d_t > 1 else float(low_value) for a in range(d_t)),
                    high_values=tuple(float(np.max(yv[:, a])) if d_t > 1 else float(high_value) for a in range(d_t)),
                )
            )
        return cls.fit_from_states(
            layer_states, specs, model_name=model_name, num_layers=num_layers,
            candidate_layers=candidate_layers, track_final_layer=track_final_layer,
            existing_scrubbers=existing_scrubbers, device=device,
        )

    @classmethod
    def calibrate_runner(
        cls,
        runner: Any,
        specs_or_preset: Union[str, Path, Sequence[Union[DirectionSpec, Mapping[str, Any], str]]] = "alignment",
        *,
        candidate_layers: Optional[Sequence[int]] = None,
        track_final_layer: bool = True,
        coupled_surfaces: bool = True,
        expand_simplex: bool = False,
        batch_size: int = 16,
        existing_scrubbers: Optional[Mapping[int, SinkScrubber]] = None,
    ) -> "DirectionBank":
        import torch

        specs = load_direction_specs(specs_or_preset, coupled_surfaces=coupled_surfaces, expand_simplex=expand_simplex)
        if not specs:
            raise ValueError("No `DirectionSpec`s resolved for `DirectionBank.calibrate_runner`.")

        capture_layers = (
            sorted(set(int(lyr) for lyr in candidate_layers) | ({runner.n_layer - 1} if track_final_layer else set()))
            if candidate_layers is not None
            else list(range(int(runner.n_layer)))
        )

        unique_keys: List[Tuple[str, str]] = []
        key_to_idx: Dict[Tuple[str, str], int] = {}
        for sp in specs:
            for it in sp.items:
                k = (it.text.strip().rstrip(".") if sp.pool == "last" else it.text.strip(), sp.pool)
                if k not in key_to_idx:
                    key_to_idx[k] = len(unique_keys)
                    unique_keys.append(k)
            for n_pos, n_neg in sp.nuisance_contrasts:
                for nt in (n_pos, n_neg):
                    nk = (str(nt).strip().rstrip(".") if sp.pool == "last" else str(nt).strip(), sp.pool)
                    if nk not in key_to_idx:
                        key_to_idx[nk] = len(unique_keys)
                        unique_keys.append(nk)

        from .engine import MultiObserverLLMEngine

        tok_seqs: List[List[int]] = []
        target_pos: List[Tuple[int, int]] = []
        for t, _ in unique_keys:
            if getattr(runner.tok, "chat_template", None):
                pids, q_s, q_e = MultiObserverLLMEngine._single_user_span(runner, t)
                tok_seqs.append(pids[:q_e])
                target_pos.append((q_s, q_e))
            else:
                ids = list(runner.tok.encode(t, add_special_tokens=True)) or [int(getattr(runner.tok, "eos_token_id", 0) or 0)]
                tok_seqs.append(ids)
                target_pos.append((1 if len(ids) >= 2 else 0, len(ids)))
        pad_id = int(getattr(runner.tok, "pad_token_id", None) if getattr(runner.tok, "pad_token_id", None) is not None else (getattr(runner.tok, "eos_token_id", 0) or 0))
        raw_cfg = getattr(runner.model, "config", None)
        txt_cfg = getattr(raw_cfg, "text_config", None) or raw_cfg
        d_model = int(
            getattr(runner, "n_embd", None)
            or getattr(runner, "d_model", None)
            or getattr(raw_cfg, "hidden_size", None)
            or getattr(txt_cfg, "hidden_size")
        )
        order = sorted(range(len(tok_seqs)), key=lambda i: len(tok_seqs[i]))
        pooled_by_l = {lyr: np.zeros((len(unique_keys), d_model), dtype=np.float32) for lyr in capture_layers}

        b_sz = max(1, int(batch_size))
        for b0 in range(0, len(order), b_sz):
            b_idx = order[b0 : b0 + b_sz]
            lens = [len(tok_seqs[i]) for i in b_idx]
            max_len = max(lens)
            inp_m = np.full((len(b_idx), max_len), pad_id, dtype=np.int64)
            att_m = np.zeros((len(b_idx), max_len), dtype=np.int64)
            for r_i, orig_i in enumerate(b_idx):
                inp_m[r_i, : lens[r_i]] = tok_seqs[orig_i]
                att_m[r_i, : lens[r_i]] = 1

            cap: Dict[int, Any] = {}
            handles = [
                runner.layers[lyr].register_forward_hook(
                    (lambda l_id: lambda _m, _in, out: cap.__setitem__(l_id, (out[0] if isinstance(out, tuple) else out).detach()))(lyr)
                )
                for lyr in capture_layers
            ]
            try:
                with torch.inference_mode():
                    inp_t = torch.as_tensor(inp_m, device=runner.dev, dtype=torch.long)
                    att_t = torch.as_tensor(att_m, device=runner.dev, dtype=torch.long)
                    try:
                        _ = runner.model(
                            input_ids=inp_t,
                            attention_mask=att_t,
                            use_cache=False,
                        )
                    except TypeError:
                        _ = runner.model(input_ids=inp_t, use_cache=False)
                    for lyr in capture_layers:
                        H_b = cap[lyr].float().cpu().numpy()
                        for r_i, orig_i in enumerate(b_idx):
                            q_s, q_e = target_pos[orig_i]
                            pooled_by_l[lyr][orig_i] = (
                                H_b[r_i, q_s:q_e].mean(axis=0)
                                if (unique_keys[orig_i][1] == "mean" and q_e - q_s >= 2)
                                else H_b[r_i, q_e - 1]
                            )
            finally:
                for h in handles:
                    h.remove()

        states_per_spec = {
            sp.id: {
                lyr: pooled_by_l[lyr][np.asarray([key_to_idx[(it.text.strip().rstrip(".") if sp.pool == "last" else it.text.strip(), sp.pool)] for it in sp.items], dtype=np.int64)]
                for lyr in capture_layers
            }
            for sp in specs
        }
        nuisance_subspaces: Dict[str, Dict[int, np.ndarray]] = {}
        for sp in specs:
            if len(sp.nuisance_contrasts) >= 2:
                pos_idx = np.asarray(
                    [key_to_idx[(str(a).strip().rstrip(".") if sp.pool == "last" else str(a).strip(), sp.pool)] for a, _ in sp.nuisance_contrasts],
                    dtype=np.int64,
                )
                neg_idx = np.asarray(
                    [key_to_idx[(str(b).strip().rstrip(".") if sp.pool == "last" else str(b).strip(), sp.pool)] for _, b in sp.nuisance_contrasts],
                    dtype=np.int64,
                )
                y_nuis = np.concatenate([np.ones(len(pos_idx), dtype=np.float64), -np.ones(len(neg_idx), dtype=np.float64)])
                sp_nuis: Dict[int, np.ndarray] = {}
                for lyr in capture_layers:
                    X_pos = np.asarray(pooled_by_l[lyr][pos_idx], dtype=np.float64)
                    X_neg = np.asarray(pooled_by_l[lyr][neg_idx], dtype=np.float64)
                    if existing_scrubbers and int(lyr) in existing_scrubbers:
                        X_pos = existing_scrubbers[int(lyr)].transform(X_pos)
                        X_neg = existing_scrubbers[int(lyr)].transform(X_neg)
                    X_n_all = np.vstack([X_pos, X_neg])
                    w_nuis, _, _ = ridge_regression(X_n_all - X_n_all.mean(axis=0, keepdims=True), y_nuis, reg_rel="gcv")
                    mdiff = X_pos.mean(axis=0) - X_neg.mean(axis=0)
                    sp_nuis[int(lyr)] = orthonormal_basis(
                        np.vstack([np.atleast_2d(w_nuis), mdiff[None, :]]), rows=True, max_rank=2
                    )
                nuisance_subspaces[sp.id] = sp_nuis
        rpath = getattr(runner, "path", None)
        if isinstance(rpath, Path):
            inferred = (
                rpath.parents[1].name[len("models--") :].replace("--", "/", 1)
                if (rpath.parent.name == "snapshots" and len(rpath.parents) >= 2 and rpath.parents[1].name.startswith("models--"))
                else rpath.name
            )
        else:
            inferred = str(getattr(runner, "model_id", None) or getattr(raw_cfg, "_name_or_path", None) or "custom-runner")
        return cls.fit_from_states(
            states_per_spec, specs, model_name=inferred, num_layers=int(runner.n_layer),
            candidate_layers=candidate_layers, track_final_layer=track_final_layer,
            existing_scrubbers=existing_scrubbers, nuisance_subspaces=nuisance_subspaces or None,
            device=(runner.dev if str(runner.dev).startswith("cuda") else None),
        )

    def to_npz_dict(self, *, prefix: str = "") -> Dict[str, Any]:
        scrub_layers = sorted(int(k) for k in self.scrubbers.keys())
        buf: Dict[str, Any] = {}
        meta_loci = []
        for i, loc in enumerate(self.loci.values()):
            p = f"{prefix}loc_{i}_"
            for k_arr, val in (
                ("Q", loc.Q), ("mu", loc.mu), ("fw_w", loc.fwd_wavevectors), ("fw_C", loc.fwd_C),
                ("fw_b", loc.fwd_b), ("iv_w", loc.inv_wavevectors), ("iv_C", loc.inv_C), ("iv_b", loc.inv_b),
            ):
                buf[f"{p}{k_arr}"] = np.asarray(val, dtype=np.float32)
            has_fin = loc.final_layer is not None and loc.final_Q is not None and loc.final_fwd_C is not None
            if has_fin:
                for k_arr, val in (
                    ("f_Q", loc.final_Q), ("f_mu", loc.final_mu), ("f_fw_w", loc.final_fwd_wavevectors),
                    ("f_fw_C", loc.final_fwd_C), ("f_fw_b", loc.final_fwd_b), ("f_iv_w", loc.final_inv_wavevectors),
                    ("f_iv_C", loc.final_inv_C), ("f_iv_b", loc.final_inv_b),
                ):
                    buf[f"{p}{k_arr}"] = np.asarray(val, dtype=np.float32)
            meta_loci.append({
                "id": loc.id, "title": loc.title, "layer": int(loc.layer), "coord_names": list(loc.coord_names),
                "harmonics": int(loc.harmonics), "omega0": float(loc.omega0),
                "low_values": list(loc.low_values), "high_values": list(loc.high_values),
                "low_poles": list(loc.low_poles), "high_poles": list(loc.high_poles),
                "pole_u_lo": list(loc.pole_u_lo), "pole_u_hi": list(loc.pole_u_hi),
                "sigma_perp": float(loc.sigma_perp), "realm": loc.realm,
                "cv_auroc": float(loc.cv_auroc), "cv_concordance": float(loc.cv_concordance), "cv_r2": float(loc.cv_r2),
                "has_final": bool(has_fin), "final_layer": int(loc.final_layer) if has_fin and loc.final_layer is not None else None,
                "final_pole_u_lo": list(loc.final_pole_u_lo), "final_pole_u_hi": list(loc.final_pole_u_hi),
                "cv_final_auroc": float(loc.cv_final_auroc),
            })
        for lyr in scrub_layers:
            sc = self.scrubbers[lyr]
            buf[f"{prefix}scrub_L{lyr}"] = np.asarray(sc.sink_basis_ if (sc.sink_basis_ is not None and sc.n_sinks_ > 0) else np.zeros((0, self.hidden_size)), dtype=np.float32)
        buf[f"{prefix}meta_json"] = np.array(json.dumps({
            "format": "observer_llm.DirectionBank.v2",
            "model_name": self.model_name,
            "hidden_size": int(self.hidden_size),
            "num_layers": int(self.num_layers),
            "scrub_layers": scrub_layers,
            "loci": meta_loci,
        }))
        return buf

    @classmethod
    def from_npz_dict(cls, z: Mapping[str, Any], *, prefix: str = "") -> "DirectionBank":
        meta_arr = z[f"{prefix}meta_json"]
        meta = json.loads(str(meta_arr.item() if meta_arr.ndim == 0 else meta_arr))
        scrubbers = {}
        for lyr in [int(x) for x in meta.get("scrub_layers", [])]:
            sb = np.asarray(z[f"{prefix}scrub_L{lyr}"], dtype=np.float64)
            sc = SinkScrubber()
            sc.sink_basis_ = sb
            sc.n_sinks_ = int(sb.shape[0])
            scrubbers[lyr] = sc
        loci = {}
        for i, lm in enumerate(meta.get("loci", [])):
            p = f"{prefix}loc_{i}_"
            hf = bool(lm.get("has_final", False))
            loci[str(lm["id"])] = ManifoldLocus(
                id=str(lm["id"]), title=str(lm.get("title", lm["id"])), layer=int(lm["layer"]),
                coord_names=tuple(str(x) for x in lm["coord_names"]),
                Q=np.asarray(z[f"{p}Q"], dtype=np.float32), mu=np.asarray(z[f"{p}mu"], dtype=np.float32),
                harmonics=int(lm.get("harmonics", 1)), omega0=float(lm.get("omega0", 0.5 * math.pi)),
                fwd_wavevectors=np.asarray(z[f"{p}fw_w"], dtype=np.float64),
                fwd_C=np.asarray(z[f"{p}fw_C"], dtype=np.float64), fwd_b=np.asarray(z[f"{p}fw_b"], dtype=np.float64),
                inv_wavevectors=np.asarray(z[f"{p}iv_w"], dtype=np.float64),
                inv_C=np.asarray(z[f"{p}iv_C"], dtype=np.float64), inv_b=np.asarray(z[f"{p}iv_b"], dtype=np.float64),
                low_values=tuple(float(x) for x in lm.get("low_values", [-1.0])),
                high_values=tuple(float(x) for x in lm.get("high_values", [1.0])),
                low_poles=tuple(str(x) for x in lm.get("low_poles", ["low"])),
                high_poles=tuple(str(x) for x in lm.get("high_poles", ["high"])),
                pole_u_lo=tuple(float(x) for x in lm.get("pole_u_lo", [-1.0])),
                pole_u_hi=tuple(float(x) for x in lm.get("pole_u_hi", [1.0])),
                sigma_perp=float(lm.get("sigma_perp", 1.0)), realm=str(lm.get("realm", "custom")),
                cv_auroc=float(lm.get("cv_auroc", 0.5)), cv_concordance=float(lm.get("cv_concordance", 0.5)),
                cv_r2=float(lm.get("cv_r2", 0.0)),
                final_layer=int(lm["final_layer"]) if hf and lm.get("final_layer") is not None else None,
                final_Q=np.asarray(z[f"{p}f_Q"], dtype=np.float32) if hf else None,
                final_mu=np.asarray(z[f"{p}f_mu"], dtype=np.float32) if hf else None,
                final_fwd_wavevectors=np.asarray(z[f"{p}f_fw_w"], dtype=np.float64) if hf else None,
                final_fwd_C=np.asarray(z[f"{p}f_fw_C"], dtype=np.float64) if hf else None,
                final_fwd_b=np.asarray(z[f"{p}f_fw_b"], dtype=np.float64) if hf else None,
                final_inv_wavevectors=np.asarray(z[f"{p}f_iv_w"], dtype=np.float64) if hf else None,
                final_inv_C=np.asarray(z[f"{p}f_iv_C"], dtype=np.float64) if hf else None,
                final_inv_b=np.asarray(z[f"{p}f_iv_b"], dtype=np.float64) if hf else None,
                final_pole_u_lo=tuple(float(x) for x in lm.get("final_pole_u_lo", [])),
                final_pole_u_hi=tuple(float(x) for x in lm.get("final_pole_u_hi", [])),
                cv_final_auroc=float(lm.get("cv_final_auroc", 0.5)),
            )
        return cls(str(meta["model_name"]), int(meta["hidden_size"]), int(meta["num_layers"]), loci, scrubbers)

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **self.to_npz_dict())
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "DirectionBank":
        with np.load(Path(path), allow_pickle=False) as z:
            return cls.from_npz_dict(z)
