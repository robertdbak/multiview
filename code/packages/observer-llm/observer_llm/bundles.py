"""Unified Access & Discovery for Compatible Calibrated `.npz` Bundles (`observer_llm.bundles`).

Makes `statedrive`'s compatible calibrated `.npz` bundle types (`StanceBank`, `DialBank`,
`StateBus`, `EpistemicReaderBank`, and `LayerStats`) directly available alongside
`MultiObserverBundle` without duplicating any loader logic or bloating `MultiObserverBundle`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

import sys

from statedrive import (
    AxisSpec,
    CalibratedScale,
    CompiledSteerHook,
    DialBank,
    EpistemicReaderBank,
    FeedbackRegime,
    LayerStats,
    ModelPort,
    NormRegime,
    PinSpec,
    PromptGate,
    StanceBank,
    StateBus,
    SteerPlan,
    compile_steer_plan,
    load_stats,
    save_stats,
)

for _sib_pkg in ("multiobserver", "statedrive", "llm-cartography"):
    _sib_p = Path(__file__).resolve().parents[2] / _sib_pkg
    if _sib_p.is_dir() and str(_sib_p) not in sys.path:
        sys.path.insert(0, str(_sib_p))

from llm_cartography import Eq1ExternalGlassesBank  # noqa: E402

from .bundle import MultiObserverBundle
from .directions import DirectionBank
from .grounding import KVCartridge


@dataclass
class LayerStatsBundle:
    """Thin typed container around `statedrive.load_stats` (`stats`, `gate`, `layer_weights`)."""

    stats: Dict[int, LayerStats]
    gate: Optional[PromptGate] = None
    layer_weights: Optional[Dict[int, float]] = None

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "LayerStatsBundle":
        stats, gate, lw = load_stats(path)
        return cls(stats=stats, gate=gate, layer_weights=lw)

    def save_npz(self, path: Union[str, Path]) -> Path:
        return save_stats(path, self.stats, gate=self.gate, layer_weights=self.layer_weights)


AnyCalibratedBundle = Union[
    MultiObserverBundle,
    DirectionBank,
    KVCartridge,
    Eq1ExternalGlassesBank,
    StanceBank,
    DialBank,
    StateBus,
    EpistemicReaderBank,
    LayerStatsBundle,
]


def inspect_bundle_kind(path: Union[str, Path]) -> Optional[str]:
    """Identify the calibrated `.npz` bundle type (`allow_pickle=False`) without loading full arrays."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() != ".npz":
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            files = set(z.files)
            if "meta_json" in files:
                meta = json.loads(str(z["meta_json"].item() if z["meta_json"].ndim == 0 else z["meta_json"]))
                fmt = str(meta.get("format", ""))
                if fmt.startswith("observer_llm.MultiObserverBundle"):
                    return "MultiObserverBundle"
                if fmt.startswith("observer_llm.DirectionBank"):
                    return "DirectionBank"
                if fmt.startswith("observer_llm.KVCartridge"):
                    return "KVCartridge"
                if fmt.startswith("observer_llm.WeightSurgery"):
                    return "WeightSurgery"
                if fmt.startswith("statedrive.StanceBank"):
                    return "StanceBank"
                if fmt.startswith("statedrive.DialBank"):
                    return "DialBank"
                if fmt.startswith("statedrive.StateBus"):
                    return "StateBus"
                if "k_shared" in meta and isinstance(meta.get("names"), list) and "m0_W_solo" in files:
                    return "Eq1ExternalGlassesBank"
                return None
            if "A" in files and "B" in files and any(k.endswith("_dir") for k in files):
                return "EpistemicReaderBank"
            if "layers" in files and any(k.endswith("_whole_dir") for k in files):
                return "LayerStatsBundle"
    except Exception:
        return None
    return None


def load_bundle(path: Union[str, Path]) -> AnyCalibratedBundle:
    """Load any supported calibrated `.npz` bundle by delegating to its canonical loader."""
    p = Path(path)
    kind = inspect_bundle_kind(p)
    if kind == "MultiObserverBundle":
        return MultiObserverBundle.load_npz(p)
    if kind == "DirectionBank":
        return DirectionBank.load_npz(p)
    if kind == "KVCartridge":
        return KVCartridge.load_npz(p)
    if kind == "Eq1ExternalGlassesBank":
        return Eq1ExternalGlassesBank.load_npz(p)
    if kind == "StanceBank":
        return StanceBank.load_npz(p)
    if kind == "DialBank":
        return DialBank.load_npz(p)
    if kind == "StateBus":
        return StateBus.load_npz(p)
    if kind == "EpistemicReaderBank":
        return EpistemicReaderBank.load_npz(p)
    if kind == "LayerStatsBundle":
        return LayerStatsBundle.load_npz(p)
    if kind == "WeightSurgery":
        from .surgery import load_surgery_npz

        return load_surgery_npz(p)  # type: ignore[return-value]
    raise ValueError(
        f"Unsupported or unrecognized calibrated `.npz` bundle at {str(p)!r} "
        "(expected MultiObserverBundle, DirectionBank, KVCartridge, Eq1ExternalGlassesBank, "
        "WeightSurgery, StanceBank, DialBank, StateBus, EpistemicReaderBank, or LayerStats)."
    )


def default_bundle_path(model: str) -> Path:
    """Return canonical `artifacts/<safe_model_id>_observer.npz` path for a model identifier."""
    pkg_dir = Path(__file__).resolve().parents[1]
    safe = str(model).strip().rstrip("/").replace("/", "__").replace(":", "__")
    return pkg_dir / "artifacts" / f"{safe}_observer.npz"


def _default_bundle_dirs() -> List[Path]:
    pkg_dir = Path(__file__).resolve().parents[1]
    candidates = [
        pkg_dir / "artifacts",
        Path("/mnt/Data2/data/rag/verda_h200_official_bench"),
        Path("/mnt/Data2/data/research/geomsteer/research/data/capture/clean_text_llm"),
        Path("/mnt/Data2/data/research/geomsteer/app/cache"),
    ]
    return [d for d in candidates if d.is_dir()]


def list_available_bundles(extra_dirs: Sequence[Union[str, Path]] = ()) -> List[Dict[str, Any]]:
    """List compatible `.npz` bundles found in known local bundle directories (non-recursive)."""
    dirs = _default_bundle_dirs() + [Path(d) for d in extra_dirs if Path(d).is_dir()]
    seen: set[Path] = set()
    out: List[Dict[str, Any]] = []
    for d in dirs:
        for f in sorted(d.glob("*.npz")):
            rp = f.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            kind = inspect_bundle_kind(f)
            if kind is None:
                continue
            out.append(
                {
                    "name": f.stem,
                    "kind": kind,
                    "path": str(f),
                    "size_kb": round(f.stat().st_size / 1024.0, 1),
                }
            )
    return out


__all__ = [
    "AnyCalibratedBundle",
    "AxisSpec",
    "CalibratedScale",
    "CompiledSteerHook",
    "DialBank",
    "DirectionBank",
    "EpistemicReaderBank",
    "Eq1ExternalGlassesBank",
    "FeedbackRegime",
    "KVCartridge",
    "LayerStats",
    "LayerStatsBundle",
    "ModelPort",
    "NormRegime",
    "PinSpec",
    "PromptGate",
    "StanceBank",
    "StateBus",
    "SteerPlan",
    "compile_steer_plan",
    "default_bundle_path",
    "inspect_bundle_kind",
    "list_available_bundles",
    "load_bundle",
    "load_stats",
    "save_stats",
]
