"""Emotion & State Cloning ('Alice's Grin Without the Cat').

Extracts the pure affective/pragmatic state from a donor sequence (an emotional paragraph in a text LLM,
or a reference spoken take in a TTS/ASR model) while stripping out:
  1. Donor lexical/phonetic content (`project_off(..., content_basis)`),
  2. Donor speaker/persona identity (`donor_centroid` / `neutral_mean`),
  3. Boundary attention-sink spikes (`drop_first_token`),
and decomposes the extracted state into:
  - `static_offset` (`~85%` of real human emotional expression: held utterance-wide stance), plus
  - `dynamic_contour` (`~15%` normalized relative-time inflection over `0 <= tau <= 1`),
ready to transplant onto any new text, speaker voice, or target model!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

from .linalg import ensure_finite_2d, project_off, scrub_sinks
from .stances import DialBank, StanceBank
from .transfer import ModelPort, StateBus


@dataclass
class ClonedState:
    """Portable, content- & speaker-free emotional/pragmatic state extracted from a donor."""

    static_offset: np.ndarray                        # (D,) utterance-wide held stance shift
    dynamic_contour: Optional[np.ndarray] = None     # (M_knots, D) zero-mean normalized temporal arc
    space: str = "native"                            # "bus" | "native"
    source_model: str = "donor"
    static_energy_share: float = 1.0
    stance_weights: Dict[str, float] = field(default_factory=dict)
    dial_readings: Dict[str, float] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return int(self.static_offset.shape[0])

    def resample(
        self,
        target_steps: int,
        *,
        static_scale: float = 1.0,
        contour_scale: float = 1.0,
    ) -> np.ndarray:
        """Render `(target_steps, D)` state-shift trajectory stretched cleanly onto `target_steps`."""
        t = int(target_steps)
        if t <= 0:
            return np.zeros((0, self.dim), dtype=np.float64)
        base = float(static_scale) * np.asarray(self.static_offset, dtype=np.float64)[None, :]
        if self.dynamic_contour is None or len(self.dynamic_contour) == 0 or abs(float(contour_scale)) <= 1e-8 or t == 1:
            return np.repeat(base, t, axis=0)

        knots = np.asarray(self.dynamic_contour, dtype=np.float64)
        x_old = np.linspace(0.0, 1.0, len(knots))
        x_new = np.linspace(0.0, 1.0, t)
        dyn = np.column_stack([np.interp(x_new, x_old, knots[:, j]) for j in range(self.dim)])
        dyn = dyn - dyn.mean(axis=0, keepdims=True)
        return base + float(contour_scale) * dyn

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "statedrive.ClonedState.v1",
            "space": self.space,
            "source_model": self.source_model,
            "static_energy_share": float(self.static_energy_share),
            "stance_weights": self.stance_weights,
            "dial_readings": self.dial_readings,
        }
        dyn = np.zeros((0, self.dim), dtype=np.float64) if self.dynamic_contour is None else self.dynamic_contour
        np.savez_compressed(
            p,
            meta_json=json.dumps(meta),
            static_offset=np.asarray(self.static_offset, dtype=np.float32),
            dynamic_contour=np.asarray(dyn, dtype=np.float32),
        )
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "ClonedState":
        z = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        dyn = z["dynamic_contour"].astype(np.float64)
        return cls(
            static_offset=z["static_offset"].astype(np.float64),
            dynamic_contour=dyn if len(dyn) > 0 else None,
            space=str(meta.get("space", "native")),
            source_model=str(meta.get("source_model", "donor")),
            static_energy_share=float(meta.get("static_energy_share", 1.0)),
            stance_weights={str(k): float(v) for k, v in meta.get("stance_weights", {}).items()},
            dial_readings={str(k): float(v) for k, v in meta.get("dial_readings", {}).items()},
        )


def extract_state_clone(
    donor_states: np.ndarray,
    *,
    donor_baseline: Optional[np.ndarray] = None,
    bus: Optional[StateBus] = None,
    donor_model: Optional[str] = None,
    port: Optional[ModelPort] = None,
    content_basis: Optional[np.ndarray] = None,
    identity_basis: Optional[np.ndarray] = None,
    stance_bank: Optional[StanceBank] = None,
    dial_bank: Optional[DialBank] = None,
    n_knots: int = 20,
    drop_first_token: bool = False,
    sink_mult: float = 2.5,
) -> ClonedState:
    """Extract a content-free, speaker-free `ClonedState` from `donor_states` `(T, D)` or `(D,)`.

    - If `bus` + `donor_model` (or `port`) are supplied, encodes into universal bus coordinates `R^K` so the
      resulting `ClonedState` can be applied zero-shot onto **any** other model on the bus!
    - Otherwise extracts in native `R^D` space.
    """
    raw = np.asarray(donor_states, dtype=np.float64)
    if raw.ndim == 1:
        X = ensure_finite_2d(raw, name="donor_states")
    else:
        X = ensure_finite_2d(
            scrub_sinks(raw, drop_first_token=drop_first_token, sink_mult=sink_mult),
            name="donor_states",
        )

    active_port = port if port is not None else (bus.ports[donor_model] if (bus is not None and donor_model is not None) else None)
    if active_port is not None:
        Z = ensure_finite_2d(active_port.encode(X, baseline=donor_baseline), name="encoded_donor")
        space = "bus"
        src_name = active_port.name
        eff_cb = content_basis if content_basis is not None else (bus.content_basis if bus is not None else None)
    else:
        origin = np.zeros(X.shape[1], dtype=np.float64) if donor_baseline is None else np.asarray(donor_baseline, dtype=np.float64).reshape(-1)
        Z = X - origin[None, :]
        space = "native"
        src_name = str(donor_model or "donor")
        eff_cb = content_basis

    if eff_cb is not None and np.asarray(eff_cb).size > 0:
        Z = project_off(Z, eff_cb)
    if identity_basis is not None and np.asarray(identity_basis).size > 0:
        Z = project_off(Z, identity_basis)

    static_vec = Z.mean(axis=0)
    dyn_knots = None
    stat_share = 1.0
    if len(Z) >= 2 and int(n_knots) >= 2:
        tau_src = np.linspace(0.0, 1.0, len(Z))
        tau_k = np.linspace(0.0, 1.0, int(n_knots))
        Z_k = np.column_stack([np.interp(tau_k, tau_src, Z[:, j]) for j in range(Z.shape[1])])
        tot_sq = float(np.sum(Z_k ** 2))
        stat_sq = float(len(Z_k) * np.sum(static_vec ** 2))
        stat_share = float(np.clip(stat_sq / max(tot_sq, 1e-12), 0.0, 1.0))
        dyn_knots = Z_k - Z_k.mean(axis=0, keepdims=True)

    s_weights: Dict[str, float] = {}
    if stance_bank is not None and stance_bank.dim == len(static_vec):
        s_weights = {
            k: round(float(v), 4)
            for k, v in stance_bank.read(stance_bank.neutral_mean + static_vec, top_k=4).items()
        }

    d_reads: Dict[str, float] = {}
    eff_dials = dial_bank if dial_bank is not None else (bus.dials if (bus is not None and space == "bus") else None)
    if eff_dials is not None and eff_dials.dim == len(static_vec):
        d_reads = {
            k: round(float(v), 4)
            for k, v in eff_dials.read(eff_dials.global_mean + static_vec).items()
        }

    return ClonedState(
        static_offset=static_vec,
        dynamic_contour=dyn_knots,
        space=space,
        source_model=src_name,
        static_energy_share=stat_share,
        stance_weights=s_weights,
        dial_readings=d_reads,
    )


def apply_state_clone(
    target_states: np.ndarray,
    clone: ClonedState,
    *,
    bus: Optional[StateBus] = None,
    target_model: Optional[str] = None,
    target_port: Optional[ModelPort] = None,
    static_scale: float = 1.0,
    contour_scale: float = 1.0,
    blend: float = 1.0,
    protect_content_basis: Optional[np.ndarray] = None,
    use_nullspace: bool = True,
) -> np.ndarray:
    """Transplant `clone` onto `target_states` `(T, D_tgt)` or `(D_tgt,)` while preserving target content & voice.

    - `blend=1.0` adds the scaled donor shift onto `target_states` (or replaces target's bus `how` component
      when `bus` + `target_model` are provided and `replace_target_stance=False` defaults to clean shift injection
      preserving target's unsteered voice centroid & lexical content!).
    """
    raw = np.asarray(target_states, dtype=np.float64)
    was_1d = raw.ndim == 1
    X_tgt = ensure_finite_2d(raw, name="target_states")
    t_len = len(X_tgt)

    traj = clone.resample(t_len, static_scale=static_scale, contour_scale=contour_scale)
    alpha = float(blend)

    dst_port = target_port if target_port is not None else (
        bus.ports[target_model] if (bus is not None and target_model is not None) else None
    )
    if clone.space == "bus":
        if dst_port is None:
            if X_tgt.shape[1] != clone.dim:
                raise ValueError(
                    "Bus-space `ClonedState` requires `bus` + `target_model` (or `target_port`) to decode into target space."
                )
            dh = traj
        else:
            cb = protect_content_basis if protect_content_basis is not None else (bus.content_basis if bus is not None else None)
            dh = ensure_finite_2d(
                dst_port.decode_delta(traj, use_nullspace=use_nullspace, protect_content_basis=cb),
                name="dh",
            )
    else:
        if X_tgt.shape[1] != clone.dim:
            raise ValueError(
                f"Native `ClonedState` dim ({clone.dim}) != target_states dim ({X_tgt.shape[1]}); "
                "extract via `StateBus` or map through `ProcrustesBridge` for cross-model cloning."
            )
        dh = project_off(traj, protect_content_basis) if protect_content_basis is not None else traj

    out = X_tgt + alpha * dh
    return out[0] if was_1d else out
