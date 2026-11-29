"""Dynamic Model-to-Model & Trajectory Driving (`TrajectoryDriver`, `LLMToVoiceDriver`, `ClosedLoopDriver`).

Goes beyond static 1-vector steering so one sequence or model ('the driver') can continuously drive
another model ('the instrument') across steps, clauses, or acoustic frames:
  1. `TrajectoryDriver`: drives a target model step-by-step from any `(T_src, D)` state shift trajectory
     (1-to-1 step indexing, normalized length stretching, or live streaming push buffer).
  2. `LLMToVoiceDriver`: turns a 'deaf' text LLM's clause-level emotional states into a full, non-flattened
     voice trajectory—bridging internal LLM emotions (`CrossModalStanceBridge`), crossfading smoothly across
     clause breaks (`.`, `,`, `;`, `?`, `!`), and enacting the missing acoustic speech patterns via
     `SpeechPatternEnactor` / `shape_speech_contour` while protecting target words & speaker voice!
  3. `ClosedLoopDriver`: reads internal scales on every decode step and adjusts steering dials dynamically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .linalg import ensure_finite_2d, project_off
from .modality import SpeechPatternEnactor, _smooth_1d, shape_speech_contour
from .stances import DialBank, StanceBank
from .steering import FeedbackRegime, ManifoldGuard, NormRegime, StateGuard, apply_displacement
from .transfer import CrossModalStanceBridge, ModelPort, StateBus


_CLAUSE_BREAK_RE = re.compile(r"[,.;:?!—–]+$")


def split_clauses(text: str, *, min_words: int = 3) -> List[Tuple[str, Tuple[int, int], Tuple[int, int]]]:
    """Segment `text` into prosodic clauses `(clause_text, (char_start, char_end), (word_start, word_end))`."""
    clean = text.strip()
    if not clean:
        return []
    matches = list(re.finditer(r"\S+", clean))
    w_count = len(matches)
    if w_count <= 2 * int(min_words):
        return [(clean, (matches[0].start(), matches[-1].end()), (0, w_count))]

    splits = [0]
    for wi in range(w_count - 1):
        tok = matches[wi].group().rstrip("\"'”’)]}")
        is_break = bool(_CLAUSE_BREAK_RE.search(tok))
        if is_break and (wi + 1 - splits[-1]) >= int(min_words) and (w_count - (wi + 1)) >= int(min_words):
            splits.append(wi + 1)
    splits.append(w_count)

    out = []
    for i in range(len(splits) - 1):
        w0, w1 = splits[i], splits[i + 1]
        c0 = matches[w0].start()
        c1 = matches[w1 - 1].end()
        out.append((clean[c0:c1], (c0, c1), (w0, w1)))
    return out


@dataclass
class TrajectoryDriver:
    """Drives a target model across steps `0..T-1` from a precomputed or live-appended `(T_src, D)` trajectory."""

    trajectory: np.ndarray                                   # (T_src, D) shifts in bus or native model space
    layers: Sequence[int] = (0,)
    align: str = "stretch"                                   # "stretch" (over expected_steps) | "step" (1-to-1 + hold)
    expected_steps: Optional[int] = None
    strength: float = 1.0
    bus: Optional[StateBus] = None
    target_model: Optional[str] = None
    target_port: Optional[ModelPort] = None
    protect_basis: Optional[np.ndarray] = None
    baseline: Optional[Union[np.ndarray, Mapping[int, np.ndarray]]] = None
    guard: Optional[StateGuard] = None
    feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT
    norm_regime: NormRegime = NormRegime.RADIAL_AMPLITUDE
    floor: bool = False
    band: float = 0.0
    sink_mult: float = 2.5

    def __post_init__(self) -> None:
        self.trajectory = ensure_finite_2d(self.trajectory, name="trajectory")
        self.active_layers = sorted(set(int(l) for l in self.layers))

    def append_step(self, delta_vec: np.ndarray) -> None:
        """Append a live driver frame `(D,)` during streaming model-to-model driving."""
        v = ensure_finite_2d(delta_vec, name="delta_vec")
        self.trajectory = np.vstack([self.trajectory, v])

    def delta_at_step(self, step: int) -> np.ndarray:
        """Interpolate or index the `(D_target,)` displacement for decode/frame `step`."""
        t_src = len(self.trajectory)
        if t_src == 0:
            raise ValueError("`TrajectoryDriver.trajectory` is empty.")
        if self.align == "stretch" and self.expected_steps is not None and int(self.expected_steps) > 1 and t_src > 1:
            pos = np.clip(float(step) / float(max(int(self.expected_steps) - 1, 1)), 0.0, 1.0) * float(t_src - 1)
            i0 = int(np.floor(pos))
            i1 = min(i0 + 1, t_src - 1)
            frac = pos - float(i0)
            raw = (1.0 - frac) * self.trajectory[i0] + frac * self.trajectory[i1]
        else:
            idx = min(max(int(step), 0), t_src - 1)
            raw = self.trajectory[idx]

        vec = float(self.strength) * raw
        dst_port = self.target_port if self.target_port is not None else (
            self.bus.ports[self.target_model] if (self.bus is not None and self.target_model is not None) else None
        )
        if dst_port is not None and len(vec) == dst_port.k_bus and dst_port.obs_dim != dst_port.k_bus:
            cb = self.protect_basis if self.protect_basis is not None else (self.bus.content_basis if self.bus is not None else None)
            vec = dst_port.decode_delta(vec, use_nullspace=True, protect_content_basis=cb)
        elif self.protect_basis is not None and np.asarray(self.protect_basis).size > 0:
            vec = project_off(vec, self.protect_basis)
        return vec

    def __call__(self, step: int, layer: int, rows: Any) -> Any:
        il = int(layer)
        if il not in self.active_layers:
            return rows
        is_torch = hasattr(rows, "detach")
        n_rows = int(rows.shape[0]) if (is_torch and rows.dim() >= 2) else (1 if np.asarray(rows).ndim == 1 else len(rows))

        # One-shot / prefill pass where multiple frames arrive simultaneously (`n_rows > 1` at `step == 0`)
        if n_rows > 1 and int(step) == 0 and len(self.trajectory) > 1:
            x_old = np.linspace(0.0, 1.0, len(self.trajectory))
            x_new = np.linspace(0.0, 1.0, n_rows)
            traj_rs = float(self.strength) * np.column_stack(
                [np.interp(x_new, x_old, self.trajectory[:, j]) for j in range(self.trajectory.shape[1])]
            )
            dst_port = self.target_port if self.target_port is not None else (
                self.bus.ports[self.target_model] if (self.bus is not None and self.target_model is not None) else None
            )
            if dst_port is not None and traj_rs.shape[1] == dst_port.k_bus and dst_port.obs_dim != dst_port.k_bus:
                cb = self.protect_basis if self.protect_basis is not None else (self.bus.content_basis if self.bus is not None else None)
                dh = dst_port.decode_delta(traj_rs, use_nullspace=True, protect_content_basis=cb)
            elif self.protect_basis is not None and np.asarray(self.protect_basis).size > 0:
                dh = project_off(traj_rs, self.protect_basis)
            else:
                dh = traj_rs
        else:
            dh = self.delta_at_step(int(step))

        base_l = (
            self.baseline.get(il)
            if isinstance(self.baseline, Mapping)
            else self.baseline
        )
        out = apply_displacement(
            rows,
            dh,
            feedback_regime=self.feedback_regime,
            norm_regime=self.norm_regime,
            baseline=base_l,
            floor=self.floor,
            band=self.band,
            sink_mult=self.sink_mult,
        )
        if self.guard is not None:
            if is_torch:
                import torch

                out = torch.as_tensor(self.guard.clamp(out.detach().float().cpu().numpy()), dtype=out.dtype, device=out.device)
            else:
                out = self.guard.clamp(out)
        return out


@dataclass
class VoiceDrivePlan:
    """Output of `LLMToVoiceDriver.plan_utterance(...)`: smooth `(T, D)` voice trajectory + clause telemetry."""

    frame_trajectory: np.ndarray            # (T_frames, D_voice) ready for `TrajectoryDriver`
    clauses: List[Dict[str, Any]]           # per-clause emotion, confidence, pace_shift, word_span
    dominant_emotion: str
    mean_pace_shift: float

    def to_driver(
        self,
        *,
        layers: Sequence[int] = (0,),
        strength: float = 1.0,
        feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT,
        norm_regime: NormRegime = NormRegime.RADIAL_AMPLITUDE,
        floor: bool = True,
        baseline: Optional[Union[np.ndarray, Mapping[int, np.ndarray]]] = None,
        protect_basis: Optional[np.ndarray] = None,
    ) -> TrajectoryDriver:
        """Wrap `frame_trajectory` into a ready-to-attach `TrajectoryDriver` hook."""
        return TrajectoryDriver(
            trajectory=self.frame_trajectory,
            layers=layers,
            align="stretch",
            expected_steps=len(self.frame_trajectory),
            strength=strength,
            protect_basis=protect_basis,
            baseline=baseline,
            feedback_regime=feedback_regime,
            norm_regime=norm_regime,
            floor=floor,
        )


@dataclass
class LLMToVoiceDriver:
    """Drives a Speech/TTS model from a 'deaf' Text LLM's clause-level internal emotions.

    Combines:
      1. `stance_bridge`: maps LLM clause states into deconfounded speech emotion vectors + pace hints,
      2. `shape_speech_contour` + optional `enactor`: supplies smooth voiced-gated pitch/energy contours
         and seed-locked speech-pattern variance that text-only LLMs do not have,
      3. Raised-cosine crossfading across clause boundaries so mid-sentence emotional shifts (e.g.
         `"Everything was quiet, until the alarm suddenly went off!"`) transition seamlessly,
      4. `content_basis` projection so driving prosody never alters spoken words (`0.0` lexical drift).
    """

    stance_bridge: CrossModalStanceBridge
    pitch_dir: Optional[np.ndarray] = None
    energy_dir: Optional[np.ndarray] = None
    content_basis: Optional[np.ndarray] = None
    enactor: Optional[SpeechPatternEnactor] = None
    enactor_blend: float = 0.0

    def plan_from_clause_states(
        self,
        clause_states: Sequence[np.ndarray],
        total_frames: int,
        *,
        clause_texts: Optional[Sequence[str]] = None,
        clause_weights_by_word: Optional[Sequence[int]] = None,
        llm_baseline: Optional[np.ndarray] = None,
        scale: float = 1.0,
        voiced_mask: Optional[np.ndarray] = None,
        stress_curve: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> VoiceDrivePlan:
        """Synthesize a `(total_frames, D_voice)` trajectory from per-clause LLM hidden states."""
        t = int(total_frames)
        d_voice = self.stance_bridge.dst_bank.dim
        if t <= 0 or len(clause_states) == 0:
            return VoiceDrivePlan(
                frame_trajectory=np.zeros((max(t, 0), d_voice), dtype=np.float64),
                clauses=[],
                dominant_emotion="neutral",
                mean_pace_shift=0.0,
            )

        n_c = len(clause_states)
        weights = (
            np.asarray(clause_weights_by_word, dtype=np.float64)
            if clause_weights_by_word is not None
            else np.array([max(len(np.atleast_2d(cs)), 1) for cs in clause_states], dtype=np.float64)
        )
        edges = np.round(np.cumsum(np.r_[0.0, weights / np.maximum(weights.sum(), 1e-8)]) * t).astype(int)
        edges[-1] = t

        clause_infos: List[Dict[str, Any]] = []
        clause_trajs: List[np.ndarray] = []
        masks = np.zeros((n_c, t), dtype=np.float64)

        for ci, cs in enumerate(clause_states):
            info = self.stance_bridge.map_clause(
                cs,
                baseline=llm_baseline,
                scale=scale,
                protect_dst_basis=self.content_basis,
            )
            if clause_texts is not None and ci < len(clause_texts):
                info["text"] = str(clause_texts[ci])
            f0, f1 = int(edges[ci]), int(edges[ci + 1])
            info["frame_span"] = (f0, f1)
            clause_infos.append(info)

            # Build full-utterance shaped contour for clause `ci`, then blend smoothly via crossfade masks
            traj_c = shape_speech_contour(
                info["dst_delta"],
                t,
                emotion=info["dominant_emotion"],
                pitch_dir=self.pitch_dir,
                energy_dir=self.energy_dir,
                voiced_mask=voiced_mask,
                stress_curve=stress_curve,
            )
            if self.enactor is not None and float(self.enactor_blend) > 1e-6:
                cs_mean = np.atleast_2d(np.asarray(cs, dtype=np.float64)).mean(axis=0)
                en_delta = self.enactor.enact(
                    np.repeat(cs_mean[None, :], t, axis=0),
                    seed=int(seed) + ci * 31,
                    commitment=1.0,
                ) - self.enactor.predict_mse(cs_mean)[None, :]
                if en_delta.shape[1] == d_voice:
                    traj_c = traj_c + float(self.enactor_blend) * en_delta

            if self.content_basis is not None and np.asarray(self.content_basis).size > 0:
                traj_c = project_off(traj_c, self.content_basis)
            clause_trajs.append(traj_c)
            masks[ci, f0:f1] = 1.0

        if n_c == 1:
            traj_out = clause_trajs[0]
        else:
            # Smooth 5-tap raised-cosine crossfade across clause transitions
            for ci in range(n_c):
                masks[ci] = _smooth_1d(masks[ci], (0.12, 0.22, 0.32, 0.22, 0.12))
            masks = masks / np.maximum(masks.sum(axis=0, keepdims=True), 1e-8)
            traj_out = sum(masks[ci][:, None] * clause_trajs[ci] for ci in range(n_c))
            if self.content_basis is not None and np.asarray(self.content_basis).size > 0:
                traj_out = project_off(traj_out, self.content_basis)

        best_c = max(clause_infos, key=lambda d: float(d["confidence"]))
        dom_emo = best_c["dominant_emotion"] if float(best_c["confidence"]) > 0.05 else "neutral"
        mean_pace = float(np.sum([ci_d["pace_shift"] * (weights[i] / max(weights.sum(), 1e-8)) for i, ci_d in enumerate(clause_infos)]))
        return VoiceDrivePlan(
            frame_trajectory=traj_out,
            clauses=clause_infos,
            dominant_emotion=dom_emo,
            mean_pace_shift=mean_pace,
        )

    def plan_from_word_states(
        self,
        text: str,
        word_states: np.ndarray,
        total_frames: int,
        *,
        min_clause_words: int = 3,
        llm_baseline: Optional[np.ndarray] = None,
        scale: float = 1.0,
        voiced_mask: Optional[np.ndarray] = None,
        stress_curve: Optional[np.ndarray] = None,
        seed: int = 0,
    ) -> VoiceDrivePlan:
        """Segment `text` into clauses, slice `(W, D_llm)` `word_states`, and build a `VoiceDrivePlan`."""
        W_mat = ensure_finite_2d(word_states, name="word_states")
        clauses = split_clauses(text, min_words=min_clause_words)
        if not clauses:
            return self.plan_from_clause_states([W_mat], total_frames, llm_baseline=llm_baseline, scale=scale, seed=seed)

        c_states = []
        c_texts = []
        c_word_counts = []
        n_w = len(W_mat)
        for c_txt, _, (w0, w1) in clauses:
            i0 = min(w0, n_w - 1)
            i1 = max(i0 + 1, min(w1, n_w))
            # Weight clause mean + final 3 clause-commitment words (where causal LLMs crystallize stance!)
            sl = W_mat[i0:i1]
            tail = sl[-min(3, len(sl)) :]
            pooled = 0.55 * sl.mean(axis=0) + 0.45 * tail.mean(axis=0)
            c_states.append(pooled)
            c_texts.append(c_txt)
            c_word_counts.append(i1 - i0)

        return self.plan_from_clause_states(
            c_states,
            total_frames,
            clause_texts=c_texts,
            clause_weights_by_word=c_word_counts,
            llm_baseline=llm_baseline,
            scale=scale,
            voiced_mask=voiced_mask,
            stress_curve=stress_curve,
            seed=seed,
        )


@dataclass
class ClosedLoopDriver:
    """Feedback-driven step controller adjusting dial strengths mid-generation from live state readings.

    `policy(step, readings_dict)` returns an optional `{dial_or_stance_name: strength}` override for `step`.
    """

    policy: Callable[[int, Mapping[str, float]], Optional[Mapping[str, float]]]
    dial_bank: Optional[DialBank] = None
    stance_bank: Optional[StanceBank] = None
    read_layer: int = 0
    steer_layers: Sequence[int] = (0,)
    initial_dials: Mapping[str, float] = field(default_factory=dict)
    pins: Sequence[str] = ()
    protect_basis: Optional[np.ndarray] = None
    baseline: Optional[np.ndarray] = None
    feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT
    norm_regime: NormRegime = NormRegime.RADIAL_AMPLITUDE
    floor: bool = False
    history: Dict[int, Dict[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._current_dials: Dict[str, float] = dict(self.initial_dials)
        self.active_layers = sorted(set(int(l) for l in self.steer_layers) | {int(self.read_layer)})

    def reset(self) -> None:
        self._current_dials = dict(self.initial_dials)
        self.history.clear()

    def _compose_current_delta(self) -> Optional[np.ndarray]:
        if not self._current_dials:
            return None
        if self.dial_bank is not None:
            return self.dial_bank.compose(
                self._current_dials,
                pins=self.pins,
                protect_basis=self.protect_basis,
            )
        if self.stance_bank is not None:
            return self.stance_bank.compose(self._current_dials, protect_basis=self.protect_basis)
        return None

    def __call__(self, step: int, layer: int, rows: Any) -> Any:
        il = int(layer)
        istep = int(step)
        out = rows

        if il in self.steer_layers:
            dh = self._compose_current_delta()
            if dh is not None and float(np.linalg.norm(dh)) > 1e-9:
                out = apply_displacement(
                    out,
                    dh,
                    feedback_regime=self.feedback_regime,
                    norm_regime=self.norm_regime,
                    baseline=self.baseline,
                    floor=self.floor,
                )

        if il == int(self.read_layer):
            arr = out.detach().float().cpu().numpy() if hasattr(out, "detach") else np.asarray(out, dtype=np.float64)
            last_row = arr[-1] if arr.ndim >= 2 else arr
            readings: Dict[str, float] = {}
            if self.dial_bank is not None:
                readings.update({k: float(v) for k, v in self.dial_bank.read(last_row, baseline=self.baseline).items()})
            if self.stance_bank is not None:
                for k, v in self.stance_bank.read(last_row, baseline=self.baseline).items():
                    readings.setdefault(k, float(v))
            self.history[istep] = readings
            nxt = self.policy(istep, readings)
            if nxt is not None:
                self._current_dials = dict(nxt)

        return out
