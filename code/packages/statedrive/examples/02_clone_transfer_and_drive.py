#!/usr/bin/env python3
"""Example 2: Multi-Model `StateBus` (`multiobserver`), Zero-Drift Emotion Cloning, & Clause Voice Driving."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import statedrive as sd


def main() -> None:
    rng = np.random.default_rng(7)
    n, k_bus = 300, 6
    groups = np.repeat(np.arange(60), 5)
    S_true = rng.normal(0.0, 1.0, size=(n, k_bus))
    content_feats = S_true[:, :2]

    def _mk_view(dim: int, seed_m: int) -> np.ndarray:
        rm = np.random.default_rng(seed_m)
        A = rm.normal(0.0, 1.0, size=(dim, k_bus))
        B = rm.normal(0.0, 2.2, size=(dim, 4))
        P = rm.normal(0.0, 1.0, size=(n, 4))
        return S_true @ A.T + P @ B.T + rm.normal(0.0, 0.15, size=(n, dim))

    # 1. Fit `multiobserver`-backed StateBus across 3 models + biorthogonal dials
    views = {
        "smollm": _mk_view(24, 1),
        "qwen_llm": _mk_view(32, 2),
        "qwen_tts": _mk_view(28, 3),
    }
    bus = sd.StateBus.fit(
        views,
        groups=groups,
        k_bus=k_bus,
        content_features=content_feats,
        attributes={"arousal": S_true[:, 2], "warmth": S_true[:, 3]},
    )
    print(f"[StateBus] Calibrated k={bus.k_bus}, audit m_eff={bus.audit.m_eff}")
    for nm, pt in bus.ports.items():
        print(f"  port={nm:10s} dim={pt.obs_dim:2d} heldout_R2={pt.heldout_r2:.4f}")

    # 2. O(1) Onboarding of a 4th frozen model without refitting the bus
    H_lfm = _mk_view(36, 4)
    p_lfm = bus.onboard("lfm_llm", H_lfm, reference_views={"smollm": views["smollm"], "qwen_llm": views["qwen_llm"]}, groups=groups)
    print(f"  onboarded={p_lfm.name:6s} dim={p_lfm.obs_dim:2d} heldout_R2={p_lfm.heldout_r2:.4f}")

    # 3. Extract emotion clone from `lfm_llm` (stripped of donor words) -> transplant onto `qwen_tts`
    arousal_vec = bus.dials.direction("arousal", mode="biorthogonal", unit="sd")
    donor_content = rng.normal(0.0, 2.0, size=(20, len(bus.content_basis))) @ bus.content_basis
    donor_bus_traj = donor_content + (2.4 + 0.3 * np.sin(np.linspace(0, np.pi, 20)))[:, None] * arousal_vec[None, :]
    h_donor = bus.ports["lfm_llm"].decode(donor_bus_traj)

    clone = sd.extract_state_clone(h_donor, bus=bus, donor_model="lfm_llm", n_knots=12)
    target_dry_bus = rng.normal(0.0, 1.5, size=(45, len(bus.content_basis))) @ bus.content_basis
    h_tts_dry = bus.ports["qwen_tts"].decode(target_dry_bus)
    h_tts_cloned = sd.apply_state_clone(h_tts_dry, clone, bus=bus, target_model="qwen_tts")

    s_before = bus.encode("qwen_tts", h_tts_dry)
    s_after = bus.encode("qwen_tts", h_tts_cloned)
    content_drift = float(np.linalg.norm((s_after - s_before) @ bus.content_basis.T) / np.sqrt(len(h_tts_dry)))
    print(
        f"[Clone] static_share={clone.static_energy_share:.3f} | "
        f"target arousal={bus.dials.read(s_after.mean(0))['arousal']:+.2f} SD | "
        f"content_drift={content_drift:.2e}"
    )

    # 4. Clause-by-clause LLM -> Voice driving (`LLMToVoiceDriver`)
    stances = ["angry", "calm", "excited", "sad"]
    dirs_llm = rng.normal(size=(4, 20))
    dirs_tts = rng.normal(size=(4, 24))
    b_llm = sd.StanceBank.fit_paired(
        np.vstack([np.zeros((1, 20)), dirs_llm]), ["neutral"] + stances, ["p0"] * 5, deconfound_common=True
    )
    b_tts = sd.StanceBank.fit_paired(
        np.vstack([np.zeros((1, 24)), dirs_tts]), ["neutral"] + stances, ["p0"] * 5, deconfound_common=True
    )
    bridge = sd.CrossModalStanceBridge.fit(b_llm, b_tts)
    driver = sd.LLMToVoiceDriver(
        stance_bridge=bridge,
        pitch_dir=sd.unit_vec(rng.normal(size=24)),
        energy_dir=sd.unit_vec(rng.normal(size=24)),
    )
    text = "The harbor stayed still and calm, until the bright flare suddenly burst overhead!"
    words = text.split()
    w_states = np.zeros((len(words), 20))
    w_states[:6] = b_llm.neutral_mean + b_llm.direction("calm")
    w_states[6:] = b_llm.neutral_mean + b_llm.direction("excited")
    plan = driver.plan_from_word_states(text, w_states, total_frames=40)
    print(
        f"[LLMToVoiceDriver] clauses={[(c['dominant_emotion'], round(c['pace_shift'], 3)) for c in plan.clauses]} "
        f"trajectory={plan.frame_trajectory.shape}"
    )


if __name__ == "__main__":
    main()
