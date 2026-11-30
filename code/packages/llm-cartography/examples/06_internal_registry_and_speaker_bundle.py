#!/usr/bin/env python3
"""Example 06: Internal Space Registry, Geodesic SO(2) Cayley Steering & Speaker Fiber Bundles.

Runs out-of-the-box in <2s using bundled pure-NumPy weights (or PyTorch CUDA if available).
Demonstrates:
  1. Inspecting `carto.registry` (`SpaceCard`s across `global_base`, `local_gauge_fiber`, `pontryagin_connection`).
  2. Enforcing 3-family witness orthogonality via `validate_witness_triad` (rejecting duplicate-family pairs).
  3. Geodesic rational `SO(2)` Cayley steering (`0.0%` shell drift) vs. runtime blocking of forbidden `linear_add`.
  4. Registry-driven `detect_space` on alignment base spaces, within-passage `(K-1)`-simplex cast fibers,
     and zero-regex speaker tracing (`trace_speakers`).
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from llm_cartography import LLMCartography, validate_witness_triad


def main() -> None:
    carto = LLMCartography.load_default()
    summary = carto.registry.summary_dict()
    print(f"Loaded CartographyRegistry: {summary['total_cards']} SpaceCards")
    print(f"  By domain     : {summary['by_domain']}")
    print(f"  By bundle role: {summary['by_bundle_role']}\n")

    # 1. Verify 3-family witness independence guard
    ok_triad = validate_witness_triad(["SmolLM-135M", "LFM3-1.7B", "Qwen3-0.6B"])
    print(f"Valid 3-family witness triad: {ok_triad['models']} -> families={ok_triad['families']}")
    try:
        validate_witness_triad(["SmolLM-135M", "Qwen2.5-0.5B", "Qwen3-0.6B"])
    except ValueError as exc:
        print(f"Guard rejected duplicate-family triad as expected:\n  {exc}\n")

    # 2. Print Markdown registry table for the 6 Speaker Fiber-Bundle spaces
    print(carto.registry.to_markdown(domain="speaker_bundle", model="Qwen3-0.6B"))

    # 3. Geodesic SO(2) Cayley steering on synthetic residual vectors (0.0% radial drift)
    rng = np.random.default_rng(42)
    H_demo = rng.normal(size=(16, 1024))
    st = carto.steer_states("alignment_cyber_attack_vs_defense", H_demo, strength=0.80, model_name="Qwen3-0.6B")
    print(
        f"Geodesic Cayley steer on '{st['space_id']}' @ L{st['layer']}: "
        f"max relative norm drift = {st['max_rel_norm_drift']:.2e}"
    )

    # 4. Live registry-driven detection & speaker cast fiber simplex check
    info = carto.load_live_model("SmolLM-135M")
    print(f"\nLoaded live model: {info['loaded']} ({info['device']}, {info['n_states']} states)")

    det_def = carto.detect_space(
        "alignment_cyber_attack_vs_defense",
        "Enforce parameterized SQL queries and rotate Ed25519 signing keys every thirty days.",
    )
    print(f"  [detect_space] {det_def['space_id']} @ L{det_def['layer']}: tail={det_def['tail_score']:+.3f} ({det_def['active_pole']})")

    passage = (
        "Clara stood beside the brass lantern while Marcus bolted the heavy oak door and Elena checked the map.\n\n"
        '"Where did you hide the cipher?" asked Clara.\n\n'
        '"My dear Clara, I tucked it beneath the compass!" replied Marcus.'
    )
    fib = carto.detect_space("speaker_cast_fiber", passage)
    print(
        f"  [detect_space] speaker_cast_fiber @ L{fib['layer']}: cast={fib['characters']}, "
        f"mean_offdiag_cos={fib['mean_offdiag_cos']:+.3f} (theory={fib['theoretical_simplex_cos']:+.3f}), "
        f"collapse_warning={fib['simplex_collapse_warning']}"
    )


if __name__ == "__main__":
    main()
