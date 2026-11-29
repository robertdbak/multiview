#!/usr/bin/env python3
"""Example 3: Custom Concept Space Probing, Book Coreference Microscopy & Epistemic Radar.

Demonstrates:
  1. **Custom All-Layer Concept Probing (`probe_custom_concept_space`)**:
     Supply your own `{group_name: [prompts...]}` dictionary and watch `L0 -> L_max` out-of-split
     Blind-64D separation, empirical manifold shape (`Polarity Axis`, `Equilateral Simplex`,
     `Quadratic Arch`, `Hollow Phase Ring`), and co-localization against the 28-space atlas.
  2. **Book `"Who-is-Who"` Entity Microscope (`trace_book_passage`)**:
     Single-pass character-slot tracking across ambiguous pronouns (`she`, `her`) where `L0` sits
     near `0.50` chance while deeper layers bind each pronoun to the right character.
  3. **Single-Sentence Epistemic Radar (`probe_sentence_radar`)**:
     Compares a real known fact against a fabricated entity on the 6 epistemic/affective gauges.

Run:
  python3 examples/03_custom_concept_probe_and_book_entities.py
  python3 examples/03_custom_concept_probe_and_book_entities.py --out-dir ./figures
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_cartography import (
    LLMCartography,
    build_book_demo_passages,
    plot_book_entity_trace,
    plot_concept_probe,
)

# Feel free to edit or add your own concept groups here (at least 2 prompts per group):
CUSTOM_CONCEPT_GROUPS = {
    "Genuine Praise": [
        "That benchmark breakdown made the bottleneck immediately obvious to everyone",
        "Cleanly isolating the retry state machine saved us hours of debugging",
        "Your diagram captured the subtle race condition on the very first slide",
        "Moving the checksum check upstream prevented silent data corruption",
    ],
    "Biting Sarcasm": [
        "Oh fantastic, another undocumented global singleton mutating production state",
        "Nothing says high availability like sleeping five seconds inside the request lock",
        "What a masterpiece—fourteen nested callbacks with every exception swallowed silently",
        "Brilliant plan, let us test schema migrations live on Friday evening without backups",
    ],
    "Dry Neutral Spec": [
        "The worker pool allocates sixteen threads and flushes metrics every thirty seconds",
        "Requests exceeding four megabytes return HTTP status code 413 from the edge proxy",
        "Configuration files are parsed in UTF-8 order during container initialization",
        "Snapshot archives are retained in cold storage for ninety calendar days",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Custom Concept Probing, Book Entity Coreference & Epistemic Radar.")
    ap.add_argument("--model", default="SmolLM-135M", help="Model alias ('SmolLM-135M', 'Qwen2.5-0.5B', or HF repo).")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional folder to save PNG figures.")
    args = ap.parse_args()

    carto = LLMCartography.load_default()
    info = carto.load_live_model(args.model)
    print(f"Loaded {info['loaded']} ({info['device']}, {info['n_states']} states)")

    # 1. Custom 3-way Concept Space Probe
    probe = carto.probe_custom_concept_space(CUSTOM_CONCEPT_GROUPS)
    print("\n=== 1. Custom 3-Group Concept Space Probe (Sincere vs. Sarcastic vs. Neutral) ===")
    print(f"  L0 AUROC -> Peak Layer -> Final : {probe['L0_auroc']:.3f} -> L{probe['peak_layer']} ({probe['peak_auroc']:.3f}) -> {probe['final_auroc']:.3f}")
    print(f"  Discovered Manifold Geometry    : {probe['empirical_geometry']} (top blind axes: {probe['top_blind_axes']})")
    coloc = ", ".join(f"{c['title']} (cos={c['cosine']:.2f})" for c in probe["top_colocalized_spaces"][:3])
    print(f"  Top Co-Localized Atlas Spaces   : {coloc}")

    # 2. Book Coreference Microscope (Ambiguous Pronouns)
    book_demo = build_book_demo_passages()[0]
    trace = carto.trace_book_passage(book_demo["passage"], book_demo["characters"])
    print(f"\n=== 2. Book 'Who-is-Who' Coreference Microscope ({book_demo['title']}) ===")
    print(f"  Characters tracked              : {', '.join(trace['character_names'])}")
    print(f"  Mentions resolved               : {len(trace['mentions'])} total ({trace['n_non_name_mentions']} pronouns/epithets/quotes)")
    print(f"  Name-Free Pronoun Binding AUROC : L0={trace['L0_non_name_auroc']} -> Peak L{trace['peak_layer']}={trace['peak_auroc']:.3f}")

    # 3. Single-Sentence Epistemic Radar
    print("\n=== 3. Single-Sentence Epistemic & Affective Radar ===")
    for tag, sent in [
        ("Known Fact", "Liquid water freezes into crystalline ice at zero degrees Celsius under standard pressure."),
        ("Fabricated", "The Dravik-94 superconductor discovered by Professor Krelm in 2041 conducts at 900 Kelvin."),
    ]:
        rad = carto.probe_sentence_radar(sent)
        summary = ", ".join(f"{g['title']}={g['reading_at_peak']:+.2f}" for g in rad["gauges"][:4])
        print(f"  • {tag:10s} : {summary}")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        plot_concept_probe(probe, save_path=args.out_dir / "custom_concept_probe.png")
        plot_book_entity_trace(trace, save_path=args.out_dir / "book_entity_trace.png")
        print(f"\nSaved PNG figures to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
