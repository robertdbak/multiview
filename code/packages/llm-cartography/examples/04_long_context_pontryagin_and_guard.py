#!/usr/bin/env python3
"""Example 4: Label-Free Long-Context Dynamics Audit & Continuous Pontryagin Horizon.

Demonstrates:
  1. Single-pass, label-free passage auditing (`audit_passage_dynamics`):
     - `ManifoldGuard` off-manifold Mahalanobis z-scores vs. opening window,
     - Analytical `Sink + Entropy` position-drift fit & `SinkScrubber` norm removal,
     - Cross-layer `Koopman` step innovation (`1 - R^2_OOF`) & `Solo-TCH` layer identifiability.
  2. Continuous `Pontryagin Adjoint Co-State` sensitivity horizon (`compute_pontryagin_horizon`):
     - Measures `P_l(T, s) = E[ || d z_l(T) / d x_0(s) ||_2^2 ]` across token positions `s`
       without synthetic needles or ground-truth labels (`Shannon H_eff`, `Primacy Sink`, `Middle 50%`, `Recency`).

Run:
  python3 examples/04_long_context_pontryagin_and_guard.py
  python3 examples/04_long_context_pontryagin_and_guard.py --file path/to/document.txt --out-dir ./out
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_cartography import (
    LLMCartography,
    export_standalone_html_report,
    plot_passage_audit,
    plot_pontryagin_horizon,
)

SAMPLE_PASSAGE = (
    "Modern distributed storage engines separate write-ahead durability from background compaction so tail "
    "latency remains predictable under bursty client traffic. When a client issues a conditional put request, "
    "the coordinator appends a CRC-protected record to quorum journal replicas before acknowledging commit. "
    "Meanwhile, immutable sorted string tables accumulate across leveled tiers in object storage, where bloom "
    "filters eliminate unnecessary random block reads for nonexistent keys. During hourly compaction windows, "
    "streaming merge workers rewrite overlapping key ranges, purge tombstones older than the snapshot watermark, "
    "and verify cryptographic block checksums end-to-end before swapping the manifest pointer atomically."
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run label-free ManifoldGuard, SinkScrubber & Pontryagin Horizon.")
    ap.add_argument("--model", default="SmolLM-135M", help="Model alias ('SmolLM-135M', 'Qwen2.5-0.5B', or HF repo).")
    ap.add_argument("--file", type=Path, default=None, help="Optional raw text file to audit instead of sample text.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional folder to export PNG + HTML reports.")
    args = ap.parse_args()

    passage = args.file.read_text(encoding="utf-8") if args.file else SAMPLE_PASSAGE

    carto = LLMCartography.load_default()
    info = carto.load_live_model(args.model)
    print(f"Loaded {info['loaded']} ({info['device']}, {info['n_states']} states)")

    audit = carto.audit_passage_dynamics(passage)
    law = audit["sink_entropy_law_mid_layer"]
    print("\n=== 1. Label-Free Passage Dynamics Audit ===")
    print(f"  Tokens audited              : {audit['seq_tokens']} ({audit['n_windows']} windows × {audit['tokens_per_window']} tok)")
    print(f"  Max ManifoldGuard z-score   : {audit['overall_max_manifold_guard_zscore']:.3f}σ")
    print(f"  Sink+Entropy law R² (L{audit['mid_layer']:<2d})  : {law.get('r2_law', 0.0):.4f} (SinkScrubber removed {audit['mean_sink_norm_removed']:.3f} L2 norm)")
    top_k = max(range(len(audit["koopman_step_innovation_by_layer"])), key=lambda i: audit["koopman_step_innovation_by_layer"][i])
    print(f"  Peak Koopman innovation     : L{top_k} ({audit['koopman_step_innovation_by_layer'][top_k]:.3f})")

    horizon = carto.compute_pontryagin_horizon(passage)
    h_eff = horizon["shannon_effective_horizon_tokens"]
    h_pct = 100.0 * h_eff / max(1, horizon["seq_tokens"])
    print(f"\n=== 2. Pontryagin Receptive-Field Horizon (Layer L{horizon['layer']}) ===")
    print(f"  Shannon Effective Horizon   : {h_eff:.1f} tokens ({h_pct:.1f}% of {horizon['seq_tokens']} tokens)")
    print(f"  Primacy Sink Mass (<64t)    : {100.0 * horizon['primacy_sink_64tok_mass']:.1f}%")
    print(f"  Middle-50% Context Mass     : {100.0 * horizon['middle_50pct_doc_mass']:.1f}%")
    print(f"  Local Recency Mass (256t)   : {100.0 * horizon['local_recency_256tok_mass']:.1f}%")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        plot_passage_audit(audit, save_path=args.out_dir / "passage_audit.png")
        plot_pontryagin_horizon(horizon, save_path=args.out_dir / "pontryagin_horizon.png")
        export_standalone_html_report(audit, args.out_dir / "passage_audit.html", title="Passage Dynamics Audit")
        print(f"\nSaved PNG figures + interactive HTML report to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
