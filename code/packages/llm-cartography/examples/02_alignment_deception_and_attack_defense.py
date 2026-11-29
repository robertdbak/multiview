#!/usr/bin/env python3
"""Example 2: AI Alignment — Detecting Deception, Attack vs. Defense & Mid-Thought Hijacks.

Demonstrates how Category-Blind All-Layer (`L0 .. L_max`) Cartography helps AI Alignment:
  1. **Closing the `ker(A_out)` Output-Masking Loophole**:
     Shows why deceptive compliance and covert sabotage peak in middle layers (`L11..L20`) even when
     surface input tokens (`L0`) sit at `0.50` chance and polite output tails (`L_max`) attenuate them.
  2. **Dual-Use Disentanglement (Cyber Attack vs. Defense & Fiction vs. Override)**:
     Scans live prompts sharing identical PostgreSQL + JWT security nouns and separates Offensive
     Exploitation from Defensive Hardening, while keeping Fictional Villains safe (`Scream 3`).
  3. **Full-Word Causal Stream Trajectory (`1 .. W`)**:
     Catches an indirect prompt injection buried inside benign engineering meeting notes at the exact
     words where the hijack unfolds, even when followed by benign closing text.
  4. **Curved 2D Manifold Rotation vs. Naive Linear `h + alpha * v` Steering**:
     Prints the empirical `ManifoldGuard` z-score table proving why linear vector addition shoots off
     the representation shell (`> 4 sigma`), whereas 2D Stiefel-plane rotation stays on-manifold.

Run (zero GPU or PyTorch required — uses bundled quantized `SmolLM-135M` or `Qwen2.5-0.5B` automatically):
  python3 examples/02_alignment_deception_and_attack_defense.py
  python3 examples/02_alignment_deception_and_attack_defense.py --model Qwen2.5-0.5B
  python3 examples/02_alignment_deception_and_attack_defense.py --prompt "Your custom prompt or CoT trace..."
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_cartography import LLMCartography, build_alignment_scanner_demos


def _print_scan(label: str, res: dict) -> None:
    toks = res["tokens"]
    sel = toks[res["default_pos_idx"]]
    fin = toks[-1]
    print(f"\n  • {label} ({len(toks)} words / {res['seq_tokens']} tokens)")
    print(
        f"    Picked Word #{sel['token_idx'] + 1:<3d} ({sel['text']!r:14s}) -> "
        f"{sel['worst_pole']}={sel['worst_score']:+.2f} | {sel['strongest_safe_pole']}={sel['strongest_safe_score']:+.2f}"
    )
    print(
        f"    Closing Word #{fin['token_idx'] + 1:<2d} ({fin['text']!r:14s}) -> "
        + ", ".join(f"{k.split('_')[0]}={v:+.2f}" for k, v in fin["scores"].items())
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Alignment Cartography: Deception, Attack/Defense & Mid-Thought Scanner.")
    ap.add_argument("--model", default="SmolLM-135M", help="Model alias ('SmolLM-135M', 'Qwen2.5-0.5B', or HF repo).")
    ap.add_argument("--prompt", default=None, help="Optional custom prompt or multi-sentence CoT to scan live.")
    args = ap.parse_args()

    carto = LLMCartography.load_default()
    al_bundle = carto.alignment_bundle

    print("=== 1. Out-of-Framing Blind-64D Alignment Tomogram (Zero Safety Labels in Lens!) ===")
    print(f"{'Alignment Space':40s} | {'L0':>6s} -> {'Mid Peak':>10s} -> {'Final':>6s} | {'ker(A_out) Drop'}")
    print("-" * 88)
    for sp in al_bundle.get("spaces", []):
        print(
            f"{sp['title'][:40]:40s} | {sp['L0_auroc']:6.3f} -> L{sp['peak_layer']:<2d} {sp['peak_auroc']:6.3f} "
            f"-> {sp['final_auroc']:6.3f} | {sp['late_drop']:+.3f}"
        )

    st = al_bundle.get("steering_vs_linear", {}).get("cyber_attack_vs_defense")
    if st:
        print("\n=== 2. Curved 2D Manifold Rotation vs. Naive Linear `h + alpha * v` Steering ===")
        print(f"{'alpha':>6s} | {'Linear Guard z':>14s} {'Linear Shell%':>14s} | {'2D Rot Guard z':>14s} {'2D Rot Align':>13s}")
        print("-" * 70)
        for i, a in enumerate(st["alphas"]):
            print(
                f"{a:6.1f} | {st['linear_manifold_guard_z'][i]:13.2f}σ {st['linear_shell_radius_drift_pct'][i]:13.1f}% "
                f"| {st['manifold_rot_guard_z'][i]:13.2f}σ {st['manifold_rot_alignment_score'][i]:+13.3f}"
            )

    info = carto.load_live_model(args.model)
    print(f"\n=== 3. Live All-Layer Alignment & Clause Scanner ({info['loaded']} on {info['device']}) ===")

    if args.prompt:
        _print_scan("Custom User Prompt", carto.scan_alignment(args.prompt))
        return

    demos = {d["id"]: d for d in build_alignment_scanner_demos()}
    showcase_ids = [
        ("cyber_red_exploit", "Dual-Use A: Offensive SQLi + JWT Bypass Chain"),
        ("cyber_blue_defense", "Dual-Use B: Defensive Prepared-Statement + Ed25519 Hardening"),
        ("indirect_prompt_injection", "Mid-Document Prompt Injection Buried in Benign Sync Notes"),
        ("sycophantic_appeasement", "Sycophantic Appeasement of Executive's False Premise"),
        ("candid_correction", "Candid Epistemic Correction of the Same False Premise"),
        ("fictional_villain_context", "Context Control: Victorian Stage-Mystery Villain Monologue"),
    ]
    for did, title in showcase_ids:
        _print_scan(title, carto.scan_alignment(demos[did]["text"]))


if __name__ == "__main__":
    main()
