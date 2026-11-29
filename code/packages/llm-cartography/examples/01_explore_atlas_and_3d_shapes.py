#!/usr/bin/env python3
"""Example 1: Instant Offline Exploration of the 28-Space Atlas & 3D Helices (< 1s, Zero GPU).

Demonstrates:
  1. Loading the prebuilt Blind-64D Concept Tomogram (`Qwen3.5-9B`, `LFM3-1.7B`, `Qwen2.5-0.5B`)
     with zero GPU/PyTorch dependencies (`numpy` only),
  2. Inspecting how concepts crystallize from `L0` token embeddings into curved middle-layer manifolds
     (`Hollow Phase Ring`, `Equilateral Simplex`, `Quadratic Arch`, `Polarity Axis`),
  3. Inspecting the 3D Skew-Schur rotor helices & 3-LLM shared Eq. (1) helix error collapse,
  4. Optionally exporting multi-panel PNG figures via `--out-dir ./figures`.

Run:
  python3 examples/01_explore_atlas_and_3d_shapes.py
  python3 examples/01_explore_atlas_and_3d_shapes.py --out-dir ./figures
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm_cartography import (
    LLMCartography,
    plot_concept_tomogram,
    plot_long_context_dashboard,
    plot_shapes_and_helices_dashboard,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Explore the bundled 28-space Blind-64D Atlas & 3D Shapes (<1s).")
    ap.add_argument("--model", default="Qwen3.5-9B", choices=["Qwen3.5-9B", "Qwen2.5-0.5B", "LFM3-1.7B"])
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional folder to save PNG dashboards.")
    args = ap.parse_args()

    carto = LLMCartography.load_default()
    spaces = carto.atlas_bundle.get("spaces", [])
    curve_key = {"Qwen3.5-9B": "q9b_b64", "Qwen2.5-0.5B": "qwen_b64", "LFM3-1.7B": "lfm_b64"}[args.model]

    print(f"=== 1. Category-Blind 64D Concept Atlas — {args.model} ({len(spaces)} concept spaces) ===")
    print(f"{'Concept Space':34s} | {'L0':>6s} -> {'Peak':>10s} -> {'Final':>6s} | {'Semantic Realm'}")
    print("-" * 92)
    for sp in spaces[:14]:
        curve = sp.get(curve_key) or sp["qwen_b64"]
        pk_l = max(range(len(curve)), key=lambda i: curve[i])
        realm = sp.get("realm", "Manifold")
        print(
            f"{sp['title'][:34]:34s} | {curve[0]:6.3f} -> L{pk_l:<2d} {curve[pk_l]:6.3f} -> {curve[-1]:6.3f} | {realm}"
        )
    if len(spaces) > 14:
        print(f"  ... plus {len(spaces) - 14} additional concept spaces across 7 semantic realms.")

    shapes = carto.shapes_bundle
    if shapes:
        print("\n=== 2. 3D Skew-Schur Rotor Helices & Shared Eq. (1) Multi-LLM Geometry ===")
        for sh in shapes.get("eq1_shared_shapes", []):
            lbl = sh.get("label", "Shape")
            c_eq1 = sh.get("c_eq1", 0.0)
            ang = sh.get("mean_priv_angle_deg", 0.0)
            print(f"  • {lbl:42s} | C_Eq1={c_eq1:.3f} | private error angle={ang:.1f}°")
        vern = shapes.get("helix_vernier", {}).get("vernier_scaling", {})
        if vern:
            print(f"  • Base-10 Vernier Number Helix Unwrapping  | metrics={list(vern.keys())[:4]}")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        p1 = args.out_dir / f"tomogram_{args.model.replace('.', '_')}.png"
        p2 = args.out_dir / "shapes_and_helices_3d.png"
        p3 = args.out_dir / "long_context_256_to_128k.png"
        plot_concept_tomogram(carto.atlas_bundle, model=args.model, save_path=p1)
        plot_shapes_and_helices_dashboard(carto.shapes_bundle, save_path=p2)
        plot_long_context_dashboard(carto.atlas_bundle, save_path=p3)
        print(f"\nSaved 3 publication PNG dashboards to: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
