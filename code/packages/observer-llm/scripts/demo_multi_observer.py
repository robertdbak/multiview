#!/usr/bin/env python3
"""End-to-End Multi-Observer LLM Showcase (`scripts/demo_multi_observer.py`).

Runs the 6-part `observer-llm` walkthrough (live HuggingFace CausalLM when available,
or `--offline` `<2s` bundle showcase using calibrated `artifacts/*.npz` archives).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PACKAGES_ROOT = Path(__file__).resolve().parents[2]
for p in (
    PACKAGES_ROOT / "multiobserver",
    PACKAGES_ROOT / "statedrive",
    PACKAGES_ROOT / "unbundle",
    PACKAGES_ROOT / "llm-cartography",
    PACKAGES_ROOT / "observer-llm",
):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from observer_llm.demo import run_showcase_demo  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Observer LLM End-to-End Showcase")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="HF repo ID or local snapshot path")
    ap.add_argument("--device", default=None, help="Torch device (`cuda` or `cpu`; auto-detected by default)")
    ap.add_argument("--offline", action="store_true", help="Run instant <2s showcase without loading HF model weights")
    ap.add_argument("--json", action="store_true", help="Emit structured JSON summary")
    args = ap.parse_args()
    run_showcase_demo(model=args.model, device=args.device, offline=args.offline, as_json=args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
