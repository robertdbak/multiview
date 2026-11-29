#!/usr/bin/env python3
"""Example 3: Subspace-Protected Weight Compression (`multiobserver` -> `statedrive` -> `unbundle`).

Compresses a dense `(256, 256)` Transformer projection weight matrix down to 3-bit (`INT3`, >3.4x smaller)
while keeping `StateBus` cross-model ports, `StanceBank` emotions, and `DialBank` biorthogonal dials in an
error-folded FP16 subspace (`1.0000` cosine preservation!).
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for sib in ("multiobserver", "unbundle"):
    p = Path(__file__).resolve().parents[2] / sib
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import statedrive as sd


def main() -> None:
    rng = np.random.default_rng(12)
    n, d_in, d_out = 260, 256, 256
    S = rng.normal(0.0, 1.0, size=(n, 4))

    views = {
        "target_llm": S @ rng.normal(size=(4, d_in)) + rng.normal(0.0, 0.25, size=(n, d_in)),
        "peer_llm": S @ rng.normal(size=(4, 96)) + rng.normal(0.0, 0.25, size=(n, 96)),
        "peer_tts": S @ rng.normal(size=(4, 96)) + rng.normal(0.0, 0.25, size=(n, 96)),
    }
    bus = sd.StateBus.fit(views, k_bus=4)
    dials = sd.DialBank.fit(views["target_llm"], {"warmth": S[:, 0], "arousal": S[:, 1]})

    W_fp16 = rng.normal(0.0, 0.2, size=(d_out, d_in)).astype(np.float32)
    packed = sd.compress_weight_with_unbundle(
        W_fp16,
        views["target_llm"],
        bus=bus,
        model_name="target_llm",
        dial_bank=dials,
        bits_priv=3,
        k_pca_extra=4,
        group_size=64,
    )
    W_deq = packed.materialize().astype(np.float64)

    warmth_dir = dials.direction("warmth", mode="biorthogonal", unit="sd")
    random_priv_dir = sd.project_off(
        sd.unit_vec(rng.normal(size=d_in)),
        bus.protected_basis_for_unbundle("target_llm", dial_bank=dials).T,
    )

    def _out_cos(u: np.ndarray) -> float:
        y0 = W_fp16.astype(np.float64) @ u
        y1 = W_deq @ u
        return float((y0 @ y1) / (np.linalg.norm(y0) * np.linalg.norm(y1)))

    print("=== Subspace-Protected INT3 Weight Compression (`statedrive` + `unbundle`) ===")
    print(f"  Compression ratio vs FP16 : {packed.compression_ratio_x:.2f}x ({packed.nbytes_fp16_dense}B -> {packed.nbytes_compressed}B)")
    print(f"  Protected 'warmth' dial   : cosine = {_out_cos(warmth_dir):.6f}")
    print(f"  Unprotected private axis  : cosine = {_out_cos(random_priv_dir):.6f}")


if __name__ == "__main__":
    main()
