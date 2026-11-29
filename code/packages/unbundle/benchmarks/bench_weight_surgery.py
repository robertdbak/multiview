#!/usr/bin/env python3
"""Pure-NumPy `unbundle` + `multiobserver` benchmark: Shared-Manifold Weight Surgery (`Axis 1`).

Demonstrates the exact mathematical seam between sibling packages `multiobserver` and `unbundle`:
  1. `multiobserver.MultiObserverCalculus(k=None)` audits 4 witness models (Wachter `M_eff` + auto-`k_*`) and
     identifies the cross-model shared manifold `Psi_m` (no hand-tuned rank).
  2. `unbundle.decompose_mixed_subspace(..., shared_in_basis=U_shared, pinned_in_dirs=[w_unans, w_hop, w_fam])`
     compresses the trunk weight matrix ~4.8x into bit-packed `uint8` (`INT3`) while preserving the protected
     subspace `U_keep = span(U_sink, U_shared, U_pin)` to FP16 precision (`(W - W_hat) U_keep = 0`).
  3. Head-to-head comparison vs. naive uniform `INT3` quantization on sink error, shared-manifold error, and
     pinned epistemic/familiarity axis cosine preservation.
"""

from __future__ import annotations

import pathlib
import sys
import time

import numpy as np

PKGS_DIR = pathlib.Path(__file__).resolve().parents[2]
for _sub in ("unbundle", "multiobserver"):
    _cand = str(PKGS_DIR / _sub)
    if _cand not in sys.path:
        sys.path.insert(0, _cand)

from multiobserver import Linear, MultiObserverCalculus, Observer, audit_observers  # noqa: E402
from unbundle import (  # noqa: E402
    FamiliarityAxis,
    decompose_mixed_subspace,
    unit_vec,
)


def _naive_uniform_int_quant(W: np.ndarray, bits: int = 3, group_size: int = 128) -> np.ndarray:
    qmax = float((1 << (bits - 1)) - 1)
    _d_out, d_in = W.shape
    out = np.zeros_like(W, dtype=np.float64)
    for c0 in range(0, d_in, group_size):
        blk = W[:, c0 : c0 + group_size]
        sc = np.maximum(np.max(np.abs(blk), axis=1, keepdims=True) / qmax, 1e-8)
        q = np.clip(np.round(blk / sc), -qmax, qmax)
        out[:, c0 : c0 + group_size] = q * sc
    return out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(42)

    # 1. Synthetic 4-witness hidden-state ensemble sharing a true k=12 manifold Psi_m
    n_samples = 600
    k_true = 12
    d_in, d_out = 512, 512
    Z_true = rng.standard_normal((n_samples, k_true))

    dims = {"Witness_A": 128, "Witness_B": 128, "Witness_C": 128, "Trunk_D": d_in}
    views = {}
    for name, dim in dims.items():
        A, _ = np.linalg.qr(rng.standard_normal((dim, k_true)))
        A = A * np.sqrt(dim / k_true)
        X = Z_true @ A.T + 0.45 * rng.standard_normal((n_samples, dim))
        views[name] = Observer(X, tuple(Linear("act") for _ in range(dim)))

    audit = audit_observers(views)
    calc = MultiObserverCalculus(k=None, n_iter=30)
    calc.fit(views)

    U_shared = calc.shared_basis("Trunk_D")  # (d_in, k_*) orthonormal columns

    print(f"=== Shared-Manifold Weight Surgery (`multiobserver` -> `unbundle`, W={d_out}x{d_in}) ===")
    print(
        f"[1/3] multiobserver Wachter Audit: M_eff={audit.m_eff}/{audit.n_observers}, "
        f"max_rho1={audit.max_residual_rho:.4f} | Auto-k_*={calc.k_} (true k={k_true})"
    )

    # 2. Construct trunk weight matrix W + token-0 attention sinks + pinned epistemic & familiarity axes
    W = rng.standard_normal((d_out, d_in)) / np.sqrt(d_in)
    X_nonsink = views["Trunk_D"].data
    sink_dirs, _ = np.linalg.qr(rng.standard_normal((d_in, 2)))
    X_sink = (rng.standard_normal((64, 2)) * 12.0) @ sink_dirs.T + 0.05 * rng.standard_normal((64, d_in))

    w_unans = unit_vec(rng.standard_normal(d_in))
    w_hop = unit_vec(rng.standard_normal(d_in))
    w_fam = FamiliarityAxis.fit(
        rng.standard_normal((16, d_in)) + 1.5 * unit_vec(rng.standard_normal(d_in)),
        rng.standard_normal((16, d_in)),
        layer_index=3,
    ).w_fam.astype(np.float64)
    pin_dirs = [w_unans, w_hop, w_fam]

    # 3. Subspace-protected INT3 weight surgery vs. naive uniform INT3
    pm = decompose_mixed_subspace(
        W,
        X_nonsink,
        X_sink=X_sink,
        shared_in_basis=U_shared,
        pinned_in_dirs=pin_dirs,
        bits_priv=3,
        k_pca_extra=8,
    )
    W_hat_unbundle = pm.materialize().astype(np.float64)
    W_hat_naive = _naive_uniform_int_quant(W, bits=3)

    def _rel_err(W_ref: np.ndarray, W_est: np.ndarray, X_eval: np.ndarray) -> float:
        Y_ref = X_eval @ W_ref.T
        Y_est = X_eval @ W_est.T
        return float(np.linalg.norm(Y_ref - Y_est) / max(np.linalg.norm(Y_ref), 1e-12))

    def _min_pin_cos(W_ref: np.ndarray, W_est: np.ndarray, dirs: list[np.ndarray]) -> float:
        coss = []
        for u in dirs:
            a = W_ref @ u
            b = W_est @ u
            coss.append(float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)))
        return min(coss)

    X_shared_eval = rng.standard_normal((128, U_shared.shape[1])) @ U_shared.T
    err_sink_u = _rel_err(W, W_hat_unbundle, X_sink)
    err_sink_n = _rel_err(W, W_hat_naive, X_sink)
    err_psi_u = _rel_err(W, W_hat_unbundle, X_shared_eval)
    err_psi_n = _rel_err(W, W_hat_naive, X_shared_eval)
    cos_pin_u = _min_pin_cos(W, W_hat_unbundle, pin_dirs)
    cos_pin_n = _min_pin_cos(W, W_hat_naive, pin_dirs)

    assert err_psi_u < 1e-3 and cos_pin_u > 0.99999
    eff_bits = 16.0 / max(pm.compression_ratio_x, 1e-6)
    print(
        f"[2/3] unbundle `mixed_int3`: {pm.compression_ratio_x:.2f}x smaller "
        f"({eff_bits:.2f} bits/wt, protected rank={pm.R_keep.shape[0]}/{d_in})"
    )
    print("[3/3] Protected-Subspace Error Audit (`(W - W_hat) U_keep = 0`):")
    print(f"  Token-0 Attention Sink RelErr : unbundle={err_sink_u:.6f}  | naive INT3={err_sink_n:.6f}")
    print(f"  Shared Manifold Psi_m RelErr  : unbundle={err_psi_u:.6f}  | naive INT3={err_psi_n:.6f}")
    print(f"  Min Pinned-Axis Cos (3 axes)  : unbundle={cos_pin_u:.6f}  | naive INT3={cos_pin_n:.6f}")
    print(f"Done in {time.time() - t0:.2f}s.")


if __name__ == "__main__":
    main()
