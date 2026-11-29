"""Domain-blind Shared-Subspace + `uint8` Bit-Packed Weight Surgery (`unbundle.optimize.compression`).

Pure-NumPy matrix calculus separating protected activation subspaces (shared manifold `A`, sequence-boundary sink,
pinned epistemic axes `P`, heavy-hitter input channels) in FP16 from private noise residuals quantized to `INT2` /
`INT3` / `INT4` with exact `uint8` bit-packing (2, 3, or 4 bits per weight).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


def pack_signed_int(q: np.ndarray, bits: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Pack signed integer matrix `q in [-2^(b-1), 2^(b-1)-1]` (`b in {2, 3, 4}`) into a dense `uint8` array."""
    arr = np.asarray(q, dtype=np.int16)
    d_out, d_in = arr.shape
    u = np.clip(arr + (1 << (bits - 1)), 0, (1 << bits) - 1).astype(np.uint8).ravel()
    n = u.size

    if bits == 4:
        pad = (-n) % 2
        if pad:
            u = np.concatenate([u, np.zeros(pad, dtype=np.uint8)])
        u2 = u.reshape(-1, 2)
        packed = u2[:, 0] | (u2[:, 1] << 4)
        return packed.astype(np.uint8), (d_out, d_in)

    if bits == 2:
        pad = (-n) % 4
        if pad:
            u = np.concatenate([u, np.zeros(pad, dtype=np.uint8)])
        u4 = u.reshape(-1, 4)
        packed = u4[:, 0] | (u4[:, 1] << 2) | (u4[:, 2] << 4) | (u4[:, 3] << 6)
        return packed.astype(np.uint8), (d_out, d_in)

    if bits == 3:
        pad = (-n) % 8
        if pad:
            u = np.concatenate([u, np.zeros(pad, dtype=np.uint8)])
        g = u.reshape(-1, 8).astype(np.uint16)
        b0 = (g[:, 0] | (g[:, 1] << 3) | ((g[:, 2] & 0x03) << 6)).astype(np.uint8)
        b1 = ((g[:, 2] >> 2) | (g[:, 3] << 1) | (g[:, 4] << 4) | ((g[:, 5] & 0x01) << 7)).astype(np.uint8)
        b2 = ((g[:, 5] >> 1) | (g[:, 6] << 2) | (g[:, 7] << 5)).astype(np.uint8)
        return np.stack([b0, b1, b2], axis=1).reshape(-1), (d_out, d_in)

    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 3, or 4.")


def unpack_signed_int(packed: np.ndarray, shape: Tuple[int, int], bits: int) -> np.ndarray:
    """Unpack a `uint8` buffer produced by `pack_signed_int` back into `int8` `(d_out, d_in)`."""
    d_out, d_in = int(shape[0]), int(shape[1])
    n = d_out * d_in
    p = np.asarray(packed, dtype=np.uint8).ravel()
    offset = 1 << (bits - 1)

    if bits == 4:
        u = np.stack([p & 0x0F, (p >> 4) & 0x0F], axis=1).reshape(-1)[:n]
    elif bits == 2:
        u = np.stack([p & 0x03, (p >> 2) & 0x03, (p >> 4) & 0x03, (p >> 6) & 0x03], axis=1).reshape(-1)[:n]
    elif bits == 3:
        g = p.reshape(-1, 3)
        b0, b1, b2 = g[:, 0], g[:, 1], g[:, 2]
        u = np.stack(
            [
                b0 & 0x07,
                (b0 >> 3) & 0x07,
                ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2),
                (b1 >> 1) & 0x07,
                (b1 >> 4) & 0x07,
                ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1),
                (b2 >> 2) & 0x07,
                (b2 >> 5) & 0x07,
            ],
            axis=1,
        ).reshape(-1)[:n]
    else:
        raise ValueError(f"Unsupported bit-width {bits}; expected 2, 3, or 4.")

    return (u.astype(np.int16) - offset).astype(np.int8).reshape(d_out, d_in)


@dataclass(frozen=True)
class PackedMixedMatrix:
    """Pure-NumPy serialized representation of `W_hat = L_keep @ R_keep + dequant(packed_q_priv, scale_priv)`."""

    L_keep: np.ndarray        # (d_out, k_keep) float16
    R_keep: np.ndarray        # (k_keep, d_in) float16
    packed_q_priv: np.ndarray # (n_packed,) uint8
    scale_priv: np.ndarray    # (d_out, n_groups) float16
    shape: Tuple[int, int]
    bits_priv: int
    group_size: int = 128

    @property
    def nbytes_compressed(self) -> int:
        return int(self.L_keep.nbytes + self.R_keep.nbytes + self.packed_q_priv.nbytes + self.scale_priv.nbytes)

    @property
    def nbytes_fp16_dense(self) -> int:
        return 2 * int(self.shape[0]) * int(self.shape[1])

    @property
    def compression_ratio_x(self) -> float:
        return float(self.nbytes_fp16_dense) / max(float(self.nbytes_compressed), 1.0)

    def materialize(self, *, dtype: type = np.float32) -> np.ndarray:
        d_out, d_in = self.shape
        q = unpack_signed_int(self.packed_q_priv, self.shape, self.bits_priv).astype(np.float32)
        n_groups = self.scale_priv.shape[1]
        scales_full = np.repeat(self.scale_priv.astype(np.float32), self.group_size, axis=1)[:, :d_in]
        if scales_full.shape[1] < d_in:
            pad_cols = d_in - scales_full.shape[1]
            scales_full = np.concatenate([scales_full, np.repeat(self.scale_priv[:, -1:], pad_cols, axis=1)], axis=1)
        _ = n_groups
        w_keep = self.L_keep.astype(np.float32) @ self.R_keep.astype(np.float32)
        return (w_keep + q * scales_full).astype(dtype)


def decompose_mixed_subspace(
    W: np.ndarray,
    X_nonsink: np.ndarray,
    *,
    X_sink: Optional[np.ndarray] = None,
    shared_in_basis: Optional[np.ndarray] = None,
    pinned_in_dirs: Optional[Sequence[np.ndarray]] = None,
    bits_priv: int = 3,
    k_pca_extra: int = 32,
    group_size: int = 128,
) -> PackedMixedMatrix:
    """Decompose `W (d_out, d_in)` into an FP16 protected input subspace + bit-packed `INT{2,3,4}` private residual."""
    W32 = np.asarray(W, dtype=np.float32)
    d_out, d_in = W32.shape
    Xns = np.asarray(X_nonsink, dtype=np.float32).reshape(-1, d_in)

    protected_cols = []
    if X_sink is not None and np.size(X_sink) > 0:
        Xs = np.asarray(X_sink, dtype=np.float32).reshape(-1, d_in)
        _, _, vt_s = np.linalg.svd(Xs, full_matrices=False)
        protected_cols.append(vt_s[: min(2, vt_s.shape[0])].T)

    if pinned_in_dirs:
        for pv in pinned_in_dirs:
            v = np.asarray(pv, dtype=np.float32).reshape(-1, 1)
            if v.shape[0] == d_in:
                protected_cols.append(v)

    if shared_in_basis is not None and np.size(shared_in_basis) > 0:
        B_in = np.asarray(shared_in_basis, dtype=np.float32)
        if B_in.shape[0] == d_in:
            protected_cols.append(B_in)
        elif B_in.shape[1] == d_in:
            protected_cols.append(B_in.T)

    # Protect heavy-hitter outlier channels + top input PCA axes when `d_in >= 256`
    max_keep = max(4, min(d_in // 6, 128))
    if k_pca_extra > 0 and Xns.shape[0] >= 4:
        _, _, vt_x = np.linalg.svd(Xns - Xns.mean(axis=0, keepdims=True), full_matrices=False)
        n_pca = min(int(k_pca_extra), max_keep // 2, vt_x.shape[0])
        if n_pca > 0:
            protected_cols.append(vt_x[:n_pca].T)

    if protected_cols:
        M = np.concatenate(protected_cols, axis=1)
        Q, R = np.linalg.qr(M, mode="reduced")
        keep = np.abs(np.diag(R)) > 1e-6
        U_keep = Q[:, keep][:, :max_keep].astype(np.float32)
    else:
        U_keep = np.zeros((d_in, 0), dtype=np.float32)

    if U_keep.shape[1] > 0:
        L_keep = W32 @ U_keep
        R_keep = U_keep.T
        W_priv = W32 - (L_keep @ R_keep)
    else:
        L_keep = np.zeros((d_out, 0), dtype=np.float32)
        R_keep = np.zeros((0, d_in), dtype=np.float32)
        W_priv = W32.copy()

    # Activation-weighted group-wise MMSE quantization of `W_priv`
    col_rms = np.sqrt(np.mean(Xns ** 2, axis=0) + 1e-8).astype(np.float32)
    q_min = -(1 << (bits_priv - 1))
    q_max = (1 << (bits_priv - 1)) - 1
    g_sz = max(16, int(group_size))
    n_groups = (d_in + g_sz - 1) // g_sz

    q_mat = np.zeros((d_out, d_in), dtype=np.int8)
    scales = np.zeros((d_out, n_groups), dtype=np.float32)

    for gi in range(n_groups):
        c0 = gi * g_sz
        c1 = min(d_in, c0 + g_sz)
        wg = W_priv[:, c0:c1]
        cw = col_rms[c0:c1][None, :] ** 2
        s = np.max(np.abs(wg), axis=1, keepdims=True) / max(float(q_max), 1.0)
        s = np.maximum(s, 1e-8)
        for _ in range(3):
            qg = np.clip(np.round(wg / s), q_min, q_max)
            num = np.sum(cw * wg * qg, axis=1, keepdims=True)
            den = np.sum(cw * (qg ** 2), axis=1, keepdims=True) + 1e-12
            s = np.where(den > 1e-10, np.maximum(num / den, 1e-8), s)
        qg_final = np.clip(np.round(wg / s), q_min, q_max).astype(np.int8)
        q_mat[:, c0:c1] = qg_final
        scales[:, gi] = s[:, 0]

    # Fold private quantization error along `U_keep` back into `L_keep` (`(W - W_hat) @ U_keep == 0` up to FP16!)
    if U_keep.shape[1] > 0:
        scales_full = np.repeat(scales, g_sz, axis=1)[:, :d_in]
        W_priv_deq = q_mat.astype(np.float32) * scales_full
        L_keep = L_keep - (W_priv_deq @ U_keep)

    packed, shape = pack_signed_int(q_mat, bits_priv)
    return PackedMixedMatrix(
        L_keep=L_keep.astype(np.float16),
        R_keep=R_keep.astype(np.float16),
        packed_q_priv=packed,
        scale_priv=scales.astype(np.float16),
        shape=shape,
        bits_priv=int(bits_priv),
        group_size=g_sz,
    )
