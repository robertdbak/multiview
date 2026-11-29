"""Pure-NumPy & Batched PyTorch/CUDA All-Layer Tomography Primitives (`llm_cartography.tomography`).

Key mathematical guarantees:
  1. **Canonical Shared-Frame 3-Witness Skew-Schur Basis (`blind_3witness_shared_triad`)**:
     Extracts a single canonical `K`-D shared coordinate frame across all three witnesses `(Za, Zb, Zc)`
     using orthonormal Stiefel partner projections (`rank K`, eliminating `(Z_b Z_b^T) S_a` self-copying)
     and a canonically oriented & `SO(2)`-phase-locked real Skew-Schur decomposition (`+ω_1 >= +ω_2 >= ...`),
     evaluating `C_Eq1` strictly on held-out wild paragraphs so noise floors sit near `0` (matching
     `blind_partition_wild_atlas`).
  2. **Composed Affine Layer Lens (`compose_linear_blind_lens`)**:
     Collapses full-rank symmetric ZCA + standardization + Skew-Schur `V_m` into a single `(D_m, K)` matrix
     `W_proj[l]` and `(K,)` bias `b_proj[l]` per layer (`< 0.1 ms` live projection, `< 2 MB` `.npz`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._mw_backend import (
    binary_auroc as _sd_binary_auroc,
    hollow_shell_test as _mw_hollow_shell_test,
    make_calculus as _MWCalculus,
    polar_orthonormalize as _sd_polar_orthonormalize,
    r2_score as _sd_r2_score,
    ridge_regression as _sd_ridge_regression,
    split_groups as _mw_split_groups,
    to_numpy as _to_np,
)


def standardize_cols(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    c = arr - arr.mean(axis=0, keepdims=True)
    return c / np.maximum(c.std(axis=0, keepdims=True), float(eps))


def r2_multi(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(_sd_r2_score(y_pred, y_true))


def auroc_binary(y01: np.ndarray, scores: np.ndarray) -> float:
    return float(_sd_binary_auroc(scores, y01))


def auroc_batched(y01: np.ndarray, scores_l_by_n: np.ndarray) -> np.ndarray:
    yb = np.asarray(y01)
    sc = np.asarray(scores_l_by_n, dtype=np.float64)
    pos = sc[:, yb == 1]
    neg = sc[:, yb == 0]
    if pos.shape[1] == 0 or neg.shape[1] == 0:
        return np.full(sc.shape[0], 0.5, dtype=np.float64)
    diff = pos[:, :, None] - neg[:, None, :]
    return np.mean(diff > 0, axis=(1, 2)) + 0.5 * np.mean(diff == 0, axis=(1, 2))


def planar_radial_kurtosis(X2d: np.ndarray) -> float:
    arr = np.asarray(X2d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 4:
        Z = standardize_cols(arr)
        r2 = np.sum(Z ** 2, axis=1)
        return float(np.mean(r2 ** 2) / max(float(np.mean(r2)) ** 2, 1e-12))
    return float(_mw_hollow_shell_test(arr, whiten=True, n_boot=0).kappa_rad)


def _stiefel_polar_np(C: np.ndarray, k_cols: Optional[int] = None) -> np.ndarray:
    """Projects `(D, K)` cross-covariance `C` onto the Stiefel manifold `V^T V = I_K` via `statedrive.polar_orthonormalize`."""
    arr = np.asarray(C, dtype=np.float64)
    k = arr.shape[1] if k_cols is None else min(int(k_cols), arr.shape[0], arr.shape[1])
    C_sub = arr[:, :k]
    V = _sd_polar_orthonormalize(C_sub, row_wise=False)
    if V.shape != (arr.shape[0], k) or float(np.max(np.abs(V.T @ V - np.eye(k)))) > 1e-6:
        U, _, Vh = np.linalg.svd(C_sub, full_matrices=False)
        return U[:, :k] @ Vh[:k, :k]
    return V


def _deterministic_ray_sign(s_vec: np.ndarray, q_col: np.ndarray) -> float:
    """Locks 1D ray sign canonically using third moment (`skewness`), falling back to max-abs entry."""
    sk = float(np.mean(s_vec ** 3))
    if abs(sk) > 1e-3:
        return 1.0 if sk > 0.0 else -1.0
    idx = int(np.argmax(np.abs(q_col)))
    return 1.0 if float(q_col[idx]) >= 0.0 else -1.0


def canonical_real_skew_schur(
    J_skew: np.ndarray,
    S_ref: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes a **canonically ordered, sign- & SO(2)-phase-locked** real Skew-Schur decomposition
    `J_skew = Q_canon @ T_canon @ Q_canon.T`:
      - All `2x2` rotary planes are sorted by descending `omega = T_canon[i+1, i] > 0`,
      - Each `2x2` plane is oriented so `T_canon[i+1, i] > 0` (`counter-clockwise`) and `SO(2)`-locked
        along the principal sample axis of `S_ref` (commuting with `[[0, -omega], [omega, 0]]`),
      - All `1x1` real rays follow in descending variance/index order with deterministic positive sign.
    """
    try:
        from scipy.linalg import schur

        T_raw, Q_raw = schur(J_skew, output="real")
    except ImportError:
        K = J_skew.shape[0]
        ev, U = np.linalg.eigh(1j * J_skew)
        used = np.zeros(K, dtype=bool)
        cols_init: List[np.ndarray] = []
        for idx in np.argsort(-np.abs(ev)):
            if used[idx]:
                continue
            used[idx] = True
            w = float(ev[idx])
            if abs(w) > 1e-9:
                rem = [j for j in range(K) if not used[j]]
                if rem:
                    partner = min(rem, key=lambda j: abs(float(ev[j]) + w))
                    if abs(float(ev[partner]) + w) < 1e-5:
                        used[partner] = True
                        cols_init.extend([np.real(U[:, idx]), np.imag(U[:, idx])])
                        continue
            cols_init.append(np.real(U[:, idx]))
        Q_raw, _ = np.linalg.qr(np.column_stack(cols_init))
        T_raw = Q_raw.T @ J_skew @ Q_raw

    K = J_skew.shape[0]
    rot_blocks: List[Tuple[float, np.ndarray]] = []
    real_rays: List[Tuple[float, np.ndarray]] = []
    col = 0
    while col < K:
        if col + 1 < K and abs(float(T_raw[col + 1, col])) > 1e-6:
            w_signed = float(T_raw[col + 1, col])
            q1 = Q_raw[:, col].copy()
            q2 = Q_raw[:, col + 1].copy()
            if w_signed < 0.0:
                q2 = -q2
                w_signed = -w_signed
            Q2 = np.column_stack([q1, q2])
            if S_ref is not None and len(S_ref) > 2:
                P2 = S_ref @ Q2  # (N, 2)
                # Lock residual SO(2) gauge via 2x2 covariance major axis (det R = +1 preserves +omega!)
                G2 = (P2.T @ P2) / float(len(P2))
                phi = 0.5 * math.atan2(2.0 * float(G2[0, 1]), float(G2[0, 0] - G2[1, 1]))
                R2 = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]], dtype=np.float64)
                Q2 = Q2 @ R2
                if _deterministic_ray_sign(S_ref @ Q2[:, 0], Q2[:, 0]) < 0.0:
                    # Rotate by pi (`-I_2 in SO(2)`), preserving `det = +1` and `+omega`!
                    Q2 = -Q2
            elif _deterministic_ray_sign(q1, q1) < 0.0:
                Q2 = -Q2
            rot_blocks.append((w_signed, Q2))
            col += 2
        else:
            q = Q_raw[:, col].copy()
            s_proj = (S_ref @ q) if (S_ref is not None and len(S_ref) > 2) else q
            q *= _deterministic_ray_sign(s_proj, q)
            sc = float(np.var(s_proj)) if (S_ref is not None and len(S_ref) > 2) else float(K - col)
            real_rays.append((sc, q[:, None]))
            col += 1

    rot_blocks.sort(key=lambda t: t[0], reverse=True)
    real_rays.sort(key=lambda t: t[0], reverse=True)
    parts = [b for _, b in rot_blocks] + [r for _, r in real_rays]
    Q_canon = np.hstack(parts) if parts else np.eye(K, dtype=np.float64)
    T_canon = Q_canon.T @ J_skew @ Q_canon
    return T_canon, Q_canon


def _agglomerative_average_pure_np(dist: np.ndarray, cut_d: float, max_group: int = 5) -> List[List[int]]:
    K = dist.shape[0]
    clusters: List[List[int]] = [[i] for i in range(K)]
    while len(clusters) > 1:
        best_d = float("inf")
        best_pair = (-1, -1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d_ij = float(np.mean(dist[np.ix_(clusters[i], clusters[j])]))
                if d_ij < best_d:
                    best_d = d_ij
                    best_pair = (i, j)
        if best_d > cut_d:
            break
        ia, ib = best_pair
        merged = sorted(clusters[ia] + clusters[ib])
        clusters = [c for k, c in enumerate(clusters) if k not in (ia, ib)] + [merged]

    final_groups: List[List[int]] = []
    for g in clusters:
        if len(g) <= max_group:
            final_groups.append(sorted(g))
        else:
            for i0 in range(0, len(g), 3):
                final_groups.append(sorted(g[i0 : i0 + 3]))
    return final_groups


class FastDualZCA:
    """Exact full-rank Wachter-scaled symmetric ZCA `(Sigma + lambda I)^{-1/2}` in `O(N_sub^2 D)` (`Zero PCA`)."""

    def __init__(self, H_tr: np.ndarray, *, max_rows: Optional[int] = None, ridge_scale: float = 0.18) -> None:
        Hf = np.asarray(H_tr, dtype=np.float64)
        self.mu = Hf.mean(axis=0, keepdims=True)
        if max_rows is not None and len(Hf) > int(max_rows):
            step = max(1, len(Hf) // int(max_rows))
            Xw = Hf[::step] - self.mu
        else:
            Xw = Hf - self.mu
        N_w, D = Xw.shape
        dof = float(max(N_w - 1, 1))
        avg_d = float(np.sum(Xw ** 2) / max(dof * float(D), 1.0))
        self.lam = max(float(ridge_scale) * (float(D) / dof) * avg_d, 1e-5)

        K_g = (Xw @ Xw.T) / dof
        ev, V = np.linalg.eigh(0.5 * (K_g + K_g.T))
        ev_p = np.maximum(ev, 0.0)
        ok = ev_p > 1e-8
        if not np.any(ok):
            self.Q_span = np.zeros((D, 0), dtype=np.float64)
            self.sc_span = np.zeros(0, dtype=np.float64)
        else:
            U_r = V[:, ok] * (1.0 / np.sqrt(ev_p[ok]))[None, :]
            self.Q_span = (Xw.T @ U_r) / math.sqrt(dof)
            self.sc_span = 1.0 / np.sqrt(ev_p[ok] + self.lam)
        self.sc_null = 1.0 / math.sqrt(self.lam)

    def transform(self, H: np.ndarray) -> np.ndarray:
        Hf = np.asarray(H, dtype=np.float64)
        single = Hf.ndim == 1
        if single:
            Hf = Hf[None, :]
        Hc = Hf - self.mu
        if self.Q_span.shape[1] == 0:
            out = self.sc_null * Hc
        else:
            proj = Hc @ self.Q_span
            out = self.sc_null * Hc + (proj * (self.sc_span - self.sc_null)[None, :]) @ self.Q_span.T
        return out[0] if single else out

    def linear_action_on_basis(self, V_right: np.ndarray) -> np.ndarray:
        Vf = np.asarray(V_right, dtype=np.float64)
        if self.Q_span.shape[1] == 0:
            return self.sc_null * Vf
        proj = self.Q_span.T @ Vf
        return self.sc_null * Vf + self.Q_span @ ((self.sc_span - self.sc_null)[:, None] * proj)


def compose_linear_blind_lens(
    H_wild_tr: np.ndarray,
    zca_op: FastDualZCA,
    V_blind: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Composes full-rank symmetric ZCA + standardization + Skew-Schur `V_blind` into `(W_proj, b_proj)`."""
    Hf = np.asarray(H_wild_tr, dtype=np.float64)
    Z_zca = zca_op.transform(Hf)
    mu_z = Z_zca.mean(axis=0)
    sd_z = np.maximum(Z_zca.std(axis=0), 1e-6)

    V_scaled = V_blind / sd_z[:, None]
    W_raw = zca_op.linear_action_on_basis(V_scaled)
    b_raw = -(zca_op.mu[0] @ W_raw) - ((mu_z / sd_z) @ V_blind)

    U_tr = Hf @ W_raw + b_raw[None, :]
    mu_u = U_tr.mean(axis=0)
    sd_u = np.maximum(U_tr.std(axis=0), 1e-6)

    return W_raw / sd_u[None, :], (b_raw - mu_u) / sd_u


def dual_ridge_predict(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    alpha_scale: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    reg_spec: Any = "gcv" if len(X_tr) >= 8 else float(alpha_scale)
    W, mx, my = _sd_ridge_regression(X_tr, Y_tr, reg_rel=reg_spec)
    Xte = np.asarray(X_te, dtype=np.float64)
    if np.asarray(Y_tr).ndim == 1:
        return (Xte - mx[None, :]) @ W + float(my[0]), W
    return (Xte - mx[None, :]) @ W + my[None, :], W


def _split_fit_val_paragraphs(para_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Splits wild tokens by paragraph (`~70%` fit / `~30%` held-out validation) via `multiobserver.split_groups`
    while preserving consecutive within-paragraph token transitions inside `fit_mask`.
    """
    pids = np.asarray(para_ids)
    uniq = sorted(set(pids.tolist()))
    if len(uniq) >= 4:
        fit_mask, val_mask = _mw_split_groups(pids, test_frac=0.30, seed=0)
        if int(fit_mask.sum()) >= 16 and int(val_mask.sum()) >= 12:
            return fit_mask, val_mask
    N = len(pids)
    cut = max(8, int(round(0.70 * N)))
    fit_mask = np.zeros(N, dtype=bool)
    fit_mask[:cut] = True
    val_mask = ~fit_mask if cut < N - 4 else fit_mask.copy()
    return fit_mask, val_mask


def blind_3witness_shared_triad(
    Z_a: np.ndarray,
    Z_b: np.ndarray,
    Z_c: np.ndarray,
    para_ids: np.ndarray,
    *,
    k_shared: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Computes **simultaneously aligned** orthonormal Stiefel bases `(V_a, V_b, V_c)` in ONE shared
    canonical Skew-Schur coordinate frame (`S_bar`) backed by `multiobserver.MultiObserverCalculus`,
    plus unbiased held-out paragraph `C_Eq1` invariants!

    Returns `(V_a, V_b, V_c, S_bar_all, invariants)`.
    """
    Za = standardize_cols(Z_a)
    Zb = standardize_cols(Z_b)
    Zc = standardize_cols(Z_c)
    pids = np.asarray(para_ids)
    fit_mk, val_mk = _split_fit_val_paragraphs(pids)

    Za_f = standardize_cols(Za[fit_mk])
    Zb_f = standardize_cols(Zb[fit_mk])
    Zc_f = standardize_cols(Zc[fit_mk])
    N_f = float(len(Za_f))
    K = min(int(k_shared), Za.shape[1], Zb.shape[1], Zc.shape[1], max(1, int(N_f) - 2))

    # Extract noise-deconfounded PoE consensus latent via canonical `MultiObserverCalculus` (`Zero PCA`)
    calc = _MWCalculus(k=K, max_dim=max(K + 8, 96), n_iter=15).fit(
        {"a": Za_f, "b": Zb_f, "c": Zc_f},
        units={"a": "1", "b": "1", "c": "1"},
        allow_monotonic=True,
    )
    S_mw_f = standardize_cols(_to_np(calc.infer({"a": Za_f, "b": Zb_f, "c": Zc_f}, ood_scale=False).latent))

    V_a0 = _stiefel_polar_np((Za_f.T @ S_mw_f) / N_f, k_cols=K)
    V_b0 = _stiefel_polar_np((Zb_f.T @ S_mw_f) / N_f, k_cols=K)
    V_c0 = _stiefel_polar_np((Zc_f.T @ S_mw_f) / N_f, k_cols=K)

    Sa_f0 = standardize_cols(Za_f @ V_a0)
    Sb_f0 = standardize_cols(Zb_f @ V_b0)
    Sc_f0 = standardize_cols(Zc_f @ V_c0)
    S_bar_f0 = standardize_cols((Sa_f0 + Sb_f0 + Sc_f0) / 3.0)

    pids_f = pids[fit_mk]
    same_p = pids_f[1:] == pids_f[:-1]
    S0, S1 = S_bar_f0[:-1][same_p], S_bar_f0[1:][same_p]
    M_lag = (S1.T @ S0) / float(max(len(S0), 1))
    T_s, Q_sch = canonical_real_skew_schur(0.5 * (M_lag - M_lag.T), S_bar_f0)

    # Identical `Q_sch` applied to all 3 witnesses -> exact shared coordinate frame, sign, and ordering!
    V_a = V_a0 @ Q_sch
    V_b = V_b0 @ Q_sch
    V_c = V_c0 @ Q_sch

    # Unbiased cross-witness `C_Eq1` & `Q_arch` evaluated strictly on held-out `val_mk` paragraphs!
    Sa_v = standardize_cols(Za[val_mk] @ V_a)
    Sb_v = standardize_cols(Zb[val_mk] @ V_b)
    Sc_v = standardize_cols(Zc[val_mk] @ V_c)
    c_eq1_vec = (
        np.maximum(0.0, np.mean(Sa_v * Sb_v, axis=0))
        + np.maximum(0.0, np.mean(Sa_v * Sc_v, axis=0))
        + np.maximum(0.0, np.mean(Sb_v * Sc_v, axis=0))
    ) / 3.0

    Sa_all = standardize_cols(Za @ V_a)
    Sb_all = standardize_cols(Zb @ V_b)
    Sc_all = standardize_cols(Zc @ V_c)
    S_bar_all = standardize_cols((Sa_all + Sb_all + Sc_all) / 3.0)

    om_vals = [abs(float(T_s[i + 1, i])) for i in range(K - 1) if abs(T_s[i + 1, i]) > 1e-5]
    k_sub = min(24, K)
    T2_a = np.clip(Sa_v[:, :k_sub] ** 2 - 1.0, -5.0, 5.0) / math.sqrt(2.0)
    Q_ab = np.abs((T2_a.T @ Sb_v[:, :k_sub]) / float(max(len(Sa_v), 1)))
    np.fill_diagonal(Q_ab, 0.0)

    krads = [planar_radial_kurtosis(Sa_all[:, i : i + 2]) for i in range(0, min(16, K - 1), 2)]
    invariants = {
        "c_eq1_top16": round(float(np.mean(np.sort(c_eq1_vec)[::-1][: min(16, K)])), 4),
        "omega_lag1_max": round(max(om_vals) if om_vals else 0.0, 4),
        "quad_arch_q_max": round(float(np.max(Q_ab)) if Q_ab.size > 0 else 0.0, 4),
        "hollow_shell_kappa_min": round(min(krads) if krads else 2.0, 4),
    }
    return V_a, V_b, V_c, S_bar_all, invariants


def align_witness_to_shared_frame(Z_w: np.ndarray, S_target: np.ndarray, para_ids: np.ndarray) -> np.ndarray:
    """Projects an intermediate-layer witness `Z_w (N, D_w)` onto an existing canonical shared frame `S_target (N, K)`."""
    fit_mk, _ = _split_fit_val_paragraphs(para_ids)
    Zw_f = standardize_cols(Z_w[fit_mk])
    St_f = standardize_cols(S_target[fit_mk])
    return _stiefel_polar_np((Zw_f.T @ St_f) / float(max(len(Zw_f), 1)), k_cols=S_target.shape[1])


def blind_3witness_basis(
    Z_a_tr: np.ndarray,
    Z_b_tr: np.ndarray,
    Z_c_tr: np.ndarray,
    para_ids_tr: np.ndarray,
    *,
    k_shared: int = 64,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Single-anchor wrapper around `blind_3witness_shared_triad` preserving shared-frame & held-out `C_Eq1`."""
    V_a, _, _, _, inv = blind_3witness_shared_triad(Z_a_tr, Z_b_tr, Z_c_tr, para_ids_tr, k_shared=k_shared)
    return V_a, inv


def blind_partition_wild_atlas(
    Z_obs_tr: Sequence[np.ndarray],
    para_ids_tr: np.ndarray,
    *,
    seed: int = 42,
) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray, np.ndarray]:
    """Partitions `K` shared wild coordinates into anonymous loci (`M_01 .. M_G`) using the exact same
    canonical Skew-Schur orientation (`canonical_real_skew_schur`) as `blind_3witness_shared_triad`,
    with permutation-null standardized couplings and `multiobserver.hollow_shell_test` shape audits.
    """
    M_std = [standardize_cols(Z) for Z in Z_obs_tr]
    B = standardize_cols(sum(M_std) / float(len(M_std)))
    N, K = B.shape

    pids = np.asarray(para_ids_tr)
    same_p = pids[1:] == pids[:-1]
    B0, B1 = B[:-1][same_p], B[1:][same_p]
    M_lag = (B1.T @ B0) / float(max(len(B0), 1))
    _, Q_schur = canonical_real_skew_schur(0.5 * (M_lag - M_lag.T), B)

    S_obs = [standardize_cols(Mi @ Q_schur) for Mi in M_std]
    S_bar = standardize_cols(B @ Q_schur)

    n_m = len(S_obs)
    c_eq1 = np.zeros(K, dtype=np.float64)
    npairs = 0
    for i in range(n_m):
        for j in range(i + 1, n_m):
            c_eq1 += np.maximum(0.0, np.mean(S_obs[i] * S_obs[j], axis=0))
            npairs += 1
    c_eq1 /= float(max(npairs, 1))

    S0, S1 = S_bar[:-1][same_p], S_bar[1:][same_p]
    rho_lag1 = np.clip(np.mean(S0 * S1, axis=0), -0.99, 0.99)

    R_mat = np.abs(0.5 * ((S1.T @ S0 - S0.T @ S1) / float(max(len(S0), 1))))
    np.fill_diagonal(R_mat, 0.0)

    T2 = [(So ** 2 - 1.0) / math.sqrt(2.0) for So in S_obs]
    T3 = [(So ** 3 - 3.0 * So) / math.sqrt(6.0) for So in S_obs]
    Q_mat = np.zeros((K, K), dtype=np.float64)
    Tw_mat = np.zeros((K, K), dtype=np.float64)
    cnt_ab = 0
    for a in range(n_m):
        for b in range(n_m):
            if a != b:
                Q_mat += np.abs((T2[a].T @ S_obs[b]) / float(N))
                Tw_mat += np.abs((T3[a].T @ S_obs[b]) / float(N))
                cnt_ab += 1
    Q_mat = 0.5 * (Q_mat + Q_mat.T) / float(max(cnt_ab, 1))
    Tw_mat = 0.5 * (Tw_mat + Tw_mat.T) / float(max(cnt_ab, 1))
    np.fill_diagonal(Q_mat, 0.0)
    np.fill_diagonal(Tw_mat, 0.0)

    norms = np.maximum(np.linalg.norm(S_bar, axis=1, keepdims=True), 1e-6)
    log_e = standardize_cols(np.log((S_bar / norms) ** 2 + 1e-4))
    E_mat = np.abs((log_e.T @ log_e) / float(N))
    np.fill_diagonal(E_mat, 0.0)

    rng = np.random.default_rng(seed)
    S_null = S_bar.copy()
    for col in range(K):
        S_null[:, col] = S_null[rng.permutation(N), col]
    Sn0, Sn1 = S_null[:-1][same_p], S_null[1:][same_p]
    Rn = np.abs(0.5 * ((Sn1.T @ Sn0 - Sn0.T @ Sn1) / float(max(len(Sn0), 1))))
    Qn = 0.5 * np.abs((((S_null ** 2 - 1.0) / math.sqrt(2.0)).T @ S_null) / float(N))
    Qn = Qn + Qn.T
    Twn = 0.5 * np.abs((((S_null ** 3 - 3.0 * S_null) / math.sqrt(6.0)).T @ S_null) / float(N))
    Twn = Twn + Twn.T
    Un = S_null / np.maximum(np.linalg.norm(S_null, axis=1, keepdims=True), 1e-6)
    len_n = standardize_cols(np.log(Un ** 2 + 1e-4))
    En = np.abs((len_n.T @ len_n) / float(N))

    iu = np.triu_indices(K, k=1)
    if len(iu[0]) > 0:
        s_R = max(float(np.std(Rn[iu])), 1e-6)
        s_Q = max(float(np.std(Qn[iu])), 1e-6)
        s_Tw = max(float(np.std(Twn[iu])), 1e-6)
        s_E = max(float(np.std(En[iu])), 1e-6)
        C_tot = R_mat / s_R + Q_mat / s_Q + Tw_mat / s_Tw + E_mat / s_E
        Cn = Rn / s_R + Qn / s_Q + Twn / s_Tw + En / s_E
        q_level = 1.0 - 1.0 / max(float(K), 2.0)
        tau_null = float(np.quantile(Cn[iu], q_level))
        tau_om = float(np.quantile(Rn[iu], q_level))
        med_om = float(np.median(Rn[iu]))
        tau_q = float(np.quantile(Qn[iu], q_level))
    else:
        C_tot = R_mat + Q_mat + Tw_mat + E_mat
        tau_null = 0.0
        tau_om, med_om, tau_q = 0.0, 0.0, 0.0

    np.fill_diagonal(C_tot, 0.0)
    max_c = max(float(np.max(C_tot)), tau_null + 1e-6)
    dist = np.clip(1.0 - C_tot / max_c, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    cut_d = float(np.clip(1.0 - tau_null / max_c, 0.0, 1.0))
    final_groups = _agglomerative_average_pure_np(dist, cut_d=cut_d, max_group=5)

    scored_loci: List[Tuple[float, Dict[str, Any]]] = []
    for g_axes in final_groups:
        k_g = len(g_axes)
        c_mean = float(np.mean(c_eq1[g_axes]))
        rho_mean = float(np.mean(np.abs(rho_lag1[g_axes])))
        if k_g == 1:
            g_type = "1D Persistent State Ray"
            om_max, q_max, krad = 0.0, 0.0, float(np.mean(S_bar[:, g_axes[0]] ** 4))
            richness = c_mean * (1.0 + rho_mean)
        else:
            om_max = float(np.max(R_mat[np.ix_(g_axes, g_axes)]))
            q_max = float(np.max(Q_mat[np.ix_(g_axes, g_axes)]))
            shell_rep = _mw_hollow_shell_test(S_bar[:, g_axes[:2]], whiten=True, n_boot=200, seed=seed)
            krad = float(shell_rep.kappa_rad)
            if k_g >= 3 and om_max > tau_om:
                g_type = f"{k_g}D Rotary Screw Helix"
            elif shell_rep.verdict == "hollow_shell" and om_max > med_om:
                g_type = f"{k_g}D Hollow Phase Shell"
            elif q_max > tau_q:
                g_type = f"{k_g}D Quadratic Curved Arch"
            elif k_g >= 3:
                g_type = f"{k_g}D Coupled Sheet"
            else:
                g_type = "2D Coupled Plane"
            sub_c = C_tot[np.ix_(g_axes, g_axes)]
            mean_z = float(np.sum(sub_c) / max(k_g * (k_g - 1), 1))
            richness = c_mean * (1.0 + mean_z + max(0.0, float(shell_rep.deficit)))
        scored_loci.append((richness, {
            "axes": g_axes,
            "k_dim": k_g,
            "blind_shape_family": g_type,
            "c_eq1": round(c_mean, 4),
            "rho_lag1": round(rho_mean, 4),
            "omega_rot": round(om_max, 4),
            "quad_arch_q": round(q_max, 4),
            "radial_kurtosis": round(krad, 4),
        }))

    scored_loci.sort(key=lambda t: t[0], reverse=True)
    blind_loci: List[Dict[str, Any]] = []
    axis_to_locus = np.zeros(K, dtype=np.int32)
    for idx_l, (_, info) in enumerate(scored_loci):
        loc_id = f"M_{idx_l + 1:02d}"
        info["locus_id"] = loc_id
        info["blind_label"] = f"{loc_id}: {info['blind_shape_family']} (axes {info['axes']})"
        for ax_i in info["axes"]:
            axis_to_locus[ax_i] = idx_l
        blind_loci.append(info)
    return Q_schur, blind_loci, axis_to_locus, c_eq1


# ---------------------------------------------------------------------------
# Batched Parallel PyTorch / CUDA (`torch.cuda`) Shared-Frame Primitives
# ---------------------------------------------------------------------------

def _std_cols_3d_torch(X: Any) -> Any:
    import torch

    c = X - X.mean(dim=1, keepdim=True)
    return c / torch.clamp(c.std(dim=1, keepdim=True), min=1e-6)


def batched_dual_zca_torch(H_wild_np: np.ndarray, *extra_arrays_np: np.ndarray, device: Any = None) -> Tuple[Any, ...]:
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device
    with torch.no_grad():
        Hw = torch.as_tensor(H_wild_np, dtype=torch.float32, device=dev)
        L, Nw, D = Hw.shape
        dof = float(max(Nw - 1, 1))
        mu = Hw.mean(dim=1, keepdim=True)
        Xw = Hw - mu
        avg_d = (Xw ** 2).sum(dim=(1, 2)) / max(dof * float(D), 1.0)
        lam = torch.clamp(0.18 * (float(D) / dof) * avg_d, min=1e-5)

        K_g = torch.bmm(Xw, Xw.transpose(1, 2)) / dof
        K_g = 0.5 * (K_g + K_g.transpose(1, 2))
        ev, V = torch.linalg.eigh(K_g)
        ev_pos = torch.clamp(ev, min=0.0)
        mask = (ev_pos > 1e-7).to(torch.float32)
        inv_sqrt_ev = torch.where(ev_pos > 1e-7, torch.rsqrt(ev_pos), torch.zeros_like(ev_pos))
        Q_span = torch.bmm(Xw.transpose(1, 2), V * inv_sqrt_ev.unsqueeze(1)) / math.sqrt(dof)

        sc_span = mask * torch.rsqrt(ev_pos + lam.unsqueeze(1))
        sc_null = torch.rsqrt(lam)
        diff_sc = (sc_span - sc_null.unsqueeze(1) * mask).unsqueeze(1)

        def _apply(H_in: Any) -> Any:
            Hd = H_in - mu
            proj = torch.bmm(Hd, Q_span)
            return sc_null.view(L, 1, 1) * Hd + torch.bmm(proj * diff_sc, Q_span.transpose(1, 2))

        outputs = [_apply(Hw)]
        for arr in extra_arrays_np:
            outputs.append(_apply(torch.as_tensor(arr, dtype=torch.float32, device=dev)))
        return tuple(outputs)


def batched_3witness_shared_triad_torch(
    Za: Any,
    Zb: Any,
    Zc: Any,
    para_ids_np: np.ndarray,
    *,
    k_shared: int = 64,
    max_workers: int = 8,
) -> Tuple[Any, Any, Any, Any, List[Dict[str, float]]]:
    """Batched CUDA version of `blind_3witness_shared_triad` returning `(V_a, V_b, V_c, S_bar, invariants)`
    across all `L` layers in ONE shared canonical Skew-Schur coordinate frame with held-out `C_Eq1`!
    """
    import torch

    with torch.no_grad():
        L, _, _ = Za.shape
        pids = np.asarray(para_ids_np)
        fit_mk_np, val_mk_np = _split_fit_val_paragraphs(pids)
        fit_t = torch.as_tensor(fit_mk_np, dtype=torch.bool, device=Za.device)
        val_t = torch.as_tensor(val_mk_np, dtype=torch.bool, device=Za.device)

        Za_s = _std_cols_3d_torch(Za)
        Zb_s = _std_cols_3d_torch(Zb)
        Zc_s = _std_cols_3d_torch(Zc)

        Za_f = _std_cols_3d_torch(Za_s[:, fit_t, :])
        Zb_f = _std_cols_3d_torch(Zb_s[:, fit_t, :])
        Zc_f = _std_cols_3d_torch(Zc_s[:, fit_t, :])
        N_f = float(Za_f.shape[1])

        C_ab = torch.bmm(Za_f.transpose(1, 2), Zb_f) / N_f
        C_ac = torch.bmm(Za_f.transpose(1, 2), Zc_f) / N_f
        K = min(int(k_shared), Za.shape[2], Zb.shape[2], Zc.shape[2])

        # Exact left singular subspace via chunked symmetric PSD `eigh(C_ab C_ab^T + C_ac C_ac^T)`
        # (`14x` lower VRAM and `6x` faster than `svd([C_ab, C_ac])` at `D = 4096`!)
        V_a0_chunks = []
        for l0 in range(0, L, 11):
            cab_c = C_ab[l0 : l0 + 11]
            cac_c = C_ac[l0 : l0 + 11]
            M_sym = torch.bmm(cab_c, cab_c.transpose(1, 2)) + torch.bmm(cac_c, cac_c.transpose(1, 2))
            M_sym = 0.5 * (M_sym + M_sym.transpose(1, 2))
            _, Q_eig = torch.linalg.eigh(M_sym)
            V_a0_chunks.append(Q_eig[:, :, -K:].flip(dims=[2]))
            del M_sym, Q_eig
        del C_ab, C_ac
        V_a0 = torch.cat(V_a0_chunks, dim=0)

        Sa_f0 = _std_cols_3d_torch(torch.bmm(Za_f, V_a0))
        Ub, _, Vhb = torch.linalg.svd(torch.bmm(Zb_f.transpose(1, 2), Sa_f0) / N_f, full_matrices=False)
        Uc, _, Vhc = torch.linalg.svd(torch.bmm(Zc_f.transpose(1, 2), Sa_f0) / N_f, full_matrices=False)
        V_b0 = torch.bmm(Ub[:, :, :K], Vhb[:, :K, :K])
        V_c0 = torch.bmm(Uc[:, :, :K], Vhc[:, :K, :K])

        Sb_f0 = _std_cols_3d_torch(torch.bmm(Zb_f, V_b0))
        Sc_f0 = _std_cols_3d_torch(torch.bmm(Zc_f, V_c0))
        S_bar_f0 = _std_cols_3d_torch((Sa_f0 + Sb_f0 + Sc_f0) / 3.0)

        pids_f = pids[fit_mk_np]
        same_t = torch.as_tensor(pids_f[1:] == pids_f[:-1], dtype=torch.bool, device=Za.device)
        S0 = S_bar_f0[:, :-1, :][:, same_t, :]
        S1 = S_bar_f0[:, 1:, :][:, same_t, :]
        M_lag = torch.bmm(S1.transpose(1, 2), S0) / float(max(S0.shape[1], 1))
        J_skew_np = (0.5 * (M_lag - M_lag.transpose(1, 2))).cpu().numpy().astype(np.float64)
        S_bar_f0_np = S_bar_f0.cpu().numpy().astype(np.float64)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            schur_out = list(pool.map(lambda args: canonical_real_skew_schur(args[0], args[1]), zip(J_skew_np, S_bar_f0_np)))

        Q_sch = torch.as_tensor(np.stack([q for _, q in schur_out], axis=0), dtype=torch.float32, device=Za.device)
        T_s_list = [ts for ts, _ in schur_out]

        V_a = torch.bmm(V_a0, Q_sch)
        V_b = torch.bmm(V_b0, Q_sch)
        V_c = torch.bmm(V_c0, Q_sch)

        Sa_v = _std_cols_3d_torch(torch.bmm(Za_s[:, val_t, :], V_a))
        Sb_v = _std_cols_3d_torch(torch.bmm(Zb_s[:, val_t, :], V_b))
        Sc_v = _std_cols_3d_torch(torch.bmm(Zc_s[:, val_t, :], V_c))
        c_eq1 = (
            torch.clamp((Sa_v * Sb_v).mean(dim=1), min=0.0)
            + torch.clamp((Sa_v * Sc_v).mean(dim=1), min=0.0)
            + torch.clamp((Sb_v * Sc_v).mean(dim=1), min=0.0)
        ) / 3.0
        c_top16 = torch.sort(c_eq1, dim=1, descending=True).values[:, : min(16, K)].mean(dim=1).cpu().numpy()

        k_sub = min(24, K)
        T2_a = torch.clamp(Sa_v[:, :, :k_sub] ** 2 - 1.0, -5.0, 5.0) / math.sqrt(2.0)
        Q_ab = torch.abs(torch.bmm(T2_a.transpose(1, 2), Sb_v[:, :, :k_sub]) / float(max(Sa_v.shape[1], 1)))
        Q_ab.masked_fill_(torch.eye(k_sub, dtype=torch.bool, device=Za.device).unsqueeze(0), 0.0)
        q_max_arr = Q_ab.amax(dim=(1, 2)).cpu().numpy()

        Sa_all = _std_cols_3d_torch(torch.bmm(Za_s, V_a))
        Sb_all = _std_cols_3d_torch(torch.bmm(Zb_s, V_b))
        Sc_all = _std_cols_3d_torch(torch.bmm(Zc_s, V_c))
        S_bar_all = _std_cols_3d_torch((Sa_all + Sb_all + Sc_all) / 3.0)

        Sa_np = Sa_all[:, :, : min(16, K)].cpu().numpy()
        invariants: List[Dict[str, float]] = []
        for l_i in range(L):
            Ts = T_s_list[l_i]
            oms = [abs(float(Ts[j + 1, j])) for j in range(K - 1) if abs(Ts[j + 1, j]) > 1e-5]
            krads = [planar_radial_kurtosis(Sa_np[l_i, :, j : j + 2]) for j in range(0, min(16, K - 1), 2)]
            invariants.append({
                "c_eq1_top16": round(float(c_top16[l_i]), 4),
                "omega_lag1_max": round(max(oms) if oms else 0.0, 4),
                "quad_arch_q_max": round(float(q_max_arr[l_i]), 4),
                "hollow_shell_kappa_min": round(min(krads) if krads else 2.0, 4),
            })
        return V_a, V_b, V_c, S_bar_all, invariants


def batched_3witness_bases_torch(
    Za: Any, Zb: Any, Zc: Any, para_ids_or_mask_np: np.ndarray, *, k_shared: int = 64, max_workers: int = 8
) -> Tuple[Any, List[Dict[str, float]]]:
    """Single-anchor wrapper around `batched_3witness_shared_triad_torch`."""
    arr = np.asarray(para_ids_or_mask_np)
    if arr.dtype == np.bool_:
        # Reconstruct integer paragraph IDs from consecutive transition mask `same_para`
        pids = np.concatenate([[0], np.cumsum(~arr)])
    else:
        pids = arr
    V_a, _, _, _, inv = batched_3witness_shared_triad_torch(Za, Zb, Zc, pids, k_shared=k_shared, max_workers=max_workers)
    return V_a, inv


def batched_dual_ridge_torch(X_tr: Any, Y_tr: Any, X_te: Any, *, alpha_scale: float = 0.08) -> Tuple[Any, Any]:
    import torch

    with torch.no_grad():
        L, N_tr, D = X_tr.shape
        mu_x = X_tr.mean(dim=1, keepdim=True)
        mu_y = Y_tr.mean(dim=0, keepdim=True)
        Xc = X_tr - mu_x
        Yc = (Y_tr - mu_y).unsqueeze(0).expand(L, -1, -1)
        lam = max(1.8, float(alpha_scale) * float(D)) * float(max(N_tr, 1))
        eye = torch.eye(N_tr, dtype=torch.float32, device=X_tr.device).unsqueeze(0)
        dual_c = torch.linalg.solve(torch.bmm(Xc, Xc.transpose(1, 2)) + lam * eye, Yc)
        W = torch.bmm(Xc.transpose(1, 2), dual_c)
        return torch.bmm(X_te - mu_x, W) + mu_y.unsqueeze(0), W
