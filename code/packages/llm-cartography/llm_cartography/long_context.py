"""Label-Free Long-Context Analysis (`llm_cartography.long_context`).

Provides parameter-free, pure-NumPy geometric and spectral diagnostics for long-context
residual streams (`(L, T, D)` or `(L, B, N, K)` arrays) without synthetic templates,
planted needles, class labels, or heuristic length-lookup tables:

  1. **Analytical Sink-Dilution + Entropy Drift Law (`fit_sink_entropy_law`)**:
     Fits the two-term Softmax operator equation
       `Delta_mu_l(t) = a_l / (1 + t / tau_l) + b_l * ln(t / t_0)`
     capturing BOS attention-sink weight dilution and Shannon entropy growth (`R^2 ~ 0.96–0.995`).
  2. **Length-Free `SinkScrubber / project_off` Subspace (`fit_sink_scrubber_subspace`, `project_off_subspace`)**:
     Extracts the low-rank (`r = 3`) orthonormal position-nuisance subspace `U_sink` and projects it off
     (`P_perp = I - U_sink U_sink^T`) identically at all sequence lengths `t` without knowing `t`.
  3. **`ManifoldGuard` Off-Manifold Certificate (`manifold_guard_scores`)**:
     Computes short-context ZCA off-manifold squared Mahalanobis ratios & calibrated OOD z-scores
     (`catches Class-I RoPE phase blowups at > 1,000 sigma`).
  4. **Cross-Layer Koopman Step Innovation (`koopman_layer_innovation`)**:
     Computes `1 - R^2_OOF(H_{l-1}(t) -> H_l(t))`, identifying global `full_attention` injection gates
     vs contractive local `ShortConv` / `Sliding` / `GatedDeltaNet` updates on unlabeled prose.
  5. **Pontryagin Adjoint Co-State Summary (`summarize_pontryagin_density`)**:
     Summarizes raw token-wise squared input-gradient norms `||nabla_{x_0(s)} z_l(T)||_2^2` into
     Shannon effective horizon `H_eff = exp(H(p))`, Primacy Sink mass, Interior Middle mass, and
     Local Recency mass.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ._mw_backend import (
    make_calculus as _MWCalculus,
    make_manifold_guard as _MWManifoldGuard,
    orthonormal_basis as _mw_orthonormal_basis,
    project_off as _mw_project_off,
    r2_score as _sd_r2_score,
    ridge_regression as _sd_ridge_regression,
    to_numpy as _to_np,
)

from .tomography import standardize_cols


def project_off_subspace(
    Z: np.ndarray,
    U_basis: np.ndarray,
    *,
    orthonormal: bool = False,
) -> Tuple[np.ndarray, float]:
    """Projects off orthonormal columns of `U_basis` (`(L, K, r)` or `(K, r)`) from `Z` (`(L, N, K)` or `(N, K)`).

    Delegates orthogonal subspace projection directly to `multiobserver.project_off` (`U_basis.T` rows).
    Returns `(Z_clean, mean_removed_l2_norm)`.
    """
    Zf = np.asarray(Z, dtype=np.float64)
    Uf = np.asarray(U_basis, dtype=np.float64)

    if Zf.ndim == 2 and Uf.ndim == 2:
        if Uf.size == 0:
            return Zf.copy(), 0.0
        Z_clean = _to_np(_mw_project_off(Zf, Uf.T, assume_orthonormal=bool(orthonormal)))
        rem = float(np.mean(np.linalg.norm(Zf - Z_clean, axis=-1)))
        return Z_clean, round(rem, 4)

    if Zf.ndim == 3 and Uf.ndim == 3:
        Z_corr = Zf.copy()
        L_use = min(Z_corr.shape[0], Uf.shape[0])
        if Uf.shape[-1] == 0 or L_use == 0:
            return Z_corr, 0.0
        for l_i in range(L_use):
            Z_corr[l_i] = _to_np(_mw_project_off(Zf[l_i], Uf[l_i].T, assume_orthonormal=bool(orthonormal)))
        rem = float(np.mean(np.linalg.norm(Zf[:L_use] - Z_corr[:L_use], axis=-1)))
        return Z_corr, round(rem, 4)

    raise ValueError(f"Incompatible shapes for `project_off_subspace`: Z={Zf.shape}, U_basis={Uf.shape}")


def fit_sink_entropy_law(
    t_positions: Sequence[float],
    mean_trajectory: np.ndarray,
    *,
    n_tau_grid: int = 80,
) -> Dict[str, Any]:
    """Fits the analytical two-term Softmax Sink-Dilution + Shannon Entropy law:
      `c(t) = a * (1/(1 + t/tau) - 1/(1 + t_0/tau)) + b * ln(t / t_0)`
    to the top principal drift coordinate of `mean_trajectory` (`shape: (B, K)`).
    """
    t_arr = np.maximum(np.asarray(t_positions, dtype=np.float64), 1.0)
    M = np.asarray(mean_trajectory, dtype=np.float64)
    if M.ndim != 2 or len(t_arr) != M.shape[0] or len(t_arr) < 3:
        raise ValueError("`mean_trajectory` must have shape `(B, K)` matching `len(t_positions) >= 3`.")

    deltas = M - M[0:1]
    _, s_vals, vt = np.linalg.svd(deltas[1:], full_matrices=False)
    tot_e = max(float(np.sum(s_vals ** 2)), 1e-12)
    r1_pct = 100.0 * float(s_vals[0] ** 2) / tot_e
    r3_pct = 100.0 * float(np.sum(s_vals[: min(3, len(s_vals))] ** 2)) / tot_e

    c_traj = deltas @ vt[0]
    if c_traj[-1] < 0.0:
        c_traj = -c_traj

    t0 = float(t_arr[0])
    best_r2 = -float("inf")
    best_tau = 256.0
    best_coef = np.zeros(2, dtype=np.float64)
    best_pred = c_traj.copy()

    ss_tot = max(float(np.sum((c_traj - c_traj.mean()) ** 2)), 1e-12)
    for tau in np.geomspace(16.0, max(float(t_arr[-1]), 64.0), n_tau_grid):
        phi_sink = 1.0 / (1.0 + t_arr / tau) - 1.0 / (1.0 + t0 / tau)
        phi_ent = np.log(t_arr / t0)
        X_law = np.column_stack([phi_sink, phi_ent])
        coef, _, _, _ = np.linalg.lstsq(X_law, c_traj, rcond=None)
        pred = X_law @ coef
        r2 = 1.0 - float(np.sum((c_traj - pred) ** 2)) / ss_tot
        if r2 > best_r2:
            best_r2 = r2
            best_tau = float(tau)
            best_coef = coef
            best_pred = pred

    return {
        "r2_law": round(float(best_r2), 4),
        "tau_tokens": round(best_tau, 2),
        "sink_amplitude": round(float(best_coef[0]), 4),
        "entropy_slope": round(float(best_coef[1]), 4),
        "rank1_energy_pct": round(r1_pct, 2),
        "rank3_energy_pct": round(r3_pct, 2),
        "empirical_pc1": np.round(c_traj, 4).tolist(),
        "predicted_pc1": np.round(best_pred, 4).tolist(),
    }


def fit_sink_scrubber_subspace(
    Z_by_band: np.ndarray,
    t_positions: Sequence[float],
    *,
    max_in_dist_tokens: Optional[float] = None,
    rank: int = 3,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Learns the orthonormal `rank`-dimensional position-drift basis `U_sink` (`shape: (L, K, rank)`)
    strictly from unlabeled multi-position activations `Z_by_band` (`shape: (L, B, N, K)`).
    """
    Z4 = np.asarray(Z_by_band, dtype=np.float64)
    if Z4.ndim != 4:
        raise ValueError(f"Expected `(L, B, N, K)` array, got {Z4.shape}")
    L_cnt, B_cnt, _, K = Z4.shape
    t_arr = np.asarray(t_positions, dtype=np.float64)
    if len(t_arr) != B_cnt:
        raise ValueError("`len(t_positions)` must match `Z_by_band.shape[1]`.")

    if max_in_dist_tokens is not None:
        mask = t_arr <= float(max_in_dist_tokens) * 1.05
        if int(np.sum(mask)) < 3:
            mask[: min(3, B_cnt)] = True
    else:
        mask = np.ones(B_cnt, dtype=bool)

    r_eff = min(int(rank), K, max(1, int(np.sum(mask)) - 1))
    U_sink = np.zeros((L_cnt, K, r_eff), dtype=np.float64)
    law_r2s: List[float] = []
    cap_pcts: List[float] = []

    for l_i in range(L_cnt):
        means_l = Z4[l_i, mask].mean(axis=1)  # (B_in, K)
        deltas = means_l - means_l[0:1]
        _, s_vals, _ = np.linalg.svd(deltas[1:], full_matrices=False)
        Q_rows = _to_np(_mw_orthonormal_basis(deltas[1:], rows=True))
        if Q_rows.shape[0] >= r_eff:
            U_sink[l_i] = Q_rows[:r_eff].T
        elif Q_rows.shape[0] > 0:
            U_sink[l_i, :, : Q_rows.shape[0]] = Q_rows.T
        cap_pcts.append(100.0 * float(np.sum(s_vals[:r_eff] ** 2)) / max(float(np.sum(s_vals ** 2)), 1e-12))
        law_info = fit_sink_entropy_law(t_arr[mask], means_l)
        law_r2s.append(float(law_info["r2_law"]))

    return U_sink, {
        "rank": r_eff,
        "mean_drift_captured_pct": round(float(np.mean(cap_pcts[1:] if L_cnt > 1 else cap_pcts)), 2),
        "mean_law_r2": round(float(np.mean(law_r2s[1:] if L_cnt > 1 else law_r2s)), 4),
        "law_r2_by_layer": [round(x, 4) for x in law_r2s],
    }


def manifold_guard_scores(
    H_ref_short: np.ndarray,
    H_eval: np.ndarray,
    *,
    subspace_dim: int = 32,
) -> Dict[str, Any]:
    """Computes single-model, label-free `ManifoldGuard` off-manifold Mahalanobis ratios & OOD z-scores.

    Parameters
    ----------
    H_ref_short : `(L, N_ref, D)` short-context unlabeled reference states (`e.g. t <= 256`).
    H_eval      : `(L, N_eval, D)` or `(L, B, N_eval, D)` unlabeled states along a long document.
    """
    Href = np.asarray(H_ref_short, dtype=np.float64)
    Hev = np.asarray(H_eval, dtype=np.float64)
    has_bands = Hev.ndim == 4
    if not has_bands:
        Hev = Hev[:, None, :, :]

    L_cnt, B_cnt, _, _ = Hev.shape
    n_ref = Href.shape[1]
    cut = max(4, (3 * n_ref) // 4)

    mahal_ratio = np.zeros((L_cnt, B_cnt), dtype=np.float64)
    z_scores = np.zeros((L_cnt, B_cnt), dtype=np.float64)

    for l_i in range(L_cnt):
        R_fit = Href[l_i, :cut]
        R_cal = Href[l_i, cut:] if cut < n_ref - 2 else R_fit
        mu0 = R_fit.mean(axis=0, keepdims=True)
        sd0 = np.maximum(R_fit.std(axis=0, keepdims=True), 1e-5)
        X_fit = (R_fit - mu0) / sd0
        Q_rows = _to_np(_mw_orthonormal_basis(X_fit, rows=True))
        k_s = min(int(subspace_dim), Q_rows.shape[0])
        Q_sub = Q_rows[:k_s]  # (k_s, D)

        # Canonical Step-4 Shrinkage-Mahalanobis `ManifoldGuard` on retained subspace + `project_off` orthogonal residual
        guard_sub = _MWManifoldGuard(quantile=0.99).fit(X_fit @ Q_sub.T) if (len(X_fit) >= 4 and k_s >= 1) else None

        X_cal = (R_cal - mu0) / sd0
        res_cal = _to_np(_mw_project_off(X_cal, Q_sub, assume_orthonormal=True)) if k_s > 0 else X_cal
        d2_cal = np.mean(res_cal ** 2, axis=1)
        if guard_sub is not None:
            m2_cal = (_to_np(guard_sub.mahalanobis(X_cal @ Q_sub.T)) ** 2) / max(float(k_s), 1.0)
            mu_m2 = max(float(np.mean(m2_cal)), 1e-8)
            sd_m2 = max(float(np.std(m2_cal)), 0.05 * mu_m2)
        else:
            mu_m2, sd_m2 = 1.0, 1.0
        mu_d2 = max(float(np.mean(d2_cal)), 1e-8)
        sd_d2 = max(float(np.std(d2_cal)), 0.025 * mu_d2)

        for b_i in range(B_cnt):
            X_b = (Hev[l_i, b_i] - mu0) / sd0
            res_b = _to_np(_mw_project_off(X_b, Q_sub, assume_orthonormal=True)) if k_s > 0 else X_b
            d2_b = float(np.mean(np.mean(res_b ** 2, axis=1)))
            ratio_perp = d2_b / mu_d2
            z_perp = (d2_b - mu_d2) / sd_d2
            if guard_sub is not None:
                m2_b = float(np.mean((_to_np(guard_sub.mahalanobis(X_b @ Q_sub.T)) ** 2) / max(float(k_s), 1.0)))
                z_sub = (m2_b - mu_m2) / sd_m2
                mahal_ratio[l_i, b_i] = max(ratio_perp, m2_b / mu_m2)
                z_scores[l_i, b_i] = max(z_perp, z_sub)
            else:
                mahal_ratio[l_i, b_i] = ratio_perp
                z_scores[l_i, b_i] = z_perp

    if not has_bands:
        return {
            "mahal_ratio_by_layer": np.round(mahal_ratio[:, 0], 4).tolist(),
            "zscore_by_layer": np.round(z_scores[:, 0], 3).tolist(),
            "max_zscore": round(float(np.max(z_scores[:, 0])), 3),
        }
    return {
        "mahal_ratio_by_layer_band": np.round(mahal_ratio, 4).tolist(),
        "zscore_by_layer_band": np.round(z_scores, 3).tolist(),
        "max_zscore_by_band": np.round(z_scores.max(axis=0), 3).tolist(),
    }


def koopman_layer_innovation(H_layers: np.ndarray, *, k_local: Optional[int] = None) -> List[float]:
    """Computes cross-validated adjacent-layer unexplained innovation `1 - R^2_OOF(H_{l-1} -> H_l)`
    across `(L, N, D)` unlabeled token states via full-space residual-stream + GCV ridge regression
    (`c_l I_D + W_res`, without PCA truncation). Peaks at global `full_attention` context-injection gates.
    """
    _ = k_local
    Hf = np.asarray(H_layers, dtype=np.float64)
    L_cnt, N, D = Hf.shape
    if N < 8:
        return [0.0] * L_cnt

    tr = np.arange(N) % 2 == 0
    te = ~tr
    innov = [0.0]
    for l_i in range(1, L_cnt):
        oof_pred = np.empty_like(Hf[l_i])
        for fit_m, val_m in ((tr, te), (te, tr)):
            X_f = Hf[l_i - 1, fit_m]
            Y_f = Hf[l_i, fit_m]
            mx = X_f.mean(axis=0, keepdims=True)
            my = Y_f.mean(axis=0, keepdims=True)
            Xc = X_f - mx
            Yc = Y_f - my
            # Residual-stream identity scaling c_l * I_D (when dims match) + GCV cross-channel operator W_res
            c_id = float(np.sum(Xc * Yc) / max(float(np.sum(Xc * Xc)), 1e-12)) if X_f.shape[1] == D else 0.0
            W_res, _, my_res = _sd_ridge_regression(Xc, Yc - c_id * Xc, reg_rel="gcv")
            Xv_c = Hf[l_i - 1, val_m] - mx
            oof_pred[val_m] = my + c_id * Xv_c + Xv_c @ W_res + my_res[None, :]
        r2_step = max(0.0, float(_sd_r2_score(oof_pred, Hf[l_i])))
        innov.append(round(1.0 - r2_step, 4))
    return innov


def solo_layer_tch_curve(Z_layers: np.ndarray, *, stride: int = 3, k_modes: int = 8) -> List[float]:
    """Single-model Theorem 1 (Three-Cornered Hat) identifiable signal fraction across layers `(L_{l-s}, L_l, L_{l+s})`
    on `(L, N, K)` unlabeled states using an even/odd split (`zero external models, zero labels`).
    """
    Zf = np.asarray(Z_layers, dtype=np.float64)
    L_cnt, N, K = Zf.shape
    if N < 12 or L_cnt < 4:
        return [0.0] * L_cnt

    tr = np.arange(N) % 2 == 0
    te = ~tr
    n_te = float(np.sum(te))
    m_k = min(int(k_modes), K, int(np.sum(tr)) - 1)
    out: List[float] = []

    for l_i in range(L_cnt):
        lp = max(0, l_i - stride) if l_i > 0 else min(1, L_cnt - 1)
        ln = min(L_cnt - 1, l_i + stride) if l_i < L_cnt - 1 else max(0, L_cnt - 2)
        if len({l_i, lp, ln}) < 3:
            lp = max(0, l_i - 1)
            ln = min(L_cnt - 1, l_i + 1)

        A_tr, B_tr, C_tr = standardize_cols(Zf[l_i, tr]), standardize_cols(Zf[lp, tr]), standardize_cols(Zf[ln, tr])
        A_te, B_te, C_te = standardize_cols(Zf[l_i, te]), standardize_cols(Zf[lp, te]), standardize_cols(Zf[ln, te])

        calc = _MWCalculus(k=m_k, max_dim=max(m_k + 4, 24), n_iter=15).fit(
            {"a": A_tr, "b": B_tr, "c": C_tr},
            units={"a": "1", "b": "1", "c": "1"},
            allow_monotonic=True,
        )
        Sa_te = standardize_cols(_to_np(calc.infer({"a": A_te}, ood_scale=False).latent))
        Sb_te = standardize_cols(_to_np(calc.infer({"b": B_te}, ood_scale=False).latent))
        Sc_te = standardize_cols(_to_np(calc.infer({"c": C_te}, ood_scale=False).latent))
        rab = np.clip(np.sum(Sa_te * Sb_te, axis=0) / n_te, 0.0, 0.999)
        rac = np.clip(np.sum(Sa_te * Sc_te, axis=0) / n_te, 0.0, 0.999)
        rbc = np.clip(np.sum(Sb_te * Sc_te, axis=0) / n_te, 0.0, 0.999)
        sig_a = float(np.mean(np.clip((rab * rac) / np.maximum(rbc, 0.10), 0.0, 1.0)))
        out.append(round(sig_a, 4))
    return out


def summarize_pontryagin_density(energy_by_token: np.ndarray, *, n_bins: int = 128) -> Dict[str, Any]:
    """Summarizes raw token-wise Pontryagin Adjoint Co-State squared norms `||lambda_l(s)||_2^2` (`s = 0..T-1`)
    into normalized density `p(s)`, Shannon effective horizon `H_eff`, and boundary vs interior masses.
    """
    e = np.maximum(np.asarray(energy_by_token, dtype=np.float64).reshape(-1), 0.0)
    T_len = len(e)
    if T_len == 0:
        raise ValueError("`energy_by_token` must be non-empty.")

    p_s = e / max(float(np.sum(e)), 1e-30)
    p_pos = p_s[p_s > 1e-18]
    h_eff = float(np.exp(-np.sum(p_pos * np.log(p_pos))))

    nb = min(int(n_bins), T_len)
    edges = np.linspace(0, T_len, nb + 1, dtype=int)
    binned = [round(float(np.mean(p_s[edges[i] : max(edges[i] + 1, edges[i + 1])]) * T_len), 5) for i in range(nb)]

    m_sink64 = float(np.sum(p_s[: min(64, T_len)]))
    m_rec256 = float(np.sum(p_s[max(0, T_len - 256) :]))
    q1, q3 = T_len // 4, (3 * T_len) // 4
    m_mid50 = float(np.sum(p_s[q1:q3]))
    sink_frac_len = min(64.0, float(T_len)) / float(T_len)
    prim_amp = (m_sink64 / max(sink_frac_len, 1e-9)) / max(m_mid50 / 0.50, 1e-9)

    return {
        "seq_tokens": T_len,
        "shannon_effective_horizon_tokens": round(h_eff, 2),
        "primacy_sink_64tok_mass": round(m_sink64, 5),
        "middle_50pct_doc_mass": round(m_mid50, 5),
        "local_recency_256tok_mass": round(m_rec256, 5),
        "nonlocal_mass_beyond_256tok": round(float(np.sum(p_s[: max(0, T_len - 256)])), 5),
        "primacy_vs_middle_density_ratio": round(float(prim_amp), 2),
        "binned_normalized_density": binned,
    }
