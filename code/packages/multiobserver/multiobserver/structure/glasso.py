"""Pure-NumPy Graphical Lasso, Foygel-Drton (2010) EBIC, partial correlations, and `norm_ppf`."""

from __future__ import annotations

import math

import numpy as np

from ..units import is_torch_tensor


def _as_f64_numpy(x: object) -> np.ndarray:
    if is_torch_tensor(x):
        return np.asarray(x.detach().cpu().numpy(), dtype=np.float64)  # type: ignore[attr-defined]
    return np.asarray(x, dtype=np.float64)


def norm_ppf(p: float) -> float:
    """Exact IEEE-754 double-precision inverse standard normal CDF `Phi^{-1}(p)` via `math.erfc`."""
    p_val = float(p)
    if not math.isfinite(p_val) or not (0.0 < p_val < 1.0):
        raise ValueError(f"Probability `p` must be in (0, 1), got {p!r}.")
    if p_val == 0.5:
        return 0.0
    q = p_val if p_val < 0.5 else (1.0 - p_val)
    t = math.sqrt(-2.0 * math.log(q))
    z = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (
        1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t
    )
    if p_val < 0.5:
        z = -z
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(4):
        if p_val <= 0.5:
            err = 0.5 * math.erfc(-z * inv_sqrt2) - p_val
        else:
            err = q - 0.5 * math.erfc(z * inv_sqrt2)
        pdf = max(1e-300, inv_sqrt2pi * math.exp(-0.5 * z * z))
        z -= err / pdf
    return float(z)


def _soft_threshold(val: float, alpha: float) -> float:
    if val > alpha:
        return val - alpha
    if val < -alpha:
        return val + alpha
    return 0.0


def graphical_lasso_corr(
    corr_mat: np.ndarray,
    alpha: float,
    *,
    max_iter: int = 120,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Friedman-Hastie-Tibshirani (2008) Graphical Lasso on a correlation matrix."""
    c_in = _as_f64_numpy(corr_mat)
    if c_in.ndim != 2 or c_in.shape[0] != c_in.shape[1]:
        raise ValueError(f"`corr_mat` must be a square 2D matrix, got shape {c_in.shape}.")
    p = int(c_in.shape[0])
    if p == 0:
        return np.empty((0, 0), dtype=np.float64), np.empty((0, 0), dtype=np.float64)

    s_mat = 0.5 * (c_in + c_in.T)
    vals, vecs = np.linalg.eigh(s_mat)
    s_pd = (vecs * np.maximum(vals, 1e-6)[None, :]) @ vecs.T
    d_inv = 1.0 / np.sqrt(np.maximum(1e-12, np.diag(s_pd)))
    s_std = s_pd * (d_inv[:, None] * d_inv[None, :])
    np.fill_diagonal(s_std, 1.0 + 1e-6)

    alpha_f = float(alpha)
    if p == 1:
        return s_std.copy(), 1.0 / s_std
    if alpha_f <= 0.0:
        return s_std.copy(), np.linalg.inv(s_std)
    if p == 2:
        w01 = _soft_threshold(float(s_std[0, 1]), alpha_f)
        w = np.array([[s_std[0, 0], w01], [w01, s_std[1, 1]]], dtype=np.float64)
        return w, np.linalg.inv(w)

    w = s_std.copy()
    betas = np.zeros((p, p), dtype=np.float64)
    idx_cache = [np.array([i for i in range(p) if i != j], dtype=np.int64) for j in range(p)]

    for _ in range(int(max_iter)):
        max_dw = 0.0
        for j in range(p):
            idx = idx_cache[j]
            w11 = w[np.ix_(idx, idx)]
            s12 = s_std[idx, j]
            beta = betas[idx, j].copy()

            for _inner in range(40):
                max_db = 0.0
                for a in range(p - 1):
                    r_a = float(s12[a]) - float(w11[a, :] @ beta - w11[a, a] * beta[a])
                    b_new = _soft_threshold(r_a, alpha_f) / float(w11[a, a])
                    db = abs(b_new - float(beta[a]))
                    if db > max_db:
                        max_db = db
                    beta[a] = b_new
                if max_db < tol * 0.1:
                    break

            betas[idx, j] = beta
            w12_new = w11 @ beta
            dw = float(np.max(np.abs(w12_new - w[idx, j])))
            if dw > max_dw:
                max_dw = dw
            w[idx, j] = w12_new
            w[j, idx] = w12_new
        if max_dw < tol:
            break

    theta = np.zeros((p, p), dtype=np.float64)
    for j in range(p):
        idx = idx_cache[j]
        beta = betas[idx, j]
        denom = max(1e-10, float(w[j, j] - w[idx, j] @ beta))
        t_jj = 1.0 / denom
        theta[j, j] = t_jj
        theta[idx, j] = -t_jj * beta

    theta = 0.5 * (theta + theta.T)
    e_vals, e_vecs = np.linalg.eigh(theta)
    if float(np.min(e_vals)) <= 1e-10:
        theta = (e_vecs * np.maximum(e_vals, 1e-8)[None, :]) @ e_vecs.T
        theta = 0.5 * (theta + theta.T)
    return w, theta


def select_glasso_ebic(
    corr_mat: np.ndarray,
    n_eff: float,
    *,
    gamma: float = 0.25,
) -> tuple[float, np.ndarray]:
    """Select Graphical Lasso L1 penalty `alpha` minimizing Foygel & Drton (2010) Extended BIC."""
    c_in = _as_f64_numpy(corr_mat)
    p = int(c_in.shape[0])
    if p <= 1:
        return 0.0, np.eye(p, dtype=np.float64)

    off_abs = np.abs(c_in - np.diag(np.diag(c_in)))
    off_max = float(np.max(off_abs))
    if off_max <= 1e-8:
        return 1.0, np.eye(p, dtype=np.float64)

    cands = np.concatenate([[0.0], np.geomspace(max(1e-3, off_max * 0.01), off_max, 16)])
    vals_s, vecs_s = np.linalg.eigh(0.5 * (c_in + c_in.T))
    s_eval = (vecs_s * np.maximum(vals_s, 1e-6)[None, :]) @ vecs_s.T
    d_inv = 1.0 / np.sqrt(np.maximum(1e-12, np.diag(s_eval)))
    s_eval = s_eval * (d_inv[:, None] * d_inv[None, :])
    np.fill_diagonal(s_eval, 1.0 + 1e-6)

    n_eff_f = float(n_eff)
    best_ebic = np.inf
    best_alpha = 0.0
    best_theta = np.linalg.inv(s_eval)
    pen_per_edge = math.log(max(4.0, n_eff_f)) + 4.0 * float(gamma) * math.log(max(2.0, float(p)))

    for alpha in cands:
        _, theta = graphical_lasso_corr(s_eval, float(alpha))
        sign, logdet = np.linalg.slogdet(theta)
        if sign <= 0:
            continue
        d_th = np.sqrt(np.maximum(1e-12, np.diag(theta)))
        pcorr = -theta / (d_th[:, None] * d_th[None, :])
        n_edges = int(np.sum(np.triu(np.abs(pcorr) > 1e-5, k=1)))
        nll = -n_eff_f * (float(logdet) - float(np.sum(s_eval * theta)))
        ebic = nll + float(n_edges) * pen_per_edge
        if ebic < best_ebic:
            best_ebic = ebic
            best_alpha = float(alpha)
            best_theta = theta

    return best_alpha, best_theta


def partial_corr_subset(
    corr_mat: np.ndarray,
    i: int,
    j: int,
    cond: tuple[int, ...] = (),
) -> float:
    """Exact Gaussian partial correlation `rho_{ij . cond}` via precision block inversion."""
    c_in = _as_f64_numpy(corr_mat)
    i_idx, j_idx = int(i), int(j)
    if i_idx == j_idx:
        return 1.0
    cond_clean = list(dict.fromkeys(int(c) for c in cond if int(c) != i_idx and int(c) != j_idx))
    if not cond_clean:
        return float(np.clip(c_in[i_idx, j_idx], -0.999999, 0.999999))
    idx = [i_idx, j_idx, *cond_clean]
    sub = c_in[np.ix_(idx, idx)]
    vals, vecs = np.linalg.eigh(0.5 * (sub + sub.T))
    floor = max(1e-10, float(np.max(vals)) * 1e-10)
    inv_sub = (vecs * (1.0 / np.maximum(vals, floor))[None, :]) @ vecs.T
    denom = math.sqrt(max(1e-15, float(inv_sub[0, 0] * inv_sub[1, 1])))
    return float(np.clip(-inv_sub[0, 1] / denom, -0.999999, 0.999999))


__all__ = [
    "graphical_lasso_corr",
    "norm_ppf",
    "partial_corr_subset",
    "select_glasso_ebic",
]
