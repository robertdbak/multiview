"""Closed-form H4 Gaussian Characteristic-Function & Stein Moment Lifting (`harmonic_lift_moments`).

Written once against `ArrayBackend` (pure NumPy CPU + `torch.cuda` GPU), including safe
epistemic covariance inflation outside `r_safe = sqrt(K) + 2` so OOD extrapolations damp
harmonics smoothly to `0` without periodic wrapping.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ..backend import ArrayBackend, resolve_backend
from ..units import is_torch_tensor
from .eb import PosteriorCovSpec, slice_cov_rows


def build_harmonic_wavevectors(
    k: int,
    harmonics: int,
    *,
    omega0: float = 0.75,
    include_interactions: bool = False,
    max_interaction_dims: int = 6,
) -> np.ndarray:
    """Construct wavevector matrix `W` `(M, K)` for harmonic order `H`."""
    if k < 1:
        raise ValueError(f"`k` must be >= 1, got {k!r}.")
    if not isinstance(harmonics, (int, np.integer)) or isinstance(harmonics, bool) or int(harmonics) < 0:
        raise ValueError(f"`harmonics` must be an integer >= 0, got {harmonics!r}.")
    h_ord = int(harmonics)
    w0 = float(omega0)
    if not np.isfinite(w0) or w0 <= 0.0:
        raise ValueError(f"`omega0` must be finite and > 0, got {omega0!r}.")
    if h_ord == 0:
        return np.zeros((0, k), dtype=np.float64)

    eye_k = np.eye(k, dtype=np.float64)
    blocks: list[np.ndarray] = [float(h) * w0 * eye_k for h in range(1, h_ord + 1)]

    k_int = min(k, int(max_interaction_dims))
    if include_interactions and k_int >= 2:
        inv_rt2 = 1.0 / math.sqrt(2.0)
        pair_rows: list[np.ndarray] = []
        for h in range(1, min(h_ord, 2) + 1):
            w_pair = float(h) * w0 * inv_rt2
            for a in range(k_int):
                for b in range(a + 1, k_int):
                    vp = np.zeros(k, dtype=np.float64)
                    vm = np.zeros(k, dtype=np.float64)
                    vp[a], vp[b] = w_pair, w_pair
                    vm[a], vm[b] = w_pair, -w_pair
                    pair_rows.append(vp)
                    pair_rows.append(vm)
        if pair_rows:
            blocks.append(np.vstack(pair_rows))
    return np.vstack(blocks)


def harmonic_lift_backend(
    B: ArrayBackend,
    m_tilde: Any,
    cov_tilde: Any,
    harmonics: int = 1,
    *,
    omega0: float = 1.0,
    include_interactions: bool = False,
    wavevectors: Optional[Any] = None,
) -> tuple[Any, Any]:
    """Backend-native `E[phi(s)]` and `Cov[phi(s)]` under `s_n ~ N(m_tilde_n, cov_tilde_n)`."""
    m_b = B.to_2d(m_tilde, "m_tilde", allow_nan=False)
    n, k = int(m_b.shape[0]), int(m_b.shape[1])
    if cov_tilde is None:
        cov3 = B.zeros((n, k, k))
    elif isinstance(cov_tilde, PosteriorCovSpec):
        cov3 = cov_tilde.materialize_slice(B, 0, n)
    else:
        c_b = B.asarray(cov_tilde)
        if not B.all(B.isfinite(c_b)):
            raise ValueError("`cov_tilde` must contain strictly finite entries.")
        if c_b.ndim == 2:
            if (int(c_b.shape[0]), int(c_b.shape[1])) != (k, k):
                raise ValueError(f"Expected 2D `cov_tilde` shape {(k, k)}, got {tuple(c_b.shape)}.")
            c_sym = 0.5 * (c_b + c_b.T)
            cov3 = B.broadcast_to(c_sym[None, :, :], (n, k, k))
        elif c_b.ndim == 3:
            if (int(c_b.shape[0]), int(c_b.shape[1]), int(c_b.shape[2])) != (n, k, k):
                raise ValueError(f"Expected 3D `cov_tilde` shape {(n, k, k)}, got {tuple(c_b.shape)}.")
            cov3 = 0.5 * (c_b + B.swapaxes(c_b, 1, 2))
        else:
            raise ValueError(f"`cov_tilde` must be 2D or 3D, got shape {tuple(c_b.shape)}.")

    if wavevectors is not None:
        w_b = B.asarray(wavevectors)
        if w_b.ndim != 2 or int(w_b.shape[1]) != k or not B.all(B.isfinite(w_b)):
            raise ValueError(f"`wavevectors` must be a finite 2D array `(M, {k})`, got {tuple(w_b.shape)}.")
    else:
        w_np = build_harmonic_wavevectors(k, harmonics, omega0=omega0, include_interactions=include_interactions)
        w_b = B.asarray(w_np)

    m_waves = int(w_b.shape[0])
    if m_waves == 0:
        return B.clone(m_b), cov3

    mu = m_b @ w_b.T
    wt_b = w_b.T[None, :, :]
    sw_t = B.matmul(cov3, wt_b)
    v = B.clip(B.sum(sw_t * wt_b, axis=1), min_val=0.0)
    damp = B.exp(-0.5 * v)
    cos_mu = B.cos(mu)
    sin_mu = B.sin(mu)

    phi_mean = B.cat([m_b, damp * cos_mu, damp * sin_mu], axis=1)
    dim_phi = k + 2 * m_waves
    phi_cov = B.zeros((n, dim_phi, dim_phi))
    phi_cov[:, :k, :k] = cov3

    l_cos = -sw_t * (damp * sin_mu)[:, None, :]
    l_sin = +sw_t * (damp * cos_mu)[:, None, :]
    c_sl = slice(k, k + m_waves)
    s_sl = slice(k + m_waves, dim_phi)
    phi_cov[:, :k, c_sl] = l_cos
    phi_cov[:, c_sl, :k] = B.swapaxes(l_cos, 1, 2)
    phi_cov[:, :k, s_sl] = l_sin
    phi_cov[:, s_sl, :k] = B.swapaxes(l_sin, 1, 2)

    cov_u = B.matmul(B.swapaxes(sw_t, 1, 2), wt_b)
    vp = B.clip(v[:, :, None] + v[:, None, :] + 2.0 * cov_u, min_val=0.0)
    vm = B.clip(v[:, :, None] + v[:, None, :] - 2.0 * cov_u, min_val=0.0)
    d12 = damp[:, :, None] * damp[:, None, :]
    cp = B.exp(-0.5 * vp) - d12
    cm_d = B.exp(-0.5 * vm) - d12
    mu_p = mu[:, :, None] + mu[:, None, :]
    mu_m = mu[:, :, None] - mu[:, None, :]
    cos_p, sin_p = B.cos(mu_p), B.sin(mu_p)
    cos_m_ab, sin_m_ab = B.cos(mu_m), B.sin(mu_m)

    phi_cov[:, c_sl, c_sl] = 0.5 * (cm_d * cos_m_ab + cp * cos_p)
    phi_cov[:, s_sl, s_sl] = 0.5 * (cm_d * cos_m_ab - cp * cos_p)
    phi_cov[:, c_sl, s_sl] = 0.5 * (cp * sin_p - cm_d * sin_m_ab)
    phi_cov[:, s_sl, c_sl] = 0.5 * (cp * sin_p + cm_d * sin_m_ab)
    phi_cov = 0.5 * (phi_cov + B.swapaxes(phi_cov, 1, 2))

    if wavevectors is None and not include_interactions and int(harmonics) > 1:
        perm: list[int] = list(range(k))
        for h_i in range(int(harmonics)):
            c0 = k + h_i * k
            s0 = k + m_waves + h_i * k
            perm.extend(range(c0, c0 + k))
            perm.extend(range(s0, s0 + k))
        p_idx = B.as_int(perm)
        phi_mean = phi_mean[:, p_idx]
        phi_cov = phi_cov[:, p_idx, :][:, :, p_idx]

    return phi_mean, phi_cov


def harmonic_lift_moments(
    m_tilde: Any,
    cov_tilde: Any,
    harmonics: int = 1,
    *,
    omega0: float = 1.0,
    include_interactions: bool = False,
    wavevectors: Optional[Any] = None,
    device: Optional[Any] = None,
    dtype: Any = "float64",
    as_tensor: Optional[bool] = None,
) -> tuple[Any, Any]:
    """Compute exact closed-form `E[phi(s)]` and `Cov[phi(s)]` under `s_n ~ N(m_tilde_n, cov_tilde_n)`."""
    ret_t = is_torch_tensor(m_tilde) if as_tensor is None else bool(as_tensor)
    B = resolve_backend(device, dtype, inputs=(m_tilde, cov_tilde, wavevectors), as_tensor=ret_t)
    with B.context():
        pm, pc = harmonic_lift_backend(
            B,
            m_tilde,
            cov_tilde,
            harmonics=harmonics,
            omega0=omega0,
            include_interactions=include_interactions,
            wavevectors=wavevectors,
        )
        return B.to_output(pm, as_tensor=ret_t), B.to_output(pc, as_tensor=ret_t)


def extrapolation_inflated_cov(B: ArrayBackend, m_tilde: Any, cov_tilde: Any) -> Any:
    """Inflate harmonic posterior covariance smoothly outside `r_safe = sqrt(K) + 2`."""
    n, k = int(m_tilde.shape[0]), int(m_tilde.shape[1])
    r_norm = B.sqrt(B.sum(m_tilde * m_tilde, axis=1))
    excess = B.clip(r_norm - B.safe_radius(k), min_val=0.0)
    if not B.any(excess > 0.0):
        return cov_tilde
    ext_var = 0.25 * (excess * excess)
    eye_k = B.eye(k)
    base = B.broadcast_to(cov_tilde[None, :, :], (n, k, k)) if cov_tilde.ndim == 2 else B.clone(cov_tilde)
    return base + ext_var[:, None, None] * eye_k[None, :, :]


def harmonic_mean_only(
    B: ArrayBackend,
    m_tilde: Any,
    cov_tilde: Any,
    w_mat: Any,
    *,
    inflate_ood: bool = False,
) -> Any:
    """Fast `O(N M K)` exact `E[phi(s)]` `(N, K + 2M)` via bounded-VRAM row-chunked GEMM."""
    m_waves = int(w_mat.shape[0])
    if m_waves == 0:
        return B.clone(m_tilde)
    n, k = int(m_tilde.shape[0]), int(m_tilde.shape[1])
    if cov_tilde is None:
        cov_tilde = B.zeros((k, k))
    out = B.empty((n, k + 2 * m_waves))
    out[:, :k] = m_tilde

    if not isinstance(cov_tilde, PosteriorCovSpec) and cov_tilde.ndim == 2 and not inflate_ood:
        v = B.clip(B.sum((w_mat @ cov_tilde) * w_mat, axis=1), min_val=0.0)[None, :]
        damp = B.exp(-0.5 * v)
        chunk = B.chunk_size(n, max(k, 4 * m_waves))
        for s0 in range(0, n, chunk):
            e0 = min(n, s0 + chunk)
            mu_b = m_tilde[s0:e0] @ w_mat.T
            out[s0:e0, k : k + m_waves] = damp * B.cos(mu_b)
            out[s0:e0, k + m_waves :] = damp * B.sin(mu_b)
        return out

    ww_flat = (w_mat[:, :, None] * w_mat[:, None, :]).reshape(m_waves, k * k)
    w_sq_sum = B.sum(w_mat * w_mat, axis=1)
    chunk = B.chunk_size(n, max(k * k, 4 * m_waves))
    r_safe = B.safe_radius(k) if inflate_ood else 0.0
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        c_b = slice_cov_rows(B, cov_tilde, s0, e0)
        if c_b.ndim == 2:
            v_b = B.clip(B.sum((w_mat @ c_b) * w_mat, axis=1), min_val=0.0)[None, :]
        else:
            v_b = B.clip(c_b.reshape(e0 - s0, k * k) @ ww_flat.T, min_val=0.0)
        if inflate_ood:
            r_norm = B.sqrt(B.sum(m_tilde[s0:e0] * m_tilde[s0:e0], axis=1))
            excess = B.clip(r_norm - r_safe, min_val=0.0)
            if B.any(excess > 0.0):
                v_b = v_b + (0.25 * excess * excess)[:, None] * w_sq_sum[None, :]
        damp_b = B.exp(-0.5 * v_b)
        mu_b = m_tilde[s0:e0] @ w_mat.T
        out[s0:e0, k : k + m_waves] = damp_b * B.cos(mu_b)
        out[s0:e0, k + m_waves :] = damp_b * B.sin(mu_b)
    return out


def harmonic_mean_and_avg_cov(
    B: ArrayBackend,
    m_tilde: Any,
    cov_tilde: Any,
    w_mat: Any,
) -> tuple[Any, Any]:
    """Compute full `phi_mean` `(N, D_phi)` and row-averaged `mean(phi_cov, axis=0)` `(D_phi, D_phi)`."""
    n, k = int(m_tilde.shape[0]), int(m_tilde.shape[1])
    if cov_tilde is None:
        cov_tilde = B.zeros((k, k))
    phi_mean = harmonic_mean_only(B, m_tilde, cov_tilde, w_mat)
    m_waves = int(w_mat.shape[0])
    dim_phi = k + 2 * m_waves
    if n == 0:
        return phi_mean, B.zeros((dim_phi, dim_phi))
    if m_waves == 0:
        if isinstance(cov_tilde, PosteriorCovSpec):
            avg_cov = cov_tilde.mean_cov(B)
        else:
            avg_cov = B.clone(cov_tilde) if cov_tilde.ndim == 2 else B.mean(cov_tilde, axis=0)
        return phi_mean, avg_cov
    if n <= 1024:
        m_sub = m_tilde
        c_sub = cov_tilde.materialize_slice(B, 0, n) if isinstance(cov_tilde, PosteriorCovSpec) else cov_tilde
    else:
        idx = B.linspace_int(0, n - 1, 1024)
        m_sub = m_tilde[idx]
        if isinstance(cov_tilde, PosteriorCovSpec):
            c_sub = cov_tilde.materialize_indices(B, idx)
        else:
            c_sub = cov_tilde if cov_tilde.ndim == 2 else cov_tilde[idx]

    n_sub = int(m_sub.shape[0])
    chunk = max(1, min(n_sub, 4_000_000 // max(1, dim_phi * dim_phi)))
    cov_sum = B.zeros((dim_phi, dim_phi))
    for start in range(0, n_sub, chunk):
        end = min(n_sub, start + chunk)
        c_sl = c_sub if c_sub.ndim == 2 else c_sub[start:end]
        _, pc_b = harmonic_lift_backend(B, m_sub[start:end], c_sl, wavevectors=w_mat)
        cov_sum = cov_sum + B.sum(pc_b, axis=0)
    return phi_mean, cov_sum / float(n_sub)


def harmonic_mean_and_quad_var(
    B: ArrayBackend,
    m_tilde: Any,
    cov_tilde: Any,
    w_mat: Any,
    readout_c: Any,
) -> tuple[Any, Any]:
    """Compute `phi_mean` `(N, D_phi)` and exact PSD `diag(C @ phi_cov_n @ C^T)` `(N, D_y)`."""
    n, k = int(m_tilde.shape[0]), int(m_tilde.shape[1])
    if cov_tilde is None:
        cov_tilde = B.zeros((k, k))
    m_waves = int(w_mat.shape[0])
    dim_phi = k + 2 * m_waves
    chunk = max(1, min(n, 4_000_000 // max(1, max(dim_phi * dim_phi, k * k))))
    phi_mean = B.empty((n, dim_phi))
    var_lat = B.empty((n, int(readout_c.shape[0])))
    c_t = readout_c.T[None, :, :]

    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        m_sl = m_tilde[start:end]
        ct_raw = slice_cov_rows(B, cov_tilde, start, end)
        c_sl = extrapolation_inflated_cov(B, m_sl, ct_raw) if m_waves > 0 else ct_raw
        pm_b, pc_b = harmonic_lift_backend(B, m_sl, c_sl, wavevectors=w_mat)
        if c_sl is not ct_raw:
            ct_sl = B.broadcast_to(ct_raw[None, :, :], (end - start, k, k)) if ct_raw.ndim == 2 else ct_raw
            eye_eps = 1e-12 * B.eye(k)[None, :, :]
            l_eff = B.cholesky(0.5 * (c_sl + B.swapaxes(c_sl, 1, 2)) + eye_eps)
            l_til = B.cholesky(0.5 * (ct_sl + B.swapaxes(ct_sl, 1, 2)) + eye_eps)
            t_mat = B.swapaxes(
                B.solve_triangular(B.swapaxes(l_eff, 1, 2), B.swapaxes(l_til, 1, 2), upper=True),
                1,
                2,
            )
            pc_b[:, :k, :k] = ct_sl
            if m_waves > 0:
                cross = B.matmul(t_mat, pc_b[:, :k, k:])
                pc_b[:, :k, k:] = cross
                pc_b[:, k:, :k] = B.swapaxes(cross, 1, 2)
        phi_mean[start:end] = pm_b
        pc_c = B.matmul(pc_b, c_t)
        var_lat[start:end] = B.clip(B.sum(pc_c * c_t, axis=1), min_val=0.0)
    return phi_mean, var_lat
