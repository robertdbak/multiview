"""Scale-invariant Weak-Form Simpson/Trapezoidal SINDy & backend-agnostic RK4 rollout."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..backend import ArrayBackend


def build_sindy_library(
    z: np.ndarray,
    u: Optional[np.ndarray] = None,
    poly_degree: int = 2,
    z_names: Optional[Sequence[str]] = None,
    u_names: Sequence[str] = (),
    z_scales: Optional[np.ndarray] = None,
    u_scales: Optional[np.ndarray] = None,
    *,
    include_trig: bool = False,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Evaluate library `Phi(z, u)` (`(N, L)`), human-readable term labels, and scale factors `g_l`."""
    z_arr = np.asarray(z, dtype=np.float64)
    if z_arr.ndim == 1:
        z_arr = z_arr[:, None]
    if int(poly_degree) < 1:
        raise ValueError(f"`poly_degree` must be >= 1, got {poly_degree!r}.")
    n, d = z_arr.shape
    u_arr = np.asarray(u, dtype=np.float64) if u is not None else None
    if u_arr is not None and u_arr.ndim == 1:
        u_arr = u_arr[:, None]
    d_u = u_arr.shape[1] if u_arr is not None else 0
    zn = [str(x) for x in z_names] if z_names is not None else [f"z{i}" for i in range(d)]
    un = [str(x) for x in u_names] if len(u_names) > 0 else [f"u{c}" for c in range(d_u)]
    z_sc = np.asarray(z_scales, dtype=np.float64) if z_scales is not None else np.ones(d, dtype=np.float64)
    u_sc = np.asarray(u_scales, dtype=np.float64) if u_scales is not None else np.ones(d_u, dtype=np.float64)

    cols: list[np.ndarray] = [np.ones((n, 1), dtype=np.float64)]
    labels: list[str] = ["1"]
    scales: list[float] = [1.0]

    for i in range(d):
        cols.append(z_arr[:, i : i + 1])
        labels.append(zn[i])
        scales.append(float(z_sc[i]))

    if u_arr is not None and d_u > 0:
        for c in range(d_u):
            cols.append(u_arr[:, c : c + 1])
            labels.append(un[c])
            scales.append(float(u_sc[c]))

    if poly_degree >= 2:
        for i in range(d):
            for j in range(i, d):
                cols.append((z_arr[:, i] * z_arr[:, j])[:, None])
                labels.append(f"{zn[i]}*{zn[j]}" if i != j else f"{zn[i]}^2")
                scales.append(float(z_sc[i] * z_sc[j]))
        if u_arr is not None and d_u > 0:
            for i in range(d):
                for c in range(d_u):
                    cols.append((z_arr[:, i] * u_arr[:, c])[:, None])
                    labels.append(f"{zn[i]}*{un[c]}")
                    scales.append(float(z_sc[i] * u_sc[c]))

    if poly_degree >= 3:
        for i in range(d):
            for j in range(i, d):
                for m in range(j, d):
                    cols.append((z_arr[:, i] * z_arr[:, j] * z_arr[:, m])[:, None])
                    if i == j == m:
                        lbl = f"{zn[i]}^3"
                    elif i == j:
                        lbl = f"{zn[i]}^2*{zn[m]}"
                    elif j == m:
                        lbl = f"{zn[i]}*{zn[j]}^2"
                    else:
                        lbl = f"{zn[i]}*{zn[j]}*{zn[m]}"
                    labels.append(lbl)
                    scales.append(float(z_sc[i] * z_sc[j] * z_sc[m]))

    if include_trig:
        z_phys = z_arr * z_sc[None, :]
        for i in range(d):
            cols.append(np.sin(z_phys[:, i : i + 1]))
            labels.append(f"sin({zn[i]})")
            scales.append(1.0)
        for i in range(d):
            cols.append(np.cos(z_phys[:, i : i + 1]))
            labels.append(f"cos({zn[i]})")
            scales.append(1.0)

    return np.hstack(cols), labels, np.asarray(scales, dtype=np.float64)


def eval_sindy_rhs(
    B: ArrayBackend,
    z_vec: Any,
    u_vec: Optional[Any] = None,
    xi: Any = None,
    poly_degree: int = 2,
    *,
    include_trig: bool = False,
) -> Any:
    """Evaluate `Phi(z, u) @ xi` on `ArrayBackend` for a state vector `(D,)` or particle batch `(N_p, D)`."""
    if xi is None:
        raise ValueError("`xi` coefficient matrix is required in `eval_sindy_rhs`.")
    z_in = B.asarray(z_vec)
    xi_b = B.asarray(xi)
    is_1d = z_in.ndim == 1
    z = z_in[None, :] if is_1d else z_in
    n_p, d = int(z.shape[0]), int(z.shape[1])

    u: Optional[Any] = None
    d_u = 0
    if u_vec is not None and B.size(u_vec) > 0:
        u_in = B.asarray(u_vec)
        d_u = int(u_in.shape[-1])
        if d_u > 0:
            u = B.broadcast_to(u_in[None, :], (n_p, d_u)) if u_in.ndim == 1 else u_in

    cols: list[Any] = [B.ones((n_p, 1)), z]
    if u is not None:
        cols.append(u)

    if poly_degree >= 2:
        quad = [(z[:, i] * z[:, j])[:, None] for i in range(d) for j in range(i, d)]
        if quad:
            cols.extend(quad)
        if u is not None:
            zu = [(z[:, i] * u[:, c])[:, None] for i in range(d) for c in range(d_u)]
            if zu:
                cols.extend(zu)

    if poly_degree >= 3:
        cubic = [
            (z[:, i] * z[:, j] * z[:, m])[:, None]
            for i in range(d)
            for j in range(i, d)
            for m in range(j, d)
        ]
        if cubic:
            cols.extend(cubic)

    if include_trig:
        cols.append(B.sin(z))
        cols.append(B.cos(z))

    phi = B.cat(cols, axis=1)
    out = phi @ xi_b
    return out[0] if is_1d else out


def rk4_rollout(
    B: ArrayBackend,
    z0: Any,
    t_grid: Any,
    xi: Any,
    poly_degree: int = 2,
    controls: Optional[Any] = None,
    bound_radius: float = 100.0,
    *,
    include_trig: bool = False,
    n_substeps: int = 4,
    noise_steps: Optional[Any] = None,
) -> tuple[Any, bool]:
    """Integrate `dz/dt = Phi(z, u) @ Xi` along `t_grid` via 4th-order Runge-Kutta on `ArrayBackend`."""
    t_np = B.to_numpy(t_grid).reshape(-1)
    h_steps = len(t_np) - 1
    z0_b = B.asarray(z0)
    xi_b = B.asarray(xi)
    is_1d = z0_b.ndim == 1
    cur = B.clone(z0_b[None, :] if is_1d else z0_b)
    d = int(cur.shape[1])
    if h_steps <= 0:
        empty = B.zeros((0, d) if is_1d else (0, int(cur.shape[0]), d))
        return empty, False

    ctrl_b = B.asarray(controls) if controls is not None else None
    noise_b = B.asarray(noise_steps) if noise_steps is not None else None
    base_sub = max(1, int(n_substeps))
    lin_norm = (
        B.scalar(B.amax(B.sum(B.abs(xi_b[1 : 1 + d, :]), axis=0)))
        if (d > 0 and int(xi_b.shape[0]) >= 1 + d)
        else 0.0
    )

    steps_out: list[Any] = []
    diverged = False
    r_bound = float(bound_radius)

    for step in range(h_steps):
        dt_full = float(t_np[step + 1] - t_np[step])
        sub_eff = max(base_sub, min(256, int(math.ceil(abs(dt_full) * lin_norm / 0.5))))
        dt_sub = dt_full / float(sub_eff)
        u_step = ctrl_b[step] if ctrl_b is not None else None
        for _ in range(sub_eff):
            k1 = eval_sindy_rhs(B, cur, u_step, xi_b, poly_degree, include_trig=include_trig)
            k2 = eval_sindy_rhs(
                B, cur + (0.5 * dt_sub) * k1, u_step, xi_b, poly_degree, include_trig=include_trig
            )
            k3 = eval_sindy_rhs(
                B, cur + (0.5 * dt_sub) * k2, u_step, xi_b, poly_degree, include_trig=include_trig
            )
            k4 = eval_sindy_rhs(
                B, cur + dt_sub * k3, u_step, xi_b, poly_degree, include_trig=include_trig
            )
            cur = cur + (dt_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            norms = B.norm(cur, axis=1)
            bad = (~B.isfinite(norms)) | (norms > r_bound)
            if B.any(bad):
                diverged = True
                cur = B.where(B.isfinite(cur), cur, 0.0)
                cur_norms = B.clip(B.norm(cur, axis=1, keepdims=True), min_val=1e-15)
                scale = B.where(cur_norms > r_bound, r_bound / cur_norms, 1.0)
                cur = cur * scale
        if noise_b is not None:
            cur = cur + noise_b[step]
        steps_out.append(cur)

    traj = B.stack(steps_out, axis=0)
    return (traj[:, 0, :] if is_1d else traj), diverged


def build_weak_integral_system(
    z_tilde: np.ndarray,
    u_tilde: Optional[np.ndarray],
    t_tilde: np.ndarray,
    run_slices: Sequence[np.ndarray],
    poly_degree: int,
    z_names: Sequence[str],
    u_names: Sequence[str],
    z_scales: np.ndarray,
    u_scales: np.ndarray,
    *,
    include_trig: bool = False,
    n_subwindows: int = 60,
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Construct Simpson 1/3 (`O(dt^4)`) and trapezoidal weak-integral ODE equations."""
    phi_all, labels, g_scales = build_sindy_library(
        z_tilde,
        u_tilde,
        poly_degree,
        z_names,
        u_names,
        z_scales,
        u_scales,
        include_trig=include_trig,
    )
    theta_rows: list[np.ndarray] = []
    dz_rows: list[np.ndarray] = []

    total_span = sum(max(0, len(ix) - 2) for ix in run_slices)
    max_sub = max(1, int(n_subwindows))

    for ix in run_slices:
        m = len(ix)
        if m < 3:
            continue
        t_seg = t_tilde[ix]
        z_seg = z_tilde[ix]
        p_seg = phi_all[ix]
        dt_seg = np.diff(t_seg)
        h_med = float(np.median(dt_seg))
        is_uniform = bool(np.max(np.abs(dt_seg - h_med)) <= 1e-3 * max(1e-8, abs(h_med)))

        windows = [w for w in (2, 4, 6) if w < m]
        if not windows:
            windows = [1]

        seg_cap = max(
            16,
            int(math.ceil(float(max(256, 4 * max_sub)) * float(max(1, m - 2)) / float(max(1, total_span)))),
        )

        for w in windows:
            n_avail = m - w
            if n_avail <= seg_cap:
                starts = range(n_avail)
            else:
                starts = np.unique(np.linspace(0, n_avail - 1, seg_cap, dtype=np.int64)).tolist()

            if is_uniform and w % 2 == 0:
                weights = np.ones(w + 1, dtype=np.float64)
                weights[1:w:2] = 4.0
                weights[2:w:2] = 2.0
                for i in starts:
                    dur = float(t_seg[i + w] - t_seg[i])
                    if dur <= 1e-12:
                        continue
                    h_step = dur / float(w)
                    integral = (h_step / 3.0) * (weights @ p_seg[i : i + w + 1])
                    theta_rows.append(integral / dur)
                    dz_rows.append((z_seg[i + w] - z_seg[i]) / dur)
            else:
                for i in starts:
                    dur = float(t_seg[i + w] - t_seg[i])
                    if dur <= 1e-12:
                        continue
                    dts = dt_seg[i : i + w]
                    avg_p = 0.5 * (p_seg[i : i + w] + p_seg[i + 1 : i + w + 1])
                    integral = dts @ avg_p
                    theta_rows.append(integral / dur)
                    dz_rows.append((z_seg[i + w] - z_seg[i]) / dur)

    if not theta_rows:
        for ix in run_slices:
            if len(ix) < 2:
                continue
            n_avail = len(ix) - 1
            starts = (
                range(n_avail)
                if n_avail <= max_sub
                else np.unique(np.linspace(0, n_avail - 1, max_sub, dtype=np.int64)).tolist()
            )
            for i in starts:
                dur = max(1e-8, float(t_tilde[ix[i + 1]] - t_tilde[ix[i]]))
                theta_rows.append(0.5 * (phi_all[ix[i]] + phi_all[ix[i + 1]]))
                dz_rows.append((z_tilde[ix[i + 1]] - z_tilde[ix[i]]) / dur)

    return np.vstack(theta_rows), np.vstack(dz_rows), labels, g_scales


def stlsq_solve(
    theta_int: np.ndarray,
    dz_rate: np.ndarray,
    threshold: float,
    alpha_ridge: float = 1e-4,
    n_rounds: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Input- and output-RMS-standardized Sequentially Thresholded Least Squares (`STLSQ`)."""
    n_w, n_terms = theta_int.shape
    d_out = dz_rate.shape[1]
    col_rms = np.sqrt(np.mean(theta_int * theta_int, axis=0))
    active_cols = col_rms > 1e-10
    col_rms_safe = np.where(active_cols, col_rms, 1.0)
    th_norm = theta_int / col_rms_safe[None, :]
    th_norm[:, ~active_cols] = 0.0

    rate_rms = np.sqrt(np.mean(dz_rate * dz_rate, axis=0))
    active_out = rate_rms > 1e-12
    rate_rms_safe = np.where(active_out, rate_rms, 1.0)
    dz_norm = (dz_rate / rate_rms_safe[None, :]) * active_out[None, :]

    gram = (th_norm.T @ th_norm) / float(max(1, n_w))
    rhs = (th_norm.T @ dz_norm) / float(max(1, n_w))
    eye_l = np.eye(n_terms, dtype=np.float64)

    xi_ols_norm = np.linalg.solve(gram + float(alpha_ridge) * eye_l, rhs)
    xi_ols_norm[~active_cols, :] = 0.0
    xi_ols_norm[:, ~active_out] = 0.0
    scale_back = rate_rms_safe[None, :] / col_rms_safe[:, None]
    if threshold <= 0.0:
        return xi_ols_norm * scale_back, xi_ols_norm

    xi_norm = xi_ols_norm.copy()
    for _ in range(max(1, int(n_rounds))):
        mask = np.abs(xi_norm) >= float(threshold)
        mask[~active_cols, :] = False
        mask[:, ~active_out] = False
        changed = False
        for j in range(d_out):
            sel = np.where(mask[:, j])[0]
            new_col = np.zeros(n_terms, dtype=np.float64)
            if len(sel) > 0:
                g_sub = gram[np.ix_(sel, sel)] + (float(alpha_ridge) * 0.01) * np.eye(
                    len(sel), dtype=np.float64
                )
                new_col[sel] = np.linalg.solve(g_sub, rhs[sel, j])
            if not np.allclose(new_col, xi_norm[:, j], atol=1e-9):
                changed = True
            xi_norm[:, j] = new_col
        if not changed:
            break

    return xi_norm * scale_back, xi_ols_norm
