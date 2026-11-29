"""Backend-agnostic RTS smoothing, reconstruction, and multi-step forecasting with `ManifoldGuard`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np

from ..backend import ArrayBackend
from ..core.compression import MaxDimSpec, target_compressed_rank
from ..results import ForecastResult, SmoothResult
from ..units import NormalizedUnit, ObserverInput, Periodic, unwrap_subset_views, validate_nan_policy
from .kalman import expm, parse_run_slices, run_rts_full
from .poe import compute_poe_info, decode_latent_to_observer, validate_student_t_df
from .sindy import rk4_rollout

if TYPE_CHECKING:
    from .estimator import MultiObserverDynamics


def coerce_controls(
    B: ArrayBackend,
    controls: Optional[Any],
    expected_rows: int,
    expected_cols: Optional[int] = None,
    label: str = "controls",
) -> Optional[np.ndarray]:
    """Validate and coerce 1D/2D `controls` on `ArrayBackend` to a finite `(N, D_u)` float64 array."""
    if controls is None:
        return None
    arr_b = B.to_1d_or_2d(controls, label, allow_nan=False)
    u_np = B.to_numpy(arr_b)
    if u_np.ndim == 1:
        u_np = u_np[:, None]
    if u_np.shape[0] != expected_rows:
        raise ValueError(f"`{label}` must have {expected_rows} rows, got {u_np.shape}.")
    if expected_cols is not None and u_np.shape[1] != expected_cols:
        raise ValueError(f"Expected `{label}` shape {(expected_rows, expected_cols)}, got {u_np.shape}.")
    return u_np


def prepare_time_and_controls(
    B: ArrayBackend,
    n_rows: int,
    run_slices: Sequence[np.ndarray],
    default_dt: float,
    time: Optional[Any],
    controls: Optional[Any],
    control_names: Optional[Sequence[str]],
) -> tuple[np.ndarray, float, bool, Optional[np.ndarray], int, tuple[str, ...]]:
    """Validate `time` and `controls` arrays across trajectory `run_slices`."""
    if time is not None:
        t_b = B.to_1d_or_2d(time, "time", allow_nan=False)
        t_arr = B.to_numpy(t_b).reshape(-1)
        if len(t_arr) != n_rows:
            raise ValueError(f"`time` must be a finite 1D sequence of length {n_rows}.")
        all_dts: list[np.ndarray] = []
        for ix in run_slices:
            if len(ix) >= 2:
                dt_seg = np.diff(t_arr[ix])
                if np.any(dt_seg <= 0.0):
                    raise ValueError("`time` must be strictly increasing within every trajectory run.")
                all_dts.append(dt_seg)
        dt_cat = np.concatenate(all_dts)
        dt_eff = float(np.median(dt_cat))
        is_uniform = bool(np.max(np.abs(dt_cat - dt_eff)) <= 0.02 * dt_eff)
    else:
        dt_eff = float(default_dt)
        is_uniform = True
        t_arr = np.zeros(n_rows, dtype=np.float64)
        for ix in run_slices:
            t_arr[ix] = np.arange(len(ix), dtype=np.float64) * dt_eff

    u_arr = coerce_controls(B, controls, n_rows, label="controls")
    if u_arr is not None:
        n_ctrl = int(u_arr.shape[1])
        if control_names is not None:
            if len(control_names) != n_ctrl:
                raise ValueError(f"Expected {n_ctrl} `control_names`, got {len(control_names)}.")
            c_names = tuple(str(x) for x in control_names)
        else:
            c_names = tuple(f"u{c}" for c in range(n_ctrl))
    else:
        n_ctrl = 0
        c_names = ()
    return t_arr, dt_eff, is_uniform, u_arr, n_ctrl, c_names


def infer_default_k(
    k_requested: Optional[int],
    k_candidates: Optional[tuple[int, ...]],
    eff_so: Optional[str],
    names: tuple[str, ...],
    mats: Sequence[Any],
    resolved_units: Mapping[str, tuple[NormalizedUnit, ...]],
    n_rows: int,
    max_dim: MaxDimSpec = "auto",
) -> Optional[int]:
    """Resolve square physical state dimension `k_fit` when `k` and `k_candidates` are unspecified."""
    if k_requested is not None or k_candidates is not None:
        return k_requested
    n_eff = max(2, n_rows - 1)
    if eff_so is not None:
        sw_i = names.index(eff_so)
        if not any(isinstance(u, Periodic) for u in resolved_units[eff_so]):
            d_sw = int(mats[sw_i].shape[1])
            eff_dims: list[int] = []
            for idx_m, n_m in enumerate(names):
                u_m = resolved_units[n_m]
                has_per = any(isinstance(u, Periodic) for u in u_m)
                d_int = sum(2 if isinstance(u, Periodic) else 1 for u in u_m)
                r_c = None if idx_m == sw_i else target_compressed_rank(d_int, has_per, n_eff, max_dim)
                eff_dims.append(r_c if r_c is not None else d_int)
            if d_sw <= 16 and (sum(eff_dims) - max(eff_dims)) >= d_sw and n_rows >= 3 * d_sw:
                return d_sw
        return None
    same_shape = len({int(m.shape[1]) for m in mats}) == 1
    no_per = all(not any(isinstance(u, Periodic) for u in resolved_units[n]) for n in names)
    d0 = int(mats[0].shape[1])
    if (
        same_shape
        and no_per
        and d0 <= 16
        and n_rows >= 3 * d0
        and target_compressed_rank(d0, False, n_eff, max_dim) is None
    ):
        return d0
    return None


def execute_smooth(
    model: "MultiObserverDynamics",
    subset_views: Mapping[str, ObserverInput],
    *,
    runs: Optional[Sequence[object]] = None,
    student_t_df: Optional[float] = None,
    nan_policy: Optional[str] = None,
    as_tensor: bool = False,
    controls: Optional[Any] = None,
) -> SmoothResult:
    """Execute RTS Kalman smoother over `subset_views` on CPU or CUDA."""
    if model.calculus_ is None:
        raise RuntimeError("Call `.fit()` before `.smooth()`.")
    eff_nan = model.nan_policy if nan_policy is None else validate_nan_policy(nan_policy)
    df = validate_student_t_df(student_t_df) if student_t_df is not None else model.student_t_df
    B = model.calculus_._active_backend(subset_views, as_tensor=as_tensor)
    with B.context():
        sub_b = unwrap_subset_views(
            B, subset_views, model.calculus_.units_, allow_nan=(eff_nan == "marginalize")
        )
        n_rows = int(next(iter(sub_b.values())).shape[0])
        run_slices = parse_run_slices(runs, n_rows)

        u_arr: Optional[np.ndarray] = None
        if model.n_controls_ > 0:
            if controls is None:
                raise ValueError(f"Model expects `controls` with {model.n_controls_} column(s).")
            u_arr = coerce_controls(B, controls, n_rows, expected_cols=model.n_controls_, label="controls")

        j_obs, h_obs = compute_poe_info(B, model.calculus_, sub_b, latent_ref=None, df=None)
        ms, ps = run_rts_full(
            j_obs, h_obs, run_slices, u_arr, model.F_, model.B_, model.c_, model.Q_, model.mu0_, model.P0_
        )
        if df is not None:
            for _ in range(3):
                j_obs, h_obs = compute_poe_info(
                    B, model.calculus_, sub_b, latent_ref=ms, latent_cov_ref=ps, df=df
                )
                ms, ps = run_rts_full(
                    j_obs, h_obs, run_slices, u_arr, model.F_, model.B_, model.c_, model.Q_, model.mu0_, model.P0_
                )

        ms_b, ps_b = B.asarray(ms), B.asarray(ps)
        off_b = B.asarray(model.state_mean_offset_)
        load_b = B.asarray(model.state_loading_)
        z_mean_b = off_b[None, :] + ms_b @ load_b.T
        z_var_b = B.sum(B.matmul(ps_b, load_b.T) * load_b.T[None, :, :], axis=1)
        z_std_b = B.sqrt(B.clip(z_var_b, min_val=1e-24))

        return SmoothResult(
            latent_mean=B.to_output(ms_b, as_tensor=as_tensor),
            latent_cov=B.to_output(ps_b, as_tensor=as_tensor),
            state_mean=B.to_output(z_mean_b, as_tensor=as_tensor),
            state_std=B.to_output(z_std_b, as_tensor=as_tensor),
            state_names=model.state_names_,
            state_units=model.state_units_,
        )


def execute_reconstruct_smoothed(
    model: "MultiObserverDynamics",
    subset_views: Mapping[str, ObserverInput],
    target: str,
    *,
    runs: Optional[Sequence[object]] = None,
    student_t_df: Optional[float] = None,
    nan_policy: Optional[str] = None,
    as_tensor: bool = False,
    controls: Optional[Any] = None,
) -> Any:
    """Reconstruct `target` observer in native physical units from RTS-smoothed trajectories."""
    if model.calculus_ is None:
        raise RuntimeError("Call `.fit()` before `.reconstruct_smoothed()`.")
    if target not in model.calculus_._name_to_idx:
        raise KeyError(
            f"Unknown target observer {target!r}; fitted observers are {model.calculus_.observer_names_}."
        )
    B = model.calculus_._active_backend(subset_views, as_tensor=as_tensor)
    sm = execute_smooth(
        model, subset_views, runs=runs, student_t_df=student_t_df,
        nan_policy=nan_policy, as_tensor=B.is_torch, controls=controls,
    )
    with B.context():
        mn_b, _, _ = decode_latent_to_observer(
            B, model.calculus_, B.asarray(sm.latent_mean), B.asarray(sm.latent_cov), target
        )
        return B.to_output(mn_b, as_tensor=as_tensor)


def execute_forecast(
    model: "MultiObserverDynamics",
    history_views: Optional[Mapping[str, ObserverInput]],
    horizon: Optional[int],
    *,
    mode: Optional[str] = None,
    n_ensemble: int = 64,
    seed: int = 0,
    clamp_manifold: bool = True,
    student_t_df: Optional[float] = None,
    nan_policy: Optional[str] = None,
    as_tensor: bool = False,
    dt: Optional[float] = None,
    t_start: Optional[float] = None,
    recent_controls: Optional[Any] = None,
    future_controls: Optional[Any] = None,
    recent_views: Optional[Mapping[str, ObserverInput]] = None,
) -> ForecastResult:
    """Filter recent history and extrapolate `horizon` steps ahead with antithetic ensemble & ManifoldGuard."""
    if model.calculus_ is None or model.guard_ is None:
        raise RuntimeError("Call `.fit()` before `.forecast()`.")
    if history_views is not None and recent_views is not None:
        raise ValueError("Pass either `history_views` or `recent_views`, not both.")
    eff_views = history_views if history_views is not None else recent_views
    if eff_views is None or horizon is None:
        raise TypeError("`forecast` requires `history_views` and `horizon`.")
    if isinstance(horizon, bool) or int(horizon) < 1:
        raise ValueError(f"`horizon` must be >= 1, got {horizon!r}.")
    if isinstance(n_ensemble, bool) or int(n_ensemble) < 2:
        raise ValueError(f"`n_ensemble` must be >= 2, got {n_ensemble!r}.")

    h_steps = int(horizon)
    step_dt = float(dt) if dt is not None else model.dt_
    if isinstance(dt, bool) or not np.isfinite(step_dt) or step_dt <= 0.0:
        raise ValueError(f"`dt` must be > 0, got {dt!r}.")

    if mode is None or mode == "auto":
        use_mode = model.selected_mode_
    elif mode == "linear":
        use_mode = "linear"
    elif mode == "sindy":
        if model.sindy_xi_ is None or model.sindy_q_rate_ is None:
            raise ValueError("Model was fitted with `mode='linear'`; cannot forecast with `mode='sindy'`.")
        use_mode = "sindy"
    else:
        raise ValueError(f"`mode` must be None, 'auto', 'linear', or 'sindy', got {mode!r}.")

    sm = execute_smooth(
        model, eff_views, student_t_df=student_t_df, nan_policy=nan_policy, as_tensor=False, controls=recent_controls
    )
    B = model.calculus_._active_backend(eff_views, as_tensor=as_tensor)
    with B.context():
        n_hist = int(sm.latent_mean.shape[0])
        t0 = float(t_start) if t_start is not None else float(n_hist - 1) * model.dt_
        t_future = t0 + np.arange(1, h_steps + 1, dtype=np.float64) * step_dt
        t_grid = np.concatenate([[t0], t_future])

        u_fut: Optional[np.ndarray] = None
        if model.n_controls_ > 0:
            if future_controls is None:
                raise ValueError(f"Model expects `future_controls` of shape {(h_steps, model.n_controls_)}.")
            u_fut = coerce_controls(
                B, future_controls, h_steps, expected_cols=model.n_controls_, label="future_controls"
            )

        m_T = np.asarray(sm.latent_mean[-1], dtype=np.float64)
        p_T = np.asarray(sm.latent_cov[-1], dtype=np.float64)
        k = model.calculus_.k_
        warnings_out: list[str] = []
        off_b, load_b, inv_b = B.asarray(model.state_mean_offset_), B.asarray(model.state_loading_), B.asarray(model.state_inv_)

        if use_mode == "sindy" and model.sindy_xi_ is not None and model.sindy_q_rate_ is not None:
            rng = np.random.default_rng(int(seed))
            z_T = model.state_mean_offset_ + m_T @ model.state_loading_.T
            cov_z_T = model.state_loading_ @ p_T @ model.state_loading_.T
            cov_z_T = 0.5 * (cov_z_T + cov_z_T.T)
            jitter_0 = max(1e-24, float(np.mean(np.diag(cov_z_T))) * 1e-10)
            chol_0 = np.linalg.cholesky(cov_z_T + jitter_0 * np.eye(k, dtype=np.float64))

            q_step = 0.5 * (model.sindy_q_rate_ + model.sindy_q_rate_.T) * step_dt
            vals_q, vecs_q = np.linalg.eigh(q_step)
            chol_q = vecs_q @ np.diag(np.sqrt(np.maximum(0.0, vals_q)))

            n_half = max(8, int(n_ensemble) // 2)
            eps0 = rng.normal(size=(n_half, k))
            eps0 = np.vstack([np.zeros((1, k)), eps0, -eps0])
            n_tot = eps0.shape[0]
            particles_np = z_T[None, :] + eps0 @ chol_0.T
            w_draws = [rng.normal(size=(n_half, k)) for _ in range(h_steps)]
            noise_np = np.stack([np.vstack([np.zeros((1, k)), wh, -wh]) @ chol_q.T for wh in w_draws], axis=0)
            n_sub = max(4, min(256, int(math.ceil(4.0 * step_dt / max(1e-12, model.dt_)))))

            z_traj_b, any_div = rk4_rollout(
                B,
                B.asarray(particles_np),
                t_grid,
                B.asarray(model.sindy_xi_),
                model.poly_degree,
                B.asarray(u_fut) if u_fut is not None else None,
                model.state_bound_radius_,
                include_trig=model.include_trig,
                n_substeps=n_sub,
                noise_steps=B.asarray(noise_np),
            )
            if any_div:
                warnings_out.append(
                    "Nonlinear ODE trajectory hit stability safety bound during rollout; clamped runaway particles."
                )
            z_mean_b = B.mean(z_traj_b, axis=1)
            dz_b = z_traj_b - z_mean_b[:, None, :]
            cov_z_b = B.matmul(B.swapaxes(dz_b, 1, 2), dz_b) / float(max(1, n_tot - 1))
            z_std_b = B.sqrt(B.clip(B.batch_diag(cov_z_b), min_val=1e-24))

            s_mean_b = (z_mean_b - off_b[None, :]) @ inv_b.T
            s_cov_b = B.matmul(inv_b[None, :, :], B.matmul(cov_z_b, inv_b.T[None, :, :]))
            s_std_b = B.sqrt(B.clip(B.batch_diag(s_cov_b), min_val=1e-24))
            mode_used = "sindy"
        else:
            if abs(step_dt - model.dt_) <= 1e-6 * model.dt_:
                f_step, b_step, c_step, q_step = model.F_, model.B_, model.c_, model.Q_
            else:
                j_z = model.generator_ct_[1 : 1 + k, :].T
                j_s = model.state_inv_ @ j_z @ model.state_loading_
                f_step = expm(j_s * step_dt)
                scale_dt = step_dt / model.dt_
                b_step, c_step, q_step = model.B_ * scale_dt, model.c_ * scale_dt, model.Q_ * scale_dt

            s_mean_np = np.zeros((h_steps, k), dtype=np.float64)
            s_cov_np = np.zeros((h_steps, k, k), dtype=np.float64)
            cur_m, cur_p = m_T.copy(), p_T.copy()
            for h in range(h_steps):
                u_term = (b_step @ u_fut[h]) if (u_fut is not None and b_step.shape[1] > 0) else 0.0
                cur_m = f_step @ cur_m + u_term + c_step
                nxt_p = f_step @ cur_p @ f_step.T + q_step
                cur_p = 0.5 * (nxt_p + nxt_p.T)
                s_mean_np[h] = cur_m
                s_cov_np[h] = cur_p

            s_mean_b, s_cov_b = B.asarray(s_mean_np), B.asarray(s_cov_np)
            s_std_b = B.sqrt(B.clip(B.batch_diag(s_cov_b), min_val=1e-24))
            z_mean_b = off_b[None, :] + s_mean_b @ load_b.T
            z_var_b = B.sum(B.matmul(s_cov_b, load_b.T) * load_b.T[None, :, :], axis=1)
            z_std_b = B.sqrt(B.clip(z_var_b, min_val=1e-24))
            mode_used = "linear"

        assert model.guard_.mean_ is not None and model.guard_.prec_ is not None
        g_mu_b = B.asarray(model.guard_.mean_)
        g_pr_b = B.asarray(model.guard_.prec_)
        g_rad = float(model.guard_.radius_)
        g_dx = s_mean_b - g_mu_b[None, :]
        mahal_b = B.sqrt(B.clip(B.sum((g_dx @ g_pr_b) * g_dx, axis=1), min_val=0.0))
        mahal_np = B.to_numpy(mahal_b)
        if float(np.max(mahal_np)) > g_rad:
            first_out = int(np.argmax(mahal_np > g_rad)) + 1
            pct = int(round(100.0 * model.guard_.quantile))
            warnings_out.append(
                f"Forecast leaves {pct}% training manifold ellipsoid at step {first_out}/{h_steps} "
                f"(max Mahalanobis {float(np.max(mahal_np)):.2f} > radius {g_rad:.2f})."
            )
            if clamp_manifold:
                g_scale = B.where(mahal_b > g_rad, g_rad / B.clip(mahal_b, min_val=1e-12), 1.0)
                s_mean_b = g_mu_b[None, :] + g_dx * g_scale[:, None]
                z_mean_b = off_b[None, :] + s_mean_b @ load_b.T

        obs_mean: dict[str, Any] = {}
        obs_std: dict[str, Any] = {}
        obs_obs_std: dict[str, Any] = {}
        for o_name in model.calculus_.observer_names_:
            mn_b, sc_b, so_b = decode_latent_to_observer(B, model.calculus_, s_mean_b, s_cov_b, o_name)
            obs_mean[o_name] = B.to_output(mn_b, as_tensor=as_tensor)
            obs_std[o_name] = B.to_output(sc_b, as_tensor=as_tensor)
            obs_obs_std[o_name] = B.to_output(so_b, as_tensor=as_tensor)

        return ForecastResult(
            time=B.to_output(B.asarray(t_future), as_tensor=as_tensor),
            latent_mean=B.to_output(s_mean_b, as_tensor=as_tensor),
            latent_std=B.to_output(s_std_b, as_tensor=as_tensor),
            state_mean=B.to_output(z_mean_b, as_tensor=as_tensor),
            state_std=B.to_output(z_std_b, as_tensor=as_tensor),
            state_names=model.state_names_,
            state_units=model.state_units_,
            observer_mean=obs_mean,
            observer_std=obs_std,
            observer_obs_std=obs_obs_std,
            ood_mahalanobis=B.to_output(mahal_b, as_tensor=as_tensor),
            guard_radius=model.guard_.radius_,
            mode_used=mode_used,
            warnings=tuple(warnings_out),
        )
