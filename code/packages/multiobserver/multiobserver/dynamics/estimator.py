"""Unified CPU/CUDA `MultiObserverDynamics` estimator on `ArrayBackend`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from ..backend import resolve_backend
from ..core import MaxDimSpec, MultiObserverCalculus, validate_max_dim
from ..prep import ManifoldGuard
from ..results import AuditReport, EdgeConnection, ForecastResult, SmoothResult
from ..units import (
    NormalizedUnit,
    ObserverInput,
    UnitSpec,
    check_monotonic_columns,
    resolve_views_and_units,
    validate_nan_policy,
)
from .io import (
    extract_discovered_edges,
    format_equations,
    format_summary,
    load_dynamics_npz,
    save_dynamics_npz,
)
from .kalman import fit_kalman_em, normalize_runs, parse_run_slices, run_rts_full
from .poe import compute_poe_info, fit_student_t_calculus, setup_state_frame, validate_student_t_df
from .rollout import (
    execute_forecast,
    execute_reconstruct_smoothed,
    execute_smooth,
    infer_default_k,
    prepare_time_and_controls,
)
from .selection import compute_coupling_matrix, fit_linear_ct_generator, select_sindy_and_mode


class MultiObserverDynamics:
    """Multi-Observer Dynamical System Identification, RTS Smoothing & Multi-Step Forecasting."""

    def __init__(
        self,
        k: Optional[int] = None,
        *,
        dt: float = 1.0,
        mode: str = "auto",
        poly_degree: int = 2,
        include_trig: bool = False,
        stlsq_thresholds: Optional[Sequence[float]] = None,
        n_subwindows: int = 60,
        state_observer: Optional[str] = None,
        state_witness: Optional[str] = None,
        k_candidates: Optional[Sequence[int]] = None,
        max_dim: MaxDimSpec = "auto",
        n_iter: int = 40,
        em_iter: int = 20,
        reg: float = 1e-4,
        student_t_df: Optional[float] = 5.0,
        nan_policy: str = "raise",
        device: Optional[Any] = None,
        dtype: Optional[Any] = None,
        sindy_threshold: Optional[float] = None,
        sindy_alpha: float = 1e-4,
        guard_quantile: float = 0.99,
    ) -> None:
        if k is not None and (not isinstance(k, (int, np.integer)) or isinstance(k, bool) or int(k) < 1):
            raise ValueError(f"`k` must be None or a positive integer >= 1, got {k!r}.")
        if isinstance(dt, bool) or not np.isfinite(dt) or float(dt) <= 0.0:
            raise ValueError(f"`dt` must be finite and > 0, got {dt!r}.")
        if mode not in ("auto", "linear", "sindy"):
            raise ValueError(f"`mode` must be 'auto', 'linear', or 'sindy', got {mode!r}.")
        if isinstance(poly_degree, bool) or int(poly_degree) not in (1, 2, 3):
            raise ValueError(f"`poly_degree` must be 1, 2, or 3, got {poly_degree!r}.")
        th_tup: Optional[tuple[float, ...]] = None
        if stlsq_thresholds is not None:
            if isinstance(stlsq_thresholds, (str, bytes, bytearray)):
                raise ValueError("`stlsq_thresholds` must be None or a non-empty sequence of finite floats >= 0.")
            th_raw = list(stlsq_thresholds)
            if not th_raw or any(isinstance(x, bool) or not np.isfinite(float(x)) or float(x) < 0.0 for x in th_raw):
                raise ValueError("`stlsq_thresholds` must be None or a non-empty sequence of finite floats >= 0.")
            th_tup = tuple(float(x) for x in th_raw)
        if isinstance(n_subwindows, bool) or int(n_subwindows) < 1:
            raise ValueError(f"`n_subwindows` must be >= 1, got {n_subwindows!r}.")
        if state_observer is not None and state_witness is not None and state_observer != state_witness:
            raise ValueError(
                f"Conflicting `state_observer={state_observer!r}` and `state_witness={state_witness!r}`."
            )
        k_cands: Optional[tuple[int, ...]] = None
        if k_candidates is not None:
            kc_raw = list(k_candidates)
            if not kc_raw or any(not isinstance(x, (int, np.integer)) or isinstance(x, bool) or int(x) < 1 for x in kc_raw):
                raise ValueError("`k_candidates` must be None or a non-empty sequence of positive ints.")
            k_cands = tuple(int(x) for x in kc_raw)
        if isinstance(n_iter, bool) or isinstance(em_iter, bool) or n_iter < 1 or em_iter < 1:
            raise ValueError(f"`n_iter` and `em_iter` must be >= 1, got {(n_iter, em_iter)!r}.")
        if isinstance(reg, bool) or not np.isfinite(reg) or float(reg) <= 0.0:
            raise ValueError(f"`reg` must be finite and > 0, got {reg!r}.")
        df_val = validate_student_t_df(student_t_df)
        if sindy_threshold is not None and (
            isinstance(sindy_threshold, bool) or not np.isfinite(sindy_threshold) or float(sindy_threshold) < 0.0
        ):
            raise ValueError(f"`sindy_threshold` must be None or >= 0, got {sindy_threshold!r}.")
        if isinstance(sindy_alpha, bool) or not np.isfinite(sindy_alpha) or float(sindy_alpha) <= 0.0:
            raise ValueError(f"`sindy_alpha` must be > 0, got {sindy_alpha!r}.")
        if isinstance(guard_quantile, bool) or not (0.0 < float(guard_quantile) <= 1.0):
            raise ValueError(f"`guard_quantile` must be in (0, 1], got {guard_quantile!r}.")

        self.k = int(k) if k is not None else None
        self.dt = float(dt)
        self.mode = mode
        self.poly_degree = int(poly_degree)
        self.include_trig = bool(include_trig)
        self.stlsq_thresholds: Optional[tuple[float, ...]] = th_tup
        self.n_subwindows = int(n_subwindows)
        self.state_observer: Optional[str] = state_observer if state_observer is not None else state_witness
        self._init_state_observer: Optional[str] = self.state_observer
        self.k_candidates = k_cands
        self.max_dim: MaxDimSpec = validate_max_dim(max_dim)
        self.n_iter = int(n_iter)
        self.em_iter = int(em_iter)
        self.reg = float(reg)
        self.student_t_df = df_val
        self.nan_policy = validate_nan_policy(nan_policy)
        self.device = device
        self.dtype = dtype
        self.sindy_threshold = float(sindy_threshold) if sindy_threshold is not None else None
        self.sindy_alpha = float(sindy_alpha)
        self.guard_quantile = float(guard_quantile)

        self.calculus_: Optional[MultiObserverCalculus] = None
        self.guard_: Optional[ManifoldGuard] = None
        self.k_: int = 0
        self.k_cv_scores_: dict[int, float] = {}
        self.audit_: Optional[AuditReport] = None
        self.observer_names_: tuple[str, ...] = ()
        self.state_observer_: Optional[str] = None
        self.selected_mode_: str = "linear"
        self.dt_: float = self.dt
        self.is_uniform_dt_: bool = True
        self.n_controls_: int = 0
        self.control_names_: tuple[str, ...] = ()

        self.state_names_: tuple[str, ...] = ()
        self.state_units_: tuple[NormalizedUnit, ...] = ()
        self.state_mean_offset_: np.ndarray = np.empty(0, dtype=np.float64)
        self.state_loading_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.state_inv_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.state_bound_radius_: float = 100.0

        self.F_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.B_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.c_: np.ndarray = np.empty(0, dtype=np.float64)
        self.Q_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.mu0_: np.ndarray = np.empty(0, dtype=np.float64)
        self.P0_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.generator_ct_: np.ndarray = np.empty((0, 0), dtype=np.float64)

        self.sindy_xi_: Optional[np.ndarray] = None
        self.sindy_terms_: tuple[str, ...] = ()
        self.sindy_threshold_: float = 0.0
        self.sindy_q_rate_: Optional[np.ndarray] = None
        self.rollout_r2_: dict[str, float] = {}
        self.rollout_bic_: dict[str, float] = {}
        self.coupling_matrix_: np.ndarray = np.empty((0, 0), dtype=np.float64)

    @property
    def state_witness(self) -> Optional[str]:
        """Compatibility alias for `state_observer`."""
        return self.state_observer

    @property
    def witness_names_(self) -> tuple[str, ...]:
        """Compatibility alias for `observer_names_`."""
        return self.observer_names_

    def fit(
        self,
        views: Mapping[str, ObserverInput],
        *,
        units: Optional[Mapping[str, UnitSpec]] = None,
        runs: Optional[Sequence[object]] = None,
        state_names: Optional[Sequence[str]] = None,
        rho_threshold: float = 0.35,
        allow_monotonic: bool = False,
        warn_underdetermined: bool = False,
        time: Optional[Any] = None,
        controls: Optional[Any] = None,
        control_names: Optional[Sequence[str]] = None,
        state_observer: Optional[str] = None,
        state_witness: Optional[str] = None,
    ) -> "MultiObserverDynamics":
        """Fit Multi-Observer observation model, Kalman/RTS-EM smoother, and optional Weak-SINDy ODEs."""
        if len(views) < 2:
            raise ValueError("`MultiObserverDynamics.fit` requires at least 2 observers.")
        if state_observer is not None and state_witness is not None and state_observer != state_witness:
            raise ValueError(
                f"Conflicting `state_observer={state_observer!r}` and `state_witness={state_witness!r}`."
            )
        arg_so = state_observer if state_observer is not None else state_witness
        if arg_so is not None and self._init_state_observer is not None and arg_so != self._init_state_observer:
            raise ValueError(
                f"`fit(state_observer={arg_so!r})` conflicts with `self.state_observer={self._init_state_observer!r}`."
            )
        eff_so = arg_so if arg_so is not None else self._init_state_observer

        eff_dtype = "float64" if self.dtype is None else self.dtype
        B = resolve_backend(self.device, eff_dtype, inputs=(views, time, controls))
        allow_nan = self.nan_policy == "marginalize"

        with B.context():
            names, mats, resolved_units = resolve_views_and_units(B, views, units, allow_nan=allow_nan)
            any_nan_dyn = any(not B.all(B.isfinite(m)) for m in mats)
            n_rows = int(mats[0].shape[0])
            if n_rows < 6:
                raise ValueError(f"`MultiObserverDynamics.fit` requires at least 6 time steps, got {n_rows}.")

            run_slices = parse_run_slices(runs, n_rows)
            if all(len(ix) < 3 for ix in run_slices):
                raise ValueError("At least one trajectory run must have >= 3 time steps.")

            (
                t_arr,
                self.dt_,
                self.is_uniform_dt_,
                u_arr,
                self.n_controls_,
                self.control_names_,
            ) = prepare_time_and_controls(B, n_rows, run_slices, self.dt, time, controls, control_names)

            if eff_so is not None and eff_so not in names:
                raise KeyError(f"Unknown `state_observer={eff_so!r}`; available observers are {names}.")
            self.state_observer = eff_so
            self.state_observer_ = eff_so

            k_fit = infer_default_k(
                self.k, self.k_candidates, eff_so, names, mats, resolved_units, n_rows, max_dim=self.max_dim
            )
            mat_views = {n: mats[i] for i, n in enumerate(names)}
            if self.student_t_df is None or any_nan_dyn:
                if not allow_monotonic:
                    clean_r = normalize_runs(runs, n_rows)
                    g_mono = B.group_index(clean_r, n_rows) if clean_r is not None else None
                    check_monotonic_columns(B, mats, names, resolved_units, g_mono)
                calc = MultiObserverCalculus(
                    k=k_fit, k_candidates=self.k_candidates, max_dim=self.max_dim,
                    n_iter=self.n_iter, reg=self.reg, student_t_df=self.student_t_df,
                    nan_policy=self.nan_policy, device=self.device, dtype=eff_dtype,
                )._fit_internal(
                    mat_views, units=resolved_units, rho_threshold=rho_threshold,
                    allow_monotonic=True, warn_underdetermined=warn_underdetermined,
                    _target=eff_so, _keep_target_in_observers=True,
                )
                calc.k = self.k
            else:
                calc = fit_student_t_calculus(
                    B, names, mats, resolved_units, runs=runs, k_requested=self.k,
                    k_fit=k_fit, k_candidates=self.k_candidates, max_dim=self.max_dim,
                    n_iter=self.n_iter, reg=self.reg, student_t_df=self.student_t_df,
                    nan_policy=self.nan_policy, device=self.device, eff_dtype=eff_dtype,
                    state_observer=eff_so, rho_threshold=rho_threshold,
                    allow_monotonic=allow_monotonic, warn_underdetermined=warn_underdetermined,
                )

            self.calculus_ = calc
            self.k_, self.k_cv_scores_ = calc.k_, dict(calc.k_cv_scores_)
            self.audit_, self.observer_names_ = calc.audit_, calc.observer_names_
            (
                self.state_mean_offset_, self.state_loading_, self.state_inv_,
                self.state_units_, self.state_names_,
            ) = setup_state_frame(calc, names, mats, state_observer=eff_so, state_names=state_names)

            j_obs, h_obs = compute_poe_info(B, calc, mat_views, latent_ref=None, df=None)
            f_mat, b_mat, c_vec, q_mat, mu0, p0 = fit_kalman_em(
                j_obs, h_obs, run_slices, u_arr, em_iter=self.em_iter
            )
            if self.student_t_df is not None:
                for _ in range(3):
                    ms_ref, ps_ref = run_rts_full(
                        j_obs, h_obs, run_slices, u_arr, f_mat, b_mat, c_vec, q_mat, mu0, p0
                    )
                    j_obs, h_obs = compute_poe_info(
                        B, calc, mat_views, latent_ref=ms_ref, latent_cov_ref=ps_ref, df=self.student_t_df
                    )
                    f_mat, b_mat, c_vec, q_mat, mu0, p0 = fit_kalman_em(
                        j_obs, h_obs, run_slices, u_arr, em_iter=max(10, self.em_iter // 2)
                    )

            self.F_, self.B_, self.c_, self.Q_, self.mu0_, self.P0_ = f_mat, b_mat, c_vec, q_mat, mu0, p0
            m_smooth, _ = run_rts_full(
                j_obs, h_obs, run_slices, u_arr, f_mat, b_mat, c_vec, q_mat, mu0, p0
            )
            self.guard_ = ManifoldGuard(
                quantile=self.guard_quantile, device=self.device, dtype=eff_dtype
            ).fit(B.asarray(m_smooth))

            z_smooth = self.state_mean_offset_[None, :] + m_smooth @ self.state_loading_.T
            max_z_norm = float(np.max(np.linalg.norm(z_smooth, axis=1)))
            self.state_bound_radius_ = max_z_norm * 12.0 if max_z_norm > 1e-12 else 25.0
            self.generator_ct_ = fit_linear_ct_generator(
                z_smooth, u_arr, t_arr, self.dt_, run_slices,
                self.state_names_, self.control_names_, n_subwindows=self.n_subwindows,
            )

            if self.mode in ("auto", "sindy"):
                (
                    self.selected_mode_, self.sindy_xi_, self.sindy_terms_,
                    self.sindy_threshold_, self.sindy_q_rate_, self.rollout_r2_, self.rollout_bic_,
                ) = select_sindy_and_mode(
                    j_obs=j_obs, h_obs=h_obs, z_smooth=z_smooth, u_arr=u_arr, t_arr=t_arr,
                    dt=self.dt_, run_slices=run_slices, mode=self.mode, poly_degree=self.poly_degree,
                    include_trig=self.include_trig, stlsq_thresholds=self.stlsq_thresholds,
                    sindy_threshold=self.sindy_threshold, sindy_alpha=self.sindy_alpha,
                    n_subwindows=self.n_subwindows, em_iter=self.em_iter,
                    state_names=self.state_names_, control_names=self.control_names_,
                    state_mean_offset=self.state_mean_offset_, state_loading=self.state_loading_,
                    state_inv=self.state_inv_, state_bound_radius=self.state_bound_radius_,
                )
            else:
                self.selected_mode_ = "linear"
                self.sindy_xi_, self.sindy_terms_, self.sindy_q_rate_ = None, (), None
                self.rollout_r2_, self.rollout_bic_ = {}, {}

            self.coupling_matrix_ = compute_coupling_matrix(
                z_smooth, self.state_loading_, self.F_, self.state_inv_,
                self.selected_mode_, self.sindy_xi_, self.poly_degree,
                self.include_trig, self.n_controls_, self.state_names_, self.control_names_, u_arr=u_arr,
            )
            return self

    def smooth(
        self,
        subset_views: Mapping[str, ObserverInput],
        *,
        runs: Optional[Sequence[object]] = None,
        student_t_df: Optional[float] = None,
        nan_policy: Optional[str] = None,
        as_tensor: bool = False,
        controls: Optional[Any] = None,
    ) -> SmoothResult:
        """Run RTS Kalman smoother over any observer subset (supporting MAR NaNs & Student-t_nu glitches)."""
        return execute_smooth(
            self, subset_views, runs=runs, student_t_df=student_t_df,
            nan_policy=nan_policy, as_tensor=as_tensor, controls=controls,
        )

    def reconstruct_smoothed(
        self,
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
        return execute_reconstruct_smoothed(
            self, subset_views, target, runs=runs, student_t_df=student_t_df,
            nan_policy=nan_policy, as_tensor=as_tensor, controls=controls,
        )

    def forecast(
        self,
        history_views: Optional[Mapping[str, ObserverInput]] = None,
        horizon: Optional[int] = None,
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
        return execute_forecast(
            self, history_views, horizon, mode=mode, n_ensemble=n_ensemble,
            seed=seed, clamp_manifold=clamp_manifold, student_t_df=student_t_df,
            nan_policy=nan_policy, as_tensor=as_tensor, dt=dt, t_start=t_start,
            recent_controls=recent_controls, future_controls=future_controls, recent_views=recent_views,
        )

    def discovered_edges(
        self, tol: float = 1e-8, *, min_effect: Optional[float] = None
    ) -> tuple[EdgeConnection, ...]:
        """Return directed dynamical connections (`source -> target`) exceeding `tol`."""
        return extract_discovered_edges(self, tol=tol, min_effect=min_effect)

    def equations(self, precision: int = 4, min_abs: float = 1e-8) -> list[str]:
        """Return human-readable discovered ODE or discrete state-space equations."""
        return format_equations(self, precision=precision, min_abs=min_abs)

    def summary(self) -> str:
        """Return compact model summary and discovered equations."""
        return format_summary(self)

    def save_npz(self, path: Union[str, Path]) -> Path:
        """Persist fitted model to `.npz` (`allow_pickle=False`) and return resolved `Path`."""
        return save_dynamics_npz(self, path)

    @classmethod
    def load_npz(
        cls, path: Union[str, Path], *, device: Optional[Any] = None, dtype: Optional[Any] = None
    ) -> "MultiObserverDynamics":
        """Load `MultiObserverDynamics` (or legacy `MultiWitnessDynamics`) `.npz` archive onto `device`."""
        return load_dynamics_npz(cls, path, device=device, dtype=dtype)
