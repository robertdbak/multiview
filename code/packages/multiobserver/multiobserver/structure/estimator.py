"""Unified CPU/CUDA Structural & Causal Connection Discovery (`MultiObserverStructure`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from ..backend import resolve_backend
from ..core import MaxDimSpec, MultiObserverCalculus, target_compressed_rank, validate_max_dim
from ..results import AuditReport, EdgeConnection, InterventionResult
from ..units import (
    NormalizedUnit,
    ObserverInput,
    Periodic,
    UnitSpec,
    resolve_views_and_units,
    validate_nan_policy,
)
from .covariance import (
    berkson_loading,
    fit_clean_moments_and_graph,
    within_group_posterior_cov,
)
from .intervene import execute_intervention
from .io import (
    finalize_structural_sem,
    format_structure_summary,
    load_structure_npz,
    parse_external_variables,
    save_structure_npz,
    validate_structure_params,
)


class MultiObserverStructure:
    """Discover clean variable connections and Pearl `do()` effects from multi-observer data."""

    def __init__(
        self,
        k: Optional[int] = None,
        *,
        alpha: float = 0.01,
        max_cond_set: int = 3,
        mode: str = "auto",
        lingam_threshold: Optional[float] = None,
        invariance_threshold: Optional[float] = None,
        reference_observer: Optional[str] = None,
        reference_witness: Optional[str] = None,
        k_candidates: Optional[Sequence[int]] = None,
        max_dim: MaxDimSpec = "auto",
        n_iter: int = 40,
        reg: float = 1e-4,
        student_t_df: Optional[float] = None,
        nan_policy: str = "raise",
        device: Optional[Any] = None,
        dtype: Optional[Any] = None,
        alpha_ci: Optional[float] = None,
        orientation: Optional[str] = None,
        sparsity_alpha: Union[str, float] = "auto",
        edge_threshold: Optional[float] = None,
        ebic_gamma: float = 0.25,
    ) -> None:
        eff_alpha, eff_mode, eff_ref = validate_structure_params(
            k=k, alpha=alpha, alpha_ci=alpha_ci, max_cond_set=max_cond_set, mode=mode,
            orientation=orientation, lingam_threshold=lingam_threshold,
            invariance_threshold=invariance_threshold, reference_observer=reference_observer,
            reference_witness=reference_witness, sparsity_alpha=sparsity_alpha,
            edge_threshold=edge_threshold, ebic_gamma=ebic_gamma,
            n_iter=n_iter, reg=reg, student_t_df=student_t_df,
        )
        self.k = int(k) if k is not None else None
        self.alpha = eff_alpha
        self.max_cond_set = int(max_cond_set)
        self.mode = eff_mode
        self.lingam_threshold: Optional[float] = float(lingam_threshold) if lingam_threshold is not None else None
        self.invariance_threshold: Optional[float] = (
            float(invariance_threshold) if invariance_threshold is not None else None
        )
        self.reference_observer: Optional[str] = eff_ref
        self.k_candidates = tuple(int(x) for x in k_candidates) if k_candidates is not None else None
        self.max_dim: MaxDimSpec = validate_max_dim(max_dim)
        self.n_iter = int(n_iter)
        self.reg = float(reg)
        self.student_t_df = float(student_t_df) if student_t_df is not None else None
        self.nan_policy = validate_nan_policy(nan_policy)
        self.device = device
        self.dtype = dtype
        self.sparsity_alpha: Union[str, float] = "auto" if sparsity_alpha == "auto" else float(sparsity_alpha)
        self.edge_threshold = float(edge_threshold) if edge_threshold is not None else None
        self.ebic_gamma = float(ebic_gamma)

        self.calculus_: Optional[MultiObserverCalculus] = None
        self.reference_observer_: Optional[str] = eff_ref
        self.k_: int = 0
        self.k_cv_scores_: dict[int, float] = {}
        self.audit_: Optional[AuditReport] = None
        self.has_external_variables_: bool = False
        self.variable_names_: tuple[str, ...] = ()
        self.units_: tuple[NormalizedUnit, ...] = ()
        self.sparsity_alpha_: float = 0.0
        self.reliabilities_: np.ndarray = np.empty(0, dtype=np.float64)
        self.var_mean_: np.ndarray = np.empty(0, dtype=np.float64)
        self.var_loading_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.clean_mean_: np.ndarray = np.empty(0, dtype=np.float64)
        self.clean_cov_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.clean_corr_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.precision_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.partial_corr_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.skeleton_: np.ndarray = np.empty((0, 0), dtype=bool)
        self.adjacency_: np.ndarray = np.empty((0, 0), dtype=np.int8)
        self.structural_weights_: Optional[np.ndarray] = None
        self.innovation_var_: Optional[np.ndarray] = None
        self.effect_matrix_: Optional[np.ndarray] = None
        self.causal_order_: Optional[tuple[str, ...]] = None
        self.fully_directed_: bool = False
        self.orientation_sources_: tuple[str, ...] = ()
        self.edges_: tuple[EdgeConnection, ...] = ()

    @property
    def reference_witness(self) -> Optional[str]:
        return self.reference_observer

    @property
    def alpha_ci(self) -> float:
        return self.alpha

    @property
    def orientation(self) -> str:
        return self.mode

    @property
    def observer_names_(self) -> tuple[str, ...]:
        return self.calculus_.observer_names_ if self.calculus_ is not None else ()

    @property
    def witness_names_(self) -> tuple[str, ...]:
        return self.observer_names_

    def fit(
        self,
        views: Mapping[str, ObserverInput],
        variables: Optional[Any] = None,
        *,
        units: Optional[Mapping[str, UnitSpec]] = None,
        groups: Optional[Sequence[object]] = None,
        variable_names: Optional[Sequence[str]] = None,
        variable_units: Optional[UnitSpec] = None,
        reference_observer: Optional[str] = None,
        reference_witness: Optional[str] = None,
        known_roots: Optional[Sequence[str]] = None,
        known_sinks: Optional[Sequence[str]] = None,
        rho_threshold: float = 0.35,
        allow_monotonic: bool = False,
        warn_underdetermined: bool = False,
    ) -> "MultiObserverStructure":
        """Fit Multi-Observer EIV covariance, Conservative PC-Stable CPDAG, and causal orientation."""
        if len(views) < 2:
            raise ValueError("`MultiObserverStructure.fit` requires at least 2 observers in `views`.")
        if reference_observer is not None and reference_witness is not None and reference_observer != reference_witness:
            raise ValueError(
                f"Conflicting `reference_observer={reference_observer!r}` and `reference_witness={reference_witness!r}`."
            )
        fit_ref = reference_observer if reference_observer is not None else reference_witness
        if fit_ref is not None and self.reference_observer is not None and self.reference_observer != fit_ref:
            raise ValueError(
                f"Conflicting `reference_observer`: init={self.reference_observer!r} vs fit={fit_ref!r}."
            )
        eff_ref = fit_ref if fit_ref is not None else self.reference_observer
        self.reference_observer_ = eff_ref

        eff_dtype = "float64" if self.dtype is None else self.dtype
        allow_nan = self.nan_policy == "marginalize"
        B = resolve_backend(self.device, eff_dtype, inputs=(views, variables) if variables is not None else views)
        with B.context():
            names_v, mats_v_b, resolved_units_v = resolve_views_and_units(B, views, units, allow_nan=allow_nan)
            any_nan_v = any(not B.all(B.isfinite(m_b)) for m_b in mats_v_b)
            n_rows = int(mats_v_b[0].shape[0])
            resolved_var_names: Optional[tuple[str, ...]] = (
                tuple(str(v) for v in variable_names) if variable_names is not None else None
            )

            ext_b: Optional[Any] = None
            ext_units: Optional[tuple[NormalizedUnit, ...]] = None
            if variables is not None:
                self.has_external_variables_ = True
                ext_b, ext_units, resolved_var_names = parse_external_variables(
                    B, variables, resolved_var_names, variable_units, n_rows
                )
                p_vars = int(ext_b.shape[1])
            else:
                self.has_external_variables_ = False
                if eff_ref is not None:
                    if eff_ref not in names_v:
                        raise KeyError(f"Unknown `reference_observer={eff_ref!r}`; got {names_v}.")
                    if any(isinstance(u, Periodic) for u in resolved_units_v[eff_ref]):
                        raise ValueError(f"`reference_observer={eff_ref!r}` contains Periodic channels.")
                    p_vars = int(mats_v_b[names_v.index(eff_ref)].shape[1])
                else:
                    same_shape = len({int(m.shape[1]) for m in mats_v_b}) == 1
                    no_periodic = all(not any(isinstance(u, Periodic) for u in resolved_units_v[n]) for n in names_v)
                    p_vars = int(mats_v_b[0].shape[1]) if (same_shape and no_periodic and int(mats_v_b[0].shape[1]) <= 32) else 0

            clean_groups = list(groups) if groups is not None else None
            g_idx = B.group_index(clean_groups, n_rows) if clean_groups is not None else None
            k_fit = self.k
            if k_fit is None and self.k_candidates is None and p_vars >= 2:
                use_hier_est = g_idx is not None and g_idx.n_groups >= 2 and n_rows > g_idx.n_groups
                n_eff_est = max(2, (n_rows - g_idx.n_groups) if (use_hier_est and g_idx is not None) else (n_rows - 1))
                targ_i = names_v.index(eff_ref) if eff_ref is not None else None
                d_int_est: list[int] = []
                for idx_m, n_m in enumerate(names_v):
                    has_p = any(isinstance(u, Periodic) for u in resolved_units_v[n_m])
                    d_ri = int(mats_v_b[idx_m].shape[1]) + sum(1 for u in resolved_units_v[n_m] if isinstance(u, Periodic))
                    if idx_m != targ_i and not has_p:
                        fin_m = B.isfinite(mats_v_b[idx_m])
                        if B.all(fin_m):
                            rc = target_compressed_rank(d_ri, False, n_eff_est, self.max_dim)
                        else:
                            r_all, r_any = B.all_axis(fin_m, axis=1), B.any_axis(fin_m, axis=1)
                            n_om = int(B.scalar(B.sum(B.to_float(r_all))))
                            rc = (
                                target_compressed_rank(d_ri, False, min(n_eff_est, max(2, n_om - 1)), self.max_dim)
                                if (n_om >= 6 and B.equal(r_all, r_any))
                                else None
                            )
                        if rc is not None:
                            d_ri = rc
                    d_int_est.append(d_ri)
                k_alg = sum(d_int_est) - max(d_int_est)
                n_dof_est = max(
                    2,
                    n_rows - (g_idx.n_groups if g_idx is not None and g_idx.n_groups < n_rows // 2 else 1),
                )
                if k_alg >= p_vars and (n_dof_est - 1) >= p_vars and p_vars <= 32:
                    k_fit = p_vars

            in_views = {n: m for n, m in zip(names_v, mats_v_b)}
            eff_dev = (
                self.device
                if self.device is not None
                else ("torch-cpu" if (B.is_torch and B.device_str == "cpu") else B.device_str)
            )
            calc = MultiObserverCalculus(
                k=k_fit,
                k_candidates=self.k_candidates,
                max_dim=self.max_dim,
                n_iter=self.n_iter,
                reg=self.reg,
                student_t_df=self.student_t_df,
                nan_policy=self.nan_policy,
                device=eff_dev,
                dtype=eff_dtype,
            )._fit_internal(
                in_views,
                units=resolved_units_v,
                groups=clean_groups,
                rho_threshold=rho_threshold,
                allow_monotonic=allow_monotonic,
                warn_underdetermined=warn_underdetermined,
                _target=eff_ref,
                _keep_target_in_observers=True,
            )
            calc.device = self.device
            self.calculus_ = calc
            self.k_ = calc.k_
            self.k_cv_scores_ = dict(calc.k_cv_scores_)
            self.audit_ = calc.audit_

            has_multirow_groups = (
                g_idx is not None
                and calc.psi_B_ is not None
                and g_idx.n_groups >= 2
                and (n_rows - g_idx.n_groups) >= max(12, 2 * max(2, p_vars))
            )

            is_homogeneous_panel = False
            g_w = g_idx if has_multirow_groups else None
            if ext_b is not None and ext_units is not None:
                s_hat_b, cov_b, _, _, _, _ = calc._infer_backend(
                    B, in_views, groups=clean_groups, ungrouped=(clean_groups is None), ood_scale=False, nan_policy=self.nan_policy
                )
                cov_post_global = np.asarray(B.to_numpy(cov_b if cov_b.ndim == 2 else B.mean(cov_b, axis=0)), dtype=np.float64)
                cov_w_post = within_group_posterior_cov(B, calc, in_views, g_w, exclude=None)
                mu_z, a_z = berkson_loading(B, ext_b, s_hat_b, g_w)
                u_z = ext_units
            elif eff_ref is not None:
                other_views = {n: in_views[n] for n in names_v if n != eff_ref}
                s_hat_b, cov_b, _, _, _, _ = calc._infer_backend(
                    B, other_views, groups=clean_groups, ungrouped=(clean_groups is None), ood_scale=False, nan_policy=self.nan_policy
                )
                cov_post_global = np.asarray(B.to_numpy(cov_b if cov_b.ndim == 2 else B.mean(cov_b, axis=0)), dtype=np.float64)
                cov_w_post = within_group_posterior_cov(B, calc, in_views, g_w, exclude=eff_ref)
                r_idx = calc._name_to_idx[eff_ref]
                ref_b = mats_v_b[names_v.index(eff_ref)]
                if not B.all(B.isfinite(ref_b)):
                    ref_fill = s_hat_b @ calc._A_b[r_idx].T + calc._means_b[r_idx][None, :]
                    vc_r = calc._compressors_b[r_idx] if r_idx < len(calc._compressors_b) else None
                    if vc_r is not None:
                        ref_fill = vc_r.decode(ref_fill)
                    ref_b = B.where(B.isfinite(ref_b), ref_b, ref_fill)
                mu_z, a_z = berkson_loading(B, ref_b, s_hat_b, g_w)
                u_z = calc.units_[eff_ref]
            else:
                s_hat_b, cov_b, _, _, _, _ = calc._infer_backend(
                    B, in_views, groups=clean_groups, ungrouped=(clean_groups is None), ood_scale=False, nan_policy=self.nan_policy
                )
                cov_post_global = np.asarray(B.to_numpy(cov_b if cov_b.ndim == 2 else B.mean(cov_b, axis=0)), dtype=np.float64)
                cov_w_post = within_group_posterior_cov(B, calc, in_views, g_w, exclude=None)
                same_shape = len({int(m.shape[1]) for m in mats_v_b}) == 1
                same_units = len({calc.units_[n] for n in names_v}) == 1
                no_comp = all(vc is None for vc in calc._compressors)
                no_per = all(not pairs for pairs in calc._periodic_pairs)
                if same_shape and same_units and no_comp and no_per:
                    is_homogeneous_panel = True
                    mu_z = np.mean(np.stack(calc.means_, axis=0), axis=0)
                    a_z = np.mean(np.stack(calc.A_, axis=0), axis=0)
                    u_z = calc.units_[names_v[0]]
                else:
                    if calc.k_ < 2:
                        raise ValueError(
                            "Shared latent rank `k_ == 1` has only 1 coordinate; pass `variables=...`, "
                            "`reference_observer=...`, or `k >= 2`."
                        )
                    mu_z = np.zeros(calc.k_, dtype=np.float64)
                    a_z = np.eye(calc.k_, dtype=np.float64)
                    u_z = ("latent",) * calc.k_

            p = len(mu_z)
            if p < 2:
                raise ValueError(f"Need at least 2 variables to analyze connections, got {p}.")
            if resolved_var_names is None:
                resolved_var_names = tuple(f"v{j}" for j in range(p))
            elif len(resolved_var_names) != p:
                raise ValueError(f"Expected {p} `variable_names`, got {len(resolved_var_names)}.")

            self.variable_names_ = resolved_var_names
            self.units_ = u_z
            self.var_mean_ = mu_z
            self.var_loading_ = a_z

            has_multirow_groups = (
                g_idx is not None
                and calc.psi_B_ is not None
                and g_idx.n_groups >= 2
                and (n_rows - g_idx.n_groups) >= max(12, 2 * p)
            )
            if bool(has_multirow_groups) != (g_w is not None):
                excl = eff_ref if (ext_b is None and eff_ref is not None) else None
                cov_w_post = within_group_posterior_cov(B, calc, in_views, g_idx if has_multirow_groups else None, exclude=excl)
            fit_clean_moments_and_graph(
                self, B, calc, in_views, mats_v_b, s_hat_b, cov_post_global, cov_w_post,
                g_idx, clean_groups, has_multirow_groups, is_homogeneous_panel, any_nan_v, eff_ref, known_roots, known_sinks,
            )
            finalize_structural_sem(self)
            return self

    def denoise(
        self,
        subset_views: Mapping[str, ObserverInput],
        *,
        groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False,
        student_t_df: Optional[float] = None,
        nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> Any:
        """Project any subset of observers onto clean denoised variables `(N, P)` in physical units."""
        if self.calculus_ is None:
            raise RuntimeError("Call `.fit()` before `.denoise()`.")
        B = self.calculus_._active_backend(subset_views, as_tensor=as_tensor)
        with B.context():
            lat, _, _, _, _, _ = self.calculus_._infer_backend(
                B, subset_views, groups=groups, ungrouped=ungrouped,
                student_t_df=student_t_df, ood_scale=False, nan_policy=nan_policy,
            )
            out = B.asarray(self.var_mean_)[None, :] + lat @ B.asarray(self.var_loading_).T
            return B.to_output(out, as_tensor=as_tensor)

    def intervene(
        self,
        do: Optional[Mapping[str, Any]] = None,
        *,
        given: Optional[Mapping[str, Any]] = None,
        mode: Optional[str] = None,
        n_samples: int = 0,
        seed: int = 0,
        as_tensor: bool = False,
        interventions: Optional[Mapping[str, Any]] = None,
    ) -> InterventionResult:
        """Predict variable values under Pearl `do(z_D = v_D)` and/or conditional `z_G = v_G`."""
        return execute_intervention(
            self, do=do, given=given, mode=mode, n_samples=n_samples,
            seed=seed, as_tensor=as_tensor, interventions=interventions,
        )

    def summary(self) -> str:
        return format_structure_summary(self)

    def save_npz(self, path: Union[str, Path]) -> Path:
        return save_structure_npz(self, path)

    @classmethod
    def load_npz(
        cls,
        path: Union[str, Path],
        *,
        device: Optional[Any] = None,
        dtype: Optional[Any] = None,
    ) -> "MultiObserverStructure":
        return load_structure_npz(cls, path, device=device, dtype=dtype)
