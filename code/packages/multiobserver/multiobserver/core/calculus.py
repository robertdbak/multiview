"""Unified 4-Step Multi-Observer Data-Analysis Calculus (`MultiObserverCalculus`).

Executes identically across pure-NumPy CPU (`device=None` / `'cpu'`) and `torch.cuda` GPU
(`device='cuda'` / `'auto'` / `torch.Tensor` inputs) with zero duplicated math.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union
import warnings

import numpy as np

from ..backend import ArrayBackend, resolve_backend
from ..prep import ManifoldGuard
from ..results import AuditReport, InferenceResult
from ..units import (
    LazyMatrix2D,
    NormalizedUnit,
    ObserverInput,
    UnitSpec,
    check_monotonic_columns,
    resolve_observer_scale_policy,
    resolve_views_and_units,
    validate_exposure_policy,
    validate_nan_policy,
    validate_scale_policy,
)
from .audit import audit_observers
from .compression import MaxDimSpec, ViewCompressor, fit_panel_view_compressors, validate_max_dim
from .export import export_linear_weights
from .fit_hier import fit_two_level_mpcca_core
from .fit_lazy import fit_single_level_from_ops, fit_two_level_from_ops
from .fit_single import fit_mpcca_core
from .group_align import compute_fisher_sqrt, fit_group_poe_calibration, infer_aligned_calculus
from .lazy_ops import LazyViewOp, prepare_encoded_view
from .posteriors import (
    extract_shared_basis,
    infer_calculus,
    infer_calculus_backend,
    reconstruct_calculus,
    sample_calculus_trajectories,
    steer_observer_state,
)
from .rank_selection import select_k_loo_r2
from .serialization import (
    export_calculus_bundle,
    load_calculus_npz,
    resolve_active_backend,
    save_calculus_npz,
    sync_backend_to_host,
    sync_host_to_backend,
)


class MultiObserverCalculus:
    """Unified 4-step Multi-Observer Data-Analysis Calculus (CPU NumPy + optional CUDA cuBLAS/cuSOLVER)."""

    def __init__(
        self,
        k: Optional[int] = None,
        *,
        k_candidates: Optional[Sequence[int]] = None,
        max_dim: MaxDimSpec = "auto",
        scale_policy: Optional[Union[str, Mapping[str, str]]] = None,
        exposure: Union[str, Mapping[str, str]] = "none",
        n_iter: int = 40,
        reg: float = 1e-4,
        student_t_df: Optional[float] = None,
        nan_policy: str = "raise",
        device: Optional[Any] = None,
        dtype: Any = "float64",
    ) -> None:
        if k is not None and (not isinstance(k, (int, np.integer)) or isinstance(k, bool) or int(k) < 1):
            raise ValueError(f"`k` must be None or a positive integer >= 1, got {k!r}.")
        max_dim_val = validate_max_dim(max_dim)
        nan_pol = validate_nan_policy(nan_policy)
        sp_val = (
            {str(ok): validate_scale_policy(ov) for ok, ov in scale_policy.items()}
            if isinstance(scale_policy, Mapping)
            else (validate_scale_policy(scale_policy) if scale_policy is not None else None)
        )
        exp_val = (
            {str(ok): validate_exposure_policy(ov) for ok, ov in exposure.items()}
            if isinstance(exposure, Mapping)
            else validate_exposure_policy(exposure)
        )
        if n_iter < 1:
            raise ValueError(f"`n_iter` must be >= 1, got {n_iter!r}.")
        if not np.isfinite(reg) or reg <= 0.0:
            raise ValueError(f"`reg` must be finite and > 0, got {reg!r}.")
        if student_t_df is not None and (not np.isfinite(student_t_df) or student_t_df <= 0.0):
            raise ValueError(f"`student_t_df` must be None or > 0, got {student_t_df!r}.")

        self.k = int(k) if k is not None else None
        self.k_candidates = tuple(int(x) for x in k_candidates) if k_candidates is not None else None
        self.max_dim: MaxDimSpec = max_dim_val
        self.scale_policy = sp_val
        self.exposure = exp_val
        self.n_iter = int(n_iter)
        self.reg = float(reg)
        self.student_t_df = float(student_t_df) if student_t_df is not None else None
        self.nan_policy = nan_pol
        self.device = device
        self.dtype = dtype

        self.k_: int = int(k) if k is not None else 0
        self.k_cv_scores_: dict[int, float] = {}
        self.observer_names_: tuple[str, ...] = ()
        self._name_to_idx: dict[str, int] = {}
        self.units_: dict[str, tuple[NormalizedUnit, ...]] = {}
        self.exposure_policies_: dict[str, str] = {}
        self.exposure_refs_: dict[str, float] = {}
        self._periodic_pairs: list[tuple[tuple[int, int], ...]] = []
        self._compressors: list[Optional[ViewCompressor]] = []
        self.compressed_dims_: dict[str, int] = {}
        self.audit_: Optional[AuditReport] = None

        self.means_: list[np.ndarray] = []
        self.A_: list[np.ndarray] = []
        self.psi_W_: list[np.ndarray] = []
        self.psi_B_: Optional[list[np.ndarray]] = None
        self.Sigma_B_: Optional[np.ndarray] = None
        self.Sigma_PoE_: Optional[np.ndarray] = None
        self.Cov_Pool_: Optional[np.ndarray] = None
        self.psi_inv_: list[np.ndarray] = []
        self.loglik_history_: list[float] = []

        self._B: Optional[ArrayBackend] = None
        self._means_b: list[Any] = []
        self._A_b: list[Any] = []
        self._psi_W_b: list[Any] = []
        self._psi_B_b: Optional[list[Any]] = None
        self._Sigma_B_b: Optional[Any] = None
        self._Sigma_PoE_b: Optional[Any] = None
        self._Cov_Pool_b: Optional[Any] = None
        self._compressors_b: list[Optional[ViewCompressor]] = []

    @property
    def witness_names_(self) -> tuple[str, ...]:
        return self.observer_names_

    @witness_names_.setter
    def witness_names_(self, names: tuple[str, ...]) -> None:
        self.observer_names_ = tuple(names)

    def _sync_backend_to_host(self, B: ArrayBackend) -> None:
        sync_backend_to_host(self, B)

    def _sync_host_to_backend(self, B: Optional[ArrayBackend] = None) -> ArrayBackend:
        return sync_host_to_backend(self, B)

    def _active_backend(self, inputs: Optional[Any] = None, *, as_tensor: bool = False) -> ArrayBackend:
        return resolve_active_backend(self, inputs, as_tensor=as_tensor)

    def fit(
        self,
        views: Mapping[str, ObserverInput],
        *,
        units: Optional[Mapping[str, UnitSpec]] = None,
        groups: Optional[Sequence[object]] = None,
        rho_threshold: float = 0.35,
        allow_monotonic: bool = False,
        warn_underdetermined: bool = False,
    ) -> "MultiObserverCalculus":
        """Fit Step 1 (Audit) and Step 2 (EM-MPCCA / Two-Level Laird-Ware EM)."""
        return self._fit_internal(
            views, units=units, groups=groups, rho_threshold=rho_threshold,
            allow_monotonic=allow_monotonic, warn_underdetermined=warn_underdetermined, _target=None,
        )

    def _fit_internal(
        self,
        views: Mapping[str, ObserverInput],
        *,
        units: Optional[Mapping[str, UnitSpec]] = None,
        groups: Optional[Sequence[object]] = None,
        rho_threshold: float = 0.35,
        allow_monotonic: bool = False,
        warn_underdetermined: bool = False,
        _target: Optional[str] = None,
        _target_exposure: str = "none",
        _keep_target_in_observers: bool = False,
        _keep_target_in_witnesses: Optional[bool] = None,
    ) -> "MultiObserverCalculus":
        keep_targ = _keep_target_in_observers if _keep_target_in_witnesses is None else bool(_keep_target_in_witnesses)
        if len(views) < 2:
            raise ValueError("Need at least 2 observers.")
        B = resolve_backend(self.device, self.dtype, inputs=views)
        with B.context():
            allow_nan = self.nan_policy == "marginalize"
            names, mats, resolved_units = resolve_views_and_units(
                B, views, units, allow_nan=allow_nan, allow_lazy=True
            )
            if _target is not None and _target not in names:
                raise KeyError(f"Unknown `_target={_target!r}`; available observers are {names}.")
            target_idx = names.index(_target) if _target is not None else None
            clean_groups = list(groups) if groups is not None else None
            n_rows = int(mats[0].shape[0])

            g_idx = B.group_index(clean_groups, n_rows) if clean_groups is not None else None
            if not allow_monotonic:
                check_names = tuple(n for n in names if n != _target)
                check_mats = [m for n, m in zip(names, mats) if n != _target]
                check_monotonic_columns(B, check_mats, check_names, resolved_units, g_idx)

            exp_ovr = [
                _target_exposure if n == _target else (
                    self.exposure.get(n) if isinstance(self.exposure, Mapping) else (self.exposure if self.exposure != "none" else None)
                )
                for n in names
            ]
            prep_list = [prepare_encoded_view(B, m, resolved_units[n], ep) for n, m, ep in zip(names, mats, exp_ovr)]
            mats_raw_int = [e[0] for e in prep_list]
            raw_pairs = [e[1] for e in prep_list]
            eff_exp = [e[2] for e in prep_list]
            exp_refs = [e[3] for e in prep_list]
            raw_sp = [
                resolve_observer_scale_policy(
                    resolved_units[n], p,
                    None if n == _target else (self.scale_policy.get(n) if isinstance(self.scale_policy, Mapping) else self.scale_policy),
                )
                for n, p in zip(names, raw_pairs)
            ]

            use_hier_fit = g_idx is not None and g_idx.n_groups >= 2 and n_rows > g_idx.n_groups
            n_eff_fit = max(2, (n_rows - g_idx.n_groups) if (use_hier_fit and g_idx is not None) else (n_rows - 1))

            self._compressors_b = fit_panel_view_compressors(
                B, mats_raw_int, raw_pairs, n_eff_fit, self.max_dim, target_idx, min_k=self.k
            )
            use_lazy_em = (
                self.max_dim is None
                and not allow_nan
                and self.student_t_df is None
                and any(isinstance(m, LazyMatrix2D) for m in mats_raw_int)
            )
            self.compressed_dims_ = {}
            mats_int: list[Any] = []
            self._periodic_pairs = []
            eff_sp: list[str] = []
            for name, m_int, pairs, vc, sp_m in zip(names, mats_raw_int, raw_pairs, self._compressors_b, raw_sp):
                if vc is not None:
                    z_int = vc.encode(B, m_int)
                    mats_int.append(z_int)
                    self._periodic_pairs.append(())
                    eff_sp.append("per_channel")
                    self.compressed_dims_[name] = int(z_int.shape[1])
                else:
                    mats_int.append(
                        m_int if use_lazy_em else (m_int.to_dense_backend(B) if isinstance(m_int, LazyMatrix2D) else m_int)
                    )
                    self._periodic_pairs.append(pairs)
                    eff_sp.append(sp_m)

            d_int_dims = [int(m.shape[1]) for m in mats_int]
            max_identifiable_k = sum(d_int_dims) - max(d_int_dims)
            if max_identifiable_k < 1:
                raise ValueError("Observer dimensions do not allow >= 1 shared latent dimension.")

            if self.k is not None:
                if self.k > max_identifiable_k:
                    raise ValueError(
                        f"Requested k={self.k} exceeds maximum cross-observer identifiable dimension "
                        f"{max_identifiable_k} (sum(D_m) - max(D_m) for internal dims {d_int_dims})."
                    )
                if n_rows < max(4, self.k + 1):
                    raise ValueError(f"Need at least max(4, k + 1) = {max(4, self.k + 1)} rows for k={self.k}, got {n_rows}.")
                self.k_ = self.k
                self.k_cv_scores_ = {}
            else:
                if n_rows < 4:
                    raise ValueError(f"Need at least 4 rows to fit MultiObserverCalculus, got {n_rows}.")
                k_sel, self.k_cv_scores_ = select_k_loo_r2(
                    B, mats_raw_int, raw_pairs, clean_groups, self.reg, self.k_candidates, target_idx, self.max_dim,
                    scale_policies=raw_sp,
                )
                self.k_ = min(int(k_sel), max_identifiable_k)

            keep_indices = (
                list(range(len(names)))
                if (_target is None or keep_targ)
                else [i for i, n in enumerate(names) if n != _target]
            )
            eff_dev = (
                self.device
                if self.device is not None
                else ("torch-cpu" if (B.is_torch and B.device_str == "cpu") else B.device_str)
            )
            self.audit_ = audit_observers(
                {names[i]: mats[i] for i in keep_indices},
                units={names[i]: resolved_units[names[i]] for i in keep_indices},
                groups=clean_groups,
                k_shared=self.k_,
                rho_threshold=rho_threshold,
                max_dim=self.max_dim,
                allow_monotonic=True,
                nan_policy=self.nan_policy,
                device=eff_dev,
                dtype=self.dtype,
            )
            if warn_underdetermined and self.audit_.warnings:
                warnings.warn("; ".join(self.audit_.warnings), UserWarning, stacklevel=2)
            B.empty_cache()

            if use_lazy_em:
                ops_fit = [
                    LazyViewOp(
                        B, m_int, pairs, scale_policy=sp_m,
                        g_idx=(g_idx if use_hier_fit else None), need_transpose=True,
                    )
                    for m_int, pairs, sp_m in zip(mats_int, self._periodic_pairs, eff_sp)
                ]
                try:
                    if use_hier_fit and g_idx is not None:
                        means_all, a_all, psi_w_all, psi_b_all, self._Sigma_B_b, self.loglik_history_ = (
                            fit_two_level_from_ops(B, ops_fit, g_idx, self.k_, n_iter=self.n_iter, reg=self.reg)
                        )
                    else:
                        means_all, a_all, psi_w_all = fit_single_level_from_ops(
                            B, ops_fit, self.k_, n_iter=self.n_iter, reg=self.reg
                        )
                        psi_b_all = None
                        self._Sigma_B_b = None
                        self.loglik_history_ = []
                finally:
                    for op in ops_fit:
                        op.release_all()
                    B.empty_cache()
            elif use_hier_fit and g_idx is not None:
                means_all, a_all, psi_w_all, psi_b_all, self._Sigma_B_b, self.loglik_history_ = (
                    fit_two_level_mpcca_core(
                        B, mats_int, self._periodic_pairs, g_idx, self.k_,
                        n_iter=self.n_iter, reg=self.reg, student_t_df=self.student_t_df,
                        scale_policies=eff_sp,
                    )
                )
            else:
                means_all, a_all, psi_w_all = fit_mpcca_core(
                    B, mats_int, self._periodic_pairs, self.k_,
                    n_iter=self.n_iter, reg=self.reg, student_t_df=self.student_t_df,
                    scale_policies=eff_sp,
                )
                psi_b_all = None
                self._Sigma_B_b = None
                self.loglik_history_ = []

            self.observer_names_ = tuple(names[i] for i in keep_indices)
            self._name_to_idx = {n: pos for pos, n in enumerate(self.observer_names_)}
            self.units_ = {names[i]: resolved_units[names[i]] for i in keep_indices}
            self.exposure_policies_ = {names[i]: eff_exp[i] for i in keep_indices}
            self.exposure_refs_ = {names[i]: float(exp_refs[i]) for i in keep_indices}
            self._compressors_b = [self._compressors_b[i] for i in keep_indices]
            self._periodic_pairs = [self._periodic_pairs[i] for i in keep_indices]
            self.compressed_dims_ = {
                k_n: v_d for k_n, v_d in self.compressed_dims_.items() if k_n in self._name_to_idx
            }
            self._means_b = [means_all[i] for i in keep_indices]
            self._A_b = [a_all[i] for i in keep_indices]
            self._psi_W_b = [psi_w_all[i] for i in keep_indices]
            self._psi_B_b = [psi_b_all[i] for i in keep_indices] if psi_b_all is not None else None
            self._Sigma_PoE_b = None
            self._Cov_Pool_b = None
            self._B = B
            self._sync_backend_to_host(B)

            if use_hier_fit and g_idx is not None:
                lat_tr, _, _, _, _, _ = infer_calculus_backend(
                    self,
                    B,
                    {names[i]: mats[i] for i in keep_indices},
                    groups=clean_groups,
                    ood_scale=False,
                    nan_policy=self.nan_policy,
                )
                lam_sq = compute_fisher_sqrt(B, self._A_b, self._psi_W_b)
                self._Sigma_PoE_b, self._Cov_Pool_b = fit_group_poe_calibration(B, lat_tr, g_idx, lam_sq)
                self.Sigma_PoE_ = B.to_numpy(self._Sigma_PoE_b) if self._Sigma_PoE_b is not None else None
                self.Cov_Pool_ = B.to_numpy(self._Cov_Pool_b) if self._Cov_Pool_b is not None else None

            return self

    def _infer_backend(
        self,
        B: ArrayBackend,
        subset_views: Mapping[str, ObserverInput],
        *,
        groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False,
        student_t_df: Optional[float] = None,
        ood_scale: bool = True,
        nan_policy: Optional[str] = None,
    ) -> tuple[Any, Any, Any, Any, tuple[str, ...], Optional[dict[str, Any]]]:
        return infer_calculus_backend(
            self, B, subset_views, groups=groups, ungrouped=ungrouped,
            student_t_df=student_t_df, ood_scale=ood_scale, nan_policy=nan_policy,
        )

    def infer(
        self, subset_views: Mapping[str, ObserverInput], *, groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False, student_t_df: Optional[float] = None, ood_scale: bool = True,
        nan_policy: Optional[str] = None, as_tensor: bool = False,
    ) -> InferenceResult:
        """Step 3: Subset or single-observer `O={m}` PoE inference (+ hierarchical groups, Student-t_nu & MAR)."""
        return infer_calculus(
            self, subset_views, groups=groups, ungrouped=ungrouped,
            student_t_df=student_t_df, ood_scale=ood_scale, nan_policy=nan_policy, as_tensor=as_tensor,
        )

    def infer_aligned(
        self,
        subset_views: Mapping[str, ObserverInput],
        *,
        groups: Optional[Sequence[object]] = None,
        fisher_metric: bool = True,
        student_t_df: Optional[float] = None,
        ood_scale: bool = True,
        nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> InferenceResult:
        """Step 3c: Group-aligned PoE state in Fisher coordinates (collapsing single-group variance bursts)."""
        return infer_aligned_calculus(
            self,
            subset_views,
            groups=groups,
            fisher_metric=fisher_metric,
            student_t_df=student_t_df,
            ood_scale=ood_scale,
            nan_policy=nan_policy,
            as_tensor=as_tensor,
        )

    def reconstruct(
        self, subset_views: Mapping[str, ObserverInput], target: str, *, groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False, student_t_df: Optional[float] = None, nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> Any:
        """Step 3b: Deploy from any subset `O` back into `target` frame & units (exact MMSE `E[y_shared | x_O]`)."""
        return reconstruct_calculus(
            self, subset_views, target, groups=groups, ungrouped=ungrouped,
            student_t_df=student_t_df, nan_policy=nan_policy, as_tensor=as_tensor,
        )

    def sample_trajectories(
        self, subset_views: Mapping[str, ObserverInput], target: str, *, n_samples: int = 1, seed: int = 0,
        groups: Optional[Sequence[object]] = None, ungrouped: bool = False, student_t_df: Optional[float] = None,
        nan_policy: Optional[str] = None, as_tensor: bool = False,
    ) -> Any:
        """Draw `n_samples` coherent latent trajectories from `p(s | x_O)` mapped into `target` units."""
        return sample_calculus_trajectories(
            self, subset_views, target, n_samples=n_samples, seed=seed, groups=groups,
            ungrouped=ungrouped, student_t_df=student_t_df, nan_policy=nan_policy, as_tensor=as_tensor,
        )

    def shared_basis(
        self,
        observer: Optional[str] = None,
        *,
        rows: bool = False,
        as_tensor: bool = False,
        witness: Optional[str] = None,
    ) -> Any:
        """Return an orthonormal basis for `observer`'s identified shared subspace in native units."""
        return extract_shared_basis(self, observer, rows=rows, as_tensor=as_tensor, witness=witness)

    @staticmethod
    def steer(
        x: Any,
        direction: Any,
        *,
        protect_basis: Optional[Any] = None,
        guard: Optional[ManifoldGuard] = None,
        alpha: float = 1.0,
        device: Optional[Any] = None,
        dtype: Any = "float64",
        as_tensor: Optional[bool] = None,
    ) -> Any:
        """Step 4: Invariant-locked steering via orthogonal `project_off` + optional `ManifoldGuard`."""
        return steer_observer_state(
            x, direction, protect_basis=protect_basis, guard=guard,
            alpha=alpha, device=device, dtype=dtype, as_tensor=as_tensor,
        )

    def export_linear(
        self,
        subset: Sequence[str],
        *,
        target: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Collapse fixed-subset inference/reconstruction into one linear map `y = X @ W^T + b` + `std`."""
        return export_linear_weights(self, subset, target=target)

    def save_npz(self, path: Union[str, Path]) -> Path:
        """Persist fitted calculus to a compressed `.npz` archive (`allow_pickle=False`)."""
        return save_calculus_npz(self, path)

    def export_bundle(self, out_dir: Union[str, Path]) -> tuple[Path, Path]:
        """Export a self-contained handoff folder with `model.npz` and zero-dependency `runtime.py`."""
        return export_calculus_bundle(self, out_dir)

    @classmethod
    def load_npz(
        cls,
        path: Union[str, Path],
        *,
        device: Optional[Any] = None,
        dtype: Any = "float64",
    ) -> "MultiObserverCalculus":
        """Load a `MultiObserverCalculus` (or legacy `MultiWitnessCalculus`) archive onto `device`."""
        return load_calculus_npz(path, device=device, dtype=dtype)
