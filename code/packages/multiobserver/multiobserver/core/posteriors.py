"""Step 3 & Step 4 posterior dispatch, trajectory sampling, shared basis, and invariant steering."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np

from ..backend import ArrayBackend, resolve_backend
from ..prep import ManifoldGuard, orthonormal_basis, project_off
from ..results import InferenceResult
from ..units import (
    LazyMatrix2D,
    ObserverInput,
    decode_observer_matrix,
    is_torch_tensor,
    unwrap_subset_views,
    validate_nan_policy,
)
from .fit_lazy import infer_and_ood_lazy
from .infer_hier import infer_two_level
from .infer_single import infer_single_level
from .lazy_ops import LazyViewOp, prepare_encoded_view
from .ood import elliptical_t_scale, elliptical_t_scale_two_level

if TYPE_CHECKING:
    from .calculus import MultiObserverCalculus


def infer_calculus_backend(
    calc: "MultiObserverCalculus",
    B: ArrayBackend,
    subset_views: Mapping[str, ObserverInput],
    *,
    groups: Optional[Sequence[object]] = None,
    ungrouped: bool = False,
    student_t_df: Optional[float] = None,
    ood_scale: bool = True,
    nan_policy: Optional[str] = None,
) -> tuple[Any, Any, Any, Any, tuple[str, ...], Optional[dict[str, Any]]]:
    """Execute Step 3 PoE posterior + OOD inflation on backend `B`."""
    if not calc.A_:
        raise RuntimeError("Call `.fit()` before `.infer()`.")
    if calc._B is not B:
        calc._sync_host_to_backend(B)

    eff_nan = calc.nan_policy if nan_policy is None else validate_nan_policy(nan_policy)
    clean_sub = unwrap_subset_views(
        B, subset_views, calc.units_, allow_nan=(eff_nan == "marginalize"), allow_lazy=True
    )
    n_rows = int(next(iter(clean_sub.values())).shape[0])

    if calc._psi_B_b is not None and groups is None and not ungrouped and n_rows > 1:
        raise ValueError(
            "This MultiObserverCalculus was fit with hierarchical `groups=`; pass `groups=...` "
            "at inference or pass `ungrouped=True` if rows are independent N_g=1 singletons."
        )

    df = student_t_df if student_t_df is not None else calc.student_t_df
    g_idx = B.group_index(groups, n_rows) if groups is not None else None
    has_uncompressed_lazy = (
        df is None
        and eff_nan != "marginalize"
        and any(
            isinstance(mat, LazyMatrix2D)
            and (calc._compressors_b[calc._name_to_idx[name]] is None if calc._name_to_idx[name] < len(calc._compressors_b) else True)
            and not any(hasattr(u, "period") for u in calc.units_[name])
            for name, mat in clean_sub.items()
        )
    )
    if has_uncompressed_lazy:
        use_h_inf = calc._psi_B_b is not None and calc._Sigma_B_b is not None and g_idx is not None
        sub_ops: dict[int, LazyViewOp] = {}
        try:
            for name, mat in clean_sub.items():
                idx = calc._name_to_idx[name]
                vc = calc._compressors_b[idx] if idx < len(calc._compressors_b) else None
                ep = calc.exposure_policies_.get(name, "none")
                eref = calc.exposure_refs_.get(name, 1.0)
                mat_int, pairs, _, _ = prepare_encoded_view(B, mat, calc.units_[name], ep, ref_mean=eref)
                if vc is not None:
                    mat_int = vc.encode(B, mat_int)
                    pairs = ()
                sub_ops[idx] = LazyViewOp(
                    B,
                    mat_int,
                    pairs,
                    g_idx=(g_idx if use_h_inf else None),
                    need_transpose=use_h_inf,
                    fixed_mean=calc._means_b[idx],
                )
            mean_l, cov_l, std_l, infl_l = infer_and_ood_lazy(
                B,
                sub_ops,
                calc._means_b,
                calc._A_b,
                calc._psi_W_b,
                calc._psi_B_b,
                calc._Sigma_B_b,
                g_idx if use_h_inf else None,
                ood_scale=ood_scale,
            )
        finally:
            for op in sub_ops.values():
                op.release_all()
            B.empty_cache()
        return mean_l, cov_l, std_l, infl_l, tuple(clean_sub.keys()), None

    obs_centered: dict[int, Any] = {}
    for name, mat in clean_sub.items():
        idx = calc._name_to_idx[name]
        vc = calc._compressors_b[idx] if idx < len(calc._compressors_b) else None
        mat_int, _, _, _ = prepare_encoded_view(
            B, mat, calc.units_[name], calc.exposure_policies_.get(name, "none"),
            ref_mean=calc.exposure_refs_.get(name, 1.0),
        )
        if vc is not None:
            mat_int = vc.encode(B, mat_int)
        elif isinstance(mat_int, LazyMatrix2D):
            mat_int = mat_int.to_dense_backend(B)
        obs_centered[idx] = mat_int - calc._means_b[idx][None, :]

    idx_weights: Optional[dict[int, Any]] = None
    eye_k = B.eye(calc.k_)

    if calc._psi_B_b is not None and calc._Sigma_B_b is not None:
        if g_idx is not None:
            mean, cov, base_std, idx_weights, _, _ = infer_two_level(
                B, obs_centered, g_idx, calc._A_b, calc._psi_W_b, calc._psi_B_b, calc._Sigma_B_b, df
            )
        else:
            eff_psi = [pb + pw for pb, pw in zip(calc._psi_B_b, calc._psi_W_b)]
            prior_cov = calc._Sigma_B_b + eye_k
            mean, cov_avg, cov_n, base_std, idx_weights = infer_single_level(
                B, obs_centered, calc._A_b, eff_psi, prior_cov, df
            )
            cov = cov_n if cov_n is not None else cov_avg
    else:
        mean, cov_avg, cov_n, base_std, idx_weights = infer_single_level(
            B, obs_centered, calc._A_b, calc._psi_W_b, eye_k, df
        )
        cov = cov_n if cov_n is not None else cov_avg

    if ood_scale:
        if calc._psi_B_b is not None and calc._Sigma_B_b is not None and g_idx is not None:
            inflation = elliptical_t_scale_two_level(
                B, obs_centered, mean, g_idx, calc._A_b, calc._psi_W_b, calc._psi_B_b, calc._Sigma_B_b
            )
        else:
            eff_scale = (
                [pb + pw for pb, pw in zip(calc._psi_B_b, calc._psi_W_b)]
                if calc._psi_B_b is not None
                else calc._psi_W_b
            )
            prior_scale = (calc._Sigma_B_b + eye_k) if calc._Sigma_B_b is not None else eye_k
            inflation = elliptical_t_scale(B, obs_centered, mean, calc._A_b, prior_scale, eff_scale)
    else:
        inflation = B.ones(n_rows)

    std_out = base_std if df is not None else (base_std * inflation[:, None])
    named_w = (
        {calc.observer_names_[idx]: w for idx, w in idx_weights.items()}
        if idx_weights is not None
        else None
    )
    return mean, cov, std_out, inflation, tuple(clean_sub.keys()), named_w


def infer_calculus(
    calc: "MultiObserverCalculus",
    subset_views: Mapping[str, ObserverInput],
    *,
    groups: Optional[Sequence[object]] = None,
    ungrouped: bool = False,
    student_t_df: Optional[float] = None,
    ood_scale: bool = True,
    nan_policy: Optional[str] = None,
    as_tensor: bool = False,
) -> InferenceResult:
    """Step 3: Subset or single-observer `O={m}` PoE inference (+ hierarchical groups, Student-t_nu & MAR)."""
    if not calc.A_:
        raise RuntimeError("Call `.fit()` before `.infer()`.")
    B = calc._active_backend(subset_views, as_tensor=as_tensor)
    with B.context():
        mean, cov, std, infl, sub, named_w = infer_calculus_backend(
            calc,
            B,
            subset_views,
            groups=groups,
            ungrouped=ungrouped,
            student_t_df=student_t_df,
            ood_scale=ood_scale,
            nan_policy=nan_policy,
        )
        nw_out = (
            {k_n: B.to_output(v_w, as_tensor=as_tensor) for k_n, v_w in named_w.items()}
            if named_w is not None
            else None
        )
        return InferenceResult(
            latent=B.to_output(mean, as_tensor=as_tensor),
            cov=B.to_output(cov, as_tensor=as_tensor),
            std=B.to_output(std, as_tensor=as_tensor),
            ood_inflation=B.to_output(infl, as_tensor=as_tensor),
            subset=sub,
            observer_weights=nw_out,
        )


def reconstruct_calculus(
    calc: "MultiObserverCalculus",
    subset_views: Mapping[str, ObserverInput],
    target: str,
    *,
    groups: Optional[Sequence[object]] = None,
    ungrouped: bool = False,
    student_t_df: Optional[float] = None,
    nan_policy: Optional[str] = None,
    as_tensor: bool = False,
) -> Any:
    """Step 3b: Deploy from any subset `O` back into `target` frame & units (exact MMSE `E[y_shared | x_O]`)."""
    if not calc.A_:
        raise RuntimeError("Call `.fit()` before `.reconstruct()`.")
    if target not in calc._name_to_idx:
        raise KeyError(f"Unknown target observer {target!r}; fitted observers are {calc.observer_names_}.")
    B = calc._active_backend(subset_views, as_tensor=as_tensor)
    with B.context():
        mean, _, _, _, _, _ = infer_calculus_backend(
            calc,
            B,
            subset_views,
            groups=groups,
            ungrouped=ungrouped,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
        )
        t_idx = calc._name_to_idx[target]
        pred_int = mean @ calc._A_b[t_idx].T + calc._means_b[t_idx][None, :]
        vc_t = calc._compressors_b[t_idx] if t_idx < len(calc._compressors_b) else None
        if vc_t is not None:
            pred_int = vc_t.decode(pred_int)
        out = decode_observer_matrix(B, pred_int, calc.units_[target])
        return B.to_output(out, as_tensor=as_tensor)


def sample_calculus_trajectories(
    calc: "MultiObserverCalculus",
    subset_views: Mapping[str, ObserverInput],
    target: str,
    *,
    n_samples: int = 1,
    seed: int = 0,
    groups: Optional[Sequence[object]] = None,
    ungrouped: bool = False,
    student_t_df: Optional[float] = None,
    nan_policy: Optional[str] = None,
    as_tensor: bool = False,
) -> Any:
    """Draw `n_samples` coherent latent trajectories from `p(s | x_O)` mapped into `target` units."""
    if not calc.A_:
        raise RuntimeError("Call `.fit()` before `.sample_trajectories()`.")
    if target not in calc._name_to_idx:
        raise KeyError(f"Unknown target observer {target!r}; fitted observers are {calc.observer_names_}.")
    if n_samples < 1:
        raise ValueError(f"`n_samples` must be >= 1, got {n_samples!r}.")

    B = calc._active_backend(subset_views, as_tensor=as_tensor)
    with B.context():
        eff_nan = calc.nan_policy if nan_policy is None else validate_nan_policy(nan_policy)
        clean_sub = unwrap_subset_views(
            B, subset_views, calc.units_, allow_nan=(eff_nan == "marginalize"), allow_lazy=True
        )
        n_rows = int(next(iter(clean_sub.values())).shape[0])
        if calc._psi_B_b is not None and groups is None and not ungrouped and n_rows > 1:
            raise ValueError(
                "This MultiObserverCalculus was fit with hierarchical `groups=`; pass `groups=...` "
                "or `ungrouped=True` to `.sample_trajectories()`."
            )

        obs_centered = {}
        for name, mat in clean_sub.items():
            idx = calc._name_to_idx[name]
            vc = calc._compressors_b[idx] if idx < len(calc._compressors_b) else None
            mat_int, _, _, _ = prepare_encoded_view(
                B, mat, calc.units_[name], calc.exposure_policies_.get(name, "none"),
                ref_mean=calc.exposure_refs_.get(name, 1.0),
            )
            if vc is not None:
                mat_int = vc.encode(B, mat_int)
            elif isinstance(mat_int, LazyMatrix2D):
                mat_int = mat_int.to_dense_backend(B)
            obs_centered[idx] = mat_int - calc._means_b[idx][None, :]

        df = student_t_df if student_t_df is not None else calc.student_t_df
        rng = np.random.default_rng(int(seed))
        eye_k = B.eye(calc.k_)

        if calc._psi_B_b is not None and calc._Sigma_B_b is not None and groups is not None:
            g_idx = B.group_index(groups, n_rows)
            mean, _, _, _, cs_groups, cov_w_g = infer_two_level(
                B, obs_centered, g_idx, calc._A_b, calc._psi_W_b, calc._psi_B_b, calc._Sigma_B_b, df
            )
            l_b = B.sym_psd_sqrt(cs_groups)
            eps_b = B.asarray(rng.standard_normal((n_samples, g_idx.n_groups, calc.k_)))
            z_b_g = B.swapaxes(B.matmul(B.swapaxes(eps_b, 0, 1), B.swapaxes(l_b, 1, 2)), 0, 1)
            eps_w = B.asarray(rng.standard_normal((n_samples, n_rows, calc.k_)))
            if cov_w_g.ndim == 2:
                z_w = B.matmul(eps_w, B.sym_psd_sqrt(cov_w_g).T)
            else:
                l_wn = B.sym_psd_sqrt(cov_w_g)
                z_w = B.swapaxes(B.matmul(B.swapaxes(eps_w, 0, 1), B.swapaxes(l_wn, 1, 2)), 0, 1)
            z_w_flat = B.swapaxes(z_w, 0, 1).reshape(n_rows, n_samples * calc.k_)
            z_w_c, _ = g_idx.center_within(z_w_flat)
            mult_mask = (g_idx.counts > 1.0)[g_idx.codes][:, None]
            z_w = B.swapaxes(B.where(mult_mask, z_w_c, 0.0).reshape(n_rows, n_samples, calc.k_), 0, 1)
            s_draws = mean[None, :, :] + z_b_g[:, g_idx.codes, :] + z_w
        else:
            eff_psi = (
                [pb + pw for pb, pw in zip(calc._psi_B_b, calc._psi_W_b)]
                if calc._psi_B_b is not None
                else calc._psi_W_b
            )
            prior_cov = (calc._Sigma_B_b + eye_k) if calc._Sigma_B_b is not None else eye_k
            mean, cov_avg, cov_n, _, _ = infer_single_level(B, obs_centered, calc._A_b, eff_psi, prior_cov, df)
            eps = B.asarray(rng.standard_normal((n_samples, n_rows, calc.k_)))
            if cov_n is None:
                s_draws = mean[None, :, :] + B.matmul(eps, B.sym_psd_sqrt(cov_avg).T)
            else:
                l_n = B.sym_psd_sqrt(cov_n)
                s_draws = mean[None, :, :] + B.swapaxes(
                    B.matmul(B.swapaxes(eps, 0, 1), B.swapaxes(l_n, 1, 2)), 0, 1
                )

        t_idx = calc._name_to_idx[target]
        vc_t = calc._compressors_b[t_idx] if t_idx < len(calc._compressors_b) else None
        flat_s = s_draws.reshape(n_samples * n_rows, calc.k_)
        pred_int = flat_s @ calc._A_b[t_idx].T + calc._means_b[t_idx][None, :]
        if vc_t is not None:
            pred_int = vc_t.decode(pred_int)
        out = decode_observer_matrix(B, pred_int, calc.units_[target]).reshape(
            n_samples, n_rows, len(calc.units_[target])
        )
        return B.to_output(out, as_tensor=as_tensor)


def extract_shared_basis(
    calc: "MultiObserverCalculus",
    observer: Optional[str] = None,
    *,
    rows: bool = False,
    as_tensor: bool = False,
    witness: Optional[str] = None,
) -> Any:
    """Return an orthonormal basis for `observer`'s identified shared subspace in native units."""
    if not calc.A_:
        raise RuntimeError("Call `.fit()` before `.shared_basis()`.")
    obs_name = observer if observer is not None else witness
    if obs_name is None:
        raise TypeError("`shared_basis` requires an `observer` name.")
    if obs_name not in calc._name_to_idx:
        raise KeyError(f"Unknown observer {obs_name!r}; fitted observers are {calc.observer_names_}.")
    idx = calc._name_to_idx[obs_name]
    if calc._periodic_pairs[idx]:
        raise ValueError(
            f"Observer {obs_name!r} contains Periodic S^1 channels embedded in (cos, sin) space; "
            f"`shared_basis` requires purely Linear Euclidean channels."
        )
    B = calc._active_backend(as_tensor=as_tensor)
    with B.context():
        a_mat = calc._A_b[idx]
        vc = calc._compressors_b[idx] if idx < len(calc._compressors_b) else None
        if vc is not None:
            a_mat = vc.lift_loadings(a_mat)
        eff_dev = (
            calc.device
            if calc.device is not None
            else ("torch-cpu" if (B.is_torch and B.device_str == "cpu") else B.device_str)
        )
        in_vecs = a_mat.T if rows else a_mat
        return orthonormal_basis(in_vecs, rows=rows, device=eff_dev, dtype=calc.dtype, as_tensor=as_tensor)


def steer_observer_state(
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
    ret_t = is_torch_tensor(x) if as_tensor is None else bool(as_tensor)
    B = resolve_backend(device, dtype, inputs=(x, direction, protect_basis), as_tensor=ret_t)
    with B.context():
        x_b = B.asarray(x)
        if protect_basis is not None:
            eff_dev = (
                device
                if device is not None
                else ("torch-cpu" if (B.is_torch and B.device_str == "cpu") else B.device_str)
            )
            clean_dir = project_off(direction, protect_basis, device=eff_dev, dtype=dtype, as_tensor=B.is_torch)
            clean_dir_b = B.asarray(clean_dir)
        else:
            clean_dir_b = B.asarray(direction)
        steered = x_b + float(alpha) * clean_dir_b
        return guard.clamp(steered, as_tensor=ret_t) if guard is not None else B.to_output(steered, as_tensor=ret_t)
