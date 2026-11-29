"""Backend-agnostic PoE precision/information, observer decoding, Student-t calculus fit, and state frame."""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence
import warnings

import numpy as np

from ..backend import ArrayBackend
from ..core import (
    MaxDimSpec,
    MultiObserverCalculus,
    audit_observers,
    fit_view_compressor,
    prepare_rowwise_mar_compressor_inputs,
    select_k_loo_r2,
)
from ..units import (
    NormalizedUnit,
    check_monotonic_columns,
    collapse_target_std,
    decode_observer_matrix,
    encode_observer_matrix,
)
from .kalman import fit_student_t_mpcca, normalize_runs


def validate_student_t_df(df: Optional[Any]) -> Optional[float]:
    """Validate optional `student_t_df` degrees of freedom (`None` or strictly finite `> 0`)."""
    if df is None:
        return None
    if isinstance(df, bool) or not isinstance(df, (int, float, np.number)):
        raise ValueError(f"`student_t_df` must be None or a finite float > 0, got {df!r}.")
    val = float(df)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"`student_t_df` must be None or > 0, got {df!r}.")
    return val


def compute_poe_info(
    B: ArrayBackend,
    calc: MultiObserverCalculus,
    subset_mats: Mapping[str, Any],
    *,
    latent_ref: Optional[np.ndarray] = None,
    latent_cov_ref: Optional[np.ndarray] = None,
    df: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-step PoE precision `J_t` `(N, K, K)` and info `h_t` `(N, K)` on `ArrayBackend`."""
    n_rows = int(next(iter(subset_mats.values())).shape[0])
    k = calc.k_
    j_all = B.zeros((n_rows, k, k))
    h_all = B.zeros((n_rows, k))

    lat_ref_b = B.asarray(latent_ref) if (df is not None and latent_ref is not None) else None
    cov_ref_b = B.asarray(latent_cov_ref) if (df is not None and latent_cov_ref is not None) else None
    df_f = float(df) if df is not None else 0.0

    for name, raw_m in subset_mats.items():
        idx = calc._name_to_idx[name]
        arr_int, _ = encode_observer_matrix(B, raw_m, calc.units_[name])
        vc = calc._compressors_b[idx] if idx < len(calc._compressors_b) else None
        arr_comp = vc.encode(B, arr_int) if vc is not None else arr_int

        xc = arr_comp - calc._means_b[idx][None, :]
        a_m = calc._A_b[idx]
        pw = calc._psi_W_b[idx]
        pinv = B.where(B.isfinite(pw) & (pw > 0.0), 1.0 / B.clip(pw, min_val=1e-30), 0.0)
        d_m = int(a_m.shape[0])
        has_nan_m = not B.all(B.isfinite(xc))

        if has_nan_m:
            mask_m = B.isfinite(xc)
            xc_safe = B.where(mask_m, xc, 0.0)
            pinv_mat = B.where(mask_m, pinv[None, :], 0.0)
            aa_flat = (a_m[:, :, None] * a_m[:, None, :]).reshape(d_m, k * k)
            if df is not None and lat_ref_b is not None:
                res = B.where(mask_m, xc_safe - lat_ref_b @ a_m.T, 0.0)
                if cov_ref_b is not None:
                    pa_t = B.matmul(cov_ref_b, a_m.T)
                    lat_v: Any = B.sum(pa_t * a_m.T[None, :, :], axis=1)
                else:
                    lat_v = 0.0
                quad = B.sum(((res * res) + lat_v) * pinv_mat, axis=1)
                d_eff_row = B.sum(B.to_float(pinv_mat > 0.0), axis=1)
                w_row = B.where(
                    d_eff_row > 0.0,
                    (df_f + d_eff_row) / B.clip(df_f + quad, min_val=1e-12),
                    0.0,
                )
                prec_mat = pinv_mat * w_row[:, None]
                h_all = h_all + (xc_safe * prec_mat) @ a_m
                j_all = j_all + (prec_mat @ aa_flat).reshape(n_rows, k, k)
            else:
                h_all = h_all + (xc_safe * pinv_mat) @ a_m
                j_all = j_all + (pinv_mat @ aa_flat).reshape(n_rows, k, k)
        elif df is not None and lat_ref_b is not None:
            res = xc - lat_ref_b @ a_m.T
            if cov_ref_b is not None:
                pa_t = B.matmul(cov_ref_b, a_m.T)
                lat_v = B.sum(pa_t * a_m.T[None, :, :], axis=1)
            else:
                lat_v = 0.0
            quad = B.sum(((res * res) + lat_v) * pinv[None, :], axis=1)
            d_eff = B.scalar(B.sum(B.to_float(pinv > 0.0)))
            w_row = (df_f + d_eff) / B.clip(df_f + quad, min_val=1e-12)
            prec_mat = pinv[None, :] * w_row[:, None]
            h_all = h_all + (xc * prec_mat) @ a_m
            aa_flat = (a_m[:, :, None] * a_m[:, None, :]).reshape(d_m, k * k)
            j_all = j_all + (prec_mat @ aa_flat).reshape(n_rows, k, k)
        else:
            j_m = (a_m * pinv[:, None]).T @ a_m
            j_all = j_all + j_m[None, :, :]
            h_all = h_all + (xc * pinv[None, :]) @ a_m

    return B.to_numpy(j_all), B.to_numpy(h_all)


def decode_latent_to_observer(
    B: ArrayBackend,
    calc: MultiObserverCalculus,
    s_mean: Any,
    s_cov: Any,
    target: str,
) -> tuple[Any, Any, Any]:
    """Decode `(s_mean, s_cov)` to `(mean_nat, std_clean, std_obs)` in `target` physical units."""
    idx = calc._name_to_idx[target]
    a_m = calc._A_b[idx]
    psi_m = calc._psi_W_b[idx]
    vc = calc._compressors_b[idx] if idx < len(calc._compressors_b) else None

    mean_comp = calc._means_b[idx][None, :] + s_mean @ a_m.T
    pa_t = B.matmul(s_cov, a_m.T)
    var_clean_comp = B.clip(B.sum(pa_t * a_m.T[None, :, :], axis=1), min_val=1e-24)
    var_obs_comp = B.clip(var_clean_comp + psi_m[None, :], min_val=1e-24)

    if vc is not None:
        mean_int = vc.decode(mean_comp)
        a_full = vc.lift_loadings(a_m)
        pa_full_t = B.matmul(s_cov, a_full.T)
        var_clean_int = B.clip(B.sum(pa_full_t * a_full.T[None, :, :], axis=1), min_val=1e-24)
        psi_full = B.sum((vc.V_r * vc.V_r) * psi_m[None, :], axis=1) * (vc.sc0 * vc.sc0)
        var_obs_int = B.clip(var_clean_int + psi_full[None, :], min_val=1e-24)
    else:
        mean_int = mean_comp
        var_clean_int = var_clean_comp
        var_obs_int = var_obs_comp

    u_tup = calc.units_[target]
    mean_nat = decode_observer_matrix(B, mean_int, u_tup)
    std_clean = collapse_target_std(B, mean_int, B.sqrt(var_clean_int), u_tup)
    std_obs = collapse_target_std(B, mean_int, B.sqrt(var_obs_int), u_tup)
    return mean_nat, std_clean, std_obs


def fit_student_t_calculus(
    B: ArrayBackend,
    names: tuple[str, ...],
    mats: list[Any],
    resolved_units: dict[str, tuple[NormalizedUnit, ...]],
    *,
    runs: Optional[Sequence[object]],
    k_requested: Optional[int],
    k_fit: Optional[int],
    k_candidates: Optional[tuple[int, ...]],
    max_dim: MaxDimSpec,
    n_iter: int,
    reg: float,
    student_t_df: float,
    nan_policy: str,
    device: Optional[Any],
    eff_dtype: Any,
    state_observer: Optional[str],
    rho_threshold: float,
    allow_monotonic: bool,
    warn_underdetermined: bool,
) -> MultiObserverCalculus:
    """Fit `MultiObserverCalculus` via Student-t_nu MPCCA EM on `ArrayBackend`."""
    n_rows = int(mats[0].shape[0])
    clean_runs = normalize_runs(runs, n_rows)
    if not allow_monotonic:
        g_mono = B.group_index(clean_runs, n_rows) if clean_runs is not None else None
        check_monotonic_columns(B, mats, names, resolved_units, g_mono)

    target_idx = names.index(state_observer) if state_observer is not None else None
    encoded = [encode_observer_matrix(B, m, resolved_units[n]) for n, m in zip(names, mats)]
    mats_raw_int = [e[0] for e in encoded]
    raw_pairs = [e[1] for e in encoded]

    n_eff_fit = max(2, n_rows - 1)
    compressors_b = []
    compressed_dims: dict[str, int] = {}
    mats_int: list[Any] = []
    periodic_pairs: list[tuple[tuple[int, int], ...]] = []

    for m_i, (n_obs, m_int, pairs) in enumerate(zip(names, mats_raw_int, raw_pairs)):
        comp_in = prepare_rowwise_mar_compressor_inputs(
            B, m_int, pairs, n_eff_fit, max_dim, m_i, target_idx, mats_raw_int, raw_pairs
        )
        if comp_in is not None:
            m_fit, r_comp, peers = comp_in
            vc = fit_view_compressor(B, m_fit, r_comp, other_mats=peers)
            compressors_b.append(vc)
            z_int = vc.encode(B, m_int)
            mats_int.append(z_int)
            periodic_pairs.append(())
            compressed_dims[n_obs] = int(z_int.shape[1])
        else:
            compressors_b.append(None)
            mats_int.append(m_int)
            periodic_pairs.append(pairs)

    d_dims = [int(m.shape[1]) for m in mats_int]
    max_ident = sum(d_dims) - max(d_dims)
    if max_ident < 1:
        raise ValueError("Observer dimensions do not allow >= 1 shared latent dimension.")
    if k_requested is not None:
        if k_requested > max_ident:
            raise ValueError(
                f"Requested k={k_requested} exceeds maximum cross-observer identifiable dimension {max_ident}."
            )
        if n_rows < max(4, k_requested + 1):
            raise ValueError(
                f"Need at least max(4, k + 1) = {max(4, k_requested + 1)} rows for k={k_requested}, got {n_rows}."
            )

    cv_scores: dict[int, float] = {}
    if k_fit is not None:
        k_use = max(1, min(max_ident, n_rows - 1, int(k_fit)))
    else:
        k_sel, cv_scores = select_k_loo_r2(
            B, mats_raw_int, raw_pairs, None, reg, k_candidates, target_idx, max_dim
        )
        k_use = max(1, min(int(k_sel), max_ident, n_rows - 1))

    means_b, a_b, psi_b, ll_hist = fit_student_t_mpcca(
        B, mats_int, periodic_pairs, k_use, student_t_df, n_iter=n_iter, reg=reg
    )

    eff_dev = (
        device
        if device is not None
        else ("torch-cpu" if (B.is_torch and B.device_str == "cpu") else B.device_str)
    )
    aud = audit_observers(
        {n: mats[i] for i, n in enumerate(names)},
        units=resolved_units,
        k_shared=k_use,
        rho_threshold=rho_threshold,
        max_dim=max_dim,
        allow_monotonic=True,
        nan_policy=nan_policy,
        device=eff_dev,
        dtype=eff_dtype,
    )
    if warn_underdetermined and aud.warnings:
        warnings.warn("; ".join(aud.warnings), UserWarning, stacklevel=3)

    calc = MultiObserverCalculus(
        k=k_requested,
        k_candidates=k_candidates,
        max_dim=max_dim,
        n_iter=n_iter,
        reg=reg,
        student_t_df=student_t_df,
        nan_policy=nan_policy,
        device=device,
        dtype=eff_dtype,
    )
    calc.k_ = k_use
    calc.k_cv_scores_ = cv_scores
    calc.observer_names_ = names
    calc._name_to_idx = {n: i for i, n in enumerate(names)}
    calc.units_ = resolved_units
    calc._periodic_pairs = periodic_pairs
    calc._compressors_b = compressors_b
    calc.compressed_dims_ = compressed_dims
    calc.audit_ = aud
    calc._means_b = means_b
    calc._A_b = a_b
    calc._psi_W_b = psi_b
    calc._psi_B_b = None
    calc._Sigma_B_b = None
    calc.loglik_history_ = ll_hist
    calc._sync_backend_to_host(B)
    return calc


def setup_state_frame(
    calc: MultiObserverCalculus,
    names: tuple[str, ...],
    mats: list[Any],
    *,
    state_observer: Optional[str],
    state_names: Optional[Sequence[str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[NormalizedUnit, ...], tuple[str, ...]]:
    """Construct physical or latent state coordinate frame `(offset, loading, inv, units, names)`."""
    k = calc.k_
    chosen_mu: Optional[np.ndarray] = None
    chosen_a: Optional[np.ndarray] = None
    chosen_units: Optional[tuple[NormalizedUnit, ...]] = None

    if state_observer is not None:
        idx = calc._name_to_idx[state_observer]
        if not calc._periodic_pairs[idx] and calc._compressors[idx] is None and calc.A_[idx].shape[0] == k:
            if np.linalg.cond(calc.A_[idx]) < 1e6:
                chosen_mu = calc.means_[idx].copy()
                chosen_a = calc.A_[idx].copy()
                chosen_units = calc.units_[state_observer]
    else:
        same_shape = len({int(m.shape[1]) for m in mats}) == 1 and int(mats[0].shape[1]) == k
        same_units = len({calc.units_[n] for n in names}) == 1
        no_per = all(not p for p in calc._periodic_pairs)
        no_comp = all(vc is None for vc in calc._compressors)
        if same_shape and same_units and no_per and no_comp:
            mu_cand = np.mean(np.stack(calc.means_, axis=0), axis=0)
            a_cand = np.mean(np.stack(calc.A_, axis=0), axis=0)
            if np.linalg.cond(a_cand) < 1e6:
                chosen_mu = mu_cand
                chosen_a = a_cand
                chosen_units = calc.units_[names[0]]

    if chosen_mu is not None and chosen_a is not None and chosen_units is not None:
        state_mean_offset = chosen_mu
        state_loading = chosen_a
        state_inv = np.linalg.inv(chosen_a)
        state_units = chosen_units
        default_names = tuple(f"z{j}" for j in range(k))
    else:
        state_mean_offset = np.zeros(k, dtype=np.float64)
        state_loading = np.eye(k, dtype=np.float64)
        state_inv = np.eye(k, dtype=np.float64)
        state_units = ("latent",) * k
        default_names = tuple(f"s{j}" for j in range(k))

    if state_names is not None:
        if len(state_names) != k:
            raise ValueError(f"Expected {k} `state_names`, got {len(state_names)}.")
        resolved_names = tuple(str(x) for x in state_names)
    else:
        resolved_names = default_names

    return state_mean_offset, state_loading, state_inv, state_units, resolved_names
