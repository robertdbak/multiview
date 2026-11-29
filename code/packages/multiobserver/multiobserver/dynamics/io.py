"""Pickle-free `.npz` serialization, equation formatting, and edge extraction for `MultiObserverDynamics`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np

from ..core import pack_calculus_state, unpack_calculus_state
from ..prep import ManifoldGuard
from ..results import EdgeConnection
from ..units import deserialize_unit_tuple, serialize_unit_tuple

if TYPE_CHECKING:
    from .estimator import MultiObserverDynamics


def extract_discovered_edges(
    model: "MultiObserverDynamics",
    tol: float = 1e-8,
    *,
    min_effect: Optional[float] = None,
) -> tuple[EdgeConnection, ...]:
    """Extract directed dynamical edges (`source -> target`) exceeding `tol`."""
    if model.calculus_ is None:
        raise RuntimeError("Call `.fit()` before `.discovered_edges()`.")
    if not np.isfinite(tol) or float(tol) < 0.0:
        raise ValueError(f"`tol` must be finite and >= 0, got {tol!r}.")
    if min_effect is not None:
        if not np.isfinite(min_effect) or float(min_effect) < 0.0:
            raise ValueError(f"`min_effect` must be finite and >= 0, got {min_effect!r}.")
        thresh = (
            float(min_effect)
            if float(min_effect) > 0.0
            else (1e-12 if model.selected_mode_ == "sindy" else 0.05)
        )
    else:
        thresh = float(tol)

    d = len(model.state_names_)
    f_z = model.state_loading_ @ model.F_ @ model.state_inv_
    edges: list[EdgeConnection] = []
    for src in range(d):
        for dst in range(d):
            if src == dst:
                continue
            strength = float(model.coupling_matrix_[src, dst])
            if strength > thresh:
                edges.append(
                    EdgeConnection(
                        source=model.state_names_[src],
                        target=model.state_names_[dst],
                        directed=True,
                        partial_corr=float(np.clip(strength, -1.0, 1.0)),
                        structural_weight=float(f_z[dst, src]),
                        standardized_weight=strength,
                    )
                )
    edges.sort(key=lambda e: abs(e.standardized_weight or 0.0), reverse=True)
    return tuple(edges)


def format_equations(
    model: "MultiObserverDynamics",
    precision: int = 4,
    min_abs: float = 1e-8,
) -> list[str]:
    """Format identified ODE (`'sindy'`) or discrete state-space (`'linear'`) equations."""
    if model.calculus_ is None:
        raise RuntimeError("Call `.fit()` before `.equations()`.")
    prec = max(1, int(precision))
    cutoff = float(min_abs)
    d = len(model.state_names_)
    eqs: list[str] = []
    if model.selected_mode_ == "sindy" and model.sindy_xi_ is not None:
        for j in range(d):
            parts: list[str] = []
            for l_idx, term in enumerate(model.sindy_terms_):
                coef = float(model.sindy_xi_[l_idx, j])
                if abs(coef) <= cutoff:
                    continue
                if term == "1":
                    parts.append(f"{coef:+.{prec}f}")
                else:
                    parts.append(f"{coef:+.{prec}f}*{term}")
            rhs = " ".join(parts) if parts else "0.0"
            eqs.append(f"d[{model.state_names_[j]}]/dt = {rhs}")
        return eqs

    f_z = model.state_loading_ @ model.F_ @ model.state_inv_
    c_z = model.state_mean_offset_ - f_z @ model.state_mean_offset_ + model.state_loading_ @ model.c_
    b_z = model.state_loading_ @ model.B_
    for j in range(d):
        parts = []
        for i in range(d):
            coef = float(f_z[j, i])
            if abs(coef) > cutoff:
                parts.append(f"{coef:+.{prec}f}*{model.state_names_[i]}[t]")
        for c in range(model.n_controls_):
            coef = float(b_z[j, c])
            if abs(coef) > cutoff:
                parts.append(f"{coef:+.{prec}f}*{model.control_names_[c]}[t]")
        if abs(float(c_z[j])) > cutoff:
            parts.append(f"{float(c_z[j]):+.{prec}f}")
        rhs = " ".join(parts) if parts else "0.0"
        eqs.append(f"{model.state_names_[j]}[t+1] = {rhs}")
    return eqs


def format_summary(model: "MultiObserverDynamics") -> str:
    """Return human- and agent-readable summary string."""
    if model.calculus_ is None:
        return "MultiObserverDynamics(unfitted)"
    m_eff = model.calculus_.audit_.m_eff if model.calculus_.audit_ is not None else "?"
    n_obs = len(model.calculus_.observer_names_)
    lines = [
        f"MultiObserverDynamics(mode={model.selected_mode_!r}, k={model.calculus_.k_}, "
        f"dt={model.dt_:.4g}, M_eff={m_eff}/{n_obs})"
    ]
    for eq in format_equations(model):
        lines.append(f"  {eq}")
    return "\n".join(lines)


def save_dynamics_npz(model: "MultiObserverDynamics", path: Union[str, Path]) -> Path:
    """Persist fitted `MultiObserverDynamics` to a compressed `.npz` archive (`allow_pickle=False`)."""
    if model.calculus_ is None or model.guard_ is None:
        raise RuntimeError("Cannot serialize an unfitted `MultiObserverDynamics`.")
    assert model.guard_.mean_ is not None and model.guard_.prec_ is not None

    calc_meta, arrays = pack_calculus_state(model.calculus_, prefix="calc_")
    arrays["state_mean_offset"] = np.asarray(model.state_mean_offset_, dtype=np.float64)
    arrays["state_loading"] = np.asarray(model.state_loading_, dtype=np.float64)
    arrays["state_inv"] = np.asarray(model.state_inv_, dtype=np.float64)
    arrays["F"] = np.asarray(model.F_, dtype=np.float64)
    arrays["B"] = np.asarray(model.B_, dtype=np.float64)
    arrays["c"] = np.asarray(model.c_, dtype=np.float64)
    arrays["Q"] = np.asarray(model.Q_, dtype=np.float64)
    arrays["mu0"] = np.asarray(model.mu0_, dtype=np.float64)
    arrays["P0"] = np.asarray(model.P0_, dtype=np.float64)
    arrays["generator_ct"] = np.asarray(model.generator_ct_, dtype=np.float64)
    arrays["coupling_matrix"] = np.asarray(model.coupling_matrix_, dtype=np.float64)
    arrays["guard_mean"] = np.asarray(model.guard_.mean_, dtype=np.float64)
    arrays["guard_prec"] = np.asarray(model.guard_.prec_, dtype=np.float64)

    has_sindy = model.sindy_xi_ is not None and model.sindy_q_rate_ is not None
    if has_sindy:
        assert model.sindy_xi_ is not None and model.sindy_q_rate_ is not None
        arrays["sindy_xi"] = np.asarray(model.sindy_xi_, dtype=np.float64)
        arrays["sindy_q_rate"] = np.asarray(model.sindy_q_rate_, dtype=np.float64)

    meta = {
        "model_type": "MultiObserverDynamics",
        "version": 1,
        "k": model.k,
        "dt": model.dt,
        "mode": model.mode,
        "selected_mode_": model.selected_mode_,
        "poly_degree": model.poly_degree,
        "include_trig": model.include_trig,
        "stlsq_thresholds": list(model.stlsq_thresholds) if model.stlsq_thresholds is not None else None,
        "n_subwindows": model.n_subwindows,
        "state_observer": model.state_observer,
        "state_witness": model.state_observer,
        "state_observer_": model.state_observer_,
        "k_candidates": list(model.k_candidates) if model.k_candidates is not None else None,
        "sindy_threshold": model.sindy_threshold,
        "sindy_threshold_": model.sindy_threshold_,
        "sindy_alpha": model.sindy_alpha,
        "em_iter": model.em_iter,
        "max_dim": model.max_dim,
        "n_iter": model.n_iter,
        "reg": model.reg,
        "student_t_df": model.student_t_df,
        "guard_quantile": model.guard_quantile,
        "nan_policy": model.nan_policy,
        "guard_radius_": model.guard_.radius_,
        "dt_": model.dt_,
        "is_uniform_dt_": model.is_uniform_dt_,
        "n_controls_": model.n_controls_,
        "control_names_": list(model.control_names_),
        "state_names_": list(model.state_names_),
        "state_units_": serialize_unit_tuple(model.state_units_),
        "state_bound_radius_": model.state_bound_radius_,
        "has_sindy": has_sindy,
        "sindy_terms_": list(model.sindy_terms_),
        "rollout_r2_": {
            k_r: (None if not np.isfinite(v_r) else float(v_r))
            for k_r, v_r in model.rollout_r2_.items()
        },
        "rollout_bic_": {
            k_r: (None if not np.isfinite(v_r) else float(v_r))
            for k_r, v_r in model.rollout_bic_.items()
        },
        "calc_meta": calc_meta,
    }
    arrays["__meta_utf8__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        np.savez_compressed(fh, **arrays)
    return out_path


def load_dynamics_npz(
    cls: type["MultiObserverDynamics"],
    path: Union[str, Path],
    *,
    device: Optional[Any] = None,
    dtype: Optional[Any] = None,
) -> "MultiObserverDynamics":
    """Load `MultiObserverDynamics` or legacy `MultiWitnessDynamics` `.npz` archive onto `device`."""
    eff_dtype = "float64" if dtype is None else dtype
    with np.load(str(path), allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8"))
        if meta.get("model_type") not in ("MultiObserverDynamics", "MultiWitnessDynamics"):
            raise ValueError(
                f"Expected MultiObserverDynamics archive, got {meta.get('model_type')!r}."
            )

        state_obs = meta.get("state_observer")
        if state_obs is None:
            state_obs = meta.get("state_witness")
        calc_meta = meta.get("calc_meta", meta.get("calc"))
        if calc_meta is None:
            raise ValueError("Dynamics archive missing `calc_meta`.")

        obj = cls(
            k=meta["k"],
            dt=float(meta.get("dt", meta.get("dt_", 1.0))),
            mode=str(meta["mode"]),
            poly_degree=int(meta["poly_degree"]),
            include_trig=bool(meta.get("include_trig", False)),
            stlsq_thresholds=meta.get("stlsq_thresholds"),
            n_subwindows=int(meta.get("n_subwindows", 60)),
            state_observer=state_obs,
            k_candidates=meta.get("k_candidates"),
            max_dim=meta.get("max_dim", "auto"),
            n_iter=int(meta["n_iter"]),
            em_iter=int(meta["em_iter"]),
            reg=float(meta["reg"]),
            student_t_df=meta["student_t_df"],
            nan_policy=str(meta.get("nan_policy", "raise")),
            device=device,
            dtype=dtype,
            sindy_threshold=meta.get("sindy_threshold"),
            sindy_alpha=float(meta.get("sindy_alpha", 1e-4)),
            guard_quantile=float(meta.get("guard_quantile", 0.99)),
        )
        calc = unpack_calculus_state(
            calc_meta, npz, prefix="calc_", device=device, dtype=eff_dtype
        )
        obj.calculus_ = calc
        obj.k_ = calc.k_
        obj.k_cv_scores_ = dict(calc.k_cv_scores_)
        obj.audit_ = calc.audit_
        obj.observer_names_ = calc.observer_names_
        obj.state_observer_ = meta.get("state_observer_", state_obs)
        if obj.state_observer is None and obj.state_observer_ is not None:
            obj.state_observer = str(obj.state_observer_)

        obj.selected_mode_ = str(meta["selected_mode_"])
        obj.sindy_threshold_ = float(meta.get("sindy_threshold_") or 0.0)
        obj.dt_ = float(meta["dt_"])
        obj.is_uniform_dt_ = bool(meta["is_uniform_dt_"])
        obj.n_controls_ = int(meta["n_controls_"])
        obj.control_names_ = tuple(str(x) for x in meta["control_names_"])
        obj.state_names_ = tuple(str(x) for x in meta["state_names_"])
        obj.state_units_ = deserialize_unit_tuple(meta["state_units_"])
        obj.state_bound_radius_ = float(meta["state_bound_radius_"])

        obj.state_mean_offset_ = np.asarray(npz["state_mean_offset"], dtype=np.float64)
        obj.state_loading_ = np.asarray(npz["state_loading"], dtype=np.float64)
        obj.state_inv_ = np.asarray(npz["state_inv"], dtype=np.float64)
        obj.F_ = np.asarray(npz["F"], dtype=np.float64)
        obj.B_ = np.asarray(npz["B"], dtype=np.float64)
        obj.c_ = np.asarray(npz["c"], dtype=np.float64)
        obj.Q_ = np.asarray(npz["Q"], dtype=np.float64)
        obj.mu0_ = np.asarray(npz["mu0"], dtype=np.float64)
        obj.P0_ = np.asarray(npz["P0"], dtype=np.float64)
        obj.generator_ct_ = np.asarray(npz["generator_ct"], dtype=np.float64)
        obj.coupling_matrix_ = np.asarray(npz["coupling_matrix"], dtype=np.float64)

        guard = ManifoldGuard(quantile=obj.guard_quantile, device=device, dtype=eff_dtype)
        guard.mean_ = np.asarray(npz["guard_mean"], dtype=np.float64)
        guard.prec_ = np.asarray(npz["guard_prec"], dtype=np.float64)
        guard.radius_ = float(meta["guard_radius_"])
        if calc._B is not None:
            guard._B = calc._B
            guard._mean_b = calc._B.asarray(guard.mean_)
            guard._prec_b = calc._B.asarray(guard.prec_)
        obj.guard_ = guard

        if bool(meta.get("has_sindy", False)):
            obj.sindy_xi_ = np.asarray(npz["sindy_xi"], dtype=np.float64)
            obj.sindy_q_rate_ = np.asarray(npz["sindy_q_rate"], dtype=np.float64)
            obj.sindy_terms_ = tuple(str(x) for x in meta["sindy_terms_"])
        obj.rollout_r2_ = {
            str(k_r): (float("nan") if v_r is None else float(v_r))
            for k_r, v_r in meta.get("rollout_r2_", {}).items()
        }
        obj.rollout_bic_ = {
            str(k_r): (float("nan") if v_r is None else float(v_r))
            for k_r, v_r in meta.get("rollout_bic_", {}).items()
        }
        return obj
