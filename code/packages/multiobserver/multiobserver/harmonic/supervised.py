"""Supervised Multi-Observer Predictor with exact H4 Gaussian Characteristic-Function Lifting."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from ..backend import resolve_backend
from ..core import MaxDimSpec, MultiObserverCalculus, pack_calculus_state, unpack_calculus_state, validate_max_dim
from ..core.lazy_ops import prepare_encoded_view
from ..results import AuditReport, InferenceResult, PredictionResult
from ..units import (
    NormalizedUnit,
    Observer,
    ObserverInput,
    UnitSpec,
    collapse_target_std,
    decode_observer_matrix,
    deserialize_unit_tuple,
    maybe_wrap_lazy_2d,
    normalize_unit_spec,
    resolve_views_and_units,
    serialize_unit_tuple,
    validate_exposure_policy,
    validate_nan_policy,
)
from .eb import (
    apply_canonical_frame,
    build_posterior_cov,
    fit_harmonic_eb_readout,
    fit_stein_canonical_frame,
    validate_harmonics_spec,
)
from .lift import (
    build_harmonic_wavevectors,
    harmonic_mean_and_avg_cov,
    harmonic_mean_and_quad_var,
    harmonic_mean_only,
)


class HarmonicSupervisedMultiObserver:
    """Supervised Multi-Observer Predictor with Stein-aligned H4 Harmonic Empirical-Bayes Readout."""

    def __init__(
        self,
        k: Optional[int] = None,
        *,
        harmonics: Union[int, str] = "auto",
        harmonics_candidates: Optional[Sequence[int]] = None,
        harmonic_omega: float = 0.75,
        include_interactions: bool = True,
        joint: bool = False,
        k_candidates: Optional[Sequence[int]] = None,
        max_dim: MaxDimSpec = "auto",
        scale_policy: Optional[Union[str, Mapping[str, str]]] = None,
        exposure: Union[str, Mapping[str, str]] = "none",
        y_exposure: str = "none",
        n_iter: int = 40,
        reg: float = 1e-4,
        student_t_df: Optional[float] = None,
        nan_policy: str = "raise",
        device: Optional[Any] = None,
        dtype: Any = "float64",
    ) -> None:
        h_spec, h_cands = validate_harmonics_spec(harmonics, harmonics_candidates)
        if not np.isfinite(harmonic_omega) or float(harmonic_omega) <= 0.0:
            raise ValueError(f"`harmonic_omega` must be finite and > 0, got {harmonic_omega!r}.")

        self.k = k
        self.harmonics: Union[int, str] = h_spec
        self.harmonics_candidates: Optional[tuple[int, ...]] = h_cands
        self.harmonic_omega = float(harmonic_omega)
        self.include_interactions = bool(include_interactions)
        self.joint = bool(joint)
        self.k_candidates = k_candidates
        self.max_dim = validate_max_dim(max_dim)
        self.scale_policy = scale_policy
        self.exposure = exposure
        self.y_exposure = validate_exposure_policy(y_exposure)
        self.n_iter = int(n_iter)
        self.reg = float(reg)
        self.student_t_df = student_t_df
        self.nan_policy = validate_nan_policy(nan_policy)
        self.device = device
        self.dtype = dtype

        self.calculus_: Optional[MultiObserverCalculus] = None
        self.k_: int = 0
        self.k_cv_scores_: dict[int, float] = {}
        self.audit_: Optional[AuditReport] = None
        self.harmonics_: int = 0
        self.harmonic_evidence_: dict[int, float] = {}
        self.harmonic_loo_r2_: dict[int, float] = {}
        self.latent_mean_: Optional[np.ndarray] = None
        self.latent_proj_: Optional[np.ndarray] = None
        self.wavevectors_: Optional[np.ndarray] = None
        self.readout_mu_: Optional[np.ndarray] = None
        self.readout_C_: Optional[np.ndarray] = None
        self.readout_psi_: Optional[np.ndarray] = None
        self.eb_alpha_: float = 1.0
        self.eb_beta_: float = 1.0
        self.y_units_: Optional[tuple[NormalizedUnit, ...]] = None

    def fit(
        self,
        views: Mapping[str, ObserverInput],
        y: ObserverInput,
        *,
        units: Optional[Mapping[str, UnitSpec]] = None,
        y_units: Optional[UnitSpec] = None,
        groups: Optional[Sequence[object]] = None,
        rho_threshold: float = 0.35,
        allow_monotonic: bool = False,
        warn_underdetermined: bool = False,
    ) -> "HarmonicSupervisedMultiObserver":
        """Fit shared multi-observer manifold and exact H4 harmonic Empirical-Bayes readout."""
        if len(views) < 2:
            raise ValueError("`HarmonicSupervisedMultiObserver` requires at least 2 input observers.")
        allow_nan = self.nan_policy == "marginalize"
        B = resolve_backend(self.device, self.dtype, inputs=(views, y))
        with B.context():
            allow_lazy_y = self.max_dim is None
            if isinstance(y, Observer):
                y_b = maybe_wrap_lazy_2d(B, y.data, "target y", allow_nan=False, allow_lazy=allow_lazy_y)
                resolved_y_units = y.units
            else:
                if allow_lazy_y and getattr(y, "ndim", 0) == 2:
                    y_b = maybe_wrap_lazy_2d(B, y, "target y", allow_nan=False, allow_lazy=True)
                else:
                    y_12 = B.to_1d_or_2d(y, "target y", allow_nan=False)
                    y_b = y_12[:, None] if y_12.ndim == 1 else y_12
                if y_units is None:
                    raise ValueError("Target `y` must be an `Observer` or paired with explicit `y_units=`.")
                resolved_y_units = normalize_unit_spec(y_units, int(y_b.shape[1]), "target y")

            names, mats, resolved_units = resolve_views_and_units(
                B, views, units, allow_nan=allow_nan, allow_lazy=True
            )
            if int(y_b.shape[0]) != int(mats[0].shape[0]):
                raise ValueError(f"Target `y` has {int(y_b.shape[0])} rows, expected {int(mats[0].shape[0])}.")

            clean_groups = list(groups) if groups is not None else None
            in_views = {n: mats[i] for i, n in enumerate(names)}
            eff_dev = self.device if self.device is not None else ("torch-cpu" if (B.is_torch and B.device_str == "cpu") else B.device_str)

            calc = MultiObserverCalculus(
                k=self.k,
                k_candidates=self.k_candidates,
                max_dim=self.max_dim,
                scale_policy=self.scale_policy,
                exposure=self.exposure,
                n_iter=self.n_iter,
                reg=self.reg,
                student_t_df=self.student_t_df,
                nan_policy=self.nan_policy,
                device=eff_dev,
                dtype=self.dtype,
            )
            if self.joint:
                t_key = "__target__"
                while t_key in in_views:
                    t_key = f"_{t_key}_"
                calc._fit_internal(
                    {**in_views, t_key: y_b},
                    units={**resolved_units, t_key: resolved_y_units},
                    groups=clean_groups,
                    rho_threshold=rho_threshold,
                    allow_monotonic=allow_monotonic,
                    warn_underdetermined=warn_underdetermined,
                    _target=t_key,
                    _target_exposure=self.y_exposure,
                )
            else:
                calc.fit(
                    in_views,
                    units=resolved_units,
                    groups=clean_groups,
                    rho_threshold=rho_threshold,
                    allow_monotonic=allow_monotonic,
                    warn_underdetermined=warn_underdetermined,
                )

            lat_tr, cov_tr, std_tr, _, _, _ = calc._infer_backend(
                B,
                in_views,
                groups=clean_groups,
                ungrouped=(clean_groups is None),
                ood_scale=False,
                nan_policy=self.nan_policy,
            )
            cov_tr_n = build_posterior_cov(B, cov_tr, std_tr)
            y_int, _, _, _ = prepare_encoded_view(B, y_b, resolved_y_units, self.y_exposure)
            mu_s, proj_p = fit_stein_canonical_frame(B, lat_tr, cov_tr_n, y_int)
            m_tilde_tr, cov_tilde_tr = apply_canonical_frame(B, lat_tr, cov_tr_n, mu_s, proj_p)

            best_ev = -math.inf
            best_h = 0 if self.harmonics_candidates is None else self.harmonics_candidates[0]
            best_w_np = np.zeros((0, calc.k_), dtype=np.float64)
            ev_scores: dict[int, float] = {}
            loo_scores: dict[int, float] = {}
            max_d_phi = max(256, 4 * int(m_tilde_tr.shape[0]))
            h_iter = self.harmonics_candidates if self.harmonics_candidates is not None else range(0, 1024)
            declines_h = 0

            for h_cand in h_iter:
                w_cand_np = build_harmonic_wavevectors(
                    calc.k_,
                    h_cand,
                    omega0=self.harmonic_omega,
                    include_interactions=self.include_interactions,
                )
                if self.harmonics_candidates is None and h_cand >= 2 and (calc.k_ + 2 * len(w_cand_np) > max_d_phi):
                    break
                w_cand = B.asarray(w_cand_np)
                phi_m = harmonic_mean_only(B, m_tilde_tr, cov_tilde_tr, w_cand)
                _, _, _, log_ev, loo_r2, _, _ = fit_harmonic_eb_readout(
                    B, phi_m, B.zeros((int(phi_m.shape[1]), int(phi_m.shape[1]))), y_int
                )
                ev_scores[h_cand] = round(log_ev, 6)
                loo_scores[h_cand] = round(loo_r2, 6)
                if log_ev > best_ev:
                    best_ev = log_ev
                    best_h = h_cand
                    best_w_np = w_cand_np
                    declines_h = 0
                elif self.harmonics_candidates is None:
                    declines_h += 1
                    if declines_h >= 2:
                        break

            best_w = B.asarray(best_w_np)
            phi_m_best, avg_cov_best = harmonic_mean_and_avg_cov(B, m_tilde_tr, cov_tilde_tr, best_w)
            mu_y_f, c_y_f, psi_y_f, _, _, alpha_f, beta_f = fit_harmonic_eb_readout(
                B, phi_m_best, avg_cov_best, y_int
            )

            self.calculus_ = calc
            self.k_ = calc.k_
            self.k_cv_scores_ = dict(calc.k_cv_scores_)
            self.audit_ = calc.audit_
            self.harmonics_ = int(best_h)
            self.harmonic_evidence_ = ev_scores
            self.harmonic_loo_r2_ = loo_scores
            self.latent_mean_ = B.to_numpy(mu_s)
            self.latent_proj_ = B.to_numpy(proj_p)
            self.wavevectors_ = best_w_np
            self.readout_mu_ = B.to_numpy(mu_y_f)
            self.readout_C_ = B.to_numpy(c_y_f)
            self.readout_psi_ = B.to_numpy(psi_y_f)
            self.eb_alpha_ = alpha_f
            self.eb_beta_ = beta_f
            self.y_units_ = resolved_y_units
            return self

    def infer(
        self,
        subset_views: Mapping[str, ObserverInput],
        *,
        groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False,
        student_t_df: Optional[float] = None,
        nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> InferenceResult:
        if self.calculus_ is None:
            raise RuntimeError("Call `.fit()` before `.infer()`.")
        return self.calculus_.infer(
            subset_views,
            groups=groups,
            ungrouped=ungrouped,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
            as_tensor=as_tensor,
        )

    def predict(
        self,
        subset_views: Mapping[str, ObserverInput],
        *,
        groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False,
        student_t_df: Optional[float] = None,
        nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> PredictionResult:
        """Predict target mean and calibrated predictive std from any observed observer subset."""
        if (
            self.calculus_ is None
            or self.latent_mean_ is None
            or self.latent_proj_ is None
            or self.wavevectors_ is None
            or self.readout_mu_ is None
            or self.readout_C_ is None
            or self.readout_psi_ is None
            or self.y_units_ is None
        ):
            raise RuntimeError("Call `.fit()` before `.predict()`.")
        B = self.calculus_._active_backend(subset_views, as_tensor=as_tensor)
        with B.context():
            lat, cov, std_lat, infl, sub, _ = self.calculus_._infer_backend(
                B,
                subset_views,
                groups=groups,
                ungrouped=ungrouped,
                student_t_df=student_t_df,
                nan_policy=nan_policy,
            )
            cov_n = build_posterior_cov(B, cov, std_lat)
            m_tilde, cov_tilde = apply_canonical_frame(
                B, lat, cov_n, B.asarray(self.latent_mean_), B.asarray(self.latent_proj_)
            )
            c_b = B.asarray(self.readout_C_)
            mu_b = B.asarray(self.readout_mu_)
            psi_b = B.asarray(self.readout_psi_)
            phi_mean, var_lat = harmonic_mean_and_quad_var(
                B, m_tilde, cov_tilde, B.asarray(self.wavevectors_), c_b
            )
            mean_int = phi_mean @ c_b.T + mu_b[None, :]
            mean = decode_observer_matrix(B, mean_int, self.y_units_)
            tau_sq = B.clip(infl * infl, min_val=1.0)
            std_int = B.sqrt(B.clip(var_lat + tau_sq[:, None] * psi_b[None, :], min_val=1e-12))
            std = collapse_target_std(B, mean_int, std_int, self.y_units_)
            return PredictionResult(
                mean=B.to_output(mean, as_tensor=as_tensor),
                std=B.to_output(std, as_tensor=as_tensor),
                ood_inflation=B.to_output(infl, as_tensor=as_tensor),
                latent=B.to_output(lat, as_tensor=as_tensor),
                subset=sub,
                units=self.y_units_,
            )

    def save_npz(self, path: Union[str, Path]) -> Path:
        if (
            self.calculus_ is None
            or self.latent_mean_ is None
            or self.latent_proj_ is None
            or self.wavevectors_ is None
            or self.readout_mu_ is None
            or self.readout_C_ is None
            or self.readout_psi_ is None
            or self.y_units_ is None
        ):
            raise RuntimeError("Call `.fit()` before `.save_npz()`.")
        calc_meta, arrays = pack_calculus_state(self.calculus_, prefix="calc_")
        arrays["latent_mean"] = self.latent_mean_
        arrays["latent_proj"] = self.latent_proj_
        arrays["wavevectors"] = self.wavevectors_
        arrays["readout_mu"] = self.readout_mu_
        arrays["readout_C"] = self.readout_C_
        arrays["readout_psi"] = self.readout_psi_
        meta = {
            "model_type": "HarmonicSupervisedMultiObserver",
            "version": 1,
            "harmonics": self.harmonics,
            "harmonics_candidates": list(self.harmonics_candidates) if self.harmonics_candidates is not None else None,
            "harmonic_omega": self.harmonic_omega,
            "include_interactions": self.include_interactions,
            "joint": self.joint,
            "harmonics_": self.harmonics_,
            "harmonic_evidence_": {str(k): float(v) for k, v in self.harmonic_evidence_.items()},
            "harmonic_loo_r2_": {str(k): float(v) for k, v in self.harmonic_loo_r2_.items()},
            "eb_alpha_": self.eb_alpha_,
            "eb_beta_": self.eb_beta_,
            "y_exposure": self.y_exposure,
            "y_units": serialize_unit_tuple(self.y_units_),
            "calc": calc_meta,
        }
        arrays["__meta_utf8__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        out_path = Path(path)
        if out_path.suffix != ".npz":
            out_path = out_path.with_name(out_path.name + ".npz")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(out_path), **arrays)
        return out_path

    @classmethod
    def load_npz(
        cls,
        path: Union[str, Path],
        *,
        device: Optional[Any] = None,
        dtype: Any = "float64",
    ) -> "HarmonicSupervisedMultiObserver":
        with np.load(str(path), allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8"))
            if meta.get("model_type") not in ("HarmonicSupervisedMultiObserver", "HarmonicSupervisedMultiWitness"):
                raise ValueError(
                    f"Expected HarmonicSupervisedMultiObserver archive, got {meta.get('model_type')!r}."
                )
            calc = unpack_calculus_state(meta["calc"], npz, prefix="calc_", device=device, dtype=dtype)
            obj = cls(
                k=calc.k,
                harmonics=meta["harmonics"],
                harmonics_candidates=meta["harmonics_candidates"],
                harmonic_omega=float(meta["harmonic_omega"]),
                include_interactions=bool(meta.get("include_interactions", True)),
                joint=bool(meta["joint"]),
                k_candidates=calc.k_candidates,
                max_dim=calc.max_dim,
                scale_policy=calc.scale_policy,
                exposure=calc.exposure,
                y_exposure=str(meta.get("y_exposure", "none")),
                n_iter=calc.n_iter,
                reg=calc.reg,
                student_t_df=calc.student_t_df,
                nan_policy=calc.nan_policy,
                device=device,
                dtype=dtype,
            )
            obj.calculus_ = calc
            obj.k_ = calc.k_
            obj.k_cv_scores_ = dict(calc.k_cv_scores_)
            obj.audit_ = calc.audit_
            obj.harmonics_ = int(meta["harmonics_"])
            obj.harmonic_evidence_ = {int(k): float(v) for k, v in meta["harmonic_evidence_"].items()}
            obj.harmonic_loo_r2_ = {int(k): float(v) for k, v in meta["harmonic_loo_r2_"].items()}
            obj.eb_alpha_ = float(meta["eb_alpha_"])
            obj.eb_beta_ = float(meta["eb_beta_"])
            obj.y_units_ = deserialize_unit_tuple(meta["y_units"])
            obj.latent_mean_ = np.asarray(npz["latent_mean"], dtype=np.float64)
            obj.latent_proj_ = np.asarray(npz["latent_proj"], dtype=np.float64)
            obj.wavevectors_ = np.asarray(npz["wavevectors"], dtype=np.float64)
            obj.readout_mu_ = np.asarray(npz["readout_mu"], dtype=np.float64)
            obj.readout_C_ = np.asarray(npz["readout_C"], dtype=np.float64)
            obj.readout_psi_ = np.asarray(npz["readout_psi"], dtype=np.float64)
            return obj
