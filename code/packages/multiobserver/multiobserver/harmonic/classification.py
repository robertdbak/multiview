"""Multi-Observer Classifier with Stein-aligned H4 Harmonic Lifting + MacKay Empirical-Bayes Readout.

Combines Stein second-order canonical O(K) lifting (unbounded `harmonics="auto"` selected by
BIC-penalized stratified 50/50 validation softmax log-likelihood) and Empirical-Bayes EIV class
readouts with calibrated temperature softmax and smooth OOD prior retreat.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from ..backend import resolve_backend
from ..core import MaxDimSpec, MultiObserverCalculus, pack_calculus_state, unpack_calculus_state, validate_max_dim
from ..results import AuditReport, ClassificationResult, InferenceResult
from ..units import ObserverInput, UnitSpec, is_torch_tensor, resolve_views_and_units, validate_nan_policy
from .eb import (
    PosteriorCovSpec,
    apply_canonical_frame,
    build_posterior_cov,
    fit_harmonic_eb_readout,
    fit_stein_canonical_frame,
    validate_harmonics_spec,
)
from .lift import build_harmonic_wavevectors, harmonic_mean_and_avg_cov, harmonic_mean_only


def _calibrate_logit_scale(B: Any, eta_tr: Any, codes_b: Any) -> float:
    """Fit positive scalar logit inverse-temperature `beta > 0` maximizing penalized log-likelihood.

    Because `beta > 0` multiplies all class scores identically, `argmax_c(beta * eta_c) == argmax_c(eta)`
    holds strictly for every in-distribution prediction while yielding calibrated softmax probabilities.
    """
    n_rows = int(eta_tr.shape[0])
    rows_b = B.arange(n_rows, as_int=True)
    eta_c = eta_tr - B.mean(eta_tr, axis=1, keepdims=True)
    best_beta = 4.0
    best_obj = -math.inf
    for cand in (0.5, 1.0, 2.0, 4.0, 6.0, 9.0, 13.0, 18.0, 25.0):
        probs = B.softmax(eta_c * cand, axis=1)
        ll = B.scalar(B.mean(B.log(B.clip(probs[rows_b, codes_b], min_val=1e-15))))
        obj = ll - 1e-4 * (cand * cand)
        if obj > best_obj:
            best_obj = obj
            best_beta = cand
    return float(best_beta)


class HarmonicClassificationMultiObserver:
    """Multi-Observer Classifier with Stein-H4 Characteristic-Function Lifting + MacKay EB Readout."""

    def __init__(
        self,
        k: Optional[int] = None,
        *,
        harmonics: Union[int, str] = "auto",
        harmonics_candidates: Optional[Sequence[int]] = None,
        harmonic_omega: float = 0.75,
        include_interactions: bool = True,
        joint: bool = True,
        class_weight: str = "empirical",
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
        if class_weight not in ("empirical", "balanced"):
            raise ValueError(f"`class_weight` must be 'empirical' or 'balanced', got {class_weight!r}.")
        h_spec, h_cands = validate_harmonics_spec(harmonics, harmonics_candidates)
        if not np.isfinite(harmonic_omega) or float(harmonic_omega) <= 0.0:
            raise ValueError(f"`harmonic_omega` must be finite and > 0, got {harmonic_omega!r}.")

        self.k = k
        self.harmonics: Union[int, str] = h_spec
        self.harmonics_candidates: Optional[tuple[int, ...]] = h_cands
        self.harmonic_omega = float(harmonic_omega)
        self.include_interactions = bool(include_interactions)
        self.joint = bool(joint)
        self.class_weight = class_weight
        self.k_candidates = k_candidates
        self.max_dim = validate_max_dim(max_dim)
        self.scale_policy = scale_policy
        self.exposure = exposure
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
        self.classes_: Optional[np.ndarray] = None
        self.mu_y_: Optional[np.ndarray] = None
        self.c_y_: Optional[np.ndarray] = None
        self.psi_y_: Optional[np.ndarray] = None
        self.logit_scale_: float = 4.0
        self.log_priors_: Optional[np.ndarray] = None
        self.emp_log_priors_: Optional[np.ndarray] = None

    def fit(
        self,
        views: Mapping[str, ObserverInput],
        y: Any,
        *,
        units: Optional[Mapping[str, UnitSpec]] = None,
        groups: Optional[Sequence[object]] = None,
        rho_threshold: float = 0.35,
        allow_monotonic: bool = False,
        warn_underdetermined: bool = False,
    ) -> "HarmonicClassificationMultiObserver":
        """Fit shared multi-observer manifold, Stein-H4 lifting, and MacKay EB class readout."""
        if len(views) < 2:
            raise ValueError("`HarmonicClassificationMultiObserver` requires at least 2 input observers.")
        y_raw = y.detach().cpu().numpy() if is_torch_tensor(y) else np.asarray(y)
        if y_raw.ndim == 2 and y_raw.shape[1] == 1:
            y_raw = y_raw[:, 0]
        if y_raw.ndim != 1 or y_raw.shape[0] < 4:
            raise ValueError(f"Target `y` must be 1D with >= 4 rows, got shape {y_raw.shape}.")
        if np.issubdtype(y_raw.dtype, np.floating) and not np.all(np.isfinite(y_raw)):
            raise ValueError("Target `y` contains NaN or Inf class labels.")
        if y_raw.dtype == object and any(
            x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) for x in y_raw
        ):
            raise ValueError("Target `y` contains None, NaN, or Inf class labels.")

        allow_nan = self.nan_policy == "marginalize"
        B = resolve_backend(self.device, self.dtype, inputs=views)
        with B.context():
            names, mats, resolved_units = resolve_views_and_units(
                B, views, units, allow_nan=allow_nan, allow_lazy=True
            )
            if y_raw.shape[0] != int(mats[0].shape[0]):
                raise ValueError(f"Target `y` has {y_raw.shape[0]} rows, expected {int(mats[0].shape[0])}.")

            classes, y_codes = np.unique(y_raw, return_inverse=True)
            n_classes = len(classes)
            if n_classes < 2:
                raise ValueError(
                    f"`HarmonicClassificationMultiObserver` requires at least 2 distinct classes, got {n_classes}."
                )

            clean_groups = list(groups) if groups is not None else None
            in_views = {n: mats[i] for i, n in enumerate(names)}
            eff_dev = (
                self.device
                if self.device is not None
                else ("torch-cpu" if (B.is_torch and B.device_str == "cpu") else B.device_str)
            )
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
            codes_b = B.as_int(y_codes)
            y_oh = B.eye(n_classes)[codes_b]
            y_joint = B.to_float(codes_b)[:, None] if n_classes == 2 else y_oh
            if self.joint:
                t_key = "__class_target__"
                while t_key in in_views:
                    t_key = f"_{t_key}_"
                calc._fit_internal(
                    {**in_views, t_key: y_joint},
                    units={**resolved_units, t_key: ("class_indicator",) * int(y_joint.shape[1])},
                    groups=clean_groups,
                    rho_threshold=rho_threshold,
                    allow_monotonic=allow_monotonic,
                    warn_underdetermined=warn_underdetermined,
                    _target=t_key,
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
                B, in_views, groups=clean_groups, ungrouped=(clean_groups is None),
                ood_scale=True, nan_policy=self.nan_policy,
            )
            B.empty_cache()
            cov_tr_spec = build_posterior_cov(B, cov_tr, std_tr)
            mu_s, proj_p = fit_stein_canonical_frame(B, lat_tr, cov_tr_spec, y_oh)
            m_tilde_tr, cov_tilde_tr = apply_canonical_frame(B, lat_tr, cov_tr_spec, mu_s, proj_p)

            best_ev = -math.inf
            best_h = 0 if self.harmonics_candidates is None else self.harmonics_candidates[0]
            best_w_np = np.zeros((0, calc.k_), dtype=np.float64)
            ev_scores: dict[int, float] = {}
            loo_scores: dict[int, float] = {}

            if self.harmonics_candidates is not None and len(self.harmonics_candidates) == 1:
                best_h = self.harmonics_candidates[0]
                best_w_np = build_harmonic_wavevectors(
                    calc.k_, best_h, omega0=self.harmonic_omega, include_interactions=self.include_interactions
                )
                ev_scores[best_h] = 0.0
                loo_scores[best_h] = 0.0
            else:
                rng_h = np.random.default_rng(0)
                tr_l, va_l = [], []
                for ci in range(n_classes):
                    ix_c = rng_h.permutation(np.where(y_codes == ci)[0])
                    if len(ix_c) >= 2:
                        mid = max(1, len(ix_c) // 2)
                        tr_l.append(ix_c[:mid])
                        va_l.append(ix_c[mid:])
                    elif len(ix_c) == 1:
                        tr_l.append(ix_c)
                        va_l.append(ix_c)
                tr_h_np, va_h_np = np.concatenate(tr_l), np.concatenate(va_l)
                tr_hb, va_hb = B.as_int(tr_h_np), B.as_int(va_h_np)
                cov_tr_h = (
                    cov_tilde_tr.subset_rows(tr_hb)
                    if isinstance(cov_tilde_tr, PosteriorCovSpec)
                    else (cov_tilde_tr if cov_tilde_tr.ndim == 2 else cov_tilde_tr[tr_hb])
                )
                cov_va_h = (
                    cov_tilde_tr.subset_rows(va_hb)
                    if isinstance(cov_tilde_tr, PosteriorCovSpec)
                    else (cov_tilde_tr if cov_tilde_tr.ndim == 2 else cov_tilde_tr[va_hb])
                )
                y_oh_tr = y_oh[tr_hb]
                codes_tr_b = B.as_int(y_codes[tr_h_np])
                codes_va_b = B.as_int(y_codes[va_h_np])
                n_va_h = max(2, len(va_h_np))
                rows_va_b = B.arange(len(va_h_np), as_int=True)
                bic_pen = 0.5 * math.log(float(n_va_h)) / float(n_va_h)
                max_d_phi = max(256, 4 * len(tr_h_np))
                h_iter = self.harmonics_candidates if self.harmonics_candidates is not None else range(0, 1024)
                declines_h = 0

                for h_cand in h_iter:
                    w_cand_np = build_harmonic_wavevectors(
                        calc.k_, h_cand, omega0=self.harmonic_omega, include_interactions=self.include_interactions
                    )
                    if self.harmonics_candidates is None and h_cand >= 2 and (calc.k_ + 2 * len(w_cand_np) > max_d_phi):
                        break
                    w_cand = B.asarray(w_cand_np)
                    phi_tr_h = harmonic_mean_only(B, m_tilde_tr[tr_hb], cov_tr_h, w_cand)
                    d_phi_h = int(phi_tr_h.shape[1])
                    mu_h, cy_h, _, _, _, _, _ = fit_harmonic_eb_readout(
                        B, phi_tr_h, B.zeros((d_phi_h, d_phi_h)), y_oh_tr
                    )
                    beta_h = _calibrate_logit_scale(B, phi_tr_h @ cy_h.T + mu_h[None, :], codes_tr_b)
                    del phi_tr_h
                    phi_va_h = harmonic_mean_only(B, m_tilde_tr[va_hb], cov_va_h, w_cand)
                    eta_va = phi_va_h @ cy_h.T + mu_h[None, :]
                    del phi_va_h
                    eta_va_c = eta_va - B.mean(eta_va, axis=1, keepdims=True)
                    probs_va = B.softmax(eta_va_c * beta_h, axis=1)
                    ll_va = B.scalar(B.mean(B.log(B.clip(probs_va[rows_va_b, codes_va_b], min_val=1e-15))))
                    acc_va = B.scalar(B.mean(B.to_float(B.argmax(probs_va, axis=1) == codes_va_b)))
                    del eta_va, eta_va_c, probs_va
                    if len(tr_h_np) * d_phi_h > 8_000_000:
                        B.empty_cache()
                    score_h = ll_va - bic_pen * float(h_cand)
                    ev_scores[h_cand] = round(score_h, 6)
                    loo_scores[h_cand] = round(acc_va, 6)
                    if score_h > best_ev:
                        best_ev = score_h
                        best_h = h_cand
                        best_w_np = w_cand_np
                        declines_h = 0
                    elif self.harmonics_candidates is None:
                        declines_h += 1
                        if declines_h >= 2:
                            break
                del tr_hb, va_hb, cov_tr_h, cov_va_h, y_oh_tr
                B.empty_cache()

            phi_tr, avg_phi_cov = harmonic_mean_and_avg_cov(B, m_tilde_tr, cov_tilde_tr, B.asarray(best_w_np))
            best_mu_y, best_c_y, best_psi_y, _, _, _, _ = fit_harmonic_eb_readout(B, phi_tr, avg_phi_cov, y_oh)
            eta_tr = phi_tr @ best_c_y.T + best_mu_y[None, :]
            logit_scale = _calibrate_logit_scale(B, eta_tr, codes_b)
            if self.harmonics_candidates is not None and len(self.harmonics_candidates) == 1:
                eta_tr_c = eta_tr - B.mean(eta_tr, axis=1, keepdims=True)
                probs_tr = B.softmax(eta_tr_c * logit_scale, axis=1)
                rows_tr_b = B.arange(int(eta_tr.shape[0]), as_int=True)
                ev_scores[best_h] = round(
                    B.scalar(B.mean(B.log(B.clip(probs_tr[rows_tr_b, codes_b], min_val=1e-15)))), 6
                )
                loo_scores[best_h] = round(
                    B.scalar(B.mean(B.to_float(B.argmax(probs_tr, axis=1) == codes_b))), 6
                )

            counts = np.bincount(y_codes, minlength=n_classes).astype(np.float64)
            emp_priors = np.maximum(counts / float(max(1, len(y_codes))), 1e-12)
            emp_log_priors = np.log(emp_priors / np.sum(emp_priors))
            if self.class_weight == "balanced":
                log_priors = np.full(n_classes, -math.log(float(n_classes)), dtype=np.float64)
            else:
                log_priors = emp_log_priors.copy()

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
            self.classes_ = classes
            self.mu_y_ = B.to_numpy(best_mu_y)
            self.c_y_ = B.to_numpy(best_c_y)
            self.psi_y_ = B.to_numpy(best_psi_y)
            self.logit_scale_ = logit_scale
            self.log_priors_ = log_priors
            self.emp_log_priors_ = emp_log_priors
            return self

    def infer(
        self, subset_views: Mapping[str, ObserverInput], *, groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False, student_t_df: Optional[float] = None, nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> InferenceResult:
        if self.calculus_ is None:
            raise RuntimeError("Call `.fit()` before `.infer()`.")
        return self.calculus_.infer(
            subset_views, groups=groups, ungrouped=ungrouped,
            student_t_df=student_t_df, nan_policy=nan_policy, as_tensor=as_tensor,
        )

    def _require_fitted(self, op: str) -> None:
        if (
            self.calculus_ is None or self.latent_mean_ is None or self.latent_proj_ is None
            or self.wavevectors_ is None or self.classes_ is None or self.mu_y_ is None
            or self.c_y_ is None or self.psi_y_ is None or self.log_priors_ is None
            or self.emp_log_priors_ is None
        ):
            raise RuntimeError(f"Call `.fit()` before `{op}`.")

    def predict_proba(
        self, subset_views: Mapping[str, ObserverInput], *, groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False, student_t_df: Optional[float] = None, nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> ClassificationResult:
        """Return calibrated posterior class probabilities moderated by subset & OOD uncertainty."""
        self._require_fitted(".predict_proba()")
        assert (
            self.calculus_ is not None and self.classes_ is not None and self.mu_y_ is not None
            and self.c_y_ is not None and self.log_priors_ is not None and self.emp_log_priors_ is not None
        )
        B = self.calculus_._active_backend(subset_views, as_tensor=as_tensor)
        with B.context():
            lat, cov, std_lat, infl, sub, _ = self.calculus_._infer_backend(
                B, subset_views, groups=groups, ungrouped=ungrouped,
                student_t_df=student_t_df, nan_policy=nan_policy,
            )
            mu_s, proj_p = B.asarray(self.latent_mean_), B.asarray(self.latent_proj_)
            w_b = B.asarray(self.wavevectors_)
            m_tilde, cov_tilde_infl = apply_canonical_frame(B, lat, build_posterior_cov(B, cov, std_lat), mu_s, proj_p)
            phi_mean = harmonic_mean_only(B, m_tilde, cov_tilde_infl, w_b, inflate_ood=True)

            eta = phi_mean @ B.asarray(self.c_y_).T + B.asarray(self.mu_y_)[None, :]
            eta_c = eta - B.mean(eta, axis=1, keepdims=True)
            logp_b = B.asarray(self.log_priors_)
            prior_shift = B.asarray(self.log_priors_ - self.emp_log_priors_)
            excess = B.clip(infl * infl - 1.5, min_val=0.0)
            gamma = 1.0 / (1.0 + excess / float(max(1, self.calculus_.k_)))
            logits = (
                (1.0 - gamma[:, None]) * logp_b[None, :]
                + gamma[:, None] * (float(self.logit_scale_) * eta_c + prior_shift[None, :])
            )
            probs = B.softmax(logits, axis=1)
            entropy = -B.sum(probs * B.log(B.clip(probs, min_val=1e-15)), axis=1)
            pred = self.classes_[np.asarray(B.to_numpy(B.argmax(probs, axis=1)), dtype=np.int64)]
            return ClassificationResult(
                probs=B.to_output(probs, as_tensor=as_tensor), pred=pred, classes=self.classes_.copy(),
                entropy=B.to_output(entropy, as_tensor=as_tensor),
                ood_inflation=B.to_output(infl, as_tensor=as_tensor),
                latent=B.to_output(lat, as_tensor=as_tensor), subset=sub,
            )

    def predict(
        self, subset_views: Mapping[str, ObserverInput], *, groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False, student_t_df: Optional[float] = None, nan_policy: Optional[str] = None,
    ) -> np.ndarray:
        return self.predict_proba(
            subset_views, groups=groups, ungrouped=ungrouped,
            student_t_df=student_t_df, nan_policy=nan_policy,
        ).pred

    def save_npz(self, path: Union[str, Path]) -> Path:
        self._require_fitted(".save_npz()")
        assert (
            self.calculus_ is not None and self.latent_mean_ is not None and self.latent_proj_ is not None
            and self.wavevectors_ is not None and self.classes_ is not None and self.mu_y_ is not None
            and self.c_y_ is not None and self.psi_y_ is not None and self.log_priors_ is not None
            and self.emp_log_priors_ is not None
        )
        calc_meta, arrays = pack_calculus_state(self.calculus_, prefix="calc_")
        arrays["latent_mean"] = self.latent_mean_
        arrays["latent_proj"] = self.latent_proj_
        arrays["wavevectors"] = self.wavevectors_
        arrays["mu_y"] = self.mu_y_
        arrays["c_y"] = self.c_y_
        arrays["psi_y"] = self.psi_y_
        arrays["log_priors"] = self.log_priors_
        arrays["emp_log_priors"] = self.emp_log_priors_
        if np.issubdtype(self.classes_.dtype, np.bool_):
            c_kind, c_list = "bool", [bool(x) for x in self.classes_.tolist()]
        elif np.issubdtype(self.classes_.dtype, np.integer):
            c_kind, c_list = "int", [int(x) for x in self.classes_.tolist()]
        elif np.issubdtype(self.classes_.dtype, np.floating):
            c_kind, c_list = "float", [float(x) for x in self.classes_.tolist()]
        else:
            c_kind, c_list = "str", [str(x) for x in self.classes_.tolist()]
        meta = {
            "model_type": "HarmonicClassificationMultiObserver",
            "version": 2,
            "harmonics": self.harmonics,
            "harmonics_candidates": list(self.harmonics_candidates) if self.harmonics_candidates is not None else None,
            "harmonic_omega": self.harmonic_omega,
            "include_interactions": self.include_interactions,
            "joint": self.joint,
            "class_weight": self.class_weight,
            "harmonics_": self.harmonics_,
            "logit_scale_": float(self.logit_scale_),
            "harmonic_evidence_": {str(k): float(v) for k, v in self.harmonic_evidence_.items()},
            "harmonic_loo_r2_": {str(k): float(v) for k, v in self.harmonic_loo_r2_.items()},
            "classes_kind": c_kind,
            "classes": c_list,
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
    ) -> "HarmonicClassificationMultiObserver":
        with np.load(str(path), allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8"))
            if meta.get("model_type") not in (
                "HarmonicClassificationMultiObserver",
                "HarmonicClassificationMultiWitness",
            ):
                raise ValueError(
                    f"Expected HarmonicClassificationMultiObserver archive, got {meta.get('model_type')!r}."
                )
            calc = unpack_calculus_state(meta["calc"], npz, prefix="calc_", device=device, dtype=dtype)
            obj = cls(
                k=calc.k,
                harmonics=meta["harmonics"],
                harmonics_candidates=meta["harmonics_candidates"],
                harmonic_omega=float(meta["harmonic_omega"]),
                include_interactions=bool(meta.get("include_interactions", True)),
                joint=bool(meta["joint"]),
                class_weight=str(meta["class_weight"]),
                k_candidates=calc.k_candidates,
                max_dim=calc.max_dim,
                scale_policy=calc.scale_policy,
                exposure=calc.exposure,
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
            obj.logit_scale_ = float(meta.get("logit_scale_", 4.0))
            obj.harmonic_evidence_ = {int(k): float(v) for k, v in meta["harmonic_evidence_"].items()}
            obj.harmonic_loo_r2_ = {int(k): float(v) for k, v in meta["harmonic_loo_r2_"].items()}
            c_kind, c_raw = meta["classes_kind"], meta["classes"]
            if c_kind == "bool":
                obj.classes_ = np.asarray(c_raw, dtype=bool)
            elif c_kind == "int":
                obj.classes_ = np.asarray(c_raw, dtype=np.int64)
            elif c_kind == "float":
                obj.classes_ = np.asarray(c_raw, dtype=np.float64)
            else:
                obj.classes_ = np.asarray([str(x) for x in c_raw])
            obj.latent_mean_ = np.asarray(npz["latent_mean"], dtype=np.float64)
            obj.latent_proj_ = np.asarray(npz["latent_proj"], dtype=np.float64)
            obj.wavevectors_ = np.asarray(npz["wavevectors"], dtype=np.float64)
            obj.mu_y_ = np.asarray(npz["mu_y"], dtype=np.float64)
            obj.c_y_ = np.asarray(npz["c_y"], dtype=np.float64)
            obj.psi_y_ = np.asarray(npz["psi_y"], dtype=np.float64)
            obj.log_priors_ = np.asarray(npz["log_priors"], dtype=np.float64)
            obj.emp_log_priors_ = np.asarray(npz["emp_log_priors"], dtype=np.float64)
            return obj
