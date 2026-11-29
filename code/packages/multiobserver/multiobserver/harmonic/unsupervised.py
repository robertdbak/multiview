"""Unsupervised Multi-Observer Calculus with Leave-One-Observer-Out H4 Harmonic Decoders."""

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
    LazyMatrix2D,
    ObserverInput,
    UnitSpec,
    collapse_target_std,
    decode_observer_matrix,
    resolve_views_and_units,
    validate_nan_policy,
)
from .eb import (
    PosteriorCovSpec,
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


class HarmonicMultiObserverCalculus:
    """Unsupervised Multi-Observer Calculus with Leave-One-Observer-Out H4 Harmonic Decoders."""

    def __init__(
        self,
        k: Optional[int] = None,
        *,
        harmonics: Union[int, str] = "auto",
        harmonics_candidates: Optional[Sequence[int]] = None,
        harmonic_omega: float = 0.75,
        include_interactions: bool = True,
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
        h_spec, h_cands = validate_harmonics_spec(harmonics, harmonics_candidates)
        if not np.isfinite(harmonic_omega) or float(harmonic_omega) <= 0.0:
            raise ValueError(f"`harmonic_omega` must be finite and > 0, got {harmonic_omega!r}.")

        self.k = k
        self.harmonics: Union[int, str] = h_spec
        self.harmonics_candidates: Optional[tuple[int, ...]] = h_cands
        self.harmonic_omega = float(harmonic_omega)
        self.include_interactions = bool(include_interactions)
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
        self.audit_: Optional[AuditReport] = None
        self.observer_names_: tuple[str, ...] = ()
        self.harmonics_per_observer_: dict[str, int] = {}
        self.decoder_mean_s_: dict[str, np.ndarray] = {}
        self.decoder_proj_s_: dict[str, np.ndarray] = {}
        self.decoder_wavevectors_: dict[str, np.ndarray] = {}
        self.decoder_mu_: dict[str, np.ndarray] = {}
        self.decoder_C_: dict[str, np.ndarray] = {}
        self.decoder_psi_: dict[str, np.ndarray] = {}

    @property
    def witness_names_(self) -> tuple[str, ...]:
        return self.observer_names_

    @property
    def harmonics_per_witness_(self) -> dict[str, int]:
        return self.harmonics_per_observer_

    def fit(
        self,
        views: Mapping[str, ObserverInput],
        *,
        units: Optional[Mapping[str, UnitSpec]] = None,
        groups: Optional[Sequence[object]] = None,
        rho_threshold: float = 0.35,
        allow_monotonic: bool = False,
        warn_underdetermined: bool = False,
    ) -> "HarmonicMultiObserverCalculus":
        """Fit shared latent manifold and Leave-One-Observer-Out H4 harmonic decoders."""
        if len(views) < 2:
            raise ValueError("`HarmonicMultiObserverCalculus` requires at least 2 observers.")
        allow_nan = self.nan_policy == "marginalize"
        B = resolve_backend(self.device, self.dtype, inputs=views)
        with B.context():
            names, clean_mats, resolved_units = resolve_views_and_units(
                B, views, units, allow_nan=allow_nan, allow_lazy=True
            )
            clean_groups = list(groups) if groups is not None else None
            in_views = {n: clean_mats[i] for i, n in enumerate(names)}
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
            ).fit(
                in_views,
                units=resolved_units,
                groups=clean_groups,
                rho_threshold=rho_threshold,
                allow_monotonic=allow_monotonic,
                warn_underdetermined=warn_underdetermined,
            )

            h_per_o: dict[str, int] = {}
            dec_ms: dict[str, np.ndarray] = {}
            dec_ps: dict[str, np.ndarray] = {}
            dec_wv: dict[str, np.ndarray] = {}
            dec_mu: dict[str, np.ndarray] = {}
            dec_c: dict[str, np.ndarray] = {}
            dec_psi: dict[str, np.ndarray] = {}

            for idx_m, t_name in enumerate(names):
                other_views = {n: in_views[n] for n in names if n != t_name}
                lat_o, cov_o, std_o, _, _, _ = calc._infer_backend(
                    B,
                    other_views,
                    groups=clean_groups,
                    ungrouped=(clean_groups is None),
                    ood_scale=False,
                    nan_policy=self.nan_policy,
                )
                cov_o_n = build_posterior_cov(B, cov_o, std_o)
                vc = calc._compressors_b[idx_m] if idx_m < len(calc._compressors_b) else None
                arr_int, _, _, _ = prepare_encoded_view(
                    B, clean_mats[idx_m], resolved_units[t_name],
                    calc.exposure_policies_.get(t_name, "none"), ref_mean=calc.exposure_refs_.get(t_name, 1.0),
                )
                if vc is not None:
                    targ_comp = vc.encode(B, arr_int)
                elif isinstance(arr_int, LazyMatrix2D):
                    targ_comp = arr_int.to_dense_backend(B)
                else:
                    targ_comp = arr_int

                if not B.all(B.isfinite(targ_comp)):
                    full_obs = B.all_axis(B.isfinite(targ_comp), axis=1)
                    if int(B.scalar(B.sum(B.to_float(full_obs)))) >= 4:
                        lat_fit = lat_o[full_obs]
                        cov_fit = (
                            cov_o_n.subset_rows(full_obs)
                            if isinstance(cov_o_n, PosteriorCovSpec)
                            else (cov_o_n if cov_o_n.ndim == 2 else cov_o_n[full_obs])
                        )
                        targ_fit = targ_comp[full_obs]
                    else:
                        any_obs = B.any_axis(B.isfinite(targ_comp), axis=1)
                        sel_obs = any_obs if int(B.scalar(B.sum(B.to_float(any_obs)))) >= 4 else B.as_bool(B.ones(int(targ_comp.shape[0])))
                        targ_fill = lat_o @ calc._A_b[idx_m].T + calc._means_b[idx_m][None, :]
                        targ_filled = B.where(B.isfinite(targ_comp), targ_comp, targ_fill)
                        lat_fit = lat_o[sel_obs]
                        cov_fit = (
                            cov_o_n.subset_rows(sel_obs)
                            if isinstance(cov_o_n, PosteriorCovSpec)
                            else (cov_o_n if cov_o_n.ndim == 2 else cov_o_n[sel_obs])
                        )
                        targ_fit = targ_filled[sel_obs]
                else:
                    lat_fit, cov_fit, targ_fit = lat_o, cov_o_n, targ_comp

                mu_s_m, proj_p_m = fit_stein_canonical_frame(B, lat_fit, cov_fit, targ_fit)
                m_tilde_o, cov_tilde_o = apply_canonical_frame(B, lat_fit, cov_fit, mu_s_m, proj_p_m)

                best_ev = -math.inf
                best_h = 0 if self.harmonics_candidates is None else self.harmonics_candidates[0]
                best_w_np = np.zeros((0, calc.k_), dtype=np.float64)
                max_d_phi = max(256, 4 * int(m_tilde_o.shape[0]))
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
                    phi_m = harmonic_mean_only(B, m_tilde_o, cov_tilde_o, w_cand)
                    _, _, _, log_ev, _, _, _ = fit_harmonic_eb_readout(
                        B, phi_m, B.zeros((int(phi_m.shape[1]), int(phi_m.shape[1]))), targ_fit
                    )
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
                phi_m_b, avg_c_b = harmonic_mean_and_avg_cov(B, m_tilde_o, cov_tilde_o, best_w)
                mu_wf, c_wf, psi_wf, _, _, _, _ = fit_harmonic_eb_readout(B, phi_m_b, avg_c_b, targ_fit)
                h_per_o[t_name] = int(best_h)
                dec_ms[t_name] = B.to_numpy(mu_s_m)
                dec_ps[t_name] = B.to_numpy(proj_p_m)
                dec_wv[t_name] = best_w_np
                dec_mu[t_name] = B.to_numpy(mu_wf)
                dec_c[t_name] = B.to_numpy(c_wf)
                dec_psi[t_name] = B.to_numpy(psi_wf)

            self.calculus_ = calc
            self.k_ = calc.k_
            self.audit_ = calc.audit_
            self.observer_names_ = names
            self.harmonics_per_observer_ = h_per_o
            self.decoder_mean_s_ = dec_ms
            self.decoder_proj_s_ = dec_ps
            self.decoder_wavevectors_ = dec_wv
            self.decoder_mu_ = dec_mu
            self.decoder_C_ = dec_c
            self.decoder_psi_ = dec_psi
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

    def predict_observer(
        self,
        subset_views: Mapping[str, ObserverInput],
        target: str,
        *,
        groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False,
        student_t_df: Optional[float] = None,
        nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> PredictionResult:
        """Predict `target` observer mean and calibrated predictive std in native physical units."""
        if self.calculus_ is None:
            raise RuntimeError("Call `.fit()` before `.predict_observer()`.")
        if target not in self.calculus_._name_to_idx:
            raise KeyError(f"Unknown target observer {target!r}; fitted observers are {self.observer_names_}.")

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
            m_tilde, cov_tilde = apply_canonical_frame(
                B,
                lat,
                build_posterior_cov(B, cov, std_lat),
                B.asarray(self.decoder_mean_s_[target]),
                B.asarray(self.decoder_proj_s_[target]),
            )
            c_w = B.asarray(self.decoder_C_[target])
            mu_w = B.asarray(self.decoder_mu_[target])
            psi_w = B.asarray(self.decoder_psi_[target])
            w_mat = B.asarray(self.decoder_wavevectors_[target])
            t_idx = self.calculus_._name_to_idx[target]
            vc = self.calculus_._compressors_b[t_idx] if t_idx < len(self.calculus_._compressors_b) else None

            tau_sq = B.clip(infl * infl, min_val=1.0)
            if vc is not None:
                c_full = (vc.V_r @ c_w) * vc.sc0[:, None]
                phi_mean, var_lat_int = harmonic_mean_and_quad_var(B, m_tilde, cov_tilde, w_mat, c_full)
                mean_comp = phi_mean @ c_w.T + mu_w[None, :]
                mean_int = vc.decode(mean_comp)
                psi_full = B.sum((vc.V_r * vc.V_r) * psi_w[None, :], axis=1) * (vc.sc0 * vc.sc0)
                std_int = B.sqrt(B.clip(var_lat_int + tau_sq[:, None] * psi_full[None, :], min_val=1e-12))
            else:
                phi_mean, var_lat_comp = harmonic_mean_and_quad_var(B, m_tilde, cov_tilde, w_mat, c_w)
                mean_int = phi_mean @ c_w.T + mu_w[None, :]
                std_int = B.sqrt(B.clip(var_lat_comp + tau_sq[:, None] * psi_w[None, :], min_val=1e-12))

            u_tup = self.calculus_.units_[target]
            mean_nat = decode_observer_matrix(B, mean_int, u_tup)
            std_nat = collapse_target_std(B, mean_int, std_int, u_tup)
            return PredictionResult(
                mean=B.to_output(mean_nat, as_tensor=as_tensor),
                std=B.to_output(std_nat, as_tensor=as_tensor),
                ood_inflation=B.to_output(infl, as_tensor=as_tensor),
                latent=B.to_output(lat, as_tensor=as_tensor),
                subset=sub,
                units=u_tup,
            )

    # Compatibility alias
    predict_witness = predict_observer

    def reconstruct(
        self,
        subset_views: Mapping[str, ObserverInput],
        target: str,
        *,
        groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False,
        student_t_df: Optional[float] = None,
        nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> Any:
        return self.predict_observer(
            subset_views,
            target=target,
            groups=groups,
            ungrouped=ungrouped,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
            as_tensor=as_tensor,
        ).mean

    def save_npz(self, path: Union[str, Path]) -> Path:
        if self.calculus_ is None:
            raise RuntimeError("Call `.fit()` before `.save_npz()`.")
        calc_meta, arrays = pack_calculus_state(self.calculus_, prefix="calc_")
        for i, name in enumerate(self.observer_names_):
            arrays[f"dec_ms_{i}"] = self.decoder_mean_s_[name]
            arrays[f"dec_ps_{i}"] = self.decoder_proj_s_[name]
            arrays[f"dec_wv_{i}"] = self.decoder_wavevectors_[name]
            arrays[f"dec_mu_{i}"] = self.decoder_mu_[name]
            arrays[f"dec_C_{i}"] = self.decoder_C_[name]
            arrays[f"dec_psi_{i}"] = self.decoder_psi_[name]
        meta = {
            "model_type": "HarmonicMultiObserverCalculus",
            "version": 1,
            "harmonics": self.harmonics,
            "harmonics_candidates": list(self.harmonics_candidates) if self.harmonics_candidates is not None else None,
            "harmonic_omega": self.harmonic_omega,
            "include_interactions": self.include_interactions,
            "harmonics_per_observer_": dict(self.harmonics_per_observer_),
            "harmonics_per_witness_": dict(self.harmonics_per_observer_),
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
    ) -> "HarmonicMultiObserverCalculus":
        with np.load(str(path), allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8"))
            if meta.get("model_type") not in ("HarmonicMultiObserverCalculus", "HarmonicMultiWitnessCalculus"):
                raise ValueError(
                    f"Expected HarmonicMultiObserverCalculus archive, got {meta.get('model_type')!r}."
                )
            calc = unpack_calculus_state(meta["calc"], npz, prefix="calc_", device=device, dtype=dtype)
            obj = cls(
                k=calc.k,
                harmonics=meta["harmonics"],
                harmonics_candidates=meta["harmonics_candidates"],
                harmonic_omega=float(meta["harmonic_omega"]),
                include_interactions=bool(meta.get("include_interactions", True)),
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
            obj.audit_ = calc.audit_
            obj.observer_names_ = calc.observer_names_
            raw_h = meta.get("harmonics_per_observer_", meta.get("harmonics_per_witness_", {}))
            obj.harmonics_per_observer_ = {str(k): int(v) for k, v in raw_h.items()}  # type: ignore[union-attr]
            for i, name in enumerate(obj.observer_names_):
                obj.decoder_mean_s_[name] = np.asarray(npz[f"dec_ms_{i}"], dtype=np.float64)
                obj.decoder_proj_s_[name] = np.asarray(npz[f"dec_ps_{i}"], dtype=np.float64)
                obj.decoder_wavevectors_[name] = np.asarray(npz[f"dec_wv_{i}"], dtype=np.float64)
                obj.decoder_mu_[name] = np.asarray(npz[f"dec_mu_{i}"], dtype=np.float64)
                obj.decoder_C_[name] = np.asarray(npz[f"dec_C_{i}"], dtype=np.float64)
                obj.decoder_psi_[name] = np.asarray(npz[f"dec_psi_{i}"], dtype=np.float64)
            return obj
