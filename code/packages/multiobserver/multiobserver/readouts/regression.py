"""Supervised Multi-Observer Predictor using exact Bayesian Errors-in-Variables (EIV) readout."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from ..backend import resolve_backend
from ..core import (
    MaxDimSpec,
    MultiObserverCalculus,
    fit_eiv_linear_readout,
    pack_calculus_state,
    unpack_calculus_state,
    validate_max_dim,
)
from ..core.lazy_ops import prepare_encoded_view
from ..results import AuditReport, InferenceResult, PredictionResult
from ..units import (
    LazyMatrix2D,
    Log1p,
    NormalizedUnit,
    Observer,
    ObserverInput,
    Periodic,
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


class SupervisedMultiObserver:
    """Supervised Multi-Observer Predictor using exact closed-form Bayesian EIV readout.

    Accounts for posterior latent covariance `E[Cov(s | x_O)]` during training (`fit_eiv_linear_readout`)
    and propagates subset uncertainty + elliptical-t OOD inflation into `PredictionResult.std` at test time.
    """

    def __init__(
        self,
        k: Optional[int] = None,
        *,
        joint: bool = True,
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
        self.k = k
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
        self.readout_mu_: Optional[np.ndarray] = None
        self.readout_C_: Optional[np.ndarray] = None
        self.readout_psi_: Optional[np.ndarray] = None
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
    ) -> "SupervisedMultiObserver":
        """Fit shared multi-observer manifold and closed-form EIV target readout."""
        if len(views) < 2:
            raise ValueError("SupervisedMultiObserver requires at least 2 input observers.")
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

            s_tr, cov_tr, _, _, _, _ = calc._infer_backend(
                B,
                in_views,
                groups=clean_groups,
                ungrouped=(clean_groups is None),
                ood_scale=True,
                nan_policy=self.nan_policy,
            )
            y_int, _, _, _ = prepare_encoded_view(B, y_b, resolved_y_units, self.y_exposure)
            if isinstance(y_int, LazyMatrix2D):
                y_int = y_int.to_dense_backend(B)
            mu_y, c_y, psi_y = fit_eiv_linear_readout(B, s_tr, cov_tr, y_int)

            self.calculus_ = calc
            self.k_ = calc.k_
            self.k_cv_scores_ = dict(calc.k_cv_scores_)
            self.audit_ = calc.audit_
            self.readout_mu_ = B.to_numpy(mu_y)
            self.readout_C_ = B.to_numpy(c_y)
            self.readout_psi_ = B.to_numpy(psi_y)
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
            or self.readout_C_ is None
            or self.readout_mu_ is None
            or self.readout_psi_ is None
            or self.y_units_ is None
        ):
            raise RuntimeError("Call `.fit()` before `.predict()`.")
        B = self.calculus_._active_backend(subset_views, as_tensor=as_tensor)
        with B.context():
            lat, cov, _, infl, sub, _ = self.calculus_._infer_backend(
                B,
                subset_views,
                groups=groups,
                ungrouped=ungrouped,
                student_t_df=student_t_df,
                nan_policy=nan_policy,
            )
            c_b = B.asarray(self.readout_C_)
            mu_b = B.asarray(self.readout_mu_)
            psi_b = B.asarray(self.readout_psi_)
            mean_int = lat @ c_b.T + mu_b[None, :]
            mean = decode_observer_matrix(B, mean_int, self.y_units_)
            df_eff = student_t_df if student_t_df is not None else self.calculus_.student_t_df
            if cov.ndim == 2:
                var_lat = B.sum((c_b @ cov) * c_b, axis=1)[None, :]
                std_int = B.sqrt(B.clip(var_lat + psi_b[None, :], min_val=1e-12)) * infl[:, None]
            else:
                n_r = int(cov.shape[0])
                d_y = int(c_b.shape[0])
                var_lat = B.empty((n_r, d_y))
                ct = c_b.T[None, :, :]
                chunk_p = B.chunk_size(n_r, int(cov.shape[1]) ** 2)
                for s0 in range(0, n_r, chunk_p):
                    e0 = min(n_r, s0 + chunk_p)
                    var_lat[s0:e0] = B.sum(B.matmul(cov[s0:e0], ct) * ct, axis=1)
                if df_eff is None:
                    std_int = B.sqrt(B.clip(var_lat + psi_b[None, :], min_val=1e-12)) * infl[:, None]
                else:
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

    def export_linear(self, subset: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Collapse fixed-subset supervised prediction into one linear map `y = X @ W^T + b` + predictive `std`."""
        if (
            self.calculus_ is None
            or self.readout_C_ is None
            or self.readout_mu_ is None
            or self.readout_psi_ is None
            or self.y_units_ is None
        ):
            raise RuntimeError("Call `.fit()` before `.export_linear()`.")
        if any(isinstance(u, (Periodic, Log1p)) for u in self.y_units_):
            raise ValueError("`export_linear` requires purely Linear target channels; use `.export_bundle()`.")
        w_s, b_s, _ = self.calculus_.export_linear(subset, target=None)
        calc = self.calculus_
        eff_psi = [pb + pw for pb, pw in zip(calc.psi_B_, calc.psi_W_)] if calc.psi_B_ is not None else calc.psi_W_
        prior_cov = (calc.Sigma_B_ + np.eye(calc.k_, dtype=np.float64)) if calc.Sigma_B_ is not None else np.eye(calc.k_, dtype=np.float64)
        prec = np.linalg.inv(prior_cov)
        for n in subset:
            idx = calc._name_to_idx[n]
            p = np.where(np.isfinite(eff_psi[idx]), 1.0 / eff_psi[idx], 0.0)
            prec += calc.A_[idx].T @ (p[:, None] * calc.A_[idx])
        cov_s = np.linalg.inv(prec)
        w_eff = self.readout_C_ @ w_s
        b_eff = self.readout_C_ @ b_s + self.readout_mu_
        var_y = np.einsum("ja,ab,jb->j", self.readout_C_, cov_s, self.readout_C_) + self.readout_psi_
        return w_eff, b_eff, np.sqrt(np.maximum(1e-12, var_y))

    def save_npz(self, path: Union[str, Path]) -> Path:
        if (
            self.calculus_ is None
            or self.readout_mu_ is None
            or self.readout_C_ is None
            or self.readout_psi_ is None
            or self.y_units_ is None
        ):
            raise RuntimeError("Call `.fit()` before `.save_npz()`.")
        calc_meta, arrays = pack_calculus_state(self.calculus_, prefix="calc_")
        arrays["readout_mu"] = self.readout_mu_
        arrays["readout_C"] = self.readout_C_
        arrays["readout_psi"] = self.readout_psi_
        meta = {
            "model_type": "SupervisedMultiObserver",
            "version": 1,
            "joint": self.joint,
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

    def export_bundle(self, out_dir: Union[str, Path]) -> tuple[Path, Path]:
        dest = Path(out_dir)
        dest.mkdir(parents=True, exist_ok=True)
        model_path = dest / "model.npz"
        runtime_path = dest / "runtime.py"
        self.save_npz(model_path)
        shutil.copyfile(Path(__file__).resolve().parent.parent / "deploy.py", runtime_path)
        return model_path, runtime_path

    @classmethod
    def load_npz(
        cls,
        path: Union[str, Path],
        *,
        device: Optional[Any] = None,
        dtype: Any = "float64",
    ) -> "SupervisedMultiObserver":
        with np.load(str(path), allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8"))
            if meta.get("model_type") not in ("SupervisedMultiObserver", "SupervisedMultiWitness"):
                raise ValueError(f"Expected SupervisedMultiObserver archive, got {meta.get('model_type')!r}.")
            calc = unpack_calculus_state(meta["calc"], npz, prefix="calc_", device=device, dtype=dtype)
            obj = cls(
                k=calc.k,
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
            obj.y_units_ = deserialize_unit_tuple(meta["y_units"])
            obj.readout_mu_ = np.asarray(npz["readout_mu"], dtype=np.float64)
            obj.readout_C_ = np.asarray(npz["readout_C"], dtype=np.float64)
            obj.readout_psi_ = np.asarray(npz["readout_psi"], dtype=np.float64)
            return obj
