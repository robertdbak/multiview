"""Multi-Observer Classifier using exact Bayesian EIV Gaussian-Convolution Readout."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from ..backend import resolve_backend
from ..core import (
    MaxDimSpec,
    MultiObserverCalculus,
    pack_calculus_state,
    unpack_calculus_state,
    validate_max_dim,
)
from ..results import AuditReport, ClassificationResult, InferenceResult
from ..units import (
    ObserverInput,
    UnitSpec,
    is_torch_tensor,
    resolve_views_and_units,
    validate_nan_policy,
)


class ClassificationMultiObserver:
    """Multi-Observer Classifier using exact Bayesian EIV Gaussian-Convolution Readout.

    Integrates over posterior latent uncertainty `N(s_hat_n, tau_n^2 * Sigma_{s,O})` in closed form
    via simultaneous diagonalization (`O(N K C)` flops), calibrating class probabilities smoothly
    toward the prior when observers are missing or out-of-distribution.
    """

    def __init__(
        self,
        k: Optional[int] = None,
        *,
        joint: bool = False,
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
        self.k = k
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
        self.classes_: Optional[np.ndarray] = None
        self.class_means_: Optional[np.ndarray] = None
        self.within_cov_: Optional[np.ndarray] = None
        self.log_priors_: Optional[np.ndarray] = None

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
    ) -> "ClassificationMultiObserver":
        """Fit multi-observer manifold and closed-form Bayesian EIV class readout."""
        if len(views) < 2:
            raise ValueError("ClassificationMultiObserver requires at least 2 input observers.")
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
                raise ValueError(f"`ClassificationMultiObserver` requires at least 2 distinct classes, got {n_classes}.")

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
            codes_b = B.as_int(y_codes)
            if self.joint:
                if n_classes == 2:
                    y_ind = B.to_float(codes_b)[:, None]
                else:
                    y_ind = B.eye(n_classes)[codes_b]
                t_key = "__class_target__"
                while t_key in in_views:
                    t_key = f"_{t_key}_"
                calc._fit_internal(
                    {**in_views, t_key: y_ind},
                    units={**resolved_units, t_key: ("class_indicator",) * int(y_ind.shape[1])},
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

            s_hat, cov_s, _, _, _, _ = calc._infer_backend(
                B,
                in_views,
                groups=clean_groups,
                ungrouped=(clean_groups is None),
                ood_scale=True,
                nan_policy=self.nan_policy,
            )
            g_cls = B.group_index(y_codes.tolist(), len(y_codes))
            # Note: `y_codes` are `0..n_classes-1`, but `GroupIndex` orders by first appearance; reorder to `0..C-1`
            class_means = B.zeros((n_classes, int(s_hat.shape[1])))
            counts = np.zeros(n_classes, dtype=np.float64)
            for ci in range(n_classes):
                sel = B.as_bool(y_codes == ci)
                counts[ci] = float(np.sum(y_codes == ci))
                class_means[ci] = B.mean(s_hat[sel], axis=0)
            _ = g_cls

            resid_within = s_hat - class_means[codes_b]
            _, within_cov = B.ledoit_wolf_cov(resid_within, extra_cov=cov_s)
            if self.class_weight == "balanced":
                log_priors = np.full(n_classes, -math.log(float(n_classes)), dtype=np.float64)
            else:
                priors = np.maximum(counts / float(len(y_codes)), 1e-12)
                log_priors = np.log(priors / np.sum(priors))

            self.calculus_ = calc
            self.k_ = calc.k_
            self.k_cv_scores_ = dict(calc.k_cv_scores_)
            self.audit_ = calc.audit_
            self.classes_ = classes
            self.class_means_ = B.to_numpy(class_means)
            self.within_cov_ = B.to_numpy(within_cov)
            self.log_priors_ = log_priors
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

    def predict_proba(
        self,
        subset_views: Mapping[str, ObserverInput],
        *,
        groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False,
        student_t_df: Optional[float] = None,
        nan_policy: Optional[str] = None,
        as_tensor: bool = False,
    ) -> ClassificationResult:
        """Return calibrated posterior class probabilities moderated by subset & OOD uncertainty."""
        if (
            self.calculus_ is None
            or self.classes_ is None
            or self.class_means_ is None
            or self.within_cov_ is None
            or self.log_priors_ is None
        ):
            raise RuntimeError("Call `.fit()` before `.predict_proba()`.")
        B = self.calculus_._active_backend(subset_views, as_tensor=as_tensor)
        with B.context():
            s_hat, cov_s, _, infl, sub, _ = self.calculus_._infer_backend(
                B,
                subset_views,
                groups=groups,
                ungrouped=ungrouped,
                student_t_df=student_t_df,
                nan_policy=nan_policy,
            )
            tau_sq = B.clip(infl * infl, min_val=0.0)
            wcov_b = B.asarray(self.within_cov_)
            means_b = B.asarray(self.class_means_)
            logp_b = B.asarray(self.log_priors_)

            if cov_s.ndim == 2:
                w_vals, w_vecs = B.eigh(0.5 * (wcov_b + wcov_b.T))
                w_inv_sqrt = w_vecs * (1.0 / B.sqrt(B.clip(w_vals, min_val=1e-12)))[None, :]
                m_sym = w_inv_sqrt.T @ (0.5 * (cov_s + cov_s.T)) @ w_inv_sqrt
                lam, q_mat = B.eigh(0.5 * (m_sym + m_sym.T))
                lam = B.clip(lam, min_val=0.0)
                p_proj = w_inv_sqrt @ q_mat
                s_tilde = s_hat @ p_proj
                mu_tilde = means_b @ p_proj
                weights_nk = 1.0 / (1.0 + tau_sq[:, None] * lam[None, :])
                logits = (
                    logp_b[None, :]
                    + (s_tilde * weights_nk) @ mu_tilde.T
                    - 0.5 * weights_nk @ (mu_tilde * mu_tilde).T
                )
            else:
                df_eff = student_t_df if student_t_df is not None else self.calculus_.student_t_df
                n_r = int(s_hat.shape[0])
                n_c = int(means_b.shape[0])
                cov_scale = B.ones(n_r) if df_eff is not None else tau_sq
                logits = B.empty((n_r, n_c))
                chunk_c = B.chunk_size(n_r, int(cov_s.shape[1]) ** 2)
                for s0 in range(0, n_r, chunk_c):
                    e0 = min(n_r, s0 + chunk_c)
                    b_len = e0 - s0
                    cov_b = wcov_b[None, :, :] + cov_scale[s0:e0, None, None] * cov_s[s0:e0]
                    cov_b = 0.5 * (cov_b + B.swapaxes(cov_b, 1, 2))
                    mu_b = B.broadcast_to(means_b.T[None, :, :], (b_len, int(means_b.shape[1]), n_c))
                    v_c = B.solve(cov_b, mu_b)  # (B, K, C)
                    logits[s0:e0] = (
                        logp_b[None, :]
                        + B.sum(s_hat[s0:e0, :, None] * v_c, axis=1)
                        - 0.5 * B.sum(mu_b * v_c, axis=1)
                    )

            probs = B.softmax(logits, axis=1)
            entropy = -B.sum(probs * B.log(B.clip(probs, min_val=1e-15)), axis=1)
            pred_idx = np.asarray(B.to_numpy(B.argmax(probs, axis=1)), dtype=np.int64)
            pred = self.classes_[pred_idx]
            return ClassificationResult(
                probs=B.to_output(probs, as_tensor=as_tensor),
                pred=pred,
                classes=self.classes_.copy(),
                entropy=B.to_output(entropy, as_tensor=as_tensor),
                ood_inflation=B.to_output(infl, as_tensor=as_tensor),
                latent=B.to_output(s_hat, as_tensor=as_tensor),
                subset=sub,
            )

    def predict(
        self,
        subset_views: Mapping[str, ObserverInput],
        *,
        groups: Optional[Sequence[object]] = None,
        ungrouped: bool = False,
        student_t_df: Optional[float] = None,
        nan_policy: Optional[str] = None,
    ) -> np.ndarray:
        return self.predict_proba(
            subset_views,
            groups=groups,
            ungrouped=ungrouped,
            student_t_df=student_t_df,
            nan_policy=nan_policy,
        ).pred

    def save_npz(self, path: Union[str, Path]) -> Path:
        if (
            self.calculus_ is None
            or self.classes_ is None
            or self.class_means_ is None
            or self.within_cov_ is None
            or self.log_priors_ is None
        ):
            raise RuntimeError("Call `.fit()` before `.save_npz()`.")
        calc_meta, arrays = pack_calculus_state(self.calculus_, prefix="calc_")
        arrays["class_means"] = self.class_means_
        arrays["within_cov"] = self.within_cov_
        arrays["log_priors"] = self.log_priors_
        if np.issubdtype(self.classes_.dtype, np.bool_):
            c_kind, c_list = "bool", [bool(x) for x in self.classes_.tolist()]
        elif np.issubdtype(self.classes_.dtype, np.integer):
            c_kind, c_list = "int", [int(x) for x in self.classes_.tolist()]
        elif np.issubdtype(self.classes_.dtype, np.floating):
            c_kind, c_list = "float", [float(x) for x in self.classes_.tolist()]
        else:
            c_kind, c_list = "str", [str(x) for x in self.classes_.tolist()]
        meta = {
            "model_type": "ClassificationMultiObserver",
            "version": 1,
            "joint": self.joint,
            "class_weight": self.class_weight,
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
    ) -> "ClassificationMultiObserver":
        with np.load(str(path), allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8"))
            if meta.get("model_type") not in ("ClassificationMultiObserver", "ClassificationMultiWitness"):
                raise ValueError(f"Expected ClassificationMultiObserver archive, got {meta.get('model_type')!r}.")
            calc = unpack_calculus_state(meta["calc"], npz, prefix="calc_", device=device, dtype=dtype)
            obj = cls(
                k=calc.k,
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
            c_kind, c_raw = meta["classes_kind"], meta["classes"]
            if c_kind == "bool":
                obj.classes_ = np.asarray(c_raw, dtype=bool)
            elif c_kind == "int":
                obj.classes_ = np.asarray(c_raw, dtype=np.int64)
            elif c_kind == "float":
                obj.classes_ = np.asarray(c_raw, dtype=np.float64)
            else:
                obj.classes_ = np.asarray([str(x) for x in c_raw])
            obj.class_means_ = np.asarray(npz["class_means"], dtype=np.float64)
            obj.within_cov_ = np.asarray(npz["within_cov"], dtype=np.float64)
            obj.log_priors_ = np.asarray(npz["log_priors"], dtype=np.float64)
            return obj
