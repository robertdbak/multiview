"""Safe pickle-free `.npz` serialization for `MultiObserverCalculus` (with cross-device & legacy archive support)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any, Mapping, Optional, Union

import numpy as np

from ..backend import ArrayBackend, resolve_backend
from ..results import AuditReport
from ..units import deserialize_unit_tuple, serialize_unit_tuple
from .compression import ViewCompressor

if TYPE_CHECKING:
    from .calculus import MultiObserverCalculus


def pack_calculus_state(
    calc: "MultiObserverCalculus",
    prefix: str = "",
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Pack a fitted `MultiObserverCalculus` into JSON metadata + NumPy arrays (`allow_pickle=False`)."""
    if not calc.A_:
        raise RuntimeError("Cannot serialize an unfitted `MultiObserverCalculus`.")
    arrays: dict[str, np.ndarray] = {}
    comp_flags: list[bool] = []
    for i in range(len(calc.observer_names_)):
        arrays[f"{prefix}mean_{i}"] = np.asarray(calc.means_[i], dtype=np.float64)
        arrays[f"{prefix}A_{i}"] = np.asarray(calc.A_[i], dtype=np.float64)
        arrays[f"{prefix}psi_W_{i}"] = np.asarray(calc.psi_W_[i], dtype=np.float64)
        if calc.psi_B_ is not None:
            arrays[f"{prefix}psi_B_{i}"] = np.asarray(calc.psi_B_[i], dtype=np.float64)
        vc = calc._compressors[i]
        if vc is not None:
            comp_flags.append(True)
            arrays[f"{prefix}vc_mu0_{i}"] = np.asarray(vc.mu0, dtype=np.float64)
            arrays[f"{prefix}vc_sc0_{i}"] = np.asarray(vc.sc0, dtype=np.float64)
            arrays[f"{prefix}vc_act0_{i}"] = np.asarray(vc.act0, dtype=bool).astype(np.uint8)
            arrays[f"{prefix}vc_Vr_{i}"] = np.asarray(vc.V_r, dtype=np.float64)
        else:
            comp_flags.append(False)
    if calc.Sigma_B_ is not None:
        arrays[f"{prefix}Sigma_B"] = np.asarray(calc.Sigma_B_, dtype=np.float64)
    if calc.Sigma_PoE_ is not None:
        arrays[f"{prefix}Sigma_PoE"] = np.asarray(calc.Sigma_PoE_, dtype=np.float64)
    if calc.Cov_Pool_ is not None:
        arrays[f"{prefix}Cov_Pool"] = np.asarray(calc.Cov_Pool_, dtype=np.float64)

    audit_dict = None
    if calc.audit_ is not None:
        audit_dict = {
            "n_observers": calc.audit_.n_observers,
            "n_views": calc.audit_.n_observers,
            "m_eff": calc.audit_.m_eff,
            "max_residual_rho": calc.audit_.max_residual_rho,
            "coupled_pairs": [list(p) for p in calc.audit_.coupled_pairs],
            "warnings": list(calc.audit_.warnings),
        }

    names_list = list(calc.observer_names_)
    meta: dict[str, object] = {
        "k": calc.k,
        "k_candidates": list(calc.k_candidates) if calc.k_candidates is not None else None,
        "max_dim": calc.max_dim,
        "scale_policy": dict(calc.scale_policy) if isinstance(calc.scale_policy, Mapping) else calc.scale_policy,
        "exposure": dict(calc.exposure) if isinstance(calc.exposure, Mapping) else calc.exposure,
        "n_iter": calc.n_iter,
        "reg": calc.reg,
        "student_t_df": calc.student_t_df,
        "nan_policy": calc.nan_policy,
        "k_": calc.k_,
        "k_cv_scores_": {str(k): float(v) for k, v in calc.k_cv_scores_.items()},
        "observer_names_": names_list,
        "witness_names_": names_list,
        "units_": {n: serialize_unit_tuple(calc.units_[n]) for n in calc.observer_names_},
        "exposure_policies_": dict(calc.exposure_policies_),
        "exposure_refs_": dict(calc.exposure_refs_),
        "periodic_pairs": [[list(p) for p in plist] for plist in calc._periodic_pairs],
        "compressed_flags": comp_flags,
        "compressed_dims_": dict(calc.compressed_dims_),
        "has_hier": calc.psi_B_ is not None and calc.Sigma_B_ is not None,
        "loglik_history_": [float(x) for x in calc.loglik_history_],
        "audit_": audit_dict,
    }
    return meta, arrays


def unpack_calculus_state(
    meta: Mapping[str, object],
    npz: Mapping[str, np.ndarray],
    prefix: str = "",
    *,
    device: Optional[Any] = None,
    dtype: Any = "float64",
) -> "MultiObserverCalculus":
    """Unpack a `MultiObserverCalculus` (or legacy `MultiWitnessCalculus`) onto any target device."""
    from .calculus import MultiObserverCalculus

    calc = MultiObserverCalculus(
        k=meta["k"],  # type: ignore[arg-type]
        k_candidates=meta["k_candidates"],  # type: ignore[arg-type]
        max_dim=meta.get("max_dim", "auto"),  # type: ignore[arg-type]
        scale_policy=meta.get("scale_policy"),  # type: ignore[arg-type]
        exposure=meta.get("exposure", "none"),  # type: ignore[arg-type]
        n_iter=int(meta["n_iter"]),  # type: ignore[arg-type]
        reg=float(meta["reg"]),  # type: ignore[arg-type]
        student_t_df=meta["student_t_df"],  # type: ignore[arg-type]
        nan_policy=str(meta.get("nan_policy", "raise")),
        device=device,
        dtype=dtype,
    )
    calc.k_ = int(meta["k_"])  # type: ignore[arg-type]
    cv_raw = meta.get("k_cv_scores_", {})
    calc.k_cv_scores_ = {int(k): float(v) for k, v in cv_raw.items()}  # type: ignore[union-attr]

    raw_names = meta.get("observer_names_", meta.get("witness_names_"))
    if raw_names is None:
        raise ValueError("Archive metadata missing `observer_names_` / `witness_names_`.")
    calc.observer_names_ = tuple(str(x) for x in raw_names)  # type: ignore[union-attr]
    calc._name_to_idx = {n: i for i, n in enumerate(calc.observer_names_)}

    units_raw = meta["units_"]
    calc.units_ = {
        n: deserialize_unit_tuple(units_raw[n])  # type: ignore[index]
        for n in calc.observer_names_
    }
    ep_raw = meta.get("exposure_policies_", {})
    er_raw = meta.get("exposure_refs_", {})
    calc.exposure_policies_ = {n: str(ep_raw.get(n, "none")) for n in calc.observer_names_}  # type: ignore[union-attr]
    calc.exposure_refs_ = {n: float(er_raw.get(n, 1.0)) for n in calc.observer_names_}  # type: ignore[union-attr]
    calc._periodic_pairs = [
        tuple((int(p[0]), int(p[1])) for p in plist)
        for plist in meta["periodic_pairs"]  # type: ignore[union-attr]
    ]
    comp_flags = list(meta["compressed_flags"])  # type: ignore[arg-type]
    calc.compressed_dims_ = {str(k): int(v) for k, v in meta.get("compressed_dims_", {}).items()}  # type: ignore[union-attr]

    n_obs = len(calc.observer_names_)
    calc.means_ = [np.asarray(npz[f"{prefix}mean_{i}"], dtype=np.float64) for i in range(n_obs)]
    calc.A_ = [np.asarray(npz[f"{prefix}A_{i}"], dtype=np.float64) for i in range(n_obs)]
    calc.psi_W_ = [np.asarray(npz[f"{prefix}psi_W_{i}"], dtype=np.float64) for i in range(n_obs)]
    calc.psi_inv_ = [np.where(np.isfinite(pw), 1.0 / pw, 0.0) for pw in calc.psi_W_]

    if bool(meta.get("has_hier", False)):
        calc.psi_B_ = [np.asarray(npz[f"{prefix}psi_B_{i}"], dtype=np.float64) for i in range(n_obs)]
        calc.Sigma_B_ = np.asarray(npz[f"{prefix}Sigma_B"], dtype=np.float64)
    else:
        calc.psi_B_ = None
        calc.Sigma_B_ = None
    calc.Sigma_PoE_ = np.asarray(npz[f"{prefix}Sigma_PoE"], dtype=np.float64) if f"{prefix}Sigma_PoE" in npz else None
    calc.Cov_Pool_ = np.asarray(npz[f"{prefix}Cov_Pool"], dtype=np.float64) if f"{prefix}Cov_Pool" in npz else None

    calc._compressors = []
    for i, flag in enumerate(comp_flags):
        if flag:
            calc._compressors.append(
                ViewCompressor(
                    mu0=np.asarray(npz[f"{prefix}vc_mu0_{i}"], dtype=np.float64),
                    sc0=np.asarray(npz[f"{prefix}vc_sc0_{i}"], dtype=np.float64),
                    act0=np.asarray(npz[f"{prefix}vc_act0_{i}"], dtype=np.uint8).astype(bool),
                    V_r=np.asarray(npz[f"{prefix}vc_Vr_{i}"], dtype=np.float64),
                )
            )
        else:
            calc._compressors.append(None)

    calc.loglik_history_ = [float(x) for x in meta.get("loglik_history_", [])]  # type: ignore[union-attr]
    aud = meta.get("audit_")
    if isinstance(aud, Mapping):
        n_aud = int(aud.get("n_observers", aud.get("n_views", n_obs)))
        calc.audit_ = AuditReport(
            n_observers=n_aud,
            m_eff=int(aud["m_eff"]),
            max_residual_rho=float(aud["max_residual_rho"]),
            coupled_pairs=tuple((str(p[0]), str(p[1]), float(p[2])) for p in aud["coupled_pairs"]),  # type: ignore[union-attr]
            warnings=tuple(str(w) for w in aud["warnings"]),  # type: ignore[union-attr]
            units=calc.units_,
        )
    calc._sync_host_to_backend()
    return calc


def sync_backend_to_host(calc: "MultiObserverCalculus", B: ArrayBackend) -> None:
    """Copy fitted backend arrays on `B` back to canonical host `float64` NumPy attributes."""
    calc._B = B
    calc.means_ = [B.to_numpy(m) for m in calc._means_b]
    calc.A_ = [B.to_numpy(a) for a in calc._A_b]
    calc.psi_W_ = [B.to_numpy(pw) for pw in calc._psi_W_b]
    calc.psi_inv_ = [np.where(np.isfinite(pw), 1.0 / pw, 0.0) for pw in calc.psi_W_]
    calc._compressors = [
        vc.to_numpy_compressor(B) if vc is not None else None for vc in calc._compressors_b
    ]
    if calc._psi_B_b is not None and calc._Sigma_B_b is not None:
        calc.psi_B_ = [B.to_numpy(pb) for pb in calc._psi_B_b]
        calc.Sigma_B_ = B.to_numpy(calc._Sigma_B_b)
    else:
        calc.psi_B_ = None
        calc.Sigma_B_ = None
    calc.Sigma_PoE_ = B.to_numpy(calc._Sigma_PoE_b) if calc._Sigma_PoE_b is not None else None
    calc.Cov_Pool_ = B.to_numpy(calc._Cov_Pool_b) if calc._Cov_Pool_b is not None else None


def sync_host_to_backend(calc: "MultiObserverCalculus", B: Optional[ArrayBackend] = None) -> ArrayBackend:
    """Materialize canonical host NumPy parameters onto target `ArrayBackend` `B`."""
    target_B = B if B is not None else resolve_backend(calc.device, calc.dtype)
    with target_B.context():
        calc._B = target_B
        calc._means_b = [target_B.asarray(m) for m in calc.means_]
        calc._A_b = [target_B.asarray(a) for a in calc.A_]
        calc._psi_W_b = [target_B.asarray(pw) for pw in calc.psi_W_]
        calc._compressors_b = [
            ViewCompressor.from_numpy_compressor(target_B, vc) if vc is not None else None
            for vc in calc._compressors
        ]
        if calc.psi_B_ is not None and calc.Sigma_B_ is not None:
            calc._psi_B_b = [target_B.asarray(pb) for pb in calc.psi_B_]
            calc._Sigma_B_b = target_B.asarray(calc.Sigma_B_)
        else:
            calc._psi_B_b = None
            calc._Sigma_B_b = None
        calc._Sigma_PoE_b = target_B.asarray(calc.Sigma_PoE_) if calc.Sigma_PoE_ is not None else None
        calc._Cov_Pool_b = target_B.asarray(calc.Cov_Pool_) if calc.Cov_Pool_ is not None else None
    return target_B


def resolve_active_backend(
    calc: "MultiObserverCalculus",
    inputs: Optional[Any] = None,
    *,
    as_tensor: bool = False,
) -> ArrayBackend:
    """Resolve and sync the active `ArrayBackend` for inference/reconstruction."""
    if calc._B is not None:
        if calc.device is not None and (not as_tensor or calc._B.is_torch):
            return calc._B
        req_B = resolve_backend(calc.device, calc.dtype, inputs=inputs, as_tensor=as_tensor)
        if req_B.device_str == calc._B.device_str and req_B.is_torch == calc._B.is_torch:
            return calc._B
        return sync_host_to_backend(calc, req_B)
    req_B = resolve_backend(calc.device, calc.dtype, inputs=inputs, as_tensor=as_tensor)
    return sync_host_to_backend(calc, req_B)


def save_calculus_npz(calc: "MultiObserverCalculus", path: Union[str, Path]) -> Path:
    """Persist fitted calculus to a compressed `.npz` archive (`allow_pickle=False`)."""
    meta, arrays = pack_calculus_state(calc, prefix="")
    meta["model_type"] = "MultiObserverCalculus"
    meta["version"] = 1
    arrays["__meta_utf8__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    out_path = Path(path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_name(out_path.name + ".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), **arrays)
    return out_path


def export_calculus_bundle(calc: "MultiObserverCalculus", out_dir: Union[str, Path]) -> tuple[Path, Path]:
    """Export a self-contained handoff folder with `model.npz` and zero-dependency `runtime.py`."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    model_path = dest / "model.npz"
    runtime_path = dest / "runtime.py"
    save_calculus_npz(calc, model_path)
    shutil.copyfile(Path(__file__).resolve().parent.parent / "deploy.py", runtime_path)
    return model_path, runtime_path


def load_calculus_npz(
    path: Union[str, Path],
    *,
    device: Optional[Any] = None,
    dtype: Any = "float64",
) -> "MultiObserverCalculus":
    """Load a `MultiObserverCalculus` (or legacy `MultiWitnessCalculus`) archive onto `device`."""
    with np.load(str(path), allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8"))
        if meta.get("model_type") not in ("MultiObserverCalculus", "MultiWitnessCalculus"):
            raise ValueError(f"Expected MultiObserverCalculus archive, got {meta.get('model_type')!r}.")
        return unpack_calculus_state(meta, npz, prefix="", device=device, dtype=dtype)
