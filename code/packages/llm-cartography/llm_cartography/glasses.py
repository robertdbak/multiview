"""Zero-Training, Zero-PCA Calibrated External `.npz` Glasses (`llm_cartography.glasses`).

Implements Theorem 1 (`Matrix Three-Cornered Hat`), Eq. (4) (`Precision Fusion` & Hua's Ensemble
Dominance), Eq. (6) (`Single-Observer Deployment`), and Limit 4 (`Private Mode Preservation`) as a
compact closed-form external `.npz` prescription (`allow_pickle=False`, pure NumPy, without PCA truncation).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ._mw_backend import (
    make_calculus as _MWCalculus,
    orthonormal_basis as _mw_orthonormal_basis,
    project_off as _mw_project_off,
    to_numpy as _to_np,
)


@dataclass(frozen=True)
class ObserverPrescription:
    """Compact closed-form `Eq. (1)` / `Eq. (6)` prescription for a single frozen model or layer witness `m`."""

    name: str
    d_native: int
    k_shared: int
    mu_native: np.ndarray
    W_solo: np.ndarray
    A_native: np.ndarray
    post_cov_solo: np.ndarray
    info_matrix: np.ndarray
    U_drift_native: np.ndarray

    @property
    def fp16_bytes(self) -> int:
        n_el = self.mu_native.size + self.W_solo.size + self.A_native.size + self.U_drift_native.size
        n_el += self.post_cov_solo.size + self.info_matrix.size
        return 2 * int(n_el)


class Eq1ExternalGlassesBank:
    """Zero-training, Zero-PCA calibrated external `.npz` glasses bank for $M \\ge 3$ models or internal layers."""

    def __init__(self, prescriptions: Mapping[str, ObserverPrescription], k_shared: int) -> None:
        self.prescriptions: Dict[str, ObserverPrescription] = dict(prescriptions)
        self.k_shared = int(k_shared)

    @property
    def observer_names(self) -> Tuple[str, ...]:
        return tuple(self.prescriptions.keys())

    @property
    def total_fp16_bytes(self) -> int:
        return sum(p.fp16_bytes for p in self.prescriptions.values())

    def encode_solo(self, name: str, H: np.ndarray) -> np.ndarray:
        p = self.prescriptions[name]
        Hf = np.asarray(H, dtype=np.float64)
        single = Hf.ndim == 1
        if single:
            Hf = Hf[None, :]
        out = (Hf - p.mu_native[None, :]) @ p.W_solo.T
        return out[0] if single else out

    def encode_subset(self, subset_views: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if not subset_views:
            raise ValueError("subset_views must be non-empty.")
        k = self.k_shared
        lam = np.eye(k, dtype=np.float64)
        first = np.asarray(next(iter(subset_views.values())), dtype=np.float64)
        single = first.ndim == 1
        n_rows = 1 if single else len(first)
        rhs = np.zeros((n_rows, k), dtype=np.float64)
        for name, H in subset_views.items():
            p = self.prescriptions[name]
            s_m = self.encode_solo(name, H)
            if s_m.ndim == 1:
                s_m = s_m[None, :]
            info_vec = s_m @ (np.eye(k, dtype=np.float64) + p.info_matrix).T
            lam = lam + p.info_matrix
            rhs = rhs + info_vec
        cov_o = np.linalg.inv(lam)
        fused = rhs @ cov_o.T
        return (fused[0] if single else fused), cov_o

    def denoise_native(self, name: str, H: np.ndarray) -> np.ndarray:
        p = self.prescriptions[name]
        Hf = np.asarray(H, dtype=np.float64)
        single = Hf.ndim == 1
        s_m = self.encode_solo(name, Hf if not single else Hf[None, :])
        out = p.mu_native[None, :] + s_m @ p.A_native.T
        return out[0] if single else out

    def scrub_drift_native(self, name: str, H: np.ndarray, strength: float = 1.0) -> np.ndarray:
        p = self.prescriptions[name]
        Hf = np.asarray(H, dtype=np.float64)
        if p.U_drift_native.shape[1] == 0:
            return Hf.copy()
        single = Hf.ndim == 1
        if single:
            Hf = Hf[None, :]
        Hc = Hf - p.mu_native[None, :]
        Hc_clean = _to_np(_mw_project_off(Hc, p.U_drift_native.T, assume_orthonormal=True))
        out = Hf - float(strength) * (Hc - Hc_clean)
        return out[0] if single else out

    def translate(self, src_name: str, dst_name: str, H_src: np.ndarray) -> np.ndarray:
        Hf = np.asarray(H_src, dtype=np.float64)
        single = Hf.ndim == 1
        s_src = self.encode_solo(src_name, Hf if not single else Hf[None, :])
        dst = self.prescriptions[dst_name]
        out = dst.mu_native[None, :] + s_src @ dst.A_native.T
        return out[0] if single else out

    def attach_residual_hook(self, model: Any, name: str, block_idx: int, *, strength: float = 1.0) -> Any:
        import torch

        p = self.prescriptions[name]
        bb = getattr(model, "model", model)
        layers = getattr(bb, "layers", getattr(getattr(bb, "language_model", None), "layers", None))
        if layers is None:
            raise ValueError(f"Could not locate `.layers` on model for {name}.")
        target_block = layers[int(block_idx)]
        U_d = p.U_drift_native

        def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
            if U_d.shape[1] == 0:
                return output
            h = output[0] if isinstance(output, tuple) else output
            if not isinstance(h, torch.Tensor) or h.ndim < 3 or h.shape[1] < 2:
                return output
            u_t = torch.as_tensor(U_d, dtype=torch.float32, device=h.device)
            mu_t = torch.as_tensor(p.mu_native, dtype=torch.float32, device=h.device)
            h_out = h.clone()
            hc = h_out[:, 1:, :].float() - mu_t.view(1, 1, -1)
            proj = torch.matmul(torch.matmul(hc, u_t), u_t.T)
            h_out[:, 1:, :] = (h_out[:, 1:, :].float() - float(strength) * proj).to(h.dtype)
            if isinstance(output, tuple):
                return (h_out,) + output[1:]
            return h_out

        return target_block.register_forward_hook(_hook)

    def save_npz(self, path: Union[str, Path], *, fp16: bool = True) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        dt = np.float16 if fp16 else np.float32
        names = list(self.prescriptions.keys())
        meta = {"k_shared": self.k_shared, "names": names, "fp16": bool(fp16)}
        arrays: Dict[str, Any] = {"meta_json": np.array(json.dumps(meta))}
        for idx, nm in enumerate(names):
            p = self.prescriptions[nm]
            arrays[f"m{idx}_mu"] = p.mu_native.astype(dt)
            arrays[f"m{idx}_W_solo"] = p.W_solo.astype(dt)
            arrays[f"m{idx}_A_native"] = p.A_native.astype(dt)
            arrays[f"m{idx}_post_cov"] = p.post_cov_solo.astype(np.float32)
            arrays[f"m{idx}_info"] = p.info_matrix.astype(np.float32)
            arrays[f"m{idx}_U_drift"] = p.U_drift_native.astype(dt)
        np.savez_compressed(out_p, **arrays)
        return out_p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "Eq1ExternalGlassesBank":
        with np.load(Path(path), allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"].item()))
            k = int(meta["k_shared"])
            presc: Dict[str, ObserverPrescription] = {}
            for idx, nm in enumerate(meta["names"]):
                mu = d[f"m{idx}_mu"].astype(np.float64)
                W_s = d[f"m{idx}_W_solo"].astype(np.float64)
                A_n = d[f"m{idx}_A_native"].astype(np.float64)
                pc = d[f"m{idx}_post_cov"].astype(np.float64)
                inf = d[f"m{idx}_info"].astype(np.float64)
                ud = d[f"m{idx}_U_drift"].astype(np.float64)
                presc[str(nm)] = ObserverPrescription(
                    name=str(nm),
                    d_native=int(mu.shape[0]),
                    k_shared=k,
                    mu_native=mu,
                    W_solo=W_s,
                    A_native=A_n,
                    post_cov_solo=pc,
                    info_matrix=inf,
                    U_drift_native=ud,
                )
        return cls(prescriptions=presc, k_shared=k)

    @classmethod
    def fit_zero_pca(
        cls,
        raw_train_views: Mapping[str, np.ndarray],
        *,
        anchor_name: Optional[str] = None,
        W_anchor_zero_pca: Optional[np.ndarray] = None,
        allowed_anchor_axes: Optional[Sequence[int]] = None,
        train_groups: Optional[Sequence[str]] = None,
        k_shared: int = 24,
        between_group_weight: float = 6.0,
        protected_anchor_dirs: Optional[np.ndarray] = None,
        rel_ridge_zca: float = 2.5e-2,
        psi_floor_rel: float = 0.05,
        fulcrum_ridge: float = 0.08,
    ) -> "Eq1ExternalGlassesBank":
        _ = (between_group_weight, rel_ridge_zca, psi_floor_rel, fulcrum_ridge)
        names = list(raw_train_views.keys())
        M = len(names)
        if M < 3:
            raise ValueError(f"Theorem 1 calibration requires M >= 3 observers; got {M}.")
        anc = anchor_name if anchor_name is not None else names[0]
        if anc not in raw_train_views:
            raise ValueError(f"Anchor '{anc}' not found in raw_train_views.")
        ordered_names = [anc] + [n for n in names if n != anc]

        N = len(raw_train_views[anc])
        native_mats: Dict[str, np.ndarray] = {}
        fit_views: Dict[str, np.ndarray] = {}
        anc_W0: Optional[np.ndarray] = None

        for nm in ordered_names:
            Hm = np.asarray(raw_train_views[nm], dtype=np.float64)
            if len(Hm) != N:
                raise ValueError(f"Row count mismatch on {nm}: {len(Hm)} != {N}.")
            native_mats[nm] = Hm
            if nm == anc and W_anchor_zero_pca is not None:
                W0 = np.asarray(W_anchor_zero_pca, dtype=np.float64)
                if allowed_anchor_axes is not None:
                    W0 = W0[:, sorted(set(int(i) for i in allowed_anchor_axes))]
                anc_W0 = W0
                fit_views[nm] = (Hm - Hm.mean(axis=0, keepdims=True)) @ W0
            else:
                fit_views[nm] = Hm

        g_arr = np.asarray(train_groups, dtype=str) if train_groups is not None else None
        uniq_g = sorted(set(g_arr.tolist())) if g_arr is not None else []
        n_dof = max(N - (len(uniq_g) if len(uniq_g) >= 2 else 1), 1)
        k_eff = min(int(k_shared), max(1, n_dof - 1), min(fit_views[nm].shape[1] for nm in ordered_names))
        if k_eff < 1:
            raise ValueError(f"Invalid k_shared={k_eff} for N={N}.")

        # Parameter-free consensus & two-level Laird-Ware calibration via canonical `MultiObserverCalculus`
        calc = _MWCalculus(k=k_eff, max_dim="auto", n_iter=30).fit(
            fit_views,
            units={nm: "1" for nm in fit_views},
            groups=train_groups if len(uniq_g) >= 2 else None,
            allow_monotonic=True,
        )
        cpu_calc = calc.to_cpu_calculus() if hasattr(calc, "to_cpu_calculus") else calc
        k_eff = int(cpu_calc.k_)

        # Rescale prior covariance P_0 -> I_k so Eq. (4) PoE precision fusion `I_k + sum F_m` holds identically
        if cpu_calc.Sigma_B_ is not None:
            prior_cov = 0.5 * (cpu_calc.Sigma_B_ + cpu_calc.Sigma_B_.T) + np.eye(k_eff, dtype=np.float64)
        else:
            prior_cov = np.eye(k_eff, dtype=np.float64)
        ev0, Q0 = np.linalg.eigh(prior_cov)
        S_half = (Q0 * np.sqrt(np.maximum(ev0, 1e-12))[None, :]) @ Q0.T
        S_inv_half = (Q0 * (1.0 / np.sqrt(np.maximum(ev0, 1e-12)))[None, :]) @ Q0.T

        inf_all = cpu_calc.infer(
            fit_views,
            groups=train_groups if len(uniq_g) >= 2 else None,
            ungrouped=(len(uniq_g) < 2),
        )
        Z_all = inf_all.latent @ S_inv_half
        cov_all_raw = inf_all.cov if inf_all.cov.ndim == 2 else np.mean(inf_all.cov, axis=0)
        cov_all_z = S_inv_half @ cov_all_raw @ S_inv_half

        prescriptions: Dict[str, ObserverPrescription] = {}
        for nm in names:
            Hm = native_mats[nm]
            Dm = Hm.shape[1]
            mu_m = Hm.mean(axis=0)
            w_fit, _, _ = cpu_calc.export_linear([nm])
            res_solo = cpu_calc.infer({nm: fit_views[nm][:1]}, ungrouped=True)
            cov_solo_raw = res_solo.cov if res_solo.cov.ndim == 2 else res_solo.cov[0]
            cov_solo_z = S_inv_half @ cov_solo_raw @ S_inv_half
            cov_solo_z = 0.5 * (cov_solo_z + cov_solo_z.T)
            F_raw = np.linalg.inv(cov_solo_z) - np.eye(k_eff, dtype=np.float64)
            ev_f, Q_f = np.linalg.eigh(0.5 * (F_raw + F_raw.T))
            F_m = (Q_f * np.maximum(ev_f, 0.0)[None, :]) @ Q_f.T
            post_cov = np.linalg.inv(np.eye(k_eff, dtype=np.float64) + F_m)

            if nm == anc and anc_W0 is not None:
                W_solo = (S_inv_half @ w_fit) @ anc_W0.T
                Hc = Hm - mu_m[None, :]
                s_zz = (Z_all.T @ Z_all) / float(N) + cov_all_z + 1e-8 * np.eye(k_eff, dtype=np.float64)
                A_m = np.linalg.solve(s_zz.T, (Z_all.T @ Hc) / float(N)).T
            else:
                W_solo = S_inv_half @ w_fit
                idx_m = cpu_calc._name_to_idx[nm]
                vc_m = cpu_calc._compressors[idx_m]
                if vc_m is None:
                    a_raw = cpu_calc.A_[idx_m]
                    mu_m = cpu_calc.means_[idx_m].copy()
                else:
                    a_raw = (vc_m.V_r * vc_m.sc0[:, None]) @ cpu_calc.A_[idx_m]
                    mu_m = (vc_m.mu0 + vc_m.sc0 * (vc_m.V_r @ cpu_calc.means_[idx_m])).copy()
                A_m = a_raw @ S_half

            U_drift = np.zeros((Dm, 0), dtype=np.float64)
            if len(uniq_g) >= 2 and g_arr is not None:
                Hc = Hm - mu_m[None, :]
                offs = [Hc[g_arr == g].mean(axis=0) for g in uniq_g if np.any(g_arr == g)]
                if len(offs) >= 2:
                    B_c = np.vstack(offs)
                    B_c = B_c - B_c.mean(axis=0, keepdims=True)
                    U_sh = _to_np(_mw_orthonormal_basis(A_m, rows=False))
                    if nm == anc and protected_anchor_dirs is not None and len(protected_anchor_dirs) == Dm:
                        U_prot = _to_np(_mw_orthonormal_basis(np.hstack([U_sh, protected_anchor_dirs]), rows=False))
                    else:
                        U_prot = U_sh
                    B_perp = _to_np(_mw_project_off(B_c, U_prot.T, assume_orthonormal=True)) if U_prot.size > 0 else B_c
                    row_norms = np.linalg.norm(B_perp, axis=1)
                    valid_rows = row_norms > 1e-5 * max(float(np.max(row_norms)), 1.0)
                    if np.any(valid_rows):
                        U_drift = _to_np(_mw_orthonormal_basis(B_perp[valid_rows], rows=True, tol=1e-5)).T
                        W_solo = _to_np(_mw_project_off(W_solo, U_drift.T, assume_orthonormal=True))

            prescriptions[nm] = ObserverPrescription(
                name=nm,
                d_native=Dm,
                k_shared=k_eff,
                mu_native=mu_m,
                W_solo=W_solo,
                A_native=A_m,
                post_cov_solo=post_cov,
                info_matrix=F_m,
                U_drift_native=U_drift,
            )

        return cls(prescriptions=prescriptions, k_shared=k_eff)
