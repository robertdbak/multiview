"""Cross-Model Emotion & State Transfer (`StateBus`, `ModelPort`, `ProcrustesBridge`, `CrossModalStanceBridge`).

Built directly on `multiobserver` (plus optional `unbundle`):
  1. **Aligned Multi-Model Bus (`StateBus` + `ModelPort`, M >= 3 + O(1) Onboarding)**:
     Fits the shared manifold across `M` architectures via `multiobserver` (`MultiObserverCalculus` or
     `HarmonicMultiObserverCalculus` on CPU or `device='cuda'`), audits cross-observer noise independence
     (`bus.audit`), compiles exact precision-weighted `ModelPort` filters (`export_linear`), fuses any
     subset via Bayesian Product-of-Experts (`encode_poe`), moves states deterministically (`realize='mmse'`)
     or via variance-preserving posterior draws (`realize='sample'`), onboards new frozen models in `O(1)`
     (`onboard`), and exports protected subspaces directly into `unbundle` (`compress_weight_with_unbundle`).
  2. **Pairwise Anchor Similarity Transform (`ProcrustesBridge`, M = 2)**:
     Transfers directions (including unseen held-out emotions!) between 2 models via rank-`r` orthogonal
     Procrustes rotation + calibrated step-norm ratio on common-mode-deconfounded stance anchors.
  3. **Unpaired Cross-Modal Stance Bridge (`CrossModalStanceBridge`, e.g. Text LLM -> Speech TTS)**:
     Bridges models that do not share a token/frame grid (such as BPE text LLMs and 12.5 Hz audio TTS)
     via shared deconfounded `StanceBank` prototypes + neutrality confidence gating.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .linalg import (
    AuditReport,
    HarmonicMultiObserverCalculus,
    InferenceResult,
    MultiObserverCalculus,
    Observer,
    dynamics_nullspace,
    ensure_finite_2d,
    orthonormal_basis,
    polar_orthonormalize,
    project_off,
    r2_score,
    ridge_regression,
    scrub_observer_sinks,
    split_groups,
    unit_vec,
    woodbury_wls_decoder,
)
from .modality import DEFAULT_SPEECH_CONTOUR_PROFILES
from .stances import DialBank, StanceBank


def _load_unbundle_pkg() -> Any:
    try:
        import unbundle as ub
        return ub
    except ImportError:  # pragma: no cover
        sib = Path(__file__).resolve().parents[2] / "unbundle"
        if sib.is_dir() and str(sib) not in sys.path:
            sys.path.insert(0, str(sib))
        import unbundle as ub
        return ub


def _unwrap_base_mw(witness_model: Any) -> MultiObserverCalculus:
    base = witness_model.calculus_ if hasattr(witness_model, "calculus_") and witness_model.calculus_ is not None else witness_model
    if hasattr(base, "to_cpu_calculus"):
        base = base.to_cpu_calculus()
    return base


@dataclass
class ModelPort:
    """Calibrated linear + precision-weighted port connecting one model to a `StateBus`."""

    name: str
    obs_dim: int
    k_bus: int
    mu: np.ndarray                             # (D_m,) activation origin
    A: np.ndarray                              # (D_m, K) generative layout into model m
    B_priv: np.ndarray                         # (D_m, q_m) structured model-private factors (onboarding)
    diag_var: np.ndarray                       # (D_m,) private channel noise variance
    wls_decoder: np.ndarray                    # (K, D_m) Gauss-Markov / multiwitness linear filter
    poe_filter: np.ndarray                     # (K, D_m) natural-parameter filter A^T Psi^-1
    poe_precision: np.ndarray                  # (K, K) natural-parameter precision A^T Psi^-1 A
    enc_bias: Optional[np.ndarray] = None      # (K,) exact affine intercept from multiobserver.export_linear
    poe_bias: Optional[np.ndarray] = None      # (K,) exact natural-parameter intercept
    dyn_basis: Optional[np.ndarray] = None     # (k_dyn, D_m) optional temporal dynamics nullspace
    heldout_r2: float = 0.0

    def encode(self, states: np.ndarray, *, baseline: Optional[np.ndarray] = None) -> np.ndarray:
        """Decode model hidden states `(D_m,)` or `(N, D_m)` into bus coordinates `s_hat` `(..., K)`."""
        raw = np.asarray(states, dtype=np.float64)
        was_1d = raw.ndim == 1
        X = ensure_finite_2d(raw, name="states")
        if baseline is None and self.enc_bias is not None:
            s_hat = X @ self.wls_decoder.T + self.enc_bias[None, :]
        else:
            origin = self.mu if baseline is None else np.asarray(baseline, dtype=np.float64).reshape(-1)
            s_hat = (X - origin[None, :]) @ self.wls_decoder.T
        return s_hat[0] if was_1d else s_hat

    def decode(self, bus_states: np.ndarray, *, use_nullspace: bool = False) -> np.ndarray:
        """Map bus coordinates `s` `(K,)` or `(N, K)` to denoised model hidden states `mu + s @ A^T`."""
        raw = np.asarray(bus_states, dtype=np.float64)
        was_1d = raw.ndim == 1
        S = ensure_finite_2d(raw, name="bus_states")
        dh = self.decode_delta(S, use_nullspace=use_nullspace)
        out = self.mu[None, :] + dh
        return out[0] if was_1d else out

    def decode_delta(
        self,
        bus_delta: np.ndarray,
        *,
        use_nullspace: bool = True,
        protect_content_basis: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Push bus displacement `ds` `(K,)` or `(N, K)` into model space `dh` `(..., D_m)`."""
        raw = np.asarray(bus_delta, dtype=np.float64)
        was_1d = raw.ndim == 1
        ds = ensure_finite_2d(raw, name="bus_delta")
        if protect_content_basis is not None and np.asarray(protect_content_basis).size > 0:
            ds = project_off(ds, protect_content_basis)
        C = self.A.T
        if use_nullspace and self.dyn_basis is not None and len(self.dyn_basis) > 0:
            C = project_off(C, self.dyn_basis)
        dh = ds @ C
        return dh[0] if was_1d else dh

    def natural_params(self, states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(eta_m (N, K), J_m (K, K))` for exact Product-of-Experts fusion."""
        X = ensure_finite_2d(states, name="states")
        if self.poe_bias is not None:
            return X @ self.poe_filter.T + self.poe_bias[None, :], self.poe_precision
        return (X - self.mu[None, :]) @ self.poe_filter.T, self.poe_precision


def _build_port_from_mw_base(
    base_calc: MultiObserverCalculus,
    name: str,
    *,
    H_eval: Optional[np.ndarray] = None,
    S_eval: Optional[np.ndarray] = None,
    trajectories: Optional[Sequence[np.ndarray]] = None,
    k_dyn: int = 12,
) -> ModelPort:
    idx = base_calc._name_to_idx[name]
    k = int(base_calc.k_)
    vc = base_calc._compressors[idx] if idx < len(base_calc._compressors) else None

    eff_psi = (
        base_calc.psi_B_[idx] + base_calc.psi_W_[idx]
        if (base_calc.psi_B_ is not None and base_calc.Sigma_B_ is not None)
        else base_calc.psi_W_[idx]
    )
    p_inv = np.where(np.isfinite(eff_psi), 1.0 / np.maximum(eff_psi, 1e-12), 0.0)
    a_comp = base_calc.A_[idx]
    ap = a_comp.T * p_inv[None, :]
    poe_prec = 0.5 * (a_comp.T @ (p_inv[:, None] * a_comp) + (a_comp.T @ (p_inv[:, None] * a_comp)).T)

    if vc is None:
        d_m = len(base_calc.units_[name])
        A_out = a_comp.copy()
        mu_out = base_calc.means_[idx].copy()
        poe_filt = ap.copy()
        poe_b = -(ap @ mu_out)
        diag_v = np.where(np.isfinite(eff_psi), np.maximum(eff_psi, 1e-8), 1.0)
    else:
        d_m = int(vc.V_r.shape[0])
        A_out = (vc.V_r * vc.sc0[:, None]) @ a_comp
        mu_out = vc.mu0 + vc.sc0 * (vc.V_r @ base_calc.means_[idx])
        inv_sc = np.where(vc.act0, 1.0 / vc.sc0, 0.0)
        m_mat = vc.V_r.T * inv_sc[None, :]
        c_vec = -(m_mat @ vc.mu0) - base_calc.means_[idx]
        poe_filt = ap @ m_mat
        poe_b = ap @ c_vec
        psi_clean = np.where(np.isfinite(eff_psi), eff_psi, 1.0)
        diag_v = np.maximum((vc.sc0 ** 2) * np.sum((vc.V_r ** 2) * psi_clean[None, :], axis=1), 1e-8)

    # Unbiased Gauss-Markov WLS filter `(J_m + eps I)^-1 A_m^T Psi_m^-1` satisfying `wls @ A_out == I_k`
    lam_wls = 1e-9 * max(float(np.trace(poe_prec)) / max(k, 1), 1.0)
    w_s = np.linalg.solve(poe_prec + lam_wls * np.eye(k, dtype=np.float64), poe_filt)
    b_s = np.linalg.solve(poe_prec + lam_wls * np.eye(k, dtype=np.float64), poe_b)

    dyn_b = None
    if trajectories is not None and k_dyn > 0:
        dyn_b = dynamics_nullspace(trajectories, k=k_dyn, protect_basis=orthonormal_basis(A_out.T))

    r2_te = 0.0
    if H_eval is not None and S_eval is not None and len(H_eval) >= 2:
        s_pred = H_eval @ w_s.T + b_s[None, :]
        r2_te = r2_score(s_pred, S_eval)

    return ModelPort(
        name=str(name),
        obs_dim=d_m,
        k_bus=k,
        mu=mu_out,
        A=A_out,
        B_priv=np.zeros((d_m, 0), dtype=np.float64),
        diag_var=diag_v,
        wls_decoder=w_s,
        poe_filter=poe_filt,
        poe_precision=poe_prec,
        enc_bias=b_s,
        poe_bias=poe_b,
        dyn_basis=dyn_b,
        heldout_r2=float(r2_te),
    )


def _fit_port_from_targets(
    name: str,
    H: np.ndarray,
    S: np.ndarray,
    *,
    fit_mask: np.ndarray,
    test_mask: np.ndarray,
    priv_rank: int = 16,
    trajectories: Optional[Sequence[np.ndarray]] = None,
    k_dyn: int = 12,
    reg_layout: float = 1e-3,
    reg_wls: float = 1e-6,
) -> ModelPort:
    """Fit a precision-weighted Woodbury `ModelPort` for `O(1)` onboarding of frozen model `M + 1`."""
    H64 = ensure_finite_2d(H, name=f"H[{name}]")
    S64 = ensure_finite_2d(S, name="S")
    tr = np.asarray(fit_mask, dtype=bool)
    te = np.asarray(test_mask, dtype=bool)

    H_tr, S_tr = H64[tr], S64[tr]
    d_m = H_tr.shape[1]
    k = S_tr.shape[1]

    s_mu = S_tr.mean(axis=0)
    h_mu = H_tr.mean(axis=0)
    Sc = S_tr - s_mu[None, :]
    Hc = H_tr - h_mu[None, :]
    gram_s = (Sc.T @ Sc) / max(len(Sc), 1)
    lam_s = float(reg_layout) * max(float(np.trace(gram_s)) / max(k, 1), 1e-8)
    W_s2h = np.linalg.solve(gram_s + lam_s * np.eye(k), (Sc.T @ Hc) / max(len(Sc), 1))
    A_m = W_s2h.T
    mu_m = h_mu - A_m @ s_mu

    res_tr = H_tr - (mu_m[None, :] + S_tr @ A_m.T)
    total_diag = np.maximum((res_tr ** 2).mean(axis=0), 1e-6)
    q_eff = min(int(priv_rank), max(d_m - 1, 0), max(len(res_tr) // 4, 0))
    if q_eff > 0:
        n_tr = max(len(res_tr), 1)
        d_floor = np.maximum(0.12 * total_diag, 1e-6)
        p_sub = min(d_m, n_tr, max(2 * q_eff + 12, 28))
        if d_m > 256 and p_sub < d_m:
            # Exact shifted Rayleigh-Ritz subspace iteration on `M = (R^T R)/N - diag(d_floor)` without
            # forming the `D x D` covariance (`M + max(d_floor) I` is strictly PSD -> machine-precision top-q).
            dct_seed = np.cos(
                np.outer(
                    np.arange(n_tr, dtype=np.float64) + 0.5,
                    np.arange(1, p_sub + 1, dtype=np.float64) * (math.pi / float(n_tr)),
                )
            )
            Q_rr, _ = np.linalg.qr(res_tr.T @ dct_seed, mode="reduced")
            shift_rr = float(np.max(d_floor))
            for _ in range(6):
                mq = (res_tr.T @ (res_tr @ Q_rr)) / float(n_tr) - d_floor[:, None] * Q_rr
                Q_rr, _ = np.linalg.qr(mq + shift_rr * Q_rr, mode="reduced")
            mq_final = (res_tr.T @ (res_tr @ Q_rr)) / float(n_tr) - d_floor[:, None] * Q_rr
            k_rr = Q_rr.T @ mq_final
            ev_s, U_s = np.linalg.eigh(0.5 * (k_rr + k_rr.T))
            top_s = np.argsort(ev_s)[::-1][:q_eff]
            w_pos = np.maximum(ev_s[top_s], 0.0)
            B_m = (Q_rr @ U_s[:, top_s]) * np.sqrt(w_pos)[None, :]
        else:
            cov_res = (res_tr.T @ res_tr) / float(n_tr) - np.diag(d_floor)
            ev_p, V_p = np.linalg.eigh(0.5 * (cov_res + cov_res.T))
            top_p = np.argsort(ev_p)[::-1][:q_eff]
            w_pos = np.maximum(ev_p[top_p], 0.0)
            B_m = V_p[:, top_p] * np.sqrt(w_pos)[None, :]
        diag_var = np.maximum(total_diag - np.sum(B_m * B_m, axis=1), d_floor)
    else:
        B_m = np.zeros((d_m, 0), dtype=np.float64)
        diag_var = total_diag

    wls_dec, poe_filt, poe_prec = woodbury_wls_decoder(A_m, B_m, diag_var, reg=reg_wls)
    dyn_b = None
    if trajectories is not None and k_dyn > 0:
        dyn_b = dynamics_nullspace(trajectories, k=k_dyn, protect_basis=orthonormal_basis(A_m.T))

    s_pred_te = (H64[te] - mu_m[None, :]) @ wls_dec.T
    r2_te = r2_score(s_pred_te, S64[te])
    return ModelPort(
        name=str(name),
        obs_dim=d_m,
        k_bus=k,
        mu=mu_m,
        A=A_m,
        B_priv=B_m,
        diag_var=diag_var,
        wls_decoder=wls_dec,
        poe_filter=poe_filt,
        poe_precision=poe_prec,
        enc_bias=-(wls_dec @ mu_m),
        poe_bias=-(poe_filt @ mu_m),
        dyn_basis=dyn_b,
        heldout_r2=float(r2_te),
    )


@dataclass
class StateBus:
    """Shared-Manifold Bus connecting `M` models via `multiobserver` (+ optional harmonic, CUDA, & `unbundle`)."""

    k_bus: int
    prior_cov: np.ndarray
    ports: Dict[str, ModelPort] = field(default_factory=dict)
    content_basis: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    dials: Optional[DialBank] = None
    audit: Optional[AuditReport] = None
    witness_engine: Optional[Any] = field(default=None, repr=False)

    @classmethod
    def fit(
        cls,
        views: Mapping[str, Union[np.ndarray, Observer]],
        *,
        groups: Optional[Sequence[object]] = None,
        hierarchical_groups: bool = False,
        k_bus: Optional[int] = 16,
        max_reduce_dim: int = 96,
        priv_rank: int = 16,
        content_features: Optional[np.ndarray] = None,
        attributes: Optional[Mapping[str, Sequence[float]]] = None,
        centroid_groups: Optional[Sequence[object]] = None,
        scrub_sinks_on_fit: bool = False,
        harmonic: bool = False,
        cuda: bool = False,
        n_iter: int = 40,
        seed: int = 0,
    ) -> "StateBus":
        """Calibrate a `StateBus` from `M >= 2` aligned model views using `multiobserver` (`M >= 3` recommended)."""
        names = list(views.keys())
        if len(names) < 2:
            raise ValueError("`StateBus.fit` requires at least 2 aligned model views (`M >= 3` for noise self-calibration).")

        raw_mats: list[np.ndarray] = []
        units_map: Dict[str, Any] = {}
        for nm in names:
            v = views[nm]
            if isinstance(v, Observer):
                raw_mats.append(ensure_finite_2d(v.data, name=f"views[{nm}]"))
                units_map[nm] = v.units
            else:
                mat = ensure_finite_2d(v, name=f"views[{nm}]")
                raw_mats.append(mat)
                units_map[nm] = "embed"

        n = len(raw_mats[0])
        if any(len(m) != n for m in raw_mats):
            raise ValueError("All views in `StateBus.fit` must have identical row count `N`.")

        if groups is not None:
            tr, te = split_groups(groups, test_frac=0.2, seed=seed)
        else:
            rng = np.random.default_rng(int(seed))
            perm = rng.permutation(n)
            cut = min(max(4, int(round(0.8 * n))), max(n - 1, 1))
            tr = np.zeros(n, dtype=bool)
            tr[perm[:cut]] = True
            te = (~tr) if cut < n else tr

        tr_dict_np = {nm: raw_mats[i][tr] for i, nm in enumerate(names)}
        all_dict_np = {nm: raw_mats[i] for i, nm in enumerate(names)}
        if scrub_sinks_on_fit:
            tr_dict_np, all_dict_np, _ = scrub_observer_sinks(tr_dict_np, all_dict_np)

        min_d = min(m.shape[1] for m in raw_mats)
        n_tr = int(tr.sum())
        # Force canonical cross-observer + orthogonal eigen-axis compression whenever `min_d >= 3`
        # so correlated model-private blocks `B_m B_m^T` diagonalize cleanly inside `multiobserver`!
        eff_max: Optional[int]
        if min_d >= 3:
            eff_max = max(2, min(int(max_reduce_dim), min_d - 1, max(n_tr - 2, 2)))
        else:
            eff_max = None

        eff_k: Optional[int]
        if k_bus is None:
            eff_k = None
        else:
            cap_d = eff_max if eff_max is not None else min_d
            eff_k = max(1, min(int(k_bus), cap_d, max(n_tr // 3, 1)))

        tr_observers = {nm: Observer(tr_dict_np[nm], units_map[nm]) for nm in names}
        fit_groups = [groups[i] for i in np.nonzero(tr)[0]] if (hierarchical_groups and groups is not None) else None

        dev = "cuda" if cuda else None
        eng_cls = HarmonicMultiObserverCalculus if harmonic else MultiObserverCalculus
        engine = eng_cls(k=eff_k, max_dim=eff_max, n_iter=n_iter, device=dev).fit(
            tr_observers,
            groups=fit_groups,
            allow_monotonic=True,
            warn_underdetermined=False,
        )

        base_calc = _unwrap_base_mw(engine)
        k_final = int(base_calc.k_)
        S_all = ensure_finite_2d(base_calc.infer(all_dict_np, ungrouped=True).latent, name="S_all")
        prior_cov = (
            base_calc.Sigma_B_ + np.eye(k_final, dtype=np.float64)
            if base_calc.Sigma_B_ is not None
            else np.eye(k_final, dtype=np.float64)
        )

        ports = {
            nm: _build_port_from_mw_base(
                base_calc,
                nm,
                H_eval=all_dict_np[nm][te],
                S_eval=S_all[te],
            )
            for nm in names
        }
        _ = priv_rank  # Used when onboarding additional frozen models (`bus.onboard(..., priv_rank=...)`)

        c_basis = np.zeros((0, k_final), dtype=np.float64)
        if content_features is not None:
            C = ensure_finite_2d(content_features, name="content_features")
            W_c, _, _ = ridge_regression(C[tr], S_all[tr], reg_rel=1e-2)
            if W_c.ndim == 1:
                W_c = W_c[:, None]
            c_basis = orthonormal_basis(W_c, max_rank=max(1, min(k_final - 1, C.shape[1])))

        dials = None
        if attributes:
            sub_attrs = {k: np.asarray(v)[tr] for k, v in attributes.items()}
            sub_grps = (
                [np.asarray(list(centroid_groups))[i] for i in np.nonzero(tr)[0]]
                if centroid_groups is not None
                else None
            )
            dials = DialBank.fit(S_all[tr], sub_attrs, groups=sub_grps, protect_basis=c_basis)

        return cls(
            k_bus=k_final,
            prior_cov=prior_cov,
            ports=ports,
            content_basis=c_basis,
            dials=dials,
            audit=getattr(engine, "audit_", base_calc.audit_),
            witness_engine=engine,
        )

    @classmethod
    def from_multiobserver(
        cls,
        witness_model: Any,
        views: Optional[Mapping[str, Union[np.ndarray, Observer]]] = None,
        *,
        groups: Optional[Sequence[object]] = None,
        seed: int = 0,
    ) -> "StateBus":
        """Build a `StateBus` directly from any fitted `multiobserver` model."""
        base_calc = _unwrap_base_mw(witness_model)
        k_final = int(base_calc.k_)
        prior_cov = (
            base_calc.Sigma_B_ + np.eye(k_final, dtype=np.float64)
            if base_calc.Sigma_B_ is not None
            else np.eye(k_final, dtype=np.float64)
        )
        if views is not None:
            v_np = {
                str(nm): ensure_finite_2d(v.data if isinstance(v, Observer) else v, name=str(nm))
                for nm, v in views.items()
            }
            S_all = ensure_finite_2d(base_calc.infer(v_np, ungrouped=True).latent, name="latent")
            n = len(S_all)
            if groups is not None:
                _, te = split_groups(groups, test_frac=0.2, seed=seed)
            else:
                te = np.arange(n) >= max(1, int(0.8 * n))
                if not np.any(te):
                    te = np.ones(n, dtype=bool)
            ports = {
                nm: _build_port_from_mw_base(base_calc, nm, H_eval=v_np[nm][te], S_eval=S_all[te])
                for nm in base_calc.observer_names_
                if nm in v_np
            }
        else:
            ports = {nm: _build_port_from_mw_base(base_calc, nm) for nm in base_calc.observer_names_}

        return cls(
            k_bus=k_final,
            prior_cov=prior_cov,
            ports=ports,
            audit=getattr(witness_model, "audit_", base_calc.audit_),
            witness_engine=witness_model,
        )

    def onboard(
        self,
        name: str,
        new_states: np.ndarray,
        *,
        reference_views: Optional[Mapping[str, np.ndarray]] = None,
        s_reference: Optional[np.ndarray] = None,
        fit_mask: Optional[Sequence[bool]] = None,
        groups: Optional[Sequence[object]] = None,
        priv_rank: int = 16,
        seed: int = 0,
    ) -> ModelPort:
        """Zero-retraining `O(1)` onboarding of a new frozen model `(M+1)` onto this `StateBus`."""
        if s_reference is None:
            if not reference_views:
                raise ValueError("Provide either `s_reference` or `reference_views` from >=1 calibrated port.")
            s_reference, _ = self.encode_poe(reference_views)
        H_new = ensure_finite_2d(new_states, name="new_states")
        n = len(H_new)
        if fit_mask is not None:
            tr = np.asarray(fit_mask, dtype=bool)
            te = (~tr) if np.any(~tr) else tr
        elif groups is not None:
            tr, te = split_groups(groups, test_frac=0.2, seed=seed)
        else:
            cut = min(max(2, int(round(0.8 * n))), max(n - 1, 1))
            tr = np.arange(n) < cut
            te = (~tr) if cut < n else tr
        port = _fit_port_from_targets(name, H_new, s_reference, fit_mask=tr, test_mask=te, priv_rank=priv_rank)
        self.ports[str(name)] = port
        return port

    def encode(self, model_name: str, states: np.ndarray, *, baseline: Optional[np.ndarray] = None) -> np.ndarray:
        if model_name not in self.ports:
            raise KeyError(f"Unknown model port {model_name!r} (available: {sorted(self.ports)}).")
        return self.ports[model_name].encode(states, baseline=baseline)

    def infer_multiobserver(self, observed_views: Mapping[str, np.ndarray], **kwargs: Any) -> InferenceResult:
        """Run full `multiobserver` inference (`latent`, `cov`, `std`, `ood_inflation`) on base bus witnesses."""
        if self.witness_engine is None:
            raise RuntimeError("`infer_multiobserver` requires a `StateBus` backed by a `multiobserver` engine.")
        clean = {k: ensure_finite_2d(v, name=k) for k, v in observed_views.items()}
        kwargs.setdefault("ungrouped", True)
        return self.witness_engine.infer(clean, **kwargs)

    def encode_poe(self, observed_views: Mapping[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Bayesian Product-of-Experts fusion over any non-empty subset of ports (including onboarded models)."""
        if not observed_views:
            raise ValueError("`encode_poe` requires at least one observed view.")
        if self.witness_engine is not None:
            base_calc = _unwrap_base_mw(self.witness_engine)
            if all(nm in base_calc._name_to_idx for nm in observed_views):
                clean = {nm: ensure_finite_2d(h, name=nm) for nm, h in observed_views.items()}
                inf = base_calc.infer(clean, ungrouped=True)
                cov_2d = inf.cov if inf.cov.ndim == 2 else np.mean(inf.cov, axis=0)
                return inf.latent, cov_2d

        J_tot = np.linalg.inv(self.prior_cov + 1e-6 * np.eye(self.k_bus))
        eta_tot: Optional[np.ndarray] = None
        for nm, h in observed_views.items():
            if nm not in self.ports:
                raise KeyError(f"Unknown model port {nm!r} (available: {sorted(self.ports)}).")
            eta_m, J_m = self.ports[nm].natural_params(h)
            J_tot = J_tot + J_m
            eta_tot = eta_m if eta_tot is None else (eta_tot + eta_m)
        assert eta_tot is not None
        Sigma_post = np.linalg.inv(0.5 * (J_tot + J_tot.T))
        s_post = eta_tot @ Sigma_post.T
        return s_post, Sigma_post

    def move_state(
        self,
        src_model: str,
        dst_model: str,
        src_states: np.ndarray,
        *,
        as_delta: bool = False,
        realize: str = "mmse",
        seed: int = 0,
        src_baseline: Optional[np.ndarray] = None,
        dst_baseline: Optional[np.ndarray] = None,
        protect_content: bool = True,
        use_nullspace: bool = True,
    ) -> np.ndarray:
        """Move internal state (or emotional/pragmatic delta) from `src_model` into `dst_model`.

        - `realize='mmse'`: deterministic posterior mean transfer (uses H4 harmonic decoder automatically
          when `StateBus` was fit with `harmonic=True`, `as_delta=False`, and `protect_content=False`).
        - `realize='sample'`: draws a seed-locked posterior realization (variance-preserving non-collapsing transfer via
          `multiobserver` posterior covariance / `sample_trajectories`).
        """
        if src_model not in self.ports or dst_model not in self.ports:
            raise KeyError(f"Both {src_model!r} and {dst_model!r} must be registered in `bus.ports` ({sorted(self.ports)}).")
        if realize not in ("mmse", "sample"):
            raise ValueError(f"`realize` must be 'mmse' or 'sample', got {realize!r}.")

        raw = np.asarray(src_states, dtype=np.float64)
        was_1d = raw.ndim == 1
        X_src = ensure_finite_2d(raw, name="src_states")
        cb = self.content_basis if (protect_content and len(self.content_basis) > 0) else None

        # Direct H4 harmonic or `sample_trajectories` path when transferring full states across base witnesses
        if (
            self.witness_engine is not None
            and not as_delta
            and src_baseline is None
            and dst_baseline is None
            and cb is None
            and not (use_nullspace and self.ports[dst_model].dyn_basis is not None)
        ):
            base_calc = _unwrap_base_mw(self.witness_engine)
            if src_model in base_calc._name_to_idx and dst_model in base_calc._name_to_idx:
                if realize == "sample":
                    sampled = base_calc.sample_trajectories(
                        {src_model: X_src}, target=dst_model, n_samples=1, seed=seed, ungrouped=True
                    )[0]
                    return sampled[0] if was_1d else sampled
                if hasattr(self.witness_engine, "harmonics_per_observer_"):
                    rec = self.witness_engine.reconstruct({src_model: X_src}, target=dst_model, ungrouped=True)
                    return rec[0] if was_1d else rec

        if realize == "sample":
            if src_baseline is None:
                s_mean, s_cov = self.encode_poe({src_model: X_src})
            else:
                s_mean = ensure_finite_2d(self.ports[src_model].encode(X_src, baseline=src_baseline), name="s_mean")
                _, s_cov = self.encode_poe({src_model: X_src})
            sym_cov = 0.5 * (s_cov + s_cov.T)
            vals, vecs = np.linalg.eigh(sym_cov)
            L_post = vecs * np.sqrt(np.maximum(0.0, vals))[None, :]
            rng = np.random.default_rng(int(seed))
            s_hat = s_mean + rng.normal(size=s_mean.shape) @ L_post.T
        else:
            s_hat = ensure_finite_2d(self.ports[src_model].encode(X_src, baseline=src_baseline), name="s_hat")

        dh_dst = ensure_finite_2d(
            self.ports[dst_model].decode_delta(s_hat, use_nullspace=use_nullspace, protect_content_basis=cb),
            name="dh_dst",
        )
        if as_delta:
            return dh_dst[0] if was_1d else dh_dst
        origin = self.ports[dst_model].mu if dst_baseline is None else np.asarray(dst_baseline, dtype=np.float64).reshape(-1)
        out = origin[None, :] + dh_dst
        return out[0] if was_1d else out

    def shared_basis(self, model_name: str, *, rows: bool = False) -> np.ndarray:
        """Return `model_name`'s shared manifold basis (`(D_m, r)` if `rows=False`, `(r, D_m)` if `rows=True`)."""
        if model_name not in self.ports:
            raise KeyError(f"Unknown model port {model_name!r} (available: {sorted(self.ports)}).")
        if self.witness_engine is not None:
            base_calc = _unwrap_base_mw(self.witness_engine)
            if model_name in base_calc._name_to_idx:
                cols = base_calc.shared_basis(model_name, rows=False)
                return cols.T if rows else cols
        return orthonormal_basis(self.ports[model_name].A, rows=rows)

    def protected_basis_for_unbundle(
        self,
        model_name: str,
        *,
        stance_bank: Optional[StanceBank] = None,
        dial_bank: Optional[DialBank] = None,
        extra_dirs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Build `(D_m, r_prot)` orthonormal column basis ready for `unbundle.decompose_mixed_subspace`."""
        d_m = self.ports[model_name].obs_dim
        cols: list[np.ndarray] = [self.shared_basis(model_name, rows=False)]
        if stance_bank is not None and stance_bank.dim == d_m:
            cols.append(stance_bank.unit_dirs.T)
        if dial_bank is not None and dial_bank.dim == d_m:
            cols.append(dial_bank.biorthogonal_dirs)
            cols.append(dial_bank.readout_filters)
        if extra_dirs is not None and np.asarray(extra_dirs).size > 0:
            ed = np.asarray(extra_dirs, dtype=np.float64)
            if ed.ndim == 1 and len(ed) == d_m:
                cols.append(ed[:, None])
            elif ed.ndim == 2 and ed.shape[0] == d_m:
                cols.append(ed)
            elif ed.ndim == 2 and ed.shape[1] == d_m:
                cols.append(ed.T)
        stacked = np.hstack([c for c in cols if c.size > 0])
        return orthonormal_basis(stacked, rows=False)

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays: Dict[str, np.ndarray] = {
            "prior_cov": self.prior_cov,
            "content_basis": self.content_basis,
        }
        port_meta = {}
        for nm, pt in self.ports.items():
            pfx = f"port__{nm}__"
            arrays[pfx + "mu"] = pt.mu
            arrays[pfx + "A"] = pt.A
            arrays[pfx + "B_priv"] = pt.B_priv
            arrays[pfx + "diag_var"] = pt.diag_var
            arrays[pfx + "wls_decoder"] = pt.wls_decoder
            arrays[pfx + "poe_filter"] = pt.poe_filter
            arrays[pfx + "poe_precision"] = pt.poe_precision
            arrays[pfx + "enc_bias"] = np.zeros(0) if pt.enc_bias is None else pt.enc_bias
            arrays[pfx + "poe_bias"] = np.zeros(0) if pt.poe_bias is None else pt.poe_bias
            arrays[pfx + "dyn_basis"] = np.zeros((0, pt.obs_dim)) if pt.dyn_basis is None else pt.dyn_basis
            port_meta[nm] = {"obs_dim": pt.obs_dim, "heldout_r2": pt.heldout_r2}

        mw_kind = "none"
        if self.witness_engine is not None:
            with tempfile.TemporaryDirectory() as td:
                tmp_mw = Path(td) / "mw_engine.npz"
                if hasattr(self.witness_engine, "to_cpu_calculus"):
                    self.witness_engine.to_cpu_calculus().save_npz(tmp_mw)
                    mw_kind = "MultiObserverCalculus"
                else:
                    self.witness_engine.save_npz(tmp_mw)
                    mw_kind = type(self.witness_engine).__name__
                arrays["mw_engine_bytes"] = np.frombuffer(tmp_mw.read_bytes(), dtype=np.uint8)

        dials_saved = False
        if self.dials is not None:
            with tempfile.TemporaryDirectory() as td:
                tmp_dials = Path(td) / "dials.npz"
                self.dials.save_npz(tmp_dials)
                arrays["dials_bytes"] = np.frombuffer(tmp_dials.read_bytes(), dtype=np.uint8)
                dials_saved = True

        meta = {
            "format": "statedrive.StateBus.v2",
            "k_bus": int(self.k_bus),
            "ports": port_meta,
            "mw_kind": mw_kind,
            "has_dials": dials_saved,
        }
        np.savez_compressed(p, meta_json=json.dumps(meta), **arrays)
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "StateBus":
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"]))
            k_bus = int(meta["k_bus"])
            ports: Dict[str, ModelPort] = {}
            for nm, pinfo in meta["ports"].items():
                pfx = f"port__{nm}__"
                dyn = z[pfx + "dyn_basis"].astype(np.float64)
                eb = z[pfx + "enc_bias"].astype(np.float64) if (pfx + "enc_bias") in z else np.zeros(0)
                pb = z[pfx + "poe_bias"].astype(np.float64) if (pfx + "poe_bias") in z else np.zeros(0)
                ports[nm] = ModelPort(
                    name=nm,
                    obs_dim=int(pinfo["obs_dim"]),
                    k_bus=k_bus,
                    mu=z[pfx + "mu"].astype(np.float64),
                    A=z[pfx + "A"].astype(np.float64),
                    B_priv=z[pfx + "B_priv"].astype(np.float64),
                    diag_var=z[pfx + "diag_var"].astype(np.float64),
                    wls_decoder=z[pfx + "wls_decoder"].astype(np.float64),
                    poe_filter=z[pfx + "poe_filter"].astype(np.float64),
                    poe_precision=z[pfx + "poe_precision"].astype(np.float64),
                    enc_bias=eb if len(eb) > 0 else None,
                    poe_bias=pb if len(pb) > 0 else None,
                    dyn_basis=dyn if len(dyn) > 0 else None,
                    heldout_r2=float(pinfo.get("heldout_r2", 0.0)),
                )

            mw_engine = None
            audit = None
            mw_kind = meta.get("mw_kind", "none")
            if mw_kind != "none" and "mw_engine_bytes" in z:
                with tempfile.TemporaryDirectory() as td:
                    tmp_mw = Path(td) / "mw_engine.npz"
                    tmp_mw.write_bytes(bytes(z["mw_engine_bytes"]))
                    if mw_kind in ("HarmonicMultiWitnessCalculus", "HarmonicMultiObserverCalculus"):
                        mw_engine = HarmonicMultiObserverCalculus.load_npz(tmp_mw)
                    else:
                        mw_engine = MultiObserverCalculus.load_npz(tmp_mw)
                    audit = getattr(mw_engine, "audit_", None)

            dials = None
            if meta.get("has_dials") and "dials_bytes" in z:
                with tempfile.TemporaryDirectory() as td:
                    tmp_dials = Path(td) / "dials.npz"
                    tmp_dials.write_bytes(bytes(z["dials_bytes"]))
                    dials = DialBank.load_npz(tmp_dials)

            prior_cov = z["prior_cov"].astype(np.float64)
            content_basis = z["content_basis"].astype(np.float64)

        return cls(
            k_bus=k_bus,
            prior_cov=prior_cov,
            ports=ports,
            content_basis=content_basis,
            dials=dials,
            audit=audit,
            witness_engine=mw_engine,
        )


def compress_weight_with_unbundle(
    W: np.ndarray,
    X_nonsink: np.ndarray,
    *,
    X_sink: Optional[np.ndarray] = None,
    bus: Optional[StateBus] = None,
    model_name: Optional[str] = None,
    stance_bank: Optional[StanceBank] = None,
    dial_bank: Optional[DialBank] = None,
    pinned_dirs: Optional[Sequence[np.ndarray]] = None,
    bits_priv: int = 3,
    k_pca_extra: int = 16,
    group_size: int = 128,
) -> Any:
    """Protect `statedrive` shared-bus, emotion-stance, & dial directions in `FP16` while quantizing the
    remaining private weight subspace to `INT{2,3,4}` via `unbundle.decompose_mixed_subspace`.

    Because `unbundle` folds quantization residuals along the protected subspace back into `L_keep`,
    `(W - packed.materialize()) @ u == 0` up to FP16 across all protected steering and transfer axes!
    """
    ub = _load_unbundle_pkg()
    d_in = int(np.asarray(W).shape[1])

    shared_basis: Optional[np.ndarray] = None
    if bus is not None and model_name is not None:
        shared_basis = bus.protected_basis_for_unbundle(
            model_name, stance_bank=stance_bank, dial_bank=dial_bank
        )
    else:
        cols: list[np.ndarray] = []
        if stance_bank is not None and stance_bank.dim == d_in:
            cols.append(stance_bank.unit_dirs.T)
        if dial_bank is not None and dial_bank.dim == d_in:
            cols.append(dial_bank.biorthogonal_dirs)
            cols.append(dial_bank.readout_filters)
        if cols:
            shared_basis = orthonormal_basis(np.hstack(cols), rows=False)

    pins: list[np.ndarray] = []
    if pinned_dirs:
        for pv in pinned_dirs:
            arr = np.asarray(pv, dtype=np.float32).reshape(-1)
            if len(arr) == d_in:
                pins.append(arr)

    return ub.decompose_mixed_subspace(
        W,
        X_nonsink,
        X_sink=X_sink,
        shared_in_basis=shared_basis,
        pinned_in_dirs=pins if pins else None,
        bits_priv=bits_priv,
        k_pca_extra=k_pca_extra,
        group_size=group_size,
    )


@dataclass
class ProcrustesBridge:
    """Pairwise (`M = 2`) rank-`r` orthogonal Procrustes similarity transform + gain ratio.

    Matches the empirical geometry of within-modality emotion transfer (`Pocket <-> Qwen`, `LLM_A <-> LLM_B`):
    inside the top-`r` shared anchor subspace (`r ~ 4..10`), two models are related by an orthogonal rotation
    plus a single per-layer step-norm scale factor!
    """

    src_basis: np.ndarray       # (r, D_src) orthonormal rows
    dst_basis: np.ndarray       # (r, D_dst) orthonormal rows
    rotation: np.ndarray        # (r, r) orthogonal matrix R mapping src_coords -> dst_coords
    scale_ratio: float          # median(||d_dst|| / ||d_src||)
    anchors_used: list[str]
    src_common_axis: Optional[np.ndarray] = None
    dst_common_axis: Optional[np.ndarray] = None

    @classmethod
    def fit_from_banks(
        cls,
        src_bank: StanceBank,
        dst_bank: StanceBank,
        *,
        anchors: Optional[Sequence[str]] = None,
        rank: int = 6,
        deconfound_common: bool = True,
    ) -> "ProcrustesBridge":
        sb = src_bank.without_common_axis() if deconfound_common else src_bank
        db = dst_bank.without_common_axis() if deconfound_common else dst_bank
        shared = sorted(set(sb.stances) & set(db.stances)) if anchors is None else [str(a) for a in anchors]
        if len(shared) < 3:
            raise ValueError(f"`ProcrustesBridge.fit_from_banks` requires >= 3 anchor stances, got {shared}.")

        X_unit = np.stack([sb.direction(s, normalized=True) for s in shared], axis=0)
        Y_unit = np.stack([db.direction(s, normalized=True) for s in shared], axis=0)
        ratios = [
            float(db.step_norms[db.index(s)]) / max(float(sb.step_norms[sb.index(s)]), 1e-8)
            for s in shared
        ]
        scale = float(np.median(ratios))

        r_eff = min(int(rank), len(shared) - 1 if len(shared) > 3 else len(shared), X_unit.shape[1], Y_unit.shape[1])
        u_src = orthonormal_basis(X_unit, max_rank=r_eff)
        u_dst = orthonormal_basis(Y_unit, max_rank=r_eff)
        r_use = min(len(u_src), len(u_dst))
        u_src = u_src[:r_use]
        u_dst = u_dst[:r_use]

        Z_src = X_unit @ u_src.T
        Z_dst = Y_unit @ u_dst.T
        u_p, _, vt_p = np.linalg.svd(Z_src.T @ Z_dst, full_matrices=False)
        R = u_p @ vt_p

        return cls(
            src_basis=u_src,
            dst_basis=u_dst,
            rotation=R,
            scale_ratio=scale,
            anchors_used=list(shared),
            src_common_axis=sb.common_axis if deconfound_common else None,
            dst_common_axis=db.common_axis if deconfound_common else None,
        )

    def transfer_direction(self, src_vec: np.ndarray, *, normalize: bool = False) -> np.ndarray:
        """Map a direction `(D_src,)` (including unseen emotions!) into `dst` model coordinates `(D_dst,)`."""
        v = np.asarray(src_vec, dtype=np.float64).reshape(-1)
        if self.src_common_axis is not None:
            v = project_off(v, self.src_common_axis[None, :])
        in_norm = float(np.linalg.norm(v))
        if in_norm <= 1e-12:
            return np.zeros(self.dst_basis.shape[1], dtype=np.float64)
        coords_src = (v / in_norm) @ self.src_basis.T
        coords_dst = coords_src @ self.rotation
        out_dir = unit_vec(coords_dst @ self.dst_basis)
        if normalize:
            return out_dir
        return out_dir * (in_norm * self.scale_ratio)

    @classmethod
    def leave_one_out_eval(
        cls,
        src_bank: StanceBank,
        dst_bank: StanceBank,
        *,
        rank: int = 5,
        deconfound_common: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate unseen-stance transfer by holding out 1 stance at a time from `ProcrustesBridge`."""
        sb = src_bank.without_common_axis() if deconfound_common else src_bank
        db = dst_bank.without_common_axis() if deconfound_common else dst_bank
        shared = sorted(set(sb.stances) & set(db.stances))
        if len(shared) < 4:
            raise ValueError("`leave_one_out_eval` requires at least 4 shared stances.")
        per_stance: Dict[str, float] = {}
        for held in shared:
            train_anchors = [s for s in shared if s != held]
            br = cls.fit_from_banks(sb, db, anchors=train_anchors, rank=rank, deconfound_common=False)
            pred = br.transfer_direction(sb.direction(held, normalized=True), normalize=True)
            gold = db.direction(held, normalized=True)
            per_stance[held] = float(pred @ gold)
        return {
            "mean_loo_cosine": float(np.mean(list(per_stance.values()))),
            "min_loo_cosine": float(np.min(list(per_stance.values()))),
            "per_stance_cosine": per_stance,
        }


@dataclass
class CrossModalStanceBridge:
    """Bridges unpaired modalities (e.g. Text LLM -> Speech TTS) via shared deconfounded stances.

    Reads stance activations from source states (e.g. clause-pooled LLM hidden states), applies a smooth
    neutrality confidence gate so calm declarative prose stays gentle, and synthesizes the matching
    target-modality emotion vector + coupled pace/contrast hints!
    """

    src_bank: StanceBank
    dst_bank: StanceBank
    shared_stances: list[str]
    w_bridge: np.ndarray        # (D_src, D_dst) direct ridge map across deconfounded stance prototypes
    proto_blend: float = 0.60   # blend between top-k sparse prototype lookup and continuous ridge projection

    @classmethod
    def fit(
        cls,
        src_bank: StanceBank,
        dst_bank: StanceBank,
        *,
        deconfound_common: bool = True,
        proto_blend: float = 0.60,
        reg_rel: float = 5e-2,
    ) -> "CrossModalStanceBridge":
        sb = src_bank.without_common_axis() if deconfound_common else src_bank
        db = dst_bank.without_common_axis() if deconfound_common else dst_bank
        shared = sorted(set(sb.stances) & set(db.stances))
        if len(shared) < 2:
            raise ValueError(f"`CrossModalStanceBridge` requires >= 2 shared stances, got {shared}.")

        X_proto = np.vstack(
            [np.zeros((1, sb.dim), dtype=np.float64)] + [sb.direction(s, normalized=False)[None, :] for s in shared]
        )
        Y_proto = np.vstack(
            [np.zeros((1, db.dim), dtype=np.float64)] + [db.direction(s, normalized=False)[None, :] for s in shared]
        )
        W, _, _ = ridge_regression(X_proto, Y_proto, reg_rel=reg_rel)
        if W.ndim == 1:
            W = W[:, None]
        return cls(
            src_bank=sb,
            dst_bank=db,
            shared_stances=shared,
            w_bridge=W,
            proto_blend=float(np.clip(proto_blend, 0.0, 1.0)),
        )

    def map_clause(
        self,
        src_state: np.ndarray,
        *,
        baseline: Optional[np.ndarray] = None,
        scale: float = 1.0,
        top_k: int = 3,
        protect_dst_basis: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Translate a source clause/utterance state `(D_src,)` into target emotion shift & prosody hints."""
        arr = np.asarray(src_state, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        origin = self.src_bank.neutral_mean if baseline is None else np.asarray(baseline, dtype=np.float64).reshape(-1)
        delta_src = arr - origin
        if self.src_bank.deconfounded and self.src_bank.common_axis is not None:
            delta_src = project_off(delta_src, self.src_bank.common_axis[None, :])

        weights_all = self.src_bank.read(origin + delta_src, baseline=origin, mode="ridge")
        shared_w = {s: float(weights_all[s]) for s in self.shared_stances if s in weights_all}
        pos_ranked = sorted(((s, max(0.0, w)) for s, w in shared_w.items()), key=lambda kv: kv[1], reverse=True)
        top_entries = [(s, w) for s, w in pos_ranked[: max(1, int(top_k))] if w > 1e-4]

        if not top_entries:
            dom_emo = "neutral"
            conf = 0.0
            z_proto = np.zeros(self.dst_bank.dim, dtype=np.float64)
        else:
            dom_emo, top_w = top_entries[0]
            conf = float(np.clip(top_w / 0.85, 0.0, 1.0))
            w_sum = sum(w for _, w in top_entries)
            z_proto = sum((w / max(w_sum, 1e-8)) * self.dst_bank.direction(s, normalized=False) for s, w in top_entries)

        z_ridge = delta_src @ self.w_bridge
        alpha = self.proto_blend
        z_raw = alpha * z_proto + (1.0 - alpha) * z_ridge
        z_dst = float(scale) * conf * z_raw
        if protect_dst_basis is not None and np.asarray(protect_dst_basis).size > 0:
            z_dst = project_off(z_dst, protect_dst_basis)

        pace_shift = 0.0
        contrast_shift = 0.0
        if top_entries:
            w_tot = max(sum(w for _, w in top_entries), 1e-8)
            for s, w in top_entries:
                c_g, p_g = DEFAULT_SPEECH_CONTOUR_PROFILES.get(s, (0.0, 0.0))
                contrast_shift += (w / w_tot) * c_g
                pace_shift += (w / w_tot) * p_g
            pace_shift *= float(scale) * conf
            contrast_shift *= float(scale) * conf

        return {
            "dst_delta": z_dst,
            "dominant_emotion": dom_emo,
            "confidence": round(conf, 4),
            "top_stances": {s: round(w, 4) for s, w in top_entries},
            "pace_shift": float(pace_shift),
            "contrast_shift": float(contrast_shift),
        }


@dataclass
class ModelAxisAdapter:
    """Target-model steering & readout adapter projected from a `ContrastGeometry`."""

    model_name: str
    axis_names: list[str]
    mu: np.ndarray              # (D_m,) model activation origin
    unit_dirs: np.ndarray       # (d_axes, D_m) content-protected unit axes for `compile_rms_sheet_hook`
    push_cols: np.ndarray       # (D_m, d_axes) std-calibrated push columns for `compile_steer_plan`
    read_cols: np.ndarray       # (D_m, d_axes) WLS / ridge reader columns `(h - mu) @ read_cols`
    content_basis: np.ndarray   # (r_c, D_m) invariant content subspace `c perp u` in model space

    def read(self, states: np.ndarray) -> np.ndarray:
        """Read axis coordinates `(..., d_axes)` from hidden state(s) `(D_m,)` or `(N, D_m)`."""
        arr = np.asarray(states, dtype=np.float64)
        was_1d = arr.ndim == 1
        X = ensure_finite_2d(arr, name="states")
        scores = (X - self.mu[None, :]) @ self.read_cols
        return scores[0] if was_1d else scores


@dataclass
class ContrastGeometry:
    """Universal Contrast-to-Geometry-to-Steering primitive across 1 or `M` models.

    Implements the core multi-model workflow:
      1. Feed activations captured while 1 or `M` models process contrasting emotions/styles/poses
         across paired `content_ids`.
      2. Separate invariant content `c` from contrasting axes `u`, Löwdin-orthonormalize `u`
         (`polar_orthonormalize`), and extract the orthogonal content subspace (`c perp u`).
      3. Project & reuse the shared axes on any founding or newly onboarded model (`adapter_for`,
         `onboard_model`) to steer via `compile_rms_sheet_hook` or `compile_steer_plan`.
    """

    axis_names: list[str]
    core_axes: np.ndarray               # (d_axes, K) Löwdin-orthonormal axes in shared space
    core_content_basis: np.ndarray      # (r_c, K) orthogonal content basis `c perp u`
    axis_stds: np.ndarray               # (d_axes,) natural 1-sigma scale along each axis
    core_states: np.ndarray             # (N, K) shared latent coordinates on calibration corpus
    fit_mask: np.ndarray                # (N,) boolean fit split mask
    bus: Optional[StateBus] = None
    adapters: Dict[str, ModelAxisAdapter] = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        views: Union[np.ndarray, Mapping[str, Union[np.ndarray, Observer]]],
        *,
        content_ids: Sequence[object],
        contrasts: Mapping[str, Tuple[np.ndarray, np.ndarray]],
        fit_mask: Optional[Sequence[bool]] = None,
        common_contrast: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        k_bus: int = 32,
        max_reduce_dim: int = 128,
        content_rank: int = 8,
        reg_adapter: float = 2.0,
        cuda: bool = False,
        seed: int = 0,
    ) -> "ContrastGeometry":
        """Discover shared `c perp u` contrast geometry from 1 or `M` models' layer activations."""
        if isinstance(views, np.ndarray):
            view_dict: Dict[str, np.ndarray] = {"default": ensure_finite_2d(views, name="views")}
        else:
            view_dict = {
                str(k): ensure_finite_2d(v.data if isinstance(v, Observer) else v, name=f"views[{k}]")
                for k, v in views.items()
            }
        if not view_dict:
            raise ValueError("`ContrastGeometry.fit` requires at least 1 model view.")

        first_mat = next(iter(view_dict.values()))
        n = len(first_mat)
        if len(content_ids) != n:
            raise ValueError(f"`content_ids` length {len(content_ids)} != row count {n}.")

        groups_str = [f"g_{cid}" for cid in content_ids]
        tr = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
        if len(tr) != n or int(tr.sum()) < 2:
            raise ValueError("`fit_mask` must have length `N` and at least 2 True entries.")

        bus: Optional[StateBus] = None
        if len(view_dict) >= 2:
            bus = StateBus.fit(
                view_dict,
                groups=groups_str,
                k_bus=k_bus,
                max_reduce_dim=max_reduce_dim,
                cuda=cuda,
                seed=seed,
            )
            s_core, _ = bus.encode_poe(view_dict)
        else:
            only_mat = first_mat
            mu0 = only_mat[tr].mean(axis=0, keepdims=True)
            xc = only_mat - mu0
            k_eff = min(int(k_bus), only_mat.shape[1], max(int(tr.sum()) - 1, 1))
            basis_1 = orthonormal_basis(xc[tr], max_rank=k_eff)  # (k_eff, D)
            s_core = xc @ basis_1.T

        uniq_c, inv_c = np.unique(np.asarray(groups_str, dtype=object), return_inverse=True)
        c_means = np.zeros((len(uniq_c), s_core.shape[1]), dtype=np.float64)
        for ci in range(len(uniq_c)):
            sel = tr & (inv_c == ci)
            if not np.any(sel):
                sel = inv_c == ci
            c_means[ci] = s_core[sel].mean(axis=0)
        s_centered = s_core - c_means[inv_c]

        common_dir: Optional[np.ndarray] = None
        if common_contrast is not None:
            p_cm = np.asarray(common_contrast[0], dtype=bool) & tr
            n_cm = np.asarray(common_contrast[1], dtype=bool) & tr
            if np.any(p_cm) and np.any(n_cm):
                common_dir = unit_vec(s_centered[p_cm].mean(axis=0) - s_centered[n_cm].mean(axis=0))[None, :]

        axis_names = list(contrasts.keys())
        if not axis_names:
            raise ValueError("`contrasts` must define at least 1 named `(pos_mask, neg_mask)` axis.")
        raw_axes = []
        for ax_nm in axis_names:
            pos_m = np.asarray(contrasts[ax_nm][0], dtype=bool) & tr
            neg_m = np.asarray(contrasts[ax_nm][1], dtype=bool) & tr
            if not np.any(pos_m) or not np.any(neg_m):
                raise ValueError(f"Contrast {ax_nm!r} has empty positive or negative mask on `fit_mask`.")
            diff = s_centered[pos_m].mean(axis=0) - s_centered[neg_m].mean(axis=0)
            if common_dir is not None:
                diff = project_off(diff, common_dir)
            raw_axes.append(diff)

        core_axes = polar_orthonormalize(np.stack(raw_axes, axis=0), row_wise=True)  # (d_axes, K)
        c_orth = project_off(c_means - c_means.mean(axis=0, keepdims=True), core_axes)
        max_c = max(1, min(int(content_rank), max(s_core.shape[1] - len(axis_names), 1)))
        core_c_basis = orthonormal_basis(c_orth, max_rank=max_c)

        scores_tr = s_centered[tr] @ core_axes.T
        stds = np.maximum(scores_tr.std(axis=0), 1e-6)

        geom = cls(
            axis_names=axis_names,
            core_axes=core_axes,
            core_content_basis=core_c_basis,
            axis_stds=stds,
            core_states=s_core,
            fit_mask=tr,
            bus=bus,
        )
        for m_name, h_mat in view_dict.items():
            geom.adapters[m_name] = geom._project_model_matrix(m_name, h_mat, inv_c=inv_c, reg=reg_adapter)
        return geom

    def _project_model_matrix(
        self,
        model_name: str,
        h_mat: np.ndarray,
        *,
        inv_c: Optional[np.ndarray] = None,
        reg: float = 2.0,
    ) -> ModelAxisAdapter:
        H = ensure_finite_2d(h_mat, name=f"H[{model_name}]")
        tr = self.fit_mask
        c_f = self.core_states[tr] - self.core_states[tr].mean(axis=0, keepdims=True)
        mu_m = H[tr].mean(axis=0)
        y_f = H[tr] - mu_m[None, :]
        k_dim = c_f.shape[1]
        a_map = np.linalg.solve(c_f.T @ c_f + float(reg) * np.eye(k_dim), c_f.T @ y_f)  # (K, D_m)

        m_c_basis = orthonormal_basis(self.core_content_basis @ a_map, max_rank=max(1, len(self.core_content_basis)))
        dirs_raw = self.core_axes @ a_map
        if len(m_c_basis) > 0:
            dirs_orth = project_off(dirs_raw, m_c_basis)
        else:
            dirs_orth = dirs_raw
        unit_dirs = dirs_orth / np.maximum(np.linalg.norm(dirs_orth, axis=1, keepdims=True), 1e-8)

        if inv_c is not None:
            inv_tr = inv_c[tr]
            H_tr = H[tr]
            S_tr = self.core_states[tr]
            n_g = int(inv_c.max()) + 1
            h_gm = np.stack(
                [H_tr[inv_tr == gi].mean(axis=0) if np.any(inv_tr == gi) else mu_m for gi in range(n_g)],
                axis=0,
            )
            s_mean_tr = S_tr.mean(axis=0)
            s_gm = np.stack(
                [S_tr[inv_tr == gi].mean(axis=0) if np.any(inv_tr == gi) else s_mean_tr for gi in range(n_g)],
                axis=0,
            )
            h_cent = H_tr - h_gm[inv_tr]
            sc_unit = ((S_tr - s_gm[inv_tr]) @ self.core_axes.T) / self.axis_stds[None, :]
            push_cols = (h_cent.T @ sc_unit) / max(len(sc_unit), 1)
        else:
            push_cols = (dirs_orth * self.axis_stds[:, None]).T

        if self.bus is not None and model_name in self.bus.ports:
            port = self.bus.ports[model_name]
            read_cols = port.wls_decoder.T @ (self.core_axes.T / self.axis_stds[None, :])
            mu_out = port.mu.copy()
        else:
            w_read, _, _ = ridge_regression(y_f, (c_f @ self.core_axes.T) / self.axis_stds[None, :], reg_rel=1e-2)
            if w_read.ndim == 1:
                w_read = w_read[:, None]
            read_cols = w_read
            mu_out = mu_m

        return ModelAxisAdapter(
            model_name=str(model_name),
            axis_names=list(self.axis_names),
            mu=mu_out,
            unit_dirs=unit_dirs,
            push_cols=push_cols,
            read_cols=read_cols,
            content_basis=m_c_basis,
        )

    def adapter_for(self, model_name: str = "default") -> ModelAxisAdapter:
        """Return the fitted `ModelAxisAdapter` for `model_name`."""
        if model_name not in self.adapters:
            raise KeyError(f"Unknown model {model_name!r}; available={list(self.adapters)}.")
        return self.adapters[model_name]

    def onboard_model(
        self,
        model_name: str,
        states: np.ndarray,
        *,
        reg: float = 2.0,
    ) -> ModelAxisAdapter:
        """Project & reuse the already-discovered contrast geometry onto a newly observed model `M + 1`."""
        H = ensure_finite_2d(states, name=f"states[{model_name}]")
        if len(H) != len(self.core_states):
            raise ValueError(f"Expected {len(self.core_states)} aligned rows for onboarding, got {len(H)}.")
        if self.bus is not None:
            self.bus.onboard(model_name, H, s_reference=self.core_states, fit_mask=self.fit_mask)
        adapter = self._project_model_matrix(model_name, H, reg=reg)
        self.adapters[model_name] = adapter
        return adapter

