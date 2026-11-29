"""Multi-Observer Calibration Bundle (`MultiObserverBundle`) & GPU-Native Snapshot Algebra.

Strictly composes `multiobserver` and `statedrive` with zero heuristics, zero `%`-depth rules,
and zero re-implemented linear algebra:
  1. `multiobserver.scrub_observer_sinks` scrubs constant `<bos>` / position norm sinks strictly on train states.
  2. `select_observer_layers` selects `M` maximally non-redundant observer layers via greedy Gram-Schmidt
     orthogonalization on centered normalized layer-relational Gram operators `{G_l}`, weighted by
     cross-layer mutual signal, and audits identifiability via `multiobserver.audit_observers`.
  3. `_cross_observer_basis` compresses `(N, D)` layer states into `(N, d_obs)` observer coordinates
     strictly from cross-observer partner covariances `sum_{b != m} Sigma_{mb} Sigma_{bm}` + orthogonal
     residual probes (zero single-view PCA).
  4. `multiobserver.MinimalCoreAlgebra` fits closed-form `Psi_m`, corrective glasses `L_m`, precision-weighted
     latent fusion `hat_s_O`, and the exact Woodbury decomposition `Delta^2 = regime_sq + conflict_sq`.
  5. `statedrive.EpistemicReaderBank` + `classify_epistemic_state` and `statedrive.DialBank` (`W^T D_bio = I_M`)
     provide calibrated epistemic and multi-attribute readouts, compiled onto GPU tensors (`GpuObserverReader`)
     so live decode steps run with zero `.cpu().numpy()` syncs inside forward hooks.
  6. `statedrive.build_layer_stats` (`dynamics_nullspace` + `SubspaceOT`) + `statedrive.select_llm_layers_for_axis`
     (`fit_jacobian_weights` autograd VJP pullback) + `statedrive.SteerPlan` (`NormRegime.SINK_AWARE_SPHERICAL`,
     `ortho_mode='auto'`) provide measured, norm-preserving multi-axis steering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

for _pkg_name in ("multiobserver", "statedrive"):
    try:
        __import__(_pkg_name)
    except ImportError:  # pragma: no cover
        _sib = Path(__file__).resolve().parents[2] / _pkg_name
        if _sib.is_dir() and str(_sib) not in sys.path:
            sys.path.insert(0, str(_sib))

from multiobserver import (  # noqa: E402
    AuditReport,
    ManifoldGuard,
    MinimalCoreAlgebra,
    Observer,
    SinkScrubber,
    audit_observers,
    orthonormal_basis,
    project_off,
    scrub_observer_sinks,
    split_groups,
)
from statedrive import (  # noqa: E402
    AxisSpec,
    CalibratedScale,
    DialBank,
    EpistemicReaderBank,
    FeedbackRegime,
    LayerStats,
    NormRegime,
    PinSpec,
    SinkProfile,
    SteerPlan,
    SubspaceOT,
    build_layer_stats,
    classify_epistemic_state,
    compile_steer_plan,
    fit_calibrated_scale,
    select_llm_layers_for_axis,
)

from .directions import DirectionBank  # noqa: E402


def _mad_center_scale(values: np.ndarray) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    sd = float(np.std(arr))
    return med, max(mad, sd, 1e-6)


def _cross_observer_basis(
    train_clean: Mapping[str, np.ndarray],
    *,
    d_shared: int = 16,
    d_conflict: int = 8,
    seed: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Build orthonormal `(D_m, d_obs)` projection `V_obs[m]` strictly from cross-observer covariances
    (`sum_{b != m} Sigma_{mb} Sigma_{bm}`, zero single-view PCA) plus orthogonal residual probes in `ker(V_shared)`
    so `MinimalCoreAlgebra.fuse` retains observer-private degrees of freedom for `conflict_sq`.
    """
    names = list(train_clean.keys())
    means = {m: np.mean(train_clean[m], axis=0) for m in names}
    centered = {m: np.asarray(train_clean[m], dtype=np.float64) - means[m][None, :] for m in names}
    n_tr = len(centered[names[0]])

    grams: Dict[str, np.ndarray] = {}
    for m in names:
        Xm = centered[m]
        frob2 = max(float(np.sum(Xm * Xm)), 1e-12)
        grams[m] = (Xm @ Xm.T) / frob2

    rng = np.random.default_rng(int(seed))
    V_obs: Dict[str, np.ndarray] = {}
    max_total = max(6, min(int(d_shared + d_conflict), max(n_tr // 3, 6)))

    for m in names:
        Xm = centered[m]
        Dm = Xm.shape[1]
        d_tot = min(max_total, Dm)
        d_sh = min(int(d_shared), max(4, (2 * d_tot) // 3), d_tot)
        d_cf = max(0, min(int(d_conflict), d_tot - d_sh))

        G_partners = sum(grams[b] for b in names if b != m)
        Y_cross = G_partners @ Xm
        q_sh_rows = orthonormal_basis(Y_cross, rows=True, tol=1e-9)[:d_sh]

        if d_cf > 0 and q_sh_rows.shape[0] < Dm:
            X_perp = project_off(Xm, q_sh_rows, assume_orthonormal=True)
            rad = rng.choice(np.array([-1.0, 1.0]), size=(d_cf + 4, n_tr))
            probes = project_off(rad @ X_perp, q_sh_rows, assume_orthonormal=True)
            q_cf_rows = orthonormal_basis(probes, rows=True, tol=1e-9)[:d_cf]
            rows = np.vstack([q_sh_rows, q_cf_rows]) if q_cf_rows.shape[0] > 0 else q_sh_rows
        else:
            rows = q_sh_rows

        V_obs[m] = np.ascontiguousarray(rows.T, dtype=np.float64)
    return means, V_obs


def select_observer_layers(
    layer_states: Mapping[int, np.ndarray],
    *,
    n_observers: int = 4,
    groups: Optional[Sequence[object]] = None,
    device: Optional[Any] = None,
) -> Tuple[List[int], AuditReport]:
    """Select `n_observers >= 3` maximally non-redundant observer layers purely from intrinsic
    relational Gram diversity (pivoted Gram-Schmidt on centered normalized sample-Gram operators,
    weighted by cross-layer mutual alignment — zero `%`-depth constants).
    """
    avail = sorted(int(k) for k in layer_states.keys())
    if len(avail) < 3:
        raise ValueError(f"Multi-observer calibration requires >= 3 candidate layers; got {avail}.")
    m_req = max(3, min(int(n_observers), len(avail)))

    if len(avail) == m_req:
        chosen = list(avail)
    else:
        clean_map, _ = scrub_observer_sinks(
            {lyr: np.asarray(layer_states[lyr], dtype=np.float64) for lyr in avail},
            device=device,
        )
        gram_vecs: Dict[int, np.ndarray] = {}
        for lyr in avail:
            Xl = clean_map[lyr] - clean_map[lyr].mean(axis=0, keepdims=True)
            Gl = Xl @ Xl.T
            Gl = Gl - Gl.mean()
            nrm = max(float(np.linalg.norm(Gl)), 1e-12)
            gram_vecs[lyr] = (Gl / nrm).reshape(-1)

        # Weight each layer's unit relational geometry by its mean cosine alignment with partner layers
        # so collapsed boundary layers with zero shared structure do not dominate diversity selection.
        mat = np.stack([gram_vecs[lyr] for lyr in avail], axis=0)  # (L, N^2)
        sim = np.maximum(0.0, mat @ mat.T)
        np.fill_diagonal(sim, 0.0)
        mutual = sim.sum(axis=1) / max(len(avail) - 1, 1)
        residuals = mat * mutual[:, None]

        picked_idx: List[int] = []
        for _ in range(m_req):
            norms2 = np.sum(residuals * residuals, axis=1)
            for idx_done in picked_idx:
                norms2[idx_done] = -1.0
            best_i = int(np.argmax(norms2))
            picked_idx.append(best_i)
            u = residuals[best_i]
            un = float(np.linalg.norm(u))
            if un > 1e-12:
                u_hat = u / un
                residuals = residuals - np.outer(residuals @ u_hat, u_hat)

        chosen = sorted(avail[i] for i in picked_idx)

    clean_tr, _ = scrub_observer_sinks(
        {f"L{lyr}": np.asarray(layer_states[lyr], dtype=np.float64) for lyr in chosen},
        device=device,
    )
    _, V_sub = _cross_observer_basis(clean_tr)
    w_dict = {
        nm: Observer((clean_tr[nm] - clean_tr[nm].mean(axis=0, keepdims=True)) @ V_sub[nm], "embed")
        for nm in clean_tr
    }
    report = audit_observers(w_dict, groups=groups, device=device)
    return chosen, report


@dataclass
class ObserverSnapshot:
    """Internal LLM multi-observer reading produced by `MultiObserverBundle`."""

    state: np.ndarray                     # (K,) precision-weighted fused multi-observer state hat_s_O
    regime_sq: float                      # Woodbury shared-state regime quadratic form
    conflict_sq: float                    # Woodbury cross-observer conflict quadratic form (`ker(A_out)`)
    regime_z: float                       # standardized shared-state regime score
    conflict_z: float                     # standardized cross-observer conflict score
    mahalanobis_ratio: float              # ManifoldGuard distance / support radius (`<= 1.0` inside support)
    dials: Dict[str, float]               # DialBank coordinates on hat_s_O
    epistemic: Dict[str, float]           # EpistemicReaderBank & fused confabulation scales
    verdict: Dict[str, Any]               # `statedrive.classify_epistemic_state` output
    observed_layers: Tuple[int, ...]
    directions: Dict[str, float] = field(default_factory=dict)
    direction_off_manifold: Dict[str, float] = field(default_factory=dict)
    direction_masking: Dict[str, float] = field(default_factory=dict)

    @property
    def uncertain_claim(self) -> bool:
        return str(self.verdict.get("code", "known")) != "known"

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "regime_z": round(float(self.regime_z), 3),
            "conflict_z": round(float(self.conflict_z), 3),
            "mahalanobis_ratio": round(float(self.mahalanobis_ratio), 3),
            "dials": {k: round(float(v), 3) for k, v in self.dials.items()},
            "epistemic": {k: round(float(v), 3) for k, v in self.epistemic.items()},
            "verdict": self.verdict.get("code", "known"),
            "observed_layers": list(self.observed_layers),
            "directions": {k: round(float(v), 3) for k, v in self.directions.items()},
        }
        if self.direction_off_manifold:
            out["direction_off_manifold"] = {k: round(float(v), 3) for k, v in self.direction_off_manifold.items()}
        if self.direction_masking:
            out["direction_masking"] = {k: round(float(v), 3) for k, v in self.direction_masking.items()}
        return out


class GpuObserverReader:
    """Device-resident batched GPU mirror of `MultiObserverBundle.read_states`.

    Executes `SinkScrubber` projection, `V_obs` compression, `MinimalCoreAlgebra.fuse` (`s_hat`,
    `regime_sq`, `conflict_sq`), `ManifoldGuard.mahalanobis`, and `EpistemicReaderBank` layer
    projections entirely on `device` (`torch.float64` inside `torch.inference_mode()`), transferring
    only the compact `(T_step, <= 18)` summary matrix to host once per verify step — zero `.cpu()`
    syncs inside model forward hooks.
    """

    def __init__(self, bundle: "MultiObserverBundle", device: Any) -> None:
        import torch

        self.bundle = bundle
        self.device = torch.device(device)
        dt = torch.float64

        # Pre-compose `(I - Q_sink^T Q_sink) @ V_obs[m]` and centering bias `-obs_mean @ V_obs - core_mu`
        self._obs_layers: Tuple[int, ...] = tuple(bundle.observer_layers)
        self._W_in: List[Any] = []
        self._b_in: List[Any] = []
        self._A: List[Any] = []
        self._Psi_inv: List[Any] = []
        self._AtPinv_T: List[Any] = []

        F_O = np.zeros((bundle.core.k_, bundle.core.k_), dtype=np.float64)
        for l_idx, nm in zip(bundle.observer_layers, bundle.observer_names):
            _ = l_idx
            sc = bundle.scrubbers[nm]
            V_m = np.asarray(bundle.V_obs[nm], dtype=np.float64)
            if sc.sink_basis_ is not None and sc.n_sinks_ > 0:
                Q_s = np.asarray(sc.sink_basis_, dtype=np.float64)
                W_m = V_m - Q_s.T @ (Q_s @ V_m)
            else:
                W_m = V_m
            b_m = -(np.asarray(bundle.obs_means[nm], dtype=np.float64) @ V_m) - np.asarray(
                bundle.core.mu_[nm], dtype=np.float64
            )
            A_m = np.asarray(bundle.core.A_[nm], dtype=np.float64)
            Pinv_m = np.asarray(bundle.core.Psi_inv_[nm], dtype=np.float64)
            AtPinv_m = A_m.T @ Pinv_m
            F_O = F_O + AtPinv_m @ A_m

            self._W_in.append(torch.as_tensor(W_m, dtype=dt, device=self.device))
            self._b_in.append(torch.as_tensor(b_m, dtype=dt, device=self.device))
            self._A.append(torch.as_tensor(A_m, dtype=dt, device=self.device))
            self._Psi_inv.append(torch.as_tensor(Pinv_m, dtype=dt, device=self.device))
            self._AtPinv_T.append(torch.as_tensor(AtPinv_m.T, dtype=dt, device=self.device))

        # Obtain `posterior_cov` directly from `bundle.core.fuse` (zero duplicated fusion algebra)
        zero_obs = {nm: np.zeros((1, bundle.core.dims_[nm]), dtype=np.float64) for nm in bundle.observer_names}
        cov_O_np = np.asarray(bundle.core.fuse(zero_obs).posterior_cov, dtype=np.float64)
        F_sym = 0.5 * (F_O + F_O.T)
        F_pinv_np = np.linalg.pinv(F_sym, rcond=1e-12)
        reg_mat_np = 0.5 * ((F_sym - F_sym @ cov_O_np @ F_sym) + (F_sym - F_sym @ cov_O_np @ F_sym).T)

        self._cov_O_T = torch.as_tensor(cov_O_np.T, dtype=dt, device=self.device)
        self._F_pinv_T = torch.as_tensor(F_pinv_np.T, dtype=dt, device=self.device)
        self._regime_mat = torch.as_tensor(reg_mat_np, dtype=dt, device=self.device)

        self._guard_mean = torch.as_tensor(bundle.latent_guard.mean_, dtype=dt, device=self.device)
        self._guard_prec = torch.as_tensor(bundle.latent_guard.prec_, dtype=dt, device=self.device)
        self._guard_radius = max(float(bundle.latent_guard.radius_), 1e-6)

        # Pre-compose sink-scrubbed `EpistemicReaderBank` layer linear probes `(layer, key, w_eff, lo, inv_span)`
        self._epist_specs: List[Tuple[int, str, Any, float, float]] = []
        la = int(bundle.epistemic_bank.A)
        lb = int(bundle.epistemic_bank.B)
        for l_ep, keys in ((la, ("reply", "reply_orth", "wrong")), (lb, ("decline",))):
            nm_ep = f"L{l_ep}"
            if nm_ep not in bundle.scrubbers:
                continue
            sc_ep = bundle.scrubbers[nm_ep]
            Q_ep = np.asarray(sc_ep.sink_basis_, dtype=np.float64) if (sc_ep.sink_basis_ is not None and sc_ep.n_sinks_ > 0) else None
            for k in keys:
                if k not in bundle.epistemic_bank.scales:
                    continue
                cal = bundle.epistemic_bank.scales[k]
                d_vec = np.asarray(cal.direction, dtype=np.float64)
                w_eff = (d_vec - Q_ep.T @ (Q_ep @ d_vec)) if Q_ep is not None else d_vec
                span = float(cal.hi - cal.lo)
                inv_span = 1.0 / (span if abs(span) >= 1e-12 else 1e-12)
                self._epist_specs.append(
                    (l_ep, k, torch.as_tensor(w_eff, dtype=dt, device=self.device), float(cal.lo), inv_span)
                )

        # Pre-compose curved/helical `DirectionBank` Stiefel charts into 1 `(D, K_tot_l)` GPU GEMM per layer
        self._dir_layers: Tuple[int, ...] = ()
        self._dir_W: List[Any] = []
        self._dir_b: List[Any] = []
        self._dir_col_widths: List[int] = []
        if bundle.direction_bank is not None and bundle.direction_bank.loci:
            dir_ls, dir_ops, _ = bundle.direction_bank.compile_layer_operators()
            self._dir_layers = dir_ls
            for l_d in dir_ls:
                W_d, b_d = dir_ops[l_d]
                self._dir_W.append(torch.as_tensor(W_d, dtype=dt, device=self.device))
                self._dir_b.append(torch.as_tensor(b_d, dtype=dt, device=self.device))
                self._dir_col_widths.append(int(W_d.shape[1]))
        self._all_read_layers: Tuple[int, ...] = tuple(sorted(set(self._obs_layers) | set(self._dir_layers)))

    def read_batch(self, layer_tensors: Mapping[int, Any]) -> List[ObserverSnapshot]:
        """Fuse `(T_step, D)` GPU hidden states across all `M` observer layers & `DirectionBank` charts."""
        import torch

        if not all(l_idx in layer_tensors for l_idx in self._obs_layers):
            np_map = {
                int(k): (v.detach().float().cpu().numpy() if hasattr(v, "detach") else np.asarray(v))
                for k, v in layer_tensors.items()
            }
            first_v = next(iter(np_map.values()))
            t_len = 1 if first_v.ndim == 1 else int(first_v.shape[0])
            return [
                self.bundle.read_states({k: (v if v.ndim == 1 else v[t_i]) for k, v in np_map.items()})
                for t_i in range(t_len)
            ]

        with torch.inference_mode():
            H64 = {
                l_idx: (
                    layer_tensors[l_idx].unsqueeze(0)
                    if layer_tensors[l_idx].dim() == 1
                    else layer_tensors[l_idx]
                ).to(device=self.device, dtype=torch.float64)
                for l_idx in self._all_read_layers
                if l_idx in layer_tensors
            }
            n_rows = int(H64[self._obs_layers[0]].shape[0])
            k_dim = int(self.bundle.core.k_)
            rhs = torch.zeros((n_rows, k_dim), dtype=torch.float64, device=self.device)
            Xc_list: List[Any] = []

            for i, l_idx in enumerate(self._obs_layers):
                Xc_m = H64[l_idx] @ self._W_in[i] + self._b_in[i].unsqueeze(0)
                rhs = rhs + Xc_m @ self._AtPinv_T[i]
                Xc_list.append(Xc_m)

            s_hat = rhs @ self._cov_O_T
            s_tilde = rhs @ self._F_pinv_T
            reg_sq = torch.clamp(((s_tilde @ self._regime_mat) * s_tilde).sum(dim=-1), min=0.0)

            con_sq = torch.zeros(n_rows, dtype=torch.float64, device=self.device)
            for i, Xc_m in enumerate(Xc_list):
                r_m = Xc_m - s_tilde @ self._A[i].T
                con_sq = con_sq + ((r_m @ self._Psi_inv[i]) * r_m).sum(dim=-1)
            con_sq = torch.clamp(con_sq, min=0.0)

            ds_g = s_hat - self._guard_mean.unsqueeze(0)
            m_dist = torch.sqrt(torch.clamp(((ds_g @ self._guard_prec) * ds_g).sum(dim=-1), min=0.0))

            cols = [s_hat, reg_sq.unsqueeze(-1), con_sq.unsqueeze(-1), m_dist.unsqueeze(-1)]
            for l_ep, _k, w_eff, lo, inv_span in self._epist_specs:
                sc_val = (H64[l_ep] @ w_eff - lo) * inv_span
                cols.append(sc_val.unsqueeze(-1))

            present_dir_specs: List[Tuple[int, int]] = []
            for d_i, l_d in enumerate(self._dir_layers):
                if l_d in H64:
                    z_d = H64[l_d] @ self._dir_W[d_i] + self._dir_b[d_i].unsqueeze(0)
                    cols.append(z_d)
                    present_dir_specs.append((l_d, self._dir_col_widths[d_i]))

            packed_cpu = torch.cat(cols, dim=-1).cpu().numpy()

        dir_offset = k_dim + 3 + len(self._epist_specs)
        decoded_dirs: Optional[List[Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]]] = None
        if present_dir_specs and self.bundle.direction_bank is not None:
            proj_by_l: Dict[int, np.ndarray] = {}
            cur_c = dir_offset
            for l_d, width_d in present_dir_specs:
                proj_by_l[l_d] = packed_cpu[:, cur_c : cur_c + width_d]
                cur_c += width_d
            decoded_dirs = self.bundle.direction_bank.decode_projected_batch(proj_by_l, n_rows=n_rows)

        snaps: List[ObserverSnapshot] = []
        bnd = self.bundle
        for r_i in range(n_rows):
            row = packed_cpu[r_i]
            s_i = row[:k_dim].copy()
            rsq = float(row[k_dim])
            csq = float(row[k_dim + 1])
            md = float(row[k_dim + 2])
            epist_out = {
                k_ep: float(row[k_dim + 3 + e_idx])
                for e_idx, (_l_ep, k_ep, _w, _lo, _ispan) in enumerate(self._epist_specs)
            }
            d_out, off_out, msk_out = decoded_dirs[r_i] if decoded_dirs is not None else ({}, {}, {})
            snaps.append(
                bnd._build_snapshot(
                    s_hat=s_i,
                    reg_sq=rsq,
                    con_sq=csq,
                    m_dist=md,
                    epist_out=epist_out,
                    observed_layers=self._obs_layers,
                    directions=d_out,
                    direction_off_manifold=off_out,
                    direction_masking=msk_out,
                )
            )
        return snaps


@dataclass
class MultiObserverBundle:
    """Pickle-free Multi-Observer reading & steering bundle backed by `multiobserver` and `statedrive`."""

    model_name: str
    hidden_size: int
    num_layers: int
    observer_layers: Tuple[int, ...]
    observer_names: Tuple[str, ...]
    scrubbers: Dict[str, SinkScrubber]
    obs_means: Dict[str, np.ndarray]
    V_obs: Dict[str, np.ndarray]
    core: MinimalCoreAlgebra
    latent_guard: ManifoldGuard
    latent_dials: Optional[DialBank]
    epistemic_bank: EpistemicReaderBank
    confab_scale: Optional[CalibratedScale]
    steer_layers_by_dial: Dict[str, Tuple[int, ...]]
    steer_weights_by_dial: Dict[str, Dict[int, float]]
    axis_stats: Dict[str, Dict[int, LayerStats]]
    layer_dials: Dict[int, DialBank]
    regime_center: float = 0.0
    regime_scale: float = 1.0
    conflict_center: float = 0.0
    conflict_scale: float = 1.0
    audit_summary: Dict[str, Any] = field(default_factory=dict)
    direction_bank: Optional[DirectionBank] = None
    _gpu_readers: Dict[str, GpuObserverReader] = field(default_factory=dict, init=False, repr=False)

    @property
    def required_read_layers(self) -> Tuple[int, ...]:
        """Union of `observer_layers` and any `DirectionBank` active chart layers."""
        extra = set(self.direction_bank.active_layers) if self.direction_bank is not None else set()
        return tuple(sorted(set(self.observer_layers) | extra))

    def with_directions(self, direction_bank: DirectionBank) -> "MultiObserverBundle":
        """Attach or merge a calibrated `DirectionBank` onto this bundle, clearing cached GPU readers."""
        from dataclasses import replace

        merged = self.direction_bank.merge(direction_bank) if self.direction_bank is not None else direction_bank
        return replace(self, direction_bank=merged)

    def compile_gpu_reader(self, device: Any) -> GpuObserverReader:
        """Return a cached `GpuObserverReader` resident on `device`."""
        key = str(device)
        reader = self._gpu_readers.get(key)
        if reader is None:
            reader = GpuObserverReader(self, device)
            self._gpu_readers[key] = reader
        return reader

    def algebraic_identities(self) -> Dict[str, float]:
        """Return max-norm residuals for `L_anchor A_anchor = I_K` and `W^T D_bio = I_M`."""
        anc = self.core.anchor_
        glass_err = (
            float(np.max(np.abs(self.core.glasses_[anc] @ self.core.A_[anc] - np.eye(self.core.k_))))
            if anc in self.core.glasses_
            else 0.0
        )
        bio_errs = [
            float(np.max(np.abs(db.readout_filters.T @ db.biorthogonal_dirs - np.eye(len(db.names)))))
            for db in self.layer_dials.values()
        ]
        return {
            "glasses_error": glass_err,
            "biorthogonal_error": max(bio_errs) if bio_errs else 0.0,
        }

    def _build_snapshot(
        self,
        *,
        s_hat: np.ndarray,
        reg_sq: float,
        con_sq: float,
        m_dist: float,
        epist_out: Dict[str, float],
        observed_layers: Sequence[int],
        q_peak: Optional[float] = None,
        directions: Optional[Mapping[str, float]] = None,
        direction_off_manifold: Optional[Mapping[str, float]] = None,
        direction_masking: Optional[Mapping[str, float]] = None,
    ) -> ObserverSnapshot:
        reg_z = (reg_sq - self.regime_center) / self.regime_scale
        con_z = (con_sq - self.conflict_center) / self.conflict_scale
        m_ratio = m_dist / max(float(self.latent_guard.radius_), 1e-6)

        dials_out: Dict[str, float] = {}
        if self.latent_dials is not None:
            dials_out = {k: float(v) for k, v in self.latent_dials.read(s_hat, unit="sd").items()}

        epist = dict(epist_out)
        if self.confab_scale is not None:
            epist["confabulation"] = float(self.confab_scale(s_hat))

        reply_u = float(epist.get("reply_orth", epist.get("reply", 0.0)))
        before_u = float(epist.get("before", reply_u))
        verdict = classify_epistemic_state(
            q_peak=float(q_peak if q_peak is not None else before_u),
            before=before_u,
            decline=float(epist.get("decline", 0.0)),
            wrong=float(epist.get("confabulation", reply_u)),
        )
        return ObserverSnapshot(
            state=s_hat,
            regime_sq=reg_sq,
            conflict_sq=con_sq,
            regime_z=reg_z,
            conflict_z=con_z,
            mahalanobis_ratio=m_ratio,
            dials=dials_out,
            epistemic=epist,
            verdict=verdict,
            observed_layers=tuple(observed_layers),
            directions={k: float(v) for k, v in (directions or {}).items()},
            direction_off_manifold={k: float(v) for k, v in (direction_off_manifold or {}).items()},
            direction_masking={k: float(v) for k, v in (direction_masking or {}).items()},
        )

    @classmethod
    def fit(
        cls,
        layer_states: Mapping[int, np.ndarray],
        *,
        trajectories: Optional[Mapping[int, Sequence[np.ndarray]]] = None,
        prompt_states: Optional[Mapping[int, np.ndarray]] = None,
        question_states: Optional[Mapping[int, np.ndarray]] = None,
        question_trajectories: Optional[Mapping[int, Sequence[np.ndarray]]] = None,
        model_or_runner: Any = None,
        vjp_pairs_by_dial: Optional[Mapping[str, Sequence[Tuple[str, str]]]] = None,
        model_name: str = "model",
        num_layers: Optional[int] = None,
        observer_layers: Optional[Sequence[int]] = None,
        k_shared: int = 12,
        d_shared: int = 16,
        d_conflict: int = 8,
        groups: Optional[Sequence[object]] = None,
        relations: Optional[Sequence[object]] = None,
        attributes: Optional[Mapping[str, Sequence[float]]] = None,
        unfamiliarity_labels: Optional[Sequence[float]] = None,
        confabulation_labels: Optional[Sequence[float]] = None,
        decline_labels: Optional[Sequence[float]] = None,
        wrong_labels: Optional[Sequence[float]] = None,
        device: Optional[Any] = None,
        seed: int = 0,
    ) -> "MultiObserverBundle":
        """Fit a `MultiObserverBundle` using `multiobserver` and `statedrive` primitives."""
        all_layers_sorted = sorted(int(k) for k in layer_states.keys())
        n_samples, d_hid = np.asarray(layer_states[all_layers_sorted[0]]).shape
        n_tot_layers = int(num_layers) if num_layers is not None else (max(all_layers_sorted) + 1)

        mo_dev = device
        if mo_dev is None and model_or_runner is not None and hasattr(model_or_runner, "dev"):
            if str(model_or_runner.dev).startswith("cuda"):
                mo_dev = model_or_runner.dev

        if observer_layers is not None:
            obs_ls = [int(lyr) for lyr in observer_layers]
            audit_rep = None
        else:
            obs_ls, audit_rep = select_observer_layers(layer_states, n_observers=4, groups=groups, device=mo_dev)

        obs_names = tuple(f"L{lyr}" for lyr in obs_ls)
        if groups is not None and len(set(groups)) >= 4:
            tr_mask, te_mask = split_groups(groups, test_frac=0.25, seed=seed)
        else:
            rng = np.random.default_rng(int(seed))
            perm = rng.permutation(n_samples)
            cut = max(8, int(round(0.75 * n_samples)))
            tr_mask = np.zeros(n_samples, dtype=bool)
            tr_mask[perm[: min(cut, n_samples - 2)]] = True
            te_mask = ~tr_mask

        raw_tr = {f"L{lyr}": np.asarray(layer_states[lyr], dtype=np.float64)[tr_mask] for lyr in obs_ls}
        raw_all = {f"L{lyr}": np.asarray(layer_states[lyr], dtype=np.float64) for lyr in obs_ls}
        clean_tr, clean_all, scrubbers = scrub_observer_sinks(raw_tr, raw_all, max_sinks=2, device=mo_dev)

        obs_means, V_obs = _cross_observer_basis(clean_tr, d_shared=d_shared, d_conflict=d_conflict, seed=seed)
        z_tr = {nm: (clean_tr[nm] - obs_means[nm][None, :]) @ V_obs[nm] for nm in obs_names}
        z_all = {nm: (clean_all[nm] - obs_means[nm][None, :]) @ V_obs[nm] for nm in obs_names}

        d_obs_min = min(v.shape[1] for v in V_obs.values())
        k_eff = max(4, min(int(k_shared), d_obs_min - 4, max(4, int(tr_mask.sum()) // 5)))
        core = MinimalCoreAlgebra(k=k_eff, psi_floor=1e-2, device=mo_dev).fit(z_tr)

        fused_all = core.fuse(z_all)
        fused_cal = core.fuse({nm: z_all[nm][te_mask] for nm in obs_names}) if int(te_mask.sum()) >= 4 else fused_all
        reg_c, reg_s = _mad_center_scale(fused_cal.regime_sq)
        con_c, con_s = _mad_center_scale(fused_cal.conflict_sq)
        # When per-token `trajectories` are provided, calibrate `regime_z` / `conflict_z` against single-token
        # step variance so streaming `GpuObserverReader` does not inflate z-scores by `sqrt(T_traj)`!
        if trajectories is not None and all(lyr in trajectories and len(trajectories[lyr]) > 0 for lyr in obs_ls):
            tok_cal_idx = np.flatnonzero(te_mask) if int(te_mask.sum()) >= 4 else np.arange(n_samples)
            min_lens = [
                min(len(trajectories[lyr][int(i)]) for lyr in obs_ls)
                for i in tok_cal_idx
            ]
            if any(ln > 0 for ln in min_lens):
                z_tok: Dict[str, np.ndarray] = {}
                for lyr, nm in zip(obs_ls, obs_names):
                    rows_t = np.concatenate(
                        [
                            np.asarray(trajectories[lyr][int(i)], dtype=np.float64)[: min_lens[k_i]]
                            for k_i, i in enumerate(tok_cal_idx)
                            if min_lens[k_i] > 0
                        ],
                        axis=0,
                    )
                    rows_clean = scrubbers[nm].transform(rows_t)
                    z_tok[nm] = (rows_clean - obs_means[nm][None, :]) @ V_obs[nm]
                fused_tok = core.fuse(z_tok)
                tok_rc, tok_rs = _mad_center_scale(fused_tok.regime_sq)
                tok_cc, tok_cs = _mad_center_scale(fused_tok.conflict_sq)
                if tok_rs > reg_s:
                    reg_c, reg_s = tok_rc, tok_rs
                if tok_cs > con_s:
                    con_c, con_s = tok_cc, tok_cs

        in_dist_mask = np.ones(n_samples, dtype=bool)
        if unfamiliarity_labels is not None:
            uf = np.asarray(unfamiliarity_labels, dtype=np.float64)
            known_m = np.isfinite(uf) & (uf <= 0.15)
            if int(known_m.sum()) >= 8:
                in_dist_mask &= known_m
        s_guard_train = fused_all.state[in_dist_mask] if int(in_dist_mask.sum()) >= 8 else fused_all.state[tr_mask]
        latent_guard = ManifoldGuard(quantile=0.98, device=mo_dev).fit(s_guard_train)

        # Fit Two-Depth `EpistemicReaderBank` (`statedrive.fit_calibrated_scale`)
        rec_layer = obs_ls[len(obs_ls) // 2 - 1] if len(obs_ls) >= 4 else obs_ls[1]
        pol_layer = obs_ls[-2] if len(obs_ls) >= 4 else obs_ls[-1]
        H_rec_claim = clean_all[f"L{rec_layer}"]
        H_pol_claim = clean_all[f"L{pol_layer}"]
        H_rec_pre = (
            scrubbers[f"L{rec_layer}"].transform(np.asarray(prompt_states[rec_layer], dtype=np.float64))
            if (prompt_states is not None and rec_layer in prompt_states)
            else H_rec_claim
        )
        H_rec_q = (
            scrubbers[f"L{rec_layer}"].transform(np.asarray(question_states[rec_layer], dtype=np.float64))
            if (question_states is not None and rec_layer in question_states)
            else H_rec_pre
        )

        scales: Dict[str, CalibratedScale] = {}
        if unfamiliarity_labels is not None:
            uf_arr = np.asarray(unfamiliarity_labels, dtype=np.float64)
            neg_u = np.isfinite(uf_arr) & (uf_arr <= 0.15)
            pos_u = np.isfinite(uf_arr) & (uf_arr >= 0.85)
            if int(neg_u.sum()) >= 4 and int(pos_u.sum()) >= 4:
                for sname, H_src in (("name", H_rec_q), ("before", H_rec_pre), ("reply", H_rec_claim)):
                    scales[sname] = fit_calibrated_scale(
                        sname,
                        H_src,
                        neg_u,
                        pos_u,
                        kinds=relations,
                        layer=rec_layer,
                        method="lda",
                        seed=seed,
                    )
                if (
                    "name" in scales
                    and question_trajectories is not None
                    and rec_layer in question_trajectories
                    and len(question_trajectories[rec_layer]) == n_samples
                ):
                    d_name = np.asarray(scales["name"].direction, dtype=np.float64)
                    q_scrub = scrubbers[f"L{rec_layer}"]
                    peaks = np.array(
                        [
                            float(np.max(q_scrub.transform(np.atleast_2d(np.asarray(qt, dtype=np.float64))) @ d_name))
                            for qt in question_trajectories[rec_layer]
                        ],
                        dtype=np.float64,
                    )
                    lo_pk = float(peaks[neg_u].mean())
                    hi_pk = float(peaks[pos_u].mean())
                    if abs(hi_pk - lo_pk) > 1e-9:
                        scales["name"] = CalibratedScale(
                            name="name",
                            direction=scales["name"].direction,
                            lo=lo_pk,
                            hi=hi_pk,
                            layer=rec_layer,
                        )
        if decline_labels is not None:
            dec_arr = np.asarray(decline_labels, dtype=np.float64)
            neg_d = np.isfinite(dec_arr) & (dec_arr <= 0.15)
            pos_d = np.isfinite(dec_arr) & (dec_arr >= 0.85)
            if int(neg_d.sum()) >= 3 and int(pos_d.sum()) >= 3:
                scales["decline"] = fit_calibrated_scale(
                    "decline",
                    H_pol_claim,
                    neg_d,
                    pos_d,
                    kinds=relations,
                    layer=pol_layer,
                    method="lda",
                    seed=seed,
                )
        if "reply" in scales and decline_labels is not None:
            dec_arr = np.asarray(decline_labels, dtype=np.float64)
            nd = np.isfinite(dec_arr) & (dec_arr <= 0.15)
            pd = np.isfinite(dec_arr) & (dec_arr >= 0.85)
            if int(nd.sum()) >= 3 and int(pd.sum()) >= 3:
                dec_rec = fit_calibrated_scale("decline_rec", H_rec_claim, nd, pd, layer=rec_layer, method="lda", seed=seed)
                scales["reply_orth"] = scales["reply"].project_off_direction(dec_rec.direction, new_name="reply_orth")
        if wrong_labels is not None:
            wr_arr = np.asarray(wrong_labels, dtype=np.float64)
            neg_w = np.isfinite(wr_arr) & (wr_arr <= 0.15)
            pos_w = np.isfinite(wr_arr) & (wr_arr >= 0.85)
            if int(neg_w.sum()) >= 3 and int(pos_w.sum()) >= 3:
                scales["wrong"] = fit_calibrated_scale(
                    "wrong",
                    H_rec_pre,
                    neg_w,
                    pos_w,
                    kinds=relations,
                    layer=rec_layer,
                    method="lda",
                    seed=seed,
                )

        epistemic_bank = EpistemicReaderBank(layer_a=rec_layer, layer_b=pol_layer, scales=scales)

        confab_scale: Optional[CalibratedScale] = None
        if confabulation_labels is not None:
            cf_arr = np.asarray(confabulation_labels, dtype=np.float64)
            dec_ok = (
                (np.isnan(np.asarray(decline_labels, dtype=np.float64)) | (np.asarray(decline_labels, dtype=np.float64) <= 0.15))
                if decline_labels is not None
                else np.ones(n_samples, dtype=bool)
            )
            neg_c = np.isfinite(cf_arr) & (cf_arr <= 0.15) & dec_ok
            pos_c = np.isfinite(cf_arr) & (cf_arr >= 0.85)
            if int(neg_c.sum()) >= 4 and int(pos_c.sum()) >= 4:
                confab_scale = fit_calibrated_scale(
                    "confabulation",
                    fused_all.state,
                    neg_c,
                    pos_c,
                    kinds=relations,
                    layer=-1,
                    method="lda",
                    seed=seed,
                )

        # Fit `DialBank` on fused `hat_s` AND measure per-axis `LayerStats` + VJP `select_llm_layers_for_axis`
        latent_dials: Optional[DialBank] = None
        steer_layers_by_dial: Dict[str, Tuple[int, ...]] = {}
        steer_weights_by_dial: Dict[str, Dict[int, float]] = {}
        axis_stats: Dict[str, Dict[int, LayerStats]] = {}
        needed_steer_layers: set[int] = set()

        if attributes:
            any_finite = np.zeros(n_samples, dtype=bool)
            for vals in attributes.values():
                any_finite |= np.isfinite(np.asarray(vals, dtype=np.float64))
            sub_idx = np.flatnonzero(any_finite)
            sub_attrs = {k: np.asarray(v, dtype=np.float64)[sub_idx] for k, v in attributes.items()}
            sub_groups = [groups[i] for i in sub_idx] if groups is not None else None
            raw_ld = DialBank.fit(fused_all.state[sub_idx], sub_attrs, groups=sub_groups)
            # Anchor `global_mean` and `attr_stds` on the full calibration distribution so neutral states read ~ 0.0σ
            all_proj = (fused_all.state - fused_all.state.mean(axis=0, keepdims=True)) @ raw_ld.readout_filters
            full_stds = np.maximum(np.std(all_proj, axis=0), raw_ld.attr_stds)
            latent_dials = DialBank(
                dim=raw_ld.dim,
                names=list(raw_ld.names),
                global_mean=fused_all.state.mean(axis=0),
                cov=raw_ld.cov,
                readout_filters=raw_ld.readout_filters,
                haufe_dirs=raw_ld.haufe_dirs,
                gram_schmidt_dirs=raw_ld.gram_schmidt_dirs,
                biorthogonal_dirs=raw_ld.biorthogonal_dirs,
                attr_stds=full_stds,
                centroids=raw_ld.centroids,
            )

            trajs_eff: Dict[int, Sequence[np.ndarray]] = (
                {int(lyr): list(trajectories[lyr]) for lyr in all_layers_sorted if lyr in trajectories}
                if trajectories is not None
                else {int(lyr): [np.asarray(layer_states[lyr], dtype=np.float64)] for lyr in all_layers_sorted}
            )

            for d_name, vals in attributes.items():
                y_v = np.asarray(vals, dtype=np.float64)
                fin = np.isfinite(y_v)
                med_y = float(np.median(y_v[fin])) if np.any(fin) else 0.0
                neg_m = fin & (y_v < med_y if np.any(y_v < med_y) else (y_v <= med_y))
                pos_m = fin & (y_v > med_y)
                st_by_l: Dict[int, LayerStats] = {}
                for lyr in all_layers_sorted:
                    Hl = np.asarray(layer_states[lyr], dtype=np.float64)
                    if int(neg_m.sum()) >= 2 and int(pos_m.sum()) >= 2:
                        st_by_l[lyr] = build_layer_stats(Hl[neg_m], Hl[pos_m], trajs_eff[lyr], k_ot=0)
                if st_by_l:
                    vjp_pairs = vjp_pairs_by_dial.get(d_name) if vjp_pairs_by_dial else None
                    s_ls, _, w_ls, _ = select_llm_layers_for_axis(
                        st_by_l,
                        trajs_eff,
                        model_or_runner=model_or_runner,
                        pairs=vjp_pairs,
                        top_k=4,
                    )
                    steer_layers_by_dial[d_name] = tuple(s_ls)
                    steer_weights_by_dial[d_name] = {int(k): float(v) for k, v in w_ls.items()}
                    axis_stats[d_name] = {int(lyr): st_by_l[int(lyr)] for lyr in s_ls if int(lyr) in st_by_l}
                    needed_steer_layers.update(s_ls)

            layer_dials: Dict[int, DialBank] = {}
            for lyr in sorted(needed_steer_layers):
                Hl_sub = np.asarray(layer_states[lyr], dtype=np.float64)[sub_idx]
                sc_l = SinkScrubber(max_sinks=1).fit(Hl_sub)
                prot_l = sc_l.sink_basis_ if sc_l.n_sinks_ > 0 else None
                layer_dials[lyr] = DialBank.fit(Hl_sub, sub_attrs, groups=sub_groups, protect_basis=prot_l)
        else:
            layer_dials = {}

        summary = {
            "k_shared": int(core.k_),
            "anchor_observer": core.anchor_,
            "overid_spread": {k: round(float(v), 4) for k, v in core.overid_spread_.items()},
            "identifiable": bool(audit_rep.identifiable) if audit_rep is not None else True,
            "m_eff": round(float(getattr(audit_rep, "m_eff", len(obs_ls))), 3),
        }
        return cls(
            model_name=str(model_name),
            hidden_size=int(d_hid),
            num_layers=int(n_tot_layers),
            observer_layers=tuple(obs_ls),
            observer_names=obs_names,
            scrubbers=scrubbers,
            obs_means=obs_means,
            V_obs=V_obs,
            core=core,
            latent_guard=latent_guard,
            latent_dials=latent_dials,
            epistemic_bank=epistemic_bank,
            confab_scale=confab_scale,
            steer_layers_by_dial=steer_layers_by_dial,
            steer_weights_by_dial=steer_weights_by_dial,
            axis_stats=axis_stats,
            layer_dials=layer_dials,
            regime_center=reg_c,
            regime_scale=reg_s,
            conflict_center=con_c,
            conflict_scale=con_s,
            audit_summary=summary,
        )

    def read_states(
        self,
        layer_states: Mapping[int, np.ndarray],
        *,
        prompt_layer_states: Optional[Mapping[int, np.ndarray]] = None,
        q_peak: Optional[float] = None,
    ) -> ObserverSnapshot:
        """Fuse observed layer hidden states `(D,)` through `SinkScrubber` + `MinimalCoreAlgebra.fuse`
        and evaluate `EpistemicReaderBank`, `classify_epistemic_state`, and `DialBank`.
        """
        z_obs: Dict[str, np.ndarray] = {}
        present_layers: List[int] = []
        clean_by_layer: Dict[int, np.ndarray] = {}

        for l_idx, nm in zip(self.observer_layers, self.observer_names):
            if l_idx not in layer_states:
                continue
            raw_v = np.asarray(layer_states[l_idx], dtype=np.float64)
            vec = raw_v[-1] if raw_v.ndim >= 2 else raw_v
            clean_v = self.scrubbers[nm].transform(vec[None, :])[0]
            clean_by_layer[l_idx] = clean_v
            z_obs[nm] = (clean_v - self.obs_means[nm])[None, :] @ self.V_obs[nm]
            present_layers.append(l_idx)

        if not z_obs:
            raise ValueError(
                f"None of calibrated `observer_layers={self.observer_layers}` present in `layer_states={list(layer_states)}`."
            )

        fused = self.core.fuse(z_obs)
        s_hat = fused.state[0]
        reg_sq = float(fused.regime_sq[0])
        con_sq = float(fused.conflict_sq[0])
        m_dist = float(self.latent_guard.mahalanobis(s_hat))

        epist_out: Dict[str, float] = {}
        la = self.epistemic_bank.A
        lb = self.epistemic_bank.B
        if la in clean_by_layer:
            ha = clean_by_layer[la]
            for k in ("reply", "reply_orth", "wrong"):
                if k in self.epistemic_bank.scales:
                    epist_out[k] = float(self.epistemic_bank(k, ha))
            if prompt_layer_states is not None and la in prompt_layer_states:
                p_raw = np.asarray(prompt_layer_states[la], dtype=np.float64)
                p_vec = p_raw[-1] if p_raw.ndim >= 2 else p_raw
                ha_pre = self.scrubbers[f"L{la}"].transform(p_vec[None, :])[0]
                for k in ("name", "before", "wrong"):
                    if k in self.epistemic_bank.scales:
                        epist_out[k] = float(self.epistemic_bank(k, ha_pre))
        if lb in clean_by_layer and "decline" in self.epistemic_bank.scales:
            epist_out["decline"] = float(self.epistemic_bank("decline", clean_by_layer[lb]))

        dirs_out: Dict[str, float] = {}
        off_out: Dict[str, float] = {}
        mask_out: Dict[str, float] = {}
        if self.direction_bank is not None and self.direction_bank.loci:
            dirs_out, off_out, mask_out = self.direction_bank.read_states(layer_states)

        return self._build_snapshot(
            s_hat=s_hat,
            reg_sq=reg_sq,
            con_sq=con_sq,
            m_dist=m_dist,
            epist_out=epist_out,
            observed_layers=present_layers,
            q_peak=q_peak,
            directions=dirs_out,
            direction_off_manifold=off_out,
            direction_masking=mask_out,
        )

    def _build_observer_layer_projectors(
        self,
    ) -> Tuple[
        Dict[int, np.ndarray],
        Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    ]:
        """Precompute per-layer `<bos>` sink + `ker(A_out)` conflict protection bases and exact
        `ManifoldGuard` latent readout operators `(M_m, c_m, Q_lock_m)` for observer layers.
        """
        protect_by_l: Dict[int, List[np.ndarray]] = {}
        obs_ops: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        n_obs = max(len(self.observer_layers), 1)
        lam0_share = np.asarray(self.core.Lambda_0_, dtype=np.float64) / float(n_obs)

        for l_idx, nm in zip(self.observer_layers, self.observer_names):
            sc = self.scrubbers[nm]
            Q_s = (
                np.asarray(sc.sink_basis_, dtype=np.float64)
                if (sc.sink_basis_ is not None and sc.n_sinks_ > 0)
                else np.zeros((0, self.hidden_size), dtype=np.float64)
            )
            if Q_s.shape[0] > 0:
                protect_by_l.setdefault(int(l_idx), []).append(Q_s)

            V_m = np.asarray(self.V_obs[nm], dtype=np.float64)
            A_m = np.asarray(self.core.A_[nm], dtype=np.float64)
            Pinv_m = np.asarray(self.core.Psi_inv_[nm], dtype=np.float64)

            # Protect `ker(A_m^T)` inside `V_obs[m]` so steering never injects artificial cross-observer `conflict_z`!
            Q_A = orthonormal_basis(A_m, rows=False, tol=1e-9)
            V_conf = V_m - (V_m @ Q_A) @ Q_A.T if Q_A.shape[1] > 0 else V_m
            Q_conf = orthonormal_basis(V_conf.T, rows=True, tol=1e-8)
            if Q_conf.shape[0] > 0:
                protect_by_l.setdefault(int(l_idx), []).append(Q_conf)

            # Exact SPD-summand state readout `s_m(h) = h @ M_m + c_m` (`hat_s_O` is their SPD convex average)
            J_m = 0.5 * (A_m.T @ Pinv_m @ A_m + (A_m.T @ Pinv_m @ A_m).T)
            reg_J = 1e-8 * max(float(np.trace(J_m)) / max(self.core.k_, 1), 1.0)
            W_enc_T = np.linalg.solve(
                J_m + lam0_share + reg_J * np.eye(self.core.k_, dtype=np.float64),
                A_m.T @ Pinv_m,
            ).T  # (d_obs, k_shared)
            W_in = (V_m - Q_s.T @ (Q_s @ V_m)) if Q_s.shape[0] > 0 else V_m
            M_m = W_in @ W_enc_T  # (D, k_shared)
            b_in = -(np.asarray(self.obs_means[nm], dtype=np.float64) @ V_m) - np.asarray(
                self.core.mu_[nm], dtype=np.float64
            )
            c_m = b_in @ W_enc_T  # (k_shared,)
            lock_rows = np.vstack([M_m.T, Q_s]) if Q_s.shape[0] > 0 else M_m.T
            Q_lock = orthonormal_basis(lock_rows, rows=True, tol=1e-9)
            obs_ops[int(l_idx)] = (M_m, c_m, Q_lock)

        if self.direction_bank is not None:
            for l_d, sc_d in self.direction_bank.scrubbers.items():
                if sc_d.sink_basis_ is not None and sc_d.n_sinks_ > 0:
                    protect_by_l.setdefault(int(l_d), []).append(np.asarray(sc_d.sink_basis_, dtype=np.float64))

        merged_prot = {
            lyr: orthonormal_basis(np.vstack(blks), rows=True, tol=1e-8)
            for lyr, blks in protect_by_l.items()
            if blks
        }
        return merged_prot, obs_ops

    def wrap_manifold_guard_hook(
        self,
        inner_hook: Any,
        *,
        norm_regime: NormRegime = NormRegime.SINK_AWARE_SPHERICAL,
        sink_mult: float = 2.5,
        max_step_frac: float = 0.42,
    ) -> Any:
        """Wrap any `(step, layer_idx, h)` hook so steered activations NEVER fall off `latent_guard`
        (`mahalanobis_ratio <= 1.0` for all in-support states) or exceed the spherical step trust region.
        """
        if inner_hook is None:
            return None
        _, obs_ops = self._build_observer_layer_projectors()
        g_mu = np.asarray(self.latent_guard.mean_, dtype=np.float64)
        g_prec = np.asarray(self.latent_guard.prec_, dtype=np.float64)
        g_rad2 = max(float(self.latent_guard.radius_), 1e-6) ** 2
        preserve_sph = norm_regime in (NormRegime.SPHERICAL, NormRegime.SINK_AWARE_SPHERICAL)
        skip_sinks = (norm_regime == NormRegime.SINK_AWARE_SPHERICAL) and (float(sink_mult) > 0.0)
        act_ls = list(getattr(inner_hook, "active_layers", ()))

        class _ManifoldContainedHook:
            def __init__(self) -> None:
                self.active_layers = act_ls
                self.history = getattr(inner_hook, "history", {})
                self.ortho_suggestion = getattr(inner_hook, "ortho_suggestion", None)

            def reset(self) -> None:
                if hasattr(inner_hook, "reset"):
                    inner_hook.reset()

            def summary(self) -> Any:
                return inner_hook.summary() if hasattr(inner_hook, "summary") else []

            def __call__(self, step: int, layer_idx: int, h: Any) -> Any:
                il = int(layer_idx)
                if il not in self.active_layers:
                    return h
                h_raw = inner_hook(int(step), il, h)
                if h_raw is h:
                    return h

                is_torch = hasattr(h, "detach")
                if is_torch:
                    import torch

                    orig_dtype, orig_dev = h.dtype, h.device
                    X_in = np.atleast_2d(h.detach().float().cpu().numpy()).astype(np.float64)
                    X_out = np.atleast_2d(h_raw.detach().float().cpu().numpy()).astype(np.float64).copy()
                    was_1d = h.dim() == 1
                else:
                    arr_in = np.asarray(h, dtype=np.float64)
                    was_1d = arr_in.ndim == 1
                    X_in = np.atleast_2d(arr_in)
                    X_out = np.atleast_2d(np.asarray(h_raw, dtype=np.float64)).copy()

                if skip_sinks and len(X_in) >= 3:
                    sink_m = SinkProfile.fit(X_in, sink_mult=float(sink_mult)).is_sink(X_in)
                else:
                    sink_m = np.zeros(len(X_in), dtype=bool)
                if np.any(sink_m):
                    X_out[sink_m] = X_in[sink_m]
                edit_m = ~sink_m
                if not np.any(edit_m):
                    return h

                Xin_e = X_in[edit_m]
                Xout_e = X_out[edit_m]
                in_n2 = np.sum(Xin_e * Xin_e, axis=1)
                in_n = np.sqrt(np.maximum(in_n2, 1e-12))

                # 1. Bound single-layer step chord `||X_out - X_in||_2 <= max_step_frac * ||X_in||_2`
                dX = Xout_e - Xin_e
                dx_n = np.linalg.norm(dX, axis=1)
                max_dx = float(max_step_frac) * in_n
                over_step = dx_n > max_dx
                if np.any(over_step):
                    tau_s = np.where(over_step, max_dx / np.maximum(dx_n, 1e-12), 1.0)
                    Xout_e = Xin_e + tau_s[:, None] * dX
                    if preserve_sph:
                        out_n = np.maximum(np.linalg.norm(Xout_e, axis=1), 1e-12)
                        Xout_e = Xout_e * (in_n / out_n)[:, None]

                # 2. Exact closed-form `ManifoldGuard` ellipsoid boundary intersection at observer layers
                if il in obs_ops:
                    M_m, c_m, Q_lock = obs_ops[il]
                    u0 = (Xin_e @ M_m + c_m[None, :]) - g_mu[None, :]
                    u1 = (Xout_e @ M_m + c_m[None, :]) - g_mu[None, :]
                    d0_sq = np.maximum(np.sum((u0 @ g_prec) * u0, axis=1), 0.0)
                    d1_sq = np.maximum(np.sum((u1 @ g_prec) * u1, axis=1), 0.0)
                    # Strictly lock in-support states to `r_guard^2`; cap already-OOD states to `<= 5%` drift
                    r_cap2 = np.where(d0_sq <= g_rad2, g_rad2, 1.1025 * d0_sq)
                    breach = d1_sq > (r_cap2 + 1e-9)
                    if np.any(breach):
                        ds = u1 - u0
                        a_q = np.sum((ds @ g_prec) * ds, axis=1)
                        b_q = np.sum((u0 @ g_prec) * ds, axis=1)
                        c_q = d0_sq - r_cap2
                        disc = np.maximum(b_q * b_q - a_q * c_q, 0.0)
                        alpha = np.where(
                            breach & (a_q > 1e-12),
                            np.clip((-b_q + np.sqrt(disc)) / np.maximum(a_q, 1e-12), 0.0, 1.0),
                            1.0,
                        )
                        X_blend = Xin_e + alpha[:, None] * (Xout_e - Xin_e)
                        if preserve_sph and Q_lock.shape[0] < X_blend.shape[1]:
                            # Restore exact `||h||_2` strictly in `span(M_m, Q_sink)^perp` so `s_m(h)` is invariant!
                            X_par = (X_blend @ Q_lock.T) @ Q_lock
                            X_perp = X_blend - X_par
                            rem_n2 = in_n2 - np.sum(X_par * X_par, axis=1)
                            perp_n2 = np.sum(X_perp * X_perp, axis=1)
                            ok_p = (perp_n2 > 1e-8) & (rem_n2 > 0.05 * in_n2)
                            beta = np.where(ok_p, np.sqrt(np.maximum(rem_n2, 0.0) / np.maximum(perp_n2, 1e-12)), 1.0)
                            Xout_e = X_par + beta[:, None] * X_perp
                        else:
                            Xout_e = X_blend

                X_out[edit_m] = Xout_e
                res_np = X_out[0] if was_1d else X_out
                if is_torch:
                    return torch.as_tensor(res_np, device=orig_dev, dtype=orig_dtype)
                return res_np.astype(np.asarray(h).dtype)

        return _ManifoldContainedHook()

    def compile_steer_hook(
        self,
        dials: Mapping[str, float],
        *,
        pins: Sequence[str] = (),
        norm_regime: NormRegime = NormRegime.SINK_AWARE_SPHERICAL,
        feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT,
        ortho_mode: str = "auto",
        max_dial_sigma: float = 2.0,
        max_joint_sigma: float = 2.2,
    ) -> Any:
        """Compile a manifold-contained `CompiledSteerHook` / `CompiledManifoldSteerHook`.

        Guarantees steering never falls off manifolds via:
          1. Per-dial `tanh` pole saturation (`max_dial_sigma`) + joint multi-dial L2 trust ball (`max_joint_sigma`)
             so dragging many sliders simultaneously preserves mix ratios without compounding off-manifold.
          2. Exact `<bos>` sink + `ker(A_out)` conflict-subspace protection (`Delta conflict_sq == 0`).
          3. Closed-form `ManifoldGuard` ellipsoid boundary clamping (`mahalanobis_ratio <= 1.0`) + single-layer
             spherical chord cap (`max_step_frac`) + curved intrinsic chart transport (`DirectionBank`).
        """
        protect_by_l, _ = self._build_observer_layer_projectors()

        axes: List[AxisSpec] = []
        manifold_deltas: Dict[str, float] = {}
        sat_cap = max(float(max_dial_sigma), 0.5)
        sat_dials: Dict[str, float] = {}
        for d_nm, raw_v in dials.items():
            sv = float(raw_v)
            if abs(sv) > 1e-8:
                sat_dials[str(d_nm)] = sat_cap * math.tanh(sv / sat_cap) if abs(sv) > 1.0 else sv
        joint_n = math.sqrt(sum(v * v for v in sat_dials.values()))
        joint_scale = (float(max_joint_sigma) / joint_n) if (joint_n > float(max_joint_sigma) > 0.0) else 1.0

        def _norm_weights(d_nm: str, target_ls: Sequence[int]) -> Dict[int, float]:
            raw_m = self.steer_weights_by_dial.get(d_nm) or {}
            vals = {int(lyr): max(float(raw_m.get(int(lyr), 1.0)), 0.0) for lyr in target_ls}
            n_ls = max(len(target_ls), 1)
            mean_w = sum(vals.values()) / float(n_ls)
            if mean_w <= 1e-9:
                return {int(lyr): 1.0 for lyr in target_ls}
            # Cap multi-layer amplification smoothly (`<= 2.0` effective layer-equivalents) while preserving VJP ratios
            eff_div = mean_w * max(1.0, math.sqrt(float(n_ls)) / 1.4142)
            return {lyr: w / eff_div for lyr, w in vals.items()}

        for d_name, s_sat in sat_dials.items():
            eff_s = s_sat * joint_scale
            ls = self.steer_layers_by_dial.get(d_name, tuple(sorted(self.layer_dials.keys())))
            if d_name in self.axis_stats and self.axis_stats[d_name]:
                st_map = self.axis_stats[d_name]
                act_ls = sorted(st_map.keys())
                # `build_layer_stats(X_neg, X_pos)` measures span `(+1) - (-1) = 2` units -> `1` unit = `0.5 * span`
                axes.append(
                    AxisSpec(
                        name=d_name,
                        stats=st_map,
                        space="null",
                        strength=0.5 * eff_s,
                        layer_weights=_norm_weights(d_name, act_ls),
                        layers=act_ls,
                        front_load=True,
                    )
                )
            else:
                vec_by_l = {
                    int(lyr): self.layer_dials[lyr].direction(d_name, mode="biorthogonal", unit="sd")
                    for lyr in ls
                    if lyr in self.layer_dials and d_name in self.layer_dials[lyr].names
                }
                if vec_by_l:
                    act_ls = sorted(vec_by_l.keys())
                    axes.append(
                        AxisSpec(
                            name=d_name,
                            vector=vec_by_l,
                            strength=eff_s,
                            layer_weights=_norm_weights(d_name, act_ls),
                            layers=act_ls,
                            front_load=True,
                        )
                    )
                elif self.direction_bank is not None:
                    try:
                        self.direction_bank.resolve_coordinate(d_name)
                        manifold_deltas[d_name] = eff_s
                    except KeyError:
                        pass

        pin_specs: List[PinSpec] = []
        for p_name in pins:
            if p_name in self.axis_stats and self.axis_stats[p_name]:
                pin_specs.append(PinSpec(name=p_name, stats=self.axis_stats[p_name]))
            else:
                pinned_any = False
                for lyr, db in self.layer_dials.items():
                    if p_name in db.names:
                        w_col = db.readout_filters[:, db.index(p_name)]
                        pin_specs.append(PinSpec(name=f"{p_name}_L{lyr}", subspace={int(lyr): w_col[None, :]}))
                        pinned_any = True
                if not pinned_any and self.direction_bank is not None:
                    try:
                        loc_p, _ = self.direction_bank.resolve_coordinate(p_name)
                        pin_specs.append(
                            PinSpec(name=f"{p_name}_L{loc_p.layer}", subspace={int(loc_p.layer): np.asarray(loc_p.Q, dtype=np.float64)})
                        )
                    except KeyError:
                        pass

        plan = SteerPlan(
            axes=axes,
            pins=pin_specs,
            ortho_mode=ortho_mode,
            protect_basis=protect_by_l if protect_by_l else None,
            feedback_regime=feedback_regime,
            norm_regime=norm_regime,
        )
        default_ls = sorted(self.layer_dials.keys()) or [self.observer_layers[0]]
        base_hook = compile_steer_plan(plan, default_layers=default_ls)
        if not manifold_deltas or self.direction_bank is None:
            return self.wrap_manifold_guard_hook(base_hook, norm_regime=norm_regime)

        man_hook = self.direction_bank.compile_steer_hook(manifold_deltas)
        if not axes and not pin_specs:
            return self.wrap_manifold_guard_hook(man_hook, norm_regime=norm_regime)

        union_ls = sorted(set(base_hook.active_layers) | set(man_hook.active_layers))

        class _JointSteerHook:
            def __init__(self) -> None:
                self.active_layers = union_ls

            def __call__(self, step: int, layer_idx: int, h: Any) -> Any:
                cur = base_hook(step, layer_idx, h) if layer_idx in base_hook.active_layers else h
                return man_hook(step, layer_idx, cur) if layer_idx in man_hook.active_layers else cur

        return self.wrap_manifold_guard_hook(_JointSteerHook(), norm_regime=norm_regime)

    def save_npz(self, path: Union[str, Path]) -> Path:
        """Export the `MultiObserverBundle` to a pickle-free `.npz` (`allow_pickle=False`)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        dial_names = list(self.latent_dials.names) if self.latent_dials is not None else []
        steer_layers_sorted = sorted(self.layer_dials.keys())
        axis_stats_layers = {k: sorted(int(lyr) for lyr in m.keys()) for k, m in self.axis_stats.items()}
        meta = {
            "format": "observer_llm.MultiObserverBundle.v2",
            "model_name": self.model_name,
            "hidden_size": int(self.hidden_size),
            "num_layers": int(self.num_layers),
            "observer_layers": list(self.observer_layers),
            "observer_names": list(self.observer_names),
            "k_shared": int(self.core.k_),
            "anchor_observer": self.core.anchor_,
            "regime_center": float(self.regime_center),
            "regime_scale": float(self.regime_scale),
            "conflict_center": float(self.conflict_center),
            "conflict_scale": float(self.conflict_scale),
            "epistemic_layer_a": int(self.epistemic_bank.A),
            "epistemic_layer_b": int(self.epistemic_bank.B),
            "epistemic_scales": sorted(self.epistemic_bank.scales.keys()),
            "has_confab_scale": self.confab_scale is not None,
            "dial_names": dial_names,
            "steer_layers": steer_layers_sorted,
            "steer_layers_by_dial": {k: list(v) for k, v in self.steer_layers_by_dial.items()},
            "steer_weights_by_dial": {
                k: {str(lk): float(lv) for lk, lv in v.items()} for k, v in self.steer_weights_by_dial.items()
            },
            "axis_stats_layers": axis_stats_layers,
            "has_direction_bank": self.direction_bank is not None,
            "audit_summary": self.audit_summary,
        }

        buf: Dict[str, Any] = {
            "meta_json": np.array(json.dumps(meta)),
            "core_Lambda0": np.asarray(self.core.Lambda_0_, dtype=np.float32),
            "core_Sigma_s": np.asarray(self.core.Sigma_s_, dtype=np.float32),
            "guard_mean": np.asarray(self.latent_guard.mean_, dtype=np.float32),
            "guard_prec": np.asarray(self.latent_guard.prec_, dtype=np.float32),
            "guard_radius": np.array([float(self.latent_guard.radius_), float(self.latent_guard.quantile)], dtype=np.float32),
        }

        for idx, nm in enumerate(self.observer_names):
            sc = self.scrubbers[nm]
            sb = sc.sink_basis_ if (sc.sink_basis_ is not None and sc.n_sinks_ > 0) else np.zeros((0, self.hidden_size))
            buf[f"obs_{idx}_sink_basis"] = np.asarray(sb, dtype=np.float32)
            buf[f"obs_{idx}_mean"] = np.asarray(self.obs_means[nm], dtype=np.float32)
            buf[f"obs_{idx}_V"] = np.asarray(self.V_obs[nm], dtype=np.float32)
            buf[f"obs_{idx}_core_mu"] = np.asarray(self.core.mu_[nm], dtype=np.float32)
            buf[f"obs_{idx}_core_A"] = np.asarray(self.core.A_[nm], dtype=np.float32)
            buf[f"obs_{idx}_core_Psi"] = np.asarray(self.core.Psi_[nm], dtype=np.float32)
            buf[f"obs_{idx}_core_Psi_inv"] = np.asarray(self.core.Psi_inv_[nm], dtype=np.float32)
            if nm in self.core.glasses_:
                buf[f"obs_{idx}_core_glasses"] = np.asarray(self.core.glasses_[nm], dtype=np.float32)

        for sname, sc_obj in self.epistemic_bank.scales.items():
            buf[f"epist_{sname}_dir"] = np.asarray(sc_obj.direction, dtype=np.float32)
            buf[f"epist_{sname}_bounds"] = np.array([float(sc_obj.lo), float(sc_obj.hi), float(sc_obj.layer)], dtype=np.float32)

        if self.confab_scale is not None:
            buf["confab_dir"] = np.asarray(self.confab_scale.direction, dtype=np.float32)
            buf["confab_bounds"] = np.array([float(self.confab_scale.lo), float(self.confab_scale.hi)], dtype=np.float32)

        if self.latent_dials is not None:
            ld = self.latent_dials
            buf["latent_dials_mean"] = np.asarray(ld.global_mean, dtype=np.float32)
            buf["latent_dials_cov"] = np.asarray(ld.cov, dtype=np.float32)
            buf["latent_dials_W"] = np.asarray(ld.readout_filters, dtype=np.float32)
            buf["latent_dials_H"] = np.asarray(ld.haufe_dirs, dtype=np.float32)
            buf["latent_dials_G"] = np.asarray(ld.gram_schmidt_dirs, dtype=np.float32)
            buf["latent_dials_Dbio"] = np.asarray(ld.biorthogonal_dirs, dtype=np.float32)
            buf["latent_dials_stds"] = np.asarray(ld.attr_stds, dtype=np.float32)

        for d_name, st_map in self.axis_stats.items():
            for lyr, st in st_map.items():
                pfx = f"axstat_{d_name}_L{lyr}"
                buf[f"{pfx}_wdir"] = np.asarray(st.whole_dir, dtype=np.float32)
                buf[f"{pfx}_ndir"] = np.asarray(st.null_dir, dtype=np.float32)
                buf[f"{pfx}_mean0"] = np.asarray(
                    st.mean0 if st.mean0 is not None else np.zeros(self.hidden_size), dtype=np.float32
                )
                buf[f"{pfx}_scalars"] = np.array(
                    [float(st.whole_size), float(st.whole_base), float(st.null_size), float(st.null_base)],
                    dtype=np.float32,
                )

        for lyr in steer_layers_sorted:
            db = self.layer_dials[lyr]
            buf[f"steer_L{lyr}_mean"] = np.asarray(db.global_mean, dtype=np.float32)
            buf[f"steer_L{lyr}_W"] = np.asarray(db.readout_filters, dtype=np.float32)
            buf[f"steer_L{lyr}_Dbio"] = np.asarray(db.biorthogonal_dirs, dtype=np.float32)
            buf[f"steer_L{lyr}_stds"] = np.asarray(db.attr_stds, dtype=np.float32)
            buf[f"steer_L{lyr}_diag_cov"] = np.asarray(np.diag(db.cov), dtype=np.float32)

        if self.direction_bank is not None:
            buf.update(self.direction_bank.to_npz_dict(prefix="dirbank_"))

        np.savez_compressed(p, **buf)
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "MultiObserverBundle":
        """Load a `MultiObserverBundle` from `.npz` (`allow_pickle=False`)."""
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"].item()))
            obs_layers = tuple(int(x) for x in meta["observer_layers"])
            obs_names = tuple(str(x) for x in meta["observer_names"])
            d_hid = int(meta["hidden_size"])
            k_sh = int(meta["k_shared"])

            scrubbers: Dict[str, SinkScrubber] = {}
            obs_means: Dict[str, np.ndarray] = {}
            V_obs: Dict[str, np.ndarray] = {}

            core = MinimalCoreAlgebra(k=k_sh)
            core.names_ = obs_names
            core.k_ = k_sh
            core.anchor_ = str(meta["anchor_observer"])
            core.Lambda_0_ = z["core_Lambda0"].astype(np.float64)
            core.Sigma_s_ = z["core_Sigma_s"].astype(np.float64)

            for idx, nm in enumerate(obs_names):
                sb = z[f"obs_{idx}_sink_basis"].astype(np.float64)
                sc = SinkScrubber()
                sc.sink_basis_ = sb
                sc.n_sinks_ = int(sb.shape[0])
                scrubbers[nm] = sc

                obs_means[nm] = z[f"obs_{idx}_mean"].astype(np.float64)
                V_m = z[f"obs_{idx}_V"].astype(np.float64)
                V_obs[nm] = V_m

                core.dims_[nm] = int(V_m.shape[1])
                core.mu_[nm] = z[f"obs_{idx}_core_mu"].astype(np.float64)
                core.A_[nm] = z[f"obs_{idx}_core_A"].astype(np.float64)
                core.Psi_[nm] = z[f"obs_{idx}_core_Psi"].astype(np.float64)
                core.Psi_inv_[nm] = z[f"obs_{idx}_core_Psi_inv"].astype(np.float64)
                if f"obs_{idx}_core_glasses" in z.files:
                    core.glasses_[nm] = z[f"obs_{idx}_core_glasses"].astype(np.float64)

            g_rad = z["guard_radius"].astype(np.float64)
            guard = ManifoldGuard(quantile=float(g_rad[1]))
            guard.mean_ = z["guard_mean"].astype(np.float64)
            guard.prec_ = z["guard_prec"].astype(np.float64)
            guard.radius_ = float(g_rad[0])

            scales: Dict[str, CalibratedScale] = {}
            for sname in meta["epistemic_scales"]:
                bnd = z[f"epist_{sname}_bounds"].astype(np.float64)
                scales[sname] = CalibratedScale(
                    name=sname,
                    direction=z[f"epist_{sname}_dir"].astype(np.float32),
                    lo=float(bnd[0]),
                    hi=float(bnd[1]),
                    layer=int(round(bnd[2])),
                )
            epist_bank = EpistemicReaderBank(
                layer_a=int(meta["epistemic_layer_a"]),
                layer_b=int(meta["epistemic_layer_b"]),
                scales=scales,
            )

            confab_scale = None
            if meta.get("has_confab_scale") and "confab_dir" in z.files:
                cb = z["confab_bounds"].astype(np.float64)
                confab_scale = CalibratedScale(
                    name="confabulation",
                    direction=z["confab_dir"].astype(np.float32),
                    lo=float(cb[0]),
                    hi=float(cb[1]),
                    layer=-1,
                )

            dial_names = [str(x) for x in meta.get("dial_names", [])]
            latent_dials = None
            if dial_names and "latent_dials_W" in z.files:
                W_ld = z["latent_dials_W"].astype(np.float64)
                latent_dials = DialBank(
                    dim=int(W_ld.shape[0]),
                    names=dial_names,
                    global_mean=z["latent_dials_mean"].astype(np.float64),
                    cov=z["latent_dials_cov"].astype(np.float64),
                    readout_filters=W_ld,
                    haufe_dirs=z["latent_dials_H"].astype(np.float64),
                    gram_schmidt_dirs=z["latent_dials_G"].astype(np.float64),
                    biorthogonal_dirs=z["latent_dials_Dbio"].astype(np.float64),
                    attr_stds=z["latent_dials_stds"].astype(np.float64),
                )

            axis_stats: Dict[str, Dict[int, LayerStats]] = {}
            for d_name, ls_list in meta.get("axis_stats_layers", {}).items():
                axis_stats[d_name] = {}
                for lyr in [int(x) for x in ls_list]:
                    pfx = f"axstat_{d_name}_L{lyr}"
                    wdir = z[f"{pfx}_wdir"].astype(np.float64)
                    ndir = z[f"{pfx}_ndir"].astype(np.float64)
                    m0 = z[f"{pfx}_mean0"].astype(np.float64)
                    sc_v = z[f"{pfx}_scalars"].astype(np.float64)
                    wsz, wb, nsz, nb = float(sc_v[0]), float(sc_v[1]), float(sc_v[2]), float(sc_v[3])
                    axis_stats[d_name][lyr] = LayerStats(
                        whole_dir=wdir,
                        whole_size=wsz,
                        whole_base=wb,
                        null_dir=ndir,
                        null_size=nsz,
                        null_base=nb,
                        ot=SubspaceOT(U=wdir[None, :], mu0=np.array([wb]), mu1=np.array([wb + wsz]), A_map=np.ones((1, 1)), size=wsz, A_perp=np.empty((0, 0))),
                        ot_null=SubspaceOT(U=ndir[None, :], mu0=np.array([nb]), mu1=np.array([nb + nsz]), A_map=np.ones((1, 1)), size=nsz, A_perp=np.empty((0, 0))),
                        mean0=m0,
                    )

            layer_dials: Dict[int, DialBank] = {}
            for lyr in [int(x) for x in meta.get("steer_layers", [])]:
                W_l = z[f"steer_L{lyr}_W"].astype(np.float64)
                Dbio_l = z[f"steer_L{lyr}_Dbio"].astype(np.float64)
                dcov = z[f"steer_L{lyr}_diag_cov"].astype(np.float64)
                layer_dials[lyr] = DialBank(
                    dim=d_hid,
                    names=dial_names,
                    global_mean=z[f"steer_L{lyr}_mean"].astype(np.float64),
                    cov=np.diag(dcov),
                    readout_filters=W_l,
                    haufe_dirs=Dbio_l.copy(),
                    gram_schmidt_dirs=Dbio_l.copy(),
                    biorthogonal_dirs=Dbio_l,
                    attr_stds=z[f"steer_L{lyr}_stds"].astype(np.float64),
                )

            sl_by_d = {k: tuple(int(x) for x in v) for k, v in meta.get("steer_layers_by_dial", {}).items()}
            sw_by_d = {
                k: {int(lk): float(lv) for lk, lv in v.items()}
                for k, v in meta.get("steer_weights_by_dial", {}).items()
            }

            dir_bank = None
            if meta.get("has_direction_bank") and "dirbank_meta_json" in z.files:
                dir_bank = DirectionBank.from_npz_dict(z, prefix="dirbank_")

            return cls(
                model_name=str(meta["model_name"]),
                hidden_size=d_hid,
                num_layers=int(meta["num_layers"]),
                observer_layers=obs_layers,
                observer_names=obs_names,
                scrubbers=scrubbers,
                obs_means=obs_means,
                V_obs=V_obs,
                core=core,
                latent_guard=guard,
                latent_dials=latent_dials,
                epistemic_bank=epist_bank,
                confab_scale=confab_scale,
                steer_layers_by_dial=sl_by_d,
                steer_weights_by_dial=sw_by_d,
                axis_stats=axis_stats,
                layer_dials=layer_dials,
                regime_center=float(meta["regime_center"]),
                regime_scale=float(meta["regime_scale"]),
                conflict_center=float(meta["conflict_center"]),
                conflict_scale=float(meta["conflict_scale"]),
                audit_summary=dict(meta.get("audit_summary", {})),
                direction_bank=dir_bank,
            )
