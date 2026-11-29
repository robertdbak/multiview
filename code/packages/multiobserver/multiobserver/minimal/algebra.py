"""Exact Minimal Core Algebra (`minimal_core.pdf`): Closed-Form Full-Covariance Three-Cornered Hat.

Zero-iteration closed-form second-moment algebra where each observer's private covariance `Psi_m`
is an arbitrary **full dense SPD matrix** (supporting arbitrary intra-observer error correlations),
running sample-moment accumulation, precision fusion, Woodbury `Delta^2 = regime + conflict`
splitting, harmonization, solo Wiener denoising, and EIV readouts on `ArrayBackend` (CPU & CUDA).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from ..backend import resolve_backend
from ..units import ObserverInput
from .linalg import as_2d_backend, select_anchor_rows, sym_pd_project, truncated_pinv
from .results import MinimalCoreFusionResult, MinimalCorePrediction, MinimalCoreReadout


class MinimalCoreAlgebra:
    """Closed-form Minimal Core Algebra (`minimal_core.pdf`) with full dense SPD `Psi_m`."""

    def __init__(
        self,
        k: Optional[int] = None,
        *,
        anchor: Optional[str] = None,
        psi_floor: float = 1e-9,
        ddof: int = 1,
        device: Optional[Any] = None,
        dtype: Any = "float64",
    ) -> None:
        self.k_requested = None if k is None else int(k)
        self.anchor_requested = anchor
        self.psi_floor = float(psi_floor)
        self.ddof = int(ddof)
        self.device = device
        self.dtype = dtype

        self.names_: tuple[str, ...] = ()
        self.dims_: dict[str, int] = {}
        self.k_: int = 0
        self.anchor_: str = ""
        self.anchor_rows_: np.ndarray = np.zeros(0, dtype=np.int64)
        self.mu_: dict[str, np.ndarray] = {}
        self.sigma_blocks_: dict[tuple[str, str], np.ndarray] = {}
        self.P_: dict[str, np.ndarray] = {}
        self.Psi_raw_: dict[str, np.ndarray] = {}
        self.Psi_: dict[str, np.ndarray] = {}
        self.Psi_inv_: dict[str, np.ndarray] = {}
        self.Sigma_s_: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.Lambda_0_: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.A_: dict[str, np.ndarray] = {}
        self.glasses_: dict[str, np.ndarray] = {}
        self.overid_spread_: dict[str, float] = {}
        self.n_samples_: int = 0

    @property
    def observer_names_(self) -> tuple[str, ...]:
        return self.names_

    @property
    def witness_names_(self) -> tuple[str, ...]:
        return self.names_

    def fit(self, observers: Mapping[str, ObserverInput]) -> "MinimalCoreAlgebra":
        """Calibrate `(mu_m, P_m, Psi_m, A_tilde_m, L_m)` from sample arrays/tensors `(N, D_m)`."""
        if len(observers) < 3:
            raise ValueError(
                f"MinimalCoreAlgebra requires M >= 3 pairwise error-orthogonal observers "
                f"(Limit 2: two-observer barrier); got M={len(observers)}."
            )
        B = resolve_backend(self.device, self.dtype, inputs=observers)
        with B.context():
            names = tuple(observers.keys())
            mats = {m: as_2d_backend(B, observers[m], m) for m in names}
            n_rows = int(mats[names[0]].shape[0])
            if n_rows < 2:
                raise ValueError(f"Need at least 2 samples, got N={n_rows}.")
            for m in names[1:]:
                if int(mats[m].shape[0]) != n_rows:
                    raise ValueError(f"Row mismatch: {names[0]!r} has {n_rows}, {m!r} has {int(mats[m].shape[0])}.")

            denom = float(max(n_rows - self.ddof, 1))
            means_b = {m: B.mean(mats[m], axis=0) for m in names}
            centered = {m: mats[m] - means_b[m][None, :] for m in names}
            means = {m: B.to_numpy(means_b[m]) for m in names}
            cov_blocks: dict[tuple[str, str], np.ndarray] = {}
            for i, mi in enumerate(names):
                for j, mj in enumerate(names):
                    if j >= i:
                        c_ij = B.to_numpy((centered[mi].T @ centered[mj]) / denom)
                        cov_blocks[(mi, mj)] = c_ij
                        cov_blocks[(mj, mi)] = c_ij.T
            self.n_samples_ = n_rows
            return self.fit_from_moments(means=means, cov_blocks=cov_blocks)

    def fit_from_moments(
        self,
        *,
        means: Mapping[str, np.ndarray],
        cov_blocks: Mapping[tuple[str, str], np.ndarray],
    ) -> "MinimalCoreAlgebra":
        """Calibrate directly from exact or sample `(mu_m, Sigma_ij)` blocks (zero iterations, exact over R)."""
        names = tuple(means.keys())
        if len(names) < 3:
            raise ValueError(f"MinimalCoreAlgebra requires M >= 3 observers (Limit 2); got M={len(names)}.")
        mu = {m: np.asarray(means[m], dtype=np.float64).reshape(-1) for m in names}
        dims = {m: int(mu[m].shape[0]) for m in names}
        blocks: dict[tuple[str, str], np.ndarray] = {}
        for mi in names:
            for mj in names:
                if (mi, mj) in cov_blocks:
                    blk = np.asarray(cov_blocks[(mi, mj)], dtype=np.float64)
                elif (mj, mi) in cov_blocks:
                    blk = np.asarray(cov_blocks[(mj, mi)], dtype=np.float64).T
                else:
                    raise KeyError(f"Missing covariance block ({mi!r}, {mj!r}).")
                if blk.shape != (dims[mi], dims[mj]):
                    raise ValueError(f"Block ({mi!r}, {mj!r}) shape {blk.shape} != expected {(dims[mi], dims[mj])}.")
                blocks[(mi, mj)] = 0.5 * (blk + blk.T) if mi == mj else blk

        if self.k_requested is None:
            ranks = []
            for i, mi in enumerate(names):
                for mj in names[i + 1 :]:
                    s = np.linalg.svd(blocks[(mi, mj)], compute_uv=False)
                    if len(s) and s[0] > 0:
                        ranks.append(int(np.sum(s > 1e-6 * s[0])))
            if not ranks or min(ranks) <= 0:
                raise ValueError("Cross-observer covariance blocks are numerically zero; cannot infer K.")
            k_eff = int(min(ranks))
        else:
            k_eff = int(self.k_requested)
            if k_eff < 1:
                raise ValueError(f"k must be >= 1, got {k_eff}.")

        full_rank_obs = [m for m in names if dims[m] >= k_eff]
        if len(full_rank_obs) < 3:
            raise ValueError(
                f"(A2) requires at least 3 observers with D_m >= K={k_eff} to calibrate all observers; "
                f"found {len(full_rank_obs)} ({full_rank_obs})."
            )

        P_map: dict[str, np.ndarray] = {}
        Psi_raw_map: dict[str, np.ndarray] = {}
        Psi_map: dict[str, np.ndarray] = {}
        Psi_inv_map: dict[str, np.ndarray] = {}
        overid_spread: dict[str, float] = {}

        for a in names:
            partners = [m for m in full_rank_obs if m != a]
            estimates: list[np.ndarray] = []
            weights: list[float] = []
            for idx_b in range(len(partners)):
                for idx_c in range(idx_b + 1, len(partners)):
                    b, c = partners[idx_b], partners[idx_c]
                    G, s_cb = truncated_pinv(blocks[(c, b)], k_eff)
                    if len(s_cb) < k_eff or s_cb[k_eff - 1] <= 1e-12 * max(float(s_cb[0]), 1.0):
                        continue
                    P_est = blocks[(a, b)] @ G @ blocks[(c, a)]
                    estimates.append(0.5 * (P_est + P_est.T))
                    weights.append(float(s_cb[k_eff - 1]) ** 2)

            if not estimates:
                raise ValueError(
                    f"No rank-{k_eff} baseline Sigma_cb found for target observer {a!r} (assumption A2/A3 failed)."
                )
            w_arr = np.asarray(weights, dtype=np.float64)
            w_arr = w_arr / np.sum(w_arr)
            P_a = sum(w * E for w, E in zip(w_arr, estimates))
            P_a = 0.5 * (P_a + P_a.T)

            if len(estimates) >= 2:
                diffs = [
                    float(np.linalg.norm(E - P_a, ord="fro")) / max(float(np.linalg.norm(P_a, ord="fro")), 1e-12)
                    for E in estimates
                ]
                overid_spread[a] = float(np.sqrt(np.mean(np.square(diffs))))
            else:
                overid_spread[a] = 0.0

            Psi_raw = 0.5 * ((blocks[(a, a)] - P_a) + (blocks[(a, a)] - P_a).T)
            Psi_a = sym_pd_project(Psi_raw, floor=self.psi_floor) if self.psi_floor > 0 else Psi_raw
            P_map[a] = P_a
            Psi_raw_map[a] = Psi_raw
            Psi_map[a] = Psi_a
            Psi_inv_map[a] = np.linalg.inv(Psi_a)

        if self.anchor_requested is not None:
            if self.anchor_requested not in full_rank_obs:
                raise ValueError(f"Anchor {self.anchor_requested!r} is not a full-rank observer (D >= {k_eff}).")
            anchor = self.anchor_requested
            anchor_rows = select_anchor_rows(P_map[anchor], k_eff)
        else:
            best_anchor = None
            best_rows = None
            best_cond = np.inf
            for cand in full_rank_obs:
                try:
                    rows = select_anchor_rows(P_map[cand], k_eff)
                    cond = float(np.linalg.cond(P_map[cand][np.ix_(rows, rows)]))
                    if cond < best_cond:
                        best_cond, best_anchor, best_rows = cond, cand, rows
                except ValueError:
                    continue
            if best_anchor is None or best_rows is None:
                raise ValueError(f"Could not find an anchor observer with invertible {k_eff}x{k_eff} submatrix of P_b.")
            anchor, anchor_rows = best_anchor, best_rows

        P_b = P_map[anchor]
        Sigma_s_tilde = 0.5 * (P_b[np.ix_(anchor_rows, anchor_rows)] + P_b[np.ix_(anchor_rows, anchor_rows)].T)
        Lambda_0 = np.linalg.inv(Sigma_s_tilde)

        A_map: dict[str, np.ndarray] = {}
        glasses_map: dict[str, np.ndarray] = {}
        for m in names:
            A_m = (P_b[:, anchor_rows] if m == anchor else blocks[(m, anchor)][:, anchor_rows]) @ Lambda_0
            A_map[m] = A_m
            if dims[m] >= k_eff:
                gram = A_m.T @ A_m
                if np.linalg.cond(gram) < 1e12:
                    glasses_map[m] = np.linalg.solve(gram, A_m.T)

        self.names_ = names
        self.dims_ = dims
        self.k_ = k_eff
        self.anchor_ = anchor
        self.anchor_rows_ = anchor_rows
        self.mu_ = mu
        self.sigma_blocks_ = blocks
        self.P_ = P_map
        self.Psi_raw_ = Psi_raw_map
        self.Psi_ = Psi_map
        self.Psi_inv_ = Psi_inv_map
        self.Sigma_s_ = Sigma_s_tilde
        self.Lambda_0_ = Lambda_0
        self.A_ = A_map
        self.glasses_ = glasses_map
        self.overid_spread_ = overid_spread
        return self

    def apply_glasses(self, observer: str, h_m: ObserverInput, *, as_tensor: bool = False) -> Any:
        """Apply rational corrective glasses `L_m (h_m - mu_m)` (Theorem 1.2)."""
        if observer not in self.glasses_:
            raise KeyError(f"Observer {observer!r} does not have full-rank corrective glasses L_m.")
        B = resolve_backend(self.device, self.dtype, inputs=h_m, as_tensor=as_tensor)
        with B.context():
            X = as_2d_backend(B, h_m, observer)
            out = (X - B.asarray(self.mu_[observer])[None, :]) @ B.asarray(self.glasses_[observer]).T
            return B.to_output(out, as_tensor=as_tensor)

    def fuse(
        self,
        observations: Mapping[str, ObserverInput],
        *,
        active_coords: Optional[Mapping[str, Sequence[int]]] = None,
        as_tensor: bool = False,
    ) -> MinimalCoreFusionResult:
        """Precision-weighted fusion (Eq. 4) and exact Woodbury `Delta^2 = regime + conflict` split (Eq. 5)."""
        obs_names = tuple(m for m in observations.keys() if m in self.A_)
        if not obs_names:
            raise ValueError("`observations` contains no calibrated observer names.")
        B = resolve_backend(self.device, self.dtype, inputs=observations, as_tensor=as_tensor)
        with B.context():
            mats = {m: as_2d_backend(B, observations[m], m) for m in obs_names}
            n_rows = int(mats[obs_names[0]].shape[0])
            for m in obs_names[1:]:
                if int(mats[m].shape[0]) != n_rows:
                    raise ValueError(f"Row mismatch in observations: {obs_names[0]!r} vs {m!r}.")

            F_O = B.zeros((self.k_, self.k_))
            rhs = B.zeros((n_rows, self.k_))
            active_parts: list[tuple[Any, Any, Any]] = []

            for m in obs_names:
                Xc = mats[m] - B.asarray(self.mu_[m])[None, :]
                if active_coords is not None and m in active_coords:
                    idx_np = np.asarray(list(active_coords[m]), dtype=np.int64)
                    if len(idx_np) == 0:
                        continue
                    Xc_sub = Xc[:, B.as_int(idx_np)]
                    A_sub = B.asarray(self.A_[m][idx_np, :])
                    Psi_sub_inv = B.asarray(np.linalg.inv(self.Psi_[m][np.ix_(idx_np, idx_np)]))
                else:
                    Xc_sub = Xc
                    A_sub = B.asarray(self.A_[m])
                    Psi_sub_inv = B.asarray(self.Psi_inv_[m])
                AtPinv = A_sub.T @ Psi_sub_inv
                F_O = F_O + AtPinv @ A_sub
                rhs = rhs + Xc_sub @ AtPinv.T
                active_parts.append((Xc_sub, A_sub, Psi_sub_inv))

            lam0_b = B.asarray(self.Lambda_0_)
            Lambda_O = 0.5 * ((lam0_b + F_O) + (lam0_b + F_O).T)
            cov_O = B.inv(Lambda_O)
            s_hat = rhs @ cov_O.T

            F_pinv = B.pinv(0.5 * (F_O + F_O.T), rcond=1e-12)
            s_tilde = rhs @ F_pinv.T
            regime_mat = 0.5 * ((F_O - F_O @ cov_O @ F_O) + (F_O - F_O @ cov_O @ F_O).T)
            regime_sq = B.clip(B.sum((s_tilde @ regime_mat) * s_tilde, axis=1), min_val=0.0)

            conflict_sq = B.zeros(n_rows)
            for Xc_sub, A_sub, Psi_sub_inv in active_parts:
                r_tilde = Xc_sub - s_tilde @ A_sub.T
                conflict_sq = conflict_sq + B.sum((r_tilde @ Psi_sub_inv) * r_tilde, axis=1)
            conflict_sq = B.clip(conflict_sq, min_val=0.0)
            delta_sq = regime_sq + conflict_sq

            return MinimalCoreFusionResult(
                state=B.to_output(s_hat, as_tensor=as_tensor),
                posterior_cov=B.to_output(cov_O, as_tensor=as_tensor),
                precision=B.to_output(Lambda_O, as_tensor=as_tensor),
                delta_sq=B.to_output(delta_sq, as_tensor=as_tensor),
                regime_sq=B.to_output(regime_sq, as_tensor=as_tensor),
                conflict_sq=B.to_output(conflict_sq, as_tensor=as_tensor),
                observed=obs_names,
            )

    def harmonize(
        self,
        observations: Mapping[str, ObserverInput],
        *,
        target: str,
        active_coords: Optional[Mapping[str, Sequence[int]]] = None,
        as_tensor: bool = False,
    ) -> Any:
        """Predict reference observer `target` coordinates `mu_target + A_target hat_s_O` (Eq. 6)."""
        if target not in self.A_:
            raise KeyError(f"Unknown target observer {target!r}.")
        B = resolve_backend(self.device, self.dtype, inputs=observations, as_tensor=as_tensor)
        with B.context():
            fused = self.fuse(observations, active_coords=active_coords, as_tensor=B.is_torch)
            state_b = B.asarray(fused.state)
            out = B.asarray(self.mu_[target])[None, :] + state_b @ B.asarray(self.A_[target]).T
            return B.to_output(out, as_tensor=as_tensor)

    def denoise_solo(self, observer: str, h_m: ObserverInput, *, as_tensor: bool = False) -> Any:
        """Basis-free solo Wiener self-denoising `mu_m + P_m Sigma_mm^{-1} (h_m - mu_m)` (Section 3.2)."""
        if observer not in self.P_:
            raise KeyError(f"Unknown observer {observer!r}.")
        B = resolve_backend(self.device, self.dtype, inputs=h_m, as_tensor=as_tensor)
        with B.context():
            X = as_2d_backend(B, h_m, observer)
            W = B.asarray(self.P_[observer] @ np.linalg.inv(self.sigma_blocks_[(observer, observer)]))
            mu_b = B.asarray(self.mu_[observer])[None, :]
            out = mu_b + (X - mu_b) @ W.T
            return B.to_output(out, as_tensor=as_tensor)

    def fit_readout(self, observations_tr: Mapping[str, ObserverInput], y_tr: Any) -> MinimalCoreReadout:
        """Closed-form EIV target readout from input-only fused states `hat_s_tr` (Eq. 7)."""
        B = resolve_backend(self.device, self.dtype, inputs=(observations_tr, y_tr))
        with B.context():
            fused = self.fuse(observations_tr, as_tensor=False)
            Y = B.to_numpy(as_2d_backend(B, y_tr, "y_tr"))
            if Y.shape[0] != fused.state.shape[0]:
                raise ValueError(f"Target rows {Y.shape[0]} != observation rows {fused.state.shape[0]}.")
            n = Y.shape[0]
            denom = float(max(n - self.ddof, 1))
            mu_y = Y.mean(axis=0)
            Yc = Y - mu_y[None, :]
            Sc = fused.state - fused.state.mean(axis=0, keepdims=True)
            cov_shat = (Sc.T @ Sc) / denom
            cov_y_shat = (Yc.T @ Sc) / denom
            A_y = cov_y_shat @ np.linalg.pinv(cov_shat, rcond=1e-12)
            resid = Yc - Sc @ A_y.T
            Psi_y = (resid.T @ resid) / denom - A_y @ fused.posterior_cov @ A_y.T
            return MinimalCoreReadout(
                A_y=A_y,
                mu_y=mu_y,
                Psi_y=0.5 * (Psi_y + Psi_y.T),
                train_subset=fused.observed,
                method="fused_eiv",
            )

    def predict_readout(
        self,
        readout: MinimalCoreReadout,
        observations: Mapping[str, ObserverInput],
        *,
        active_coords: Optional[Mapping[str, Sequence[int]]] = None,
        as_tensor: bool = False,
    ) -> MinimalCorePrediction:
        """Deploy EIV target readout on any subset `O` with exact error covariance `A_y Lambda_O^{-1} A_y^T + Psi_y`."""
        B = resolve_backend(self.device, self.dtype, inputs=observations, as_tensor=as_tensor)
        with B.context():
            fused = self.fuse(observations, active_coords=active_coords, as_tensor=as_tensor)
            s_b = B.asarray(fused.state)
            cov_s_b = B.asarray(fused.posterior_cov)
            ay_b = B.asarray(readout.A_y)
            mean_b = B.asarray(readout.mu_y)[None, :] + s_b @ ay_b.T
            cov_b = ay_b @ cov_s_b @ ay_b.T + B.clip(B.asarray(readout.Psi_y), min_val=0.0)
            cov_b = 0.5 * (cov_b + cov_b.T)
            std_b = B.sqrt(B.clip(B.diag_vec(cov_b), min_val=0.0))
            return MinimalCorePrediction(
                mean=B.to_output(mean_b, as_tensor=as_tensor),
                cov=B.to_output(cov_b, as_tensor=as_tensor),
                std=B.to_output(std_b, as_tensor=as_tensor),
                fusion=fused,
            )

    def save_npz(self, path: Union[str, Path]) -> None:
        """Persist calibrated `MinimalCoreAlgebra` to `.npz` (`allow_pickle=False`)."""
        if not self.names_:
            raise RuntimeError("Call `.fit()` before `.save_npz()`.")
        arrays: dict[str, np.ndarray] = {"anchor_rows": self.anchor_rows_}
        for i, m in enumerate(self.names_):
            arrays[f"mu_{i}"] = self.mu_[m]
            for j, mj in enumerate(self.names_):
                arrays[f"blk_{i}_{j}"] = self.sigma_blocks_[(m, mj)]
        meta = {
            "model_type": "MinimalCoreAlgebra",
            "version": 1,
            "k_requested": self.k_requested,
            "anchor_requested": self.anchor_requested,
            "psi_floor": self.psi_floor,
            "ddof": self.ddof,
            "names": list(self.names_),
            "n_samples": self.n_samples_,
        }
        arrays["__meta_utf8__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        np.savez_compressed(str(path), **arrays)

    @classmethod
    def load_npz(
        cls,
        path: Union[str, Path],
        *,
        device: Optional[Any] = None,
        dtype: Any = "float64",
    ) -> "MinimalCoreAlgebra":
        """Load a calibrated `MinimalCoreAlgebra` archive (`allow_pickle=False`)."""
        with np.load(str(path), allow_pickle=False) as npz:
            meta = json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8"))
            if meta.get("model_type") != "MinimalCoreAlgebra":
                raise ValueError(f"Expected MinimalCoreAlgebra archive, got {meta.get('model_type')!r}.")
            names = [str(x) for x in meta["names"]]
            means = {m: np.asarray(npz[f"mu_{i}"], dtype=np.float64) for i, m in enumerate(names)}
            blocks = {
                (mi, mj): np.asarray(npz[f"blk_{i}_{j}"], dtype=np.float64)
                for i, mi in enumerate(names)
                for j, mj in enumerate(names)
            }
            obj = cls(
                k=meta["k_requested"],
                anchor=meta["anchor_requested"],
                psi_floor=float(meta["psi_floor"]),
                ddof=int(meta["ddof"]),
                device=device,
                dtype=dtype,
            )
            obj.n_samples_ = int(meta.get("n_samples", 0))
            return obj.fit_from_moments(means=means, cov_blocks=blocks)


def fit_minimal_core(
    observers: Mapping[str, ObserverInput],
    *,
    k: Optional[int] = None,
    anchor: Optional[str] = None,
    psi_floor: float = 1e-9,
    ddof: int = 1,
    device: Optional[Any] = None,
    dtype: Any = "float64",
) -> MinimalCoreAlgebra:
    """Convenience constructor fitting `MinimalCoreAlgebra` in closed form."""
    return MinimalCoreAlgebra(
        k=k, anchor=anchor, psi_floor=psi_floor, ddof=ddof, device=device, dtype=dtype
    ).fit(observers)
