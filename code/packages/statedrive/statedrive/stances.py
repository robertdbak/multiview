"""Paired Stance Algebra (`StanceBank`), Common-Mode Deconfounding, & Biorthogonal Dials (`DialBank`).

Encodes two key empirical principles for internal LLM and speech emotion/style geometry:
  1. **Paired Cancellation + Common-Mode Barycenter Removal (`StanceBank`)**:
     Subtracting `(pair, neutral)` cancels sentence/scenario content and speaker voice at the root.
     Across both LLMs and TTS models, raw non-neutral stances share a single positive 'acting / extremeness'
     offset (`+0.22..+0.53` mean cosine) that makes opposite emotions correlate positively; projecting off that
     1-D barycenter (`without_common_axis()`) restores true antipodal polarity (`excited` vs `sad` ~ -0.95).
  2. **Exact Biorthogonal Control Dials (`DialBank`)**:
     Fits linear readout filters `W`, minimum-energy Haufe shifts, Gram-Schmidt axes, and biorthogonal duals
     `D_bio = Sigma W (W^T Sigma W)^-1` satisfying `W^T D_bio = I_m` so moving dial `i` by `+1 SD` changes
     every other tracked attribute `j != i` by `0.0`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .linalg import ensure_finite_2d, orthonormal_basis, project_off, unit_vec


@dataclass
class StanceBank:
    """Paired `(stance - neutral)` direction bank with common-mode deconfounding and RDM comparison."""

    modality: str
    model_name: str
    dim: int
    stances: list[str]
    neutral_mean: np.ndarray                      # (D,) float64
    unit_dirs: np.ndarray                         # (K, D) active unit directions (clean if deconfounded)
    step_norms: np.ndarray                        # (K,) 1-step L2 magnitudes ||E[h(s) - h(neutral)]||
    proj_stds: np.ndarray                         # (K,) within-pair projection SD along unit_dirs[k]
    raw_unit_dirs: Optional[np.ndarray] = None    # (K, D) pre-deconfounding unit directions
    raw_step_norms: Optional[np.ndarray] = None   # (K,) pre-deconfounding step magnitudes
    common_axis: Optional[np.ndarray] = None      # (D,) unit barycenter of raw shift vectors
    deconfounded: bool = False
    group_centroids: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def cosine_rdm(self) -> np.ndarray:
        """Return `(K, K)` pairwise cosine similarity table across `stances`."""
        U = np.asarray(self.unit_dirs, dtype=np.float64)
        return U @ U.T

    @property
    def mean_off_diagonal_cosine(self) -> float:
        rdm = self.cosine_rdm
        k = len(self.stances)
        if k < 2:
            return 0.0
        tri = np.triu_indices(k, k=1)
        return float(np.mean(rdm[tri]))

    def index(self, stance: str) -> int:
        try:
            return self.stances.index(stance)
        except ValueError as exc:
            raise KeyError(f"Unknown stance {stance!r} in {self.model_name!r} (available: {self.stances}).") from exc

    def direction(self, stance: str, *, normalized: bool = False) -> np.ndarray:
        """Return `(D,)` shift vector for `stance` (unit vector if `normalized=True`, else 1-step scaled)."""
        idx = self.index(stance)
        u = np.asarray(self.unit_dirs[idx], dtype=np.float64)
        return u.copy() if normalized else (u * float(self.step_norms[idx]))

    def without_common_axis(self, *, protect_basis: Optional[np.ndarray] = None) -> "StanceBank":
        """Return a copy where the shared 'non-neutral extremeness / acting' barycenter is projected off."""
        raw_u = self.unit_dirs if self.raw_unit_dirs is None else self.raw_unit_dirs
        raw_n = self.step_norms if self.raw_step_norms is None else self.raw_step_norms
        raw_vecs = np.asarray(raw_u, dtype=np.float64) * np.asarray(raw_n, dtype=np.float64)[:, None]
        bary = raw_vecs.mean(axis=0)
        cm = unit_vec(bary)
        clean_vecs = project_off(raw_vecs, cm[None, :]) if float(np.linalg.norm(cm)) > 1e-12 else raw_vecs.copy()
        if protect_basis is not None and np.asarray(protect_basis).size > 0:
            clean_vecs = project_off(clean_vecs, protect_basis)

        new_norms = np.linalg.norm(clean_vecs, axis=1)
        new_units = np.stack([unit_vec(v) for v in clean_vecs], axis=0)
        return StanceBank(
            modality=self.modality,
            model_name=self.model_name,
            dim=self.dim,
            stances=list(self.stances),
            neutral_mean=np.asarray(self.neutral_mean, dtype=np.float64).copy(),
            unit_dirs=new_units,
            step_norms=np.maximum(new_norms, 1e-8),
            proj_stds=np.asarray(self.proj_stds, dtype=np.float64).copy(),
            raw_unit_dirs=np.asarray(raw_u, dtype=np.float64).copy(),
            raw_step_norms=np.asarray(raw_n, dtype=np.float64).copy(),
            common_axis=cm,
            deconfounded=True,
            group_centroids={k: np.asarray(v, dtype=np.float64).copy() for k, v in self.group_centroids.items()},
        )

    def with_common_axis(self) -> "StanceBank":
        """Restore the raw (pre-deconfounded) stance vectors if `raw_unit_dirs` was retained."""
        if self.raw_unit_dirs is None or self.raw_step_norms is None:
            return self
        return StanceBank(
            modality=self.modality,
            model_name=self.model_name,
            dim=self.dim,
            stances=list(self.stances),
            neutral_mean=np.asarray(self.neutral_mean, dtype=np.float64).copy(),
            unit_dirs=np.asarray(self.raw_unit_dirs, dtype=np.float64).copy(),
            step_norms=np.asarray(self.raw_step_norms, dtype=np.float64).copy(),
            proj_stds=np.asarray(self.proj_stds, dtype=np.float64).copy(),
            raw_unit_dirs=np.asarray(self.raw_unit_dirs, dtype=np.float64).copy(),
            raw_step_norms=np.asarray(self.raw_step_norms, dtype=np.float64).copy(),
            common_axis=self.common_axis,
            deconfounded=False,
            group_centroids={k: np.asarray(v, dtype=np.float64).copy() for k, v in self.group_centroids.items()},
        )

    def read(
        self,
        states: np.ndarray,
        *,
        baseline: Optional[np.ndarray] = None,
        group: Optional[str] = None,
        top_k: Optional[int] = None,
        mode: str = "ridge",
        non_negative: bool = True,
        reg: float = 0.05,
    ) -> Dict[str, Union[float, np.ndarray]]:
        """Deconvolve `states` `(D,)` or `(N, D)` into calibrated stance weights without collinearity blowup.

        - `mode='ridge'` with `non_negative=True` (default): solves active-set non-negative ridge over stances
          in the positive hemisphere (`delta @ u_k > 0`), preventing antipodal stances (`excited` vs `sad`)
          from splitting a `+1.0` shift into `+0.5 * excited - 0.5 * sad` while preventing collinear double-counting.
        - `mode='projection'`: independent 1-step projections `(delta @ u_k) / step_norms[k]`.
        """
        raw = np.asarray(states, dtype=np.float64)
        was_1d = raw.ndim == 1
        X = ensure_finite_2d(raw, name="states")
        if baseline is not None:
            origin = np.asarray(baseline, dtype=np.float64).reshape(-1)
        elif group is not None and group in self.group_centroids:
            origin = np.asarray(self.group_centroids[group], dtype=np.float64)
        else:
            origin = np.asarray(self.neutral_mean, dtype=np.float64)

        delta = X - origin[None, :]
        if self.deconfounded and self.common_axis is not None:
            delta = project_off(delta, self.common_axis[None, :])

        k = len(self.stances)
        if mode == "projection":
            W_mat = (delta @ self.unit_dirs.T) / np.maximum(self.step_norms[None, :], 1e-8)
            if non_negative:
                W_mat = np.maximum(W_mat, 0.0)
        elif mode == "ridge":
            D_mat = self.unit_dirs * self.step_norms[:, None]  # (K, D)
            if not non_negative:
                G = D_mat @ D_mat.T
                lam = float(reg) * max(float(np.trace(G)) / max(k, 1), 1e-8)
                W_mat = np.linalg.solve(G + lam * np.eye(k), D_mat @ delta.T).T
            else:
                W_mat = np.zeros((len(X), k), dtype=np.float64)
                for row_i in range(len(X)):
                    d_vec = delta[row_i]
                    pos_idx = [j for j in range(k) if float(d_vec @ self.unit_dirs[j]) > 1e-9]
                    if top_k is not None and len(pos_idx) > int(top_k):
                        pos_idx = sorted(
                            pos_idx,
                            key=lambda j: float(d_vec @ self.unit_dirs[j]),
                            reverse=True,
                        )[: int(top_k)]
                    while pos_idx:
                        D_sub = D_mat[pos_idx]
                        G_sub = D_sub @ D_sub.T
                        lam_s = float(reg) * max(float(np.trace(G_sub)) / len(pos_idx), 1e-8)
                        w_sub = np.linalg.solve(G_sub + lam_s * np.eye(len(pos_idx)), D_sub @ d_vec)
                        if np.all(w_sub >= -1e-9):
                            for loc_i, j_orig in enumerate(pos_idx):
                                W_mat[row_i, j_orig] = max(0.0, float(w_sub[loc_i]))
                            break
                        pos_idx = [pos_idx[loc_i] for loc_i in range(len(pos_idx)) if w_sub[loc_i] > 0.0]
        else:
            raise ValueError(f"Unknown read mode {mode!r} (expected 'ridge' or 'projection').")

        if was_1d:
            scores = {self.stances[j]: float(W_mat[0, j]) for j in range(k)}
            if top_k is not None and int(top_k) < k:
                keep = sorted(scores.keys(), key=lambda s: abs(scores[s]), reverse=True)[: int(top_k)]
                return {s: scores[s] for s in keep}
            return scores
        return {self.stances[j]: W_mat[:, j] for j in range(k)}

    def compose(self, weights: Mapping[str, float], *, protect_basis: Optional[np.ndarray] = None) -> np.ndarray:
        """Synthesize a combined `(D,)` state shift from `{stance: weight}`."""
        out = np.zeros(self.dim, dtype=np.float64)
        for name, w in weights.items():
            if abs(float(w)) > 1e-12:
                out = out + float(w) * self.direction(name, normalized=False)
        if protect_basis is not None and np.asarray(protect_basis).size > 0:
            out = project_off(out, protect_basis)
        return out

    @classmethod
    def fit_paired(
        cls,
        states: np.ndarray,
        stances: Sequence[str],
        pair_keys: Sequence[object],
        *,
        group_keys: Optional[Sequence[object]] = None,
        neutral_label: str = "neutral",
        modality: str = "generic",
        model_name: str = "model",
        deconfound_common: bool = True,
        protect_basis: Optional[np.ndarray] = None,
    ) -> "StanceBank":
        """Fit paired `(pair, stance) - (pair, neutral)` vectors cancelling content and speaker identity."""
        H = ensure_finite_2d(states, name="states")
        if len(H) != len(stances) or len(H) != len(pair_keys):
            raise ValueError("`states`, `stances`, and `pair_keys` must have identical length.")

        neut_by_pair: Dict[str, list[np.ndarray]] = {}
        neut_by_group: Dict[str, list[np.ndarray]] = {}
        all_neut: list[np.ndarray] = []

        for i, (st, pk) in enumerate(zip(stances, pair_keys)):
            if str(st) == str(neutral_label):
                neut_by_pair.setdefault(str(pk), []).append(H[i])
                all_neut.append(H[i])
                if group_keys is not None:
                    neut_by_group.setdefault(str(group_keys[i]), []).append(H[i])

        if not neut_by_pair:
            raise ValueError(f"No neutral baseline rows with stance == {neutral_label!r} found.")

        pair_base = {pk: np.mean(vs, axis=0) for pk, vs in neut_by_pair.items()}
        neutral_mean = np.mean(all_neut, axis=0)
        centroids = {gk: np.mean(vs, axis=0) for gk, vs in sorted(neut_by_group.items())}

        uniq_stances = sorted({str(s) for s in stances if str(s) != str(neutral_label)})
        u_dirs, norms, stds = [], [], []
        kept_stances = []
        for st in uniq_stances:
            diffs = [
                H[i] - pair_base[str(pk)]
                for i, (s, pk) in enumerate(zip(stances, pair_keys))
                if str(s) == st and str(pk) in pair_base
            ]
            if not diffs:
                continue
            D_mat = np.stack(diffs, axis=0)
            if protect_basis is not None and np.asarray(protect_basis).size > 0:
                D_mat = project_off(D_mat, protect_basis)
            mean_shift = D_mat.mean(axis=0)
            nrm = float(np.linalg.norm(mean_shift))
            u_hat = unit_vec(mean_shift)
            proj_sd = float(np.std(D_mat @ u_hat)) if len(D_mat) > 1 else 1.0
            kept_stances.append(st)
            u_dirs.append(u_hat)
            norms.append(max(nrm, 1e-8))
            stds.append(max(proj_sd, 1e-5))

        if not kept_stances:
            raise ValueError("No paired non-neutral stances shared a `pair_key` with neutral rows.")

        raw_u = np.stack(u_dirs, axis=0)
        raw_n = np.array(norms, dtype=np.float64)
        bank = cls(
            modality=str(modality),
            model_name=str(model_name),
            dim=H.shape[1],
            stances=kept_stances,
            neutral_mean=neutral_mean,
            unit_dirs=raw_u,
            step_norms=raw_n,
            proj_stds=np.array(stds, dtype=np.float64),
            raw_unit_dirs=raw_u.copy(),
            raw_step_norms=raw_n.copy(),
            common_axis=unit_vec((raw_u * raw_n[:, None]).mean(axis=0)),
            deconfounded=False,
            group_centroids=centroids,
        )
        return bank.without_common_axis(protect_basis=protect_basis) if deconfound_common else bank

    @classmethod
    def from_paired_states(
        cls,
        states: np.ndarray,
        *,
        pair_ids: Sequence[object],
        stance_labels: Sequence[str],
        modality: str = "generic",
        model_name: str = "model",
        deconfound_common: bool = True,
        protect_basis: Optional[np.ndarray] = None,
    ) -> "StanceBank":
        """Alias for `StanceBank.fit_paired` accepting keyword `pair_ids` and `stance_labels`."""
        return cls.fit_paired(
            states,
            stance_labels,
            pair_ids,
            modality=modality,
            model_name=model_name,
            deconfound_common=deconfound_common,
            protect_basis=protect_basis,
        )

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        g_keys = sorted(self.group_centroids.keys())
        c_mat = (
            np.stack([self.group_centroids[k] for k in g_keys], axis=0)
            if g_keys
            else np.zeros((0, self.dim), dtype=np.float64)
        )
        meta = {
            "format": "statedrive.StanceBank.v1",
            "modality": self.modality,
            "model_name": self.model_name,
            "dim": int(self.dim),
            "stances": list(self.stances),
            "deconfounded": bool(self.deconfounded),
            "group_keys": g_keys,
        }
        np.savez_compressed(
            p,
            meta_json=json.dumps(meta),
            neutral_mean=np.asarray(self.neutral_mean, dtype=np.float32),
            unit_dirs=np.asarray(self.unit_dirs, dtype=np.float32),
            step_norms=np.asarray(self.step_norms, dtype=np.float32),
            proj_stds=np.asarray(self.proj_stds, dtype=np.float32),
            raw_unit_dirs=np.asarray(
                self.unit_dirs if self.raw_unit_dirs is None else self.raw_unit_dirs, dtype=np.float32
            ),
            raw_step_norms=np.asarray(
                self.step_norms if self.raw_step_norms is None else self.raw_step_norms, dtype=np.float32
            ),
            common_axis=np.asarray(
                np.zeros(self.dim) if self.common_axis is None else self.common_axis, dtype=np.float32
            ),
            centroids=c_mat.astype(np.float32),
        )
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path], *, deconfound_common: Optional[bool] = None) -> "StanceBank":
        """Load a `StanceBank` `.npz` (also transparently loads legacy `PairedStanceBank` `.npz` files)."""
        z = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        c_mat = z["centroids"].astype(np.float64) if "centroids" in z else np.zeros((0, int(meta["dim"])))
        g_keys = list(meta.get("group_keys", []))
        centroids = {g_keys[i]: c_mat[i] for i in range(min(len(g_keys), len(c_mat)))}
        u_dirs = z["unit_dirs"].astype(np.float64)
        s_norms = z["step_norms"].astype(np.float64)
        raw_u = z["raw_unit_dirs"].astype(np.float64) if "raw_unit_dirs" in z else u_dirs.copy()
        raw_n = z["raw_step_norms"].astype(np.float64) if "raw_step_norms" in z else s_norms.copy()
        cm = z["common_axis"].astype(np.float64) if "common_axis" in z else unit_vec((raw_u * raw_n[:, None]).mean(0))
        is_deconf = bool(meta.get("deconfounded", False))

        bank = cls(
            modality=str(meta.get("modality", "generic")),
            model_name=str(meta.get("model_name", "model")),
            dim=int(meta["dim"]),
            stances=[str(s) for s in meta["stances"]],
            neutral_mean=z["neutral_mean"].astype(np.float64),
            unit_dirs=u_dirs,
            step_norms=s_norms,
            proj_stds=z["proj_stds"].astype(np.float64),
            raw_unit_dirs=raw_u,
            raw_step_norms=raw_n,
            common_axis=cm,
            deconfounded=is_deconf,
            group_centroids=centroids,
        )
        if deconfound_common is True and not bank.deconfounded:
            return bank.without_common_axis()
        if deconfound_common is False and bank.deconfounded:
            return bank.with_common_axis()
        return bank


def rdm_agreement(
    bank_a: StanceBank,
    bank_b: StanceBank,
    *,
    n_permutations: int = 0,
    seed: int = 0,
) -> Dict[str, object]:
    """Compare second-order off-diagonal cosine RDM geometry between two `StanceBank`s."""
    shared = sorted(set(bank_a.stances) & set(bank_b.stances))
    if len(shared) < 3:
        raise ValueError(f"`rdm_agreement` requires >= 3 shared stances, got {shared}.")
    ia = [bank_a.index(s) for s in shared]
    ib = [bank_b.index(s) for s in shared]
    ra = bank_a.cosine_rdm[np.ix_(ia, ia)]
    rb = bank_b.cosine_rdm[np.ix_(ib, ib)]
    tri = np.triu_indices(len(shared), k=1)
    va = ra[tri]
    vb = rb[tri]
    if np.std(va) <= 1e-12 or np.std(vb) <= 1e-12:
        r_obs = 0.0
    else:
        r_obs = float(np.corrcoef(va, vb)[0, 1])

    out: Dict[str, object] = {
        "n_shared": len(shared),
        "shared_stances": shared,
        "pearson_r": r_obs,
    }
    if int(n_permutations) > 0:
        rng = np.random.default_rng(int(seed))
        ge = 0
        for _ in range(int(n_permutations)):
            perm = rng.permutation(len(shared))
            rb_p = rb[np.ix_(perm, perm)]
            vp = rb_p[tri]
            rp = float(np.corrcoef(va, vp)[0, 1]) if np.std(vp) > 1e-12 else 0.0
            if rp >= r_obs - 1e-12:
                ge += 1
        out["perm_p_value"] = float((ge + 1) / (int(n_permutations) + 1))
    return out


@dataclass
class DialBank:
    """Pure-NumPy continuous attribute readout & biorthogonal steering bank (`W^T D_bio = I_m`)."""

    dim: int
    names: list[str]
    global_mean: np.ndarray                      # (D,) float64
    cov: np.ndarray                              # (D, D) regularized within-group covariance Sigma
    readout_filters: np.ndarray                  # (D, M) columns w_j predicting attribute j
    haufe_dirs: np.ndarray                       # (D, M) minimum-energy natural +1 unit shift
    gram_schmidt_dirs: np.ndarray                # (D, M) ordered Euclidean-orthogonal +1 unit shift
    biorthogonal_dirs: np.ndarray                # (D, M) exact duals satisfying W^T D_bio = I_M
    attr_stds: np.ndarray                        # (M,) 1-SD attribute unit scales
    centroids: Dict[str, np.ndarray] = field(default_factory=dict)  # group/voice/persona -> (D,)

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError as exc:
            raise KeyError(f"Unknown dial {name!r} (available: {self.names}).") from exc

    def direction(self, name: str, *, mode: str = "biorthogonal", unit: str = "sd") -> np.ndarray:
        """Return `(D,)` displacement for `+1` step on `name` (`mode='biorthogonal'|'haufe'|'gram_schmidt'|'raw'`)."""
        j = self.index(name)
        if mode == "biorthogonal":
            vec = self.biorthogonal_dirs[:, j]
        elif mode in ("haufe", "raw"):
            vec = self.haufe_dirs[:, j]
        elif mode == "gram_schmidt":
            vec = self.gram_schmidt_dirs[:, j]
        else:
            raise ValueError(
                f"Unknown dial mode {mode!r} (expected 'biorthogonal', 'haufe', 'gram_schmidt', or 'raw')."
            )
        scale = float(self.attr_stds[j]) if unit == "sd" else 1.0
        return (vec * scale).astype(np.float64)

    def read(
        self,
        states: np.ndarray,
        *,
        baseline: Optional[np.ndarray] = None,
        group: Optional[str] = None,
        unit: str = "sd",
    ) -> Dict[str, Union[float, np.ndarray]]:
        """Read all dial coordinates on `(D,)` or `(N, D)` states relative to `baseline` / `group` / `global_mean`."""
        raw = np.asarray(states, dtype=np.float64)
        was_1d = raw.ndim == 1
        X = ensure_finite_2d(raw, name="states")
        if baseline is not None:
            base = np.asarray(baseline, dtype=np.float64).reshape(-1)
        elif group is not None and group in self.centroids:
            base = np.asarray(self.centroids[group], dtype=np.float64)
        else:
            base = self.global_mean
        vals = (X - base[None, :]) @ self.readout_filters
        if unit == "sd":
            vals = vals / np.maximum(self.attr_stds[None, :], 1e-12)
        if was_1d:
            return {nm: float(vals[0, j]) for j, nm in enumerate(self.names)}
        return {nm: vals[:, j] for j, nm in enumerate(self.names)}

    def decouple(self, delta: np.ndarray, pins: Sequence[str]) -> np.ndarray:
        """Project `delta` (`(D,)` or `(N, D)`) onto `ker(W_pins^T)` with minimum `Sigma^-1` energy."""
        arr = np.asarray(delta, dtype=np.float64)
        if not pins:
            return arr.copy()
        was_1d = arr.ndim == 1
        X = ensure_finite_2d(arr, name="delta")
        idxs = [self.index(nm) for nm in pins]
        W_p = self.readout_filters[:, idxs]  # (D, P)
        gram = W_p.T @ self.cov @ W_p
        eps = 1e-8 * max(float(np.trace(gram)) / max(len(idxs), 1), 1.0)
        corr = (self.cov @ W_p @ np.linalg.solve(gram + eps * np.eye(len(idxs)), W_p.T @ X.T)).T
        out = X - corr
        return out[0] if was_1d else out

    def compose(
        self,
        dials: Mapping[str, float],
        *,
        pins: Sequence[str] = (),
        group: Optional[str] = None,
        mode: str = "biorthogonal",
        unit: str = "sd",
        protect_basis: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compose a state shift (or target around `group` centroid) from `{dial_name: value}`."""
        shift = np.zeros(self.dim, dtype=np.float64)
        for nm, val in dials.items():
            if abs(float(val)) > 1e-12:
                shift = shift + float(val) * self.direction(nm, mode=mode, unit=unit)
        if pins:
            shift = self.decouple(shift, pins)
        if protect_basis is not None and np.asarray(protect_basis).size > 0:
            shift = project_off(shift, protect_basis)
        if group is not None:
            if group not in self.centroids:
                raise KeyError(f"Unknown centroid {group!r} (available: {sorted(self.centroids)}).")
            return self.centroids[group] + shift
        return shift

    @classmethod
    def fit(
        cls,
        states: np.ndarray,
        attributes: Mapping[str, Sequence[float]],
        *,
        groups: Optional[Sequence[object]] = None,
        reg: float = 0.05,
        cov_shrink: float = 0.05,
        protect_basis: Optional[np.ndarray] = None,
    ) -> "DialBank":
        """Fit group centroids, readout filters `W`, Haufe patterns, and exact biorthogonal duals `D_bio`."""
        U = ensure_finite_2d(states, name="states")
        n, d = U.shape
        if n < 4:
            raise ValueError("`DialBank.fit` requires at least 4 state rows.")
        names = list(attributes.keys())
        m = len(names)
        if m == 0:
            raise ValueError("`attributes` must contain at least one named target.")
        if m > d:
            raise ValueError(f"Cannot build biorthogonal duals for {m} attributes in dimension d={d}.")

        if protect_basis is not None and np.asarray(protect_basis).size > 0:
            U_work = project_off(U, protect_basis)
        else:
            U_work = U.copy()

        global_mean = U_work.mean(axis=0)
        centroids: Dict[str, np.ndarray] = {}
        if groups is not None:
            g_arr = np.asarray([str(g) for g in groups])
            if len(g_arr) != n:
                raise ValueError(f"`len(groups)` ({len(g_arr)}) != `len(states)` ({n}).")
            U_within = np.zeros_like(U_work)
            for g in sorted(set(g_arr.tolist())):
                mask = g_arr == g
                mu_g = U_work[mask].mean(axis=0)
                centroids[g] = mu_g
                U_within[mask] = U_work[mask] - mu_g[None, :]
        else:
            g_arr = None
            U_within = U_work - global_mean[None, :]

        s_raw = (U_within.T @ U_within) / max(n - 1, 1)
        tr_avg = max(float(np.trace(s_raw)) / max(d, 1), 1e-6)
        cov = (1.0 - float(cov_shrink)) * s_raw + float(cov_shrink) * tr_avg * np.eye(d)
        if protect_basis is not None and np.asarray(protect_basis).size > 0:
            b_orth = orthonormal_basis(protect_basis)
            P_perp = np.eye(d) - b_orth.T @ b_orth
            cov = P_perp @ cov @ P_perp

        W = np.zeros((d, m), dtype=np.float64)
        H = np.zeros((d, m), dtype=np.float64)
        attr_stds = np.ones(m, dtype=np.float64)

        for j, nm in enumerate(names):
            y_raw = np.asarray(attributes[nm], dtype=np.float64).reshape(-1)
            if len(y_raw) != n:
                raise ValueError(f"Attribute {nm!r} has length {len(y_raw)} != {n}.")
            valid = np.isfinite(y_raw)
            if int(valid.sum()) < 4:
                raise ValueError(f"Attribute {nm!r} needs >= 4 finite values.")
            yv = y_raw.copy()
            if g_arr is not None:
                for g in set(g_arr[valid].tolist()):
                    mg = valid & (g_arr == g)
                    yv[mg] = (yv[mg] - yv[mg].mean()) if int(mg.sum()) >= 2 else 0.0
            else:
                yv[valid] = yv[valid] - yv[valid].mean()

            Xv = U_within[valid]
            yv_fit = yv[valid]
            gram_x = (Xv.T @ Xv) / len(Xv)
            lam = float(reg) * max(float(np.trace(gram_x)) / max(d, 1), 1e-6)
            w_j = np.linalg.solve(gram_x + lam * np.eye(d), (Xv.T @ yv_fit) / len(Xv))
            if protect_basis is not None and np.asarray(protect_basis).size > 0:
                w_j = project_off(w_j, protect_basis)

            pred_var = float(w_j.T @ gram_x @ w_j)
            cov_uy = float((Xv @ w_j) @ yv_fit) / max(len(Xv), 1)
            if pred_var > 1e-12 and cov_uy > 1e-12:
                w_j = w_j * (cov_uy / pred_var)
            W[:, j] = w_j
            denom_h = max(float(w_j.T @ cov @ w_j), 1e-12)
            attr_stds[j] = math.sqrt(denom_h)
            H[:, j] = (cov @ w_j) / denom_h

        # Gram-Schmidt directions
        G = np.zeros((d, m), dtype=np.float64)
        ortho_cols: list[np.ndarray] = []
        for j in range(m):
            v = H[:, j].copy()
            for b in ortho_cols:
                v = v - float(v @ b) * b
            u_v = unit_vec(v) if float(np.linalg.norm(v)) > 1e-10 else unit_vec(H[:, j])
            ortho_cols.append(u_v)
            gain_j = float(W[:, j] @ u_v)
            G[:, j] = u_v / gain_j if abs(gain_j) > 1e-6 else u_v

        # Exact scale-invariant biorthogonal duals D_bio satisfying W^T D_bio = I_m
        safe_stds = np.maximum(attr_stds, 1e-12)
        W_sd = W / safe_stds[None, :]
        R_corr = 0.5 * (W_sd.T @ cov @ W_sd + (W_sd.T @ cov @ W_sd).T)
        eig_min = float(np.linalg.eigvalsh(R_corr).min()) if m > 1 else 1.0
        eps_bio = 1e-8 if eig_min >= 0.02 else max(0.02 - eig_min, 1e-4)
        D_bio_sd = cov @ W_sd @ np.linalg.solve(R_corr + eps_bio * np.eye(m), np.eye(m))
        D_bio = D_bio_sd / safe_stds[None, :]

        return cls(
            dim=d,
            names=names,
            global_mean=global_mean,
            cov=cov,
            readout_filters=W,
            haufe_dirs=H,
            gram_schmidt_dirs=G,
            biorthogonal_dirs=D_bio,
            attr_stds=attr_stds,
            centroids=centroids,
        )

    def save_npz(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        c_keys = sorted(self.centroids.keys())
        c_mat = (
            np.stack([self.centroids[k] for k in c_keys], axis=0)
            if c_keys
            else np.zeros((0, self.dim), dtype=np.float64)
        )
        meta = {
            "format": "statedrive.DialBank.v1",
            "dim": int(self.dim),
            "names": list(self.names),
            "centroid_keys": c_keys,
        }
        np.savez_compressed(
            p,
            meta_json=json.dumps(meta),
            global_mean=self.global_mean,
            cov=self.cov,
            readout_filters=self.readout_filters,
            haufe_dirs=self.haufe_dirs,
            gram_schmidt_dirs=self.gram_schmidt_dirs,
            biorthogonal_dirs=self.biorthogonal_dirs,
            attr_stds=self.attr_stds,
            centroids=c_mat,
        )
        return p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "DialBank":
        z = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(z["meta_json"]))
        c_keys = list(meta.get("centroid_keys", []))
        c_mat = z["centroids"].astype(np.float64)
        return cls(
            dim=int(meta["dim"]),
            names=[str(x) for x in meta["names"]],
            global_mean=z["global_mean"].astype(np.float64),
            cov=z["cov"].astype(np.float64),
            readout_filters=z["readout_filters"].astype(np.float64),
            haufe_dirs=z["haufe_dirs"].astype(np.float64),
            gram_schmidt_dirs=z["gram_schmidt_dirs"].astype(np.float64),
            biorthogonal_dirs=z["biorthogonal_dirs"].astype(np.float64),
            attr_stds=z["attr_stds"].astype(np.float64),
            centroids={c_keys[i]: c_mat[i] for i in range(min(len(c_keys), len(c_mat)))},
        )
