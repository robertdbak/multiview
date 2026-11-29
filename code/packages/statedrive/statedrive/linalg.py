"""Core linear-algebraic primitives & neural sequence adapters for `statedrive`, built on `multiobserver`.

Delegates shared subspace projection, group-disjoint splits, constant norm-sink scrubbing, and
Mahalanobis trust-region clamping directly to `multiobserver` (`orthonormal_basis`, `project_off`,
`split_groups`, `SinkScrubber`, `scrub_observer_sinks`, `ManifoldGuard`, `Observer`, `audit_observers`),
and adds the neural sequence/trajectory primitives unique to LLM & voice hidden states:
  1. Sequence `<bos>`/`<cls>` radial sink clipping & `Observer` builder (`SinkProfile`, `scrub_sinks`,
     `build_neural_observers`) and subword-to-word/clause span pooling (`pool_token_spans`).
  2. Temporal dynamics nullspace extraction (`dynamics_nullspace`) & Woodbury WLS port filters
     (`woodbury_wls_decoder`) for `O(1)` single-model onboarding.
  3. Closed-form Bures-Wasserstein Subspace Optimal Transport (`SubspaceOT`, `fit_subspace_ot`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import multiobserver as _mo  # noqa: F401
except ImportError:  # pragma: no cover - fallback when running uninstalled from monorepo source
    _sibling_mo = Path(__file__).resolve().parents[2] / "multiobserver"
    if _sibling_mo.is_dir() and str(_sibling_mo) not in sys.path:
        sys.path.insert(0, str(_sibling_mo))
    import multiobserver as _mo  # noqa: F401

from multiobserver import (  # noqa: E402, F401
    AuditReport,
    ClassificationMultiObserver,
    HarmonicMultiObserverCalculus,
    HarmonicSupervisedMultiObserver,
    InferenceResult,
    Linear,
    ManifoldGuard,
    MultiObserverCalculus,
    MultiObserverDynamics,
    Observer,
    Periodic,
    PredictionResult,
    SinkScrubber,
    SupervisedMultiObserver,
    audit_observers,
    orthonormal_basis as _mo_orthonormal_basis,
    project_off as _mo_project_off,
    scrub_observer_sinks,
    split_groups as _mo_split_groups,
)


def ensure_finite_2d(x: np.ndarray, *, name: str = "states") -> np.ndarray:
    """Validate and convert input array `(D,)` or `(N, D)` into strictly finite float64 `(N, D)`."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"`{name}` must be 1D `(D,)` or 2D `(N, D)`, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"`{name}` contains NaN or Inf entries; all state matrices must be strictly finite.")
    return arr


def unit_vec(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return L2-normalized 1D float64 vector (zeros if norm <= eps)."""
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    nrm = float(np.linalg.norm(arr))
    if nrm <= eps:
        return np.zeros_like(arr)
    return arr / nrm


def orthonormal_basis(
    vectors: np.ndarray,
    *,
    rows: bool = True,
    tol: float = 1e-6,
    max_rank: Optional[int] = None,
) -> np.ndarray:
    """Compute an orthonormal basis via `multiobserver.orthonormal_basis` with optional `max_rank` truncation."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.size == 0:
        d = arr.shape[-1] if (rows and arr.ndim >= 2) else (arr.shape[0] if (not rows and arr.ndim >= 2) else 0)
        return np.zeros((0, d), dtype=np.float64) if rows else np.zeros((d, 0), dtype=np.float64)
    basis = _mo_orthonormal_basis(arr, rows=rows, tol=tol)
    if max_rank is not None:
        r = max(0, int(max_rank))
        basis = basis[:r] if rows else basis[:, :r]
    return np.ascontiguousarray(basis, dtype=np.float64)


def polar_orthonormalize(vectors: np.ndarray, *, row_wise: bool = True) -> np.ndarray:
    """Symmetric Löwdin polar orthonormalization `U @ (U^T U)^{-1/2}` (minimum L2 distortion, order-invariant).

    Parameters
    ----------
    vectors : `(r, D)` if `row_wise=True`, else `(D, r)`.
    """
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"`vectors` must be 2D, got shape {arr.shape}.")
    cols = arr.T if row_wise else arr
    if cols.size == 0:
        return arr.copy()
    norms = np.maximum(np.linalg.norm(cols, axis=0, keepdims=True), 1e-12)
    u_unit = cols / norms
    u_svd, s_svd, vt_svd = np.linalg.svd(u_unit, full_matrices=False)
    keep = s_svd > (1e-7 * max(float(s_svd[0]) if len(s_svd) else 0.0, 1e-12))
    orth = (u_svd[:, keep] @ vt_svd[keep, :]) if np.any(keep) else u_svd @ vt_svd
    return orth.T if row_wise else orth


def project_off(
    x: np.ndarray,
    basis: Optional[np.ndarray],
    *,
    assume_orthonormal: bool = False,
) -> np.ndarray:
    """Project `x` (`(D,)` or `(N, D)`) orthogonal to `basis` via `multiobserver.project_off` (`None`-safe)."""
    arr = np.asarray(x, dtype=np.float64)
    if basis is None:
        return arr.copy()
    b = np.asarray(basis, dtype=np.float64)
    if b.size == 0:
        return arr.copy()
    return _mo_project_off(arr, b, assume_orthonormal=assume_orthonormal)


def split_groups(
    groups: Sequence[object],
    *,
    test_frac: float = 0.2,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Group-disjoint `(train_mask, test_mask)` split powered by `multiobserver.split_groups`."""
    n = len(groups)
    if n < 2:
        raise ValueError("`split_groups` requires at least 2 rows.")
    uniq = {g.item() if isinstance(g, np.generic) else g for g in groups}
    if len(uniq) < 2:
        cut = min(max(1, int(round((1.0 - float(test_frac)) * n))), n - 1)
        tr = np.zeros(n, dtype=bool)
        tr[:cut] = True
        return tr, ~tr
    return _mo_split_groups(groups, test_frac=test_frac, seed=seed)


@dataclass
class SinkProfile:
    """Per-sequence `<bos>`/`<cls>` norm-sink detector & radial clipper (complements `multiobserver.SinkScrubber`)."""

    median_norm: float
    sink_mult: float = 2.5
    sink_dirs: Optional[np.ndarray] = None  # (k_sink, D) unit directions of outlier sink states

    @property
    def cap_norm(self) -> float:
        return float(self.sink_mult) * float(self.median_norm)

    @classmethod
    def fit(cls, states: np.ndarray, *, sink_mult: float = 2.5, max_sink_dirs: int = 1) -> "SinkProfile":
        X = ensure_finite_2d(states, name="states")
        norms = np.linalg.norm(X, axis=1)
        med = max(float(np.median(norms)), 1e-8)
        mask = norms > (float(sink_mult) * med) if (len(X) >= 4 and sink_mult > 0.0) else np.zeros(len(X), dtype=bool)
        s_dirs = None
        if int(mask.sum()) >= 1 and max_sink_dirs > 0:
            s_dirs = orthonormal_basis(X[mask], max_rank=int(max_sink_dirs))
        return cls(median_norm=med, sink_mult=float(sink_mult), sink_dirs=s_dirs)

    def is_sink(self, states: np.ndarray) -> np.ndarray:
        X = ensure_finite_2d(states, name="states")
        if self.sink_mult <= 0.0:
            return np.zeros(len(X), dtype=bool)
        return np.linalg.norm(X, axis=1) > self.cap_norm

    def transform(self, states: np.ndarray, *, mode: str = "clip") -> np.ndarray:
        """Suppress norm sinks via radial `mode='clip'` or subspace `mode='project_off'`."""
        raw = np.asarray(states, dtype=np.float64)
        was_1d = raw.ndim == 1
        X = ensure_finite_2d(raw, name="states")
        if self.sink_mult <= 0.0:
            return X[0] if was_1d else X
        if mode == "project_off":
            out = project_off(X, self.sink_dirs) if self.sink_dirs is not None else X.copy()
        elif mode == "clip":
            norms = np.linalg.norm(X, axis=1)
            scale = np.minimum(1.0, self.cap_norm / np.maximum(norms, 1e-12))
            out = X * scale[:, None]
        else:
            raise ValueError(f"Unknown sink transform mode {mode!r} (expected 'clip' or 'project_off').")
        return out[0] if was_1d else out


def scrub_sinks(
    states: np.ndarray,
    *,
    drop_first_token: bool = False,
    sink_mult: float = 2.5,
    mode: str = "clip",
) -> np.ndarray:
    """Scrub `<bos>`/`<cls>` boundary sinks from `(T, D)` or `(B, T, D)` sequence activations."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim == 3:
        b, t, _ = arr.shape
        mask = np.ones((b, t), dtype=np.float64)
        if drop_first_token and t >= 2:
            mask[:, 0] = 0.0
        pooled = (arr * mask[:, :, None]).sum(axis=1) / np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
        prof = SinkProfile.fit(pooled, sink_mult=sink_mult)
        return prof.transform(pooled, mode=mode)
    X = ensure_finite_2d(arr, name="states")
    if drop_first_token and len(X) >= 2:
        X = X[1:]
    prof = SinkProfile.fit(X, sink_mult=sink_mult)
    out = prof.transform(X, mode=mode)
    return out[0] if arr.ndim == 1 else out


def _pool_activation_array(arr: Union[np.ndarray, Observer], *, drop_first_token: bool) -> np.ndarray:
    if isinstance(arr, Observer):
        return np.asarray(arr.data, dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 3:
        b, t, _ = a.shape
        mask = np.ones((b, t), dtype=np.float64)
        if drop_first_token and t >= 2:
            mask[:, 0] = 0.0
        return (a * mask[:, :, None]).sum(axis=1) / np.maximum(mask.sum(axis=1, keepdims=True), 1.0)
    return ensure_finite_2d(a, name="activation_view")


def build_neural_observers(
    train_views: Mapping[str, Union[np.ndarray, Observer]],
    *eval_views: Mapping[str, Union[np.ndarray, Observer]],
    drop_first_token: bool = True,
    max_sinks: int = 2,
    energy_ratio: float = 8.0,
    align_threshold: float = 0.65,
    unit: str = "embed",
) -> Union[
    Tuple[Dict[str, Observer], Dict[str, SinkScrubber]],
    Tuple[object, ...],
]:
    """Pool `(B, T, D)` or `(N, D)` neural views, scrub constant norm sinks strictly on `train_views`
    via `multiobserver.scrub_observer_sinks`, and wrap into `multiobserver.Observer(..., unit)` dicts.
    """
    tr_2d = {k: _pool_activation_array(v, drop_first_token=drop_first_token) for k, v in train_views.items()}
    ev_2d_list = [
        {k: _pool_activation_array(v, drop_first_token=drop_first_token) for k, v in ev.items()}
        for ev in eval_views
    ]
    res = scrub_observer_sinks(
        tr_2d,
        *ev_2d_list,
        max_sinks=max_sinks,
        energy_ratio=energy_ratio,
        align_threshold=align_threshold,
    )
    if not eval_views:
        clean_tr, scrubbers = res
        return {k: Observer(m, unit) for k, m in clean_tr.items()}, scrubbers

    *clean_dicts, scrubbers = res
    wrapped = [{k: Observer(m, unit) for k, m in d.items()} for d in clean_dicts]
    return (*wrapped, scrubbers)



def pool_token_spans(
    token_states: np.ndarray,
    token_offsets: Sequence[Tuple[int, int]],
    target_spans: Sequence[Tuple[int, int]],
    *,
    reduce: str = "last",
    drop_first_token_sink: bool = True,
) -> np.ndarray:
    """Align subword `token_states` `(T_tok, D)` onto word or clause character spans `(N_spans, D)`.

    - `reduce='last'`: takes the span-final token (standard for causal LLMs so the full word has been read).
    - `reduce='mean'`: averages tokens covering the span (dropping token 0 if `drop_first_token_sink=True`
      and >=1 later token covers the span).
    """
    H = ensure_finite_2d(token_states, name="token_states")
    offs = np.asarray(token_offsets, dtype=np.int64)
    if offs.ndim != 2 or offs.shape != (len(H), 2):
        raise ValueError(f"`token_offsets` shape {offs.shape} must match `(len(token_states), 2)=({len(H)}, 2)`.")
    rows = []
    for a, b in target_spans:
        cover = np.nonzero((offs[:, 0] < int(b)) & (offs[:, 1] > int(a)))[0]
        if len(cover) == 0:
            idx = min(max(0, int(np.searchsorted(offs[:, 1], int(b)) - 1)), len(H) - 1)
            rows.append(H[idx])
            continue
        if drop_first_token_sink and len(cover) >= 2 and int(cover[0]) == 0:
            cover = cover[1:]
        if reduce == "last":
            rows.append(H[int(cover[-1])])
        elif reduce == "mean":
            rows.append(H[cover].mean(axis=0))
        else:
            raise ValueError(f"Unknown reduce={reduce!r} (expected 'last' or 'mean').")
    return np.stack(rows, axis=0) if rows else np.zeros((0, H.shape[1]), dtype=np.float64)


def _fast_row_basis(
    mat: np.ndarray,
    *,
    max_rank: int,
    tol: float = 1e-6,
) -> np.ndarray:
    """Compute top-`max_rank` orthonormal row basis of `(N, D)` in `O(N D min(N, D))` via Gram `eigh` when `N > D`."""
    X = np.asarray(mat, dtype=np.float64)
    if X.size == 0 or int(max_rank) <= 0:
        return np.zeros((0, X.shape[-1] if X.ndim >= 2 else 0), dtype=np.float64)
    n, d = X.shape
    r = min(int(max_rank), n, d)
    if n > int(1.5 * d) and d <= 4096:
        gram = X.T @ X
        gram = 0.5 * (gram + gram.T)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        ev_max = float(evals[0]) if len(evals) > 0 else 0.0
        if ev_max <= 0.0:
            return np.zeros((0, d), dtype=np.float64)
        keep = evals > ((float(tol) ** 2) * ev_max)
        cols = evecs[:, keep][:, :r]
        return np.ascontiguousarray(cols.T, dtype=np.float64)
    return orthonormal_basis(X, rows=True, tol=tol, max_rank=r)


def dynamics_nullspace(
    trajectories: Sequence[np.ndarray],
    *,
    k: int = 16,
    protect_basis: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract top-`k` temporal step-difference directions `h(t+1) - h(t)`, orthogonal to `protect_basis`."""
    diffs = []
    for traj in trajectories:
        arr = np.asarray(traj, dtype=np.float64)
        if arr.ndim == 2 and len(arr) >= 3:
            diffs.append(arr[1:] - arr[:-1])
    if not diffs or int(k) <= 0:
        d = np.asarray(trajectories[0]).shape[-1] if trajectories else 0
        return np.zeros((0, d), dtype=np.float64)
    D_mat = np.concatenate(diffs, axis=0)
    D_mat = D_mat - D_mat.mean(axis=0, keepdims=True)
    if protect_basis is not None and np.asarray(protect_basis).size > 0:
        D_mat = project_off(D_mat, protect_basis)
    k_eff = min(int(k), max(D_mat.shape[1] // 4, 1), max(len(D_mat) // 2, 1))
    return _fast_row_basis(D_mat, max_rank=k_eff)


def woodbury_wls_decoder(
    A: np.ndarray,
    B_priv: Optional[np.ndarray] = None,
    diag_var: Optional[np.ndarray] = None,
    *,
    reg: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(wls_decoder, poe_filter, poe_precision)` for `h = mu + A s + B p + eps` in `O(D q^2)`
    (used for zero-retraining `O(1)` onboarding of frozen model `M + 1` onto an existing `StateBus`).
    """
    A64 = np.asarray(A, dtype=np.float64)
    _, k = A64.shape
    if diag_var is None:
        gram = A64.T @ A64
        lam = float(reg) * max(float(np.trace(gram)) / max(k, 1), 1e-8)
        wls = np.linalg.solve(gram + lam * np.eye(k), A64.T)
        return wls, A64.T.copy(), 0.5 * (gram + gram.T)

    inv_d = 1.0 / np.maximum(np.asarray(diag_var, dtype=np.float64).reshape(-1), 1e-8)
    dinv_a = inv_d[:, None] * A64
    if B_priv is not None and B_priv.size > 0:
        B64 = np.asarray(B_priv, dtype=np.float64)
        bt_dinv = B64.T * inv_d[None, :]
        m_cap = np.eye(B64.shape[1], dtype=np.float64) + bt_dinv @ B64
        pinv_a = dinv_a - (inv_d[:, None] * B64) @ np.linalg.solve(m_cap, bt_dinv @ A64)
    else:
        pinv_a = dinv_a

    poe_prec = 0.5 * (A64.T @ pinv_a + (A64.T @ pinv_a).T)
    poe_filt = pinv_a.T
    lam = float(reg) * max(float(np.trace(poe_prec)) / max(k, 1), 1e-8)
    wls = np.linalg.solve(poe_prec + lam * np.eye(k), poe_filt)
    return wls, poe_filt, poe_prec


def _sym_pow(mat: np.ndarray, power: float, eps: float = 1e-12) -> np.ndarray:
    s = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    w, v = np.linalg.eigh(s)
    w_clamped = np.maximum(w, float(eps)) ** float(power)
    return (v * w_clamped[None, :]) @ v.T


@dataclass
class SubspaceOT:
    """Closed-form `k`-dimensional Bures-Wasserstein Optimal Transport map on a target subspace."""

    U: np.ndarray       # (k, D) orthonormal rows (`U[0]` = primary mean-shift unit direction)
    mu0: np.ndarray     # (k,) neutral mean in subspace coordinates
    mu1: np.ndarray     # (k,) target mean in subspace coordinates
    A_map: np.ndarray   # (k, k) Bures-Wasserstein covariance transport matrix
    size: float = 0.0   # ||mu1 - mu0||
    A_perp: Optional[np.ndarray] = None  # optional (k-1, k-1) orthogonal prosody shape transport

    def __setstate__(self, state: Dict[str, object]) -> None:
        d = dict(state)
        if "A_map" not in d and "A" in d:
            d["A_map"] = d.pop("A")
        if "A_perp" not in d:
            d["A_perp"] = np.empty((0, 0), dtype=np.float64)
        self.__dict__.update(d)

    @property
    def A(self) -> np.ndarray:
        return self.A_map

    def to(self, ref: object) -> "TorchSubspaceOT":
        import torch

        t_fn = lambda a: torch.as_tensor(a if a is not None else np.empty((0, 0)), dtype=ref.dtype, device=ref.device)
        return TorchSubspaceOT(
            U=t_fn(self.U),
            mu0=t_fn(self.mu0),
            mu1=t_fn(self.mu1),
            A=t_fn(self.A_map),
            A_perp=t_fn(self.A_perp),
            size=float(self.size),
        )

    def transport(self, states: np.ndarray, *, strength: float = 1.0) -> np.ndarray:
        """Transport `states` `(D,)` or `(N, D)` from `(mu0, Sigma0)` toward `(mu1, Sigma1)` at `strength`."""
        raw = np.asarray(states, dtype=np.float64)
        was_1d = raw.ndim == 1
        X = ensure_finite_2d(raw, name="states")
        alpha = float(strength)
        z = X @ self.U.T
        k = self.U.shape[0]
        interp_A = (1.0 - alpha) * np.eye(k, dtype=np.float64) + alpha * self.A_map
        z_new = (self.mu0[None, :] + alpha * (self.mu1 - self.mu0)[None, :]) + (z - self.mu0[None, :]) @ interp_A.T
        out = X + (z_new - z) @ self.U
        return out[0] if was_1d else out


def rotate_level(
    rows: object,
    d: object,
    base: float,
    level: float,
    size: float,
    band: float = 0.0,
    floor: bool = False,
) -> object:
    """Exact 2-D planar rotation along unit `d` toward `base + level * size` preserving `||rows||`."""
    import torch

    wd = torch.float64 if rows.dtype == torch.float64 else torch.float32
    rf = rows.to(wd)
    df = d.to(device=rf.device, dtype=wd)
    cap = max(float(level), 1e-6) * float(size)
    r_par = (rf * df).sum(-1) if df.dim() == 2 else rf @ df
    gap = float(base) + float(level) * float(size) - r_par
    if band:
        lim_b = float(band) * cap
        gap = gap - gap.clamp(-lim_b, lim_b)
    if floor:
        gap = gap.clamp(min=0.0)
    gap = gap.clamp(-cap, cap)

    norm = rf.norm(dim=-1)
    lim = 0.99 * norm
    t_par = (r_par + gap).clamp(-lim, lim)
    par_b = r_par[:, None] * df if df.dim() == 2 else r_par[:, None] * df[None, :]
    r_perp = rf - par_b
    perp_norm = r_perp.norm(dim=-1)
    t_perp = torch.sqrt((norm * norm - t_par * t_par).clamp(min=0.0))

    scale = torch.where(perp_norm > 1e-7, t_perp / perp_norm.clamp(min=1e-7), torch.zeros_like(perp_norm))
    par_part = t_par[:, None] * df if df.dim() == 2 else t_par[:, None] * df[None, :]
    return (par_part + scale[:, None] * r_perp).to(rows.dtype)


@dataclass
class TorchSubspaceOT:
    """Device-resident PyTorch mirror of `SubspaceOT` for per-step hidden-state steering."""

    U: object
    mu0: object
    mu1: object
    A: object
    A_perp: object
    size: float

    def apply_hold_cov(
        self,
        rows: object,
        level: float,
        shape_alpha: float,
        band: float = 0.0,
        base: Optional[float] = None,
        shape_center: Optional[object] = None,
        floor: bool = False,
    ) -> object:
        """Align `U[1:]` covariance around `shape_center`, then hold `U[0]` via planar `rotate_level`."""
        import torch

        wd = torch.float64 if rows.dtype == torch.float64 else torch.float32
        rf = rows.to(wd)
        b0 = float(self.mu0[0]) if base is None else float(base)
        if len(self.mu0) > 1 and float(shape_alpha) > 0.0 and self.A_perp.numel() > 0:
            U_perp = self.U[1:].to(device=rf.device, dtype=wd)
            z_perp = rf @ U_perp.T
            m_perp = (shape_center if shape_center is not None else self.mu0[1:]).to(device=rf.device, dtype=wd)
            I_perp = torch.eye(len(m_perp), device=rf.device, dtype=wd)
            A_p = self.A_perp.to(device=rf.device, dtype=wd)
            dz_perp = float(shape_alpha) * ((z_perp - m_perp) @ (A_p.T - I_perp))
            if floor:
                u0 = self.U[0].to(device=rf.device, dtype=wd)
                need = ((rf @ u0) < (b0 + float(level) * self.size)).to(wd)[:, None]
                dz_perp = dz_perp * need
            rows_shaped = rf + dz_perp @ U_perp
            rows_shaped = rows_shaped * (
                rf.norm(dim=-1, keepdim=True) / rows_shaped.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            )
        else:
            rows_shaped = rf
        return rotate_level(rows_shaped, self.U[0], b0, level, self.size, band=band, floor=floor).to(rows.dtype)


def fit_subspace_ot(
    X0: np.ndarray,
    X1: np.ndarray,
    *,
    k: int = 16,
    reg: float = 1e-2,
    null_basis: Optional[np.ndarray] = None,
    shrink: float = 0.0,
) -> SubspaceOT:
    """Fit a `k`-D Bures-Wasserstein `SubspaceOT` map from neutral `X0` to target `X1`."""
    A0 = ensure_finite_2d(X0, name="X0")
    A1 = ensure_finite_2d(X1, name="X1")
    if null_basis is not None and np.asarray(null_basis).size > 0:
        A0p = project_off(A0, null_basis)
        A1p = project_off(A1, null_basis)
    else:
        A0p, A1p = A0, A1

    m0 = A0p.mean(axis=0)
    m1 = A1p.mean(axis=0)
    diff = m1 - m0
    sz = float(np.linalg.norm(diff))
    u0 = unit_vec(diff)
    if float(np.linalg.norm(u0)) <= 1e-12:
        u0 = np.zeros(A0.shape[1], dtype=np.float64)
        u0[0] = 1.0

    if int(k) <= 1:
        U1 = u0[None, :]
        z0_1 = (A0 @ u0)[:, None]
        z1_1 = (A1 @ u0)[:, None]
        mu0_1 = np.array([float(z0_1.mean())], dtype=np.float64)
        mu1_1 = np.array([float(z1_1.mean())], dtype=np.float64)
        v0 = float(np.var(z0_1, ddof=1)) if len(z0_1) > 1 else 1.0
        v1 = float(np.var(z1_1, ddof=1)) if len(z1_1) > 1 else 1.0
        tr1 = max(0.5 * (v0 + v1), 1e-12)
        r1 = float(reg) * tr1
        sh1 = float(shrink)
        s0_1 = (1.0 - sh1) * v0 + sh1 * tr1 + r1
        s1_1 = (1.0 - sh1) * v1 + sh1 * tr1 + r1
        a1 = np.array([[np.sqrt(max(s1_1, 1e-12) / max(s0_1, 1e-12))]], dtype=np.float64)
        return SubspaceOT(U=U1, mu0=mu0_1, mu1=mu1_1, A_map=a1, size=sz, A_perp=np.zeros((0, 0), dtype=np.float64))

    pooled = np.vstack([A0p - m0[None, :], A1p - m1[None, :]])
    pooled_perp = pooled - np.outer(pooled @ u0, u0)
    k_rem = max(min(int(k), A0.shape[1], max(len(pooled) - 1, 1)) - 1, 0)
    extra = _fast_row_basis(pooled_perp, max_rank=k_rem) if k_rem > 0 else np.zeros((0, A0.shape[1]))
    U = np.vstack([u0[None, :], extra]) if len(extra) > 0 else u0[None, :]
    if null_basis is not None and np.asarray(null_basis).size > 0:
        U = orthonormal_basis(project_off(U, null_basis), max_rank=len(U))
    if len(U) > 0 and float(U[0] @ u0) < 0.0:
        U[0] = -U[0]

    z0 = A0 @ U.T
    z1 = A1 @ U.T
    mu0_z = z0.mean(axis=0)
    mu1_z = z1.mean(axis=0)
    kd = len(U)
    s0 = np.atleast_2d(np.cov(z0, rowvar=False)) if len(z0) > 1 else np.eye(kd)
    s1 = np.atleast_2d(np.cov(z1, rowvar=False)) if len(z1) > 1 else np.eye(kd)
    tr_scale = max(float(np.trace(s0) + np.trace(s1)) / max(2 * kd, 1), 1e-12)
    r_eff = float(reg) * tr_scale
    if float(shrink) > 0.0:
        sh = float(shrink)
        s0_r = (1.0 - sh) * 0.5 * (s0 + s0.T) + (sh * tr_scale + r_eff) * np.eye(kd)
        s1_r = (1.0 - sh) * 0.5 * (s1 + s1.T) + (sh * tr_scale + r_eff) * np.eye(kd)
    else:
        s0_r = 0.5 * (s0 + s0.T) + r_eff * np.eye(kd)
        s1_r = 0.5 * (s1 + s1.T) + r_eff * np.eye(kd)
    s0_h = _sym_pow(s0_r, 0.5)
    s0_ih = _sym_pow(s0_r, -0.5)
    a_map = s0_ih @ _sym_pow(s0_h @ s1_r @ s0_h, 0.5) @ s0_ih
    if kd > 1:
        sp0 = s0_r[1:, 1:]
        sp1 = s1_r[1:, 1:]
        sp0_h = _sym_pow(sp0, 0.5)
        sp0_ih = _sym_pow(sp0, -0.5)
        a_perp = sp0_ih @ _sym_pow(sp0_h @ sp1 @ sp0_h, 0.5) @ sp0_ih
    else:
        a_perp = np.zeros((0, 0), dtype=np.float64)
    return SubspaceOT(U=U, mu0=mu0_z, mu1=mu1_z, A_map=a_map, size=sz, A_perp=a_perp)


def ridge_regression(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    *,
    reg_rel: Union[float, str] = "gcv",
    return_dof: bool = False,
) -> Union[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Fit `Y ≈ y_mean + (X - x_mean) @ W` in `O(min(N, D)^2 max(N, D))`.

    When `reg_rel='gcv'` (default for `N >= 8`), selects the ridge penalty automatically via closed-form
    Golub-Heath-Wahba Generalized Cross-Validation (`GCV`), preventing high-dimensional (`D ~ N`) noise
    interpolation without manual hyperparameter tuning.
    """
    X = ensure_finite_2d(X_train, name="X_train")
    Y_raw = np.asarray(Y_train, dtype=np.float64)
    was_1d = Y_raw.ndim == 1
    Y = ensure_finite_2d(Y_raw[:, None] if was_1d else Y_raw, name="Y_train")
    if len(X) != len(Y):
        raise ValueError(f"Row count mismatch: len(X_train)={len(X)} != len(Y_train)={len(Y)}.")

    n, d = X.shape
    mx = X.mean(axis=0)
    my = Y.mean(axis=0)
    Xc = X - mx[None, :]
    Yc = Y - my[None, :]

    if reg_rel == "gcv" and n >= 8:
        u, s, vt = np.linalg.svd(Xc, full_matrices=False)
        s2 = s * s
        s2_max = max(float(s2[0]) if len(s2) > 0 else 0.0, 1e-12)
        uty = u.T @ Yc
        uty2 = np.sum(uty * uty, axis=1)
        y_tot = max(float(np.sum(Yc * Yc)), 1e-12)
        d_y = max(Yc.shape[1], 1)

        best_gcv = float("inf")
        best_lam = s2_max
        for mult in np.geomspace(1e-5, 1e4, 36):
            lam_c = float(mult) * s2_max
            filt = s2 / (s2 + lam_c)
            rss = max(y_tot - float(np.sum((filt * (2.0 - filt)) * uty2)), 1e-12)
            df = float(np.sum(filt))
            denom = max(1.0 - (df + 1.0) / float(n), 1e-3) ** 2
            gcv = (rss / float(n * d_y)) / denom
            if gcv < best_gcv:
                best_gcv = gcv
                best_lam = lam_c

        filt_opt = s2 / (s2 + best_lam)
        dof = float(np.sum(filt_opt))
        W = vt.T @ ((s / (s2 + best_lam))[:, None] * uty)
    else:
        r_val = 5e-2 if reg_rel == "gcv" else float(reg_rel)
        total_sq = float(np.sum(Xc * Xc))
        lam = r_val * max(total_sq / max(min(n, d), 1), 1e-8)
        if n < d:
            gram_n = Xc @ Xc.T
            evals = np.linalg.eigvalsh(0.5 * (gram_n + gram_n.T))
            dof = float(np.sum(np.maximum(evals, 0.0) / (np.maximum(evals, 0.0) + lam)))
            alpha = np.linalg.solve(gram_n + lam * np.eye(n), Yc)
            W = Xc.T @ alpha
        else:
            gram_d = Xc.T @ Xc
            evals = np.linalg.eigvalsh(0.5 * (gram_d + gram_d.T))
            dof = float(np.sum(np.maximum(evals, 0.0) / (np.maximum(evals, 0.0) + lam)))
            W = np.linalg.solve(gram_d + lam * np.eye(d), Xc.T @ Yc)

    W_out = W[:, 0] if was_1d else W
    my_out = my[0:1] if was_1d else my
    if return_dof:
        return W_out, mx, my_out, dof
    return W_out, mx, my_out


def r2_score(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Variance-weighted multivariate `R^2` on held-out targets."""
    p = np.asarray(y_pred, dtype=np.float64)
    t = np.asarray(y_true, dtype=np.float64)
    if p.ndim == 1:
        p = p[:, None]
    if t.ndim == 1:
        t = t[:, None]
    den = float(np.sum((t - t.mean(axis=0, keepdims=True)) ** 2))
    if den <= 1e-12:
        return 0.0
    num = float(np.sum((t - p) ** 2))
    return float(1.0 - num / den)


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC for binary `{0, 1}` labels."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean(diff > 0.0) + 0.5 * np.mean(diff == 0.0))
