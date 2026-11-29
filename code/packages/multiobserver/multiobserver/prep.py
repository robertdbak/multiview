"""Pre-flight hygiene, leak-free group splitting, sink scrubbing, orthogonal projection, and Step 4 ManifoldGuard.

All linear-algebra routines execute through `ArrayBackend`, running in pure NumPy by default
and accelerating on `torch.cuda` with zero code duplication when `device='cuda'` or GPU tensors
are supplied.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .backend import resolve_backend
from .units import Observer, is_torch_tensor


def orthonormal_basis(
    vectors: Any,
    *,
    rows: bool = True,
    tol: float = 1e-10,
    device: Optional[Any] = None,
    dtype: Any = "float64",
    as_tensor: Optional[bool] = None,
) -> Any:
    """Return an orthonormal basis for `vectors` via economy SVD (zero rank-deficiency blowup).

    Parameters
    ----------
    vectors:
        1D vector `(d,)` or 2D matrix `(m, d)` (if `rows=True`) / `(d, m)` (if `rows=False`).
    rows:
        If True (default), treats rows as spanning vectors and returns `(r, d)` with `Q @ Q^T = I_r`.
        If False, treats columns as spanning vectors and returns `(d, r)` with `Q^T @ Q = I_r`.
    tol:
        Relative singular-value cutoff (`s_i > max(tol, s_0 * tol)`).
    """
    ret_tensor = is_torch_tensor(vectors) if as_tensor is None else bool(as_tensor)
    B = resolve_backend(device, dtype, inputs=vectors, as_tensor=ret_tensor)
    with B.context():
        arr = B.asarray(vectors)
        if arr.ndim == 1:
            arr = arr[None, :] if rows else arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"`vectors` must be 1D or 2D, got shape {tuple(arr.shape)}.")

        mat = arr if rows else arr.T  # (m, d)
        m_dim, d_dim = int(mat.shape[0]), int(mat.shape[1])
        if m_dim == 0 or d_dim == 0:
            empty = B.zeros((0, d_dim) if rows else (d_dim, 0))
            return B.to_output(empty, as_tensor=ret_tensor)

        _, s, vt = B.svd(mat)
        if B.size(s) == 0 or B.scalar(s[0]) <= float(tol):
            empty = B.zeros((0, d_dim) if rows else (d_dim, 0))
            return B.to_output(empty, as_tensor=ret_tensor)

        s0 = B.scalar(s[0])
        cutoff = max(float(tol), s0 * float(tol))
        keep = s > cutoff
        q_rows = vt[keep]  # (r, d)
        return B.to_output(q_rows if rows else q_rows.T, as_tensor=ret_tensor)


def project_off(
    v: Any,
    basis: Any,
    *,
    assume_orthonormal: bool = False,
    device: Optional[Any] = None,
    dtype: Any = "float64",
    as_tensor: Optional[bool] = None,
) -> Any:
    """Project row vectors `v` `(..., d)` orthogonal to subspace `basis` (`(m, d)`, `(d,)`, or `(d, m)`).

    Automatically orthonormalizes `basis` via economy SVD unless `assume_orthonormal=True`, preventing
    silent projection distortion when callers pass unnormalized or non-orthogonal invariant vectors.
    """
    ret_tensor = is_torch_tensor(v) if as_tensor is None else bool(as_tensor)
    B = resolve_backend(device, dtype, inputs=(v, basis), as_tensor=ret_tensor)
    with B.context():
        v_arr = B.asarray(v)
        b_arr = B.asarray(basis)
        if B.size(b_arr) == 0:
            return B.to_output(B.clone(v_arr), as_tensor=ret_tensor)

        d = int(v_arr.shape[-1])
        if b_arr.ndim == 1:
            if int(b_arr.shape[0]) != d:
                raise ValueError(f"`basis` length {int(b_arr.shape[0])} does not match vector dim {d}.")
            b_rows = b_arr[None, :]
        elif b_arr.ndim == 2:
            if int(b_arr.shape[1]) == d:
                b_rows = b_arr
            elif int(b_arr.shape[0]) == d:
                b_rows = b_arr.T
            else:
                raise ValueError(f"`basis` shape {tuple(b_arr.shape)} is incompatible with vector dim {d}.")
        else:
            raise ValueError(f"`basis` must be 1D or 2D, got shape {tuple(b_arr.shape)}.")

        if assume_orthonormal:
            q_rows = b_rows
        else:
            _, s, vt = B.svd(b_rows)
            if B.size(s) == 0 or B.scalar(s[0]) <= 1e-10:
                return B.to_output(B.clone(v_arr), as_tensor=ret_tensor)
            cutoff = max(1e-10, B.scalar(s[0]) * 1e-10)
            q_rows = vt[s > cutoff]

        if int(q_rows.shape[0]) == 0:
            return B.to_output(B.clone(v_arr), as_tensor=ret_tensor)

        projected = v_arr - B.matmul(B.matmul(v_arr, q_rows.T), q_rows)
        return B.to_output(projected, as_tensor=ret_tensor)


def split_groups(
    groups: Sequence[object],
    *,
    test_frac: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic leak-free group-disjoint `(train_mask, test_mask)` split.

    Guarantees that all rows sharing a physical/biological entity ID (`patient_id`, `hospital_id`,
    `scaffold_id`, `boot_id`, `scene_id`) stay strictly in either train or test.
    """
    if not (0.0 < float(test_frac) < 1.0):
        raise ValueError(f"`test_frac` must be strictly in (0, 1), got {test_frac!r}.")
    n_rows = len(groups)
    if n_rows < 2:
        raise ValueError(f"`groups` must have at least 2 rows, got {n_rows}.")

    seen: dict[object, int] = {}
    ordered_keys: list[object] = []
    row_codes = np.empty(n_rows, dtype=np.int64)
    for idx, g in enumerate(groups):
        key = g.item() if isinstance(g, np.generic) else g
        code = seen.get(key)
        if code is None:
            code = len(ordered_keys)
            seen[key] = code
            ordered_keys.append(key)
        row_codes[idx] = code

    n_groups = len(ordered_keys)
    if n_groups < 2:
        raise ValueError(f"`split_groups` requires at least 2 distinct groups, got {n_groups}.")

    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_groups)
    n_test = min(n_groups - 1, max(1, int(round(n_groups * float(test_frac)))))
    test_codes = perm[:n_test]
    test_mask = np.isin(row_codes, test_codes)
    train_mask = ~test_mask
    return train_mask, test_mask


class SinkScrubber:
    """Train-only detector and orthogonal projector for neural activation norm-sink directions.

    Foundation models (`Geneformer`, `ViT`, `CausalLM` token-0 / `<cls>` states) frequently carry
    1-2 high-energy, near-constant activation-sink directions (`10x`-`40x` RMS energy with high
    cosine alignment across unrelated inputs) that dominate variance and corrupt pooling or distances.
    `SinkScrubber` detects only genuine constant-direction high-energy sinks on training rows and
    projects them off cleanly, leaving clean physical/tabular observers untouched (`n_sinks_ == 0`).
    """

    def __init__(
        self,
        *,
        max_sinks: int = 2,
        energy_ratio: float = 8.0,
        align_threshold: float = 0.65,
        device: Optional[Any] = None,
        dtype: Any = "float64",
    ) -> None:
        if max_sinks < 0:
            raise ValueError(f"`max_sinks` must be >= 0, got {max_sinks!r}.")
        if energy_ratio <= 1.0:
            raise ValueError(f"`energy_ratio` must be > 1.0, got {energy_ratio!r}.")
        if not (0.0 < align_threshold <= 1.0):
            raise ValueError(f"`align_threshold` must be in (0, 1], got {align_threshold!r}.")
        self.max_sinks = int(max_sinks)
        self.energy_ratio = float(energy_ratio)
        self.align_threshold = float(align_threshold)
        self.device = device
        self.dtype = dtype

        self.sink_basis_: Optional[np.ndarray] = None  # (r, D) orthonormal rows
        self.n_sinks_: int = 0
        self.sink_energy_ratios_: tuple[float, ...] = ()
        self._B: Optional[Any] = None
        self._basis_b: Optional[Any] = None

    def fit(self, X_train: Any) -> "SinkScrubber":
        raw = X_train.data if isinstance(X_train, Observer) else X_train
        B = resolve_backend(self.device, self.dtype, inputs=raw)
        with B.context():
            arr = B.to_2d(raw, "SinkScrubber.fit", allow_nan=False)
            n_rows, d_cols = int(arr.shape[0]), int(arr.shape[1])
            if n_rows < 2 or d_cols < 2:
                raise ValueError(
                    f"`SinkScrubber.fit` expects a 2D array with shape >= (2, 2), got {(n_rows, d_cols)}."
                )

            if self.max_sinks == 0:
                self._B = B
                self._basis_b = B.zeros((0, d_cols))
                self.sink_basis_ = np.zeros((0, d_cols), dtype=np.float64)
                self.n_sinks_ = 0
                self.sink_energy_ratios_ = ()
                return self

            s, vt = B.fast_right_svd(arr)
            s_np = B.to_numpy(s)
            ms_vals = (s_np * s_np) / float(n_rows)
            tail = ms_vals[min(self.max_sinks, len(ms_vals) - 1) :]
            pos_tail = tail[tail > 1e-15]
            bulk_ms = float(np.median(pos_tail)) if pos_tail.size > 0 else float(max(ms_vals[-1], 1e-15))
            bulk_ms = max(bulk_ms, 1e-15)

            row_norms = B.clip(B.norm(arr, axis=1), min_val=1e-12)
            chosen: list[Any] = []
            ratios: list[float] = []
            n_check = min(self.max_sinks, len(s_np), d_cols - 1)
            for j in range(n_check):
                ratio = float(ms_vals[j] / bulk_ms)
                if ratio < self.energy_ratio:
                    continue
                u = vt[j]
                cos_abs_mean = B.scalar(B.mean(B.abs(arr @ u) / row_norms))
                if cos_abs_mean >= self.align_threshold:
                    chosen.append(u)
                    ratios.append(round(ratio, 3))

            if chosen:
                stacked = B.stack(chosen, axis=0)
                _, sb, vtb = B.svd(stacked)
                s0 = B.scalar(sb[0]) if B.size(sb) > 0 else 0.0
                basis_b = vtb[sb > max(1e-10, s0 * 1e-10)] if s0 > 1e-10 else B.zeros((0, d_cols))
            else:
                basis_b = B.zeros((0, d_cols))

            self._B = B
            self._basis_b = basis_b
            self.sink_basis_ = B.to_numpy(basis_b)
            self.n_sinks_ = int(self.sink_basis_.shape[0])
            self.sink_energy_ratios_ = tuple(ratios[: self.n_sinks_])
            return self

    def transform(self, X: Any, *, as_tensor: Optional[bool] = None) -> Any:
        if self.sink_basis_ is None:
            raise RuntimeError("Call `SinkScrubber.fit()` before `.transform()`.")
        is_obs = isinstance(X, Observer)
        raw = X.data if is_obs else X
        ret_tensor = is_torch_tensor(raw) if as_tensor is None else bool(as_tensor)
        B = resolve_backend(self.device, self.dtype, inputs=raw, as_tensor=ret_tensor)
        with B.context():
            arr = B.to_2d(raw, "SinkScrubber.transform", allow_nan=False)
            d_exp = int(self.sink_basis_.shape[1])
            if int(arr.shape[1]) != d_exp:
                raise ValueError(
                    f"Expected 2D array with {d_exp} columns, got {tuple(arr.shape)}."
                )
            if self.n_sinks_ == 0:
                out = B.to_output(B.clone(arr), as_tensor=ret_tensor)
            else:
                q_b = self._basis_b if (self._B is B and self._basis_b is not None) else B.asarray(self.sink_basis_)
                clean = arr - (arr @ q_b.T) @ q_b
                out = B.to_output(clean, as_tensor=ret_tensor)
            return Observer(out, X.units) if is_obs else out

    def fit_transform(self, X_train: Any, *, as_tensor: Optional[bool] = None) -> Any:
        return self.fit(X_train).transform(X_train, as_tensor=as_tensor)


def scrub_observer_sinks(
    train_views: Mapping[str, Any],
    *eval_views: Mapping[str, Any],
    max_sinks: int = 2,
    energy_ratio: float = 8.0,
    align_threshold: float = 0.65,
    device: Optional[Any] = None,
    dtype: Any = "float64",
    as_tensor: Optional[bool] = None,
) -> tuple[dict[str, Any], ...] | tuple[dict[str, Any], dict[str, SinkScrubber]]:
    """Fit one `SinkScrubber` per observer strictly on `train_views` and transform `train_views`
    (plus any optional `eval_views` dicts in lockstep).

    If called with `train_views` alone, returns `(clean_train, scrubbers)`.
    If called with `eval_views`, returns `(clean_train, *clean_evals, scrubbers)`.
    """
    scrubbers: dict[str, SinkScrubber] = {}
    clean_train: dict[str, Any] = {}
    for name, mat in train_views.items():
        sc = SinkScrubber(
            max_sinks=max_sinks,
            energy_ratio=energy_ratio,
            align_threshold=align_threshold,
            device=device,
            dtype=dtype,
        ).fit(mat)
        scrubbers[name] = sc
        clean_train[name] = sc.transform(mat, as_tensor=as_tensor)

    if not eval_views:
        return clean_train, scrubbers

    clean_evals: list[dict[str, Any]] = []
    for ev in eval_views:
        out_ev: dict[str, Any] = {}
        for name, mat in ev.items():
            if name not in scrubbers:
                raise KeyError(
                    f"Unknown observer {name!r} in `eval_views`; fitted observers: {tuple(scrubbers)}."
                )
            out_ev[name] = scrubbers[name].transform(mat, as_tensor=as_tensor)
        clean_evals.append(out_ev)
    return (clean_train, *clean_evals, scrubbers)


# Compatibility alias
scrub_witness_sinks = scrub_observer_sinks


@dataclass
class ManifoldGuard:
    """Step 4 Shrinkage-Mahalanobis support corridor preventing off-manifold counterfactual edits.

    Fits an analytical Ledoit-Wolf shrinkage covariance ellipsoid around training states `S` (either
    latent coordinates `s` or native observer coordinates `x`) and smoothly radial-clamps any steered
    point whose Mahalanobis distance exceeds the calibrated training support radius `radius_`.
    """

    quantile: float = 0.99
    device: Optional[Any] = None
    dtype: Any = "float64"

    def __post_init__(self) -> None:
        if not (0.0 < float(self.quantile) <= 1.0):
            raise ValueError(f"`quantile` must be in (0, 1], got {self.quantile!r}.")
        self.quantile = float(self.quantile)
        self.mean_: Optional[np.ndarray] = None
        self.prec_: Optional[np.ndarray] = None
        self.radius_: float = 0.0
        self._B: Optional[Any] = None
        self._mean_b: Optional[Any] = None
        self._prec_b: Optional[Any] = None

    def fit(self, X_train: Any, *, radius_scale: float = 1.05) -> "ManifoldGuard":
        if radius_scale <= 0.0 or not math.isfinite(float(radius_scale)):
            raise ValueError(f"`radius_scale` must be finite and > 0, got {radius_scale!r}.")
        raw = X_train.data if isinstance(X_train, Observer) else X_train
        B = resolve_backend(self.device, self.dtype, inputs=raw)
        with B.context():
            arr = B.to_2d(raw, "ManifoldGuard.fit", allow_nan=False)
            if int(arr.shape[0]) < 4 or int(arr.shape[1]) < 1:
                raise ValueError(
                    f"`ManifoldGuard.fit` expects 2D array with shape >= (4, 1), got {tuple(arr.shape)}."
                )
            mu, cov = B.ledoit_wolf_cov(arr)
            vals, vecs = B.eigh(cov)
            floor = max(1e-12, B.scalar(B.amax(vals)) * 1e-10)
            inv_vals = 1.0 / B.clip(vals, min_val=floor)
            prec = 0.5 * ((vecs * inv_vals[None, :]) @ vecs.T + ((vecs * inv_vals[None, :]) @ vecs.T).T)
            dx = arr - mu[None, :]
            d_sq = B.sum((dx @ prec) * dx, axis=1)
            r_q = math.sqrt(max(1e-12, B.scalar(B.quantile(d_sq, self.quantile))))

            self._B = B
            self._mean_b = mu
            self._prec_b = prec
            self.mean_ = B.to_numpy(mu)
            self.prec_ = B.to_numpy(prec)
            self.radius_ = r_q * float(radius_scale)
            return self

    def mahalanobis(self, X: Any, *, as_tensor: Optional[bool] = None) -> Any:
        if self.mean_ is None or self.prec_ is None:
            raise RuntimeError("Call `ManifoldGuard.fit()` before `.mahalanobis()`.")
        ret_tensor = is_torch_tensor(X) if as_tensor is None else bool(as_tensor)
        B = resolve_backend(self.device, self.dtype, inputs=X, as_tensor=ret_tensor)
        with B.context():
            arr = B.to_1d_or_2d(X, "ManifoldGuard.mahalanobis", allow_nan=False)
            was_1d = arr.ndim == 1
            mat = arr[None, :] if was_1d else arr
            mu_b = self._mean_b if (self._B is B and self._mean_b is not None) else B.asarray(self.mean_)
            pr_b = self._prec_b if (self._B is B and self._prec_b is not None) else B.asarray(self.prec_)
            dx = mat - mu_b[None, :]
            d_sq = B.clip(B.sum((dx @ pr_b) * dx, axis=1), min_val=0.0)
            d = B.sqrt(d_sq)
            if was_1d:
                return d[0] if ret_tensor else B.scalar(d[0])
            return B.to_output(d, as_tensor=ret_tensor)

    def clamp(self, X: Any, *, as_tensor: Optional[bool] = None) -> Any:
        """Pull out-of-support rows smoothly back onto the Mahalanobis trust boundary around `mean_`."""
        if self.mean_ is None or self.prec_ is None:
            raise RuntimeError("Call `ManifoldGuard.fit()` before `.clamp()`.")
        ret_tensor = is_torch_tensor(X) if as_tensor is None else bool(as_tensor)
        B = resolve_backend(self.device, self.dtype, inputs=X, as_tensor=ret_tensor)
        with B.context():
            arr = B.to_1d_or_2d(X, "ManifoldGuard.clamp", allow_nan=False)
            was_1d = arr.ndim == 1
            mat = arr[None, :] if was_1d else arr
            mu_b = self._mean_b if (self._B is B and self._mean_b is not None) else B.asarray(self.mean_)
            pr_b = self._prec_b if (self._B is B and self._prec_b is not None) else B.asarray(self.prec_)
            dx = mat - mu_b[None, :]
            dist = B.sqrt(B.clip(B.sum((dx @ pr_b) * dx, axis=1), min_val=0.0))
            scale = B.where(dist > self.radius_, self.radius_ / B.clip(dist, min_val=1e-12), 1.0)
            clamped = mu_b[None, :] + dx * scale[:, None]
            out = clamped[0] if was_1d else clamped
            return B.to_output(out, as_tensor=ret_tensor)
