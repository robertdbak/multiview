"""Checks V00-V04: Raw data / anti-preprocessing check, row alignment null test, clock/split leakage, periodic units, & sink scrubbing."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from multiobserver import SinkScrubber

from ..spec import NanPolicy, ObserverSpec, StudySpec, ValidityCheck

_PREPROCESSED_NAME_RE = re.compile(
    r"^(pc[_-]?\d+|pca[_-]?\d+|svd[_-]?\d+|umap[_-]?\d+|tsne[_-]?\d+|ica[_-]?\d+|zscore[_-]|scaled[_-])",
    re.IGNORECASE,
)
_NORMALIZED_OBS_NAME_RE = re.compile(
    r"(^normalized$|[_/-]normalized$|log_cp|lognorm|log1p|[_/-]clr$|^clr$|tfidf|[_/-]zscore|[_/-]scaled|"
    r"corrected_counts|^x_pca$|^x_umap$|^x_tsne$|[_/-]nosink$)",
    re.IGNORECASE,
)


_LINEAR_IDENTITY_TOL = 1e-6  # Numerical tolerance for exact noiseless linear/Gram identity


def is_sparse_matrix(x: Any) -> bool:
    """Return True when `x` is a 2D SciPy sparse matrix (`csr_matrix` / `csc_matrix`)."""
    return hasattr(x, "tocsr") and hasattr(x, "nnz") and getattr(x, "ndim", 0) == 2


def dense_probe_2d(x: Any, *, max_rows: int = 2048, max_cols: int = 512) -> np.ndarray:
    """Return a bounded dense float64 2D probe for fast diagnostics without densifying huge CSR matrices."""
    if is_sparse_matrix(x):
        n, d = int(x.shape[0]), int(x.shape[1])
        r_step = max(1, n // max_rows)
        c_step = max(1, d // max_cols)
        sub = x[::r_step, ::c_step]
        return np.asarray(sub.toarray(), dtype=np.float64)
    arr = np.asarray(x, dtype=np.float64)
    return arr[:, None] if arr.ndim == 1 else arr


def has_any_nan(x: Any) -> bool:
    """Check whether dense or sparse matrix `x` contains any NaN entry in `O(nnz)`."""
    if is_sparse_matrix(x):
        return bool(np.isnan(x.data).any())
    return bool(np.isnan(x).any())


def _use_cuda(device: str = "auto") -> bool:
    if device == "cpu":
        return False
    try:
        import torch

        if device == "cuda":
            return bool(torch.cuda.is_available())
        return device == "auto" and bool(torch.cuda.is_available())
    except ImportError:
        return False


def _svd(x: np.ndarray, *, full_matrices: bool = False, compute_uv: bool = True, use_cuda: bool = False):
    """`np.linalg.svd` via LAPACK `dgesdd` with `gesvd` fallback."""
    del use_cuda
    try:
        return np.linalg.svd(x, full_matrices=full_matrices, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        from scipy import linalg as sp_la
        return sp_la.svd(x, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver="gesvd")


def _qr(x: np.ndarray, *, use_cuda: bool = False):
    """`np.linalg.qr(mode="reduced")` with an optional CUDA float64 path (returns NumPy either way)."""
    if not use_cuda:
        return np.linalg.qr(x, mode="reduced")
    import torch

    q, r = torch.linalg.qr(torch.as_tensor(np.ascontiguousarray(x, dtype=np.float64), device="cuda"), mode="reduced")
    return q.cpu().numpy(), r.cpu().numpy()


def _chatterjee_col_prep(mat: np.ndarray, *, use_cuda: bool = False) -> tuple[Any, Any, Any, Any]:
    """Precompute `(ord, r_orig, den, xi_self)` for `(N, D)` on CUDA (`torch.inference_mode`) or CPU NumPy."""
    n, d = mat.shape
    if use_cuda:
        import torch

        with torch.inference_mode():
            mt = torch.as_tensor(mat, device="cuda", dtype=torch.float64)
            ord_m = torch.argsort(mt, dim=0, stable=True)
            ms = torch.gather(mt, 0, ord_m)
            idx = torch.arange(n, device="cuda", dtype=torch.long).unsqueeze(1)
            ones_b = torch.ones((1, d), device="cuda", dtype=torch.bool)
            first = torch.cat([ones_b, ms[1:] != ms[:-1]], dim=0)
            last = torch.cat([ms[:-1] != ms[1:], ones_b], dim=0)
            z0 = torch.zeros((1, 1), device="cuda", dtype=torch.long)
            run_start = torch.cummax(torch.where(first, idx, z0), dim=0).values
            run_end = (n - 1) - torch.cummax(torch.where(torch.flip(last, [0]), idx, z0), dim=0).values.flip([0])
            r_sorted = (run_end + 1).to(torch.float64)
            l_sorted = (n - run_start).to(torch.float64)
            r_orig = torch.empty((n, d), device="cuda", dtype=torch.float64)
            r_orig.scatter_(0, ord_m, r_sorted)
            den = 2.0 * torch.sum(l_sorted * (float(n) - l_sorted), dim=0)
            num_self = float(n) * torch.sum(torch.abs(torch.diff(r_sorted, dim=0)), dim=0)
            xi_self = torch.where(den > 0.0, 1.0 - num_self / torch.clamp(den, min=1.0), 0.0)
            return ord_m, r_orig, den, torch.clamp(xi_self, min=1e-12)

    ord_m_np = np.argsort(mat, axis=0, kind="mergesort")
    ms_np = np.take_along_axis(mat, ord_m_np, axis=0)
    idx_np = np.arange(n, dtype=np.int64)[:, None]
    first_np = np.vstack([np.ones((1, d), dtype=bool), ms_np[1:] != ms_np[:-1]])
    last_np = np.vstack([ms_np[:-1] != ms_np[1:], np.ones((1, d), dtype=bool)])
    run_start_np = np.maximum.accumulate(np.where(first_np, idx_np, 0), axis=0)
    run_end_np = (n - 1) - np.maximum.accumulate(np.where(last_np[::-1], idx_np, 0), axis=0)[::-1]
    r_sorted_np = (run_end_np + 1).astype(np.float64)
    l_sorted_np = (n - run_start_np).astype(np.float64)
    r_orig_np = np.empty((n, d), dtype=np.float64)
    np.put_along_axis(r_orig_np, ord_m_np, r_sorted_np, axis=0)
    den_np = 2.0 * np.sum(l_sorted_np * (float(n) - l_sorted_np), axis=0)
    num_self_np = float(n) * np.sum(np.abs(np.diff(r_sorted_np, axis=0)), axis=0)
    xi_self_np = np.where(den_np > 0.0, 1.0 - num_self_np / np.maximum(den_np, 1.0), 0.0)
    return ord_m_np, r_orig_np, den_np, np.maximum(xi_self_np, 1e-12)


def _matched_functional_xi_cached(
    na: str,
    nb: str,
    xa: np.ndarray,
    xb: np.ndarray,
    mask_key: bytes,
    prep_cache: dict[tuple[str, bytes], tuple[Any, Any, Any, Any, Any]],
    *,
    use_cuda: bool = False,
) -> tuple[float, int]:
    """Self-normalized Chatterjee functional dependence `max(xi(X,Y)/xi(Y,Y), xi(Y,X)/xi(X,X))` across active channels."""
    if xa.shape != xb.shape or xa.shape[0] < 8 or xa.shape[1] < 1:
        return 0.0, 0
    ka = (na, mask_key)
    if ka not in prep_cache:
        sa = xa.std(axis=0) > 1e-12
        ord_a, r_a, den_a, xi_aa = _chatterjee_col_prep(xa, use_cuda=use_cuda)
        prep_cache[ka] = (sa, ord_a, r_a, den_a, xi_aa)
    kb = (nb, mask_key)
    if kb not in prep_cache:
        sb = xb.std(axis=0) > 1e-12
        ord_b, r_b, den_b, xi_bb = _chatterjee_col_prep(xb, use_cuda=use_cuda)
        prep_cache[kb] = (sb, ord_b, r_b, den_b, xi_bb)

    sa, ord_a, r_a, den_a, xi_aa = prep_cache[ka]
    sb, ord_b, r_b, den_b, xi_bb = prep_cache[kb]
    act = sa & sb
    n_act = int(np.sum(act))
    if n_act < 1:
        return 0.0, 0

    n_f = float(xa.shape[0])
    if use_cuda:
        import torch

        with torch.inference_mode():
            act_t = torch.as_tensor(act, device="cuda", dtype=torch.bool)
            r_b_by_a = torch.gather(r_b[:, act_t], 0, ord_a[:, act_t])
            r_a_by_b = torch.gather(r_a[:, act_t], 0, ord_b[:, act_t])
            xi_ab = 1.0 - (n_f * torch.sum(torch.abs(torch.diff(r_b_by_a, dim=0)), dim=0)) / torch.clamp(den_b[act_t], min=1.0)
            xi_ba = 1.0 - (n_f * torch.sum(torch.abs(torch.diff(r_a_by_b, dim=0)), dim=0)) / torch.clamp(den_a[act_t], min=1.0)
            best_t = torch.clamp(torch.maximum(xi_ab / xi_bb[act_t], xi_ba / xi_aa[act_t]), 0.0, 1.0)
            return float(torch.median(best_t).item()), n_act

    r_b_by_a_np = np.take_along_axis(r_b[:, act], ord_a[:, act], axis=0)
    r_a_by_b_np = np.take_along_axis(r_a[:, act], ord_b[:, act], axis=0)
    xi_ab_np = 1.0 - (n_f * np.sum(np.abs(np.diff(r_b_by_a_np, axis=0)), axis=0)) / np.maximum(den_b[act], 1.0)
    xi_ba_np = 1.0 - (n_f * np.sum(np.abs(np.diff(r_a_by_b_np, axis=0)), axis=0)) / np.maximum(den_a[act], 1.0)
    best_per_col = np.clip(np.maximum(xi_ab_np / xi_bb[act], xi_ba_np / xi_aa[act]), 0.0, 1.0)
    return float(np.median(best_per_col)), n_act


def _split_half_linear_r2_cuda(za: np.ndarray, zb: np.ndarray, i1: np.ndarray, i2: np.ndarray) -> float:
    """CUDA float64 twin of `_split_half_linear_r2`'s NumPy path (same math, same split)."""
    import torch

    za_t = torch.as_tensor(np.asarray(za), device="cuda", dtype=torch.float64)
    zb_t = torch.as_tensor(np.asarray(zb), device="cuda", dtype=torch.float64)
    j1 = torch.as_tensor(i1, device="cuda", dtype=torch.long)
    j2 = torch.as_tensor(i2, device="cuda", dtype=torch.long)

    def _dir_r2(x_tr, y_tr, x_te, y_te) -> float:
        mx, my = x_tr.mean(dim=0, keepdim=True), y_tr.mean(dim=0, keepdim=True)
        xc_tr, yc_tr = x_tr - mx, y_tr - my
        xc_te, yc_te = x_te - mx, y_te - my
        denom = float((yc_te * yc_te).sum())
        if denom <= 1e-12:
            return 0.0
        n_tr, d_x = xc_tr.shape
        if d_x <= n_tr:
            gram = xc_tr.T @ xc_tr
            vals, vecs = torch.linalg.eigh(0.5 * (gram + gram.T))
            top = float(vals[-1]) if vals.numel() else 0.0
            if top <= 1e-24:
                return 0.0
            lam = max(1e-10, _LINEAR_IDENTITY_TOL * top)
            w = (vecs / (vals.clamp(min=0.0) + lam)[None, :]) @ (vecs.T @ (xc_tr.T @ yc_tr))
            pred_te = xc_te @ w
        else:
            k_tr = xc_tr @ xc_tr.T
            vals, vecs = torch.linalg.eigh(0.5 * (k_tr + k_tr.T))
            top = float(vals[-1]) if vals.numel() else 0.0
            if top <= 1e-24:
                return 0.0
            lam = max(1e-10, _LINEAR_IDENTITY_TOL * top)
            alpha = (vecs / (vals.clamp(min=0.0) + lam)[None, :]) @ (vecs.T @ yc_tr)
            pred_te = (xc_te @ xc_tr.T) @ alpha
        return float(1.0 - ((yc_te - pred_te) ** 2).sum() / denom)

    return 0.5 * (
        _dir_r2(za_t[j1], zb_t[j1], za_t[j2], zb_t[j2]) + _dir_r2(za_t[j2], zb_t[j2], za_t[j1], zb_t[j1])
    )


def _split_half_linear_r2(za: np.ndarray, zb: np.ndarray, seed: int = 0, *, use_cuda: bool = False) -> float:
    """Out-of-sample split-half SVD-ridge linear R^2 from `za` -> `zb` (handles arbitrary D >> N)."""
    n = za.shape[0]
    if n < 12:
        return 0.0
    perm = np.random.default_rng(seed).permutation(n)
    h = n // 2
    i1, i2 = perm[:h], perm[h:]
    if use_cuda:
        return _split_half_linear_r2_cuda(za, zb, i1, i2)

    def _dir_r2(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> float:
        mx, my = x_tr.mean(axis=0, keepdims=True), y_tr.mean(axis=0, keepdims=True)
        xc_tr, yc_tr = x_tr - mx, y_tr - my
        xc_te, yc_te = x_te - mx, y_te - my
        denom = float(np.sum(yc_te * yc_te))
        if denom <= 1e-12:
            return 0.0
        n_tr, d_x = xc_tr.shape
        if d_x <= n_tr:
            gram = xc_tr.T @ xc_tr
            vals, vecs = np.linalg.eigh(0.5 * (gram + gram.T))
            top = float(vals[-1]) if vals.size else 0.0
            if top <= 1e-24:
                return 0.0
            lam = max(1e-10, _LINEAR_IDENTITY_TOL * top)
            w = (vecs / (np.maximum(vals, 0.0) + lam)[None, :]) @ (vecs.T @ (xc_tr.T @ yc_tr))
            pred_te = xc_te @ w
        else:
            # Exact Woodbury dual identity: X_te (X_tr^T X_tr + lam I)^-1 X_tr^T Y_tr == (X_te X_tr^T) (X_tr X_tr^T + lam I)^-1 Y_tr
            k_tr = xc_tr @ xc_tr.T
            vals, vecs = np.linalg.eigh(0.5 * (k_tr + k_tr.T))
            top = float(vals[-1]) if vals.size else 0.0
            if top <= 1e-24:
                return 0.0
            lam = max(1e-10, _LINEAR_IDENTITY_TOL * top)
            alpha = (vecs / (np.maximum(vals, 0.0) + lam)[None, :]) @ (vecs.T @ yc_tr)
            pred_te = (xc_te @ xc_tr.T) @ alpha
        return float(1.0 - np.sum((yc_te - pred_te) ** 2) / denom)

    return 0.5 * (_dir_r2(za[i1], zb[i1], za[i2], zb[i2]) + _dir_r2(za[i2], zb[i2], za[i1], zb[i1]))


def _offdiag_gram_r2(ma: np.ndarray, mb: np.ndarray) -> float:
    """Squared Pearson correlation between off-diagonal sample Gram entries `(N, N)` — invariant to D x D orthogonal maps."""
    n = int(ma.shape[0])
    if n < 12 or ma.shape[1] < 2 or mb.shape[1] < 2:
        return 0.0
    ga = ma @ ma.T
    gb = mb @ mb.T
    iu = np.triu_indices(n, k=1)
    va = ga[iu] - float(np.mean(ga[iu]))
    vb = gb[iu] - float(np.mean(gb[iu]))
    denom = float(np.sum(va * va) * np.sum(vb * vb))
    if denom <= 1e-20:
        return 0.0
    r = float(np.sum(va * vb)) / float(np.sqrt(denom))
    return r * r if r > 0.0 else 0.0


def inspect_raw_data_hygiene(
    observers: dict[str, np.ndarray],
    *,
    channel_names: dict[str, list[str]] | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Detect upstream pre-processing signatures across observers across all channels (CUDA when available, else NumPy).

    Flags:
      - `pre_standardized`: channels already Z-scored (mean ~ 0, std ~ 1)
      - `pre_reduced_pca_or_whitened`: near-orthogonal/whitened/monotone-PCA columns or PC*/SVD* names
      - `clipped_or_minmax`: min-max scaled onto [0, 1]/[-1, 1] or hard boundary clipping/saturation
      - `derived_view_pair`: one observer is near-deterministically derived/synced from another
      - `constant_channels`: zero-variance channels present
    """
    per_observer: dict[str, dict[str, Any]] = {}
    warnings_list: list[str] = []
    flagged_observers: list[str] = []
    total_channels = 0
    total_rows = 0

    raw_mats: dict[str, np.ndarray] = {}
    clean_mats: dict[str, np.ndarray] = {}
    for name, raw in observers.items():
        if is_sparse_matrix(raw):
            n_rows, d = int(raw.shape[0]), int(raw.shape[1])
            arr = dense_probe_2d(raw, max_rows=4096, max_cols=512)
        else:
            arr = np.asarray(raw, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            n_rows, d = arr.shape
        total_rows = n_rows
        total_channels += d
        raw_mats[name] = arr
        filled = _diag_fill(arr)
        clean_mats[name] = filled

        means = np.mean(filled, axis=0)
        stds = np.std(filled, axis=0)
        mins = np.min(filled, axis=0)
        maxs = np.max(filled, axis=0)
        active = stds > 1e-12
        n_const = int(np.sum(~active))
        n_active = int(np.sum(active))

        obs_flags: list[str] = []
        obs_notes: list[str] = []

        # 1. Pre-standardized (Z-scored) across all active channels
        if n_active >= 2 and n_rows >= 15:
            z_mask = (np.abs(means[active]) < 0.05) & (stds[active] >= 0.92) & (stds[active] <= 1.08)
            std_iqr = float(np.percentile(stds[active], 75) - np.percentile(stds[active], 25))
            if float(np.mean(z_mask)) >= 0.80 and std_iqr < 0.06:
                obs_flags.append("pre_standardized")
                obs_notes.append(
                    f"{int(np.sum(z_mask))}/{n_active} channels look Z-scored (mean≈0, std≈1)"
                )

        # 2. Pre-reduced PCA / SVD / whitened columns across all active channels (zero arbitrary channel cap)
        ch_list = (channel_names or {}).get(name) or []
        name_hits = sum(1 for c in ch_list if _PREPROCESSED_NAME_RE.match(str(c).strip()))
        pca_name_flag = len(ch_list) >= 2 and (name_hits / len(ch_list)) >= 0.60
        max_off_corr = 0.0
        mean_off_corr = 0.0
        if n_active >= 4 and n_rows >= 20:
            sub = filled[:, active]
            z = (sub - sub.mean(axis=0, keepdims=True)) / np.maximum(sub.std(axis=0, keepdims=True), 1e-12)
            d_act = int(z.shape[1])
            if d_act <= n_rows:
                corr = np.abs((z.T @ z) / max(1, n_rows))
                np.fill_diagonal(corr, 0.0)
                max_off_corr = float(np.max(corr))
                mean_off_corr = float(np.sum(corr) / max(1, d_act * (d_act - 1)))
            else:
                # Exact all-channel off-diagonal RMS correlation via N x N dual Gram identity ||Z^T Z||_F^2 = ||Z Z^T||_F^2
                gram = (z @ z.T) / max(1, n_rows)
                off_sq = max(0.0, float(np.sum(gram * gram)) - float(d_act))
                rms_off = float(np.sqrt(off_sq / max(1, d_act * (d_act - 1))))
                mean_off_corr = rms_off
                max_off_corr = rms_off

            act_stds = stds[active]
            dec_frac = float(np.mean(np.diff(act_stds) <= 1e-6)) if act_stds.size >= 4 else 0.0
            span_ratio = float(act_stds[0] / max(act_stds[-1], 1e-12)) if act_stds.size >= 4 else 1.0

            if pca_name_flag or (max_off_corr < 0.03 and mean_off_corr < 0.015) or (
                dec_frac >= 0.85 and span_ratio >= 1.5 and mean_off_corr < 0.05
            ):
                obs_flags.append("pre_reduced_pca_or_whitened")
                reason = (
                    "PC/SVD-named channels"
                    if pca_name_flag
                    else f"near-orthogonal/whitened columns (max |r|={max_off_corr:.3f}, mean |r|={mean_off_corr:.3f})"
                )
                obs_notes.append(f"appears pre-reduced via PCA/SVD/whitening ({reason})")
        elif pca_name_flag:
            obs_flags.append("pre_reduced_pca_or_whitened")
            obs_notes.append("channels appear pre-reduced (PC/SVD/UMAP/tSNE naming)")

        # 3. Min-max scaled or hard boundary-clipped continuous channels across all active channels
        if n_active >= 2 and n_rows >= 15:
            sub = filled[:, active]
            raw_act = arr[:, active]
            fin_act = np.isfinite(raw_act)
            has_frac = np.any(fin_act & (np.abs(np.where(fin_act, raw_act, 0.0) - np.round(np.where(fin_act, raw_act, 0.0))) > 1e-9), axis=0)
            c_mins = mins[active]
            c_maxs = maxs[active]
            mm01 = has_frac & (c_mins >= -0.01) & (c_mins <= 0.01) & (c_maxs >= 0.99) & (c_maxs <= 1.01)
            mm11 = has_frac & (c_mins >= -1.01) & (c_mins <= -0.99) & (c_maxs >= 0.99) & (c_maxs <= 1.01)
            if float(np.mean(mm01)) >= 0.80 or float(np.mean(mm11)) >= 0.80:
                obs_flags.append("clipped_or_minmax")
                rng_txt = "[0, 1]" if float(np.mean(mm01)) >= 0.80 else "[-1, 1]"
                obs_notes.append(f"channels appear min-max normalized to {rng_txt}")
            else:
                lo_pile = np.mean(sub <= c_mins[None, :] + 1e-12, axis=0)
                hi_pile = np.mean(sub >= c_maxs[None, :] - 1e-12, axis=0)
                cand_idx = np.flatnonzero((hi_pile > 0.12) | ((lo_pile > 0.12) & (np.abs(c_mins) > 1e-9)))
                clipped_cols = sum(1 for j in cand_idx if int(np.unique(sub[:, int(j)]).size) > 10)

                # Also detect shared global ceiling/floor clipping across wide tables (e.g. clipped at +/-4.0)
                g_min, g_max = float(np.min(c_mins)), float(np.max(c_maxs))
                at_g_ceil = int(np.sum(np.abs(c_maxs - g_max) <= 1e-12))
                at_g_floor = int(np.sum((np.abs(c_mins - g_min) <= 1e-12) & (abs(g_min) > 1e-9)))
                shared_cap = (
                    n_active >= 20
                    and at_g_ceil >= max(5, int(0.05 * n_active))
                    and at_g_floor >= max(5, int(0.05 * n_active))
                )
                if clipped_cols >= max(1, int(0.25 * n_active)):
                    obs_flags.append("clipped_or_minmax")
                    obs_notes.append(f"{clipped_cols}/{n_active} continuous channel(s) show >12% boundary clipping/saturation")
                elif shared_cap:
                    obs_flags.append("clipped_or_minmax")
                    obs_notes.append(
                        f"hard global ceiling/floor clipping at [{g_min:g}, {g_max:g}] across {at_g_floor}+{at_g_ceil} channels"
                    )

        # 4. Log1p-warped count/library-rate matrices or L2/simplex-normalized variants ("drop anything normalized")
        if _NORMALIZED_OBS_NAME_RE.search(str(name).strip()):
            obs_flags.append("normalized_variant")
            obs_notes.append(f"observer name {name!r} indicates a normalized/pre-processed variant")
        if n_active >= 6 and n_rows >= 15:
            fin_all = np.isfinite(arr)
            if bool(np.all(np.where(fin_all, arr, 0.0) >= -1e-9)) and float(np.max(filled)) <= 16.5:
                zero_frac = float(np.mean(np.abs(filled) <= 1e-12))
                if zero_frac >= 0.25 and float(np.max(filled)) > 1.05:
                    ex = np.expm1(np.clip(filled, 0.0, 20.0))
                    rs = np.sum(ex, axis=1)
                    pos_r = rs > 1e-6
                    if int(np.sum(pos_r)) >= 10:
                        rs_pos = rs[pos_r]
                        rs_cv = float(np.std(rs_pos) / max(float(np.mean(rs_pos)), 1e-12))
                        pos_vals = ex[filled > 1e-9]
                        int_frac = (
                            float(np.mean(np.abs(pos_vals - np.round(pos_vals)) < 1e-3))
                            if pos_vals.size >= 20
                            else 0.0
                        )
                        if (rs_cv < 0.04 and float(np.median(rs_pos)) > 50.0) or int_frac >= 0.96:
                            obs_flags.append("pre_log_transformed")
                            obs_notes.append(
                                "channels appear log1p-warped from raw counts/library rates (use raw linear counts)"
                            )
            if d >= 4 and "pre_standardized" not in obs_flags:
                row_l2 = np.linalg.norm(filled, axis=1)
                pos_l2 = row_l2[row_l2 > 1e-9]
                if pos_l2.size >= 15 and abs(float(np.median(pos_l2)) - 1.0) < 1e-3 and float(np.std(pos_l2)) < 1e-4:
                    obs_flags.append("row_l2_normalized")
                    obs_notes.append("rows appear unit-L2 normalized (destroys physical amplitude units)")

        if n_const > 0:
            obs_notes.append(f"{n_const} constant zero-variance channel(s)")

        if obs_flags:
            flagged_observers.append(name)
            warnings_list.append(f"{name}: {'; '.join(obs_notes)}")

        per_observer[name] = {
            "n_channels": int(d),
            "n_active_channels": n_active,
            "n_constant_channels": n_const,
            "max_offdiag_corr": round(max_off_corr, 4),
            "flags": obs_flags,
            "notes": obs_notes,
            "status": "warn" if obs_flags else "pass",
        }

    # 4. Cross-observer derived / synced view check across arbitrary channel widths (linear + monotone transforms)
    obs_names = list(clean_mats.keys())
    derived_pairs: list[dict[str, Any]] = []
    use_cuda = _use_cuda(device)
    xi_prep_cache: dict[tuple[str, bytes], tuple[Any, Any, Any, Any, Any]] = {}
    if len(obs_names) >= 2 and total_rows >= 15:
        for i in range(len(obs_names)):
            for j in range(i + 1, len(obs_names)):
                na, nb = obs_names[i], obs_names[j]
                ra_raw, rb_raw = raw_mats[na], raw_mats[nb]
                common_fin = np.isfinite(ra_raw).all(axis=1) & np.isfinite(rb_raw).all(axis=1)
                if int(np.sum(common_fin)) >= 15:
                    xa, xb = ra_raw[common_fin], rb_raw[common_fin]
                    mask_key = common_fin.tobytes()
                else:
                    xa, xb = clean_mats[na], clean_mats[nb]
                    mask_key = b"all"

                n_eff = int(xa.shape[0])
                za = xa - xa.mean(axis=0, keepdims=True)
                zb = xb - xb.mean(axis=0, keepdims=True)
                sa, sb = za.std(axis=0), zb.std(axis=0)
                if not (np.any(sa > 1e-12) and np.any(sb > 1e-12)):
                    continue
                za_act = za[:, sa > 1e-12] / sa[sa > 1e-12]
                zb_act = zb[:, sb > 1e-12] / sb[sb > 1e-12]

                func_xi, _ = _matched_functional_xi_cached(
                    na, nb, xa, xb, mask_key, xi_prep_cache, use_cuda=use_cuda
                )
                exact_two_piece_bound = float(max(0, n_eff - 5)) / float(max(1, n_eff - 2))
                is_exact_functional = func_xi >= exact_two_piece_bound - _LINEAR_IDENTITY_TOL

                gram_r2 = max(_offdiag_gram_r2(za, zb), _offdiag_gram_r2(za_act, zb_act))
                dof_ceiling = 1.0 - 1.0 / float(max(2, n_eff))
                if is_exact_functional or (1.0 - gram_r2) <= _LINEAR_IDENTITY_TOL:
                    r2_split = gram_r2
                else:
                    r2_split = max(
                        _split_half_linear_r2(za_act, zb_act, seed=0, use_cuda=use_cuda),
                        _split_half_linear_r2(zb_act, za_act, seed=0, use_cuda=use_cuda),
                    )
                r2_max = max(r2_split, gram_r2)
                is_exact_linear = (1.0 - r2_max) <= _LINEAR_IDENTITY_TOL
                is_synced = is_exact_linear or is_exact_functional

                # Flag near-deterministic physical clones (residual variance < 1 / N_eff DOF) as warnings for V06 merge
                if is_synced or r2_split > dof_ceiling:
                    derived_pairs.append(
                        {
                            "observer_a": na,
                            "observer_b": nb,
                            "linear_r2": round(r2_max, 6),
                            "chatterjee_xi": round(func_xi, 6),
                            "is_synced": bool(is_synced),
                        }
                    )
                    detail = (
                        f"Chatterjee ξ={func_xi:.4f}, linear R²={r2_max:.4f}"
                        if func_xi > 0.0
                        else f"linear R²={r2_max:.4f}"
                    )
                    warnings_list.append(
                        f"({na}, {nb}) look mathematically synced/derived from one another ({detail}) — avoid fabricating multiple views from one table"
                    )

    is_clean = (len(flagged_observers) == 0) and (len(derived_pairs) == 0)
    if is_clean:
        summary = (
            f"Raw data check passed across {len(observers)} observer(s) ({total_rows} samples × {total_channels} raw channels retained; "
            "no upstream Z-scoring, PCA/SVD whitening, min-max clipping, or derived view copies detected)."
        )
    else:
        summary = (
            f"Potential upstream pre-processing detected ({len(warnings_list)} finding(s)): "
            + " | ".join(warnings_list[:3])
        )

    return {
        "status": "pass" if is_clean else "warn",
        "is_clean_raw": is_clean,
        "n_rows": int(total_rows),
        "n_observers": len(observers),
        "total_channels": int(total_channels),
        "flagged_observers": flagged_observers,
        "derived_pairs": derived_pairs,
        "warnings": warnings_list,
        "per_observer": per_observer,
        "summary": summary,
        "recommendation": (
            None
            if is_clean
            else (
                "Pass pure, un-preprocessed raw measurements directly (do NOT Z-score, min-max scale, PCA/SVD-truncate, "
                "clip, or fabricate derived transforms of a single table). Observer Algebra is scale-invariant and handles "
                "cross-observer scaling, batch offsets, and shared-subspace recovery internally using all raw features."
            )
        ),
    }


def prune_synced_observers(
    observers: dict[str, np.ndarray],
    *,
    channel_names: dict[str, list[str]] | None = None,
    protected: set[str] | None = None,
    drop_normalized: bool = True,
    device: str = "auto",
) -> tuple[dict[str, np.ndarray], list[str], dict[str, Any]]:
    """Automatically detect and drop normalized variants and deterministically synced/derived observer copies.

    1. When `drop_normalized=True`, any observer flagged as a normalized/pre-processed variant
       (`normalized_variant`, `pre_standardized`, `pre_reduced_pca_or_whitened`, `clipped_or_minmax`,
       `pre_log_transformed`, `row_l2_normalized`) is automatically dropped whenever at least one
       un-normalized raw observer is present.
    2. Across remaining synced equivalence groups, keeps any `protected` observer, else the cleanest
       raw observer (breaking ties by preserving original dictionary order).
    """
    info = inspect_raw_data_hygiene(observers, channel_names=channel_names, device=device)
    names = list(observers.keys())
    per_obs = info["per_observer"]
    prot = set(protected or ())
    dropped_set: set[str] = set()

    if drop_normalized and len(observers) > 1:
        norm_flagged = [
            nm
            for nm in names
            if nm not in prot and bool(per_obs.get(nm, {}).get("flags"))
        ]
        if norm_flagged and len(norm_flagged) < len(names):
            dropped_set.update(norm_flagged)

    synced_pairs = [p for p in info["derived_pairs"] if p.get("is_synced", False)]
    active_names = [nm for nm in names if nm not in dropped_set]
    if synced_pairs and len(active_names) > 1:
        idx_map = {nm: idx for idx, nm in enumerate(names)}

        def _quality_key(nm: str) -> tuple[int, int, int, int, float, int]:
            flags = set(per_obs.get(nm, {}).get("flags", []))
            raw_m = observers[nm]
            if is_sparse_matrix(raw_m):
                nan_frac = float(np.sum(np.isnan(raw_m.data)) / max(1, raw_m.shape[0] * raw_m.shape[1]))
            else:
                arr = np.asarray(raw_m, dtype=np.float64)
                nan_frac = float(np.mean(np.isnan(arr)))
            return (
                0 if nm in prot else 1,
                1 if "clipped_or_minmax" in flags else 0,
                1 if "pre_standardized" in flags else 0,
                len(flags),
                round(nan_frac, 6),
                idx_map[nm],
            )

        adj: dict[str, set[str]] = {nm: set() for nm in active_names}
        for p in synced_pairs:
            a, b = str(p["observer_a"]), str(p["observer_b"])
            if a in adj and b in adj:
                adj[a].add(b)
                adj[b].add(a)

        visited: set[str] = set()
        for nm in active_names:
            if nm in visited or not adj[nm]:
                continue
            comp: list[str] = []
            stack = [nm]
            visited.add(nm)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
            if len(comp) >= 2:
                best = min(comp, key=_quality_key)
                for member in comp:
                    if member != best and member not in prot:
                        dropped_set.add(member)

    dropped_ordered = [nm for nm in names if nm in dropped_set]
    pruned = {nm: arr for nm, arr in observers.items() if nm not in dropped_set}
    return pruned, dropped_ordered, info


def run_v00_raw_data_hygiene(
    observers: dict[str, np.ndarray],
    *,
    channel_names: dict[str, list[str]] | None = None,
    dropped_observers: list[str] | None = None,
    pre_prune_info: dict[str, Any] | None = None,
    enforce_raw_data: bool = True,
) -> ValidityCheck:
    """V00: Enforce the Raw-Data Axiom (drop normalized variants; block if kept observers are pre-processed)."""
    info = inspect_raw_data_hygiene(observers, channel_names=channel_names)
    dropped = list(dropped_observers or [])
    kept_flagged = list(info["flagged_observers"])

    if enforce_raw_data and kept_flagged:
        return ValidityCheck(
            check_id="V00_raw_data_hygiene",
            title="Raw Input Check (No Duplicate Pre-Processed Slots)",
            status="fail",
            summary=(
                f"Pre-processed or normalized input detected on {kept_flagged} ({' | '.join(info['warnings'][:3])}). "
                "Supply raw measurements or set enforce_raw_data=False to proceed with a warning."
            ),
            metrics={
                "is_clean_raw": False,
                "enforce_raw_data": True,
                "n_observers": info["n_observers"],
                "total_channels": info["total_channels"],
                "dropped_observers": dropped,
                "flagged_observers": kept_flagged,
                "derived_pairs": info["derived_pairs"],
                "per_observer": info["per_observer"],
            },
            action_taken=f"Blocked normalized/pre-processed observer(s): {', '.join(kept_flagged)}",
            recommendation=info["recommendation"],
        )

    if dropped:
        pre_pairs = (pre_prune_info or {}).get("derived_pairs", info["derived_pairs"])
        kept_notes = info["warnings"]
        extra = f" Remaining warnings on kept observers: {' | '.join(kept_notes[:2])}." if kept_notes else ""
        return ValidityCheck(
            check_id="V00_raw_data_hygiene",
            title="Raw Input Check (No Duplicate Pre-Processed Slots)",
            status="auto_fixed",
            summary=(
                f"Automatically dropped {len(dropped)} normalized/synced observer variant(s) "
                f"({', '.join(dropped)}), keeping {len(observers)} pure raw observer(s).{extra}"
            ),
            metrics={
                "is_clean_raw": len(kept_flagged) == 0,
                "enforce_raw_data": bool(enforce_raw_data),
                "n_observers": info["n_observers"],
                "total_channels": info["total_channels"],
                "dropped_observers": dropped,
                "flagged_observers": kept_flagged,
                "derived_pairs": pre_pairs,
                "per_observer": info["per_observer"],
            },
            action_taken=f"Dropped normalized/synced observer variant(s): {', '.join(dropped)}",
            recommendation=info["recommendation"],
        )

    return ValidityCheck(
        check_id="V00_raw_data_hygiene",
        title="Raw Input Check (No Duplicate Pre-Processed Slots)",
        status=info["status"],
        summary=info["summary"],
        metrics={
            "is_clean_raw": info["is_clean_raw"],
            "enforce_raw_data": bool(enforce_raw_data),
            "n_observers": info["n_observers"],
            "total_channels": info["total_channels"],
            "dropped_observers": [],
            "flagged_observers": kept_flagged,
            "derived_pairs": info["derived_pairs"],
            "per_observer": info["per_observer"],
        },
        recommendation=info["recommendation"],
    )


def _diag_fill(arr: np.ndarray) -> np.ndarray:
    if not np.isnan(arr).any():
        return arr
    mask = np.isnan(arr)
    valid = np.any(~mask, axis=0)
    cm = np.zeros(arr.shape[1], dtype=np.float64)
    if np.any(valid):
        cm[valid] = np.nanmean(arr[:, valid], axis=0)
    out = arr.copy()
    r, c = np.where(mask)
    out[r, c] = cm[c]
    return out


def prepare_observer_arrays(
    observers: dict[str, Any],
    *,
    nan_policy: NanPolicy = "auto",
) -> tuple[dict[str, Any], dict[str, np.ndarray | None], dict[str, float]]:
    """Coerce observer dictionary to 2D float64 dense or CSR sparse matrices and record missingness rates."""
    if not observers:
        raise ValueError("At least one observer must be provided.")
    if nan_policy not in ("auto", "raise", "marginalize"):
        raise ValueError(f"Unsupported nan_policy {nan_policy!r}; expected 'auto', 'raise', or 'marginalize'.")

    cleaned: dict[str, Any] = {}
    nan_masks: dict[str, np.ndarray | None] = {}
    missing_rates: dict[str, float] = {}
    n_expected: int | None = None

    for name, raw in observers.items():
        if is_sparse_matrix(raw):
            csr = raw.tocsr()
            if csr.dtype != np.float64:
                csr = csr.astype(np.float64)
            if n_expected is None:
                n_expected = int(csr.shape[0])
            elif int(csr.shape[0]) != n_expected:
                raise ValueError(
                    f"Row-count mismatch: observer {name!r} has {csr.shape[0]} rows, expected {n_expected}."
                )
            if np.any(np.isinf(csr.data)):
                raise ValueError(f"Observer {name!r} contains +/-Inf values.")
            n_nan = int(np.sum(np.isnan(csr.data)))
            miss_rate = float(n_nan / max(1, int(csr.shape[0]) * int(csr.shape[1])))
            if n_nan > 0 and nan_policy == "raise":
                raise ValueError(
                    f"Observer {name!r} has {miss_rate:.1%} NaN entries under nan_policy='raise'. "
                    "Opt into nan_policy='marginalize' for exact Rubin zero-precision marginalization."
                )
            missing_rates[name] = miss_rate
            nan_masks[name] = None
            cleaned[name] = csr
            continue

        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"Observer {name!r} must be 1D or 2D, got shape {arr.shape}.")
        if n_expected is None:
            n_expected = arr.shape[0]
        elif arr.shape[0] != n_expected:
            raise ValueError(
                f"Row-count mismatch: observer {name!r} has {arr.shape[0]} rows, expected {n_expected}."
            )
        if np.any(np.isinf(arr)):
            raise ValueError(f"Observer {name!r} contains +/-Inf values.")

        mask = np.isnan(arr)
        miss_rate = float(np.mean(mask))
        missing_rates[name] = miss_rate
        nan_masks[name] = mask

        if np.any(mask) and nan_policy == "raise":
            raise ValueError(
                f"Observer {name!r} has {miss_rate:.1%} NaN entries under nan_policy='raise'. "
                "Opt into nan_policy='marginalize' for exact Rubin zero-precision marginalization."
            )
        cleaned[name] = arr.copy() if np.any(mask) else arr

    return cleaned, nan_masks, missing_rates


def _lift_for_alignment(x: np.ndarray) -> np.ndarray:
    xf = _diag_fill(x)
    cmin, cmax = float(np.min(xf)), float(np.max(xf))
    if cmin >= -185.0 and cmax <= 365.0 and (cmax - cmin) > 250.0:
        rad = np.deg2rad(xf)
        return np.hstack([xf, np.cos(rad), np.sin(rad)])
    return xf


def _split_half_cross_corr(a0: np.ndarray, b0: np.ndarray, seed: int = 0, *, use_cuda: bool = False) -> float:
    n = a0.shape[0]
    if n < 6:
        return 0.0
    perm = np.random.default_rng(seed).permutation(n)
    h = n // 2
    ia, ib = perm[:h], perm[h:]

    def _orient(xa_tr: np.ndarray, xb_tr: np.ndarray, xa_te: np.ndarray, xb_te: np.ndarray) -> float:
        ma, mb = xa_tr.mean(axis=0, keepdims=True), xb_tr.mean(axis=0, keepdims=True)
        sa = np.where(xa_tr.std(axis=0, keepdims=True) > 1e-12, xa_tr.std(axis=0, keepdims=True), 1.0)
        sb = np.where(xb_tr.std(axis=0, keepdims=True) > 1e-12, xb_tr.std(axis=0, keepdims=True), 1.0)
        za_tr, zb_tr = (xa_tr - ma) / sa, (xb_tr - mb) / sb
        za_te, zb_te = (xa_te - ma) / sa, (xb_te - mb) / sb
        ua, sva, vta = _svd(za_tr, use_cuda=use_cuda)
        ub, svb, vtb = _svd(zb_tr, use_cuda=use_cuda)
        if sva.size == 0 or svb.size == 0 or sva[0] <= 1e-12 or svb[0] <= 1e-12:
            return 0.0
        s2a, s2b = sva * sva, svb * svb
        la = max(1e-8, 0.10 * float(np.median(s2a[s2a > 1e-12])))
        lb = max(1e-8, 0.10 * float(np.median(s2b[s2b > 1e-12])))
        wa_s = sva / np.sqrt(s2a + la)
        wb_s = svb / np.sqrt(s2b + lb)
        uc, _, vtc = _svd((ua * wa_s[None, :]).T @ (ub * wb_s[None, :]), use_cuda=use_cuda)
        dir_a = vta.T @ ((wa_s / np.maximum(sva, 1e-12)) * uc[:, 0])
        dir_b = vtb.T @ ((wb_s / np.maximum(svb, 1e-12)) * vtc[0, :])
        pa = za_te @ dir_a
        pb = zb_te @ dir_b
        denom = float(np.std(pa) * np.std(pb))
        if denom <= 1e-12:
            return 0.0
        # Signed out-of-fold correlation along the train-oriented canonical axis (random noise averages near 0)
        return float(np.clip(np.mean((pa - pa.mean()) * (pb - pb.mean())) / denom, -1.0, 1.0))

    return max(0.0, 0.5 * (_orient(a0[ia], b0[ia], a0[ib], b0[ib]) + _orient(a0[ib], b0[ib], a0[ia], b0[ia])))


def _top_canonical_corr(a: Any, b: Any, *, seed: int = 0, use_cuda: bool = False) -> float:
    a_d = dense_probe_2d(a, max_rows=int(a.shape[0]), max_cols=512) if is_sparse_matrix(a) else a
    b_d = dense_probe_2d(b, max_rows=int(b.shape[0]), max_cols=512) if is_sparse_matrix(b) else b
    common_fin = np.isfinite(a_d).all(axis=1) & np.isfinite(b_d).all(axis=1)
    if int(np.sum(common_fin)) >= 12:
        a_use, b_use = a_d[common_fin], b_d[common_fin]
    else:
        a_use, b_use = a_d, b_d
    al, bl = _lift_for_alignment(a_use), _lift_for_alignment(b_use)
    if (al.shape[1] + bl.shape[1]) > max(4, int(0.20 * al.shape[0])):
        return _split_half_cross_corr(al, bl, seed=seed, use_cuda=use_cuda)
    a0 = al - al.mean(axis=0, keepdims=True)
    b0 = bl - bl.mean(axis=0, keepdims=True)
    qa, _ = _qr(a0, use_cuda=use_cuda)
    qb, _ = _qr(b0, use_cuda=use_cuda)
    if qa.size == 0 or qb.size == 0:
        return 0.0
    svals = _svd(qa.T @ qb, compute_uv=False, use_cuda=use_cuda)
    return float(np.clip(svals[0], 0.0, 1.0)) if svals.size else 0.0


def _deranged_perm(n_rows: int, rng: np.random.Generator, holdout_groups: Any | None = None) -> np.ndarray:
    if holdout_groups is None:
        return rng.permutation(n_rows)
    g_arr = np.asarray(holdout_groups).ravel()
    if g_arr.size != n_rows:
        return rng.permutation(n_rows)
    uniq, counts = np.unique(g_arr, return_counts=True)
    if uniq.size < 2:
        return rng.permutation(n_rows)
    g_order = uniq[np.argsort(-counts)]
    blocks = [rng.permutation(np.flatnonzero(g_arr == g)) for g in g_order]
    flat_src = np.concatenate(blocks)
    flat_dst = np.roll(flat_src, int(np.max(counts)))
    perm = np.empty(n_rows, dtype=np.int64)
    perm[flat_src] = flat_dst
    return perm


def run_v01_alignment(
    observers: dict[str, np.ndarray],
    missing_rates: dict[str, float],
    *,
    seed: int = 42,
    holdout_groups: Any | None = None,
    device: str = "auto",
) -> ValidityCheck:
    """V01: Verify row-to-row co-observation alignment against a deranged-row permutation null."""
    use_cuda = _use_cuda(device)
    names = list(observers.keys())
    n_rows = next(iter(observers.values())).shape[0]
    if len(names) < 2:
        return ValidityCheck(
            check_id="V01_alignment",
            title="Cross-Observer Row Alignment",
            status="warn",
            summary=f"Only M={len(names)} observer provided ({n_rows} rows); co-observation alignment cannot be tested.",
            metrics={"n_rows": n_rows, "n_observers": len(names), "missing_rates": missing_rates},
            recommendation=(
                "Provide M >= 3 co-observed instruments, modalities, or complementary feature blocks on the same "
                "samples so Observer Algebra can separate shared reality from private noise."
            ),
        )

    rng = np.random.default_rng(seed)
    aligned_corrs: list[float] = []
    shuffled_corrs: list[float] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            xi, xj = observers[names[i]], observers[names[j]]
            aligned_corrs.append(_top_canonical_corr(xi, xj, seed=seed, use_cuda=use_cuda))
            perm = _deranged_perm(n_rows, rng, holdout_groups=holdout_groups)
            shuffled_corrs.append(_top_canonical_corr(xi, xj[perm], seed=seed, use_cuda=use_cuda))

    margins = np.asarray(aligned_corrs, dtype=np.float64) - np.asarray(shuffled_corrs, dtype=np.float64)
    best_idx = int(np.argmax(margins))
    max_aligned = float(aligned_corrs[best_idx])
    paired_shuffled = float(shuffled_corrs[best_idx])
    margin = float(margins[best_idx])
    metrics = {
        "n_rows": n_rows,
        "n_observers": len(names),
        "max_aligned_cca": round(max_aligned, 4),
        "max_deranged_cca": round(paired_shuffled, 4),
        "alignment_margin": round(margin, 4),
        "missing_rates": {k: round(v, 4) for k, v in missing_rates.items()},
    }

    if margin < 0.05:
        return ValidityCheck(
            check_id="V01_alignment",
            title="Cross-Observer Row Alignment",
            status="fail",
            summary=(
                f"Cross-observer correlation ({max_aligned:.3f}) barely exceeds shuffled null ({paired_shuffled:.3f}). "
                "Check sample-ID / timestamp alignment or whether observers measure a shared state."
            ),
            metrics=metrics,
            recommendation="Use Sample-ID or Nearest-Timestamp (asof) alignment to synchronize observer tables.",
        )

    return ValidityCheck(
        check_id="V01_alignment",
        title="Cross-Observer Row Alignment",
        status="pass",
        summary=f"Verified {n_rows} co-observed samples across {len(names)} observers (aligned CCA={max_aligned:.3f} vs shuffled null={paired_shuffled:.3f}).",
        metrics=metrics,
    )


def run_v02_split_clock(
    *,
    n_samples: int,
    task: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    timestamps: np.ndarray | None = None,
    holdout_groups: np.ndarray | None = None,
    full_cohort: bool = False,
) -> ValidityCheck:
    """V02: Verify disjoint train/test split & monotonic clock ordering for dynamics."""
    if full_cohort:
        clock_ok = True
        if timestamps is not None:
            ts = np.asarray(timestamps, dtype=np.float64).ravel()
            clock_ok = bool(np.all(np.diff(ts) >= 0))
        if task == "dynamics" and not clock_ok:
            return ValidityCheck(
                check_id="V02_split_clock",
                title="Leak-Free Split & Clock Monotonicity",
                status="fail",
                summary="Dynamics mode requires monotonically increasing timestamps.",
                metrics={"n_samples": n_samples, "full_cohort": True, "clock_monotonic": False},
                recommendation="Sort rows by monotonically increasing timestamp before running Dynamics mode.",
            )
        return ValidityCheck(
            check_id="V02_split_clock",
            title="Leak-Free Split & Clock Monotonicity",
            status="pass",
            summary=f"Full-cohort descriptive mode ({n_samples} samples, 0 held out).",
            metrics={"n_train": n_samples, "n_test": 0, "full_cohort": True, "row_overlap": 0, "holdout_group_overlap": 0},
        )
    overlap = int(np.intersect1d(train_idx, test_idx).size)
    group_overlap = 0
    if holdout_groups is not None:
        tr_g = set(np.asarray(holdout_groups)[train_idx].tolist())
        te_g = set(np.asarray(holdout_groups)[test_idx].tolist())
        group_overlap = len(tr_g & te_g)

    clock_monotonic = True
    future_leak = False
    if timestamps is not None:
        ts = np.asarray(timestamps, dtype=np.float64).ravel()
        clock_monotonic = bool(np.all(np.diff(ts) >= 0))
        if holdout_groups is None and ts.size == n_samples:
            future_leak = bool(np.max(ts[train_idx]) > np.min(ts[test_idx]))

    metrics = {
        "n_train": int(train_idx.size),
        "n_test": int(test_idx.size),
        "row_overlap": overlap,
        "holdout_group_overlap": group_overlap,
        "clock_provided": timestamps is not None,
        "clock_monotonic": clock_monotonic,
        "future_leak": future_leak,
    }
    if overlap > 0 or group_overlap > 0:
        return ValidityCheck(
            check_id="V02_split_clock",
            title="Leak-Free Split & Clock Monotonicity",
            status="fail",
            summary=f"Split leakage detected (row overlap={overlap}, group overlap={group_overlap}).",
            metrics=metrics,
            recommendation=(
                "Pass entity/donor/patient/site IDs via `holdout_groups` (and use `cv_strategy='group_kfold'` or `'logo'`) "
                "so train and held-out splits share zero overlapping groups."
            ),
        )
    if task == "dynamics" and not clock_monotonic:
        return ValidityCheck(
            check_id="V02_split_clock",
            title="Leak-Free Split & Clock Monotonicity",
            status="fail",
            summary="Dynamics mode requires monotonically increasing timestamps.",
            metrics=metrics,
            recommendation="Sort samples by timestamp before running Dynamics.",
        )

    split_desc = (
        "disjoint group holdout"
        if holdout_groups is not None
        else ("forward temporal split" if timestamps is not None else "deterministic split")
    )
    return ValidityCheck(
        check_id="V02_split_clock",
        title="Leak-Free Split & Clock Monotonicity",
        status="pass",
        summary=f"Verified leak-free {split_desc} ({train_idx.size} train / {test_idx.size} held-out, 0 group overlap).",
        metrics=metrics,
    )


def run_v03_units_seam(
    observers: dict[str, Any],
    spec: StudySpec,
) -> tuple[ValidityCheck, dict[str, str | list[str]]]:
    """V03: Inspect physical units, circular S^1 angles, exposure normalization traps, & channel-scale physics.

    When an observer's unit was left unspecified (`ospec is None` or `ospec.unit == 'auto'`), V03
    automatically promotes unwrapped angles to `deg`/`rad` and unambiguous skewed non-negative integer
    count matrices to `log1p|isotropic|{cp10k|none}`; when a unit was explicitly locked by the caller,
    V03 respects the lock and emits actionable `status='warn'` remedies if a trap is detected.
    """
    from multiobserver.units import Linear, Log1p

    from ..spec import format_unit_token, parse_unit_spec

    locked_units: dict[str, str | list[str]] = {}
    flagged_deg: list[str] = []
    flagged_rad: list[str] = []
    auto_promoted_log1p: list[str] = []
    partial_exposure_obs: list[str] = []
    wide_sparse_per_ch_obs: list[str] = []
    skewed_count_obs: list[str] = []
    sensor_notes: list[str] = []
    remedy_tips: list[str] = []

    for name, raw_arr in observers.items():
        d_cols = int(raw_arr.shape[1])
        arr = dense_probe_2d(raw_arr, max_rows=2048, max_cols=512)
        ospec: ObserverSpec | None = spec.observer_specs.get(name)
        is_auto_unit = ospec is None or (ospec.unit or "").strip().lower() == "auto"
        declared = "linear" if is_auto_unit else ospec.unit_token()  # type: ignore[union-attr]
        if ospec is not None and ospec.channel_units is not None:
            locked_units[name] = [
                ospec.__class__(name=name, unit=cu, scale_policy=ospec.scale_policy, exposure=ospec.exposure).unit_token()
                for cu in ospec.channel_units
            ]
            continue
        if declared != "linear":
            locked_units[name] = declared
        else:
            fin = np.isfinite(arr)
            if not bool(np.all(np.any(fin, axis=0))):
                locked_units[name] = "linear"
                continue

            col_mins = np.nanmin(arr, axis=0)
            col_maxs = np.nanmax(arr, axis=0)
            spans = col_maxs - col_mins
            mids = 0.5 * (col_mins + col_maxs)
            cnt = np.maximum(1.0, np.sum(fin, axis=0))
            in_mid = fin & (np.abs(np.where(fin, arr, 0.0) - mids[None, :]) <= 0.25 * spans[None, :])
            mid_half_frac = np.sum(in_mid, axis=0) / cnt

            arr_zero = np.where(fin, arr, 0.0)
            has_non_int = np.any(fin & (np.abs(arr_zero - np.round(arr_zero)) > 1e-9), axis=0)
            deg_cand = (col_mins >= -182.0) & (col_maxs <= 362.0) & (spans >= 300.0) & (spans <= 361.0) & (mid_half_frac < 0.62)
            rad_cand = has_non_int & (col_mins >= -3.20) & (col_maxs <= 6.35) & (spans >= 5.85) & (spans <= 6.32) & (mid_half_frac < 0.60)

            if bool(np.all(deg_cand)):
                locked_units[name] = "deg"
                flagged_deg.append(name)
                continue
            if bool(np.all(rad_cand)):
                locked_units[name] = "rad"
                flagged_rad.append(name)
                continue
            locked_units[name] = "linear"

        tok = locked_units[name]
        if isinstance(tok, list) or tok in ("deg", "rad") or (isinstance(tok, str) and tok.startswith("periodic:")):
            continue

        u_obj = parse_unit_spec(tok)
        scale_pol = getattr(u_obj, "scale_policy", "per_channel")
        exp_pol = getattr(u_obj, "exposure", "none")

        # Trap 1: Row-sum / CP10k exposure on narrow partial panels divides out genuine biological amplitude
        if exp_pol in ("row_sum", "cp10k") and d_cols < 250:
            partial_exposure_obs.append(name)
            sensor_notes.append(f"{name}: exposure='{exp_pol}' on partial panel (D={d_cols}<250) risks dividing out true signal amplitude")
            remedy_tips.append(
                f"Set `[observer_specs.{name}] exposure = 'none'` when `{name}` is a targeted/partial panel (e.g. spatial panel, ADT markers, or subsetted peaks) rather than a full transcriptome."
            )

        if is_sparse_matrix(raw_arr):
            nz = raw_arr.data[np.isfinite(raw_arr.data)]
            n_tot_cells = max(1, int(raw_arr.shape[0]) * int(raw_arr.shape[1]))
            zero_frac = float(1.0 - (int( np.sum(np.abs(nz) > 1e-12)) / n_tot_cells))
            fin_vals = nz
        else:
            fin_vals = arr[np.isfinite(arr)]
            if fin_vals.size < 16:
                continue
            zero_frac = float(np.mean(np.abs(fin_vals) <= 1e-12))

        # Trap 3: Skewed non-negative integer counts left on an additive linear chart (Eq. 1 additive model)
        if isinstance(u_obj, Linear) and declared == "linear" and d_cols >= 8 and zero_frac >= 0.10 and fin_vals.size >= 16:
            cmin = 0.0 if (is_sparse_matrix(raw_arr) and zero_frac > 0.0 and float(np.min(fin_vals)) >= 0.0) else float(np.min(fin_vals))
            cmax = float(np.max(fin_vals))
            if cmin >= 0.0 and cmax >= 25.0 and bool(np.all(np.abs(fin_vals - np.round(fin_vals)) <= 1e-9)):
                pos_vals = fin_vals[fin_vals > 0.0]
                if pos_vals.size >= 16:
                    skew_ratio = float(np.percentile(pos_vals, 99)) / max(float(np.median(pos_vals)), 1.0)
                    if skew_ratio >= 6.0:
                        skewed_count_obs.append(name)
                        if is_auto_unit and getattr(spec, "auto_fix_sensor_units", True):
                            auto_exp = "none"
                            promoted_tok = format_unit_token("log1p", "isotropic", auto_exp)
                            locked_units[name] = promoted_tok
                            auto_promoted_log1p.append(f"{name}->{promoted_tok}")
                            continue
                        sensor_notes.append(
                            f"{name}: skewed non-negative integer counts (max={cmax:.0f}, zero_frac={zero_frac:.0%}, p99/med={skew_ratio:.1f}x) left on linear scale"
                        )
                        remedy_tips.append(
                            f"Declare `[observer_specs.{name}] unit = 'log1p'` and `scale_policy = 'isotropic'` (a log chart maps multiplicative count noise to additive so `× -> +` enters Eq. 1; add `exposure = 'cp10k'` only for full-transcriptome GEX)."
                        )

        # Trap 2: Per-channel 1/std scaling on wide sparse panels inflates near-dead / ultra-rare noise channels
        if d_cols >= 64 and scale_pol == "per_channel" and zero_frac >= 0.30:
            filled = _diag_fill(arr)
            enc_probe = np.log1p(np.maximum(filled, 0.0)) if isinstance(u_obj, Log1p) else filled
            stds = np.std(enc_probe, axis=0)
            act_stds = stds[stds > 1e-12]
            if act_stds.size >= 16:
                p10, p90 = float(np.percentile(act_stds, 10)), float(np.percentile(act_stds, 90))
                spread = p90 / max(p10, 1e-12)
                if spread > 12.0:
                    wide_sparse_per_ch_obs.append(name)
                    sensor_notes.append(
                        f"{name}: scale_policy='per_channel' on wide sparse panel (D={d_cols}, zero_frac={zero_frac:.0%}, std spread={spread:.1f}x) amplifies noisy rare channels"
                    )
                    remedy_tips.append(
                        f"Set `[observer_specs.{name}] scale_policy = 'isotropic'` (or `'poisson_shot'` for raw counts) so `1/std` does not inflate rare/dead channels."
                    )

    metrics = {
        "locked_units": locked_units,
        "auto_wrapped_deg": flagged_deg,
        "auto_wrapped_rad": flagged_rad,
        "auto_promoted_log1p": auto_promoted_log1p,
        "partial_exposure_observers": partial_exposure_obs,
        "wide_sparse_per_channel_observers": wide_sparse_per_ch_obs,
        "skewed_count_observers": skewed_count_obs,
        "sensor_warnings": sensor_notes,
    }
    if flagged_deg or flagged_rad or auto_promoted_log1p:
        actions: list[str] = []
        if flagged_deg or flagged_rad:
            actions.append(", ".join([f"{w}->DEG" for w in flagged_deg] + [f"{w}->RAD" for w in flagged_rad]))
        if auto_promoted_log1p:
            actions.append(", ".join(auto_promoted_log1p))
        act_str = "; ".join(actions)
        extra_warn = f" Advisory on explicit settings: {' | '.join(sensor_notes[:2])}." if sensor_notes else ""
        return (
            ValidityCheck(
                check_id="V03_units_seam",
                title="Physical Units, Sensor Scale & Exposure Guard",
                status="auto_fixed",
                summary=f"Auto-configured physical sensor geometry ({act_str}).{extra_warn}",
                metrics=metrics,
                action_taken=f"Promoted {act_str}",
                recommendation=" ".join(remedy_tips[:2]) if remedy_tips else None,
            ),
            locked_units,
        )
    if sensor_notes:
        return (
            ValidityCheck(
                check_id="V03_units_seam",
                title="Physical Units, Sensor Scale & Exposure Guard",
                status="warn",
                summary=f"Sensor-physics advisory on {len(sensor_notes)} observer setting(s): {' | '.join(sensor_notes[:2])}.",
                metrics=metrics,
                recommendation=" ".join(remedy_tips[:2]),
            ),
            locked_units,
        )
    return (
        ValidityCheck(
            check_id="V03_units_seam",
            title="Physical Units, Sensor Scale & Exposure Guard",
            status="pass",
            summary="All observer physical units, channel-scale policies, and angular boundaries validated.",
            metrics=metrics,
        ),
        locked_units,
    )


def run_v04_sink_scrub(
    observers: dict[str, np.ndarray],
    train_idx: np.ndarray,
    spec: StudySpec,
) -> tuple[ValidityCheck, dict[str, np.ndarray], list[str]]:
    """V04: Diagnose high-D constant-direction norm sinks; scrub ONLY when explicitly opted in (`scrub_sink=True`)."""
    scrubbed_names: list[str] = []
    sink_fractions: dict[str, float] = {}
    sink_ratios: dict[str, list[float]] = {}
    transformed: dict[str, np.ndarray] = {}

    for name, arr in observers.items():
        if is_sparse_matrix(arr):
            sink_fractions[name] = 0.0
            transformed[name] = arr
            continue
        ospec = spec.observer_specs.get(name)
        mode = ospec.scrub_sink if ospec is not None else False
        has_nan = bool(np.isnan(arr).any())
        probe_tr = _diag_fill(dense_probe_2d(arr[train_idx], max_rows=2048, max_cols=512))
        svals = _svd(probe_tr, compute_uv=False, use_cuda=_use_cuda(spec.backend))
        energy = float(np.sum(svals**2))
        top_frac = float((svals[0] ** 2) / energy) if (energy > 0 and svals.size > 0) else 0.0
        sink_fractions[name] = round(top_frac, 4)

        if (not has_nan) and (mode is True) and arr.shape[1] >= 3:
            scrubber = SinkScrubber(max_sinks=2).fit(arr[train_idx])
            if scrubber.n_sinks_ > 0:
                transformed[name] = scrubber.transform(arr)
                scrubbed_names.append(name)
                sink_ratios[name] = list(scrubber.sink_energy_ratios_)
            else:
                transformed[name] = arr
        else:
            transformed[name] = arr

    metrics = {
        "top_singular_energy_fraction": sink_fractions,
        "sink_energy_ratios": sink_ratios,
        "scrubbed_observers": scrubbed_names,
    }
    if scrubbed_names:
        return (
            ValidityCheck(
                check_id="V04_sink_scrub",
                title="High-D Attention / Norm-Sink Diagnostic",
                status="auto_fixed",
                summary=f"Opt-in SinkScrubber applied to high-D observer(s): {', '.join(scrubbed_names)}.",
                metrics=metrics,
                action_taken=f"Applied explicit SinkScrubber on {', '.join(scrubbed_names)}",
            ),
            transformed,
            scrubbed_names,
        )
    return (
        ValidityCheck(
            check_id="V04_sink_scrub",
            title="High-D Attention / Norm-Sink Diagnostic",
            status="pass",
            summary="Raw observer channels preserved untouched (private norm sinks isolated into Psi_m via cross-observer calibration).",
            metrics=metrics,
        ),
        transformed,
        scrubbed_names,
    )
