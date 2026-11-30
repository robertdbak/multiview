"""Check V05: Group role separation & target-absorption check (holdout vs batch vs environment)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..spec import ValidityCheck
from .hygiene import dense_probe_2d, is_sparse_matrix


def eta_squared_by_group(signal: Any, groups: np.ndarray) -> float:
    """Fraction of total variance in ``signal`` (N, D) explained by group means (ICC / eta^2)."""
    sig = dense_probe_2d(signal, max_rows=4096, max_cols=512) if is_sparse_matrix(signal) else np.asarray(signal, dtype=np.float64)
    if sig.ndim == 1:
        sig = sig[:, None]
    if np.isnan(sig).any():
        mask_nan = np.isnan(sig)
        valid_c = np.any(~mask_nan, axis=0)
        cm = np.zeros(sig.shape[1], dtype=np.float64)
        if np.any(valid_c):
            cm[valid_c] = np.nanmean(sig[:, valid_c], axis=0)
        sig = np.where(mask_nan, cm[None, :], sig)
    grand = sig.mean(axis=0, keepdims=True)
    ss_total = float(np.sum((sig - grand) ** 2))
    if ss_total <= 1e-12:
        return 0.0
    ss_between = 0.0
    for g in np.unique(groups):
        mask = groups == g
        n_g = int(np.sum(mask))
        if n_g > 0:
            g_mean = sig[mask].mean(axis=0, keepdims=True)
            ss_between += n_g * float(np.sum((g_mean - grand) ** 2))
    return float(np.clip(ss_between / ss_total, 0.0, 1.0))


def partition_purity(a: np.ndarray, b: np.ndarray) -> float:
    """Measure how strongly partition ``a`` refines partition ``b`` (1.0 if a == b or sub-tiles b)."""
    total = a.shape[0]
    if total == 0:
        return 0.0
    matched = 0
    for val in np.unique(a):
        mask = a == val
        _, counts = np.unique(b[mask], return_counts=True)
        matched += int(np.max(counts))
    return float(matched / total)


def max_batch_variance_burst_ratio(observers: dict[str, np.ndarray], train_idx: np.ndarray, groups_tr: np.ndarray) -> float:
    """Detect second-order single-batch variance bursts (`max_g Var_g / median_g Var_g`) across observers."""
    uniq = [g for g in np.unique(groups_tr) if int(np.sum(groups_tr == g)) >= 3]
    if len(uniq) < 2:
        return 1.0
    max_ratio = 1.0
    for arr in observers.values():
        sub = arr[train_idx]
        x = dense_probe_2d(sub, max_rows=4096, max_cols=512) if is_sparse_matrix(sub) else np.asarray(sub, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[1] > 512:
            step = max(1, x.shape[1] // 512)
            x = x[:, ::step]
        g_vars = np.stack([np.nanvar(x[groups_tr == g], axis=0) for g in uniq], axis=0)
        med_v = np.nanmedian(g_vars, axis=0)
        max_v = np.nanmax(g_vars, axis=0)
        active = np.isfinite(med_v) & (med_v > 1e-8)
        if np.any(active):
            r = float(np.nanmax(max_v[active] / med_v[active]))
            if np.isfinite(r) and r > max_ratio:
                max_ratio = r
    return round(float(max_ratio), 3)


def run_v05_group_roles(
    *,
    observers: dict[str, np.ndarray],
    train_idx: np.ndarray,
    y: np.ndarray | None = None,
    holdout_groups: Any | None = None,
    batch_groups: Any | None = None,
    env_groups: Any | None = None,
    task: str = "regression",
) -> tuple[ValidityCheck, bool]:
    """V05: Prevents subtracting target signal by passing holdout IDs into batch offset adjustment."""
    if batch_groups is None:
        return (
            ValidityCheck(
                check_id="V05_group_roles",
                title="Holdout vs. Batch Offset Separation",
                status="pass",
                summary=(
                    "Group roles cleanly separated "
                    f"(holdout_groups={'yes' if holdout_groups is not None else 'no'}, batch_groups=no)."
                ),
                metrics={
                    "has_holdout_groups": holdout_groups is not None,
                    "has_batch_groups": False,
                    "has_env_groups": env_groups is not None,
                    "use_batch_groups": False,
                },
            ),
            False,
        )

    bg = np.asarray(batch_groups).ravel()
    bg_tr = bg[train_idx]
    n_unique_bg = int(np.unique(bg_tr).size)
    rows_per_bg = float(train_idx.size / max(1, n_unique_bg))

    refines_holdout = 0.0
    if holdout_groups is not None:
        hg = np.asarray(holdout_groups).ravel()
        refines_holdout = partition_purity(bg, hg)

    target_icc = 0.0
    if y is not None and task in ("regression", "classification"):
        y_arr = np.asarray(y)
        if task == "classification":
            classes = np.unique(y_arr[train_idx])
            y_num = np.column_stack([(y_arr[train_idx] == c).astype(np.float64) for c in classes])
        else:
            y_num = np.asarray(y_arr[train_idx], dtype=np.float64)
        target_icc = eta_squared_by_group(y_num, bg_tr)
    else:
        iccs = [eta_squared_by_group(w[train_idx], bg_tr) for w in observers.values()]
        target_icc = float(np.mean(iccs)) if iccs else 0.0

    metrics = {
        "has_holdout_groups": holdout_groups is not None,
        "has_batch_groups": True,
        "has_env_groups": env_groups is not None,
        "n_batch_groups_train": n_unique_bg,
        "mean_rows_per_batch_group": round(rows_per_bg, 2),
        "batch_refines_holdout_purity": round(refines_holdout, 4),
        "target_variance_absorbed_icc": round(target_icc, 4),
    }

    block_holdout_overlap = refines_holdout >= 0.90 and (
        y is None or task not in ("regression", "classification") or target_icc > 0.10
    )
    if block_holdout_overlap or target_icc > 0.55 or rows_per_bg < 2.0:
        reasons: list[str] = []
        if block_holdout_overlap and holdout_groups is not None:
            reasons.append(f"batch_groups matches/refines holdout_groups ({refines_holdout:.0%} purity)")
        if target_icc > 0.55:
            reasons.append(f"batch_groups absorbs {target_icc:.1%} of target variance")
        if rows_per_bg < 2.0:
            reasons.append(f"near-singleton batch groups ({rows_per_bg:.1f} rows/group)")
        metrics["use_batch_groups"] = False
        return (
            ValidityCheck(
                check_id="V05_group_roles",
                title="Holdout vs. Batch Offset Separation",
                status="auto_fixed",
                summary=(
                    f"Blocked batch demeaning because {'; '.join(reasons)}. "
                    "Preserved target signal while keeping holdout_groups strictly for leak-free splitting."
                ),
                metrics=metrics,
                action_taken="Disabled batch_groups offset subtraction (use_batch_groups=False)",
                recommendation="Only pass scanner/run/plate nuisance IDs orthogonal to your target as batch_groups.",
            ),
            False,
        )

    metrics["use_batch_groups"] = True
    burst_ratio = max_batch_variance_burst_ratio(observers, train_idx, bg_tr)
    metrics["max_batch_var_burst_ratio"] = burst_ratio
    align_frames = bool(task == "unsupervised" or burst_ratio > 4.0)
    metrics["align_batch_frames"] = align_frames
    burst_note = (
        f"; detected {burst_ratio:.1f}x single-batch variance burst -> enabled PoE Bures covariance alignment"
        if burst_ratio > 4.0
        else ("; enabled PoE Bures covariance alignment for calibrate mode" if align_frames else "")
    )
    return (
        ValidityCheck(
            check_id="V05_group_roles",
            title="Holdout vs. Batch Offset Separation",
            status="pass",
            summary=(
                f"Enabled Laird-Ware batch offset adjustment across {n_unique_bg} batches "
                f"(target absorption ICC={target_icc:.1%}, holdout purity={refines_holdout:.0%}{burst_note})."
            ),
            metrics=metrics,
            action_taken=(
                f"Enabled Fisher + PoE Bures frame alignment (burst={burst_ratio:.1f}x)"
                if burst_ratio > 4.0
                else None
            ),
        ),
        True,
    )
