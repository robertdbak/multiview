"""Leak-free splitting, cross-validation (Holdout, K-Fold, GroupKFold, LOGO, Walk-Forward), & metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from multiobserver import split_groups

from .spec import CVStrategy


def make_leak_free_split(
    n_samples: int,
    *,
    test_fraction: float = 0.25,
    seed: int = 42,
    holdout_groups: Any | None = None,
    timestamps: Any | None = None,
    y: Any | None = None,
    task: str = "regression",
) -> tuple[np.ndarray, np.ndarray]:
    """Construct deterministic, leak-free train/test row indices."""
    if n_samples < 8:
        raise ValueError(f"Need at least 8 samples for validity auditing, got {n_samples}.")

    if holdout_groups is not None:
        g_arr = np.asarray(holdout_groups).ravel()
        unique_g = np.unique(g_arr)
        if unique_g.size >= 2:
            tr_mask, te_mask = split_groups(g_arr.tolist(), test_frac=test_fraction, seed=seed)
            tr = np.flatnonzero(tr_mask)
            te = np.flatnonzero(te_mask)
            if tr.size >= 4 and te.size >= 2:
                return tr, te

    if timestamps is not None or task == "dynamics":
        order = (
            np.argsort(np.asarray(timestamps, dtype=np.float64).ravel(), kind="mergesort")
            if timestamps is not None
            else np.arange(n_samples)
        )
        n_test = max(2, min(n_samples - 4, int(round(n_samples * test_fraction))))
        n_train = n_samples - n_test
        return order[:n_train], order[n_train:]

    rng = np.random.default_rng(seed)
    if task == "classification" and y is not None:
        y_arr = np.asarray(y).ravel()
        classes = np.unique(y_arr)
        tr_parts: list[np.ndarray] = []
        te_parts: list[np.ndarray] = []
        for cls in classes:
            idx = np.flatnonzero(y_arr == cls)
            perm = rng.permutation(idx)
            n_te = max(1, int(round(idx.size * test_fraction))) if idx.size >= 3 else 0
            te_parts.append(perm[:n_te])
            tr_parts.append(perm[n_te:])
        tr_all = np.sort(np.concatenate(tr_parts))
        te_all = np.sort(np.concatenate(te_parts))
        if tr_all.size >= 4 and te_all.size >= 2:
            return tr_all, te_all

    perm = rng.permutation(n_samples)
    n_test = max(2, min(n_samples - 4, int(round(n_samples * test_fraction))))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def make_cv_splits(
    n_samples: int,
    *,
    strategy: CVStrategy = "holdout",
    n_folds: int = 5,
    test_fraction: float = 0.25,
    seed: int = 42,
    holdout_groups: Any | None = None,
    batch_groups: Any | None = None,
    timestamps: Any | None = None,
    y: Any | None = None,
    task: str = "regression",
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Generate `(fold_label, train_idx, test_idx)` splits for publishable cross-validation."""
    if strategy == "holdout":
        tr, te = make_leak_free_split(
            n_samples,
            test_fraction=test_fraction,
            seed=seed,
            holdout_groups=holdout_groups,
            timestamps=timestamps,
            y=y,
            task=task,
        )
        return [("holdout", tr, te)]

    if strategy == "walk_forward":
        order = (
            np.argsort(np.asarray(timestamps, dtype=np.float64).ravel(), kind="mergesort")
            if timestamps is not None
            else np.arange(n_samples)
        )
        k_eff = max(2, min(int(n_folds), max(2, n_samples // 10)))
        step = max(2, n_samples // (k_eff + 1))
        splits: list[tuple[str, np.ndarray, np.ndarray]] = []
        for f in range(k_eff):
            tr_end = min(n_samples - 2, step * (f + 1))
            te_end = min(n_samples, tr_end + step) if f < k_eff - 1 else n_samples
            if tr_end >= 6 and (te_end - tr_end) >= 2:
                splits.append((f"window_{f + 1}", order[:tr_end], order[tr_end:te_end]))
        return splits or [("holdout", *make_leak_free_split(n_samples, test_fraction=test_fraction, seed=seed, timestamps=timestamps, task=task))]

    if strategy in ("logo", "group_kfold"):
        g_raw = holdout_groups if holdout_groups is not None else batch_groups
        if g_raw is not None:
            g_arr = np.asarray(g_raw).ravel()
            uniq_g = np.unique(g_arr)
            if uniq_g.size >= 2:
                if strategy == "logo" and uniq_g.size <= 16:
                    splits = []
                    for g in uniq_g:
                        te = np.flatnonzero(g_arr == g)
                        tr = np.flatnonzero(g_arr != g)
                        if tr.size >= 6 and te.size >= 2:
                            splits.append((f"leave_out_{g}", tr, te))
                    if splits:
                        return splits
                # GroupKFold (or capped LOGO for >16 groups)
                rng = np.random.default_rng(seed)
                perm_g = rng.permutation(uniq_g)
                k_eff = max(2, min(int(n_folds), uniq_g.size))
                buckets = np.array_split(perm_g, k_eff)
                splits = []
                for f, b_groups in enumerate(buckets):
                    te_mask = np.isin(g_arr, b_groups)
                    tr = np.flatnonzero(~te_mask)
                    te = np.flatnonzero(te_mask)
                    if tr.size >= 6 and te.size >= 2:
                        splits.append((f"group_fold_{f + 1}", tr, te))
                if splits:
                    return splits

    # Default K-Fold (stratified for classification)
    rng = np.random.default_rng(seed)
    k_eff = max(2, min(int(n_folds), max(2, n_samples // 4)))
    fold_ids = np.zeros(n_samples, dtype=np.int64)
    if task == "classification" and y is not None:
        y_arr = np.asarray(y).ravel()
        for cls in np.unique(y_arr):
            idx = rng.permutation(np.flatnonzero(y_arr == cls))
            fold_ids[idx] = np.arange(idx.size) % k_eff
    else:
        perm = rng.permutation(n_samples)
        fold_ids[perm] = np.arange(n_samples) % k_eff

    splits = []
    for f in range(k_eff):
        te = np.flatnonzero(fold_ids == f)
        tr = np.flatnonzero(fold_ids != f)
        if tr.size >= 6 and te.size >= 2:
            splits.append((f"fold_{f + 1}", tr, te))
    return splits or [("holdout", *make_leak_free_split(n_samples, test_fraction=test_fraction, seed=seed, y=y, task=task))]


def eval_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Evaluate single- and multi-output regression metrics (including OpenProblems.bio metrics)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
    if yp.ndim == 1:
        yp = yp[:, None]
    diff = yp - yt
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    out: dict[str, float] = {
        "rmse": round(rmse, 5),
        "mae": round(mae, 5),
        "r2": round(r2, 4),
    }

    if yt.size >= 3 and float(np.std(yt)) > 1e-12 and float(np.std(yp)) > 1e-12:
        out["pearson"] = round(float(np.corrcoef(yt.ravel(), yp.ravel())[0, 1]), 4)

    # Multi-output OpenProblems.bio metrics (`task_predict_modality` & `task_perturbation_prediction`)
    if yt.shape[1] >= 2:
        mrrmse = float(np.mean(np.sqrt(np.mean(diff * diff, axis=1))))
        yt_rc = yt - yt.mean(axis=1, keepdims=True)
        yp_rc = yp - yp.mean(axis=1, keepdims=True)
        den_r = np.sqrt(np.sum(yt_rc * yt_rc, axis=1) * np.sum(yp_rc * yp_rc, axis=1))
        row_r = float(np.mean(np.where(den_r > 1e-12, np.sum(yt_rc * yp_rc, axis=1) / np.maximum(den_r, 1e-12), 0.0)))

        yt_fc = yt - yt.mean(axis=0, keepdims=True)
        yp_fc = yp - yp.mean(axis=0, keepdims=True)
        den_f = np.sqrt(np.sum(yt_fc * yt_fc, axis=0) * np.sum(yp_fc * yp_fc, axis=0))
        feat_r = float(np.mean(np.where(den_f > 1e-12, np.sum(yt_fc * yp_fc, axis=0) / np.maximum(den_f, 1e-12), 0.0)))

        # Mean row-wise Spearman (pure NumPy rank correlation)
        rt = np.argsort(np.argsort(yt, axis=1), axis=1).astype(np.float64)
        rp = np.argsort(np.argsort(yp, axis=1), axis=1).astype(np.float64)
        rt_c = rt - rt.mean(axis=1, keepdims=True)
        rp_c = rp - rp.mean(axis=1, keepdims=True)
        den_s = np.sqrt(np.sum(rt_c * rt_c, axis=1) * np.sum(rp_c * rp_c, axis=1))
        row_s = float(np.mean(np.where(den_s > 1e-12, np.sum(rt_c * rp_c, axis=1) / np.maximum(den_s, 1e-12), 0.0)))

        out["mrrmse"] = round(mrrmse, 5)
        out["mean_per_sample_pearson"] = round(row_r, 4)
        out["mean_per_feature_pearson"] = round(feat_r, 4)
        out["mean_per_sample_spearman"] = round(row_s, 4)
    return out


def eval_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Evaluate classification accuracy, balanced macro-F1, and confusion matrix."""
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    acc = float(np.mean(yt == yp))
    labels = sorted({str(x) for x in yt} | {str(x) for x in yp})
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(yt, yp):
        cm[idx_map[str(t)], idx_map[str(p)]] += 1
    f1s: list[float] = []
    for i in range(len(labels)):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "labels": labels,
        "confusion_matrix": cm.tolist(),
    }
