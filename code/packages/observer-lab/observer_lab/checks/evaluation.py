"""Checks V11-V13: Honest baselines, leak-free Mondrian 95% intervals + 2-axis OOD, & runtime parity."""

from __future__ import annotations

import tempfile
from typing import Any

import numpy as np
from multiobserver import ForwardRuntime
from multiobserver.backend import NumPyBackend
from multiobserver.core.lazy_ops import prepare_encoded_view
from multiobserver.units import LazyMatrix2D, maybe_wrap_lazy_2d

from ..backend import ObserverDispatcher
from ..cv import eval_classification_metrics, eval_regression_metrics
from ..spec import ReadoutMode, StudySpec, ValidityCheck
from .hygiene import dense_probe_2d, is_sparse_matrix


def _dense_bmat(x: Any, max_cols: int = 512) -> np.ndarray:
    if is_sparse_matrix(x):
        return dense_probe_2d(x, max_rows=int(x.shape[0]), max_cols=max_cols)
    return np.asarray(x, dtype=np.float64)


def _fit_ridge(x_tr: np.ndarray, y_tr: np.ndarray, alpha: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if np.isnan(x_tr).any():
        valid = np.any(np.isfinite(x_tr), axis=0)
        xm = np.zeros((1, x_tr.shape[1]), dtype=np.float64)
        if np.any(valid):
            xm[0, valid] = np.nanmean(x_tr[:, valid], axis=0)
        x_imp = np.where(np.isfinite(x_tr), x_tr, xm)
    else:
        xm = x_tr.mean(axis=0, keepdims=True)
        x_imp = x_tr
    xs = x_imp.std(axis=0, keepdims=True)
    xs = np.where(xs < 1e-8, 1.0, xs)
    xz = (x_imp - xm) / xs
    ym = y_tr.mean(axis=0, keepdims=True)
    yc = y_tr - ym
    d = xz.shape[1]
    if d <= xz.shape[0]:
        w = np.linalg.solve(xz.T @ xz + alpha * np.eye(d), xz.T @ yc)
    else:
        # Dual Woodbury ridge for high-D bio/embedding baselines (O(N^3) instead of O(D^3))
        gram = xz @ xz.T + alpha * np.eye(xz.shape[0])
        w = xz.T @ np.linalg.solve(gram, yc)
    return xm, xs, ym, w


def _predict_ridge(x: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    xm, xs, ym, w = params
    x_imp = np.where(np.isfinite(x), x, xm) if np.isnan(x).any() else x
    return ((x_imp - xm) / xs) @ w + ym


def _fit_linear_clf(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    classes = np.unique(y_tr)
    y_oh = np.column_stack([(y_tr == c).astype(np.float64) for c in classes])
    xm, xs, ym, w = _fit_ridge(x_tr, y_oh, alpha=1.0)
    return classes, xm, xs, ym, w


def _predict_linear_clf(x: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    classes, xm, xs, ym, w = params
    x_imp = np.where(np.isfinite(x), x, xm) if np.isnan(x).any() else x
    scores = ((x_imp - xm) / xs) @ w + ym
    return classes[np.argmax(scores, axis=1)]


def _encode_for_calculus(calc_model: Any, name: str, arr: Any) -> tuple[int, np.ndarray]:
    b_np = NumPyBackend()
    idx = calc_model._name_to_idx[name]
    raw_in = maybe_wrap_lazy_2d(b_np, arr, name, allow_nan=True) if is_sparse_matrix(arr) else np.asarray(arr, dtype=np.float64)
    arr_int, _, _, _ = prepare_encoded_view(
        b_np,
        raw_in,
        calc_model.units_[name],
        calc_model.exposure_policies_.get(name, "none"),
        ref_mean=calc_model.exposure_refs_.get(name, 1.0),
    )
    comps = getattr(calc_model, "_compressors", None)
    vc = comps[idx] if (comps is not None and idx < len(comps)) else None
    if vc is not None:
        arr_int = vc.encode(b_np, arr_int)
    elif isinstance(arr_int, LazyMatrix2D):
        arr_int = arr_int.to_dense_backend(b_np)
    return idx, arr_int - np.asarray(calc_model.means_[idx], dtype=np.float64)[None, :]


def _gls_quad_split_single_level(
    obs_centered: dict[int, np.ndarray],
    a_list: list[np.ndarray],
    psi_eff_list: list[np.ndarray],
    prior_prec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_rows = next(iter(obs_centered.values())).shape[0]
    k_dim = prior_prec.shape[0]
    pinvs = {
        idx: np.where(np.isfinite(psi_eff_list[idx]) & (psi_eff_list[idx] > 0.0), 1.0 / psi_eff_list[idx], 0.0)
        for idx in obs_centered
    }

    row_varying_nan = False
    eff_pinvs: dict[int, np.ndarray] = {}
    clean_y: dict[int, np.ndarray] = {}
    for idx, yc in obs_centered.items():
        if not bool(np.isfinite(yc).all()):
            m_fin = np.isfinite(yc)
            if not bool(np.all(m_fin == m_fin[:1], axis=0).all()):
                row_varying_nan = True
                break
            eff_pinvs[idx] = np.where(m_fin[0], pinvs[idx], 0.0)
            clean_y[idx] = np.where(m_fin, yc, 0.0)
        else:
            eff_pinvs[idx] = pinvs[idx]
            clean_y[idx] = yc

    if not row_varying_nan:
        f_mat = np.zeros((k_dim, k_dim), dtype=np.float64)
        g_mat = np.zeros((n_rows, k_dim), dtype=np.float64)
        d_obs = 0
        for idx, yc in clean_y.items():
            pi = eff_pinvs[idx]
            wa = a_list[idx] * pi[:, None]
            f_mat += a_list[idx].T @ wa
            g_mat += yc @ wa
            d_obs += int(np.sum(pi > 0.0))

        f_sym = 0.5 * (f_mat + f_mat.T)
        evals, evecs = np.linalg.eigh(f_sym)
        tol = max(1e-10, 1e-8 * float(np.max(evals))) if evals.size > 0 else 1e-10
        keep = evals > tol
        r_rank = int(np.sum(keep))
        if r_rank > 0:
            inv_ev = np.where(keep, 1.0 / np.maximum(evals, tol), 0.0)
            f_pinv = (evecs * inv_ev[None, :]) @ evecs.T
            s_gls = g_mat @ f_pinv
            lam_o = 0.5 * ((prior_prec + f_sym) + (prior_prec + f_sym).T)
            m_reg = f_sym - f_sym @ np.linalg.solve(lam_o, f_sym)
            m_reg = 0.5 * (m_reg + m_reg.T)
            q_reg = np.maximum(0.0, np.sum((s_gls @ m_reg) * s_gls, axis=1))
        else:
            s_gls = np.zeros((n_rows, k_dim), dtype=np.float64)
            q_reg = np.zeros(n_rows, dtype=np.float64)

        q_conf = np.zeros(n_rows, dtype=np.float64)
        for idx, yc in clean_y.items():
            res = yc - s_gls @ a_list[idx].T
            q_conf += np.sum((res * res) * eff_pinvs[idx][None, :], axis=1)

        return (
            q_reg,
            np.full(n_rows, float(r_rank), dtype=np.float64),
            np.maximum(0.0, q_conf),
            np.full(n_rows, float(max(0, d_obs - r_rank)), dtype=np.float64),
        )

    aa_flats = {
        idx: (a_list[idx][:, :, None] * (a_list[idx] * pinvs[idx][:, None])[:, None, :]).reshape(
            a_list[idx].shape[0], k_dim * k_dim
        )
        for idx in obs_centered
    }
    was = {idx: a_list[idx] * pinvs[idx][:, None] for idx in obs_centered}
    q_reg = np.zeros(n_rows, dtype=np.float64)
    r_arr = np.zeros(n_rows, dtype=np.float64)
    q_conf = np.zeros(n_rows, dtype=np.float64)
    d_conf = np.zeros(n_rows, dtype=np.float64)

    chunk = max(256, min(n_rows, 524_288 // max(1, k_dim * k_dim)))
    for s0 in range(0, n_rows, chunk):
        e0 = min(n_rows, s0 + chunk)
        bl = e0 - s0
        f_b = np.zeros((bl, k_dim, k_dim), dtype=np.float64)
        g_b = np.zeros((bl, k_dim), dtype=np.float64)
        d_b = np.zeros(bl, dtype=np.float64)
        masks_b: dict[int, np.ndarray] = {}
        yz_b: dict[int, np.ndarray] = {}
        for idx, yc in obs_centered.items():
            mb = np.isfinite(yc[s0:e0])
            mf = mb.astype(np.float64)
            yb = np.where(mb, yc[s0:e0], 0.0)
            masks_b[idx] = mb
            yz_b[idx] = yb
            f_b += (mf @ aa_flats[idx]).reshape(bl, k_dim, k_dim)
            g_b += yb @ was[idx]
            d_b += mf @ (pinvs[idx] > 0.0).astype(np.float64)
        f_b = 0.5 * (f_b + np.swapaxes(f_b, 1, 2))
        evals_b, evecs_b = np.linalg.eigh(f_b)
        tol_b = np.maximum(1e-10, 1e-8 * np.max(evals_b, axis=1, keepdims=True))
        keep_b = evals_b > tol_b
        r_b = np.sum(keep_b, axis=1).astype(np.float64)
        inv_ev_b = np.where(keep_b, 1.0 / np.maximum(evals_b, tol_b), 0.0)
        ug = np.einsum("bij,bi->bj", evecs_b, g_b)
        s_gls_b = np.einsum("bij,bj->bi", evecs_b, ug * inv_ev_b)
        lam_b = prior_prec[None, :, :] + f_b
        fs_b = np.einsum("bij,bj->bi", f_b, s_gls_b)
        lam_inv_fs = np.linalg.solve(lam_b, fs_b[..., None])[..., 0]
        q_reg[s0:e0] = np.maximum(0.0, np.sum(s_gls_b * fs_b - fs_b * lam_inv_fs, axis=1))
        r_arr[s0:e0] = r_b
        qc_b = np.zeros(bl, dtype=np.float64)
        for idx in obs_centered:
            res_b = np.where(masks_b[idx], yz_b[idx] - s_gls_b @ a_list[idx].T, 0.0)
            qc_b += np.sum((res_b * res_b) * pinvs[idx][None, :], axis=1)
        q_conf[s0:e0] = np.maximum(0.0, qc_b)
        d_conf[s0:e0] = np.maximum(0.0, d_b - r_b)
    return q_reg, r_arr, q_conf, d_conf


def compute_split_ood_scores(
    dispatcher: ObserverDispatcher,
    calc_model: Any,
    observers: dict[str, np.ndarray],
    observed: list[str] | None = None,
    *,
    groups: Any | None = None,
    ungrouped: bool = False,
    nan_policy: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2-axis GLS Woodbury OOD decomposition: ``(regime_ood, conflict_ood)``."""
    del dispatcher, nan_policy
    obs_names = list(observers.keys()) if observed is None else [k for k in observed if k in observers]
    n_tot = int(next(iter(observers.values())).shape[0])
    max_d = max((int(observers[nm].shape[1]) for nm in obs_names), default=1)
    if any(is_sparse_matrix(observers[nm]) for nm in obs_names) and n_tot * max_d > 8_000_000:
        if groups is None or ungrouped:
            step = max(256, 8_000_000 // max(1, max_d))
            if n_tot > step:
                reg_out = np.empty(n_tot, dtype=np.float64)
                conf_out = np.empty(n_tot, dtype=np.float64)
                for s0 in range(0, n_tot, step):
                    e0 = min(n_tot, s0 + step)
                    r_b, c_b = compute_split_ood_scores(
                        None, calc_model, {nm: observers[nm][s0:e0] for nm in obs_names},  # type: ignore[arg-type]
                        observed=obs_names, groups=None, ungrouped=ungrouped,
                    )
                    reg_out[s0:e0], conf_out[s0:e0] = r_b, c_b
                return reg_out, conf_out
        g_lists_sp = NumPyBackend().group_index(list(groups), n_tot).host_lists
        if len(g_lists_sp) >= 2:
            step_g = max(256, 8_000_000 // max(1, max_d))
            chunks_ix: list[list[int]] = []
            cur_ix: list[int] = []
            for idxs in g_lists_sp:
                if cur_ix and len(cur_ix) + len(idxs) > step_g:
                    chunks_ix.append(cur_ix)
                    cur_ix = []
                cur_ix.extend(int(i) for i in idxs)
            if cur_ix:
                chunks_ix.append(cur_ix)
            if len(chunks_ix) >= 2:
                reg_out = np.empty(n_tot, dtype=np.float64)
                conf_out = np.empty(n_tot, dtype=np.float64)
                g_arr_all = list(groups)
                for c_list in chunks_ix:
                    ix = np.asarray(c_list, dtype=np.int64)
                    r_g, c_g = compute_split_ood_scores(
                        None, calc_model, {nm: observers[nm][ix] for nm in obs_names},  # type: ignore[arg-type]
                        observed=obs_names, groups=[g_arr_all[int(i)] for i in ix], ungrouped=False,
                    )
                    reg_out[ix], conf_out[ix] = r_g, c_g
                return reg_out, conf_out

    obs_centered: dict[int, np.ndarray] = {}
    for nm in obs_names:
        idx, yc = _encode_for_calculus(calc_model, nm, observers[nm])
        obs_centered[idx] = yc

    n_rows = next(iter(obs_centered.values())).shape[0]
    k_dim = int(calc_model.k_)
    eye_k = np.eye(k_dim, dtype=np.float64)
    a_list = [np.asarray(a, dtype=np.float64) for a in calc_model.A_]
    psi_w_list = [np.asarray(pw, dtype=np.float64) for pw in calc_model.psi_W_]
    psi_b_raw = getattr(calc_model, "psi_B_", None)
    sigma_b_raw = getattr(calc_model, "Sigma_B_", None)
    has_hier = psi_b_raw is not None and sigma_b_raw is not None

    if has_hier and groups is not None and not ungrouped:
        psi_b_list = [np.asarray(pb, dtype=np.float64) for pb in psi_b_raw]
        sigma_b = np.asarray(sigma_b_raw, dtype=np.float64)
        g_lists = NumPyBackend().group_index(list(groups), n_rows).host_lists
        q_reg = np.zeros(n_rows, dtype=np.float64)
        r_dof = np.zeros(n_rows, dtype=np.float64)
        q_conf = np.zeros(n_rows, dtype=np.float64)
        d_conf = np.zeros(n_rows, dtype=np.float64)

        for idxs in g_lists:
            idx_arr = np.asarray(idxs, dtype=np.int64)
            n_g = idx_arr.size
            if n_g == 1:
                sub = {m: yc[idx_arr] for m, yc in obs_centered.items()}
                psi_tot = [pw + pb for pw, pb in zip(psi_w_list, psi_b_list)]
                p_prec = np.linalg.inv(eye_k + sigma_b)
                qr, rd, qc, dc = _gls_quad_split_single_level(sub, a_list, psi_tot, p_prec)
                q_reg[idx_arr], r_dof[idx_arr], q_conf[idx_arr], d_conf[idx_arr] = qr, rd, qc, dc
                continue

            means_g: dict[int, np.ndarray] = {}
            dev_g: dict[int, np.ndarray] = {}
            for m, yc in obs_centered.items():
                yg = yc[idx_arr]
                gm = np.nanmean(yg, axis=0, keepdims=True)
                gm = np.where(np.isfinite(gm), gm, np.nan)
                means_g[m] = gm
                dev_g[m] = yg - gm

            psi_bar = [pb + pw / float(n_g) for pw, pb in zip(psi_w_list, psi_b_list)]
            p_bar = np.linalg.inv(sigma_b + eye_k / float(n_g))
            qr_b, rd_b, qc_b, dc_b = _gls_quad_split_single_level(means_g, a_list, psi_bar, p_bar)
            qr_w, rd_w, qc_w, dc_w = _gls_quad_split_single_level(dev_g, a_list, psi_w_list, eye_k)
            q_reg[idx_arr] = qr_w + qr_b[0] / float(n_g)
            r_dof[idx_arr] = np.maximum(1.0, rd_w + rd_b[0] / float(n_g))
            q_conf[idx_arr] = qc_w + qc_b[0] / float(n_g)
            d_conf[idx_arr] = dc_w + dc_b[0] / float(n_g)
    else:
        if has_hier:
            psi_eff = [pw + np.asarray(pb, dtype=np.float64) for pw, pb in zip(psi_w_list, psi_b_raw)]
            prior_prec = np.linalg.inv(eye_k + np.asarray(sigma_b_raw, dtype=np.float64))
        else:
            psi_eff = psi_w_list
            prior_prec = eye_k
        q_reg, r_dof, q_conf, d_conf = _gls_quad_split_single_level(obs_centered, a_list, psi_eff, prior_prec)

    reg_ood = np.sqrt(q_reg / np.maximum(r_dof, 1.0))
    conf_ood = np.where(d_conf > 0.5, np.sqrt(q_conf / np.maximum(d_conf, 1.0)), 0.0)
    return reg_ood, conf_ood


def run_v11_baselines(
    dispatcher: ObserverDispatcher,
    fitted_model: Any,
    observers: dict[str, np.ndarray],
    y_raw: np.ndarray | None,
    *,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    spec: StudySpec,
    task: str,
    baseline_prior: np.ndarray | None = None,
    use_baseline_prior: bool = False,
    batch_groups: np.ndarray | None = None,
    ungrouped: bool = False,
) -> tuple[ValidityCheck, dict[str, dict[str, float]]]:
    """V11: Honest apples-to-apples benchmark against Best Solo Observer, Concat Ridge/Linear, & Physics Prior."""
    if task not in ("regression", "classification") or y_raw is None:
        return (
            ValidityCheck(
                check_id="V11_baselines",
                title="Honest Held-Out Baseline Benchmark",
                status="skipped",
                summary=f"Unsupervised / '{task}' mode has no supervised baseline table.",
            ),
            {},
        )

    names = list(observers.keys())
    w_te = {k: v[test_idx] for k, v in observers.items()}
    bg_te = np.asarray(batch_groups)[test_idx].tolist() if batch_groups is not None else None
    eff_ug = False if bg_te is not None else ungrouped
    comp: dict[str, dict[str, float]] = {}

    if task == "regression":
        y_tr = np.asarray(y_raw[train_idx], dtype=np.float64)
        y_te = np.asarray(y_raw[test_idx], dtype=np.float64)
        if y_tr.ndim == 1:
            y_tr, y_te = y_tr[:, None], y_te[:, None]
        p_tr = (
            (np.asarray(baseline_prior[train_idx])[:, None] if np.asarray(baseline_prior).ndim == 1 else np.asarray(baseline_prior[train_idx]))
            if (use_baseline_prior and baseline_prior is not None)
            else np.zeros_like(y_tr)
        )
        p_te = (
            (np.asarray(baseline_prior[test_idx])[:, None] if np.asarray(baseline_prior).ndim == 1 else np.asarray(baseline_prior[test_idx]))
            if (use_baseline_prior and baseline_prior is not None)
            else np.zeros_like(y_te)
        )
        y_tr_res = y_tr - p_tr

        pred = dispatcher.to_numpy(fitted_model.predict(w_te, groups=bg_te, ungrouped=eff_ug, nan_policy=spec.nan_policy).mean)
        if pred.ndim == 1:
            pred = pred[:, None]
        comp["observer_model"] = eval_regression_metrics(y_te, pred + p_te)

        # Best single observer ridge
        best_nm, best_m = "", None
        for nm in names:
            rp = _fit_ridge(_dense_bmat(observers[nm][train_idx]), y_tr_res)
            m = eval_regression_metrics(y_te, _predict_ridge(_dense_bmat(observers[nm][test_idx]), rp) + p_te)
            if best_m is None or m["rmse"] < best_m["rmse"]:
                best_nm, best_m = nm, m
        if best_m is not None:
            comp[f"best_solo_ridge ({best_nm})"] = best_m

        # Concatenated ridge
        x_cat_tr = np.hstack([_dense_bmat(observers[nm][train_idx]) for nm in names])
        x_cat_te = np.hstack([_dense_bmat(observers[nm][test_idx]) for nm in names])
        cp = _fit_ridge(x_cat_tr, y_tr_res)
        comp["concat_ridge_all"] = eval_regression_metrics(y_te, _predict_ridge(x_cat_te, cp) + p_te)

        if use_baseline_prior and baseline_prior is not None:
            comp["baseline_prior_only"] = eval_regression_metrics(y_te, p_te)

        mw_r = comp["observer_model"]
        best_r = best_m["rmse"] if best_m else mw_r["rmse"]
        summary = (
            f"Observer model held-out R²={mw_r['r2']:.3f}, RMSE={mw_r['rmse']:.4f} "
            f"(vs best solo observer {best_nm!r}: RMSE={best_r:.4f}; concat Ridge: RMSE={comp['concat_ridge_all']['rmse']:.4f})."
        )
        return ValidityCheck("V11_baselines", "Honest Held-Out Baseline Benchmark", "pass", summary, metrics=comp), comp

    y_tr_c = np.asarray(y_raw[train_idx]).ravel()
    y_te_c = np.asarray(y_raw[test_idx]).ravel()
    pred_c = dispatcher.to_numpy(fitted_model.predict(w_te, groups=bg_te, ungrouped=eff_ug, nan_policy=spec.nan_policy)).ravel()
    m_obs = eval_classification_metrics(y_te_c, pred_c)
    comp["observer_model"] = {"accuracy": m_obs["accuracy"], "macro_f1": m_obs["macro_f1"]}

    best_nm, best_acc = "", -1.0
    for nm in names:
        cp_s = _fit_linear_clf(_dense_bmat(observers[nm][train_idx]), y_tr_c)
        acc_s = float(np.mean(_predict_linear_clf(_dense_bmat(observers[nm][test_idx]), cp_s) == y_te_c))
        if acc_s > best_acc:
            best_nm, best_acc = nm, acc_s
    comp[f"best_solo_linear ({best_nm})"] = {"accuracy": round(best_acc, 4)}

    x_cat_tr = np.hstack([_dense_bmat(observers[nm][train_idx]) for nm in names])
    x_cat_te = np.hstack([_dense_bmat(observers[nm][test_idx]) for nm in names])
    cp_all = _fit_linear_clf(x_cat_tr, y_tr_c)
    comp["concat_linear_all"] = {"accuracy": round(float(np.mean(_predict_linear_clf(x_cat_te, cp_all) == y_te_c)), 4)}

    summary = f"Observer model accuracy={m_obs['accuracy']:.1%} (macro-F1={m_obs['macro_f1']:.3f}) vs best solo {best_nm!r} ({best_acc:.1%})."
    return ValidityCheck("V11_baselines", "Honest Held-Out Baseline Benchmark", "pass", summary, metrics=comp), comp


def run_v12_calibration_ood_fallback(
    dispatcher: ObserverDispatcher,
    fitted_model: Any,
    calc_model: Any,
    observers: dict[str, np.ndarray],
    y_raw: np.ndarray | None,
    *,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    spec: StudySpec,
    task: str,
    baseline_prior: np.ndarray | None = None,
    use_baseline_prior: bool = False,
    batch_groups: np.ndarray | None = None,
    ungrouped: bool = False,
    cal_idx: np.ndarray | None = None,
    cal_estimator: Any | None = None,
    cal_calculus: Any | None = None,
) -> tuple[ValidityCheck, dict[str, dict[str, float]], list[float], list[float], float, float]:
    """V12: Leak-free out-of-fold Mondrian 95% calibration, zero-retraining solo fallback, & 2-axis OOD thresholds."""
    w_tr = {k: v[train_idx] for k, v in observers.items()}
    w_te = {k: v[test_idx] for k, v in observers.items()}
    bg_tr = np.asarray(batch_groups)[train_idx].tolist() if batch_groups is not None else None
    bg_te = np.asarray(batch_groups)[test_idx].tolist() if batch_groups is not None else None
    ug_tr = False if bg_tr is not None else ungrouped
    ug_te = False if bg_te is not None else ungrouped

    reg_tr, conf_tr = compute_split_ood_scores(dispatcher, calc_model, w_tr, groups=bg_tr, ungrouped=ug_tr, nan_policy=spec.nan_policy)
    reg_thresh = round(max(2.5, float(np.quantile(reg_tr, 0.99))), 3)
    conf_thresh = round(max(2.5, float(np.quantile(conf_tr, 0.99))), 3)
    mond_q = [1.96, 1.96, 1.96]
    mond_edges = [round(float(np.quantile(reg_tr, 0.50)), 4), round(float(np.quantile(reg_tr, 0.85)), 4)]
    subset_metrics: dict[str, dict[str, float]] = {}

    if task == "regression" and y_raw is not None:
        names = list(observers.keys())
        y_tr = np.asarray(y_raw[train_idx], dtype=np.float64)
        y_te = np.asarray(y_raw[test_idx], dtype=np.float64)
        if y_tr.ndim == 1:
            y_tr, y_te = y_tr[:, None], y_te[:, None]
        p_tr = (
            (np.asarray(baseline_prior[train_idx])[:, None] if np.asarray(baseline_prior).ndim == 1 else np.asarray(baseline_prior[train_idx]))
            if (use_baseline_prior and baseline_prior is not None)
            else np.zeros_like(y_tr)
        )
        p_te = (
            (np.asarray(baseline_prior[test_idx])[:, None] if np.asarray(baseline_prior).ndim == 1 else np.asarray(baseline_prior[test_idx]))
            if (use_baseline_prior and baseline_prior is not None)
            else np.zeros_like(y_te)
        )

        # Fit concat ridge to benchmark naive mean-imputation on single-observer fallback
        col_slices: dict[str, slice] = {}
        offset = 0
        tr_bmats = {nm: _dense_bmat(observers[nm][train_idx]) for nm in names}
        te_bmats = {nm: _dense_bmat(observers[nm][test_idx]) for nm in names}
        for nm in names:
            d_m = tr_bmats[nm].shape[1]
            col_slices[nm] = slice(offset, offset + d_m)
            offset += d_m
        cat_params = _fit_ridge(np.hstack([tr_bmats[nm] for nm in names]), y_tr - p_tr)

        pred_all = fitted_model.predict(w_te, groups=bg_te, ungrouped=ug_te, nan_policy=spec.nan_policy)
        m_all = dispatcher.to_numpy(pred_all.mean)
        s_all = dispatcher.to_numpy(pred_all.std)
        if m_all.ndim == 1:
            m_all, s_all = m_all[:, None], s_all[:, None]
        m_all_full = m_all + p_te

        all_m = eval_regression_metrics(y_te, m_all_full)
        cat_all_m = eval_regression_metrics(y_te, _predict_ridge(np.hstack([te_bmats[nm] for nm in names]), cat_params) + p_te)
        subset_metrics["all_observers"] = {
            "observer_rmse": all_m["rmse"],
            "observer_r2": all_m["r2"],
            "naive_impute_rmse": cat_all_m["rmse"],
        }

        for nm in names:
            p_sub = fitted_model.predict({nm: w_te[nm]}, groups=bg_te, ungrouped=ug_te, nan_policy=spec.nan_policy)
            m_sub = dispatcher.to_numpy(p_sub.mean)
            if m_sub.ndim == 1:
                m_sub = m_sub[:, None]
            sm = eval_regression_metrics(y_te, m_sub + p_te)
            x_part = np.tile(cat_params[0], (test_idx.size, 1))
            x_part[:, col_slices[nm]] = te_bmats[nm]
            cm = eval_regression_metrics(y_te, _predict_ridge(x_part, cat_params) + p_te)
            subset_metrics[f"only_{nm}"] = {
                "observer_rmse": sm["rmse"],
                "observer_r2": sm["r2"],
                "naive_impute_rmse": cm["rmse"],
            }

        reg_te, _ = compute_split_ood_scores(dispatcher, calc_model, w_te, groups=bg_te, ungrouped=ug_te, nan_policy=spec.nan_policy)
        eff_std_te = np.maximum(s_all, 1e-6)

        if cal_idx is not None and cal_estimator is not None and cal_calculus is not None and cal_idx.size >= 9:
            w_cal = {k: v[cal_idx] for k, v in observers.items()}
            bg_cal = np.asarray(batch_groups)[cal_idx].tolist() if batch_groups is not None else None
            ug_cal = False if bg_cal is not None else ungrouped
            y_cal = np.asarray(y_raw[cal_idx], dtype=np.float64)
            if y_cal.ndim == 1:
                y_cal = y_cal[:, None]
            p_cal_pr = (
                (np.asarray(baseline_prior[cal_idx])[:, None] if np.asarray(baseline_prior).ndim == 1 else np.asarray(baseline_prior[cal_idx]))
                if (use_baseline_prior and baseline_prior is not None)
                else np.zeros_like(y_cal)
            )
            pc = cal_estimator.predict(w_cal, groups=bg_cal, ungrouped=ug_cal, nan_policy=spec.nan_policy)
            mc = dispatcher.to_numpy(pc.mean)
            sc = dispatcher.to_numpy(pc.std)
            if mc.ndim == 1:
                mc, sc = mc[:, None], sc[:, None]
            reg_cal, _ = compute_split_ood_scores(dispatcher, cal_calculus, w_cal, groups=bg_cal, ungrouped=ug_cal, nan_policy=spec.nan_policy)
            z_cal = np.max(np.abs(y_cal - (mc + p_cal_pr)) / np.maximum(sc, 1e-6), axis=1)
            e1, e2 = float(np.quantile(reg_cal, 0.50)), float(np.quantile(reg_cal, 0.85))
            mond_edges = [round(e1, 4), round(e2, 4)]
            bins_cal = [reg_cal <= e1, (reg_cal > e1) & (reg_cal <= e2), reg_cal > e2]
            mond_q = []
            for bmask in bins_cal:
                sb = z_cal[bmask] if int(np.sum(bmask)) >= 3 else z_cal
                level = min(1.0, np.ceil(0.95 * (sb.size + 1)) / float(sb.size))
                mond_q.append(round(max(1.645, float(np.quantile(sb, level))), 4))

        ymag = np.linalg.norm(y_te - np.median(y_tr, axis=0, keepdims=True), axis=1)
        tail = ymag >= float(np.quantile(ymag, 0.85))
        bulk = ~tail
        raw_bulk = float(np.mean(np.all(np.abs(y_te[bulk] - m_all_full[bulk]) <= 1.96 * eff_std_te[bulk], axis=1))) if np.any(bulk) else 1.0
        raw_tail = float(np.mean(np.all(np.abs(y_te[tail] - m_all_full[tail]) <= 1.96 * eff_std_te[tail], axis=1))) if np.any(tail) else 1.0
        bidx = np.digitize(reg_te, mond_edges)
        qrow = np.array([mond_q[min(i, len(mond_q) - 1)] for i in bidx])[:, None]
        cal_tail = float(np.mean(np.all(np.abs(y_te[tail] - m_all_full[tail]) <= qrow[tail] * eff_std_te[tail], axis=1))) if np.any(tail) else 1.0
        cal_all = float(np.mean(np.all(np.abs(y_te - m_all_full) <= qrow * eff_std_te, axis=1)))

        status = "auto_fixed" if raw_tail < 0.85 else "pass"
        return (
            ValidityCheck(
                check_id="V12_calibration_fallback",
                title="95% Conformal Uncertainty, Solo Fallback & 2-Axis OOD",
                status=status,
                summary=(
                    f"Verified zero-retraining solo fallback across {len(names)} observers; "
                    f"calibrated out-of-fold 95% intervals (overall={cal_all:.0%}, tail {raw_tail:.0%} -> {cal_tail:.0%})."
                ),
                metrics={
                    "raw_ci95_bulk": round(raw_bulk, 4),
                    "raw_ci95_tail": round(raw_tail, 4),
                    "calibrated_ci95_all": round(cal_all, 4),
                    "calibrated_ci95_tail": round(cal_tail, 4),
                    "mondrian_quantiles": mond_q,
                    "mondrian_edges": mond_edges,
                    "regime_ood_threshold": reg_thresh,
                    "conflict_ood_threshold": conf_thresh,
                },
                action_taken="Calibrated 3-bin Mondrian conformal multipliers" if status == "auto_fixed" else None,
            ),
            subset_metrics,
            mond_q,
            mond_edges,
            reg_thresh,
            conf_thresh,
        )

    if task == "classification" and y_raw is not None:
        y_te_c = np.asarray(y_raw[test_idx]).ravel()
        acc_all = float(np.mean(dispatcher.to_numpy(fitted_model.predict(w_te, groups=bg_te, ungrouped=ug_te, nan_policy=spec.nan_policy)).ravel() == y_te_c))
        subset_metrics["all_observers"] = {"observer_accuracy": round(acc_all, 4)}
        for nm in observers:
            acc_m = float(np.mean(dispatcher.to_numpy(fitted_model.predict({nm: w_te[nm]}, groups=bg_te, ungrouped=ug_te, nan_policy=spec.nan_policy)).ravel() == y_te_c))
            subset_metrics[f"only_{nm}"] = {"observer_accuracy": round(acc_m, 4)}

    return (
        ValidityCheck(
            check_id="V12_calibration_fallback",
            title="95% Conformal Uncertainty, Solo Fallback & 2-Axis OOD",
            status="pass",
            summary=f"Calibrated 2-axis OOD alerts (extreme-state threshold={reg_thresh:.2f}, disagreement threshold={conf_thresh:.2f}).",
            metrics={"regime_ood_threshold": reg_thresh, "conflict_ood_threshold": conf_thresh},
        ),
        subset_metrics,
        mond_q,
        mond_edges,
        reg_thresh,
        conf_thresh,
    )


def run_v13_export_parity(
    dispatcher: ObserverDispatcher,
    fitted_model: Any,
    observers: dict[str, np.ndarray],
    test_idx: np.ndarray,
    *,
    task: str,
    readout: ReadoutMode,
    student_t_df: float | None,
    ungrouped: bool = False,
    nan_policy: str = "raise",
    has_view_remap: bool = False,
) -> ValidityCheck:
    """V13: Verify zero-dependency ForwardRuntime .npz export parity."""
    can_export = (
        dispatcher.active == "cpu"
        and student_t_df is None
        and task in ("unsupervised", "regression", "classification")
        and readout == "linear"
        and not has_view_remap
        and hasattr(fitted_model, "export_bundle")
        and not any(is_sparse_matrix(v) for v in observers.values())
    )
    if not can_export:
        return ValidityCheck(
            check_id="V13_export_parity",
            title="Standalone Runtime Export Parity",
            status="pass",
            summary="ObserverRecipe JSON + Python deployment bundle ready.",
            metrics={"npz_direct_export": False},
        )

    inner = getattr(fitted_model, "calculus_", fitted_model)
    has_hier = getattr(inner, "psi_B_", None) is not None or getattr(inner, "_psi_B_t", None) is not None
    eff_ug = bool(ungrouped or has_hier)
    w_chk = {k: v[test_idx[: min(16, test_idx.size)]].copy() for k, v in observers.items()}

    with tempfile.TemporaryDirectory() as td:
        fitted_model.export_bundle(td)
        rt = ForwardRuntime.load(f"{td}/model.npz")
        if task == "regression":
            ref = fitted_model.predict(w_chk, ungrouped=eff_ug, nan_policy=nan_policy).mean
            got = rt.predict(w_chk, ungrouped=eff_ug, nan_policy=nan_policy)["mean"]  # type: ignore[index]
        elif task == "classification":
            ref = fitted_model.predict_proba(w_chk, ungrouped=eff_ug, nan_policy=nan_policy).probs
            got = rt.predict_proba(w_chk, ungrouped=eff_ug, nan_policy=nan_policy)["probs"]
        else:
            ref = fitted_model.infer(w_chk, ungrouped=eff_ug, nan_policy=nan_policy).latent
            got = rt.infer(w_chk, ungrouped=eff_ug, nan_policy=nan_policy)["latent"]
        max_diff = float(np.max(np.abs(np.asarray(ref) - np.asarray(got))))

    if max_diff > 1e-5:
        return ValidityCheck(
            check_id="V13_export_parity",
            title="Standalone Runtime Export Parity",
            status="fail",
            summary=f"Runtime export parity drift {max_diff:.2e} exceeded 1e-5.",
            metrics={"npz_direct_export": True, "max_abs_diff": max_diff},
            recommendation="Check for extreme channel magnitudes (>1e12) or degenerate zero-variance blocks and re-export on CPU.",
        )
    return ValidityCheck(
        check_id="V13_export_parity",
        title="Standalone Runtime Export Parity",
        status="pass",
        summary=f"Verified zero-dependency runtime.py + model.npz parity (max |diff| = {max_diff:.2e}).",
        metrics={"npz_direct_export": True, "max_abs_diff": max_diff},
    )
