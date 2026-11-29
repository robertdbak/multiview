"""Checks V08-V10: Target confounder guard (joint), curved H4 readout, & Student-t spike tails."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..backend import ObserverDispatcher
from ..spec import ReadoutMode, StudySpec, ValidityCheck


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
    if yp.ndim == 1:
        yp = yp[:, None]
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def _acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true).ravel() == np.asarray(y_pred).ravel()))


def run_v08_confounder_joint(
    dispatcher: ObserverDispatcher,
    observers: dict[str, np.ndarray],
    y_work: np.ndarray | None,
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    spec: StudySpec,
    task: str,
    units_mw: dict[str, Any],
    batch_groups_tr: np.ndarray | None,
    identifiable: bool,
) -> tuple[ValidityCheck, bool]:
    """V08: Decide whether including target y during latent alignment improves both full and solo accuracy."""
    if task not in ("regression", "classification") or y_work is None:
        return (
            ValidityCheck(
                check_id="V08_confounder_joint",
                title="Target Alignment Confounder Guard",
                status="skipped",
                summary=f"Mode '{task}' uses unsupervised observer calibration; joint=False.",
            ),
            False,
        )

    if spec.allow_joint == "force_false":
        return (
            ValidityCheck(
                check_id="V08_confounder_joint",
                title="Target Alignment Confounder Guard",
                status="pass",
                summary="Locked strictly unsupervised alignment (joint=False) per study configuration.",
                metrics={"locked_joint": False},
            ),
            False,
        )
    if not identifiable and spec.allow_joint != "force_true":
        return (
            ValidityCheck(
                check_id="V08_confounder_joint",
                title="Target Alignment Confounder Guard",
                status="auto_fixed",
                summary="Locked joint=False because M_eff < 3 (prevents fabricating a 3rd observer from y).",
                metrics={"locked_joint": False, "identifiable": False},
                action_taken="Forced joint=False under M_eff < 3",
            ),
            False,
        )
    if spec.allow_joint == "force_true":
        return (
            ValidityCheck(
                check_id="V08_confounder_joint",
                title="Target Alignment Confounder Guard",
                status="warn",
                summary="User forced joint=True; verify target shares no private confounder with observers.",
                metrics={"locked_joint": True},
                recommendation=(
                    "Use `allow_joint='auto'` whenever the target `y` comes from the same assay/plate as an observer "
                    "(prevents shared technical confounders from leaking into latent state); keep `'force_true'` only for clean labels."
                ),
            ),
            True,
        )

    w_tr = {k: v[train_idx] for k, v in observers.items()}
    w_va = {k: v[val_idx] for k, v in observers.items()}
    y_tr, y_va = y_work[train_idx], y_work[val_idx]
    ug = batch_groups_tr is not None

    if task == "regression":
        mf = dispatcher.fit_supervised(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=False, groups=batch_groups_tr, nan_policy=spec.nan_policy)
        mt = dispatcher.fit_supervised(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=True, groups=batch_groups_tr, nan_policy=spec.nan_policy)
        rf = _rmse(y_va, dispatcher.to_numpy(mf.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy).mean))
        rt = _rmse(y_va, dispatcher.to_numpy(mt.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy).mean))
        sf = float(np.mean([_rmse(y_va, dispatcher.to_numpy(mf.predict({k: w_va[k]}, ungrouped=ug, nan_policy=spec.nan_policy).mean)) for k in w_va]))
        st = float(np.mean([_rmse(y_va, dispatcher.to_numpy(mt.predict({k: w_va[k]}, ungrouped=ug, nan_policy=spec.nan_policy).mean)) for k in w_va]))
        use_joint = (rt < 0.97 * rf) and (st <= 1.01 * sf)
        metrics = {
            "rmse_joint_false": round(rf, 5),
            "rmse_joint_true": round(rt, 5),
            "solo_rmse_joint_false": round(sf, 5),
            "solo_rmse_joint_true": round(st, 5),
            "locked_joint": use_joint,
        }
        summary = (
            f"Enabled target-guided joint alignment (RMSE {rf:.4f} -> {rt:.4f}, solo {sf:.4f} -> {st:.4f})."
            if use_joint
            else f"Kept confounder-safe unsupervised alignment (RMSE {rf:.4f} vs joint {rt:.4f})."
        )
        return ValidityCheck("V08_confounder_joint", "Target Alignment Confounder Guard", "pass", summary, metrics=metrics), use_joint

    cf = dispatcher.fit_classifier(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=False, groups=batch_groups_tr, nan_policy=spec.nan_policy)
    ct = dispatcher.fit_classifier(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=True, groups=batch_groups_tr, nan_policy=spec.nan_policy)
    af = _acc(y_va, dispatcher.to_numpy(cf.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy)))
    at = _acc(y_va, dispatcher.to_numpy(ct.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy)))
    sf = float(np.mean([_acc(y_va, dispatcher.to_numpy(cf.predict({k: w_va[k]}, ungrouped=ug, nan_policy=spec.nan_policy))) for k in w_va]))
    st = float(np.mean([_acc(y_va, dispatcher.to_numpy(ct.predict({k: w_va[k]}, ungrouped=ug, nan_policy=spec.nan_policy))) for k in w_va]))
    use_joint = (at > af + 0.015) and (st >= sf - 0.01)
    metrics = {"acc_joint_false": round(af, 4), "acc_joint_true": round(at, 4), "locked_joint": use_joint}
    summary = (
        f"Enabled target-guided joint alignment (Acc {af:.1%} -> {at:.1%})."
        if use_joint
        else f"Kept confounder-safe unsupervised alignment (Acc {af:.1%} vs joint {at:.1%})."
    )
    return ValidityCheck("V08_confounder_joint", "Target Alignment Confounder Guard", "pass", summary, metrics=metrics), use_joint


def run_v09_harmonic_readout(
    dispatcher: ObserverDispatcher,
    observers: dict[str, np.ndarray],
    y_work: np.ndarray | None,
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    spec: StudySpec,
    task: str,
    units_mw: dict[str, Any],
    batch_groups_tr: np.ndarray | None,
    locked_joint: bool,
) -> tuple[ValidityCheck, ReadoutMode]:
    """V09: Test whether curved H4 characteristic-function readout beats linear readout out-of-fold."""
    if task not in ("regression", "classification") or y_work is None:
        return (
            ValidityCheck(
                check_id="V09_harmonic_readout",
                title="Linear vs. Curved H4 Readout Selection",
                status="skipped",
                summary=f"Mode '{task}' uses native readout; H4 harmonic readout skipped.",
            ),
            "linear",
        )
    if spec.allow_harmonic == "force_linear":
        return (
            ValidityCheck("V09_harmonic_readout", "Linear vs. Curved H4 Readout Selection", "pass", "Locked linear readout.", metrics={"readout": "linear"}),
            "linear",
        )
    if not dispatcher.capabilities.harmonic_available and dispatcher.active != "cuda":
        return (
            ValidityCheck(
                "V09_harmonic_readout",
                "Linear vs. Curved H4 Readout Selection",
                "warn" if spec.allow_harmonic == "force_harmonic" else "skipped",
                "Harmonic H4 module not available; using linear readout.",
                metrics={"readout": "linear"},
            ),
            "linear",
        )
    if spec.allow_harmonic == "force_harmonic":
        return (
            ValidityCheck("V09_harmonic_readout", "Linear vs. Curved H4 Readout Selection", "pass", "Locked curved H4 harmonic readout.", metrics={"readout": "harmonic"}),
            "harmonic",
        )

    w_tr = {k: v[train_idx] for k, v in observers.items()}
    w_va = {k: v[val_idx] for k, v in observers.items()}
    y_tr, y_va = y_work[train_idx], y_work[val_idx]
    ug = batch_groups_tr is not None

    if task == "classification":
        if len(w_tr) < 2:
            return (
                ValidityCheck("V09_harmonic_readout", "Linear vs. Curved H4 Readout Selection", "skipped", "Single observer provided; keeping linear classifier.", metrics={"readout": "linear"}),
                "linear",
            )
        c_lin = dispatcher.fit_classifier(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=locked_joint, groups=batch_groups_tr, nan_policy=spec.nan_policy)
        acc_lin = _acc(y_va, dispatcher.to_numpy(c_lin.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy)))
        try:
            c_harm = dispatcher.fit_harmonic_classifier(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=locked_joint, groups=batch_groups_tr, nan_policy=spec.nan_policy)
            acc_harm = _acc(y_va, dispatcher.to_numpy(c_harm.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy)))
            h_sel = int(getattr(c_harm, "harmonics_", 0))
        except Exception as exc:
            return (
                ValidityCheck("V09_harmonic_readout", "Linear vs. Curved H4 Readout Selection", "warn", f"Harmonic classifier skipped ({exc}); using linear readout.", metrics={"acc_linear": round(acc_lin, 4), "readout": "linear"}),
                "linear",
            )
        use_harm_c = h_sel > 0 and acc_harm >= acc_lin + 0.01
        metrics_c = {"acc_linear": round(acc_lin, 4), "acc_harmonic": round(acc_harm, 4), "selected_harmonics": h_sel, "readout": "harmonic" if use_harm_c else "linear"}
        if use_harm_c:
            return (
                ValidityCheck(
                    "V09_harmonic_readout",
                    "Linear vs. Curved H4 Readout Selection",
                    "auto_fixed",
                    f"Detected curved class boundary; promoted to Stein-H4 Harmonic classifier (Acc {acc_lin:.1%} -> {acc_harm:.1%}, H={h_sel}).",
                    metrics=metrics_c,
                    action_taken="Promoted classifier to Stein-H4 Harmonic",
                ),
                "harmonic",
            )
        return (
            ValidityCheck(
                "V09_harmonic_readout",
                "Linear vs. Curved H4 Readout Selection",
                "pass",
                f"Linear EIV classifier matches or beats H4 curve (Acc {acc_lin:.1%} vs H4 {acc_harm:.1%}); keeping parsimonious linear model.",
                metrics=metrics_c,
            ),
            "linear",
        )

    m_lin = dispatcher.fit_supervised(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=locked_joint, groups=batch_groups_tr, nan_policy=spec.nan_policy)
    r_lin = _rmse(y_va, dispatcher.to_numpy(m_lin.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy).mean))
    try:
        m_harm = dispatcher.fit_harmonic_supervised(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=locked_joint, groups=batch_groups_tr, nan_policy=spec.nan_policy)
        r_harm = _rmse(y_va, dispatcher.to_numpy(m_harm.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy).mean))
        raw_ev = getattr(m_harm, "harmonic_evidence_", getattr(m_harm, "log_evidence_gain_", 0.0))
        if isinstance(raw_ev, dict):
            ev_vals = [float(v) for v in raw_ev.values() if isinstance(v, (int, float, np.number))]
            ev_gain = float(np.mean(ev_vals)) if ev_vals else 0.0
        else:
            ev_gain = float(raw_ev or 0.0)
    except Exception as exc:
        return (
            ValidityCheck(
                "V09_harmonic_readout",
                "Linear vs. Curved H4 Readout Selection",
                "warn",
                f"Harmonic candidate skipped ({exc}); using linear readout.",
                metrics={"rmse_linear": round(r_lin, 5), "readout": "linear"},
            ),
            "linear",
        )

    use_harm = r_harm < 0.94 * r_lin
    metrics = {"rmse_linear": round(r_lin, 5), "rmse_harmonic": round(r_harm, 5), "harmonic_evidence": round(ev_gain, 3), "readout": "harmonic" if use_harm else "linear"}
    if use_harm:
        return (
            ValidityCheck(
                "V09_harmonic_readout",
                "Linear vs. Curved H4 Readout Selection",
                "auto_fixed",
                f"Detected nonlinear target response; promoted to H4 Harmonic readout (RMSE {r_lin:.4f} -> {r_harm:.4f}).",
                metrics=metrics,
                action_taken="Promoted readout to H4 Harmonic",
            ),
            "harmonic",
        )
    return (
        ValidityCheck(
            "V09_harmonic_readout",
            "Linear vs. Curved H4 Readout Selection",
            "pass",
            f"Linear readout matches or beats H4 curve (RMSE {r_lin:.4f} vs H4 {r_harm:.4f}); keeping parsimonious linear model.",
            metrics=metrics,
        ),
        "linear",
    )


def run_v10_student_t_tails(
    dispatcher: ObserverDispatcher,
    observers: dict[str, np.ndarray],
    y_work: np.ndarray | None,
    *,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    spec: StudySpec,
    task: str,
    units_mw: dict[str, Any],
    batch_groups_tr: np.ndarray | None,
    locked_joint: bool,
    locked_readout: ReadoutMode,
) -> tuple[ValidityCheck, float | None]:
    """V10: Distinguish single-observer spikes (Student-t helps) from coherent physical extremes (preserve tails)."""
    if spec.allow_student_t == "force_gaussian":
        return ValidityCheck("V10_student_t_tails", "Outlier / Glitch Robustness Check", "pass", "Locked Gaussian weights.", metrics={"student_t_df": None}), None
    if spec.allow_student_t == "force_student_t":
        df = float(spec.student_t_candidate_df)
        return ValidityCheck("V10_student_t_tails", "Outlier / Glitch Robustness Check", "pass", f"Locked Student-t (df={df}).", metrics={"student_t_df": df}), df
    if task != "regression" or y_work is None:
        return ValidityCheck("V10_student_t_tails", "Outlier / Glitch Robustness Check", "pass", "Standard Gaussian weights selected.", metrics={"student_t_df": None}), None

    w_tr = {k: v[train_idx] for k, v in observers.items()}
    w_va = {k: v[val_idx] for k, v in observers.items()}
    y_tr, y_va = y_work[train_idx], y_work[val_idx]
    ug = batch_groups_tr is not None
    cand_df = float(spec.student_t_candidate_df)

    fit_fn = dispatcher.fit_harmonic_supervised if locked_readout == "harmonic" else dispatcher.fit_supervised
    m_g = fit_fn(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=locked_joint, student_t_df=None, groups=batch_groups_tr, nan_policy=spec.nan_policy)
    m_t = fit_fn(w_tr, y_tr, units=units_mw, k_shared=spec.k_shared, joint=locked_joint, student_t_df=cand_df, groups=batch_groups_tr, nan_policy=spec.nan_policy)

    p_g = dispatcher.to_numpy(m_g.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy).mean)
    p_t = dispatcher.to_numpy(m_t.predict(w_va, ungrouped=ug, nan_policy=spec.nan_policy).mean)
    r_g, r_t = _rmse(y_va, p_g), _rmse(y_va, p_t)

    # Protect coherent physical extremes (top 10% target magnitude) from over-damping
    y2 = y_va[:, None] if y_va.ndim == 1 else y_va
    ymag = np.linalg.norm(y2 - np.median(y2, axis=0, keepdims=True), axis=1)
    top_mask = ymag >= float(np.quantile(ymag, 0.90))
    rtail_g = _rmse(y2[top_mask], (p_g[:, None] if p_g.ndim == 1 else p_g)[top_mask]) if np.any(top_mask) else r_g
    rtail_t = _rmse(y2[top_mask], (p_t[:, None] if p_t.ndim == 1 else p_t)[top_mask]) if np.any(top_mask) else r_t

    use_t = (r_t < 0.93 * r_g) and (rtail_t <= 1.05 * rtail_g)
    metrics = {
        "rmse_gaussian": round(r_g, 5),
        "rmse_student_t": round(r_t, 5),
        "tail_rmse_gaussian": round(rtail_g, 5),
        "tail_rmse_student_t": round(rtail_t, 5),
        "student_t_df": cand_df if use_t else None,
    }
    if use_t:
        return (
            ValidityCheck(
                "V10_student_t_tails",
                "Outlier / Glitch Robustness Check",
                "auto_fixed",
                f"Single-observer spikes detected; enabled Student-t (df={cand_df}) (RMSE {r_g:.4f} -> {r_t:.4f}).",
                metrics=metrics,
                action_taken=f"Enabled spike-resistant Student-t (df={cand_df})",
            ),
            cand_df,
        )
    return (
        ValidityCheck(
            "V10_student_t_tails",
            "Outlier / Glitch Robustness Check",
            "pass",
            f"Gaussian tails preserved (RMSE {r_g:.4f} vs Student-t {r_t:.4f}; extreme-tail RMSE {rtail_g:.4f} vs {rtail_t:.4f}).",
            metrics=metrics,
        ),
        None,
    )
