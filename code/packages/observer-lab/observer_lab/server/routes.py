"""FastAPI route handlers for Observer Lab (multi-file upload, audit, score-new, translate, do(), forecast, export)."""

from __future__ import annotations

import io
import os
import tempfile
import uuid
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from ..backend import probe_environment
from ..checks.evaluation import eval_classification_metrics, eval_regression_metrics
from ..checks.grouping import eta_squared_by_group, partition_purity
from ..engine import ObserverStudy
from ..io import (
    align_tables_by_id,
    align_tables_by_row,
    align_tables_by_timestamp,
    encode_column_to_matrix,
    load_bytes,
)
from ..presets import list_presets
from ..report import (
    export_study_bundle,
    prediction_to_columns,
    render_typst_figures,
    render_typst_report,
    translation_to_columns,
    write_table_csv,
)
from ..spec import ObserverDeck, ObserverSpec, StudySpec
from .schemas import (
    AuditRequestPayload,
    ExportRequestPayload,
    FaultSimulatePayload,
    ForecastRequestPayload,
    InterveneRequestPayload,
    ScoreHoldoutPayload,
    SessionSummaryResponse,
)
from .state import GLOBAL_LAB_STORE, LabSession

router = APIRouter(prefix="/api")

_MAX_UPLOAD_BYTES = 128 * 1024 * 1024  # 128 MB per uploaded file


def _extract_matrix(sess: LabSession, cols: list[str]) -> tuple[Any, list[str]]:
    if len(cols) == 1 and cols[0] in sess.table.arrays and hasattr(sess.table.arrays[cols[0]], "tocsr"):
        sp_m = sess.table.arrays[cols[0]].tocsr().astype(np.float64)
        c0 = cols[0]
        t_ch = sess.table.channel_names.get(c0)
        ch_l = list(t_ch) if (t_ch and len(t_ch) == sp_m.shape[1]) else [f"{c0}[{j}]" for j in range(sp_m.shape[1])]
        return sp_m, ch_l
    blocks = []
    ch_names: list[str] = []
    for c in cols:
        if c not in sess.table.arrays:
            raise HTTPException(status_code=400, detail=f"Column/matrix {c!r} not found in session.")
        raw_c = sess.table.arrays[c]
        if hasattr(raw_c, "toarray"):
            raw_c = np.asarray(raw_c.toarray(), dtype=np.float64)
        blk, cn = encode_column_to_matrix(
            c, raw_c, table_channel_names=sess.table.channel_names.get(c)
        )
        blocks.append(blk)
        ch_names.extend(cn)
    return np.hstack(blocks), ch_names


@router.get("/health")
def get_health() -> dict[str, Any]:
    return {"status": "ok", "capabilities": asdict(probe_environment())}


@router.get("/presets")
def get_presets() -> dict[str, Any]:
    return {"presets": list_presets()}


@router.post("/sessions/from-preset/{preset_id}", response_model=SessionSummaryResponse)
def create_preset_session(preset_id: str) -> SessionSummaryResponse:
    try:
        sess = GLOBAL_LAB_STORE.create_from_preset(preset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return sess.to_summary()


@router.post("/sessions/upload", response_model=SessionSummaryResponse)
async def upload_datasets(
    files: list[UploadFile] = File(...),
    join_mode: str = Form("auto"),
    join_on: str | None = Form(None),
    time_col: str | None = Form(None),
    tolerance_sec: float = Form(1.0),
) -> SessionSummaryResponse:
    uploads: list[tuple[str, bytes]] = []
    for uf in files:
        content = await uf.read()
        if len(content) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"File {uf.filename!r} exceeds 128 MB limit.")
        uploads.append((uf.filename or "upload.csv", content))
    try:
        sess = GLOBAL_LAB_STORE.create_from_uploads(
            uploads,
            join_mode=join_mode,
            join_on=(join_on.strip() if join_on and join_on.strip() else None),
            time_col=(time_col.strip() if time_col and time_col.strip() else None),
            tolerance_sec=float(tolerance_sec),
        )
    except (ValueError, KeyError, ImportError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return sess.to_summary()


@router.get("/sessions/{session_id}/group-preview")
def preview_group_absorption(
    session_id: str,
    target_column: str | None = None,
    holdout_groups_column: str | None = None,
    batch_groups_column: str | None = None,
) -> dict[str, Any]:
    try:
        sess = GLOBAL_LAB_STORE.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not batch_groups_column or batch_groups_column not in sess.table.arrays:
        return {"has_batch_groups": False, "target_icc": 0.0, "holdout_purity": 0.0, "danger": False}

    bg = np.asarray(sess.table.arrays[batch_groups_column]).ravel()
    purity = 0.0
    if holdout_groups_column and holdout_groups_column in sess.table.arrays:
        hg = np.asarray(sess.table.arrays[holdout_groups_column]).ravel()
        purity = partition_purity(bg, hg)

    icc = 0.0
    if target_column and target_column in sess.table.arrays:
        raw_y = np.asarray(sess.table.arrays[target_column])
        if np.issubdtype(raw_y.dtype, np.number):
            y_num = raw_y.astype(np.float64)
        else:
            classes = np.unique(raw_y.ravel())
            y_num = np.column_stack([(raw_y.ravel() == c).astype(np.float64) for c in classes])
        icc = eta_squared_by_group(y_num, bg)

    return {
        "has_batch_groups": True,
        "target_icc": round(icc, 4),
        "holdout_purity": round(purity, 4),
        "danger": bool(purity >= 0.90 or icc > 0.55),
    }


@router.post("/audit")
def run_audit(payload: AuditRequestPayload) -> dict[str, Any]:
    try:
        sess = GLOBAL_LAB_STORE.get(payload.session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not payload.observers:
        raise HTTPException(status_code=400, detail="Configure at least one Observer before running calibration.")

    obs_dict: dict[str, np.ndarray] = {}
    obs_specs: dict[str, ObserverSpec] = {}
    ch_map: dict[str, list[str]] = {}
    for ocfg in payload.observers:
        if not ocfg.columns:
            continue
        mat, chs = _extract_matrix(sess, ocfg.columns)
        obs_dict[ocfg.name] = mat
        ch_map[ocfg.name] = chs
        scrub_val: Any = True if ocfg.scrub_sink == "true" else (False if ocfg.scrub_sink == "false" else "auto")
        obs_specs[ocfg.name] = ObserverSpec(
            name=ocfg.name,
            unit=ocfg.unit,
            scale_policy=ocfg.scale_policy,
            exposure=ocfg.exposure,
            channel_names=chs,
            scrub_sink=scrub_val,
        )

    if not obs_dict:
        raise HTTPException(status_code=400, detail="Each Observer must have at least one column selected.")

    y_arr: np.ndarray | None = None
    t_names: list[str] | None = None
    if payload.target_columns:
        valid_t = [c for c in payload.target_columns if c in sess.table.arrays]
        if valid_t:
            if len(valid_t) == 1:
                y_arr = sess.table.arrays[valid_t[0]]
            else:
                y_arr = np.hstack(
                    [
                        np.asarray(sess.table.arrays[c], dtype=np.float64).reshape(-1, 1)
                        if sess.table.arrays[c].ndim == 1
                        else np.asarray(sess.table.arrays[c], dtype=np.float64)
                        for c in valid_t
                    ]
                )
            t_names = valid_t

    def _opt(col: str | None) -> np.ndarray | None:
        return sess.table.arrays[col] if (col and col in sess.table.arrays) else None

    deck = ObserverDeck(
        name=payload.study_name,
        observers=obs_dict,
        y=y_arr,
        target_names=t_names,
        sample_ids=_opt(sess.suggested_sample_id),
        holdout_groups=_opt(payload.holdout_groups_column),
        batch_groups=_opt(payload.batch_groups_column),
        env_groups=_opt(payload.env_groups_column),
        baseline_prior=_opt(payload.baseline_prior_column),
        timestamps=_opt(payload.timestamps_column),
        observer_specs=obs_specs,
        channel_names=ch_map,
    )
    spec = StudySpec(
        name=payload.study_name,
        mode=payload.mode,
        observer_specs=obs_specs,
        backend=payload.backend,
        nan_policy=payload.nan_policy,
        k_shared=payload.k_shared,
        allow_joint=payload.allow_joint,
        allow_harmonic=payload.allow_harmonic,
        allow_student_t=payload.allow_student_t,
        student_t_candidate_df=payload.student_t_candidate_df,
        cv_strategy=payload.cv_strategy,
        cv_folds=payload.cv_folds,
        test_fraction=payload.test_fraction,
        enforce_raw_data=payload.enforce_raw_data,
    )
    try:
        report, model = ObserverStudy(spec).fit(deck)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    sess.last_report = report
    sess.last_model = model
    sess.last_deck = deck
    sess.scored_runs.clear()
    return report.to_dict()


def _execute_scoring(
    sess: LabSession,
    obs_new: dict[str, np.ndarray],
    *,
    operation: str,
    target_observer: str | None,
    active_list: list[str] | None,
    solo_glasses: bool,
    sample_ids: np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    source: str = "uploaded",
    source_label: str = "Uploaded dataset",
) -> dict[str, Any]:
    """Shared execution engine for scoring either uploaded files or a built-in unseen held-out cohort."""
    assert sess.last_model is not None
    model = sess.last_model
    recipe = model.recipe
    session_id = sess.session_id
    job_id = uuid.uuid4().hex[:10]

    def _select_preview_indices(n_rows: int, flags: np.ndarray | None, limit: int = 60) -> list[int]:
        if n_rows <= limit:
            return list(range(n_rows))
        if flags is not None:
            flagged = np.flatnonzero(flags).tolist()
            if flagged:
                keep_flagged = flagged[: min(20, len(flagged))]
                flagged_set = set(keep_flagged)
                head = [i for i in range(n_rows) if i not in flagged_set][: limit - len(keep_flagged)]
                return sorted(head + keep_flagged)
        return list(range(limit))

    def _record_run(res_dict: dict[str, Any], *, ood_series: dict[str, Any] | None = None) -> dict[str, Any]:
        entry = dict(res_dict)
        if ood_series is not None:
            entry["ood_series"] = ood_series
        sig = (
            entry.get("source"),
            entry.get("source_label"),
            entry.get("operation"),
            entry.get("target_observer"),
            tuple(entry.get("observers_used") or entry.get("observers_denoised") or []),
            entry.get("mode"),
        )
        sess.scored_runs = [
            r
            for r in sess.scored_runs
            if (
                r.get("source"),
                r.get("source_label"),
                r.get("operation"),
                r.get("target_observer"),
                tuple(r.get("observers_used") or r.get("observers_denoised") or []),
                r.get("mode"),
            )
            != sig
        ]
        sess.scored_runs.append(entry)
        if len(sess.scored_runs) > 8:
            sess.scored_runs = sess.scored_runs[-8:]
        return res_dict

    if operation == "translate":
        if not target_observer:
            raise ValueError("Select a target_observer for translation.")
        tr = model.translate(obs_new, to=target_observer, observed=active_list)
        cols = translation_to_columns(tr, sample_ids=sample_ids)

        evaluation: dict[str, Any] | None = None
        eval_scatter: dict[str, Any] | None = None
        y_dst_true: np.ndarray | None = None
        if tr.target_observer in obs_new and tr.target_observer not in tr.source_observers:
            try:
                proc_dst, _ = model._preprocess_subset({tr.target_observer: obs_new[tr.target_observer]})
                cand = proc_dst.get(tr.target_observer)
                if cand is not None and cand.shape == tr.predicted.shape and not np.isnan(cand).any():
                    y_dst_true = cand
                    m_tr = eval_regression_metrics(y_dst_true, tr.predicted)
                    cov = float(np.mean((y_dst_true >= tr.lower_95) & (y_dst_true <= tr.upper_95)))
                    evaluation = {
                        "kind": "translation",
                        "target_label": f"{tr.target_observer} ({tr.predicted.shape[1]} ch)",
                        **m_tr,
                        "ci95_coverage": round(cov, 4),
                    }
                    for j, ch in enumerate(tr.channel_names):
                        cols[f"actual_{ch}"] = y_dst_true[:, j]
            except Exception:
                y_dst_true = None

        csv_text = write_table_csv(None, cols)
        sess.scored_downloads[job_id] = (f"translated_{tr.target_observer}.csv", "text/csv", csv_text.encode("utf-8"))
        n_rows = int(tr.predicted.shape[0])
        reg_flag = tr.regime_ood > recipe.regime_ood_threshold
        conf_flag = tr.conflict_ood > recipe.conflict_ood_threshold

        if y_dst_true is not None:
            ch0_label = tr.channel_names[0] if tr.channel_names else f"{tr.target_observer}[0]"
            eval_scatter = {
                "kind": "regression",
                "label": ch0_label,
                "sample_id": [str(sample_ids[i]) if sample_ids is not None else str(i + 1) for i in range(n_rows)],
                "actual": [round(float(v), 4) for v in y_dst_true[:, 0]],
                "predicted": [round(float(v), 4) for v in tr.predicted[:, 0]],
                "lower_95": [round(float(v), 4) for v in tr.lower_95[:, 0]],
                "upper_95": [round(float(v), 4) for v in tr.upper_95[:, 0]],
                "regime_flag": [bool(v) for v in reg_flag],
                "conflict_flag": [bool(v) for v in conf_flag],
            }

        preview_rows = []
        for i in _select_preview_indices(n_rows, reg_flag | conf_flag, limit=60):
            row_d: dict[str, Any] = {
                "row": i + 1,
                "sample_id": str(sample_ids[i]) if sample_ids is not None else str(i + 1),
                "target": tr.target_observer,
            }
            if y_dst_true is not None:
                row_d["ch0_actual"] = round(float(y_dst_true[i, 0]), 4)
            row_d["ch0_pred"] = round(float(tr.predicted[i, 0]), 4)
            row_d["ch0_ci95"] = f"[{tr.lower_95[i, 0]:.3f}, {tr.upper_95[i, 0]:.3f}]"
            row_d["regime_ood"] = round(float(tr.regime_ood[i]), 3)
            row_d["conflict_ood"] = round(float(tr.conflict_ood[i]), 3)
            row_d["regime_flag"] = bool(reg_flag[i])
            row_d["conflict_flag"] = bool(conf_flag[i])
            preview_rows.append(row_d)

        return _record_run(
            {
                "job_id": job_id,
                "source": source,
                "source_label": source_label,
                "operation": "translate",
                "n_rows": n_rows,
                "observers_used": tr.source_observers,
                "target_observer": tr.target_observer,
                "extreme_state_alerts": int(np.sum(reg_flag)),
                "observer_disagreement_alerts": int(np.sum(conf_flag)),
                "evaluation": evaluation,
                "eval_scatter": eval_scatter,
                "download_url": f"/api/sessions/{session_id}/download-scored/{job_id}",
                "preview_rows": preview_rows,
            },
            ood_series={
                "regime_ood": [round(float(v), 3) for v in tr.regime_ood[:200]],
                "conflict_ood": [round(float(v), 3) for v in tr.conflict_ood[:200]],
                "regime_threshold": recipe.regime_ood_threshold,
                "conflict_threshold": recipe.conflict_ood_threshold,
            },
        )

    if operation == "denoise":
        den = model.denoise(obs_new, solo=solo_glasses)
        buf = io.BytesIO()
        np.savez_compressed(buf, **den)
        sess.scored_downloads[job_id] = ("denoised_observers.npz", "application/octet-stream", buf.getvalue())
        first_k = next(iter(den.keys()))
        n_rows = int(den[first_k].shape[0])
        preview_rows = [
            {
                "row": i + 1,
                "sample_id": str(sample_ids[i]) if sample_ids is not None else str(i + 1),
                "observer": first_k,
                "raw_ch0": round(float(obs_new[first_k][i, 0]), 4) if first_k in obs_new else None,
                "denoised_ch0": round(float(den[first_k][i, 0]), 4),
            }
            for i in range(min(50, n_rows))
        ]
        return _record_run(
            {
                "job_id": job_id,
                "source": source,
                "source_label": source_label,
                "operation": "denoise",
                "n_rows": n_rows,
                "observers_denoised": list(den.keys()),
                "mode": "solo_glasses" if solo_glasses else "full_consensus",
                "download_url": f"/api/sessions/{session_id}/download-scored/{job_id}",
                "preview_rows": preview_rows,
            }
        )

    # Default: predict (with 95% CI, latents, 2-axis OOD alerts, and optional ground-truth evaluation)
    pred = model.predict(obs_new, observed=active_list)
    lat = model.infer_latent(obs_new, observed=active_list)["latent"]
    cols = prediction_to_columns(pred, recipe, sample_ids=sample_ids, latent=lat)
    n_rows = int(pred.mean.shape[0])

    evaluation = None
    eval_scatter = None
    y2_eval: np.ndarray | None = None
    if y_true is not None:
        yt = np.asarray(y_true)
        if yt.shape[0] == n_rows:
            if recipe.resolved_task == "regression" and np.issubdtype(yt.dtype, np.number):
                y2 = yt.astype(np.float64)[:, None] if yt.ndim == 1 else yt.astype(np.float64)
                if y2.shape == pred.mean.shape and np.isfinite(y2).all():
                    y2_eval = y2
                    m_reg = eval_regression_metrics(y2, pred.mean)
                    cov = float(np.mean(np.all((y2 >= pred.lower_95) & (y2 <= pred.upper_95), axis=1)))
                    t_names = recipe.target_names or [f"target_{j}" for j in range(y2.shape[1])]
                    for j, tn in enumerate(t_names[: y2.shape[1]]):
                        cols[f"actual_{tn}"] = y2[:, j]
                    evaluation = {
                        "kind": "regression",
                        "target_label": ", ".join(t_names[:3]) + (f" (+{len(t_names) - 3})" if len(t_names) > 3 else ""),
                        **m_reg,
                        "ci95_coverage": round(cov, 4),
                    }
                    eval_scatter = {
                        "kind": "regression",
                        "label": t_names[0],
                        "sample_id": [str(sample_ids[i]) if sample_ids is not None else str(i + 1) for i in range(n_rows)],
                        "actual": [round(float(v), 4) for v in y2[:, 0]],
                        "predicted": [round(float(v), 4) for v in pred.mean[:, 0]],
                        "lower_95": [round(float(v), 4) for v in pred.lower_95[:, 0]],
                        "upper_95": [round(float(v), 4) for v in pred.upper_95[:, 0]],
                        "regime_flag": [bool(v) for v in pred.regime_flag],
                        "conflict_flag": [bool(v) for v in pred.conflict_flag],
                    }
            elif recipe.resolved_task == "classification":
                cm = eval_classification_metrics(yt.ravel(), pred.mean.ravel())
                cols["actual_class"] = yt.ravel()
                evaluation = {
                    "kind": "classification",
                    "target_label": (recipe.target_names or ["class"])[0],
                    "accuracy": cm["accuracy"],
                    "macro_f1": cm["macro_f1"],
                }

    csv_text = write_table_csv(None, cols)
    sess.scored_downloads[job_id] = ("observer_predictions.csv", "text/csv", csv_text.encode("utf-8"))
    preview_rows = []
    for i in _select_preview_indices(n_rows, pred.regime_flag | pred.conflict_flag, limit=60):
        v0 = pred.mean[i, 0]
        pv: Any = round(float(v0), 4) if np.issubdtype(np.asarray(v0).dtype, np.number) else str(v0)
        row_d = {
            "row": i + 1,
            "sample_id": str(sample_ids[i]) if sample_ids is not None else str(i + 1),
        }
        if y2_eval is not None:
            row_d["actual"] = round(float(y2_eval[i, 0]), 4)
        elif y_true is not None and recipe.resolved_task == "classification" and len(y_true) == n_rows:
            row_d["actual"] = str(np.asarray(y_true).ravel()[i])
        row_d["pred"] = pv
        row_d["lower_95"] = round(float(pred.lower_95[i, 0]), 4) if recipe.resolved_task != "classification" else None
        row_d["upper_95"] = round(float(pred.upper_95[i, 0]), 4) if recipe.resolved_task != "classification" else None
        row_d["regime_ood"] = round(float(pred.regime_ood[i]), 3)
        row_d["conflict_ood"] = round(float(pred.conflict_ood[i]), 3)
        row_d["regime_flag"] = bool(pred.regime_flag[i])
        row_d["conflict_flag"] = bool(pred.conflict_flag[i])
        preview_rows.append(row_d)

    return _record_run(
        {
            "job_id": job_id,
            "source": source,
            "source_label": source_label,
            "operation": "predict",
            "n_rows": n_rows,
            "observers_used": active_list or list(obs_new.keys()),
            "extreme_state_alerts": int(np.sum(pred.regime_flag)),
            "observer_disagreement_alerts": int(np.sum(pred.conflict_flag)),
            "evaluation": evaluation,
            "eval_scatter": eval_scatter,
            "download_url": f"/api/sessions/{session_id}/download-scored/{job_id}",
            "preview_rows": preview_rows,
        },
        ood_series={
            "regime_ood": [round(float(v), 3) for v in pred.regime_ood[:200]],
            "conflict_ood": [round(float(v), 3) for v in pred.conflict_ood[:200]],
            "regime_threshold": recipe.regime_ood_threshold,
            "conflict_threshold": recipe.conflict_ood_threshold,
        },
    )


@router.post("/score-new")
async def score_new_data(
    session_id: str = Form(...),
    operation: str = Form("predict"),
    target_observer: str | None = Form(None),
    active_observers: str | None = Form(None),
    solo_glasses: bool = Form(True),
    join_mode: str = Form("auto"),
    join_on: str | None = Form(None),
    time_col: str | None = Form(None),
    tolerance_sec: float = Form(1.0),
    files: list[UploadFile] = File(...),
) -> dict[str, Any]:
    """Run a calibrated ObserverModel on brand-new unlabeled scientist data files (predict / translate / denoise)."""
    try:
        sess = GLOBAL_LAB_STORE.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if sess.last_model is None or sess.last_report is None:
        raise HTTPException(status_code=400, detail="Run Calibration & Audit first before scoring new data.")

    uploads = []
    for uf in files:
        content = await uf.read()
        if len(content) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"File {uf.filename!r} exceeds 128 MB limit.")
        uploads.append((uf.filename or "new_data.csv", content))

    try:
        if len(uploads) == 1:
            tbl = load_bytes(uploads[0][0], uploads[0][1])
        else:
            tmap = {Path(fn).stem: load_bytes(fn, raw) for fn, raw in uploads}
            if join_mode == "id" and join_on:
                tbl, _ = align_tables_by_id(tmap, join_on=join_on)
            elif join_mode == "asof" and time_col:
                tbl, _ = align_tables_by_timestamp(tmap, time_col=time_col, tolerance_sec=tolerance_sec)
            else:
                tbl, _ = align_tables_by_row(tmap)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse new data: {exc}") from exc

    recipe = sess.last_model.recipe
    obs_new: dict[str, np.ndarray] = {}
    for nm in recipe.observer_order:
        ch = recipe.channel_names.get(nm, [])
        if nm in tbl.arrays:
            a = np.asarray(tbl.arrays[nm], dtype=np.float64)
            obs_new[nm] = a[:, None] if a.ndim == 1 else a
        elif ch and all(c in tbl.arrays for c in ch):
            obs_new[nm] = np.hstack([np.asarray(tbl.arrays[c], dtype=np.float64).reshape(-1, 1) for c in ch])
        elif nm in recipe.merged_cliques:
            for member in recipe.merged_cliques[nm]:
                if member in tbl.arrays:
                    a = np.asarray(tbl.arrays[member], dtype=np.float64)
                    obs_new[member] = a[:, None] if a.ndim == 1 else a

    if not obs_new:
        raise HTTPException(
            status_code=400,
            detail=f"No matching observer columns found in uploaded file(s). Expected observers/channels from {recipe.observer_order}.",
        )

    # Optionally detect ground-truth target columns in uploaded test file for verification metrics
    y_true: np.ndarray | None = None
    if recipe.target_names and all(t in tbl.arrays for t in recipe.target_names):
        if len(recipe.target_names) == 1:
            y_true = np.asarray(tbl.arrays[recipe.target_names[0]])
        else:
            y_true = np.hstack([np.asarray(tbl.arrays[t], dtype=np.float64).reshape(-1, 1) for t in recipe.target_names])

    active_list = [x.strip() for x in active_observers.split(",") if x.strip()] if active_observers else None
    sample_ids = tbl.arrays.get("sample_id")
    src_label = ", ".join(fn for fn, _ in uploads)

    try:
        return _execute_scoring(
            sess,
            obs_new,
            operation=operation,
            target_observer=target_observer,
            active_list=active_list,
            solo_glasses=solo_glasses,
            sample_ids=sample_ids,
            y_true=y_true,
            source="uploaded",
            source_label=src_label,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/score-holdout")
def score_builtin_holdout(payload: ScoreHoldoutPayload) -> dict[str, Any]:
    """Run a calibrated ObserverModel on the session's built-in unseen held-out cohort (e.g. OpenProblems.bio)."""
    try:
        sess = GLOBAL_LAB_STORE.get(payload.session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if sess.last_model is None or sess.last_report is None:
        raise HTTPException(status_code=400, detail="Run Calibration & Audit first before scoring held-out data.")
    if sess.holdout_deck is None:
        raise HTTPException(status_code=400, detail="This session does not include a built-in held-out cohort; upload a file instead.")

    ho = sess.holdout_deck
    active_list = [x.strip() for x in (payload.active_observers or []) if x.strip()] or None
    try:
        return _execute_scoring(
            sess,
            ho.observers,
            operation=payload.operation,
            target_observer=payload.target_observer,
            active_list=active_list,
            solo_glasses=payload.solo_glasses,
            sample_ids=np.asarray(ho.sample_ids) if ho.sample_ids is not None else None,
            y_true=np.asarray(ho.y) if ho.y is not None else None,
            source="built_in_holdout",
            source_label=f"Built-in unseen held-out cohort ({ho.name})",
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/sessions/{session_id}/holdout.csv")
def download_builtin_holdout_csv(session_id: str) -> Response:
    """Download the raw unseen held-out cohort as a clean CSV (for inspection, re-upload, or CLI scoring)."""
    try:
        sess = GLOBAL_LAB_STORE.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if sess.holdout_deck is None:
        raise HTTPException(status_code=404, detail="No built-in held-out cohort available for this session.")

    ho = sess.holdout_deck
    cols: dict[str, Any] = {}
    if ho.sample_ids is not None:
        cols["sample_id"] = np.asarray(ho.sample_ids).ravel()
    if ho.batch_groups is not None:
        cols["batch_id"] = np.asarray(ho.batch_groups).ravel()
    if ho.env_groups is not None:
        cols["condition_id"] = np.asarray(ho.env_groups).ravel()
    for oname, oarr in ho.observers.items():
        mat = np.asarray(oarr, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[:, None]
        chs = ho.channel_names.get(oname) or [f"{oname}_{j}" for j in range(mat.shape[1])]
        for j, ch in enumerate(chs):
            cols[ch] = mat[:, j]
    if ho.y is not None:
        y_arr = np.asarray(ho.y)
        if y_arr.ndim == 2:
            tnames = ho.target_names or [f"target_{j}" for j in range(y_arr.shape[1])]
            for j, tn in enumerate(tnames):
                cols[tn] = y_arr[:, j]
        else:
            tn = (ho.target_names or ["target_y"])[0]
            cols[tn] = y_arr.ravel()

    csv_text = write_table_csv(None, cols)
    return Response(
        content=csv_text.encode("utf-8"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{ho.name}.csv"'},
    )


@router.get("/sessions/{session_id}/download-scored/{job_id}")
def download_scored(session_id: str, job_id: str) -> Response:
    try:
        sess = GLOBAL_LAB_STORE.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if job_id not in sess.scored_downloads:
        raise HTTPException(status_code=404, detail="Scored job not found.")
    fname, mtype, payload = sess.scored_downloads[job_id]
    return Response(content=payload, media_type=mtype, headers={"Content-Disposition": f'attachment; filename="{fname}"'})


@router.post("/simulate")
def simulate_faults(payload: FaultSimulatePayload) -> dict[str, Any]:
    try:
        sess = GLOBAL_LAB_STORE.get(payload.session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if sess.last_model is None or sess.last_report is None or sess.last_deck is None:
        raise HTTPException(status_code=400, detail="Run Calibration & Audit first before opening Fault Simulator.")

    model = sess.last_model
    recipe = sess.last_report.recipe
    deck = sess.last_deck
    raw_obs = {k: np.asarray(v, dtype=np.float64).copy() for k, v in deck.observers.items()}
    n_tot = next(iter(raw_obs.values())).shape[0]
    ev_n = min(payload.max_points, n_tot)
    idx = np.linspace(0, n_tot - 1, ev_n, dtype=int)
    sub_o = {k: v[idx].copy() for k, v in raw_obs.items()}

    if abs(payload.regime_shift_sigma) > 1e-9:
        for k, arr in sub_o.items():
            sd = np.where(np.isfinite(np.nanstd(raw_obs[k], axis=0, keepdims=True)), np.nanstd(raw_obs[k], axis=0, keepdims=True) + 1e-8, 1.0)
            sub_o[k] = arr + payload.regime_shift_sigma * sd

    if payload.glitch_observer and payload.glitch_observer in sub_o and abs(payload.glitch_sigma) > 1e-9:
        go = payload.glitch_observer
        sd = np.where(np.isfinite(np.nanstd(raw_obs[go], axis=0, keepdims=True)), np.nanstd(raw_obs[go], axis=0, keepdims=True) + 1e-8, 1.0)
        rng = np.random.default_rng(123)
        sub_o[go] = sub_o[go] + payload.glitch_sigma * sd * rng.choice([-1.0, 1.0], size=sub_o[go].shape)

    bp_sub = np.asarray(deck.baseline_prior)[idx] if deck.baseline_prior is not None else None
    bg_sub = np.asarray(deck.batch_groups)[idx] if (recipe.use_batch_groups and deck.batch_groups is not None) else None
    try:
        res = model.predict(sub_o, observed=payload.active_observers, batch_groups=bg_sub, baseline_prior=bp_sub)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    y_sub = np.asarray(deck.y)[idx] if deck.y is not None else None
    summary: dict[str, Any] = {
        "n_evaluated": int(ev_n),
        "mean_regime_ood": round(float(np.mean(res.regime_ood)), 3),
        "max_regime_ood": round(float(np.max(res.regime_ood)), 3),
        "regime_alert_fraction": round(float(np.mean(res.regime_flag)), 4),
        "regime_threshold": recipe.regime_ood_threshold,
        "mean_conflict_ood": round(float(np.mean(res.conflict_ood)), 3),
        "max_conflict_ood": round(float(np.max(res.conflict_ood)), 3),
        "conflict_alert_fraction": round(float(np.mean(res.conflict_flag)), 4),
        "conflict_threshold": recipe.conflict_ood_threshold,
    }
    if recipe.resolved_task == "regression" and y_sub is not None and abs(payload.regime_shift_sigma) < 1e-9:
        y2 = y_sub[:, None] if y_sub.ndim == 1 else y_sub
        summary["rmse"] = round(float(np.sqrt(np.mean((y2 - res.mean) ** 2))), 4)
        summary["ci95_coverage"] = round(float(np.mean(np.all((y2 >= res.lower_95) & (y2 <= res.upper_95), axis=1))), 4)

    series = []
    for i in range(ev_n):
        pv0 = res.mean[i, 0]
        pv: Any = round(float(pv0), 4) if np.issubdtype(np.asarray(pv0).dtype, np.number) else str(pv0)
        act: Any = None
        if y_sub is not None:
            av = y_sub[i, 0] if y_sub.ndim == 2 else y_sub[i]
            act = round(float(av), 4) if np.issubdtype(np.asarray(av).dtype, np.number) else str(av)
        series.append(
            {
                "row": int(idx[i]),
                "actual": act,
                "pred": pv,
                "lower_95": round(float(res.lower_95[i, 0]), 4) if recipe.resolved_task != "classification" else None,
                "upper_95": round(float(res.upper_95[i, 0]), 4) if recipe.resolved_task != "classification" else None,
                "regime_ood": round(float(res.regime_ood[i]), 3),
                "conflict_ood": round(float(res.conflict_ood[i]), 3),
                "regime_flag": bool(res.regime_flag[i]),
                "conflict_flag": bool(res.conflict_flag[i]),
            }
        )
    return {"summary": summary, "series": series}


@router.post("/intervene")
def run_intervention(payload: InterveneRequestPayload) -> dict[str, Any]:
    try:
        sess = GLOBAL_LAB_STORE.get(payload.session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if sess.last_model is None:
        raise HTTPException(status_code=400, detail="Run Calibration & Audit first.")
    try:
        do_res = sess.last_model.intervene(payload.interventions, do=True)
        obs_res = sess.last_model.intervene(payload.interventions, do=False)
        return {"do": do_res, "conditional": obs_res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/forecast")
def run_forecast(payload: ForecastRequestPayload) -> dict[str, Any]:
    try:
        sess = GLOBAL_LAB_STORE.get(payload.session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if sess.last_model is None or sess.last_deck is None:
        raise HTTPException(status_code=400, detail="Run Calibration & Audit first.")
    try:
        return sess.last_model.forecast(
            sess.last_deck.observers,
            horizon=max(1, min(200, int(payload.horizon))),
            time=sess.last_deck.timestamps,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/export")
def export_artifacts(payload: ExportRequestPayload) -> dict[str, Any]:
    try:
        sess = GLOBAL_LAB_STORE.get(payload.session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if sess.last_report is None or sess.last_model is None:
        raise HTTPException(status_code=400, detail="Run Calibration & Audit first before exporting.")

    if payload.output_dir:
        export_root = Path(
            os.environ.get("OBSERVER_LAB_EXPORT_ROOT") or Path(tempfile.gettempdir()) / "observer_lab_exports"
        ).resolve()
        export_root.mkdir(parents=True, exist_ok=True)
        raw_out = Path(payload.output_dir)
        out_path = (export_root / raw_out.name if raw_out.is_absolute() else (export_root / raw_out)).resolve()
        if not out_path.is_relative_to(export_root):
            raise HTTPException(status_code=400, detail=f"output_dir must reside within {export_root}.")
        manifest = export_study_bundle(
            out_path,
            sess.last_report,
            sess.last_model,
            deck=sess.last_deck,
            deployment_runs=sess.scored_runs,
            scored_artifacts=sess.scored_downloads,
        )
        return manifest.to_dict()

    with tempfile.TemporaryDirectory() as td:
        manifest = export_study_bundle(
            td,
            sess.last_report,
            sess.last_model,
            deck=sess.last_deck,
            deployment_runs=sess.scored_runs,
            scored_artifacts=sess.scored_downloads,
        )
        manifest.output_dir = "(preview only — download .zip or save to folder)"
        return manifest.to_dict()


@router.get("/sessions/{session_id}/report.typ")
def get_typst_report(session_id: str) -> Response:
    try:
        sess = GLOBAL_LAB_STORE.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if sess.last_report is None:
        raise HTTPException(status_code=400, detail="Run Calibration & Audit first.")
    figs = render_typst_figures(sess.last_report, deployment_runs=sess.scored_runs)
    typ_text = render_typst_report(
        sess.last_report, available_figures=list(figs.keys()), deployment_runs=sess.scored_runs
    )
    return Response(
        content=typ_text.encode("utf-8"),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{sess.last_report.study_name}_report.typ"'},
    )


@router.get("/sessions/{session_id}/bundle.zip")
def download_bundle_zip(session_id: str) -> Response:
    try:
        sess = GLOBAL_LAB_STORE.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if sess.last_report is None or sess.last_model is None:
        raise HTTPException(status_code=400, detail="Run Calibration & Audit first.")

    with tempfile.TemporaryDirectory() as td:
        export_study_bundle(
            td,
            sess.last_report,
            sess.last_model,
            deck=sess.last_deck,
            deployment_runs=sess.scored_runs,
            scored_artifacts=sess.scored_downloads,
        )
        buf = io.BytesIO()
        base = Path(td)
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=str(p.relative_to(base)))
        fname = f"{sess.last_report.study_name}_observer_bundle.zip"
        return Response(
            content=buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
