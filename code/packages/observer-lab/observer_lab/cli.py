"""First-class scientific CLI for `observer-lab` (`observer`).

Supports arbitrary local files (single or multi-file with ID / `asof` timestamp alignment):
  - `observer doctor`
  - `observer presets`
  - `observer inspect <files...>`
  - `observer init <files...> --out study.toml`
  - `observer audit <files...> --mode ... --out <dir>`
  - `observer audit-preset <preset_id> [--eval-holdout] --out <dir>`
  - `observer explain <study_dir> [--target ...] [--class-label ...] [--top 20]`
  - `observer predict <study_dir> <new_files...> --out preds.csv`
  - `observer translate <study_dir> <new_files...> --to <observer> --out translated.csv`
  - `observer denoise <study_dir> <new_files...> --out denoised.npz`
  - `observer report <study_dir>`
  - `observer ui --port 8770`
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .backend import probe_environment
from .checks.evaluation import eval_classification_metrics, eval_regression_metrics
from .engine import ObserverStudy
from .io import (
    align_tables_by_id,
    align_tables_by_row,
    align_tables_by_timestamp,
    build_deck_from_table,
    load_file,
    profile_table,
)
from .presets import default_spec_for_preset, list_presets, load_preset
from .report import (
    export_study_bundle,
    load_model_from_bundle,
    prediction_to_columns,
    render_typst_figures,
    render_typst_report,
    translation_to_columns,
    write_table_csv,
)
from .spec import ObserverReport, ObserverSpec, StudyConfig, StudySpec


def _load_cli_table(files: list[str], *, join_on: str | None, time_col: str | None, tolerance: float) -> Any:
    if len(files) == 1:
        return load_file(files[0])
    tables = {Path(f).stem: load_file(f) for f in files}
    if join_on:
        merged, rep = align_tables_by_id(tables, join_on=join_on, how="inner")
        print(f"Aligned {rep.n_input_files} files on ID '{join_on}' -> {rep.n_aligned_rows} rows (dropped: {rep.dropped_rows})")
        return merged
    if time_col:
        merged, rep = align_tables_by_timestamp(tables, time_col=time_col, tolerance_sec=tolerance)
        print(
            f"Aligned {rep.n_input_files} files on timestamp '{time_col}' (±{tolerance}s) -> "
            f"{rep.n_aligned_rows} rows (median offset={rep.median_time_offset_sec}s)"
        )
        return merged
    merged, _ = align_tables_by_row(tables)
    return merged


def _parse_observer_flags(flags: list[str] | None) -> dict[str, list[str]] | None:
    if not flags:
        return None
    out: dict[str, list[str]] = {}
    for item in flags:
        if ":" not in item:
            raise ValueError(f"Expected --observer 'Name:col1,col2' (or glob like 'NIR:nir_*'), got {item!r}")
        nm, cols_str = item.split(":", 1)
        cols = [c.strip() for c in cols_str.split(",") if c.strip()]
        if not cols:
            raise ValueError(f"Observer {nm!r} has empty column pattern.")
        out[nm.strip()] = cols
    return out


def _print_report_summary(report: ObserverReport) -> None:
    r = report.recipe
    print(f"Study: {r.study_name} | Mode: {r.mode} ({r.resolved_task}) | Status: {report.overall_status}")
    print(f"  Observers (M_eff={r.m_eff}, K={r.k_shared}): {', '.join(r.observer_order)}")
    print(f"  Engine: {r.engine_used} ({r.backend.upper()}) | Readout: {r.readout} | Student-t df: {r.student_t_df}")
    print("\nValidity Checks (V00-V13):")
    for c in report.checks:
        print(f"  [{c.status.upper():10s}] {c.check_id:26s} {c.summary}")
        if c.action_taken:
            print(f"               ↳ Auto-rescue : {c.action_taken}")
        if c.recommendation and c.status in ("warn", "fail", "auto_fixed"):
            print(f"               ↳ How to fix  : {c.recommendation}")
    if report.observer_snr:
        print("\nObserver Signal vs. Private Noise:")
        for nm, info in report.observer_snr.items():
            gg = report.solo_glasses_gain.get(nm, {})
            cut = f" | Solo Glasses error cut: {gg['solo_error_reduction_pct']:.1f}%" if "solo_error_reduction_pct" in gg else ""
            print(f"  - {nm:20s}: shared={100*info['common_share']:5.1f}%  mean_SNR={info['mean_snr']:6.2f}{cut}")
    if report.baseline_comparison:
        print("\nHeld-Out Benchmarks:")
        for mname, metrics in report.baseline_comparison.items():
            mstr = ", ".join(f"{k}={v}" for k, v in metrics.items())
            print(f"  - {mname:30s}: {mstr}")
    if report.cv_summary:
        print(f"\nCross-Validation ({report.cv_summary['strategy']}, {report.cv_summary['n_folds']} folds):")
        for k, v in report.cv_summary["aggregate"].items():
            print(f"  - {k:24s}: {v['mean']:.4f} ± {v['std']:.4f}")
    if report.geometry_summary and report.geometry_summary.get("available"):
        print(f"\nLatent Geometry: {report.geometry_summary['verdict']}")


def cmd_doctor() -> int:
    caps = probe_environment()
    print("Observer Lab — Environment Doctor")
    print(f"  Core multiobserver       : {'OK' if caps.cpu_available else 'MISSING'}")
    print(f"  MinimalCore dense        : {'OK' if caps.minimal_core_available else 'MISSING'}")
    print(f"  Helices / shell geometry : {'OK' if caps.helices_available else 'MISSING'}")
    print(f"  Harmonic H4 module       : {'OK' if caps.harmonic_available else 'NOT INSTALLED'}")
    print(f"  PyTorch CUDA backend     : {'OK' if caps.cuda_pkg_available else 'NOT INSTALLED'}")
    print(f"  CUDA GPU                 : {caps.cuda_device_name or 'None (CPU mode)'}")
    print("  Scientific File Readers:")
    for fmt, ok in caps.format_readers.items():
        print(f"    • {fmt:16s}: {'OK' if ok else 'optional (not installed)'}")
    return 0


def cmd_presets() -> int:
    for item in list_presets():
        print(f"- {item['dataset_id']:30s} [{item['default_mode']:10s}] {item['title']}")
        print(f"    {item['domain']} · {item['highlight_badge']}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    tbl = _load_cli_table(args.files, join_on=args.join_on, time_col=args.time_col, tolerance=args.tolerance)
    prof = profile_table(tbl)
    print(f"Source: {prof['source_name']} ({prof['n_rows']} rows, {prof['n_columns']} columns)")
    print(f"Suggested mode: {prof['default_mode']}")
    print("Suggested roles:", json.dumps({k: v for k, v in prof["suggested_roles"].items() if v}, indent=2))
    print("\nSuggested Observers:")
    for ob in prof["suggested_observers"]:
        print(f"  - {ob['name']:20s} ({len(ob['columns'])} cols, unit={ob['unit']}): {ob['columns'][:6]}")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    from .convenience import scaffold_config

    t_cols: str | list[str] | None = None
    if args.target:
        parts = [c.strip() for c in args.target.split(",") if c.strip()]
        t_cols = parts[0] if len(parts) == 1 else parts
    toml_text = scaffold_config(
        list(args.files),
        out_path=args.out,
        name=args.name,
        mode=args.mode,
        target=t_cols,
        holdout_col=args.holdout_col,
        batch_col=args.batch_col,
        env_col=args.env_col,
        timestamp_col=args.timestamp_col,
        join_on=args.join_on,
        time_col=args.time_col,
        tolerance_sec=args.tolerance,
    )
    if args.out:
        print(f"Wrote ready-to-run StudyConfig -> {args.out}")
        print(f"Next: observer audit --config {args.out} --out ./study_bundle")
    else:
        print(toml_text, end="")
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    model = load_model_from_bundle(args.study_dir)
    tgt: str | int | None = args.target
    if isinstance(tgt, str) and tgt.isdigit():
        tgt = int(tgt)
    exp = model.explain(
        target=tgt,
        class_label=args.class_label,
        contrast_from=args.contrast_from,
        top_k=args.top,
    )
    if args.json:
        print(json.dumps(exp, indent=2))
        return 0
    print(f"Study: {exp['study_name']} | Task: {exp['task']} | Contrast: {exp['contrast']} (K={exp['k_shared']})")
    print(f"\nTop {len(exp['top_channels'])} Native-Unit Driving Channels:")
    for i, row in enumerate(exp["top_channels"], start=1):
        print(
            f"  {i:2d}. [{row['observer']}] {row['channel']:28s} "
            f"shift={row['native_shift']:+9.4f}  z_eff={row['standardized_effect']:+7.3f}  "
            f"shared={100.0 * row['common_share']:5.1f}%  SNR={row['snr']:6.2f}"
        )
    return 0


def _parse_unit_flags(flags: list[str] | None) -> dict[str, str]:
    if not flags:
        return {}
    out: dict[str, str] = {}
    for item in flags:
        if ":" not in item:
            raise ValueError(f"Expected --unit 'ObserverName:unit' (e.g. 'Compass:deg' or 'Clock:periodic:24'), got {item!r}")
        nm, unit_str = item.split(":", 1)
        out[nm.strip()] = unit_str.strip()
    return out


def _evaluate_preset_holdout(preset: Any, model: Any) -> tuple[list[dict[str, Any]], dict[str, tuple[str, str, bytes]]]:
    """Run built-in unseen held-out evaluation for CLI `audit-preset --eval-holdout`."""
    ho = preset.holdout_deck
    if ho is None:
        return [], {}
    recipe = model.recipe
    sids = np.asarray(ho.sample_ids) if ho.sample_ids is not None else None
    job_id = "cli_holdout"

    if preset.default_mode == "translate" and len(recipe.observer_order) >= 2:
        order = recipe.observer_order
        target = order[order.index("B_cells")] if "B_cells" in order else order[-1]
        tr = model.translate(ho.observers, to=target)
        y_dst, _ = model._preprocess_subset({target: ho.observers[target]})
        y_true = y_dst[target]
        m_tr = eval_regression_metrics(y_true, tr.predicted)
        cov = float(np.mean((y_true >= tr.lower_95) & (y_true <= tr.upper_95)))
        reg_flag = tr.regime_ood > recipe.regime_ood_threshold
        conf_flag = tr.conflict_ood > recipe.conflict_ood_threshold
        cols = translation_to_columns(tr, sample_ids=sids)
        for j, ch in enumerate(tr.channel_names):
            cols[f"actual_{ch}"] = y_true[:, j]
        csv_bytes = write_table_csv(None, cols).encode("utf-8")
        run = {
            "job_id": job_id,
            "source": "built_in_holdout",
            "source_label": f"Built-in unseen held-out cohort ({ho.name})",
            "operation": "translate",
            "n_rows": int(tr.predicted.shape[0]),
            "observers_used": tr.source_observers,
            "target_observer": target,
            "extreme_state_alerts": int(np.sum(reg_flag)),
            "observer_disagreement_alerts": int(np.sum(conf_flag)),
            "evaluation": {"kind": "translation", "target_label": f"{target} ({tr.predicted.shape[1]} ch)", **m_tr, "ci95_coverage": round(cov, 4)},
            "eval_scatter": {
                "kind": "regression",
                "label": tr.channel_names[0],
                "sample_id": [str(sids[i]) if sids is not None else str(i + 1) for i in range(tr.predicted.shape[0])],
                "actual": [round(float(v), 4) for v in y_true[:, 0]],
                "predicted": [round(float(v), 4) for v in tr.predicted[:, 0]],
                "regime_flag": [bool(v) for v in reg_flag],
                "conflict_flag": [bool(v) for v in conf_flag],
            },
            "preview_rows": [
                {
                    "row": i + 1,
                    "sample_id": str(sids[i]) if sids is not None else str(i + 1),
                    "ch0_actual": round(float(y_true[i, 0]), 4),
                    "ch0_pred": round(float(tr.predicted[i, 0]), 4),
                    "ch0_ci95": f"[{tr.lower_95[i, 0]:.3f}, {tr.upper_95[i, 0]:.3f}]",
                    "regime_ood": round(float(tr.regime_ood[i]), 3),
                    "conflict_ood": round(float(tr.conflict_ood[i]), 3),
                    "regime_flag": bool(reg_flag[i]),
                    "conflict_flag": bool(conf_flag[i]),
                }
                for i in range(tr.predicted.shape[0])
            ],
        }
        return [run], {job_id: (f"translated_{target}.csv", "text/csv", csv_bytes)}

    pred = model.predict(ho.observers)
    lat = model.infer_latent(ho.observers)["latent"]
    cols = prediction_to_columns(pred, recipe, sample_ids=sids, latent=lat)
    evaluation: dict[str, Any] | None = None
    eval_scatter: dict[str, Any] | None = None
    y2: np.ndarray | None = None
    if ho.y is not None and recipe.resolved_task == "regression":
        yt = np.asarray(ho.y, dtype=np.float64)
        y2 = yt[:, None] if yt.ndim == 1 else yt
        m_reg = eval_regression_metrics(y2, pred.mean)
        cov = float(np.mean(np.all((y2 >= pred.lower_95) & (y2 <= pred.upper_95), axis=1)))
        tnames = recipe.target_names or [f"y_{j}" for j in range(y2.shape[1])]
        for j, tn in enumerate(tnames[: y2.shape[1]]):
            cols[f"actual_{tn}"] = y2[:, j]
        evaluation = {"kind": "regression", "target_label": ", ".join(tnames[:3]), **m_reg, "ci95_coverage": round(cov, 4)}
        eval_scatter = {
            "kind": "regression",
            "label": tnames[0],
            "sample_id": [str(sids[i]) if sids is not None else str(i + 1) for i in range(pred.mean.shape[0])],
            "actual": [round(float(v), 4) for v in y2[:, 0]],
            "predicted": [round(float(v), 4) for v in pred.mean[:, 0]],
            "regime_flag": [bool(v) for v in pred.regime_flag],
            "conflict_flag": [bool(v) for v in pred.conflict_flag],
        }
    elif ho.y is not None and recipe.resolved_task == "classification":
        cm = eval_classification_metrics(np.asarray(ho.y).ravel(), pred.mean.ravel())
        evaluation = {"kind": "classification", "accuracy": cm["accuracy"], "macro_f1": cm["macro_f1"]}
    csv_bytes = write_table_csv(None, cols).encode("utf-8")
    run = {
        "job_id": job_id,
        "source": "built_in_holdout",
        "source_label": f"Built-in unseen held-out cohort ({ho.name})",
        "operation": "predict",
        "n_rows": int(pred.mean.shape[0]),
        "observers_used": list(ho.observers.keys()),
        "extreme_state_alerts": int(np.sum(pred.regime_flag)),
        "observer_disagreement_alerts": int(np.sum(pred.conflict_flag)),
        "evaluation": evaluation,
        "eval_scatter": eval_scatter,
        "preview_rows": [
            {
                "row": i + 1,
                "sample_id": str(sids[i]) if sids is not None else str(i + 1),
                **({"actual": round(float(y2[i, 0]), 4)} if y2 is not None else {}),
                "pred": round(float(pred.mean[i, 0]), 4),
                "lower_95": round(float(pred.lower_95[i, 0]), 4),
                "upper_95": round(float(pred.upper_95[i, 0]), 4),
                "regime_ood": round(float(pred.regime_ood[i]), 3),
                "conflict_ood": round(float(pred.conflict_ood[i]), 3),
                "regime_flag": bool(pred.regime_flag[i]),
                "conflict_flag": bool(pred.conflict_flag[i]),
            }
            for i in range(pred.mean.shape[0])
        ],
    }
    return [run], {job_id: ("observer_predictions.csv", "text/csv", csv_bytes)}


def cmd_audit(args: argparse.Namespace) -> int:
    from dataclasses import replace

    cfg_path = getattr(args, "config", None)
    raw_files = list(args.files) if args.files else []
    if cfg_path is None and len(raw_files) == 1 and str(raw_files[0]).lower().endswith((".toml", ".json")):
        cfg_path = raw_files[0]
        raw_files = []
    cfg: StudyConfig | None = StudyConfig.load(cfg_path) if cfg_path else None
    files = raw_files if raw_files else (cfg.files if cfg else [])
    if not files:
        raise ValueError("Provide at least one dataset file or set `files = [...]` in `--config`.")
    join_on = args.join_on or (cfg.join_on if cfg else None)
    time_col = args.time_col or (cfg.time_col if cfg else None)
    tol = args.tolerance if args.tolerance != 1.0 else (cfg.tolerance_sec if cfg else 1.0)
    tbl = _load_cli_table(files, join_on=join_on, time_col=time_col, tolerance=tol)
    obs_map = _parse_observer_flags(args.observer) or (cfg.observers if cfg else None)
    roles = cfg.roles if cfg else {}
    target_cols = (
        [c.strip() for c in args.target.split(",") if c.strip()]
        if args.target
        else (roles.get("target") or roles.get("y"))
    )
    deck = build_deck_from_table(
        tbl,
        observer_columns=obs_map,
        observer_units=(cfg.units if cfg else None),
        field_types=(cfg.field_types if cfg else None),
        target_cols=target_cols,
        holdout_col=args.holdout_col or (str(roles["holdout_groups"]) if "holdout_groups" in roles else None),
        batch_col=args.batch_col or (str(roles["batch_groups"]) if "batch_groups" in roles else None),
        env_col=args.env_col or (str(roles["env_groups"]) if "env_groups" in roles else None),
        baseline_col=args.baseline_col or (str(roles["baseline_prior"]) if "baseline_prior" in roles else None),
        timestamp_col=args.timestamp_col or (str(roles["timestamps"]) if "timestamps" in roles else None),
        sample_id_col=str(roles["sample_id"]) if "sample_id" in roles else None,
        name=args.name or (cfg.name if cfg else Path(files[0]).stem),
    )
    for oname, unit_str in _parse_unit_flags(args.unit).items():
        if oname in deck.observer_specs:
            deck.observer_specs[oname].unit = unit_str
    if cfg is not None:
        base_s = cfg.spec
        merged_ospecs = dict(deck.observer_specs)
        for oname, ospec in base_s.observer_specs.items():
            if oname in merged_ospecs:
                eff_u = ospec.unit if (ospec.unit and ospec.unit != "auto") else merged_ospecs[oname].unit
                ospec_merged = ObserverSpec(
                    name=oname,
                    unit=eff_u,
                    scale_policy=ospec.scale_policy,
                    exposure=ospec.exposure,
                    channel_units=ospec.channel_units or merged_ospecs[oname].channel_units,
                    channel_names=ospec.channel_names or merged_ospecs[oname].channel_names,
                    scrub_sink=ospec.scrub_sink,
                    description=ospec.description or merged_ospecs[oname].description,
                )
                merged_ospecs[oname] = ospec_merged
            else:
                merged_ospecs[oname] = ospec
        k_val: int | str = base_s.k_shared if args.k_shared == "auto" else int(args.k_shared)
        spec = replace(
            base_s,
            name=deck.name,
            mode=args.mode if args.mode is not None else base_s.mode,
            observer_specs=merged_ospecs,
            backend=args.backend if args.backend != "auto" else base_s.backend,
            nan_policy=args.nan_policy if args.nan_policy != "auto" else base_s.nan_policy,
            k_shared=k_val,  # type: ignore[arg-type]
            allow_joint=args.allow_joint if args.allow_joint != "auto" else base_s.allow_joint,
            allow_harmonic=args.allow_harmonic if args.allow_harmonic != "auto" else base_s.allow_harmonic,
            allow_student_t=args.allow_student_t if args.allow_student_t != "auto" else base_s.allow_student_t,
            cv_strategy=args.cv if args.cv is not None else base_s.cv_strategy,
            cv_folds=base_s.cv_folds if args.cv_folds == 5 else args.cv_folds,
            test_fraction=base_s.test_fraction if args.test_fraction == 0.25 else args.test_fraction,
            random_seed=base_s.random_seed if args.seed == 42 else args.seed,
            compute_translations=(not args.no_translations) and base_s.compute_translations,
            compute_helix_geometry=(not args.no_helix) and base_s.compute_helix_geometry,
        )
    else:
        k_val = "auto" if args.k_shared == "auto" else int(args.k_shared)
        spec = StudySpec(
            name=deck.name,
            mode=args.mode if args.mode is not None else "predict",
            observer_specs=dict(deck.observer_specs),
            backend=args.backend,
            nan_policy=args.nan_policy,
            k_shared=k_val,  # type: ignore[arg-type]
            allow_joint=args.allow_joint,
            allow_harmonic=args.allow_harmonic,
            allow_student_t=args.allow_student_t,
            student_t_candidate_df=args.student_t_df,
            cv_strategy=args.cv if args.cv is not None else "holdout",
            cv_folds=args.cv_folds,
            test_fraction=args.test_fraction,
            random_seed=args.seed,
            compute_translations=not args.no_translations,
            compute_helix_geometry=not args.no_helix,
        )
    report, model = ObserverStudy(spec).fit(deck)
    _print_report_summary(report)
    if args.out:
        manifest = export_study_bundle(args.out, report, model, deck=deck)
        print(f"\nExported complete study bundle ({len(manifest.files_written)} files) -> {manifest.output_dir}")
    return 0


def cmd_audit_preset(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset_id)
    spec = default_spec_for_preset(preset)
    spec.backend = args.backend
    if args.cv:
        spec.cv_strategy = args.cv
    report, model = ObserverStudy(spec).fit(preset.deck)
    _print_report_summary(report)

    dep_runs: list[dict[str, Any]] = []
    scored_arts: dict[str, tuple[str, str, bytes]] = {}
    if args.eval_holdout and preset.holdout_deck is not None:
        dep_runs, scored_arts = _evaluate_preset_holdout(preset, model)
        if dep_runs:
            ev = dep_runs[0].get("evaluation") or {}
            print(f"\nBuilt-In Unseen Held-Out Cohort ({dep_runs[0]['n_rows']} samples):")
            print(
                f"  Operation: {dep_runs[0]['operation']} | Active: {dep_runs[0]['observers_used']} | "
                f"OOD Alerts (Regime/Conflict): {dep_runs[0]['extreme_state_alerts']}/{dep_runs[0]['observer_disagreement_alerts']}"
            )
            if ev:
                mstr = ", ".join(f"{k}={v}" for k, v in ev.items() if k not in ("kind", "target_label"))
                print(f"  Metrics ({ev.get('target_label', 'target')}): {mstr}")

    if args.out:
        manifest = export_study_bundle(
            args.out,
            report,
            model,
            deck=preset.deck,
            deployment_runs=dep_runs or None,
            scored_artifacts=scored_arts or None,
        )
        print(f"\nExported study bundle ({len(manifest.files_written)} files) -> {manifest.output_dir}")
    return 0


def _extract_new_observers(model: Any, tbl: Any, explicit_map: dict[str, list[str]] | None) -> tuple[dict[str, Any], Any | None]:
    recipe = model.recipe
    sample_ids = tbl.arrays["sample_id"] if "sample_id" in tbl.arrays else tbl.arrays.get("obs_id")
    if explicit_map:
        deck = build_deck_from_table(tbl, observer_columns=explicit_map)
        return dict(deck.observers), deck.sample_ids

    from .io.profile import encode_column_to_matrix

    obs: dict[str, Any] = {}
    if recipe.auto_split_source:
        src_nm = recipe.auto_split_source
        cand_keys = [src_nm, f"layers/{src_nm}", "layers/counts", "X"]
        for ck in cand_keys:
            if ck in tbl.arrays:
                blk, _ = encode_column_to_matrix(src_nm, tbl.arrays[ck])
                return {src_nm: blk}, sample_ids

    for nm in recipe.observer_order:
        ch = recipe.channel_names.get(nm, [])
        if nm in tbl.arrays:
            blk, _ = encode_column_to_matrix(nm, tbl.arrays[nm], expected_channels=ch or None)
            obs[nm] = blk
        elif f"obsm/{nm}" in tbl.arrays:
            blk, _ = encode_column_to_matrix(nm, tbl.arrays[f"obsm/{nm}"], expected_channels=ch or None)
            obs[nm] = blk
        elif f"layers/{nm}" in tbl.arrays:
            blk, _ = encode_column_to_matrix(nm, tbl.arrays[f"layers/{nm}"], expected_channels=ch or None)
            obs[nm] = blk
        elif ch and all(c in tbl.arrays for c in ch):
            obs[nm] = np.hstack([np.asarray(tbl.arrays[c], dtype=np.float64).reshape(-1, 1) for c in ch])
        elif nm in recipe.merged_cliques:
            for member in recipe.merged_cliques[nm]:
                if member in tbl.arrays:
                    m_pref = f"{member}="
                    m_ch = [c for c in ch if c == member or c.startswith(m_pref)]
                    blk, _ = encode_column_to_matrix(member, tbl.arrays[member], expected_channels=m_ch or None)
                    obs[member] = blk
    if not obs:
        deck = build_deck_from_table(tbl)
        obs = dict(deck.observers)
        sample_ids = deck.sample_ids
    return obs, sample_ids


def cmd_predict(args: argparse.Namespace) -> int:
    model = load_model_from_bundle(args.study_dir)
    tbl = _load_cli_table(args.files, join_on=args.join_on, time_col=args.time_col, tolerance=args.tolerance)
    obs, sids = _extract_new_observers(model, tbl, _parse_observer_flags(args.observer))
    active = [x.strip() for x in args.observers.split(",") if x.strip()] if args.observers else None
    pred = model.predict(obs, observed=active)
    lat = model.infer_latent(obs, observed=active)["latent"]
    cols = prediction_to_columns(pred, model.recipe, sample_ids=sids, latent=lat)
    out_p = Path(args.out)
    write_table_csv(out_p, cols)
    n_reg = int(np.sum(pred.regime_flag))
    n_conf = int(np.sum(pred.conflict_flag))
    print(f"Scored {pred.mean.shape[0]} rows -> {out_p} (extreme_state_alerts={n_reg}, observer_disagreement_alerts={n_conf})")
    return 0


def cmd_translate(args: argparse.Namespace) -> int:
    model = load_model_from_bundle(args.study_dir)
    tbl = _load_cli_table(args.files, join_on=args.join_on, time_col=args.time_col, tolerance=args.tolerance)
    obs, sids = _extract_new_observers(model, tbl, _parse_observer_flags(args.observer))
    active = [x.strip() for x in args.observers.split(",") if x.strip()] if args.observers else None
    tr = model.translate(obs, to=args.to, observed=active)
    cols = translation_to_columns(tr, sample_ids=sids)
    out_p = Path(args.out)
    write_table_csv(out_p, cols)
    print(f"Translated {tr.source_observers} -> {tr.target_observer!r} ({tr.predicted.shape[0]} rows, {tr.predicted.shape[1]} channels) -> {out_p}")
    return 0


def cmd_denoise(args: argparse.Namespace) -> int:
    model = load_model_from_bundle(args.study_dir)
    tbl = _load_cli_table(args.files, join_on=args.join_on, time_col=args.time_col, tolerance=args.tolerance)
    obs, _ = _extract_new_observers(model, tbl, _parse_observer_flags(args.observer))
    denoised = model.denoise(obs, solo=not args.full_consensus)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **denoised)
    mode_lbl = "full consensus" if args.full_consensus else "Solo Glasses"
    print(f"Denoised {len(denoised)} observer(s) using {mode_lbl} -> {out_p}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    root = Path(args.study_dir)
    raw = json.loads((root / "report.json").read_text(encoding="utf-8"))
    from .spec import ObserverRecipe, ValidityCheck

    rep = ObserverReport(
        **{
            **raw,
            "checks": [ValidityCheck(**c) for c in raw["checks"]],
            "recipe": ObserverRecipe.from_dict(raw["recipe"]),
        }
    )
    ho_path = root / "held_out_runs.json"
    dep_runs = json.loads(ho_path.read_text(encoding="utf-8")) if ho_path.is_file() else None
    figs = render_typst_figures(rep, deployment_runs=dep_runs)
    for rel_path, svg in figs.items():
        fp = root / rel_path
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(svg, encoding="utf-8")
    p = root / "report.typ"
    p.write_text(
        render_typst_report(rep, available_figures=list(figs.keys()), deployment_runs=dep_runs),
        encoding="utf-8",
    )
    print(f"Wrote Typst report -> {p} (+ {len(figs)} SVG figure(s)); compile live to PDF in-browser via `observer ui`.")
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    import uvicorn

    from .server.app import create_app

    print(f"Launching Observer Lab Workbench at http://{args.host}:{args.port}")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")
    return 0


def _add_file_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("files", nargs="+", help="One or more dataset files (.csv, .tsv, .parquet, .xlsx, .npz, .npy, .h5ad, .h5, .pt)")
    p.add_argument("--join-on", default=None, help="Sample ID column name for multi-file join")
    p.add_argument("--time-col", default=None, help="Timestamp column name for multi-file nearest-time (asof) alignment")
    p.add_argument("--tolerance", type=float, default=1.0, help="Timestamp alignment tolerance in seconds (default: 1.0)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="observer", description="Observer Lab — Scientific Observer Workbench CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect algebra engines, GPU, and scientific file format readers")
    sub.add_parser("presets", help="List built-in scientific showcases (OpenProblems.bio, spectroscopy, dynamics, embeddings)")

    p_insp = sub.add_parser("inspect", help="Profile any dataset file(s) and suggest Observer mappings")
    _add_file_args(p_insp)

    p_init = sub.add_parser("init", help="Auto-generate a ready-to-run, MAR-grouped, sensor-aware study.toml config")
    _add_file_args(p_init)
    p_init.add_argument("--mode", default=None, choices=["calibrate", "translate", "predict", "regression", "classification", "structure", "dynamics"])
    p_init.add_argument("--target", default=None, help="Target column(s), comma-separated")
    p_init.add_argument("--holdout-col", default=None, help="Entity/donor/site group column")
    p_init.add_argument("--batch-col", default=None, help="Nuisance batch/run/plate column")
    p_init.add_argument("--env-col", default=None, help="Experimental environment column")
    p_init.add_argument("--timestamp-col", default=None, help="Timestamp column")
    p_init.add_argument("--name", default=None, help="Study name")
    p_init.add_argument("--out", default=None, help="Output .toml path (prints to stdout if omitted)")

    p_aud = sub.add_parser("audit", help="Run Validity Checks V01-V13, CV, and fit ObserverModel on your files")
    p_aud.add_argument("files", nargs="*", help="Dataset file(s) (optional when `--config` specifies `files`)")
    p_aud.add_argument("--config", default=None, help="Declarative `.toml` or `.json` StudyConfig file (field_types, roles, observers)")
    p_aud.add_argument("--join-on", default=None, help="Sample ID column name for multi-file join")
    p_aud.add_argument("--time-col", default=None, help="Timestamp column name for multi-file nearest-time (asof) alignment")
    p_aud.add_argument("--tolerance", type=float, default=1.0, help="Timestamp alignment tolerance in seconds (default: 1.0)")
    p_aud.add_argument("--mode", default=None, choices=["calibrate", "translate", "predict", "regression", "classification", "structure", "dynamics"])
    p_aud.add_argument("--observer", action="append", help="Observer mapping 'Name:col1,col2' or glob 'NIR:nir_*' (repeatable)")
    p_aud.add_argument("--unit", action="append", help="Observer unit override 'Name:linear|deg|rad|periodic:<P>' (repeatable)")
    p_aud.add_argument("--target", default=None, help="Target column(s), comma-separated or glob")
    p_aud.add_argument("--holdout-col", default=None, help="Entity/donor/site group column kept disjoint across splits")
    p_aud.add_argument("--batch-col", default=None, help="Nuisance batch/run/plate column for offset removal")
    p_aud.add_argument("--env-col", default=None, help="Experimental environment/condition column (for causal structure)")
    p_aud.add_argument("--baseline-col", default=None, help="Known physics/baseline prior column")
    p_aud.add_argument("--timestamp-col", default=None, help="Timestamp column")
    p_aud.add_argument("--k-shared", default="auto", help="Shared latent dimension K or 'auto'")
    p_aud.add_argument("--allow-joint", default="auto", choices=["auto", "force_false", "force_true"], help="Joint target likelihood policy (default: auto via V08)")
    p_aud.add_argument("--allow-harmonic", default="auto", choices=["auto", "force_linear", "force_harmonic"], help="Curved H4 harmonic readout policy (default: auto via V09)")
    p_aud.add_argument("--allow-student-t", default="auto", choices=["auto", "force_gaussian", "force_student_t"], help="Heavy-tailed Student-t glitch downweighting (default: auto via V10)")
    p_aud.add_argument("--student-t-df", type=float, default=4.0, help="Student-t degrees of freedom when enabled (default: 4.0)")
    p_aud.add_argument("--cv", default=None, choices=["none", "holdout", "kfold", "group_kfold", "logo", "walk_forward"], help="Validation strategy ('none' fits all rows with zero holdout)")
    p_aud.add_argument("--cv-folds", type=int, default=5, help="Number of folds for kfold/group_kfold/walk_forward (default: 5)")
    p_aud.add_argument("--test-fraction", type=float, default=0.25, help="Fraction reserved for internal holdout split (default: 0.25)")
    p_aud.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42)")
    p_aud.add_argument("--nan-policy", default="auto", choices=["auto", "raise", "marginalize"], help="Missing value handling: auto, raise, or exact Rubin marginalize")
    p_aud.add_argument("--backend", default="auto", choices=["auto", "cpu", "cuda"], help="Compute backend (default: auto)")
    p_aud.add_argument("--no-translations", action="store_true", help="Skip pairwise cross-observer translation matrix")
    p_aud.add_argument("--no-helix", action="store_true", help="Skip hollow-shell / radial-kurtosis geometry test")
    p_aud.add_argument("--name", default=None, help="Study name used in recipes and Typst report")
    p_aud.add_argument("--out", default=None, help="Directory to export complete reproducible bundle & Typst report")

    p_pre = sub.add_parser("audit-preset", help="Run a built-in scientific showcase preset")
    p_pre.add_argument("preset_id", help="Preset ID from `observer presets` (e.g. openproblems_cite_modality)")
    p_pre.add_argument("--backend", default="auto", choices=["auto", "cpu", "cuda"], help="Compute backend (default: auto)")
    p_pre.add_argument("--cv", default=None, choices=["none", "holdout", "kfold", "group_kfold", "logo", "walk_forward"], help="Override preset CV strategy")
    p_pre.add_argument("--eval-holdout", action="store_true", help="Also evaluate built-in unseen held-out cohort and promote it to Section 1 of report.typ")
    p_pre.add_argument("--out", default=None, help="Optional export directory for study bundle & report.typ")

    p_pred = sub.add_parser("predict", help="Score brand-new unlabeled samples using a saved study bundle")
    p_pred.add_argument("study_dir", help="Study output directory created by `observer audit --out ...`")
    _add_file_args(p_pred)
    p_pred.add_argument("--observer", action="append", help="Optional observer column mapping for new data")
    p_pred.add_argument("--observers", default=None, help="Comma-separated subset of active observers (e.g. 'GEX_RNA')")
    p_pred.add_argument("--out", required=True, help="Output CSV path for predictions, 95% CI, latents, and OOD alerts")

    p_tr = sub.add_parser("translate", help="Translate observed instruments into a target observer's space")
    p_tr.add_argument("study_dir")
    _add_file_args(p_tr)
    p_tr.add_argument("--observer", action="append")
    p_tr.add_argument("--observers", default=None)
    p_tr.add_argument("--to", required=True, help="Target observer name to predict")
    p_tr.add_argument("--out", required=True, help="Output CSV path")

    p_den = sub.add_parser("denoise", help="Denoise new observer measurements via Solo Glasses or consensus")
    p_den.add_argument("study_dir")
    _add_file_args(p_den)
    p_den.add_argument("--observer", action="append")
    p_den.add_argument("--full-consensus", action="store_true", help="Use full multi-observer consensus instead of Solo Glasses")
    p_den.add_argument("--out", required=True, help="Output .npz path")

    p_rep = sub.add_parser("report", help="Re-render Typst report + SVG figures from a saved study directory")
    p_rep.add_argument("study_dir")

    p_exp = sub.add_parser("explain", help="Rank native-unit channels driving a class, target, or shared Fisher axis")
    p_exp.add_argument("study_dir", help="Study output directory created by `observer audit --out ...`")
    p_exp.add_argument("--target", default=None, help="Target name or shared axis index")
    p_exp.add_argument("--class-label", default=None, help="Target class label (for classification)")
    p_exp.add_argument("--contrast-from", default=None, help="Reference class label for class contrast")
    p_exp.add_argument("--top", "--top-k", dest="top", type=int, default=20, help="Number of top native channels to show (default: 20)")
    p_exp.add_argument("--json", action="store_true", help="Emit JSON output")

    p_ui = sub.add_parser("ui", help="Launch the interactive Vue 3 + ECharts Observer Lab workbench")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8770)

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return cmd_doctor()
    if args.command == "presets":
        return cmd_presets()
    if args.command == "inspect":
        return cmd_inspect(args)
    if args.command == "init":
        return cmd_init(args)
    if args.command == "audit":
        return cmd_audit(args)
    if args.command == "audit-preset":
        return cmd_audit_preset(args)
    if args.command == "explain":
        return cmd_explain(args)
    if args.command == "predict":
        return cmd_predict(args)
    if args.command == "translate":
        return cmd_translate(args)
    if args.command == "denoise":
        return cmd_denoise(args)
    if args.command == "report":
        return cmd_report(args)
    if args.command == "ui":
        return cmd_ui(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
