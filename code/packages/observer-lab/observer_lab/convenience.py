"""High-level ergonomic entrypoints for `observer-lab`:
  - `audit(...)` / `fit(...)`: 1-line study runner accepting files, `.toml` configs, dicts, DataFrames, or `AnnData`
  - `scaffold_config(...)`: auto-generates a ready-to-run, MAR-grouped, sensor-physics-aware `study.toml`
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .checks.hygiene import dense_probe_2d, is_sparse_matrix
from .engine import ObserverModel, ObserverStudy
from .io import (
    LoadedTable,
    align_tables_by_id,
    align_tables_by_row,
    align_tables_by_timestamp,
    build_deck_from_table,
    load_file,
    profile_table,
)
from .io.loaders import DEFAULT_MISSING_TOKENS, load_in_memory_table
from .report import export_study_bundle
from .spec import ObserverDeck, ObserverReport, ObserverSpec, StudyConfig, StudySpec


def _toml_str(val: str) -> str:
    return json.dumps(str(val), ensure_ascii=False)


def _toml_key(key: str) -> str:
    if key and key.isascii() and all(ch.isalnum() or ch in ("_", "-") for ch in key):
        return key
    return _toml_str(key)


def _missing_mask_signature(arr: Any) -> bytes:
    if is_sparse_matrix(arr):
        return b"sparse_finite"
    raw = np.asarray(arr)
    if raw.dtype.kind in ("i", "u", "b"):
        return b"all_finite"
    if raw.dtype.kind == "f":
        fin = np.isfinite(raw) if raw.ndim == 1 else np.isfinite(raw).all(axis=1)
        return b"all_finite" if bool(np.all(fin)) else np.packbits(fin).tobytes()
    flat = raw.ravel()
    fin_s = np.array([str(v).strip().lower() not in DEFAULT_MISSING_TOKENS and v is not None for v in flat], dtype=bool)
    return b"all_finite" if bool(np.all(fin_s)) else np.packbits(fin_s).tobytes()


def _detect_matrix_sensor_spec(arr: Any) -> tuple[str, str, str] | None:
    """Inspect a numeric/sparse matrix and return `(unit, scale_policy, exposure)` when non-default physics applies."""
    d_cols = 1 if getattr(arr, "ndim", 1) == 1 else int(arr.shape[1])
    if d_cols < 8:
        return None
    if is_sparse_matrix(arr):
        nz = arr.data[np.isfinite(arr.data)]
        n_tot = max(1, int(arr.shape[0]) * d_cols)
        zero_frac = float(1.0 - (int(np.sum(np.abs(nz) > 1e-12)) / n_tot))
        fin_vals = nz
        cmin = 0.0 if (zero_frac > 0.0 and (fin_vals.size == 0 or float(np.min(fin_vals)) >= 0.0)) else (float(np.min(fin_vals)) if fin_vals.size else 0.0)
    else:
        probe = dense_probe_2d(arr, max_rows=2048, max_cols=512)
        fin_vals = probe[np.isfinite(probe)]
        if fin_vals.size < 16:
            return None
        zero_frac = float(np.mean(np.abs(fin_vals) <= 1e-12))
        cmin = float(np.min(fin_vals))

    if fin_vals.size < 16:
        return None
    cmax = float(np.max(fin_vals))
    if cmin >= 0.0 and cmax >= 25.0 and zero_frac >= 0.10 and bool(np.all(np.abs(fin_vals - np.round(fin_vals)) <= 1e-9)):
        pos = fin_vals[fin_vals > 0.0]
        if pos.size >= 16 and (float(np.percentile(pos, 99)) / max(float(np.median(pos)), 1.0)) >= 6.0:
            return ("log1p", "isotropic", "none")
    if d_cols >= 64 and zero_frac >= 0.30:
        return ("linear", "isotropic", "none")
    return None


def _coerce_source_to_table(
    source: Any,
    *,
    join_on: str | None = None,
    time_col: str | None = None,
    tolerance_sec: float = 1.0,
    keep_sparse: bool | str = "auto",
) -> tuple[LoadedTable, list[str]]:
    if isinstance(source, LoadedTable):
        return source, []
    if isinstance(source, (str, Path)):
        p = Path(source)
        return load_file(p, keep_sparse=keep_sparse), [str(p)]
    if isinstance(source, Sequence) and not isinstance(source, (bytes, bytearray)) and len(source) > 0 and all(isinstance(x, (str, Path)) for x in source):
        files_str = [str(Path(x)) for x in source]
        if len(files_str) == 1:
            return load_file(files_str[0], keep_sparse=keep_sparse), files_str
        tables = {Path(f).stem: load_file(f, keep_sparse=keep_sparse) for f in files_str}
        if join_on:
            merged, _ = align_tables_by_id(tables, join_on=join_on, how="inner")
            return merged, files_str
        if time_col:
            merged, _ = align_tables_by_timestamp(tables, time_col=time_col, tolerance_sec=tolerance_sec)
            return merged, files_str
        merged, _ = align_tables_by_row(tables)
        return merged, files_str
    return load_in_memory_table(source, keep_sparse=keep_sparse), []


def scaffold_config(
    source: Any,
    *,
    out_path: str | Path | None = None,
    out: str | Path | None = None,
    name: str | None = None,
    mode: str | None = None,
    target: str | list[str] | None = None,
    holdout_col: str | None = None,
    holdout: str | None = None,
    batch_col: str | None = None,
    batch: str | None = None,
    env_col: str | None = None,
    env: str | None = None,
    timestamp_col: str | None = None,
    timestamp: str | None = None,
    sample_id_col: str | None = None,
    sample_id: str | None = None,
    join_on: str | None = None,
    time_col: str | None = None,
    tolerance_sec: float = 1.0,
) -> str:
    """Profile `source` and emit a ready-to-run, MAR-grouped, sensor-physics-aware `study.toml`."""
    eff_out = out_path if out_path is not None else out
    holdout_col = holdout_col if holdout_col is not None else holdout
    batch_col = batch_col if batch_col is not None else batch
    env_col = env_col if env_col is not None else env
    timestamp_col = timestamp_col if timestamp_col is not None else timestamp
    sample_id_col = sample_id_col if sample_id_col is not None else sample_id
    tbl, file_list = _coerce_source_to_table(source, join_on=join_on, time_col=time_col, tolerance_sec=tolerance_sec)
    prof = profile_table(tbl)
    roles_sug = dict(prof["suggested_roles"])

    eff_id = sample_id_col if sample_id_col is not None else roles_sug.get("sample_id")
    eff_y = target if target is not None else roles_sug.get("y")
    eff_hg = holdout_col if holdout_col is not None else roles_sug.get("holdout_groups")
    eff_bg = batch_col if batch_col is not None else roles_sug.get("batch_groups")
    eff_eg = env_col if env_col is not None else roles_sug.get("env_groups")
    eff_ts = timestamp_col if timestamp_col is not None else roles_sug.get("timestamps")

    eff_mode = mode or prof["default_mode"]
    if target is not None and mode is None and eff_mode == "calibrate":
        eff_mode = "predict"
    cv_strat = "logo" if eff_hg else ("walk_forward" if eff_ts and eff_mode in ("predict", "regression", "classification") else ("none" if eff_mode == "calibrate" else "holdout"))
    test_frac = 0.0 if cv_strat == "none" else 0.25

    study_name = name or Path(file_list[0]).stem if file_list else (name or tbl.source_name or "observer_study")
    used_roles: set[str] = {c for c in (eff_id, eff_hg, eff_bg, eff_eg, eff_ts) if isinstance(c, str)}
    if isinstance(eff_y, str):
        used_roles.add(eff_y)
    elif isinstance(eff_y, list):
        used_roles.update(eff_y)

    # Build MAR-aware observer groups: never mix columns with different missingness masks!
    matrix_obs: dict[str, list[str]] = {}
    scalar_by_mask_prefix: dict[tuple[bytes, str], list[str]] = defaultdict(list)
    field_types_out: dict[str, str] = {}
    if eff_id and eff_id in tbl.arrays:
        field_types_out[eff_id] = "id"
    if eff_ts and eff_ts in tbl.arrays and tbl.column_types.get(eff_ts) == "timestamp":
        field_types_out[eff_ts] = "timestamp"

    seen_names: set[str] = set()

    def _unique_obs_name(base: str) -> str:
        cand = base.strip() or "observer"
        nm_u = cand
        idx_u = 2
        while nm_u in seen_names:
            nm_u = f"{cand}_{idx_u}"
            idx_u += 1
        seen_names.add(nm_u)
        return nm_u

    col_unit_hints = {it["name"]: it["unit_hint"] for it in prof["column_stats"]}
    for col, arr in tbl.arrays.items():
        ctype = tbl.column_types.get(col, "numeric")
        if col in used_roles:
            if col == eff_y and ctype == "categorical":
                field_types_out[col] = "categorical"
            continue
        if col.lower().startswith("obs/"):
            continue
        uh = col_unit_hints.get(col, "linear")
        if uh in ("deg", "rad") or uh.startswith("periodic:"):
            field_types_out[col] = uh
        elif ctype == "categorical":
            n_u = len({str(v).strip() for v in np.asarray(arr).ravel() if str(v).strip().lower() not in DEFAULT_MISSING_TOKENS})
            field_types_out[col] = "tokens" if n_u > 24 else "categorical"
        elif ctype == "id":
            field_types_out[col] = "tokens"

        if getattr(arr, "ndim", 1) == 2 and int(arr.shape[1]) > 1:
            clean_nm = col.split("/", 1)[-1] if "/" in col else col
            matrix_obs[_unique_obs_name(clean_nm)] = [col]
        else:
            msig = _missing_mask_signature(arr)
            raw_pref = col.split("::", 1)[0] if "::" in col else (col.split("_", 1)[0] if "_" in col else col)
            pref = raw_pref.strip("_") or col
            scalar_by_mask_prefix[(msig, pref)].append(col)

    obs_out: dict[str, list[str]] = dict(matrix_obs)
    if scalar_by_mask_prefix:
        multi_pref = any(len(v) >= 2 for v in scalar_by_mask_prefix.values()) and len(scalar_by_mask_prefix) >= 2
        for (_msig, pref), cols in scalar_by_mask_prefix.items():
            if multi_pref and len(cols) >= 2:
                obs_out[_unique_obs_name(pref)] = cols
            else:
                for c in cols:
                    obs_out[_unique_obs_name(c.replace("/", "_"))] = [c]

    lines: list[str] = [
        "# Auto-generated by `observer init` — Declarative Observer Lab StudyConfig",
        "# Edit roles, field_types, or observer_specs as needed, then run:",
        "#   observer audit --config study.toml --out ./study_bundle",
        "",
        f"name = {_toml_str(study_name)}",
    ]
    if file_list:
        files_fmt = ", ".join(_toml_str(f) for f in file_list)
        lines.append(f"files = [{files_fmt}]")
    if join_on:
        lines.append(f"join_on = {_toml_str(join_on)}")
    if time_col:
        lines.append(f"time_col = {_toml_str(time_col)}")
        lines.append(f"tolerance_sec = {float(tolerance_sec)}")
    lines.extend([
        f"mode = {_toml_str(eff_mode)}",
        'backend = "auto"',
        'nan_policy = "auto"',
        'k_shared = "auto"',
        f"cv_strategy = {_toml_str(cv_strat)}",
        f"test_fraction = {test_frac}",
        "enforce_raw_data = true",
        "auto_split_single_observer = true",
        "",
        "[roles]",
    ])
    if eff_id:
        lines.append(f"sample_id = {_toml_str(eff_id)}")
    if eff_y:
        if isinstance(eff_y, list):
            lines.append(f"target = [{', '.join(_toml_str(x) for x in eff_y)}]")
        else:
            lines.append(f"target = {_toml_str(eff_y)}")
    if eff_hg:
        lines.append(f"holdout_groups = {_toml_str(eff_hg)}")
    if eff_bg:
        lines.append(f"batch_groups = {_toml_str(eff_bg)}")
    if eff_eg:
        lines.append(f"env_groups = {_toml_str(eff_eg)}")
    if eff_ts:
        lines.append(f"timestamps = {_toml_str(eff_ts)}")

    if field_types_out:
        lines.extend(["", "[field_types]"])
        for k_col, ft_val in field_types_out.items():
            lines.append(f"{_toml_key(k_col)} = {_toml_str(ft_val)}")

    if obs_out:
        lines.extend(["", "# Columns with distinct missingness masks are kept separate to preserve O(K^3) row-wise MAR"])
        if len(obs_out) == 1:
            only_cols = next(iter(obs_out.values()))
            if len(only_cols) == 1 and getattr(tbl.arrays[only_cols[0]], "ndim", 1) == 2 and int(tbl.arrays[only_cols[0]].shape[1]) >= 90:
                lines.append("# Single wide matrix detected (D >= 90): `auto_split_single_observer = true` will partition it into 3 disjoint observers")
        lines.append("[observers]")
        for oname, ocols in obs_out.items():
            cols_fmt = ", ".join(_toml_str(c) for c in ocols)
            lines.append(f"{_toml_key(oname)} = [{cols_fmt}]")

    # Emit `[observer_specs.<name>]` whenever count / sparse / periodic sensor physics applies
    for oname, ocols in obs_out.items():
        if len(ocols) == 1 and ocols[0] in tbl.arrays:
            sp_hint = _detect_matrix_sensor_spec(tbl.arrays[ocols[0]])
            if sp_hint is not None:
                u_h, sc_h, ex_h = sp_hint
                lines.extend([
                    "",
                    f"[observer_specs.{_toml_key(oname)}]",
                    f"unit = {_toml_str(u_h)}",
                    f"scale_policy = {_toml_str(sc_h)}",
                    f"exposure = {_toml_str(ex_h)}",
                ])

    toml_text = "\n".join(lines) + "\n"
    if eff_out is not None:
        out_p = Path(eff_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(toml_text, encoding="utf-8")
    return toml_text


def audit(
    source: Any,
    *,
    target: Any = None,
    mode: str | None = None,
    observers: dict[str, list[str]] | None = None,
    units: dict[str, str] | None = None,
    field_types: dict[str, str] | None = None,
    holdout_col: str | None = None,
    holdout: str | None = None,
    batch_col: str | None = None,
    batch: str | None = None,
    env_col: str | None = None,
    env: str | None = None,
    baseline_col: str | None = None,
    baseline: str | None = None,
    timestamp_col: str | None = None,
    timestamp: str | None = None,
    sample_id_col: str | None = None,
    sample_id: str | None = None,
    join_on: str | None = None,
    time_col: str | None = None,
    tolerance_sec: float = 1.0,
    out_dir: str | Path | None = None,
    out: str | Path | None = None,
    cv: str | None = None,
    name: str | None = None,
    spec: StudySpec | None = None,
    **spec_kwargs: Any,
) -> tuple[ObserverReport, ObserverModel]:
    """One-line scientific audit & fit from `.toml`/`.json` config, file(s), dict, DataFrame, `AnnData`, or `ObserverDeck`."""
    eff_out_dir = out_dir if out_dir is not None else out
    holdout_col = holdout_col if holdout_col is not None else holdout
    batch_col = batch_col if batch_col is not None else batch
    env_col = env_col if env_col is not None else env
    baseline_col = baseline_col if baseline_col is not None else baseline
    timestamp_col = timestamp_col if timestamp_col is not None else timestamp
    sample_id_col = sample_id_col if sample_id_col is not None else sample_id
    if cv is not None and "cv_strategy" not in spec_kwargs:
        spec_kwargs["cv_strategy"] = cv
    cfg: StudyConfig | None = None
    if isinstance(source, StudyConfig):
        cfg = source
    elif isinstance(source, (str, Path)) and str(source).lower().endswith((".toml", ".json")):
        p_cfg = Path(source)
        if p_cfg.is_file():
            cfg = StudyConfig.load(p_cfg)

    if cfg is not None:
        if not cfg.files:
            raise ValueError(f"StudyConfig {cfg.name!r} has empty `files`; pass `ObserverStudy(cfg.spec).fit(deck)` or set `files`.")
        tbl, _ = _coerce_source_to_table(
            cfg.files,
            join_on=join_on or cfg.join_on,
            time_col=time_col or cfg.time_col,
            tolerance_sec=tolerance_sec if tolerance_sec != 1.0 else cfg.tolerance_sec,
        )
        roles = cfg.roles
        eff_target = target if target is not None else (roles.get("target") or roles.get("y"))
        deck = build_deck_from_table(
            tbl,
            observer_columns=observers or cfg.observers,
            observer_units=units or cfg.units,
            field_types=field_types or cfg.field_types,
            target_cols=eff_target,
            holdout_col=holdout_col or (str(roles["holdout_groups"]) if "holdout_groups" in roles else None),
            batch_col=batch_col or (str(roles["batch_groups"]) if "batch_groups" in roles else None),
            env_col=env_col or (str(roles["env_groups"]) if "env_groups" in roles else None),
            baseline_col=baseline_col or (str(roles["baseline_prior"]) if "baseline_prior" in roles else None),
            timestamp_col=timestamp_col or (str(roles["timestamps"]) if "timestamps" in roles else None),
            sample_id_col=sample_id_col or (str(roles["sample_id"]) if "sample_id" in roles else None),
            name=name or cfg.name,
        )
        base_spec = spec or cfg.spec
        merged_ospecs = dict(deck.observer_specs)
        for oname, ospec in base_spec.observer_specs.items():
            if oname in merged_ospecs:
                eff_u = ospec.unit if (ospec.unit and ospec.unit != "auto") else merged_ospecs[oname].unit
                merged_ospecs[oname] = ObserverSpec(
                    name=oname,
                    unit=eff_u,
                    scale_policy=ospec.scale_policy,
                    exposure=ospec.exposure,
                    channel_units=ospec.channel_units or merged_ospecs[oname].channel_units,
                    channel_names=ospec.channel_names or merged_ospecs[oname].channel_names,
                    scrub_sink=ospec.scrub_sink,
                    description=ospec.description or merged_ospecs[oname].description,
                )
            else:
                merged_ospecs[oname] = ospec
        kw = dict(spec_kwargs)
        if mode is not None:
            kw["mode"] = mode
        eff_spec = replace(base_spec, name=deck.name, observer_specs=merged_ospecs, **kw)
    elif isinstance(source, ObserverDeck):
        deck = source
        kw = dict(spec_kwargs)
        if mode is not None:
            kw["mode"] = mode
        if name is not None:
            kw["name"] = name
        eff_spec = replace(spec, **kw) if spec is not None else StudySpec(**kw)
    elif isinstance(source, dict) and source and all(
        hasattr(v, "shape") or isinstance(v, (list, tuple, np.ndarray)) for v in source.values()
    ):
        src_obs = dict(source)
        y_dict: Any = None
        t_names_dict: list[str] | None = None
        if isinstance(target, str) and target in src_obs:
            y_dict = src_obs.pop(target)
            t_names_dict = [target]
        elif isinstance(target, list) and target and all(isinstance(t, str) and t in src_obs for t in target):
            t_blks = [np.asarray(src_obs.pop(t)) for t in target]
            y_dict = t_blks[0] if len(t_blks) == 1 else np.column_stack([b[:, None] if b.ndim == 1 else b for b in t_blks])
            t_names_dict = list(target)
        elif target is not None and not isinstance(target, str):
            y_dict = np.asarray(target)
        obs_specs = {k: ObserverSpec(name=k, unit=(units or {}).get(k, "auto")) for k in src_obs}
        deck = ObserverDeck(
            observers=src_obs,
            y=y_dict,
            target_names=t_names_dict,
            observer_specs=obs_specs,
            name=name or "dict_study",
        )
        kw = dict(spec_kwargs)
        if mode is not None:
            kw["mode"] = mode
        elif deck.y is None:
            kw.setdefault("mode", "calibrate")
        eff_spec = replace(spec, **kw) if spec is not None else StudySpec(name=deck.name, observer_specs=obs_specs, **kw)
    else:
        tbl, _ = _coerce_source_to_table(source, join_on=join_on, time_col=time_col, tolerance_sec=tolerance_sec)
        deck = build_deck_from_table(
            tbl,
            observer_columns=observers,
            observer_units=units,
            field_types=field_types,
            target_cols=target,
            holdout_col=holdout_col,
            batch_col=batch_col,
            env_col=env_col,
            baseline_col=baseline_col,
            timestamp_col=timestamp_col,
            sample_id_col=sample_id_col,
            name=name,
        )
        eff_mode = mode or ("predict" if deck.y is not None else (deck.metadata.get("profile", {}).get("default_mode", "calibrate")))
        kw = dict(spec_kwargs)
        eff_spec = (
            replace(spec, name=deck.name, **({"mode": mode} if mode else {}), **kw)
            if spec is not None
            else StudySpec(name=deck.name, mode=eff_mode, observer_specs=dict(deck.observer_specs), **kw)
        )

    report, model = ObserverStudy(eff_spec).fit(deck)
    if eff_out_dir is not None:
        export_study_bundle(eff_out_dir, report, model, deck=deck)
    return report, model


fit = audit
