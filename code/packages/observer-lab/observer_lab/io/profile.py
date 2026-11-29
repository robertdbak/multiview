"""Smart dataset profiler: auto-detects roles, circular angles, AnnData observers, and prefix groups."""

from __future__ import annotations

import fnmatch
import re
from collections import defaultdict
from typing import Any

import numpy as np

from ..spec import ObserverDeck, ObserverSpec
from .loaders import DEFAULT_MISSING_TOKENS, LoadedTable

_ALNUM_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")

_TARGET_NAMES = {
    "y", "target", "targets", "label", "labels", "class", "cell_type", "diagnosis",
    "target_y", "outcome", "endpoint", "response", "survived", "adt", "obsm/x_adt",
}
_HOLDOUT_NAMES = {
    "holdout", "holdout_groups", "split_by", "donor", "donor_id", "patient", "patient_id",
    "subject", "subject_id", "site", "site_id", "station", "station_id", "tile_id", "sm_name",
    "obs/donor_id", "obs/donor", "obs/sm_name", "obs/site", "obs/patient_id",
}
_BATCH_NAMES = {
    "batch", "batch_id", "batch_groups", "run", "run_id", "plate", "plate_id",
    "scanner", "scanner_id", "hospital", "hospital_id", "lab", "lab_id",
    "obs/batch", "obs/batch_id", "obs/plate", "obs/site_batch",
}
_ENV_NAMES = {
    "env", "env_id", "env_groups", "environment", "condition", "condition_id",
    "perturbation", "drug", "treatment", "obs/condition", "obs/perturbation", "obs/sm_name",
}
_BASELINE_NAMES = {
    "baseline", "baseline_prior", "prior", "physics_baseline", "y_prior", "null_model",
}
_TIME_NAMES = {
    "t", "time", "timestamp", "timestamps", "time_sec", "time_s", "time_index", "datetime", "date", "step",
}
_ID_NAMES = {"id", "sample_id", "cell_id", "obs_id", "row_id", "barcode", "index"}


def encode_column_to_matrix(
    col_name: str,
    arr: Any,
    *,
    field_type: str | None = None,
    table_channel_names: list[str] | None = None,
    expected_channels: list[str] | None = None,
) -> tuple[Any, list[str]]:
    """Convert any raw table column into a 2D float64 (or sparse CSR) observer block according to `field_type`.

    Supported `field_type` values:
      - `"numeric"` / `"timestamp"` / `"deg"` / `"rad"` / `"periodic:<P>"`: float64 values (`NaN` preserved).
      - `"categorical"`: exact whole-cell category indicator channels (missing cells kept as full `NaN` rows).
      - `"tokens"` (or auto on strings): alphanumeric token occurrence indicators `[A-Za-z]+|\\d+`
        (missing cells kept as full `NaN` rows — exact row-wise Rubin MAR, zero imputation).
    """
    if hasattr(arr, "tocsr") and hasattr(arr, "nnz") and getattr(arr, "ndim", 0) == 2:
        csr = arr.tocsr()
        if csr.dtype != np.float64:
            csr = csr.astype(np.float64)
        cnames = table_channel_names or [f"{col_name}[{j}]" for j in range(csr.shape[1])]
        return csr, list(cnames)
    raw = np.asarray(arr)
    ft = (field_type or "").strip().lower()
    is_num_arr = raw.dtype.kind in ("i", "u", "f", "b")

    if ft in ("numeric", "timestamp", "deg", "rad") or ft.startswith("periodic:") or (not ft and is_num_arr):
        mat = raw.astype(np.float64)
        if mat.ndim == 1:
            return mat[:, None], [col_name]
        cnames = table_channel_names or [f"{col_name}[{j}]" for j in range(mat.shape[1])]
        return mat, list(cnames)

    flat = raw.ravel()
    n_rows = int(flat.shape[0])
    row_tokens: list[list[str] | None] = []
    vocab_set: set[str] = set()
    exact_categorical = ft == "categorical"
    for val in flat:
        if val is None or (isinstance(val, (float, np.floating)) and not np.isfinite(val)):
            row_tokens.append(None)
            continue
        if isinstance(val, (float, np.floating)) and float(val).is_integer():
            s = str(int(round(float(val))))
        else:
            s = str(val).strip()
        if s.lower() in DEFAULT_MISSING_TOKENS:
            row_tokens.append(None)
            continue
        if exact_categorical:
            toks = [s]
        else:
            toks = _ALNUM_TOKEN_RE.findall(s)
            if not toks:
                toks = [s]
        row_tokens.append(toks)
        vocab_set.update(toks)

    prefix = f"{col_name}="
    if expected_channels is not None:
        cnames = list(expected_channels)
        tok_to_idx = {
            (ch[len(prefix) :] if ch.startswith(prefix) else ch): j for j, ch in enumerate(cnames)
        }
    else:
        sorted_toks = sorted(vocab_set)
        if not sorted_toks:
            return np.full((n_rows, 1), np.nan, dtype=np.float64), [col_name]
        cnames = [f"{prefix}{t}" for t in sorted_toks]
        tok_to_idx = {t: j for j, t in enumerate(sorted_toks)}

    out = np.full((n_rows, len(cnames)), np.nan, dtype=np.float64)
    for r_i, toks in enumerate(row_tokens):
        if toks is None:
            continue
        out[r_i, :] = 0.0
        for t in toks:
            j = tok_to_idx.get(t)
            if j is not None:
                out[r_i, j] = 1.0
    return out, cnames


def _is_numeric_row_id(col_name: str, arr: np.ndarray) -> bool:
    """Detect integer unique IDs / 1..N row counters (`PassengerId`, `row_id`, etc.)."""
    if arr.ndim != 1 or arr.dtype.kind not in ("i", "u", "f") or arr.shape[0] < 8:
        return False
    num = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(num)):
        return False
    if not np.all(np.abs(num - np.round(num)) <= 1e-12):
        return False
    ints = np.round(num).astype(np.int64)
    if np.unique(ints).size != ints.size:
        return False
    cl = col_name.lower()
    if cl.endswith("id") or cl in _ID_NAMES:
        return True
    diffs = np.diff(ints)
    return bool(np.all(diffs == 1) and ints[0] in (0, 1))


def _infer_unit_hint(col_name: str, arr: Any) -> str:
    """Detect likely angular / periodic or count sensor columns from name and value range."""
    if hasattr(arr, "tocsr"):
        return "linear"
    if arr.dtype.kind not in ("i", "u", "f"):
        return "linear"
    fin = np.asarray(arr, dtype=np.float64)
    fin = fin[np.isfinite(fin)]
    if fin.size < 8:
        return "linear"
    cmin, cmax = float(np.min(fin)), float(np.max(fin))
    span = cmax - cmin
    cl = col_name.lower()
    if any(tok in cl for tok in ("_deg", "angle_deg", "azimuth", "heading", "yaw", "bearing", "compass")):
        if cmin >= -185.0 and cmax <= 365.0:
            return "deg"
    if any(tok in cl for tok in ("_rad", "phase_rad", "angle_rad")):
        if cmin >= -3.3 and cmax <= 6.5:
            return "rad"
    if any(tok in cl for tok in ("hour_of_day", "circadian_hr", "tod_hr")) and cmin >= 0.0 and cmax <= 24.5:
        return "periodic:24"
    if cmin >= -181.0 and cmax <= 181.0 and span > 300.0 and np.mean(np.abs(fin) > 150.0) > 0.08:
        return "deg"
    if cmin >= -0.5 and cmax <= 360.5 and span > 300.0 and np.mean((fin < 25.0) | (fin > 335.0)) > 0.08:
        return "deg"
    return "linear"


def profile_table(table: LoadedTable) -> dict[str, Any]:
    """Compute column statistics, missingness, unit hints, and suggested Observer grouping."""
    col_stats: list[dict[str, Any]] = []
    suggested_roles: dict[str, str | None] = {
        "sample_id": None,
        "y": None,
        "holdout_groups": None,
        "batch_groups": None,
        "env_groups": None,
        "baseline_prior": None,
        "timestamps": None,
    }
    feature_cols: list[str] = []
    unit_hints: dict[str, str] = {}

    # Pre-scan explicit or numeric row-ID columns first so unique text columns (`Name`) don't steal `sample_id`
    primary_id_col: str | None = None
    for col, arr in table.arrays.items():
        cl = col.lower()
        if cl in _ID_NAMES or _is_numeric_row_id(col, arr) or (cl.endswith("id") and table.column_types.get(col) == "id"):
            primary_id_col = col
            break

    for col, arr in table.arrays.items():
        cl = col.lower()
        ctype = table.column_types.get(col, "numeric")
        is_sp = hasattr(arr, "tocsr") and hasattr(arr, "nnz")
        channels = 1 if arr.ndim == 1 else int(arr.shape[1])
        is_num = is_sp or arr.dtype.kind in ("i", "u", "f", "b")

        cmin = cmean = cmax = None
        miss_pct = 0.0
        n_unique = 0
        is_constant = False
        if is_sp:
            n_tot_c = max(1, int(arr.shape[0]) * int(arr.shape[1]))
            nz = arr.data
            n_nan = int(np.sum(np.isnan(nz)))
            miss_pct = round(float(100.0 * n_nan / n_tot_c), 2)
            fin_nz = nz[np.isfinite(nz)]
            if fin_nz.size > 0:
                has_z = fin_nz.size < n_tot_c
                cmin = round(float(min(0.0, float(np.min(fin_nz))) if has_z else float(np.min(fin_nz))), 4)
                cmax = round(float(max(0.0, float(np.max(fin_nz))) if has_z else float(np.max(fin_nz))), 4)
                cmean = round(float(np.sum(fin_nz) / max(1, n_tot_c - n_nan)), 4)
                is_constant = bool((cmax - cmin) < 1e-12)
            else:
                cmin = cmean = cmax = 0.0
                is_constant = True
        elif is_num:
            num = arr.astype(np.float64)
            fin = np.isfinite(num)
            miss_pct = round(float(100.0 * (1.0 - np.mean(fin))), 2)
            if np.any(fin):
                cmin = round(float(np.nanmin(num)), 4)
                cmean = round(float(np.nanmean(num)), 4)
                cmax = round(float(np.nanmax(num)), 4)
                is_constant = bool(np.nanstd(num) < 1e-12)
            if channels == 1:
                n_unique = int(np.unique(num[fin]).size) if np.any(fin) else 0
        else:
            s_vals = [str(v).strip() for v in arr.ravel()]
            non_empty = [v for v in s_vals if v.lower() not in DEFAULT_MISSING_TOKENS]
            miss_pct = round(float(100.0 * (1.0 - len(non_empty) / max(len(s_vals), 1))), 2)
            n_unique = len(set(non_empty))
            is_constant = n_unique <= 1

        u_hint = _infer_unit_hint(col, arr) if is_num else "linear"
        unit_hints[col] = u_hint

        # Role heuristics
        assigned_role: str | None = None
        if col == primary_id_col or (primary_id_col is None and (cl in _ID_NAMES or ctype == "id")):
            if suggested_roles["sample_id"] is None:
                suggested_roles["sample_id"] = col
                assigned_role = "sample_id"
        elif cl in _TIME_NAMES or ctype == "timestamp":
            if suggested_roles["timestamps"] is None:
                suggested_roles["timestamps"] = col
                assigned_role = "timestamps"
        elif cl in _BATCH_NAMES:
            if suggested_roles["batch_groups"] is None:
                suggested_roles["batch_groups"] = col
                assigned_role = "batch_groups"
        elif cl in _HOLDOUT_NAMES:
            if suggested_roles["holdout_groups"] is None:
                suggested_roles["holdout_groups"] = col
                assigned_role = "holdout_groups"
        elif cl in _ENV_NAMES:
            if suggested_roles["env_groups"] is None:
                suggested_roles["env_groups"] = col
                assigned_role = "env_groups"
        elif cl in _BASELINE_NAMES:
            if suggested_roles["baseline_prior"] is None:
                suggested_roles["baseline_prior"] = col
                assigned_role = "baseline_prior"
        elif cl in _TARGET_NAMES:
            if suggested_roles["y"] is None:
                suggested_roles["y"] = col
                assigned_role = "target"

        if assigned_role is None and not is_constant and not cl.startswith("obs/") and not _is_numeric_row_id(col, arr):
            feature_cols.append(col)

        col_stats.append(
            {
                "name": col,
                "type": ctype,
                "channels": channels,
                "min": cmin,
                "mean": cmean,
                "max": cmax,
                "missing_pct": miss_pct,
                "n_unique": n_unique,
                "is_constant": is_constant,
                "unit_hint": u_hint,
                "suggested_role": assigned_role or ("observer_feature" if col in feature_cols else "metadata"),
            }
        )

    # Auto-group feature columns into suggested Observers:
    # 1. Multi-column matrices (e.g. .npz / .h5ad obsm/X_scgpt, obsm/X_uce, X) become individual observers.
    # 2. Prefix-grouped scalar columns (e.g. ecg_*, ppg_*, nir_*) group into observers.
    # 3. Remaining scalar columns become individual observers (capped cleanly).
    suggested_observers: list[dict[str, Any]] = []
    scalar_features: list[str] = []
    for col in feature_cols:
        arr = table.arrays[col]
        if arr.ndim == 2 and arr.shape[1] > 1:
            clean_name = col.split("/", 1)[-1] if "/" in col else col
            suggested_observers.append(
                {
                    "name": clean_name,
                    "columns": [col],
                    "unit": unit_hints.get(col, "linear"),
                    "scrub_sink": False,
                }
            )
        else:
            scalar_features.append(col)

    if scalar_features:
        # Group by "::" source prefix first (from multi-file alignment), then by "_" prefix if >= 2 groups form
        by_src: dict[str, list[str]] = defaultdict(list)
        if any("::" in c for c in scalar_features):
            for c in scalar_features:
                prefix = c.split("::", 1)[0] if "::" in c else "Table"
                by_src[prefix].append(c)
            for grp, cols in by_src.items():
                u_set = {unit_hints.get(c, "linear") for c in cols}
                suggested_observers.append(
                    {
                        "name": grp,
                        "columns": cols,
                        "unit": next(iter(u_set)) if len(u_set) == 1 else "linear",
                        "scrub_sink": False,
                    }
                )
        else:
            by_prefix: dict[str, list[str]] = defaultdict(list)
            for c in scalar_features:
                if "_" in c:
                    by_prefix[c.split("_", 1)[0]].append(c)
                else:
                    by_prefix[c].append(c)
            # Only apply prefix grouping if it yields >= 2 distinct observers and at least one group has >= 2 cols
            if len(by_prefix) >= 2 and any(len(v) >= 2 for v in by_prefix.values()):
                for grp, cols in by_prefix.items():
                    u_set = {unit_hints.get(c, "linear") for c in cols}
                    suggested_observers.append(
                        {
                            "name": grp,
                            "columns": cols,
                            "unit": next(iter(u_set)) if len(u_set) == 1 else "linear",
                            "scrub_sink": False,
                        }
                    )
            else:
                for c in scalar_features:
                    suggested_observers.append(
                        {
                            "name": c,
                            "columns": [c],
                            "unit": unit_hints.get(c, "linear"),
                            "scrub_sink": False,
                        }
                    )

    # Preview rows
    preview_cols = list(table.arrays.keys())[:8]
    sample_rows: list[dict[str, Any]] = []
    for r in range(min(6, table.n_rows)):
        row_d: dict[str, Any] = {"row": r + 1}
        for cname in preview_cols:
            arr = table.arrays[cname]
            val = arr[r, 0] if arr.ndim == 2 else arr[r]
            if isinstance(val, (float, np.floating)):
                row_d[cname] = "NaN" if not np.isfinite(val) else round(float(val), 3)
            elif isinstance(val, (int, np.integer)):
                row_d[cname] = int(val)
            else:
                row_d[cname] = str(val)
        sample_rows.append(row_d)

    # Default mode suggestion
    if suggested_roles["y"] is not None:
        y_arr = table.arrays[suggested_roles["y"]]
        if y_arr.dtype.kind == "f":
            fin_y = y_arr[np.isfinite(y_arr)]
            is_int_y = fin_y.size > 0 and bool(np.all(np.abs(fin_y - np.round(fin_y)) <= 1e-12))
            is_clf = is_int_y and int(np.unique(fin_y).size) <= 12
        else:
            is_clf = y_arr.dtype.kind not in ("i", "u") or len(np.unique(y_arr)) <= 12
        default_mode = "classification" if is_clf else "predict"
    elif suggested_roles["timestamps"] is not None:
        default_mode = "dynamics"
    elif suggested_roles["env_groups"] is not None:
        default_mode = "structure"
    else:
        default_mode = "calibrate"

    return {
        "source_name": table.source_name,
        "n_rows": table.n_rows,
        "n_columns": len(table.arrays),
        "default_mode": default_mode,
        "suggested_roles": suggested_roles,
        "suggested_observers": suggested_observers,
        "column_stats": col_stats,
        "sample_rows": sample_rows,
        "metadata": table.metadata,
    }


def resolve_column_patterns(all_columns: list[str], patterns: list[str]) -> list[str]:
    """Expand exact column names or glob patterns (e.g. `nir_*`, `obsm/X_*`) deterministically."""
    out: list[str] = []
    for pat in patterns:
        if pat in all_columns:
            if pat not in out:
                out.append(pat)
        else:
            matches = [c for c in all_columns if fnmatch.fnmatch(c, pat)]
            for m in matches:
                if m not in out:
                    out.append(m)
    return out


def build_deck_from_table(
    table: LoadedTable,
    *,
    observer_columns: dict[str, list[str]] | None = None,
    observer_units: dict[str, str] | None = None,
    field_types: dict[str, str] | None = None,
    target_cols: str | list[str] | None = None,
    holdout_col: str | None = None,
    batch_col: str | None = None,
    env_col: str | None = None,
    baseline_col: str | None = None,
    timestamp_col: str | None = None,
    sample_id_col: str | None = None,
    name: str | None = None,
) -> ObserverDeck:
    """Construct an ``ObserverDeck`` from a ``LoadedTable`` using explicit or profiled column roles."""
    prof = profile_table(table)
    roles = prof["suggested_roles"]
    all_cols = list(table.arrays.keys())
    ft_map = dict(field_types or {})
    ignored_cols = {c for c, ft in ft_map.items() if ft.strip().lower() in ("ignore", "drop")}
    explicit_id = next((c for c, ft in ft_map.items() if ft.strip().lower() == "id" and c in table.arrays), None)
    explicit_ts = next((c for c, ft in ft_map.items() if ft.strip().lower() == "timestamp" and c in table.arrays), None)

    eff_hg = holdout_col if holdout_col is not None else roles["holdout_groups"]
    eff_bg = batch_col if batch_col is not None else roles["batch_groups"]
    eff_eg = env_col if env_col is not None else roles["env_groups"]
    eff_bp = baseline_col if baseline_col is not None else roles["baseline_prior"]
    eff_ts = timestamp_col if timestamp_col is not None else (explicit_ts or roles["timestamps"])
    eff_id = sample_id_col if sample_id_col is not None else (explicit_id or roles["sample_id"])

    y_arr: np.ndarray | None = None
    t_names: list[str] | None = None
    used_target_cols: set[str] = set()
    if target_cols is not None:
        t_pats = [target_cols] if isinstance(target_cols, str) else list(target_cols)
        t_list = resolve_column_patterns(all_cols, t_pats)
        if not t_list:
            raise KeyError(f"Target column pattern(s) {t_pats!r} matched no columns in {all_cols}.")
        t_blocks = []
        for c in t_list:
            raw_t = table.arrays[c]
            if hasattr(raw_t, "toarray"):
                raw_t = np.asarray(raw_t.toarray(), dtype=np.float64)
            if raw_t.dtype.kind == "f":
                fin_t = raw_t[np.isfinite(raw_t)]
                if fin_t.size == raw_t.size and np.all(np.abs(fin_t - np.round(fin_t)) <= 1e-12) and np.unique(fin_t).size <= 12:
                    raw_t = np.round(raw_t).astype(np.int64)
            t_blocks.append(raw_t[:, None] if raw_t.ndim == 1 else raw_t)
        y_arr = t_blocks[0][:, 0] if (len(t_blocks) == 1 and t_blocks[0].shape[1] == 1) else np.hstack(t_blocks)
        t_names = t_list
        used_target_cols.update(t_list)
    elif roles["y"] is not None and observer_columns is None:
        yc = roles["y"]
        raw_y = table.arrays[yc]
        if raw_y.dtype.kind == "f":
            fin_y = raw_y[np.isfinite(raw_y)]
            if fin_y.size == raw_y.size and np.all(np.abs(fin_y - np.round(fin_y)) <= 1e-12) and np.unique(fin_y).size <= 12:
                raw_y = np.round(raw_y).astype(np.int64)
        y_arr = raw_y
        t_names = [yc]
        used_target_cols.add(yc)

    observers: dict[str, np.ndarray] = {}
    ch_names: dict[str, list[str]] = {}
    obs_specs: dict[str, ObserverSpec] = {}
    u_map = observer_units or {}

    def _unit_from_ft(col_list: list[str], fallback: str) -> tuple[str, list[str] | None]:
        ch_u: list[str] = []
        any_periodic = False
        for c in col_list:
            ft_c = ft_map.get(c, "").strip().lower()
            u_c = ft_c if (ft_c in ("deg", "rad") or ft_c.startswith("periodic:")) else "linear"
            if u_c != "linear":
                any_periodic = True
            blk_c, _ = encode_column_to_matrix(c, table.arrays[c], field_type=ft_map.get(c), table_channel_names=table.channel_names.get(c))
            ch_u.extend([u_c] * blk_c.shape[1])
        if not any_periodic:
            return fallback, None
        if len(set(ch_u)) == 1:
            return ch_u[0], None
        return "linear", ch_u

    def _hstack_blocks(blocks: list[Any]) -> Any:
        if len(blocks) == 1:
            return blocks[0]
        if any(hasattr(b, "tocsr") for b in blocks):
            from scipy import sparse

            return sparse.hstack([b if hasattr(b, "tocsr") else sparse.csr_matrix(b) for b in blocks], format="csr")
        return np.hstack(blocks)

    if observer_columns is not None:
        for obs_name, pats in observer_columns.items():
            cols = [c for c in resolve_column_patterns(all_cols, pats) if c not in ignored_cols]
            if not cols:
                raise KeyError(f"Observer {obs_name!r} pattern(s) {pats!r} matched no columns.")
            blocks = []
            cnames: list[str] = []
            for c in cols:
                blk, cn = encode_column_to_matrix(
                    c, table.arrays[c], field_type=ft_map.get(c), table_channel_names=table.channel_names.get(c)
                )
                blocks.append(blk)
                cnames.extend(cn)
            observers[obs_name] = _hstack_blocks(blocks)
            ch_names[obs_name] = cnames
            u_def, ch_u_opt = _unit_from_ft(cols, u_map.get(obs_name, "auto"))
            obs_specs[obs_name] = ObserverSpec(
                name=obs_name,
                unit=u_map.get(obs_name, u_def),
                channel_units=ch_u_opt,
                channel_names=cnames,
            )
    else:
        reserved = used_target_cols | ignored_cols | {x for x in (eff_id, eff_hg, eff_bg, eff_eg, eff_bp, eff_ts) if x}
        cand_cols = [c for c in all_cols if c not in reserved]
        # Include any column explicitly typed in `field_types` even if profiler had skipped it
        suggested_map = {str(it["name"]): [c for c in it["columns"] if c not in reserved] for it in prof["suggested_observers"]}
        covered = {c for cols in suggested_map.values() for c in cols}
        for c in cand_cols:
            if c in ft_map and c not in covered:
                suggested_map[c] = [c]
        for obs_name, cols in suggested_map.items():
            if not cols:
                continue
            blocks = []
            cnames = []
            for c in cols:
                blk, cn = encode_column_to_matrix(
                    c, table.arrays[c], field_type=ft_map.get(c), table_channel_names=table.channel_names.get(c)
                )
                blocks.append(blk)
                cnames.extend(cn)
            observers[obs_name] = _hstack_blocks(blocks)
            ch_names[obs_name] = cnames
            u_def, ch_u_opt = _unit_from_ft(cols, u_map.get(obs_name, "auto"))
            obs_specs[obs_name] = ObserverSpec(
                name=obs_name,
                unit=u_map.get(obs_name, u_def),
                channel_units=ch_u_opt,
                channel_names=cnames,
            )

    if not observers:
        raise ValueError(f"No numeric observer columns found in {table.source_name!r}.")

    return ObserverDeck(
        observers=observers,
        y=y_arr,
        target_names=t_names,
        sample_ids=table.arrays[eff_id] if (eff_id and eff_id in table.arrays) else None,
        holdout_groups=table.arrays[eff_hg] if (eff_hg and eff_hg in table.arrays) else None,
        batch_groups=table.arrays[eff_bg] if (eff_bg and eff_bg in table.arrays) else None,
        env_groups=table.arrays[eff_eg] if (eff_eg and eff_eg in table.arrays) else None,
        baseline_prior=table.arrays[eff_bp] if (eff_bp and eff_bp in table.arrays) else None,
        timestamps=table.arrays[eff_ts] if (eff_ts and eff_ts in table.arrays) else None,
        observer_specs=obs_specs,
        channel_names=ch_names,
        metadata={"profile": prof},
        name=name or table.source_name,
    )
