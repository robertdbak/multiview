"""Multi-file dataset alignment: row-index, sample-ID join, and nearest-timestamp (`asof`) alignment."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ..spec import ObserverDeck, ObserverSpec
from .loaders import LoadedTable, load_file

JoinMode = Literal["row", "id", "asof"]


@dataclass
class AlignmentReport:
    """Audit trail of how multiple observer files were aligned into one ``LoadedTable``."""

    mode: JoinMode
    n_input_files: int
    n_aligned_rows: int
    per_source_rows: dict[str, int]
    dropped_rows: dict[str, int] = field(default_factory=dict)
    duplicate_keys_collapsed: dict[str, int] = field(default_factory=dict)
    median_time_offset_sec: float | None = None
    max_time_offset_sec: float | None = None
    warnings: list[str] = field(default_factory=list)


def _norm_key_array(arr: np.ndarray) -> list[str]:
    flat = np.asarray(arr).ravel()
    out: list[str] = []
    for v in flat:
        if isinstance(v, (float, np.floating)):
            if np.isfinite(v) and float(v).is_integer():
                out.append(str(int(v)))
            else:
                out.append(str(v))
        else:
            out.append(str(v).strip())
    return out


def align_tables_by_id(
    tables: Mapping[str, LoadedTable],
    *,
    join_on: str | Mapping[str, str],
    how: Literal["inner", "outer"] = "inner",
) -> tuple[LoadedTable, AlignmentReport]:
    """Join multiple observer tables on a shared Sample ID column (inner or outer with NaN MAR)."""
    if not tables:
        raise ValueError("Provide at least one table to align.")
    names = list(tables.keys())
    per_src_rows = {k: t.n_rows for k, t in tables.items()}
    key_col_map = {k: (join_on if isinstance(join_on, str) else join_on[k]) for k in names}

    key_index_maps: dict[str, dict[str, int]] = {}
    ordered_keys_per_src: dict[str, list[str]] = {}
    dup_counts: dict[str, int] = {}
    warnings: list[str] = []

    for src, tbl in tables.items():
        kcol = key_col_map[src]
        if kcol not in tbl.arrays:
            raise KeyError(f"Join column {kcol!r} not found in source {src!r} (available: {list(tbl.arrays)}).")
        raw_keys = _norm_key_array(tbl.arrays[kcol])
        seen: dict[str, int] = {}
        dups = 0
        ordered: list[str] = []
        for idx, k in enumerate(raw_keys):
            if k in seen:
                dups += 1
            else:
                seen[k] = idx
                ordered.append(k)
        key_index_maps[src] = seen
        ordered_keys_per_src[src] = ordered
        dup_counts[src] = dups
        if dups > 0:
            warnings.append(f"Source {src!r} had {dups} duplicate ID(s) on {kcol!r}; kept first occurrence.")

    if how == "inner":
        common_set = set(ordered_keys_per_src[names[0]])
        for src in names[1:]:
            common_set &= set(ordered_keys_per_src[src])
        aligned_ids = [k for k in ordered_keys_per_src[names[0]] if k in common_set]
    elif how == "outer":
        seen_all: set[str] = set()
        aligned_ids = []
        for src in names:
            for k in ordered_keys_per_src[src]:
                if k not in seen_all:
                    seen_all.add(k)
                    aligned_ids.append(k)
    else:
        raise ValueError(f"Unsupported join strategy {how!r}; expected 'inner' or 'outer'.")

    if not aligned_ids:
        raise ValueError(f"ID join on {join_on!r} produced 0 matching rows across {names}.")

    n_out = len(aligned_ids)
    merged_arrays: dict[str, np.ndarray] = {"sample_id": np.array(aligned_ids, dtype=object)}
    merged_types: dict[str, str] = {"sample_id": "id"}
    dropped: dict[str, int] = {}

    for src, tbl in tables.items():
        kcol = key_col_map[src]
        kmap = key_index_maps[src]
        matched_cnt = sum(1 for sid in aligned_ids if sid in kmap)
        dropped[src] = max(0, len(ordered_keys_per_src[src]) - matched_cnt)
        prefix = f"{src}::" if len(tables) > 1 else ""
        for col, arr in tbl.arrays.items():
            if col == kcol:
                continue
            out_col = f"{prefix}{col}" if (prefix and col in merged_arrays or len(tables) > 1) else col
            # Preserve clean column name if it's a single matrix matching the source name
            if len(tbl.arrays) == 2 and col == src:
                out_col = src
            if hasattr(arr, "toarray"):
                arr = np.asarray(arr.toarray(), dtype=np.float64)
            if arr.dtype.kind in ("i", "u", "f", "b"):
                if arr.ndim == 1:
                    buf = np.full(n_out, np.nan, dtype=np.float64)
                    for r_i, sid in enumerate(aligned_ids):
                        src_i = kmap.get(sid)
                        if src_i is not None:
                            buf[r_i] = float(arr[src_i])
                else:
                    buf = np.full((n_out, arr.shape[1]), np.nan, dtype=np.float64)
                    for r_i, sid in enumerate(aligned_ids):
                        src_i = kmap.get(sid)
                        if src_i is not None:
                            buf[r_i] = arr[src_i]
                merged_arrays[out_col] = buf
            else:
                buf_o = np.full(n_out, "", dtype=object)
                for r_i, sid in enumerate(aligned_ids):
                    src_i = kmap.get(sid)
                    if src_i is not None:
                        buf_o[r_i] = arr[src_i]
                merged_arrays[out_col] = buf_o
            merged_types[out_col] = tbl.column_types.get(col, "numeric")

    report = AlignmentReport(
        mode="id",
        n_input_files=len(tables),
        n_aligned_rows=n_out,
        per_source_rows=per_src_rows,
        dropped_rows=dropped,
        duplicate_keys_collapsed=dup_counts,
        warnings=warnings,
    )
    return (
        LoadedTable(
            source_name="+".join(names),
            n_rows=n_out,
            arrays=merged_arrays,
            column_types=merged_types,
            metadata={"alignment": report.__dict__, "sources": names},
        ),
        report,
    )


def align_tables_by_timestamp(
    tables: Mapping[str, LoadedTable],
    *,
    time_col: str | Mapping[str, str],
    tolerance_sec: float = 1.0,
    reference: str | None = None,
) -> tuple[LoadedTable, AlignmentReport]:
    """Nearest-timestamp (`asof`) alignment across asynchronous instrument logs within `tolerance_sec`."""
    if not tables:
        raise ValueError("Provide at least one table to align.")
    names = list(tables.keys())
    ref_name = reference or names[0]
    if ref_name not in tables:
        raise KeyError(f"Reference clock source {ref_name!r} not in {names}.")
    per_src_rows = {k: t.n_rows for k, t in tables.items()}
    tcol_map = {k: (time_col if isinstance(time_col, str) else time_col[k]) for k in names}

    sorted_times: dict[str, np.ndarray] = {}
    sorted_orders: dict[str, np.ndarray] = {}
    for src, tbl in tables.items():
        tc = tcol_map[src]
        if tc not in tbl.arrays:
            raise KeyError(f"Timestamp column {tc!r} not found in source {src!r}.")
        t_raw = np.asarray(tbl.arrays[tc], dtype=np.float64).ravel()
        fin = np.flatnonzero(np.isfinite(t_raw))
        if fin.size == 0:
            raise ValueError(f"Timestamp column {tc!r} in {src!r} has no finite values.")
        order = fin[np.argsort(t_raw[fin], kind="mergesort")]
        sorted_times[src] = t_raw[order]
        sorted_orders[src] = order

    t_ref = sorted_times[ref_name]
    matched_idx: dict[str, np.ndarray] = {ref_name: sorted_orders[ref_name]}
    valid_mask = np.ones(t_ref.shape[0], dtype=bool)
    all_offsets: list[np.ndarray] = []

    for src in names:
        if src == ref_name:
            continue
        t_other = sorted_times[src]
        pos = np.searchsorted(t_other, t_ref, side="left")
        idx_r = np.clip(pos, 0, t_other.size - 1)
        idx_l = np.clip(pos - 1, 0, t_other.size - 1)
        diff_r = np.abs(t_other[idx_r] - t_ref)
        diff_l = np.abs(t_other[idx_l] - t_ref)
        use_l = diff_l <= diff_r
        best_pos = np.where(use_l, idx_l, idx_r)
        best_diff = np.where(use_l, diff_l, diff_r)
        valid_mask &= best_diff <= float(tolerance_sec)
        matched_idx[src] = sorted_orders[src][best_pos]
        all_offsets.append(best_diff)

    keep = np.flatnonzero(valid_mask)
    if keep.size == 0:
        raise ValueError(
            f"Timestamp alignment within ±{tolerance_sec:g}s matched 0 rows across {names}. "
            "Increase tolerance_sec or check clock units (seconds vs milliseconds)."
        )

    n_out = int(keep.size)
    merged_arrays: dict[str, np.ndarray] = {"timestamp": t_ref[keep]}
    merged_types: dict[str, str] = {"timestamp": "timestamp"}
    dropped: dict[str, int] = {}

    for src, tbl in tables.items():
        tc = tcol_map[src]
        sel = matched_idx[src][keep]
        dropped[src] = max(0, tbl.n_rows - n_out)
        for col, arr in tbl.arrays.items():
            if col == tc:
                continue
            out_col = f"{src}::{col}" if len(tables) > 1 else col
            merged_arrays[out_col] = arr[sel]
            merged_types[out_col] = tbl.column_types.get(col, "numeric")

    offsets_flat = np.concatenate([o[keep] for o in all_offsets]) if all_offsets else np.zeros(1)
    med_off = float(np.median(offsets_flat))
    max_off = float(np.max(offsets_flat))

    report = AlignmentReport(
        mode="asof",
        n_input_files=len(tables),
        n_aligned_rows=n_out,
        per_source_rows=per_src_rows,
        dropped_rows=dropped,
        median_time_offset_sec=round(med_off, 6),
        max_time_offset_sec=round(max_off, 6),
    )
    return (
        LoadedTable(
            source_name="+".join(names),
            n_rows=n_out,
            arrays=merged_arrays,
            column_types=merged_types,
            metadata={"alignment": report.__dict__, "sources": names},
        ),
        report,
    )


def align_tables_by_row(tables: Mapping[str, LoadedTable]) -> tuple[LoadedTable, AlignmentReport]:
    """Combine multiple observer tables assuming identical row order and equal row counts."""
    if not tables:
        raise ValueError("Provide at least one table to align.")
    names = list(tables.keys())
    per_src_rows = {k: t.n_rows for k, t in tables.items()}
    n_ref = tables[names[0]].n_rows
    for src, tbl in tables.items():
        if tbl.n_rows != n_ref:
            raise ValueError(
                f"Row-count mismatch in row alignment: {names[0]!r} has {n_ref} rows, {src!r} has {tbl.n_rows}. "
                "Use join_on=<sample_id_col> or time_col=<timestamp_col> to align unequal files."
            )

    merged_arrays: dict[str, np.ndarray] = {}
    merged_types: dict[str, str] = {}
    for src, tbl in tables.items():
        for col, arr in tbl.arrays.items():
            out_col = col if (len(tables) == 1 or col not in merged_arrays and len(tbl.arrays) == 1) else f"{src}::{col}"
            if len(tables) > 1 and len(tbl.arrays) == 1:
                out_col = src
            merged_arrays[out_col] = arr
            merged_types[out_col] = tbl.column_types.get(col, "numeric")

    report = AlignmentReport(
        mode="row",
        n_input_files=len(tables),
        n_aligned_rows=n_ref,
        per_source_rows=per_src_rows,
        dropped_rows={k: 0 for k in names},
    )
    return (
        LoadedTable(
            source_name="+".join(names),
            n_rows=n_ref,
            arrays=merged_arrays,
            column_types=merged_types,
            metadata={"alignment": report.__dict__, "sources": names},
        ),
        report,
    )


def load_files(
    sources: str | Path | Mapping[str, str | Path],
    *,
    targets: str | Path | None = None,
    target_cols: str | list[str] | None = None,
    join_on: str | Mapping[str, str] | None = None,
    join_how: Literal["inner", "outer"] = "inner",
    time_col: str | Mapping[str, str] | None = None,
    tolerance_sec: float = 1.0,
    holdout_col: str | None = None,
    batch_col: str | None = None,
    env_col: str | None = None,
    baseline_col: str | None = None,
    timestamp_col: str | None = None,
    sample_id_col: str | None = None,
    name: str | None = None,
) -> ObserverDeck:
    """High-level scientist loader: read one or multiple observer files into an aligned ``ObserverDeck``."""
    if isinstance(sources, (str, Path)):
        tbl = load_file(sources)
        from .profile import build_deck_from_table

        return build_deck_from_table(
            tbl,
            target_cols=target_cols,
            holdout_col=holdout_col,
            batch_col=batch_col,
            env_col=env_col,
            baseline_col=baseline_col,
            timestamp_col=timestamp_col,
            sample_id_col=sample_id_col,
            name=name or Path(sources).stem,
        )

    loaded: dict[str, LoadedTable] = {obs_name: load_file(path) for obs_name, path in sources.items()}
    obs_names = list(loaded.keys())
    if targets is not None:
        loaded["__targets__"] = load_file(targets)

    if join_on is not None:
        merged, rep = align_tables_by_id(loaded, join_on=join_on, how=join_how)
    elif time_col is not None:
        merged, rep = align_tables_by_timestamp(loaded, time_col=time_col, tolerance_sec=tolerance_sec)
    else:
        merged, rep = align_tables_by_row(loaded)

    def _find_col(col: str | None) -> np.ndarray | None:
        if not col:
            return None
        for cand in (col, f"__targets__::{col}", *(f"{o}::{col}" for o in obs_names)):
            if cand in merged.arrays:
                return merged.arrays[cand]
        raise KeyError(f"Column {col!r} not found after alignment (available: {list(merged.arrays)}).")

    reserved_cols: set[str] = {"sample_id", "timestamp"}
    for c in (holdout_col, batch_col, env_col, baseline_col, timestamp_col):
        if c:
            reserved_cols.add(c)
            reserved_cols.add(f"__targets__::{c}")
            for o in obs_names:
                reserved_cols.add(f"{o}::{c}")

    y_arr: np.ndarray | None = None
    t_names: list[str] | None = None
    if target_cols is not None:
        t_list = [target_cols] if isinstance(target_cols, str) else list(target_cols)
        t_blocks = []
        for tc in t_list:
            arr = _find_col(tc)
            assert arr is not None
            t_blocks.append(arr[:, None] if arr.ndim == 1 else arr)
            reserved_cols.add(tc)
            reserved_cols.add(f"__targets__::{tc}")
            for o in obs_names:
                reserved_cols.add(f"{o}::{tc}")
        y_arr = t_blocks[0][:, 0] if (len(t_blocks) == 1 and t_blocks[0].shape[1] == 1) else np.hstack(t_blocks)
        t_names = t_list
    elif "__targets__" in loaded:
        t_cols = [
            c
            for c in merged.arrays
            if c.startswith("__targets__::") and c not in reserved_cols and merged.column_types.get(c) in ("numeric", "categorical")
        ]
        if t_cols:
            t_blocks = [merged.arrays[c][:, None] if merged.arrays[c].ndim == 1 else merged.arrays[c] for c in t_cols]
            y_arr = t_blocks[0][:, 0] if (len(t_blocks) == 1 and t_blocks[0].shape[1] == 1) else np.hstack(t_blocks)
            t_names = [c.split("::", 1)[1] for c in t_cols]
            reserved_cols.update(t_cols)

    observers: dict[str, np.ndarray] = {}
    ch_names: dict[str, list[str]] = {}
    obs_specs: dict[str, ObserverSpec] = {}
    for o in obs_names:
        if o in merged.arrays and hasattr(merged.arrays[o], "tocsr"):
            sp_m = merged.arrays[o].tocsr().astype(np.float64)
            observers[o] = sp_m
            ch_names[o] = [f"{o}[{j}]" for j in range(sp_m.shape[1])]
        elif o in merged.arrays and merged.arrays[o].dtype.kind in ("i", "u", "f", "b"):
            mat = np.asarray(merged.arrays[o], dtype=np.float64)
            mat = mat[:, None] if mat.ndim == 1 else mat
            observers[o] = mat
            ch_names[o] = [f"{o}[{j}]" for j in range(mat.shape[1])]
        else:
            from .profile import encode_column_to_matrix

            o_cols = [
                c
                for c in merged.arrays
                if c.startswith(f"{o}::") and c not in reserved_cols
            ]
            if not o_cols:
                raise ValueError(f"Observer source {o!r} had no feature columns after alignment.")
            blocks = []
            names_j: list[str] = []
            for c in o_cols:
                short_name = c.split("::", 1)[1]
                blk, cn = encode_column_to_matrix(short_name, merged.arrays[c])
                blocks.append(blk)
                names_j.extend(cn)
            observers[o] = np.hstack(blocks)
            ch_names[o] = names_j
        obs_specs[o] = ObserverSpec(name=o, channel_names=ch_names[o])

    ts_arr = _find_col(timestamp_col) if timestamp_col else merged.arrays.get("timestamp")
    return ObserverDeck(
        observers=observers,
        y=y_arr,
        target_names=t_names,
        sample_ids=merged.arrays.get("sample_id"),
        holdout_groups=_find_col(holdout_col),
        batch_groups=_find_col(batch_col),
        env_groups=_find_col(env_col),
        baseline_prior=_find_col(baseline_col),
        timestamps=ts_arr,
        observer_specs=obs_specs,
        channel_names=ch_names,
        metadata={"alignment": rep.__dict__},
        name=name or "+".join(obs_names),
    )
