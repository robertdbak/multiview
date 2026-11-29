"""In-memory session store for Observer Lab datasets, fitted models, and scored-data downloads."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..checks.hygiene import inspect_raw_data_hygiene
from ..engine import ObserverModel
from ..io import (
    LoadedTable,
    align_tables_by_id,
    align_tables_by_row,
    align_tables_by_timestamp,
    load_bytes,
    profile_table,
)
from ..presets import PresetStudy, load_preset
from ..spec import ObserverDeck, ObserverReport
from .schemas import ObserverConfigPayload, SessionSummaryResponse


@dataclass
class LabSession:
    session_id: str
    source_name: str
    title: str
    subtitle: str
    scientific_story: str
    domain: str
    default_mode: str
    recommended_cv: str
    table: LoadedTable
    suggested_observers: list[ObserverConfigPayload]
    suggested_targets: list[str] = field(default_factory=list)
    suggested_holdout_groups: str | None = None
    suggested_batch_groups: str | None = None
    suggested_env_groups: str | None = None
    suggested_baseline_prior: str | None = None
    suggested_timestamps: str | None = None
    suggested_sample_id: str | None = None
    target_description: str = ""
    observer_descriptions: dict[str, str] = field(default_factory=dict)
    alignment_info: dict[str, Any] | None = None
    last_report: ObserverReport | None = None
    last_model: ObserverModel | None = None
    last_deck: ObserverDeck | None = None
    holdout_deck: ObserverDeck | None = None
    holdout_description: str = ""
    scored_runs: list[dict[str, Any]] = field(default_factory=list)
    scored_downloads: dict[str, tuple[str, str, bytes]] = field(default_factory=dict)  # job_id -> (filename, media_type, bytes)

    def to_summary(self) -> SessionSummaryResponse:
        prof = profile_table(self.table)
        shapes = {
            k: ([int(v.shape[0]), 1] if v.ndim == 1 else [int(v.shape[0]), int(v.shape[1])])
            for k, v in self.table.arrays.items()
        }
        # Instant V00 raw-data / anti-preprocessing check on suggested observers right on load
        raw_obs_preview: dict[str, np.ndarray] = {}
        raw_ch_preview: dict[str, list[str]] = {}
        for ocfg in self.suggested_observers:
            blocks = []
            chs: list[str] = []
            for col in ocfg.columns:
                if col in self.table.arrays:
                    a = self.table.arrays[col]
                    if a.dtype.kind in ("i", "u", "f", "b"):
                        arr2 = np.asarray(a, dtype=np.float64)
                        if arr2.ndim == 1:
                            blocks.append(arr2[:, None])
                            chs.append(col)
                        else:
                            blocks.append(arr2)
                            chs.extend(self.table.channel_names.get(col) or [f"{col}[{j}]" for j in range(arr2.shape[1])])
            if blocks:
                raw_obs_preview[ocfg.name] = np.hstack(blocks)
                raw_ch_preview[ocfg.name] = chs
        raw_hygiene = inspect_raw_data_hygiene(raw_obs_preview, channel_names=raw_ch_preview) if raw_obs_preview else None
        return SessionSummaryResponse(
            session_id=self.session_id,
            source_name=self.source_name,
            title=self.title,
            subtitle=self.subtitle,
            scientific_story=self.scientific_story,
            domain=self.domain,
            default_mode=self.default_mode,
            recommended_cv=self.recommended_cv,
            n_rows=self.table.n_rows,
            available_arrays=shapes,
            suggested_observers=self.suggested_observers,
            suggested_targets=self.suggested_targets,
            suggested_holdout_groups=self.suggested_holdout_groups,
            suggested_batch_groups=self.suggested_batch_groups,
            suggested_env_groups=self.suggested_env_groups,
            suggested_baseline_prior=self.suggested_baseline_prior,
            suggested_timestamps=self.suggested_timestamps,
            suggested_sample_id=self.suggested_sample_id,
            extra_meta={
                "target_description": self.target_description,
                "observer_descriptions": self.observer_descriptions,
                "column_stats": prof["column_stats"],
                "sample_rows": prof["sample_rows"],
                "alignment": self.alignment_info,
                "holdout_available": self.holdout_deck is not None,
                "holdout_n_rows": int(self.holdout_deck.n_samples) if self.holdout_deck is not None else 0,
                "holdout_description": self.holdout_description,
                "holdout_has_targets": bool(self.holdout_deck is not None and self.holdout_deck.y is not None),
                "raw_data_hygiene": raw_hygiene,
            },
        )


class LabSessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, LabSession] = {}

    def get(self, session_id: str) -> LabSession:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session_id: {session_id!r}")
        return self._sessions[session_id]

    def create_from_preset(self, preset_id: str) -> LabSession:
        ps: PresetStudy = load_preset(preset_id)
        deck = ps.deck
        arrays: dict[str, np.ndarray] = {}
        col_types: dict[str, str] = {}
        obs_cfgs: list[ObserverConfigPayload] = []

        for oname, oarr in deck.observers.items():
            if hasattr(oarr, "tocsr"):
                sp_m = oarr.tocsr().astype(np.float64)
                arrays[oname] = sp_m
                col_types[oname] = "matrix"
                assigned = [oname]
            else:
                mat = np.asarray(oarr, dtype=np.float64)
                if mat.ndim == 1:
                    mat = mat[:, None]
                ch_names = deck.channel_names.get(oname)
                if ch_names and len(ch_names) == mat.shape[1] and mat.shape[1] <= 12:
                    for j, cname in enumerate(ch_names):
                        arrays[cname] = mat[:, j]
                        col_types[cname] = "numeric"
                    assigned = list(ch_names)
                else:
                    arrays[oname] = mat
                    col_types[oname] = "matrix" if mat.shape[1] > 1 else "numeric"
                    assigned = [oname]
            ospec = deck.observer_specs.get(oname)
            obs_cfgs.append(
                ObserverConfigPayload(
                    name=oname,
                    columns=assigned,
                    unit=ospec.unit if ospec is not None else "linear",
                    scrub_sink="false",
                )
            )

        target_cols: list[str] = []
        if deck.y is not None:
            y_arr = np.asarray(deck.y)
            if y_arr.ndim == 2 and y_arr.shape[1] > 1:
                t_names = deck.target_names or [f"target_{j}" for j in range(y_arr.shape[1])]
                for j, tn in enumerate(t_names):
                    arrays[tn] = y_arr[:, j]
                    col_types[tn] = "numeric"
                    target_cols.append(tn)
            else:
                tn = (deck.target_names or ["target_y"])[0]
                arrays[tn] = y_arr.ravel()
                col_types[tn] = "numeric" if y_arr.dtype.kind in ("i", "u", "f") else "categorical"
                target_cols = [tn]

        def _put_meta(name: str, val: Any, ctype: str = "categorical") -> str | None:
            if val is None:
                return None
            if name not in arrays:
                arrays[name] = np.asarray(val)
                col_types[name] = ctype
            return name

        sid_col = _put_meta("sample_id", deck.sample_ids, "id")
        hg_col = _put_meta("holdout_group", deck.holdout_groups, "categorical")
        bg_col = _put_meta("batch_id", deck.batch_groups, "categorical")
        eg_col = _put_meta("condition_id", deck.env_groups, "categorical")
        bp_col = _put_meta("baseline_prior", deck.baseline_prior, "numeric")
        ts_col = _put_meta("time_sec", deck.timestamps, "timestamp")

        tbl = LoadedTable(
            source_name=f"preset:{preset_id}",
            n_rows=deck.n_samples,
            arrays=arrays,
            column_types=col_types,
            channel_names=dict(deck.channel_names),
        )
        sid = uuid.uuid4().hex[:12]
        sess = LabSession(
            session_id=sid,
            source_name=f"preset:{preset_id}",
            title=ps.title,
            subtitle=ps.subtitle,
            scientific_story=ps.scientific_story,
            domain=ps.domain,
            default_mode=ps.default_mode,
            recommended_cv=ps.recommended_cv,
            table=tbl,
            suggested_observers=obs_cfgs,
            suggested_targets=target_cols,
            suggested_holdout_groups=hg_col,
            suggested_batch_groups=bg_col,
            suggested_env_groups=eg_col,
            suggested_baseline_prior=bp_col,
            suggested_timestamps=ts_col,
            suggested_sample_id=sid_col,
            target_description=ps.target_description,
            observer_descriptions=dict(ps.observer_descriptions),
            holdout_deck=ps.holdout_deck,
            holdout_description=ps.holdout_description,
        )
        self._sessions[sid] = sess
        return sess

    def create_from_uploads(
        self,
        uploads: list[tuple[str, bytes]],
        *,
        join_mode: str = "auto",
        join_on: str | None = None,
        time_col: str | None = None,
        tolerance_sec: float = 1.0,
    ) -> LabSession:
        if not uploads:
            raise ValueError("Upload at least one dataset file.")

        alignment_info: dict[str, Any] | None = None
        if len(uploads) == 1:
            fname, raw = uploads[0]
            tbl = load_bytes(fname, raw)
            title = f"Uploaded Dataset: {fname}"
            src_label = f"upload:{fname}"
        else:
            tables: dict[str, LoadedTable] = {}
            for fname, raw in uploads:
                stem = Path(fname).stem
                key = stem if stem not in tables else f"{stem}_{len(tables)}"
                tables[key] = load_bytes(fname, raw)

            eff_mode = join_mode
            if eff_mode == "auto":
                if join_on:
                    eff_mode = "id"
                elif time_col:
                    eff_mode = "asof"
                else:
                    # Auto-detect common sample_id or timestamp column across files
                    common = set.intersection(*(set(t.arrays.keys()) for t in tables.values()))
                    id_cand = next((c for c in common if c.lower() in ("sample_id", "id", "cell_id", "obs_id", "barcode")), None)
                    ts_cand = next((c for c in common if c.lower() in ("timestamp", "time", "time_sec", "datetime")), None)
                    if id_cand:
                        eff_mode, join_on = "id", id_cand
                    elif ts_cand:
                        eff_mode, time_col = "asof", ts_cand
                    else:
                        eff_mode = "row"

            if eff_mode == "id":
                if not join_on:
                    raise ValueError("Specify join_on column name for Sample-ID multi-file alignment.")
                tbl, rep = align_tables_by_id(tables, join_on=join_on, how="inner")
            elif eff_mode == "asof":
                if not time_col:
                    raise ValueError("Specify time_col name for Nearest-Timestamp (asof) multi-file alignment.")
                tbl, rep = align_tables_by_timestamp(tables, time_col=time_col, tolerance_sec=tolerance_sec)
            else:
                tbl, rep = align_tables_by_row(tables)
            alignment_info = rep.__dict__
            title = f"Aligned Multi-File Study ({len(uploads)} files)"
            src_label = "upload:" + "+".join(fn for fn, _ in uploads)

        prof = profile_table(tbl)
        roles = prof["suggested_roles"]
        obs_cfgs = [
            ObserverConfigPayload(
                name=ob["name"],
                columns=ob["columns"],
                unit=ob.get("unit", "linear"),
                scrub_sink="true" if ob.get("scrub_sink") is True else ("auto" if ob.get("scrub_sink") == "auto" else "false"),
            )
            for ob in prof["suggested_observers"]
        ]
        sid = uuid.uuid4().hex[:12]
        sess = LabSession(
            session_id=sid,
            source_name=src_label,
            title=title,
            subtitle=f"{tbl.n_rows} aligned samples across {len(tbl.arrays)} columns/matrices.",
            scientific_story="User-uploaded scientific dataset. Verify Observer assignments and click 'Calibrate & Audit Observers'.",
            domain="Custom Scientific Data",
            default_mode=prof["default_mode"],
            recommended_cv="holdout",
            table=tbl,
            suggested_observers=obs_cfgs,
            suggested_targets=[roles["y"]] if roles["y"] else [],
            suggested_holdout_groups=roles["holdout_groups"],
            suggested_batch_groups=roles["batch_groups"],
            suggested_env_groups=roles["env_groups"],
            suggested_baseline_prior=roles["baseline_prior"],
            suggested_timestamps=roles["timestamps"],
            suggested_sample_id=roles["sample_id"],
            alignment_info=alignment_info,
        )
        self._sessions[sid] = sess
        return sess


GLOBAL_LAB_STORE = LabSessionStore()
