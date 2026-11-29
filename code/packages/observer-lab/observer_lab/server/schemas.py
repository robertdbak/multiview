"""Pydantic request and response schemas for Observer Lab FastAPI server."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ObserverConfigPayload(BaseModel):
    name: str
    columns: list[str]
    unit: str = "linear"
    scale_policy: Literal["per_channel", "isotropic", "poisson_shot"] = "per_channel"
    exposure: Literal["none", "row_sum", "cp10k"] = "none"
    scrub_sink: Literal["auto", "true", "false"] = "false"


class SessionSummaryResponse(BaseModel):
    session_id: str
    source_name: str
    title: str
    subtitle: str
    scientific_story: str
    domain: str
    default_mode: str
    recommended_cv: str = "holdout"
    n_rows: int
    available_arrays: dict[str, list[int]]
    suggested_observers: list[ObserverConfigPayload]
    suggested_targets: list[str] = Field(default_factory=list)
    suggested_holdout_groups: str | None = None
    suggested_batch_groups: str | None = None
    suggested_env_groups: str | None = None
    suggested_baseline_prior: str | None = None
    suggested_timestamps: str | None = None
    suggested_sample_id: str | None = None
    extra_meta: dict[str, Any] = Field(default_factory=dict)


class AuditRequestPayload(BaseModel):
    session_id: str
    study_name: str = "observer_study"
    mode: Literal["calibrate", "translate", "predict", "regression", "classification", "structure", "dynamics"] = "predict"
    observers: list[ObserverConfigPayload]
    target_columns: list[str] = Field(default_factory=list)
    holdout_groups_column: str | None = None
    batch_groups_column: str | None = None
    env_groups_column: str | None = None
    baseline_prior_column: str | None = None
    timestamps_column: str | None = None
    backend: Literal["auto", "cpu", "cuda"] = "auto"
    nan_policy: Literal["auto", "raise", "marginalize"] = "auto"
    k_shared: int | Literal["auto"] = "auto"
    allow_joint: Literal["auto", "force_false", "force_true"] = "auto"
    allow_harmonic: Literal["auto", "force_linear", "force_harmonic"] = "auto"
    allow_student_t: Literal["auto", "force_gaussian", "force_student_t"] = "auto"
    student_t_candidate_df: float = 4.0
    cv_strategy: Literal["none", "holdout", "kfold", "group_kfold", "logo", "walk_forward"] = "holdout"
    cv_folds: int = 5
    test_fraction: float = 0.25
    enforce_raw_data: bool = True


class ScoreHoldoutPayload(BaseModel):
    session_id: str
    operation: Literal["predict", "translate", "denoise"] = "predict"
    target_observer: str | None = None
    active_observers: list[str] | None = None
    solo_glasses: bool = True


class FaultSimulatePayload(BaseModel):
    session_id: str
    active_observers: list[str]
    glitch_observer: str | None = None
    glitch_sigma: float = 0.0
    regime_shift_sigma: float = 0.0
    max_points: int = 120


class InterveneRequestPayload(BaseModel):
    session_id: str
    interventions: dict[str, float]
    do: bool = True


class ForecastRequestPayload(BaseModel):
    session_id: str
    horizon: int = 24


class ExportRequestPayload(BaseModel):
    session_id: str
    output_dir: str | None = None
