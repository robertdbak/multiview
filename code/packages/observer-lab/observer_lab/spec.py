"""Typed specifications, validity check records, and serializable Observer recipes."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import tomllib
from multiobserver import DEG, RAD, Linear, Log1p, Periodic

ScalePolicyChoice = Literal["per_channel", "isotropic", "poisson_shot"]
ExposurePolicyChoice = Literal["none", "row_sum", "cp10k"]

StudyMode = Literal[
    "calibrate",       # Unsupervised: common vs private Psi_m, channel SNR, Solo Glasses, Corollary 2
    "translate",       # Cross-observer translation (Observer A -> Observer B with 95% intervals)
    "predict",         # Regression or Classification (auto-detected or explicit) + CV + Solo Fallback
    "regression",      # Explicit continuous target(s)
    "classification",  # Explicit discrete class target
    "structure",       # Multi-environment causal graph + do() interventions
    "dynamics",        # Kalman/RTS smoothing + forecasting + Weak-SINDy + Hollow-Shell Helix test
]
CheckStatus = Literal["pass", "warn", "fail", "auto_fixed", "skipped"]
BackendChoice = Literal["auto", "cpu", "cuda"]
EngineChoice = Literal["auto", "minimal_core", "calculus"]
NanPolicy = Literal["auto", "raise", "marginalize"]
ReadoutMode = Literal["linear", "harmonic"]
CVStrategy = Literal["none", "holdout", "kfold", "group_kfold", "logo", "walk_forward"]


def format_unit_token(
    unit: str,
    scale_policy: str = "per_channel",
    exposure: str = "none",
) -> str:
    """Pack `(unit, scale_policy, exposure)` into a canonical recipe unit token."""
    u = (unit or "linear").strip()
    sp = (scale_policy or "per_channel").strip().lower()
    ep = (exposure or "none").strip().lower()
    if "|" in u:
        parts = [p.strip() for p in u.split("|")]
        u = parts[0] or "linear"
        if len(parts) >= 2 and sp == "per_channel" and parts[1]:
            sp = parts[1].lower()
        if len(parts) >= 3 and ep == "none" and parts[2]:
            ep = parts[2].lower()
    if u in ("deg", "DEG", "degrees"):
        return "deg"
    if u in ("rad", "RAD", "radians"):
        return "rad"
    if u.startswith("periodic:"):
        return u
    base = "log1p" if u.lower().startswith("log1p") else ("linear" if u.lower() in ("linear", "auto") else u)
    if sp == "per_channel" and ep == "none":
        return base
    return f"{base}|{sp}|{ep}"


def parse_unit_spec(
    unit: str | float | Any,
    *,
    scale_policy: str = "per_channel",
    exposure: str = "none",
) -> Any:
    """Convert a JSON/UI/CLI unit token into a multiobserver unit descriptor."""
    if isinstance(unit, (Linear, Log1p, Periodic)):
        return unit
    if unit is Linear:
        return Linear("raw", scale_policy=scale_policy, exposure=exposure)
    if unit is Log1p:
        return Log1p("counts", scale_policy=scale_policy, exposure=exposure)
    if unit is DEG or unit in ("deg", "DEG", "degrees"):
        return DEG
    if unit is RAD or unit in ("rad", "RAD", "radians"):
        return RAD
    if isinstance(unit, (int, float)):
        return Periodic("periodic", period=float(unit))
    if unit is None or unit == "":
        return Linear("raw", scale_policy=scale_policy, exposure=exposure)
    if isinstance(unit, str):
        sp, ep = scale_policy, exposure
        u = unit.strip()
        if "|" in u:
            parts = [p.strip() for p in u.split("|")]
            u = parts[0] or "linear"
            if len(parts) >= 2 and parts[1]:
                sp = parts[1].lower()
            if len(parts) >= 3 and parts[2]:
                ep = parts[2].lower()
        if u in ("deg", "DEG", "degrees"):
            return DEG
        if u in ("rad", "RAD", "radians"):
            return RAD
        if u.startswith("periodic:"):
            return Periodic("periodic", period=float(u.split(":", 1)[1]))
        if u.lower() == "log1p" or u.lower().startswith("log1p:"):
            lbl = u.split(":", 1)[1].strip() if ":" in u else "counts"
            return Log1p(lbl or "counts", scale_policy=sp, exposure=ep)
        lbl = "raw" if u.lower() in ("linear", "auto") else u
        return Linear(lbl, scale_policy=sp, exposure=ep)
    raise ValueError(f"Unsupported unit specification: {unit!r}")


def serialize_unit_spec(unit: Any) -> str:
    """Convert a multiobserver unit descriptor into a stable string token."""
    if isinstance(unit, Log1p):
        base = "log1p" if unit.unit == "counts" else f"log1p:{unit.unit}"
        return format_unit_token(base, unit.scale_policy, unit.exposure)
    if unit is Log1p:
        return "log1p"
    if isinstance(unit, Linear):
        base = "linear" if unit.unit == "raw" else unit.unit
        return format_unit_token(base, unit.scale_policy, unit.exposure)
    if unit is Linear or unit in ("linear", "Linear", None):
        return "linear"
    if unit is DEG or unit in ("deg", "DEG"):
        return "deg"
    if unit is RAD or unit in ("rad", "RAD"):
        return "rad"
    if isinstance(unit, Periodic):
        if abs(unit.period - 360.0) < 1e-9:
            return "deg"
        if abs(unit.period - 6.283185307179586) < 1e-6:
            return "rad"
        return f"periodic:{unit.period:g}"
    if isinstance(unit, str):
        return unit
    return "linear"


@dataclass
class ObserverSpec:
    """Metadata, channel-unit, scaling, and exposure specification for a single Observer."""

    name: str
    unit: str = "auto"
    scale_policy: ScalePolicyChoice = "per_channel"
    exposure: ExposurePolicyChoice = "none"
    channel_units: list[str] | None = None
    channel_names: list[str] | None = None
    scrub_sink: bool | Literal["auto"] = False
    description: str = ""

    def unit_token(self) -> str:
        return format_unit_token(self.unit, self.scale_policy, self.exposure)

    def to_unit(self, n_channels: int) -> Any:
        if self.channel_units is not None and len(self.channel_units) == n_channels:
            return [parse_unit_spec(u, scale_policy=self.scale_policy, exposure=self.exposure) for u in self.channel_units]
        return parse_unit_spec(self.unit, scale_policy=self.scale_policy, exposure=self.exposure)


@dataclass
class ObserverDeck:
    """Aligned collection of M imperfect observers plus optional targets, groups, and metadata.

    This is the primary data container accepted by ``ObserverStudy`` and produced by ``observer_lab.io``.
    """

    observers: dict[str, Any]
    y: Any | None = None
    target_names: list[str] | None = None
    sample_ids: Any | None = None
    holdout_groups: Any | None = None
    batch_groups: Any | None = None
    env_groups: Any | None = None
    baseline_prior: Any | None = None
    timestamps: Any | None = None
    observer_specs: dict[str, ObserverSpec] = field(default_factory=dict)
    channel_names: dict[str, list[str]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    name: str = "observer_study"

    @property
    def n_samples(self) -> int:
        if not self.observers:
            return 0
        first = next(iter(self.observers.values()))
        return int(first.shape[0]) if hasattr(first, "shape") else int(len(first))

    @property
    def observer_names(self) -> list[str]:
        return list(self.observers.keys())


@dataclass
class StudySpec:
    """Declarative study configuration using scientific Observer vocabulary.

    Attributes:
        name: Study identifier used in recipes, filenames, and Typst reports.
        mode: Workflow mode (``calibrate``, ``translate``, ``predict``, ``regression``,
            ``classification``, ``structure``, or ``dynamics``).
        observer_specs: Optional per-observer unit, channel-name, and attention-sink policies.
        backend: Compute backend (``auto`` picks CUDA when available, else pure-NumPy ``cpu``).
        engine: Algebraic core preference (``auto``, ``minimal_core`` for exact dense-Psi_m,
            or ``calculus`` for hierarchical/periodic/NaN-marginalized models).
        nan_policy: Missing-value strategy (``raise`` stops on NaNs; ``marginalize`` performs
            exact per-row Rubin marginalization over missing channels).
        k_shared: Shared latent dimension ``K`` or ``"auto"`` (selected via spectral / CV evidence).
        allow_joint: Joint target-observer likelihood mode (``auto`` gated by check V08,
            ``force_false`` for observer-only calibration, or ``force_true``).
        allow_harmonic: Nonlinear H4 harmonic readout policy (``auto`` gated by check V09,
            ``force_linear``, or ``force_harmonic``).
        allow_student_t: Heavy-tailed Student-t outlier downweighting (``auto`` gated by check V10,
            ``force_gaussian``, or ``force_student_t``).
        student_t_candidate_df: Degrees of freedom evaluated when Student-t weighting is enabled.
        cv_strategy: Validation scheme (``holdout``, ``kfold``, ``group_kfold``, ``logo``,
            or ``walk_forward``).
        cv_folds: Number of folds for K-Fold / GroupKFold / Walk-Forward cross-validation.
        test_fraction: Fraction reserved for the leak-free calibration holdout split.
        random_seed: Seed for deterministic splitting, permutation nulls, and CV folds.
        compute_translations: Whether to evaluate the held-out cross-observer translation matrix.
        compute_helix_geometry: Whether to run hollow-shell / radial-kurtosis diagnostics.
        translation_targets: Optional subset of observers to prioritize for cross-observer translation.
    """

    name: str = "observer_study"
    mode: StudyMode = "predict"
    observer_specs: dict[str, ObserverSpec] = field(default_factory=dict)
    backend: BackendChoice = "auto"
    engine: EngineChoice = "auto"
    nan_policy: NanPolicy = "auto"
    k_shared: int | Literal["auto"] = "auto"
    allow_joint: Literal["auto", "force_false", "force_true"] = "auto"
    allow_harmonic: Literal["auto", "force_linear", "force_harmonic"] = "auto"
    allow_student_t: Literal["auto", "force_gaussian", "force_student_t"] = "auto"
    student_t_candidate_df: float = 4.0
    cv_strategy: CVStrategy = "holdout"
    cv_folds: int = 5
    test_fraction: float = 0.25
    random_seed: int = 42
    compute_translations: bool = True
    compute_helix_geometry: bool = True
    translation_targets: list[str] | None = None
    enforce_raw_data: bool = True
    target_unit: str = "linear"
    target_exposure: ExposurePolicyChoice = "none"
    auto_split_single_observer: bool = True
    auto_fix_sensor_units: bool = True


FieldType = str  # "numeric" | "categorical" | "tokens" | "id" | "ignore" | "timestamp" | "deg" | "rad" | "periodic:<P>"


@dataclass
class StudyConfig:
    """Declarative `.toml` / `.json` study configuration with explicit column `field_types` and `roles`."""

    name: str = "observer_study"
    files: list[str] = field(default_factory=list)
    join_on: str | None = None
    time_col: str | None = None
    tolerance_sec: float = 1.0
    field_types: dict[str, FieldType] = field(default_factory=dict)
    roles: dict[str, str | list[str]] = field(default_factory=dict)
    observers: dict[str, list[str]] | None = None
    units: dict[str, str] = field(default_factory=dict)
    spec: StudySpec = field(default_factory=StudySpec)

    @classmethod
    def from_dict(cls, payload: dict[str, Any], *, base_dir: Path | None = None) -> StudyConfig:
        raw = dict(payload)
        spec_fields = set(StudySpec.__dataclass_fields__.keys())
        nested_spec = dict(raw.get("spec") or {})
        for k in list(raw.keys()):
            if k in spec_fields and k not in nested_spec:
                nested_spec[k] = raw[k]
        study_name = str(raw.get("name") or nested_spec.get("name") or "observer_study")
        nested_spec["name"] = study_name
        raw_ospecs = nested_spec.pop("observer_specs", None) or raw.get("observer_specs") or {}
        parsed_ospecs: dict[str, ObserverSpec] = {}
        if isinstance(raw_ospecs, dict):
            for oname, oval in raw_ospecs.items():
                if isinstance(oval, ObserverSpec):
                    parsed_ospecs[str(oname)] = oval
                elif isinstance(oval, dict):
                    os_fields = set(ObserverSpec.__dataclass_fields__.keys())
                    os_kw = {k: v for k, v in oval.items() if k in os_fields and k != "name"}
                    parsed_ospecs[str(oname)] = ObserverSpec(name=str(oname), **os_kw)
        nested_spec["observer_specs"] = parsed_ospecs
        spec_obj = StudySpec(**{k: v for k, v in nested_spec.items() if k in spec_fields})

        files_raw = raw.get("files") or ([] if "file" not in raw else [raw["file"]])
        resolved_files: list[str] = []
        for f in files_raw:
            p = Path(str(f))
            if base_dir is not None and not p.is_absolute():
                p = (base_dir / p).resolve()
            resolved_files.append(str(p))

        obs_raw = raw.get("observers")
        obs_map: dict[str, list[str]] | None = None
        if isinstance(obs_raw, dict):
            obs_map = {
                str(k): ([str(v)] if isinstance(v, str) else [str(x) for x in v])
                for k, v in obs_raw.items()
            }

        return cls(
            name=study_name,
            files=resolved_files,
            join_on=raw.get("join_on"),
            time_col=raw.get("time_col"),
            tolerance_sec=float(raw.get("tolerance_sec", 1.0)),
            field_types={str(k): str(v) for k, v in (raw.get("field_types") or {}).items()},
            roles=dict(raw.get("roles") or {}),
            observers=obs_map,
            units={str(k): str(v) for k, v in (raw.get("units") or {}).items()},
            spec=spec_obj,
        )

    @classmethod
    def load(cls, path: str | Path) -> StudyConfig:
        p = Path(path).resolve()
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() == ".toml":
            data = tomllib.loads(text)
        else:
            data = json.loads(text)
        return cls.from_dict(data, base_dir=p.parent)


@dataclass
class ValidityCheck:
    """Outcome of a single deterministic scientific validity check (V01-V13)."""

    check_id: str
    title: str
    status: CheckStatus
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    action_taken: str | None = None
    recommendation: str | None = None


@dataclass
class ObserverRecipe:
    """Immutable, JSON-serializable study lock for reproducible repeat fits and deployment."""

    study_name: str
    mode: str
    resolved_task: str
    backend: str
    engine_used: str
    observer_order: list[str]
    merged_cliques: dict[str, list[str]]
    units: dict[str, str | list[str]]
    scrubbed_observers: list[str]
    use_batch_groups: bool
    use_baseline_prior: bool
    nan_policy: NanPolicy
    k_shared: int
    joint: bool
    readout: ReadoutMode
    student_t_df: float | None
    identifiable: bool
    m_eff: int
    mondrian_quantiles: list[float] = field(default_factory=lambda: [1.96, 1.96, 1.96])
    mondrian_edges: list[float] = field(default_factory=lambda: [0.0, 1.0])
    regime_ood_threshold: float = 3.0
    conflict_ood_threshold: float = 3.0
    observer_dims: dict[str, int] = field(default_factory=dict)
    channel_names: dict[str, list[str]] = field(default_factory=dict)
    target_names: list[str] = field(default_factory=list)
    class_labels: list[str] | None = None
    notes: list[str] = field(default_factory=list)
    dropped_observers: list[str] = field(default_factory=list)
    enforce_raw_data: bool = True
    target_unit: str = "linear"
    target_exposure: str = "none"
    align_batch_frames: bool = False
    auto_split_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ObserverRecipe:
        known = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in payload.items() if k in known})

    @classmethod
    def load(cls, path: str | Path) -> ObserverRecipe:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def fit(self, deck: ObserverDeck, *, backend_override: BackendChoice | None = None) -> Any:
        """Fast single-shot fit using the locked recipe (no diagnostic checks re-run)."""
        from .engine import fit_from_recipe

        return fit_from_recipe(self, deck, backend_override=backend_override)


@dataclass
class ObserverReport:
    """Complete scientific audit, calibration, translation, CV, and modeling report."""

    study_name: str
    mode: str
    resolved_task: str
    overall_status: Literal["ready", "ready_with_autofixes", "blocked"]
    backend_used: str
    engine_used: str
    n_samples: int
    n_train: int
    n_test: int
    checks: list[ValidityCheck]
    recipe: ObserverRecipe
    headlines: dict[str, Any] = field(default_factory=dict)
    # Calibration & falsification diagnostics (MinimalCore / Calculus)
    observer_snr: dict[str, dict[str, Any]] = field(default_factory=dict)
    dense_psi_corr: dict[str, dict[str, Any]] = field(default_factory=dict)
    overid_spread: dict[str, float] = field(default_factory=dict)
    solo_glasses_gain: dict[str, dict[str, float]] = field(default_factory=dict)
    coupled_matrix: dict[str, dict[str, float]] = field(default_factory=dict)
    # Translation matrix (Observer A -> Observer B)
    translation_matrix: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    # Supervised / CV / fallback benchmarks
    baseline_comparison: dict[str, dict[str, float]] = field(default_factory=dict)
    cv_summary: dict[str, Any] | None = None
    subset_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    # Visual plot payloads (sampled / compact JSON-safe arrays for UI & Typst reports)
    eval_preview: dict[str, Any] = field(default_factory=dict)
    latent_preview: dict[str, Any] = field(default_factory=dict)
    # Specialized scientific modes
    structure_summary: dict[str, Any] | None = None
    dynamics_summary: dict[str, Any] | None = None
    geometry_summary: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def save_typst(self, path: str | Path, *, write_figures: bool = True) -> Path:
        from .report import render_typst_figures, render_typst_report

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        figs = render_typst_figures(self)
        if write_figures and figs:
            for rel_path, svg in figs.items():
                fig_p = out.parent / rel_path.lstrip("/")
                fig_p.parent.mkdir(parents=True, exist_ok=True)
                fig_p.write_text(svg, encoding="utf-8")
        out.write_text(render_typst_report(self, available_figures=list(figs.keys())), encoding="utf-8")
        return out

    def summary(self) -> str:
        """Compact human-readable scorecard of audit status, headlines, checks, and SNR."""
        r = self.recipe
        lines = [
            f"Study: {self.study_name} | Mode: {self.mode} ({self.resolved_task}) | Status: {self.overall_status}",
            f"  Samples: {self.n_samples} (train={self.n_train}, test={self.n_test}) | M_eff={r.m_eff} | K={r.k_shared} | Backend={self.backend_used.upper()}",
        ]
        for c in self.checks:
            lines.append(f"  [{c.status.upper():10s}] {c.check_id:26s} {c.summary}")
            if c.action_taken:
                lines.append(f"               ↳ Auto-rescue : {c.action_taken}")
            if c.recommendation and c.status in ("warn", "fail", "auto_fixed"):
                lines.append(f"               ↳ How to fix  : {c.recommendation}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Rich HTML scorecard rendered automatically in Jupyter, Marimo, and VS Code notebooks."""
        from html import escape

        r = self.recipe
        badge_bg = {"ready": "#dcfce7", "ready_with_autofixes": "#e0f2fe", "blocked": "#fee2e2"}.get(self.overall_status, "#f1f5f9")
        badge_fg = {"ready": "#166534", "ready_with_autofixes": "#075985", "blocked": "#991b1b"}.get(self.overall_status, "#334155")
        st_colors = {
            "pass": ("#dcfce7", "#166534"),
            "auto_fixed": ("#e0f2fe", "#075985"),
            "warn": ("#fef9c3", "#854d0e"),
            "fail": ("#fee2e2", "#991b1b"),
            "skipped": ("#f1f5f9", "#475569"),
        }
        hl_items = "".join(
            f"<span style='background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:3px 8px;font-size:12px;'>"
            f"<b>{escape(str(k))}</b>: {escape(str(v))}</span>"
            for k, v in self.headlines.items()
        )
        rows = []
        for c in self.checks:
            bg, fg = st_colors.get(c.status, ("#f1f5f9", "#334155"))
            extra = ""
            if c.action_taken:
                extra += f"<div style='color:#0369a1;font-size:11.5px;margin-top:2px;'>↳ <b>Auto-rescue:</b> {escape(c.action_taken)}</div>"
            if c.recommendation and c.status in ("warn", "fail", "auto_fixed"):
                extra += f"<div style='color:#92400e;font-size:11.5px;margin-top:2px;'>↳ <b>How to fix:</b> {escape(c.recommendation)}</div>"
            rows.append(
                f"<tr><td style='padding:5px 8px;border-bottom:1px solid #e2e8f0;white-space:nowrap;'>"
                f"<span style='background:{bg};color:{fg};padding:2px 6px;border-radius:4px;font-size:11px;font-weight:700;'>{escape(c.status.upper())}</span></td>"
                f"<td style='padding:5px 8px;border-bottom:1px solid #e2e8f0;font-family:monospace;font-size:12px;'>{escape(c.check_id)}</td>"
                f"<td style='padding:5px 8px;border-bottom:1px solid #e2e8f0;font-size:12.5px;'>{escape(c.summary)}{extra}</td></tr>"
            )
        return (
            "<div style='font-family:Inter,system-ui,sans-serif;border:1px solid #cbd5e1;border-radius:8px;padding:14px;background:#ffffff;color:#0f172a;max-width:980px;'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;'>"
            f"<div style='font-size:15px;font-weight:700;'>ObserverReport — {escape(self.study_name)} "
            f"<span style='font-weight:400;color:#475569;'>({escape(self.mode)} → {escape(self.resolved_task)}, N={self.n_samples}, M_eff={r.m_eff}, K={r.k_shared})</span></div>"
            f"<span style='background:{badge_bg};color:{badge_fg};padding:3px 10px;border-radius:999px;font-size:12px;font-weight:700;'>{escape(self.overall_status)}</span>"
            "</div>"
            f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px;'>{hl_items}</div>"
            "<table style='width:100%;border-collapse:collapse;text-align:left;'>"
            "<thead><tr style='background:#f8fafc;font-size:11.5px;color:#475569;'>"
            "<th style='padding:5px 8px;border-bottom:1px solid #cbd5e1;'>Status</th>"
            "<th style='padding:5px 8px;border-bottom:1px solid #cbd5e1;'>Check</th>"
            "<th style='padding:5px 8px;border-bottom:1px solid #cbd5e1;'>Finding & Remedy</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        )
