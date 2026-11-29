"""`observer-lab` — Scientific Workbench for Imperfect Observers."""

from .backend import EnvironmentCapabilities, ObserverDispatcher, probe_environment
from .checks import inspect_raw_data_hygiene, prune_synced_observers
from .convenience import audit, fit, scaffold_config
from .cv import (
    eval_classification_metrics,
    eval_regression_metrics,
    make_cv_splits,
    make_leak_free_split,
)
from .engine import (
    ObserverModel,
    ObserverPrediction,
    ObserverStudy,
    ObserverTranslation,
    fit_from_recipe,
)
from .geometry import analyze_latent_geometry
from .io import (
    AlignmentReport,
    LoadedTable,
    align_tables_by_id,
    align_tables_by_row,
    align_tables_by_timestamp,
    build_deck_from_table,
    load_bytes,
    load_file,
    load_files,
    load_in_memory_table,
    probe_format_readers,
    profile_table,
)
from .presets import PresetStudy, default_spec_for_preset, list_presets, load_preset
from .report import (
    StudyExportManifest,
    export_study_bundle,
    load_model_from_bundle,
    render_typst_figures,
    render_typst_report,
)
from .spec import (
    ObserverDeck,
    ObserverRecipe,
    ObserverReport,
    ObserverSpec,
    StudyConfig,
    StudySpec,
    ValidityCheck,
    parse_unit_spec,
    serialize_unit_spec,
)

__version__ = "0.1.0"

__all__ = [
    "AlignmentReport",
    "EnvironmentCapabilities",
    "LoadedTable",
    "ObserverDeck",
    "ObserverDispatcher",
    "ObserverModel",
    "ObserverPrediction",
    "ObserverRecipe",
    "ObserverReport",
    "ObserverSpec",
    "ObserverStudy",
    "ObserverTranslation",
    "PresetStudy",
    "StudyConfig",
    "StudyExportManifest",
    "StudySpec",
    "ValidityCheck",
    "__version__",
    "align_tables_by_id",
    "align_tables_by_row",
    "align_tables_by_timestamp",
    "analyze_latent_geometry",
    "audit",
    "build_deck_from_table",
    "default_spec_for_preset",
    "eval_classification_metrics",
    "eval_regression_metrics",
    "export_study_bundle",
    "fit",
    "fit_from_recipe",
    "inspect_raw_data_hygiene",
    "list_presets",
    "load_bytes",
    "load_file",
    "load_files",
    "load_in_memory_table",
    "load_model_from_bundle",
    "load_preset",
    "make_cv_splits",
    "make_leak_free_split",
    "parse_unit_spec",
    "probe_environment",
    "probe_format_readers",
    "profile_table",
    "prune_synced_observers",
    "render_typst_figures",
    "render_typst_report",
    "scaffold_config",
    "serialize_unit_spec",
]
