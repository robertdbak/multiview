"""Deterministic scientific validity checks (V00-V13) for Observer Lab."""

from .evaluation import (
    compute_split_ood_scores,
    run_v11_baselines,
    run_v12_calibration_ood_fallback,
    run_v13_export_parity,
)
from .falsification import (
    apply_observer_merges,
    run_v06_observer_independence,
    run_v07_overid_falsification,
)
from .grouping import eta_squared_by_group, partition_purity, run_v05_group_roles
from .hygiene import (
    inspect_raw_data_hygiene,
    prepare_observer_arrays,
    prune_synced_observers,
    run_v00_raw_data_hygiene,
    run_v01_alignment,
    run_v02_split_clock,
    run_v03_units_seam,
    run_v04_sink_scrub,
)
from .modeling import (
    run_v08_confounder_joint,
    run_v09_harmonic_readout,
    run_v10_student_t_tails,
)

__all__ = [
    "apply_observer_merges",
    "compute_split_ood_scores",
    "eta_squared_by_group",
    "inspect_raw_data_hygiene",
    "partition_purity",
    "prepare_observer_arrays",
    "prune_synced_observers",
    "run_v00_raw_data_hygiene",
    "run_v01_alignment",
    "run_v02_split_clock",
    "run_v03_units_seam",
    "run_v04_sink_scrub",
    "run_v05_group_roles",
    "run_v06_observer_independence",
    "run_v07_overid_falsification",
    "run_v08_confounder_joint",
    "run_v09_harmonic_readout",
    "run_v10_student_t_tails",
    "run_v11_baselines",
    "run_v12_calibration_ood_fallback",
    "run_v13_export_parity",
]
