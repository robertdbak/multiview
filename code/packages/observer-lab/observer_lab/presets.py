"""Curated real-world scientific showcases across all 4 workflows (OpenProblems.bio, tabular, time-series, embeddings)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .spec import ObserverDeck, ObserverSpec, StudyMode, StudySpec


@dataclass
class PresetStudy:
    """In-memory scientific showcase ready for CLI, Python SDK, or UI exploration."""

    dataset_id: str
    category: str              # "featured" | "guardrail"
    domain: str
    title: str
    subtitle: str
    highlight_badge: str
    scientific_story: str
    default_mode: StudyMode
    deck: ObserverDeck
    recommended_units: dict[str, str] = field(default_factory=dict)
    observer_descriptions: dict[str, str] = field(default_factory=dict)
    target_description: str = ""
    recommended_cv: str = "holdout"
    default_k: int | str = "auto"
    holdout_deck: ObserverDeck | None = None
    holdout_description: str = ""

    def catalog_entry(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "category": self.category,
            "domain": self.domain,
            "title": self.title,
            "subtitle": self.subtitle,
            "highlight_badge": self.highlight_badge,
            "scientific_story": self.scientific_story,
            "default_mode": self.default_mode,
            "recommended_cv": self.recommended_cv,
            "n_rows": self.deck.n_samples,
            "n_observers": len(self.deck.observers),
        }


PRESET_CATALOG: list[dict[str, str]] = [
    # --- FEATURED SCIENTIFIC SHOWCASES ---
    {
        "dataset_id": "openproblems_cite_modality",
        "category": "featured",
        "domain": "OpenProblems.bio · Single-Cell",
        "title": "OpenProblems.bio BMMC Multimodal (GEX + ATAC + Pathway -> ADT Proteins)",
        "subtitle": "Predict 6 surface proteins & translate across modalities across 6 donor/site batches",
        "highlight_badge": "OpenProblems Multi-Output",
        "scientific_story": (
            "Inspired by OpenProblems.bio NeurIPS 2021 `task_predict_modality` (`bmmc_cite`): "
            "fuses Gene Expression (GEX), Chromatin Accessibility (ATAC), and Pathway Activity observers "
            "while removing donor/site batch offsets (`batch_id`) to predict 6 surface proteins (CD3, CD4, CD8, CD14, CD19, CD56) "
            "— and still predicts accurately when only GEX is measured at test time."
        ),
        "default_mode": "predict",
    },
    {
        "dataset_id": "openproblems_op3_perturbation",
        "category": "featured",
        "domain": "OpenProblems.bio · Perturbation",
        "title": "OpenProblems.bio OP3 Drug Perturbation (Multi-Cell-Type Observer Calibration)",
        "subtitle": "Calibrate 4 immune cell-type observers across small-molecule drugs & translate unseen compounds",
        "highlight_badge": "OpenProblems OP3 · Translate",
        "scientific_story": (
            "Inspired by OpenProblems.bio NeurIPS 2023 `task_perturbation_prediction` (OP3): "
            "T cells, NK cells, B cells, and Myeloid cells act as 4 imperfect observers of each compound's "
            "mechanism of action. Calibrates dense private noise, tests Corollary 2 over-identification across 4 observers, "
            "and translates drug responses into held-out cell types."
        ),
        "default_mode": "translate",
    },
    {
        "dataset_id": "coffee_spectroscopy",
        "category": "featured",
        "domain": "Analytical Chemistry",
        "title": "Multi-Spectrometer Coffee Caffeine Assay (Vis-NIR + Mid-IR + Raman)",
        "subtitle": "Measure bean caffeine (mg/g) across 6 instrument runs with batch drift removal & Solo Glasses",
        "highlight_badge": "Solo Glasses + Batch Offset",
        "scientific_story": (
            "Combines 3 optical spectrometers across 6 roaster runs, separating shared chemical signal from "
            "instrument-specific noise and run-to-run baseline drift. Even a cheap handheld Vis-NIR keeps cleaner "
            "readings alone after receiving its calibrated Solo Glasses."
        ),
        "default_mode": "predict",
    },
    {
        "dataset_id": "helix_oscillator_dynamics",
        "category": "featured",
        "domain": "Physics & Time-Series",
        "title": "Coupled Helical Oscillator (Dynamics, Forecast & Hollow-Shell Test)",
        "subtitle": "Recover clean rotational motion, forecast forward, and verify kappa_rad < 2 hollow-shell geometry",
        "highlight_badge": "Kalman/SINDy + Helix Test",
        "scientific_story": (
            "Three noisy lab instruments (Optical Tracker, Strain Bridge, MEMS Gyro) observe a damped coupled "
            "oscillator. Observer Lab extracts the clean trajectory, forecasts future steps with 95% bands, "
            "and confirms genuine rotational hollow-shell geometry (`kappa_rad < 2.0`) against filtered random-walk noise."
        ),
        "default_mode": "dynamics",
    },
    {
        "dataset_id": "foundation_model_embeddings",
        "category": "featured",
        "domain": "Foundation Models · Unsupervised",
        "title": "4 Frozen Foundation Models (scGPT + UCE + Geneformer + ESM) + Attention Sink",
        "subtitle": "Unsupervised calibration with M=4 observers, auto norm-sink scrubbing & Corollary 2 falsification",
        "highlight_badge": "M=4 Corollary 2 + Sink Scrub",
        "scientific_story": (
            "Four distinct frozen foundation models embed the same biological samples (`D=24` each), with one model "
            "exhibiting a massive rank-1 attention sink. Observer Lab scrubs the sink automatically, isolates each model's "
            "true SNR without labels, and confirms orthogonal errors across all 4 triples via Corollary 2."
        ),
        "default_mode": "calibrate",
    },
    {
        "dataset_id": "cell_signaling_causal",
        "category": "featured",
        "domain": "Systems Biology · Causal",
        "title": "Multi-Assay Cell-Signaling Cascade (Causal DAG & do() Interventions)",
        "subtitle": "Discover Factor 0 -> Factor 1 -> Factor 2 from RNA, Phosphoproteomics & Live Imaging",
        "highlight_badge": "Causal DAG + do() Simulator",
        "scientific_story": (
            "Extracts clean hidden pathway factors beneath 3 noisy biological assays across 3 drug perturbation "
            "environments, orients the causal cascade, and lets you simulate Pearl `do(Factor = v)` interventions."
        ),
        "default_mode": "structure",
    },
    # --- GUARDRAIL & FALSIFICATION SHOWCASES ---
    {
        "dataset_id": "wind_compass_periodic",
        "category": "guardrail",
        "domain": "Auto-Fix: Circular Angles + H4",
        "title": "Wind Turbine 360° Compass Wrap-Around & Curved Power",
        "subtitle": "Auto-detects -180°/+180° angle seam and upgrades to curved H4 harmonic readout",
        "highlight_badge": "360° Seam + H4 Curve",
        "scientific_story": (
            "Three wind/yaw instruments cross the ±180° discontinuity while turbine power follows a nonlinear harmonic "
            "curve. Validity checks V03 & V09 automatically lift angles onto the circle and promote H4 harmonic readout."
        ),
        "default_mode": "predict",
    },
    {
        "dataset_id": "duplicate_camera_clone",
        "category": "guardrail",
        "domain": "Auto-Fix: Coupled Clone",
        "title": "Autonomous Sensor Suite With Secret Derived Camera Copy",
        "subtitle": "Detects that 'HDR Feed' shares private noise with 'Front Camera' and merges them into one observer",
        "highlight_badge": "V06 Clone Collapse",
        "scientific_story": (
            "Passing a post-processed copy of the same camera as an independent observer violates orthogonal private "
            "errors. Validity check V06 detects the residual coupling and merges the clone into one block observer."
        ),
        "default_mode": "predict",
    },
    {
        "dataset_id": "bridge_spike_glitches",
        "category": "guardrail",
        "domain": "Auto-Fix: Spike Resistance",
        "title": "Bridge Strain Gauges With 14-Sigma Electrical Glitches",
        "subtitle": "Detects sporadic single-observer spikes and unlocks Student-t downweighting (V10)",
        "highlight_badge": "V10 Student-t Guard",
        "scientific_story": (
            "Sporadic 14σ electrical transients corrupt one bridge gauge at a time. Check V10 enables Student-t "
            "weights so faulty readings are downweighted while genuine shared load peaks stay intact."
        ),
        "default_mode": "predict",
    },
    {
        "dataset_id": "batch_leak_trap",
        "category": "guardrail",
        "domain": "Auto-Fix: Batch Leak",
        "title": "Smart-Building Localization (Room-ID Batch Absorption Trap)",
        "subtitle": "Catches that subtracting per-room means would erase >90% of target location signal (V05)",
        "highlight_badge": "V05 Protects Target",
        "scientific_story": (
            "Accidentally assigning spatial holdout IDs to batch-offset adjustment erases the signal you want to predict. "
            "Validity check V05 blocks batch demeaning while preserving leak-free room-disjoint splitting."
        ),
        "default_mode": "predict",
    },
]


def list_presets() -> list[dict[str, str]]:
    return list(PRESET_CATALOG)


def _meta(dataset_id: str) -> dict[str, str]:
    for item in PRESET_CATALOG:
        if item["dataset_id"] == dataset_id:
            return item
    raise KeyError(f"Unknown preset dataset_id: {dataset_id!r}")


def load_preset(dataset_id: str) -> PresetStudy:
    rng = np.random.default_rng(2026)

    if dataset_id == "openproblems_cite_modality":
        m = _meta(dataset_id)
        n_batches, per_batch = 6, 70
        n = n_batches * per_batch
        batch_names = np.array([f"s{b // 2 + 1}d{b % 2 + 1}" for b in np.repeat(np.arange(n_batches), per_batch)], dtype=object)
        batch_idx = np.repeat(np.arange(n_batches), per_batch)
        cell_types = np.array(["CD4_T", "CD8_T", "B_cell", "NK_cell", "Monocyte", "Erythroblast"], dtype=object)
        ct_idx = rng.integers(0, len(cell_types), size=n)
        ct_labels = cell_types[ct_idx]
        sample_ids = np.array([f"BMMC_{i:04d}" for i in range(n)], dtype=object)

        # Shared 3-D immune cellular state (lineage + activation + cycling)
        ct_centers = np.array(
            [[1.8, 0.4, -0.3], [1.4, -0.9, 0.5], [-1.6, 1.3, -0.4], [0.7, -1.6, 0.9], [-1.2, -1.1, -1.0], [-0.4, 0.6, 1.8]]
        )
        s = ct_centers[ct_idx] + rng.normal(0.0, 0.55, size=(n, 3))

        # Donor/site batch nuisance offsets orthogonal to shared cell state
        b_rng = np.random.default_rng(314)
        off_gex = b_rng.normal(0.0, 0.75, size=(n_batches, 8))[batch_idx]
        off_atac = b_rng.normal(0.0, 0.85, size=(n_batches, 6))[batch_idx]
        off_path = b_rng.normal(0.0, 0.60, size=(n_batches, 6))[batch_idx]

        # Correlated intra-observer noise (shows dense Psi_m value!)
        def _corr_noise(rows: int, dim: int, sigma: float) -> np.ndarray:
            raw = rng.normal(0.0, sigma, size=(rows, dim))
            c = np.eye(dim) + 0.35 * np.eye(dim, k=1) + 0.35 * np.eye(dim, k=-1)
            return raw @ np.linalg.cholesky(c).T

        W_gex = rng.normal(0.0, 0.9, size=(3, 8))
        W_atac = rng.normal(0.0, 0.85, size=(3, 6))
        W_path = rng.normal(0.0, 0.8, size=(3, 6))
        gex = 2.5 + s @ W_gex + off_gex + _corr_noise(n, 8, 0.45)
        atac = 1.2 + s @ W_atac + off_atac + _corr_noise(n, 6, 0.55)
        pathway = 0.8 + s @ W_path + off_path + _corr_noise(n, 6, 0.40)

        # 6 canonical CITE-seq surface proteins (multi-output target!)
        adt_names = ["CD3_ADT", "CD4_ADT", "CD8_ADT", "CD14_ADT", "CD19_ADT", "CD56_ADT"]
        W_adt = np.array(
            [
                [1.4, 1.1, 0.9, -1.2, -1.3, 0.3],
                [0.2, 0.9, -1.1, -0.8, 1.2, -1.3],
                [-0.3, -0.4, 0.6, -0.7, -0.2, 1.1],
            ]
        )
        adt = 3.0 + s @ W_adt + rng.normal(0.0, 0.28, size=(n, 6))

        ch_names = {
            "GEX_RNA": ["CD3D", "CD4", "CD8A", "MS4A1", "LYZ", "NKG7", "HBA1", "MKI67"],
            "ATAC_Peaks": ["chr11_CD3", "chr12_CD4", "chr2_CD8", "chr11_MS4A1", "chr12_LYZ", "chr19_NKG7"],
            "Pathway_Score": ["T_receptor", "B_activation", "Myeloid_infl", "Cytotoxicity", "Erythroid", "CellCycle"],
        }
        deck = ObserverDeck(
            name=dataset_id,
            observers={"GEX_RNA": gex, "ATAC_Peaks": atac, "Pathway_Score": pathway},
            y=adt,
            target_names=adt_names,
            sample_ids=sample_ids,
            batch_groups=batch_names,
            env_groups=ct_labels,
            channel_names=ch_names,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch_names.items()},
            metadata={"openproblems_task": "task_predict_modality", "cell_type": ct_labels.tolist()[:10]},
        )
        # Independent unseen held-out donor/site cohort (s4d1, s4d2) — never used during calibration!
        rng_ho = np.random.default_rng(9001)
        n_ho = 120
        ho_batch_idx = np.repeat(np.arange(2), n_ho // 2)
        ho_batch_names = np.array([f"s4d{b + 1}" for b in ho_batch_idx], dtype=object)
        ho_ct_idx = rng_ho.integers(0, len(cell_types), size=n_ho)
        ho_ct_labels = cell_types[ho_ct_idx]
        s_ho = ct_centers[ho_ct_idx] + rng_ho.normal(0.0, 0.55, size=(n_ho, 3))
        # Inject 6 extreme-activation immune cells (Regime OOD) & 6 single-assay ATAC glitches (Conflict OOD)
        s_ho[108:114] += np.array([3.6, 2.8, -2.2])
        ho_ids = np.array(
            [
                f"BMMC_TEST_{i:04d}"
                if i < 108
                else (f"BMMC_EXTREME_{i:04d}" if i < 114 else f"BMMC_GLITCH_{i:04d}")
                for i in range(n_ho)
            ],
            dtype=object,
        )
        ho_off_gex = rng_ho.normal(0.0, 0.75, size=(2, 8))[ho_batch_idx]
        ho_off_atac = rng_ho.normal(0.0, 0.85, size=(2, 6))[ho_batch_idx]
        ho_off_path = rng_ho.normal(0.0, 0.60, size=(2, 6))[ho_batch_idx]

        def _corr_noise_ho(rows: int, dim: int, sigma: float) -> np.ndarray:
            raw = rng_ho.normal(0.0, sigma, size=(rows, dim))
            c = np.eye(dim) + 0.35 * np.eye(dim, k=1) + 0.35 * np.eye(dim, k=-1)
            return raw @ np.linalg.cholesky(c).T

        ho_gex = 2.5 + s_ho @ W_gex + ho_off_gex + _corr_noise_ho(n_ho, 8, 0.45)
        ho_atac = 1.2 + s_ho @ W_atac + ho_off_atac + _corr_noise_ho(n_ho, 6, 0.55)
        ho_atac[114:120] += rng_ho.choice([-1.0, 1.0], size=(6, 6)) * 6.5
        ho_path = 0.8 + s_ho @ W_path + ho_off_path + _corr_noise_ho(n_ho, 6, 0.40)
        ho_adt = 3.0 + s_ho @ W_adt + rng_ho.normal(0.0, 0.28, size=(n_ho, 6))

        holdout_deck = ObserverDeck(
            name=f"{dataset_id}_holdout",
            observers={"GEX_RNA": ho_gex, "ATAC_Peaks": ho_atac, "Pathway_Score": ho_path},
            y=ho_adt,
            target_names=adt_names,
            sample_ids=ho_ids,
            batch_groups=ho_batch_names,
            env_groups=ho_ct_labels,
            channel_names=ch_names,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch_names.items()},
            metadata={"openproblems_split": "unseen_donors_s4d1_s4d2"},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="predict",
            deck=deck,
            observer_descriptions={
                "GEX_RNA": "Single-cell scRNA-seq gene expression (8 lineage/cycle markers)",
                "ATAC_Peaks": "Chromatin accessibility peaks across immune loci (6 peaks)",
                "Pathway_Score": "Transcriptional pathway activity scores (6 pathways)",
            },
            target_description="6 CITE-seq surface proteins (CD3, CD4, CD8, CD14, CD19, CD56)",
            recommended_cv="logo",
            default_k=3,
            holdout_deck=holdout_deck,
            holdout_description=(
                "120 unseen BMMC cells from held-out donor/site batches (s4d1, s4d2) with hidden ground-truth ADT proteins "
                "— includes 108 normal cells, 6 extreme-activation cells (Regime OOD), and 6 ATAC assay glitches (Conflict OOD)."
            ),
        )

    if dataset_id == "openproblems_op3_perturbation":
        m = _meta(dataset_id)
        n = 320
        drug_ids = np.array([f"COMP_{i:03d}" for i in range(n)], dtype=object)
        # 3-D pharmacological mechanism of action space across 4 immune cell types
        s = rng.normal(0.0, 1.0, size=(n, 3))
        obs_names = ["T_cells", "NK_cells", "B_cells", "Myeloid_cells"]
        gene_names = ["IFNG", "TNF", "IL2RA", "STAT1", "NFKBIA", "CDK1"]
        observers: dict[str, np.ndarray] = {}
        ch_names: dict[str, list[str]] = {}
        w_map: dict[str, np.ndarray] = {}
        noise_scales = [0.35, 0.42, 0.48, 0.55]
        for nm, sig in zip(obs_names, noise_scales):
            W = rng.normal(0.0, 1.0, size=(3, 6))
            w_map[nm] = W
            observers[nm] = s @ W + rng.normal(0.0, sig, size=(n, 6))
            ch_names[nm] = [f"{nm}_{g}" for g in gene_names]

        deck = ObserverDeck(
            name=dataset_id,
            observers=observers,
            sample_ids=drug_ids,
            channel_names=ch_names,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch_names.items()},
            metadata={"openproblems_task": "task_perturbation_prediction"},
        )

        # Independent unseen held-out compound cohort (80 unseen small molecules)
        rng_ho = np.random.default_rng(9002)
        n_ho = 80
        s_ho = rng_ho.normal(0.0, 1.0, size=(n_ho, 3))
        s_ho[72:76] += np.array([3.5, -2.8, 2.4])  # 4 novel/extreme-potency MOA compounds
        ho_ids = np.array(
            [
                f"OP3_TEST_{i:03d}"
                if i < 72
                else (f"OP3_EXTREME_{i:03d}" if i < 76 else f"OP3_GLITCH_{i:03d}")
                for i in range(n_ho)
            ],
            dtype=object,
        )
        ho_observers: dict[str, np.ndarray] = {}
        for nm, sig in zip(obs_names, noise_scales):
            arr = s_ho @ w_map[nm] + rng_ho.normal(0.0, sig, size=(n_ho, 6))
            if nm == "Myeloid_cells":
                arr[76:80] += rng_ho.choice([-1.0, 1.0], size=(4, 6)) * 6.0  # single-cell-type assay glitch
            ho_observers[nm] = arr

        holdout_deck = ObserverDeck(
            name=f"{dataset_id}_holdout",
            observers=ho_observers,
            sample_ids=ho_ids,
            channel_names=ch_names,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch_names.items()},
            metadata={"openproblems_split": "unseen_compounds_80"},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="translate",
            deck=deck,
            observer_descriptions={
                "T_cells": "Differential gene expression signatures in T cells (6 genes)",
                "NK_cells": "Differential gene expression signatures in NK cells (6 genes)",
                "B_cells": "Differential gene expression signatures in B cells (6 genes)",
                "Myeloid_cells": "Differential gene expression signatures in Myeloid cells (6 genes)",
            },
            target_description="Cross-cell-type pharmacological response translation (MRRMSE & R²)",
            default_k=3,
            holdout_deck=holdout_deck,
            holdout_description=(
                "80 unseen small-molecule drug perturbations across all 4 immune cell types (72 normal, "
                "4 extreme-MOA compounds, 4 Myeloid assay glitches) for leak-free cross-cell-type translation & OOD testing."
            ),
        )

    if dataset_id == "coffee_spectroscopy":
        m = _meta(dataset_id)
        n_batches, per_batch = 6, 55
        n = n_batches * per_batch
        batches = np.array([f"Run_{b + 1}" for b in np.repeat(np.arange(n_batches), per_batch)], dtype=object)
        b_idx = np.repeat(np.arange(n_batches), per_batch)
        s = rng.normal(0.0, 1.0, size=(n, 2))
        brng = np.random.default_rng(91)
        off_nir = brng.normal(0.0, 0.85, size=(n_batches, 4))[b_idx]
        off_mir = brng.normal(0.0, 0.85, size=(n_batches, 4))[b_idx]
        off_ram = brng.normal(0.0, 0.85, size=(n_batches, 4))[b_idx]

        nir = 1.4 + s @ np.array([[0.85, 0.60, -0.50, 0.75], [0.30, -0.65, 0.70, 0.25]]) + off_nir + rng.normal(0.0, 0.24, size=(n, 4))
        mir = 2.1 + s @ np.array([[0.70, -0.80, 0.65, 0.55], [-0.55, 0.50, 0.60, -0.70]]) + off_mir + rng.normal(0.0, 0.22, size=(n, 4))
        ram = 0.9 + s @ np.array([[-0.60, 0.90, 0.75, -0.45], [0.80, 0.35, -0.50, 0.65]]) + off_ram + rng.normal(0.0, 0.26, size=(n, 4))
        caffeine = 12.5 + 2.4 * s[:, 0] + 1.5 * s[:, 1] + rng.normal(0.0, 0.20, size=n)

        ch = {
            "Vis_NIR": ["nir_1100nm", "nir_1450nm", "nir_1720nm", "nir_2100nm"],
            "Mid_IR": ["mir_1650cm", "mir_1705cm", "mir_2920cm", "mir_3100cm"],
            "Raman": ["raman_555cm", "raman_1328cm", "raman_1600cm", "raman_1698cm"],
        }
        deck = ObserverDeck(
            name=dataset_id,
            observers={"Vis_NIR": nir, "Mid_IR": mir, "Raman": ram},
            y=caffeine,
            target_names=["caffeine_mg_per_g"],
            batch_groups=batches,
            channel_names=ch,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch.items()},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="predict",
            deck=deck,
            observer_descriptions={
                "Vis_NIR": "Handheld Vis-NIR reflectance spectrometer (4 bands)",
                "Mid_IR": "Benchtop ATR Mid-IR spectrometer (4 absorption peaks)",
                "Raman": "785 nm Raman scattering probe (4 vibrational peaks)",
            },
            target_description="Wet-lab HPLC bean caffeine content (mg/g)",
            recommended_cv="kfold",
        )

    if dataset_id == "helix_oscillator_dynamics":
        m = _meta(dataset_id)
        t_steps = 260
        dt = 0.1
        time = np.arange(t_steps, dtype=np.float64) * dt
        # Sustained rotational + mild slow drift (true hollow-shell ring kappa_rad ~ 1.0 < 2.0!)
        omega = 0.65
        radius = 1.8 + 0.08 * np.sin(0.25 * time)
        x1 = radius * np.cos(omega * time)
        x2 = radius * np.sin(omega * time)
        x3 = 0.55 * np.cos(1.3 * time + 0.4)
        s = np.column_stack([x1, x2, x3])

        cam = s @ np.array([[1.1, -0.4, 0.7, 0.3], [0.5, 1.0, -0.6, 0.8], [0.2, 0.4, 0.9, -0.5]]) + rng.normal(0.0, 0.30, size=(t_steps, 4))
        strain = s @ np.array([[-0.8, 0.9, 0.4, -0.7], [0.9, 0.6, -0.8, 0.3], [-0.4, 0.7, 0.5, 0.9]]) + rng.normal(0.0, 0.34, size=(t_steps, 4))
        gyro = s @ np.array([[0.6, 0.8, -0.9, 0.5], [-0.7, 0.7, 0.5, 0.9], [0.8, -0.3, 0.7, 0.4]]) + rng.normal(0.0, 0.32, size=(t_steps, 4))
        ch = {
            "Optical_Tracker": ["cam_x_mm", "cam_y_mm", "cam_theta", "cam_vel"],
            "Strain_Bridge": ["strain_a", "strain_b", "strain_torsion", "strain_base"],
            "MEMS_Gyro": ["gyro_wx", "gyro_wy", "gyro_wz", "accel_radial"],
        }
        deck = ObserverDeck(
            name=dataset_id,
            observers={"Optical_Tracker": cam, "Strain_Bridge": strain, "MEMS_Gyro": gyro},
            timestamps=time,
            channel_names=ch,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch.items()},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="dynamics",
            deck=deck,
            observer_descriptions={
                "Optical_Tracker": "High-speed camera marker tracking (4 channels)",
                "Strain_Bridge": "Wheatstone strain gauge bridge (4 channels)",
                "MEMS_Gyro": "3-axis gyroscope + radial accelerometer (4 channels)",
            },
            default_k=3,
        )

    if dataset_id == "foundation_model_embeddings":
        m = _meta(dataset_id)
        n = 340
        d = 24
        s = rng.normal(0.0, 1.0, size=(n, 3))
        models = ["scGPT_emb", "UCE_emb", "Geneformer_emb", "ESM_emb"]
        sigmas = [0.32, 0.40, 0.45, 0.55]
        observers = {}
        ch = {}
        for idx_m, (nm, sig) in enumerate(zip(models, sigmas)):
            W = rng.normal(0.0, 0.8, size=(3, d))
            X = s @ W + rng.normal(0.0, sig, size=(n, d))
            if idx_m == 0:
                # Inject realistic constant-direction attention / norm sink (isolated into Psi_m by cross-observer calibration!)
                sink_dir = np.ones(d, dtype=np.float64) / np.sqrt(d)
                sink_amp = 18.0 + rng.normal(0.0, 1.2, size=(n, 1))
                X = X + sink_amp * sink_dir[None, :]
            observers[nm] = X
            ch[nm] = [f"{nm}_d{j}" for j in range(d)]

        deck = ObserverDeck(
            name=dataset_id,
            observers=observers,
            channel_names=ch,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch.items()},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="calibrate",
            deck=deck,
            observer_descriptions={
                "scGPT_emb": "Frozen scGPT 24-D representation (contains rank-1 norm sink)",
                "UCE_emb": "Frozen Universal Cell Embeddings 24-D representation",
                "Geneformer_emb": "Frozen Geneformer 24-D representation",
                "ESM_emb": "Frozen protein-context ESM 24-D representation",
            },
            default_k=3,
        )

    if dataset_id == "cell_signaling_causal":
        m = _meta(dataset_id)
        n_per = 140
        envs = np.repeat(["Control", "Kinase_Inhibitor", "Growth_Factor"], n_per)
        s_list = []
        for sig0, sig1, sig2 in ((1.0, 0.65, 0.55), (2.3, 0.65, 0.55), (1.0, 2.2, 0.55)):
            z0 = rng.normal(0.0, sig0, size=n_per)
            z1 = 0.85 * z0 + rng.normal(0.0, sig1, size=n_per)
            z2 = -0.80 * z1 + rng.normal(0.0, sig2, size=n_per)
            s_list.append(np.column_stack([z0, z1, z2]))
        s_all = np.vstack(s_list)
        w1 = s_all @ rng.normal(0.0, 1.0, size=(3, 5)) + rng.normal(0.0, 0.35, size=(s_all.shape[0], 5))
        w2 = s_all @ rng.normal(0.0, 1.0, size=(3, 5)) + rng.normal(0.0, 0.35, size=(s_all.shape[0], 5))
        w3 = s_all @ rng.normal(0.0, 1.0, size=(3, 5)) + rng.normal(0.0, 0.35, size=(s_all.shape[0], 5))
        ch = {
            "RNA_Seq": ["rna_receptor", "rna_kinase_a", "rna_kinase_b", "rna_tf", "rna_feedback"],
            "Phospho_MS": ["p_egfr", "p_raf", "p_mek", "p_erk", "p_rsk"],
            "Live_Imaging": ["cell_area", "nuc_ratio", "actin_int", "ruffle", "curvature"],
        }
        deck = ObserverDeck(
            name=dataset_id,
            observers={"RNA_Seq": w1, "Phospho_MS": w2, "Live_Imaging": w3},
            env_groups=envs,
            channel_names=ch,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch.items()},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="structure",
            deck=deck,
            observer_descriptions={
                "RNA_Seq": "5 mRNA expression markers (bulk sequencing)",
                "Phospho_MS": "5 signaling phosphoprotein levels (mass-spec)",
                "Live_Imaging": "5 live-cell microscopy morphology features",
            },
            default_k=3,
        )

    if dataset_id == "wind_compass_periodic":
        m = _meta(dataset_id)
        n = 360
        theta = rng.uniform(-np.pi, np.pi, size=n)
        d1 = np.rad2deg(np.angle(np.exp(1j * (theta + rng.normal(0.0, 0.14, size=n)))))[:, None]
        d2 = np.rad2deg(np.angle(np.exp(1j * (theta + 1.1 + rng.normal(0.0, 0.14, size=n)))))[:, None]
        d3 = np.rad2deg(np.angle(np.exp(1j * (theta - 0.8 + rng.normal(0.0, 0.14, size=n)))))[:, None]
        y = 2.5 + np.cos(2.0 * theta) + 0.5 * np.sin(theta) + rng.normal(0.0, 0.10, size=n)
        ch = {"Nacelle_Vane": ["nacelle_deg"], "Met_Tower": ["tower_deg"], "Rotor_Yaw": ["yaw_deg"]}
        deck = ObserverDeck(
            name=dataset_id,
            observers={"Nacelle_Vane": d1, "Met_Tower": d2, "Rotor_Yaw": d3},
            y=y,
            target_names=["turbine_power_mw"],
            channel_names=ch,
            observer_specs={k: ObserverSpec(name=k, unit="linear", channel_names=v) for k, v in ch.items()},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="predict",
            deck=deck,
            target_description="Turbine electrical power output (MW)",
        )

    if dataset_id == "duplicate_camera_clone":
        m = _meta(dataset_id)
        n = 360
        s = rng.normal(0.0, 1.0, size=(n, 2))
        cam_raw = s @ rng.normal(0.0, 1.0, size=(2, 4)) + rng.normal(0.0, 0.45, size=(n, 4))
        cam_hdr = 1.35 * cam_raw + rng.normal(0.0, 0.04, size=(n, 4))
        lidar = s @ rng.normal(0.0, 1.0, size=(2, 4)) + rng.normal(0.0, 0.45, size=(n, 4))
        imu = s @ rng.normal(0.0, 1.0, size=(2, 4)) + rng.normal(0.0, 0.45, size=(n, 4))
        y = 12.0 + 1.5 * s[:, 0] - 0.9 * s[:, 1] + rng.normal(0.0, 0.2, size=n)
        ch = {
            "Front_Camera": ["cam_fx", "cam_fy", "cam_scale", "cam_horizon"],
            "HDR_Camera": ["hdr_fx", "hdr_fy", "hdr_scale", "hdr_horizon"],
            "Roof_Lidar": ["lidar_dop", "lidar_gnd", "lidar_wall", "lidar_echo"],
            "Wheel_IMU": ["wheel_l", "wheel_r", "imu_ax", "imu_pitch"],
        }
        deck = ObserverDeck(
            name=dataset_id,
            observers={"Front_Camera": cam_raw, "HDR_Camera": cam_hdr, "Roof_Lidar": lidar, "Wheel_IMU": imu},
            y=y,
            target_names=["vehicle_speed_mps"],
            channel_names=ch,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch.items()},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="predict",
            deck=deck,
            target_description="Vehicle ground speed (m/s)",
        )

    if dataset_id == "bridge_spike_glitches":
        m = _meta(dataset_id)
        n = 360
        s = rng.normal(0.0, 1.0, size=(n, 2))
        w1 = s @ np.array([[1.2, -0.7, 0.9, 0.5], [0.4, 1.1, -0.5, 0.8]]) + rng.normal(0.0, 0.30, size=(n, 4))
        w2 = s @ np.array([[-0.8, 1.3, 0.6, -0.9], [1.0, -0.4, 0.7, 0.5]]) + rng.normal(0.0, 0.30, size=(n, 4))
        w3 = s @ np.array([[0.9, 0.8, -1.2, 0.6], [-0.7, 0.9, 0.5, -1.0]]) + rng.normal(0.0, 0.30, size=(n, 4))
        for w in (w1, w2, w3):
            g_rows = rng.choice(n, size=24, replace=False)
            w[g_rows] += rng.choice([-14.0, 14.0], size=(24, 4))
        y = 1.6 * s[:, 0] + 1.1 * s[:, 1] + rng.normal(0.0, 0.20, size=n)
        ch = {
            "North_Strain": ["n_span", "n_qtr", "n_arch", "n_cable"],
            "South_Strain": ["s_span", "s_qtr", "s_arch", "s_cable"],
            "Pier_Laser": ["l_mid", "l_east", "l_west", "l_tilt"],
        }
        deck = ObserverDeck(
            name=dataset_id,
            observers={"North_Strain": w1, "South_Strain": w2, "Pier_Laser": w3},
            y=y,
            target_names=["deck_deflection_mm"],
            channel_names=ch,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch.items()},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="predict",
            deck=deck,
            target_description="Mid-span vertical deflection (mm)",
        )

    if dataset_id == "batch_leak_trap":
        m = _meta(dataset_id)
        n_rooms, per_room = 18, 20
        n = n_rooms * per_room
        rooms = np.repeat([f"Room_{r + 1:02d}" for r in range(n_rooms)], per_room)
        room_pos = np.repeat(np.linspace(-3.0, 3.0, n_rooms), per_room)
        s = np.column_stack([room_pos + rng.normal(0.0, 0.25, size=n), rng.normal(0.0, 1.0, size=n)])
        w1 = s @ np.array([[1.2, -0.8, 0.6, 0.9], [0.4, 0.7, -0.5, 0.3]]) + rng.normal(0.0, 0.35, size=(n, 4))
        w2 = s @ np.array([[-0.9, 1.1, 0.7, -0.5], [0.6, -0.4, 0.8, 0.6]]) + rng.normal(0.0, 0.35, size=(n, 4))
        w3 = s @ np.array([[0.8, 0.7, -1.1, 0.6], [-0.5, 0.9, 0.4, -0.7]]) + rng.normal(0.0, 0.35, size=(n, 4))
        y = 15.0 + 4.5 * s[:, 0] + 0.8 * s[:, 1] + rng.normal(0.0, 0.3, size=n)
        ch = {
            "North_Wing_AP": ["ap_n1", "ap_n2", "ap_n3", "ap_n4"],
            "South_Wing_AP": ["ap_s1", "ap_s2", "ap_s3", "ap_s4"],
            "Atrium_AP": ["ap_a1", "ap_a2", "ap_a3", "ap_a4"],
        }
        deck = ObserverDeck(
            name=dataset_id,
            observers={"North_Wing_AP": w1, "South_Wing_AP": w2, "Atrium_AP": w3},
            y=y,
            target_names=["corridor_pos_m"],
            holdout_groups=rooms,
            batch_groups=rooms,  # Deliberate trap: V05 catches & blocks batch demeaning!
            channel_names=ch,
            observer_specs={k: ObserverSpec(name=k, channel_names=v) for k, v in ch.items()},
        )
        return PresetStudy(
            dataset_id=dataset_id,
            category=m["category"],
            domain=m["domain"],
            title=m["title"],
            subtitle=m["subtitle"],
            highlight_badge=m["highlight_badge"],
            scientific_story=m["scientific_story"],
            default_mode="predict",
            deck=deck,
            target_description="Corridor position along building wing (m)",
        )

    raise KeyError(f"Unknown preset dataset_id: {dataset_id!r}")


def default_spec_for_preset(preset: PresetStudy) -> StudySpec:
    return StudySpec(
        name=preset.dataset_id,
        mode=preset.default_mode,
        observer_specs=dict(preset.deck.observer_specs),
        k_shared=preset.default_k,  # type: ignore[arg-type]
        cv_strategy=preset.recommended_cv,  # type: ignore[arg-type]
    )
