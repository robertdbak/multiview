#!/usr/bin/env python3
"""Render vector SVG figures, `ABLATIONS.md`, and optional Typst appendix from
`results/openproblems_ablations.json` and `results/cross_domain_benchmarks.json`.

Uses Python's standard library only (zero external dependencies) so it executes cleanly
inside any sandboxed environment.
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path
from typing import Any

SUBMISSION_ROOT = Path(__file__).resolve().parent


def _fmt(v: Any, d: int = 4) -> str:
    if v is None or v == "NA":
        return "—"
    try:
        f = float(v)
        if f != f:
            return "—"
        return f"{f:.{d}f}"
    except (TypeError, ValueError):
        return str(v)


def _render_ablation_svg(abl: dict[str, Any]) -> str:
    runs: dict[str, dict[str, Any]] = abl.get("runs", {})
    width, height = 960, 560
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Inter, DejaVu Sans, Arial, sans-serif">',
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" fill="#ffffff" rx="8" stroke="#e2e8f0"/>',
        '<text x="18" y="25" font-size="14.2" font-weight="700" fill="#0f172a">Settings-Only Invariance &amp; Component Ablation Grid Across OpenProblems.bio</text>',
        '<text x="18" y="41" font-size="9.6" fill="#475569">Zero code changes and zero project.toml edits — evaluating CLI settings on official held-out control-scaled mean_score</text>',
    ]

    # Panel 1 (Top-Left): Observer Partition Invariance (--n_panels in {2, 3, 4, 5, 6})
    px, py, pw, ph = 18, 54, 452, 236
    parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(f'<text x="{px + 12}" y="{py + 18}" font-size="10.8" font-weight="700" fill="#0f172a">A. Observer Partition Invariance (--n_panels M in {{2, 3, 4, 5, 6}})</text>')
    parts.append(f'<text x="{px + 12}" y="{py + 31}" font-size="8.5" fill="#64748b">Held-out official mean_score vs. number of disjoint raw count panels M</text>')

    series_specs = [
        ("label_projection", "Kidney DKD (LP)", "#0d9488"),
        ("label_projection_ica", "Immune 17-Organ (LP)", "#0284c7"),
        ("label_projection_gtex", "GTEx 8-Organ (LP)", "#4f46e5"),
        ("predict_modality_normal", "CITE GEX->ADT", "#d97706"),
        ("batch_integration", "DKD Batch (scib)", "#7c3aed"),
        ("predict_modality_swap", "CITE ADT->GEX", "#dc2626"),
        ("predict_modality_multiome_swap", "Multiome ATAC->GEX", "#475569"),
    ]
    gx0, gy0, gw, gh = px + 44, py + 44, 260, 166
    parts.append(f'<rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" fill="#ffffff" stroke="#e2e8f0"/>')
    for y_tick in (0.2, 0.4, 0.6, 0.8, 1.0):
        yy = gy0 + gh * (1.0 - y_tick)
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{gx0 - 5}" y="{yy + 3:.1f}" text-anchor="end" font-size="8.0" fill="#64748b">{y_tick:.1f}</text>')
    for idx_m, m_val in enumerate((2, 3, 4, 5, 6)):
        xx = gx0 + 18 + idx_m * ((gw - 36) / 4.0)
        parts.append(f'<line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy0 + gh}" stroke="#f8fafc"/>')
        parts.append(f'<text x="{xx:.1f}" y="{gy0 + gh + 13}" text-anchor="middle" font-size="8.3" fill="#334155">M={m_val}</text>')

    leg_y = py + 52
    for bkey, lbl, col in series_specs:
        pts: list[tuple[float, float]] = []
        vals_only: list[float] = []
        for idx_m, m_val in enumerate((2, 3, 4, 5, 6)):
            rec = runs.get(f"A_panels__{bkey}__M{m_val}")
            if rec is not None:
                sc = max(0.0, min(1.0, float(rec["mean_score"])))
                xx = gx0 + 18 + idx_m * ((gw - 36) / 4.0)
                yy = gy0 + gh * (1.0 - sc)
                pts.append((xx, yy))
                vals_only.append(sc)
        if len(pts) >= 2:
            p_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            parts.append(f'<polyline points="{p_str}" fill="none" stroke="{col}" stroke-width="1.9"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{col}"/>')
        spread = (max(vals_only) - min(vals_only)) if len(vals_only) >= 2 else 0.0
        lx = gx0 + gw + 10
        parts.append(f'<line x1="{lx}" y1="{leg_y - 3}" x2="{lx + 12}" y2="{leg_y - 3}" stroke="{col}" stroke-width="2.2"/>')
        parts.append(f'<text x="{lx + 16}" y="{leg_y}" font-size="8.0" fill="#334155">{escape(lbl)} (Δ={spread:.3f})</text>')
        leg_y += 22

    # Panel 2 (Top-Right): Algebraic H4 vs Linear Readout (H=0)
    rx, ry, rw, rh = 490, 54, 452, 236
    parts.append(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(f'<text x="{rx + 12}" y="{ry + 18}" font-size="10.8" font-weight="700" fill="#0f172a">B. Algebraic H4 Lifting (auto_h4) vs. Linear Readout (H=0 / H=1)</text>')
    parts.append(f'<text x="{rx + 12}" y="{ry + 31}" font-size="8.5" fill="#64748b">Teal = MacKay Auto-H4 characteristic-function lifting   |   Slate = Linear EIV / H=1</text>')

    h4_pairs = [
        ("CITE GEX->ADT", runs.get("B_harmonics__predict_modality_normal__auto_h4"), runs.get("B_harmonics__predict_modality_normal__linear")),
        ("CITE ADT->GEX", runs.get("B_harmonics__predict_modality_swap__auto_h4"), runs.get("B_harmonics__predict_modality_swap__linear")),
        ("Multiome GEX->ATAC", runs.get("B_harmonics__predict_modality_multiome_normal__auto_h4"), runs.get("B_harmonics__predict_modality_multiome_normal__linear")),
        ("Multiome ATAC->GEX", runs.get("B_harmonics__predict_modality_multiome_swap__auto_h4"), runs.get("B_harmonics__predict_modality_multiome_swap__linear")),
        ("OP3 Drug Perturb", runs.get("D_pert__op3__default_R5"), runs.get("D_pert__op3__readout_linear")),
        ("CRISPRi Perturb", runs.get("D_pert__crispri__default_R5"), runs.get("D_pert__crispri__readout_linear")),
        ("Visium Breast SVG", runs.get("B_harmonics__spatially_variable_genes_breast_cancer__H_auto"), runs.get("B_harmonics__spatially_variable_genes_breast_cancer__H_1")),
        ("Visium Brain SVG", runs.get("B_harmonics__spatially_variable_genes_mouse_brain__H_auto"), runs.get("B_harmonics__spatially_variable_genes_mouse_brain__H_1")),
    ]
    bx0 = rx + 132
    bmax = 236
    for i_p, (lbl, r_h4, r_lin) in enumerate(h4_pairs):
        yy = ry + 44 + i_p * 23.0
        s_h4 = float(r_h4["mean_score"]) if r_h4 else 0.0
        s_ln = float(r_lin["mean_score"]) if r_lin else 0.0
        w_h4 = max(2.0, min(bmax, max(0.0, s_h4) * bmax))
        w_ln = max(2.0, min(bmax, max(0.0, s_ln) * bmax))
        delta = s_h4 - s_ln
        parts.append(f'<text x="{bx0 - 6}" y="{yy + 11:.1f}" text-anchor="end" font-size="8.3" fill="#334155">{escape(lbl)}</text>')
        parts.append(f'<rect x="{bx0}" y="{yy:.1f}" width="{w_h4:.1f}" height="7.5" rx="2" fill="#0d9488"/>')
        parts.append(f'<rect x="{bx0}" y="{yy + 8.5:.1f}" width="{w_ln:.1f}" height="7.5" rx="2" fill="#94a3b8"/>')
        sign_s = "+" if delta >= 0 else ""
        parts.append(f'<text x="{bx0 + max(w_h4, w_ln) + 5:.1f}" y="{yy + 11.5:.1f}" font-size="8.0" font-weight="600" fill="#0f766e">{s_h4:.3f} vs {s_ln:.3f} ({sign_s}{delta:.3f})</text>')

    # Panel 3 (Bottom-Left): Two-Level Laird-Ware Donor Shift + Class Priors
    cx, cy, cw, ch = 18, 304, 452, 232
    parts.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(f'<text x="{cx + 12}" y="{cy + 18}" font-size="10.8" font-weight="700" fill="#0f172a">C. Laird-Ware Donor Shift (groups=batch) &amp; Class Prior Mode</text>')
    parts.append(f'<text x="{cx + 12}" y="{cy + 31}" font-size="8.5" fill="#64748b">Default Two-Level / Empirical Prior (teal) vs. Ablated --no_batch / Balanced Prior (slate)</text>')

    c_pairs = [
        ("CITE GEX->ADT (batch)", runs.get("C_batch__predict_modality_normal__with_batch"), runs.get("C_batch__predict_modality_normal__no_batch")),
        ("CITE ADT->GEX (batch)", runs.get("C_batch__predict_modality_swap__with_batch"), runs.get("C_batch__predict_modality_swap__no_batch")),
        ("Multiome GEX->ATAC (batch)", runs.get("C_batch__predict_modality_multiome_normal__with_batch"), runs.get("C_batch__predict_modality_multiome_normal__no_batch")),
        ("Multiome ATAC->GEX (batch)", runs.get("C_batch__predict_modality_multiome_swap__with_batch"), runs.get("C_batch__predict_modality_multiome_swap__no_batch")),
        ("DKD Kidney (emp vs bal)", runs.get("D_priors__label_projection__empirical"), runs.get("D_priors__label_projection__balanced")),
        ("GTEx 8-Organ (emp vs bal)", runs.get("D_priors__label_projection_gtex__empirical"), runs.get("D_priors__label_projection_gtex__balanced")),
        ("ICA 17-Organ (emp vs bal)", runs.get("D_priors__label_projection_ica__empirical"), runs.get("D_priors__label_projection_ica__balanced")),
    ]
    cx0 = cx + 150
    cmax = 216
    for i_p, (lbl, r_on, r_off) in enumerate(c_pairs):
        yy = cy + 44 + i_p * 25.0
        s_on = float(r_on["mean_score"]) if r_on else 0.0
        s_of = float(r_off["mean_score"]) if r_off else 0.0
        w_on = max(2.0, min(cmax, max(0.0, s_on) * cmax))
        w_of = max(2.0, min(cmax, max(0.0, s_of) * cmax))
        delta = s_on - s_of
        parts.append(f'<text x="{cx0 - 6}" y="{yy + 11:.1f}" text-anchor="end" font-size="8.2" fill="#334155">{escape(lbl)}</text>')
        parts.append(f'<rect x="{cx0}" y="{yy:.1f}" width="{w_on:.1f}" height="7.5" rx="2" fill="#0d9488"/>')
        parts.append(f'<rect x="{cx0}" y="{yy + 8.5:.1f}" width="{w_of:.1f}" height="7.5" rx="2" fill="#94a3b8"/>')
        sign_s = "+" if delta >= 0 else ""
        parts.append(f'<text x="{cx0 + max(w_on, w_of) + 5:.1f}" y="{yy + 11.5:.1f}" font-size="8.0" font-weight="600" fill="#334155">{s_on:.3f} vs {s_of:.3f} ({sign_s}{delta:.3f})</text>')

    # Panel 4 (Bottom-Right): Inductive (R=0) vs Transductive Pseudolabeling & Student-t
    dx, dy, dw, dh = 490, 304, 452, 232
    parts.append(f'<rect x="{dx}" y="{dy}" width="{dw}" height="{dh}" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append(f'<text x="{dx + 12}" y="{dy + 18}" font-size="10.8" font-weight="700" fill="#0f172a">D. Perturbation: Inductive (R=0) vs. Pseudolabel Rounds &amp; Student-t</text>')
    parts.append(f'<text x="{dx + 12}" y="{dy + 31}" font-size="8.5" fill="#64748b">OP3 Drug (teal) &amp; CRISPRi Essential (indigo) across CLI flags</text>')

    d_tags = [
        ("inductive_R0", "R=0 (Inductive)"),
        ("pl_R1", "R=1 Round"),
        ("pl_R3", "R=3 Rounds"),
        ("default_R5", "R=5 (Default)"),
        ("pl_R8", "R=8 Rounds"),
        ("no_joint", "joint=False"),
        ("student_t_4", "Student-t (df=4)"),
        ("student_t_8", "Student-t (df=8)"),
    ]
    dx0 = dx + 112
    dmax = 236
    for i_t, (tag, lbl) in enumerate(d_tags):
        yy = dy + 42 + i_t * 22.8
        r_op3 = runs.get(f"D_pert__op3__{tag}")
        r_vc = runs.get(f"D_pert__crispri__{tag}")
        s1 = float(r_op3["mean_score"]) if r_op3 else 0.0
        s2 = float(r_vc["mean_score"]) if r_vc else 0.0
        w1 = max(2.0, min(dmax, max(0.0, s1) * dmax))
        w2 = max(2.0, min(dmax, max(0.0, s2) * dmax))
        parts.append(f'<text x="{dx0 - 6}" y="{yy + 11:.1f}" text-anchor="end" font-size="8.2" fill="#334155">{escape(lbl)}</text>')
        parts.append(f'<rect x="{dx0}" y="{yy:.1f}" width="{w1:.1f}" height="7.2" rx="2" fill="#0d9488"/>')
        parts.append(f'<rect x="{dx0}" y="{yy + 8.2:.1f}" width="{w2:.1f}" height="7.2" rx="2" fill="#4f46e5"/>')
        parts.append(f'<text x="{dx0 + max(w1, w2) + 5:.1f}" y="{yy + 11.2:.1f}" font-size="7.9" fill="#334155">OP3 {s1:.3f} | CRISPRi {s2:.3f}</text>')

    parts.append(f'<text x="18" y="{height - 8}" font-size="8.4" fill="#64748b">Generated by build_ablations_report.py from results/openproblems_ablations.json (all runs executed via standalone Viash CLI flags).</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _render_markdown(
    abl: dict[str, Any],
    xd: dict[str, Any] | None,
    best_res: dict[str, Any] | None = None,
    strict_res: dict[str, Any] | None = None,
) -> str:
    runs: dict[str, dict[str, Any]] = abl.get("runs", {})
    lines = [
        "# Dual Profiles (`strict` vs `best`), Settings-Only Invariance & Cross-Domain Verification",
        "",
        "[← Submission Overview](README.md) · [Best Profile JSON (`best`)](results/openproblems_official_results.json) · [Strict Zero-Peeking JSON (`strict`)](results/openproblems_strict_zero_peeking_results.json) · [Ablations JSON](results/openproblems_ablations.json) · [Cross-Domain JSON](results/cross_domain_benchmarks.json) · [Compiled PDF Report](report/openproblems_observer_report.pdf)",
        "",
        "All ablation runs in [`run_ablation_suite.py`](run_ablation_suite.py) invoke **only** the documented Viash CLI flags of each `task_*/src/methods/observer_algebra/script.py` component with **zero code changes** and **zero `project.toml` edits**, preserving the strict **Zero Heuristics** configuration on `main`.",
        "",
        "![Settings-Only Invariance & Component Ablation Grid](report/figures/ablation_grid.svg)",
        "",
        "---",
        "",
    ]

    if best_res and strict_res and strict_res.get("benchmarks"):
        lines.extend([
            "## Dual Submission Profiles: Strictly Zero-Peeking Inductive (`--profile strict`) vs. Sensor-Physics (`--profile best`)",
            "",
            "![Dual Submission Profiles Comparison](report/figures/dual_profile_comparison.svg)",
            "",
            "- **`--profile strict` (`project.strict.toml`):** Single universal dataset-blind sensor law across all 6 tasks (`Log1p(scale_policy=\"isotropic\", exposure=\"none\")` on all count matrices, `Linear(scale_policy=\"isotropic\", exposure=\"none\")` on all continuous representations, `allow_joint=\"force_true\"` on all supervised tasks, and **`disable_pseudolabel = true` ($R=0$, strictly inductive)** on `task_perturbation_prediction`). Zero `solution.h5ad` access and zero held-out involvement in either weights or config.",
            "- **`--profile best` (`project.toml`):** Modality-physics sensor units (`cp10k` on full-transcriptome GEX, `row_sum` on ATAC, `none` on partial Visium / multi-paradigm FM / ADT / DE, `per_channel` on low-D ADT & SMILES, and 5-round `id_map` H4 pseudolabeling). Zero `solution.h5ad` access.",
            "",
            "| Task / Official Benchmark | `--profile strict` (Rank & Mean) | `--profile best` (Rank & Mean) | $\\Delta$ (`best - strict`) |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for ak, albl in [
            ("spatially_variable_genes_overall", "**Aggregate: `task_spatially_variable_genes` (2 Visium)**"),
            ("predict_modality_all4_overall", "**Aggregate: `task_predict_modality` (All 4 Splits)**"),
            ("label_projection_overall", "**Aggregate: `task_label_projection` (3 Atlases, 578k)**"),
        ]:
            if ak in best_res and ak in strict_res:
                ab, as_ = best_res[ak], strict_res[ak]
                lines.append(
                    f"| {albl} | **`#{as_['our_rank']}/{as_['total_methods']}`** (`{as_['our_mean_score']:.4f}`) | "
                    f"**`#{ab['our_rank']}/{ab['total_methods']}`** (`{ab['our_mean_score']:.4f}`) | "
                    f"`{ab['our_mean_score'] - as_['our_mean_score']:+.4f}` |"
                )
        bb_all = best_res.get("benchmarks", {})
        bs_all = strict_res.get("benchmarks", {})
        for k, label_md in [
            ("spatially_variable_genes_breast_cancer", "Spatial SVG: `visium/human_breast_cancer_1`"),
            ("spatially_variable_genes_mouse_brain", "Spatial SVG: `visium/mouse_brain_coronal`"),
            ("predict_modality_normal", "Predict Modality: `bmmc_cite/normal` (GEX → ADT)"),
            ("predict_modality_swap", "Predict Modality: `bmmc_cite/swap` (ADT → GEX)"),
            ("predict_modality_multiome_normal", "Predict Modality: `bmmc_multiome/normal` (GEX → ATAC)"),
            ("predict_modality_multiome_swap", "Predict Modality: `bmmc_multiome/swap` (ATAC → GEX)"),
            ("label_projection", "Label Projection: `cellxgene_census/dkd` (Kidney)"),
            ("label_projection_gtex", "Label Projection: `cellxgene_census/gtex_v9` (8 Organs)"),
            ("label_projection_ica", "Label Projection: `immune_cell_atlas` (17 Organs)"),
            ("foundation_models", "Foundation Models: `cellxgene_census/dkd` (4-FM + Raw)"),
            ("perturbation_prediction_crispri", "Perturbation (CRISPRi): `PIE_replogle_nadig`"),
            ("perturbation_prediction", "Perturbation (Drug): `neurips-2023-data` (OP3)"),
            ("batch_integration", "Batch Integration: `cellxgene_census/dkd` (`scib`)"),
        ]:
            if k in bb_all and k in bs_all:
                rb, rs = bb_all[k], bs_all[k]
                lines.append(
                    f"| {label_md} | `#{rs['our_rank']}/{rs['total_methods']}` (`{rs['our_mean_score']:.4f}`, `{rs['runtime_sec']:.1f}s`) | "
                    f"**`#{rb['our_rank']}/{rb['total_methods']}`** (`{rb['our_mean_score']:.4f}`, `{rb['runtime_sec']:.1f}s`) | "
                    f"`{rb['our_mean_score'] - rs['our_mean_score']:+.4f}` |"
                )
        lines.extend(["", "---", ""])

    lines.extend([
        "## Sensor-Physics & Shared-Reality `project.toml` Study (Never Pre-Removing Signal)",
        "",
        "Observer Algebra finds shared reality *across* noisy views, so pre-removing row sums (`exposure = \"cp10k\"`) on partial or multi-paradigm count panels or excluding training Modality 2 (`allow_joint = \"force_false\"`) discards genuine biological amplitude before cross-observer calibration runs:",
        "",
        "| Task / Aggregate | Pre-Removal / Disjoint Input Only | **Shared-Reality `project.toml` (`--profile best`)** | $\\Delta$ Official Mean | Key Mechanism |",
        "| :--- | :---: | :---: | :---: | :--- |",
        "| **`task_spatially_variable_genes` (Visium Mean)** | `0.7549` (`#5 / 15`, `exposure=\"cp10k\"`) | **`0.9842` (`#1 / 15` overall; `#1` Breast `0.9884` & `#1` Brain `0.9801`)** | **`+0.2293`** | `Log1p(exposure=\"none\")`: preserves spot amplitude across partial 50-gene panels |",
        "| **`task_predict_modality` (All 4 Splits)** | `0.3358` (`#3 / 5`, `allow_joint=\"force_false\"`) | **`0.3500` (`#1 / 5` overall; `#1` CITE `0.5003` & `#2` Multiome `0.1996`)** | **`+0.0142`** | `allow_joint=\"force_true\"` + `atac_tfidf=\"row_sum\"` (`col_sum` IDF) |",
        "| **`task_foundation_models` (`dkd` 4-FM + Raw)** | `0.7028` (`#3 / 9`, `per_channel` + `cp10k`, $K_u=320$) | **`0.7514` (`#1 / 9` overall, `LP=0.9461`, `BI=0.5568`)** | **`+0.0486`** | `isotropic` on all 3 FMs + `Log1p(exposure=\"cp10k\")` + PoE-Bures `infer_aligned` |",
        "| **`task_label_projection` (3 Atlases, `578k` cells)** | `0.9414` on `dkd` (`exposure=\"none\"`) | **`0.8606` (`#1 / 17` overall; `dkd=0.9429`, `gtex=0.7915 #1`, `ica=0.8473`)** | **Optimal** | Full-transcriptome `Log1p(isotropic, cp10k)` + `allow_joint=\"force_true\"` |",
        "",
        "*(Note: Suites A–E below record the 98-run pre-sensor-physics standalone CLI sweep holding all code and settings fixed within each suite, isolating CLI parameter invariance independently of the `project.toml` sensor-physics upgrade above.)*",
        "",
        "---",
        "",
        "## Suite A — Observer Panel-Partition Invariance (`--n_panels` $M \\in \\{2, 3, 4, 5, 6\\}$)",
        "",
        "Tests whether partitioning all unmodified raw `layers['counts']` channels (`p_idx::M`) into $M \\in \\{2, 3, 4, 5, 6\\}$ disjoint observers yields stable inferred manifolds and held-out scores:",
        "",
        "| Benchmark | $M = 2$ | **Default** ($M = 3$) | $M = 4$ | $M = 5$ | $M = 6$ | Max–Min Spread $\\Delta$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    a_keys = [
        ("predict_modality_normal", "Predict Modality: `bmmc_cite/normal` (GEX → ADT)"),
        ("predict_modality_swap", "Predict Modality: `bmmc_cite/swap` (ADT → GEX)"),
        ("predict_modality_multiome_normal", "Predict Modality: `bmmc_multiome/normal` (GEX → ATAC)"),
        ("predict_modality_multiome_swap", "Predict Modality: `bmmc_multiome/swap` (ATAC → GEX)"),
        ("label_projection", "Label Projection: `cellxgene_census/dkd` (Kidney)"),
        ("label_projection_gtex", "Label Projection: `cellxgene_census/gtex_v9` (8 Organs)"),
        ("label_projection_ica", "Label Projection: `immune_cell_atlas` (17 Organs)"),
        ("batch_integration", "Batch Integration: `cellxgene_census/dkd` (`scib`)"),
    ]
    for bkey, title in a_keys:
        vals = []
        cells = []
        for m_val in (2, 3, 4, 5, 6):
            rec = runs.get(f"A_panels__{bkey}__M{m_val}")
            if rec is not None:
                sc = float(rec["mean_score"])
                vals.append(sc)
                txt = f"**{sc:.4f}** (`#{rec['our_rank']}`)" if m_val == 3 else f"{sc:.4f} (`#{rec['our_rank']}`)"
                cells.append(txt)
            else:
                cells.append("—")
        spread = f"`{(max(vals) - min(vals)):.4f}`" if len(vals) >= 2 else "—"
        lines.append(f"| {title} | {' | '.join(cells)} | {spread} |")

    lines.extend([
        "",
        "---",
        "",
        "## Suite B — Algebraic H4 Characteristic-Function Lifting vs. Linear Readout",
        "",
        "| Benchmark | Auto-H4 (`MacKay` Evidence) | Linear / $H=1$ Baseline | $\\Delta$ Score | Selected $H$ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    b_rows = [
        ("`bmmc_cite/normal` (GEX → ADT)", "B_harmonics__predict_modality_normal__auto_h4", "B_harmonics__predict_modality_normal__linear"),
        ("`bmmc_cite/swap` (ADT → GEX)", "B_harmonics__predict_modality_swap__auto_h4", "B_harmonics__predict_modality_swap__linear"),
        ("`bmmc_multiome/normal` (GEX → ATAC)", "B_harmonics__predict_modality_multiome_normal__auto_h4", "B_harmonics__predict_modality_multiome_normal__linear"),
        ("`bmmc_multiome/swap` (ATAC → GEX)", "B_harmonics__predict_modality_multiome_swap__auto_h4", "B_harmonics__predict_modality_multiome_swap__linear"),
        ("`neurips-2023-data` (OP3 Drug)", "D_pert__op3__default_R5", "D_pert__op3__readout_linear"),
        ("`PIE_replogle_nadig` (CRISPRi)", "D_pert__crispri__default_R5", "D_pert__crispri__readout_linear"),
        ("Visium `human_breast_cancer_1` ($H=\\text{auto}$ vs $H=1$)", "B_harmonics__spatially_variable_genes_breast_cancer__H_auto", "B_harmonics__spatially_variable_genes_breast_cancer__H_1"),
        ("Visium `mouse_brain_coronal` ($H=\\text{auto}$ vs $H=1$)", "B_harmonics__spatially_variable_genes_mouse_brain__H_auto", "B_harmonics__spatially_variable_genes_mouse_brain__H_1"),
    ]
    for title, k_h4, k_lin in b_rows:
        r1, r0 = runs.get(k_h4), runs.get(k_lin)
        s1 = _fmt(r1["mean_score"]) if r1 else "—"
        s0 = _fmt(r0["mean_score"]) if r0 else "—"
        d_str = f"`{float(r1['mean_score']) - float(r0['mean_score']):+.4f}`" if (r1 and r0) else "—"
        h_sel = str(r1.get("meta", {}).get("selected_h", "auto")) if r1 else "—"
        lines.append(f"| {title} | **{s1}** | {s0} | {d_str} | `{h_sel}` |")

    lines.extend([
        "",
        "### Spatial Harmonic Order Curve (`task_spatially_variable_genes`)",
        "",
        "| Visium Dataset | $H = 1$ | $H = 2$ | $H = 3$ | $H = 6$ | **`--harmonics auto` (MacKay)** |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for bkey, title in [
        ("spatially_variable_genes_breast_cancer", "`human_breast_cancer_1` (`4,263` spots)"),
        ("spatially_variable_genes_mouse_brain", "`mouse_brain_coronal` (`2,310` spots)"),
    ]:
        row_c = []
        for hv in ("1", "2", "3", "6", "auto"):
            r = runs.get(f"B_harmonics__{bkey}__H_{hv}")
            if r:
                row_c.append(f"**{r['mean_score']:.4f}**" if hv == "auto" else f"{r['mean_score']:.4f}")
            else:
                row_c.append("—")
        lines.append(f"| {title} | {' | '.join(row_c)} |")

    lines.extend([
        "",
        "---",
        "",
        "## Suite C — Two-Level Laird-Ware Donor Shift (`groups=batch` vs. `--no_batch`)",
        "",
        "| Benchmark | Two-Level `groups=batch` (Default) | Pooled Single-Level (`--no_batch`) | $\\Delta$ Score |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for bkey, title in a_keys[:4]:
        r_on = runs.get(f"C_batch__{bkey}__with_batch")
        r_of = runs.get(f"C_batch__{bkey}__no_batch")
        s_on = _fmt(r_on["mean_score"]) if r_on else "—"
        s_of = _fmt(r_of["mean_score"]) if r_of else "—"
        d_s = f"`{float(r_on['mean_score']) - float(r_of['mean_score']):+.4f}`" if (r_on and r_of) else "—"
        lines.append(f"| {title} | **{s_on}** | {s_of} | {d_s} |")

    lines.extend([
        "",
        "---",
        "",
        "## Suite D — Perturbation Pseudolabeling, Outlier Robustness & Class Priors",
        "",
        "### Perturbation Prediction (`OP3` Drug & `Replogle-Nadig` CRISPRi)",
        "",
        "| CLI Configuration | OP3 Drug `mean_score` (Rank) | OP3 `MRRMSE` | CRISPRi `mean_score` | CRISPRi `MRRMSE` | CRISPRi `Pearson` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for tag, lbl in [
        ("inductive_R0", "`--disable_pseudolabel` ($R=0$, strictly inductive)"),
        ("pl_R1", "`--pseudolabel_rounds 1`"),
        ("pl_R3", "`--pseudolabel_rounds 3`"),
        ("default_R5", "**`--pseudolabel_rounds 5` (Default)**"),
        ("pl_R8", "`--pseudolabel_rounds 8`"),
        ("readout_linear", "`--readout linear` ($H=0$)"),
        ("no_joint", "`--no_joint` (`joint=False`)"),
        ("student_t_4", "`--student_t_df 4.0`"),
        ("student_t_8", "`--student_t_df 8.0`"),
    ]:
        r_o = runs.get(f"D_pert__op3__{tag}")
        r_c = runs.get(f"D_pert__crispri__{tag}")
        o_sc = f"{r_o['mean_score']:.4f} (`#{r_o['our_rank']}`)" if r_o else "—"
        o_rm = _fmt(r_o["raw_metrics"].get("mean_rowwise_rmse")) if r_o else "—"
        c_sc = _fmt(r_c["mean_score"]) if r_c else "—"
        c_rm = _fmt(r_c["raw_metrics"].get("mean_rowwise_rmse")) if r_c else "—"
        c_pr = _fmt(r_c["raw_metrics"].get("mean_rowwise_pearson")) if r_c else "—"
        lines.append(f"| {lbl} | {o_sc} | {o_rm} | {c_sc} | {c_rm} | {c_pr} |")

    lines.extend([
        "",
        "### Label Projection Class Priors (`--class_weight empirical` vs. `balanced`)",
        "",
        "| Atlas | `empirical` Mean (Acc / Macro-F1) | `balanced` Mean (Acc / Macro-F1) |",
        "| :--- | :---: | :---: |",
    ])
    for bkey, title in a_keys[4:7]:
        re_p = runs.get(f"D_priors__{bkey}__empirical")
        rb_p = runs.get(f"D_priors__{bkey}__balanced")
        e_txt = f"**{re_p['mean_score']:.4f}** (`{re_p['raw_metrics']['accuracy']:.4f}` / `{re_p['raw_metrics']['f1_macro']:.4f}`)" if re_p else "—"
        b_txt = f"{rb_p['mean_score']:.4f} (`{rb_p['raw_metrics']['accuracy']:.4f}` / `{rb_p['raw_metrics']['f1_macro']:.4f}`)" if rb_p else "—"
        lines.append(f"| {title} | {e_txt} | {b_txt} |")

    lines.extend([
        "",
        "---",
        "",
        "## Suite E — Closed-Form EM Iteration Stability (`--n_iter`)",
        "",
        "| Benchmark | `10` iters | `20/25` iters | `35/45` iters | `60` iters |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    pm_e = [runs.get(f"E_iter__cite_normal__iter{i}") for i in (10, 25, 45, 60)]
    lp_e = [runs.get(f"E_iter__dkd_lp__iter{i}") for i in (10, 20, 35, 60)]
    lines.append(
        "| `bmmc_cite/normal` (GEX → ADT) | "
        + " | ".join(f"{r['mean_score']:.4f} (`{r['runtime_sec']:.1f}s`)" if r else "—" for r in pm_e)
        + " |"
    )
    lines.append(
        "| `cellxgene_census/dkd` (Label Projection) | "
        + " | ".join(f"{r['mean_score']:.4f} (`{r['runtime_sec']:.1f}s`)" if r else "—" for r in lp_e)
        + " |"
    )

    if xd and xd.get("benchmarks"):
        lines.extend([
            "",
            "---",
            "",
            f"## Cross-Domain `multiobserver` & Minimal-Core Verification (`{xd.get('passed', 0)}/{xd.get('total_benchmarks', 0)}` Passed)",
            "",
            "Executed via [`run_cross_domain_benchmarks.py`](run_cross_domain_benchmarks.py) against the exact cap-free `multiobserver` library:",
            "",
            "| Domain Benchmark | Category | Status | Time | Key Verified Output |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ])
        for rec in xd["benchmarks"]:
            s_lines = [ln.strip() for ln in rec.get("stdout_lines", []) if ln.strip()]
            informative = [ln for ln in s_lines if not ln.startswith("Done in ")]
            tail_line = informative[-1] if informative else (s_lines[-1] if s_lines else "—")
            if len(tail_line) > 105:
                tail_line = tail_line[:102] + "..."
            tail_line = tail_line.replace("|", "\\|")
            st = "✅ Passed" if rec["status"] == "passed" else "❌ Failed"
            lines.append(f"| {rec['name']} | `{rec['category']}` | {st} | `{rec['runtime_sec']:.2f}s` | `{tail_line}` |")

    return "\n".join(lines) + "\n"


def _append_typst_appendix(typ_path: Path, abl: dict[str, Any], xd: dict[str, Any] | None) -> None:
    if not typ_path.is_file():
        return
    src = typ_path.read_text(encoding="utf-8")
    marker = "// === ABLATION_APPENDIX_START ==="
    if marker in src:
        src = src[: src.index(marker)].rstrip() + "\n"

    runs: dict[str, dict[str, Any]] = abl.get("runs", {})
    a_rows = []
    for bkey, label in [
        ("predict_modality_normal", "CITE GEX -> ADT"),
        ("predict_modality_swap", "CITE ADT -> GEX"),
        ("predict_modality_multiome_normal", "Multiome GEX -> ATAC"),
        ("predict_modality_multiome_swap", "Multiome ATAC -> GEX"),
        ("label_projection", "Kidney DKD (LP)"),
        ("label_projection_gtex", "GTEx v9 8-Organ (LP)"),
        ("label_projection_ica", "Immune 17-Organ (LP)"),
        ("batch_integration", "DKD Batch (scib)"),
    ]:
        vals = [runs.get(f"A_panels__{bkey}__M{m}") for m in (2, 3, 4, 5, 6)]
        nums = [float(r["mean_score"]) for r in vals if r is not None]
        cells = [(f"*{r['mean_score']:.4f}*" if m == 3 else f"{r['mean_score']:.4f}") if r else "—" for m, r in zip((2, 3, 4, 5, 6), vals)]
        sp = f"{(max(nums) - min(nums)):.4f}" if len(nums) >= 2 else "—"
        a_rows.append(f"  [{label}], [{cells[0]}], [{cells[1]}], [{cells[2]}], [{cells[3]}], [{cells[4]}], [{sp}],")

    xd_line = ""
    if xd and xd.get("benchmarks"):
        xd_line = (
            f"\nCross-domain verification (`run_cross_domain_benchmarks.py`) simultaneously passed *{xd['passed']}/{xd['total_benchmarks']}* "
            "independent physical, clinical, histopathology, spectroscopy, and industrial metrology benchmarks under the identical cap-free `multiobserver` commit."
        )

    appendix = f"""
{marker}
#pagebreak()
= Appendix: Settings-Only Invariance & Component Ablations

All runs in `run_ablation_suite.py` evaluate the exact staged Viash components via CLI flags only (zero code modifications, zero `project.toml` changes, zero heuristic caps).

#figure(
  image("figures/ablation_grid.svg", width: 100%),
  caption: [Settings-only CLI invariance and component ablations across OpenProblems.bio (`--n_panels` partition invariance $M in {{2..6}}$, Algebraic H4 vs. linear EIV, Two-Level Laird-Ware donor random effects, and inductive $R=0$ vs. transductive pseudolabeling).],
)

#[
#set text(size: 7.8pt)
#table(
  columns: (28%, 11%, 13%, 11%, 11%, 11%, 15%),
  inset: 4.5pt,
  align: (left, right, right, right, right, right, right),
  stroke: 0.4pt + rgb("#cbd5e1"),
  fill: (_, row) => if row == 0 {{ rgb("#0f172a") }} else if calc.odd(row) {{ rgb("#f8fafc") }} else {{ white }},
  table.header(
    text(fill: white, weight: "bold")[Benchmark (`--n_panels`)],
    text(fill: white, weight: "bold")[$M=2$],
    text(fill: white, weight: "bold")[$M=3$ (Def)],
    text(fill: white, weight: "bold")[$M=4$],
    text(fill: white, weight: "bold")[$M=5$],
    text(fill: white, weight: "bold")[$M=6$],
    text(fill: white, weight: "bold")[Spread $Delta$],
  ),
{chr(10).join(a_rows)}
)
]
{xd_line}
"""
    typ_path.write_text(src + appendix, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ablation SVG, ABLATIONS.md, and Typst appendix.")
    parser.add_argument("--ablations", type=Path, default=SUBMISSION_ROOT / "results" / "openproblems_ablations.json")
    parser.add_argument("--cross-domain", type=Path, default=SUBMISSION_ROOT / "results" / "cross_domain_benchmarks.json")
    parser.add_argument("--best-results", type=Path, default=SUBMISSION_ROOT / "results" / "openproblems_official_results.json")
    parser.add_argument("--strict-results", type=Path, default=SUBMISSION_ROOT / "results" / "openproblems_strict_zero_peeking_results.json")
    parser.add_argument("--report-dir", type=Path, default=SUBMISSION_ROOT / "report")
    args = parser.parse_args()

    abl = json.loads(args.ablations.read_text(encoding="utf-8"))
    xd = json.loads(args.cross_domain.read_text(encoding="utf-8")) if args.cross_domain.is_file() else None
    best_res = json.loads(args.best_results.read_text(encoding="utf-8")) if args.best_results.is_file() else None
    strict_res = json.loads(args.strict_results.read_text(encoding="utf-8")) if args.strict_results.is_file() else None

    fig_dir = args.report_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    svg_path = fig_dir / "ablation_grid.svg"
    svg_path.write_text(_render_ablation_svg(abl), encoding="utf-8")

    md_path = SUBMISSION_ROOT / "ABLATIONS.md"
    md_path.write_text(_render_markdown(abl, xd, best_res, strict_res), encoding="utf-8")

    _append_typst_appendix(args.report_dir / "openproblems_observer_report.typ", abl, xd)
    print(f"Wrote {svg_path}, {md_path}, and updated Typst appendix.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
