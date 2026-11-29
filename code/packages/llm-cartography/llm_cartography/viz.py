"""Matplotlib & Standalone HTML Plotting Helpers (`llm_cartography.viz`).

Provides 1-call multi-panel figures and standalone HTML reports for:
  • `plot_concept_tomogram`       : Birth-sorted `Spaces x Layers` AUROC tomogram (`0.5B`, `1.7B`, `9B`, or custom scan).
  • `plot_concept_probe`          : 3-panel custom concept geometry (`2D Blind Scatter` + `Layer Curve` + `Co-Localization`).
  • `plot_book_entity_trace`      : 2-panel narrative character-slot simplex & all-layer separation curve.
  • `plot_pontryagin_horizon`     : 2-panel continuous Pontryagin Adjoint Co-State density `p_l(T, s)` & mass breakdown.
  • `plot_passage_audit`          : 3-panel label-free long-passage audit (`ManifoldGuard` + `Solo-TCH` + `Koopman Innovation`).
  • `plot_long_context_dashboard` : 4-panel `256 -> 128K` multi-architecture overview from `carto.atlas_bundle`.
  • `export_standalone_html_report`: Self-contained single-file interactive `.html` report for any analysis dict.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

PALETTE = (
    "#0284c7",
    "#059669",
    "#d97706",
    "#dc2626",
    "#7c3aed",
    "#db2777",
    "#0d9488",
    "#4f46e5",
)


def _get_pyplot() -> Any:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "llm_cartography_mpl"))
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.facecolor": "#f8fafc",
        "figure.facecolor": "white",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.alpha": 0.28,
    })
    return plt


def _maybe_save(fig: Any, save_path: Optional[Union[str, Path]], dpi: int = 200) -> Any:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return fig


def plot_concept_tomogram(
    atlas_or_scan: Mapping[str, Any],
    *,
    model: str = "Qwen3.5-9B",
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Renders a birth-sorted `Spaces x Layers` Blind-64D tomogram heatmap from `carto.atlas_bundle` or `scan` JSON."""
    plt = _get_pyplot()
    spaces = list(atlas_or_scan.get("spaces", []))
    if not spaces:
        raise ValueError("No `spaces` entries found in `atlas_or_scan`.")

    key_map = {
        "Qwen3.5-9B": "q9b_b64",
        "Qwen2.5-0.5B": "qwen_b64",
        "LFM3-1.7B": "lfm_b64",
        "SmolLM-135M": "smol_b64",
    }
    curve_key = key_map.get(model, "auroc_curve")
    if curve_key not in spaces[0]:
        curve_key = "auroc_curve" if "auroc_curve" in spaces[0] else "qwen_b64"

    mat = np.asarray([sp[curve_key] for sp in spaces], dtype=np.float64)
    n_sp, n_l = mat.shape

    fig, ax = plt.subplots(figsize=(10.8, max(5.8, 0.27 * n_sp + 1.5)))
    ax.grid(False)
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.48, vmax=1.00)
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="Out-of-Split Blind-64D AUROC")

    pks = np.argmax(mat, axis=1)
    ax.plot(pks, np.arange(n_sp), "o", color="#ef4444", ms=4.8, markeredgecolor="white", markeredgewidth=0.5, label="Peak Layer")
    ax.set_yticks(np.arange(n_sp))
    ax.set_yticklabels([f"{sp['title'][:28]} (pk L{int(pks[i])})" for i, sp in enumerate(spaces)], fontsize=7.6, fontweight="bold")

    xt = np.unique(np.linspace(0, n_l - 1, min(9, n_l), dtype=int))
    ax.set_xticks(xt)
    ax.set_xticklabels([f"L{int(x)}" for x in xt], fontweight="bold")
    ax.set_xlabel(f"Layer Index L0 (Embed) → L{n_l - 1} (Final Norm)")
    ax.set_title(f"All-Layer Category-Blind Concept Tomogram — {model} ({n_sp}×{n_l})")
    ax.legend(loc="lower right", fontsize=7.8)
    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_concept_probe(
    probe_result: Mapping[str, Any],
    *,
    layer: Optional[int] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Renders a 3-panel summary of `carto.probe_custom_concept_space(...)`."""
    plt = _get_pyplot()
    l_sel = int(layer) if layer is not None else int(probe_result["peak_layer"])
    curve = np.asarray(probe_result["auroc_curve"], dtype=np.float64)
    xs, ys = probe_result["xy_by_layer"][l_sel]
    xs_a, ys_a = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    cls_a = np.asarray(probe_result["cls"], dtype=np.int32)
    labels = list(probe_result["labels"])

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6))

    # Panel 1: 2D Blind Scatter
    ax = axes[0]
    for c_id in sorted(set(cls_a.tolist())):
        mk = cls_a == c_id
        lbl = labels[int(np.where(mk)[0][0])]
        col = PALETTE[c_id % len(PALETTE)]
        ax.scatter(xs_a[mk], ys_a[mk], s=42, color=col, alpha=0.82, edgecolors="white", linewidth=0.5, label=lbl)
        ax.scatter([xs_a[mk].mean()], [ys_a[mk].mean()], s=120, marker="D", color=col, edgecolors="#0f172a", linewidth=1.3)
    ax.set_xlabel("Blind Plane Axis 1 (σ)")
    ax.set_ylabel("Blind Plane Axis 2 (σ)")
    ax.set_title(f"(A) 2D Blind Manifold @ L{l_sel} ({probe_result['empirical_geometry']})")
    ax.legend(fontsize=7.5, loc="best")

    # Panel 2: All-Layer Curve
    ax = axes[1]
    xl = np.arange(len(curve))
    ax.plot(xl, curve, "-o", color="#059669", lw=2.2, ms=4.2, label="Out-of-Split Blind-64D AUROC")
    ax.axhline(0.50, color="#64748b", ls=":", lw=1.1)
    ax.axvline(l_sel, color="#f59e0b", ls="--", lw=1.4, label=f"Selected L{l_sel} ({curve[l_sel]:.3f})")
    ax.set_ylim(0.42, 1.04)
    ax.set_xlabel("Layer Index L0 → L_max")
    ax.set_ylabel("Cross-Validated AUROC")
    ax.set_title(f"(B) Emergence Lifecycle (Birth L{probe_result['birth_layer']} → Peak L{probe_result['peak_layer']}={probe_result['peak_auroc']:.3f})")
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel 3: Top Co-Localized Canonical Spaces
    ax = axes[2]
    colocs = list(probe_result.get("top_colocalized_spaces", []))[:7][::-1]
    if colocs:
        yc = np.arange(len(colocs))
        vals = [float(c["cosine"]) for c in colocs]
        bars = ax.barh(yc, vals, color="#0284c7", alpha=0.88)
        ax.set_yticks(yc)
        ax.set_yticklabels([c["title"][:24] for c in colocs], fontsize=7.6, fontweight="bold")
        for bx, v in zip(bars, vals):
            ax.text(v + 0.012, bx.get_y() + bx.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.4, fontweight="bold")
        ax.set_xlim(0, min(1.08, max(vals) * 1.25 + 0.08))
    ax.set_xlabel("Subspace Alignment |cos θ_min|")
    ax.set_title("(C) Co-Localization on 28-Space Blind Atlas")

    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_book_entity_trace(
    book_result: Mapping[str, Any],
    *,
    layer: Optional[int] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Renders a 2-panel character-slot simplex (distinguishing Name vs Name-Free pronoun/role/quote mentions)
    and all-layer coreference separation curves from `carto.trace_book_passage(...)`.
    """
    plt = _get_pyplot()
    l_sel = int(layer) if layer is not None else int(book_result["peak_layer"])
    sep = np.asarray(book_result["entity_separation_auroc_by_layer"], dtype=np.float64)
    non_name_sep = book_result.get("non_name_separation_auroc_by_layer") or []
    cross_bind = book_result.get("name_to_non_name_auroc_by_layer") or []
    xs, ys = book_result["xy_by_layer"][l_sel]
    xs_a, ys_a = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
    mentions = list(book_result["mentions"])
    cids = np.asarray([int(m["char_id"]) for m in mentions], dtype=np.int32)
    is_nm = np.asarray([bool(m.get("is_name", True)) for m in mentions], dtype=bool)
    names = list(book_result["character_names"])

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    ax = axes[0]
    for c_i, nm in enumerate(names):
        mk = cids == c_i
        if not np.any(mk):
            continue
        col = PALETTE[c_i % len(PALETTE)]
        mk_nn = mk & (~is_nm)
        mk_nm = mk & is_nm
        if np.any(mk_nn):
            ax.scatter(
                xs_a[mk_nn], ys_a[mk_nn], s=58, marker="^", color=col, alpha=0.90,
                edgecolors="#0f172a", linewidth=0.7, label=f"{nm}: pronoun/role/quote ({int(mk_nn.sum())})",
            )
        if np.any(mk_nm):
            ax.scatter(
                xs_a[mk_nm], ys_a[mk_nm], s=42, marker="o", color=col, alpha=0.58,
                edgecolors="white", linewidth=0.6, label=f"{nm}: name ({int(mk_nm.sum())})",
            )
        ax.scatter([xs_a[mk].mean()], [ys_a[mk].mean()], s=130, marker="D", color=col, edgecolors="#0f172a", linewidth=1.4)
    ax.set_xlabel("Character Simplex Axis 1 (σ)")
    ax.set_ylabel("Character Simplex Axis 2 (σ)")
    ax.set_title(f"(A) Coreference & Speaker Simplex @ L{l_sel} ({book_result['seq_tokens']:,} Tokens)")
    ax.legend(fontsize=7.1, loc="best")

    ax = axes[1]
    xl = np.arange(len(sep))
    if len(non_name_sep) == len(sep):
        ax.plot(xl, non_name_sep, "-^", color="#059669", lw=2.3, ms=4.5, label="Name-Free Only (Pronouns / Roles / Quotes)")
    ax.plot(xl, sep, "-o", color="#0284c7", lw=1.9, ms=3.8, alpha=0.85, label="All Mentions")
    if len(cross_bind) == len(sep):
        ax.plot(xl, cross_bind, "--", color="#7c3aed", lw=1.7, label="Name ↔ Pronoun/Quote Slot Binding")
    ax.axhline(0.50, color="#64748b", ls=":", lw=1.1)
    ax.axvline(l_sel, color="#f59e0b", ls="--", lw=1.4, label=f"Selected L{l_sel}")
    ax.set_ylim(0.42, 1.04)
    ax.set_xlabel("Layer Index L0 → L_max")
    ax.set_ylabel("Pairwise Entity-Slot Separation AUROC")
    ax.set_title(f"(B) Non-Lexical Entity Emergence (Peak L{book_result['peak_layer']} = {book_result['peak_auroc']:.3f})")
    ax.legend(fontsize=7.2, loc="lower right")

    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_pontryagin_horizon(
    horizon_results: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
    *,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Renders continuous Pontryagin Adjoint Co-State density `log10(T * p_l(T, s))` and boundary/interior mass bars."""
    plt = _get_pyplot()
    items = [horizon_results] if isinstance(horizon_results, Mapping) else list(horizon_results)
    if not items:
        raise ValueError("Provide at least one Pontryagin horizon dictionary.")

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.7))

    ax = axes[0]
    for idx, hr in enumerate(items):
        dens = np.maximum(np.asarray(hr["binned_normalized_density"], dtype=np.float64), 1e-5)
        xs = np.linspace(0.0, 100.0, len(dens))
        col = PALETTE[idx % len(PALETTE)]
        lbl = f"{hr.get('model_name') or 'Model'} L{hr['layer']} ({hr.get('operator', '')} · H_eff={hr['shannon_effective_horizon_tokens']}t)"
        ax.plot(xs, np.log10(dens), "-", color=col, lw=2.0, label=lbl)
    ax.axhline(0.0, color="#64748b", ls=":", lw=1.1, label="Uniform Density Reference (1.0)")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Source Token Position s / T (%) [0% = Opening BOS Sink, 100% = Terminal Query T]")
    ax.set_ylabel("log₁₀ Normalized Pontryagin Density T · p_l(T, s)")
    ax.set_title("(A) Continuous Pontryagin Adjoint Co-State Sensitivity Kernel")
    ax.legend(fontsize=7.4, loc="best")

    ax = axes[1]
    x = np.arange(len(items))
    m_sink = [float(hr["primacy_sink_64tok_mass"]) * 100.0 for hr in items]
    m_mid = [float(hr["middle_50pct_doc_mass"]) * 100.0 for hr in items]
    m_rec = [float(hr["local_recency_256tok_mass"]) * 100.0 for hr in items]
    w = 0.25
    ax.bar(x - w, m_sink, width=w, color="#7c3aed", label="Opening Sink (s < 64)")
    ax.bar(x, m_mid, width=w, color="#f59e0b", label="Middle 50% Interior")
    ax.bar(x + w, m_rec, width=w, color="#10b981", label="Local Recency (last 256 tok)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{hr.get('model_name') or 'M'}\nL{hr['layer']} ({hr['seq_tokens']}t)" for hr in items], fontweight="bold", fontsize=7.6)
    ax.set_ylabel("Share of Total Adjoint Sensitivity (%)")
    ax.set_title("(B) Boundary Sink vs Interior vs Recency Mass Partition")
    ax.legend(fontsize=7.5, loc="best")

    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_passage_audit(
    audit_result: Mapping[str, Any],
    *,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Renders a 3-panel label-free passage audit from `carto.audit_passage_dynamics(...)`."""
    plt = _get_pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.5))

    t_pos = audit_result["window_token_centers"]
    xw = np.arange(len(t_pos))

    ax = axes[0]
    ax.plot(xw, audit_result["mid_layer_manifold_guard_zscore"], "-o", color="#dc2626", lw=2.1, label="Mid-Layer ManifoldGuard z")
    ax.plot(xw, audit_result["max_layer_manifold_guard_zscore"], "--s", color="#f59e0b", lw=1.6, label="Max-Layer ManifoldGuard z")
    ax.axhline(3.0, color="#64748b", ls=":", lw=1.2, label="3σ OOD Guard Threshold")
    ax.set_xticks(xw)
    ax.set_xticklabels([f"{int(t):,}" for t in t_pos], fontsize=7.4, fontweight="bold")
    ax.set_xlabel("Token Position Window Along Passage")
    ax.set_ylabel("Off-Manifold Z-Score ζ_guard")
    ax.set_title("(A) Unsupervised `ManifoldGuard` OOD Stability")
    ax.legend(fontsize=7.3, loc="best")

    ax = axes[1]
    innov = audit_result["koopman_step_innovation_by_layer"]
    ops = audit_result.get("layer_operator_types", [])
    xl = np.arange(len(innov))
    for li, op in enumerate(ops):
        if op == "full_attention" and li > 0:
            ax.axvline(li, color="#c4b5fd", ls="--", lw=1.2, label="full_attention gate" if li in (3, 4) else None)
    ax.plot(xl[1:], innov[1:], "-D", color="#7c3aed", lw=2.1, ms=4.2, label="1 − R²_OOF(H_{l-1} → H_l)")
    ax.set_xlabel("Layer Index L1 → L_max")
    ax.set_ylabel("Unexplained Cross-Layer Innovation")
    ax.set_title("(B) Koopman Layer-Step Innovation")
    ax.legend(fontsize=7.3, loc="best")

    ax = axes[2]
    solo = audit_result["solo_layer_tch_by_layer"]
    ax.plot(np.arange(len(solo)), solo, "-o", color="#0284c7", lw=2.1, ms=4.2, label="Solo Layer-Triad TCH Signal")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Layer Index L0 → L_max")
    ax.set_ylabel("Identifiable Signal Fraction ρ_TCH")
    ax.set_title("(C) Single-Model Theorem-1 Layer Identifiability")
    ax.legend(fontsize=7.3, loc="best")

    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_long_context_dashboard(
    atlas_bundle: Mapping[str, Any],
    *,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Renders a 4-panel `256 -> 128K` summary dashboard directly from `carto.atlas_bundle` (`zero GPU needed`)."""
    plt = _get_pyplot()
    lc8 = atlas_bundle.get("long_context", {}).get("models", {})
    lcu = atlas_bundle.get("ultra_long_128k", {}).get("models", {})
    pmp = atlas_bundle.get("pontryagin_costate", {}).get("models", {})
    intr = atlas_bundle.get("intrinsic_calculus", {}).get("models", {})

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.8))

    # (A) 256 -> 128K Horizon
    ax = axes[0, 0]
    t_keys = ["256", "512", "1024", "1984", "2304", "4096", "8192", "16384", "30720", "36864", "65536", "131072"]
    for m_key, col, mk in [
        ("Qwen3.5-9B", "#7c3aed", "D"),
        ("Qwen2.5-0.5B", "#0284c7", "o"),
        ("LFM3-1.7B", "#dc2626", "^"),
        ("SmolLM-135M", "#f59e0b", "s"),
    ]:
        xs, ys = [], []
        for i, tk in enumerate(t_keys):
            ent = lcu.get(m_key, {}).get("u1_horizon_to_128k", {}).get(tk) if int(tk) >= 16384 else lc8.get(m_key, {}).get("exp1_horizon_scaling", {}).get(tk)
            if ent is not None:
                xs.append(i)
                ys.append(ent["peak_blind64_auroc"])
        if xs:
            ax.plot(xs, ys, f"-{mk}", color=col, lw=2.1, ms=4.8, label=m_key)
    ax.axvline(3.5, color="#b45309", ls="-.", lw=1.3)
    ax.axvline(8.5, color="#0369a1", ls="-.", lw=1.3)
    ax.axhline(0.50, color="#64748b", ls=":", lw=1.0)
    ax.set_xticks(range(len(t_keys)))
    ax.set_xticklabels([f"{int(k)//1024}K" if int(k) >= 16384 else k for k in t_keys], fontsize=7.2, fontweight="bold")
    ax.set_ylabel("Peak Blind-64D AUROC")
    ax.set_title("(A) 512× Context Horizon (256 → 128K Tokens) & 2K / 32K RoPE Cliffs")
    ax.legend(fontsize=7.4, loc="lower left")

    # (B) Continuous Pontryagin Co-State Kernels @ 4,096 Tokens
    ax = axes[0, 1]
    if pmp:
        xs_b = np.linspace(0.0, 100.0, 128)
        for m_k, l_k, col, lbl in [
            ("Qwen3.5-9B", "L16", "#7c3aed", "Qwen3.5-9B L16 (H_eff=92t)"),
            ("Qwen2.5-0.5B", "L14", "#0284c7", "Qwen2.5-0.5B L14 (H_eff=5.8t)"),
            ("LFM3-1.7B", "L2", "#dc2626", "LFM3-1.7B L2 Conv (NonLocal=0%)"),
            ("SmolLM-135M", "L15", "#f59e0b", "SmolLM-135M L15 (>2K OOD Scrambling)"),
        ]:
            d_arr = np.maximum(np.asarray(pmp[m_k]["runs"]["4096"][l_k]["binned_128_normalized_density"]), 1e-5)
            ax.plot(xs_b, np.log10(d_arr), "-", color=col, lw=1.8, label=lbl)
    ax.set_xlabel("Source Position s / T (%) Along Unedited 4,096-Token Article")
    ax.set_ylabel("log₁₀ Normalized Density T · p_l(T, s)")
    ax.set_title("(B) Exact Pontryagin Adjoint Co-State Kernel P_l(T, s)")
    ax.legend(fontsize=7.1, loc="upper center")

    # (C) Unsupervised Koopman Layer-Step Innovation
    ax = axes[1, 0]
    for m_k, col, mk in [("Qwen3.5-9B", "#7c3aed", "D"), ("LFM3-1.7B", "#dc2626", "^")]:
        if m_k in intr:
            inv = intr[m_k]["manifold_guard_and_innovation"]["koopman_step_innovation_31k_by_layer"]
            xd = np.linspace(0.0, 100.0, len(inv))
            ax.plot(xd[1:], inv[1:], f"-{mk}", color=col, lw=2.0, ms=4.0, label=m_k)
    ax.set_xlabel("Relative Network Depth L1 → L_max (%)")
    ax.set_ylabel("Step Innovation 1 − R²_OOF(H_{l-1} → H_l)")
    ax.set_title("(C) Unsupervised Koopman Step Innovation @ 31K Tokens")
    ax.legend(fontsize=7.5, loc="upper right")

    # (D) Book-Scale Belief Revision (`Mid-50%` vs `Late-96%` @ 31K Tokens)
    ax = axes[1, 1]
    for m_k, col in [("Qwen3.5-9B", "#7c3aed"), ("Qwen2.5-0.5B", "#0284c7"), ("LFM3-1.7B", "#dc2626")]:
        if m_k in lcu:
            u3 = lcu[m_k]["u3_belief_revision_31k"]
            wl = u3["late96"]["updated_role_blind64_curve"]
            wm = u3["mid50"]["updated_role_blind64_curve"]
            xd = np.linspace(0.0, 100.0, len(wl))
            ax.plot(xd, wl, "-", color=col, lw=2.0, label=f"{m_k}: 96% Late Update")
            ax.plot(xd, wm, "--", color=col, lw=1.4, alpha=0.75, label=f"{m_k}: 50% Mid Update")
    ax.axhline(0.50, color="#0f172a", ls=":", lw=1.2)
    ax.set_xlabel("Relative Network Depth L0 → L_max (%)")
    ax.set_ylabel("Updated-Role Blind-64D AUROC")
    ax.set_title("(D) 31K Belief Revision AUROC: Late-96% vs Mid-50% Update")
    ax.legend(fontsize=6.8, loc="lower right", ncol=2)

    fig.tight_layout()
    return _maybe_save(fig, save_path)


def plot_shapes_and_helices_dashboard(
    shapes_bundle: Mapping[str, Any],
    *,
    save_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Renders a 4-panel dashboard of discovered 3D Screw Helices, Symplectic Pontryagin Morphing,
    Base-10 Vernier Screw scaling, and the Full-Dimension Zero-PCA Shape Karyotype Census.
    """
    plt = _get_pyplot()
    fig = plt.figure(figsize=(14.8, 9.8))

    pmp_shapes = list(shapes_bundle.get("pontryagin_shapes", []))
    eq1_shapes = list(shapes_bundle.get("eq1_shared_shapes", []))
    filmstrips = list(shapes_bundle.get("layer_filmstrips", []))
    hx = shapes_bundle.get("helix_vernier", {})
    census = shapes_bundle.get("shape_census", {})

    # (A) Unmistakable Connected 12-Turn 3D Base-10 Corkscrew Helix + Floor Sinusoidal Shadow
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    if filmstrips:
        f0 = filmstrips[0]
        curve = np.asarray(f0["xyz_by_layer"][14], dtype=np.float64)
        z_floor = float(curve[:, 2].min()) - 0.65
        ax3d.plot(curve[:, 0], curve[:, 1], np.full(len(curve), z_floor), "-", color="#cbd5e1", lw=2.2, alpha=0.85)
        for i in range(len(curve) - 1):
            col = plt.cm.turbo(i / max(1, len(curve) - 1))
            ax3d.plot(curve[i : i + 2, 0], curve[i : i + 2, 1], curve[i : i + 2, 2], "-", color=col, lw=2.7)
        ax3d.scatter(curve[:, 0], curve[:, 1], curve[:, 2], c=np.arange(len(curve)), cmap="turbo", s=20, edgecolors="#0f172a", linewidth=0.35)
        for idx in range(0, len(curve), 20):
            ax3d.plot([curve[idx, 0], curve[idx, 0]], [curve[idx, 1], curve[idx, 1]], [z_floor, curve[idx, 2]], ":", color="#94a3b8", lw=0.9)
            ax3d.text(curve[idx, 0], curve[idx, 1], curve[idx, 2] + 0.14, f"{f0['labels'][idx]}", fontsize=7.5, fontweight="bold")
        ax3d.set_zlim(z_floor, float(curve[:, 2].max()) + 0.35)
        ax3d.set_box_aspect((1.75, 1.0, 0.95))
        ax3d.view_init(elev=22, azim=-66)
        ax3d.set_title("(A) 12-Turn 3D Base-10 Screw Helix (100..219 @ Qwen2.5 L14)")
        ax3d.set_xlabel("Axial Screw Axis")
        ax3d.set_ylabel("Base-10 cos")
        ax3d.set_zlabel("Base-10 sin")
    elif eq1_shapes or pmp_shapes:
        s0 = eq1_shapes[0] if eq1_shapes else pmp_shapes[0]
        sp = np.asarray(s0.get("spine", s0.get("traj_steps", [[]])[-1]), dtype=np.float64)
        ax3d.plot(sp[:, 0], sp[:, 1], sp[:, 2], "-", color="#d97706", lw=2.4)
        ax3d.scatter(sp[:, 0], sp[:, 1], sp[:, 2], c=np.arange(len(sp)), cmap="viridis", s=20)
        ax3d.set_title(f"(A) {s0.get('label', s0.get('title', '3D Helix'))}")

    # (B) Layerwise SE(1 + 2r) Screw Helix Shift-Equivariance R^2
    ax = fig.add_subplot(2, 2, 2)
    lw_models = hx.get("layerwise_models", {})
    for mk, col, mkr in [("Qwen2.5-0.5B", "#0284c7", "o"), ("SmolLM-135M", "#f59e0b", "s"), ("LFM3-1.7B", "#dc2626", "^")]:
        if mk in lw_models:
            r2_c = lw_models[mk]["shift_r2_by_layer"]
            xd = np.linspace(0.0, 100.0, len(r2_c))
            ax.plot(xd, r2_c, f"-{mkr}", color=col, lw=2.0, ms=4.0, label=f"{mk} (pk={lw_models[mk]['peak_shift_r2']:.3f})")
    ax.set_xlabel("Relative Network Depth L0 → L_max (%)")
    ax.set_ylabel("Shift-Equivariant Screw R² (s(u+1) = R s(u) + b)")
    ax.set_title("(B) Emergence of SE(1 + 2r) Base-10 Vernier Screw Helices")
    ax.legend(fontsize=7.5, loc="lower right")

    # (C) Vernier Screw Dimension Scaling (K in {1, 2, 3, 5, 7, 9})
    ax = fig.add_subplot(2, 2, 3)
    vs = hx.get("vernier_scaling", {})
    if vs:
        kv = vs["k_values"]
        ax.plot(kv, vs["single_pca_ridge_rmse"], "--s", color="#64748b", lw=1.7, label="Single-Model PCA + Ridge")
        ax.plot(kv, vs["circle_only_wraparound_rmse"], ":^", color="#f59e0b", lw=1.7, label="Closed Circle Only (Wraparound)")
        ax.plot(kv, vs["supervised_mw_linear_rmse"], "-o", color="#0284c7", lw=2.0, label="Linear Multi-Witness Readout")
        ax.plot(kv, vs["vernier_screw_manifold_rmse"], "-D", color="#059669", lw=2.4, ms=5.5, label="Vernier Screw Helix (RMSE → 4.03)")
    ax.set_xlabel("Subspace Dimension K (1 + 2r Helical Harmonics)")
    ax.set_ylabel("Held-Out OOD-Template Integer RMSE")
    ax.set_title("(C) Exponential Vernier Screw Unwrapping vs Linear / Circle")
    ax.legend(fontsize=7.3, loc="upper right")

    # (D) Full-Dimension (100% Variance, Zero-PCA) Shape Census
    ax = fig.add_subplot(2, 2, 4)
    q_cen = census.get("Qwen2.5-0.5B", {}).get("dim_pct_by_fine_shape", {})
    if q_cen:
        items_s = sorted(q_cen.items(), key=lambda kv_p: kv_p[1])[-6:]
        yk = np.arange(len(items_s))
        vals = [float(v) for _, v in items_s]
        bars = ax.barh(yk, vals, color="#7c3aed", alpha=0.88)
        ax.set_yticks(yk)
        ax.set_yticklabels([k[:32] for k, _ in items_s], fontsize=7.5, fontweight="bold")
        for bx, v in zip(bars, vals):
            ax.text(v + 0.8, bx.get_y() + bx.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.5, fontweight="bold")
        ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xlabel("Share of Full 896D Ambient Space (%) [Zero PCA]")
    ax.set_title("(D) Native Wild-Prose Shape Karyotype Census (Qwen2.5-0.5B)")

    fig.tight_layout()
    return _maybe_save(fig, save_path)


def export_standalone_html_report(
    payload: Mapping[str, Any],
    out_html_path: Union[str, Path],
    *,
    title: str = "LLM Cartography Diagnostic Report",
) -> Path:
    """Exports any analysis result dictionary as a clean, self-contained shareable `.html` file."""
    out = Path(out_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    safe_title = html.escape(title)
    json_blob = json.dumps(payload, indent=2)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{safe_title}</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #0b1120; color: #e2e8f0; margin: 24px; line-height: 1.5; }}
  h1 {{ color: #f8fafc; font-size: 20px; border-bottom: 1px solid #334155; padding-bottom: 10px; }}
  .meta {{ display: flex; gap: 12px; flex-wrap: wrap; margin: 14px 0; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-left: 3px solid #38bdf8; border-radius: 6px; padding: 8px 12px; }}
  .kpi b {{ display: block; font-family: monospace; font-size: 16px; color: #38bdf8; }}
  pre {{ background: #111827; border: 1px solid #334155; border-radius: 8px; padding: 14px; overflow-x: auto; font-size: 12px; }}
</style>
</head>
<body>
  <h1>{safe_title}</h1>
  <div class="meta" id="kpis"></div>
  <pre id="raw">{html.escape(json_blob)}</pre>
<script>
  const D = {json_blob};
  const kWrap = document.getElementById('kpis');
  Object.entries(D).forEach(([k, v]) => {{
    if (typeof v === 'number' || typeof v === 'string' || typeof v === 'boolean') {{
      const d = document.createElement('div');
      d.className = 'kpi';
      d.innerHTML = `<span style="font-size:11px;color:#94a3b8">${{k}}</span><b>${{v}}</b>`;
      kWrap.appendChild(d);
    }}
  }});
</script>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
