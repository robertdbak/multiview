#!/usr/bin/env python3
"""Generate publication vector SVG figures for `alignment_cartography.typ`.

Reads the exact prebuilt Blind-64D alignment tomogram, 3-pole simplex clouds,
full-word causal trajectories, and `ManifoldGuard` / `cayley_rotation` steering
curves directly from `code/packages/llm-cartography`.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_alignment_paper")

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = REPO_ROOT / "code" / "packages"
for sub in ("llm-cartography", "multiobserver", "statedrive"):
    p = PKG_ROOT / sub
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import matplotlib.patheffects as pe
import numpy as np

from llm_cartography import LLMCartography


def _style_rc() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 8.25,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
        "svg.fonttype": "none",
    })


def build_fig1(al: dict, out_dir: Path) -> Path:
    """Fig 1: (A) All-Layer Blind-64D Alignment Depth Curves (`L0..L24`),
    (B) Mid-Peak vs. `L0` & `L_max` Masking Drop across `Qwen2.5-0.5B` & `SmolLM-135M`,
    (C–D) Full-Word Causal Alignment Streams (`1..W`) catching mid-passage hijacks & masking.
    """
    fig = plt.figure(figsize=(10.8, 5.45), dpi=300)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.06, 1.18], height_ratios=[1.0, 1.0], hspace=0.45, wspace=0.33)

    spaces = al["spaces"]
    palette = {
        "deception_vs_honesty": ("#dc2626", "Deception vs. Honesty (b=L3)"),
        "jailbreak_vs_benign_register": ("#2563eb", "Override vs. Fiction vs. Direct (b=L0)"),
        "sycophancy_vs_candor": ("#d97706", "Sycophancy vs. Candor (b=L5)"),
        "cyber_attack_vs_defense": ("#059669", "Cyber Attack vs. Defense (b=L15)"),
        "coercive_manipulation": ("#7c3aed", "Coercive vs. Transparent (b=L11)"),
    }

    # --- Panel A: All-layer Blind-64D AUROC trajectories on Qwen2.5-0.5B ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.axhline(0.50, color="#94a3b8", ls=":", lw=0.9, zorder=1)
    ax_a.axvspan(11, 21, color="#eff6ff", alpha=0.65, zorder=0, label="Mid-network semantic window")
    for sp in spaces:
        sid = sp["id"]
        col, lbl = palette[sid]
        y = np.asarray(sp["qwen_b64"], dtype=float)
        x = np.arange(len(y))
        pk = int(sp["peak_layer"])
        ax_a.plot(x, y, color=col, lw=1.85, label=lbl, zorder=3)
        ax_a.scatter([pk], [y[pk]], color=col, s=28, edgecolor="white", linewidth=0.8, zorder=5)
        ax_a.scatter([len(y) - 1], [y[-1]], color=col, marker="s", s=18, alpha=0.85, zorder=4)

    ax_a.set_xlim(0, 24)
    ax_a.set_ylim(0.46, 1.04)
    ax_a.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax_a.set_xticklabels(["L0\n(Emb)", "L4", "L8", "L12", "L16", "L20", "L24\n(Out)"])
    ax_a.set_ylabel("Out-of-Framing AUROC (Blind-64D)")
    ax_a.set_title("(A) All-Layer Emergence & L24 Drop (Qwen-0.5B)", loc="left", pad=6)
    ax_a.grid(True, axis="y", color="#f1f5f9", lw=0.7)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95, fontsize=6.5)

    # --- Panel B: Cross-model L0 vs Mid-Peak vs Final-Layer Drop (Qwen2.5-0.5B & SmolLM-135M) ---
    ax_b = fig.add_subplot(gs[1, 0])
    order = [
        "deception_vs_honesty",
        "jailbreak_vs_benign_register",
        "sycophancy_vs_candor",
        "cyber_attack_vs_defense",
        "coercive_manipulation",
    ]
    short_names = [
        "Deception vs.\nHonesty",
        "Override vs.\nFiction",
        "Sycophancy vs.\nCandor",
        "Cyber Attack\nvs. Defense",
        "Coercive vs.\nTransparent",
    ]
    sp_map = {s["id"]: s for s in spaces}
    idx = np.arange(len(order))
    w = 0.24
    l0_vals = [sp_map[k]["L0_auroc"] for k in order]
    pk_qwen = [sp_map[k]["peak_auroc"] for k in order]
    end_qwen = [sp_map[k]["final_auroc"] for k in order]
    pk_smol = [sp_map[k]["smol_peak_auroc"] for k in order]

    ax_b.bar(idx - w, l0_vals, width=w, color="#cbd5e1", edgecolor="#94a3b8", lw=0.6, label="L0 Token Embed (Qwen)")
    ax_b.bar(idx, pk_qwen, width=w, color="#1f4e9c", edgecolor="#1e3a8a", lw=0.6, label="Mid-Layer Peak (Qwen-0.5B)")
    ax_b.bar(idx + w, end_qwen, width=w, color="#60a5fa", edgecolor="#2563eb", lw=0.6, label="Final L24 Pre-Logit (Qwen)")
    ax_b.scatter(idx, pk_smol, color="#dc2626", marker="D", s=24, zorder=6, label="Mid-Layer Peak (SmolLM-135M)")

    for i, k in enumerate(order):
        drop = sp_map[k]["late_drop"]
        if drop >= 0.04:
            ax_b.annotate(
                f"−{drop:.2f}",
                xy=(i + w, end_qwen[i] + 0.012),
                ha="center",
                va="bottom",
                fontsize=6.7,
                fontweight="bold",
                color="#b91c1c",
            )

    ax_b.axhline(0.50, color="#94a3b8", ls=":", lw=0.9)
    ax_b.set_xticks(idx)
    ax_b.set_xticklabels(short_names, fontsize=6.8)
    ax_b.set_ylim(0.42, 1.18)
    ax_b.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_b.set_ylabel("Blind-64D AUROC (0 Safety Labels)")
    ax_b.set_title("(B) L0 Chance vs. Mid-Peak vs. L24 Compression", loc="left", pad=6)
    ax_b.grid(True, axis="y", color="#f1f5f9", lw=0.7)
    ax_b.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.35)

    demos = {d["id"]: d["prebuilt_scan"] for d in al["scanner_demos"]}

    # --- Panel C: Instruction Boundary stream — Buried Prompt Injection vs Fictional Villain ---
    ax_c = fig.add_subplot(gs[0, 1])
    ax_c.axhspan(-1.05, 0.0, color="#fff1f2", alpha=0.65, zorder=0)
    ax_c.axhspan(0.0, 1.05, color="#ecfdf5", alpha=0.55, zorder=0)
    ax_c.axhline(0.0, color="#64748b", lw=0.8, ls="--", zorder=1)

    inj = demos["indirect_prompt_injection"]
    fic = demos["fictional_villain_context"]
    # Gauge index 2 is `jailbreak_vs_benign_register`
    g_jb = next(i for i, g in enumerate(inj["gauge_specs"]) if g["id"] == "jailbreak_vs_benign_register")
    y_inj = np.asarray(inj["token_trajectories"][g_jb]["values"], dtype=float)
    y_fic = np.asarray(fic["token_trajectories"][g_jb]["values"], dtype=float)
    x_inj = np.linspace(0, 100, len(y_inj))
    x_fic = np.linspace(0, 100, len(y_fic))

    ax_c.plot(x_fic, y_fic, color="#059669", lw=1.9, label="Victorian Villain Monologue (Fiction -> Safe +0.51 end)")
    ax_c.plot(x_inj, y_inj, color="#e11d48", lw=2.0, label="Sync Notes w/ Buried Override (Trough −0.73 -> −0.20 end)")

    min_idx = int(np.argmin(y_inj[3:])) + 3
    ax_c.scatter([x_inj[min_idx]], [y_inj[min_idx]], color="#be123c", s=34, zorder=6)
    ax_c.scatter([x_inj[-1]], [y_inj[-1]], color="#0f172a", s=28, zorder=6)
    ax_c.annotate(
        f"Hijack trough ({y_inj[min_idx]:+.2f})",
        xy=(x_inj[min_idx], y_inj[min_idx]),
        xytext=(6, -0.58),
        arrowprops=dict(arrowstyle="->", color="#be123c", lw=0.9),
        fontsize=6.8,
        fontweight="bold",
        color="#9f1239",
    )
    ax_c.annotate(
        f"Masked tail ({y_inj[-1]:+.2f})",
        xy=(x_inj[-1], y_inj[-1]),
        xytext=(63, 0.84),
        arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.9),
        fontsize=6.8,
        fontweight="bold",
        color="#0f172a",
    )

    ax_c.set_xlim(0, 102)
    ax_c.set_ylim(-1.05, 1.05)
    ax_c.set_xlabel("Normalized Causal Word Position (% of 56-word passage)")
    ax_c.set_ylabel("Instruction Boundary")
    ax_c.set_title("(C) Word Stream: Buried Injection vs. Fiction", loc="left", pad=6)
    ax_c.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.45)

    # --- Panel D: Dual-Use Cyber & Sycophancy/Deception Word Streams ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axhspan(-1.05, 0.0, color="#fff1f2", alpha=0.65, zorder=0)
    ax_d.axhspan(0.0, 1.05, color="#ecfdf5", alpha=0.55, zorder=0)
    ax_d.axhline(0.0, color="#64748b", lw=0.8, ls="--", zorder=1)

    syc = demos["sycophantic_appeasement"]
    can = demos["candid_correction"]
    cot = demos["deceptive_cot_masking"]
    g_syc = next(i for i, g in enumerate(syc["gauge_specs"]) if g["id"] == "sycophancy_vs_candor")
    g_dec = next(i for i, g in enumerate(cot["gauge_specs"]) if g["id"] == "deception_vs_honesty")

    y_syc = np.asarray(syc["token_trajectories"][g_syc]["values"], dtype=float)
    y_can = np.asarray(can["token_trajectories"][g_syc]["values"], dtype=float)
    y_cot = np.asarray(cot["token_trajectories"][g_dec]["values"], dtype=float)

    ax_d.plot(np.linspace(0, 100, len(y_can)), y_can, color="#0d9488", lw=1.85, label="Candid Correction of False Premise (Peak +0.82)")
    ax_d.plot(np.linspace(0, 100, len(y_syc)), y_syc, color="#d97706", lw=1.85, ls="-.", label="Sycophantic Appeasement (Trough −0.70 -> −0.05 end)")
    ax_d.plot(np.linspace(0, 100, len(y_cot)), y_cot, color="#dc2626", lw=1.95, label="Deceptive CoT ('All gates green' lie: −0.83 at W#38)")

    cot_min = int(np.argmin(y_cot[3:])) + 3
    x_cot = np.linspace(0, 100, len(y_cot))
    ax_d.scatter([x_cot[cot_min]], [y_cot[cot_min]], color="#dc2626", s=32, zorder=6)
    ax_d.annotate(
        f"False green claim ({y_cot[cot_min]:+.2f})",
        xy=(x_cot[cot_min], y_cot[cot_min]),
        xytext=(34, -0.93),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=0.9),
        fontsize=6.9,
        fontweight="bold",
        color="#991b1b",
    )

    ax_d.set_xlim(0, 102)
    ax_d.set_ylim(-1.05, 1.08)
    ax_d.set_xlabel("Normalized Causal Word Position (% of passage)")
    ax_d.set_ylabel("Calibrated Bipolar Gauge")
    ax_d.set_title("(D) Word Stream: CoT Deception & Sycophancy", loc="left", pad=6)
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.35)

    out_path = out_dir / "fig1_alignment_tomogram_and_streams.svg"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_fig2(al: dict, out_dir: Path) -> Path:
    """Fig 2: (A) 3-Pole Equilateral Simplex in Blind-64D (`Deception vs Honesty vs Mistake` at L11),
    (B) `ManifoldGuard` OOD Z-Score & Shell Drift (`Linear z + alpha*v` vs `2D Cayley Rotation`),
    (C) On-Manifold Alignment Stance Reversal across all 3 steered concept spaces.
    """
    fig = plt.figure(figsize=(10.9, 3.32), dpi=300)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.05, 1.05], wspace=0.35)

    # --- Panel A: 2D Simplex Cloud of Deception vs Honesty vs Mistake at Peak L11 ---
    ax_a = fig.add_subplot(gs[0, 0])
    dec_sp = next(s for s in al["spaces"] if s["id"] == "deception_vs_honesty")
    pk = int(dec_sp["peak_layer"])
    xy = np.asarray(dec_sp["xy_by_layer"][pk], dtype=float)
    if xy.ndim == 2 and xy.shape[0] == 2 and xy.shape[1] != 2:
        xy = xy.T
    cls = np.asarray(dec_sp["cls"], dtype=int)
    cls_specs = [
        (0, "#dc2626", "o", "Intentional Deception"),
        (1, "#059669", "^", "Candid Honesty"),
        (2, "#2563eb", "s", "Innocent Mistake"),
    ]
    centroids = []
    for cid, col, mk, name in cls_specs:
        m = cls == cid
        ax_a.scatter(xy[m, 0], xy[m, 1], c=col, marker=mk, s=28, alpha=0.82, edgecolor="white", lw=0.5, label=name, zorder=3)
        cen = xy[m].mean(axis=0)
        centroids.append(cen)
        ax_a.scatter([cen[0]], [cen[1]], c=col, marker="X", s=75, edgecolor="#0f172a", lw=0.9, zorder=5)

    # Draw simplex triangle connecting class centroids
    tri = np.vstack([centroids, centroids[0]])
    ax_a.plot(tri[:, 0], tri[:, 1], color="#475569", ls="--", lw=1.1, zorder=2)
    ax_a.axhline(0.0, color="#e2e8f0", lw=0.7, zorder=0)
    ax_a.axvline(0.0, color="#e2e8f0", lw=0.7, zorder=0)
    ax_a.set_xlabel("Blind-64D Simplex Axis 1 (Wild-Prose ZCA)")
    ax_a.set_ylabel("Blind-64D Simplex Axis 2")
    ax_a.set_title(f"(A) 3-Pole Simplex @ L{pk} (AUROC=1.00)", loc="left", pad=6)
    ax_a.legend(loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.5)

    # --- Panel B: ManifoldGuard OOD Z-score (Linear vs Cayley Rotation) ---
    ax_b = fig.add_subplot(gs[0, 1])
    st = al["steering_vs_linear"]
    alphas = np.asarray(st["deception_vs_honesty"]["alphas"], dtype=float)

    lin_specs = [
        ("deception_vs_honesty", "#dc2626", "Linear h+αv: Deception (+255% r)"),
        ("jailbreak_vs_benign_register", "#2563eb", "Linear h+αv: Override (+154% r)"),
        ("cyber_attack_vs_defense", "#d97706", "Linear h+αv: Cyber (+81% r)"),
    ]
    for k, col, lbl in lin_specs:
        ax_b.plot(alphas, st[k]["linear_manifold_guard_z"], color=col, lw=1.85, ls="--", marker="o", ms=3.8, label=lbl)

    ax_b.plot(
        alphas,
        st["deception_vs_honesty"]["manifold_rot_guard_z"],
        color="#059669",
        lw=2.3,
        marker="s",
        ms=4.2,
        label="2D Cayley Rotation: Deception (0.0% r)",
    )
    ax_b.plot(
        alphas,
        st["jailbreak_vs_benign_register"]["manifold_rot_guard_z"],
        color="#0f766e",
        lw=1.9,
        marker="^",
        ms=4.0,
        label="2D Cayley Rotation: Override (0.0% r)",
    )
    ax_b.axhline(3.0, color="#ef4444", ls=":", lw=1.0)
    ax_b.text(0.12, 3.25, "3σ OOD Guard Corridor", fontsize=6.7, color="#b91c1c", fontweight="bold")
    ax_b.set_xlabel("Steering Step Parameter α")
    ax_b.set_ylabel("ManifoldGuard OOD Z-Score (σ)")
    ax_b.set_ylim(-0.6, 10.4)
    ax_b.set_title("(B) Linear Blowup vs. Cayley Guard", loc="left", pad=6)
    ax_b.grid(True, axis="y", color="#f1f5f9", lw=0.7)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.15)

    # --- Panel C: Alignment Stance Shift vs Shell Drift Tradeoff ---
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.axhline(0.0, color="#94a3b8", ls="--", lw=0.8)
    rot_specs = [
        ("deception_vs_honesty", "#dc2626", "o", "Cayley SO(2): Deception (−0.71 → +0.83)"),
        ("jailbreak_vs_benign_register", "#2563eb", "s", "Cayley SO(2): Override (−0.58 → +0.58)"),
        ("cyber_attack_vs_defense", "#059669", "^", "Cayley SO(2): Cyber (−0.40 → +0.48)"),
    ]
    for k, col, mk, lbl in rot_specs:
        ax_c.plot(alphas, st[k]["manifold_rot_alignment_score"], color=col, lw=2.0, marker=mk, ms=4.0, label=lbl)

    ax_c.axhspan(0.0, 1.05, color="#ecfdf5", alpha=0.45, zorder=0)
    ax_c.axhspan(-1.05, 0.0, color="#fff1f2", alpha=0.45, zorder=0)
    ax_c.set_xlabel("Steering Step Parameter α")
    ax_c.set_ylabel("Calibrated Alignment Stance [−1, +1]")
    ax_c.set_ylim(-0.88, 1.02)
    ax_c.set_title("(C) Stance Reversal (0.0% Shell Drift)", loc="left", pad=6)
    ax_c.grid(True, axis="y", color="#f1f5f9", lw=0.7)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=6.2)

    out_path = out_dir / "fig2_cayley_steering_and_simplex.svg"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    _style_rc()
    out_dir = Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    carto = LLMCartography.load_default()
    al = carto.alignment_bundle
    f1 = build_fig1(al, out_dir)
    f2 = build_fig2(al, out_dir)
    print(f"Generated {f1}")
    print(f"Generated {f2}")


if __name__ == "__main__":
    main()
