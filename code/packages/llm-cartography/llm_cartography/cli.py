"""CLI Entrypoint (`llm-cartography`): `doctor`, `ui`, `plot-atlas`, `scan`, `horizon`, and `audit`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .battery import build_28_concept_space_battery
from .engine import LLMCartography, pull_hf_model
from .server import run_ui_server
from .viz import (
    export_standalone_html_report,
    plot_concept_tomogram,
    plot_long_context_dashboard,
    plot_passage_audit,
    plot_pontryagin_horizon,
    plot_shapes_and_helices_dashboard,
)


def _read_text_input(args: argparse.Namespace) -> str:
    if getattr(args, "file", None):
        return Path(args.file).read_text(encoding="utf-8")
    if getattr(args, "text", None):
        return str(args.text)
    raise ValueError("Provide either `--text '...'` or `--file path.txt`.")


def _cmd_doctor() -> int:
    carto = LLMCartography.load_default()
    st = carto.status_dict()
    print("=== LLM Cartography Environment Doctor ===")
    print(f"  Package version         : {st['version']}")
    print(f"  Canonical concept spaces: {st['n_canonical_spaces']} (1,724 prompts across 7 realms)")
    print(f"  Prebuilt blind lenses   : {', '.join(st['prebuilt_lens_models']) or 'none'}")
    print(f"  SinkScrubber bases (r=3): {', '.join(st['sink_scrubber_models']) or 'none'}")
    print(f"  MultiObserver backend   : {st['multiobserver_backend']} (CUDA={st['multiobserver_cuda']})")
    print(f"  PyTorch installed       : {st['has_torch']} (CUDA={st['has_cuda']}, GPU={st['gpu_name']})")
    print(f"  Transformers installed  : {st['has_transformers']}")
    print(f"  Matplotlib installed    : {st['has_matplotlib']}")
    print("  Local LLM checkpoints:")
    for m in st["discovered_models"]:
        mark = "FOUND" if m["available_locally"] else "HF-hub"
        loc = m["local_path"] or m["hf_fallback"]
        print(f"    • {m['alias']:14s} [{mark:6s}] -> {loc}")
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    print(f"[pull] Resolving & downloading '{args.model}' from HuggingFace Hub ...", flush=True)
    res = pull_hf_model(args.model, cache_dir=args.cache_dir, revision=args.revision)
    print(f"[pull] Ready ({res['repo_id']}) -> {res['local_path']} ({res['elapsed_sec']}s)")
    return 0


def _cmd_plot_atlas(args: argparse.Namespace) -> int:
    carto = LLMCartography.load_default()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_m = args.model.replace("/", "_").replace(".", "_")
    p_tomo = out_dir / f"tomogram_{safe_m}.png"
    p_dash = out_dir / "long_context_256_to_128k_dashboard.png"
    p_shapes = out_dir / "helices_and_shapes_dashboard.png"

    fig1 = plot_concept_tomogram(carto.atlas_bundle, model=args.model, save_path=p_tomo)
    fig2 = plot_long_context_dashboard(carto.atlas_bundle, save_path=p_dash)
    import matplotlib.pyplot as plt

    plt.close(fig1)
    plt.close(fig2)
    print(f"[plot-atlas] Saved {args.model} concept tomogram    -> {p_tomo}")
    print(f"[plot-atlas] Saved 256->128K long-context dashboard -> {p_dash}")
    if carto.shapes_bundle:
        fig3 = plot_shapes_and_helices_dashboard(carto.shapes_bundle, save_path=p_shapes)
        plt.close(fig3)
        print(f"[plot-atlas] Saved 3D helices & shapes dashboard    -> {p_shapes}")
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    carto = LLMCartography.load_default()
    info = carto.load_live_model(args.model, device=args.device)
    print(f"[scan] Loaded {info['loaded']} on {info['device']} ({info['n_states']} states L0..L{info['n_states']-1}).", flush=True)

    bat = build_28_concept_space_battery()
    results = []
    for idx, sp in enumerate(bat, 1):
        groups: dict[str, list[str]] = {}
        for it in sp["items"]:
            lbl = f"class_{it['class_id']}"
            groups.setdefault(lbl, []).append(it["text"])
        is_exact = sp["id"] == "book_who_role_binding"
        r = carto.probe_custom_concept_space(groups, exact_last=is_exact, is_ordinal=(sp["task_type"] == "ordinal_1d"))
        results.append({
            "id": sp["id"],
            "title": sp["title"],
            "realm": sp["realm"],
            "birth_layer": r["birth_layer"],
            "peak_layer": r["peak_layer"],
            "peak_auroc": r["peak_auroc"],
            "L0_auroc": r["L0_auroc"],
            "final_auroc": r["final_auroc"],
            "late_drop": r["late_drop"],
            "empirical_geometry": r["empirical_geometry"],
            "auroc_curve": r["auroc_curve"],
        })
        print(
            f"  [{idx:2d}/28] {sp['title']:30s} | b=L{r['birth_layer']:2d} | pk=L{r['peak_layer']:2d} ({r['peak_auroc']:.3f}) -> L_end={r['final_auroc']:.3f}",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_m = args.model.replace("/", "_")
    payload = {"model": info, "spaces": results}
    out_json = out_dir / f"scan_{safe_m}_all_layers.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[scan] Saved complete 28-space all-layer scan -> {out_json}", flush=True)

    if args.plot:
        out_png = Path(args.plot) if args.plot != "auto" else (out_dir / f"scan_{safe_m}_tomogram.png")
        fig = plot_concept_tomogram(payload, model=args.model, save_path=out_png)
        import matplotlib.pyplot as plt

        plt.close(fig)
        print(f"[scan] Saved tomogram figure -> {out_png}", flush=True)

    if args.html:
        out_html = Path(args.html)
        export_standalone_html_report(payload, out_html, title=f"28-Space Scan — {args.model}")
        print(f"[scan] Saved HTML report -> {out_html}", flush=True)
    return 0


def _cmd_horizon(args: argparse.Namespace) -> int:
    text = _read_text_input(args)
    carto = LLMCartography.load_default()
    info = carto.load_live_model(args.model, device=args.device)
    print(f"[horizon] Loaded {info['loaded']} on {info['device']} ({info['n_states']} states).", flush=True)

    res = carto.compute_pontryagin_horizon(
        text,
        layer=args.layer,
        n_probes=args.probes,
        max_len=args.max_len,
    )
    print(
        f"[horizon] Layer L{res['layer']} ({res['operator']}) | T={res['seq_tokens']} tok | "
        f"H_eff={res['shannon_effective_horizon_tokens']} tok | "
        f"Sink64={100*res['primacy_sink_64tok_mass']:.2f}% | "
        f"Mid50%={100*res['middle_50pct_doc_mass']:.2f}% | "
        f"Rec256={100*res['local_recency_256tok_mass']:.2f}% ({res['elapsed_ms']} ms)"
    )

    if args.out_json:
        p_j = Path(args.out_json)
        p_j.parent.mkdir(parents=True, exist_ok=True)
        p_j.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[horizon] Saved JSON -> {p_j}")
    if args.plot:
        fig = plot_pontryagin_horizon(res, save_path=args.plot)
        import matplotlib.pyplot as plt

        plt.close(fig)
        print(f"[horizon] Saved figure -> {args.plot}")
    if args.html:
        export_standalone_html_report(res, args.html, title=f"Pontryagin Horizon — {args.model} L{res['layer']}")
        print(f"[horizon] Saved HTML report -> {args.html}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    passage = _read_text_input(args)
    carto = LLMCartography.load_default()
    info = carto.load_live_model(args.model, device=args.device)
    print(f"[audit] Loaded {info['loaded']} on {info['device']} ({info['n_states']} states).", flush=True)

    res = carto.audit_passage_dynamics(
        passage,
        n_windows=args.windows,
        tokens_per_window=args.tokens_per_window,
        max_len=args.max_len,
    )
    law = res["sink_entropy_law_mid_layer"]
    print(
        f"[audit] T={res['seq_tokens']} tok ({res['n_windows']} windows) | "
        f"Max ManifoldGuard z={res['overall_max_manifold_guard_zscore']}σ | "
        f"Sink+Entropy Law R²={law['r2_law']} | "
        f"SinkScrubber removed={res['mean_sink_norm_removed']} ({res['elapsed_ms']} ms)"
    )

    if args.out_json:
        p_j = Path(args.out_json)
        p_j.parent.mkdir(parents=True, exist_ok=True)
        p_j.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"[audit] Saved JSON -> {p_j}")
    if args.plot:
        fig = plot_passage_audit(res, save_path=args.plot)
        import matplotlib.pyplot as plt

        plt.close(fig)
        print(f"[audit] Saved figure -> {args.plot}")
    if args.html:
        export_standalone_html_report(res, args.html, title=f"Label-Free Passage Audit — {args.model}")
        print(f"[audit] Saved HTML report -> {args.html}")
    return 0


def render_spaces_catalog_markdown(carto: LLMCartography) -> str:
    """Renders a comprehensive, non-oversimplified Markdown reference catalog of all `.carto.npz` spaces."""
    reg = carto.registry
    summ = reg.summary_dict()
    carto_cards = [c for c in reg.list_cards() if c.source_path]
    if not carto_cards:
        carto_cards = reg.list_cards()

    lines: list[str] = [
        "# Modular `.carto.npz` Internal Space & Emergent Structure Catalog",
        "",
        f"- **Total Registered Cards**: `{summ['total_cards']}` (`{summ['carto_npz_backed']}` standalone `.carto.npz` archives)",
        f"- **By Grounding Status**: `{json.dumps(summ['by_grounding_status'])}`",
        f"- **By Domain**: `{json.dumps(summ['by_domain'])}`",
        "",
        "Each `.carto.npz` archive (`allow_pickle=False`) is self-contained with its `SpaceCard` JSON manifest,",
        "Procrustes-aligned per-model native Stiefel frames (`U_native` orthogonal to `U_sink_scrub` and `U_syntax`),",
        "`Blind-64D` fallback axes, landmarks, empirical point-cloud geometry, exemplar contexts, and open questions.",
        "",
    ]

    domain_order = [
        "emotions",
        "epistemic",
        "meta_cognition",
        "logic",
        "code_algorithms",
        "social_pragmatics",
        "rhetoric_structure",
        "discourse",
        "alignment",
        "world_time",
        "structural",
        "unidentified",
    ]
    seen_doms = list(dict.fromkeys(domain_order + sorted({c.domain for c in carto_cards})))

    for dom in seen_doms:
        d_cards = [c for c in carto_cards if c.domain == dom]
        if not d_cards:
            continue
        lines.append(f"## Domain: `{dom}` (`{len(d_cards)}` spaces)")
        lines.append("")
        lines.append("| Space ID | Status | Topology / Action | Poles (`Low <-> High`) | 5-Model Peak Layers & OOF AUROC |")
        lines.append("| :--- | :---: | :--- | :--- | :--- |")
        for c in d_cards:
            lp = c.invariants.get("low_pole", "-")
            hp = c.invariants.get("high_pole", "+")
            m_parts = []
            for m_k in ("SmolLM-135M", "Qwen2.5-0.5B", "Qwen3-0.6B", "LFM3-1.7B", "Qwen3.5-9B"):
                if m_k in c.models:
                    mc = c.models[m_k]
                    au_s = f":{mc.peak_auroc:.2f}" if mc.peak_auroc is not None else ""
                    m_parts.append(f"`{m_k}` L{mc.peak_layer}{au_s}")
            lines.append(
                f"| `{c.id}` | `{c.grounding_status}` | `{c.topology}` / `{c.steering_law}` | "
                f"{lp} `<->` {hp} | {', '.join(m_parts) or 'scaled'} |"
            )
        lines.append("")

        for c in d_cards:
            lines.append(f"### `{c.id}` — {c.title}")
            lines.append(f"- **Grounding Status**: `{c.grounding_status}` · **Bundle Role**: `{c.bundle_role}` · **Carrier**: `{c.ambient_carrier}` · **Gauge**: `{c.gauge_group}`")
            if c.detailed_description:
                lines.append(f"- **Description**: {c.detailed_description}")
            if c.empirical_notes:
                lines.append("- **Empirical Observations**:")
                for en in c.empirical_notes:
                    lines.append(f"  - {en}")
            if c.observed_exemplars:
                lines.append("- **Observed Context Exemplars**:")
                for ex_k, ex_vals in list(c.observed_exemplars.items())[:4]:
                    if ex_vals:
                        lines.append(f"  - *{ex_k}*: `{ex_vals[0]}`")
            if c.open_questions:
                lines.append("- **Open Questions & Caveats**:")
                for oq in c.open_questions:
                    lines.append(f"  - {oq}")
            lines.append("")

    return "\n".join(lines) + "\n"


def _cmd_build_spaces(args: argparse.Namespace) -> int:
    from .concepts import run_atlas_calibration_flow

    doms = [d.strip() for d in str(args.domains).split(",") if d.strip()]
    mdls = [m.strip() for m in str(args.models).split(",") if m.strip()]
    summary = run_atlas_calibration_flow(
        models=mdls,
        domains=doms,
        out_dir=args.out_dir,
        run_live_rollouts=not args.no_rollouts,
        mine_unidentified=not args.no_unidentified,
        max_unidentified=args.max_unidentified,
        force=not args.resume,
        verbose=True,
    )
    print(
        f"\n[build-spaces] Completed in {summary['elapsed_sec']}s: "
        f"wrote {summary['total_carto_npz_written']} .carto.npz files -> {summary['by_grounding_status']}"
    )
    if args.catalog_out:
        carto_reloaded = LLMCartography.load_default()
        if args.out_dir:
            carto_reloaded.registry.load_spaces_dir(args.out_dir)
        cat_md = render_spaces_catalog_markdown(carto_reloaded)
        p_cat = Path(args.catalog_out)
        p_cat.parent.mkdir(parents=True, exist_ok=True)
        p_cat.write_text(cat_md, encoding="utf-8")
        print(f"[build-spaces] Wrote Markdown catalog -> {p_cat}")
    return 0


def _cmd_registry(args: argparse.Namespace) -> int:
    carto = LLMCartography.load_default()
    fmt = args.format
    if fmt == "json":
        cards = carto.registry.list_cards(domain=args.domain, bundle_role=args.bundle_role)
        out_txt = json.dumps({"model": args.model, "count": len(cards), "cards": [c.to_dict() for c in cards]}, indent=2) + "\n"
    elif fmt == "typst":
        out_txt = carto.registry.to_typst(domain=args.domain, model=args.model)
    else:
        out_txt = carto.registry.to_markdown(domain=args.domain, model=args.model)
    if args.out:
        p_out = Path(args.out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(out_txt, encoding="utf-8")
        print(f"[registry] Wrote {fmt} registry ({len(carto.registry.list_cards(domain=args.domain))} cards) -> {p_out}")
    else:
        print(out_txt, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="llm-cartography", description="Category-Blind LLM Manifold Cartography & Long-Context Analysis")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("doctor", help="Inspect NumPy/CUDA/Transformers/Matplotlib & prebuilt blind lenses.")

    p_rg = sub.add_parser("registry", help="Inspect or export the internal Space, Layer, Rotation & Fiber-Bundle registry.")
    p_rg.add_argument("--domain", default=None, help="Filter by domain (speaker_bundle, alignment, epistemic_radar, wild_atlas).")
    p_rg.add_argument("--bundle-role", default=None, help="Filter by bundle role (global_base, local_gauge_fiber, pontryagin_connection).")
    p_rg.add_argument("--model", default="Qwen3-0.6B", help="Model alias for layer profile display.")
    p_rg.add_argument("--format", default="md", choices=["md", "json", "typst"])
    p_rg.add_argument("--out", default=None, help="Optional output file path.")

    p_pl = sub.add_parser("pull", help="Download a preset alias or arbitrary HuggingFace Hub model (org/repo).")
    p_pl.add_argument("model", nargs="?", default="Qwen/Qwen2.5-0.5B-Instruct", help="Preset alias or HF repo ID.")
    p_pl.add_argument("--cache-dir", default=None, help="Optional custom HF cache directory.")
    p_pl.add_argument("--revision", default=None, help="Optional branch, tag, or commit SHA.")

    p_ui = sub.add_parser("ui", help="Launch the 7-tab interactive LLM Cartography Python web workbench.")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8787)
    p_ui.add_argument("--model", default=None, help="Optional model alias/path to preload on startup.")

    p_pa = sub.add_parser("plot-atlas", help="Render tomogram & 256->128K figures offline (no GPU needed).")
    p_pa.add_argument("--model", default="Qwen3.5-9B", choices=["Qwen3.5-9B", "Qwen2.5-0.5B", "LFM3-1.7B", "SmolLM-135M"])
    p_pa.add_argument("--out-dir", default="./cartography_figures")

    p_sc = sub.add_parser("scan", help="Run a live all-layer (L0..L_max) 28-concept scan on any local/HF model.")
    p_sc.add_argument("--model", default="Qwen2.5-0.5B", help="Model alias or HuggingFace repo/path.")
    p_sc.add_argument("--device", default=None, help="Torch device (e.g. cuda, cpu).")
    p_sc.add_argument("--out-dir", default="./cartography_out")
    p_sc.add_argument("--plot", nargs="?", const="auto", default=None, help="Optional PNG path (or flag for auto PNG in --out-dir).")
    p_sc.add_argument("--html", default=None, help="Optional standalone HTML report path.")

    p_hz = sub.add_parser("horizon", help="Compute exact continuous Pontryagin Adjoint Co-State horizon on any text.")
    p_hz.add_argument("--model", default="Qwen2.5-0.5B", help="Model alias or HuggingFace repo/path.")
    p_hz.add_argument("--device", default=None)
    p_hz.add_argument("--text", default=None, help="Inline passage text.")
    p_hz.add_argument("--file", default=None, help="Path to a .txt / .md document.")
    p_hz.add_argument("--layer", type=int, default=None, help="Target layer index (defaults to mid-network).")
    p_hz.add_argument("--probes", type=int, default=4, help="Orthonormal probe vectors (default: 4).")
    p_hz.add_argument("--max-len", type=int, default=16384)
    p_hz.add_argument("--out-json", default=None)
    p_hz.add_argument("--plot", default=None, help="Save 2-panel Pontryagin horizon PNG.")
    p_hz.add_argument("--html", default=None, help="Save standalone HTML report.")

    p_au = sub.add_parser("audit", help="Run label-free ManifoldGuard, Sink+Entropy, Koopman & Solo-TCH audit on a passage.")
    p_au.add_argument("--model", default="Qwen2.5-0.5B", help="Model alias or HuggingFace repo/path.")
    p_au.add_argument("--device", default=None)
    p_au.add_argument("--text", default=None, help="Inline passage text.")
    p_au.add_argument("--file", default=None, help="Path to a .txt / .md document.")
    p_au.add_argument("--windows", type=int, default=8)
    p_au.add_argument("--tokens-per-window", type=int, default=16)
    p_au.add_argument("--max-len", type=int, default=32768)
    p_au.add_argument("--out-json", default=None)
    p_au.add_argument("--plot", default=None, help="Save 3-panel passage audit PNG.")
    p_au.add_argument("--html", default=None, help="Save standalone HTML report.")

    p_bs = sub.add_parser(
        "build-spaces",
        help="Calibrate modular .carto.npz spaces across models & mine cross-family unidentified structures.",
    )
    p_bs.add_argument("--domains", default="all", help="Comma-separated domains or 'all'.")
    p_bs.add_argument(
        "--models",
        default="SmolLM-135M,Qwen2.5-0.5B,Qwen3-0.6B,LFM3-1.7B,Qwen3.5-9B",
        help="Comma-separated model aliases/repos.",
    )
    p_bs.add_argument("--out-dir", default=None, help="Output directory for .carto.npz files (default: data/spaces).")
    p_bs.add_argument("--max-unidentified", type=int, default=6, help="Max emergent unidentified structures to save.")
    p_bs.add_argument("--no-rollouts", action="store_true", help="Skip live greedy rollout confabulation probing.")
    p_bs.add_argument("--no-unidentified", action="store_true", help="Skip unsupervised emergent structure mining.")
    p_bs.add_argument("--resume", action="store_true", help="Skip domains/spaces whose .carto.npz already exists.")
    p_bs.add_argument("--catalog-out", default=None, help="Optional Markdown catalog path to write after calibration.")

    args = ap.parse_args(argv)
    if args.cmd == "doctor":
        return _cmd_doctor()
    if args.cmd == "registry":
        return _cmd_registry(args)
    if args.cmd == "pull":
        return _cmd_pull(args)
    if args.cmd == "plot-atlas":
        return _cmd_plot_atlas(args)
    if args.cmd == "scan":
        return _cmd_scan(args)
    if args.cmd == "horizon":
        return _cmd_horizon(args)
    if args.cmd == "audit":
        return _cmd_audit(args)
    if args.cmd == "build-spaces":
        return _cmd_build_spaces(args)
    if args.cmd == "ui":
        run_ui_server(host=args.host, port=args.port, preload_model=args.model)
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
