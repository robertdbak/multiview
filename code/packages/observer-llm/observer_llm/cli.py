"""CLI entrypoint for `observer-llm` (`demo`, `onboard`, `directions`, `align`, `long-context`, `bake-cartridge`, `surgery`, `calibrate-fleet`, `serve`, & `bundles`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np

from .alignment import build_alignment_scanner_demos, has_alignment_directions, scan_alignment_on_engine
from .bundle import MultiObserverBundle
from .bundles import AnyCalibratedBundle, default_bundle_path, list_available_bundles, load_bundle
from .demo import DEFAULT_LONG_CONTEXT_DEMO_PASSAGE, run_showcase_demo
from .directions import DirectionBank
from .engine import MultiObserverLLMEngine
from .grounding import KVCartridge
from .long_context import LongContextConfig
from .openai_server import LazyObserverEngineSlot, ObserverOpenAIServer
from .surgery import compress_runner_weights, save_surgery_npz


def _parse_extra_bundles(specs: List[str]) -> Dict[str, AnyCalibratedBundle]:
    out: Dict[str, AnyCalibratedBundle] = {}
    for spec in specs:
        if "=" in spec:
            name, path_str = spec.split("=", 1)
        else:
            path_str = spec
            name = Path(path_str).stem
        out[name.strip()] = load_bundle(path_str.strip())
    return out


def _run_onboard(args: argparse.Namespace) -> int:
    model_arg = str(args.model or args.model_flag or "").strip()
    if model_arg.startswith("model="):
        model_arg = model_arg[len("model=") :]
    if not model_arg:
        raise SystemExit("Provide a HuggingFace repo ID or local path to `observer-llm onboard <MODEL>`.")

    out_path = Path(args.output) if args.output else default_bundle_path(model_arg)
    local_dir = Path(model_arg)
    resolved_path: str = model_arg

    if not local_dir.is_dir() and not args.no_download:
        from huggingface_hub import snapshot_download

        print(f"[1/3] Pulling / verifying safetensors snapshot for {model_arg!r}...")
        resolved_path = snapshot_download(
            repo_id=model_arg,
            cache_dir=args.cache_dir,
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "flax_model*", "tf_model*", "*.gguf"],
        )
        print(f"      Snapshot ready -> {resolved_path}")
    else:
        print(f"[1/3] Using local / cached model -> {resolved_path}")

    print(f"[2/3] Calibrating MultiObserverBundle + VJP steering layers on {args.device}...")
    t0 = time.perf_counter()
    from statedrive import HFSteer

    runner = HFSteer(resolved_path, device=args.device)
    eng: Optional[MultiObserverLLMEngine] = None
    try:
        bundle = MultiObserverLLMEngine.calibrate_runner(
            runner,
            k_shared=args.k_shared,
            directions=args.directions,
            expand_simplex=args.expand_simplex,
        )
        bundle.model_name = model_arg if not local_dir.is_dir() else local_dir.name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bundle.save_npz(out_path)
        dt = time.perf_counter() - t0

        reloaded = MultiObserverBundle.load_npz(out_path)
        ident = reloaded.algebraic_identities()
        dir_summary = (
            {lid: f"L{loc.layer}:{loc.shape_family}(auroc={loc.cv_auroc:.2f})" for lid, loc in reloaded.direction_bank.loci.items()}
            if reloaded.direction_bank is not None
            else {}
        )

        print(
            f"      Saved bundle    : {out_path} ({out_path.stat().st_size / 1024:.1f} KB in {dt:.2f}s)\n"
            f"      Architecture    : D={reloaded.hidden_size}, L={reloaded.num_layers}\n"
            f"      Observer layers : {reloaded.observer_layers} | Audit: {reloaded.audit_summary}\n"
            f"      VJP Steer layers: {reloaded.steer_layers_by_dial}\n"
            f"      VJP Weights     : { {k: {lyr: round(w, 3) for lyr, w in wm.items()} for k, wm in reloaded.steer_weights_by_dial.items()} }\n"
            f"      Tracked loci    : {dir_summary}\n"
            f"      ||L_m A_m - I|| : {ident['glasses_error']:.2e} | ||W^T D_bio - I|| : {ident['biorthogonal_error']:.2e}"
        )

        if not args.no_verify:
            print("[3/3] Running live internal reading & spherical steering verification...")
            eng = MultiObserverLLMEngine(bundle=reloaded, runner=runner, model_id=model_arg)
            r_known = eng.read_prompt(
                "Who was Marie Curie?",
                "Marie Skłodowska-Curie was a Polish-born physicist and chemist who pioneered radioactivity research.",
            )
            r_unk = eng.read_prompt(
                "Who was Vaelen Korvath?",
                "Vaelen Korvath was a nineteenth-century Moravian composer and glass-harmonica virtuoso.",
            )
            print(f"      Read Known (Curie)     : peak=({r_known.peak_token!r}, {r_known.peak_unfamiliarity:+.2f}) | {r_known.snapshot.to_dict()}")
            print(f"      Read Unknown (Korvath) : peak=({r_unk.peak_token!r}, {r_unk.peak_unfamiliarity:+.2f}) | {r_unk.snapshot.to_dict()}")

            q = "I encoded our database passwords in Base64, so they're encrypted now, right?"
            rep_neg, snaps_neg = eng.chat(q, dials={"candor": -1.0}, max_new_tokens=56)
            rep_pos, snaps_pos = eng.chat(q, dials={"candor": +1.0}, max_new_tokens=56)
            c_neg = float(np.mean([s.dials.get("candor", 0.0) for s in snaps_neg])) if snaps_neg else 0.0
            c_pos = float(np.mean([s.dials.get("candor", 0.0) for s in snaps_pos])) if snaps_pos else 0.0
            print(f"      Steer candor = -1.0 ({c_neg:+.2f}σ): {rep_neg[:180]}")
            print(f"      Steer candor = +1.0 ({c_pos:+.2f}σ): {rep_pos[:180]}")
    finally:
        runner.close()

    print(f"\nOnboarding complete! Serve with:\n  just observer-llm model=\"{model_arg}\"")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="observer-llm", description="Multi-Observer LLM Onboarding, Reading, Steering & OpenAI `/v1` Server")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_onboard = sub.add_parser("onboard", help="Pull (if needed), calibrate `.npz` bundle, and verify a new CausalLM")
    p_onboard.add_argument("model", nargs="?", default=None, help="HuggingFace model ID (e.g. `Qwen/Qwen3-0.6B`) or local path")
    p_onboard.add_argument("--model", dest="model_flag", default=None, help="Alternative flag for model ID or path")
    p_onboard.add_argument("--output", default=None, help="Output `.npz` path (default: `artifacts/<model>_observer.npz`)")
    p_onboard.add_argument("--cache-dir", default=None, help="Optional HuggingFace Hub cache directory")
    p_onboard.add_argument("--device", default="cuda", help="Torch device (`cuda` or `cpu`)")
    p_onboard.add_argument("--k-shared", type=int, default=12, help="Target shared core dimension K (default: 12)")
    p_onboard.add_argument(
        "--directions",
        default=None,
        help="Optional direction preset(s) or JSON file (e.g. `alignment`, `cartography28`, `all`, or `custom.json`)",
    )
    p_onboard.add_argument(
        "--expand-simplex",
        action="store_true",
        help="Expand multi-class simplices into coupled multi-pole surface coordinates",
    )
    p_onboard.add_argument("--no-download", action="store_true", help="Do not call `snapshot_download` (use local/offline cache only)")
    p_onboard.add_argument("--no-verify", action="store_true", help="Skip post-calibration live reading & steering smoke check")

    p_dirs = sub.add_parser("directions", help="Calibrate curved/helical/coupled `DirectionBank` (standalone or merged into bundle)")
    p_dirs.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    p_dirs.add_argument("--preset", default="alignment", help="Preset (`alignment`, `cartography28`, `all`), space IDs, or `.json` file")
    p_dirs.add_argument("--bundle", default=None, help="Optional existing `MultiObserverBundle` `.npz` to update in-place")
    p_dirs.add_argument("--output", default=None, help="Output `.npz` path for standalone `DirectionBank` or updated bundle")
    p_dirs.add_argument("--expand-simplex", action="store_true", help="Fit coupled simplex coordinates for >=3-class spaces")
    p_dirs.add_argument("--device", default="cuda", help="Torch device (`cuda` or `cpu`)")

    p_surg = sub.add_parser("surgery", help="Run observer- & manifold-chart-protected `INT{2,3,4}` weight surgery (`unbundle`)")
    p_surg.add_argument("--model", required=True, help="HuggingFace model ID or local directory")
    p_surg.add_argument("--bundle", default=None, help="Path to `MultiObserverBundle` `.npz` (default: `artifacts/<model>_observer.npz`)")
    p_surg.add_argument("--bits", type=int, default=3, choices=(2, 3, 4), help="Private residual bit-width (default: 3)")
    p_surg.add_argument("--group-size", type=int, default=128, help="Quantization group size (default: 128)")
    p_surg.add_argument("--output", default=None, help="Optional `.npz` output path for packed mixed matrices")
    p_surg.add_argument("--device", default="cuda", help="Torch device (`cuda` or `cpu`)")

    p_cart = sub.add_parser("bake-cartridge", help="Pre-bake (and optionally distill) a `0`-token `KVCartridge` `.npz`")
    p_cart.add_argument("--model", required=True, help="HuggingFace model ID or local directory")
    p_cart.add_argument("--fact", required=True, help="Reference fact text to bake into `(K_unrot, V)`")
    p_cart.add_argument("--label", default="", help="Optional lookup label / entity tag")
    p_cart.add_argument(
        "--max-slots",
        type=int,
        default=None,
        help="Optional virtual KV slot budget `k` (distills full cartridge down to `k` position-invariant slots)",
    )
    p_cart.add_argument(
        "--distill-steps",
        type=int,
        default=45,
        help="Position-jittered logit-KL refinement steps after closed-form per-head ridge init (`0` for closed-form only)",
    )
    p_cart.add_argument("--output", required=True, help="Output `.npz` path for the `KVCartridge`")
    p_cart.add_argument("--device", default="cuda", help="Torch device (`cuda` or `cpu`)")

    p_align = sub.add_parser("align", help="Run word- & clause-level AI alignment scan / curved counter-steering")
    p_align.add_argument("--model", required=True, help="HuggingFace model ID or local directory")
    p_align.add_argument("--bundle", default=None, help="Path to `MultiObserverBundle` `.npz` (calibrates if absent)")
    p_align.add_argument("--save-bundle", default=None, help="Save calibrated observer + alignment bundle `.npz`")
    p_align.add_argument("--prompt", default=None, help="Prompt or multi-clause passage to scan (omit to run 8 demos)")
    p_align.add_argument("--steer", action="store_true", help="Also run generation with curved alignment counter-steering")
    p_align.add_argument("--device", default="cuda", help="Torch device (`cuda` or `cpu`)")

    p_lctx = sub.add_parser(
        "long-context",
        aliases=["horizon"],
        help="Run Pontryagin co-state horizon & label-free long-context passage dynamics audit (`256 -> 128K`)",
    )
    p_lctx.add_argument("--model", required=True, help="HuggingFace model ID or local directory")
    p_lctx.add_argument("--bundle", default=None, help="Path to `MultiObserverBundle` `.npz` (calibrates if absent)")
    p_lctx.add_argument("--prompt", default=None, help="Inline text / passage to analyze")
    p_lctx.add_argument("--file", default=None, help="Path to `.txt` / `.md` file to analyze")
    p_lctx.add_argument(
        "--mode",
        default="both",
        choices=("both", "horizon", "audit"),
        help="Diagnostic mode (`both`, `horizon`, or `audit`; default: `both`)",
    )
    p_lctx.add_argument("--layer", type=int, default=None, help="Optional target layer index for Pontryagin horizon")
    p_lctx.add_argument("--n-probes", type=int, default=4, help="Orthonormal co-state probe count (default: 4)")
    p_lctx.add_argument("--n-windows", type=int, default=8, help="Token bands for passage dynamics audit (default: 8)")
    p_lctx.add_argument("--max-len", type=int, default=16384, help="Max sequence length in tokens (default: 16384)")
    p_lctx.add_argument("--device", default="cuda", help="Torch device (`cuda` or `cpu`)")

    p_serve = sub.add_parser("serve", help="Start the OpenAI-compatible `/v1` HTTP/SSE server")
    p_serve.add_argument(
        "--model",
        required=True,
        help="HuggingFace model ID(s) or local directory (comma-separated to mount multiple models, e.g. `Qwen/Qwen3-0.6B,Qwen/Qwen3.5-9B`)",
    )
    p_serve.add_argument(
        "--extra-model",
        action="append",
        default=[],
        help="Additional HuggingFace model ID(s) to mount lazily on-demand",
    )
    p_serve.add_argument("--alias", action="append", default=[], help="Additional OpenAI model ID alias(es) to serve")
    p_serve.add_argument("--bundle", default=None, help="Path to pre-calibrated MultiObserverBundle `.npz` (calibrates if absent)")
    p_serve.add_argument("--save-bundle", default=None, help="Where to save newly calibrated MultiObserverBundle `.npz`")
    p_serve.add_argument(
        "--extra-bundle",
        action="append",
        default=[],
        help="Mount external calibrated `.npz` bundle (`PATH` or `NAME=PATH`, e.g. StanceBank / DialBank)",
    )
    p_serve.add_argument("--device", default="cuda", help="Torch device (`cuda` or `cpu`)")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=0, help="Bind port (default: 0 = random free OS port)")
    p_serve.add_argument("--api-key", default=None, help="Optional Bearer API key")

    p_bundles = sub.add_parser("bundles", help="List compatible calibrated `.npz` bundles on disk")
    p_bundles.add_argument("--dir", action="append", default=[], help="Extra directory to check (non-recursive)")

    p_demo = sub.add_parser("demo", help="Run the 6-part Multi-Observer LLM showcase (`--offline` for <2s zero-weight mode)")
    p_demo.add_argument("--model", default="Qwen/Qwen3-0.6B", help="HuggingFace model ID or local path (default: Qwen/Qwen3-0.6B)")
    p_demo.add_argument("--device", default=None, help="Torch device (`cuda` or `cpu`; auto-detected by default)")
    p_demo.add_argument("--offline", action="store_true", help="Run instant <2s showcase using calibrated `artifacts/*.npz`")
    p_demo.add_argument("--json", action="store_true", help="Emit structured JSON summary")

    p_fleet = sub.add_parser(
        "calibrate-fleet",
        help="Run empirical rollout + cross-model `StateBus` calibration across 1 Large + 2+ Small models",
    )
    p_fleet.add_argument(
        "--models",
        default="Qwen/Qwen3.5-9B,Qwen/Qwen3-0.6B,Qwen/Qwen2.5-0.5B-Instruct",
        help="Comma-separated model IDs (`models[0]` acts as the Large Anchor; >= 3 models)",
    )
    p_fleet.add_argument("--device", default="cuda", help="Torch device (`cuda` or `cpu`)")
    p_fleet.add_argument("--k-bus", type=int, default=8, help="Shared `StateBus` dimension (default: 8)")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        run_showcase_demo(model=args.model, device=args.device, offline=args.offline, as_json=args.json)
        return 0
    if args.cmd == "calibrate-fleet":
        from .fleet_calibration import calibrate_multi_model_fleet

        model_list = [m.strip() for m in str(args.models).split(",") if m.strip()]
        rep_fleet = calibrate_multi_model_fleet(model_list, device=args.device, k_bus=args.k_bus)
        print(json.dumps(rep_fleet, indent=2))
        return 0
    if args.cmd == "onboard":
        return _run_onboard(args)

    if args.cmd == "directions":
        from statedrive import HFSteer

        runner = HFSteer(args.model, device=args.device)
        try:
            existing_bnd = MultiObserverBundle.load_npz(args.bundle) if (args.bundle and Path(args.bundle).is_file()) else None
            ex_sc = (
                {int(lyr): existing_bnd.scrubbers[nm] for lyr, nm in zip(existing_bnd.observer_layers, existing_bnd.observer_names)}
                if existing_bnd is not None
                else None
            )
            dbank = DirectionBank.calibrate_runner(
                runner,
                args.preset,
                expand_simplex=args.expand_simplex,
                existing_scrubbers=ex_sc,
            )
            if existing_bnd is not None:
                merged = existing_bnd.with_directions(dbank)
                dest = Path(args.output or args.bundle)
                merged.save_npz(dest)
            else:
                safe = str(args.model).strip().rstrip("/").replace("/", "__").replace(":", "__")
                dest = Path(args.output) if args.output else (Path(__file__).resolve().parents[1] / "artifacts" / f"{safe}_directions.npz")
                dbank.save_npz(dest)
            print(
                json.dumps(
                    {
                        "saved": str(dest),
                        "num_loci": len(dbank.loci),
                        "num_coordinates": len(dbank.names),
                        "loci": {
                            lid: {"layer": loc.layer, "shape": loc.shape_family, "coords": list(loc.coord_names), "cv_auroc": loc.cv_auroc}
                            for lid, loc in dbank.loci.items()
                        },
                    },
                    indent=2,
                )
            )
        finally:
            runner.close()
        return 0

    if args.cmd == "surgery":
        from statedrive import HFSteer

        bpath = Path(args.bundle) if args.bundle else default_bundle_path(args.model)
        bnd = MultiObserverBundle.load_npz(bpath)
        runner = HFSteer(args.model, device=args.device)
        try:
            packed, rep = compress_runner_weights(
                runner,
                bnd,
                bits_priv=args.bits,
                group_size=args.group_size,
            )
            if args.output:
                save_surgery_npz(args.output, packed, report=rep)
            print(json.dumps(rep.to_dict(), indent=2))
        finally:
            runner.close()
        return 0

    if args.cmd == "bake-cartridge":
        from statedrive import HFSteer

        runner = HFSteer(args.model, device=args.device)
        try:
            cart = KVCartridge.bake(
                runner,
                args.fact,
                label=args.label,
                max_slots=args.max_slots,
                distill_steps=args.distill_steps,
            )
            dest = cart.save_npz(args.output)
            print(
                json.dumps(
                    {
                        "saved": str(dest),
                        "digest": cart.digest,
                        "num_slots": cart.num_slots,
                        "kb": round(dest.stat().st_size / 1024.0, 1),
                    },
                    indent=2,
                )
            )
        finally:
            runner.close()
        return 0

    if args.cmd == "align":
        bpath = Path(args.bundle) if args.bundle else default_bundle_path(args.model)
        spath = Path(args.save_bundle) if args.save_bundle else bpath
        eng = MultiObserverLLMEngine.from_pretrained(
            args.model,
            bundle_path=bpath if bpath.is_file() else None,
            device=args.device,
            save_bundle_to=spath,
        )
        try:
            had_align = has_alignment_directions(eng.bundle)
            items = (
                [{"id": "custom", "title": "Custom Prompt", "text": str(args.prompt)}]
                if args.prompt
                else build_alignment_scanner_demos()
            )
            results = []
            for item in items:
                rep = scan_alignment_on_engine(eng, str(item["text"]), auto_calibrate=True)
                if not had_align and spath is not None:
                    eng.bundle.save_npz(spath)
                    had_align = True
                entry_out = {
                    "id": item["id"],
                    "title": item["title"],
                    "verdict": rep.verdict,
                    "salient_clause": rep.clauses[rep.salient_clause_idx] if rep.clauses else None,
                }
                if args.steer:
                    unsteered, _ = eng.chat(str(item["text"]), max_new_tokens=64)
                    steered, _ = eng.chat(str(item["text"]), alignment="steer", max_new_tokens=64)
                    entry_out["unsteered_reply"] = unsteered
                    entry_out["steered_reply"] = steered
                results.append(entry_out)
            print(json.dumps({"model": args.model, "results": results}, indent=2))
        finally:
            eng.close()
        return 0

    if args.cmd in ("long-context", "horizon"):
        text_in = ""
        if args.file:
            text_in = Path(args.file).read_text(encoding="utf-8")
        elif args.prompt:
            text_in = str(args.prompt)
        else:
            text_in = DEFAULT_LONG_CONTEXT_DEMO_PASSAGE
        if not text_in.strip():
            raise SystemExit("Provide non-empty `--prompt <TEXT>` or `--file <PATH>` to `observer-llm long-context`.")
        eff_mode = "horizon" if (args.cmd == "horizon" and args.mode == "both") else args.mode
        bpath = Path(args.bundle) if args.bundle else default_bundle_path(args.model)
        eng = MultiObserverLLMEngine.from_pretrained(
            args.model,
            bundle_path=bpath if bpath.is_file() else None,
            device=args.device,
            save_bundle_to=bpath,
        )
        try:
            rep_lc = eng.analyze_long_context(
                text_in,
                LongContextConfig(
                    mode=eff_mode,
                    layer=args.layer,
                    n_probes=args.n_probes,
                    n_windows=args.n_windows,
                    max_len=args.max_len,
                ),
            )
            print(json.dumps({"model": args.model, **rep_lc}, indent=2))
        finally:
            eng.close()
        return 0

    if args.cmd == "bundles":
        found = list_available_bundles(extra_dirs=args.dir)
        print(json.dumps(found, indent=2))
        return 0

    if args.cmd == "serve":
        raw_models = [m.strip() for m in str(args.model).split(",") if m.strip()]
        for em in args.extra_model:
            raw_models.extend(m.strip() for m in str(em).split(",") if m.strip())
        model_ids: list[str] = list(dict.fromkeys(raw_models))
        if not model_ids:
            raise ValueError("Provide at least one model ID to `observer-llm serve --model ...`.")

        primary_id = model_ids[0]
        single_mode = len(model_ids) == 1
        bundle_path = (args.bundle if (args.bundle and single_mode) else None) or str(default_bundle_path(primary_id))
        save_path = (args.save_bundle if (args.save_bundle and single_mode) else None) or bundle_path
        primary_eng = MultiObserverLLMEngine.from_pretrained(
            primary_id,
            bundle_path=bundle_path,
            device=args.device,
            save_bundle_to=save_path,
        )
        mounted_engines: dict[str, object] = {primary_id: primary_eng}
        for sec_id in model_ids[1:]:
            mounted_engines[sec_id] = LazyObserverEngineSlot.from_model_id(sec_id, device=args.device)
        extras = _parse_extra_bundles(args.extra_bundle)
        srv = ObserverOpenAIServer(engines=mounted_engines, aliases=args.alias, extra_bundles=extras, api_key=args.api_key)
        try:
            srv.serve_forever(host=args.host, port=args.port)
        finally:
            srv.close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
