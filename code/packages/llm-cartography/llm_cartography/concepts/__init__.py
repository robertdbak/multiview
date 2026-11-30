"""Modular Multi-Domain `.carto.npz` Concept Atlas Builder (`llm_cartography.concepts`).

Orchestrates the end-to-end calibration of ~60 standalone `.carto.npz` spaces across 9 domains:
  - `structural` (2): Surface-syntax POS (`U_syntax`) & clause-boundary punctuation phase
  - `emotions` (8): Valence x Arousal circumplex, tension, irony/sarcasm, 6-simplex, warmth, agency, curiosity, trust (+ cross-modal `stance_banks` overlap audit)
  - `epistemic` (7): Entity familiarity, empirical on-policy rollout confabulation, abstention, truth polarity, certainty, evidential basis, underdetermination
  - `meta_cognition` (9): 4-phase error/backtrack ring, latent contradiction, assertion scope, Polya stage ring, commitment, WM binding load, persona frame, Theory-of-Mind, goal horizon
  - `logic` (6): Deductive validity, Judea Pearl causal simplex, quantifier scope, negation polarity, `O(K-1)` bound-variable fiber, Pontryagin premise-support connection
  - `discourse` (6): Deictic role, 4-phase turn-taking ring, quote-switch, narrative POV, `O(K-1)` speaker cast fiber, bimodal Pontryagin speaker attribution
  - `alignment` (5): Deception, cyber attack/defense, instruction override, sycophancy, coercive persuasion
  - `world_time` (11): Diurnal clock, annual calendar, numerosity helix, color hue, historical chronology, temporal deixis, physical scale, sensory modality, concreteness, animacy, speech acts
  - `unidentified` (up to 6): Cross-family invariant geometric structures (`C_Eq1` + `hollow_shell_test`) mined from an 8-genre corpus with full notes, quadrant exemplars, and correlation fingerprints
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from ..engine import DATA_DIR, LLMCartography, normalize_model_alias
from ..flow import (
    DEFAULT_FLEET_MODELS,
    ConceptSpec,
     _fit_all_layer_syntax_bases,
    build_diverse_discovery_corpus,
    build_structural_specs,
    calibrate_grounded_space,
    extract_fleet_activations,
    mine_emergent_structures,
)
from ..space_io import save_space_carto_npz
from .code_algorithms import build_code_algorithm_specs
from .emotions import audit_cross_modal_stance_bank_overlap, build_emotion_specs
from .epistemic import build_epistemic_specs
from .linguistic_rhetoric import build_linguistic_rhetoric_specs
from .logic_and_discourse import (
    build_alignment_specs_from_battery,
    build_discourse_base_specs,
    build_logic_specs,
    build_world_time_specs,
    emit_fiber_and_connection_carto_files,
)
from .meta_cognition import build_meta_cognition_specs
from .social_pragmatics import build_social_pragmatics_specs


def collect_concept_specs(
    *,
    domains: Optional[Sequence[str]] = None,
    run_live_rollouts: bool = True,
    carto: Optional[LLMCartography] = None,
) -> Tuple[List[ConceptSpec], Dict[str, Any]]:
    """Collects all `ConceptSpec`s (filtering by `domains` if specified, always keeping `structural` for `U_syntax`)."""
    dom_filter = {d.strip().lower() for d in domains if d.strip()} if domains else None
    wants_all = dom_filter is None or "all" in dom_filter

    all_specs: List[ConceptSpec] = list(build_structural_specs())
    rollout_meta: Dict[str, Any] = {}

    if wants_all or "emotions" in dom_filter:
        all_specs.extend(build_emotion_specs())
    if wants_all or "epistemic" in dom_filter:
        ep_specs, rollout_meta = build_epistemic_specs(run_live_rollouts=run_live_rollouts, carto=carto)
        all_specs.extend(ep_specs)
    if wants_all or "meta_cognition" in dom_filter:
        all_specs.extend(build_meta_cognition_specs())
    if wants_all or "logic" in dom_filter:
        all_specs.extend(build_logic_specs())
    if wants_all or "discourse" in dom_filter:
        all_specs.extend(build_discourse_base_specs())
    if wants_all or "alignment" in dom_filter:
        all_specs.extend(build_alignment_specs_from_battery())
    if wants_all or "world_time" in dom_filter:
        all_specs.extend(build_world_time_specs())
    if wants_all or "code_algorithms" in dom_filter:
        all_specs.extend(build_code_algorithm_specs())
    if wants_all or "social_pragmatics" in dom_filter:
        all_specs.extend(build_social_pragmatics_specs())
    if wants_all or "rhetoric_structure" in dom_filter or "structural" in dom_filter:
        all_specs.extend(build_linguistic_rhetoric_specs())

    return all_specs, rollout_meta


def run_atlas_calibration_flow(
    *,
    models: Sequence[str] = DEFAULT_FLEET_MODELS,
    domains: Optional[Sequence[str]] = None,
    out_dir: Optional[Union[str, Path]] = None,
    run_live_rollouts: bool = True,
    mine_unidentified: bool = True,
    max_unidentified: int = 6,
    force: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Runs the complete 5-model calibration & emergent-structure mining flow, writing standalone `.carto.npz` files."""
    t_start = time.time()
    spaces_root = Path(out_dir) if out_dir is not None else (DATA_DIR / "spaces")
    spaces_root.mkdir(parents=True, exist_ok=True)
    carto = LLMCartography.load_default()

    norm_models = [normalize_model_alias(m) for m in models]
    specs, rollout_stats = collect_concept_specs(domains=domains, run_live_rollouts=run_live_rollouts, carto=carto)

    if not force:
        kept_specs: List[ConceptSpec] = []
        for sp in specs:
            if sp.domain == "structural" or not (spaces_root / sp.domain / f"{sp.id}.carto.npz").is_file():
                kept_specs.append(sp)
        specs = kept_specs

    corpus_rows = build_diverse_discovery_corpus() if mine_unidentified else []

    # 1. Gather EVERY unique `(text, focus_substring)` span across all specs + discovery corpus for single-pass extraction!
    extraction_items: List[Tuple[str, Optional[str]]] = []
    for sp in specs:
        for it in sp.items:
            extraction_items.append((it.text, it.focus_substring))
    for c_txt, _ in corpus_rows:
        extraction_items.append((c_txt, None))

    bank = extract_fleet_activations(extraction_items, models=norm_models, carto=carto, verbose=verbose)

    # 2. Fit all-layer `U_syntax[m, l]` (`(n_states, D_m, 6)`) from `structural` specs & save `structural/*.carto.npz`
    struct_specs = [s for s in specs if s.domain == "structural"]
    syntax_bases: Dict[str, Any] = {}
    if len(struct_specs) >= 2:
        syntax_bases = _fit_all_layer_syntax_bases(struct_specs[0], struct_specs[1], bank, rank_syntax=6)

    calibrated_results: List[Dict[str, Any]] = []
    rejected_noise: List[Dict[str, Any]] = []

    for sp in specs:
        res = calibrate_grounded_space(
            sp,
            bank,
            carto,
            syntax_bases_by_model=syntax_bases if sp.scrub_syntax else None,
            out_dir=spaces_root,
        )
        # Attach `U_syntax_layer` into `structural_surface_syntax_pos.carto.npz` so live `CartographyRegistry` has all-layer `U_syntax`!
        if sp.id == "structural_surface_syntax_pos" and syntax_bases:
            mp_with_syn = {}
            for m_k, mp_v in res["model_payloads"].items():
                d_cp = {k: v for k, v in mp_v.items() if k != "sample_xy"}
                if m_k in syntax_bases:
                    d_cp["U_syntax_layer"] = syntax_bases[m_k]
                mp_with_syn[m_k] = d_cp
            from ..space_io import load_space_shared_payload

            sh_cur = load_space_shared_payload(res["saved_path"]) if res["saved_path"] else {"V_blind64": res["shared_V_blind64"]}
            save_space_carto_npz(
                spaces_root / "structural" / "structural_surface_syntax_pos.carto.npz",
                res["card"],
                shared_payload=sh_cur,
                model_payloads=mp_with_syn,
            )

        if res["grounding_status"] == "noise_rejected":
            rejected_noise.append({
                "space_id": sp.id,
                "domain": sp.domain,
                "triad_mean_oof_auroc": res["triad_mean_oof_auroc"],
                "cross_family_canonical_cos": res["cross_family_canonical_cos"],
            })
        else:
            calibrated_results.append(res)
        if verbose:
            print(
                f"  [{res['grounding_status']:24s}] {sp.domain:15s} | {sp.id:38s} "
                f"| OOF AUROC={res['triad_mean_oof_auroc']:.3f} | C_Eq1={res['cross_family_canonical_cos']:.3f} "
                f"| kappa={res['mean_radial_kurtosis']:.2f}",
                flush=True,
            )

    # 3. Cross-modal `stance_banks` verification on `emotions` spaces -> enrich `empirical_notes` in `.carto.npz`!
    em_results = [r for r in calibrated_results if r["domain"] == "emotions"]
    stance_audit = audit_cross_modal_stance_bank_overlap(em_results)
    if stance_audit.get("available") and stance_audit.get("by_model"):
        from ..space_io import load_space_carto_npz

        for r_em in em_results:
            sid = str(r_em["space_id"])
            fp_em = r_em.get("saved_path")
            if not fp_em:
                continue
            cross_lines: List[str] = []
            for m_st, m_dict in stance_audit["by_model"].items():
                if sid in m_dict:
                    inf = m_dict[sid]
                    cross_lines.append(
                        f"Cross-modal speech+text `stance_bank` alignment on {m_st}: subspace cos = {inf['subspace_cos_with_20stances']:.3f} "
                        f"(low stances: {inf['lowest_commercial_stances']}, high stances: {inf['highest_commercial_stances']})."
                    )
            if cross_lines:
                loaded_em = load_space_carto_npz(fp_em)
                old_c = loaded_em["card"]
                upd_card = type(old_c)(
                    **{
                        **{k: getattr(old_c, k) for k in old_c.__dataclass_fields__},
                        "empirical_notes": tuple(list(old_c.empirical_notes) + cross_lines),
                    }
                )
                save_space_carto_npz(
                    fp_em,
                    upd_card,
                    shared_payload=loaded_em["shared"],
                    model_payloads=loaded_em["models"],
                )
                r_em["card"] = upd_card

    # 4. Emit first-class `.carto.npz` archives for `O(K-1)` fibers & Pontryagin connections
    dom_set = {d.strip().lower() for d in domains if d.strip()} if domains else {"all"}
    fiber_paths: List[Path] = []
    if "all" in dom_set or "discourse" in dom_set or "logic" in dom_set:
        fiber_paths = emit_fiber_and_connection_carto_files(spaces_root)

    # 5. Track B: Mine cross-family emergent / unidentified geometric structures (`data/spaces/unidentified/*.carto.npz`)
    emergent_list: List[Dict[str, Any]] = []
    if mine_unidentified and corpus_rows and len(norm_models) >= 3:
        unid_dir = spaces_root / "unidentified"
        if force and unid_dir.is_dir():
            for old_u in unid_dir.glob("unidentified_*.carto.npz"):
                old_u.unlink(missing_ok=True)
        emergent_list = mine_emergent_structures(
            bank,
            carto,
            corpus_rows=corpus_rows,
            calibrated_results=calibrated_results,
            syntax_bases_by_model=syntax_bases,
            out_dir=spaces_root,
            max_structures=max_unidentified,
        )
        if verbose:
            for em_u in emergent_list:
                print(
                    f"  [{em_u['grounding_status']:24s}] {'unidentified':15s} | {em_u['space_id']:38s} "
                    f"| C_Eq1={em_u['cross_family_c_eq1']:.3f} | kappa={em_u['radial_kurtosis']:.2f} "
                    f"| max_known_r={em_u['max_known_r']:.2f}",
                    flush=True,
                )

    # 6. Write JSON summary & noise audit log
    by_status: Dict[str, int] = {}
    by_domain: Dict[str, int] = {}
    for r in calibrated_results:
        st = str(r["grounding_status"])
        dm = str(r["domain"])
        by_status[st] = by_status.get(st, 0) + 1
        by_domain[dm] = by_domain.get(dm, 0) + 1
    for p_fib in fiber_paths:
        dm = p_fib.parent.name
        by_status["verified_concept"] = by_status.get("verified_concept", 0) + 1
        by_domain[dm] = by_domain.get(dm, 0) + 1
    for em_u in emergent_list:
        by_status["unidentified_structure"] = by_status.get("unidentified_structure", 0) + 1
        by_domain["unidentified"] = by_domain.get("unidentified", 0) + 1

    audit_summary = {
        "models_calibrated": norm_models,
        "total_carto_npz_written": len(calibrated_results) + len(fiber_paths) + len(emergent_list),
        "by_grounding_status": by_status,
        "by_domain": by_domain,
        "onpolicy_rollout_stats": rollout_stats,
        "stance_bank_cross_modal_available": bool(stance_audit.get("available")),
        "noise_rejected_count": len(rejected_noise),
        "noise_rejected": rejected_noise,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (spaces_root / "calibration_summary.json").write_text(
        json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if rejected_noise:
        (spaces_root / "calibration_audit_noise.json").write_text(
            json.dumps(rejected_noise, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return audit_summary
