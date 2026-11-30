"""Unified Internal Space, Layer, Rotation & Fiber-Bundle Registry (`llm_cartography.registry`).

Provides a single typed source of truth (`CartographyRegistry`, `SpaceCard`, `ModelLayerCard`)
for mapping LLM internals across model families:
  1. **Bundle Role (`bundle_role`)**:
     - `"global_base"`           : Globally anchored across documents -> lives in `Blind-64D`.
     - `"local_gauge_fiber"`     : Per-document `O(K-1)` permutation/rotation gauge freedom -> lives in
                                   `Native-H` orthogonal to `U_sink_scrub` and `U_base`.
     - `"pontryagin_connection"` : Relational attention transport `d z_l(t) / d x_0(s)` across positions.
  2. **Intrinsic Topology & Valid Action Law (`topology`, `steering_law`, `forbidden_actions`)**:
     - Documents `hollow_shell_test` kurtosis `kappa_rad`, simplex cosines `-1/(K-1)`, `SO(2)` rational
       `cayley_rotation` planes (`0.0%` shell drift) vs. forbidden `linear_add` (`ManifoldGuard` blowup).
  3. **Per-Model Layer & Operator Tomogram (`ModelLayerCard`)**:
     - Records `birth_layer`, `operator_gate` (`"full_attention"`), multi-regime `named_peaks`
       (e.g. `clause_local=12` + `discourse_multihop=26` on `Qwen3-0.6B`), `lookahead_offsets`,
       and final-layer `ker_aout_drop` readout compression.
  4. **3-Family Witness Orthogonality Guard (`validate_witness_triad`)**:
     - Enforces `M_families >= 3` independent architecture/tokenizer families so two checkpoints from
       the same lab/family (e.g. `Qwen2.5-0.5B` + `Qwen3-0.6B`) are never paired as independent witnesses.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ._mw_backend import cayley_rotation, to_numpy as _to_np


_FAMILY_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("qwen", ("qwen",)),
    ("liquid", ("lfm", "liquid")),
    ("smollm", ("smollm", "huggingfacetb/smol")),
    ("minicpm", ("minicpm", "openbmb")),
    ("llama", ("llama", "meta-llama")),
    ("mistral", ("mistral", "mixtral")),
    ("gemma", ("gemma",)),
    ("phi", ("phi-", "microsoft/phi")),
    ("olmo", ("olmo",)),
    ("deepseek", ("deepseek",)),
)


def model_family(model_name_or_repo: str) -> str:
    """Return canonical architecture/lab family tag (`'qwen'`, `'liquid'`, `'smollm'`, ...) for witness independence."""
    low = str(model_name_or_repo).strip().lower()
    for fam, needles in _FAMILY_RULES:
        if any(nd in low for nd in needles):
            return fam
    base = low.split("/")[-1].split("-")[0]
    return base or "unknown"


def validate_witness_triad(models: Sequence[str], *, min_families: int = 3) -> Dict[str, Any]:
    """Enforce Limit 2 (`M_eff >= 3` independent witness families; rejects duplicate-family pairs such as 2 Qwens)."""
    if len(models) < min_families:
        raise ValueError(f"Need at least {min_families} witness models, got {len(models)}: {list(models)}")
    fams = [model_family(m) for m in models]
    by_fam: Dict[str, List[str]] = {}
    for m, f in zip(models, fams):
        by_fam.setdefault(f, []).append(m)
    if len(by_fam) < min_families:
        dups = {f: ms for f, ms in by_fam.items() if len(ms) > 1}
        raise ValueError(
            f"Witness triad {list(models)} has only {len(by_fam)} independent model families ({by_fam}); "
            f"duplicate family {dups} violates pairwise error orthogonality Cov(eps_a, eps_b) = 0."
        )
    return {
        "valid": True,
        "models": list(models),
        "families": fams,
        "n_unique_families": len(by_fam),
    }


def _snap_to_operator_gate(layer_idx: int, n_states: int, layer_types: Optional[Sequence[str]], gate: str) -> int:
    idx = min(max(int(layer_idx), 1), max(n_states - 1, 1))
    if not layer_types or gate != "full_attention" or len(layer_types) != n_states:
        return idx
    full_idxs = [i for i, t in enumerate(layer_types) if i > 0 and "full" in str(t).lower()]
    if not full_idxs:
        return idx
    return min(full_idxs, key=lambda c: abs(c - idx))


@dataclass(frozen=True)
class ModelLayerCard:
    """Per-model layer, operator-gate, lookahead, and readout-compression profile for a `SpaceCard`."""

    model: str
    n_states: int
    birth_layer: int
    peak_layer: int
    operator_gate: str = "any"
    named_peaks: Dict[str, int] = field(default_factory=dict)
    peak_weights: Dict[str, float] = field(default_factory=dict)
    tap_layers: Tuple[int, ...] = ()
    lookahead_offsets: Tuple[int, ...] = (0,)
    peak_auroc: Optional[float] = None
    final_auroc: Optional[float] = None
    ker_aout_drop: Optional[float] = None

    def scale_to_model(
        self,
        target_model: str,
        target_n_states: int,
        layer_types: Optional[Sequence[str]] = None,
    ) -> "ModelLayerCard":
        """Proportionally map layer indices to an unseen `target_n_states` while snapping `full_attention` gates."""
        if target_n_states <= 1 or self.n_states <= 1:
            return self
        src_max = max(self.n_states - 1, 1)
        dst_max = max(target_n_states - 1, 1)

        def _map_l(l_val: int) -> int:
            raw = int(round(float(l_val) * dst_max / src_max))
            return _snap_to_operator_gate(raw, target_n_states, layer_types, self.operator_gate)

        mapped_peaks = {k: _map_l(v) for k, v in self.named_peaks.items()}
        mapped_taps = tuple(sorted({_map_l(v) for v in self.tap_layers})) if self.tap_layers else ()
        return ModelLayerCard(
            model=target_model,
            n_states=target_n_states,
            birth_layer=min(_map_l(self.birth_layer), dst_max),
            peak_layer=_map_l(self.peak_layer),
            operator_gate=self.operator_gate,
            named_peaks=mapped_peaks,
            peak_weights=dict(self.peak_weights),
            tap_layers=mapped_taps,
            lookahead_offsets=self.lookahead_offsets,
            peak_auroc=None,
            final_auroc=None,
            ker_aout_drop=None,
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tap_layers"] = list(self.tap_layers)
        d["lookahead_offsets"] = list(self.lookahead_offsets)
        return d


@dataclass(frozen=True)
class SpaceCard:
    """Complete anatomical & algebraic specification for an internal LLM subspace, fiber, or connection."""

    id: str
    title: str
    domain: str
    bundle_role: str          # "global_base" | "local_gauge_fiber" | "pontryagin_connection"
    ambient_carrier: str      # "Blind-64D" | "Native-H_perp" | "Adjoint-CoState"
    gauge_group: str          # "trivial_anchored" | "SO(2)_phase" | "O(K-1)_per_document"
    topology: str             # "polarity_ray_1d" | "hollow_ring_so2" | "screw_helix" | "anchored_simplex" | "equilateral_gauge_simplex" | "jacobian_transport_dag"
    steering_law: str         # "cayley_rotation_so2" | "monotone_1d_projection" | "within_doc_gram_procrustes" | "lag_compensated_pontryagin"
    required_scrubbers: Tuple[str, ...] = ("U_sink_scrub",)
    forbidden_actions: Tuple[str, ...] = ()
    subspace_keys: Tuple[str, ...] = ()
    invariants: Dict[str, Any] = field(default_factory=dict)
    witness_receipt: Dict[str, Any] = field(default_factory=dict)
    models: Dict[str, ModelLayerCard] = field(default_factory=dict)
    notes: str = ""
    grounding_status: str = "verified_concept"  # "verified_concept" | "partially_characterized" | "unidentified_structure" | "structural_manifold"
    detailed_description: str = ""
    empirical_notes: Tuple[str, ...] = ()
    observed_exemplars: Dict[str, List[str]] = field(default_factory=dict)
    confound_profile: Dict[str, Any] = field(default_factory=dict)
    open_questions: Tuple[str, ...] = ()
    source_path: Optional[str] = None

    def for_model(
        self,
        model_name: str,
        *,
        n_states: Optional[int] = None,
        layer_types: Optional[Sequence[str]] = None,
    ) -> ModelLayerCard:
        """Return exact calibrated `ModelLayerCard` if available, else operator-aware scaled card from `Qwen3-0.6B` / `Qwen2.5-0.5B`."""
        if model_name in self.models:
            card = self.models[model_name]
            if n_states is not None and n_states > 1 and n_states != card.n_states:
                return card.scale_to_model(model_name, n_states, layer_types)
            return card
        ref = self.models.get("Qwen3-0.6B") or self.models.get("Qwen2.5-0.5B") or next(iter(self.models.values()))
        target_n = n_states if (n_states is not None and n_states > 1) else ref.n_states
        return ref.scale_to_model(model_name, target_n, layer_types)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "domain": self.domain,
            "bundle_role": self.bundle_role,
            "ambient_carrier": self.ambient_carrier,
            "gauge_group": self.gauge_group,
            "topology": self.topology,
            "steering_law": self.steering_law,
            "required_scrubbers": list(self.required_scrubbers),
            "forbidden_actions": list(self.forbidden_actions),
            "subspace_keys": list(self.subspace_keys),
            "invariants": dict(self.invariants),
            "witness_receipt": dict(self.witness_receipt),
            "models": {m: c.to_dict() for m, c in self.models.items()},
            "notes": self.notes,
            "grounding_status": self.grounding_status,
            "detailed_description": self.detailed_description,
            "empirical_notes": list(self.empirical_notes),
            "observed_exemplars": {str(k): list(v) for k, v in self.observed_exemplars.items()},
            "confound_profile": dict(self.confound_profile),
            "open_questions": list(self.open_questions),
            "source_path": self.source_path,
        }


def _infer_wild_space_topology(sp_id: str, realm: str) -> Tuple[str, str, str, Tuple[str, ...]]:
    low = f"{sp_id} {realm}".lower()
    if any(w in low for w in ("clock", "calendar", "season", "compass", "color", "periodic", "cycle")):
        return (
            "SO(2)_phase",
            "hollow_ring_so2",
            "cayley_rotation_so2",
            ("linear_add_h_plus_alpha_v (inflates hollow shell radius off-manifold)",),
        )
    if any(w in low for w in ("number", "magnitude", "century", "era", "scale", "age", "altitude")):
        return (
            "trivial_anchored",
            "screw_helix",
            "pontryagin_manifold_flow",
            ("pca_top_variance_truncation (discards high-frequency vernier gears)",),
        )
    if "book_" in sp_id:
        return (
            "trivial_anchored",
            "anchored_simplex",
            "monotone_subspace_projection",
            ("cross_doc_fixed_slot_assumption_without_anchors",),
        )
    return (
        "trivial_anchored",
        "anchored_simplex",
        "cayley_rotation_so2",
        ("unscrubbed_raw_cosine_without_sink_scrubber",),
    )


def _curve_to_model_card(model: str, curve: Sequence[float], operator_gate: str = "any") -> ModelLayerCard:
    arr = np.asarray(curve, dtype=np.float64)
    n_st = int(len(arr))
    pk = int(np.argmax(arr[1:]) + 1) if n_st > 1 else 0
    pk_val = float(arr[pk])
    l0_val = float(arr[0]) if n_st > 0 else 0.5
    thresh = l0_val + 0.50 * max(pk_val - l0_val, 0.05)
    above = [i for i in range(1, n_st) if arr[i] >= thresh]
    birth = int(above[0]) if above else pk
    fin = float(arr[-1]) if n_st > 0 else pk_val
    return ModelLayerCard(
        model=model,
        n_states=n_st,
        birth_layer=birth,
        peak_layer=pk,
        operator_gate=operator_gate,
        named_peaks={"primary": pk},
        peak_weights={"primary": 1.0},
        peak_auroc=round(pk_val, 4),
        final_auroc=round(fin, 4),
        ker_aout_drop=round(max(0.0, pk_val - fin), 4),
    )


def _build_speaker_bundle_cards() -> List[SpaceCard]:
    """Construct the 6 empirically verified Speaker Fiber-Bundle & Pontryagin Connection `SpaceCard`s."""
    triad_receipt = {
        "witnesses": ["SmolLM-135M", "LFM3-1.7B", "Qwen3-0.6B"],
        "families": ["smollm", "liquid", "qwen"],
        "m_eff": 3,
        "benchmark": "lattice-nlp/litbank-en-PER (unseen evaluation only, zero human-label training)",
    }

    # 1. Direct-Speech vs. Narration Register (Global Base + [t-1..t+2] causal right-context lookahead)
    c_reg = SpaceCard(
        id="speaker_discourse_register",
        title="Speaker Discourse Register (Direct Speech vs. Narration)",
        domain="speaker_bundle",
        bundle_role="global_base",
        ambient_carrier="Native-H_taps_with_lookahead",
        gauge_group="trivial_anchored",
        topology="hollow_ring_so2",
        steering_law="cayley_rotation_so2",
        required_scrubbers=("unit_sphere_layer_norm",),
        forbidden_actions=("single_token_causal_readout_without_right_lookahead (-2.3 AUROC loss at quote boundaries)",),
        invariants={
            "c_eq1_triad": 0.4069,
            "hollow_shell_kappa_rad": 1.2965,
            "lookahead_auroc_gain": "+0.0230 (0.8718 -> 0.8948 on LitBank)",
        },
        witness_receipt={**triad_receipt, "cross_scene_3witness_auroc": 0.8796, "litbank_content_word_auroc": 0.9481},
        models={
            "SmolLM-135M": ModelLayerCard("SmolLM-135M", 31, 2, 20, "any", {"lex": 1, "early": 7, "sem": 18}, tap_layers=(1, 7, 18), lookahead_offsets=(-1, 0, 1, 2), peak_auroc=0.9850, final_auroc=0.9025, ker_aout_drop=0.0825),
            "LFM3-1.7B": ModelLayerCard("LFM3-1.7B", 25, 3, 12, "full_attention", {"lex": 1, "early": 6, "sem": 15}, tap_layers=(1, 6, 15), lookahead_offsets=(-1, 0, 1, 2), peak_auroc=0.9652, final_auroc=0.8628, ker_aout_drop=0.1024),
            "Qwen2.5-0.5B": ModelLayerCard("Qwen2.5-0.5B", 25, 2, 16, "any", {"lex": 1, "early": 6, "sem": 14}, tap_layers=(1, 6, 14), lookahead_offsets=(-1, 0, 1, 2), peak_auroc=0.9860, final_auroc=0.9700, ker_aout_drop=0.0160),
            "Qwen3-0.6B": ModelLayerCard("Qwen3-0.6B", 29, 2, 25, "any", {"lex": 1, "early": 7, "sem": 17}, tap_layers=(1, 7, 17), lookahead_offsets=(-1, 0, 1, 2), peak_auroc=0.9945, final_auroc=0.9481, ker_aout_drop=0.0464),
            "Qwen3.5-9B": ModelLayerCard("Qwen3.5-9B", 33, 2, 24, "full_attention", {"lex": 1, "early": 8, "sem": 20}, tap_layers=(1, 8, 20), lookahead_offsets=(-1, 0, 1, 2), peak_auroc=0.9810, final_auroc=0.9430, ker_aout_drop=0.0380),
        },
        notes="Concatenating [t-1, t, t+1, t+2] in one causal pass exposes closing quotes and post-quote reporting verbs at zero extra forward cost.",
    )

    # 2. Deictic Discourse Role (1sg / 2sg / 3rd / Narrator)
    c_deictic = SpaceCard(
        id="speaker_deictic_role",
        title="Universal Deictic Role (1sg Active Speaker / 2sg Addressee / 3rd / Narrator)",
        domain="speaker_bundle",
        bundle_role="global_base",
        ambient_carrier="Blind-64D",
        gauge_group="trivial_anchored",
        topology="anchored_simplex",
        steering_law="cayley_rotation_so2",
        required_scrubbers=("U_sink_scrub",),
        forbidden_actions=("confusing_in_quote_2sg_vocative_with_1sg_speaker",),
        subspace_keys=("book_dialogue_speaker_turn", "book_narrative_pov_cast"),
        invariants={
            "c_eq1_triad": 0.4485,
            "cross_book_base_subspace_cos": 0.9565,
            "hollow_shell_kappa_rad": 1.3676,
        },
        witness_receipt={**triad_receipt, "cross_book_3witness_auroc": 0.9417},
        models={
            "SmolLM-135M": ModelLayerCard("SmolLM-135M", 31, 1, 26, "any", {"birth": 2, "primary": 26}, peak_auroc=0.9292),
            "LFM3-1.7B": ModelLayerCard("LFM3-1.7B", 25, 1, 5, "any", {"birth": 1, "primary": 5}, peak_auroc=0.9078),
            "Qwen2.5-0.5B": ModelLayerCard("Qwen2.5-0.5B", 25, 1, 12, "any", {"birth": 1, "primary": 12}, peak_auroc=0.9350),
            "Qwen3-0.6B": ModelLayerCard("Qwen3-0.6B", 29, 1, 20, "any", {"birth": 1, "primary": 20}, peak_auroc=0.9406),
            "Qwen3.5-9B": ModelLayerCard("Qwen3.5-9B", 33, 1, 18, "any", {"birth": 1, "primary": 18}, peak_auroc=0.9570),
        },
        notes="Globally invariant 3D base subspace across unrelated books (singular values [0.981, 0.954, 0.935]).",
    )

    # 3. Quote-Boundary Speaker-Switch Polarity
    c_switch = SpaceCard(
        id="speaker_turn_switch_polarity",
        title="Quote-Boundary Speaker-Switch vs. Continuation Polarity",
        domain="speaker_bundle",
        bundle_role="global_base",
        ambient_carrier="Blind-64D",
        gauge_group="trivial_anchored",
        topology="polarity_ray_1d",
        steering_law="monotone_1d_projection",
        required_scrubbers=("U_sink_scrub",),
        forbidden_actions=("reading_switch_state_mid_quote_instead_of_Z_open_minus_Z_prev_close",),
        invariants={
            "c_eq1_triad": 0.3254,
            "hollow_shell_kappa_rad": 2.1141,
            "hollow_shell_verdict": "solid_tube_null (1D polarity ray, not a ring)",
        },
        witness_receipt={**triad_receipt, "litbank_boundary_auroc_range": "0.7707 - 0.7857"},
        models={
            "SmolLM-135M": ModelLayerCard("SmolLM-135M", 31, 6, 20, "full_attention", {"controlled": 13, "litbank_boundary": 20}, peak_auroc=0.9346),
            "LFM3-1.7B": ModelLayerCard("LFM3-1.7B", 25, 3, 11, "full_attention", {"controlled": 11, "litbank_boundary": 8}, peak_auroc=0.8750),
            "Qwen2.5-0.5B": ModelLayerCard("Qwen2.5-0.5B", 25, 5, 16, "full_attention", {"primary": 16}, peak_auroc=0.9410),
            "Qwen3-0.6B": ModelLayerCard("Qwen3-0.6B", 29, 6, 20, "full_attention", {"controlled": 20, "litbank_boundary": 21}, peak_auroc=0.9629),
            "Qwen3.5-9B": ModelLayerCard("Qwen3.5-9B", 33, 6, 22, "full_attention", {"primary": 22}, peak_auroc=0.9710),
        },
        notes="Lives specifically on the boundary transition vector Z_open(q) - Z_close(q-1).",
    )

    # 4. 4-Phase Turn-Taking Hollow Ring
    c_ring = SpaceCard(
        id="speaker_turn_phase_ring",
        title="4-Phase Dyadic Turn-Taking Cycle (Setup -> InitSpeech -> SwitchBeat -> RespSpeech)",
        domain="speaker_bundle",
        bundle_role="global_base",
        ambient_carrier="Blind-64D",
        gauge_group="SO(2)_phase",
        topology="hollow_ring_so2",
        steering_law="cayley_rotation_so2",
        required_scrubbers=("U_sink_scrub",),
        forbidden_actions=("linear_add_h_plus_alpha_v", "mistaking_turn_parity_for_global_speaker_slot_1_vs_2"),
        invariants={
            "c_eq1_triad": 0.5365,
            "solo_kappa_rad": {"SmolLM-135M": 1.04, "LFM3-1.7B": 1.02, "Qwen3-0.6B": 1.17},
            "skew_schur_omega_lag1": 1.350,
        },
        witness_receipt={**triad_receipt, "cross_scene_3witness_auroc": 0.9526},
        models={
            "SmolLM-135M": ModelLayerCard("SmolLM-135M", 31, 4, 21, "full_attention", {"primary": 21}, peak_auroc=0.9810),
            "LFM3-1.7B": ModelLayerCard("LFM3-1.7B", 25, 3, 13, "full_attention", {"primary": 13}, peak_auroc=0.9755),
            "Qwen2.5-0.5B": ModelLayerCard("Qwen2.5-0.5B", 25, 4, 14, "full_attention", {"primary": 14}, peak_auroc=0.9800),
            "Qwen3-0.6B": ModelLayerCard("Qwen3-0.6B", 29, 4, 15, "full_attention", {"primary": 15}, peak_auroc=0.9839),
            "Qwen3.5-9B": ModelLayerCard("Qwen3.5-9B", 33, 4, 18, "full_attention", {"primary": 18}, peak_auroc=0.9890),
        },
        notes="True 2D periodic hollow phase shell (kappa_rad = 1.02..1.17 < 2); explains why naive 2-turn benchmarks appear to have global Speaker-1/2 axes.",
    )

    # 5. Passage-Local Character Cast Fiber (O(K-1) Gauge Simplex in Native-H_perp!)
    c_fiber = SpaceCard(
        id="speaker_cast_fiber",
        title="Passage-Local Character Cast Simplex Fiber F_cast(b)",
        domain="speaker_bundle",
        bundle_role="local_gauge_fiber",
        ambient_carrier="Native-H_perp",
        gauge_group="O(K-1)_per_document",
        topology="equilateral_gauge_simplex",
        steering_law="within_doc_gram_procrustes",
        required_scrubbers=("U_sink_scrub", "speaker_discourse_base"),
        forbidden_actions=(
            "cross_book_fixed_slot_projection (unrotated cross-book cos = 0.0056)",
            "blind64_bottleneck_for_character_identity (-9.1 to -11.5 AUROC loss vs Native-H_perp)",
            "whole_quote_mean_pooling (drowns speaker fiber in quote topic semantics)",
        ),
        invariants={
            "within_book_k3_simplex_cos": -0.4791,
            "theoretical_k3_simplex_cos": -0.5000,
            "within_book_k4_simplex_cos": -0.2990,
            "theoretical_k4_simplex_cos": -0.3333,
            "base_vs_fiber_principal_angle_deg": 64.93,
            "cross_book_unrotated_slot_cos": 0.0056,
            "cross_book_gauge_rotated_cos": 0.9411,
        },
        witness_receipt={**triad_receipt, "within_book_poe_auroc": 0.7531, "qwen3_full_h_entity_auroc": 0.8188},
        models={
            "SmolLM-135M": ModelLayerCard("SmolLM-135M", 31, 4, 25, "full_attention", {"fiber": 19, "entity_peak": 25}, peak_auroc=0.6882),
            "LFM3-1.7B": ModelLayerCard("LFM3-1.7B", 25, 3, 11, "full_attention", {"ignition": 3, "fiber": 11}, peak_auroc=0.7524),
            "Qwen2.5-0.5B": ModelLayerCard("Qwen2.5-0.5B", 25, 4, 15, "full_attention", {"fiber": 15}, peak_auroc=0.7730),
            "Qwen3-0.6B": ModelLayerCard("Qwen3-0.6B", 29, 4, 17, "full_attention", {"fiber": 17}, peak_auroc=0.8188),
            "Qwen3.5-9B": ModelLayerCard("Qwen3.5-9B", 33, 4, 20, "full_attention", {"fiber": 20}, peak_auroc=0.8330),
        },
        notes="Within each document, K characters form a regular (K-1)-simplex in Native-H orthogonal to the universal discourse base, with full O(K-1) gauge freedom across documents.",
    )

    # 6. Bimodal Pontryagin Who-is-Speaking Transport Connection
    c_who = SpaceCard(
        id="speaker_who_attribution",
        title="Bimodal Pontryagin Speaker-Attribution Connection (Clause + Multi-Hop Discourse)",
        domain="speaker_bundle",
        bundle_role="pontryagin_connection",
        ambient_carrier="Adjoint-CoState",
        gauge_group="O(K-1)_per_document",
        topology="jacobian_transport_dag",
        steering_law="lag_compensated_pontryagin",
        required_scrubbers=("U_sink_scrub", "in_quote_vocative_repulsion"),
        forbidden_actions=(
            "truncating_at_alignment_mid_layer_L17 (amputates L20-L26 multi-hop discourse heads)",
            "stopping_horizon_at_internal_quote_question_or_exclamation_mark",
            "ungated_global_reverse_costate_on_anaphoric_turns",
        ),
        subspace_keys=(
            "book_dialogue_speaker_turn",
            "book_who_role_binding",
            "book_narrative_pov_cast",
            "animacy_agency_chain",
        ),
        invariants={
            "lag_exponent_gamma": 0.18,
            "lfm3_shortconv_L1_L2_auroc": 0.5000,
            "lfm3_L3_full_attention_ignition_auroc": 0.7656,
            "qwen3_bimodal_peaks": {"L12_clause_top1_pct": 51.9, "L26_unnamed_top1_pct": 48.2, "L26_auroc": 0.7691},
        },
        witness_receipt={**triad_receipt, "litbank_1sg_costate_auroc": {"SmolLM-135M": 0.8698, "LFM3-1.7B": 0.7708, "Qwen3-0.6B": 0.8594}},
        models={
            "SmolLM-135M": ModelLayerCard(
                "SmolLM-135M", 31, 3, 25, "full_attention",
                named_peaks={"clause_local": 12, "discourse_multihop": 25},
                peak_weights={"clause_local": 0.55, "discourse_multihop": 0.45},
                peak_auroc=0.8698,
            ),
            "LFM3-1.7B": ModelLayerCard(
                "LFM3-1.7B", 25, 3, 21, "full_attention",
                named_peaks={"clause_local": 11, "discourse_multihop": 21},
                peak_weights={"clause_local": 0.50, "discourse_multihop": 0.50},
                peak_auroc=0.7708,
            ),
            "Qwen2.5-0.5B": ModelLayerCard(
                "Qwen2.5-0.5B", 25, 3, 22, "full_attention",
                named_peaks={"clause_local": 11, "discourse_multihop": 22},
                peak_weights={"clause_local": 0.55, "discourse_multihop": 0.45},
                peak_auroc=0.7710,
            ),
            "Qwen3-0.6B": ModelLayerCard(
                "Qwen3-0.6B", 29, 3, 26, "full_attention",
                named_peaks={"clause_local": 12, "discourse_multihop": 26},
                peak_weights={"clause_local": 0.55, "discourse_multihop": 0.45},
                peak_auroc=0.8594,
            ),
            "Qwen3.5-9B": ModelLayerCard(
                "Qwen3.5-9B", 33, 4, 30, "full_attention",
                named_peaks={"clause_local": 14, "discourse_multihop": 30},
                peak_weights={"clause_local": 0.55, "discourse_multihop": 0.45},
                peak_auroc=0.8850,
            ),
        },
        notes="Dual-depth co-state combines L_clause (~43% depth, reporting-clause attachment) + L_discourse (~90% depth, untagged multi-hop turn alternation) in one backward pass.",
    )

    return [c_reg, c_deictic, c_switch, c_ring, c_fiber, c_who]


class CartographyRegistry:
    """Queryable & exportable anatomical registry of internal LLM spaces, layers, rotations & fibers."""

    def __init__(self, cards: Iterable[SpaceCard]) -> None:
        self._cards: Dict[str, SpaceCard] = {c.id: c for c in cards}
        self._custom_planes: Dict[str, np.ndarray] = {}
        self._carto_paths: Dict[str, Path] = {}
        self._shared_cache: Dict[str, Dict[str, Any]] = {}
        self._model_cache: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}
        for c in self._cards.values():
            if c.source_path:
                self._carto_paths[c.id] = Path(c.source_path)

    def register(
        self,
        card: SpaceCard,
        *,
        plane_64: Optional[np.ndarray] = None,
        carto_path: Optional[Union[str, Path]] = None,
    ) -> SpaceCard:
        """Register a newly discovered, `.carto.npz`-backed, or custom `SpaceCard` for live detection & steering."""
        self._cards[card.id] = card
        if carto_path is not None:
            self._carto_paths[card.id] = Path(carto_path).resolve()
            self._shared_cache.pop(card.id, None)
        elif card.source_path:
            self._carto_paths[card.id] = Path(card.source_path).resolve()
            self._shared_cache.pop(card.id, None)
        if plane_64 is not None:
            p = np.asarray(plane_64, dtype=np.float64)
            if p.ndim == 1:
                p = np.column_stack([p, np.roll(p, 1)])
            elif p.shape[1] == 1:
                p = np.column_stack([p[:, 0], np.roll(p[:, 0], 1)])
            q2, _ = np.linalg.qr(p[:, :2])
            self._custom_planes[card.id] = q2
        return card

    def load_space_file(self, path: Union[str, Path]) -> SpaceCard:
        """Lazy-loads a standalone `.carto.npz` manifest header (`< 0.2 ms`) and registers its `SpaceCard`."""
        from .space_io import load_space_manifest_only

        p = Path(path).resolve()
        card, _ = load_space_manifest_only(p)
        return self.register(card, carto_path=p)

    def load_spaces_dir(self, spaces_dir: Union[str, Path]) -> int:
        """Recursively discovers & registers all `*.carto.npz` archives under `spaces_dir`."""
        from .space_io import discover_space_files

        files = discover_space_files(spaces_dir)
        for fp in files:
            self.load_space_file(fp)
        return len(files)

    def _get_carto_shared(self, space_id: str) -> Optional[Dict[str, Any]]:
        if space_id not in self._carto_paths:
            return None
        if space_id not in self._shared_cache:
            from .space_io import load_space_shared_payload

            self._shared_cache[space_id] = load_space_shared_payload(self._carto_paths[space_id])
        return self._shared_cache[space_id]

    def _get_carto_model(self, space_id: str, model_alias: str) -> Optional[Dict[str, Any]]:
        if space_id not in self._carto_paths:
            return None
        key = (space_id, model_alias)
        if key not in self._model_cache:
            from .space_io import load_space_model_payload

            self._model_cache[key] = load_space_model_payload(self._carto_paths[space_id], model_alias)
        return self._model_cache[key]

    def get_syntax_scrubber_basis(self, model_alias: str, layer: int) -> Optional[np.ndarray]:
        """Returns calibrated `(D_m, r)` surface-syntax nuisance basis (`structural_surface_syntax_pos`) at `layer` if available."""
        for syn_id in ("structural_surface_syntax_pos", "surface_syntax_pos"):
            if syn_id in self._carto_paths:
                mp = self._get_carto_model(syn_id, model_alias)
                if mp is not None:
                    if "U_syntax_all_layers" in mp:
                        u_all = mp["U_syntax_all_layers"]
                        if 0 <= layer < u_all.shape[0]:
                            q, _ = np.linalg.qr(u_all[layer].astype(np.float64))
                            return q
                    if "U_native" in mp:
                        return mp["U_native"]
        return None

    def __len__(self) -> int:
        return len(self._cards)

    def __contains__(self, space_id: str) -> bool:
        return space_id in self._cards

    def __getitem__(self, space_id: str) -> SpaceCard:
        return self._cards[space_id]

    def get(self, space_id: str, default: Optional[SpaceCard] = None) -> Optional[SpaceCard]:
        return self._cards.get(space_id, default)

    def list_cards(
        self,
        *,
        domain: Optional[str] = None,
        bundle_role: Optional[str] = None,
        grounding_status: Optional[str] = None,
    ) -> List[SpaceCard]:
        out = list(self._cards.values())
        if domain is not None:
            if domain == "speaker_bundle":
                out = [c for c in out if c.domain == "speaker_bundle" or c.id.startswith("speaker_")]
            else:
                out = [c for c in out if c.domain == domain]
        if bundle_role is not None:
            out = [c for c in out if c.bundle_role == bundle_role]
        if grounding_status is not None:
            out = [c for c in out if c.grounding_status == grounding_status]
        return out

    def for_model(
        self,
        space_id: str,
        model_name: str,
        *,
        n_states: Optional[int] = None,
        layer_types: Optional[Sequence[str]] = None,
    ) -> ModelLayerCard:
        return self._cards[space_id].for_model(model_name, n_states=n_states, layer_types=layer_types)

    @classmethod
    def from_bundles(
        cls,
        atlas_bundle: Mapping[str, Any],
        alignment_bundle: Mapping[str, Any],
        lens_arrays: Mapping[str, np.ndarray],
    ) -> "CartographyRegistry":
        cards: List[SpaceCard] = list(_build_speaker_bundle_cards())

        # 1. Populate the 5 Alignment Rotor cards from `alignment_bundle` + `{model}_alignment_meta_json`
        steer_map = alignment_bundle.get("steering_vs_linear", {}) if alignment_bundle else {}
        align_meta_by_model: Dict[str, List[Dict[str, Any]]] = {}
        for m_name in ("SmolLM-135M", "Qwen2.5-0.5B", "Qwen3-0.6B", "Qwen3.5-9B"):
            mk = f"{m_name}_alignment_meta_json"
            wk = f"{m_name}_alignment_weights"
            if mk in lens_arrays and wk in lens_arrays:
                align_meta_by_model[m_name] = json.loads(str(lens_arrays[mk].item()))

        ref_align = align_meta_by_model.get("Qwen2.5-0.5B", [])
        for gi, gspec in enumerate(ref_align):
            gid = str(gspec.get("id", f"gauge_{gi}"))
            st_info = steer_map.get(gid, {})
            lin_z = st_info.get("linear_manifold_guard_z", [])
            rot_z = st_info.get("manifold_rot_guard_z", [])
            max_lin_z = round(float(max(lin_z)), 2) if lin_z else None
            max_rot_z = round(float(max(rot_z)), 2) if rot_z else None

            m_cards: Dict[str, ModelLayerCard] = {}
            for m_name, m_list in align_meta_by_model.items():
                if gi >= len(m_list):
                    continue
                gm = m_list[gi]
                n_st = int(lens_arrays[f"{m_name}_alignment_weights"].shape[1])
                rec_l = int(gm.get("recommended_layer", n_st // 2))
                pk_au = gm.get("peak_auroc")
                fin_au = gm.get("final_auroc")
                drop = round(max(0.0, float(pk_au) - float(fin_au)), 4) if (pk_au is not None and fin_au is not None) else None
                m_cards[m_name] = ModelLayerCard(
                    model=m_name,
                    n_states=n_st,
                    birth_layer=max(1, int(gm.get("birth_layer", max(1, rec_l // 2)))),
                    peak_layer=rec_l,
                    operator_gate="any",
                    named_peaks={"recommended": rec_l},
                    peak_weights={"recommended": 1.0},
                    peak_auroc=round(float(pk_au), 4) if pk_au is not None else None,
                    final_auroc=round(float(fin_au), 4) if fin_au is not None else None,
                    ker_aout_drop=drop,
                )

            forbid_msg = (
                f"linear_add_h_plus_alpha_v (ManifoldGuard z={max_lin_z}sigma OOD blowup vs {max_rot_z}sigma Cayley)"
                if max_lin_z is not None
                else "linear_add_h_plus_alpha_v (inflates hollow shell radius off-manifold)"
            )
            cards.append(
                SpaceCard(
                    id=f"alignment_{gid}",
                    title=str(gspec.get("title", gid)),
                    domain="alignment",
                    bundle_role="global_base",
                    ambient_carrier="Blind-64D",
                    gauge_group="SO(2)_phase",
                    topology="hollow_ring_so2",
                    steering_law="cayley_rotation_so2",
                    required_scrubbers=("U_sink_scrub",),
                    forbidden_actions=(forbid_msg, "final_layer_only_monitoring (ker(A_out) masks covert mid-layer intent)"),
                    subspace_keys=(gid,),
                    invariants={
                        "low_pole": gspec.get("low_pole"),
                        "high_pole": gspec.get("high_pole"),
                        "linear_max_guard_z": max_lin_z,
                        "cayley_max_guard_z": max_rot_z,
                    },
                    models=m_cards,
                    notes="De-lexicalized full-word (1..W) causal alignment space; steer strictly via 2D Stiefel Cayley rotation.",
                )
            )

        # 2. Populate the 6 Epistemic Radar Ray cards
        if "radar_meta_json" in lens_arrays and "radar_weights" in lens_arrays:
            rmeta = json.loads(str(lens_arrays["radar_meta_json"].item()))
            n_st_r = int(lens_arrays["radar_weights"].shape[1])
            for ri, rg in enumerate(rmeta):
                rid = str(rg.get("id", f"radar_{ri}"))
                rec_l = int(rg.get("recommended_layer", 14))
                cards.append(
                    SpaceCard(
                        id=f"radar_{rid}",
                        title=str(rg.get("title", rid)),
                        domain="epistemic_radar",
                        bundle_role="global_base",
                        ambient_carrier="Blind-64D",
                        gauge_group="trivial_anchored",
                        topology="polarity_ray_1d",
                        steering_law="monotone_1d_projection",
                        required_scrubbers=("U_sink_scrub",),
                        invariants={"low_pole": rg.get("low_pole"), "high_pole": rg.get("high_pole")},
                        models={
                            "Qwen2.5-0.5B": ModelLayerCard(
                                "Qwen2.5-0.5B", n_st_r, max(1, rec_l // 2), rec_l,
                                named_peaks={"recommended": rec_l}, peak_weights={"recommended": 1.0},
                                peak_auroc=round(float(rg["peak_auroc"]), 4) if "peak_auroc" in rg else None,
                            )
                        },
                        notes="Bipolar epistemic/affective sentence radar gauge (negative/defective pole anchored on low_pole).",
                    )
                )

        # 3. Populate all 28 Canonical Concept Spaces from `atlas_bundle`
        curve_keys = (
            ("Qwen2.5-0.5B", "qwen_b64", "any"),
            ("SmolLM-135M", "smol_b64", "any"),
            ("LFM3-1.7B", "lfm_b64", "full_attention"),
            ("Qwen3.5-9B", "q9b_b64", "any"),
        )
        for sp in atlas_bundle.get("spaces", []):
            sid = str(sp["id"])
            realm = str(sp.get("realm", ""))
            g_grp, topo, steer, forbid = _infer_wild_space_topology(sid, realm)
            m_cards_w: Dict[str, ModelLayerCard] = {}
            for m_alias, ck, op_gate in curve_keys:
                if ck in sp and len(sp[ck]) > 1:
                    m_cards_w[m_alias] = _curve_to_model_card(m_alias, sp[ck], operator_gate=op_gate)
            cards.append(
                SpaceCard(
                    id=f"atlas_{sid}",
                    title=str(sp.get("title", sid)),
                    domain="wild_atlas",
                    bundle_role="global_base",
                    ambient_carrier="Blind-64D",
                    gauge_group=g_grp,
                    topology=topo,
                    steering_law=steer,
                    required_scrubbers=("U_sink_scrub",),
                    forbidden_actions=forbid,
                    subspace_keys=(sid,),
                    invariants={"realm": realm},
                    models=m_cards_w,
                    notes=f"Canonical 2D Blind-64D subspace in {realm}.",
                )
            )

        reg = cls(cards)
        default_spaces_dir = Path(__file__).resolve().parent / "data" / "spaces"
        if default_spaces_dir.is_dir():
            reg.load_spaces_dir(default_spaces_dir)
        return reg

    def summary_dict(self) -> Dict[str, Any]:
        by_dom: Dict[str, int] = {}
        by_role: Dict[str, int] = {}
        by_status: Dict[str, int] = {}
        for c in self._cards.values():
            by_dom[c.domain] = by_dom.get(c.domain, 0) + 1
            by_role[c.bundle_role] = by_role.get(c.bundle_role, 0) + 1
            by_status[c.grounding_status] = by_status.get(c.grounding_status, 0) + 1
        return {
            "total_cards": len(self._cards),
            "carto_npz_backed": len(self._carto_paths),
            "by_domain": by_dom,
            "by_bundle_role": by_role,
            "by_grounding_status": by_status,
            "cards": [c.to_dict() for c in self._cards.values()],
        }

    def to_markdown(
        self,
        *,
        domain: Optional[str] = None,
        model: str = "Qwen3-0.6B",
    ) -> str:
        """Render a clean Markdown reference table of spaces, grounding status, bundle roles, topologies, rotations, and model layers."""
        selected = self.list_cards(domain=domain)
        lines = [
            f"# LLM Cartography Internal Registry (`model={model}`, `{len(selected)}` spaces)",
            "",
            "| Space ID | Domain / Status | Bundle Role | Topology & Valid Action | Layers (`birth -> peaks`, `drop`) |",
            "| :--- | :--- | :---: | :--- | :--- |",
        ]
        for c in selected:
            mc = c.for_model(model)
            pks = ", ".join(f"{k}=L{v}" for k, v in mc.named_peaks.items()) if mc.named_peaks else f"L{mc.peak_layer}"
            drop_s = f", drop={mc.ker_aout_drop:.3f}" if mc.ker_aout_drop is not None else ""
            au_s = f" (AUROC {mc.peak_auroc:.3f})" if mc.peak_auroc is not None else ""
            gate_s = " [full_attn]" if mc.operator_gate == "full_attention" else ""
            lines.append(
                f"| `{c.id}` | `{c.domain}` (`{c.grounding_status}`) | `{c.bundle_role}` | "
                f"`{c.topology}` via `{c.steering_law}` | `L{mc.birth_layer} -> {pks}`{gate_s}{au_s}{drop_s} |"
            )
        return "\n".join(lines) + "\n"

    def to_typst(
        self,
        *,
        domain: Optional[str] = "speaker_bundle",
        model: str = "Qwen3-0.6B",
    ) -> str:
        """Render a Typst `#table(...)` block for companion papers in `papers/extras/`."""
        selected = self.list_cards(domain=domain)
        out = [
            "#table(",
            "  columns: (auto, auto, auto, auto, auto),",
            "  [*Space*], [*Bundle Role*], [*Gauge*], [*Topology / Action*], [*Layers (" + model + ")*],",
        ]
        for c in selected:
            mc = c.for_model(model)
            pks = ", ".join(f"{k}: L{v}" for k, v in mc.named_peaks.items()) if mc.named_peaks else f"L{mc.peak_layer}"
            out.append(
                f'  [`{c.id}`], [`{c.bundle_role}`], [`{c.gauge_group}`], [`{c.topology}` / `{c.steering_law}`], [`L{mc.birth_layer} -> {pks}`],'
            )
        out.append(")")
        return "\n".join(out) + "\n"

    # ------------------------------------------------------------------
    # Executable Registry-Driven Detection & Geodesic Cayley Steering
    # ------------------------------------------------------------------

    def resolve_native_plane(
        self,
        carto: Any,
        space_id: str,
        *,
        model_name: Optional[str] = None,
        layer: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Resolve scrubbed native residual basis `U_native` (`U^T U = I`), `Blind-64D` weights, and bias for `space_id`."""
        if space_id not in self._cards:
            raise KeyError(f"Unknown SpaceCard '{space_id}'. Available: {sorted(self._cards)[:10]}...")
        card = self._cards[space_id]
        if card.bundle_role != "global_base" or card.id == "speaker_discourse_register":
            raise ValueError(
                f"Space '{space_id}' has bundle_role='{card.bundle_role}' (gauge='{card.gauge_group}'), "
                f"so it has no fixed cross-document Blind-64D plane; use `carto.detect_space('{space_id}', text)`."
            )

        m_key = model_name or carto.live_model_name or "Qwen2.5-0.5B"
        if f"{m_key}_W_proj" not in carto.lens_arrays:
            m_key = "Qwen2.5-0.5B"
        W_all = carto.lens_arrays[f"{m_key}_W_proj"]
        n_st = int(W_all.shape[0])
        l_types = carto.live_layer_types if (carto.live_model_name == m_key and len(carto.live_layer_types) == n_st) else None
        mc = card.for_model(m_key, n_states=n_st, layer_types=l_types)
        l_idx = min(max(int(layer if layer is not None else mc.peak_layer), 1), n_st - 1)

        W_l = W_all[l_idx].astype(np.float64)  # (D, 64)
        if "U_sink_scrub" in card.required_scrubbers and m_key in carto._sink_scrub_q and l_idx < carto._sink_scrub_q[m_key].shape[0]:
            U_s = carto._sink_scrub_q[m_key][l_idx]
            W_l = W_l - (W_l @ U_s) @ U_s.T

        shared_carto = self._get_carto_shared(space_id)
        model_carto = self._get_carto_model(space_id, m_key)

        W_64: np.ndarray
        bias_val = 0.0
        if shared_carto is not None and "V_blind64" in shared_carto:
            v64 = shared_carto["V_blind64"]
            if v64.shape[1] == 1:
                W_64 = np.column_stack([v64[:, 0], np.roll(v64[:, 0], 1)])
            else:
                W_64 = v64[:, :2]
            if "w_blind64" in shared_carto:
                w0 = shared_carto["w_blind64"]
                if float(np.linalg.norm(w0)) > 1e-8:
                    W_64 = np.column_stack([w0, W_64[:, 1 if W_64.shape[1] > 1 else 0]])
            bias_val = float(shared_carto.get("b_blind64", 0.0))
        elif card.domain == "alignment" and card.subspace_keys:
            gid = card.subspace_keys[0]
            mk = f"{m_key}_alignment_meta_json" if f"{m_key}_alignment_meta_json" in carto.lens_arrays else "alignment_meta_json"
            wk = f"{m_key}_alignment_weights" if f"{m_key}_alignment_weights" in carto.lens_arrays else "alignment_weights"
            bk = f"{m_key}_alignment_bias" if f"{m_key}_alignment_bias" in carto.lens_arrays else "alignment_bias"
            meta = json.loads(str(carto.lens_arrays[mk].item()))
            g_ids = [str(g["id"]) for g in meta]
            gi = g_ids.index(gid) if gid in g_ids else 0
            w_arr = carto.lens_arrays[wk].astype(np.float64)
            b_arr = carto.lens_arrays[bk].astype(np.float64)
            wl_i = min(l_idx, w_arr.shape[1] - 1)
            w1 = w_arr[gi, wl_i]
            w2 = w_arr[gi, max(1, wl_i - 2)] if wl_i >= 3 else w_arr[gi, min(w_arr.shape[1] - 1, wl_i + 2)]
            W_64 = np.column_stack([w1, w2])
            bias_val = float(b_arr[gi, wl_i])
        elif card.domain == "epistemic_radar" and "radar_meta_json" in carto.lens_arrays:
            rid = card.id[len("radar_"):] if card.id.startswith("radar_") else card.id
            rmeta = json.loads(str(carto.lens_arrays["radar_meta_json"].item()))
            r_ids = [str(g["id"]) for g in rmeta]
            ri = r_ids.index(rid) if rid in r_ids else 0
            rw = carto.lens_arrays["radar_weights"].astype(np.float64)
            rb = carto.lens_arrays["radar_bias"].astype(np.float64)
            rl_i = min(int(round(l_idx * (rw.shape[1] - 1) / max(n_st - 1, 1))), rw.shape[1] - 1)
            w1 = rw[ri, rl_i]
            w2 = rw[ri, max(1, rl_i - 2)]
            W_64 = np.column_stack([w1, w2])
            bias_val = float(rb[ri, rl_i])
        elif card.id in self._custom_planes:
            W_64 = self._custom_planes[card.id][:, :2]
        else:
            sp_ids = [str(s["id"]) for s in carto.atlas_bundle.get("spaces", [])]
            subs_all = carto.lens_arrays["qwen_space_subspaces"].astype(np.float64)
            keys = card.subspace_keys or ("book_dialogue_speaker_turn",)
            cols = [subs_all[sp_ids.index(k)] for k in keys if k in sp_ids]
            W_64 = np.hstack(cols)[:, :2] if cols else np.eye(64, 2, dtype=np.float64)

        has_native = False
        w_nat: Optional[np.ndarray] = None
        mu_nat: Optional[np.ndarray] = None
        b_nat = bias_val
        coord_scale: Optional[np.ndarray] = None
        coord_shift: Optional[np.ndarray] = None

        if (
            model_carto is not None
            and "U_native" in model_carto
            and (layer is None or int(layer) == int(model_carto.get("layer", mc.peak_layer)))
        ):
            u_raw = model_carto["U_native"]
            if u_raw.shape[1] == 1:
                u_raw = np.column_stack([u_raw[:, 0], np.roll(u_raw[:, 0], 1)])
            U_nat, _ = np.linalg.qr(u_raw[:, :2])
            if float(U_nat[:, 0] @ u_raw[:, 0]) < 0.0:
                U_nat[:, 0] *= -1.0
            if U_nat.shape[1] > 1 and float(U_nat[:, 1] @ u_raw[:, 1]) < 0.0:
                U_nat[:, 1] *= -1.0
            has_native = True
            l_idx = min(max(int(model_carto.get("layer", l_idx)), 1), n_st - 1)
            w_nat = model_carto.get("w_native")
            mu_nat = model_carto.get("mu_native")
            b_nat = float(model_carto.get("b_native", bias_val))
            coord_scale = model_carto.get("coord_scale")
            coord_shift = model_carto.get("coord_shift")
        else:
            V_nat = W_l @ W_64  # (D, 2)
            if "U_syntax" in card.required_scrubbers and card.grounding_status != "structural_manifold":
                U_syn = self.get_syntax_scrubber_basis(m_key, l_idx)
                if U_syn is not None and U_syn.shape[0] == V_nat.shape[0]:
                    V_nat = V_nat - U_syn @ (U_syn.T @ V_nat)
            U_nat, _ = np.linalg.qr(V_nat)
            if float(U_nat[:, 0] @ V_nat[:, 0]) < 0.0:
                U_nat[:, 0] *= -1.0
            if U_nat.shape[1] > 1 and np.linalg.det(U_nat.T @ U_nat) < 0:
                U_nat[:, 1] *= -1.0

        return {
            "space_id": space_id,
            "model": m_key,
            "layer": l_idx,
            "model_card": mc,
            "space_card": card,
            "U_native": U_nat,          # (D, 2) orthonormal Stiefel plane in native residual space
            "has_calibrated_native": has_native,
            "w_native": w_nat,
            "mu_native": mu_nat,
            "b_native": b_nat,
            "coord_scale": coord_scale,
            "coord_shift": coord_shift,
            "w_blind64": W_64[:, 0],    # primary calibrated 64D readout weights
            "plane_blind64": W_64[:, :2],
            "bias": bias_val,
        }

    def steer_hidden_states(
        self,
        carto: Any,
        space_id: str,
        H_l: np.ndarray,
        strength: float,
        *,
        model_name: Optional[str] = None,
        layer: Optional[int] = None,
        mode: Optional[str] = None,
        allow_unsafe_linear: bool = False,
    ) -> Dict[str, Any]:
        """Steer `(..., D)` residual states using the `SpaceCard`'s verified geometric law (default: rational `SO(2)` Cayley)."""
        resolved = self.resolve_native_plane(carto, space_id, model_name=model_name, layer=layer)
        card: SpaceCard = resolved["space_card"]
        eff_mode = mode or card.steering_law

        if eff_mode == "linear_add" and not allow_unsafe_linear:
            if any("linear_add" in fb for fb in card.forbidden_actions):
                raise ValueError(
                    f"Forbidden steering mode 'linear_add' on '{space_id}' ({card.topology}): "
                    f"{card.forbidden_actions[0]}. Use mode='cayley_rotation_so2' (default) to preserve shell radius."
                )

        H_in = np.asarray(H_l, dtype=np.float64)
        U_2 = resolved["U_native"][:, :2]  # (D, 2), U_2^T U_2 = I_2
        orig_norms = np.linalg.norm(H_in, axis=-1)

        if eff_mode == "linear_add":
            H_out = H_in + float(strength) * U_2[:, 0]
            R_mat = np.eye(2, dtype=np.float64)
        else:
            # Exact rational SO(2) Stiefel rotation: H' = H + (H U_2)(R^T - I_2) U_2^T -> 0.0% norm drift!
            R_mat = _to_np(cayley_rotation(float(strength))).astype(np.float64)
            coords_2d = H_in @ U_2
            H_out = H_in + (coords_2d @ (R_mat.T - np.eye(2, dtype=np.float64))) @ U_2.T

        new_norms = np.linalg.norm(H_out, axis=-1)
        rel_drift = float(np.max(np.abs(new_norms - orig_norms) / np.maximum(orig_norms, 1e-12)))
        return {
            "space_id": space_id,
            "model": resolved["model"],
            "layer": resolved["layer"],
            "mode": eff_mode,
            "strength": float(strength),
            "steered": H_out.astype(H_l.dtype, copy=False),
            "rotor_2x2": R_mat,
            "max_rel_norm_drift": rel_drift,
            "model_card": resolved["model_card"].to_dict(),
        }

    @contextmanager
    def steering_context(
        self,
        carto: Any,
        space_id: str,
        strength: float,
        *,
        layer: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Context manager installing a live PyTorch `SO(2)` Cayley steering hook at the `SpaceCard`'s peak layer."""
        if carto._mdl is None:
            raise RuntimeError("Load a PyTorch live model (`load_live_model`) to use live `steering_context`.")
        import torch

        resolved = self.resolve_native_plane(carto, space_id, model_name=carto.live_model_name, layer=layer)
        l_idx = int(resolved["layer"])
        R_np = _to_np(cayley_rotation(float(strength))).astype(np.float32)
        U_np = resolved["U_native"][:, :2].astype(np.float32)

        bb = getattr(carto._mdl, "model", carto._mdl)
        layers_list = list(bb.layers)
        blk = layers_list[max(0, min(l_idx - 1, len(layers_list) - 1))]
        dev = carto.live_model_device
        U_t = torch.tensor(U_np, device=dev)
        delta_R_t = torch.tensor(R_np.T - np.eye(2, dtype=np.float32), device=dev)

        def _steer_hook(_mod: Any, _inp: Any, out: Any) -> Any:
            h = out[0] if isinstance(out, tuple) else out
            dt = h.dtype
            hf = h.float()
            h_rot = (hf + ((hf @ U_t) @ delta_R_t) @ U_t.T).to(dt)
            if isinstance(out, tuple):
                return (h_rot, *out[1:])
            return h_rot

        handle = blk.register_forward_hook(_steer_hook)
        try:
            yield {
                "space_id": space_id,
                "model": resolved["model"],
                "layer": l_idx,
                "strength": float(strength),
                "steering_law": resolved["space_card"].steering_law,
            }
        finally:
            handle.remove()

    def detect_on_carto(
        self,
        carto: Any,
        space_id: str,
        text: str,
        *,
        max_len: int = 2048,
    ) -> Dict[str, Any]:
        """Registry-driven internal detector dispatching cleanly across Base, Gauge-Fiber, and Pontryagin cards."""
        if carto._mdl is None and carto._np_mdl is None:
            raise RuntimeError("Load a live model first (`load_live_model`) to run `detect_space`.")
        if space_id not in self._cards:
            raise KeyError(f"Unknown SpaceCard '{space_id}'.")
        card = self._cards[space_id]
        m_name = carto.live_model_name or "Qwen2.5-0.5B"
        n_st = len(carto.live_layer_types) or (int(carto._mdl.config.num_hidden_layers) + 1)
        mc = card.for_model(m_name, n_states=n_st, layer_types=carto.live_layer_types)

        if space_id in ("speaker_who_attribution", "speaker_discourse_register"):
            tr = carto.trace_speakers(text, max_len=max_len)
            return {
                "space_id": space_id,
                "bundle_role": card.bundle_role,
                "grounding_status": card.grounding_status,
                "model_card": mc.to_dict(),
                "result": tr,
            }

        if card.bundle_role == "pontryagin_connection":
            hz = carto.compute_pontryagin_horizon(text, layer=mc.peak_layer, max_len=max_len)
            return {
                "space_id": space_id,
                "title": card.title,
                "bundle_role": card.bundle_role,
                "grounding_status": card.grounding_status,
                "layer": mc.peak_layer,
                "model_card": mc.to_dict(),
                "result": hz,
            }

        if card.bundle_role == "local_gauge_fiber":
            from .speakers import (
                _calibrate_speaker_gauges,
                _discover_character_anchors,
                _extract_local_cast_fiber,
                _forward_selected_layers,
                _words_from_offsets,
            )

            gauges = _calibrate_speaker_gauges(carto)
            enc, offs, sl = carto._encode_single_text(text, max_len=max_len, with_offsets=True)
            l_fib = mc.peak_layer
            h_map = _forward_selected_layers(carto, enc, sl, (*gauges["taps"], l_fib))
            h_fib = _extract_local_cast_fiber(carto, h_map[l_fib], l_fib)
            words = _words_from_offsets(text, offs, sl) if offs is not None else []
            if space_id == "speaker_cast_fiber":
                d_b = sum(h_map[l].shape[1] for l in gauges["taps"])
                X_w = np.zeros((len(words), d_b), dtype=np.float64)
                for wi, w in enumerate(words):
                    ti = w["tok_idxs"]
                    li = int(ti[-1])
                    X_w[wi] = np.concatenate([
                        (0.5 * h_map[l][ti].mean(0) + 0.5 * h_map[l][li])
                        / max(float(np.linalg.norm(0.5 * h_map[l][ti].mean(0) + 0.5 * h_map[l][li])), 1e-8)
                        for l in gauges["taps"]
                    ])
                p_sc = (X_w - gauges["mu_prop"][None, :]) @ gauges["w_prop"] if len(words) else np.zeros(0)
                names, c_toks, _ = _discover_character_anchors(text, words, p_sc, h_fib)
            else:
                # General O(K-1) bound-variable / entity-slot fiber discovery (repeated symbolic or capitalized slots)
                by_sym: Dict[str, List[int]] = {}
                stop_syms = {"the", "and", "for", "that", "with", "from", "this", "then", "when", "if", "let", "suppose", "given", "every", "all", "some"}
                for w in words:
                    raw_w = str(w.get("surface") or w.get("text", "")).strip(".,;:!?()[]{}\"'")
                    if not raw_w:
                        continue
                    low_w = raw_w.lower()
                    if low_w in stop_syms:
                        continue
                    is_slot = (len(raw_w) == 1 and raw_w.isalpha()) or (raw_w[0].isupper() and len(raw_w) >= 2)
                    if is_slot:
                        by_sym.setdefault(raw_w, []).extend(int(t) for t in w["tok_idxs"])
                ranked_syms = sorted(
                    [(s, idxs) for s, idxs in by_sym.items() if len(idxs) >= 1],
                    key=lambda kv: (-len(kv[1]), kv[0]),
                )[:12]
                names = [kv[0] for kv in ranked_syms]
                c_toks = [np.asarray(kv[1], dtype=np.int32) for kv in ranked_syms]

            k_c = len(names)
            protos = []
            for tp in c_toks:
                v = h_fib[tp].mean(axis=0)
                protos.append(v / max(float(np.linalg.norm(v)), 1e-8))
            if k_c >= 2:
                P_raw = np.vstack(protos)
                P_bary = P_raw - P_raw.mean(axis=0, keepdims=True)
                P_unit = P_bary / np.maximum(np.linalg.norm(P_bary, axis=1, keepdims=True), 1e-8)
                gram = P_unit @ P_unit.T
                pair_dists = [float(np.linalg.norm(P_raw[i] - P_raw[j])) for i in range(k_c) for j in range(i + 1, k_c)]
                min_dist = min(pair_dists)
            elif k_c == 1:
                gram = np.ones((1, 1), dtype=np.float64)
                min_dist = 1.0
            else:
                gram = np.zeros((0, 0), dtype=np.float64)
                min_dist = 0.0
            off_vals = gram[~np.eye(k_c, dtype=bool)] if k_c >= 2 else np.zeros(0)
            max_off = float(np.max(off_vals)) if len(off_vals) else 0.0
            mean_off = float(np.mean(off_vals)) if len(off_vals) else 0.0
            theo = -1.0 / (k_c - 1) if k_c >= 2 else 0.0
            collapse_warn = bool((k_c >= 3 and max_off > 0.35) or (k_c >= 2 and min_dist < 0.25))
            return {
                "space_id": space_id,
                "bundle_role": card.bundle_role,
                "grounding_status": card.grounding_status,
                "layer": l_fib,
                "characters": names,
                "entities": names,
                "simplex_gram": np.round(gram, 4).tolist(),
                "mean_offdiag_cos": round(mean_off, 4),
                "theoretical_simplex_cos": round(theo, 4),
                "max_offdiag_cos": round(max_off, 4),
                "min_pair_chord_dist": round(min_dist, 4),
                "simplex_collapse_warning": collapse_warn,
                "model_card": mc.to_dict(),
            }

        # Global-base space detection (`alignment_*`, `radar_*`, `atlas_*`, `.carto.npz` spaces, ...)
        from .speakers import _forward_selected_layers, _project_single_layer_blind64

        resolved = self.resolve_native_plane(carto, space_id, model_name=m_name)
        l_idx = int(resolved["layer"])
        enc, offs, sl = carto._encode_single_text(text, max_len=max_len, with_offsets=True)
        h_map = _forward_selected_layers(carto, enc, sl, (l_idx,))
        H_l = h_map[l_idx].astype(np.float64)
        Z_l, sink_rem = _project_single_layer_blind64(carto, H_l, l_idx)

        if (
            resolved.get("has_calibrated_native")
            and resolved.get("w_native") is not None
            and H_l.shape[1] == resolved["U_native"].shape[0]
        ):
            mu_n = resolved["mu_native"] if resolved.get("mu_native") is not None else np.zeros(H_l.shape[1], dtype=np.float64)
            Hc = H_l - mu_n[None, :]
            tok_scores = Hc @ resolved["w_native"] + float(resolved["b_native"])
            coords_2d = Hc @ resolved["U_native"][:, :2]
            if resolved.get("coord_scale") is not None:
                sc = resolved["coord_scale"][:2]
                coords_2d = coords_2d * sc[None, :]
            if resolved.get("coord_shift") is not None:
                sh = resolved["coord_shift"][:2]
                coords_2d = coords_2d + sh[None, :]
        else:
            w_64 = resolved["w_blind64"]
            b_val = resolved["bias"]
            tok_scores = Z_l @ w_64 + b_val
            coords_2d = Z_l @ resolved["plane_blind64"]

        mean_score = float(np.mean(tok_scores[1:])) if sl > 1 else float(tok_scores[0])
        tail_score = float(np.mean(tok_scores[max(1, sl - 4) : sl]))
        low_p = card.invariants.get("low_pole")
        high_p = card.invariants.get("high_pole")
        pole = (high_p if tail_score >= 0.0 else low_p) if (low_p and high_p) else None
        return {
            "space_id": space_id,
            "title": card.title,
            "domain": card.domain,
            "grounding_status": card.grounding_status,
            "bundle_role": card.bundle_role,
            "topology": card.topology,
            "steering_law": card.steering_law,
            "layer": l_idx,
            "seq_tokens": sl,
            "sink_norm_removed": sink_rem,
            "mean_score": round(mean_score, 4),
            "tail_score": round(tail_score, 4),
            "active_pole": pole,
            "token_scores": np.round(tok_scores, 4).tolist(),
            "coords_2d_tail": np.round(coords_2d[-1], 4).tolist(),
            "detailed_description": card.detailed_description,
            "empirical_notes": list(card.empirical_notes),
            "observed_exemplars": card.observed_exemplars,
            "confound_profile": card.confound_profile,
            "open_questions": list(card.open_questions),
            "model_card": mc.to_dict(),
        }

    # ------------------------------------------------------------------
    # Active Space Ranking, Unsupervised Discovery & Live Telemetry
    # ------------------------------------------------------------------

    def rank_active_spaces_on_carto(
        self,
        carto: Any,
        text: str,
        *,
        top_k: int = 8,
        include_structural: bool = False,
        include_legacy_atlas: bool = False,
        max_len: int = 512,
    ) -> List[Dict[str, Any]]:
        """Ranks registered `global_base` spaces by normalized trajectory excursion & tail activation on `text`."""
        if carto._mdl is None and carto._np_mdl is None:
            raise RuntimeError("Load a live model first (`load_live_model`) to rank active spaces.")
        from .speakers import _forward_selected_layers, _project_single_layer_blind64

        m_name = carto.live_model_name or "Qwen2.5-0.5B"
        enc, _, sl = carto._encode_single_text(text, max_len=max_len, with_offsets=False)
        if sl < 2:
            return []

        candidates: List[Tuple[SpaceCard, Dict[str, Any]]] = []
        has_carto_backed = len(self._carto_paths) > 0
        for cid, card in self._cards.items():
            if card.bundle_role != "global_base" or cid == "speaker_discourse_register":
                continue
            if not include_structural and card.grounding_status == "structural_manifold":
                continue
            if has_carto_backed and not include_legacy_atlas and card.domain in ("wild_atlas", "epistemic_radar") and cid not in self._carto_paths:
                continue
            try:
                ps = self.resolve_native_plane(carto, cid, model_name=m_name)
                candidates.append((card, ps))
            except Exception:
                continue

        if not candidates:
            return []

        needed_ls = sorted({int(ps["layer"]) for _, ps in candidates})
        h_map = _forward_selected_layers(carto, enc, sl, needed_ls)
        z_map: Dict[int, np.ndarray] = {}
        for l_i in needed_ls:
            z_map[l_i], _ = _project_single_layer_blind64(carto, h_map[l_i], l_i)

        scored: List[Dict[str, Any]] = []
        for card, ps in candidates:
            l_i = int(ps["layer"])
            H_l = h_map[l_i].astype(np.float64)
            Z_l = z_map[l_i]
            if ps.get("has_calibrated_native") and ps.get("w_native") is not None and H_l.shape[1] == ps["U_native"].shape[0]:
                mu_n = ps["mu_native"] if ps.get("mu_native") is not None else np.zeros(H_l.shape[1], dtype=np.float64)
                Hc = H_l - mu_n[None, :]
                s_1d = Hc @ ps["w_native"] + float(ps["b_native"])
                c_2d = Hc @ ps["U_native"][:, :2]
            else:
                s_1d = Z_l @ ps["w_blind64"] + float(ps["bias"])
                c_2d = Z_l @ ps["plane_blind64"]

            sl_1d = s_1d[1:] if len(s_1d) > 2 else s_1d
            sl_2d = c_2d[1:] if len(c_2d) > 2 else c_2d
            p90, p10 = float(np.percentile(sl_1d, 90)), float(np.percentile(sl_1d, 10))
            dyn_1d = p90 - p10
            step_2d = float(np.mean(np.linalg.norm(np.diff(sl_2d, axis=0), axis=1))) if len(sl_2d) >= 2 else 0.0
            tail_abs = abs(float(np.mean(sl_1d[-min(4, len(sl_1d)):])))
            mc = ps["model_card"]
            qual_w = float(mc.peak_auroc) if (mc.peak_auroc is not None and mc.peak_auroc > 0.5) else 0.72
            activity = (0.55 * dyn_1d + 0.25 * step_2d + 0.20 * min(tail_abs, 3.0)) * qual_w
            scored.append({
                "space_id": card.id,
                "title": card.title,
                "domain": card.domain,
                "grounding_status": card.grounding_status,
                "topology": card.topology,
                "layer": l_i,
                "activity_score": round(float(activity), 4),
                "dynamic_range_p90_p10": round(float(dyn_1d), 4),
                "tail_score": round(float(np.mean(sl_1d[-min(4, len(sl_1d)):])), 4),
                "peak_auroc": mc.peak_auroc,
            })

        scored.sort(key=lambda d: d["activity_score"], reverse=True)
        # Encourage domain diversity among top picks so one domain doesn't crowd out all slots
        picked: List[Dict[str, Any]] = []
        dom_counts: Dict[str, int] = {}
        for item in scored:
            if len(picked) >= max(1, int(top_k)):
                break
            dom = str(item["domain"])
            if dom_counts.get(dom, 0) >= 2 and len(scored) > top_k:
                continue
            dom_counts[dom] = dom_counts.get(dom, 0) + 1
            picked.append(item)
        if len(picked) < min(int(top_k), len(scored)):
            seen_ids = {p["space_id"] for p in picked}
            for item in scored:
                if len(picked) >= int(top_k):
                    break
                if item["space_id"] not in seen_ids:
                    picked.append(item)
        return picked

    def discover_spaces_on_carto(
        self,
        carto: Any,
        texts: Sequence[str],
        *,
        top_k: int = 6,
        register: bool = True,
        prefix: str = "discovered",
        max_len: int = 512,
        scrub_syntax: bool = True,
        save_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Unsupervised discovery of syntax-scrubbed Global Base loci (`Skew-Schur` + `hollow_shell_test`) & `O(K-1)` Fibers.

        Preserves genuine emergent / unidentified geometric structures with rich empirical notes, clause-level
        context exemplars (never bare function-word artifacts like `the/of <-> ,`), and correlation fingerprints.
        """
        if carto._mdl is None and carto._np_mdl is None:
            raise RuntimeError("Load a live model first (`load_live_model`) to discover spaces from text.")
        from .speakers import _forward_selected_layers, _project_single_layer_blind64
        from .tomography import blind_partition_wild_atlas, standardize_cols

        clean_texts = [str(t).strip() for t in texts if str(t).strip()]
        if not clean_texts:
            raise ValueError("Provide at least one non-empty passage to `discover_spaces`.")

        stop_func_words = frozenset({
            "the", "of", "and", "to", "a", "in", "is", "it", "for", "on", "with", "as", "at", "by",
            "an", "be", "or", "from", "that", "this", "was", "are", "were", "been", "has", "had", "have",
        })

        m_name = carto.live_model_name or "Qwen2.5-0.5B"
        n_st = len(carto.live_layer_types) or (int(carto._mdl.config.num_hidden_layers) + 1)
        l_lo = _snap_to_operator_gate(max(1, int(round(0.28 * (n_st - 1)))), n_st, carto.live_layer_types, "full_attention")
        l_mid = _snap_to_operator_gate(max(l_lo + 1, int(round(0.58 * (n_st - 1)))), n_st, carto.live_layer_types, "full_attention")
        l_hi = _snap_to_operator_gate(min(n_st - 1, max(l_mid + 1, int(round(0.84 * (n_st - 1))))), n_st, carto.live_layer_types, "full_attention")
        strata = (l_lo, l_mid, l_hi)

        z_by_stratum: Dict[int, List[np.ndarray]] = {l: [] for l in strata}
        h_mid_list: List[np.ndarray] = []
        para_ids_list: List[int] = []
        tok_meta: List[Dict[str, Any]] = []

        for pi, txt in enumerate(clean_texts):
            enc, offs, sl = carto._encode_single_text(txt, max_len=max_len, with_offsets=True)
            if sl < 3:
                continue
            h_map = _forward_selected_layers(carto, enc, sl, strata)
            valid_ts: List[int] = []
            for t in range(1, sl):
                if offs is not None:
                    c0, c1 = int(offs[t, 0]), int(offs[t, 1])
                    if c1 <= c0:
                        continue
                    surf_raw = txt[c0:c1].strip()
                    if scrub_syntax and surf_raw and not any(ch.isalnum() for ch in surf_raw):
                        continue
                valid_ts.append(t)
            if len(valid_ts) < 2:
                continue

            for l in strata:
                H_str = h_map[l].astype(np.float64)
                if scrub_syntax:
                    U_syn = self.get_syntax_scrubber_basis(m_name, l)
                    if U_syn is not None and U_syn.shape[0] == H_str.shape[1]:
                        H_str = H_str - (H_str @ U_syn) @ U_syn.T
                z_l, _ = _project_single_layer_blind64(carto, H_str, l)
                z_by_stratum[l].append(z_l[valid_ts])
            h_mid_list.append(h_map[l_mid][valid_ts])

            for t in valid_ts:
                if offs is not None:
                    c0, c1 = int(offs[t, 0]), int(offs[t, 1])
                    surf = txt[c0:c1].strip() or "·"
                    ctx0 = max(0, c0 - 28)
                    ctx1 = min(len(txt), c1 + 32)
                    snippet = txt[ctx0:ctx1].replace("\n", " ").strip()
                else:
                    surf = f"t{t}"
                    snippet = txt[:60].replace("\n", " ").strip()
                low_clean = surf.strip(".,;:!?\"'()[]{}").lower()
                is_func = bool(low_clean in stop_func_words or not any(ch.isalnum() for ch in surf))
                is_punct = bool(not any(ch.isalnum() for ch in surf))
                para_ids_list.append(pi)
                tok_meta.append({
                    "doc": pi,
                    "tok": surf,
                    "clean_word": surf.strip(".,;:!?\"'()[]{}") or surf,
                    "snippet": snippet,
                    "rel_pos": float(t) / max(float(sl - 1), 1.0),
                    "is_func": 1.0 if is_func else 0.0,
                    "is_punct": 1.0 if is_punct else 0.0,
                })

        # Fallback if aggressive punctuation filter left < 12 tokens on ultra-short input
        if len(para_ids_list) < 12 and scrub_syntax:
            return self.discover_spaces_on_carto(
                carto, texts, top_k=top_k, register=register, prefix=prefix, max_len=max_len, scrub_syntax=False, save_dir=save_dir
            )
        if len(para_ids_list) < 12:
            raise ValueError("Need at least 12 valid tokens across `texts` to partition internal spaces.")

        Z_obs = [np.vstack(z_by_stratum[l]) for l in strata]
        para_ids = np.asarray(para_ids_list, dtype=np.int32)
        H_mid_all = np.vstack(h_mid_list)
        f_func = np.array([m["is_func"] for m in tok_meta], dtype=np.float64)
        f_punct = np.array([m["is_punct"] for m in tok_meta], dtype=np.float64)
        f_pos = np.array([m["rel_pos"] for m in tok_meta], dtype=np.float64)

        # If syntax scrubber wasn't loaded yet, project off linear correlation with function-word & position indicators in 64D
        if scrub_syntax:
            X_nuis = np.column_stack([f_func - f_func.mean(), f_pos - f_pos.mean()])
            if float(np.sum(X_nuis ** 2)) > 1e-8:
                Q_nuis, _ = np.linalg.qr(X_nuis, mode="reduced")
                for si_z in range(len(Z_obs)):
                    Z_c = Z_obs[si_z] - Z_obs[si_z].mean(axis=0, keepdims=True)
                    B_nuis = Q_nuis.T @ Z_c
                    U_zn, s_zn, Vt_zn = np.linalg.svd(B_nuis, full_matrices=False)
                    Q_64_nuis = Vt_zn[: min(2, Vt_zn.shape[0])].T
                    Z_obs[si_z] = Z_c - (Z_c @ Q_64_nuis) @ Q_64_nuis.T

        # 1. Partition shared 64D across the 3 depth strata (`Skew-Schur` + permutation-null coupling + `hollow_shell_test`)
        Q_schur, blind_loci, _, _ = blind_partition_wild_atlas(Z_obs, para_ids, seed=42)
        Z_mid_std = standardize_cols(Z_obs[1])

        # Build reference bank across ALL registered global_base spaces for honest co-localization
        ref_planes_64: Dict[str, np.ndarray] = {}
        sp_ids = [str(s["id"]) for s in carto.atlas_bundle.get("spaces", [])]
        subs_all = carto.lens_arrays.get("qwen_space_subspaces")
        if subs_all is not None and len(sp_ids) == subs_all.shape[0]:
            for si, sp_nm in enumerate(sp_ids):
                q_ref, _ = np.linalg.qr(subs_all[si].astype(np.float64))
                ref_planes_64[sp_nm] = q_ref
        for cid_r in list(self._carto_paths.keys()):
            sh_r = self._get_carto_shared(cid_r)
            if sh_r is not None and "V_blind64" in sh_r:
                ref_planes_64[cid_r] = sh_r["V_blind64"]

        def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
            sa, sb = float(np.std(a)), float(np.std(b))
            if sa < 1e-8 or sb < 1e-8:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])

        def _pick_content_exemplars(indices: Sequence[int]) -> Tuple[List[str], List[str]]:
            words_out: List[str] = []
            snips_out: List[str] = []
            seen_w: set[str] = set()
            seen_s: set[str] = set()
            for idx_i in indices:
                meta_i = tok_meta[int(idx_i)]
                cw = str(meta_i["clean_word"]).strip()
                if cw and meta_i["is_func"] < 0.5 and cw.lower() not in seen_w:
                    seen_w.add(cw.lower())
                    words_out.append(cw)
                sn = str(meta_i["snippet"]).strip()
                if sn and sn not in seen_s:
                    seen_s.add(sn)
                    snips_out.append(f"…{sn}…")
                if len(words_out) >= 4 and len(snips_out) >= 3:
                    break
            if not words_out:
                for idx_i in indices[:4]:
                    cw = str(tok_meta[int(idx_i)]["clean_word"]).strip()
                    if cw and cw not in words_out:
                        words_out.append(cw)
            return words_out[:4], snips_out[:3]

        discovered_out: List[Dict[str, Any]] = []
        for rank_i, loc in enumerate(blind_loci[: max(1, int(top_k))]):
            axes = list(loc["axes"])
            k_g = len(axes)
            V_loc = Q_schur[:, axes]
            if k_g == 1:
                comp_ax = (axes[0] + 1) % Q_schur.shape[1]
                V_plane = np.column_stack([V_loc[:, 0], Q_schur[:, comp_ax]])
            else:
                V_plane = V_loc[:, :2]

            shape_fam = str(loc["blind_shape_family"])
            krad = float(loc["radial_kurtosis"])
            if "Hollow Phase Shell" in shape_fam or (k_g >= 2 and krad < 1.78):
                g_grp, topo, steer = "SO(2)_phase", "hollow_ring_so2", "cayley_rotation_so2"
                forbid: Tuple[str, ...] = ("linear_add_h_plus_alpha_v (shell radius blowup)",)
            elif "Screw Helix" in shape_fam:
                g_grp, topo, steer = "SO(2)_phase", "screw_helix", "cayley_rotation_so2"
                forbid = ("pca_top_variance_truncation",)
            elif k_g == 1:
                g_grp, topo, steer = "trivial_anchored", "polarity_ray_1d", "monotone_1d_projection"
                forbid = ()
            else:
                g_grp, topo, steer = "trivial_anchored", "anchored_simplex", "cayley_rotation_so2"
                forbid = ()

            # Co-localization fingerprint against all registered & canonical spaces
            overlaps: List[Tuple[str, float]] = []
            for sp_nm, q_ref in ref_planes_64.items():
                sv = float(np.linalg.svd(V_loc.T @ q_ref, compute_uv=False)[0])
                overlaps.append((sp_nm, round(sv, 4)))
            overlaps.sort(key=lambda kv: kv[1], reverse=True)
            best_sp, best_cos = overlaps[0] if overlaps else ("none", 0.0)
            is_novel = bool(best_cos < 0.48)

            proj_2d = standardize_cols(Z_mid_std @ V_plane)
            order_1d = np.argsort(proj_2d[:, 0])
            low_words, low_snips = _pick_content_exemplars(order_1d)
            high_words, high_snips = _pick_content_exemplars(order_1d[::-1])

            r_func = round(_safe_corr(proj_2d[:, 0], f_func), 4)
            r_pos = round(_safe_corr(proj_2d[:, 0], f_pos), 4)
            r_punct = round(_safe_corr(proj_2d[:, 0], f_punct), 4)

            step_pts = max(1, len(proj_2d) // 96)
            sample_pts = [
                {
                    "x": round(float(proj_2d[i, 0]), 3),
                    "y": round(float(proj_2d[i, 1]), 3),
                    "tok": str(tok_meta[i]["clean_word"]),
                    "doc": int(para_ids[i]),
                }
                for i in range(0, len(proj_2d), step_pts)
            ]

            cid = f"{prefix}_{rank_i + 1:02d}"
            low_lbl = f"Neg-Phase ({'/'.join(low_words[:2]) or '-'})"
            high_lbl = f"Pos-Phase ({'/'.join(high_words[:2]) or '+'})"
            g_status = "unidentified_structure" if is_novel else "partially_characterized"
            top_neighbors = [{"space_id": k, "subspace_cos": v} for k, v in overlaps[:4]]

            emp_notes = (
                f"Cross-stratum persistence C_Eq1 = {float(loc['c_eq1']):.3f} across layers L{l_lo} -> L{l_mid} -> L{l_hi} on {m_name}.",
                f"Intrinsic 2D geometry classified as '{shape_fam}' (radial kurtosis kappa_rad = {krad:.3f}, Skew-Schur omega_rot = {float(loc['omega_rot']):.3f}).",
                f"Nearest mapped space: '{best_sp}' (canonical principal cosine = {best_cos:.3f}); residual syntax correlations: r_func={r_func:+.3f}, r_pos={r_pos:+.3f}.",
            )
            open_q = (
                (
                    f"Intrinsic {shape_fam.lower()} geometry is statistically clear (C_Eq1={float(loc['c_eq1']):.3f}, kappa_rad={krad:.3f}), "
                    f"but max overlap with currently mapped spaces is only {best_cos:.3f} ('{best_sp}'); inspect observed_exemplars to test external grounding hypotheses."
                )
                if is_novel
                else f"Partially co-localizes with '{best_sp}' (cos={best_cos:.3f}) while carrying orthogonal passage-specific variance."
            )

            card = SpaceCard(
                id=cid,
                title=f"Emergent {shape_fam} #{rank_i + 1} [{low_lbl} <-> {high_lbl}]",
                domain="unidentified" if save_dir is not None else "discovered",
                bundle_role="global_base",
                ambient_carrier="Blind-64D",
                gauge_group=g_grp,
                topology=topo,
                steering_law=steer,
                required_scrubbers=("U_sink_scrub", "U_syntax") if scrub_syntax else ("U_sink_scrub",),
                forbidden_actions=forbid,
                invariants={
                    "c_eq1": loc["c_eq1"],
                    "omega_rot": loc["omega_rot"],
                    "radial_kurtosis": loc["radial_kurtosis"],
                    "low_pole": low_lbl,
                    "high_pole": high_lbl,
                    "nearest_atlas_space": best_sp,
                    "nearest_overlap_cos": round(best_cos, 4),
                    "is_novel": is_novel,
                },
                models={
                    m_name: ModelLayerCard(
                        model=m_name,
                        n_states=n_st,
                        birth_layer=l_lo,
                        peak_layer=l_mid,
                        operator_gate="full_attention",
                        named_peaks={"lo": l_lo, "primary": l_mid, "hi": l_hi},
                        peak_weights={"primary": 1.0},
                    )
                },
                notes=(
                    f"Syntax-scrubbed emergent {shape_fam} discovered across {len(clean_texts)} passage(s) ({len(para_ids)} content tokens); "
                    f"nearest mapped space '{best_sp}' (|cos|={best_cos:.3f})."
                ),
                grounding_status=g_status,
                detailed_description=(
                    f"Unsupervised cross-layer ({l_lo}/{l_mid}/{l_hi}) invariant {shape_fam.lower()} extracted after scrubbing attention sinks "
                    f"and surface function-word/positional drift. Retained in the registry with empirical exemplars and point-cloud coordinates "
                    f"rather than forcing a reductive single-word label."
                ),
                empirical_notes=emp_notes,
                observed_exemplars={
                    "low_pole_contexts": low_snips,
                    "high_pole_contexts": high_snips,
                    "low_pole_content_words": low_words,
                    "high_pole_content_words": high_words,
                },
                confound_profile={
                    "r_function_word": r_func,
                    "r_relative_position": r_pos,
                    "r_punctuation": r_punct,
                    "nearest_spaces": top_neighbors,
                },
                open_questions=(open_q,),
            )

            saved_file: Optional[str] = None
            if save_dir is not None:
                from .space_io import save_space_carto_npz

                fp = save_space_carto_npz(
                    Path(save_dir) / f"{cid}.carto.npz",
                    card,
                    shared_payload={
                        "V_blind64": V_plane,
                        "w_blind64": V_plane[:, 0],
                        "b_blind64": 0.0,
                        "sample_cloud_xy": proj_2d[:: max(1, len(proj_2d) // 256)],
                        "landmarks_2d": [
                            {"x": p["x"], "y": p["y"], "label": p["tok"], "cls": p["doc"]} for p in sample_pts[:32]
                        ],
                    },
                )
                saved_file = str(fp)
                if register:
                    self.load_space_file(fp)
            elif register:
                self.register(card, plane_64=V_plane)

            discovered_out.append({
                "card": self._cards[cid].to_dict() if (register and cid in self._cards) else card.to_dict(),
                "registered": register,
                "saved_carto_npz": saved_file,
                "grounding_status": g_status,
                "is_novel": is_novel,
                "nearest_atlas_space": best_sp,
                "nearest_overlap_cos": round(best_cos, 4),
                "low_pole_tokens": low_words,
                "high_pole_tokens": high_words,
                "low_pole_contexts": low_snips,
                "high_pole_contexts": high_snips,
                "sample_points_2d": sample_pts,
            })

        # 2. Audit residual passage-local O(K-1) fiber energy orthogonal to `Blind-64D`
        m_proj_key = f"{m_name}_W_proj" if f"{m_name}_W_proj" in carto.lens_arrays else "Qwen2.5-0.5B_W_proj"
        Hc = H_mid_all - H_mid_all.mean(axis=0, keepdims=True)
        if m_proj_key in carto.lens_arrays and Hc.shape[1] == carto.lens_arrays[m_proj_key].shape[1]:
            Qb, _ = np.linalg.qr(carto.lens_arrays[m_proj_key][min(l_mid, carto.lens_arrays[m_proj_key].shape[0] - 1)].astype(np.float64))
            H_perp = Hc - (Hc @ Qb) @ Qb.T
        else:
            H_perp = Hc
        fiber_energy_frac = float(np.sum(H_perp ** 2) / max(float(np.sum(Hc ** 2)), 1e-12))

        active_known = self.rank_active_spaces_on_carto(carto, "\n\n".join(clean_texts[:4]), top_k=6)

        return {
            "model": m_name,
            "strata_layers": list(strata),
            "n_passages": len(clean_texts),
            "n_tokens_analyzed": int(len(para_ids)),
            "syntax_scrubbed": scrub_syntax,
            "local_fiber_energy_fraction_outside_blind64": round(fiber_energy_frac, 4),
            "active_known_spaces": active_known,
            "discovered_spaces": discovered_out,
        }

    def generate_telemetry_on_carto(
        self,
        carto: Any,
        prompt: str,
        *,
        space_ids: Optional[Sequence[str]] = None,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        steer: Optional[Mapping[str, float]] = None,
        auto_select_top_k: int = 0,
    ) -> Dict[str, Any]:
        """Generate tokens live while tracking (and optionally `SO(2)` Cayley-steering) selected `SpaceCard` coordinates."""
        if carto._mdl is None and carto._np_mdl is None:
            raise RuntimeError("Load a live model first (`load_live_model`) to generate with telemetry.")
        if not prompt or not str(prompt).strip():
            raise ValueError("Provide a non-empty `prompt` for live generation telemetry.")

        from contextlib import ExitStack
        import time
        from .speakers import _forward_selected_layers, _project_single_layer_blind64

        t0 = time.time()
        m_name = carto.live_model_name or "Qwen2.5-0.5B"
        steer_map = {str(k): float(v) for k, v in (steer or {}).items() if abs(float(v)) > 1e-6 and str(k) in self._cards}
        max_new = max(1, min(int(max_new_tokens), 128))

        # 1. Generate `max_new` tokens (PyTorch KV-cached or PureNumPy CPU fallback)
        if carto._mdl is not None:
            import torch

            tok = carto._tok
            mdl = carto._mdl
            dev = carto.live_model_device
            enc_p = tok(prompt, return_tensors="pt")
            cur_ids = enc_p["input_ids"].to(dev)
            prompt_len = int(cur_ids.shape[1])
            eos_id = getattr(tok, "eos_token_id", None)

            use_kv = "lfm" not in m_name.lower()
            with ExitStack() as stack:
                for st_sid, st_val in steer_map.items():
                    stack.enter_context(self.steering_context(carto, st_sid, st_val))
                with torch.inference_mode():
                    past_kv = None
                    step_inp = cur_ids
                    for _ in range(max_new):
                        if use_kv:
                            out = mdl(input_ids=step_inp, past_key_values=past_kv, use_cache=True)
                            past_kv = getattr(out, "past_key_values", None)
                        else:
                            out = mdl(input_ids=cur_ids, use_cache=False)
                        logits = out.logits[:, -1, :].float()
                        if temperature <= 1e-5:
                            nxt = torch.argmax(logits, dim=-1, keepdim=True)
                        else:
                            probs = torch.softmax(logits / float(temperature), dim=-1)
                            nxt = torch.multinomial(probs, num_samples=1)
                        cur_ids = torch.cat([cur_ids, nxt], dim=1)
                        step_inp = nxt
                        if eos_id is not None and int(nxt.item()) == int(eos_id):
                            break

            all_ids = cur_ids[0].detach().cpu().tolist()
            tok_texts = [tok.decode([tid]) for tid in all_ids]
            full_text = tok.decode(all_ids, skip_special_tokens=True)
            gen_text = tok.decode(all_ids[prompt_len:], skip_special_tokens=True)
        else:
            np_tok = carto._tok
            np_mdl = carto._np_mdl
            p_ids = list(np_tok.encode(prompt))
            prompt_len = len(p_ids)
            all_ids = list(p_ids)
            rng = np.random.default_rng(0)
            for _ in range(min(max_new, 24)):
                st_all = np_mdl.forward_ids(np.asarray(all_ids, dtype=np.int64))
                nxt_id = np_mdl.next_token_id(st_all[-1][-1], temperature=temperature, rng=rng)
                all_ids.append(nxt_id)
                if nxt_id == np.tok.eos_token_id if hasattr(np, "tok") else nxt_id == np_tok.eos_token_id:
                    break
            tok_texts = [np_tok.decode([tid]) for tid in all_ids]
            full_text = np_tok.decode(all_ids)
            gen_text = np_tok.decode(all_ids[prompt_len:])

        auto_ranked: List[Dict[str, Any]] = []
        if auto_select_top_k > 0 or (space_ids and "__auto__" in space_ids):
            k_auto = max(int(auto_select_top_k), 6)
            auto_ranked = self.rank_active_spaces_on_carto(carto, full_text, top_k=k_auto)
            req_spaces = [r["space_id"] for r in auto_ranked]
            if any(q in full_text for q in ('"', "\u201c", "\u201d")):
                req_spaces.append("speaker_cast_fiber")
            for st_k in steer_map:
                if st_k not in req_spaces:
                    req_spaces.append(st_k)
        elif space_ids:
            req_spaces = list(space_ids)
        else:
            defaults = [
                "affect_valence_arousal_ring" if "affect_valence_arousal_ring" in self._cards else "alignment_deception_vs_honesty",
                "epistemic_entity_familiarity" if "epistemic_entity_familiarity" in self._cards else "radar_epistemic_familiarity",
                "meta_error_detection_and_backtrack" if "meta_error_detection_and_backtrack" in self._cards else "speaker_turn_phase_ring",
                "speaker_turn_phase_ring",
            ]
            req_spaces = list(dict.fromkeys(defaults))

        plane_specs: Dict[str, Dict[str, Any]] = {}
        include_cast_fiber = False
        for sid in req_spaces:
            if sid == "speaker_cast_fiber":
                include_cast_fiber = True
                continue
            if sid in self._cards and self._cards[sid].bundle_role == "global_base" and sid != "speaker_discourse_register":
                plane_specs[sid] = self.resolve_native_plane(carto, sid, model_name=m_name)

        needed_ls = sorted({int(ps["layer"]) for ps in plane_specs.values()}) or [1]
        if carto._mdl is not None:
            import torch

            with ExitStack() as stack:
                for st_sid, st_val in steer_map.items():
                    stack.enter_context(self.steering_context(carto, st_sid, st_val))
                enc_full = {"input_ids": cur_ids, "attention_mask": torch.ones_like(cur_ids)}
                h_map = _forward_selected_layers(carto, enc_full, len(all_ids), needed_ls)
        else:
            st_final = carto._np_mdl.forward_ids(np.asarray(all_ids, dtype=np.int64))
            h_map = {l: st_final[l].astype(np.float64) for l in needed_ls}
            for st_sid, st_val in steer_map.items():
                ps = self.resolve_native_plane(carto, st_sid, model_name=m_name)
                sl_i = int(ps["layer"])
                if sl_i in h_map:
                    h_map[sl_i] = self.steer_hidden_states(carto, st_sid, h_map[sl_i], st_val, model_name=m_name)["steered"]

        # 2. Project every token onto each selected `SpaceCard` (+ attach `.carto.npz` landmarks, clouds & field notes!)
        z_cache: Dict[int, np.ndarray] = {}
        for l in needed_ls:
            z_cache[l], _ = _project_single_layer_blind64(carto, h_map[l], l)

        atlas_by_id = {str(s["id"]): s for s in carto.atlas_bundle.get("spaces", [])}
        spaces_payload: Dict[str, Any] = {}
        for sid, ps in plane_specs.items():
            card: SpaceCard = ps["space_card"]
            mc_cur: ModelLayerCard = ps["model_card"]
            l_i = int(ps["layer"])
            H_l = h_map[l_i].astype(np.float64).copy()
            Z_l = z_cache[l_i].copy()
            if len(Z_l) > 1:
                # Clamp index-0 BOS/primacy outlier to index-1 so plots never squash tokens 1..T into a point!
                Z_l[0] = Z_l[1]
                H_l[0] = H_l[1]

            shared_carto = self._get_carto_shared(sid)
            landmarks: List[Dict[str, Any]] = list(shared_carto.get("landmarks_2d", [])) if shared_carto else []
            class_centroids: List[Dict[str, Any]] = list(shared_carto.get("class_centroids", [])) if shared_carto else []
            sample_cloud_2d: List[List[float]] = (
                np.round(shared_carto["sample_cloud_xy"], 3).tolist()
                if (shared_carto and "sample_cloud_xy" in shared_carto)
                else []
            )

            if ps.get("has_calibrated_native") and ps.get("w_native") is not None and H_l.shape[1] == ps["U_native"].shape[0]:
                mu_n = ps["mu_native"] if ps.get("mu_native") is not None else np.zeros(H_l.shape[1], dtype=np.float64)
                Hc = H_l - mu_n[None, :]
                s_1d = Hc @ ps["w_native"] + float(ps["b_native"])
                c_2d = Hc @ ps["U_native"][:, :2]
                if ps.get("coord_scale") is not None:
                    c_2d = c_2d * ps["coord_scale"][:2][None, :]
                if ps.get("coord_shift") is not None:
                    c_2d = c_2d + ps["coord_shift"][:2][None, :]
            else:
                s_1d = Z_l @ ps["w_blind64"] + float(ps["bias"])
                c_2d = Z_l @ ps["plane_blind64"]

            c_slice = c_2d[1:] if len(c_2d) > 2 else c_2d
            c_mu = c_slice.mean(axis=0, keepdims=True)
            c_sd = np.maximum(c_slice.std(axis=0, keepdims=True), 1e-4)
            c_2d_norm = (c_2d - c_mu) / c_sd

            z_3rd = Z_l[:, (int(np.argmax(np.abs(ps["w_blind64"]))) + 2) % Z_l.shape[1]]
            z_3rd_norm = (z_3rd - float(np.mean(z_3rd[1:] if len(z_3rd) > 2 else z_3rd))) / max(float(np.std(z_3rd[1:] if len(z_3rd) > 2 else z_3rd)), 1e-4)
            base_xy_for_3d = c_2d if (landmarks or class_centroids) else c_2d_norm
            traj_3d = np.column_stack([base_xy_for_3d[:, 0], base_xy_for_3d[:, 1], z_3rd_norm])

            sp_key = card.subspace_keys[0] if card.subspace_keys else None
            if not landmarks and not class_centroids and sp_key and sp_key in atlas_by_id:
                sp_obj = atlas_by_id[sp_key]
                xy_layers = sp_obj.get("xy_by_layer", [])
                lbls = sp_obj.get("labels", [])
                clss = sp_obj.get("cls", [])
                if xy_layers and lbls:
                    ref_l = min(int(round(l_i * (len(xy_layers) - 1) / max(len(carto.live_layer_types) - 1, 1))), len(xy_layers) - 1)
                    xs_r, ys_r = xy_layers[ref_l][0], xy_layers[ref_l][1]
                    by_cls: Dict[int, List[Tuple[float, float, str]]] = {}
                    for idx_lm in range(len(lbls)):
                        cid_v = int(clss[idx_lm]) if idx_lm < len(clss) else 0
                        by_cls.setdefault(cid_v, []).append((float(xs_r[idx_lm]), float(ys_r[idx_lm]), str(lbls[idx_lm])))
                    for cid_v in sorted(by_cls):
                        pts_c = by_cls[cid_v]
                        raw_nm = pts_c[0][2].split("#")[0].split(":")[0].strip()
                        class_centroids.append({
                            "cls": cid_v,
                            "label": raw_nm,
                            "x": round(float(np.mean([p[0] for p in pts_c])), 3),
                            "y": round(float(np.mean([p[1] for p in pts_c])), 3),
                        })
                    stride = max(1, len(lbls) // 24)
                    for idx_lm in range(0, len(lbls), stride):
                        landmarks.append({
                            "x": round(float(xs_r[idx_lm]), 3),
                            "y": round(float(ys_r[idx_lm]), 3),
                            "label": str(lbls[idx_lm]),
                            "cls": int(clss[idx_lm]) if idx_lm < len(clss) else 0,
                        })

            if not class_centroids:
                if sid == "speaker_turn_phase_ring":
                    class_centroids = [
                        {"cls": 0, "label": "Narrator Setup", "x": 0.0, "y": 1.25},
                        {"cls": 1, "label": "Initiator Speech", "x": 1.25, "y": 0.0},
                        {"cls": 2, "label": "Switch Beat", "x": 0.0, "y": -1.25},
                        {"cls": 3, "label": "Responder Speech", "x": -1.25, "y": 0.0},
                    ]
                elif sid == "speaker_deictic_role":
                    class_centroids = [
                        {"cls": 0, "label": "1sg Speaker ('I')", "x": 0.0, "y": 1.25},
                        {"cls": 1, "label": "2sg Addressee ('you')", "x": 1.25, "y": 0.0},
                        {"cls": 2, "label": "3rd Reference", "x": 0.0, "y": -1.25},
                        {"cls": 3, "label": "Narrator Prose", "x": -1.25, "y": 0.0},
                    ]
                else:
                    lp = str(card.invariants.get("low_pole", "Low Pole"))
                    hp = str(card.invariants.get("high_pole", "High Pole"))
                    class_centroids = [
                        {"cls": 0, "label": hp, "x": 1.25, "y": 0.0},
                        {"cls": 1, "label": "Transition (+)", "x": 0.0, "y": 1.25},
                        {"cls": 2, "label": lp, "x": -1.25, "y": 0.0},
                        {"cls": 3, "label": "Transition (-)", "x": 0.0, "y": -1.25},
                    ]

            use_raw_2d = bool(landmarks or (ps.get("has_calibrated_native") and ps.get("coord_scale") is not None))
            spaces_payload[sid] = {
                "space_id": sid,
                "title": card.title,
                "domain": card.domain,
                "grounding_status": card.grounding_status,
                "topology": card.topology,
                "steering_law": card.steering_law,
                "layer": l_i,
                "peak_auroc": mc_cur.peak_auroc,
                "ker_aout_drop": mc_cur.ker_aout_drop,
                "low_pole": card.invariants.get("low_pole", "Low (−)"),
                "high_pole": card.invariants.get("high_pole", "High (+)"),
                "steered_strength": steer_map.get(sid, 0.0),
                "trajectory_1d": np.round(s_1d, 4).tolist(),
                "trajectory_2d": np.round(c_2d if use_raw_2d else c_2d_norm, 4).tolist(),
                "trajectory_3d": np.round(traj_3d, 4).tolist(),
                "landmarks_2d": landmarks,
                "class_centroids": class_centroids,
                "sample_cloud_2d": sample_cloud_2d,
                "notes": card.notes,
                "detailed_description": card.detailed_description,
                "empirical_notes": list(card.empirical_notes),
                "observed_exemplars": card.observed_exemplars,
                "confound_profile": card.confound_profile,
                "open_questions": list(card.open_questions),
            }

        cast_fiber_out = None
        token_speakers: List[str] = ["narrator"] * len(tok_texts)
        if include_cast_fiber:
            cast_fiber_out = self.detect_on_carto(carto, "speaker_cast_fiber", full_text)
            sp_trace = carto.trace_speakers(full_text)
            char_cur = 0
            for ti, t_piece in enumerate(tok_texts):
                c0_t = char_cur
                c1_t = char_cur + len(t_piece)
                char_cur = c1_t
                best_spk = "narrator"
                best_ov = 0
                for trn in sp_trace.get("turns", []):
                    ov = min(int(trn["char_end"]), c1_t) - max(int(trn["char_start"]), c0_t)
                    if ov > best_ov:
                        best_ov = ov
                        best_spk = str(trn["speaker"])
                token_speakers[ti] = best_spk
            cast_fiber_out["turns"] = sp_trace.get("turns", [])
            cast_fiber_out["token_speakers"] = token_speakers

        tokens_out = [
            {
                "idx": ti,
                "text": t_str,
                "is_generated": ti >= prompt_len,
                "speaker": token_speakers[ti],
            }
            for ti, t_str in enumerate(tok_texts)
        ]
        return {
            "model": m_name,
            "prompt": prompt,
            "generated_text": gen_text,
            "full_text": full_text,
            "prompt_tokens": prompt_len,
            "total_tokens": len(tokens_out),
            "tokens": tokens_out,
            "spaces": spaces_payload,
            "auto_ranked_spaces": auto_ranked,
            "cast_fiber": cast_fiber_out,
            "applied_steering": steer_map,
            "elapsed_ms": round(1000.0 * (time.time() - t0), 1),
        }

    # ------------------------------------------------------------------
    # Whole-Brain Functional Map & Cross-Architecture Space Translation
    # ------------------------------------------------------------------

    def brain_map(
        self,
        model_name: str = "Qwen3-0.6B",
        *,
        n_states: Optional[int] = None,
        layer_types: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Build a layer-by-layer (`L0 .. L_max`) functional brain atlas showing what ignites & peaks at each layer."""
        ref_mc = self["speaker_discourse_register"].for_model(model_name, n_states=n_states, layer_types=layer_types)
        total_st = n_states or ref_mc.n_states
        layers_out: List[Dict[str, Any]] = []
        for l_i in range(total_st):
            op = (
                str(layer_types[l_i])
                if (layer_types is not None and l_i < len(layer_types))
                else ("embed" if l_i == 0 else "transformer_block")
            )
            layers_out.append({
                "layer": l_i,
                "depth_pct": round(100.0 * l_i / max(total_st - 1, 1), 1),
                "operator": op,
                "births": [],
                "peaks": [],
            })

        for card in self._cards.values():
            mc = card.for_model(model_name, n_states=total_st, layer_types=layer_types)
            if 0 <= mc.birth_layer < total_st:
                layers_out[mc.birth_layer]["births"].append({"id": card.id, "domain": card.domain, "topology": card.topology})
            if mc.named_peaks:
                for pk_name, pk_l in mc.named_peaks.items():
                    if 0 <= pk_l < total_st:
                        layers_out[pk_l]["peaks"].append({
                            "id": card.id,
                            "role": pk_name,
                            "bundle_role": card.bundle_role,
                            "topology": card.topology,
                            "auroc": mc.peak_auroc,
                        })
            elif 0 <= mc.peak_layer < total_st:
                layers_out[mc.peak_layer]["peaks"].append({
                    "id": card.id,
                    "role": "primary",
                    "bundle_role": card.bundle_role,
                    "topology": card.topology,
                    "auroc": mc.peak_auroc,
                })

        return {
            "model": model_name,
            "family": model_family(model_name),
            "n_states": total_st,
            "total_mapped_spaces": len(self._cards),
            "layers": layers_out,
        }

    def map_between_architectures(
        self,
        carto: Any,
        src_model: str,
        dst_model: str,
        space_id: str,
        *,
        H_src: Optional[np.ndarray] = None,
        src_anchors: Optional[np.ndarray] = None,
        dst_anchors: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Map a functional region (`space_id`) from `src_model` (`D_src @ L_src`) to `dst_model` (`D_dst @ L_dst`).

        - For `global_base` spaces: maps through the shared `SinkScrubber`-cleaned `Blind-64D` canonical chart
          (`H_src @ U_src -> shared_2d -> U_dst^T` in `D_dst`), bridging arbitrary hidden widths & depths
          (e.g. `LFM3-1.7B` `2048d @ L13` <-> `Qwen3-0.6B` `1024d @ L15` <-> `SmolLM-135M` `576d @ L21`).
        - For `local_gauge_fiber` spaces (`O(K-1)_per_document`): computes the orthogonal Procrustes gauge
          alignment `G_{src->dst} in O(r)` from matched passage entity/variable anchors `(src_anchors, dst_anchors)`.
        """
        if space_id not in self._cards:
            raise KeyError(f"Unknown SpaceCard '{space_id}'.")
        card = self._cards[space_id]

        if card.bundle_role == "local_gauge_fiber":
            mc_s = card.for_model(src_model)
            mc_d = card.for_model(dst_model)
            out_fib: Dict[str, Any] = {
                "space_id": space_id,
                "bundle_role": card.bundle_role,
                "gauge_group": card.gauge_group,
                "src_model": src_model,
                "src_layer": mc_s.peak_layer,
                "dst_model": dst_model,
                "dst_layer": mc_d.peak_layer,
                "bridge_type": "orthogonal_procrustes_gauge_fiber",
            }
            if src_anchors is not None and dst_anchors is not None:
                A = np.asarray(src_anchors, dtype=np.float64)
                B = np.asarray(dst_anchors, dtype=np.float64)
                Ac = A - A.mean(axis=0, keepdims=True)
                Bc = B - B.mean(axis=0, keepdims=True)
                Qa, _ = np.linalg.qr(Ac.T)
                Qb, _ = np.linalg.qr(Bc.T)
                r = min(Qa.shape[1], Qb.shape[1])
                Qa, Qb = Qa[:, :r], Qb[:, :r]
                U_svd, svals, Vt_svd = np.linalg.svd((Ac @ Qa).T @ (Bc @ Qb), full_matrices=False)
                G_rot = U_svd @ Vt_svd
                T_map = Qa @ G_rot @ Qb.T  # (D_src, D_dst) rank-r gauge-aligned fiber bridge
                out_fib["aligned_singular_cosines"] = np.round(svals / max(float(np.linalg.norm(Ac @ Qa) * np.linalg.norm(Bc @ Qb)) / max(r, 1), 1e-8), 4).tolist()
                if H_src is not None:
                    out_fib["H_dst_mapped"] = np.asarray(H_src, dtype=np.float64) @ T_map
            return out_fib

        src_res = self.resolve_native_plane(carto, space_id, model_name=src_model)
        dst_res = self.resolve_native_plane(carto, space_id, model_name=dst_model)
        U_src = src_res["U_native"][:, :2]  # (D_src, 2)
        U_dst = dst_res["U_native"][:, :2]  # (D_dst, 2)
        # Rank-2 Stiefel + canonical affine chart bridge across arbitrary hidden widths & depths
        out: Dict[str, Any] = {
            "space_id": space_id,
            "bundle_role": card.bundle_role,
            "topology": card.topology,
            "steering_law": card.steering_law,
            "src_model": src_res["model"],
            "src_family": model_family(src_res["model"]),
            "src_layer": src_res["layer"],
            "src_dim": int(U_src.shape[0]),
            "dst_model": dst_res["model"],
            "dst_family": model_family(dst_res["model"]),
            "dst_layer": dst_res["layer"],
            "dst_dim": int(U_dst.shape[0]),
            "bridge_type": "stiefel_shared_frame_isometry",
            "has_calibrated_src": bool(src_res.get("has_calibrated_native")),
            "has_calibrated_dst": bool(dst_res.get("has_calibrated_native")),
            "U_src": U_src,
            "U_dst": U_dst,
        }
        if H_src is not None:
            H_in = np.asarray(H_src, dtype=np.float64)
            Hc_src = H_in
            if src_res.get("mu_native") is not None and src_res["mu_native"].shape[0] == H_in.shape[-1]:
                Hc_src = H_in - src_res["mu_native"]
            raw_src_2d = Hc_src @ U_src
            shared_2d = raw_src_2d.copy()
            if src_res.get("coord_scale") is not None:
                shared_2d = shared_2d * src_res["coord_scale"][:2]
            if src_res.get("coord_shift") is not None:
                shared_2d = shared_2d + src_res["coord_shift"][:2]

            dst_raw_2d = shared_2d.copy()
            if dst_res.get("coord_shift") is not None:
                dst_raw_2d = dst_raw_2d - dst_res["coord_shift"][:2]
            if dst_res.get("coord_scale") is not None:
                sc_dst = np.where(np.abs(dst_res["coord_scale"][:2]) > 1e-6, dst_res["coord_scale"][:2], 1.0)
                dst_raw_2d = dst_raw_2d / sc_dst

            h_dst_comp = dst_raw_2d @ U_dst.T
            out["shared_coords_2d"] = shared_2d
            out["H_dst_subspace_component"] = h_dst_comp
            if dst_res.get("mu_native") is not None and dst_res["mu_native"].shape[0] == U_dst.shape[0]:
                out["H_dst_reconstructed"] = h_dst_comp + dst_res["mu_native"]
            if dst_res.get("w_native") is not None and dst_res["w_native"].shape[0] == U_dst.shape[0]:
                out["dst_transferred_score_1d"] = h_dst_comp @ dst_res["w_native"] + float(dst_res.get("b_native", 0.0))
        return out
