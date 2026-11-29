"""Domain-blind `O(1)`-KV Pointer-Hop & 3-Band Epistemic Execution Engines (`unbundle.engines`).

Zero task-specific prompts, regexes, or structural domain assumptions live here:
  1. **`ThreeBandCorpusEngine` (`ProvenanceStore` + `ProvenanceAdapter` + `ThreeBandGate`):**
     Executes 2-stage lazy retrieval (`retrieve_seeds` -> `retrieve_bridge_expansion` across directed/undirected
     anchors) with `Band 1` direct commit, `Band 2` orthogonal `+u_explore` synthesis, and `Band 3` deterministic
     abstention — returning verifiable `Citation` receipts (`SpanRef` + `unit_digest`) for every consulted unit.
  2. **`PointerHopEngine` (`ProvenanceStore` + `PointerTaskAdapter` + `HorizonGate`):**
     Executes iterative `O(1)`-KV pointer updates (`q_0 -> q_1 -> ... -> q_T`) with dead-end backtracking and optional
     external record lookup, emitting per-hop `Citation` provenance receipts along the resolved chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Set, Tuple, runtime_checkable

import numpy as np

from .gates import EpistemicRoute, HorizonGate, ThreeBandGate
from .store import (
    Citation,
    DelimitedBlockAdapter,
    ProvenanceAdapter,
    ProvenanceStore,
    ProvenanceUnit,
    SpanRef,
    content_digest,
)


def _make_cal_unit(uid: int, sid: str, scope: str, hdr: str, text: str, anchors: Tuple[str, ...]) -> ProvenanceUnit:
    dig = content_digest(text)
    return ProvenanceUnit(
        unit_id=uid,
        source_id=sid,
        scope=scope,
        header=hdr,
        text=text,
        unit_digest=dig,
        span=SpanRef(
            source_id=sid,
            source_digest=dig,
            start_offset=0,
            end_offset=len(text),
            start_line=1,
            end_line=text.count("\n") + 1,
        ),
        weight=max(1, len(text.split())),
        anchors=anchors,
    )


@dataclass(frozen=True)
class CalibrationExample:
    """Domain-blind 3-band calibration example (`kind` in `{'direct', 'multihop', 'unstated'}`)."""

    kind: str
    units: Tuple[ProvenanceUnit, ...]
    query: str


def _build_default_calibration_suite() -> Tuple[CalibrationExample, ...]:
    """30 zero-leak, length-matched multi-passage calibration examples (10 direct, 10 multihop, 10 near-miss traps).

    Every example packs 5 multi-sentence passages (~250–350 words) with plausible distractors so hidden-state
    geometry matches real Stage-1/Stage-2 retrieval windows. Unstated examples are true near-misses:
      - 6 dropped-hop traps (Hop-1 + distractors present, Hop-2 omitted)
      - 4 near-miss attribute traps (entity & event present, queried attribute unstated).
    """
    d1 = _make_cal_unit(90, "cal_dist_a", "cal_dist_a:0", "Harbor Almanac", "Every November the municipal ferry schedule switches to winter timings along the eastern pier, reducing evening crossings from six trips to three after high tide.", ("November",))
    d2 = _make_cal_unit(91, "cal_dist_b", "cal_dist_b:0", "Quarry Ledger", "Granite blocks shipped from the upper ridge are weighed at the north weighbridge before being loaded onto flatcars bound for coastal breakwaters.", ("Granite",))
    d3 = _make_cal_unit(92, "cal_dist_c", "cal_dist_c:0", "Signal Tower Notes", "During heavy coastal fog, keepers record barometric pressure every two hours and inspect the oil reservoir feeding the rotating brass reflector.", ("Signal",))
    d4 = _make_cal_unit(93, "cal_dist_d", "cal_dist_d:0", "Archive Policy", "Borrowers requesting bound shipping registers must sign the reading-room log and return all folders to the basement stacks before five o'clock.", ("Archive",))

    worlds = (
        (
            _make_cal_unit(1, "cal_w1_a", "cal_w1_a:0", "Lower Wharf Report", "During the winter storm of 1912, customs inspectors discovered that all smuggled cargo manifests from the southern berth had been transcribed into the iron ledger by clerk Tomas.", ("Tomas",)),
            _make_cal_unit(2, "cal_w1_b", "cal_w1_b:0", "Customs Vault Inventory", "Deep beneath the customs house, the iron ledger is stored inside a cedar chest stamped with three wax seals and secured by a brass padlock whose combination is 7-4-2.", ("Vault",)),
            "Which clerk transcribed the smuggled cargo manifests during the winter storm of 1912?",
            "What combination opens the padlock protecting the ledger that recorded the 1912 smuggled cargo manifests?",
            "What color were the three wax seals stamped on the cedar chest holding the iron ledger?",
        ),
        (
            _make_cal_unit(3, "cal_w2_a", "cal_w2_a:0", "Hillside Aqueduct Survey", "When the summer drought cracked the orchard irrigation channels, surveyor Lin traced the leaking stone pipes downhill and confirmed all runoff drained into the salt cistern.", ("Lin",)),
            _make_cal_unit(4, "cal_w2_b", "cal_w2_b:0", "Northern Tunnel Maintenance", "Crews repairing the salt cistern uncovered a limestone drainage valve carved in 1842 that can empty the entire basin into the northern ravine in twenty minutes.", ("Tunnel",)),
            "Who traced the leaking hillside irrigation pipes downhill during the summer drought?",
            "In what year was the drainage valve carved for the basin receiving the leaking orchard aqueduct runoff?",
            "Which mason guild carved the 1842 limestone drainage valve inside the salt cistern?",
        ),
        (
            _make_cal_unit(5, "cal_w3_a", "cal_w3_a:0", "Breakwater Telegraph Log", "After the mail ferry engine stalled outside the outer shoals, captain Hale sent an urgent telegraph requesting four spare ignition coils from engineer Marek.", ("Hale", "Marek")),
            _make_cal_unit(6, "cal_w3_b", "cal_w3_b:0", "Riverside Forge Roster", "Inside his riverside forge, engineer Marek stores hand-wound ignition coils inside oiled canvas bags stacked on rack C9 beside the tempering furnace.", ("Marek", "C9")),
            "How many spare ignition coils did captain Hale request by telegraph when the ferry stalled?",
            "On which rack does the engineer telegraphed by captain Hale store his hand-wound ignition coils?",
            "What voltage rating is stamped on the hand-wound ignition coils stored on rack C9?",
        ),
        (
            _make_cal_unit(7, "cal_w4_a", "cal_w4_a:0", "Provincial Post Dispatch", "The missing municipal tax parcel never reached the central treasury because a distracted sorting clerk misrouted the sealed leather pouch toward Oakhaven.", ("Oakhaven",)),
            _make_cal_unit(8, "cal_w4_b", "cal_w4_b:0", "Oakhaven Depot Rules", "At the railway depot in Oakhaven, unclaimed leather pouches are held for ninety days on shelf B4 before being auctioned by the stationmaster.", ("Oakhaven", "B4")),
            "Why did the missing municipal tax parcel fail to reach the central treasury?",
            "How many days are unclaimed leather pouches held at the town where the missing tax parcel was misrouted?",
            "What starting bid price does the Oakhaven stationmaster set when auctioning unclaimed pouches?",
        ),
        (
            _make_cal_unit(9, "cal_w5_a", "cal_w5_a:0", "Autumn Trade Minutes", "During the October trade talks, envoy Rina refused to sign the grain tariff until foreign delegates delivered signed ratification papers from Korvath.", ("Rina", "Korvath")),
            _make_cal_unit(10, "cal_w5_b", "cal_w5_b:0", "Korvath Council Charter", "Under its charter, the high council of Korvath only ratifies maritime tariffs after a unanimous vote by seven guild wardens seated in the granite hall.", ("Korvath",)),
            "Which envoy refused to sign the grain tariff during the October trade talks?",
            "How many guild wardens must vote unanimously to ratify the tariff awaited by envoy Rina?",
            "In what month do the seven guild wardens of Korvath hold their annual charter election?",
        ),
        (
            _make_cal_unit(11, "cal_w6_a", "cal_w6_a:0", "Conservatory Repair Log", "Restorer Orlen could not complete the damaged violin concerto because the missing third movement had been lent five years earlier to a choir director in Sallow.", ("Orlen", "Sallow")),
            _make_cal_unit(12, "cal_w6_b", "cal_w6_b:0", "Sallow Chapel Archive", "Behind the organ loft in Sallow, the choir director preserves borrowed sheet music inside sealed tin tubes packed with dried lavender to deter moths.", ("Sallow",)),
            "Which movement of the damaged violin concerto was missing from Orlen's workshop?",
            "What dried plant is packed inside the tin tubes storing the concerto movement lent out from Orlen's workshop?",
            "How many tin tubes are currently stored behind the organ loft in Sallow?",
        ),
    )

    out: List[CalibrationExample] = []
    for i, (u_a, u_b, q_direct, q_multi, q_nearmiss) in enumerate(worlds):
        full_ctx = (d1, u_a, d2, u_b, d3)
        dropped_hop_ctx = (d1, u_a, d2, d4, d3)
        out.append(CalibrationExample(kind="direct", units=full_ctx, query=q_direct))
        out.append(CalibrationExample(kind="multihop", units=full_ctx, query=q_multi))
        out.append(CalibrationExample(kind="unstated", units=dropped_hop_ctx, query=q_multi))
        if i < 4:
            out.append(CalibrationExample(kind="unstated", units=full_ctx, query=q_nearmiss))

    extra_direct = (
        ((d2, worlds[0][1], d3, worlds[0][0], d4), "How many wax seals are stamped on the cedar chest holding the iron ledger?"),
        ((d3, worlds[1][1], d1, worlds[1][0], d4), "How many minutes does the limestone valve take to empty the salt cistern into the northern ravine?"),
        ((d4, worlds[2][1], d2, worlds[2][0], d1), "What kind of bags does engineer Marek use to store hand-wound ignition coils?"),
        ((d1, worlds[3][1], d3, worlds[3][0], d2), "On which shelf at the Oakhaven railway depot are unclaimed leather pouches held?"),
    )
    for ctx, q in extra_direct:
        out.append(CalibrationExample(kind="direct", units=ctx, query=q))

    extra_multi = (
        ((d2, worlds[0][1], d4, worlds[0][0], d1), "What kind of chest protects the ledger written by clerk Tomas in 1912?"),
        ((d3, worlds[1][1], d4, worlds[1][0], d2), "Into which ravine can the basin that catches surveyor Lin's orchard runoff be emptied?"),
        ((d4, worlds[3][1], d1, worlds[3][0], d3), "Who auctions the unclaimed pouches if the misrouted tax parcel stays in Oakhaven past ninety days?"),
        ((d2, worlds[5][1], d3, worlds[5][0], d4), "Where behind the chapel is the missing third movement from Orlen's violin concerto kept?"),
    )
    for ctx, q in extra_multi:
        out.append(CalibrationExample(kind="multihop", units=ctx, query=q))

    return tuple(out)


DEFAULT_CALIBRATION_SUITE: Tuple[CalibrationExample, ...] = _build_default_calibration_suite()


@dataclass
class StepTrace:
    """Per-step telemetry & provenance receipts emitted by `ThreeBandCorpusEngine` and `PointerHopEngine`."""

    step: int
    focus: str
    route: EpistemicRoute
    z_score: float
    next_focus: Optional[str]
    active_kv_tokens: int
    citations: Tuple[Citation, ...] = ()
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": int(self.step),
            "focus": str(self.focus),
            "route": self.route.value,
            "z_score": round(float(self.z_score), 4),
            "next_focus": self.next_focus,
            "active_kv_tokens": int(self.active_kv_tokens),
            "citations": [c.to_dict() for c in self.citations],
            "note": str(self.note),
        }


@runtime_checkable
class GenerativeBackend(Protocol):
    """Minimal backend protocol for open-ended 3-Band corpus routing."""

    def encode_state(self, prompt: str) -> Tuple[np.ndarray, int]:
        """Return `(commit_hidden_state (D,), prompt_token_count)`."""
        ...

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 72,
        steer_vec: Optional[np.ndarray] = None,
        steer_angle_rad: float = 0.0,
    ) -> Tuple[str, int]:
        """Return `(generated_text, total_kv_tokens_used)`."""
        ...


@dataclass
class CorpusResult:
    """Result of `ThreeBandCorpusEngine.run`, carrying verifiable `citations` (`SpanRef` + `unit_digest`)."""

    answer: str
    route: EpistemicRoute
    abstained: bool
    bridge_expanded: bool
    bridges: Tuple[str, ...]
    unit_ids: Tuple[int, ...]
    scopes: Tuple[str, ...]
    sources: Tuple[str, ...]
    citations: Tuple[Citation, ...]
    z_unans_seed: float
    z_hop_seed: float
    z_unans_final: float
    z_hop_final: float
    peak_kv_tokens: int
    full_corpus_tokens_est: int
    kv_reduction_x: float
    trace: List[StepTrace]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "route": self.route.value,
            "abstained": bool(self.abstained),
            "bridge_expanded": bool(self.bridge_expanded),
            "bridges": list(self.bridges),
            "unit_ids": list(self.unit_ids),
            "scopes": list(self.scopes),
            "sources": list(self.sources),
            "citations": [c.to_dict() for c in self.citations],
            "z_unans_seed": round(float(self.z_unans_seed), 4),
            "z_hop_seed": round(float(self.z_hop_seed), 4),
            "z_unans_final": round(float(self.z_unans_final), 4),
            "z_hop_final": round(float(self.z_hop_final), 4),
            "peak_kv_tokens": int(self.peak_kv_tokens),
            "full_corpus_tokens_est": int(self.full_corpus_tokens_est),
            "kv_reduction_x": round(float(self.kv_reduction_x), 2),
            "trace": [t.to_dict() for t in self.trace],
        }


@dataclass
class ThreeBandCorpusEngine:
    """Domain-blind 3-Band Epistemic Engine over any `ProvenanceStore` + `ProvenanceAdapter`.

    True steering dials:
      - `max_context_tokens`: hard KV/latency ceiling replacing arbitrary static `top_k`
      - `explore_angle_rad`: geodesic steering strength along `u_explore _|_ w_unans`
      - `gate.tau_abstain` (adjusted via `recalibrate_for_store(..., margin_bias=...)`): precision-vs-recall dial
    """

    gate: ThreeBandGate
    adapter: ProvenanceAdapter = field(default_factory=DelimitedBlockAdapter)
    seed_k: int = 3
    bridge_k: int = 6
    max_context_tokens: int = 2048
    adaptive_stop: bool = True
    step_k: int = 2
    max_adaptive_rounds: int = 4
    explore_angle_rad: float = 0.14
    max_new_tokens: int = 72
    tokens_per_weight: float = 1.35

    @classmethod
    def calibrate(
        cls,
        backend: GenerativeBackend,
        *,
        adapter: Optional[ProvenanceAdapter] = None,
        examples: Sequence[CalibrationExample] = DEFAULT_CALIBRATION_SUITE,
        tau_abstain: float = 0.35,
        tau_explore: float = 0.0,
        explore_angle_rad: float = 0.14,
    ) -> "ThreeBandCorpusEngine":
        ad = adapter or DelimitedBlockAdapter()
        cal_examples = getattr(ad, "calibration_examples", None) or examples
        hd, hm, hu = [], [], []
        for ex in cal_examples:
            prompt = ad.format_query(ex.units, ex.query)
            h_vec, _ = backend.encode_state(prompt)
            if ex.kind == "direct":
                hd.append(h_vec)
            elif ex.kind == "multihop":
                hm.append(h_vec)
            elif ex.kind == "unstated":
                hu.append(h_vec)
            else:
                raise ValueError(f"Unknown calibration example kind: {ex.kind!r}")
        gate = ThreeBandGate.fit(
            np.stack(hd, axis=0),
            np.stack(hm, axis=0),
            np.stack(hu, axis=0),
            tau_abstain=tau_abstain,
            tau_explore=tau_explore,
        )
        return cls(gate=gate, adapter=ad, explore_angle_rad=explore_angle_rad)

    def recalibrate_for_store(
        self,
        backend: GenerativeBackend,
        store: ProvenanceStore,
        *,
        adapter: Optional[ProvenanceAdapter] = None,
        n_anchors: int = 6,
        window_k: int = 5,
        margin_bias: float = 0.0,
        explore_bias: float = 0.0,
    ) -> ThreeBandGate:
        """Unlabeled 1D offset recalibration on a target `ProvenanceStore` (cancels corpus-length/style shift).

        Samples `n_anchors` evenly spaced units from `store`, constructing matched `window_k`-unit prompts where
        the target unit is either present (self-grounded query about its header/topic) or swapped out for a
        distractor unit (dropped-evidence anchor), then updates `self.gate.tau_abstain` via `recalibrate_offset`.
        """
        ad = adapter or self.adapter
        all_units = [store.units[uid] for uid in sorted(store.units)]
        if len(all_units) < max(window_k + 2, 4):
            return self.gate
        n_use = min(max(int(n_anchors), 2), len(all_units) // 2)
        stride = max(1, len(all_units) // n_use)
        H_pres: List[np.ndarray] = []
        H_abs: List[np.ndarray] = []
        for idx in range(n_use):
            tgt_i = (idx * stride) % len(all_units)
            tgt = all_units[tgt_i]
            # Pick `window_k` distinct distractor units far from `tgt_i`
            dists: List[ProvenanceUnit] = []
            step = max(1, len(all_units) // (window_k + 2))
            cur = (tgt_i + step) % len(all_units)
            while len(dists) < window_k and len(dists) < len(all_units) - 1:
                if cur != tgt_i and all(u.unit_id != all_units[cur].unit_id for u in dists):
                    dists.append(all_units[cur])
                cur = (cur + step) % len(all_units)
            if len(dists) < 2:
                continue
            topic = (tgt.header.split("::")[-1].strip() or tgt.scope).strip()
            q = f"What key details or facts are stated about {topic}?"
            pres_ctx = tuple([*dists[: max(1, window_k - 1)], tgt])
            abs_ctx = tuple(dists[:window_k])
            hp, _ = backend.encode_state(ad.format_query(pres_ctx, q))
            ha, _ = backend.encode_state(ad.format_query(abs_ctx, q))
            H_pres.append(hp)
            H_abs.append(ha)
        if H_pres and H_abs:
            self.gate = self.gate.recalibrate_offset(
                np.stack(H_pres, axis=0),
                np.stack(H_abs, axis=0),
                margin_bias=margin_bias,
                explore_bias=explore_bias,
            )
        return self.gate

    def run(
        self,
        backend: GenerativeBackend,
        store: ProvenanceStore,
        query: str,
        *,
        adapter: Optional[ProvenanceAdapter] = None,
    ) -> CorpusResult:
        ad = adapter or self.adapter
        full_est = max(1, int(round(store.total_weight * self.tokens_per_weight)))
        trace: List[StepTrace] = []

        seeds = store.retrieve_seeds(query, adapter=ad, top_k=self.seed_k)
        seed_cites = tuple(u.cite() for u in seeds)
        seed_prompt = ad.format_query(seeds, query)
        h0, seed_toks = backend.encode_state(seed_prompt)
        band0, z_un0, z_hp0 = self.gate.route(h0)
        seed_lbl = ",".join(dict.fromkeys(u.scope for u in seeds)) or "empty"

        if band0 == EpistemicRoute.DIRECT_COMMIT:
            ans, peak_toks = backend.generate(seed_prompt, max_new_tokens=self.max_new_tokens)
            is_abs = ad.is_abstention(ans)
            trace.append(
                StepTrace(
                    0,
                    seed_lbl,
                    EpistemicRoute.DIRECT_COMMIT,
                    z_hp0,
                    None,
                    int(peak_toks),
                    citations=seed_cites,
                    note=f"{len(seeds)} seed units",
                )
            )
            return CorpusResult(
                answer=ans,
                route=EpistemicRoute.DIRECT_COMMIT,
                abstained=is_abs,
                bridge_expanded=False,
                bridges=(),
                unit_ids=tuple(u.unit_id for u in seeds),
                scopes=tuple(dict.fromkeys(u.scope for u in seeds)),
                sources=tuple(dict.fromkeys(u.source_id for u in seeds)),
                citations=seed_cites,
                z_unans_seed=z_un0,
                z_hop_seed=z_hp0,
                z_unans_final=z_un0,
                z_hop_final=z_hp0,
                peak_kv_tokens=int(peak_toks),
                full_corpus_tokens_est=full_est,
                kv_reduction_x=float(full_est / max(int(peak_toks), 1)),
                trace=trace,
            )

        seed_id_set = {u.unit_id for u in seeds}
        score_bridge_fn = getattr(backend, "score_bridge_terms", None)
        has_bridge_probe = callable(score_bridge_fn) and (getattr(backend, "bridge_probe", True) is not None)
        score_fam_fn = getattr(backend, "score_familiarity_terms", None)
        has_directed_refs = any(u.references for u in seeds)
        if has_bridge_probe and not has_directed_refs:
            hop_note = "trained bridge-probe hop"
        elif callable(score_fam_fn) and not has_directed_refs:
            hop_note = "familiarity bridge hop"
        else:
            hop_note = "anchor bridge hop"

        expanded: List[ProvenanceUnit] = list(seeds)
        all_bridges: List[str] = []
        peak_toks = int(seed_toks)
        prev_z_un = float(z_un0)
        z_un1, z_hp1 = float(z_un0), float(z_hp0)
        br_prompt = seed_prompt
        br_lbl = seed_lbl

        if self.adaptive_stop:
            # Epistemic Stopping Loop: expand `+step_k` per round while uncertainty drops or `z_hop` stays high,
            # bounded only by `max_context_tokens` (and `max_adaptive_rounds`) — no arbitrary static `top_k = 6`!
            frontier: List[ProvenanceUnit] = list(seeds[:2])
            used_bridges: Set[str] = set()
            for r_idx in range(max(1, int(self.max_adaptive_rounds))):
                target_k = len(expanded) + max(1, int(self.step_k))
                if has_bridge_probe and not has_directed_refs:
                    cand_units, r_bridges = store.retrieve_iterative_familiarity_expansion(
                        query,
                        expanded,
                        lambda u, excl: score_bridge_fn(query, u.text, exclude_terms=excl),
                        frontier_units=frontier,
                        exclude_terms=used_bridges,
                        adapter=ad,
                        top_k_total=target_k,
                        max_rounds=1,
                        higher_is_better=True,
                    )
                    used_bridges.update(b.lower() for b in r_bridges)
                elif callable(score_fam_fn) and not has_directed_refs:
                    cand_units, r_bridges = store.retrieve_iterative_familiarity_expansion(
                        query,
                        expanded,
                        lambda u, excl: score_fam_fn(u.text, exclude_terms=excl),
                        frontier_units=frontier,
                        exclude_terms=used_bridges,
                        adapter=ad,
                        top_k_total=target_k,
                        max_rounds=1,
                        higher_is_better=False,
                    )
                    used_bridges.update(b.lower() for b in r_bridges)
                else:
                    cand_units, r_bridges = store.retrieve_bridge_expansion(
                        query, frontier, adapter=ad, top_k_total=len(frontier) + max(1, int(self.step_k))
                    )
                    # Merge newly discovered units onto `expanded` without duplicates
                    seen_ids = {u.unit_id for u in expanded}
                    cand_units = [*expanded, *(u for u in cand_units if u.unit_id not in seen_ids)][:target_k]

                new_units = [u for u in cand_units if u.unit_id not in {x.unit_id for x in expanded}]
                if not new_units:
                    break
                expanded = list(cand_units)
                for b in r_bridges:
                    if b not in all_bridges:
                        all_bridges.append(b)
                br_lbl = ",".join(all_bridges[:3]) if all_bridges else ",".join(dict.fromkeys(u.scope for u in expanded))

                br_prompt = ad.format_query(expanded, query)
                h_r, r_toks = backend.encode_state(br_prompt)
                peak_toks = max(peak_toks, int(r_toks))
                band_r, z_un1, z_hp1 = self.gate.route(h_r)

                trace.append(
                    StepTrace(
                        r_idx,
                        seed_lbl if r_idx == 0 else br_lbl,
                        EpistemicRoute.BRIDGE_EXPLORE,
                        max(z_hp1, z_un1),
                        br_lbl,
                        int(r_toks),
                        citations=tuple(u.cite() for u in new_units),
                        note=f"{hop_note} (round {r_idx + 1}, k={len(expanded)})",
                    )
                )

                # Stopping condition 1: resolved in current context (`DIRECT_COMMIT`)
                if band_r == EpistemicRoute.DIRECT_COMMIT:
                    break
                # Stopping condition 2: token budget ceiling reached
                if int(r_toks) >= int(self.max_context_tokens):
                    break
                # Stopping condition 3: uncertainty plateaued/rose while still unanswerable -> trap, stop wasting KV
                if z_un1 >= self.gate.tau_abstain and (z_un1 - prev_z_un) >= -0.05:
                    break

                prev_z_un = float(z_un1)
                frontier = new_units
            bridges = tuple(all_bridges[:6])
        else:
            if has_bridge_probe and not has_directed_refs:
                expanded, bridges = store.retrieve_iterative_familiarity_expansion(
                    query,
                    seeds,
                    lambda u, excl: self.bridge_probe.rank_bridge_terms(
                        backend, u.text, query=query, exclude_terms=excl
                    ),
                    adapter=ad,
                    top_k_total=self.bridge_k,
                    max_rounds=2,
                    higher_is_better=True,
                )
            elif callable(score_fam_fn) and not has_directed_refs:
                expanded, bridges = store.retrieve_iterative_familiarity_expansion(
                    query,
                    seeds,
                    lambda u, excl: score_fam_fn(u.text, exclude_terms=excl),
                    adapter=ad,
                    top_k_total=self.bridge_k,
                    max_rounds=2,
                    higher_is_better=False,
                )
            else:
                expanded, bridges = store.retrieve_bridge_expansion(query, seeds, adapter=ad, top_k_total=self.bridge_k)
            br_lbl = ",".join(bridges[:3]) if bridges else ",".join(dict.fromkeys(u.scope for u in expanded))
            trace.append(
                StepTrace(
                    0,
                    seed_lbl,
                    EpistemicRoute.BRIDGE_EXPLORE,
                    max(z_hp0, z_un0),
                    br_lbl,
                    int(seed_toks),
                    citations=seed_cites,
                    note=hop_note,
                )
            )
            br_prompt = ad.format_query(expanded, query)
            h1, br_toks = backend.encode_state(br_prompt)
            peak_toks = max(peak_toks, int(br_toks))
            z_un1, z_hp1 = self.gate.score(h1)

        # Tag bridged units with the discovered bridge anchor/term that pulled them in!
        bridge_set_lower = {b.lower(): b for b in bridges}
        exp_cites: List[Citation] = []
        for u in expanded:
            if u.unit_id in seed_id_set:
                exp_cites.append(u.cite())
            else:
                via = next(
                    (bridge_set_lower[a.lower()] for a in (*u.defines, *u.anchors, *u.terms) if a.lower() in bridge_set_lower),
                    None,
                )
                exp_cites.append(u.cite(via_anchor=via))
        exp_cites_t = tuple(exp_cites)

        if z_un1 >= self.gate.tau_abstain:
            trace.append(
                StepTrace(
                    len(trace),
                    br_lbl,
                    EpistemicRoute.GUARDED_ABSTAIN,
                    z_un1,
                    None,
                    peak_toks,
                    citations=exp_cites_t,
                    note="absent after bridge check",
                )
            )
            return CorpusResult(
                answer=ad.abstain_text,
                route=EpistemicRoute.GUARDED_ABSTAIN,
                abstained=True,
                bridge_expanded=True,
                bridges=bridges,
                unit_ids=tuple(u.unit_id for u in expanded),
                scopes=tuple(dict.fromkeys(u.scope for u in expanded)),
                sources=tuple(dict.fromkeys(u.source_id for u in expanded)),
                citations=(),
                z_unans_seed=z_un0,
                z_hop_seed=z_hp0,
                z_unans_final=z_un1,
                z_hop_final=z_hp1,
                peak_kv_tokens=peak_toks,
                full_corpus_tokens_est=full_est,
                kv_reduction_x=float(full_est / max(peak_toks, 1)),
                trace=trace,
            )

        ans, gen_toks = backend.generate(
            br_prompt,
            max_new_tokens=self.max_new_tokens,
            steer_vec=self.gate.u_explore,
            steer_angle_rad=self.explore_angle_rad,
        )
        peak_toks = max(peak_toks, int(gen_toks))
        is_abs = ad.is_abstention(ans)
        trace.append(
            StepTrace(
                len(trace),
                br_lbl,
                EpistemicRoute.DIRECT_COMMIT,
                z_un1,
                None,
                peak_toks,
                citations=exp_cites_t,
                note=f"+u_explore over {len(expanded)} units",
            )
        )
        return CorpusResult(
            answer=ans,
            route=EpistemicRoute.BRIDGE_EXPLORE,
            abstained=is_abs,
            bridge_expanded=True,
            bridges=bridges,
            unit_ids=tuple(u.unit_id for u in expanded),
            scopes=tuple(dict.fromkeys(u.scope for u in expanded)),
            sources=tuple(dict.fromkeys(u.source_id for u in expanded)),
            citations=exp_cites_t,
            z_unans_seed=z_un0,
            z_hop_seed=z_hp0,
            z_unans_final=z_un1,
            z_hop_final=z_hp1,
            peak_kv_tokens=peak_toks,
            full_corpus_tokens_est=full_est,
            kv_reduction_x=float(full_est / max(peak_toks, 1)),
            trace=trace,
        )


# ---------------------------------------------------------------------------
# Domain-Blind O(1)-KV Pointer-Hop Engine
# ---------------------------------------------------------------------------


@runtime_checkable
class PointerTaskAdapter(Protocol):
    """Per-task adapter for iterative `O(1)`-KV pointer resolution (`PointerHopEngine`)."""

    abstain_choice: str

    def format_step_prompt(
        self,
        local_units: Sequence[ProvenanceUnit],
        current_anchor: str,
        relation_query: str,
        choices: Tuple[str, str],
    ) -> str:
        """Render the bounded `O(1)`-KV local neighborhood prompt for `current_anchor`."""
        ...

    def focus_query(self, current_anchor: str, relation_query: str, choices: Tuple[str, str]) -> str:
        """Return lexical focus terms used to select top `max_local_units` when an anchor has many units."""
        ...


@dataclass
class DefaultPointerTaskAdapter:
    """Zero-assumption default `PointerTaskAdapter`."""

    abstain_choice: str = "ABSTAIN"

    def format_step_prompt(
        self,
        local_units: Sequence[ProvenanceUnit],
        current_anchor: str,
        relation_query: str,
        choices: Tuple[str, str],
    ) -> str:
        ctx = " ".join(u.text for u in local_units)
        return (
            f"Context: {ctx}\n"
            f"Query ({relation_query}) for {current_anchor} [{choices[0]} | {choices[1]}]:\n"
            f"Answer: {current_anchor} ->"
        )

    def focus_query(self, current_anchor: str, relation_query: str, choices: Tuple[str, str]) -> str:
        return f"{current_anchor} {relation_query} {choices[0]} {choices[1]}"


@runtime_checkable
class PointerBackend(Protocol):
    """Minimal backend protocol for `O(1)`-KV `PointerHopEngine`."""

    def evaluate_binary_commit(
        self,
        prompt: str,
        choice_a: str,
        choice_b: str,
    ) -> Tuple[np.ndarray, float, float, int]:
        """Return `(h_state (D,), logp_a, logp_b, prompt_tokens)`."""
        ...

    def score_pointer_targets(
        self,
        local_context: str,
        current_anchor: str,
        relation_query: str,
        candidates: Sequence[str],
    ) -> Mapping[str, float]:
        """Return `{candidate_anchor: score}` for 1-hop pointer transition."""
        ...


@dataclass
class PointerHopResult:
    """Result of `PointerHopEngine.solve`, carrying the full chain of `Citation` provenance receipts."""

    answer: str
    abstained: bool
    external_injected: bool
    hops_taken: int
    logp_a: float
    logp_b: float
    z_initial: float
    z_final: float
    peak_kv_tokens: int
    full_corpus_tokens_est: int
    kv_reduction_x: float
    visited_chain: Tuple[str, ...]
    citations: Tuple[Citation, ...]
    trace: List[StepTrace]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "abstained": bool(self.abstained),
            "external_injected": bool(self.external_injected),
            "hops_taken": int(self.hops_taken),
            "logp_a": round(float(self.logp_a), 4),
            "logp_b": round(float(self.logp_b), 4),
            "z_initial": round(float(self.z_initial), 4),
            "z_final": round(float(self.z_final), 4),
            "peak_kv_tokens": int(self.peak_kv_tokens),
            "full_corpus_tokens_est": int(self.full_corpus_tokens_est),
            "kv_reduction_x": round(float(self.kv_reduction_x), 2),
            "visited_chain": list(self.visited_chain),
            "citations": [c.to_dict() for c in self.citations],
            "trace": [t.to_dict() for t in self.trace],
        }


@dataclass
class PointerHopEngine:
    """Domain-blind `O(1)`-KV Register Pointer-Hop Engine with dead-end backtracking & provenance citations."""

    gate: HorizonGate
    task_adapter: PointerTaskAdapter = field(default_factory=DefaultPointerTaskAdapter)
    provenance_adapter: ProvenanceAdapter = field(default_factory=DelimitedBlockAdapter)
    external_facts: Mapping[str, str] = field(default_factory=dict)
    max_hops: int = 18
    max_local_units: int = 3
    alpha_h2: float = 0.0
    h2_tau: float = 0.35
    allow_backtrack: bool = True
    tokens_per_weight: float = 1.35

    def _local_window(
        self,
        store: ProvenanceStore,
        anchor: str,
        relation_query: str,
        choices: Tuple[str, str],
    ) -> List[ProvenanceUnit]:
        # Prefer authoritative definitions of `anchor` first if present, then all units mentioning `anchor`
        def_units = store.units_for_anchor(anchor, role="defines")
        all_units = store.units_for_anchor(anchor, role="any")
        def_ids = {u.unit_id for u in def_units}
        units = [*def_units, *[u for u in all_units if u.unit_id not in def_ids]]
        if len(units) <= self.max_local_units:
            return units
        fq = self.task_adapter.focus_query(anchor, relation_query, choices)
        q_terms = self.provenance_adapter.tokenize(fq)
        scores = store.score_bm25(q_terms, candidate_uids=[u.unit_id for u in units])
        for uid in def_ids:
            if uid in scores:
                scores[uid] += 20.0
        top_uids = sorted(scores.keys(), key=lambda uid: (-scores[uid], uid))[: self.max_local_units]
        return [store.units[uid] for uid in sorted(top_uids)]

    def _lookup_external(self, anchor: str) -> Optional[ProvenanceUnit]:
        q = anchor.strip().lower()
        for k, v in self.external_facts.items():
            if k.strip().lower() == q:
                dig = content_digest(v)
                return ProvenanceUnit(
                    unit_id=-1,
                    source_id="external_facts",
                    scope="external",
                    header=k,
                    text=v,
                    unit_digest=dig,
                    span=SpanRef(
                        source_id="external_facts",
                        source_digest=dig,
                        start_offset=0,
                        end_offset=len(v),
                        start_line=1,
                        end_line=v.count("\n") + 1,
                    ),
                    weight=max(1, len(v.split())),
                    anchors=(k,),
                    defines=(k,),
                    terms=self.provenance_adapter.tokenize(v),
                )
        return None

    def solve(
        self,
        backend: PointerBackend,
        store: ProvenanceStore,
        *,
        start_anchor: str,
        relation_query: str,
        choices: Tuple[str, str],
    ) -> PointerHopResult:
        choice_a, choice_b = choices
        full_est = max(1, int(round(store.total_weight * self.tokens_per_weight)))
        cur = start_anchor
        visited: List[str] = [cur]
        visited_lower: Set[str] = {cur.lower(), choice_a.lower(), choice_b.lower()}
        backtrack_stack: List[Tuple[str, List[str], List[Citation]]] = []
        active_citations: List[Citation] = []
        trace: List[StepTrace] = []
        peak_kv = 0
        ext_used = False
        hops = 0
        z_init: Optional[float] = None

        for step_idx in range(self.max_hops + 1):
            local_units = self._local_window(store, cur, relation_query, choices)
            if not local_units:
                ext_u = self._lookup_external(cur)
                if ext_u is not None:
                    local_units = [ext_u]
                    ext_used = True

            step_cites = tuple(u.cite(via_anchor=cur) for u in local_units)
            prompt = self.task_adapter.format_step_prompt(local_units, cur, relation_query, choices)
            h_vec, lpa, lpb, n_toks = backend.evaluate_binary_commit(prompt, choice_a, choice_b)
            peak_kv = max(peak_kv, int(n_toks))
            unres, z_unk = self.gate.is_unresolved(
                h_vec,
                logp_a=lpa,
                logp_b=lpb,
                alpha_h2=self.alpha_h2,
                h2_tau=self.h2_tau,
            )
            if z_init is None:
                z_init = z_unk

            if not unres:
                ans = choice_a if lpa >= lpb else choice_b
                route = EpistemicRoute.EXTERNAL_LOOKUP if (ext_used and hops == 0) else EpistemicRoute.DIRECT_COMMIT
                chain_cites = tuple([*active_citations, *step_cites])
                trace.append(StepTrace(step_idx, cur, route, z_unk, None, int(n_toks), citations=step_cites, note=f"resolved -> {ans}"))
                return PointerHopResult(
                    answer=ans,
                    abstained=False,
                    external_injected=ext_used,
                    hops_taken=hops,
                    logp_a=lpa,
                    logp_b=lpb,
                    z_initial=float(z_init),
                    z_final=z_unk,
                    peak_kv_tokens=peak_kv,
                    full_corpus_tokens_est=full_est,
                    kv_reduction_x=float(full_est / max(peak_kv, 1)),
                    visited_chain=tuple(visited),
                    citations=chain_cites,
                    trace=trace,
                )

            if not ext_used:
                ext_u = self._lookup_external(cur)
                if ext_u is not None:
                    ext_used = True
                    ext_units = [*local_units, ext_u]
                    ext_cites = tuple(u.cite(via_anchor=cur) for u in ext_units)
                    ext_prompt = self.task_adapter.format_step_prompt(ext_units, cur, relation_query, choices)
                    h_e, lpa_e, lpb_e, nt_e = backend.evaluate_binary_commit(ext_prompt, choice_a, choice_b)
                    peak_kv = max(peak_kv, int(nt_e))
                    unres_e, z_e = self.gate.is_unresolved(h_e, logp_a=lpa_e, logp_b=lpb_e, alpha_h2=self.alpha_h2, h2_tau=self.h2_tau)
                    if not unres_e:
                        ans = choice_a if lpa_e >= lpb_e else choice_b
                        chain_cites = tuple([*active_citations, *ext_cites])
                        trace.append(StepTrace(step_idx, cur, EpistemicRoute.EXTERNAL_LOOKUP, z_e, None, int(nt_e), citations=ext_cites, note=f"external -> {ans}"))
                        return PointerHopResult(
                            answer=ans,
                            abstained=False,
                            external_injected=True,
                            hops_taken=hops,
                            logp_a=lpa_e,
                            logp_b=lpb_e,
                            z_initial=float(z_init),
                            z_final=z_e,
                            peak_kv_tokens=peak_kv,
                            full_corpus_tokens_est=full_est,
                            kv_reduction_x=float(full_est / max(peak_kv, 1)),
                            visited_chain=tuple(visited),
                            citations=chain_cites,
                            trace=trace,
                        )

            if step_idx >= self.max_hops:
                break

            cands = [c for c in store.outgoing_anchors(cur) if c.lower() not in visited_lower]
            ranked: List[str] = []
            if cands and local_units:
                local_ctx = " ".join(u.text for u in local_units)
                cand_scores = backend.score_pointer_targets(local_ctx, cur, relation_query, cands)
                ranked = sorted(cands, key=lambda c: float(cand_scores.get(c, -1e9)), reverse=True)

            if not ranked:
                if self.allow_backtrack:
                    while backtrack_stack:
                        parent, rem, saved_cites = backtrack_stack.pop()
                        rem = [r for r in rem if r.lower() not in visited_lower]
                        if rem:
                            nxt = rem[0]
                            if len(rem) > 1:
                                backtrack_stack.append((parent, rem[1:], list(saved_cites)))
                            active_citations = list(saved_cites)
                            trace.append(StepTrace(step_idx, cur, EpistemicRoute.POINTER_HOP, z_unk, nxt, int(n_toks), citations=step_cites, note=f"backtrack via {parent}"))
                            cur = nxt
                            visited.append(cur)
                            visited_lower.add(cur.lower())
                            hops += 1
                            break
                    else:
                        trace.append(StepTrace(step_idx, cur, EpistemicRoute.GUARDED_ABSTAIN, z_unk, None, int(n_toks), citations=step_cites, note="dead end"))
                        return PointerHopResult(
                            answer=self.task_adapter.abstain_choice,
                            abstained=True,
                            external_injected=ext_used,
                            hops_taken=hops,
                            logp_a=lpa,
                            logp_b=lpb,
                            z_initial=float(z_init),
                            z_final=z_unk,
                            peak_kv_tokens=peak_kv,
                            full_corpus_tokens_est=full_est,
                            kv_reduction_x=float(full_est / max(peak_kv, 1)),
                            visited_chain=tuple(visited),
                            citations=(),
                            trace=trace,
                        )
                    continue
                trace.append(StepTrace(step_idx, cur, EpistemicRoute.GUARDED_ABSTAIN, z_unk, None, int(n_toks), citations=step_cites, note="no outgoing anchors"))
                return PointerHopResult(
                    answer=self.task_adapter.abstain_choice,
                    abstained=True,
                    external_injected=ext_used,
                    hops_taken=hops,
                    logp_a=lpa,
                    logp_b=lpb,
                    z_initial=float(z_init),
                    z_final=z_unk,
                    peak_kv_tokens=peak_kv,
                    full_corpus_tokens_est=full_est,
                    kv_reduction_x=float(full_est / max(peak_kv, 1)),
                    visited_chain=tuple(visited),
                    citations=(),
                    trace=trace,
                )

            nxt = ranked[0]
            next_cites = [*active_citations, *step_cites]
            if self.allow_backtrack and len(ranked) > 1:
                backtrack_stack.append((cur, ranked[1:], list(next_cites)))
            active_citations = next_cites
            trace.append(StepTrace(step_idx, cur, EpistemicRoute.POINTER_HOP, z_unk, nxt, int(n_toks), citations=step_cites, note="1-hop pointer"))
            cur = nxt
            visited.append(cur)
            visited_lower.add(cur.lower())
            hops += 1

        last_z = float(z_unk) if "z_unk" in locals() else float(z_init or 0.0)
        last_lpa = float(lpa) if "lpa" in locals() else 0.0
        last_lpb = float(lpb) if "lpb" in locals() else 0.0
        trace.append(StepTrace(self.max_hops, cur, EpistemicRoute.GUARDED_ABSTAIN, last_z, None, peak_kv, note="max_hops reached"))
        return PointerHopResult(
            answer=self.task_adapter.abstain_choice,
            abstained=True,
            external_injected=ext_used,
            hops_taken=hops,
            logp_a=last_lpa,
            logp_b=last_lpb,
            z_initial=float(z_init or 0.0),
            z_final=last_z,
            peak_kv_tokens=peak_kv,
            full_corpus_tokens_est=full_est,
            kv_reduction_x=float(full_est / max(peak_kv, 1)),
            visited_chain=tuple(visited),
            citations=(),
            trace=trace,
        )
