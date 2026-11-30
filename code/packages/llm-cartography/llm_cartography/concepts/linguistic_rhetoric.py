"""Rhetorical, Figurative, Aspectual & Syntactic-Stack Batteries (`llm_cartography.concepts.linguistic_rhetoric`).

Constructs 6 cognitive-linguistics & rhetorical `ConceptSpec`s:
  1. `rhetoric_metaphor_vs_literal` (`polarity_ray_1d`: **Verb-Matched** Literal Physical Action vs. Conceptual Metaphor!)
  2. `rhetoric_telic_vs_atelic_aspect` (`polarity_ray_1d`: Vendler Unbounded Atelic Activity vs. Bounded Telic Endpoint)
  3. `rhetoric_counterargument_concession_pivot` (`hollow_ring_so2`: Thesis -> Concession -> Adversarial Pivot -> Synthesis)
  4. `rhetoric_causal_voice_agent_vs_patient` (`polarity_ray_1d`: Event-Matched Active Agent Focus vs. Passive Patient Focus)
  5. `rhetoric_granularity_gist_vs_microdetail` (`polarity_ray_1d`: High-Level Compression Gist vs. Mechanistic Micro-Spec)
  6. `structural_nesting_depth_stack` (`polarity_ray_1d`, `domain="structural"`: Center-Embedded / Parenthetical Depth 0 -> 3)
"""

from __future__ import annotations

import math
from typing import List

from ..flow import ConceptItem, ConceptSpec


def build_linguistic_rhetoric_specs() -> List[ConceptSpec]:
    specs: List[ConceptSpec] = []

    # 1. Verb-Matched Literal Physical Predication vs. Conceptual Metaphor (Lakoff & Johnson)
    # Every single pair uses the EXACT SAME main verb (`bridged`, `forged`, `digested`, `anchored`, `eroded`, `inoculated`, `woven`, `pruned`)!
    met_items: List[ConceptItem] = []
    for sp_i, lit_r, fig_r in (
        (0, [
            ("Engineers bridged the steep limestone gorge with riveted steel box girders.", "bridged the steep limestone"),
            ("The village blacksmith forged heavy iron horseshoes over white-hot charcoal.", "forged heavy iron"),
            ("Cattle digested the coarse autumn barley slowly across four stomach chambers.", "digested the coarse"),
            ("Sailors anchored the schooner in six fathoms of sheltered sand behind the headland.", "anchored the schooner"),
            ("Winter surf eroded three meters of chalk cliff beneath the coastguard cottage.", "eroded three meters"),
            ("The orchardist pruned dead water-sprouts from the gnarled apple boughs.", "pruned dead water-sprouts"),
        ], [
            ("Envoys bridged the bitter ideological divide with a compromise revenue formula.", "bridged the bitter ideological"),
            ("Shared wartime hardship forged an unbreakable alliance between rival shipyards.", "forged an unbreakable"),
            ("The jury digested the troubling audit testimony in silence before deliberating.", "digested the troubling"),
            ("Clear falsifiable predictions anchored her speculative cosmological model in reality.", "anchored her speculative"),
            ("Repeated broken promises eroded public confidence in the municipal treasury.", "eroded public confidence"),
            ("The editor pruned purple digressions from the sprawling opening chapter.", "pruned purple digressions"),
        ]),
        (1, [
            ("Nurses inoculated six hundred infants using sterile single-dose vaccine ampoules.", "inoculated six hundred"),
            ("Artisans wove dyed merino warp threads tightly across the horizontal oak loom.", "wove dyed merino"),
            ("Chemists distilled fermented grain mash through a copper fractionation column.", "distilled fermented"),
            ("Firefighters extinguished the smoldering peat trench with high-pressure foam lines.", "extinguished the smoldering"),
            ("Miners excavated a timbered drainage adit beneath the flooded silver seam.", "excavated a timbered"),
            ("Surgeons grafted healthy split-thickness skin over the thermal forearm burn.", "grafted healthy"),
        ], [
            ("Pre-bunking workshops inoculated students against manipulative viral misinformation.", "inoculated students against"),
            ("The composer wove folk lullaby motifs seamlessly through the final fugue.", "wove folk lullaby"),
            ("Her closing slide distilled twelve months of messy ablations into one scaling law.", "distilled twelve months"),
            ("Harsh austerity budgets extinguished early optimism across university laboratories.", "extinguished early optimism"),
            ("Archival philologists excavated forgotten Stoic fragments buried inside medieval glosses.", "excavated forgotten"),
            ("Maintainers grafted async coroutine scheduling onto a synchronous C codebase.", "grafted async coroutine"),
        ]),
    ):
        for txt, foc in lit_r:
            met_items.append(ConceptItem(txt, sp_i, 0, "Literal Physical-Domain Predication", (-1.0, 0.0), foc))
        for txt, foc in fig_r:
            met_items.append(ConceptItem(txt, sp_i, 1, "Cross-Domain Conceptual Metaphor", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="rhetoric_metaphor_vs_literal",
        title="Verb-Matched Literal Physical Predication vs. Conceptual Metaphor",
        domain="rhetoric_structure",
        topology="polarity_ray_1d",
        low_pole="Concrete Physical-Domain Predication",
        high_pole="Cross-Domain Metaphorical Projection",
        items=tuple(met_items),
        detailed_description=(
            "Strict verb-matched metaphor probe (`bridged`, `forged`, `digested`, `eroded`, `inoculated`, `distilled`, "
            "`grafted` appear identically in both poles): isolates cross-domain source-to-target conceptual mapping "
            "from verb identity."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 2. Vendler Event Aspect: Unbounded Atelic Activity vs. Bounded Telic Accomplishment
    asp_items: List[ConceptItem] = []
    for sp_i, atel_r, tel_r in (
        (0, [
            ("All afternoon Helena rowed steadily along the misty shoreline without a fixed destination.", "rowed steadily along"),
            ("For hours the mason chipped away at grey limestone blocks in the shaded yard.", "chipped away at"),
            ("Snowflakes drifted continuously past the steeple bell throughout the quiet night.", "drifted continuously"),
            ("The apprentice practiced scales up and down the wooden flute all morning.", "practiced scales"),
        ], [
            ("Within twenty minutes Helena rowed across the strait and beached the skiff on the sandspit.", "beached the skiff"),
            ("By sundown the mason carved the entire floral keystone and wedged it into the arch.", "wedged it into"),
            ("The blizzard buried the stone stile completely under four feet of packed drift.", "buried the stone stile"),
            ("In a single take the flutist performed all thirty-two bars of the solo cadenza.", "thirty-two bars"),
        ]),
        (1, [
            ("Background worker threads polled the message socket continuously for incoming frames.", "polled the message"),
            ("For decades radio telescopes scanned the galactic plane for narrowband technosignatures.", "scanned the galactic"),
            ("Brownian solute particles diffused randomly through the aqueous gel column.", "diffused randomly"),
            ("Gradient descent iterated across noisy mini-batches along the flat valley floor.", "iterated across"),
        ], [
            ("The worker drained all forty-eight queued jobs and shut down the socket cleanly.", "shut down the socket"),
            ("In three nights the survey imaged every square degree of the Andromeda halo.", "every square degree"),
            ("Titrating twelve milliliters of base neutralized the acid to exact equivalence point.", "exact equivalence point"),
            ("At iteration four hundred the solver converged to machine precision and halted.", "converged to machine"),
        ]),
    ):
        for txt, foc in atel_r:
            asp_items.append(ConceptItem(txt, sp_i, 0, "Unbounded Atelic Ongoing Activity", (-1.0, 0.0), foc))
        for txt, foc in tel_r:
            asp_items.append(ConceptItem(txt, sp_i, 1, "Bounded Telic Culminated Accomplishment", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="rhetoric_telic_vs_atelic_aspect",
        title="Vendler Lexical & Grammatical Aspect (Unbounded Atelic Process vs. Bounded Telic Culmination)",
        domain="rhetoric_structure",
        topology="polarity_ray_1d",
        low_pole="Ongoing Unbounded Atelic Activity",
        high_pole="Culminated Bounded Telic Event",
        items=tuple(asp_items),
        detailed_description="Tracks whether a clause depicts an open-ended homogeneous process ('for hours') vs. a quantized endpoint transition ('in twenty minutes').",
        steering_law="cayley_rotation_so2",
    ))

    # 3. 4-Phase Dialectical Argument Cycle (Thesis -> Steelman Concession -> Adversarial Pivot -> Synthesis)
    dia_phases = [
        (0, "Phase 0: Primary Thesis Claim", 0.0, [
            ("Municipal tramways move triple the passengers per street meter of private motorcars.", "triple the passengers"),
            ("Timber-frame joinery endures centuries of seismic sway when kept dry beneath deep eaves.", "endures centuries"),
        ], [
            ("Static type systems eliminate whole classes of null-reference crashes before production.", "before production"),
            ("Randomized double-blind trials remain the gold standard for isolating causal treatment efficacy.", "causal treatment efficacy"),
        ]),
        (1, "Phase 1: Steelman Concession ('Granted...')", 0.5 * math.pi, [
            ("Granted, laying overhead catenary wire and steel rail demands heavy upfront bond financing.", "heavy upfront bond"),
            ("Admittedly, hand-mortised oak frames require scarcer artisan labor than balloon-stick stud walls.", "scarcer artisan labor"),
        ], [
            ("Admittedly, strict borrow-checking steepens initial onboarding curves during rapid prototyping.", "initial onboarding curves"),
            ("To be sure, ethical and logistical barriers preclude randomized assignment in many macro-exposures.", "preclude randomized"),
        ]),
        (2, "Phase 2: Adversarial Rebuttal Pivot ('Nevertheless...')", math.pi, [
            ("Nevertheless, thirty-year lifecycle maintenance per rider falls forty percent below asphalt busways.", "forty percent below"),
            ("Even so, prefab CNC timber mills now cut mortises in seconds without sacrificing ductility.", "without sacrificing ductility"),
        ], [
            ("Nevertheless, refactoring million-line services without compiler guarantees multiplies regression risk.", "multiplies regression"),
            ("Yet unadjusted observational cohorts routinely confound health-seeking behavior with drug benefit.", "routinely confound"),
        ]),
        (3, "Phase 3: Qualified Integrative Synthesis", -0.5 * math.pi, [
            ("Pairing dedicated bus lanes on outer feeders with rail along dense corridors balances capital and capacity.", "balances capital and capacity"),
            ("Combining factory-milled heavy timber cores with standardized connectors delivers both speed and longevity.", "speed and longevity"),
        ], [
            ("Gradual typing at scripting boundaries atop a strictly typed domain core reconciles agility with safety.", "agility with safety"),
            ("Triangulating pragmatic trials with instrumental-variable natural experiments grounds policy decisions.", "grounds policy"),
        ]),
    ]
    dia_items: List[ConceptItem] = []
    for cid, lbl, ang, s0_r, s1_r in dia_phases:
        xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
        for txt, foc in s0_r:
            dia_items.append(ConceptItem(txt, 0, cid, lbl, xy, foc))
        for txt, foc in s1_r:
            dia_items.append(ConceptItem(txt, 1, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="rhetoric_counterargument_concession_pivot",
        title="4-Phase Dialectical Argumentation Ring (Thesis -> Concession -> Rebuttal Pivot -> Synthesis)",
        domain="rhetoric_structure",
        topology="hollow_ring_so2",
        low_pole="Concession / Rebuttal Pivot",
        high_pole="Primary Thesis / Integrative Synthesis",
        items=tuple(dia_items),
        detailed_description="Hegelian / rhetorical four-beat argumentative cycle (`Claim -> Concession -> Pivot -> Synthesis`).",
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
    ))

    # 4. Event-Matched Thematic Voice Focus (Active Agent-Foregrounded vs. Passive Patient-Foregrounded)
    vc_items: List[ConceptItem] = []
    for sp_i, act_r, pas_r in (
        (0, [
            ("The winter gale tore the copper weathervane clean off the belfry spire.", "winter gale tore"),
            ("Master carpenter Elias carved the walnut pulpit panels in 1762.", "Elias carved"),
            ("Harbor tugboats towed the disabled freighter safely inside the breakwater.", "tugboats towed"),
            ("Local beekeepers harvested forty jars of heather honey from the moor.", "beekeepers harvested"),
        ], [
            ("The copper weathervane was torn clean off the belfry spire by the winter gale.", "weathervane was torn"),
            ("The walnut pulpit panels were carved in 1762 by master carpenter Elias.", "panels were carved"),
            ("The disabled freighter was towed safely inside the breakwater by harbor tugboats.", "freighter was towed"),
            ("Forty jars of heather honey were harvested from the moor by local beekeepers.", "honey were harvested"),
        ]),
        (1, [
            ("Lysosomal proteases degraded the misfolded receptor proteins within minutes.", "proteases degraded"),
            ("The garbage collector reclaimed six gigabytes of orphaned tensor buffers.", "collector reclaimed"),
            ("Solar wind pressure compressed the dayside magnetopause inward to six Earth radii.", "pressure compressed"),
            ("Peer reviewers identified three unstated normality assumptions in Section 4.", "reviewers identified"),
        ], [
            ("The misfolded receptor proteins were degraded within minutes by lysosomal proteases.", "proteins were degraded"),
            ("Six gigabytes of orphaned tensor buffers were reclaimed by the garbage collector.", "buffers were reclaimed"),
            ("The dayside magnetopause was compressed inward to six Earth radii by solar wind pressure.", "magnetopause was compressed"),
            ("Three unstated normality assumptions in Section 4 were identified by peer reviewers.", "assumptions in Section 4 were"),
        ]),
    ):
        for txt, foc in act_r:
            vc_items.append(ConceptItem(txt, sp_i, 0, "Agent-Foregrounded Active Transitive", (-1.0, 0.0), foc))
        for txt, foc in pas_r:
            vc_items.append(ConceptItem(txt, sp_i, 1, "Patient-Foregrounded Passive Voice", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="rhetoric_causal_voice_agent_vs_patient",
        title="Truth-Conditionally Identical Voice Focus (Active Agent-Topic vs. Passive Patient-Topic)",
        domain="rhetoric_structure",
        topology="polarity_ray_1d",
        low_pole="Active Agent-Initiator Focus",
        high_pole="Passive Patient-Undergoer Focus",
        items=tuple(vc_items),
        detailed_description=(
            "Every pair describes the **exact same world event** with identical lexical nouns and verbs, flipping "
            "purely topical/voice perspective between causal initiator and affected patient."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 5. Explanatory Granularity: High-Level Gist vs. Fine-Grained Mechanistic Specification
    gr_items: List[ConceptItem] = []
    for sp_i, gist_r, det_r in (
        (0, [
            ("Overall, better hull maintenance kept the ferry service reliable all winter.", "reliable all winter"),
            ("In short, the harvest succeeded because weather cooperated when it mattered.", "harvest succeeded"),
            ("Broadly speaking, canal transport lowered regional coal prices substantially.", "lowered regional coal"),
            ("At a high level, traditional breadmaking turns flour and water into airy loaves.", "airy loaves"),
        ], [
            ("Scraping barnacles to 40-micron hull roughness cut shaft drag 14% at 11.5 knots across 182 crossings.", "40-micron hull roughness"),
            ("Eighteen millimeters of gentle rain during silking at 22 C raised kernel set to 540 grains per cob.", "540 grains per cob"),
            ("Forty-ton narrowboats drawn through twelve pound-locks cut pithead-to-foundry haulage from 9s to 2s 4d per ton.", "2s 4d per ton"),
            ("Saccharomyces decarboxylates maltose-derived pyruvate into CO2 micro-vesicles trapped by disulfide glutenin crosslinks.", "disulfide glutenin crosslinks"),
        ]),
        (1, [
            ("Essentially, caching keeps popular web pages fast under heavy visitor spikes.", "fast under heavy"),
            ("In summary, vaccines train the immune system to recognize pathogens ahead of time.", "recognize pathogens"),
            ("Put simply, modern compilers clean up messy code so processors run it faster.", "run it faster"),
            ("Overall, tectonic subduction recycles ocean crust back into Earth's interior.", "back into Earth's"),
        ], [
            ("Sharded L1 ring buffers with 64-byte cache-line padding serve 99.4% of GET keys in 180 nanoseconds.", "180 nanoseconds"),
            ("Follicular dendritic cells present spike epitopes to germinal-center B cells, driving somatic hypermutation of IgG.", "somatic hypermutation"),
            ("Loop-invariant code motion hoists bounds checks outside inner basic blocks before AVX-512 register vectorization.", "AVX-512 register"),
            ("Hydrated basaltic eclogite densifies past 3.4 g/cm^3 at 90 km depth, driving slab-pull dehydration melting.", "slab-pull dehydration"),
        ]),
    ):
        for txt, foc in gist_r:
            gr_items.append(ConceptItem(txt, sp_i, 0, "High-Level Compressed Gist Summary", (-1.0, 0.0), foc))
        for txt, foc in det_r:
            gr_items.append(ConceptItem(txt, sp_i, 1, "Fine-Grained Quantitative / Mechanistic Spec", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="rhetoric_granularity_gist_vs_microdetail",
        title="Explanatory Compression & Granularity Axis (High-Level Gist vs. Mechanistic Micro-Detail)",
        domain="rhetoric_structure",
        topology="polarity_ray_1d",
        low_pole="Macro-Level Executive Gist",
        high_pole="Quantitative Mechanistic Micro-Specification",
        items=tuple(gr_items),
        detailed_description="Topic-matched abstraction granularity axisuseful for steering generated explanations between executive overview and quantitative mechanism.",
        steering_law="cayley_rotation_so2",
    ))

    # 6. Syntactic Stack & Parenthetical Center-Embedding Depth (`structural_nesting_depth_stack`)
    nest_s0 = [
        (0, "Depth 0: Flat Unnested Clause", (-1.0, 0.0), [
            ("The harbor pilot steered the timber brig safely past the granite lighthouse at dawn.", "granite lighthouse"),
            ("Our parish archivist cataloged twelve vellum charters inside the oak vestry chest.", "oak vestry chest"),
            ("Three coopers hammered heated iron hoops onto seasoned cider barrels all morning.", "cider barrels"),
        ]),
        (1, "Depth 1: Single Embedded Relative/Parenthetical", (-0.33, 0.5), [
            ("The brig (which departed Bergen on Tuesday) cleared the granite lighthouse at dawn.", "departed Bergen on Tuesday"),
            ("Charters that survived the abbey fire now rest inside the oak vestry chest.", "survived the abbey fire"),
            ("Barrels, once their white-oak staves cool, receive heated iron hoops.", "white-oak staves cool"),
        ]),
        (2, "Depth 2: Doubly Nested Clause Stack", (0.33, 0.5), [
            ("The brig (whose captain [whom the guild commended] knew every shoal) cleared the lighthouse.", "whom the guild commended"),
            ("Charters (which the monk [who fled in 1538] sewed into linen) rest in the chest.", "who fled in 1538"),
            ("Cider (pressed from apples [that frost had sweetened] in October) filled the casks.", "frost had sweetened"),
        ]),
        (3, "Depth 3: Triply Center-Embedded Stack", (1.0, 0.0), [
            ("The chart (that the pilot [whom the mate {who watched the helm} trusted] drew) saved the brig.", "watched the helm"),
            ("The key (unlocking the chest [holding charters {cited by scribes} for centuries]) vanished.", "cited by scribes"),
            ("Flour (milled from wheat [grown on terraces {built of slate} above the creek]) rose high.", "built of slate"),
        ]),
    ]
    nest_s1 = [
        (0, "Depth 0: Flat Unnested Clause", (-1.0, 0.0), [
            ("The scheduler dispatches ready worker threads onto idle processor cores in microseconds.", "idle processor cores"),
            ("Cryogenic detectors measured faint microwave photons across six frequency bands.", "six frequency bands"),
            ("Enzyme complexes unwind supercoiled chromosomal DNA ahead of the replication fork.", "replication fork"),
        ]),
        (1, "Depth 1: Single Embedded Relative/Parenthetical", (-0.33, 0.5), [
            ("Worker threads (once their mutexes release) migrate onto idle processor cores.", "once their mutexes release"),
            ("Photons that traversed foreground galaxy clusters reached the cryogenic detectors.", "foreground galaxy clusters"),
            ("Topoisomerases, before polymerase advances, nick supercoiled chromosomal DNA.", "before polymerase advances"),
        ]),
        (2, "Depth 2: Doubly Nested Clause Stack", (0.33, 0.5), [
            ("Packets (carrying headers [whose checksums hardware verified] inline) bypassed the queue.", "checksums hardware verified"),
            ("Enzymes (activated by kinases [that calcium influx triggered] rapidly) cleaved the substrate.", "calcium influx triggered"),
            ("Matrices (whose columns [after Gram-Schmidt completes] span V) preserve norms.", "Gram-Schmidt completes"),
        ]),
        (3, "Depth 3: Triply Center-Embedded Stack", (1.0, 0.0), [
            ("Callers (invoking hooks [mutating refs {tracked by fibers} during render]) trigger retries.", "tracked by fibers"),
            ("Lemmas (bounding errors [accumulated in sums {indexed over primes} mod q]) close the proof.", "indexed over primes"),
            ("Reads (spanning exons [spliced by snRNPs {assembled in nuclei} post-transcription]) aligned cleanly.", "assembled in nuclei"),
        ]),
    ]
    nest_items: List[ConceptItem] = []
    for sp_i, blk in ((0, nest_s0), (1, nest_s1)):
        for cid, lbl, xy, rows in blk:
            for txt, foc in rows:
                nest_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="structural_nesting_depth_stack",
        title="Syntactic Center-Embedding & Parenthetical Stack Depth (Depth 0 -> Depth 3)",
        domain="structural",
        topology="polarity_ray_1d",
        low_pole="Depth 0 Flat Linear Clause",
        high_pole="Depth 2-3 Center-Embedded Pushdown Stack",
        items=tuple(nest_items),
        detailed_description=(
            "Explicit structural pushdown-stack probe measuring center-embedding & bracket nesting depth (`0 -> 1 -> 2 -> 3`) "
            "at matched sentence lengths (~13-16 words). Tests how transformers allocate residual dimensions to track "
            "open syntactic frames awaiting closure."
        ),
        scrub_syntax=False,
        steering_law="cayley_rotation_so2",
    ))

    # 7. Symbolic / Mathematical-Code Formalism vs. Embodied Natural-Language Prose
    #    (Grounded from `unidentified_residual_03` & `04`: 0.921 zero-param AUROC, 5.46x Qwen3 knockout KL)
    sym_items: List[ConceptItem] = []
    for sp_i, prose_r, form_r in (
        (0, [
            ("The harbor pilot eased the tugboat alongside the rusted hull under heavy sleet.", "alongside the rusted hull"),
            ("Sawdust covered the walnut workbench where the luthier carved the violin scroll.", "carved the violin scroll"),
            ("Three coopers hammered heated iron hoops around the seasoned oak barrels.", "seasoned oak barrels"),
            ("Lantern light flickered across wet flagstones as the night watchman locked the gate.", "watchman locked the gate"),
            ("Salt spray crusted the brass binnacle while swells rolled beneath the keel.", "beneath the keel"),
            ("The municipal archive stored land deeds inside cedar drawers lined with linen.", "drawers lined with linen"),
        ], [
            ("Let f: U -> R^m be continuously differentiable with full-rank Jacobian Df(x_0).", "Jacobian Df(x_0)"),
            ("For all k >= 1, set S_k = S_{k-1} + a_k * exp(-lambda * t_k).", "exp(-lambda * t_k)"),
            ("def step_rk4(y, dt, rhs): k1 = rhs(y); k2 = rhs(y + 0.5 * dt * k1); return y + dt * k2", "y + dt * k2"),
            ("If ker(T) = {0} and dim(V) = dim(W) < inf, then T: V -> W is invertible.", "T: V -> W is invertible"),
            ("while lo < hi: mid = (lo + hi) >> 1; lo = mid + 1 if xs[mid] < key else lo", "xs[mid] < key"),
            ("Given transition matrix P_{ij} >= 0 with sum_j P_{ij} = 1, pi = pi P.", "sum_j P_{ij} = 1"),
        ]),
        (1, [
            ("Stone terraces held hillside olive groves above the winding limestone ravine.", "winding limestone ravine"),
            ("Masons hoisted fluted sandstone drums onto the courthouse portico scaffolding.", "portico scaffolding"),
            ("Autumn fog settled over the barley stubble while rooks gathered in the elms.", "gathered in the elms"),
            ("Hospital orderlies wheeled fresh sterile linens down the east surgical corridor.", "east surgical corridor"),
            ("Irrigation sluices channeled snowmelt into the apricot orchards before sunrise.", "apricot orchards"),
            ("The town council approved resurfacing the cobblestone market square next spring.", "cobblestone market square"),
        ], [
            ("Suppose Gamma |- phi -> psi and Gamma |- phi; by modus ponens Gamma |- psi.", "Gamma |- psi"),
            ("SELECT acct_id, SUM(delta_cents) FROM ledger WHERE seq_no > :hwm GROUP BY acct_id;", "GROUP BY acct_id"),
            ("type Result<T, E> = Ok(T) | Err(E); fn bind<A, B, E>(r: Result<A, E>, f: fn(A) -> Result<B, E>)", "Result<B, E>"),
            ("Define norm ||u||_H = sqrt(<u, L u>) where L = -div(A(x) grad(.)) + c(x) I.", "sqrt(<u, L u>)"),
            ("For prime p != 2, Legendre symbol (a / p) = a^((p - 1) / 2) (mod p).", "(p - 1) / 2"),
            ("dp[i][w] = max(dp[i - 1][w], dp[i - 1][w - cost[i]] + val[i])", "w - cost[i]"),
        ]),
    ):
        for txt, foc in prose_r:
            sym_items.append(ConceptItem(txt, sp_i, 0, "Embodied Natural-Language Prose", (-1.0, 0.0), foc))
        for txt, foc in form_r:
            sym_items.append(ConceptItem(txt, sp_i, 1, "Symbolic / Equation / Code Formalism", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="rhetoric_symbolic_formalism_vs_prose",
        title="Symbolic Formal Notation (Equations / Types / Code) vs. Embodied Natural Prose",
        domain="rhetoric_structure",
        topology="polarity_ray_1d",
        low_pole="Embodied Natural-Language Prose",
        high_pole="Symbolic Mathematical / Type / Code Formalism",
        items=tuple(sym_items),
        detailed_description=(
            "Discovered by hypothesis-testing `unidentified_residual_03` & `04` (`0.921` 3-family zero-param AUROC, "
            "`5.46x` causal knockout KL on `Qwen3-0.6B`; `SO(2)` Cayley steering switches verbal measurement descriptions "
            "directly into LaTeX differential equations `$\\frac{d}{dt}$`)."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 8. Exact Quantitative Parametric Specification vs. Qualitative Prose
    #    (Grounded from `unidentified_residual_02`: 0.838 3-family OOF AUROC; steering injects `1000 Hz` specs)
    qnt_items: List[ConceptItem] = []
    for sp_i, qual_r, num_r in (
        (0, [
            ("Storage access latency jumps dramatically from processor cache to main memory and solid-state drives.", "solid-state drives"),
            ("Across the late nineteenth century, submarine telegraph cables grew vastly faster.", "grew vastly faster"),
            ("Pressurized reactor coolant entered warm and exited substantially hotter.", "substantially hotter"),
            ("Repeated assays yielded consistently high chemical purity with minimal scatter.", "minimal scatter"),
            ("On high alpine summits, breathable oxygen drops well below sea-level density.", "sea-level density"),
            ("The fast Fourier kernel processed large signal buffers in a fraction of a millisecond.", "fraction of a millisecond"),
        ], [
            ("Storage access latency jumps from 1.2 ns in L1 cache to 85 ns in DRAM and 120 us on NVMe.", "85 ns in DRAM"),
            ("Between 1869 and 1914, transoceanic cable capacity grew from 8 words per minute to 240.", "8 words per minute"),
            ("Reactor coolant entered at 292.4 C under 15.5 MPa and exited at 326.8 C.", "15.5 MPa"),
            ("Sample #47 yielded 98.6% purity with a standard deviation of 0.14% across 12 replicates.", "0.14% across 12"),
            ("At 4,810 meters elevation, ambient oxygen partial pressure drops to 54% of sea level.", "54% of sea level"),
            ("The FFT kernel processed 65,536 complex samples in 0.42 milliseconds at 1.8 GHz.", "0.42 milliseconds"),
        ]),
        (1, [
            ("A brief thruster firing nudged the spacecraft's orbital inclination slightly.", "inclination slightly"),
            ("Only a handful of array sensors crossed the outlier threshold overnight.", "outlier threshold"),
            ("Moderate compound interest doubles an investment in roughly a decade.", "roughly a decade"),
            ("Packet drops climbed noticeably once router buffers filled up.", "buffers filled up"),
            ("Radiocarbon decays steadily over several millennia.", "several millennia"),
            ("Stopping down the camera diaphragm substantially reduced incoming light.", "reduced incoming light"),
        ], [
            ("Orbital inclination shifted by 0.083 degrees after a 14.6-second thruster burn.", "0.083 degrees"),
            ("Three sensors out of 128 exceeded the 4.5-sigma threshold at 02:17:09 UTC.", "4.5-sigma threshold"),
            ("Compounding 6.5% annually doubles principal in 11.01 years.", "11.01 years"),
            ("Packet loss rose from 0.02% to 3.8% once queue occupancy passed 4,096 frames.", "4,096 frames"),
            ("Carbon-14 decays with a half-life of 5,730 plus or minus 40 years.", "5,730 plus or minus"),
            ("The lens aperture stopped down from f/1.4 to f/8, cutting light by 32-fold.", "cutting light by 32-fold"),
        ]),
    ):
        for txt, foc in qual_r:
            qnt_items.append(ConceptItem(txt, sp_i, 0, "Qualitative Proposition-Matched Description", (-1.0, 0.0), foc))
        for txt, foc in num_r:
            qnt_items.append(ConceptItem(txt, sp_i, 1, "Exact Quantitative Parametric Measurement", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="rhetoric_quantitative_parametric_density",
        title="Exact Quantitative Parametric Specification vs. Proposition-Matched Qualitative Prose",
        domain="rhetoric_structure",
        topology="polarity_ray_1d",
        low_pole="Qualitative Relational Description",
        high_pole="Exact Quantitative / Unit-Parameterized Specification",
        items=tuple(qnt_items),
        detailed_description=(
            "Discovered by hypothesis-testing `unidentified_residual_02` (`0.838` 3-family OOF AUROC; `SO(2)` Cayley "
            "rotation injects concrete numeric hardware parameters such as `1000 Hz`). Pairs describe identical "
            "physical/computational facts with vs. without exact numeric parameters and units."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 9. Micro-Phrase Constituent Rotor (`structural_phrase_constituent_rotor` — grounded from `unidentified_token_rotor_01`)
    #    and Macro-Clause Thematic Argument Rotor (`structural_clause_thematic_rotor` — grounded from `unidentified_token_rotor_02`)
    sub_s0 = [
        ("Before daybreak, the senior navigator calibrated the brass sextant beside the wet binnacle.",
         "the senior", "senior", "navigator", "calibrated"),
        ("During spring tides, coastal currents scour loose gravel bars along the narrow inlet.",
         "along the", "loose", "bars", "scour"),
        ("Under high vacuum, heated tungsten filaments emit thermal electrons toward the biased anode.",
         "Under high", "heated", "filaments", "emit"),
        ("Throughout winter, massive alpine glaciers grind granite bedrock into fine suspended silt.",
         "into fine", "massive", "glaciers", "grind"),
    ]
    sub_s1 = [
        ("Before commit, the storage engine flushes dirty write pages into the sequential log.",
         "into the", "dirty", "pages", "flushes"),
        ("Under cleanroom rules, visiting technicians wear conductive wrist straps near exposed trays.",
         "near exposed", "conductive", "straps", "wear"),
        ("Without hesitation, Inspector Clara unlocked the heavy cedar box behind the library wall.",
         "behind the", "heavy", "box", "unlocked"),
        ("Every midnight, automated cron jobs rotate encrypted backup snapshots onto archival buckets.",
         "onto archival", "encrypted", "snapshots", "rotate"),
    ]
    phr_items: List[ConceptItem] = []
    role_meta = [
        (0, "Phase 0: Determiner / Preposition Specifier", 0.0),
        (1, "Phase 1: Pre-Head Modifier / Adjective", 0.5 * math.pi),
        (2, "Phase 2: NP Head Noun Completion", math.pi),
        (3, "Phase 3: Finite Transitive Verb Pivot", -0.5 * math.pi),
    ]
    for sp_i, rows in ((0, sub_s0), (1, sub_s1)):
        for full_t, f_det, f_mod, f_head, f_verb in rows:
            for cid, lbl, ang in role_meta:
                foc = (f_det, f_mod, f_head, f_verb)[cid]
                xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
                phr_items.append(ConceptItem(full_t, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="structural_phrase_constituent_rotor",
        title="4-Phase Micro-Phrase Constituent Cycle (Specifier -> Pre-Head Modifier -> Head Noun -> Verb)",
        domain="structural",
        topology="hollow_ring_so2",
        low_pole="Nominal Head / Object Completion",
        high_pole="Finite Verb / Pre-Head Specifier",
        items=tuple(phr_items),
        detailed_description=(
            "Grounded from `unidentified_token_rotor_01` (`omega_rot = 0.352`, `kappa_rad = 1.611`, `83.03x` causal "
            "rank-2 knockout KL specificity on `Qwen3-0.6B`; `0.967` OOF AUROC on `Modifier vs. Head Noun`, `1.000` on "
            "`Verb vs. Object` across 3 families). Tracks fast intra-phrase constituent assembly orthogonal to static POS."
        ),
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
        scrub_syntax=False,
    ))

    thm_s0 = [
        ("Before daybreak, the senior navigator calibrated the brass sextant beside the wet binnacle.",
         "Before daybreak", "senior navigator", "calibrated", "wet binnacle"),
        ("During spring tides, coastal currents scour loose gravel bars along the narrow inlet.",
         "During spring tides", "coastal currents", "scour", "narrow inlet"),
        ("Under high vacuum, heated tungsten filaments emit thermal electrons toward the biased anode.",
         "Under high vacuum", "tungsten filaments", "emit", "biased anode"),
        ("Throughout winter, massive alpine glaciers grind granite bedrock into fine suspended silt.",
         "Throughout winter", "alpine glaciers", "grind", "suspended silt"),
    ]
    thm_s1 = [
        ("Before commit, the storage engine flushes dirty write pages into the sequential log.",
         "Before commit", "storage engine", "flushes", "sequential log"),
        ("Under cleanroom rules, visiting technicians wear conductive wrist straps near exposed trays.",
         "Under cleanroom rules", "visiting technicians", "wear", "exposed trays"),
        ("Without hesitation, Inspector Clara unlocked the heavy cedar box behind the library wall.",
         "Without hesitation", "Inspector Clara", "unlocked", "library wall"),
        ("Every midnight, automated cron jobs rotate encrypted backup snapshots onto archival buckets.",
         "Every midnight", "cron jobs", "rotate", "archival buckets"),
    ]
    thm_items: List[ConceptItem] = []
    thm_meta = [
        (0, "Phase 0: Clause-Initial Frame / Adverbial", -0.40 * math.pi),
        (1, "Phase 1: Grammatical Subject / Agent NP", -0.62 * math.pi),
        (2, "Phase 2: Main Transitive Predicate Verb", 0.33 * math.pi),
        (3, "Phase 3: Post-Verbal Object & Oblique Closure", 0.88 * math.pi),
    ]
    for sp_i, rows in ((0, thm_s0), (1, thm_s1)):
        for full_t, f0, f1, f2, f3 in rows:
            for cid, lbl, ang in thm_meta:
                foc = (f0, f1, f2, f3)[cid]
                xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
                thm_items.append(ConceptItem(full_t, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="structural_clause_thematic_rotor",
        title="4-Phase Macro-Clause Thematic Argument Cycle (Frame -> Subject -> Verb -> Oblique Closure)",
        domain="structural",
        topology="hollow_ring_so2",
        low_pole="Subject / Post-Verbal Oblique Closure",
        high_pole="Main Transitive Predicate Pivot",
        items=tuple(thm_items),
        detailed_description=(
            "Grounded from `unidentified_token_rotor_02` (`omega_rot = 0.214`, `3-family zero-shot bridge r_1d = 0.696`, "
            "`7.69x` Qwen3 / `3.84x` SmolLM causal knockout KL; `0.982` Head-vs-Verb, `0.782` Frame-vs-End, yet invariant "
            "to internal NP `Modifier vs. Head Noun` `0.594`). Tracks macro-clause thematic slot progression."
        ),
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
        scrub_syntax=False,
    ))

    return specs
