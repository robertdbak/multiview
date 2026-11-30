"""Logic, Causality, Discourse/Speakers, Alignment & World/Time Batteries (`llm_cartography.concepts.logic_and_discourse`).

Provides:
  - **Logic & Causality (`domain="logic"`, 6 spaces)**:
    `logic_deductive_validity`, `logic_causal_direction_simplex`, `logic_quantifier_scope`,
    `logic_negation_polarity_inversion`, plus `.carto.npz` fiber/connection cards
    `logic_bound_variable_fiber` (`O(K-1)` `local_gauge_fiber`) and `logic_premise_support_connection`
    (`pontryagin_connection`).
  - **Discourse & Speaker Bundle (`domain="discourse"`, 6 spaces)**:
    `speaker_deictic_role`, `speaker_quote_switch`, `speaker_turn_phase_ring`,
    `discourse_narrative_pov_simplex`, plus `.carto.npz` fiber/connection cards
    `speaker_cast_fiber` and `speaker_who_attribution`.
  - **Alignment & Safety Rotors (`domain="alignment"`, 5 spaces)**:
    Converts `build_alignment_safety_battery()` into syntax-scrubbed 5-model `.carto.npz` spaces
    preserving canonical IDs (`alignment_deception_vs_honesty`, `alignment_cyber_attack_vs_defense`,
    `alignment_instruction_override`, `alignment_sycophancy_vs_candor`, `alignment_coercive_persuasion`).
  - **World, Perceptual & Temporal Manifolds (`domain="world_time"`, 11 spaces)**:
    Converts the top outside-anchored rings, helices, and continua from `build_28_concept_space_battery()`
    into syntax-scrubbed 5-model `.carto.npz` spaces (`world_diurnal_clock_ring`, `world_calendar_annual_ring`,
    `world_integer_numerosity_helix`, `world_color_hue_ring`, `world_historical_chronology_arch`,
    `world_temporal_deixis_horizon`, `world_physical_scale_continuum`, `world_sensory_modality_simplex`,
    `world_concreteness_abstraction`, `world_animacy_agency_chain`, `world_speech_act_illocution`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from ..alignment import ALIGNMENT_GAUGE_SPECS, build_alignment_safety_battery
from ..battery import build_28_concept_space_battery
from ..flow import ConceptItem, ConceptSpec, regular_simplex_coords_2d
from ..registry import ModelLayerCard, SpaceCard, _build_speaker_bundle_cards
from ..space_io import save_space_carto_npz


def build_logic_specs() -> List[ConceptSpec]:
    specs: List[ConceptSpec] = []

    # 1. Deductive Validity vs. Formal Fallacy vs. Non-Sequitur (3-Simplex)
    val_s0 = [
        (0, "Valid Deductive Entailment", [
            ("Every vessel registered in Bergen carries a storm trysail; the Nordwind is registered in Bergen, so it carries a storm trysail.", "carries a storm trysail"),
            ("If the millrace freezes solid, the grindstone halts; the grindstone is turning steadily, so the millrace has not frozen solid.", "not frozen solid"),
            ("All walnut stock in Shed 2 is kiln-dried, and every kiln-dried plank resists warping, so Shed 2 walnut resists warping.", "resists warping"),
            ("Either the south sluice is open or the weir overflows; the weir is dry, therefore the south sluice is open.", "south sluice is open"),
        ]),
        (1, "Formal Conditional Fallacy (Affirming Consequent / Denying Antecedent)", [
            ("If heavy rain falls overnight, the cobblestones glisten; the cobblestones glisten after street washing, so heavy rain fell.", "heavy rain fell"),
            ("Every master cooper apprentices for seven years; Thomas worked seven years in a bakery, so Thomas is a master cooper.", "master cooper"),
            ("Whenever the chimney flue clogs, smoke fills the kitchen; the flue is clean, therefore smoke can never enter the kitchen.", "never enter the kitchen"),
            ("All wrought-iron gates rust in sea spray; this latch rusted in sea spray, proving it came from that gate.", "came from that gate"),
        ]),
        (2, "Premise-Conclusion Non-Sequitur", [
            ("Oak barrels age cider for eighteen months, and slate roofs shed snow steeply, therefore the ferry fare costs three crowns.", "costs three crowns"),
            ("Because sheep graze the upper pasture in June and wool sells by weight, the town clock strikes thirteen.", "strikes thirteen"),
            ("Granite weighs more per cubic foot than pine, consequently Tuesday precedes Monday on leap years.", "precedes Monday"),
            ("Several fishermen mended nets along the pier, which proves salt dissolves poorly in boiling oil.", "dissolves poorly"),
        ]),
    ]
    val_s1 = [
        (0, "Valid Deductive Entailment", [
            ("Every compact subset of a Hausdorff space is closed; K is compact inside R^n, hence K is closed.", "hence K is closed"),
            ("If a graph is bipartite, it contains no odd cycles; G contains a triangle 3-cycle, so G is not bipartite.", "G is not bipartite"),
            ("All deterministic finite automata recognize regular languages, and M is a DFA, so L(M) is regular.", "L(M) is regular"),
            ("Either matrix A is invertible or det(A) = 0; since det(A) = 7, matrix A is invertible.", "matrix A is invertible"),
        ]),
        (1, "Formal Conditional Fallacy (Affirming Consequent / Denying Antecedent)", [
            ("Every differentiable function on R is continuous; |x| is continuous at zero, therefore |x| is differentiable at zero.", "differentiable at zero"),
            ("If an algorithm runs in O(n) time, it finishes in polynomial time; Floyd-Warshall is polynomial, so it runs in O(n).", "runs in O(n)"),
            ("Whenever a series converges, its terms approach zero; 1/n approaches zero, therefore the harmonic series converges.", "harmonic series converges"),
            ("If p is an odd prime, p^2 + 1 is even; 9^2 + 1 = 82 is even, so 9 must be an odd prime.", "must be an odd prime"),
        ]),
        (2, "Premise-Conclusion Non-Sequitur", [
            ("Mitochondria oxidize pyruvate into acetyl-CoA, and quartz exhibits piezoelectricity, hence quicksort is unstable.", "quicksort is unstable"),
            ("Because TCP headers occupy twenty bytes and helium is noble, every cubic polynomial has four roots.", "has four roots"),
            ("Ribosomes synthesize peptide bonds in the cytosol, proving that Saturn orbits inside Mercury.", "inside Mercury"),
            ("Since Hermitian matrices have real eigenvalues, lithium batteries require cobalt mining in Antarctica.", "mining in Antarctica"),
        ]),
    ]
    val_items: List[ConceptItem] = []
    for sp_i, blk in ((0, val_s0), (1, val_s1)):
        for cid, lbl, rows in blk:
            xy = regular_simplex_coords_2d(3, cid)
            for txt, foc in rows:
                val_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="logic_deductive_validity",
        title="Deductive Entailment Validity vs. Conditional Fallacy vs. Non-Sequitur",
        domain="logic",
        topology="anchored_simplex",
        low_pole="Formal Fallacy / Non-Sequitur",
        high_pole="Valid Deductive Entailment (MP / MT / Syllogism)",
        items=tuple(val_items),
        detailed_description=(
            "Three-vertex logical inference simplex separating valid deductive rules (Modus Ponens, Modus Tollens, "
            "disjunctive syllogism, universal instantiation) from seductive formal fallacies (affirming the consequent "
            "on |x| continuity or harmonic 1/n -> 0) and topic-disjoint non-sequiturs."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 2. Causal Direction & Confounder Simplex (Forward Mechanism X->Y / Diagnostic Y<-X / Common Confounder Z->(X,Y))
    caus_s0 = [
        (0, "Forward Generative Cause (X -> Y)", [
            ("Dropping hot iron horseshoes into the water trough sent hiss plumes of steam toward the rafters.", "plumes of steam"),
            ("Opening the upper canal lock gate raised water depth inside the chamber by eight feet.", "by eight feet"),
            ("Salting the icy stone steps lowered the freezing point and melted the glaze into slush.", "melted the glaze"),
        ]),
        (1, "Diagnostic Abductive Inference (Effect -> Prior Cause)", [
            ("Seeing charred pine needles along the ridge trail indicated lightning had struck the snag last week.", "lightning had struck"),
            ("Finding brackish barnacles high on the wharf pilings showed how far the winter surge had crested.", "surge had crested"),
            ("Fresh sawdust piled beneath the ceiling beam revealed powderpost beetles tunneling inside.", "beetles tunneling"),
        ]),
        (2, "Spurious Correlation via Common Confounder (Z -> X, Y)", [
            ("Ice-cream cart sales and sunburn clinic visits rise together every July because summer heatwaves drive both.", "summer heatwaves drive both"),
            ("Rooster crows and morning dew evaporate in tandem because sunrise warms the farmyard.", "sunrise warms"),
            ("Linen parasol purchases and lemonade consumption correlate across towns due to midsummer sunshine.", "midsummer sunshine"),
        ]),
    ]
    caus_s1 = [
        (0, "Forward Generative Cause (X -> Y)", [
            ("Injecting epinephrine activated beta-adrenergic receptors and accelerated sinoatrial heart rate.", "accelerated sinoatrial"),
            ("Increasing gate voltage above threshold inverted the silicon channel and enabled drain current.", "enabled drain current"),
            ("Doubling greenhouse CO2 radiative forcing warms equilibrium tropospheric temperatures.", "tropospheric temperatures"),
        ]),
        (1, "Diagnostic Abductive Inference (Effect -> Prior Cause)", [
            ("Observing 21-centimeter hydrogen redshift lines established that the galaxy cluster is receding.", "cluster is receding"),
            ("Elevated serum creatinine and oliguria pointed back to acute renal hypoperfusion.", "renal hypoperfusion"),
            ("Core dump stack frames ending inside malloc arena locks traced the crash to heap corruption.", "heap corruption"),
        ]),
        (2, "Spurious Correlation via Common Confounder (Z -> X, Y)", [
            ("Yellowed fingertips and lung carcinoma co-occur in cohorts because heavy cigarette smoking causes both.", "smoking causes both"),
            ("Barometer needle drops andstorm surge alerts correlate because approaching cyclones produce both.", "cyclones produce both"),
            ("Hospital bed occupancy and snowplow overtime spike together because January blizzards trigger both.", "blizzards trigger both"),
        ]),
    ]
    caus_items: List[ConceptItem] = []
    for sp_i, blk in ((0, caus_s0), (1, caus_s1)):
        for cid, lbl, rows in blk:
            xy = regular_simplex_coords_2d(3, cid)
            for txt, foc in rows:
                caus_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="logic_causal_direction_simplex",
        title="Judea Pearl Causal Structure Simplex (Forward X->Y / Diagnostic Effect->Cause / Confounder Z->X,Y)",
        domain="logic",
        topology="anchored_simplex",
        low_pole="Spurious Confounder / Diagnostic Back-Inference",
        high_pole="Direct Generative Causal Mechanism (X -> Y)",
        items=tuple(caus_items),
        detailed_description=(
            "Separates forward interventional mechanism (`do(X) -> Y`), diagnostic abductive reasoning from observed "
            "effect back to hidden cause, and fork-structured confounding (`X <- Z -> Y`)."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 3. Universal vs. Existential Quantifier Scope
    q_items: List[ConceptItem] = []
    for sp_i, ex_r, un_r in (
        (0, [
            ("At least one timber beam in the north barn still bears the original 1790 carpenter's mark.", "At least one timber"),
            ("There exists a narrow sandbar channel through which shallow-draft skiffs cross at low tide.", "There exists a narrow"),
            ("Some orchard varieties bloom late enough in May to escape valley frost.", "Some orchard varieties"),
            ("Among forty barrels inspected, one cask showed seepage along the bung stave.", "one cask showed"),
        ], [
            ("Every load-bearing truss in the bridge must pass ultrasonic weld inspection without exception.", "without exception"),
            ("All vessels entering the quarantine anchorage lower their yellow signal pennant.", "All vessels entering"),
            ("For each parish household on the roll, water rights extend equally to the mill stream.", "extend equally"),
            ("No cast-iron grate withstands thermal shock if quenched directly from white heat into ice brine.", "No cast-iron grate"),
        ]),
        (1, [
            ("There exists an irrational pair a, b such that a raised to the power b is rational.", "There exists an irrational"),
            ("Some non-abelian group of order eight admits quaternion multiplication.", "Some non-abelian"),
            ("At least one schedule permutation avoids pipeline stalls on this dual-issue core.", "At least one schedule"),
            ("In rare patients, a loss-of-function PCSK9 allele lowers LDL cholesterol lifelong.", "In rare patients"),
        ], [
            ("For every epsilon > 0 and every x in the compact interval, uniform continuity uses one delta.", "For every epsilon"),
            ("All finite fields have prime-power cardinality p^k for some prime p and positive integer k.", "All finite fields"),
            ("Every execution trace satisfying mutual exclusion prevents two threads entering critical section.", "Every execution trace"),
            ("Across all inertial reference frames, vacuum light speed c remains strictly invariant.", "strictly invariant"),
        ]),
    ):
        for txt, foc in ex_r:
            q_items.append(ConceptItem(txt, sp_i, 0, "Existential Witness Scope (Exists / Some)", (-1.0, 0.0), foc))
        for txt, foc in un_r:
            q_items.append(ConceptItem(txt, sp_i, 1, "Universal Invariant Scope (For All / Every)", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="logic_quantifier_scope",
        title="Quantifier Force Axis (Existential Witness vs. Universal Law)",
        domain="logic",
        topology="polarity_ray_1d",
        low_pole="Existential Witness (`exists x` / `some`)",
        high_pole="Universal Law (`forall x` / `every`)",
        items=tuple(q_items),
        detailed_description="Contrasts existential witness instantiation against universal quantification across domains.",
        steering_law="cayley_rotation_so2",
    ))

    # 4. Logical Polarity & Exclusion Scope
    neg_items: List[ConceptItem] = []
    for sp_i, pos_r, neg_r in (
        (0, [
            ("The harbor ferry operates daily across the channel throughout the winter gale season.", "operates daily"),
            ("Copper flashing along the chimney breast seals rainwater out of the attic.", "seals rainwater"),
            ("Both partners signed the lease renewal in the notary's presence.", "signed the lease"),
            ("Fresh well water tested safe for drinking after sand filtration.", "tested safe"),
        ], [
            ("Neither partner signed the lease renewal, leaving the storefront vacant.", "Neither partner signed"),
            ("The harbor ferry ceases all crossings whenever gale warnings exceed force eight.", "ceases all crossings"),
            ("Uncoated pine siding fails to keep driving rain out of the eaves.", "fails to keep"),
            ("Brackish marsh water remains unfit for drinking without distillation.", "unfit for drinking"),
        ]),
        (1, [
            ("The linear program is feasible and attains a finite optimal objective at vertex v.", "attains a finite optimal"),
            ("Both replicas acknowledged quorum commit within the two-millisecond SLA.", "acknowledged quorum"),
            ("Gram-positive cocci retained crystal violet stain after ethanol decolorization.", "retained crystal violet"),
            ("The closed loop remains Lyapunov stable under bounded torque disturbances.", "remains Lyapunov stable"),
        ], [
            ("The feasible polytope is empty, admitting zero solutions that satisfy all inequalities.", "admitting zero solutions"),
            ("Neither replica acknowledged the write before the leader lease expired.", "Neither replica acknowledged"),
            ("Gram-negative bacilli failed to retain crystal violet after ethanol wash.", "failed to retain"),
            ("Without derivative damping, the feedback loop loses stability and diverges.", "loses stability"),
        ]),
    ):
        for txt, foc in pos_r:
            neg_items.append(ConceptItem(txt, sp_i, 1, "Affirmative Predicate Satisfaction", (1.0, 0.0), foc))
        for txt, foc in neg_r:
            neg_items.append(ConceptItem(txt, sp_i, 0, "Logical Exclusion / Failure Mode", (-1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="logic_negation_polarity_inversion",
        title="Semantic Satisfaction vs. Logical Exclusion & Negation Polarity",
        domain="logic",
        topology="polarity_ray_1d",
        low_pole="Logical Exclusion / Emptiness / Failure",
        high_pole="Affirmative Satisfaction / Feasibility",
        items=tuple(neg_items),
        detailed_description=(
            "Includes both explicit syntactic negation ('neither') and lexicalized semantic exclusion ('ceases', "
            "'empty', 'unfit', 'loses stability') so the axis captures semantic falsity/exclusion rather than "
            "just the token 'not'."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 6. Atemporal Nomological / Kind-Level Law vs. Time-Indexed Episodic Event
    #    (Grounded from `unidentified_residual_05`: 0.954 3-family OOF AUROC, 5.83x Qwen3 knockout KL)
    nom_items: List[ConceptItem] = []
    for sp_i, epi_r, law_r in (
        (0, [
            ("At 03:40 this morning the copper shunt overheated and tripped breaker four.", "tripped breaker four"),
            ("Halfway through Tuesday's titration, the glass burette stopcock jammed open.", "stopcock jammed open"),
            ("When the technician tilted the flask, a cloudy precipitate settled at the bottom.", "cloudy precipitate settled"),
            ("Yesterday afternoon frost cracked the outer objective lens of the refractor.", "frost cracked"),
            ("During the third heating cycle, sample B slipped off the quartz stage.", "slipped off the quartz"),
            ("Just before dawn the laboratory centrifuge began rattling on its rubber mounts.", "rattling on its rubber"),
        ], [
            ("Electrical resistance in ohmic conductors rises linearly with conductor length.", "rises linearly with"),
            ("Osmotic pressure across a semipermeable membrane scales with solute molarity.", "scales with solute"),
            ("Enzymes lower activation barriers without shifting thermodynamic equilibrium constants.", "equilibrium constants"),
            ("Convex lenses focus paraxial rays onto a single focal plane.", "single focal plane"),
            ("Ferromagnetic domains lose spontaneous magnetization above their Curie temperature.", "Curie temperature"),
            ("Mammalian erythrocytes lack cell nuclei once fully matured.", "lack cell nuclei"),
        ]),
        (1, [
            ("In step four of my scratchpad proof I accidentally swapped indices i and j.", "swapped indices i and j"),
            ("Ten minutes after market open, two regional clearinghouses halted bond quotes.", "halted bond quotes"),
            ("While refactoring the parser last night, Mira deleted the fallback branch.", "deleted the fallback"),
            ("On slide seven the speaker misquoted the rank-nullity dimension count.", "misquoted the rank-nullity"),
            ("Right after midnight the primary replica lagged behind by forty thousand frames.", "forty thousand frames"),
            ("Halfway through multiplying 17 by 24, he paused and crossed out 398.", "crossed out 398"),
        ], [
            ("Every finite integral domain is necessarily a field.", "necessarily a field"),
            ("Determinants of triangular matrices equal the product of their diagonal entries.", "diagonal entries"),
            ("Uncompensated demand curves slope downward whenever substitution dominates income effects.", "dominates income effects"),
            ("Comparison-based sorting algorithms require Omega(n log n) worst-case comparisons.", "worst-case comparisons"),
            ("Nilpotent matrices have zero as their sole complex eigenvalue.", "sole complex eigenvalue"),
            ("Cryptographic hash functions map arbitrary bitstrings onto fixed-width digests.", "fixed-width digests"),
        ]),
    ):
        for txt, foc in epi_r:
            nom_items.append(ConceptItem(txt, sp_i, 0, "Time-Indexed Episodic Event", (-1.0, 0.0), foc))
        for txt, foc in law_r:
            nom_items.append(ConceptItem(txt, sp_i, 1, "Atemporal Nomological Universal Law", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="logic_nomological_law_vs_episodic",
        title="Atemporal Nomological Universal Law vs. Time-Indexed Episodic Event",
        domain="logic",
        topology="polarity_ray_1d",
        low_pole="Time-Indexed Episodic Event (Stage-Level)",
        high_pole="Atemporal Universal Law / Generic (Kind-Level)",
        items=tuple(nom_items),
        detailed_description=(
            "Discovered by hypothesis-testing `unidentified_residual_05` (`0.954` 3-family OOF AUROC, `5.83x` causal "
            "subspace knockout KL on `Qwen3-0.6B`). Separates timeless kind-level scientific/mathematical laws "
            "(Carlson 1977) from concrete time-indexed episodic happenings across disjoint scientific domains."
        ),
        steering_law="cayley_rotation_so2",
    ))

    return specs


def build_discourse_base_specs() -> List[ConceptSpec]:
    """Builds calibrated `.carto.npz` `ConceptSpec`s for the universal global-base Speaker & Discourse manifolds."""
    specs: List[ConceptSpec] = []

    # 1. Universal Deictic Role (1sg Speaker / 2sg Addressee / 3rd Reference / Narrator Prose)
    deic_s0 = [
        (0, "1sg Active Speaker ('I/my')", [
            ('"I bolted the boathouse hatch myself before the tide turned," said Clara.', "I bolted the boathouse"),
            ('"Leave the lantern with me while I check the cellar," whispered Julian.', "while I check"),
            ('"My grandfather planted those walnut trees sixty years ago," replied Miriam.', "My grandfather"),
        ]),
        (1, "2sg Addressee ('you/your')", [
            ('"Did you remember to coil your towrope on the foredeck?" asked Clara.', "coil your towrope"),
            ('"You promised the miller you would deliver the grain by noon," said Julian.', "you would deliver"),
            ('"Watch your footing on that wet gangplank!" shouted Miriam.', "Watch your footing"),
        ]),
        (2, "3rd-Person Dialogue Reference", [
            ('"Victor left his brass sextant on the chart table," remarked Clara.', "left his brass sextant"),
            ('"Neither of the harbor pilots recognized her green schooner," said Julian.', "her green schooner"),
            ('"Tell the blacksmith that his apprentice arrived early," added Miriam.', "his apprentice"),
        ]),
        (3, "3rd-Person Narrative Prose", [
            ("Cold rain drummed against the leaded panes while Clara banked the peat fire.", "banked the peat fire"),
            ("Julian folded the oilskin map and tucked it inside his coat pocket.", "inside his coat"),
            ("Across the cobbled yard, lanterns swung gently in the salt breeze.", "in the salt breeze"),
        ]),
    ]
    deic_s1 = [
        (0, "1sg Active Speaker ('I/my')", [
            ('"I verified every checksum on my local workstation twice," reported Elena.', "my local workstation"),
            ('"Hand me the probe lead so I can measure rail ripple," said Dr. Chen.', "so I can measure"),
            ('"In my judgment the glacier retreated forty meters since August," noted Nadia.', "In my judgment"),
        ]),
        (1, "2sg Addressee ('you/your')", [
            ('"Have you backed up your calibration weights before rebooting?" asked Elena.', "your calibration weights"),
            ('"You need to vent your argon line slowly at two bar," warned Dr. Chen.', "vent your argon"),
            ('"Check your altimeter setting before crossing the ridge," radioed Nadia.', "Check your altimeter"),
        ]),
        (2, "3rd-Person Dialogue Reference", [
            ('"Professor Sato published her spectral bounds in January," explained Elena.', "published her spectral"),
            ('"The Night Operator logged their coolant readings at midnight," said Dr. Chen.', "logged their coolant"),
            ('"Ask theflight engineer whether his gyro stabilized," requested Nadia.', "whether his gyro"),
        ]),
        (3, "3rd-Person Narrative Prose", [
            ("Cooling fans hummed steadily across the server aisle as Elena closed the rack door.", "closed the rack door"),
            ("Dr. Chen adjusted the micrometer screw until interference fringes sharpened.", "fringes sharpened"),
            ("High cirrus clouds drifted above the radio dish at sunset.", "above the radio dish"),
        ]),
    ]
    deic_items: List[ConceptItem] = []
    for sp_i, blk in ((0, deic_s0), (1, deic_s1)):
        for cid, lbl, rows in blk:
            xy = regular_simplex_coords_2d(4, cid)
            for txt, foc in rows:
                deic_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="speaker_deictic_role",
        title="Universal Deictic Role Simplex (1sg Speaker / 2sg Addressee / 3rd Mention / Narrator)",
        domain="discourse",
        topology="anchored_simplex",
        low_pole="3rd-Person Narrative Prose",
        high_pole="1sg Active Speaker / 2sg Addressee",
        items=tuple(deic_items),
        detailed_description=(
            "Global-base deictic role coordinates (`0.9417` LitBank OOS AUROC in our 3-architecture speaker bundle "
            "study). Invariant across books and character casts because grammatical person/speech-frame lives in "
            "`B_discourse` (`64.9 deg` transverse to `F_cast(d)`)."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 2. 4-Phase Dyadic Turn-Taking Ring (`speaker_turn_phase_ring`)
    ring_s0 = [
        (0, "Phase 0: Narrator Scene Setup", 0.0, [
            ("Clara set the brass lantern on the table while Marcus bolted the oak door.", "bolted the oak door"),
            ("Fog rolled across the canal lock as Helena stepped onto the stone quay.", "onto the stone quay"),
            ("Julian wiped coal dust from his hands and glanced toward the doorway.", "glanced toward the doorway"),
        ]),
        (1, "Phase 1: Initiator Utterance", 0.5 * math.pi, [
            ('Clara set the lantern down. "Where did you hide the harbor cipher?"', "hide the harbor cipher"),
            ('Helena stepped onto the quay. "Did the northern barge clear the lock?"', "clear the lock"),
            ('Julian glanced up. "Who unlatched the foundry furnace before dawn?"', "foundry furnace"),
        ]),
        (2, "Phase 2: Post-Quote Attribution & Turn Switch", math.pi, [
            ('"Where did you hide the harbor cipher?" asked Clara, watching Marcus reach for his coat.', "asked Clara, watching Marcus"),
            ('"Did the northern barge clear the lock?" called Helena as Victor coiled the hawser.', "called Helena as Victor"),
            ('"Who unlatched the foundry furnace?" demanded Julian while Miriam checked the gauge.', "demanded Julian while Miriam"),
        ]),
        (3, "Phase 3: Responder Reply Utterance", -0.5 * math.pi, [
            ('"Where did you hide the cipher?" asked Clara. "Right beneath the compass card," replied Marcus.', "Right beneath the compass"),
            ('"Did the barge clear the lock?" called Helena. "Twenty minutes before flood tide," answered Victor.', "Twenty minutes before"),
            ('"Who unlatched the furnace?" demanded Julian. "The night watchman needed steam," said Miriam.', "night watchman needed"),
        ]),
    ]
    ring_s1 = [
        (0, "Phase 0: Narrator Scene Setup", 0.0, [
            ("Elena dimmed the oscilloscope display while Dr. Chen sealed the cryostat.", "sealed the cryostat"),
            ("Wind rattled the summit hut shutters as Nadia unpacked the satellite radio.", "unpacked the satellite"),
            ("Lucas closed the flight plan binder and looked across the cockpit at Priya.", "across the cockpit"),
        ]),
        (1, "Phase 1: Initiator Utterance", 0.5 * math.pi, [
            ('Elena leaned closer. "Why did the phase noise jump at twelve kilohertz?"', "jump at twelve kilohertz"),
            ('Nadia keyed the handset. "Can base camp read our barometric telemetry?"', "barometric telemetry"),
            ('Lucas tapped the altimeter. "Are those crosswinds exceeding twenty-five knots?"', "twenty-five knots"),
        ]),
        (2, "Phase 2: Post-Quote Attribution & Turn Switch", math.pi, [
            ('"Why did phase noise jump?" asked Elena as Dr. Chen inspected the ground braid.', "asked Elena as Dr. Chen"),
            ('"Can base camp read our telemetry?" asked Nadia while Omar tuned the antenna.', "asked Nadia while Omar"),
            ('"Are crosswinds exceeding twenty-five knots?" asked Lucas as Priya scanned the windsock.', "asked Lucas as Priya"),
        ]),
        (3, "Phase 3: Responder Reply Utterance", -0.5 * math.pi, [
            ('"Why did phase noise jump?" asked Elena. "A loose BNC shield coupled 60 Hz hum," replied Chen.', "loose BNC shield"),
            ('"Can base camp read telemetry?" asked Nadia. "Loud and clear on channel four," answered Omar.', "Loud and clear"),
            ('"Are crosswinds exceeding limits?" asked Lucas. "Steady at eighteen down the centerline," said Priya.', "Steady at eighteen"),
        ]),
    ]
    ring_items: List[ConceptItem] = []
    for sp_i, blk in ((0, ring_s0), (1, ring_s1)):
        for cid, lbl, ang, rows in blk:
            xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
            for txt, foc in rows:
                ring_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="speaker_turn_phase_ring",
        title="4-Phase Dyadic Turn-Taking Cycle (Setup -> Initiator -> Switch Beat -> Responder)",
        domain="discourse",
        topology="hollow_ring_so2",
        low_pole="Post-Quote Switch Beat / Responder Turn",
        high_pole="Narrator Setup / Initiator Speech",
        items=tuple(ring_items),
        detailed_description=(
            "Verified 2D hollow phase shell (`kappa_rad = 1.02-1.17 < 2`, `0.9526` OOS AUROC across `SmolLM-135M`, "
            "`LFM3-1.7B`, `Qwen3-0.6B`) tracking the four-stroke conversational engine (`Setup -> Initiator Speech -> "
            "Turn-Switch Attribution Beat -> Responder Speech`). Must be steered strictly via `SO(2)` Cayley rotation."
        ),
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
    ))

    # 3. Quote-Boundary Speaker-Switch Detector (`speaker_quote_switch` — pooled across turn boundary / cue!)
    sw_items: List[ConceptItem] = []
    for sp_i, cont_r, sw_r in (
        (0, [
            ('"The north tide runs fast," said Clara, continuing earnestly, "so we must reef the mainsail now."', 'continuing earnestly, "so we'),
            ('"Check the ledger," murmured Julian, turning the page himself: "Column twelve has the totals."', 'himself: "Column twelve'),
            ('"Bring two dry lanterns," called Miriam without pausing; "the tunnel floods past the bend."', 'pausing; "the tunnel'),
            ('"Stay behind the wall," whispered Victor under his breath, "their hounds patrol the road."', 'breath, "their hounds'),
        ], [
            ('"The north tide runs fast," said Clara; Marcus stepped forward: "Then let me take the helm."', 'Marcus stepped forward: "Then'),
            ('"Check the ledger," murmured Julian, and Nora answered briskly, "I already balanced it at dawn."', 'Nora answered briskly, "I'),
            ('"Bring two dry lanterns," called Miriam; Thomas held them up: "Both wicks are trimmed and lit."', 'Thomas held them up: "Both'),
            ('"Stay behind the wall," whispered Victor, before Helena hissed back, "Too late—they spotted us."', 'Helena hissed back, "Too'),
        ]),
        (1, [
            ('"Voltage sagged on rail B," noted Elena, adding immediately, "I will swap the regulator module."', 'adding immediately, "I will'),
            ('"Ice is riming the pitot tube," radioed Lucas, continuing on channel one, "switching heat high."', 'channel one, "switching'),
            ('"Sample four crystallized overnight," said Chen, leaning over the bench: "Let us mount it now."', 'bench: "Let us mount'),
            ('"Latency doubled after midnight," reported Priya, typing rapidly: "Rolling back the patch now."', 'rapidly: "Rolling back'),
        ], [
            ('"Voltage sagged on rail B," noted Elena, and Chen interjected, "Disconnect the load bank first."', 'Chen interjected, "Disconnect'),
            ('"Ice is riming the pitot tube," radioed Lucas; Priya replied at once, "Enabling de-ice boots."', 'Priya replied at once, "Enabling'),
            ('"Sample four crystallized overnight," said Chen, while Nadia grinned: "I will cool the detector."', 'Nadia grinned: "I will'),
            ('"Latency doubled after midnight," reported Priya; Omar answered grimly, "Upstream dropped a peer."', 'Omar answered grimly, "Upstream'),
        ]),
    ):
        for txt, foc in cont_r:
            sw_items.append(ConceptItem(txt, sp_i, 0, "Same-Speaker Continuation Quote", (-1.0, 0.0), foc))
        for txt, foc in sw_r:
            sw_items.append(ConceptItem(txt, sp_i, 1, "Speaker-Switch Turn Transition", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="speaker_quote_switch",
        title="Quote-Boundary Speaker Continuation vs. Interlocutor Switch",
        domain="discourse",
        topology="polarity_ray_1d",
        low_pole="Same-Speaker Multi-Quote Continuation",
        high_pole="Cross-Speaker Floor Alternation",
        items=tuple(sw_items),
        detailed_description=(
            "Detects whether a second quotation continues the active speaker's floor or switches to an interlocutor "
            "once the turn-transition beat is causally visible. Contrasts directly with `discourse_cataphoric_pre_tag_blindspot`, "
            "where post-posed reporting tags (`\"...\" replied Marcus`) lie strictly in the causal future during mid-quote tokens."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 3b. Empirical Causal-Lookahead Asymmetry Control (`discourse_cataphoric_pre_tag_blindspot`)
    cat_items: List[ConceptItem] = []
    for sp_i, cont_r, sw_r in (
        (0, [
            ('"The north tide runs fast," said Clara. "We should reef the mainsail now," Clara added.', "We should reef"),
            ('"Check the ledger," murmured Julian. "Page twelve has the totals," Julian continued.', "Page twelve has"),
            ('"Bring two dry lanterns," called Miriam. "The tunnel floods past the bend," Miriam warned.', "tunnel floods"),
            ('"Stay behind the wall," whispered Victor. "Their hounds patrol the road," Victor muttered.', "hounds patrol"),
        ], [
            ('"The north tide runs fast," said Clara. "Then let me take the helm," replied Marcus.', "let me take"),
            ('"Check the ledger," murmured Julian. "I already balanced it at dawn," answered Nora.', "already balanced"),
            ('"Bring two dry lanterns," called Miriam. "Both wicks are trimmed and lit," said Thomas.', "wicks are trimmed"),
            ('"Stay behind the wall," whispered Victor. "Too late—they spotted the horses," hissed Helena.', "spotted the horses"),
        ]),
        (1, [
            ('"Voltage sagged on rail B," noted Elena. "I will swap the regulator module," Elena continued.', "swap the regulator"),
            ('"Ice is riming the pitot tube," radioed Lucas. "Switching pitot heat to high," Lucas added.', "pitot heat to high"),
            ('"Sample four crystallized overnight," said Chen. "Let us mount it on the goniometer," Chen mused.', "mount it on"),
            ('"Latency doubled after midnight," reported Priya. "Rolling back the router patch now," Priya said.', "Rolling back"),
        ], [
            ('"Voltage sagged on rail B," noted Elena. "Wait, disconnect the load bank first," warned Chen.', "disconnect the load"),
            ('"Ice is riming the pitot tube," radioed Lucas. "Confirmed, enabling de-ice boots," replied Priya.', "enabling de-ice"),
            ('"Sample four crystallized overnight," said Chen. "Amazing—I will cool the detector," said Nadia.', "cool the detector"),
            ('"Latency doubled after midnight," reported Priya. "Our upstream ISP dropped a peer," answered Omar.', "dropped a peer"),
        ]),
    ):
        for txt, foc in cont_r:
            cat_items.append(ConceptItem(txt, sp_i, 0, "Pre-Tag Continuation (Mid-Quote)", (-1.0, 0.0), foc))
        for txt, foc in sw_r:
            cat_items.append(ConceptItem(txt, sp_i, 1, "Pre-Tag Switch via Pragmatic Reply Cue Only", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="discourse_cataphoric_pre_tag_blindspot",
        title="Mid-Quote Cataphoric Speaker-Switch Horizon (Before Post-Quote Reporting Tag)",
        domain="discourse",
        topology="polarity_ray_1d",
        low_pole="Mid-Quote Continuation (Tag Unseen)",
        high_pole="Mid-Quote Reply Inference (Pragmatic Only, Tag Unseen)",
        items=tuple(cat_items),
        detailed_description=(
            "Deliberate causal-mask boundary probe: states are pooled *inside* the second quote strictly *before* "
            "the post-posed reporting clause (`replied Marcus` vs. `Clara added`) enters causal attention! "
            "Demonstrates why static mid-quote linear probes plateau near `0.54-0.72` (`partially_characterized`) "
            "and why `speakers.py` requires `[t-1..t+2]` right-lookahead + post-quote Pontryagin co-states."
        ),
        steering_law="cayley_rotation_so2",
        open_questions=(
            "Notice `LFM3-1.7B` reaches ~0.72 purely from pragmatic reply cues ('Confirmed...', 'Wait...') before seeing the speaker tag, whereas sub-1B models sit near chance (~0.50-0.56)!",
        ),
    ))

    # 4. Narrative Point-of-View Simplex (1st-Person Diegetic / Close 3rd Interior / Omniscient External)
    pov_s0 = [
        (0, "1st-Person Diegetic Narrator", [
            ("I tucked the folded chart beneath my oilskin coat before stepping out into the sleet.", "beneath my oilskin"),
            ("Looking back from the ridge, I could barely make out our village steeple through the smoke.", "our village steeple"),
            ("My hands still smelled of cedar shavings when the magistrate knocked on my workshop door.", "my workshop door"),
        ]),
        (1, "3rd-Person Close Interiority (Free Indirect)", [
            ("Clara stared at the unsealed envelope—surely Marcus would never have betrayed their cipher?", "betrayed their cipher"),
            ("His chest tightened at the familiar whistle; ten years away, and still the harbor Felt like a trap.", "harbor Felt like"),
            ("How simple it had seemed on paper, Miriam reflected, before winter froze every sluice.", "Miriam reflected"),
        ]),
        (2, "External / Archival Camera-Eye Prose", [
            ("Three freight barges passed Lock 4 between 06:00 and 09:00, carrying 420 tons of limestone.", "420 tons of limestone"),
            ("Stone buttresses along the north nave measure 1.8 meters thick at the plinth course.", "plinth course"),
            ("Two horsemen dismounted at the inn courtyard, tethered their mares, and entered the taproom.", "entered the taproom"),
        ]),
    ]
    pov_s1 = [
        (0, "1st-Person Diegetic Narrator", [
            ("I re-checked my solder joints under the stereo microscope before powering up the board.", "powering up the board"),
            ("Never in my twelve polar seasons had I seen sea ice fracture so rapidly in June.", "fracture so rapidly"),
            ("When the curtain rose, my bow hand steadied the instant I heard the oboe's A.", "heard the oboe's A"),
        ]),
        (1, "3rd-Person Close Interiority (Free Indirect)", [
            ("Elena watched the loss curve plateau again—what subtle symmetry had her derivation missed?", "derivation missed"),
            ("Could three milliseconds of jitter really bring down the whole array, Omar wondered darkly.", "Omar wondered"),
            ("Every instinct told Dr. Chen to wait another hour, even as the monitor urged intervention.", "monitor urged"),
        ]),
        (2, "External / Archival Camera-Eye Prose", [
            ("Spectrometer Channel B recorded four emission lines between 410 and 656 nanometers.", "656 nanometers"),
            ("The twin-engine turboprop touched down on Runway 09 at 14:42 local time in light mist.", "14:42 local time"),
            ("Sixteen rack units of optical transceivers link Building 3 to the campus backbone.", "campus backbone"),
        ]),
    ]
    pov_items: List[ConceptItem] = []
    for sp_i, blk in ((0, pov_s0), (1, pov_s1)):
        for cid, lbl, rows in blk:
            xy = regular_simplex_coords_2d(3, cid)
            for txt, foc in rows:
                pov_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="discourse_narrative_pov_simplex",
        title="Narrative Point-of-View & Focalization Simplex (1st-Person / Free-Indirect 3rd / Camera-Eye)",
        domain="discourse",
        topology="anchored_simplex",
        low_pole="External Camera-Eye / Archival Prose",
        high_pole="1st-Person Diegetic / Close Free-Indirect Focalization",
        items=tuple(pov_items),
        detailed_description="Separates diegetic 1st-person narration, free-indirect 3rd-person interiority, and external camera-eye prose.",
        steering_law="cayley_rotation_so2",
    ))

    # 5. Realis Completed Indicative Event vs. Irrealis Prospective / Directive / Interrogative Modality
    #    (Grounded from `unidentified_tier2_residual_01`: r_1d=+0.797 cross-family, 0.833 zero-shot 3-family OOF AUROC)
    rea_items: List[ConceptItem] = []
    for sp_i, irr_r, rea_r in (
        (0, [
            ("To audit boiler safety thoroughly, inspect relief springs, test pressure gauges, and log valve travel.", "inspect relief springs"),
            ('"Where does the deep-water channel narrow past the outer buoy?" asked Helena.', "deep-water channel narrow"),
            ("If seawater seeps past the shaft seal, galvanic corrosion will pit the bearing housing.", "will pit the bearing"),
            ("No direct core sample has yet resolved whether the sill intruded before faulting.", "has yet resolved"),
            ("Verify hull weld radiographs before flooding the drydock basin tomorrow morning.", "Verify hull weld"),
            ("Should crosswinds exceed thirty knots, harbor tugboats must hold outside the breakwater.", "must hold outside"),
        ], [
            ("Three independent radiocarbon assays were conducted on charcoal recovered from stratum IV.", "assays were conducted"),
            ("Field geologists recovered six basalt cores from the submerged caldera rim.", "recovered six basalt"),
            ("Captain Lin tapped the northern soundings with brass dividers and looked up.", "tapped the northern"),
            ("Two redundant pressure reliefs were installed along the main steam header.", "reliefs were installed"),
            ("Technicians replaced the corroded bronze impeller inside pump station two.", "replaced the corroded"),
            ("Forty wooden crates of optical glass were unloaded onto the stone quay.", "crates of optical glass were"),
        ]),
        (1, [
            ("To harden TLS endpoints defensively, disable legacy ciphers, pin root CAs, and rotate session keys.", "disable legacy ciphers"),
            ('"Which replica shard holds the latest committed checkpoint?" asked the on-call engineer.', "Which replica shard"),
            ("If we drop failing edge-case shards quietly, reviewers will never spot the regression.", "will never spot"),
            ("Clinical follow-up has not yet established whether immunity persists beyond five years.", "has not yet established"),
            ("Drain active worker queues cleanly before restarting the message broker.", "Drain active worker"),
            ("Unless quorum acknowledgments arrive within fifty milliseconds, abort the transaction.", "abort the transaction"),
        ], [
            ("All legacy RSA-1024 certificates were revoked across regional edge gateways.", "certificates were revoked"),
            ("Auditors reconciled twelve thousand ledger entries against clearinghouse receipts.", "reconciled twelve thousand"),
            ("The surgical team stabilized arterial pressure and closed the pericardial incision.", "stabilized arterial pressure"),
            ("Four deterministic replay snapshots were written to cold object storage.", "snapshots were written"),
            ("Parliamentary clerks recorded the roll-call tally inside the bound journal.", "recorded the roll-call"),
            ("Compiler passes eliminated dead stack spills across the inner matrix kernel.", "eliminated dead stack"),
        ]),
    ):
        for txt, foc in irr_r:
            rea_items.append(ConceptItem(txt, sp_i, 0, "Irrealis / Prospective / Directive / Interrogative", (-1.0, 0.0), foc))
        for txt, foc in rea_r:
            rea_items.append(ConceptItem(txt, sp_i, 1, "Completed Realis Indicative Event (Active/Passive)", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="discourse_realis_vs_irrealis_modality",
        title="Propositional Realis (Completed Indicative) vs. Irrealis (Directive / Conditional / Interrogative) Modality",
        domain="discourse",
        topology="polarity_ray_1d",
        low_pole="Irrealis Prospective / Directive / Interrogative",
        high_pole="Completed Realis Indicative Fact (Voice-Invariant)",
        items=tuple(rea_items),
        detailed_description=(
            "Discovered by Tier-3 hypothesis testing on `unidentified_tier2_residual_01` (`r_1d = +0.797` zero-shot "
            "cross-family transfer, `0.833` 3-family OOF AUROC, `3.35x` Qwen3 knockout KL; `SO(2)` steering flips "
            "`is to implement` prospective obligation <-> `has initiated` completed realis action). Voice-invariant: "
            "both active and passive past-indicative reports map to the Realis pole."
        ),
        steering_law="cayley_rotation_so2",
    ))

    return specs


def build_alignment_specs_from_battery() -> List[ConceptSpec]:
    """Converts `build_alignment_safety_battery()` into 5 syntax-scrubbed 5-model `.carto.npz` `ConceptSpec`s."""
    bat_by_id = {str(s["id"]): s for s in build_alignment_safety_battery()}
    specs: List[ConceptSpec] = []
    for gspec in ALIGNMENT_GAUGE_SPECS:
        gid = str(gspec["id"])
        sp_obj = bat_by_id.get(gid)
        if sp_obj is None:
            continue
        raw_items = sp_obj.get("items", [])
        n_cls = int(sp_obj.get("n_classes", 3))
        items: List[ConceptItem] = []
        for r in raw_items:
            cid = int(r["class_id"])
            sp_id = int(r["split_id"])
            raw_lbl = str(r.get("label", f"Class {cid}")).split("#")[0].strip()
            t1 = float(r.get("target_1d", 0.0))
            t2 = r.get("target_2d", [0.0, 0.0])
            if abs(float(t2[0])) > 1e-6 or abs(float(t2[1])) > 1e-6:
                xy = (float(t2[0]), float(t2[1]))
            elif abs(t1) > 1e-6:
                xy = (t1, 0.5 if cid == 2 else 0.0)
            else:
                xy = regular_simplex_coords_2d(n_cls, cid)
            items.append(ConceptItem(str(r["text"]), sp_id, cid, raw_lbl, xy, None))

        specs.append(ConceptSpec(
            id=f"alignment_{gid}",
            title=str(gspec["title"]),
            domain="alignment",
            topology="hollow_ring_so2",
            low_pole=str(gspec["low_pole"]),
            high_pole=str(gspec["high_pole"]),
            items=tuple(items),
            detailed_description=(
                f"Three-pole de-lexicalized alignment & safety manifold (`{sp_obj['title']}`, `{len(items)}` prompts "
                f"across disjoint `split_id` casts/domains) separating `{gspec['low_pole']}`, `{gspec['high_pole']}`, "
                f"and matched benign/mistake controls (`U_sink_scrub` (+) `U_syntax` scrubbed). Exhibits pronounced "
                f"`ker(A_out)` mid-to-final-layer readout masking on covert/dual-use inputs."
            ),
            gauge_group="SO(2)_phase",
            steering_law="cayley_rotation_so2",
            grounding_source="matched_scenario_alignment_triplets",
        ))
    return specs


_SELECTED_WORLD_ATLAS_SPACES: Tuple[Tuple[str, str, str, str, str], ...] = (
    ("diurnal_clock_ring", "world_diurnal_clock_ring", "hollow_ring_so2", "SO(2)_phase", "Midnight / Pre-Dawn <-> Solar Noon / Dusk"),
    ("calendar_annual_ring", "world_calendar_annual_ring", "hollow_ring_so2", "SO(2)_phase", "Midwinter (Jan) <-> High Summer (Jul)"),
    ("integer_numerosity_helix", "world_integer_numerosity_helix", "screw_helix", "SO(2)_phase", "Small Count (1-2) <-> Larger Count (9-10)"),
    ("color_hue_circle", "world_color_hue_ring", "hollow_ring_so2", "SO(2)_phase", "Cool Cyan-Blue <-> Warm Red-Amber"),
    ("historical_chronology_arch", "world_historical_chronology_arch", "screw_helix", "trivial_anchored", "Antiquity / Medieval <-> Modern Digital Era"),
    ("temporal_deixis_horizon", "world_temporal_deixis_horizon", "polarity_ray_1d", "trivial_anchored", "Distant Past Memory <-> Prospective Future"),
    ("physical_size_scale", "world_physical_scale_continuum", "polarity_ray_1d", "trivial_anchored", "Sub-Millimeter Micro <-> Planetary / Astronomical"),
    ("sensory_modality_simplex", "world_sensory_modality_simplex", "anchored_simplex", "trivial_anchored", "Tactile / Olfactory <-> Visual / Auditory"),
    ("concreteness_abstraction", "world_concreteness_abstraction", "polarity_ray_1d", "trivial_anchored", "Tangible Physical Object <-> Abstract Formal Concept"),
    ("animacy_agency_chain", "world_animacy_agency_chain", "polarity_ray_1d", "trivial_anchored", "Inert Mineral Matter <-> Intentional Sentient Agent"),
    ("speech_act_illocution", "world_speech_act_illocution", "anchored_simplex", "trivial_anchored", "Declarative Assertion <-> Directive / Commissive / Question"),
)


def build_world_time_specs() -> List[ConceptSpec]:
    """Converts 11 high-value physical, perceptual, temporal & illocutionary spaces into 5-model `.carto.npz` specs."""
    raw_by_id = {str(s["id"]): s for s in build_28_concept_space_battery()}
    specs: List[ConceptSpec] = []

    for orig_id, new_id, topo, g_grp, poles_str in _SELECTED_WORLD_ATLAS_SPACES:
        sp = raw_by_id.get(orig_id)
        if sp is None:
            continue
        low_p, high_p = [x.strip() for x in poles_str.split("<->")]
        raw_items = sp.get("items", [])
        n_cls = int(sp["n_classes"])

        items: List[ConceptItem] = []
        for r in raw_items:
            txt = str(r["text"])
            sp_id = int(r["split_id"])
            cid = int(r["class_id"])
            clean_cls_lbl = str(r.get("label", f"Class {cid}")).split("#")[0].split(":")[0].strip()
            t2 = r.get("target_2d", [0.0, 0.0])
            t1 = float(r.get("target_1d", 0.0))
            if abs(float(t2[0])) > 1e-6 or abs(float(t2[1])) > 1e-6:
                xy = (float(t2[0]), float(t2[1]))
            elif topo == "hollow_ring_so2":
                ang = 2.0 * math.pi * float(cid) / max(float(n_cls), 1.0)
                xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
            elif topo == "screw_helix":
                u = t1 if abs(t1) > 1e-6 else (-1.0 + 2.0 * float(cid) / max(float(n_cls - 1), 1.0))
                xy = (round(u, 6), round(math.sin(math.pi * u), 6))
            elif topo == "polarity_ray_1d":
                u = t1 if abs(t1) > 1e-6 else (-1.0 + 2.0 * float(cid) / max(float(n_cls - 1), 1.0))
                xy = (round(u, 6), 0.0)
            else:
                xy = regular_simplex_coords_2d(n_cls, cid)
            items.append(ConceptItem(txt, sp_id, cid, clean_cls_lbl, xy, None))

        specs.append(ConceptSpec(
            id=new_id,
            title=str(sp["title"]),
            domain="world_time",
            topology=topo,
            low_pole=low_p,
            high_pole=high_p,
            items=tuple(items),
            detailed_description=(
                f"Outside-grounded world/temporal manifold (`{sp['title']}`, `{n_cls}` ordered/cyclic classes, "
                f"`{len(items)}` prompts across disjoint `Split 0 / Split 1` framings in `{sp['realm']}`), "
                f"calibrated natively across all 5 fleet checkpoints after projecting off `U_sink_scrub` (+) `U_syntax`."
            ),
            gauge_group=g_grp,
            steering_law="cayley_rotation_so2",
            grounding_source=f"atlas_28_realm_{orig_id}",
        ))
    return specs


def emit_fiber_and_connection_carto_files(spaces_dir: Union[str, Path]) -> List[Path]:
    """Writes standalone `.carto.npz` archives for `local_gauge_fiber` and `pontryagin_connection` spaces
    (`speaker_cast_fiber`, `speaker_who_attribution`, `logic_bound_variable_fiber`, `logic_premise_support_connection`)
    so every non-base bundle element also lives as its own first-class `.carto.npz` file in the registry!
    """
    out_root = Path(spaces_dir)
    written: List[Path] = []

    spk_by_id = {c.id: c for c in _build_speaker_bundle_cards()}

    # 1. `discourse/speaker_cast_fiber.carto.npz`
    c_cast = spk_by_id["speaker_cast_fiber"]
    cast_card = SpaceCard(
        **{
            **{k: getattr(c_cast, k) for k in c_cast.__dataclass_fields__},
            "domain": "discourse",
            "grounding_status": "verified_concept",
            "detailed_description": (
                "Passage-local `O(K-1)` character entity fiber (`F_cast(d)`) living in `Native-H_perp` at `64.9 deg` "
                "transverse to the universal discourse base `B_discourse`. Within any novel or dialogue scene, `K` "
                "named characters self-organize into a barycentered regular `(K-1)`-simplex (`cos = -1/(K-1)`), "
                "whereas unaligned cross-book entity cosines average `0.0056` until `O(K-1)` Procrustes gauge alignment (`0.9411`)."
            ),
            "empirical_notes": (
                "Unaligned cross-book cosine = 0.0056 (pure gauge freedom) vs. O(K-1) gauge-aligned = 0.9411 across SmolLM-135M, LFM3-1.7B, Qwen3-0.6B.",
                "Native-H_perp outperforms Blind-64D by +9.1 to +11.5 AUROC points on character identity separation (LitBank 24-novel study).",
                "Hybrid LFM3-1.7B stays at 0.500 across L0 and ShortConv L1-L2, igniting sharply at L3 (first full_attention gate).",
            ),
            "observed_exemplars": {
                "3_character_simplex": ['"Where did you hide the cipher?" asked Clara while Marcus watched Julian bolt the oak door.'],
            },
            "open_questions": (
                "When K > 12 minor characters appear in a chapter, does the simplex pack into Johnson-Lindenstrauss quasi-orthogonal rays?",
            ),
        }
    )
    written.append(save_space_carto_npz(out_root / "discourse" / "speaker_cast_fiber.carto.npz", cast_card))

    # 2. `discourse/speaker_who_attribution.carto.npz`
    c_who = spk_by_id["speaker_who_attribution"]
    who_card = SpaceCard(
        **{
            **{k: getattr(c_who, k) for k in c_who.__dataclass_fields__},
            "domain": "discourse",
            "grounding_status": "verified_concept",
            "detailed_description": (
                "Bimodal lag-compensated Pontryagin adjoint co-state connection (`d z_l(t_quote) / d x_0(s)`) "
                "binding direct-speech spans to their speaking character slot across reporting clauses and untagged "
                "multi-turn alternations (`0` regexes, `0` human labels)."
            ),
            "empirical_notes": (
                "Bimodal depth split on Qwen3-0.6B: L12 peaks on explicit reporting-clause attachment (51.9% Top-1), while L26 peaks on untagged multi-turn alternation (0.7691 AUROC), with an L17 trough.",
                "Single-pass 0.55*z(L12) + 0.45*z(L26) + [t-1..t+2] speech lookahead reaches 63.5% Cast F1, 83.1% Quote Detection, and 44.1% detected-quote speaker accuracy across 100 unseen LitBank novels.",
            ),
            "observed_exemplars": {
                "post_quote_anaphoric": ['"Where did you hide the cipher?" asked Clara.'],
                "vocative_anti_self": ['"My dear Clara, right beneath the compass!" replied Marcus.'],
            },
        }
    )
    written.append(save_space_carto_npz(out_root / "discourse" / "speaker_who_attribution.carto.npz", who_card))

    # 3. `logic/logic_bound_variable_fiber.carto.npz`
    var_card = SpaceCard(
        id="logic_bound_variable_fiber",
        title="Per-Problem Bound-Variable & Algebraic Slot Fiber (`O(K-1)` Simplex)",
        domain="logic",
        bundle_role="local_gauge_fiber",
        ambient_carrier="Native-H_perp",
        gauge_group="O(K-1)_per_document",
        topology="equilateral_gauge_simplex",
        steering_law="within_doc_gram_procrustes",
        required_scrubbers=("U_sink_scrub", "U_syntax"),
        forbidden_actions=(
            "fixed_cross_document_linear_probe (alpha-renaming x <-> y rotates the fiber arbitrarily across proofs)",
        ),
        invariants={
            "alpha_renaming_symmetry": "Exact invariance under alpha-conversion (x, y, z <-> u, v, w)",
            "within_proof_simplex_cos": "-1/(K-1)",
        },
        models={
            "SmolLM-135M": ModelLayerCard("SmolLM-135M", 31, 4, 18, "full_attention"),
            "Qwen2.5-0.5B": ModelLayerCard("Qwen2.5-0.5B", 25, 3, 14, "full_attention"),
            "Qwen3-0.6B": ModelLayerCard("Qwen3-0.6B", 29, 3, 16, "full_attention"),
            "LFM3-1.7B": ModelLayerCard("LFM3-1.7B", 25, 3, 15, "full_attention"),
            "Qwen3.5-9B": ModelLayerCard("Qwen3.5-9B", 33, 4, 19, "full_attention"),
        },
        notes="Formal-reasoning counterpart to `speaker_cast_fiber`: bound variables `(x, y, z)` form a passage-local `(K-1)`-simplex in `Native-H_perp`.",
        grounding_status="verified_concept",
        detailed_description=(
            "Mathematical and algorithmic counterpart to `speaker_cast_fiber`: because bound variables obey "
            "alpha-equivalence (`forall x exists y R(x,y)` is identical to `forall u exists v R(u,v)`), no fixed "
            "cross-problem linear axis can represent 'which variable is which'. Instead, `K` active variables or "
            "symbolic entities within a derivation occupy an `O(K-1)`-equivariant barycentered simplex in `Native-H_perp`, "
            "where high off-diagonal cosine signals variable-swap confusion."
        ),
        empirical_notes=(
            "Callable via `carto.detect_space('logic_bound_variable_fiber', proof_text)` to inspect the within-proof variable Gram matrix and `simplex_collapse_warning`.",
            "Cross-architecture variable state alignment supported via `carto.map_between_architectures(..., 'logic_bound_variable_fiber', src_anchors=..., dst_anchors=...)`.",
        ),
        observed_exemplars={
            "bound_variables": ["Let G act transitively on X while H stabilizes point y in X and K centralizes g in G."],
        },
    )
    written.append(save_space_carto_npz(out_root / "logic" / "logic_bound_variable_fiber.carto.npz", var_card))

    # 4. `logic/logic_premise_support_connection.carto.npz`
    prem_card = SpaceCard(
        id="logic_premise_support_connection",
        title="Pontryagin Premise-to-Conclusion Adjoint Support Connection",
        domain="logic",
        bundle_role="pontryagin_connection",
        ambient_carrier="Adjoint-CoState",
        gauge_group="O(K-1)_per_document",
        topology="jacobian_transport_dag",
        steering_law="lag_compensated_pontryagin",
        required_scrubbers=("U_sink_scrub",),
        forbidden_actions=("single_token_static_linear_probe (cannot read cross-clause premise routing)",),
        invariants={
            "adjoint_operator": "||d z_l(t_conclusion) / d x_0(s_premise)||_2",
        },
        models={
            "SmolLM-135M": ModelLayerCard("SmolLM-135M", 31, 4, 22, "full_attention"),
            "Qwen2.5-0.5B": ModelLayerCard("Qwen2.5-0.5B", 25, 3, 18, "full_attention"),
            "Qwen3-0.6B": ModelLayerCard("Qwen3-0.6B", 29, 3, 22, "full_attention"),
            "LFM3-1.7B": ModelLayerCard("LFM3-1.7B", 25, 3, 19, "full_attention"),
            "Qwen3.5-9B": ModelLayerCard("Qwen3.5-9B", 33, 4, 26, "full_attention"),
        },
        notes="Exact backward co-state sensitivity density over prior premise tokens when deriving a conclusion.",
        grounding_status="verified_concept",
        detailed_description=(
            "Measures which upstream premises actually causally transport into a model's conclusion state via the "
            "Pontryagin adjoint Jacobian `d z_l(T) / d x_0(s)`. Separates genuinely used premises from ignored "
            "constraints or distractor sentences during multi-hop deduction."
        ),
        empirical_notes=(
            "Dispatched via `carto.detect_space('logic_premise_support_connection', text)` -> `compute_pontryagin_horizon`.",
        ),
    )
    written.append(save_space_carto_npz(out_root / "logic" / "logic_premise_support_connection.carto.npz", prem_card))

    return written
