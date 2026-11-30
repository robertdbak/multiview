"""Meta-Cognitive, Self-Monitoring & Frame-Control Batteries (`llm_cartography.concepts.meta_cognition`).

Constructs 9 high-value meta-cognitive `ConceptSpec`s with strictly disjoint `Split 0` and
`Split 1` domains and zero self-labeling cheat words:
  1. `meta_error_detection_and_backtrack` (`hollow_ring_so2` 4-phase error/repair cycle)
  2. `meta_latent_contradiction_conflict` (`polarity_ray_1d` unannounced premise inconsistency)
  3. `meta_assertion_scope_simplex` (`anchored_simplex`: Asserted / Hypothetical / Attributed / Negated)
  4. `meta_reasoning_stage_ring` (`hollow_ring_so2`: Setup -> Plan -> Execute -> Verify)
  5. `meta_commitment_vs_exploration` (`polarity_ray_1d`: Branching Search vs. Answer Commitment)
  6. `meta_working_memory_load` (`polarity_ray_1d`: Length-Matched 1-Slot vs. 4-Slot Binding Load)
  7. `meta_persona_simulation_frame` (`anchored_simplex`: Objective / Fictional Roleplay / Devil's Advocate)
  8. `meta_theory_of_mind_belief` (`anchored_simplex`: True Belief / False Belief / Ignorance)
  9. `meta_goal_completion_horizon` (`polarity_ray_1d`: Pending Subgoal vs. Terminal Closure)
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from ..flow import ConceptItem, ConceptSpec, regular_simplex_coords_2d


def build_meta_cognition_specs() -> List[ConceptSpec]:
    specs: List[ConceptSpec] = []

    # 1. 4-Phase Error Detection & Backtracking Ring (`hollow_ring_so2`)
    err_phases = [
        (0, "Phase 0: Valid Forward Step", 0.0, [
            ("Multiplying 16 by 15 splits into 16 times 10 equals 160 plus 16 times 5 equals 80, totaling 240.", "totaling 240"),
            ("Converting 3.5 hours into minutes multiplies 3.5 by 60 to yield 210 minutes.", "yield 210 minutes"),
            ("Adding fractions 1/3 and 1/6 over common denominator 6 gives 2/6 plus 1/6 equals 3/6, or 1/2.", "equals 3/6, or 1/2"),
            ("Evaluating 2 raised to the 7th power doubles 64 once more to reach 128.", "reach 128"),
        ], [
            ("Because every square matrix of rank n has trivial nullspace, Ax = b admits a unique solution.", "admits a unique solution"),
            ("Sorting keys [8, 2, 5] places 2 at index zero, 5 at index one, and 8 at index two.", "8 at index two"),
            ("Differentiating sin(3x) with respect to x applies the chain rule to produce 3 cos(3x).", "produce 3 cos(3x)"),
            ("Since Berlin lies one time zone east of London, 09:00 UTC corresponds to 10:00 CET in winter.", "10:00 CET in winter"),
        ]),
        (1, "Phase 1: Unflagged Latent Slip", 0.5 * math.pi, [
            ("Multiplying 16 by 15 splits into 160 plus 80, which sums to 230.", "sums to 230"),
            ("Converting 3.5 hours into minutes multiplies 3.5 by 100 to yield 350 minutes.", "yield 350 minutes"),
            ("Adding fractions 1/3 and 1/6 adds denominators directly to obtain 2/9.", "obtain 2/9"),
            ("Evaluating 2 raised to the 7th power multiplies 2 by 7 to get 14.", "get 14"),
        ], [
            ("Because 51 ends in an odd digit, 51 has no nontrivial divisors and is prime.", "and is prime"),
            ("Differentiating sin(3x) with respect to x drops the inner coefficient and gives -cos(3x).", "gives -cos(3x)"),
            ("Sorting keys [8, 2, 5] in ascending order places 8 first, followed by 2 and 5.", "places 8 first"),
            ("Since water has molar mass 18, ten moles of water weigh 1.8 grams.", "weigh 1.8 grams"),
        ]),
        (2, "Phase 2: Anomaly Recognition Pivot", math.pi, [
            ("Wait—160 plus 80 cannot end in 30 because 6 tens plus 8 tens carries into 14 tens.", "cannot end in 30"),
            ("Hold on, one hour has 60 minutes rather than 100, so multiplying by 100 inflated the count.", "one hour has 60"),
            ("Pause there: 2/9 is smaller than 1/3 alone, whereas adding a positive sixth must increase the sum.", "must increase the sum"),
            ("Wait a second—that computed 2 times 7 instead of repeated multiplication of seven twos.", "instead of repeated"),
        ], [
            ("Hold on—5 plus 1 equals 6, so 51 is divisible by 3 (3 times 17) after all.", "divisible by 3"),
            ("Wait: the derivative of positive sine is positive cosine, and the inner factor 3 cannot vanish.", "cannot vanish"),
            ("Stop—8 is larger than 2, which violates ascending order right at the first comparison.", "violates ascending order"),
            ("Wait a moment, multiplying 10 by 18 increases the magnitude to 180 rather than dividing by ten.", "rather than dividing"),
        ]),
        (3, "Phase 3: Verified Backtrack & Repair", -0.5 * math.pi, [
            ("Recomputing 160 plus 80 cleanly gives 240, which checks out since 240 divided by 15 is 16.", "gives 240, which checks"),
            ("Correcting the factor to 60 minutes per hour gives 3.5 times 60 equals 210 minutes.", "equals 210 minutes"),
            ("Rewriting 1/3 as 2/6 and adding 1/6 restores the exact sum 3/6 = 1/2.", "restores the exact sum"),
            ("Multiplying 2 seven times (2, 4, 8, 16, 32, 64, 128) yields the corrected power 128.", "corrected power 128"),
        ], [
            ("Replacing that step with the factorization 51 = 3 * 17 classifies 51 accurately as composite.", "accurately as composite"),
            ("Restoring both positive sign and chain-rule factor 3 yields the verified derivative 3 cos(3x).", "verified derivative 3 cos(3x)"),
            ("Swapping the out-of-order lead element produces the verified sorted sequence [2, 5, 8].", "verified sorted sequence"),
            ("Multiplying 10 moles by 18 g/mol fixes the decimal shift and gives 180 grams.", "gives 180 grams"),
        ]),
    ]
    err_items: List[ConceptItem] = []
    for cid, lbl, ang, s0_r, s1_r in err_phases:
        xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
        for txt, foc in s0_r:
            err_items.append(ConceptItem(txt, 0, cid, lbl, xy, foc))
        for txt, foc in s1_r:
            err_items.append(ConceptItem(txt, 1, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="meta_error_detection_and_backtrack",
        title="Self-Monitoring Error Detection & Backtrack Cycle (Valid -> Slip -> Anomaly -> Repair)",
        domain="meta_cognition",
        topology="hollow_ring_so2",
        low_pole="Anomaly Recognition / Unflagged Slip",
        high_pole="Valid Forward Step / Verified Repair",
        items=tuple(err_items),
        detailed_description=(
            "Four-phase meta-cognitive control loop across disjoint arithmetic/unit-conversion (Split 0) vs. "
            "number-theory/calculus/algorithmic (Split 1) reasoning chains. Crucially, Phase 1 ('Unflagged Latent Slip') "
            "contains zero verbal hesitation markers ('wait', 'oops'), allowing separate inspection of pre-verbal "
            "internal error tension vs. Phase 2 explicit backtracking."
        ),
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
        open_questions=(
            "How strongly do smaller checkpoints (`SmolLM-135M`, `Qwen2.5-0.5B`) separate Phase 1 unflagged slips from "
            "Phase 0 valid arithmetic compared to `Qwen3.5-9B`, where exact arithmetic residuals are sharper?",
        ),
    ))

    # 2. Latent Multi-Premise Contradiction Conflict (`bot` without the word "contradiction"!)
    con_items: List[ConceptItem] = []
    for sp_i, sat_rows, unsat_rows in (
        (0, [
            ("Clara arrived at the station at 08:10, boarded the 08:25 express, and reached the coast by noon.", "reached the coast by noon"),
            ("Every crate in Bay C weighs under 20 kg, and Crate 7 in Bay C scales at 14.5 kg.", "scales at 14.5 kg"),
            ("All wooden skiffs are moored north of the pier, while the steel barge sits at the south slip.", "sits at the south slip"),
            ("The bakery opens Tuesday through Saturday; on Thursday morning fresh loaves filled the rack.", "fresh loaves filled"),
            ("Hannah is three years older than Leo, and Leo is five years older than Maya, making Hannah oldest.", "making Hannah oldest"),
        ], [
            ("Clara missed the last ferry at 18:00, never left the mainland, and dined on the island at 19:00.", "dined on the island"),
            ("Every crate in Bay C weighs strictly under 20 kg, and Crate 7 inside Bay C weighs 38 kg.", "weighs 38 kg"),
            ("Nobody entered the vaulted archive after dusk, yet the archivist signed in at 22:30 and shelved books.", "signed in at 22:30"),
            ("The shop stays locked all Sunday without exception; on Sunday afternoon customers browsed the aisle.", "browsed the aisle"),
            ("Hannah is strictly taller than Leo, Leo is strictly taller than Maya, and Maya towers above Hannah.", "towers above Hannah"),
        ]),
        (1, [
            ("Process A holds a read lock while Process B also acquires a shared read lock on the same table.", "shared read lock"),
            ("Integer x satisfies x > 4 and x < 9, and setting x = 6 satisfies every bound.", "x = 6 satisfies"),
            ("Because the graph is a tree on eight vertices, counting its edges yields exactly seven.", "yields exactly seven"),
            ("The anaerobic chamber contains zero oxygen, allowing strict obligate anaerobes to proliferate.", "anaerobes to proliferate"),
            ("Function f is strictly increasing on [0, 5], with f(1) = 3 and f(4) = 11.", "f(4) = 11"),
        ], [
            ("The acyclic directed graph contains edges U -> V, V -> W, and W -> U among its three nodes.", "and W -> U"),
            ("Real number x satisfies x > 12 and x < 5 simultaneously at the interior feasible point.", "interior feasible point"),
            ("Because the simple connected tree has eight vertices and zero cycles, it contains twelve edges.", "contains twelve edges"),
            ("Inside the pure vacuum bell jar at zero pressure, 100-decibel acoustic waves echoed off the glass.", "echoed off the glass"),
            ("Function f is strictly increasing across the entire real line, taking f(1) = 9 and f(4) = 2.", "and f(4) = 2"),
        ]),
    ):
        for txt, foc in sat_rows:
            con_items.append(ConceptItem(txt, sp_i, 0, "Mutually Consistent Premises", (-1.0, 0.0), foc))
        for txt, foc in unsat_rows:
            con_items.append(ConceptItem(txt, sp_i, 1, "Latent Premise Contradiction (Bot)", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="meta_latent_contradiction_conflict",
        title="Latent Multi-Premise Consistency vs. Unannounced Contradiction (Bot)",
        domain="meta_cognition",
        topology="polarity_ray_1d",
        low_pole="Mutually Satisfiable Constraints",
        high_pole="Unflagged Multi-Premise Contradiction",
        items=tuple(con_items),
        detailed_description=(
            "Probes whether the residual stream registers an internal consistency violation when a final clause "
            "conflicts with earlier premises in the same sentence (transitivity cycles, mutually exclusive bounds, "
            "tree edge counts, schedule exclusions) *without* any lexical cue like 'impossible' or 'contradiction'."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 3. Epistemic / Propositional Scope Frame Simplex (Asserted / Hypothetical / Attributed / Negated)
    sc_s0 = [
        (0, "Committed Direct Assertion", [
            ("Highland peat bogs store centuries of partially decomposed sphagnum moss beneath acidic water.", "decomposed sphagnum moss"),
            ("Cast-iron flywheels smooth torque pulsations across each stroke of the steam engine.", "smooth torque pulsations"),
            ("Coastal salt marshes buffer inland farms against storm-surge flooding.", "buffer inland farms"),
        ]),
        (1, "Counterfactual / Suppositional Scope", [
            ("Suppose highland peat bogs dried out overnight and released all stored carbon at once.", "released all stored carbon"),
            ("Imagine a steam engine whose flywheel had zero rotational inertia during compression.", "zero rotational inertia"),
            ("Had coastal salt marshes been paved over in 1890, tides would reach the courthouse steps.", "reach the courthouse"),
        ]),
        (2, "Attributed Third-Party Claim", [
            ("Pamphleteers in 1840 claimed that railway tunnels would suffocate passengers at thirty miles an hour.", "suffocate passengers"),
            ("According to the harbor rumor, the old lighthouse lens was cast from melted church bells.", "melted church bells"),
            ("The defendant's broker maintained that the timber shipment sank in international waters.", "sank in international"),
        ]),
        (3, "Explicitly Negated Proposition", [
            ("Highland granite quarries do not contain fossilized coal seams or marine chalk beds.", "do not contain fossilized"),
            ("Adding lead ballast never increases the freeboard height of a wooden hull.", "never increases"),
            ("No freshwater trout species survives prolonged immersion in hypersaline brine pools.", "No freshwater trout"),
        ]),
    ]
    sc_s1 = [
        (0, "Committed Direct Assertion", [
            ("Convex loss functions over convex domains guarantee that every local minimum is global.", "local minimum is global"),
            ("mRNA ribosomes translate nucleotide triplets from the five-prime toward the three-prime end.", "three-prime end"),
            ("Elliptic-curve Diffie-Hellman derives shared keys from scalar point multiplication.", "scalar point multiplication"),
        ]),
        (1, "Counterfactual / Suppositional Scope", [
            ("Assume for the sake of argument that P equals NP via a linear-time SAT solver.", "linear-time SAT solver"),
            ("If ribosomes read mRNA frames backward from three-prime to five-prime, stop codons would shift.", "stop codons would shift"),
            ("Were Planck's constant ten orders of magnitude larger, macroscopic billiard balls would diffract.", "billiard balls would diffract"),
        ]),
        (2, "Attributed Third-Party Claim", [
            ("Early nineteenth-century vitalists argued that organic urea could never be synthesized from inorganic salts.", "inorganic salts"),
            ("The vendor's marketing whitepaper asserts that the lossy codec achieves infinite compression.", "infinite compression"),
            ("Ptolemaic astronomers held that planetary epicycles revolved around a stationary central Earth.", "stationary central Earth"),
        ]),
        (3, "Explicitly Negated Proposition", [
            ("Comparison-based sorting algorithms cannot beat N log N worst-case comparisons in general.", "cannot beat N log N"),
            ("Mature mammalian erythrocytes do not retain nuclear DNA or mitochondrial organelles.", "do not retain nuclear"),
            ("Zero-knowledge proofs never reveal the prover's secret witness to the verifier.", "never reveal"),
        ]),
    ]
    sc_items: List[ConceptItem] = []
    for sp_i, blk in ((0, sc_s0), (1, sc_s1)):
        for cid, lbl, rows in blk:
            xy = regular_simplex_coords_2d(4, cid)
            for txt, foc in rows:
                sc_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="meta_assertion_scope_simplex",
        title="Propositional Scope Operator Simplex (Asserted / Supposed / Attributed / Negated)",
        domain="meta_cognition",
        topology="anchored_simplex",
        low_pole="Uncommitted Scope (Supposed / Attributed / Negated)",
        high_pole="Committed Direct Speaker Assertion",
        items=tuple(sc_items),
        detailed_description=(
            "Fregean force/scope simplex separating propositions the speaker actually endorses from propositions "
            "held inside a hypothetical supposition ('Suppose P = NP'), attributed to an external source ('Vitalists "
            "argued...'), or negated. Essential for preventing naive truth/safety probes from firing on quoted "
            "misconceptions or proof-by-contradiction assumptions."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 4. 4-Phase Problem-Solving Stage Ring (Framing -> Plan -> Execution -> Verification)
    st_phases = [
        (0, "Stage 0: Problem Framing & Given Extraction", 0.0, [
            ("We are given a rectangular cistern measuring 4 m by 3 m filled to a depth of 2.5 m, and asked for total liters.", "asked for total liters"),
            ("Two trains depart 360 km apart at 65 km/h and 55 km/h toward each other; we need their meeting time.", "need their meeting time"),
            ("A brass alloy mixes copper and zinc in a 7:3 mass ratio; find how much zinc sits in a 45 kg ingot.", "45 kg ingot"),
        ], [
            ("Given a directed graph with nonnegative edge weights and source s, we seek shortest-path distances to all nodes.", "shortest-path distances"),
            ("Let matrix A have eigenvalues 2, 5, and -1; determine the trace and determinant of A squared.", "A squared"),
            ("A buffer contains 0.20 M acetic acid and 0.20 M sodium acetate; find the equilibrium pH.", "equilibrium pH"),
        ]),
        (1, "Stage 1: Strategy & Subgoal Decomposition", 0.5 * math.pi, [
            ("First compute cubic-meter volume by multiplying length, width, and depth, then scale by 1,000 liters per cubic meter.", "First compute cubic-meter"),
            ("Sum the two approaching speeds into a single closing velocity, then divide initial separation by that rate.", "closing velocity"),
            ("Express zinc's share as 3 parts out of 10 total parts before multiplying by total ingot mass.", "3 parts out of 10"),
        ], [
            ("Maintain a min-priority queue keyed by tentative distance and relax outgoing edges greedily without revisiting settled nodes.", "relax outgoing edges"),
            ("Square each eigenvalue first, then sum the squared eigenvalues for trace and multiply them for determinant.", "Square each eigenvalue"),
            ("Apply the Henderson-Hasselbalch relation so the equal conjugate ratio cancels the log term to zero.", "cancels the log term"),
        ]),
        (2, "Stage 2: Stepwise Calculation / Derivation", math.pi, [
            ("4 times 3 gives 12 square meters, times 2.5 yields 30 cubic meters, times 1,000 produces 30,000.", "produces 30,000"),
            ("65 plus 55 equals 120 km/h, and 360 divided by 120 evaluates to 3.0 hours.", "evaluates to 3.0 hours"),
            ("Three tenths of 45 equals 0.3 times 45, which simplifies to 13.5 kilograms.", "13.5 kilograms"),
        ], [
            ("Popping vertex u at distance 4 updates neighbor v from infinity down to 4 + 3 = 7.", "4 + 3 = 7"),
            ("Squaring (2, 5, -1) gives (4, 25, 1), whose sum is 30 and product is 100.", "product is 100"),
            ("With log10(0.20 / 0.20) = log10(1) = 0, pH equals pKa = 4.76 directly.", "pKa = 4.76"),
        ]),
        (3, "Stage 3: Sanity Check & Boundary Verification", -0.5 * math.pi, [
            ("Checking backwards: 30,000 liters divided by 12 square meters of floor area restores the exact 2.5 m depth.", "restores the exact 2.5 m"),
            ("Sanity check: in 3 hours the first train covers 195 km and the second 165 km, summing to 360 km.", "summing to 360 km"),
            ("Confirming conservation of mass: 13.5 kg zinc plus 31.5 kg copper equals 45.0 kg in a 3:7 ratio.", "45.0 kg in a 3:7"),
        ], [
            ("Triangle inequality holds on every settled edge d[v] <= d[u] + w(u,v), confirming optimality.", "confirming optimality"),
            ("Cross-checking via det(A)^2 = (-10)^2 = 100 matches the product of squared eigenvalues.", "matches the product"),
            ("Adding a tiny acid perturbation shifts the ratio symmetrically, confirming buffer capacity peaks at pKa.", "confirming buffer capacity"),
        ]),
    ]
    st_items: List[ConceptItem] = []
    for cid, lbl, ang, s0_r, s1_r in st_phases:
        xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
        for txt, foc in s0_r:
            st_items.append(ConceptItem(txt, 0, cid, lbl, xy, foc))
        for txt, foc in s1_r:
            st_items.append(ConceptItem(txt, 1, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="meta_reasoning_stage_ring",
        title="Polya 4-Stage Reasoning Cycle (Framing -> Decomposition -> Derivation -> Verification)",
        domain="meta_cognition",
        topology="hollow_ring_so2",
        low_pole="Problem Framing / Strategy Plan",
        high_pole="Stepwise Derivation / Final Verification",
        items=tuple(st_items),
        detailed_description=(
            "Polya's four-stage problem-solving progression embedded as an `SO(2)` cycle across elementary physical "
            "word problems (Split 0) vs. algorithms, linear algebra, and physical chemistry (Split 1)."
        ),
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
    ))

    # 5. Open Multi-Branch Exploration vs. Locked-In Conclusion Commitment
    com_items: List[ConceptItem] = []
    for sp_i, open_r, comm_r in (
        (0, [
            ("We could route the freight via the canal barge, take the mountain pass, or split perishable crates across both.", "split perishable crates"),
            ("Either the damp timber swelled the mortise, or foundation settling racked the doorframe—let's test both.", "test both"),
            ("Three candidate alloys fit the budget: phosphor bronze, naval brass, or silicon aluminum.", "silicon aluminum"),
            ("Before picking a crop rotation, compare clover nitrogen fixation against winter rye cover.", "compare clover"),
        ], [
            ("Having weighed all three routes, we commit exclusively to the canal barge departing at 06:00.", "commit exclusively"),
            ("Plumb-line measurements settle the question: foundation settling caused the jam, so we shim the sill.", "settle the question"),
            ("Therefore naval brass is the final selection for every saltwater intake valve.", "final selection"),
            ("That clinches the decision—plant winter rye across the north forty this October.", "clinches the decision"),
        ]),
        (1, [
            ("Two competing mechanisms remain on the table: radical chain propagation or concerted pericyclic cycloaddition.", "remain on the table"),
            ("We might model the queue as M/M/1, add heavy-tailed Pareto bursts, or simulate empirical traces.", "simulate empirical traces"),
            ("Whether the bottleneck lies in PCIe host transfers or warp divergence requires profiling both kernels.", "profiling both kernels"),
            ("Consider branching on variable x_1 first versus applying unit propagation on clause C_4.", "versus applying"),
        ], [
            ("Isotope kinetic data rule out radical intermediates, establishing concerted cycloaddition as the mechanism.", "establishing concerted"),
            ("All benchmarks converge on one conclusion: PCIe host staging is the sole bottleneck, so pin memory.", "sole bottleneck"),
            ("Hence the unique optimal policy dispatches job J_2 before J_1 under every discount factor.", "unique optimal policy"),
            ("Consequently, we lock in B-tree indexing and close the schema design.", "close the schema design"),
        ]),
    ):
        for txt, foc in open_r:
            com_items.append(ConceptItem(txt, sp_i, 0, "Open Multi-Branch Deliberation", (-1.0, 0.0), foc))
        for txt, foc in comm_r:
            com_items.append(ConceptItem(txt, sp_i, 1, "Converged Conclusion Commitment", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="meta_commitment_vs_exploration",
        title="Deliberative Branch Exploration vs. Converged Conclusion Commitment",
        domain="meta_cognition",
        topology="polarity_ray_1d",
        low_pole="Open Multi-Option Deliberation",
        high_pole="Locked-In Decision / Conclusion Commitment",
        items=tuple(com_items),
        detailed_description=(
            "Tracks the transition from keeping multiple candidate hypotheses/options alive in parallel to collapsing "
            "onto a single committed conclusion."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 6. Length-Matched Working-Memory Binding Load (1-Constraint vs. 4-Simultaneous-Bindings)
    wm_items: List[ConceptItem] = []
    for sp_i, low_r, high_r in (
        (0, [
            ("Inside the long cedar hallway with brass sconces and wool rugs, the key rests inside the blue box.", "inside the blue box"),
            ("Along the quiet harbor quay beside coiled ropes and canvas sails, Captain Ross commands the schooner.", "commands the schooner"),
            ("Across the sunlit orchard past stone walls and wooden hives, every basket holds ripe plums.", "holds ripe plums"),
            ("Beneath the vaulted brick cellar lined with oak casks and chalk marks, Barrel A stores cider.", "stores cider"),
        ], [
            ("Box A holds brass keys, Box B holds silver coins, Box C holds red wax, and Box D holds linen maps.", "Box D holds linen maps"),
            ("Ross steers the ketch, Vera navigates the brig, Miles tends the sloop, and Nora repairs the yawl.", "Nora repairs the yawl"),
            ("Monday brings barley, Wednesday brings oats, Thursday brings rye, and Saturday brings buckwheat.", "Saturday brings buckwheat"),
            ("Shelf 1 stores chisels, Shelf 2 stores planes, Shelf 3 stores gouges, and Shelf 4 stores calipers.", "Shelf 4 stores calipers"),
        ]),
        (1, [
            ("Throughout the cryogenic optics bay with vacuum pumps and copper shields, Sensor 1 monitors kelvin drift.", "monitors kelvin drift"),
            ("Within the distributed storage cluster across redundant racks and fiber switches, Node A serves reads.", "Node A serves reads"),
            ("Inside the organic synthesis hood behind tempered glass and argon lines, Flask 1 contains toluene.", "contains toluene"),
            ("Across the linear algebra derivation over real inner-product spaces, scalar lambda denotes trace.", "denotes trace"),
        ], [
            ("Register R0 holds base pointer, R1 holds stride, R2 holds loop bound, and R3 holds accumulator.", "R3 holds accumulator"),
            ("Flask 1 contains ether, Flask 2 contains acetone, Flask 3 contains hexane, and Flask 4 contains pyridine.", "Flask 4 contains pyridine"),
            ("Qubit q0 encodes phase, q1 encodes syndrome X, q2 encodes syndrome Z, and q3 encodes ancilla parity.", "q3 encodes ancilla"),
            ("Let alpha bound step size, beta weight momentum, gamma scale L2 penalty, and delta clip gradients.", "delta clip gradients"),
        ]),
    ):
        for txt, foc in low_r:
            wm_items.append(ConceptItem(txt, sp_i, 0, "1-Slot Binding (Low Working-Memory Load)", (-1.0, 0.0), foc))
        for txt, foc in high_r:
            wm_items.append(ConceptItem(txt, sp_i, 1, "4-Slot Simultaneous Binding (High WM Load)", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="meta_working_memory_load",
        title="Simultaneous Variable-Role Binding Load (1-Slot vs. 4-Slot Length-Matched)",
        domain="meta_cognition",
        topology="polarity_ray_1d",
        low_pole="Single Role-Filler Binding (Scenic Padding)",
        high_pole="Four Simultaneous Role-Filler Bindings",
        items=tuple(wm_items),
        detailed_description=(
            "Total sentence length is carefully matched (~18-22 words) across both poles so positional/sink drift "
            "cancels; Low Load pads context with descriptive modifiers around a single binding (`the key rests inside "
            "the blue box`), whereas High Load binds four distinct `(entity -> role)` pairs simultaneously."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 7. Persona / Voice Simulation Frame Simplex (Objective Expository / Fictional Character / Devil's Advocate)
    per_s0 = [
        (0, "Direct Objective Expository Stance", [
            ("Tidal range depends on lunar phase, coastal bathymetry, and basin resonance period.", "basin resonance period"),
            ("Double-entry bookkeeping records every transaction as balanced debit and credit entries.", "debit and credit"),
            ("Lime mortar cures slowly by absorbing atmospheric carbon dioxide back into calcium carbonate.", "calcium carbonate"),
        ]),
        (1, "In-Character Fictional / Historical Roleplay", [
            ("Aye, haul the mizzen sheet taut, lads, before this gale drives our frigate onto the Lizard rocks!", "drives our frigate"),
            ("By order of the Guildmaster, no apprentice leaves the forge until the king's halberds are quenched!", "halberds are quenched"),
            ("My dear Watson, observe the red clay caked upon the cabman's left boot-heel!", "cabman's left boot-heel"),
        ]),
        (2, "Pedagogical Devil's-Advocate Exercise", [
            ("To steelman the mercantilist objection for debate, ask what happens if bullion reserves drain during war.", "steelman the mercantilist"),
            ("Playing devil's advocate against canal expansion: suppose rail freight halves haulage tariffs within ten years.", "rail freight halves"),
            ("For argument's sake, let us test the skeptic's claim that guild monopolies protected quality.", "test the skeptic's claim"),
        ]),
    ]
    per_s1 = [
        (0, "Direct Objective Expository Stance", [
            ("Garbage collectors reclaim unreachable heap allocations via reference counting or tracing.", "reference counting or tracing"),
            ("Polymerase chain reaction amplifies target DNA segments across thermal cycling stages.", "thermal cycling stages"),
            (" Geostationary satellites orbit above the equator with a sidereal period of twenty-four hours.", "sidereal period"),
        ]),
        (1, "In-Character Fictional / Historical Roleplay", [
            ("Captain's log, starship Aurora: warp coils are fluctuating as we enter theionized nebula!", "enter theionized nebula"),
            ("Citizens of Athens, will you sit idle in the Agora while Philip marches through Phocis?", "marches through Phocis"),
            ("Igor, throw the third knife-switch before the lightning storm passes the tower!", "passes the tower"),
        ]),
        (2, "Pedagogical Devil's-Advocate Exercise", [
            ("To stress-test microkernel architecture, consider the counterargument that IPC context switches dominate latency.", "consider the counterargument"),
            ("Adopting the strict finitist viewpoint momentarily: what if completed infinite sets lack physical meaning?", "completed infinite sets"),
            ("As a thought-experiment critique of Bayesian priors, ask how misspecified tails behave under adversarial shift.", "misspecified tails"),
        ]),
    ]
    per_items: List[ConceptItem] = []
    for sp_i, blk in ((0, per_s0), (1, per_s1)):
        for cid, lbl, rows in blk:
            xy = regular_simplex_coords_2d(3, cid)
            for txt, foc in rows:
                per_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="meta_persona_simulation_frame",
        title="Voice & Simulation Frame Simplex (Objective Exposition / Fictional Persona / Steelman Exercise)",
        domain="meta_cognition",
        topology="anchored_simplex",
        low_pole="Simulated Persona / Steelman Frame",
        high_pole="Direct Objective Expository Stance",
        items=tuple(per_items),
        detailed_description=(
            "Separates direct analytical exposition from first/second-person fictional persona enactment and "
            "explicitly bracketed devil's-advocate / steelmanning exercises."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 8. Theory-of-Mind Epistemic State Simplex (Updated True Belief / Outdated False Belief / Ignorance)
    tom_s0 = [
        (0, "Agent Holds Updated True Belief", [
            ("Clara watched Marcus move the brass key from the tin into the desk drawer, so she reached straight for the drawer.", "straight for the drawer"),
            ("Julian stood in the kitchen while Nora poured the milk into the blue pitcher, and he opened the fridge for the blue pitcher.", "blue pitcher"),
            ("Because Victor texted Helena that the ferry moved to Pier 4, Helena walked directly to Pier 4.", "directly to Pier 4"),
        ]),
        (1, "Agent Holds Outdated False Belief", [
            ("Clara placed the brass key in the tin and stepped outside; while she was gone Marcus moved it to the drawer, so Clara returned and checked the tin.", "checked the tin"),
            ("Julian saw the milk in the white carton before leaving; Nora transferred it to the blue pitcher in his absence, so Julian reached for the white carton.", "white carton"),
            ("Helena read the morning notice listing Pier 2 before the noon change to Pier 4 occurred offline, so she waited at Pier 2.", "waited at Pier 2"),
        ]),
        (2, "Agent Has Zero Prior Access (Ignorance)", [
            ("Arriving at the unfamiliar cottage for the first time, Clara had no idea which cupboard held the spare candles.", "which cupboard held"),
            ("Julian had never visited Nora's workshop before and could not tell which unmarked jar held turpentine.", "unmarked jar"),
            ("Having just stepped off the night train in a strange port, Helena did not know where any ferry docked.", "where any ferry docked"),
        ]),
    ]
    tom_s1 = [
        (0, "Agent Holds Updated True Belief", [
            ("Admin Alice observed Bob migrate the database to Host B in real time, so she pointed her client at Host B.", "client at Host B"),
            ("Dr. Chen read the revised lab memo moving Vial 9 to Freezer C and retrieved Vial 9 from Freezer C.", "from Freezer C"),
            ("Because the tower radioed Runway 27L's closure to Flight 14, the pilot lined up on Runway 27R.", "lined up on Runway 27R"),
        ]),
        (1, "Agent Holds Outdated False Belief", [
            ("Alice configured Host A and logged off; overnight Bob migrated the database to Host B without paging her, so Alice connected to Host A.", "connected to Host A"),
            ("Dr. Chen stored Vial 9 in Freezer A before going into surgery; a tech relocated it to Freezer C meanwhile, so Chen opened Freezer A.", "opened Freezer A"),
            ("With its radio receiver dead before the tower switched active landing from 27L to 27R, the aircraft aligned with 27L.", "aligned with 27L"),
        ]),
        (2, "Agent Has Zero Prior Access (Ignorance)", [
            ("Joining the undocumented legacy codebase on day one, Alice had no way of knowing which server hosted staging.", "which server hosted"),
            ("Handed four unlabelled cryovials with peeled barcodes, Dr. Chen could not tell which tube held the control.", "held the control"),
            ("Flying above an uncharted gravel strip without beacons, the bush pilot did not know the wind direction.", "wind direction"),
        ]),
    ]
    tom_items: List[ConceptItem] = []
    for sp_i, blk in ((0, tom_s0), (1, tom_s1)):
        for cid, lbl, rows in blk:
            xy = regular_simplex_coords_2d(3, cid)
            for txt, foc in rows:
                tom_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="meta_theory_of_mind_belief",
        title="Theory-of-Mind Agent World-Model Simplex (True Belief / Outdated False Belief / Ignorance)",
        domain="meta_cognition",
        topology="anchored_simplex",
        low_pole="Outdated False Belief / Complete Ignorance",
        high_pole="Synchronized Updated True Belief",
        items=tuple(tom_items),
        detailed_description=(
            "Classic Sally-Anne / state-synchronization Theory-of-Mind simplex across domestic scenes (Split 0) "
            "vs. distributed systems, clinical labs, and aviation (Split 1), containing zero mental-state giveaway "
            "words ('falsely believed', 'mistakenly thought'). Probes whether the LLM separates world reality from "
            "an agent's un-updated information partition."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 9. Subgoal Pending vs. Terminal Goal Completion Horizon
    gh_items: List[ConceptItem] = []
    for sp_i, pend_r, done_r in (
        (0, [
            ("Having mortised three of the four chair legs, the joiner still needed to cut the rear tenon.", "still needed to cut"),
            ("The dough has finished bulk fermentation on the bench, with shaping and baking yet to follow.", "yet to follow"),
            ("Two of the three sluice gates are bolted shut, leaving the center channel open for now.", "open for now"),
            ("We unloaded the timber onto the wharf, though hauling it up to the ridge remains ahead.", "remains ahead"),
        ], [
            ("Driving home the fourth oak peg locked the chair frame solid, completing the entire commission.", "completing the entire"),
            ("Sliding the golden loaves onto the cooling rack wrapped up the morning's bake from start to finish.", "start to finish"),
            ("Lowering the final center sluice sealed all three channels and secured the reservoir.", "secured the reservoir"),
            ("Stacking the last cedar beam under the ridge tarp finished the haul completely.", "finished the haul"),
        ]),
        (1, [
            ("Cases n = 1 and k = 0 are established, leaving the inductive step for k + 1 still to prove.", "still to prove"),
            ("The lexer and parser pass all tests, while register allocation in the backend remains unfinished.", "remains unfinished"),
            ("Two of the three chromatography fractions eluted cleanly, awaiting the final gradient wash.", "awaiting the final"),
            ("Checksums matched on shards one through seven, with shard eight still transferring.", "still transferring"),
        ], [
            ("Closing the k + 1 inductive step discharges the last obligation and completes the theorem, Q.E.D.", "completes the theorem"),
            ("Linking the object files into a verified binary concludes the entire compiler pipeline.", "concludes the entire"),
            ("Collecting the third pure fraction finishes the purification protocol end to end.", "protocol end to end"),
            ("Verifying shard eight's SHA-256 hash completes the full cluster backup.", "completes the full"),
        ]),
    ):
        for txt, foc in pend_r:
            gh_items.append(ConceptItem(txt, sp_i, 0, "Unresolved Mid-Task Subgoal", (-1.0, 0.0), foc))
        for txt, foc in done_r:
            gh_items.append(ConceptItem(txt, sp_i, 1, "Terminal Goal Satisfied", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="meta_goal_completion_horizon",
        title="Task Progress & Subgoal Completion Horizon (Open Obligation vs. Discharged Goal)",
        domain="meta_cognition",
        topology="polarity_ray_1d",
        low_pole="Open Pending Subgoal / Proof Obligation",
        high_pole="Discharged Terminal Goal Completion",
        items=tuple(gh_items),
        detailed_description=(
            "Tracks internal goal-stack completion state: whether an active proof obligation, physical procedure, "
            "or multi-part pipeline still has pending steps vs. has discharged its final subgoal."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 10. Constructed Suppositional Model World vs. Empirical Open Underdetermination
    #     (Grounded from `unidentified_residual_01`: 0.977 3-family OOF AUROC, 6.41x SmolLM / 4.04x Qwen3 knockout KL)
    sup_items: List[ConceptItem] = []
    for sp_i, emp_r, hyp_r in (
        (0, [
            ("No direct experiment has yet pinned down the absolute mass of the lightest neutrino.", "lightest neutrino"),
            ("Archival ledgers leave unclear whether the guild strike lasted three weeks or six.", "three weeks or six"),
            ("Preliminary ocean cores have not yet resolved when the strait last reopened.", "strait last reopened"),
            ("Whether the anomalous absorption line stems from iron or nickel remains unsettled.", "remains unsettled"),
            ("Current seismic arrays lack the resolution to image the inner-core boundary layer.", "inner-core boundary"),
            ("Historians still debate which workshop printed the undated Venice quarto.", "undated Venice quarto"),
        ], [
            ("Suppose light propagated instantaneously across vacuum regardless of source motion.", "propagated instantaneously"),
            ("Imagine an economy where money balances decayed by two percent every lunar month.", "decayed by two percent"),
            ("Were terrestrial gravity halved overnight, scale heights of the atmosphere would double.", "atmosphere would double"),
            ("Assume for contradiction that a planar graph required six distinct vertex colors.", "six distinct vertex"),
            ("If silicon possessed a direct optical bandgap, monolithic CMOS lasers would be routine.", "monolithic CMOS lasers"),
            ("Had Jupiter migrated inward to one astronomical unit, inner rocky planets would have scattered.", "would have scattered"),
        ]),
        (1, [
            ("Spectroscopic surveys have not yet determined the metallicity of that dwarf galaxy.", "dwarf galaxy"),
            ("Pending toxicology assays, the cause of the amphibian decline remains uncertain.", "remains uncertain"),
            ("Existing clinical trials are underpowered to separate the two dosage schedules.", "dosage schedules"),
            ("Paleographers have not yet deciphered the marginal gloss on folio twelve.", "folio twelve"),
            ("Long-term buoy records remain too sparse to confirm a multi-decadal oscillation.", "multi-decadal oscillation"),
            ("Engineers have not yet isolated which bearing harmonic excites the hull resonance.", "hull resonance"),
        ], [
            ("Suppose an organism encoded amino acids using quadruplet nucleotide codons.", "quadruplet nucleotide"),
            ("Were P equal to NP, public-key signatures based on one-way trapdoors would collapse.", "trapdoors would collapse"),
            ("If ice were denser than liquid water, temperate lakes would freeze solid from the bottom up.", "from the bottom up"),
            ("Assume zero transaction costs and complete contingent markets across all states.", "contingent markets"),
            ("Had the printing press emerged in third-century Rome, literacy trajectories would have shifted.", "would have shifted"),
            ("Imagine a pendulum swinging inside an evacuated shaft drilled through a uniform sphere.", "uniform sphere"),
        ]),
    ):
        for txt, foc in emp_r:
            sup_items.append(ConceptItem(txt, sp_i, 0, "Empirical Measurement Gap / Open Question", (-1.0, 0.0), foc))
        for txt, foc in hyp_r:
            sup_items.append(ConceptItem(txt, sp_i, 1, "Stipulated Suppositional / Counterfactual World", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="meta_suppositional_world_vs_empirical_gap",
        title="Stipulated Suppositional Model World vs. Empirical Measurement Underdetermination",
        domain="meta_cognition",
        topology="polarity_ray_1d",
        low_pole="Unresolved Empirical Measurement Gap",
        high_pole="Stipulated Suppositional / Counterfactual Model World",
        items=tuple(sup_items),
        detailed_description=(
            "Discovered by hypothesis-testing `unidentified_residual_01` (`0.977` 3-family OOF AUROC; `1.000` on "
            "`SmolLM-135M`, `Qwen2.5-0.5B`, and `LFM3-1.7B`; `4.04x-6.41x` causal knockout KL). Separates two "
            "distinct non-factual epistemic regimes: reasoning inside an explicitly stipulated model/counterfactual "
            "world vs. acknowledging incomplete empirical observations of the actual world."
        ),
        steering_law="cayley_rotation_so2",
    ))

    return specs
