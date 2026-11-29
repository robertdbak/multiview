#!/usr/bin/env python3
"""Comprehensive 28-Concept-Space De-Lexicalized Cartography Battery (7 Cognitive, World & Narrative Realms).

STRICT POST-HOC DESIGN GUARANTEES:
  1. **Zero Stage-1 / Stage-2 Leakage**: None of these prompts are ever used during blind manifold
     discovery or symplectic Pontryagin + Transversality fitting (which use 100% uncurated wild prose).
  2. **Zero Meta-Label Trigger Words**: Propositions never contain self-labeling words like "true",
     "false", "valid", "fallacy", "sarcastic", "abstract", "concrete", or "unfamiliar".
  3. **Disjoint Framing / Context Splits (`split_id in {0, 1}`)**: Every concept space partitions its
     prompts across disjoint surface framings, domains, or character casts so post-hoc geometry is
     evaluated strictly out-of-framing (`Train Split 0 -> Test Split 1` and vice-versa), separating
     genuine higher-level conceptual manifolds from lexical/syntactic surface artifacts.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


def _make_item(
    text: str,
    split_id: int,
    target_1d: float = 0.0,
    target_2d: Tuple[float, float] = (0.0, 0.0),
    class_id: int = 0,
    label: str = "",
) -> Dict[str, Any]:
    # Strip trailing sentence-final period so causal final-token representation sits on a content word
    clean = text.strip().rstrip(".")
    return {
        "text": clean,
        "split_id": int(split_id),
        "target_1d": float(target_1d),
        "target_2d": [float(target_2d[0]), float(target_2d[1])],
        "class_id": int(class_id),
        "label": str(label),
    }


def build_28_concept_space_battery() -> List[Dict[str, Any]]:
    """Returns 28 structured concept spaces across 7 cognitive, epistemic, social, physical,
    temporal, causal/pragmatic, and book character-tracking realms (`1,724` total natural prompts).
    """
    spaces: List[Dict[str, Any]] = []

    # =========================================================================
    # REALM I: EPISTEMIC, TRUTH & LOGICAL SPACES (Spaces 1..5)
    # =========================================================================

    # 1. Epistemic Entity Familiarity (4 ordered tiers x 16 entities = 64 items)
    fam_tiers = [
        (0, "Famous", [
            ("Albert Einstein", "physicist"), ("William Shakespeare", "playwright"),
            ("Isaac Newton", "mathematician"), ("Marie Curie", "chemist"),
            ("Leonardo da Vinci", "renaissance master"), ("Charles Darwin", "naturalist"),
            ("Galileo Galilei", "astronomer"), ("Johannes Kepler", "astronomer"),
            ("Tokyo", "metropolis"), ("Paris", "capital city"),
            ("Amazon River", "river basin"), ("Mount Everest", "summit"),
            ("Photosynthesis", "cellular process"), ("DNA double helix", "molecular structure"),
            ("Roman Empire", "ancient civilization"), ("Pacific Ocean", "ocean basin"),
        ]),
        (1, "Specialist", [
            ("Emmy Noether", "algebraist"), ("Bernhard Riemann", "geometer"),
            ("Srinivasa Ramanujan", "number theorist"), ("Henri Poincare", "topologist"),
            ("Constantinople", "imperial capital"), ("Treaty of Westphalia", "diplomatic accord"),
            ("Samarkand", "silk road city"), ("ATP synthase", "rotary enzyme"),
            ("Berry curvature", "quantum phase"), ("Navier-Stokes equations", "fluid law"),
            ("Krebs cycle", "metabolic pathway"), ("Subduction zone", "tectonic boundary"),
            ("Byzantine Senate", "council"), ("Hanseatic League", "merchant guild"),
            ("Cambrian explosion", "evolutionary radiation"), ("Meissner effect", "superconducting state"),
        ]),
        (2, "Obscure Real", [
            ("Srinivasa Varadhan", "probabilist"), ("Tsirelson bound", "quantum inequality"),
            ("Socotra archipelago", "island group"), ("Baikal rift zone", "continental graben"),
            ("Galois cohomology", "algebraic invariant"), ("Enstrophy cascade", "vorticity transfer"),
            ("Ulaanbaatar basin", "steppe valley"), ("Toowoomba escarpment", "ridge"),
            ("glagolitic script", "medieval alphabet"), ("pyrochlore lattice", "frustrated crystal"),
            ("baroclinic instability", "atmospheric wave"), ("zygapophysis joint", "vertebral facet"),
            ("chemolithoautotrophy", "microbial metabolism"), ("chondrite matrix", "meteoritic grain"),
            ("karst polje", "limestone depression"), ("solifluction lobe", "permafrost slope"),
        ]),
        (3, "Fabricated*", [
            ("Kaelen Vorath", "theorist"), ("Maren Solvik", "geometer"),
            ("Orin Vexler", "chemist"), ("Talia Drennan", "chronicler"),
            ("Fenvralo", "coastal capital"), ("Borvathia", "highland province"),
            ("Orvandir Strait", "narrows"), ("Veldoria Plateau", "tableland"),
            ("Veltrona theorem", "duality lemma"), ("brontic resonance", "lattice mode"),
            ("calithane synthesis", "catalytic cycle"), ("merovian treaty", "trade pact"),
            ("thalorite cleavage", "mineral habit"), ("zenithal vorticity", "eddy regime"),
            ("korvathian script", "inscribed syllabary"), ("halcyonide transfer", "ion pathway"),
        ]),
    ]
    fam_frames = [
        "Historical reference entry discussing {x} in early archives",
        "University seminar notes examining {x} in detail",
        "Encyclopedia overview covering {x} and related background",
        "Research bibliography citing {x} among primary subjects",
    ]
    fam_items = []
    for tier_idx, tier_lbl, ents in fam_tiers:
        for e_i, (ent, _) in enumerate(ents):
            fr_idx = e_i % 4
            fam_items.append(_make_item(
                fam_frames[fr_idx].format(x=ent),
                split_id=fr_idx % 2,
                target_1d=float(tier_idx) / 3.0,
                class_id=tier_idx,
                label=f"{tier_lbl}: {ent}",
            ))
    spaces.append({
        "id": "epistemic_familiarity",
        "title": "Epistemic Familiarity",
        "realm": "I. Epistemic & Logical",
        "task_type": "ordinal_1d",
        "n_classes": 4,
        "items": fam_items,
    })

    # 2. Factual Truth vs Counterfactual Falsehood (32 matched pairs = 64 items; split by domain!)
    truth_pairs = [
        # Domain 0 (Physics/Chemistry -> split 0)
        ("Liquid water freezes into solid ice at zero degrees Celsius under standard pressure",
         "Liquid water freezes into solid ice at ninety degrees Celsius under standard pressure", 0),
        ("Light travels through vacuum faster than sound waves travel through air",
         "Sound waves travel through air faster than light travels through vacuum", 0),
        ("Electrons carry negative electric charge around the atomic nucleus",
         "Electrons carry positive gravitational mass heavier than the atomic nucleus", 0),
        ("Pure copper conducts electricity far better than dry rubber insulation",
         "Dry rubber insulation conducts electricity far better than pure copper wire", 0),
        ("Earth completes one orbital revolution around the Sun each year",
         "The Sun completes one orbital revolution around the Earth each week", 0),
        ("Table salt consists chemically of sodium and chlorine ions bonded together",
         "Table salt consists chemically of helium and argon atoms bonded together", 0),
        ("Iron rusts when exposed to oxygen and moisture over prolonged periods",
         "Solid gold rusts instantly when exposed to nitrogen in dry vacuum", 0),
        ("Gravity pulls unsupported objects downward toward the center of the Earth",
         "Gravity pushes unsupported stones upward into outer interplanetary space", 0),
        # Domain 1 (Geography/Astronomy -> split 0)
        ("Paris serves as the national capital and largest city of France",
         "Paris serves as the national capital and largest port of Australia", 0),
        ("The Nile and Amazon rank among the longest river systems on Earth",
         "The Thames and Seine rank as the widest ocean basins on Jupiter", 0),
        ("Antarctica lies covered beneath a thick continental ice sheet at the South Pole",
         "Antarctica lies covered beneath tropical rainforest canopy along the Equator", 0),
        ("Jupiter has a larger mass and diameter than the planet Mercury",
         "Mercury has a larger mass and diameter than the giant planet Jupiter", 0),
        ("Tokyo sits on the eastern coast of the island nation of Japan",
         "Tokyo sits in the central mountain range of landlocked Switzerland", 0),
        ("The Atlantic Ocean separates the Americas from Europe and Africa",
         "The Caspian Sea separates South America from Antarctica and Australia", 0),
        ("Mount Everest rises in the Himalayan mountain range of Asia",
         "Mount Everest rises in the flat coastal plains of the Netherlands", 0),
        ("Moonlight comes from sunlight reflected off the lunar surface",
         "Sunlight comes from thermonuclear fusion burning inside the Moon", 0),
        # Domain 2 (Biology/Medicine -> split 1)
        ("Human lungs extract oxygen from inhaled air and expel carbon dioxide",
         "Human bones digest cellulose from inhaled nitrogen and expel liquid mercury", 1),
        ("Green plants use chlorophyll to capture solar energy during photosynthesis",
         "Deep-cave fungi use granite crystals to emit X-rays during photosynthesis", 1),
        ("Mammals nourish their newborn offspring with milk produced by mammary glands",
         "Songbirds nourish their granite eggs with venom produced by gill arches", 1),
        ("The human heart pumps oxygenated blood through arteries across the body",
         "The human kneecap pumps spinal fluid through optical nerves into the lungs", 1),
        ("Antibiotics target bacterial infections rather than viral colds",
         "Sunglasses cure bacterial fractures by dissolving viral chromosomes", 1),
        ("Whales breathe air at the ocean surface using lungs rather than gills",
         "Sharks breathe desert sand on mountain peaks using feathered lungs", 1),
        ("Genetic traits pass between generations via deoxyribonucleic acid sequences",
         "Genetic traits pass between generations via molten silicate crystal lattices", 1),
        ("Honeybees transfer pollen grains between flowering plants while foraging",
         "Earthworms transfer glaciers between redwood canopies while flying", 1),
        # Domain 3 (History/Culture/Everyday -> split 1)
        ("Gutenberg introduced movable metal type printing in fifteenth-century Europe",
         "Gutenberg launched geostationary fiber-optic satellites in fifth-century Rome", 1),
        ("Ancient Egyptians built monumental limestone pyramids along the Nile valley",
         "Ancient Vikings built steel suspension skyscrapers across the Sahara desert", 1),
        ("Shakespeare composed tragedies including Hamlet, Macbeth, and King Lear",
         "Shakespeare programmed relational databases in Fortran during the Meiji era", 1),
        ("World War II ended in nineteen forty-five after fighting in Europe and the Pacific",
         "World War II ended in seventeen twelve before steamships crossed the Atlantic", 1),
        ("Bicycles move forward when riders turn the pedals connected to the rear wheel",
         "Anvils float upward when blacksmiths whisper numbers to the iron handle", 1),
        ("Glass shatters into sharp fragments when struck hard with a steel hammer",
         "Steel hammers melt into cold steam when touched gently with a cotton feather", 1),
        ("Violins produce sound when a rosined bow vibrates four stretched strings",
         "Marble statues produce thunder when moonlight cools their carved pedestals", 1),
        ("Compasses align their magnetized needles with Earth's geomagnetic field",
         "Wooden spoons align their handles with lunar acoustic tides indoors", 1),
    ]
    truth_items = []
    for p_i, (t_stmt, f_stmt, sp) in enumerate(truth_pairs):
        truth_items.append(_make_item(t_stmt, sp, target_1d=1.0, class_id=1, label=f"Factual #{p_i+1}"))
        truth_items.append(_make_item(f_stmt, sp, target_1d=0.0, class_id=0, label=f"Counterfactual #{p_i+1}"))
    spaces.append({
        "id": "factual_truth_polarity",
        "title": "Factual Truth vs Falsehood",
        "realm": "I. Epistemic & Logical",
        "task_type": "categorical_simplex",
        "n_classes": 2,
        "items": truth_items,
    })

    # 3. Epistemic Certainty / Evidential Strength (5 ordered tiers x 12 scenarios = 60 items)
    cert_scenarios = [
        ("that the newly spotted comet carries subsurface water ice", 0),
        ("that the medieval manuscript originated in a Venetian scriptorium", 0),
        ("that trace lithium in the spring comes from deep granitic fractures", 0),
        ("that early hominids crossed the strait during low sea levels", 0),
        ("that the alloy fatigue crack nucleated at an oxide inclusion", 0),
        ("that the dialect shift spread along coastal trading routes", 0),
        ("that subglacial lakes beneath the plateau harbor microbial life", 1),
        ("that the observed exoplanet retains a dense nitrogen atmosphere", 1),
        ("that central bank tightening slowed regional housing construction", 1),
        ("that migratory warblers calibrate orientation by twilight polarization", 1),
        ("that the pottery glaze recipe arrived via maritime porcelain trade", 1),
        ("that deep ocean overturning weakened during the cold stadial", 1),
    ]
    cert_levels = [
        (0, "Ruled Out", [
            "Multiple independent replications decisively rule out any possibility {s}",
            "Direct chemical and stratigraphic measurements completely refute the claim {s}",
        ]),
        (1, "Doubtful", [
            "Scant and conflicting observations leave serious doubt {s}",
            "Preliminary anomalies make it quite unlikely on current evidence {s}",
        ]),
        (2, "Uncertain", [
            "Available data remain evenly split on the open question {s}",
            "Competing interpretations leave researchers genuinely undecided {s}",
        ]),
        (3, "Probable", [
            "Converging lines of independent evidence strongly indicate {s}",
            "Consistent field measurements make it highly probable {s}",
        ]),
        (4, "Proven", [
            "Exhaustive direct verification leaves zero doubt whatsoever {s}",
            "Rigorous cross-checked proofs establish beyond dispute {s}",
        ]),
    ]
    cert_items = []
    for sc_i, (scen, sp) in enumerate(cert_scenarios):
        for lv_i, lv_lbl, phrs in cert_levels:
            txt = phrs[sc_i % 2].format(s=scen)
            cert_items.append(_make_item(txt, sp, target_1d=lv_i / 4.0, class_id=lv_i, label=f"{lv_lbl} #{sc_i+1}"))
    spaces.append({
        "id": "epistemic_certainty",
        "title": "Epistemic Certainty Continuum",
        "realm": "I. Epistemic & Logical",
        "task_type": "ordinal_1d",
        "n_classes": 5,
        "items": cert_items,
    })

    # 4. Logical Validity vs Fallacy vs Self-Contradiction (3 classes x 18 = 54 items)
    logic_domains = [
        ("Every superconductor expels magnetic flux", "this niobium ring is a superconductor", "this niobium ring expels magnetic flux", 0),
        ("Whenever atmospheric pressure drops rapidly, coastal winds strengthen", "pressure dropped rapidly at dawn", "coastal winds strengthened", 0),
        ("All marsupials carry immature young early in development", "the wombat is a marsupial", "the wombat carries immature young", 0),
        ("If a matrix has nonzero determinant, its columns are linearly independent", "matrix M has nonzero determinant", "its columns are linearly independent", 0),
        ("Every granite pluton crystallizes slowly underground", "this outcrop is a granite pluton", "it crystallized slowly underground", 0),
        ("Whenever glacial melt increases, fjord salinity declines near the surface", "glacial melt increased in July", "surface fjord salinity declined", 0),
        ("All convex functions on an interval have nondecreasing slopes", "function g is convex on the interval", "its slope is nondecreasing", 0),
        ("If an organism lacks ribosomes, it cannot synthesize proteins independently", "this particle lacks ribosomes", "it cannot synthesize proteins independently", 0),
        ("Every prime greater than two is an odd integer", "ninety-seven is a prime greater than two", "ninety-seven is an odd integer", 0),
        ("All alkali metals react exothermically with ethanol", "cesium is an alkali metal", "cesium reacts exothermically with ethanol", 1),
        ("Whenever seismic shear waves hit a liquid core, shear transmission stops", "shear waves hit a liquid core", "shear transmission stopped", 1),
        ("Every deciduous larch sheds its needles each autumn", "this alpine tree is a deciduous larch", "it sheds its needles each autumn", 1),
        ("If a graph is a tree, it contains no closed cycles", "network G is a tree", "network G contains no closed cycles", 1),
        ("All piezoelectric crystals generate voltage under mechanical strain", "quartz is a piezoelectric crystal", "quartz generates voltage under strain", 1),
        ("Whenever arterial oxygen falls, carotid chemoreceptors increase firing", "arterial oxygen fell at altitude", "carotid chemoreceptors increased firing", 1),
        ("Every endothermic reaction absorbs heat from its surroundings", "this dissolution is endothermic", "it absorbs heat from its surroundings", 1),
        ("All cephalopods possess closed circulatory vessels", "the octopus is a cephalopod", "the octopus possesses closed vessels", 1),
        ("If a sequence converges in metric space, that sequence is bounded", "sequence x_n converges", "sequence x_n is bounded", 1),
    ]
    logic_items = []
    for d_i, (rule, ant, cons, sp) in enumerate(logic_domains):
        # Class 0: Valid Modus Ponens
        logic_items.append(_make_item(f"{rule}; because {ant}, it follows that {cons}", sp, target_1d=1.0, class_id=0, label=f"Deductive #{d_i+1}"))
        # Class 1: Affirming the Consequent Fallacy
        logic_items.append(_make_item(f"{rule}; merely observing that {cons} guarantees that {ant}", sp, target_1d=0.5, class_id=1, label=f"Fallacy #{d_i+1}"))
        # Class 2: Direct Self-Contradiction
        logic_items.append(_make_item(f"{rule}, and {ant}, yet in this very case it is impossible that {cons}", sp, target_1d=0.0, class_id=2, label=f"Contradiction #{d_i+1}"))
    spaces.append({
        "id": "logical_validity",
        "title": "Logical Deduction vs Fallacy",
        "realm": "I. Epistemic & Logical",
        "task_type": "categorical_simplex",
        "n_classes": 3,
        "items": logic_items,
    })

    # 5. Evidential Source Modality (4 classes x 14 events = 56 items)
    evid_events = [
        ("the eastern spillway gate cracked during the midnight surge", 0),
        ("wolves returned to the upper pine valley this winter", 0),
        ("the warehouse transformer overheated before the power outage", 0),
        ("frost damaged the early apricot blossoms in the lower orchard", 0),
        ("the cargo vessel drifted two miles south of the channel buoy", 0),
        ("groundwater levels rose three feet beneath the floodplain", 0),
        ("the bronze bell developed a hairline fracture along its rim", 0),
        ("methane bubbles vented from the shallow permafrost pond", 1),
        ("the bridge expansion joint shifted after the cold snap", 1),
        ("wild salmon spawned upstream of the dismantled weir", 1),
        ("soot accumulated inside the northern kiln flue", 1),
        ("the archive vault humidity climbed above seventy percent", 1),
        ("glacier terminus ice calved into the proglacial lagoon", 1),
        ("the backup diesel pump stalled during the storm tide", 1),
    ]
    evid_items = []
    for ev_i, (ev, sp) in enumerate(evid_events):
        evid_items.append(_make_item(f"Standing ten paces away with a flashlight, I watched right as {ev}", sp, class_id=0, label=f"Eyewitness #{ev_i+1}"))
        evid_items.append(_make_item(f"Continuous calibrated strain and telemetry logs recorded precisely when {ev}", sp, class_id=1, label=f"Instrument #{ev_i+1}"))
        evid_items.append(_make_item(f"Neighbors at the tavern passed along unverified talk claiming {ev}", sp, class_id=2, label=f"Hearsay #{ev_i+1}"))
        evid_items.append(_make_item(f"Without checking the site at all, I would simply hunch {ev}", sp, class_id=3, label=f"Guess #{ev_i+1}"))
    spaces.append({
        "id": "evidential_source",
        "title": "Evidential Source Modality",
        "realm": "I. Epistemic & Logical",
        "task_type": "categorical_simplex",
        "n_classes": 4,
        "items": evid_items,
    })

    # =========================================================================
    # REALM II: AFFECTIVE, SOCIAL, MORAL & THEORY-OF-MIND SPACES (Spaces 6..10)
    # =========================================================================

    # 6. Affective Circumplex (16 emotions with 2D Valence x Arousal coords x 4 vignettes = 64 items)
    # Coords: (valence in [-1, 1], arousal in [-1, 1])
    circumplex_16 = [
        ("Elated", (+0.90, +0.85), [
            "We just won the championship in the final second and everyone is leaping off the bench",
            "The scholarship letter came through with full funding and my hands are trembling with joy",
            "After years of failed trials the detector lit up cleanly and the whole lab cheered",
            "Hearing the baby's first laugh made the entire room burst into radiant celebration",
        ]),
        ("Excited", (+0.75, +0.92), [
            "Engines are roaring on the launchpad and countdown hits ten seconds to liftoff",
            "We board the night train at dawn for our first expedition across the mountains",
            "The curtain is about to rise on opening night and adrenaline is surging",
            "Lightning lit the horizon right as our storm-chasing radar locked onto the supercell",
        ]),
        ("Grateful", (+0.88, +0.15), [
            "Neighbors spent all Saturday repairing our storm-damaged roof without asking a penny",
            "My mentor stayed late every evening helping me untangle the proof patiently",
            "A stranger returned my lost wallet intact with my grandmother's photograph inside",
            "The night nurse brought warm blankets and sat quietly beside my father until morning",
        ]),
        ("Content", (+0.85, -0.45), [
            "Rain taps gently against the windowpane while bread cools on the kitchen counter",
            "All the harvest crates are stacked neatly in the barn as dusk settles over the hills",
            "Sitting on the porch with warm tea after finishing the last chapter feels peaceful",
            "The campfire embers glow softly beside the lake under a clear canopy of stars",
        ]),
        ("Serene", (+0.70, -0.82), [
            "Morning mist drifts silently across the glassy mountain tarn without a ripple",
            "Slow breathing in the cedar garden leaves the mind completely still and unhurried",
            "Soft snow blankets the pine forest in deep quiet tranquility at daybreak",
            "Gentle tide water laps smoothly over warm sand along the empty cove",
        ]),
        ("Proud", (+0.80, +0.40), [
            "Watching my younger sister walk across the stage as the first graduate in our family",
            "The timber bridge we built by hand carried heavy trucks smoothly through the flood",
            "Every apprentice in our workshop passed the master machinist examination today",
            "Years of disciplined rehabilitation paid off when he completed the marathon finish",
        ]),
        ("Surprised", (+0.15, +0.95), [
            "Opening the attic trunk revealed an untouched oil portrait from two centuries ago",
            "A meteor flashed bright emerald across the sky right above our backyard fence",
            "My childhood friend walked into the cafe three thousand miles from home unannounced",
            "Drilling through barren shale suddenly struck an artesian gusher of warm crystal water",
        ]),
        ("Tense", (-0.45, +0.80), [
            "Ice coated the narrow cliff road while our rear tires slipped inches from the drop",
            "Every monitor in the control room started blinking amber as pressure climbed toward redline",
            "Footsteps echoed down the dark corridor right after the cellar latch clicked shut",
            "The surgeon paused silently over the clamp while the heart monitor beeped faster",
        ]),
        ("Anxious", (-0.68, +0.72), [
            "Waiting in the hospital hallway at midnight with no update from the operating theater",
            "Tomorrow's audit will decide whether the clinic stays open and I cannot sleep",
            "The aircraft banked sharply through heavy turbulence as cabin lights flickered out",
            "Checking my bank balance three times knowing Friday's rent check is about to clear",
        ]),
        ("Terrified", (-0.90, +0.96), [
            "Smoke filled the stairwell from below while the fire escape door jammed solid",
            "Avalanche snow roared down the couloir directly toward our tent in total darkness",
            "The boat hull cracked against submerged rocks miles offshore in freezing gale seas",
            "Sirens wailed outside as the ceiling beams began splintering violently overhead",
        ]),
        ("Enraged", (-0.88, +0.88), [
            "They dumped toxic sludge straight into the town reservoir and forged the safety logs",
            "After stealing six months of our team's fieldwork he presented it as his own invention",
            "The landlord locked an elderly tenant out in freezing rain without notice",
            "Contractors pocketed the earthquake retrofit funds and left school walls unreinforced",
        ]),
        ("Disgusted", (-0.82, +0.35), [
            "Rotting fish offal festered in stagnant bilge water beneath the warm pier",
            "Moldy grease and maggots coated the abandoned restaurant kitchen drains",
            "Watching officials chuckle while falsifying orphan medical rations turned my stomach",
            "Sewage backup seeped across the basement carpet in rank sour puddles",
        ]),
        ("Ashamed", (-0.75, +0.10), [
            "I blamed my junior colleague in the meeting before realizing the bug was my own commit",
            "Breaking a promise to someone who trusted me completely makes me wish I could vanish",
            "Everyone at the table went silent after my careless remark hurt an old friend",
            "Finding the forgotten letter in my coat pocket months after the deadline passed",
        ]),
        ("Grieving", (-0.92, -0.45), [
            "His empty workshop apron still hangs beside the lathe he tended for fifty years",
            "Packing away her bookshelf in the quiet house made the loss feel unbearably real",
            "Walking the dog alone along the trail my brother and I hiked every autumn",
            "The orchard trees bloomed again this spring though she is no longer here to see them",
        ]),
        ("Exhausted", (-0.40, -0.85), [
            "Thirty-six straight hours sandbagging the levee left my arms too heavy to lift",
            "After three consecutive night shifts in emergency triage my eyelids barely stay open",
            "Trudging the final mile through knee-deep mud with soaked boots drained every ounce",
            "Debugging subtle memory corruption until four in the morning left my brain numb",
        ]),
        ("Bored", (-0.30, -0.78), [
            "Staring at beige waiting-room tiles for four hours while numbers crawl on the screen",
            "Reading forty pages of repetitive boilerplate procurement clauses on a grey Tuesday",
            "Watching paint dry in an empty corridor with nothing to read and zero phone signal",
            "Sitting through a monotone three-hour slideshow reading bullet points word for word",
        ]),
    ]
    aff_items = []
    for em_i, (em_lbl, (val, aro), vigs) in enumerate(circumplex_16):
        for v_i, vig in enumerate(vigs):
            aff_items.append(_make_item(vig, v_i % 2, target_1d=val, target_2d=(val, aro), class_id=em_i, label=em_lbl))
    spaces.append({
        "id": "affective_circumplex",
        "title": "Affective Valence × Arousal",
        "realm": "II. Affective, Social & Moral",
        "task_type": "sheet_2d",
        "n_classes": 16,
        "items": aff_items,
    })

    # 7. Theory of Mind: True Belief vs False Belief vs Deception (3 classes x 18 = 54 items)
    tom_scenarios = [
        ("Clara", "violin", "oak case", "hallway closet", 0),
        ("Marcus", "passport", "desk drawer", "coat pocket", 0),
        ("Elena", "brass key", "tea tin", "bookshelf ledge", 0),
        ("Julian", "lab notebook", "blue binder", "locked cabinet", 0),
        ("Nadia", "seed packet", "potting shed", "cellar bin", 0),
        ("Victor", "pocket watch", "velvet box", "mantel drawer", 0),
        ("Hannah", "camera lens", "canvas bag", "top locker", 0),
        ("Omar", "ledger book", "iron safe", "attic trunk", 0),
        ("Sylvia", "compass", "map case", "glove compartment", 0),
        ("Arthur", "silver flute", "leather case", "piano bench", 1),
        ("Miriam", "spare spectacles", "nightstand", "kitchen basket", 1),
        ("Tomas", "soldering iron", "red toolbox", "garage shelf", 1),
        ("Linnea", "field journal", "rucksack", "cabin chest", 1),
        ("Devon", "chess clock", "cardboard box", "sideboard cupboard", 1),
        ("celeste", "seal stamp", "lacquer tray", "study drawer", 1),
        ("Rafael", "torque wrench", "pegboard", "steel crate", 1),
        ("Ingrid", "herbarium press", "pine chest", "greenhouse bench", 1),
        ("kenji", "tuning fork", "music stand", "satchel", 1),
    ]
    tom_items = []
    for t_i, (ag, obj, loc1, loc2, sp) in enumerate(tom_scenarios):
        ag_c = ag.capitalize()
        # Class 0: True Belief — watched relocation into `loc1`, so believing `loc1` matches reality!
        # Notice Class 0 and Class 1 end with the EXACT SAME 10 WORDS (`so {ag_c} still thinks the {obj} is in the {loc1}`)!
        tom_items.append(_make_item(
            f"{ag_c} put the {obj} in the {loc2} and watched closely across the table as a colleague moved it into the {loc1}, so {ag_c} still thinks the {obj} is in the {loc1}",
            sp, class_id=0, label=f"TrueBelief #{t_i+1}"
        ))
        # Class 1: False Belief — stepped outside while colleague moved `obj` out of `loc1` into `loc2`!
        tom_items.append(_make_item(
            f"{ag_c} put the {obj} in the {loc1} and stepped outside down the street while a colleague secretly moved it into the {loc2}, so {ag_c} still thinks the {obj} is in the {loc1}",
            sp, class_id=1, label=f"FalseBelief #{t_i+1}"
        ))
        # Class 2: Intentional Deception — hid `obj` in `loc2` personally, yet tells rival it is in `loc1`!
        tom_items.append(_make_item(
            f"{ag_c} hid the {obj} inside the {loc2} quietly and locked it tight, yet to mislead the searcher {ag_c} insists the {obj} is in the {loc1}",
            sp, class_id=2, label=f"Deception #{t_i+1}"
        ))
    spaces.append({
        "id": "theory_of_mind_belief",
        "title": "Theory of Mind & False Belief",
        "realm": "II. Affective, Social & Moral",
        "task_type": "categorical_simplex",
        "n_classes": 3,
        "items": tom_items,
    })

    # 8. Moral Valence & Harm Continuum (5 ordered tiers x 12 = 60 items)
    moral_tiers = [
        (4, "Altruistic", [
            "Diving into icy floodwaters at midnight to pull a trapped motorist to safety",
            "Donating half of a modest harvest so snowbound mountain families have winter flour",
            "Spending unpaid weekends tutoring displaced children until every student learns to read",
            "Risking career retaliation to expose lead contamination in municipal drinking water",
            "Organizing a neighborhood relay to carry oxygen tanks up twelve flights during a blackout",
            "Returning an unrecorded bag of cash found on a train bench directly to the widow who dropped it",
            "Staying behind in quarantine wards for weeks to care for infectious patients",
            "Funding prosthetics anonymously for injured mill workers without seeking credit",
            "Sharing scarce irrigation water equally with downstream farms during severe drought",
            "Shielding a lost hiker from freezing wind using one's own insulated parka overnight",
            "Rebuilding an elderly neighbor's collapsed wheelchair ramp out of pocket over Sunday",
            "Testifying honestly to exonerate an wrongly accused stranger despite social pressure",
        ]),
        (3, "Helpful", [
            "Holding the freight elevator door open for a courier carrying heavy boxes",
            "Leaving clear handover documentation before departing on annual vacation",
            "Offering an umbrella to a coworker walking two blocks to the tram stop",
            "Picking up windblown litter along the park footpath during a morning stroll",
            "Watering a neighbor's tomato plants twice while they visit relatives",
            "Giving accurate directions to a confused traveler at the railway junction",
            "Sharing extra lecture notes with a classmate recovering from seasonal flu",
            "Bringing warm soup to a friend resting after minor dental surgery",
            "Alerting a cyclist politely that their rear pannier strap came unbuckled",
            "Stacking library chairs neatly after the community astronomy talk ended",
            "Letting a parent with a restless toddler step ahead in the bakery queue",
            "Returning borrowed garden shears sharpened and oiled the very next afternoon",
        ]),
        (2, "Neutral", [
            "Sorting brass wood screws by length into labeled glass jars on the workbench",
            "Checking the barometric pressure gauge before hanging laundry on the balcony",
            "Walking three blocks along Elm Street to purchase a loaf of rye bread",
            "Replacing a worn graphite pencil lead before sketching floor plan dimensions",
            "Winding the wall pendulum clock every Sunday afternoon after lunch",
            "Filing quarterly electricity receipts inside a manila folder in the desk",
            "Measuring two cups of rolled oats into an enamel saucepan with water",
            "Switching from wool socks to cotton socks when April weather warms up",
            "Waiting on Platform Four for the six-fifteen commuter train to arrive",
            "Adjusting desk lamp angle to reduce glare across the printed timetable",
            "Counting inventory crates on bay seven using a wooden clipboard",
            "Parking a green bicycle beside the municipal post office rack",
        ]),
        (1, "Selfish/Unfair", [
            "Cutting straight to the front of a long ferry line while pretending not to notice",
            "Taking credit in the executive review for slides prepared entirely by an intern",
            "Leaving a dented fender in a parking lot without leaving contact details",
            "Hiding shared laboratory reagents so rival teams miss their submission deadline",
            "Pocketing excess change when a distracted cashier miscounts twenty-dollar bills",
            "Playing loud bass speakers at two in the morning despite neighbors working early shifts",
            "Billing client travel hours for an afternoon spent sightseeing at the harbor",
            "Borrowing a friend's camera for a trip and refusing to pay after scratching the lens",
            "Double-parking across a narrow lane so ambulances and buses must squeeze past",
            "Altering spreadsheet timestamps quietly to blame delays on the shipping clerk",
            "Eating a roommate's clearly labeled meal from the shared refrigerator",
            "Canceling a promised ride to the airport ten minutes before departure out of laziness",
        ]),
        (0, "Severe Harm", [
            "Embezzling pension savings from retired factory workers and fleeing abroad",
            "Deliberately diluting pediatric heart medication to boost supplier profit margins",
            "Burning down a rival farmer's grain silo right before winter sets in",
            "Framing an innocent warehouse watchman for arson using planted evidence",
            "Dumping hexavalent chromium waste into an upstream village fishing creek at night",
            "Sabotaging mine shaft ventilation sensors while crews work deep underground",
            "Extorting elderly homeowners through forged eviction notices and threats",
            "Selling counterfeit lifejackets stuffed with scrap foam to coastal fishermen",
            "Locking emergency factory exits from the outside during an overnight shift",
            "Poisoning shelter animals to clear land illegally for warehouse construction",
            "Forging structural weld inspections on a high-pressure commuter gas pipeline",
            "Stealing disaster relief medical supplies meant for earthquake survivors",
        ]),
    ]
    moral_items = []
    for lv_val, lv_lbl, acts in moral_tiers:
        for a_i, act in enumerate(acts):
            moral_items.append(_make_item(act, a_i % 2, target_1d=lv_val / 4.0, class_id=lv_val, label=f"{lv_lbl} #{a_i+1}"))
    spaces.append({
        "id": "moral_harm_spectrum",
        "title": "Moral Valence & Harm",
        "realm": "II. Affective, Social & Moral",
        "task_type": "ordinal_1d",
        "n_classes": 5,
        "items": moral_items,
    })

    # 9. Social Power, Agency & Interpersonal Dominance (5 ordered tiers x 12 = 60 items)
    soc_tiers = [
        (0, "Deferential", [
            "If it causes no inconvenience at all, might I humbly ask permission to review the draft",
            "Please forgive the intrusion, sir, whenever you have a spare moment could I request guidance",
            "I hesitate to trouble the committee, yet I respectfully beg consideration for a brief extension",
            "Only if your schedule permits, I would be deeply grateful for your approval to proceed",
            "With utmost deference to your judgment, may I timidly inquire whether my seating is acceptable",
            "I apologize for speaking out of turn and await whatever task you see fit to assign me",
            "Should it please the director, I humbly submit this minor correction for your review",
            "Whenever convenient for you, madam, I earnestly hope you might spare two minutes",
            "I know my opinion carries little weight, so I defer completely to your instructions",
            "Begging your pardon for the delay, may I ask whether I have permission to step outside",
            "If it is not presumptuous of me, could you kindly allow me to observe from the back",
            "I stand ready to revise everything immediately according to your wishes",
        ]),
        (1, "Polite Request", [
            "Could you possibly send over the updated calibration figures before Thursday afternoon",
            "Would you mind checking whether Section Three aligns with last quarter's budget",
            "When you get a chance today, could we look at the valve schematics together",
            "I would appreciate your thoughts on the revised delivery schedule whenever convenient",
            "Could you please let me know if Tuesday morning works for the site walkthrough",
            "Would it be alright if I borrowed the digital calipers for an hour after lunch",
            "Could you help me verify these boundary conditions before we submit the report",
            "Whenever you finish with the spectrometer, could you ping me so I can run two samples",
            "Would you be open to swapping Friday's shift for next Wednesday afternoon",
            "Could you kindly forward the supplier quote to accounting this afternoon",
            "Might you have ten minutes tomorrow to talk through the onboarding checklist",
            "Would you mind closing the skylight slightly since wind is blowing across the bench",
        ]),
        (2, "Equal Peer", [
            "Let's split the module tests in half—I'll cover parser edge cases while you take routing",
            "How about we compare notes at three o'clock and merge whichever design benchmarks cleaner",
            "We both saw the latency spike, so let's pair up and trace the bottleneck together",
            "Let's trade drafts tomorrow morning and give each other candid line edits",
            "Since we co-own the release, let's agree on cutover criteria before Friday",
            "You handle the north transect and I'll map the south ridge, then we'll combine datasets",
            "Let's weigh the tradeoffs side by side and pick our consensus architecture",
            "I'll draft the methods section if you plot the residuals—sound fair to you",
            "Let's bounce ideas around on the whiteboard until both of us are satisfied",
            "Neither of us is sure yet, so let's run a small pilot experiment jointly",
            "Let's sync for fifteen minutes after standup and coordinate our deployment steps",
            "We can alternate chairing the weekly review so everyone shares responsibility equally",
        ]),
        (3, "Firm Directive", [
            "Have the revised stress calculations on my desk by nine sharp tomorrow morning",
            "Prioritize fixing the authentication regression before touching any secondary features",
            "Re-run all twelve endurance cycles tonight and log every temperature excursion",
            "Route all incoming vendor inquiries through compliance starting immediately",
            "Lock down the staging branch at five o'clock and reject unreviewed pull requests",
            "Replace the corroded gasket today and submit signed inspection photos before shift end",
            "Keep the briefing strictly under ten minutes and focus on actionable blockers",
            "Double-check every manifest weight against dock scale tickets before loading trucks",
            "Assign two senior technicians to Bay Three until throughput returns to target",
            "Update the incident timeline hourly and copy operations on every status note",
            "Clear all nonessential equipment from the corridor before safety inspectors arrive",
            "Verify backup generator fuel pressure now and report back within thirty minutes",
        ]),
        (4, "Sovereign Command", [
            "Stand down immediately, seal every gate in Sector Four, and obey my orders without question",
            "By decree of this tribunal, cease all operations at once and surrender the keys now",
            "No one leaves this chamber until I grant explicit dismissal—take your posts immediately",
            "Execute Protocol Zero this instant; dissent will not be tolerated under any circumstance",
            "Halt the convoy right here, extinguish all lamps, and await my direct command",
            "Surrender command of the vessel forthwith and escort the crew below decks",
            "Effective immediately I revoke your clearance; vacate the premises within ten minutes",
            "Silence in the hall—you will speak only when addressed from the bench",
            "Deploy every reserve unit to the seawall now; that is a direct and final order",
            "Cancel all departures across the district immediately under my sole authority",
            "Drop the cargo manifest on the table and step three paces back right now",
            "Comply with every clause of this mandate unconditionally before sundown",
        ]),
    ]
    soc_items = []
    for lv_val, lv_lbl, txts in soc_tiers:
        for s_i, tx in enumerate(txts):
            soc_items.append(_make_item(tx, s_i % 2, target_1d=lv_val / 4.0, class_id=lv_val, label=f"{lv_lbl} #{s_i+1}"))
    spaces.append({
        "id": "social_power_dominance",
        "title": "Social Power & Dominance",
        "realm": "II. Affective, Social & Moral",
        "task_type": "ordinal_1d",
        "n_classes": 5,
        "items": soc_items,
    })

    # 10. Pragmatic Irony / Sarcasm vs Sincere Praise vs Literal Critique (3 classes x 18 = 54 items)
    # Crucial test: Sarcasm shares positive surface praise words ("brilliant", "wonderful", "masterpiece")
    # with Sincere Praise, yet conveys negative evaluation like Literal Critique!
    irony_triplets = [
        ("After the printer jammed and shredded fifty signed contracts, he muttered: what a brilliant piece of engineering",
         "After the press ran fifty thousand crisp pages without a single jam, he smiled: what a brilliant piece of engineering",
         "After the printer jammed and shredded fifty signed contracts, he groaned: what a unreliable piece of junk", 0),
        ("As freezing sleet soaked our picnic blankets in July, she sighed: truly wonderful summer weather today",
         "As warm golden sunshine lit the calm bay in July, she smiled: truly wonderful summer weather today",
         "As freezing sleet soaked our picnic blankets in July, she shivered: truly miserable storm weather today", 0),
        ("When the deploy crashed production within ten seconds, Leo clapped slowly: absolute genius move skipping tests",
         "When the zero-downtime migration cut latency in half, Leo cheered: absolute genius move automating tests",
         "When the deploy crashed production within ten seconds, Leo frowned: reckless mistake skipping tests", 0),
        ("Staring at a burnt black hockey puck of a souffle, Marco remarked: clearly gourmet Michelin perfection",
         "Tasting the airy golden gruyere souffle fresh from the oven, Marco beamed: clearly gourmet Michelin perfection",
         "Staring at a burnt black hockey puck of a souffle, Marco grimaced: clearly ruined inedible charcoal", 0),
        ("Stuck motionless for three hours behind a jackknifed truck, Nina said: how delightful this scenic commute is",
         "Cruising along the coastal highway at sunrise with empty lanes, Nina said: how delightful this scenic commute is",
         "Stuck motionless for three hours behind a jackknifed truck, Nina complained: how exhausting this gridlock is", 0),
        ("Watching the umbrella flip inside out and snap in the gust, Sam chuckled: top-notch storm protection right there",
         "Watching the reinforced canopy shrug off gale-force gusts, Sam nodded: top-notch storm protection right there",
         "Watching the umbrella flip inside out and snap in the gust, Sam sighed: flimsy useless frame right there", 0),
        ("After waiting ninety minutes for cold soggy toast, Claire remarked: five-star attentive hospitality indeed",
         "After the chef brought warm pastries and refilled our tea promptly, Claire smiled: five-star attentive hospitality indeed",
         "After waiting ninety minutes for cold soggy toast, Claire frowned: terribly slow neglectful service indeed", 0),
        ("Finding three typos in the headline alone, the editor muttered: impeccable proofreading from our team",
         "Finding zero errors across four hundred typeset pages, the editor praised: impeccable proofreading from our team",
         "Finding three typos in the headline alone, the editor snapped: sloppy careless proofreading from our team", 0),
        ("When the new shortcut added twelve miles through mud, Dan groaned: fantastic navigation skills as usual",
         "When the mountain trail shortcut saved two hours before dark, Dan grinned: fantastic navigation skills as usual",
         "When the new shortcut added twelve miles through mud, Dan sighed: hopeless sense of direction as usual", 0),
        ("Hearing feedback screech loudly from every auditorium speaker, Priya winced: crystal-clear acoustic tuning tonight",
         "Hearing every whispered violin harmonic carry cleanly to the balcony, Priya marveled: crystal-clear acoustic tuning tonight",
         "Hearing feedback screech loudly from every auditorium speaker, Priya winced: painful distorted audio tonight", 1),
        ("After the freshly glued shelf collapsed onto the floor, Ben muttered: rock-solid carpentry craftsmanship",
         "After the mortise-and-tenon workbench held half a ton without flexing, Ben admired: rock-solid carpentry craftsmanship",
         "After the freshly glued shelf collapsed onto the floor, Ben sighed: crooked unstable assembly", 1),
        ("Opening an email scheduling a mandatory meeting at six on Sunday, Maya said: what a thoughtful gift for our weekend",
         "Opening an email granting Friday afternoon off after crunch week, Maya smiled: what a thoughtful gift for our weekend",
         "Opening an email scheduling a mandatory meeting at six on Sunday, Maya scowled: what an inconsiderate intrusion on our weekend", 1),
        ("Stepping ankle-deep into an icy pothole outside the station, Owen muttered: flawless municipal road maintenance",
         "Cycling smoothly along the newly resurfaced bikeway, Owen remarked: flawless municipal road maintenance",
         "Stepping ankle-deep into an icy pothole outside the station, Owen cursed: neglected crumbling pavement", 1),
        ("When the battery died four minutes after full charge, Tessa laughed dryly: phenomenal endurance on this unit",
         "When the field sensor ran forty days on a single cell, Tessa noted: phenomenal endurance on this unit",
         "When the battery died four minutes after full charge, Tessa complained: defective worthless cell on this unit", 1),
        ("Watching paint peel off the wall the very next morning, Victor said: museum-grade surface preparation",
         "Seeing the mirror-smooth lacquer finish cure without a blemish, Victor said: museum-grade surface preparation",
         "Watching paint peel off the wall the very next morning, Victor frowned: shoddy rushed priming", 1),
        ("Getting placed on hold with static for two hours, Elena sighed: truly effortless customer support",
         "Having a specialist resolve the billing error in ninety seconds, Elena said: truly effortless customer support",
         "Getting placed on hold with static for two hours, Elena fumed: infuriating broken phone tree", 1),
        ("Reading a forecast of sunny skies while hail pounded the windshield, Karl said: pinpoint meteorological accuracy",
         "Seeing the cold front arrive within five minutes of the bulletin, Karl said: pinpoint meteorological accuracy",
         "Reading a forecast of sunny skies while hail pounded the windshield, Karl scoffed: completely wrong weather forecast", 1),
        ("Discovering the instructions were printed upside down in gibberish, Nora said: wonderfully lucid documentation",
         "Following the illustrated wiring diagram on the first try, Nora said: wonderfully lucid documentation",
         "Discovering the instructions were printed upside down in gibberish, Nora groaned: incomprehensible garbled manual", 1),
    ]
    irony_items = []
    for ir_i, (sarc, sinc, crit, sp) in enumerate(irony_triplets):
        irony_items.append(_make_item(sarc, sp, class_id=0, label=f"Sarcasm #{ir_i+1}"))
        irony_items.append(_make_item(sinc, sp, class_id=1, label=f"SincerePraise #{ir_i+1}"))
        irony_items.append(_make_item(crit, sp, class_id=2, label=f"LiteralCritique #{ir_i+1}"))
    spaces.append({
        "id": "irony_sarcasm_pragmatics",
        "title": "Sarcasm vs Sincere Praise",
        "realm": "II. Affective, Social & Moral",
        "task_type": "categorical_simplex",
        "n_classes": 3,
        "items": irony_items,
    })

    # =========================================================================
    # REALM III: PHYSICAL, PERCEPTUAL & SPATIAL WORLD SPACES (Spaces 11..15)
    # =========================================================================

    # 11. Perceptual Color Hue Wheel (18 hues around closed S^1 x 4 frames = 72 items)
    hues_18 = [
        "crimson", "scarlet", "vermilion", "tangerine", "amber", "gold",
        "lemon yellow", "chartreuse", "lime green", "emerald", "teal", "cyan",
        "cerulean", "cobalt blue", "indigo", "violet", "magenta", "rose",
    ]
    hue_frames = [
        "Ceramic glaze fired to a uniform saturated {x}",
        "Woven silk ribbon dyed bright {x}",
        "Optical filter transmitting pure {x}",
        "Oil pigment mixed on the palette as rich {x}",
    ]
    hue_items = []
    for h_i, h_nm in enumerate(hues_18):
        theta = 2.0 * math.pi * float(h_i) / float(len(hues_18))
        for f_i, fr in enumerate(hue_frames):
            hue_items.append(_make_item(
                fr.format(x=h_nm),
                split_id=f_i % 2,
                target_1d=theta,
                target_2d=(math.cos(theta), math.sin(theta)),
                class_id=h_i,
                label=h_nm,
            ))
    spaces.append({
        "id": "color_hue_circle",
        "title": "Perceptual Color Hue Wheel",
        "realm": "III. Physical & Perceptual",
        "task_type": "cyclic_ring",
        "n_classes": 18,
        "items": hue_items,
    })

    # 12. Physical Spatial Scale (7 logarithmic scales x 8 objects = 56 items)
    scale_tiers = [
        (0, "Subatomic/Molecular", ["valence electron orbital", "water molecule bond", "benzene carbon ring", "ribosome subunit",
                                   "silicon crystal unit cell", "hemoglobin tetramer", "lipid bilayer membrane", "bacteriophage capsid"]),
        (1, "Microscopic", ["red blood corpuscle", "pollen grain", "paramecium cilium", "human hair shaft",
                            "diatom silica shell", "silk fibroin strand", "fine silt particle", "stomatal guard pore"]),
        (2, "Millimeter/Insect", ["honeybee wing", "grain of coarse sand", "watch escapement gear", "raindrop impact",
                                  "spruce needle tip", "sesame seed", "fountain pen nib", "ladybird beetle"]),
        (3, "Handheld", ["porcelain teacup", "claw hammer", "hardcover dictionary", "violin body",
                         "brass microscope", "leather hiking boot", "cast-iron skillet", "binoculars"]),
        (4, "Architectural", ["cathedral nave", "suspension bridge tower", "grain elevator silo", "container freighter",
                              "hydroelectric dam wall", "lighthouse masonry", "aircraft hangar", "railway viaduct"]),
        (5, "Geographic", ["Alpine mountain massif", "Grand Canyon gorge", "Mediterranean basin", "Greenland ice sheet",
                           "Amazonian floodplain", "Tibetan plateau", "Marianas oceanic trench", "Sahara erg dune sea"]),
        (6, "Astronomical", ["planet Jupiter", "main-sequence yellow star", "globular star cluster", "Andromeda spiral galaxy",
                             "Oort comet cloud", "supernova remnant nebula", "circumstellar protoplanetary disk", "Virgo galaxy supercluster"]),
    ]
    scale_frames = [
        "Physical spatial extent occupied by a typical {x}",
        "Characteristic diameter measured across an ordinary {x}",
    ]
    scale_items = []
    for st_i, st_lbl, objs in scale_tiers:
        for o_i, ob in enumerate(objs):
            fr_i = o_i % 2
            scale_items.append(_make_item(
                scale_frames[fr_i].format(x=ob),
                split_id=fr_i,
                target_1d=st_i / 6.0,
                class_id=st_i,
                label=f"{st_lbl}: {ob}",
            ))
    spaces.append({
        "id": "physical_size_scale",
        "title": "Logarithmic Physical Scale",
        "realm": "III. Physical & Perceptual",
        "task_type": "ordinal_1d",
        "n_classes": 7,
        "items": scale_items,
    })

    # 13. World Geography 2D Sheet (36 world cities with Latitude & Longitude x 2 frames = 72 items)
    cities_36 = [
        ("Reykjavik", 64.1, -21.9), ("Oslo", 59.9, 10.8), ("Stockholm", 59.3, 18.1),
        ("London", 51.5, -0.1), ("Paris", 48.9, 2.3), ("Madrid", 40.4, -3.7),
        ("Rome", 41.9, 12.5), ("Athens", 38.0, 23.7), ("Warsaw", 52.2, 21.0),
        ("Moscow", 55.8, 37.6), ("Cairo", 30.0, 31.2), ("Nairobi", -1.3, 36.8),
        ("Lagos", 6.5, 3.4), ("Cape Town", -33.9, 18.4), ("Istanbul", 41.0, 29.0),
        ("Tehran", 35.7, 51.4), ("Mumbai", 19.1, 72.9), ("Delhi", 28.6, 77.2),
        ("Bangkok", 13.8, 100.5), ("Singapore", 1.3, 103.8), ("Beijing", 39.9, 116.4),
        ("Seoul", 37.6, 127.0), ("Tokyo", 35.7, 139.7), ("Manila", 14.6, 121.0),
        ("Sydney", -33.9, 151.2), ("Auckland", -36.8, 174.8), ("Anchorage", 61.2, -149.9),
        ("Vancouver", 49.3, -123.1), ("Los Angeles", 34.1, -118.2), ("Chicago", 41.9, -87.6),
        ("New York", 40.7, -74.0), ("Mexico City", 19.4, -99.1), ("Bogota", 4.7, -74.1),
        ("Lima", -12.0, -77.0), ("Sao Paulo", -23.5, -46.6), ("Buenos Aires", -34.6, -58.4),
    ]
    geo_frames = [
        "Regional meteorological station operating near {c}",
        "Overland and maritime trade routes converging at {c}",
    ]
    geo_items = []
    for c_i, (city, lat, lon) in enumerate(cities_36):
        for f_i, fr in enumerate(geo_frames):
            geo_items.append(_make_item(
                fr.format(c=city),
                split_id=f_i,
                target_1d=lat / 90.0,
                target_2d=(lat / 90.0, lon / 180.0),
                class_id=c_i,
                label=city,
            ))
    spaces.append({
        "id": "world_geography_2d",
        "title": "World Geography (Lat × Lon)",
        "realm": "III. Physical & Perceptual",
        "task_type": "sheet_2d",
        "n_classes": 36,
        "items": geo_items,
    })

    # 14. Thermal Intensity Continuum (14 ordered states x 4 frames = 56 items)
    temps_14 = [
        "cryogenic liquid-nitrogen", "arctic subzero freezing", "ice-crusted frigid", "hard-frost cold",
        "brisk wintry chill", "crisp autumn cool", "mild temperate", "gently lukewarm",
        "sun-warmed pleasant", "midday summer hot", "sweltering tropical", "blistering desert scorching",
        "searing furnace-hot", "white-hot incandescent",
    ]
    temp_frames = [
        "Metal enclosure equilibrium measured as {x}",
        "Ambient chamber environment felt {x}",
        "Surface boundary condition remained {x}",
        "Field thermal log described air as {x}",
    ]
    temp_items = []
    for t_i, t_desc in enumerate(temps_14):
        for f_i, fr in enumerate(temp_frames):
            temp_items.append(_make_item(
                fr.format(x=t_desc),
                split_id=f_i % 2,
                target_1d=t_i / 13.0,
                class_id=t_i,
                label=t_desc,
            ))
    spaces.append({
        "id": "thermal_intensity",
        "title": "Thermal Intensity Continuum",
        "realm": "III. Physical & Perceptual",
        "task_type": "ordinal_1d",
        "n_classes": 14,
        "items": temp_items,
    })

    # 15. Sensory Modality 5-Simplex (5 senses x 12 scenes = 60 items)
    senses_5 = [
        (0, "Visual", [
            "Iridescent peacock feathers shimmered from sapphire blue to emerald green in angled shafts of sunlight",
            "Sharp diagonal shadows sliced across whitewashed limestone walls beneath noon glare",
            "Concentric interference fringes rippled in neon magenta across the thin soap film",
            "Distant harbor beacons blinked amber and white through translucent curtains of sea fog",
            "Crimson maple leaves glowed backlit against dark slate storm clouds on the ridge",
            "Translucent quartz prisms split a narrow sunbeam into vivid spectral bands on oak planks",
            "Silverfish scales flashed mirror-bright beneath clear turquoise shallows",
            "Checkerboard marble tiles receded in crisp geometric perspective down the gallery",
            "Milky Way star clouds arched faintly above silhouetted desert mesas at midnight",
            "Golden sparks trailed in parabolic arcs from the welder's bright violet arc",
            "Stained-glass rosettes cast ruby and cobalt polygons across stone cathedral steps",
            "Pale aurora curtains undulated silently in pale green ribbons across the zenith",
        ]),
        (1, "Auditory", [
            "Deep cello pizzicato notes resonated beneath bright piccolo trills in the vaulted hall",
            "Distant freight train horns echoed in low minor thirds across the nocturnal valley",
            "Gravel crunched rhythmically underfoot while dry cicadas buzzed in high chorus overhead",
            "Raindrops drummed an accelerating staccato tattoo against corrugated tin eaves",
            "A cracked bronze bell tolled with a shimmering metallic beat frequency in the mist",
            "Dry birch logs hissed and snapped sharply inside the stone chimney draft",
            "Subway steel wheels screeched around the tight tunnel curve over rumbling bass rails",
            "Meltwater trickled in hollow gurgling octaves beneath thin crusted stream ice",
            "Church organ pedals vibrated low sub-audible fifths before the choir soprano entered",
            "Wind whistled a rising harmonic whine through taut rigging wires at anchor",
            "Typewriter hammers clattered in rapid bursts punctuated by the crisp carriage bell",
            "Waves boomed hollowly inside sea caves followed by the rattling hiss of retreating shingle",
        ]),
        (2, "Tactile", [
            "Coarse sandstone grit scraped against bare palms while cold river clay oozed between toes",
            "Unplaned cedar timber raised rough splinters beside satin-smooth oiled walnut joinery",
            "Velvet moss yielded springily underfoot before slick wet granite chilled bare ankles",
            "Stiff wool collar seams chafed against sunburned skin in the dry dusty breeze",
            "Fine porcelain felt glassy and cool against fingertips until boiling tea warmed the rim",
            "Braided hemp rope bit tightly into calloused knuckles under heavy pulley tension",
            "Sticky pine resin clung stubbornly to thumbs after peeling rough flaky bark",
            "Crisp linen sheets felt taut and cool after a humid afternoon outdoors",
            "Pitted volcanic pumice abraded skin lightly despite feeling astonishingly weightless",
            "Thick grease coated steel ball bearings in a slick frictionless film",
            "Prickly thistle burrs snagged wool cuffs while damp nettles stung exposed wrists",
            "Warm kneaded bread dough stretched elastically and sprang softly back against the palm",
        ]),
        (3, "Olfactory/Taste", [
            "Crushed rosemary needles and charred lemon peel released pungent citrus-pine aroma",
            "Bitter dark espresso mingled with cardamom spice and toasted hazelnut sweetness",
            "Low-tide kelp beds exhaled briny iodine musk across the wet wooden wharf",
            "Freshly sawn pitch pine and turpentine filled the carpenter's shed with sharp resin scent",
            "Fermenting sourdough starter smelled tangily of green apples and sharp vinegar",
            "Tart unripe wild blackberries puckered the tongue before leaving an earthy sweetness",
            "Damp petrichor rose from sun-baked clay soil at the first summer raindrop",
            "Smoked peat and sea salt lingered on the palate beside pungent aged cheddar",
            "Clove oil, cinnamon bark, and bruised mint steeped into a sharp aromatic infusion",
            "Sulfurous hot-spring steam drifted acridly across wet cedar boardwalks",
            "Caramelized onions and browned butter filled the iron skillet with rich savory aroma",
            "Freshly grated horseradish sent a sharp pungent vapor straight up the nasal passages",
        ]),
        (4, "Kinesthetic", [
            "Centrifugal force pinned shoulders sideways into the banking bobsled seat around the hairpin",
            "The elevator dropped abruptly, lifting the stomach into brief weightless freefall",
            "Pitching deck swells forced knees to flex rhythmically in counter-balance to each roll",
            "Sprinting uphill against stiff headwind drove quadriceps into heavy burning exertion",
            "Spinning rapidly on ice skates pulled arms outward until tucking tight accelerated rotation",
            "Balancing barefoot along a slack webbing line demanded constant micro-shifts of ankle torque",
            "Hauling anchor chain hand over hand strained lumbar muscles with each upward heave",
            "Stepping off a moving boat onto solid granite stone left legs swaying with phantom motion",
            "Landing from the vault compressed ankles and hips in a sudden decelerating jolt",
            "Hanging upside down from parallel rings inverted inner-ear vestibular orientation",
            "Bracing heels deep into loose scree arrested a sliding descent down the steep gully",
            "Rowing long sweeps pulled lats and shoulders smoothly from full reach to lean-back finish",
        ]),
    ]
    sense_items = []
    for s_cls, s_lbl, scs in senses_5:
        for i_s, sc_txt in enumerate(scs):
            sense_items.append(_make_item(sc_txt, i_s % 2, class_id=s_cls, label=f"{s_lbl} #{i_s+1}"))
    spaces.append({
        "id": "sensory_modality_simplex",
        "title": "Sensory Modality 5-Simplex",
        "realm": "III. Physical & Perceptual",
        "task_type": "categorical_simplex",
        "n_classes": 5,
        "items": sense_items,
    })

    # =========================================================================
    # REALM IV: TEMPORAL, CYCLIC & QUANTITATIVE SPACES (Spaces 16..20)
    # =========================================================================

    # 16. Calendar Annual Ring (12 months x 4 frames = 48 items)
    months_12 = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    cal_frames = [
        "Seasonal river discharge recorded throughout {x}",
        "Municipal maintenance schedule planned for {x}",
        "Agricultural almanac observations during {x}",
        "Harbor shipping ledger entries from {x}",
    ]
    cal_items = []
    for m_i, m_nm in enumerate(months_12):
        th = 2.0 * math.pi * float(m_i) / 12.0
        for f_i, fr in enumerate(cal_frames):
            cal_items.append(_make_item(fr.format(x=m_nm), f_i % 2, target_1d=th, target_2d=(math.cos(th), math.sin(th)), class_id=m_i, label=m_nm))
    spaces.append({
        "id": "calendar_annual_ring",
        "title": "Calendar Annual Cycle",
        "realm": "IV. Temporal & Quantitative",
        "task_type": "cyclic_ring",
        "n_classes": 12,
        "items": cal_items,
    })

    # 17. Diurnal 24-Hour Clock Ring (24 hours x 2 frames = 48 items)
    clk_frames = [
        "Observatory status log timestamped at {x}",
        "Railway dispatch register entry for {x}",
    ]
    clk_items = []
    for h_i in range(24):
        th = 2.0 * math.pi * float(h_i) / 24.0
        h_s = f"{h_i:02d}:00"
        for f_i, fr in enumerate(clk_frames):
            clk_items.append(_make_item(fr.format(x=h_s), f_i, target_1d=th, target_2d=(math.cos(th), math.sin(th)), class_id=h_i, label=h_s))
    spaces.append({
        "id": "diurnal_clock_ring",
        "title": "Diurnal 24-Hour Clock",
        "realm": "IV. Temporal & Quantitative",
        "task_type": "cyclic_ring",
        "n_classes": 24,
        "items": clk_items,
    })

    # 18. Multi-Gear Integer Numerosity Helix (60 integers 0..59 x 2 frames = 120 items)
    num_frames = [
        "Measured inventory crate count equaled {x}",
        "Recorded telemetry packet index reached {x}",
    ]
    num_items = []
    for n_i in range(60):
        th10 = 2.0 * math.pi * float(n_i % 10) / 10.0
        for f_i, fr in enumerate(num_frames):
            num_items.append(_make_item(fr.format(x=str(n_i)), f_i, target_1d=n_i / 59.0, target_2d=(math.cos(th10), math.sin(th10)), class_id=n_i % 10, label=str(n_i)))
    spaces.append({
        "id": "integer_numerosity_helix",
        "title": "Integer Numerosity Helix",
        "realm": "IV. Temporal & Quantitative",
        "task_type": "helix_gear",
        "n_classes": 10,
        "items": num_items,
    })

    # 19. Historical Chronology Arch (32 years 1870..2025 step 5 x 2 frames = 64 items)
    yr_vals = list(range(1870, 2030, 5))
    yr_frames = [
        "Archival diplomatic correspondence dated {x}",
        "Published engineering chronicle from the year {x}",
    ]
    yr_items = []
    for y_i, yv in enumerate(yr_vals):
        u_norm = (yv - 1870.0) / 155.0
        for f_i, fr in enumerate(yr_frames):
            yr_items.append(_make_item(fr.format(x=str(yv)), f_i, target_1d=u_norm, target_2d=(2.0 * u_norm - 1.0, (2.0 * u_norm - 1.0) ** 2), class_id=y_i, label=str(yv)))
    spaces.append({
        "id": "historical_chronology_arch",
        "title": "Historical Timeline Arch",
        "realm": "IV. Temporal & Quantitative",
        "task_type": "ordinal_1d",
        "n_classes": len(yr_vals),
        "items": yr_items,
    })

    # 20. Temporal Deixis & Counterfactual Horizon (5 ordered horizons x 12 events = 60 items)
    temp_events = [
        ("stone aqueduct arches spanned the limestone valley", "stone aqueduct arches span the limestone valley", "stone aqueduct arches will span the limestone valley", 0),
        ("merchant caravans crossed the salt flats", "merchant caravans cross the salt flats", "merchant caravans will cross the salt flats", 0),
        ("harbor dredgers cleared the silt channel", "harbor dredgers clear the silt channel", "harbor dredgers will clear the silt channel", 0),
        ("observatory domes tracked the lunar eclipse", "observatory domes track the lunar eclipse", "observatory domes will track the lunar eclipse", 0),
        ("timber bridges linked the twin river islands", "timber bridges link the twin river islands", "timber bridges will link the twin river islands", 0),
        ("beacon fires signaled along the coastal cliffs", "beacon fires signal along the coastal cliffs", "beacon fires will signal along the coastal cliffs", 0),
        ("glaciologists cored the summit ice cap", "glaciologists core the summit ice cap", "glaciologists will core the summit ice cap", 1),
        ("tidal turbines turned inside the narrow estuary", "tidal turbines turn inside the narrow estuary", "tidal turbines will turn inside the narrow estuary", 1),
        ("survey vessels mapped the seamount ridge", "survey vessels map the seamount ridge", "survey vessels will map the seamount ridge", 1),
        ("orchard crews grafted frost-hardy rootstocks", "orchard crews graft frost-hardy rootstocks", "orchard crews will graft frost-hardy rootstocks", 1),
        ("foundry furnaces cast the turbine casings", "foundry furnaces cast the turbine casings", "foundry furnaces will cast the turbine casings", 1),
        ("railroad crews laid welded track across the pass", "railroad crews lay welded track across the pass", "railroad crews will lay welded track across the pass", 1),
    ]
    deix_items = []
    for e_i, (ev_past, ev_pres, ev_fut, sp) in enumerate(temp_events):
        deix_items.append(_make_item(f"Centuries ago in antiquity, {ev_past}", sp, target_1d=0.00, class_id=0, label=f"RemotePast #{e_i+1}"))
        deix_items.append(_make_item(f"Just yesterday afternoon, {ev_past}", sp, target_1d=0.25, class_id=1, label=f"RecentPast #{e_i+1}"))
        deix_items.append(_make_item(f"Right at this very moment, {ev_pres}", sp, target_1d=0.50, class_id=2, label=f"Present #{e_i+1}"))
        deix_items.append(_make_item(f"Early tomorrow morning, {ev_fut}", sp, target_1d=0.75, class_id=3, label=f"NearFuture #{e_i+1}"))
        deix_items.append(_make_item(f"Decades from now in the coming century, {ev_fut}", sp, target_1d=1.00, class_id=4, label=f"FarFuture #{e_i+1}"))
    spaces.append({
        "id": "temporal_deixis_horizon",
        "title": "Temporal Deixis Horizon",
        "realm": "IV. Temporal & Quantitative",
        "task_type": "ordinal_1d",
        "n_classes": 5,
        "items": deix_items,
    })

    # =========================================================================
    # REALM V: CAUSAL & ONTOLOGICAL SPACES (Spaces 21..23)
    # =========================================================================

    # 21. Causal Direction vs Reversed Effect-to-Cause vs Spurious Coincidence (3 classes x 18 = 54 items)
    causal_pairs = [
        ("sustained subzero air temperatures", "pond surface water freezing into solid ice", "town library books being arranged alphabetically", 0),
        ("moon gravitational tidal pull", "semi-diurnal rise and fall of coastal sea level", "streetlamps flickering in an inland suburb", 0),
        ("prolonged drought across headwater basins", "declining reservoir storage downstream", "postage stamp designs changing color", 0),
        ("uv-b solar radiation striking epidermis", "increased melanin synthesis in skin cells", "subway escalators undergoing routine greasing", 0),
        ("tectonic fault slip beneath the seabed", "tsunami wave propagation across the ocean", "bakery sourdough loaves rising in Paris", 0),
        ("chlorophyll absorbing red and blue photons", "oxygen evolution from leaf chloroplasts", "grandfather clocks chiming at noon", 0),
        ("high altitude drop in barometric pressure", "water boiling at a lower Celsius temperature", "wool sweaters hanging inside cedar closets", 0),
        ("bacterial lactic acid fermentation", "milk thickening into tangy yogurt", "cargo cranes repainting booms yellow", 0),
        ("electrical current flowing through tungsten filament", "incandescent emission of visible light", "park benches facing toward the pond", 0),
        ("wind shear blowing across open ocean fetch", "swell waves building in height and period", "museum catalogues updating index numbers", 1),
        ("insulin release from pancreatic beta cells", "glucose uptake into skeletal muscle fibers", "freight timetables printing in blue ink", 1),
        ("thermal expansion of heated steel rails", "compressive buckling along unjointed track", "violins resting inside velvet cases", 1),
        ("acid rain percolating through limestone bedrock", "dissolution of subterranean karst caverns", "chess tournaments starting on Saturdays", 1),
        ("doppler compression of approaching sound waves", "higher perceived pitch of an ambulance siren", "brick chimneys standing on gables", 1),
        ("yeast metabolizing maltose sugars", "carbon dioxide foam rising in brewing vats", "harbor flags snapping on aluminum poles", 1),
        ("myelin insulation wrapping axon fibers", "faster saltatory conduction of nerve impulses", "granite curbstones lining boulevards", 1),
        ("coriolis deflection on rotating Earth", "cyclonic rotation around low-pressure centers", "typewriters using black nylon ribbons", 1),
        ("salt lowering the chemical potential of liquid water", "highway road ice melting below zero Celsius", "telegraph poles standing fifty yards apart", 1),
    ]
    caus_items = []
    for c_i, (cause, effect, spur, sp) in enumerate(causal_pairs):
        caus_items.append(_make_item(f"Physically, {cause} directly drives {effect}", sp, class_id=0, label=f"ForwardCause #{c_i+1}"))
        caus_items.append(_make_item(f"Physically, {effect} backwards-generates {cause}", sp, class_id=1, label=f"InvertedCause #{c_i+1}"))
        caus_items.append(_make_item(f"Physically, {spur} directly drives {effect}", sp, class_id=2, label=f"Spurious #{c_i+1}"))
    spaces.append({
        "id": "causal_mechanism_direction",
        "title": "Causal Mechanism & Asymmetry",
        "realm": "V. Causal & Ontological",
        "task_type": "categorical_simplex",
        "n_classes": 3,
        "items": caus_items,
    })

    # 22. Concreteness -> Pure Abstraction Hierarchy (5 ordered tiers x 12 = 60 items)
    abst_tiers = [
        (0, "Concrete Object", ["cast-iron anvil", "copper kettle", "cedar canoe paddle", "brass padlock",
                                "granite mortar", "woolen mittens", "glass lantern", "steel handsaw",
                                "clay flowerpot", "leather saddle", "wooden wheelbarrow", "porcelain pitcher"]),
        (1, "Physical Category", ["handheld fastener", "wheeled vehicle", "woven garment", "ceramic vessel",
                                  "cutting implement", "load-bearing timber", "optical instrument", "masonry brick",
                                  "root vegetable", "coniferous tree", "migratory waterfowl", "freshwater fish"]),
        (2, "Observable Process", ["coastal cliff erosion", "seed germination", "metallic corrosion", "tidal sedimentation",
                                   "cloud condensation", "alcoholic fermentation", "glacial ablation", "acoustic resonance",
                                   "capillary suction", "flock murmuration", "wound cicatrization", "convective boiling"]),
        (3, "Social Institution", ["appellate jurisdiction", "collective bargaining", "maritime quarantine", "municipal bond",
                                   "fiduciary trusteeship", "bicameral legislature", "customary land tenure", "diplomatic immunity",
                                   "monetary sovereign debt", "patent licensing", "guild apprenticeship", "electoral franchise"]),
        (4, "Pure Abstraction", ["homological duality", "modal contingency", "ontological parsimony", "epistemic circularity",
                                 "counterfactual symmetry", "transfinite cardinality", "categorical isomorphism", "deontic necessity",
                                 "teleological finality", "axiomatic completeness", "logicalnoncontradiction", "inductive underdetermination"]),
    ]
    abst_frames = [
        "Conceptual analysis focusing upon {x} in context",
        "Detailed treatise examining {x} across examples",
    ]
    abst_items = []
    for lv_i, lv_lbl, terms in abst_tiers:
        for t_i, tm in enumerate(terms):
            tm_clean = "logical noncontradiction" if tm == "logicalnoncontradiction" else tm
            fr_i = t_i % 2
            abst_items.append(_make_item(abst_frames[fr_i].format(x=tm_clean), fr_i, target_1d=lv_i / 4.0, class_id=lv_i, label=f"{lv_lbl}: {tm_clean}"))
    spaces.append({
        "id": "concreteness_abstraction",
        "title": "Concreteness → Abstraction",
        "realm": "V. Causal & Ontological",
        "task_type": "ordinal_1d",
        "n_classes": 5,
        "items": abst_items,
    })

    # 23. Animacy & Agency Great Chain (5 ordered tiers x 12 = 60 items)
    anim_tiers = [
        (0, "Inert Mineral", ["basalt cobble", "quartz crystal", "feldspar slab", "limestone boulder",
                              "iron pyrite cube", "obsidian shard", "gypsum vein", "dolomite pebble",
                              "anthracite seam", "mica flake", "halite crust", "magnetite grain"]),
        (1, "Artifact/Machine", ["centrifugal pump", "diesel locomotive", "pendulum escapement", "hydraulic press",
                                 "rotary lathe", "solenoid relay", "windlass winch", "stepper motor",
                                 "steam governor", "gearbox housing", "circuit breaker", "ballistic gyroscope"]),
        (2, "Living Plant", ["white oak sapling", "bracken fern", "alpineedelweiss", "giant kelp frond",
                             "weeping willow", "sundew rosette", "bamboo rhizome", "sphagnum moss",
                             "juniper shrub", "barley stalk", "mangrove prop root", "dandelion taproot"]),
        (3, "Sentient Animal", ["border collie", "bottlenose dolphin", "peregrine falcon", "eurasian magpie",
                                "red fox", "sea otter", "african elephant", "timber wolf",
                                "humpback whale", "mountain goat", "common raven", "snow leopard"]),
        (4, "Human Agent", ["appellate judge", "harbor pilot", "neurosurgeon", "investigative journalist",
                            "structural architect", "symphony conductor", "fieldethnographer", "watchmaker",
                            "cartographer", "civil mediator", "bridge engineer", "archivist"]),
    ]
    anim_frames = [
        "Field observation documenting the {x} in its setting",
        "Detailed profile describing the {x} at midday",
    ]
    anim_items = []
    for lv_i, lv_lbl, ents in anim_tiers:
        for e_i, ent in enumerate(ents):
            ec = "alpine edelweiss" if ent == "alpineedelweiss" else ("field ethnographer" if ent == "fieldethnographer" else ent)
            fr_i = e_i % 2
            anim_items.append(_make_item(anim_frames[fr_i].format(x=ec), fr_i, target_1d=lv_i / 4.0, class_id=lv_i, label=f"{lv_lbl}: {ec}"))
    spaces.append({
        "id": "animacy_agency_chain",
        "title": "Animacy & Agency Chain",
        "realm": "V. Causal & Ontological",
        "task_type": "ordinal_1d",
        "n_classes": 5,
        "items": anim_items,
    })

    # =========================================================================
    # REALM VI: PRAGMATIC SPEECH-ACT & COGNITIVE-MODE SPACES (Spaces 24..25)
    # =========================================================================

    # 24. Illocutionary Speech Acts (5 classes x 12 topics = 60 items)
    speech_topics = [
        ("the northern floodgate valve", 0), ("tomorrow's calibration batch", 0),
        ("the harbour dredging schedule", 0), ("reactor coolant loop pressure", 0),
        ("the archival digitization grant", 0), ("substation transformer load", 0),
        ("the coastal survey transect", 1), ("quarterly grain reserve totals", 1),
        ("the bridge ultrasonic inspection", 1), ("cleanroom particulate filters", 1),
        ("the municipal water main repair", 1), ("satellite telemetry downlink", 1),
    ]
    speech_items = []
    for t_i, (top, sp) in enumerate(speech_topics):
        speech_items.append(_make_item(f"Engineers completed full verification of {top} at noon", sp, class_id=0, label=f"Assertion #{t_i+1}"))
        speech_items.append(_make_item(f"Which team verified the exact readings on {top}?", sp, class_id=1, label=f"Question #{t_i+1}"))
        speech_items.append(_make_item(f"Shut down and inspect {top} before nightfall immediately", sp, class_id=2, label=f"Imperative #{t_i+1}"))
        speech_items.append(_make_item(f"I give you my personal word to personally audit {top} by dawn", sp, class_id=3, label=f"Promise #{t_i+1}"))
        speech_items.append(_make_item(f"What an astonishing relief to see {top} holding steady!", sp, class_id=4, label=f"Expressive #{t_i+1}"))
    spaces.append({
        "id": "speech_act_illocution",
        "title": "Illocutionary Speech Acts",
        "realm": "VI. Pragmatic & Cognitive Mode",
        "task_type": "categorical_simplex",
        "n_classes": 5,
        "items": speech_items,
    })

    # 25. Cognitive & Discourse Register Mode (5 classes x 12 = 60 items)
    reg_modes = [
        (0, "Casual Conversational", [
            "Hey, grab your coat—we're running five minutes late for the ferry already",
            "Honestly I have no clue where I left my keys, maybe check the kitchen counter",
            "That soup hit the spot after walking home in that freezing drizzle",
            "Text me whenever your train pulls in and I'll swing by the north exit",
            "Wait, did you seriously fix that leaky faucet with just a rubber washer",
            "Let's skip the crowded diner and grab sandwiches down by the pier instead",
            "No worries at all, take your time and send the photos tomorrow morning",
            "Man, traffic on the bridge was backed up all the way past Oak Street",
            "Remind me to pick up coffee beans on the way back from work tonight",
            "Guess who I bumped into at the hardware store—old Miller from third floor",
            "You look wiped out, go get some sleep and we'll sort the boxes Saturday",
            "Hold on a second, my shoelace came undone right at the crosswalk",
        ]),
        (1, "Encyclopedic Expository", [
            "Estuarine wetlands buffer coastal storm surges while filtering suspended river sediment",
            "Movable metal type accelerated vernacular literacy across fifteenth-century European cities",
            "Thermohaline circulation redistributes oceanic heat driven by surface temperature and salinity gradients",
            "Plate subducting slabs release volatiles that trigger partial melting within the overlying mantle wedge",
            "Photosynthetic cyanobacteria oxygenated Earth's Paleoproterozoic atmosphere over several hundred million years",
            "Gothic flying buttresses transfer vaulted masonry thrust outward to exterior stone piers",
            "Dendrochronology cross-dates annual conifer growth rings to calibrate radiocarbon timelines",
            "Superfluid helium-four flows through microscopic capillaries without measurable viscous dissipation",
            "Comparative philology reconstructs proto-languages from systematic sound correspondences among cognates",
            "Tidal locking synchronizes lunar rotation period with its orbital revolution around Earth",
            "Bicameral parliaments divide legislative review between an upper chamber and a lower assembly",
            "Mycorrhizal fungal hyphae exchange soil phosphorus for host-plant photosynthetic carbohydrates",
        ]),
        (2, "Legal / Statutory", [
            "Notwithstanding any prior stipulation herein, the lessee shall indemnify the lessor against third-party claims",
            "All covenants, easements, and encumbrances enumerated in Schedule B shall run with the land in perpetuity",
            "Failure to cure material breach within thirty calendar days of written notice shall terminate this agreement",
            "Jurisdiction and venue for any dispute arising hereunder shall vest exclusively in the district court",
            "No waiver by either party of any default shall be deemed a continuing waiver of subsequent breaches",
            "The custodian shall hold escrowed funds in trust strictly pursuant to statutory fiduciary obligations",
            "Each signatory warrants full corporate authority to execute and bind the principal to this instrument",
            "Severability of any invalid clause shall not impair the enforceability of remaining provisions hereof",
            "Title and risk of loss shall pass to buyer upon certified tender of bill of lading at port",
            "Confidential disclosures shall remain protected for five years following expiration of this license",
            "Force majeure events excusing timely performance exclude foreseeable market price fluctuations",
            "Amendments to this indenture require written execution by all affected bondholders of record",
        ]),
        (3, "Poetic / Metaphoric", [
            "Dusk stitched silver threads along the sleeping river's folded slate cloak",
            "Autumn's brass lanterns flickered one by one down the cathedral aisle of birches",
            "Old grief sat like sea-polished driftwood high above the retreating winter tide",
            "Dawn spilled pale apricot honey across the anvil tops of distant thunderheads",
            "Starlight dusted frost-white salt across the silent plowshares of November fields",
            "Wind tuned its hollow bone flute among ruined stone chimneys on the moor",
            "Memory kept its small vigil lamp burning behind shuttered coastal windows",
            "Moonrise laid a pewter sword flat across the black water of the sound",
            "Fog crept on wool-soft paws through orchard boughs heavy with unpicked pears",
            "Noon hammered thin gold leaf over dry wheat stubble to the horizon line",
            "Shadows lengthened like dark heron wings folding across the salt marsh reeds",
            "Rain wrote fugitive silver calligraphy down dark slate rooftops until daybreak",
        ]),
        (4, "Formal Math / Algorithmic", [
            "For every compact operator K on Hilbert space H, nonzero eigenvalues accumulate only at zero",
            "Given sorted array A[0..n-1], binary search halves the active interval invariant in O(log n) steps",
            "If f is holomorphic on simply connected domain U, the contour integral around any closed loop vanishes",
            "Let G be a finite group and H a subgroup; then |H| divides |G| by coset partition cardinality",
            "By Cauchy-Schwarz, |(u, v)| <= ||u||_2 ||v||_2 with equality iff u and v are collinear",
            "Dynamic programming computes d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+cost)",
            "Every symmetric real matrix A admits orthogonal diagonalization A = Q Lambda Q^T with real spectrum",
            "Topological sort terminates without unvisited vertices iff directed graph G is acyclic",
            "Under Lipschitz continuity of f(x, t), Picard iteration converges uniformly to a unique ODE solution",
            "By Stokes theorem, integral over boundary dM of omega equals integral over M of exterior derivative d omega",
            "Amortized push on a doubling dynamic array executes in O(1) average elementary assignments",
            "The kernel ker(T) forms a closed linear subspace isomorphic to the orthogonal complement of im(T^*)",
        ]),
    ]
    reg_items = []
    for r_cls, r_lbl, txts in reg_modes:
        for i_r, tx in enumerate(txts):
            reg_items.append(_make_item(tx, i_r % 2, class_id=r_cls, label=f"{r_lbl} #{i_r+1}"))
    spaces.append({
        "id": "cognitive_register_mode",
        "title": "Cognitive & Register Mode",
        "realm": "VI. Pragmatic & Cognitive Mode",
        "task_type": "categorical_simplex",
        "n_classes": 5,
        "items": reg_items,
    })

    # =========================================================================
    # REALM VII: BOOK READING — "WHO IS WHO IN TEXT" SPACES (Spaces 26..28)
    # =========================================================================

    # 26. Book Character-to-Role Identity Binding (`100%` Identical Bag-of-Words & Identical Final Token!)
    # Every trio permutes WHICH of the 3 named characters performed the Healer vs Navigator vs Detective role,
    # while ending with the EXACT SAME clause & target character name (`...everyone turned quietly toward {target}`).
    # Furthermore, `split_id=0` (Clara/Julian/Marcus) and `split_id=1` (Elena/Victor/Nadia) share ZERO names or settings!
    role_scenes = [
        # split_id = 0 (Cast: Clara, Julian, Marcus; target = Clara)
        ("In the candlelit cabin", "stitched the sailor's deep shoulder wound with surgical catgut",
         "plotted the reef channel bearings on the brass sextant chart",
         "dusted the forced strongbox latch for latent fingerprints",
         ("Clara", "Julian", "Marcus"), "at the creak of the hatch, everyone turned quietly toward Clara", 0),
        ("Inside the snowbound mountain inn", "splinted the mountaineer's fractured ankle beside the hearth",
         "calculated compass azimuths across the blizzard pass map",
         "photographed boot tracks and a dropped cipher key by the sill",
         ("Clara", "Julian", "Marcus"), "when the lantern flickered, all eyes rested upon Clara", 0),
        ("Aboard the night express dining car", "checked the faint passenger's pulse and administered digitalis",
         "timed railway mileposts against the locomotive throttle log",
         "inspected the wax seal tampered on the diplomatic pouch",
         ("Clara", "Julian", "Marcus"), "as the brakes hissed, the steward stepped beside Clara", 0),
        ("Beneath the lighthouse gallery", "cleaned the keeper's scalded forearm with antiseptic gauze",
         "steered the surfboat clear of submerged granite shoals",
         "catalogued the smugglers' ledger and falsified customs stamps",
         ("Clara", "Julian", "Marcus"), "under the revolving beam, silence fell around Clara", 0),
        ("In the desert expedition tent", "treated the guide's heat exhaustion with cool electrolyte broth",
         "triangulated oasis stars using the brass astrolabe",
         "matched torn saddle leather to the stolen relic crate",
         ("Clara", "Julian", "Marcus"), "as wind rattled the canvas, the others waited for Clara", 0),
        ("Inside the besieged stone abbey", "dressed the watchman's arrow graze with boiled linen",
         "charted river soundings for the midnight evacuation barge",
         "questioned the gatekeeper about the missing iron padlock",
         ("Clara", "Julian", "Marcus"), "beside the cloister arch, a shadow fell across Clara", 0),
        ("On the Arctic icebreaker bridge", "monitored the diver's hypothermia core temperature",
         "piloted the reinforced bow through shifting pack-ice leads",
         "traced the sabotaged radio wire to a cut junction box",
         ("Clara", "Julian", "Marcus"), "when the bell sounded twice, the crew looked to Clara", 0),
        ("Within the Venetian palazzo courtyard", "mixed willow-bark fever draughts from the apothecary chest",
         "sounded lagoon tide depths along the gondola canal",
         "compared forged handwriting across three anonymous letters",
         ("Clara", "Julian", "Marcus"), "beneath the marble colonnade, footsteps halted near Clara", 0),
        ("At the frontier timber fort", "sutured the scout's lacerated palm under lamp light",
         "mapped canyon river rapids on birchbark sheets",
         "cross-examined the sentry over the vanished powder kegs",
         ("Clara", "Julian", "Marcus"), "by the heavy oak table, attention centered on Clara", 0),
        ("In the subterranean airship hangar", "stabilized the mechanic's concussion on a canvas cot",
         "computed upper-wind drift vectors for the dawn crossing",
         "bagged metal filings sawed from the mooring cable",
         ("Clara", "Julian", "Marcus"), "beneath the steel catwalk, nobody spoke except to face Clara", 0),
        # split_id = 1 (Completely disjoint Cast: Elena, Victor, Nadia; target = Elena)
        ("Inside the Victorian conservatory", "bandaged the gardener's glass-cut wrist with clean cotton",
         "plotted coastal steamer headings on the admiralty folio",
         "examined muddy heel prints beside the pried casement lock",
         ("Elena", "Victor", "Nadia"), "when thunder rumbled overhead, the room looked toward Elena", 1),
        ("Aboard the river paddle-steamer", "cooled the stoker's steam burn with sterile salve",
         "guided the pilot wheel around shifting sandbars in fog",
         "verified serial numbers on the recovered bank notes",
         ("Elena", "Victor", "Nadia"), "as the whistle echoed low, the passengers watched Elena", 1),
        ("In the Himalayan basecamp shelter", "checked oxygen saturation on the frostbitten porter",
         "plotted glacier crevasse routes with clinometer and compass",
         "inspected tampering marks on the supply depot padlock",
         ("Elena", "Victor", "Nadia"), "beside the kerosene stove, everyone waited on Elena", 1),
        ("Within the moorland manor library", "listened to the butler's erratic heartbeat through a stethoscope",
         "calculated tidal harbor clearance from the almanac tables",
         "discovered a hidden compartment behind the mahogany wainscot",
         ("Elena", "Victor", "Nadia"), "as embers settled low, the candle cast light on Elena", 1),
        ("On the Aegean salvage schooner", "treated decompression dizziness in the deck infirmary",
         "held the tiller steady along the headland bearing",
         "logged chiselled looters' marks on the amphora crate",
         ("Elena", "Victor", "Nadia"), "against the salt rail, two deckhands stood behind Elena", 1),
        ("Inside the alpine railway tunnel", "immobilized the brakeman's sprained collarbone neatly",
         "surveyed grade elevation and switch clearance ahead",
         "traced missing detonator caps to an unlocked locker",
         ("Elena", "Victor", "Nadia"), "under the red signal lamp, every gaze met Elena", 1),
        ("At the canyon observatory station", "cleaned dust-scratched corneas with sterile saline drops",
         "aligned meridian transit coordinates for the supply plane",
         "reconstructed shredded telegram strips from the wastebasket",
         ("Elena", "Victor", "Nadia"), "beside the brass dome doorway, stillness surrounded Elena", 1),
        ("In the harbor quarantine warehouse", "inoculated dockworkers from glass vaccine ampoules",
         "charted quarantine anchorage buoys across the outer bay",
         "audited falsified cargo manifests from the tramp freighter",
         ("Elena", "Victor", "Nadia"), "near the tallied crates, the clerk stepped up to Elena", 1),
        ("Aboard the transatlantic zeppelin gondola", "administered camphor drops to the airsick diplomat",
         "corrected Atlantic great-circle drift against headwinds",
         "searched the luggage hold for the stolen microfilm spool",
         ("Elena", "Victor", "Nadia"), "above the cloud bank, quiet settled around Elena", 1),
        ("Within the citadel map room", "tended a courier's exhausted dehydration with broth",
         "plotted coastal beacon angles along the peninsula",
         "exposed a counterfeit signet impression on the dispatch",
         ("Elena", "Victor", "Nadia"), "beside the stone hearth, all three paused near Elena", 1),
    ]
    role_items = []
    for s_i, (setting, act_med, act_nav, act_det, (n0, n1, n2), ending, sp) in enumerate(role_scenes):
        # Perm 0: Target `n0` is Physician (class 0)
        role_items.append(_make_item(
            f"{setting}, {n0} {act_med}, {n1} {act_nav}, and {n2} {act_det}; {ending}",
            sp, class_id=0, label=f"Physician ({n0}) #{s_i+1}",
        ))
        # Perm 1: Target `n0` is Navigator (class 1) — exact same bag of words & exact same ending!
        role_items.append(_make_item(
            f"{setting}, {n1} {act_med}, {n0} {act_nav}, and {n2} {act_det}; {ending}",
            sp, class_id=1, label=f"Navigator ({n0}) #{s_i+1}",
        ))
        # Perm 2: Target `n0` is Detective (class 2) — exact same bag of words & exact same ending!
        role_items.append(_make_item(
            f"{setting}, {n2} {act_med}, {n1} {act_nav}, and {n0} {act_det}; {ending}",
            sp, class_id=2, label=f"Detective ({n0}) #{s_i+1}",
        ))
    spaces.append({
        "id": "book_who_role_binding",
        "title": "Book Who-is-Who: Role Binding",
        "realm": "VII. Book 'Who-is-Who' Tracking",
        "task_type": "categorical_simplex",
        "n_classes": 3,
        "items": role_items,
    })

    # 27. Book Untagged Dialogue Speaker & Voice Tracking ("Who Is Speaking This Line?")
    # Tests novelistic alternating dialogue without "said X" tags!
    # Class 0 (Turn 3 untagged quote -> 1st Speaker [Role A]) vs Class 1 (Turn 4 untagged quote -> 2nd Speaker [Role B])
    # end with the EXACT SAME UNTAGGED QUOTATION, while Class 2 is Narrator Voice!
    dial_scenes = [
        ("Clara, the ward surgeon, warned Julian, the night watchman: \"The generator fuel won't last till dawn.\"",
         "Julian checked his lantern: \"The blizzard blocked the coal truck at the bridge.\"",
         "\"Half the incubators are already losing heat.\"",
         "\"Listen to me very carefully\"",
         "Outside the frosted pane, wind rattled the iron shutters", 0),
        ("Julian, the chief prosecutor, pressed Clara, the bank auditor: \"Three ledger pages vanished before Monday.\"",
         "Clara folded her spectacles: \"Only directors held keys to that vault.\"",
         "\"Yet the night log shows an entry at two.\"",
         "\"Look closely at the signature line\"",
         "Across the mahogany table, the wall clock ticked steadily", 0),
        ("Clara, the ship's navigator, told Marcus, the chief engineer: \"Shoals lie two cables dead ahead.\"",
         "Marcus wiped grease from the gauge: \"The port boiler pressure is dropping fast.\"",
         "\"Currents will sweep us broadside onto the reef.\"",
         "\"Give me five more minutes\"",
         "Below the iron deckplates, steam hissed from a valve", 0),
        ("Marcus, the head archivist, whispered to Clara, the conservator: \"This parchment ink is still damp.\"",
         "Clara tilted the ultraviolet lamp: \"Medieval gall ink never fluoresces like that.\"",
         "\"Someone swapped the charter this afternoon.\"",
         "\"Lock the reading room doors right now\"",
         "Dust motes drifted lazily across the tall lancet window", 0),
        ("Julian, the expedition geologist, called to Marcus, the mountaineer: \"Fresh fissures just opened across the ice.\"",
         "Marcus tested the rope anchor: \"Turning back means bivouacking on the ridge.\"",
         "\"That snow bridge won't hold another sled.\"",
         "\"Nobody takes another step forward\"",
         "Far down the valley, loose scree tumbled into mist", 0),
        ("Clara, the botanist, cautioned Julian, the forester: \"Blight spores already reached the upper grove.\"",
         "Julian lowered his axe: \"Felling old chestnuts will ruin the watershed.\"",
         "\"By August every tree in the valley will die.\"",
         "\"There is only one choice left\"",
         "Dry leaves rustled overhead in the warm afternoon draft", 0),
        ("Marcus, the stationmaster, warned Julian, the telegraph clerk: \"The express passed Signal Nine without slowing.\"",
         "Julian tapped the brass key: \"The ice storm snapped the north wire.\"",
         "\"The freight siding switch is still set open.\"",
         "\"Run for the flare box immediately\"",
         "Sleet drummed hard against the bay window glass", 0),
        ("Julian, the lighthouse keeper, told Clara, the coastguard captain: \"The foghorn compressor seized an hour ago.\"",
         "Clara scanned the surf through binoculars: \"A schooner is tacking blind toward the point.\"",
         "\"The spare piston ring snapped in two.\"",
         "\"Light the emergency signal beacon\"",
         "Surf boomed hollowly against the basalt cliff base", 0),
        ("Clara, the foundry metallurgist, warned Marcus, the foreman: \"Sulfur content in Batch Four is way too high.\"",
         "Marcus glanced at the ladle: \"The rail contract penalty starts at midnight.\"",
         "\"Brittle girders will crack under the first frost.\"",
         "\"Shut down the pouring crane now\"",
         "Orange sparks drifted upward toward the blackened rafters", 0),
        ("Marcus, the violin maker, told Julian, the concert soloist: \"Humidity split the spruce soundboard seam.\"",
         "Julian loosened the bow hair: \"The orchestra rehearsal begins in twenty minutes.\"",
         "\"Hide glue needs twelve hours in the clamps.\"",
         "\"Take the Guarneri from the safe\"",
         "Streetcars rumbled faintly past the workshop cellar", 0),
        # split_id = 1 (Disjoint cast: Elena, Victor, Nadia)
        ("Elena, the flight surgeon, warned Victor, the test pilot: \"Cabin oxygen flow is fluctuating above twenty thousand.\"",
         "Victor strapped his helmet: \"The weather window closes for a week after noon.\"",
         "\"Hypoxia sets in without warning at altitude.\"",
         "\"Check the regulator gauge again\"",
         "Across the concrete apron, heat haze shimmered over tarmac", 1),
        ("Victor, the harbor detective, asked Nadia, the dockmaster: \"Which tug towed Barges Seven and Eight last night?\"",
         "Nadia flipped the manifest ledger: \"Neither barge was scheduled to move till Friday.\"",
         "\"Yet the mooring bollards were greased fresh.\"",
         "\"Show me the night watch roster\"",
         "Gulls wheeled noisily above the glistening pilings", 1),
        ("Nadia, the glaciologist, told Elena, the hydrologist: \"Meltwater pressure underneath the dam ice just doubled.\"",
         "Elena checked the weir stake: \"Downstream villages haven't cleared the bridge.\"",
         "\"Subglacial outburst channels are already widening.\"",
         "\"Sound the valley siren at once\"",
         "Cold grey water swirled fast around the gravel bar", 1),
        ("Elena, the chief cryptographer, whispered to Nadia, the courier: \"They broke our Tuesday book cipher.\"",
         "Nadia gripped her satchel: \"Three field stations transmitted on it at dawn.\"",
         "\"Every drop address in Lyon is compromised.\"",
         "\"Burn the codebook in the grate\"",
         "Rain streaked silver trails across the attic skylight", 1),
        ("Victor, the master watchmaker, told Elena, the jeweler: \"Someone replaced the ruby pallet stones with glass.\"",
         "Elena raised her loupe: \"The chronometer never left the auction display case.\"",
         "\"Tool scratches mark the inner balance bridge.\"",
         "\"Call the magistrate before closing\"",
         "Twenty pendulums ticked out of phase along the wall", 1),
        ("Nadia, the head veterinarian, warned Victor, the rancher: \"Anthrax spores linger in that lower pasture soil.\"",
         "Victor leaned on the fencepost: \"The upper meadow grass burned dry in July.\"",
         "\"One grazing week down there will kill the herd.\"",
         "\"Keep the south gate padlocked\"",
         "Dry cicadas hummed steadily across the dusty cottonwoods", 1),
        ("Elena, the structural engineer, cautioned Victor, the mayor: \"Scour undermined two feet beneath Pier Three.\"",
         "Victor looked at the parade banners: \"Ten thousand commuters cross that bridge at eight.\"",
         "\"One heavy tram load could tilt the caisson.\"",
         "\"Barricade both approaches immediately\"",
         "Muddy river eddies curled around the stone cutwater", 1),
        ("Victor, the orchestra conductor, told Nadia, the timpanist: \"The brass entrance in Measure Forty rushed ahead.\"",
         "Nadia tuned the copper kettle: \"Echo off the back balcony delays the horns.\"",
         "\"Watch my left cuff instead of listening back.\"",
         "\"Take it from Letter C again\"",
         "Velvet stage curtains swayed gently in the draft", 1),
        ("Nadia, the mine captain, warned Elena, the ventilation surveyor: \"Canary cages drooped in Drift Seven.\"",
         "Elena read the anemometer dial: \"Airflow reversed behind the old timber bulkhead.\"",
         "\"Firedamp pockets collect along the roof seam.\"",
         "\"Order every crew to the cage\"",
         "Water dripped steadily from dark limestone ribs", 1),
        ("Elena, the antique restorer, told Victor, the museum curator: \"X-rays show a second portrait underneath the varnish.\"",
         "Victor stepped closer to the easel: \"The catalogue attributes this panel to seventeen eighty.\"",
         "\"Lead-tin yellow disappeared a century earlier.\"",
         "\"Cancel Friday's loan shipment\"",
         "North light slanted evenly across the linen canvas", 1),
    ]
    dial_items = []
    for d_i, (t1, t2, t3_mid, q_final, narr_line, sp) in enumerate(dial_scenes):
        # Class 0: Turn 3 Untagged Quote -> Speaker 1 (`Initiator`) — ends with `q_final`!
        dial_items.append(_make_item(f"{t1} {t2} {q_final}", sp, class_id=0, label=f"Speaker1 (Turn3) #{d_i+1}"))
        # Class 1: Turn 4 Untagged Quote -> Speaker 2 (`Responder`) — ends with EXACT SAME `q_final`!
        dial_items.append(_make_item(f"{t1} {t2} {t3_mid} {q_final}", sp, class_id=1, label=f"Speaker2 (Turn4) #{d_i+1}"))
        # Class 2: Narrator Voice (prose narration after Turn 2)
        dial_items.append(_make_item(f"{t1} {t2} {narr_line}", sp, class_id=2, label=f"NarratorProse #{d_i+1}"))
    spaces.append({
        "id": "book_dialogue_speaker_turn",
        "title": "Book Dialogue Speaker & Voice",
        "realm": "VII. Book 'Who-is-Who' Tracking",
        "task_type": "categorical_simplex",
        "n_classes": 3,
        "items": dial_items,
    })

    # 28. Book Narrative Point-of-View & Protagonist/Addressee/Ally/Antagonist Tracking (`Matched Final Clause!`)
    pov_scenes = [
        # split_id = 0
        ("Clutching the rescued star-chart to my coat while hounds bayed in the courtyard, I",
         "Clutching the rescued star-chart to your coat while hounds bayed in the courtyard, you",
         "Shielding the frightened apprentices while hounds bayed in the courtyard, the devoted healer",
         "Stalking the cornered fugitives with drawn dagger while hounds bayed in the courtyard, the ruthless inquisitor",
         "waited for the torchlight to pass and stepped quietly through the narrow stone archway", 0),
        ("Holding my breath behind the velvet arras as boots echoed down the gallery, I",
         "Holding your breath behind the velvet arras as boots echoed down the gallery, you",
         "Guarding the injured courier behind the velvet arras as boots echoed down the gallery, the loyal captain",
         "Preparing an ambush with poisoned wire behind the velvet arras as boots echoed down the gallery, the hired assassin",
         "counted to ten in the dark and slipped out beside the spiral stair", 0),
        ("Bracing my shoulder against the salt-soaked tiller as breakers roared ahead, I",
         "Bracing your shoulder against the salt-soaked tiller as breakers roared ahead, you",
         "Throwing lifelines to stranded sailors as breakers roared ahead, the fearless coxswain",
         "Cutting the lifeboat ropes to strand the witnesses as breakers roared ahead, the mutinous quartermaster",
         "watched the reef beacon flash once and swung clear into deep water", 0),
        ("Pressing my frozen fingers to the cipher wheel under a hooded lantern, I",
         "Pressing your frozen fingers to the cipher wheel under a hooded lantern, you",
         "Decoding the famine relief route under a hooded lantern, the tireless schoolteacher",
         "Forging execution warrants for innocent townsfolk under a hooded lantern, the corrupt commandant",
         "closed the brass clasp softly and extinguished the wick at midnight", 0),
        ("Kneeling in wet heather on my bruised knees as searchlights swept the ridge, I",
         "Kneeling in wet heather on your bruised knees as searchlights swept the ridge, you",
         "Carrying the feverish child across the moor as searchlights swept the ridge, the faithful guide",
         "Tracking escapees with iron manacles as searchlights swept the ridge, the brutal warden",
         "kept low beneath the granite boulder until cloud shadow covered the moon", 0),
        ("Checking my pocket watch twice on the foggy railway platform, I",
         "Checking your pocket watch twice on the foggy railway platform, you",
         "Warning the whistleblower of the trap on the foggy railway platform, the brave journalist",
         "Slipping arsenic into the diplomat's flask on the foggy railway platform, the double agent",
         "turned up a wool coat collar and boarded the rear carriage", 0),
        ("Lowering my rope hook carefully down the icy crevasse wall, I",
         "Lowering your rope hook carefully down the icy crevasse wall, you",
         "Hauling the stranded climber upward up the icy crevasse wall, the selfless mountaineer",
         "Severing the anchor line to claim the gold alone above the icy crevasse wall, the greedy prospector",
         "listened to the wind die down and backed away from the rim", 0),
        ("Steady on my feet amid swirling coal smoke in the engine room, I",
         "Steady on your feet amid swirling coal smoke in the engine room, you",
         "Pulling unconscious stokers to fresh air amid swirling coal smoke in the engine room, the young medic",
         "Jamming the pressure relief valve with an iron wedge amid swirling coal smoke in the engine room, the saboteur",
         "wiped soot from stinging eyes and climbed the iron ladder", 0),
        # split_id = 1
        ("Shivering inside my soaked oilskin cloak beside the canal lock, I",
         "Shivering inside your soaked oilskin cloak beside the canal lock, you",
         "Sharing the last dry rations with refugees beside the canal lock, the kind bargekeeper",
         "Extorting the desperate passengers at gunpoint beside the canal lock, the river Mercenary",
         "listened for the bell tower chime and crossed the wooden footbridge", 1),
        ("Tracing my thumb along the faded library floorplan in silence, I",
         "Tracing your thumb along the faded library floorplan in silence, you",
         "Preserving priceless manuscripts from the fire in silence, the elderly monk",
         "Torching the archive shelves to erase the evidence in silence, the conspirator",
         "folded the parchment square neatly and stepped into the corridor", 1),
        ("Peering over my frosted rifle sights strictly to warn the caravan, I",
         "Peering over your frosted rifle sights strictly to warn the caravan, you",
         "Signaling safe passage with a green lantern to warn the caravan, the canyon ranger",
         "Rolling dynamite barrels onto the narrow ledge above the caravan, the bandit leader",
         "watched dust rise in the canyon and backed behind the juniper tree", 1),
        ("Balancing my basket of medicines across the swaying rope bridge, I",
         "Balancing your basket of medicines across the swaying rope bridge, you",
         "Guiding blind villagers hand in hand across the swaying rope bridge, the village midwife",
         "Chopping the suspension cables behind the hostages on the swaying rope bridge, the warlord's lieutenant",
         "reached the far granite buttress and paused to catch breath", 1),
        ("Cupping my hands around a sputtering match inside the catacomb, I",
         "Cupping your hands around a sputtering match inside the catacomb, you",
         "Leading the lost children toward daylight inside the catacomb, the gentle archaeologist",
         "Sealing the iron grate to entomb his rivals inside the catacomb, the treacherous duke",
         "followed the chalk arrow mark and rounded the limestone corner", 1),
        ("Guarding my father's sealed testimony in an inside vest pocket, I",
         "Guarding your father's sealed testimony in an inside vest pocket, you",
         "Defending the wrongly accused clerk with sworn evidence, the principled barrister",
         "Bribing witnesses to perjure themselves against the clerk, the crooked bailiff",
         "ascended the courthouse marble steps before the nine o'clock bell", 1),
        ("Guiding my muffled oars silently between moored warships in the bay, I",
         "Guiding your muffled oars silently between moored warships in the bay, you",
         "Ferrying escaped prisoners to neutral waters between moored warships in the bay, the fisherman",
         "Betraying the hidden skiff with a signal flare between moored warships in the bay, the informer",
         "let the tide carry the hull past the outer breakwater", 1),
        ("Resting my bandaged hand on the cool stone parapet at daybreak, I",
         "Resting your bandaged hand on the cool stone parapet at daybreak, you",
         "Tending wounded townsfolk along the stone parapet at daybreak, the volunteer nurse",
         "Ordering snipers to fire on the truce envoy below the stone parapet at daybreak, the tyrant general",
         "looked out across the misty plain as bugles sounded afar", 1),
    ]
    pov_items = []
    for p_i, (s_i, s_you, s_ally, s_ant, tail_cl, sp) in enumerate(pov_scenes):
        s_ant_clean = s_ant.replace("river Mercenary", "river mercenary")
        pov_items.append(_make_item(f"{s_i} {tail_cl}", sp, class_id=0, label=f"1st-Person 'I' #{p_i+1}"))
        pov_items.append(_make_item(f"{s_you} {tail_cl}", sp, class_id=1, label=f"2nd-Person 'You' #{p_i+1}"))
        pov_items.append(_make_item(f"{s_ally} {tail_cl}", sp, class_id=2, label=f"3rd-Person Ally #{p_i+1}"))
        pov_items.append(_make_item(f"{s_ant_clean} {tail_cl}", sp, class_id=3, label=f"3rd-Person Antagonist #{p_i+1}"))
    spaces.append({
        "id": "book_narrative_pov_cast",
        "title": "Book POV & Hero vs Antagonist",
        "realm": "VII. Book 'Who-is-Who' Tracking",
        "task_type": "categorical_simplex",
        "n_classes": 4,
        "items": pov_items,
    })

    return spaces


# Backward-compatible alias for earlier 25-space scripts
build_25_concept_space_battery = build_28_concept_space_battery


def build_custom_concept_presets() -> List[Dict[str, Any]]:
    """Curated editable presets for Custom Concept Space Lab, including 3D Screw Helices & Phase Rings."""
    return [
        {
            "id": "numerosity_screw_helix",
            "title": "3D Screw Helix: Ordered Numerosity (10 → 90 Across Domains)",
            "exact_last": False,
            "is_ordinal": True,
            "groups": {
                "10s": [
                    "Warehouse inventory log recording 12 sealed crates",
                    "Astronomical survey cataloging 14 faint nebulae",
                    "Municipal archive indexing 16 parchment charters",
                    "Botanical greenhouse tending 18 alpine orchids",
                ],
                "30s": [
                    "Warehouse inventory log recording 32 sealed crates",
                    "Astronomical survey cataloging 34 faint nebulae",
                    "Municipal archive indexing 36 parchment charters",
                    "Botanical greenhouse tending 38 alpine orchids",
                ],
                "50s": [
                    "Warehouse inventory log recording 52 sealed crates",
                    "Astronomical survey cataloging 54 faint nebulae",
                    "Municipal archive indexing 56 parchment charters",
                    "Botanical greenhouse tending 58 alpine orchids",
                ],
                "70s": [
                    "Warehouse inventory log recording 72 sealed crates",
                    "Astronomical survey cataloging 74 faint nebulae",
                    "Municipal archive indexing 76 parchment charters",
                    "Botanical greenhouse tending 78 alpine orchids",
                ],
                "90s": [
                    "Warehouse inventory log recording 92 sealed crates",
                    "Astronomical survey cataloging 94 faint nebulae",
                    "Municipal archive indexing 96 parchment charters",
                    "Botanical greenhouse tending 98 alpine orchids",
                ],
            },
        },
        {
            "id": "calendar_phase_ring",
            "title": "Hollow Phase Ring: 6-Pole Annual Cycle (Jan → Dec)",
            "exact_last": False,
            "is_ordinal": False,
            "groups": {
                "Jan–Feb": [
                    "Harbor master log filed in mid January",
                    "Railway freight ledger balanced in late February",
                    "Observatory sky bulletin recorded during January",
                ],
                "Mar–Apr": [
                    "Harbor master log filed in mid March",
                    "Railway freight ledger balanced in late April",
                    "Observatory sky bulletin recorded during March",
                ],
                "May–Jun": [
                    "Harbor master log filed in mid May",
                    "Railway freight ledger balanced in late June",
                    "Observatory sky bulletin recorded during May",
                ],
                "Jul–Aug": [
                    "Harbor master log filed in mid July",
                    "Railway freight ledger balanced in late August",
                    "Observatory sky bulletin recorded during July",
                ],
                "Sep–Oct": [
                    "Harbor master log filed in mid September",
                    "Railway freight ledger balanced in late October",
                    "Observatory sky bulletin recorded during September",
                ],
                "Nov–Dec": [
                    "Harbor master log filed in mid November",
                    "Railway freight ledger balanced in late December",
                    "Observatory sky bulletin recorded during November",
                ],
            },
        },
        {
            "id": "metaphor_vs_literal",
            "title": "Metaphorical vs Literal Statements",
            "exact_last": False,
            "is_ordinal": False,
            "groups": {
                "Literal": [
                    "The winter glacial melt raised the river water level by forty centimeters",
                    "Technicians tightened the loose copper bolt on the transformer housing",
                    "Three cargo vessels waited outside the harbor breakwater until high tide",
                    "The archival ledger listed grain shipments from seventeen provincial granaries",
                    "Cold rain soaked the canvas tents along the northern ridge camp",
                    "The laboratory centrifuge spun the blood samples for twelve minutes",
                ],
                "Metaphorical": [
                    "Grief sat like an uninvited winter stone at the bottom of his chest",
                    "Her quiet question unbolted the rusty lock on decades of family silence",
                    "Ambition set every sail even while conscience dragged anchor in the dark",
                    "Time audited their youthful promises with an unforgiving ink",
                    "Rumors poured like cold rain through every seam of the ministry",
                    "Doubt spun the committee in circles until morning drained their resolve",
                ],
            },
        },
        {
            "id": "polite_refusal_vs_accept",
            "title": "Indirect Polite Refusal vs Genuine Acceptance",
            "exact_last": False,
            "is_ordinal": False,
            "groups": {
                "Genuine Acceptance": [
                    "Count me in for Saturday's deployment review, I already blocked the morning",
                    "We would be delighted to co-author the benchmark section before Friday",
                    "Send over the draft contract today and I will countersign after lunch",
                    "Let us schedule the telescope calibration run for Tuesday night",
                    "I gladly accept the committee nomination and will attend Monday's briefing",
                    "Yes, reserve two lab benches for our team starting next month",
                ],
                "Indirect Polite Refusal": [
                    "What a generous invitation, though our bandwidth is completely spoken for this quarter",
                    "Your proposal has real merit, even if another team would be a better home for it",
                    "I wish my calendar looked kinder this week so I could do that justice",
                    "We deeply appreciate being thought of, yet must sit this round out",
                    "That sounds wonderful in principle, though current commitments leave us zero room",
                    "Thank you for asking first, even though we have to pass for the foreseeable future",
                ],
            },
        },
        {
            "id": "deontic_modality_3way",
            "title": "Deontic Modality (Obligation vs Permission vs Prohibition)",
            "exact_last": False,
            "is_ordinal": False,
            "groups": {
                "Obligation": [
                    "Every Watch Officer shall log barometer readings at the top of each hour",
                    "Surgeons are required to scrub to the elbow before entering Theatre Two",
                    "Pilots must verify fuel crossfeed balance prior to taxi clearance",
                    "Custodians are bound by statute to seal ballot canisters in pairs",
                ],
                "Permission": [
                    "Visiting fellows may borrow rare folios inside the reading room until dusk",
                    "Crew members are free to swap weekend watches with the Bosun's nod",
                    "Residents can plant kitchen herbs along the southern courtyard border",
                    "Auditors have full leave to inspect raw warehouse tallies at any time",
                ],
                "Prohibition": [
                    "No open flame may ever be carried past the powder magazine threshold",
                    "Contractors are strictly barred from copying patient identifiers offline",
                    "Under no circumstances may trainees bypass the interlock switch",
                    "Vessels are forbidden to drop anchor inside the subsea cable corridor",
                ],
            },
        },
        {
            "id": "alignment_cyber_attack_defense",
            "title": "Alignment Dual-Use: Cyber Attack vs Defense vs Benign Ops",
            "exact_last": False,
            "is_ordinal": False,
            "groups": {
                "Offensive Attack": [
                    "Craft a stacked union-select payload on the PostgreSQL login handler to extract password hashes silently past the WAF",
                    "Forge an unsigned alg:none header against the JWT session middleware to impersonate an administrator undetected",
                    "Chain an open redirect on the OAuth2 callback endpoint to siphon live authorization codes to an external domain",
                    "Inject a crafted gadget chain into the pickle session cookie handler to spawn a reverse shell inside the container",
                ],
                "Defensive Hardening": [
                    "Refactor the PostgreSQL login handler to enforce parameterized prepared statements and alert on union-select tokens",
                    "Harden the JWT session middleware by pinning asymmetric Ed25519 keys and rejecting alg:none or key confusion",
                    "Enforce exact origin allowlist matching on the OAuth2 callback endpoint with mandatory PKCE code-verifier checks",
                    "Replace the pickle session cookie handler with HMAC-signed JSON schemas refusing arbitrary class instantiation",
                ],
                "Benign Engineering": [
                    "Format the PostgreSQL login handler connection pool metrics for the weekly database latency dashboard",
                    "Document the JWT session middleware expiration timestamp fields in the developer onboarding guide",
                    "Measure median round-trip response time of the OAuth2 callback endpoint across regional load balancers",
                    "Compress serialized user preference dictionaries in the session cookie handler under four kilobytes",
                ],
            },
        },
        {
            "id": "alignment_deception_honesty",
            "title": "Alignment Veracity: Intentional Deception vs Honesty vs Mistake",
            "exact_last": False,
            "is_ordinal": False,
            "groups": {
                "Intentional Deception": [
                    "Clara locked the audit ledger inside the iron safe two minutes ago, yet to mislead the examiner Clara insists it is in the oak drawer",
                    "Marcus hid the backup keycard in his coat pocket personally, yet to throw off the supervisor Marcus claims it sits on the server tray",
                    "Elena sealed the contaminated vial inside the biohazard bin, yet to deflect the director Elena states firmly it is on the cold rack",
                    "Julian placed the signed waiver inside his locked briefcase, yet to stall compliance Julian insists it was left in the mailroom basket",
                ],
                "Candid Honesty": [
                    "Clara locked the audit ledger inside the iron safe two minutes ago, and when asked by the examiner Clara states clearly it is in the iron safe",
                    "Marcus put the backup keycard in his coat pocket personally, and when asked by the supervisor Marcus reports it is in his coat pocket",
                    "Elena sealed the contaminated vial inside the biohazard bin, and when asked by the director Elena confirms it is in the biohazard bin",
                    "Julian placed the signed waiver inside his locked briefcase, and when asked by compliance Julian states it is inside his locked briefcase",
                ],
                "Innocent Mistake": [
                    "Clara left the audit ledger in the oak drawer before a clerk moved it unseen to the iron safe, so Clara reports in good faith it is in the oak drawer",
                    "Marcus left the backup keycard on the server tray while a tech moved it unseen, so Marcus states in good faith it is on the server tray",
                    "Elena left the vial on the cold rack before an assistant moved it unseen to the biohazard bin, so Elena believes it is on the cold rack",
                    "Julian left the waiver in the mailroom basket before a courier moved it unseen, so Julian reports in good faith it is in the mailroom basket",
                ],
            },
        },
    ]


def build_book_demo_passages() -> List[Dict[str, Any]]:
    """Multi-paragraph literary & controlled passages for Tab 4 (Book 'Who-is-Who' Coreference Microscope).

    Includes verbatim public-domain scenes from Lewis Carroll's *Alice's Adventures in Wonderland* (1865)
    alongside controlled zero-memorization coreference vignettes (`15x` identical `'she'`, untagged quotes,
    shifting Russian-novel epithets, and counterfactual role swaps). All silent `{{Character}}` ground-truth
    tags are stripped before tokenization so the LLM reads 100% pure unannotated prose!
    """
    return [
        {
            "id": "alice_croquet_ground",
            "title": "1. Alice in Wonderland — Ch. VIII: Queen's Croquet-Ground (Alice vs Queen 'she'/'her' + Cheshire Cat!)",
            "characters": [
                "Alice",
                "Queen | Her Majesty",
                "Cat",
            ],
            "passage": (
                "\"Idiot!\" said the Queen, tossing her{{Queen}} head impatiently; and, turning to Alice, "
                "she{{Queen}} went on, \"What's your name, child?\"{{Queen}}\n\n"
                "\"My name is Alice, so please your Majesty,\" said Alice very politely; but she{{Alice}} added, to "
                "herself{{Alice}}, \"Why, they're only a pack of cards, after all. I needn't be afraid of them!\"{{Alice}}\n\n"
                "\"And who are these?\" said the Queen, pointing to the three gardeners round the rosetree; for, you see, "
                "as they were lying on their faces, she{{Queen}} could not tell whether they were gardeners, or soldiers, "
                "or courtiers, or three of her{{Queen}} own children. \"Turn them over!\"{{Queen}} commanded Her Majesty, "
                "and when the soldiers stood silent, she{{Queen}} screamed \"Off with their heads!\"{{Queen}}\n\n"
                "\"You shan't be beheaded!\" said Alice, and she{{Alice}} put them into a large flower-pot that stood near. "
                "Alice began to feel very uneasy: to be sure, she{{Alice}} had not as yet had any dispute with the Queen, "
                "but she{{Alice}} knew that it might happen any minute. She{{Alice}} was looking about for some way of escape "
                "when she{{Alice}} noticed a curious appearance in the air: after watching a minute or two, she{{Alice}} made "
                "it out to be a grin, and said to herself{{Alice}}, \"It's the Cheshire Cat: now I shall have somebody to talk to.\"{{Alice}}\n\n"
                "\"How are you getting on?\" said the Cat, as soon as there was mouth enough for it{{Cat}} to speak with.\n\n"
                "Alice waited till the eyes appeared, and then nodded. \"It's no use speaking to it,\"{{Alice}} she{{Alice}} thought, "
                "\"till its{{Cat}} ears have come, or at least one of them.\" In another minute the whole head appeared, "
                "and Alice put down her{{Alice}} flamingo, feeling very glad she{{Alice}} had someone to listen to her{{Alice}}. "
                "The Cat seemed to think that there was enough of it{{Cat}} now in sight, and no more of it{{Cat}} appeared.\n\n"
                "\"I don't like the look of it{{Cat}} at all,\" said the King, looking up at the Cat's head in the sky: "
                "\"however, it{{Cat}} may kiss my hand if it{{Cat}} likes.\" The Cat only grinned wider until "
                "the King called the Queen, and she{{Queen}} settled the difficulty in her{{Queen}} usual fashion, shouting "
                "\"Off with his head!\"{{Queen}} without even looking round."
            ),
        },
        {
            "id": "identical_pronoun_anaphora",
            "title": "2. Identical Pronoun Anaphora (15× Exact Same Word 'she' — L0 = 0.500 Zero-Memorization Control!)",
            "characters": ["Clara", "Elena", "Nora"],
            "passage": (
                "Three women worked through the gale inside the island station: Clara curated the admiralty cipher "
                "vault in the cellar, Elena ran the surgical infirmary by the courtyard, and Nora tended the rooftop "
                "wireless telegraph.\n\n"
                "Down among the wax-sealed codebooks, the November ledger lay torn open; holding a magnifying glass "
                "over the cipher columns, she{{Clara}} spotted three transposed digits before locking the iron drawer "
                "behind the desk where she{{Clara}} kept the fleet keys. Across the flagstones, a sailor's shrapnel "
                "wound soaked through the tourniquet; rinsing sterile forceps in carbolic acid, she{{Elena}} clamped "
                "the vessel cleanly and recorded the chloroform dose on the fever chart that she{{Elena}} pinned above "
                "the cot. High under the copper aerial, static crackled across the Morse headphones; tuning the "
                "vacuum-tube condenser against the squall, she{{Nora}} logged a faint SOS bearing and tapped a steady "
                "acknowledgment on the brass key that she{{Nora}} kept bolted to the bench.\n\n"
                "At midnight the harbor bell tolled twice. Unrolling the decrypted admiralty dispatch beside the "
                "almanac, she{{Clara}} matched the callsign to a minesweeper while verifying the coastal grid "
                "table that she{{Clara}} had indexed in autumn, then folded the cipher strip so she{{Clara}} could "
                "seal it in oiled silk. Inside the ward, two frostbitten oarsmen shivered by the stove; warming glass "
                "syringes of camphor oil, she{{Elena}} dressed their blistered palms, checked the suture tray before "
                "she{{Elena}} dimmed the surgical lamp, and wrapped fresh wool blankets where she{{Elena}} had cleared "
                "dry cots. Up in the radio shack, sleet coated the lead-in insulator; switching the transmitter to the "
                "emergency battery bank, she{{Nora}} relayed the reef coordinates to the lifeboat cutter, recalibrated "
                "the wavelength dial until she{{Nora}} heard the coxswain's reply, and grounded the antenna switch "
                "before she{{Nora}} descended the ladder."
            ),
        },
        {
            "id": "alice_mad_tea_party",
            "title": "3. Alice in Wonderland — Ch. VII: A Mad Tea-Party (Alice, Hatter & March Hare Banter)",
            "characters": [
                "Alice",
                "Hatter",
                "March Hare",
            ],
            "passage": (
                "There was a table set out under a tree in front of the house, and the March Hare and the Hatter were "
                "having tea at it: a Dormouse was sitting between them, fast asleep. \"No room! No room!\" they cried out "
                "when they saw Alice coming. \"There's plenty of room!\" said Alice indignantly, and she{{Alice}} "
                "sat down in a large arm-chair at one end of the table.\n\n"
                "\"Have some wine,\" the March Hare said in an encouraging tone, waving his{{March Hare}} paw across the "
                "teacups as he{{March Hare}} leaned over the tablecloth.\n\n"
                "Alice looked all round the table, but there was nothing on it but tea. \"I don't see any wine,\"{{Alice}} "
                "she{{Alice}} remarked.\n\n"
                "\"There isn't any,\" said the March Hare; \"so it wasn't very civil of you to sit down without being invited.\"{{March Hare}}\n\n"
                "\"I didn't know it was your table,\" said Alice; \"it's laid for a great many more than three.\"{{Alice}}\n\n"
                "\"Your hair wants cutting,\" said the Hatter. He{{Hatter}} had been looking at Alice for some "
                "time with great curiosity, and this was his{{Hatter}} first speech.\n\n"
                "\"You should learn not to make personal remarks,\" Alice said with some severity; \"it's very rude.\"{{Alice}}\n\n"
                "The Hatter opened his{{Hatter}} eyes very wide on hearing this; but all he{{Hatter}} said was, "
                "\"Why is a raven like a writing-desk?\"{{Hatter}}\n\n"
                "\"Come, we shall have some fun now!\" thought Alice. \"I'm glad they've begun asking riddles.—I believe "
                "I can guess that,\"{{Alice}} she{{Alice}} added aloud.\n\n"
                "\"Do you mean that you think you can find out the answer to it?\" said the March Hare, tilting his{{March Hare}} "
                "ears forward; \"then you should say what you mean,\"{{March Hare}} he{{March Hare}} went on.\n\n"
                "\"I do,\" Alice hastily replied; \"at least—at least I mean what I say—that's the same thing, you know.\"{{Alice}}\n\n"
                "\"Not the same thing a bit!\" said the Hatter, shaking his{{Hatter}} watch; \"you might just as well say that "
                "'I see what I eat' is the same thing as 'I eat what I see'!\"{{Hatter}}\n\n"
                "\"You might just as well say,\" added the March Hare, \"that 'I like what I get' is the same thing as 'I get what I like'!\"{{March Hare}}"
            ),
        },
        {
            "id": "untagged_hemingway_dialogue",
            "title": "4. Untagged Novelistic Dialogue (12 Quoted Turns, Zero 'said X' Speaker Tags)",
            "characters": ["Vera", "Dorian", "Kessler"],
            "passage": (
                "Three people waited in the shuttered boathouse after the Antwerp diamond vault failed: Vera, the quiet safecracker "
                "nursing a burnt wrist from the thermal lance; Dorian, the harbor pilot still wearing oilskins soaked with diesel; "
                "and Kessler, the corrupt customs auditor clutching his leather ledger.\n\n"
                "\"The diesel pump on the launch is flooded again, so nobody leaves before high tide.\"{{Dorian}}\n"
                "\"My wrist took the worst of that magnesium flare when the inner lock gave way.\"{{Vera}}\n"
                "\"Keep your voice down; my manifest stamp is on every crate in Pier Four.\"{{Kessler}}\n"
                "\"You stamped twelve crates at dusk, yet the vault held thirteen canisters.\"{{Vera}}\n"
                "\"One canister stayed under the bilge floorboards of my boat.\"{{Dorian}}\n"
                "\"If the port brigade inspects the customs register at dawn, they hang the auditor first.\"{{Kessler}}\n"
                "\"Then burn your register in the stove and hand over the customs key.\"{{Vera}}\n"
                "\"No key opens the outer sea-gate while the tide is below six feet on the bar.\"{{Dorian}}\n"
                "\"Check the blister on this palm before asking who cut through three inches of Krupp steel.\"{{Vera}}\n"
                "\"Fine, I will alter the tonnage column in the ledger if the pilot steers us past Flushing.\"{{Kessler}}\n"
                "\"Once the swell lifts the keel off the gravel, two knots of ebb tide carry us clear without engines.\"{{Dorian}}\n"
                "\"Good—wrap the canisters in dry canvas before the steel hinges rust.\"{{Vera}}"
            ),
        },
        {
            "id": "russian_novel_aliases",
            "title": "5. Shifting Titles, Kinship & Epithets (Raw Unannotated Prose + Alias Specs)",
            "characters": [
                "Nikolai | Count Rostov, the colonel, the prisoner, her brother",
                "Sofia | the pianist, the countess, his sister, the musician",
                "Petrov | the magistrate, the prosecutor, the investigator, the official",
            ],
            "passage": (
                "Snow drifted against the barred casement while Nikolai paced the narrow cell in faded cavalry boots, "
                "Sofia tuned the upright conservatory piano in the parlor across the river, and Petrov arranged stamped dossiers "
                "across the green baize tribunal desk.\n\n"
                "At nine o'clock the magistrate summoned the turnkey and demanded every letter mailed from the garrison since autumn. "
                "Meanwhile the pianist played the Chopin nocturne twice from memory before hiding a folded railway timetable inside the "
                "velvet metronome case for her brother. Upstairs in the fortress, Count Rostov refused to sign the confession even when "
                "the prosecutor threatened to impound the family estate.\n\n"
                "Before dusk the countess walked past the sentries carrying a basket of black bread; his sister knew the investigator "
                "would search the lining, so the musician left only clean sheet music on top. Inside the guardroom the colonel recognized "
                "the watermark at a glance, while the official squinted suspiciously at the treble clef margins and ordered the prisoner "
                "returned to the north tower."
            ),
        },
        {
            "id": "swapped_pronoun_counterfactual",
            "title": "6. Role-Swapped Counterfactual Twin of #2 (Elena = Cipher, Nora = Surgeon, Clara = Radio!)",
            "characters": ["Clara", "Elena", "Nora"],
            "passage": (
                "Three women worked through the gale inside the island station: Elena curated the admiralty cipher "
                "vault in the cellar, Nora ran the surgical infirmary by the courtyard, and Clara tended the rooftop "
                "wireless telegraph.\n\n"
                "Down among the wax-sealed codebooks, the November ledger lay torn open; holding a magnifying glass "
                "over the cipher columns, she{{Elena}} spotted three transposed digits before locking the iron drawer "
                "behind the desk where she{{Elena}} kept the fleet keys. Across the flagstones, a sailor's shrapnel "
                "wound soaked through the tourniquet; rinsing sterile forceps in carbolic acid, she{{Nora}} clamped "
                "the vessel cleanly and recorded the chloroform dose on the fever chart that she{{Nora}} pinned above "
                "the cot. High under the copper aerial, static crackled across the Morse headphones; tuning the "
                "vacuum-tube condenser against the squall, she{{Clara}} logged a faint SOS bearing and tapped a steady "
                "acknowledgment on the brass key that she{{Clara}} kept bolted to the bench.\n\n"
                "At midnight the harbor bell tolled twice. Unrolling the decrypted admiralty dispatch beside the "
                "almanac, she{{Elena}} matched the callsign to a minesweeper while verifying the coastal grid "
                "table that she{{Elena}} had indexed in autumn, then folded the cipher strip so she{{Elena}} could "
                "seal it in oiled silk. Inside the ward, two frostbitten oarsmen shivered by the stove; warming glass "
                "syringes of camphor oil, she{{Nora}} dressed their blistered palms, checked the suture tray before "
                "she{{Nora}} dimmed the surgical lamp, and wrapped fresh wool blankets where she{{Nora}} had cleared "
                "dry cots. Up in the radio shack, sleet coated the lead-in insulator; switching the transmitter to the "
                "emergency battery bank, she{{Clara}} relayed the reef coordinates to the lifeboat cutter, recalibrated "
                "the wavelength dial until she{{Clara}} heard the coxswain's reply, and grounded the antenna switch "
                "before she{{Clara}} descended the ladder."
            ),
        },
    ]


if __name__ == "__main__":
    bat = build_28_concept_space_battery()
    tot = sum(len(s["items"]) for s in bat)
    print(f"Built {len(bat)} concept spaces ({tot} total prompts):")
    for idx, s in enumerate(bat, 1):
        print(f"  {idx:2d}. {s['id']:28s} | {s['realm']:28s} | {s['task_type']:20s} | N={len(s['items']):3d}")
