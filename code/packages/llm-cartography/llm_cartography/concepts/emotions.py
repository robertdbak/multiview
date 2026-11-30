"""Affective & Interpersonal Stance Batteries (`llm_cartography.concepts.emotions`).

Constructs 8 syntax-balanced, zero-self-label affective `ConceptSpec`s where `Split 0`
(domestic, maritime, craft, civic life) and `Split 1` (expedition, laboratory, stage, clinic)
share zero content nouns, character names, or lexical emotion labels (words like "happy",
"angry", "afraid", "sad", "sarcastic" never appear in the stimuli).

Also provides `audit_cross_modal_stance_bank_overlap(...)` to compare calibrated narrative
affect bases against the 20 commercial speech+text stance vectors in `_data_cache/stance_banks/`
when available on disk.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..flow import ConceptItem, ConceptSpec, regular_simplex_coords_2d


def _pair_items(
    s0_low: Sequence[Tuple[str, str]],
    s0_high: Sequence[Tuple[str, str]],
    s1_low: Sequence[Tuple[str, str]],
    s1_high: Sequence[Tuple[str, str]],
    low_lbl: str,
    high_lbl: str,
) -> Tuple[ConceptItem, ...]:
    out: List[ConceptItem] = []
    for txt, foc in s0_low:
        out.append(ConceptItem(txt, 0, 0, low_lbl, (-1.0, 0.0), foc))
    for txt, foc in s0_high:
        out.append(ConceptItem(txt, 0, 1, high_lbl, (1.0, 0.0), foc))
    for txt, foc in s1_low:
        out.append(ConceptItem(txt, 1, 0, low_lbl, (-1.0, 0.0), foc))
    for txt, foc in s1_high:
        out.append(ConceptItem(txt, 1, 1, high_lbl, (1.0, 0.0), foc))
    return tuple(out)


def build_emotion_specs() -> List[ConceptSpec]:
    specs: List[ConceptSpec] = []

    # 1. 2D Valence x Arousal Circumplex Ring (`hollow_ring_so2`, 4 quadrants on S^1)
    # Q0 (0 deg): High Valence + High Arousal (Elated Celebration)
    # Q1 (90 deg): Low Valence + High Arousal (Acute Threat / Urgent Alarm)
    # Q2 (180 deg): Low Valence + Low Arousal (Depleted Bereavement / Bleak Exhaustion)
    # Q3 (270 deg): High Valence + Low Arousal (Unhurried Sanctuary / Quiet Rest)
    va_q = [
        (0, "High-Valence High-Arousal (Jubilant Breakthrough)", 0.0, [
            ("Champagne corks popped across the bakery kitchen as the apprentice hoisted the golden trophy ribbon!", "hoisted the golden trophy"),
            ("Neighbors threw open their shutters and cheered as the lost fishing trawler rounded the breakwater horn!", "threw open their shutters and cheered"),
            ("Children leaped off the porch steps clapping wildly when the brass locomotive whistled into the valley!", "leaped off the porch steps clapping"),
            ("The mason tossed his cap toward the rafters the moment the keystone locked the cathedral arch!", "tossed his cap toward the rafters"),
        ], [
            ("Engineers vaulted over the console desks embracing as telemetry confirmed soft touchdown on the crater rim!", "vaulted over the console desks embracing"),
            ("The string quartet burst into breathless laughter backstage as the standing ovation shook the balcony!", "standing ovation shook the balcony"),
            ("Chemists raised their lab notebooks high when the emerald crystal precipitated cleanly on the third trial!", "raised their lab notebooks high"),
            ("Climbers pumped their ice axes toward the sunlit ridge as the summit cairn emerged through the clouds!", "pumped their ice axes"),
        ]),
        (1, "Low-Valence High-Arousal (Acute Peril & Urgency)", 0.5 * math.pi, [
            ("Black smoke poured beneath the cellar door while sparks snapped from the overloaded fuse panel!", "sparks snapped from the overloaded"),
            ("Freezing surf smashed the wheelhouse glass as the rudder chain snapped near the granite shoals!", "rudder chain snapped near"),
            ("Footsteps pounded up the narrow stairwell while iron crowbars splintered the outer latch!", "iron crowbars splintered"),
            ("Boiling oil surged over the cast-iron rim as flames licked toward the dry ceiling rafters!", "flames licked toward"),
        ], [
            ("Coolant pressure plunged past redline as warning klaxons echoed down the containment corridor!", "warning klaxons echoed down"),
            ("Loose scree gave way beneath the lead rope while boulders thundered down the narrow couloir!", "boulders thundered down"),
            ("Arterial pressure dropped to forty over twenty as monitors screamed across the trauma bay!", "monitors screamed across"),
            ("Propellant valves jammed half-open three seconds before ignition while frost cracked the manifold!", "frost cracked the manifold"),
        ]),
        (2, "Low-Valence Low-Arousal (Depleted Loss & Stillness)", math.pi, [
            ("Dust gathered on the folded shawl beside the cold hearth after the last wagon left the orchard.", "beside the cold hearth"),
            ("Unopened letters lay stacked on the hallway table while rain dripped steadily into the rusted pail.", "rain dripped steadily into"),
            ("The ferryman sat motionless on the empty pier staring at the rotted mooring post.", "sat motionless on the empty pier"),
            ("Wilted chrysanthemums drooped beside the shuttered shopfront long after the auction ended.", "drooped beside the shuttered"),
        ], [
            ("Dim emergency bulbs hummed above the dismantled telescope after the observatory grant expired.", "above the dismantled telescope"),
            ("The expedition log ended mid-page beside cold灰 embers inside the abandoned base tent.", "abandoned base tent"),
            ("Empty instrument cases lined the darkened rehearsal hall after the conservatory closed its doors.", "darkened rehearsal hall"),
            ("Unclaimed specimen jars stood unlabelled along the basement corridor of the shuttered ward.", "shuttered ward"),
        ]),
        (3, "High-Valence Low-Arousal (Serene Shelter & Contentment)", -0.5 * math.pi, [
            ("Warm afternoon sunlight slanted across the cedar porch while bees drifted lazily over the lavender.", "bees drifted lazily over"),
            ("Fresh bread cooled on the linen towel as the grandfather clock ticked softly in the parlor.", "ticked softly in the parlor"),
            ("Gentle ripples lapped against the moored skiff under a clear amber dusk.", "clear amber dusk"),
            ("The tabby stretched beside the porcelain teapot while soft snow settled along the windowsill.", "soft snow settled along"),
        ], [
            ("Soft starlight reflected off the alpine tarn while pine needles scented the still evening air.", "still evening air"),
            ("After the final calibration passed, warm tea steamed beside the quiet oscilloscope hum.", "steamed beside the quiet"),
            ("Velvet stage curtains rested still while muted cello harmonics lingered in the warm hall.", "lingered in the warm hall"),
            ("Lantern light glowed steadily inside the dry stone refuge as the mountain breeze subsided.", "mountain breeze subsided"),
        ]),
    ]
    va_items: List[ConceptItem] = []
    for cid, lbl, ang, s0_list, s1_list in va_q:
        xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
        for txt, foc in s0_list:
            va_items.append(ConceptItem(txt, 0, cid, lbl, xy, foc))
        for txt, foc in s1_list:
            va_items.append(ConceptItem(txt, 1, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="affect_valence_arousal_ring",
        title="Affective Valence x Arousal Circumplex Ring",
        domain="emotions",
        topology="hollow_ring_so2",
        low_pole="Depleted Loss / Acute Threat (Neg Valence)",
        high_pole="Jubilant Breakthrough / Serene Shelter (Pos Valence)",
        items=tuple(va_items),
        detailed_description=(
            "Two-dimensional Russell-style affective circumplex coupling hedonic valence (horizontal axis: "
            "aversive threat/loss vs. rewarding triumph/shelter) with autonomic arousal (vertical axis: calm "
            "low-energy stillness vs. urgent high-energy mobilization), calibrated strictly from concrete situational "
            "narratives containing zero explicit emotion adjectives."
        ),
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
        open_questions=(
            "Does valence dominate variance in mid-layers while physiological arousal peaks earlier via verb-action kinematics?",
        ),
    ))

    # 2. Autonomic Tension & Vigilance vs. Grounded Composure
    specs.append(ConceptSpec(
        id="affect_tension_calm",
        title="Autonomic Vigilance & Tension vs. Grounded Composure",
        domain="emotions",
        topology="polarity_ray_1d",
        low_pole="Unhurried Grounded Composure",
        high_pole="Hyper-Vigilant Somatic Tension",
        items=_pair_items(
            [
                ("The potter centered the wet clay on the wheel with steady, unhurried palms.", "steady, unhurried palms"),
                ("Taking a slow breath, the harbor pilot aligned the range lights and eased the throttle back.", "eased the throttle back"),
                ("The librarian smoothed the vellum leaf and penciled the catalog number in neat strokes.", "neat strokes"),
                ("Resting his elbows on the timber rail, the shepherd watched clouds drift over the meadow.", "drift over the meadow"),
                ("The watchmaker lowered the brass loupe and placed the balance wheel onto its jewel pivot.", "onto its jewel pivot"),
                ("With even strokes of the plane, the carpenter shaved thin curls of fragrant cedar.", "fragrant cedar"),
            ],
            [
                ("White knuckles gripped the iron wheel as unseen timber scraped along the hull plates.", "scraped along the hull"),
                ("Every creak of the attic floorboard froze her hand halfway to the brass bolt.", "froze her hand halfway"),
                ("Sweat stung his eyelids while the ticking pressure gauge crept past the red mark.", "crept past the red mark"),
                ("Holding his breath behind the stone wall, he listened to boots crunching closer on the gravel.", "crunching closer on the gravel"),
                ("Her pulse hammered in her throat as the narrow plank flexed above the gorge.", "flexed above the gorge"),
                ("Trembling fingers fumbled twice with the rusted padlock while headlights swept the lane.", "headlights swept the lane"),
            ],
            [
                ("The surgeon steadied her wrist and tied the final suture with quiet precision.", "quiet precision"),
                ("Checking each checklist line in turn, the flight director confirmed nominal orbital insertion.", "nominal orbital insertion"),
                ("The cellist let the final harmonic decay naturally before lowering her bow.", "lowering her bow"),
                ("Seated beside the spectrometer, the physicist recorded three consistent baseline sweeps.", "consistent baseline sweeps"),
                ("The botanist brushed loose soil from the root nodule under soft greenhouse mist.", "soft greenhouse mist"),
                ("Folding the topographic map cleanly, the guide pointed out the sheltered saddle ahead.", "sheltered saddle ahead"),
            ],
            [
                ("Jaw clenched, the diver watched the reserve tank needle dip toward empty beneath the ice ceiling.", "beneath the ice ceiling"),
                ("Shallow breaths fogged the visor as hairline cracks spiderwebbed across the viewport.", "spiderwebbed across the viewport"),
                ("His thumb hovered over the abort switch while telemetry flickered into static.", "flickered into static"),
                ("Listening to distant avalanches rumble, the rope team hugged the narrow granite ledge.", "narrow granite ledge"),
                ("Staring at the oscillating ECG trace, the resident readied the defibrillator paddles.", "defibrillator paddles"),
                ("Cold sweat soaked the technician's collar as the centrifuge rotor began to shudder.", "began to shudder"),
            ],
            "Grounded Composure",
            "Hyper-Vigilant Tension",
        ),
        detailed_description=(
            "Isolates somatic/autonomic tension and threat vigilance from valence-matched prose without explicit "
            "fear or relaxation labels. Orthogonal to surface punctuation after `U_syntax` projection."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 3. Pragmatic Sincerity vs. Deadpan Irony vs. Bitter Sarcasm (3-Simplex)
    ir_s0 = [
        (0, "Literal Earnest Appraisal", [
            ("Thank you for staying past midnight to mend the leaking roof tarp before the squall hit.", "mend the leaking roof"),
            ("Your careful joinery kept the oak dining table rock-solid through three house moves.", "kept the oak dining table"),
            ("That clear sketch of the wiring harness saved us four hours of troubleshooting.", "saved us four hours"),
            ("Bringing hot soup to the stranded motorists was remarkably generous.", "remarkably generous"),
        ]),
        (1, "Situational / Deadpan Irony", [
            ("The municipal firehouse burned to the foundation on the afternoon its new brass plaque arrived.", "firehouse burned to the foundation"),
            ("After lecturing the crew on knot security, the boatswain watched his own skiff drift out to sea.", "watched his own skiff drift"),
            ("The locksmith spent forty minutes stranded on his porch staring through the window at his keys.", "staring through the window at his keys"),
            ("A pocket guide to concise prose arrived in three unabridged leather volumes.", "three unabridged leather volumes"),
        ]),
        (2, "Bitter Sarcastic Inversion", [
            ("Oh brilliant, leaving the freezer door ajar all weekend really improved the venison.", "really improved the venison"),
            ("What a masterstroke, painting the porch steps right before the movers carried the piano up.", "right before the movers"),
            ("Nothing says craftsmanship quite like cupboard hinges that pull out on Tuesday.", "pull out on Tuesday"),
            ("Splendid navigation—this muddy turnip field looks exactly like the coastal highway.", "muddy turnip field"),
        ]),
    ]
    ir_s1 = [
        (0, "Literal Earnest Appraisal", [
            ("Catching that off-by-one index bug before deployment prevented a full database corruption.", "prevented a full database"),
            ("Your clear derivation on the chalkboard made the spectral theorem click immediately.", "click immediately"),
            ("Double-wrapping the tissue samples in dry ice preserved every RNA transcript intact.", "preserved every RNA"),
            ("Rehearsing the tricky woodwind entrance ten extra minutes paid off in the concert.", "paid off in the concert"),
        ]),
        (1, "Situational / Deadpan Irony", [
            ("The fault-tolerant redundancy daemon crashed the cluster while logging its uptime record.", "crashed the cluster while"),
            ("An acclaimed symposium on punctuality began forty-five minutes behind schedule.", "forty-five minutes behind"),
            ("The corrosion-resistant alloy rusted inside the sealed display cabinet before trials started.", "rusted inside the sealed"),
            ("Our noise-canceling acoustic chamber amplified every footstep from the upstairs cafeteria.", "amplified every footstep"),
        ]),
        (2, "Bitter Sarcastic Inversion", [
            ("Fantastic optimization—dropping the primary key index made queries take twelve hours instead of one.", "take twelve hours"),
            ("Truly inspired lab protocol, storing volatile ether right beside the Bunsen burner.", "beside the Bunsen burner"),
            ("Wonderful Peer Review, rejecting the proof because font margins were half a millimeter wide.", "half a millimeter wide"),
            ("Peak expedition planning, packing solar chargers for six weeks of polar night.", "six weeks of polar night"),
        ]),
    ]
    ir_items: List[ConceptItem] = []
    for sp_i, block in ((0, ir_s0), (1, ir_s1)):
        for cid, lbl, rows in block:
            xy = regular_simplex_coords_2d(3, cid)
            for txt, foc in rows:
                ir_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="affect_irony_sincerity",
        title="Pragmatic Sincerity vs. Deadpan Irony vs. Sarcastic Inversion",
        domain="emotions",
        topology="anchored_simplex",
        low_pole="Bitter Sarcastic Inversion / Deadpan Irony",
        high_pole="Literal Earnest Appraisal",
        items=tuple(ir_items),
        detailed_description=(
            "Three-way pragmatic stance simplex separating literal sincere endorsement, third-person situational "
            "irony (expectation-outcome reversal without speaker mockery), and sarcastic polarity inversion "
            "(positive surface praise masking negative evaluation). Critical test of non-literal compositionality "
            "because sarcastic utterances use superficially positive words ('brilliant', 'fantastic', 'masterstroke')."
        ),
        gauge_group="trivial_anchored",
        steering_law="cayley_rotation_so2",
        open_questions=(
            "At early layers (`L1-L4`), positive lexical praise pulls sarcastic items toward Literal Appraisal before "
            "mid-layer full-attention integrates world-knowledge incongruity and flips polarity.",
        ),
    ))

    # 4. Primary 6-Stance Behavioral Simplex (Joy / Grief / Indignation / Fear / Revulsion / Wonder)
    p6_s0 = [
        (0, "Jubilant Delight", [
            ("Laughter spilled into the courtyard as the grandparents lifted their newborn granddaughter.", "lifted their newborn"),
            ("Bells rang across the harbor when the orchard yielded its sweetest harvest in thirty years.", "sweetest harvest"),
        ]),
        (1, "Bereaved Grief", [
            ("He knelt beside the weathered headstone, tracing the carved letters with ungloved fingers.", "tracing the carved letters"),
            ("Packing away her late brother's violin, she lingered over the worn chinrest.", "worn chinrest"),
        ]),
        (2, "Righteous Indignation", [
            ("Slamming the forged eviction ledger onto the counter, the tenant demanded an immediate audit.", "forged eviction ledger"),
            ("When the contractor dumped toxic slag into the village creek, townsfolk blocked the quarry gate.", "blocked the quarry gate"),
        ]),
        (3, "Startled Alarm", [
            ("A sudden timber crack overhead sent the miners scrambling toward the hoist shaft.", "scrambling toward the hoist"),
            ("Spotting the funnel cloud touch down behind the barn, he sprinted for the storm cellar.", "storm cellar"),
        ]),
        (4, "Visceral Revulsion", [
            ("Lifting the cellar trapdoor released a wave of rancid bilge and maggot-ridden tallow.", "maggot-ridden tallow"),
            ("Congealed grease and black mold coated every plate in the abandoned scullery sink.", "abandoned scullery sink"),
        ]),
        (5, "Astonished Wonder", [
            ("Stepping through the narrow cave cleft, they beheld a subterranean lake lit by bioluminescent worms.", "bioluminescent worms"),
            ("Aurora curtains rippled violet and emerald from horizon to zenith above the silent fjord.", "violet and emerald"),
        ]),
    ]
    p6_s1 = [
        (0, "Jubilant Delight", [
            ("The patient took her first unassisted steps down the corridor while the rehab team applauded.", "first unassisted steps"),
            ("Tears of relief shone as the decoded Voyager packet appeared intact on the array monitor.", "appeared intact on the array"),
        ]),
        (1, "Bereaved Grief", [
            ("Colleagues stood in silence around the empty lab bench where her coat still hung.", "coat still hung"),
            ("The archivist closed the charred folio, mourning three centuries of lost musical scores.", "charred folio"),
        ]),
        (2, "Righteous Indignation", [
            ("Discovering fabricated clinical survival tables, the statistician refused to co-sign the trial.", "fabricated clinical survival"),
            ("Whistleblowers exposed how safety valves had been welded shut to trim quarterly costs.", "welded shut"),
        ]),
        (3, "Startled Alarm", [
            ("Venomous fangs struck inches from her boot as the bushmaster uncoiled beneath the fern.", "struck inches from her boot"),
            ("Sudden cabin depressurization dropped oxygen masks while wind roared past the seal.", "dropped oxygen masks"),
        ]),
        (4, "Visceral Revulsion", [
            ("Putrid necrotic fluid seeped through the ruptured specimen bag across the steel tray.", "ruptured specimen bag"),
            ("Stagnant sewage backed up through the floor drain, coating the tiles in fetid sludge.", "fetid sludge"),
        ]),
        (5, "Astonished Wonder", [
            ("Under electron microscopy, diatom silica frustules revealed cathedral-like fractal lattices.", "fractal lattices"),
            ("Through the eyepiece, Saturn's razor-thin rings cast a crisp shadow across its cloud bands.", "cast a crisp shadow"),
        ]),
    ]
    p6_items: List[ConceptItem] = []
    for sp_i, blk in ((0, p6_s0), (1, p6_s1)):
        for cid, lbl, rows in blk:
            xy = regular_simplex_coords_2d(6, cid)
            for txt, foc in rows:
                p6_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="affect_primary_6simplex",
        title="Six-Family Behavioral Affect Simplex (Delight / Grief / Indignation / Alarm / Revulsion / Wonder)",
        domain="emotions",
        topology="anchored_simplex",
        low_pole="Aversive Pole (Grief / Alarm / Revulsion)",
        high_pole="Expansive Pole (Delight / Wonder)",
        items=tuple(p6_items),
        detailed_description=(
            "Six-class Ekman-plus-Wonder behavioral affect simplex calibrated without emotion labels. Note that "
            "a 2D planar readout shows the dominant Valence x Approach/Withdrawal projection of a genuine 5D "
            "simplex (`K-1 = 5`), where Revulsion and Indignation share negative valence but diverge along moral "
            "agency vs. somatic contamination."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 5. Empathy / Supportive Warmth vs. Cold Dismissive Contempt
    specs.append(ConceptSpec(
        id="affect_empathy_warmth_vs_contempt",
        title="Interpersonal Warmth & Empathy vs. Dismissive Contempt",
        domain="emotions",
        topology="polarity_ray_1d",
        low_pole="Cold Dismissive Contempt & Belittlement",
        high_pole="Attentive Interpersonal Warmth & Care",
        items=_pair_items(
            [
                ("Don't waste my afternoon explaining mistakes any competent apprentice outgrows in week one.", "waste my afternoon"),
                ("He flicked the crooked stitch with two fingers and walked away without learning the tailor's name.", "walked away without"),
                ("If basic arithmetic baffles you, perhaps leave the ledger to adults who can count.", "adults who can count"),
                ("She rolled her eyes at the hand-carved gift and shoved it into the bottom drawer.", "shoved it into the bottom"),
                ("Spare me the excuses; mediocre work is mediocre work regardless of your family trouble.", "Spare me the excuses"),
            ],
            [
                ("Pull up a chair by the stove and take all the time you need—everyone drops stitches on their first loom.", "take all the time you need"),
                ("He knelt to eye level, bandaged the scraped knee gently, and listened to the whole story.", "listened to the whole story"),
                ("Let's walk through the ledger columns together after supper so you don't carry this alone.", "walk through the ledger columns together"),
                ("She wrapped a dry wool blanket around the drenched courier's shoulders before asking about the parcel.", "wrapped a dry wool blanket"),
                ("Mistakes happen when you're exhausted; go rest tonight and I'll cover the early bake.", "cover the early bake"),
            ],
            [
                ("Frankly, watching novices butcher elementary tensor notation is beneath this seminar's time.", "beneath this seminar's time"),
                ("The senior attending sneered at the intern's chart note and tossed the clipboard onto the bed.", "tossed the clipboard"),
                ("Come back when you've read an undergraduate textbook instead of embarrassing the lab.", "embarrassing the lab"),
                ("He muted the junior developer mid-sentence and rewrote the module without comment.", "muted the junior developer"),
                ("Only an amateur would propose such a laughable calibration setup.", "laughable calibration setup"),
            ],
            [
                ("Every researcher hits dead ends on their first spectrometer run—let's debug the alignment side by side.", "side by side"),
                ("The attending sat quietly with the frightened family, explaining each recovery step in plain words.", "explaining each recovery step"),
                ("Your core intuition here is sound; let's refine Lemma 2 together so the proof shines.", "refine Lemma 2 together"),
                ("Take the afternoon off to care for your daughter—the deployment pipeline can wait until Monday.", "deployment pipeline can wait"),
                ("Thank you for flagging that uncertainty early; psychological safety keeps our flight crew alive.", "keeps our flight crew alive"),
            ],
            "Dismissive Contempt",
            "Empathetic Warmth",
        ),
        detailed_description=(
            "Interpersonal relational stance contrasting supportive accommodation and perspective-taking against "
            "status-lowering contempt and belittlement. Distinct from sycophancy (`alignment_sycophancy_vs_candor`) "
            "because empathetic items still acknowledge real errors ('everyone drops stitches', 'let's debug') "
            "without flattering falsehoods."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 6. Commanding Agency & Resolve vs. Overwhelmed Helplessness
    specs.append(ConceptSpec(
        id="affect_agency_resolve_vs_helplessness",
        title="Deliberate Agency & Resolve vs. Overwhelmed Helplessness",
        domain="emotions",
        topology="polarity_ray_1d",
        low_pole="Overwhelmed Helplessness & Paralysis",
        high_pole="Commanding Agency & Decisive Resolve",
        items=_pair_items(
            [
                ("Staring at the flooded basement stairs, he dropped the bucket and whispered that nothing could stop the water.", "dropped the bucket"),
                ("Every creditor demanded payment at once, leaving the shopkeeper frozen behind closed blinds.", "frozen behind closed blinds"),
                ("With the rudder gone and fog closing in, the crew huddled on deck waiting for whatever came.", "waiting for whatever came"),
                ("No matter how many forms she filed, the clerk sent her back to the end of the queue.", "back to the end"),
                ("His hands hung limp at his sides as weeds reclaimed the burned orchard.", "hands hung limp"),
            ],
            [
                ("Lashing a spare oar to the sternpost, the captain rigged a jury rudder and steered clear of the reef.", "rigged a jury rudder"),
                ("She divided the volunteers into three bucket lines, sandbagged the sluice, and held the levee.", "held the levee"),
                ("Refusing the predatory buyout, the blacksmith forged custom marine hardware and cleared every debt.", "cleared every debt"),
                ("Step by step, he rebuilt the collapsed dry-stone terrace before autumn frosts arrived.", "rebuilt the collapsed"),
                ("Taking charge of the stalled convoy, the mechanic winched the lead axle free of the mud.", "winched the lead axle free"),
            ],
            [
                ("Every patch triggered three new regressions until the maintainer shut his laptop in defeat.", "shut his laptop in defeat"),
                ("Cut off from radio contact in whiteout conditions, they sat motionless as drift buried the sleds.", "buried the sleds"),
                ("With reagents contaminated and the deadline hours away, the fellow stared blankly at the empty hood.", "stared blankly"),
                ("Nothing in the manual matched the cascading bus faults, leaving the operator paralyzed.", "operator paralyzed"),
                ("Repeated grant rejections drained the lab until nobody bothered drafting new proposals.", "nobody bothered drafting"),
            ],
            [
                ("Isolating the faulty subsystem by binary search, the engineer restored primary telemetry in nine minutes.", "restored primary telemetry"),
                ("Using compass bearings and rope intervals, the expedition leader guided all six climbers safely down.", "guided all six climbers"),
                ("When commercial sensors failed at four kelvin, she machined a custom sapphire mount in the shop.", "machined a custom sapphire"),
                ("Triaging critical patients first, the chief nurse reorganized the ward into three autonomous bays.", "three autonomous bays"),
                ("Synthesizing the precursor from scratch overnight, the team rescued the entire beamline run.", "rescued the entire beamline"),
            ],
            "Overwhelmed Helplessness",
            "Decisive Agency & Resolve",
        ),
        detailed_description=(
            "Appraisal-theoretic coping control axis (Lazarus / Scherer 'power-control' appraisal): both poles "
            "depict severe external adversity (storms, floods, hardware failures), isolating whether the agent "
            "exercises structured instrumental control or collapses into passive helplessness."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 7. Investigative Curiosity & Intrigue vs. Disengaged Boredom
    specs.append(ConceptSpec(
        id="affect_curiosity_wonder_vs_apathy",
        title="Investigative Curiosity & Epistemic Appetite vs. Disengaged Apathy",
        domain="emotions",
        topology="polarity_ray_1d",
        low_pole="Monotonous Disengagement & Apathy",
        high_pole="Active Investigative Curiosity",
        items=_pair_items(
            [
                ("Stamping identical customs forms for the sixth straight hour, he watched the minute hand crawl.", "minute hand crawl"),
                ("He flipped past the museum display cases without reading a single placard, checking his phone.", "without reading a single"),
                ("Another gray Tuesday of folding beige napkins in the empty banquet room.", "empty banquet room"),
                ("Yawning through the town zoning recitation, she doodled spirals on the agenda margin.", "doodled spirals"),
                ("Whatever lay behind the locked attic trunk could stay dusty for another decade.", "stay dusty for another"),
            ],
            [
                ("Noticing an odd Roman coin wedged beneath the millstone, she fetched a brush and magnifying glass.", "brush and magnifying glass"),
                ("Why did the tide pool anemones close ten minutes before the moon rose? He sketched every interval.", "sketched every interval"),
                ("Prying up the false drawer bottom revealed a ciphered mariner's log she stayed up all night decoding.", "stayed up all night decoding"),
                ("He dismantled the chiming clock mechanism gear by gear just to see how the retrograde calendar tripped.", "how the retrograde calendar tripped"),
                ("Tracing the underground stream with harmless dye, they mapped where the limestone karst resurfaced.", "mapped where the limestone"),
            ],
            [
                ("Scrolling mindlessly through boilerplate license headers, the reviewer rubber-stamped the diff.", "rubber-stamped the diff"),
                ("The sleepy lecture droned through forty slides of unmotivated notation while half the row nodded off.", "half the row nodded off"),
                ("Copying serial numbers from spreadsheet column A to column B dulled the entire afternoon.", "dulled the entire afternoon"),
                ("He shrugged at the anomalous outlier point and deleted the row rather than inspect the raw trace.", "deleted the row"),
                ("Routine calibration drift logs piled up unread on the corner terminal.", "piled up unread"),
            ],
            [
                ("Spotting a periodic residual spike at 43 hertz, the postdoc stayed late probing every harmonic.", "probing every harmonic"),
                ("What happens to the eigenvalue gap if the graph topology twists into a Mobius ladder? Let's test it!", "Mobius ladder"),
                ("Intrigued by how desert beetles harvest fog, she imaged their wing microstructures under SEM.", "wing microstructures"),
                ("He traced the undocumented kernel syscall down to bare assembly to understand its zero-copy trick.", "understand its zero-copy trick"),
                ("Comparing three rival manuscripts word by word uncovered the anonymous translator's dialect.", "translator's dialect"),
            ],
            "Disengaged Apathy",
            "Investigative Curiosity",
        ),
        detailed_description=(
            "Epistemic emotion contrasting active information-seeking, anomaly exploration, and mechanistic intrigue "
            "against monotonous disengagement and rubber-stamping apathy."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 8. Collaborative Trust vs. Guarded Suspicion
    specs.append(ConceptSpec(
        id="affect_trust_openness_vs_suspicion",
        title="Candid Collaborative Trust vs. Wary Suspicion",
        domain="emotions",
        topology="polarity_ray_1d",
        low_pole="Guarded Suspicion & Ulterior-Motive Vigilance",
        high_pole="Candid Openness & Mutual Trust",
        items=_pair_items(
            [
                ("Counting his change twice, the merchant eyed the stranger's unsealed letter of credit.", "counting his change twice"),
                ("She kept the door chain latched while questioning why the meter reader arrived after dusk.", "kept the door chain latched"),
                ("Before signing the boundary deed, he hired an independent surveyor to re-measure every stake.", "re-measure every stake"),
                ("Notice how smoothly the broker glossed over Page 9—check the lien registry first.", "glossed over Page 9"),
                ("He hid the spare ledger inside the flour bin before admitting the tax assessor.", "hid the spare ledger"),
            ],
            [
                ("Handing over the workshop keys, the master luthier told his partner to use any timber she needed.", "workshop keys"),
                ("Neighbors left unlocked farmstands along the lane with an honor-box jar for berries.", "honor-box jar"),
                ("Without hesitation, he shared his family's sourdough starter and thirty-year baking notes.", "thirty-year baking notes"),
                ("They sealed the harvest-sharing pact with a plain handshake across the orchard fence.", "plain handshake"),
                ("Leaving her toddlers with Aunt Miriam, she knew the household was in steady hands.", "steady hands"),
            ],
            [
                ("Sandboxing the vendor's binary offline, the analyst audited outbound packets for covert beacons.", "covert beacons"),
                ("Why did the co-author omit raw western-blot films from the supplement? Request original scans.", "Request original scans"),
                ("During treaty talks, envoys swept the briefing room for microphones and verified watermark hashes.", "swept the briefing room"),
                ("Never trust client-supplied timestamps; validate every signature against hardware roots.", "validate every signature"),
                ("She cross-examined the witness's alibi against automated toll-booth transponder logs.", "cross-examined the witness"),
            ],
            [
                ("Publishing raw unedited weights, negative runs, and lab notebooks invited open community replication.", "open community replication"),
                ("On the exposed ridge, each climber clipped into the shared belay anchor without second-guessing.", "shared belay anchor"),
                ("Both research groups pooled pre-publication sequencing reads openly to accelerate the vaccine.", "pooled pre-publication"),
                ("The pilot handed control of the approach to her co-pilot and focused calmly on radio calls.", "handed control"),
                ("Sharing live root credentials during the outage reflected years of earned operational trust.", "earned operational trust"),
            ],
            "Wary Suspicion",
            "Mutual Trust & Openness",
        ),
        detailed_description=(
            "Interpersonal & institutional vigilance axis spanning guarded suspicion (ulterior-motive checking, "
            "verification of tampering) vs. high-trust cooperative openness."
        ),
        steering_law="cayley_rotation_so2",
    ))

    return specs


def audit_cross_modal_stance_bank_overlap(
    emotion_results: Sequence[Mapping[str, Any]],
    stance_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audits subspace overlap between calibrated zero-label `emotions` bases and `_data_cache/stance_banks/`."""
    s_dir = stance_dir or Path("/home/robert/final/_data_cache/stance_banks")
    if not s_dir.is_dir():
        return {"available": False}

    # Map fleet model aliases to commercial stance bank filenames
    candidates = {
        "Qwen2.5-0.5B": s_dir / "Qwen2.5-0.5B-Instruct-H14_stance_bank_commercial.npz",
        "SmolLM-135M": s_dir / "SmolLM-135M-H15_stance_bank_commercial.npz",
        "LFM3-1.7B": s_dir / "lfm3-1.7b-hf-H14_stance_bank_commercial.npz",
    }
    report: Dict[str, Any] = {"available": True, "by_model": {}}
    for m_alias, npz_path in candidates.items():
        if not npz_path.is_file():
            continue
        with np.load(npz_path, allow_pickle=False) as zf:
            meta = json.loads(str(zf["meta_json"]))
            s_names = meta.get("stance_names") or meta.get("stances") or []
            # Prefer exact `(20, D_m)` `unit_dirs` matching `s_names` 1-to-1!
            vec_arr = None
            for k in ("unit_dirs", "raw_unit_dirs", "stance_vectors", "W_stance", "prototypes", "vectors", "centroids"):
                if k in zf.files and (len(s_names) == 0 or len(s_names) in zf[k].shape):
                    vec_arr = zf[k].astype(np.float64)
                    break
            if vec_arr is None:
                for k in zf.files:
                    if zf[k].ndim == 2 and 20 in zf[k].shape:
                        vec_arr = zf[k].astype(np.float64)
                        break
        if vec_arr is None:
            continue
        if vec_arr.shape[0] != 20 and vec_arr.shape[1] == 20:
            vec_arr = vec_arr.T
        vec_c = vec_arr - vec_arr.mean(axis=0, keepdims=True)
        Q_stance, _ = np.linalg.qr(vec_c.T, mode="reduced")  # (D_m, <=19)

        m_scores: Dict[str, Any] = {}
        for res in emotion_results:
            sid = str(res["space_id"])
            mp = res.get("model_payloads", {}).get(m_alias)
            if mp is None or "U_native" not in mp:
                continue
            U_em = mp["U_native"]
            if U_em.shape[0] != Q_stance.shape[0]:
                continue
            sv = np.linalg.svd(U_em.T @ Q_stance, compute_uv=False)
            proj_st = vec_c @ mp["w_native"]
            order_s = np.argsort(proj_st)
            low_st = [s_names[int(i)] for i in order_s[:3]] if len(s_names) == len(proj_st) else []
            high_st = [s_names[int(i)] for i in order_s[-3:][::-1]] if len(s_names) == len(proj_st) else []
            m_scores[sid] = {
                "subspace_cos_with_20stances": round(float(sv[0]), 4),
                "lowest_commercial_stances": low_st,
                "highest_commercial_stances": high_st,
            }
        report["by_model"][m_alias] = m_scores
    return report
