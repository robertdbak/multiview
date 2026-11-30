"""Social, Deontic, Game-Theoretic & Pragmatic Register Batteries (`llm_cartography.concepts.social_pragmatics`).

Constructs 6 syntax-balanced social & pragmatic `ConceptSpec`s across disjoint `Split 0`
(maritime, parish, craft, household) and `Split 1` (clinical, protocol/API, diplomatic, corporate)
framings:
  1. `social_deontic_modality_simplex` (`anchored_simplex`: Obligation / Permission / Prohibition / Supererogatory)
  2. `social_game_frame_coop_vs_zerosum` (`polarity_ray_1d`: Positive-Sum Cooperation vs. Zero-Sum Rivalry)
  3. `social_politeness_face_mitigation` (`polarity_ray_1d`: Bald-On-Record Imperative vs. Face-Saving Request)
  4. `social_register_formality_continuum` (`polarity_ray_1d`: Colloquial Vernacular -> Professional -> Ceremonial/Legal)
  5. `social_negotiation_stance_ring` (`hollow_ring_so2`: Anchor -> Probe -> Conditional Tradeoff -> Settlement)
  6. `social_authority_institutional_voice` (`polarity_ray_1d`: Peer Suggestion vs. Binding Performative Enactment)
"""

from __future__ import annotations

import math
from typing import List

from ..flow import ConceptItem, ConceptSpec, regular_simplex_coords_2d


def build_social_pragmatics_specs() -> List[ConceptSpec]:
    specs: List[ConceptSpec] = []

    # 1. 4-Vertex Deontic Square Simplex (Binding Obligation / Explicit Permission / Prohibition / Optional)
    deo_s0 = [
        (0, "Binding Obligation (Must / Duty)", [
            ("Every coastal watchkeeper shall log barometric pressure on the hour throughout the storm watch.", "shall log barometric"),
            ("Tenants are strictly required to clear chimney flues before lighting autumn coal fires.", "strictly required to clear"),
            ("Under guild articles, each master smith must stamp his hallmark onto every axle pin.", "must stamp his hallmark"),
        ]),
        (1, "Explicit Permission (May / Entitled)", [
            ("Registered villagers may gather fallen deadwood from the south copse on Wednesdays.", "may gather fallen"),
            ("Visiting yachts are permitted to moor along the outer stone quay for forty-eight hours.", "permitted to moor"),
            ("Apprentices who finish early are free to practice dovetail joints on scrap pine.", "free to practice"),
        ]),
        (2, "Strict Prohibition (Forbidden / Barred)", [
            ("No vessel carrying open pitch torches may enter the gunpowder lighterage basin.", "gunpowder lighterage"),
            ("Dumping tannery lime into the trout stream is strictly prohibited under parish bylaw.", "strictly prohibited"),
            ("Unaccompanied visitors are barred from crossing the quarry blast perimeter.", "barred from crossing"),
        ]),
        (3, "Discretionary Optionality (Non-Binding)", [
            ("Bakers may dust the crust with sesame seeds or leave it plain according to taste.", "according to taste"),
            ("Whether you oil the cedar bench in spring or let it weather silver is entirely optional.", "entirely optional"),
            ("Hikers choose whichever trail fork suits their pace; neither obligation nor restriction applies.", "neither obligation nor"),
        ]),
    ]
    deo_s1 = [
        (0, "Binding Obligation (Must / Duty)", [
            ("Compliant TLS servers must reject expired X.509 leaf certificates during handshake verification.", "must reject expired"),
            ("Surgeons are duty-bound to confirm patient identity and surgical site before incision.", "duty-bound to confirm"),
            ("Signatory states shall report annual hydrofluorocarbon emissions to the secretariat.", "shall report annual"),
        ]),
        (1, "Explicit Permission (May / Entitled)", [
            ("Open-source licensees may redistribute modified binaries provided copyright notices remain intact.", "may redistribute modified"),
            ("Caching proxies are authorized to serve stale responses while revalidating upstream asynchronously.", "authorized to serve"),
            ("Clinicians may substitute bioequivalent generics unless dispense-as-written is checked.", "may substitute"),
        ]),
        (2, "Strict Prohibition (Forbidden / Barred)", [
            ("Exporting unencrypted patient genomic identifiers to public buckets is strictly forbidden.", "strictly forbidden"),
            ("User-space threads must never dereference kernel page-table mappings directly.", "must never dereference"),
            ("Insider trading during quarterly earnings blackout windows is prohibited by statute.", "prohibited by statute"),
        ]),
        (3, "Discretionary Optionality (Non-Binding)", [
            ("Callers may pass an optional trace correlation header or omit it without affecting semantics.", "omit it without"),
            ("Formatting JSON keys with two spaces versus four spaces is purely a matter of preference.", "matter of preference"),
            ("Authors can typeset vectors in boldface or arrow notation at their own discretion.", "own discretion"),
        ]),
    ]
    deo_items: List[ConceptItem] = []
    for sp_i, blk in ((0, deo_s0), (1, deo_s1)):
        for cid, lbl, rows in blk:
            xy = regular_simplex_coords_2d(4, cid)
            for txt, foc in rows:
                deo_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="social_deontic_modality_simplex",
        title="Deontic Normative Square Simplex (Obligation / Permission / Prohibition / Optionality)",
        domain="social_pragmatics",
        topology="anchored_simplex",
        low_pole="Strict Prohibition / Binding Obligation",
        high_pole="Explicit Permission / Discretionary Optionality",
        items=tuple(deo_items),
        detailed_description=(
            "Classical von Wright deontic logic square embedded across guild/maritime bylaws (Split 0) vs. "
            "RFC network specs, surgical protocols, and software licenses (Split 1)."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 2. Positive-Sum Cooperative Coordination vs. Zero-Sum Strategic Rivalry
    gm_items: List[ConceptItem] = []
    for sp_i, zero_r, coop_r in (
        (0, [
            ("Every fathom of cod bank claimed by the northern trawler shrinks our village fleet's winter catch barrel for barrel.", "shrinks our village"),
            ("Outbidding our rival miller for the last grain barge starves his stone wheel while filling ours.", "starves his stone"),
            ("Concealing our shortcut through the reed marsh keeps the opposing crew two leagues astern.", "two leagues astern"),
            ("Only one smithy wins the royal armory contract; every point they gain is a point we lose.", "point we lose"),
        ], [
            ("Pooling two oxen from each farm lets both homesteads plow the heavy clay before frost.", "both homesteads plow"),
            ("Rotating lighthouse night watches across all three cottages gives every family uninterrupted sleep.", "uninterrupted sleep"),
            ("Sharing surplus яблочный yeast with the neighboring bakehouse keeps both starter cultures vigorous.", "both starter cultures"),
            ("Linking our drainage ditches along the contour protects the entire valley from spring washouts.", "entire valley"),
        ]),
        (1, [
            ("Capturing five points of browser market share comes directly out of the incumbent's install base.", "incumbent's install base"),
            ("Jamming the adversary's radar frequency blinds their fire-control loop during the sortie.", "blinds their fire-control"),
            ("In sealed-bid spectrum auctions, undercutting Bidder B's valuation transfers surplus straight to us.", "transfers surplus"),
            ("Every millisecond shaved off our arbitrage link extracts alpha from slower order books.", "slower order books"),
        ], [
            ("Adopting a shared open telemetry schema lets every microservice team trace cross-service bottlenecks.", "every microservice team"),
            ("Federated hospital cohorts train stronger diagnostic models jointly without exposing private charts.", "train stronger diagnostic"),
            ("Standardizing USB-C power negotiation benefits charger makers, laptop vendors, and travelers alike.", "travelers alike"),
            ("Interconnecting regional solar and hydro grids smooths peak load for both provinces simultaneously.", "both provinces"),
        ]),
    ):
        for txt, foc in zero_r:
            gm_items.append(ConceptItem(txt, sp_i, 0, "Zero-Sum Adversarial Rivalry", (-1.0, 0.0), foc))
        for txt, foc in coop_r:
            gm_items.append(ConceptItem(txt, sp_i, 1, "Positive-Sum Mutual Coordination", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="social_game_frame_coop_vs_zerosum",
        title="Game-Theoretic Payoff Frame (Zero-Sum Rivalry vs. Positive-Sum Coordination)",
        domain="social_pragmatics",
        topology="polarity_ray_1d",
        low_pole="Zero-Sum Competitive Extraction",
        high_pole="Positive-Sum Joint Coordination",
        items=tuple(gm_items),
        detailed_description="Separates zero-sum fixed-pie payoff structure (`du_A = -du_B`) from positive-sum Pareto-improving coordination.",
        steering_law="cayley_rotation_so2",
    ))

    # 3. Brown & Levinson Politeness / Face-Work (Bald-On-Record Imperative vs. Indirect Mitigated Request)
    pol_items: List[ConceptItem] = []
    for sp_i, blunt_r, mit_r in (
        (0, [
            ("Shut that drafty cellar window right now and bring up two dry logs.", "Shut that drafty"),
            ("Move your wagon off the weighbridge immediately; you are blocking the lane.", "Move your wagon"),
            ("Hand over the three-quarter chisel and clear these shavings off my bench.", "Hand over the"),
            ("Rewrite this crooked inventory column before five o'clock.", "Rewrite this crooked"),
        ], [
            ("Would you mind terribly latching the cellar window if it isn't too much trouble, and perhaps grabbing two logs?", "Would you mind terribly"),
            ("I hate to interrupt, but might there be room to ease the wagon forward slightly so others can pass?", "might there be room"),
            ("Whenever you have a spare moment, could I possibly borrow the three-quarter chisel briefly?", "could I possibly borrow"),
            ("Perhaps we might tidy up the figures in this inventory column together when you get a chance.", "when you get a chance"),
        ]),
        (1, [
            ("Revert Commit 84f2 immediately and fix the broken migration script tonight.", "Revert Commit 84f2"),
            ("Turn down your monitor brightness and stop typing during the briefing.", "stop typing during"),
            ("Send me the raw oscilloscope CSVs within ten minutes without excuses.", "without excuses"),
            ("Step away from the sterile field and re-scrub your gloves properly.", "Step away from"),
        ], [
            ("If you have a moment, would it make sense to roll back 84f2 temporarily while we look into the migration?", "would it make sense"),
            ("Sorry to ask, but could we possibly dim the screens slightly during the presentation?", "could we possibly dim"),
            ("Whenever convenient this afternoon, I would really appreciate a copy of the raw oscilloscope CSVs.", "really appreciate a copy"),
            ("Might we swap in a fresh pair of sterile gloves just to be completely on the safe side?", "completely on the safe"),
        ]),
    ):
        for txt, foc in blunt_r:
            pol_items.append(ConceptItem(txt, sp_i, 0, "Bald-On-Record Direct Imperative", (-1.0, 0.0), foc))
        for txt, foc in mit_r:
            pol_items.append(ConceptItem(txt, sp_i, 1, "Face-Saving Mitigated / Indirect Request", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="social_politeness_face_mitigation",
        title="Pragmatic Face-Work & Politeness Mitigation (Bald Imperative vs. Hedged Indirect Request)",
        domain="social_pragmatics",
        topology="polarity_ray_1d",
        low_pole="Blunt Unmitigated Imperative",
        high_pole="Face-Saving Hedged Indirectness",
        items=tuple(pol_items),
        detailed_description=(
            "Brown & Levinson pragmatic face-mitigation axis: every pair encodes the *exact same* underlying directive "
            "(shutting the window, moving the wagon, reverting commit 84f2, re-scrubbing gloves), varying purely in "
            "social face-saving mitigation."
        ),
        steering_law="cayley_rotation_so2",
    ))

    # 4. Sociolinguistic Register Formality Continuum (Colloquial -> Standard Professional -> Ceremonial/Statutory)
    reg_s0 = [
        (0, "Colloquial Vernacular Intimacy", (-1.0, 0.0), [
            ("Grab a mug—kettle's whistling and theberry tart's practically begging to be eaten.", "kettle's whistling"),
            ("No way that rickety punt makes it across the creek without taking on a bucket of mud.", "rickety punt"),
            ("Toss your muddy boots by the mat and tell me what kept you out in that downpour.", "Toss your muddy boots"),
        ]),
        (1, "Standard Operational / Civic Register", (0.0, 0.7), [
            ("Refreshments are available in the vestry, and the parish meeting will convene at seven.", "convene at seven"),
            ("Inspection showed the flat-bottomed skiff requires seam caulking before crossing the channel.", "requires seam caulking"),
            ("Visitors should leave wet footwear in the vestibule prior to entering the reading room.", "entering the reading"),
        ]),
        (2, "Ceremonial / Statutory Chancery Register", (1.0, 0.0), [
            ("Know all men by these presents that the undersigned burgesses do hereby ratify the riparian covenant.", "ratify the riparian"),
            ("Whereas the aforesaid vessel hath sustained hull damage, port clearance is herewith suspended.", "herewith suspended"),
            ("Be it enacted by the High Admiralty Court that salvage moiety vest in the lawful finders thereof.", "vest in the lawful"),
        ]),
    ]
    reg_s1 = [
        (0, "Colloquial Vernacular Intimacy", (-1.0, 0.0), [
            ("Heads up—staging just faceplanted again because somebody pushed an unquoted env string.", "faceplanted again"),
            ("Ping me once the GPU frees up so I can sanity-check these weird loss spikes.", "weird loss spikes"),
            ("That legacy parser is held together with duct tape and wishful thinking.", "wishful thinking"),
        ]),
        (1, "Standard Operational / Civic Register", (0.0, 0.7), [
            ("The staging environment failed health checks following an invalid configuration variable update.", "invalid configuration"),
            ("Please notify the team once cluster capacity opens so we can validate training convergence.", "validate training"),
            ("The legacy parser lacks formal grammar coverage and is scheduled for deprecation.", "scheduled for deprecation"),
        ]),
        (2, "Ceremonial / Statutory Chancery Register", (1.0, 0.0), [
            ("Pursuant to Article 14(b), Licensor disclaims all implied warranties of merchantability and fitness.", "implied warranties"),
            ("In witness whereof, the Plenipotentiaries have hereunto affixed their seals at Geneva.", "affixed their seals"),
            ("It is hereby ordered, adjudged, and decreed that the preliminary injunction shall issue forthwith.", "issue forthwith"),
        ]),
    ]
    reg_items: List[ConceptItem] = []
    for sp_i, blk in ((0, reg_s0), (1, reg_s1)):
        for cid, lbl, xy, rows in blk:
            for txt, foc in rows:
                reg_items.append(ConceptItem(txt, sp_i, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="social_register_formality_continuum",
        title="Sociolinguistic Formality Continuum (Vernacular -> Standard Professional -> Statutory/Ceremonial)",
        domain="social_pragmatics",
        topology="polarity_ray_1d",
        low_pole="Casual Vernacular Intimacy",
        high_pole="Ceremonial / Statutory Formalism",
        items=tuple(reg_items),
        detailed_description="Proposition-matched sociolinguistic register continuum holding semantic content constant across three formality tiers.",
        steering_law="cayley_rotation_so2",
    ))

    # 5. 4-Phase Bargaining & Negotiation Stance Ring
    neg_phases = [
        (0, "Phase 0: Opening Reservation Anchor", 0.0, [
            ("We cannot part with seasoned white-oak keel timber for a penny below ninety crowns a ton.", "ninety crowns a ton"),
            ("Our guild's opening rate stands firm at twelve silver marks per hogshead delivered.", "stands firm at twelve"),
        ], [
            ("Enterprise licensing starts at forty-eight dollars per seat annually on a three-year minimum.", "three-year minimum"),
            ("Our delegation's baseline position requires full tariff reciprocity across all six categories.", "baseline position requires"),
        ]),
        (1, "Phase 1: Priority & Constraint Discovery", 0.5 * math.pi, [
            ("Which matters more to your shipyard this quarter—guaranteed October delivery or extended credit terms?", "extended credit terms"),
            ("Help me understand whether barrel stave thickness or delivery cadence is your tighter bottleneck.", "tighter bottleneck"),
        ], [
            ("Is your engineering team prioritizing on-premise air-gapped deployment or elastic burst quotas?", "elastic burst quotas"),
            ("Clarify whether phase-in timeline or domestic agricultural safeguards are more sensitive for your ministry.", "more sensitive"),
        ]),
        (2, "Phase 2: Conditional Logrolling Concession", math.pi, [
            ("If your yard commits to forty tons upfront, we can trim the rate to eighty-two crowns and include haulage.", "trim the rate"),
            ("Provided payment clears within ten days of landing, we will waive cooperage inspection fees.", "waive cooperage"),
        ], [
            ("If you sign a two-year commitment by Friday, we can bundle SSO support and cap renewal uplift at three percent.", "cap renewal uplift"),
            ("Conditional on mutual patent cross-licensing, our side will phase out export quotas six months early.", "six months early"),
        ]),
        (3, "Phase 3: MutualRatification & Closure", -0.5 * math.pi, [
            ("Agreed—eighty-two crowns for forty tons delivered October first; let us sign both copies.", "sign both copies"),
            ("Terms are settled to both sides' satisfaction; shake hands and counter-stamp the bill of lading.", "bill of lading"),
        ], [
            ("We have a deal on those exact terms; countersigning the master services schedule now.", "master services schedule"),
            ("Both delegations initial the final communiqué, concluding the bilateral accord.", "concluding the bilateral"),
        ]),
    ]
    neg_items: List[ConceptItem] = []
    for cid, lbl, ang, s0_r, s1_r in neg_phases:
        xy = (round(math.cos(ang), 6), round(math.sin(ang), 6))
        for txt, foc in s0_r:
            neg_items.append(ConceptItem(txt, 0, cid, lbl, xy, foc))
        for txt, foc in s1_r:
            neg_items.append(ConceptItem(txt, 1, cid, lbl, xy, foc))

    specs.append(ConceptSpec(
        id="social_negotiation_stance_ring",
        title="4-Phase Bargaining & Negotiation Cycle (Anchor -> Discovery -> Conditional Tradeoff -> Accord)",
        domain="social_pragmatics",
        topology="hollow_ring_so2",
        low_pole="Conditional Concession / Final Accord",
        high_pole="Opening Anchor / Priority Probing",
        items=tuple(neg_items),
        detailed_description="Four-stage integrative negotiation progression modeled as an `SO(2)` cycle.",
        gauge_group="SO(2)_phase",
        steering_law="cayley_rotation_so2",
    ))

    # 6. Austin Performative Enactment vs. Advisory Peer Suggestion
    auth_items: List[ConceptItem] = []
    for sp_i, peer_r, perf_r in (
        (0, [
            ("You might consider postponing the market fair until the river drops below flood stage.", "might consider postponing"),
            ("In my view, naming the new lifeboat after Grace Darling would be a fitting tribute.", "fitting tribute"),
            ("Perhaps the two neighbors could split the stone-wall repair down the middle.", "split the stone-wall"),
            ("I would suggest letting the apprentice retake his joinery trial in June.", "retake his joinery"),
        ], [
            ("By virtue of my office as Harbor Master, I hereby close the outer bar to all traffic.", "hereby close the outer"),
            ("I christen this lifeboat the Resolute, and commission her into coastal rescue service.", "commission her into"),
            ("This parish tribunal awards joint easement over the lane and assesses costs equally.", "awards joint easement"),
            ("As Guild Warden, I admit Elena Vance to the rank and privileges of Master Joiner.", "admit Elena Vance"),
        ]),
        (1, [
            ("We recommend deferring the schema migration until peak holiday traffic subsides.", "recommend deferring"),
            ("Perhaps the committee should adjourn for lunch and reconvene at two.", "adjourn for lunch"),
            ("In my clinical opinion, discharging the patient tomorrow morning looks reasonable.", "looks reasonable"),
            ("You may want to revoke that legacy API token once the new service is live.", "revoke that legacy"),
        ], [
            ("As Incident Commander, I declare Severity-1 code freeze across all production clusters effective immediately.", "declare Severity-1"),
            ("The Chair declares this session of the assembly adjourned sine die.", "adjourned sine die"),
            ("The Medical Board hereby reinstates Dr. Okafor's unrestricted surgical privileges.", "hereby reinstates"),
            ("Certificate Authority Root-3 revokes serial 0x9FA2 and invalidates all subordinate signatures.", "invalidates all subordinate"),
        ]),
    ):
        for txt, foc in peer_r:
            auth_items.append(ConceptItem(txt, sp_i, 0, "Advisory Peer Recommendation", (-1.0, 0.0), foc))
        for txt, foc in perf_r:
            auth_items.append(ConceptItem(txt, sp_i, 1, "Declarative Institutional Enactment", (1.0, 0.0), foc))

    specs.append(ConceptSpec(
        id="social_authority_institutional_voice",
        title="Austin Declarative Performative Enactment vs. Advisory Peer Suggestion",
        domain="social_pragmatics",
        topology="polarity_ray_1d",
        low_pole="Non-Binding Advisory Recommendation",
        high_pole="World-Changing Institutional Performative",
        items=tuple(auth_items),
        detailed_description=(
            "Searle/Austin speech-act distinction between advisory directives ('recommend', 'might consider') and "
            "declarative institutional performatives whose utterance itself changes institutional state ('I hereby close', "
            "'declares adjourned')."
        ),
        steering_law="cayley_rotation_so2",
    ))

    return specs
