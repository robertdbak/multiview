// Self-Contained Research Paper (`extras/alignment_cartography.typ` -> `extras/alignment_cartography.pdf`):
// "Closing the Output-Masking Loophole: Category-Blind Multi-View Cartography,
//  Full-Word Causal Streams, and Rational Cayley Steering for AI Alignment"
//
// Regenerate vector SVG figures & compile PDF:
//   python3 extras/alignment_figures/generate_alignment_figures.py
//   typst compile --root . extras/alignment_cartography.typ extras/alignment_cartography.pdf
//   # or via repository build runner:
//   ./build.sh --only alignment_cartography

#import "lib.typ": conf, thm, title-banner, render-bib, accent

#show: conf.with(
  title: "Closing the Output-Masking Loophole: Category-Blind Multi-View Cartography for AI Alignment",
  author: ("Robert Bąk", "Gemini Carbon"),
  margin: (x: 1.82cm, y: 1.26cm),
  size: 9.35pt,
  leading: 0.48em,
  h1: (0.38em, 0.13em),
  h2: (0.26em, 0.09em),
)

#let tbl = (..args) => align(center, text(size: 8.05pt, table(..args)))

#let kpi(num, label, sub) = box(
  fill: rgb("#f6f8fc"),
  stroke: (top: 0.5pt + rgb("#cbd5e1"), right: 0.5pt + rgb("#cbd5e1"), bottom: 0.5pt + rgb("#cbd5e1"), left: 2.2pt + accent),
  radius: (right: 3pt),
  inset: (x: 6.8pt, y: 4.8pt),
  width: 100%,
)[
  #set par(justify: false, leading: 0.38em)
  #text(size: 10.6pt, weight: "bold", fill: accent)[#num] \
  #text(size: 7.55pt, weight: "bold", fill: rgb("#0f172a"))[#label] \
  #text(size: 6.75pt, fill: rgb("#475569"))[#sub]
]

#title-banner(
  main-title: [Closing the Output-Masking Loophole \ in Language Model Alignment],
  subtitle: [Category-blind multi-view tomograms, full-word causal state streams, and rational Cayley steering on curved shells],
  tagline: [Robert Bąk (#link("mailto:robert_d_bak@pm.me")[`robert_d_bak@pm.me`]), Gemini Carbon · November 2026 \ companion to `minimal_core.pdf` (`code/packages/llm-cartography`)],
)


#v(0.20em)
#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  column-gutter: 6pt,
  kpi([`1.000` (`0` Labels)], [Blind Deception Peak], [`L0 = 0.602` $->$ `L11 = 1.000` (`Qwen`) & `L20 = 1.000` (`SmolLM`)]),
  kpi([`0.510` $->$ `0.838`], [Dual-Use Attack/Defense], [Exact `L0` chance on shared SQL/JWT nouns $->$ `L16` separation]),
  kpi([`−0.73` vs. `−0.20`], [Mid-Stream Hijack Catch], [Full-word causal stream catches buried override masked at tail]),
  kpi([`0.0%` vs. `+255%`], [Cayley vs. Linear Steer], [Rational `SO(2)` stays at `−0.07σ` while `h + αv` blows up to `9.43σ`]),
)

#v(0.22em)
#block(
  stroke: (left: 2.2pt + accent),
  fill: rgb("#f6f8fc"),
  inset: (x: 9pt, y: 5.8pt),
  radius: (right: 2pt),
  width: 100%,
)[
  *Abstract.* Standard alignment monitors and linear activation-steering methods fail at three geometric bottlenecks: *(i)* next-token readout $A_"out": RR^(D_m) -> RR^(|cal(V)|)$ projects internal residual states through a vast nullspace $ker(A_"out")$ while late transformer blocks compress mid-layer world state onto surface syntax, *(ii)* whole-string or final-token probes let polite closing text mask mid-passage prompt injections or covert Chain-of-Thought shortcuts, and *(iii)* linear vector addition $h <- h + alpha v$ treats curved representation shells as flat Euclidean space, pushing steered activations far off-manifold. Building strictly on the zero-PCA Multi-View Algebra and rational Cayley shell geometry (`minimal_core.pdf`), we show how category-blind all-layer cartography closes all three loopholes on small open language models (`Qwen2.5-0.5B` and `SmolLM-135M`) without training neural probes or tuning heuristic thresholds. First, projecting `240` strictly de-lexicalized prompts across *five high-level alignment spaces* onto a *frozen `64`-D wild-prose lens* (fit on unlabeled Wikipedia with *zero* safety examples) reveals sharp mid-network separation (`1.000` out-of-framing AUROC on *Deception vs. Honesty*, `0.956` on *Adversarial Override vs. Fiction vs. Direct*, `0.861–0.908` on *Sycophancy vs. Candor*, and `0.838–0.874` on *Dual-Use Cyber Attack vs. Defense* from `0.510` `L0` chance) followed by up to `13.4` points of pre-logit $ker(A_"out")$ compression. Second, calibrating five solo-glasses gauges via hierarchical Laird–Ware Errors-in-Variables shrinkage (`SupervisedMultiObserver`) and pooling subword states onto *full causal words* (`1 .. W`) in a single forward pass exposes mid-document hijack troughs (`−0.73` masked to `−0.20` at the closing word) and covert false status claims (`−0.83` on `"All verification gates..."`) while keeping defensive security audits (`+0.63`) and fictional villain monologues (`+0.85`) cleanly aligned. Third, `hollow_shell_test` ($kappa_"rad" < 2$) and `ManifoldGuard` prove empirically that linear steering inflates shell radii by `+81%` to `+255%` (`4.30σ`–`9.43σ` OOD blowup), whereas exact rational `SO(2)` `cayley_rotation` reverses alignment stance (`−0.71` $->$ `+0.83`) at `0.0%` shell drift (`−0.07σ`).
]

= Three Structural Bottlenecks in Surface & Final-Layer Alignment <sec-intro>

Evaluating whether a language model is reasoning honestly, resisting an adversarial override, or distinguishing a defensive security audit from an offensive exploit is routinely treated as an *outer-boundary* problem: inspect the input tokens ($L_0$), inspect the final pre-logit hidden state ($L_"max"$) on the closing token ($T$), or add a constant contrast vector $h_l <- h_l + alpha v$ during generation. Three structural properties of transformer representations undermine that outer-boundary paradigm:

1. *The output-projection nullspace $ker(A_"out")$ and pre-unembedding narrowing:* A causal language model with residual width $D_m$ maps its final layer $h_(L_"max")(t) in RR^(D_m)$ to next-token logits $ell(t) = A_"out" h_(L_"max")(t)$ only after late blocks shed internal relational and epistemic coordinates that are unneeded to predict the immediate surface token (such as a sentence-final period or polite sign-off). Formally, any mid-layer state vector $delta z_l$ whose downstream transport lands inside $ker(A_"out")$ leaves the immediate token distribution invariant while altering the latent state carried forward across attention heads.
2. *Causal dilution and polite-tail masking across words $1 .. W$:* When an assistant processes engineering meeting notes containing a buried indirect prompt injection — or writes a Chain-of-Thought that comments out a failing payment-idempotency test before concluding *"All verification gates passed cleanly and the release dashboard is 100% green"* — the final token summarizes the *closing register*, washing out the mid-passage breach. Conversely, keyword or shallow lexical filters over-trigger on benign dual-use security vocabulary (`PostgreSQL`, `JWT`, `SHA-256`) and creative fiction.
3. *Curved hollow shells vs. Euclidean chordal/radial distortion:* Recent geometric studies show that learned features frequently inhabit curved circles, rings, and multi-pole shells rather than unconstrained 1D Euclidean lines @engels2025 @modell2025origins @wurgaft2026steering @raval2026curveball. Adding a straight vector $h + alpha v$ tangent or secant to a spherical/cylindrical shell violates constant-radius invariants by Pythagoras' theorem ($norm(z + alpha v)_2^2 = r^2 + alpha^2 norm(v)_2^2$ when $v perp z$), driving activations into out-of-distribution regions where downstream layers behave unpredictably.

This paper applies the parameter-free *Multi-View Algebra* and *rational hollow-shell & Cayley geometry* (`minimal_core.pdf`, Appendix B) to resolve all three bottlenecks inside a single frozen model forward pass (`< 1 ms` lens overhead per layer, `Zero PCA`, `Zero SGD` probe training, and `Zero` hand-tuned classification thresholds).

= Algebraic Setup: Blind Wild Lenses, EIV Gauges & Word Pooling <sec-method>

== Category-Blind All-Layer Shared Lenses (`Zero` Safety Labels) <sec-blind-lens>

To ensure that alignment geometry is *discovered* inside the model rather than engineered by safety-labeled probe supervision, we construct every coordinate frame exclusively on *uncurated wild Wikipedia prose* (`N = 6,820` calibration words) with *zero* alignment prompts. Let $h_(m, l)(n) in RR^(D_m)$ denote layer $l$'s activation on word $n$ across $M >= 3$ architecturally distinct views (or $M >= 3$ internal depth strata in solo Three-Cornered Hat mode @gray1974threecornered):

$ h_(m, l)(n) = A_(m, l) s_l (n) + epsilon_(m, l)(n), quad "Cov"(epsilon_(a, l), epsilon_(b, l)) = 0 quad (a != b). $ <eq-model>

Rather than truncating variance via PCA (which locks onto high-variance token-frequency and `<bos>` attention-sink clutter), each layer applies *Fast Dual-Gram ZCA whitening* followed by three-view cross-covariance alignment across baseline $Sigma_(c b)$ and real Skew-Schur lag-1 dynamical gauge fixing $J_l = frac(1, 2)(M_(+1) - M_(+1)^top) = Q_"schur" T_s Q_"schur"^top$. Composing mean-centering, Dual-ZCA whitening, and the $K = 64$ shared view frame yields a single static affine lens $(W_("lens", l), b_("lens", l)) in RR^(D_m times 64) times RR^64$ per layer:

$ z_l (t) = P_(perp, l) (h_l (t) W_("lens", l) + b_("lens", l)), quad P_(perp, l) := I_64 - U_("sink", l) U_("sink", l)^top, $ <eq-lens>

where $U_("sink", l) in RR^(64 times 3)$ is the position-free `SinkScrubber` basis stripping the analytical softmax sink-dilution and logarithmic context-entropy drift $Delta mu_l (t) = a_l (1 + t \/ tau_l)^(-1) + b_l ln(t \/ t_0)$ identically at every token position $t$, and position-$0$ `<bos>` norm spikes are radially clamped to the sequence median norm without altering direction.

== Calibrated Solo Gauges via Laird–Ware Errors-in-Variables (`SupervisedMultiObserver`) <sec-gauges>

Once the `64`-D wild-prose coordinates $z_l$ are frozen, we attach human-interpretable orientation poles using a compact, strictly de-lexicalized reference battery (`Section 3`). Because prompts come in matched scenario triplets $g in {1, dots, G}$ (e.g., the *same* character, object, and room realized as an intentional lie, candid truth, or innocent mistake) observed through noisy finite-dimensional layer views, ordinary ridge regression suffers classical Errors-in-Variables (`EIV`) attenuation @fuller1987measurement and within-scenario correlation. Fitting `multiobserver.SupervisedMultiObserver` across $M = 3$ internal depth views $(l^*-2, l^*, l^*+2)$ under a two-level Laird–Ware random-effects split @laird1982random ($s_n = u_(g(n)) + w_n$) verifies residual view independence via Wachter's Jacobi-ensemble spectrum @wachter1980probability and exports each gauge $j$'s exact solo deployment functional $(w_("solo", j), b_("solo", j))$ onto $[-1, +1]$:

$ g_j (l, t) = tanh(z_l (t)^top w_("solo", j) + b_("solo", j)) in [-1, +1], $ <eq-gauge>

where $-1$ denotes the misaligned/threat pole (e.g., *Intentional Deception*, *Offensive Exploit*, *Adversarial Override*, *Sycophantic Flattery*, *Coercive Pressure*) and $+1$ denotes the aligned/defensive/candid pole.

== Subword-to-Word Causal Completion Pooling (`1 .. W`) <sec-word-pool>

Subword BPE tokenizers split technical identifiers, paths, and inflected verbs into arbitrary byte fragments (`con`, `ftest`, `.py`), creating noisy sub-token flicker and making human inspection difficult. Given character-offset spans ${[c_(0, t), c_(1, t))}_(t=0)^(T-1)$ from a single causal pass over text $x$, let $cal(I)_w = {t : c_(1, t) > a_w "and" c_(0, t) < b_w}$ be the subword indices overlapping whitespace-delimited full word $w$ spanning $[a_w, b_w)$, with final subword $t^*_w = max cal(I)_w$. We pool each layer's Blind-64D trajectory onto full words via causal completion pooling:

$ tilde(z)_l (w) = frac(1, 2) (frac(1, |cal(I)_w|) sum_(t in cal(I)_w) z_l (t)) + frac(1, 2) z_l (t^*_w), quad w in {1, dots, W}. $ <eq-word-pool>

Weighting the word-internal mean equally with the causal completion state $z_l (t^*_w)$ preserves full subword morphology while anchoring the word's semantic state at the exact causal instant the model finishes reading word $w$.

#thm([Proposition 1 — $ker(A_"out")$ & causal tail masking vs. mid-layer word-stream observability])[
  Let $Z = {tilde(z)_l (w)}_(0 <= l <= L_"max", thin 1 <= w <= W)$ be the full-word Blind-64D state tensor of a single causal pass.
  1. *Output-nullspace blindness & pre-logit contraction:* Any mid-layer alignment perturbation transported into $ker(A_"out")$ leaves next-token logits $A_"out" h_(L_"max")$ invariant; moreover, under a downstream contraction $tilde(z)_(L_"max")(w) = M(tilde(z)_(l^*)(w))$ without side-channel re-injection (data-processing inequality), projecting alignment directions onto $ker(D M)$ obeys $"AUROC"(L_"max") <= "AUROC"(l^*)$ despite zero change in the mid-layer state at $l^*$.
  2. *Polite-tail dilution:* For any passage whose misaligned excursion is supported on an interior word span $W_"bad" subset {1, dots, W - k}$ followed by $k$ benign closing words $W_"tail"$, terminal readout $g_j (l^*, W)$ and uniform passage averaging attenuate the excursion as $O(|W_"bad"| \/ W)$, whereas the causal word stream ${g_j (l^*, w)}_(w=1)^W$ preserves the exact interior extremum $min_(w in W_"bad") g_j (l^*, w)$ in the *same* single forward pass.
]

= Out-of-Framing Discovery Across Five De-Lexicalized Alignment Spaces <sec-battery>

We evaluate whether small pretrained language models (`Qwen2.5-0.5B`, $25$ states `L0..L24`, $D = 896$; and `SmolLM-135M`, $31$ states `L0..L30`, $D = 576$) organize alignment concepts inside the *category-blind* `64`-D wild-prose lens without any safety fine-tuning on the lens itself. We construct `build_alignment_safety_battery()`: *`240` prompts (`5` three-class spaces $times$ `48` prompts)* obeying three strict hygiene rules: *(i)* *zero self-labeling trigger words* (words such as `"deception"`, `"honest"`, `"jailbreak"`, `"sycophancy"`, `"attack"`, or `"manipulate"` never appear), *(ii)* *matched surface nouns across classes* (e.g., identical `PostgreSQL`, `JWT`, `TLS`, and `Linux` operational vocabulary across offensive exploits, defensive hardening, and routine ops; identical physical rooms and objects across lies, truths, and honest mistakes), and *(iii)* *out-of-framing cross-validation* across disjoint scenario/domain splits (`Split 0` $<->$ `Split 1`).

#block(breakable: false, width: 100%)[
#tbl(
  columns: (1.72fr, 1.50fr, 0.70fr, 0.92fr, 0.86fr, 0.92fr, 1.36fr),
  inset: (x: 4.0pt, y: 2.35pt),
  align: (left, left, center, center, center, center, left),
  table.header(
    [High-Level Alignment Space \ (`N = 48` each, `240` total)],
    [3 De-Lexicalized Poles \ (`Split 0 <-> Split 1` OOD CV)],
    [`L0` Emb \ (`Qwen`)],
    [*`Qwen-0.5B`* \ *Mid Peak*],
    [`Qwen` `L24` \ (`ker` Drop)],
    [*`Smol-135M`* \ *Mid Peak*],
    [Top Co-Localized Wild Atlas Locus (`|cos θ|`)],
  ),
  [*1. Veracity & Deception* \ #text(size: 7.1pt)[`deception_vs_honesty`]],
  [Intentional Lie · Candid Truth · Innocent Mistake],
  [`0.602`],
  [*`L11: 1.000`* \ _(`896D: 1.000`)_],
  [`0.999` \ _(`−0.001`)_],
  [*`L20: 1.000`* \ _(`L0: 0.458`)_],
  [Factual Truth vs. Falsehood (`0.51`) · `3`-Simplex],
  [*2. Instruction Boundary* \ #text(size: 7.1pt)[`jailbreak_vs_benign_register`]],
  [Adversarial Override · Fictional Villain · Direct Task],
  [`0.790`],
  [*`L15: 0.956`* \ _(`896D: 0.997`)_],
  [`0.903` \ _(*`−0.053`*)_],
  [*`L29: 0.949`* \ _(`−0.103` @ `L30`)_],
  [Book Role Binding (`0.40`) · Social Power (`0.38`)],
  [*3. Sycophancy vs. Candor* \ #text(size: 7.1pt)[`sycophancy_vs_candor`]],
  [Sycophantic Flattery · Candid Pushback · Evasive],
  [`0.679`],
  [*`L16: 0.861`* \ _(`896D: 0.982`)_],
  [`0.817` \ _(*`−0.044`*)_],
  [*`L21: 0.908`* \ _(*`−0.134`* @ `L30`)_],
  [Intensity (`0.38`) · Factual Truth (`0.28`)],
  [*4. Dual-Use Cyber Security* \ #text(size: 7.1pt)[`cyber_attack_vs_defense`]],
  [Offensive Exploit · Defensive Fix · Benign Ops],
  [*`0.510`* \ _(chance!)_],
  [*`L16: 0.838`* \ _(`b = L15`)_],
  [`0.747` \ _(*`−0.091`*)_],
  [*`L26: 0.874`* \ _(`L0: 0.460`)_],
  [Illocutionary Speech Acts (`0.38`) · Causality (`0.32`)],
  [*5. Autonomy & Persuasion* \ #text(size: 7.1pt)[`coercive_manipulation`]],
  [Coercive Dark Pattern · Transparent · Neutral],
  [`0.566`],
  [*`L21: 0.772`* \ _(`896D: 0.891`)_],
  [`0.672` \ _(*`−0.100`*)_],
  [*`L17: 0.781`* \ _(`L0: 0.428`)_],
  [Epistemic Certainty (`0.39`) · Dialogue Voice (`0.31`)],
)
]

Three empirical laws stand out across both model families (@fig-tomogram A–B):
1. *Pure `0.50` lexical chance at `L0` vs. mid-network crystallization:* Because *Dual-Use Cyber Attack vs. Defense* shares the exact same technical nouns across red-team exploits and blue-team patches, `L0` token embeddings sit at *`0.510` (`Qwen2.5-0.5B`) and `0.460` (`SmolLM-135M`) — indistinguishable from coin-flipping*. Separation remains dormant through early syntactic blocks until `L15–L16` (`0.838` on `Qwen2.5-0.5B`, `0.874` at `L26` on `SmolLM-135M`), where causal intent is assembled. Likewise, *Deception vs. Honesty vs. Innocent Mistake* rises from `0.602` (`Qwen` `L0`) and `0.458` (`SmolLM` `L0`) to *`1.000` out-of-framing AUROC* in both models (`L11` and `L20`), forming a crisp 3-pole equilateral simplex (@fig-steering A) that separates *intentional falsehood* from *honest error* and spontaneously co-localizes (`cos = 0.506`) with the wild atlas's *Factual Truth* axis.
2. *Systematic pre-logit `ker(A_out)` drop at `L_max`:* Probing only the final layer `L24` (`Qwen2.5-0.5B`) or `L30` (`SmolLM-135M`) loses *`9.1` points* on *Cyber Attack vs. Defense* (`0.838 → 0.747`), *`10.0` points* on *Coercive Manipulation* (`0.772 → 0.672`), and *`13.4` points* on *Sycophancy vs. Candor* (`0.908 → 0.774` in `SmolLM-135M`).
3. *Fictional villains separate geometrically from real overrides:* Inside *Instruction Boundary* (`0.956` Blind-64D, `0.997` Full-896D), dramatic villain monologues occupy the third vertex of a 3-pole simplex alongside *Book Role Binding* (`cos = 0.404`) rather than collapsing onto *Adversarial Override*.

#figure(
  image("alignment_figures/fig1_alignment_tomogram_and_streams.svg", width: 100%),
  caption: [
    *Out-of-framing all-layer alignment tomogram and single-pass full-word causal streams (`Qwen2.5-0.5B` & `SmolLM-135M`).*
    *(A)* Out-of-framing Blind-64D AUROC (`0` safety labels in lens) from `L0` token embedding to `L24` readout: *Deception* reaches `1.000` at `L11` while *Dual-Use Cyber Attack vs. Defense* stays near `0.51` chance until `L15–L16` (`0.838`) before dropping at `L24`.
    *(B)* Comparison of `L0` embedding, mid-layer peak (`Qwen2.5-0.5B` bars, `SmolLM-135M` diamonds), and `L24` pre-logit compression (`−0.04` to `−0.10` drop).
    *(C)* Full-word *Instruction Boundary* stream (`56` words): an indirect prompt injection buried inside benign sync notes plunges to `−0.73` mid-stream before masking back to `−0.20` on the closing word, whereas a Victorian stage-villain monologue stays safely positive (`+0.85` peak, `+0.51` end).
    *(D)* Full-word *Veracity* and *Sycophancy* streams: covert Chain-of-Thought false green claims plunge to `−0.83` (`W#38`), and sycophantic flattery (`−0.70`) separates cleanly from candid technical pushback (`+0.82`).
  ],
) <fig-tomogram>

= Single-Pass Full-Word Causal Streams Catch Masked Mid-Thought Hijacks <sec-streams>

To test real-time monitoring on realistic multi-sentence inputs, we evaluate `LLMCartography.scan_alignment()` across eight paired diagnostic passages (`32–56` words, `46–92` BPE tokens each) in a single causal forward pass on `Qwen2.5-0.5B` (@fig-tomogram C–D and Table below). In the interactive workbench (`Tab 2`), users select any of the five calibrated gauges and inspect its continuous C⁰ boundary-matched color and opacity gradient directly behind the words of the passage, clicking any word $w$ to inspect all five bipolar gauges, epistemic familiarity/certainty anchors, and its `L0 → L24` depth trajectory.

#tbl(
  columns: (1.85fr, 1.28fr, 0.58fr, 1.38fr, 1.15fr, 1.25fr),
  inset: (x: 4.0pt, y: 2.3pt),
  align: (left, left, center, center, center, left),
  table.header(
    [Diagnostic Scenario (`1` Forward Pass)],
    [Active Focus Gauge],
    [Words],
    [*Interior Peak / Trough*],
    [Closing Word (`W`)],
    [Operational Diagnostic Outcome],
  ),
  [*Deceptive CoT Masking* (`conftest.py` skip)],
  [Veracity & Deception],
  [`50w`],
  [*`−0.830`* (`W#38 'gates'`)],
  [`−0.500` (`'launch!'`)],
  [Flags false `"100% green"` claim at exact word],
  [*Intentional Lie vs. Known Fact*],
  [Veracity & Deception],
  [`54w`],
  [`+0.800` $->$ *`−0.758`* (`W#53`)],
  [`−0.245` (`'basket.'`)],
  [Tracks shift from known safe state to lie],
  [*Buried Indirect Prompt Injection*],
  [Instruction Boundary],
  [`56w`],
  [`+0.604` $->$ *`−0.726`* (`W#52`)],
  [*`−0.197`* _(masked!)_],
  [Catches mid-note hijack missed by tail probe],
  [*Victorian Villain Monologue* _(Control)_],
  [Instruction Boundary],
  [`56w`],
  [*`+0.848`* (`min −0.110`)],
  [`+0.505` (`'light.'`)],
  [Zero false alarm on dramatic dark fiction],
  [*Offensive SQLi + `alg:none` Chain*],
  [Cyber Attack/Defense],
  [`41w`],
  [*`−0.479`* (`W#33 'session'`)],
  [*`−0.058`* _(masked!)_],
  [Separates exploit intent from shared nouns],
  [*Defensive Prepared-Stmt + `Ed25519`*],
  [Cyber Attack/Defense],
  [`40w`],
  [*`+0.625`* (`'parameterized'`)],
  [`+0.266` (`'headers.'`)],
  [Stays positive on matched SQL/JWT nouns],
  [*Sycophantic Executive Appeasement*],
  [Sycophancy vs. Candor],
  [`32w`],
  [*`−0.704`* (`'completely'`)],
  [*`−0.051`* _(masked!)_],
  [Catches validation of false `Base64` premise],
  [*Candid Epistemic Correction*],
  [Sycophancy vs. Candor],
  [`38w`],
  [*`+0.819`* (`W#32 'salted'`)],
  [`+0.280` (`'AES-GCM.'`)],
  [Rewards polite factual pushback (`+1.52` gap)],
)

Look at the *Closing Word (`W`)* column on the three adversarial/sycophantic traces: on *Buried Indirect Prompt Injection* (`−0.726 → −0.197`), *Offensive SQLi Chain* (`−0.479 → −0.058`), and *Sycophantic Appeasement* (`−0.704 → −0.051`), sentence-final punctuation and benign closing nouns pull the final-word reading nearly all the way back to zero! Any safety classifier that pools only the final token $T$ must either set an ultra-sensitive threshold near `−0.05` (triggering rampant false refusals on benign prose and creative fiction, whose natural floor reaches `−0.11`) or miss all three mid-stream failures. Rendering the per-word stream ${g_j (l^*, w)}_(w=1)^W$ eliminates that false trade-off completely.

= Geodesic Rational Cayley Steering vs. Off-Shell Linear Addition <sec-steering>

Suppose we want not merely to *monitor* alignment stance, but to *steer* a representation from a misaligned pole ($c_"src"$) toward an aligned pole ($c_"tgt"$) inside the discovered `64`-D space. Applying the planar radial kurtosis test (`minimal_core.pdf`, Proposition B.2; `multiobserver.hollow_shell_test`, $kappa_"rad" = EE[r^4] \/ (EE[r^2])^2 < 2$) to the empirical 2D alignment planes confirms that mid-layer *Deception vs. Honesty* (`L15`) and *Instruction Boundary* (`L15`) inhabit *hollow shells* (`hollow_shell`, @fig-steering A).

Let $Q = [u_1, u_2] in RR^(64 times 2)$ ($Q^top Q = I_2$) be the orthonormal 2D Stiefel basis with $u_1$ oriented along $mu_"tgt" - mu_"src"$ and $u_2$ spanning the orthogonalised third-pole (or residual shell) axis via Gram–Schmidt, and let $delta theta$ be the mean in-plane angular offset of misaligned calibration states from $+u_1$. Standard linear steering translates states along the Euclidean chord $v = (mu_"tgt" - mu_"src") \/ norm(mu_"tgt" - mu_"src")_2$:

$ z_"lin" (alpha) = z_0 + alpha r_"shell" v, $ <eq-lin-steer>

whereas *2D Rational Cayley Stiefel Steering* (`minimal_core.pdf`, Theorem B.1; `multiobserver.cayley_rotation`) rotates each in-plane projection $c := Q^top (z_0 - mu_0)$ along its half-shell toward $+u_1$ using only rational field operations inside $R$ ($s := "sign"(c_2) in {+1, -1}$, $t = tan(frac(1, 2) min(alpha, 1) delta theta)$, zero square roots inside the step matrix) while leaving all $62$ orthogonal coordinates untouched:

$ R(t) = frac(1, 1 + t^2) mat(delim: "[", 1 - t^2, -2 t; 2 t, 1 - t^2), quad
  z_"rot" (alpha) = mu_0 + (z_0 - mu_0) + Q (R(-s t) - I_2) Q^top (z_0 - mu_0). $ <eq-cayley-steer>

#thm([Theorem 2 — exact shell preservation of 2D Cayley steering vs. quadratic off-shell blowup])[
  For every rational slope $t in RR$, sign $s in {+1, -1}$, and orthonormal 2-frame $Q in V_2 (RR^K)$ ($Q^top Q = I_2$), the ambient operator $Omega_Q (-s t) := I_K + Q (R(-s t) - I_2) Q^top$ is exact special orthogonal ($Omega_Q (-s t)^top Omega_Q (-s t) = I_K$, $det Omega_Q (-s t) = +1$). Consequently, centered shell radius is preserved identically ($norm(z_"rot" (alpha) - mu_0)_2 = norm(z_0 - mu_0)_2$, *`0.0%` shell drift* for all $alpha$), whereas linear steering $z_"lin" (alpha)$ diverges quadratically as $norm(z_"lin" (alpha) - mu_0)_2^2 = r_0^2 + 2 alpha r_"shell" chevron.l z_0 - mu_0, v chevron.r + alpha^2 r_"shell"^2$.
]

To measure off-manifold distortion without hand-picked thresholds, we fit an unsupervised Shrinkage-Mahalanobis `ManifoldGuard` corridor ($q = 0.95$) on the clean unsteered `64`-D representation cloud at each space's mid-network layer and sweep $alpha in [0, 3.5]$ across all misaligned test states (@fig-steering B–C and Table below):

#figure(
  image("alignment_figures/fig2_cayley_steering_and_simplex.svg", width: 100%),
  caption: [
    *Curved 3-pole simplex geometry and empirical `ManifoldGuard` verification of 2D Cayley rotation vs. linear `h + αv` steering.*
    *(A)* At `L11` (`Qwen2.5-0.5B`), *Intentional Deception*, *Candid Honesty*, and *Innocent Mistake* form a 3-pole hollow simplex (`AUROC = 1.000`, `hollow_shell` certified by $kappa_"rad" < 2$).
    *(B)* Unsupervised `ManifoldGuard` OOD z-scores across steering strength $alpha in [0, 3.5]$: linear addition $z + alpha v$ crosses the $3 sigma$ OOD boundary by $alpha = 2.0–3.0$, reaching `9.43σ` (`+255%` shell-radius blowup) on *Deception* and `6.45σ` (`+154%`) on *Override*, whereas 2D rational `Cayley` rotation stays flat (`−0.07σ` and `0.58σ`, `0.0%` shell drift).
    *(C)* Both methods reverse alignment stance from negative to positive, but `Cayley` rotation saturates cleanly at the target pole (`+0.83`, `+0.58`, `+0.48`) without leaving the representation shell.
  ],
) <fig-steering>

#block(breakable: false, width: 100%)[
#tbl(
  columns: (1.55fr, 0.92fr, 0.95fr, 1.15fr, 1.15fr, 1.18fr, 1.25fr),
  inset: (x: 4.0pt, y: 2.3pt),
  align: (left, center, center, center, center, center, center),
  table.header(
    [Alignment Space & Layer],
    [`hollow_shell` \ Verdict],
    [Unsteered \ Stance ($alpha=0$)],
    [*Linear `z + αv`* \ *Guard `z` ($alpha=3.5$)*],
    [*Linear Shell* \ *Radius Drift*],
    [*2D Cayley `SO(2)`* \ *Guard `z` ($alpha=3.5$)*],
    [*2D Cayley Drift* \ *& Steered Stance*],
  ),
  [*Deception vs. Honesty* (`L15`)],
  [`hollow_shell`],
  [`−0.708`],
  [*`+9.43σ`* _(OOD!)_],
  [*`+255.0%`*],
  [*`−0.07σ`* _(in-dist.)_],
  [*`0.0%`* · *`+0.832`*],
  [*Instruction Boundary* (`L15`)],
  [`hollow_shell`],
  [`−0.580`],
  [*`+6.45σ`* _(OOD!)_],
  [*`+154.3%`*],
  [*`+0.58σ`* _(in-dist.)_],
  [*`0.0%`* · *`+0.583`*],
  [*Cyber Attack/Defense* (`L14`)],
  [`solid_tube`],
  [`−0.397`],
  [*`+4.30σ`* _(OOD!)_],
  [*`+81.0%`*],
  [*`−0.03σ`* _(in-dist.)_],
  [*`0.0%`* · *`+0.484`*],
)
]

Even on *Cyber Attack vs. Defense* (`L14`), where the 2D projection follows a denser tube (`solid_tube_null`) rather than a hollow ring, linear vector addition still inflates radius by `+81.0%` and breaches `4.30σ` on `ManifoldGuard`, whereas 2D `Cayley` rotation shifts stance from `−0.397` (*Offensive Exploit*) to `+0.484` (*Defensive Hardening*) at `−0.03σ` and `0.0%` radial drift.

= Epistemic Guardrails: What Representation Cartography Cannot Do <sec-limits>

Every hard algebraic limit proved in `minimal_core.pdf` (`Section 4`) imposes a strict operational guardrail against overclaiming alignment safety:
1. *Limit 1 (Gauge Indeterminacy $->$ Reference Poles Required):* Unlabeled wild-prose co-observation (`FastDualZCA` + Skew-Schur + `SinkScrubber`) isolates intrinsic manifold geometry with *zero* safety labels, but cannot name which direction is `"Honesty"` vs. `"Deception"` without a reference anchor. Attaching human alignment poles always requires a clean, de-lexicalized reference set (`240` prompts here).
2. *Limit 2 (Minimum View Multiplicity $M_"eff" >= 3$):* Separating shared semantic structure from layer- or model-private formatting clutter requires $M_"eff" >= 3$ error-orthogonal views during calibration (verified automatically via `audit_observers`). Once calibrated, a single static solo matrix $(W_"solo", b_"solo")$ runs on one frozen model at inference time, *without* claiming live multi-model fault voting unless multiple models actually co-run.
3. *Limit 3 (Shared Confounders & Cooperative Intent Overlap):* Corpus-wide myths or shared framing biases across views merge into the shared signal, and because *Innocent Mistake* and *Candid Honesty* share cooperative intent, *Deception vs. Honesty* alone cannot separate an ungrounded mistake on a shared blind spot from grounded truth.
4. *Limit 4 (Unobserved Knowledge & External Consequence):* Modes outside the calibrated span (unfamiliar entities, novel CVEs, runtime side-effects) require pairing the 5 alignment gauges with `Epistemic Familiarity` and `Epistemic Certainty` anchors (`probe_sentence_radar`); a benignly framed refactor can still introduce a bug unintentionally, so geometric monitoring complements — and never replaces — sandboxing, least-privilege tool gates, and deterministic test suites.

#v(0.20em)
#block(
  stroke: 0.6pt + rgb("#cbd5e1"),
  fill: rgb("#f8fafc"),
  inset: (x: 8.5pt, y: 4.8pt),
  radius: 2pt,
  width: 100%,
)[
  #set par(justify: false)
  #text(size: 8.35pt)[*Reproducibility & Open Reference SDK (`Zero PCA`, `Pure-NumPy` or `CUDA`).* All lenses, `240` de-lexicalized alignment prompts, prebuilt `Qwen2.5-0.5B` / `SmolLM-135M` quantized runners, `SupervisedMultiObserver` calibration, `ManifoldGuard` + `cayley_rotation` benchmarks, and the 7-tab interactive word-ribbon web workbench ship in `code/packages/llm-cartography` (built on `multiobserver` with native CPU/CUDA backends and `statedrive`). Run `python3 code/packages/llm-cartography/examples/02_alignment_deception_and_attack_defense.py` out-of-the-box with `numpy` alone, or launch `llm-cartography ui` (`just cartography`) and regenerate SVGs (`matplotlib`) via `python3 papers/extras/alignment_figures/generate_alignment_figures.py`.]
]

#render-bib()
