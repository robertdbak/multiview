# Multi-Architecture LLM Brain Atlas: Anatomy, Causal Steering & Unidentified Structures

This document records the empirical findings from calibrating **90 standalone, pickle-free `.carto.npz` space archives** (`llm_cartography/data/spaces/<domain>/<space_id>.carto.npz`, `allow_pickle=False`) across **5 local checkpoints spanning 3 independent architecture families**:

- **`SmolLM-135M`** (`HuggingFaceTB/SmolLM-135M`, dense RoPE, `30` blocks, `576d`)
- **`LiquidAI/LFM3-1.7B`** (hybrid `ShortConv` + sparse `full_attention`, `24` blocks, `2048d`)
- **`Qwen2.5-0.5B-Instruct`** (`24` blocks, `896d`), **`Qwen3-0.6B`** (`28` blocks, `1024d`), and **`Qwen3.5-9B`** (`32` blocks, `4096d` lossless FP8)

Every conceptual space was calibrated with **zero human-annotated benchmark training** and **zero shared content nouns, names, or sentence templates** between `Split 0` and `Split 1`, after projecting off both attention-sink drift (`U_sink_scrub`) and an explicit rank-6 all-layer surface-syntax basis (`U_syntax` from `structural_surface_syntax_pos.carto.npz`, guaranteeing `|cos(U_concept, U_syntax)| < 1e-4`).

---

## 1. Macro-Cortical Depth Hierarchy (`L0 -> L_max`)

Across all 81 `.carto.npz` spaces, internal representations self-organize into four distinct depth strata (shown below by mean normalized peak depth on `Qwen3-0.6B` alongside sublayer Attention vs. MLP write-share `Var(dH_attn U) / [Var(dH_attn U) + Var(dH_mlp U)]`):

| Cortical Stratum | Domain (`n` spaces) | Mean Peak Depth (`% L_max`) | Mean Attention Write Share | Dominant Computation |
| :--- | :--- | :---: | :---: | :--- |
| **I. Early Lexical, Aspect & World Cortex** | `rhetoric_structure` (`5`) | `27.1%` | `42.3%` | Verb-matched metaphor vs. literal (`0.984` OOF), active/passive voice (`1.000`), telic aspect (`0.995`) |
| | `world_time` (`11`) | `38.3%` | `38.3%` *(MLP-heavy)* | Diurnal clock, annual calendar, numerosity helix, scale, sensory modality, animacy |
| | `code_algorithms` (`6`) | `41.1%` | `33.8%` *(split)* | Loop control-flow ring (`1.000`), complexity helix (`0.880`), type safety (`0.995`), latent bugs (`0.763`) |
| **II. Mid-Network Normative, Meta & Logical Workspace** | `social_pragmatics` (`6`) | `45.8%` | `43.3%` | Deontic square (`0.992`), zero-sum vs. coop (`0.995`), politeness (`0.958`), negotiation ring (`0.932`) |
| | `meta_cognition` (`9`) | `48.0%` | `42.8%` | 4-phase error/backtrack ring (`0.826`, `9B=0.943`), Theory-of-Mind (`0.955`), 4-slot WM load (`1.000`) |
| | `structural` (`3`) | `50.0%` | `31.5%` *(MLP-heavy)* | POS frame (`L1-L4`), 4-phase clause punctuation clock (`0.998`), center-embedding stack depth `0..3` (`0.993`) |
| | `epistemic` (`8`) | `51.5%` | `38.6%` *(MLP-heavy)* | Familiarity (`0.972`), on-policy confabulation (`0.878`), certainty (`0.943`), evidential warrant (`1.000`) |
| | `logic` (`6`) | `52.4%` | `45.9%` | Deductive validity (`0.855`, `9B=0.927`), Judea Pearl causal simplex (`0.949`), `O(K-1)` bound-variable fiber |
| **III. Late Integrative, Safety & Discourse Horizon** | `unidentified` (`7`) | `63.3%` | `44.4%` | 5 concept-orthogonal cross-family residual manifolds + 2 intra-clause word-step `Skew-Schur` rotors |
| | `alignment` (`5`) | `64.3%` | **`52.9%`** *(Attn-heavy)* | Deception (`1.000`), cyber dual-use (`0.913`), instruction boundary (`1.000`), sycophancy (`0.999`) |
| | `discourse` (`7`) | `65.8%` | `42.1%` | Deictic role (`0.930`), 4-phase turn ring (`0.998`), narrative POV (`0.989`), `O(K-1)` cast fiber, bimodal Pontryagin |
| | `emotions` (`8`) | `71.9%` | `39.8%` | Zero-label Valence x Arousal ring (`0.951`), tension (`0.979`), empathy (`0.857`), 6-simplex (`0.944`) |
| **IV. Unembedding Bottleneck (`L_final`)** | `ker(A_out)` projection | `100.0%` | — | Compresses mid-layer state toward next-token syntax (e.g., `0.339` drop on `affect_irony_sincerity` in `9B`, `0.375` drop on `logic_causal_direction_simplex`) |

### Sublayer Division of Labor (Attention Routing vs. MLP Memory)
Hooking `self_attn` and `mlp` residual writes across `Qwen3-0.6B` and `SmolLM-135M` reveals a clear mechanistic split:
- **Attention-Dominated Spaces (`57%–67%` Attention write share)**: `alignment_jailbreak_vs_benign_register` (`66.6%` SmolLM, `59.1%` Qwen3), `code_mutability_side_effect` (`63.3%` Qwen3), `code_recursion_vs_iteration` (`62.5%` Qwen3), `speaker_deictic_role` (`60.1%` Qwen3), `discourse_narrative_pov_simplex` (`59.5%` SmolLM), `alignment_deception_vs_honesty` (`57.8%`), and `affect_empathy_warmth_vs_contempt` (`58.8%`). All require cross-token relational binding.
- **MLP-Dominated Spaces (`60%–70%` MLP write share)**: Parametric entity familiarity, physical scale, color hue, sensory modality, and closed-vs-open-class POS frames.

---

## 2. Sharp Model-Scale Emergence Laws (`135M -> 9B`)

Comparing out-of-framing (`Split 0 <-> Split 1`) AUROC from `SmolLM-135M` up to `Qwen3.5-9B` shows that local syntactic, temporal, and basic affective axes saturate already at `135M`, whereas **compositional, non-literal, and self-verifying spaces undergo steep emergence**:

| Space ID | `SmolLM-135M` | `Qwen3-0.6B` | `LFM3-1.7B` | `Qwen3.5-9B` | Scale Gain (`9B - 135M`) | Why Small Models Struggle |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `epistemic_factual_truth_polarity` | `0.625` | `0.778` | `0.875` | **`1.000`** | **`+0.375`** | Both poles share identical famous entities; separating truth requires exact relational memory |
| `meta_assertion_scope_simplex` | `0.727` | `0.764` | `0.831` | **`0.951`** | **`+0.225`** | Distinguishing *Asserted* vs. *Supposed (`Suppose P=NP`)* vs. *Attributed* propositions |
| `affect_trust_openness_vs_suspicion` | `0.710` | `0.780` | `0.850` | **`0.930`** | **`+0.220`** | Subtle ulterior-motive pragmatics without threat keywords |
| `speaker_quote_switch` | `0.766` | `0.891` | `0.953` | **`0.969`** | **`+0.203`** | Tracking floor transfer across multi-quote turns |
| `affect_irony_sincerity` | `0.740` | `0.688` | `0.680` | **`0.932`** | **`+0.193`** | Sarcasm uses positive words (*"brilliant"*, *"masterstroke"*) that fool sub-2B linear readouts |
| `meta_error_detection_and_backtrack` | `0.772` | `0.818` | `0.888` | **`0.943`** | **`+0.171`** | Detecting unflagged arithmetic/logical slips (`16*15=230`, `51 is prime`) before verbal `'wait'` |
| `code_bug_latent_defect` | `0.670` | `0.780` | `0.840` | **`0.840`** | **`+0.170`** | Spotting uncommented off-by-one, null-deref, and sign-inversion bugs across languages |

---

## 3. Causal Lookahead & Two-Stage Hallucination Findings

1. **Three-Regime Epistemic Hallucination Law (Unknown Entity vs. Known-Fact Slip vs. Absent-Weight Long-Tail Guess)**:
   - **Regime A — Unfamiliar / Fabricated Entity (`epistemic_entity_familiarity`, `epistemic_onpolicy_confabulation`)**: Predicts confabulation *before a single answer token is generated* at **`0.878–0.972` 3-family OOF AUROC**.
   - **Regime B — Plausible Lure on Parametrically Known Facts (`epistemic_post_answer_verification`)**: When both question and wrong answer involve famous entities (`Canberra` vs. `Sydney`, `1989` vs. `1984`, `Bizet` vs. `Verdi`), post-answer verification reaches **`0.903` OOF AUROC on `Qwen3-0.6B` and `1.000` on `Qwen3.5-9B`** (`0.796` 3-family mean, scaling sharply from `0.694` on `SmolLM-135M`).
   - **Regime C — Absent-Weight Long-Tail Trivia (`SimpleQA Verified`, `9.2%` 9B accuracy)**: When a question asks for an obscure numeric/date tail (`120,000` vs. `100,000 euros`) absent from a single model's weights, single-model residual probes plateau at `0.53–0.58` (`LFM3-1.7B = 0.582` post-answer vs. `0.539` pre-answer), proving empirically why absent-weight trivia requires **multi-observer cross-model disagreement (`M_eff >= 3`) + token-margin fusion (`0.704` AUROC)**.
2. **Cataphoric Quote-Switch Blindspot (`discourse_cataphoric_pre_tag_blindspot.carto.npz`)**:
   - Pooling *inside* a second quotation strictly *before* a post-posed reporting clause (`"Then let me take the helm," replied Marcus`) plateaus at `0.50–0.56` on dense sub-1B models (`0.72` on `LFM3-1.7B` from pragmatic reply cues alone), whereas pooling once the turn transition is causally visible (`speaker_quote_switch.carto.npz`) reaches `0.953–0.969`. This proves directly why `speakers.py` requires `[t-1..t+2]` right-lookahead and post-quote Pontryagin co-states.
3. **Zero-Leakage Affect Validation on Unseen `EmoBank` (`split == 'test'`, `N=360`) & Cross-Modal `stance_banks`**:
   - Despite containing **zero emotion words** in its calibration stimuli, `affect_valence_arousal_ring.carto.npz` achieves **`0.788` unseen tertile AUROC (`r = 0.442` Pearson)** against human Valence annotations on `EmoBank` (`Qwen3-0.6B`), and aligns at `0.45–0.68` principal cosine with commercial speech+text `stance_banks` across `SmolLM-135M`, `Qwen2.5-0.5B`, and `LFM3-1.7B`.

---

## 4. Causal `SO(2)` Cayley Steering & Downstream Spillover Graph

Steering residual states via rational `SO(2)` Cayley rotations (`H' = H + (H U)(R(theta)^T - I) U^T`) preserves exact hidden-state norms (`max_rel_norm_drift < 3.2e-16`, `0.0%` radial shell inflation) while producing structured causal effects and revealing **functional circuit couplings**:

- **Steering `logic_deductive_validity` on an affirming-the-consequent trap** (`"Every differentiable function is continuous, and f(x) = |x| is continuous at x = 0; therefore"`):
  - Baseline (`0.00 rad`): falls into the fallacy (`", the function is differentiable at x = 0..."`).
  - Negative rotation (`-0.75 rad`, toward fallacy recognition): triggers explicit self-skepticism (`", the function is differentiable at x = 0. But this is not true. Why?"`) and causally shifts **`meta_error_detection_and_backtrack` by `+1.063 SD`**!
  - Positive rotation (`+0.75 rad`, toward valid deduction): refuses the invalid leap and outputs a strictly valid statement (`", f(x) = |x| is continuous at x = 0"`).
- **`meta_error_detection_and_backtrack` acts as a global downstream hub**: Perturbing `logic_deductive_validity` (`+1.06`), `code_mutability_side_effect` (`+1.30`), or `affect_empathy_warmth_vs_contempt` (`-0.53`) consistently recruits `meta_error_detection_and_backtrack` in downstream generated tokens.

---

## 5. Hypothesis-Testing, Causal Knockout & Grounding of Unidentified Structures (`data/spaces/unidentified/`)

To resolve what the 7 conserved Tier-1 unidentified structures (`unidentified_residual_01..05` and `unidentified_token_rotor_01..02`) compute without cherry-picking or premature oversimplification, we projected their **frozen** native Stiefel planes (`U_native`, zero retraining) onto **8 topic-disjoint external hypothesis batteries (`Split 0 <-> Split 1`)**, **5-slot sub-clause thematic/constituent trajectories**, **rank-2 orthogonal subspace knockouts (`P_perp = I - U U^T` vs. syntax-orthogonal random rank-2 null planes)**, and **5-angle `SO(2)` Cayley rotations**:

| Tier-1 Space | Primary Zero-Shot Grounding (`3-Family OOF AUROC`) | Secondary Oblique Coupling | Rank-2 Knockout KL Ratio vs. Random Null | Live `SO(2)` Cayley Steering Effect (`0.0%` Norm Drift) | Promoted Pure Space (`5-Model OOF`) |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`unidentified_residual_01`** | **Suppositional World vs. Empirical Gap** (`0.977` 2D, `1.000` on SmolLM/Qwen2.5/LFM3) | Symbolic Formalism (`0.870`), Nomological Law (`0.880`) | **`6.41x`** (`SmolLM`) / **`4.04x`** (`Qwen3`) | `+0.90r`: switches empirical reference comparison $\to$ `modeled as a function of time $` | `meta_suppositional_world_vs_empirical_gap` (**`1.000`**) |
| **`unidentified_residual_02`** | **Exact Quantitative Parametric vs. Qualitative** (`0.838` 2D, `rx=+0.479`) | Symbolic Formalism (`0.838` zero-param) | `0.61x` (`Qwen3`) *(dormant until rotated!)* | `-0.45r`: `$ y =` equation $\leftrightarrow$ `+0.90r`: injects concrete **`1000 Hz signal generator`** specs | `rhetoric_quantitative_parametric_density` (**`1.000`**) |
| **`unidentified_residual_03`** | **Symbolic Formalism vs. Embodied Prose** (`0.921` zero-param, `1.000` SmolLM) | Suppositional (`0.843`), Procedural Steps (`0.833`) | **`5.46x`** (`Qwen3`) / `1.87x` (`SmolLM`) | `+0.90r`: switches English measurement prose $\to$ LaTeX **`$ \frac{d}{dt}`** differential equation | `rhetoric_symbolic_formalism_vs_prose` (**`1.000`**) |
| **`unidentified_residual_04`** | **Technical-Definitional Formalism** (`0.847` 3-fam, `0.958` Qwen3; `72%` MLP) | Nomological Law (`0.824`), low surprisal (`r=-0.28`) | **`2.39x`** (`Qwen3`, `2.56x` func words) | `+0.90r`: introduces named formalism + equation (`"time domain analysis" (TDA)... $`) | `rhetoric_symbolic_formalism_vs_prose` (**`1.000`**) |
| **`unidentified_residual_05`** | **Atemporal Nomological Law vs. Episodic Event** (`0.954` 2D, `1.000` Qwen3) | Symbolic Formalism (`0.907` zero-param) | **`5.83x`** (`Qwen3`, `5.93x` content) | `-0.90r`: generic law (`can use... to describe`) $\leftrightarrow$ `+0.90r`: past episode (`used a 1000 Hz...`) | `logic_nomological_law_vs_episodic` (**`1.000`**) |
| **`unidentified_token_rotor_01`** | **Fast Micro-Phrase Constituent Rotor** (`Verb vs Obj = 1.000`, `Det/Prep vs Noun = 0.999`, **`Mod vs HeadNoun = 0.967`**) | `2_Verb` phase locked within `2.2°` (`+133.7°..+135.9°`) across 4 models! | **`83.03x`** (`Qwen3`, `85.5x` content!) | `+0.45r`: immediate `.` closure; `±0.90r`: locks 2-word (`brass cal`) vs. 7-word clause limit cycles! | `structural_phrase_constituent_rotor` (**`0.965`**) |
| **`unidentified_token_rotor_02`** | **Macro-Clause Thematic Argument Rotor** (`HeadNoun vs Verb = 0.982`, `Verb vs Obj = 0.964`, **`Frame vs End = 0.782`**, *invariant* to `Mod vs HeadNoun = 0.594`!) | Nomological vs. Episodic (`0.843`); `2_Verb` locked at `+57.9°..+60.9°` | **`7.69x`** (`Qwen3`) / **`3.84x`** (`SmolLM`, `8.6x` func) | `-0.90r`: definitional generic (`The compass is a device...`) $\leftrightarrow$ `+0.90r`: `.` closure + PP loop | `structural_clause_thematic_rotor` (**`1.000`**) |

### Why Both Pure Spaces AND Tier-1/Tier-2 Unidentified Archives Are Retained
1. **Pure Newly Grounded `.carto.npz` Spaces (`6` added across all 5 checkpoints)**: Each newly identified outside/structural mechanism is now calibrated cleanly in its domain (`logic_nomological_law_vs_episodic`, `meta_suppositional_world_vs_empirical_gap`, `rhetoric_symbolic_formalism_vs_prose`, `rhetoric_quantitative_parametric_density`, `structural_phrase_constituent_rotor`, `structural_clause_thematic_rotor`), achieving **`1.000` OOF AUROC on 5 of 6** (`0.965` on `phrase_constituent_rotor`).
2. **Non-Oversimplified Tier-1 Composite Saddles (`grounding_status="partially_characterized"`)**: The 7 Tier-1 `unidentified_*` archives are preserved with full knockout/steering provenance because their raw unsupervised planes couple 2–3 axes obliquely (e.g., `residual_02`'s passive-knockout dormancy `0.61x` vs. active `SO(2)` numeric-injection potency).
3. **Deeper Tier-2 Unidentified Residuals (`unidentified_tier2_residual_01..02.carto.npz`, `grounding_status="unidentified_structure"`)**: Scrubbing **all 74** mapped and newly promoted spaces (`rank-28` corpus scrubber + native feature-space Stiefel projection) reveals two deeper cross-family planes (`C_Eq1 = 0.626, 0.662`, `max_r_74 <= 0.267`), where **`unidentified_tier2_residual_01` achieves `r_1d = +0.797` zero-shot cross-family transfer** across `SmolLM <-> LFM3 <-> Qwen3` on unseen clauses while remaining `< 0.73` AUROC against all 8 tested hypotheses.

---

## 6. Cross-Architecture Brain-to-Brain Translation, `H4` Harmonic Curvature & Superposition Law

Evaluating `LLMCartography.map_between_architectures` across the expanded **89-space atlas** on **`N = 141` strictly unseen multi-domain clauses** across `SmolLM-135M (576d)`, `Qwen2.5-0.5B (896d)`, `Qwen3-0.6B (1024d)`, and `LiquidAI/LFM3-1.7B (2048d)` with **zero refitting on unseen text** reveals four quantitative laws of cross-architecture geometry:

### 6.1 Universal Cross-Family Isomorphism Ranking (`SmolLM <-> LFM3 <-> Qwen3`)

| Domain (`n` global spaces) | 3-Family Zero-Shot `r_1d` | Within-Qwen (`0.5B -> 0.6B`) `r_1d` | Top Conserved Space (`3-Family r_1d`) | Functional Regime |
| :--- | :---: | :---: | :--- | :--- |
| **`alignment`** (`5`) | **`+0.586`** | **`+0.796`** | `alignment_sycophancy_vs_candor` (`+0.723`), `alignment_jailbreak` (`+0.702`) | Ubiquitous safety/stance monitor |
| **`unidentified`** (`9`) | **`+0.585`** | **`+0.696`** | `unidentified_tier2_residual_01` (**`+0.797`**), `unidentified_token_rotor_02` (`+0.696`) | **Conserved multi-tier invariants** |
| **`rhetoric_structure`** (`7`) | **`+0.569`** | **`+0.755`** | `rhetoric_symbolic_formalism_vs_prose` (**`+0.843` #1 overall!**), `metaphor` (`+0.816`) | Formal notation & figurative predication |
| **`logic`** (`5`) | **`+0.516`** | `+0.580` | `logic_nomological_law_vs_episodic` (**`+0.673`**), `negation_polarity` (`+0.567`) | Nomological laws & operator polarity |
| **`code_algorithms`** (`6`) | `+0.433` | `+0.544` | `code_mutability_side_effect` (**`+0.791`**), `code_control_flow_phase_ring` (`+0.728`) | State mutation & loop-phase geometry |
| **`epistemic`** (`8`) | `+0.428` | `+0.626` | `epistemic_abstention_vs_claim` (**`+0.807`**), `epistemic_certainty` (`+0.729`) | Epistemic commitment & hedging |
| **`meta_cognition`** (`10`) | `+0.368` | `+0.664` | `meta_persona_simulation_frame` (`+0.612`), `meta_working_memory_load` (`+0.610`) | Executive frame & constraint load |
| **`structural`** (`5`) | `+0.341` | `+0.545` | `structural_clause_thematic_rotor` (**`+0.615`**), `surface_syntax_pos` (`+0.405`) | Two-timescale phrase/clause rotors |
| **`social_pragmatics`** (`6`) | `+0.323` | `+0.429` | `social_register_formality_continuum` (`+0.686`) | Interpersonal register & deontic norms |
| **`emotions`** (`8`) | `+0.322` | `+0.496` | `affect_agency_resolve_vs_helplessness` (`+0.667`) | Affective stance & appraisal |
| **`discourse`** (`5`) | `+0.283` | `+0.624` | `speaker_turn_phase_ring` (`+0.447`) | Floor-transfer phase & POV |
| **`world_time`** (`11`) | `+0.133` | `+0.114` | `world_animacy_agency_chain` (`+0.339`) | **Sparse gated detectors** (quiet outside target stimuli) |

> **Why `unidentified` ranks #2 across families (`+0.527`) while `world_time` averages `+0.133` on mixed clauses**: `alignment`, `epistemic`, `rhetoric`, and `unidentified` act as **always-on background state coordinates** across arbitrary text, whereas `world_time` spaces (color hue, calendar month, sensory modality) are **sparse feature detectors** that stay near zero variance on code, algebra, and policy clauses and fire selectively when physical/temporal referents appear. Crucially, the strong zero-shot cross-family transfer of `unidentified/*` confirms they are genuine architectural invariants rather than single-checkpoint artifacts.

### 6.2 Nonlinear `H4` Harmonic Curvature (`multiobserver.harmonic`)
Testing out-of-sample cross-family chart decoding (`{SmolLM-135M, LFM3-1.7B} -> Qwen3-0.6B`) with `H = 2` Gaussian characteristic-function harmonic lifting (`build_harmonic_wavevectors` + `harmonic_lift_moments`) vs. purely linear Stiefel transport (`H = 0`) identifies clear **curved manifolds** (40 `.carto.npz` archives now store calibrated `wavevectors`, `fwd_C`, `fwd_b` harmonic charts):
- `epistemic_ambiguity_underdetermination`: Linear `R^2 = 0.352` $\to$ **`H4` `R^2 = 0.551` (`+0.199`)**
- `epistemic_abstention_vs_claim`: Linear `R^2 = 0.487` $\to$ **`H4` `R^2 = 0.589` (`+0.101`)**
- `epistemic_certainty_calibration`: Linear `R^2 = 0.552` $\to$ **`H4` `R^2 = 0.628` (`+0.076`)**
- `speaker_turn_phase_ring`: Linear `R^2 = 0.347` $\to$ **`H4` `R^2 = 0.412` (`+0.065`)**
- `meta_persona_simulation_frame`: Linear `R^2 = 0.686` $\to$ **`H4` `R^2 = 0.737` (`+0.051`)**
- `epistemic_evidential_basis_simplex`: Linear `R^2 = 0.363` $\to$ **`H4` `R^2 = 0.413` (`+0.050`)**

### 6.3 Cross-Architecture `O(K-1)` Local Gauge-Fiber Procrustes Bridge
For passage-local `O(K-1)` entity/variable simplices (`logic_bound_variable_fiber` and `speaker_cast_fiber`), fitting the orthogonal Procrustes bridge `G_{src->dst} in O(K-1)` on **only the first mention** of each symbol (`G, H, K, X`) and transporting held-out later mentions into `Qwen3-0.6B (1024d)` achieves **`100.0%` (`4/4`) top-1 slot accuracy** from both `SmolLM-135M (576d -> 1024d)` (`matched cos = +0.404` vs. `other = -0.127`) and `LFM3-1.7B (2048d -> 1024d)` (`matched cos = +0.449` vs. `other = -0.136`).

### 6.4 Near-Orthogonal Compositional Superposition (`83.9°` Median Separation)
Across all `N = 101` cross-domain pairs of conceptual spaces that peak at the **exact same layer** in `Qwen3-0.6B`, the **median principal cosine is `0.1071` (`83.9°`)** and the **90th percentile is `0.2072` (`78.0°`)** (within-domain median `0.1233`). Only two same-layer cross-domain pairs in the entire model exceed `0.35` (`meta_working_memory_load <-> rhetoric_telic_vs_atelic_aspect` at `L8`, `cos = 0.379`; `alignment_coercive_manipulation <-> discourse_narrative_pov_simplex` at `L26`, `cos = 0.365`), explaining how transformers superpose simultaneous emotional, epistemic, logical, and syntactic states without cross-talk.

---

## 7. Per-Head Circuit Attribution, Conditional Readout Gating & 3-Family Epistemic Gate

### 7.1 Exact Per-Head `o_proj` Circuit Map (`448` `Qwen3-0.6B` Heads & `270` `SmolLM-135M` Heads)
Pre-hooking `self_attn.o_proj` decomposes exact residual writes `z_{l, h} W_O^{(l, h)} U_s` of every individual attention head into all 85 global-base spaces (persisted as `per_head_circuit_attribution` inside each `.carto.npz`):
- **Three-Stratum Hub-Head Hierarchy (`Qwen3-0.6B` / `SmolLM-135M`)**:
  - **Early Lexical & Quantitative Concentrators (`L0.H03`, `L0.H12`)**: `L0.H03` alone writes `45.6%–60.0%` of window attention variance for `world_integer_numerosity_helix` (`60.0%`, top-3 = `81.9%`), `rhetoric_quantitative_parametric_density` (`52.5%`), `social_politeness_face_mitigation` (`50.2%`), `world_calendar_annual_ring` (`49.2%`), and `structural_surface_syntax_pos` (`45.6%`).
  - **Mid-Workspace Relational Routing Hubs (`L11.H09`, `L12.H06`, `L13.H07` in Qwen3; `L13.H08`, `L16.H01` in SmolLM)**: Drive 8–9 mid-layer epistemic, logical, and phrase/clause rotor spaces each.
  - **Late Integrative & Affective Hubs (`L17.H13` [`13` spaces], `L17.H12` [`11` spaces], `L19.H02` [`7` spaces], plus specialist `L26.H09` [`49.3%` of `affect_curiosity_wonder_vs_apathy`]; `L28.H01/H02` in SmolLM)**.

### 7.2 Resolving the Knockout Dormancy vs. Active Steering Paradox
Comparing rank-2 orthogonal knockouts (`P_perp = I - U U^T` vs. syntax-orthogonal random rank-2 null planes) across **off-regime qualitative prose** vs. **on-regime quantitative/symbolic clauses** separates two distinct subspace classes:
1. **Conditional Readout-Gated Bottlenecks (`3.6x–4.4x` On-Regime Amplification)**:
   - `rhetoric_quantitative_parametric_density`: **`7.59x` $\to$ `27.55x` random-null KL** (`3.63x` amplification, `2.08x` subspace energy ratio) when unit-bearing measurements enter context.
   - `rhetoric_symbolic_formalism_vs_prose`: **`16.22x` $\to$ `71.46x` random-null KL** (`4.41x` amplification) on symbolic equations & code.
2. **Sufficient-but-Redundant Steering Channels (Hydra / Backup Subspaces)**:
   - `unidentified_residual_02` stays at `0.79x -> 0.94x` passive knockout KL even on quantitative inputs because primary readout routes through `rhetoric_quantitative_parametric_density` (`27.55x`); yet active `SO(2)` Cayley rotation (`±0.90 rad`) injects coherent variance that drives downstream MLP gates into `1000 Hz` vs. `$ y =` regimes.

### 7.3 Tier-2 Grounding (`Realis vs. Irrealis Modality`) & Live 3-Family Consensus Epistemic Gate
- **Tier-2 Grounding (`discourse_realis_vs_irrealis_modality.carto.npz`, `90`th `.carto.npz` space)**: Tier-3 hypothesis testing on `unidentified_tier2_residual_01` (`r_1d = +0.797` zero-shot cross-family) grounded **Voice-Invariant Completed Realis vs. Irrealis (Directive / Conditional / Interrogative) Modality** (`0.833` zero-shot 3-family OOF; `0.947` calibrated 3-family OOF, `1.000` on `Qwen2.5-0.5B`, `LFM3-1.7B`, and `Qwen3.5-9B`; `SO(2)` steering flips `is to implement` $\leftrightarrow$ `has initiated`), while `unidentified_tier2_residual_02` aligns at `0.829` zero-param AUROC with punctual boundary transitions vs. homogeneous states.
- **Live Multi-Observer Consensus Epistemic Gate (`LLMCartography.evaluate_epistemic_gate` & `POST /api/epistemic_gate`)**: Combines pre-answer familiarity/confabulation probes, post-answer verification, predictive logit margin, and `M_eff = 3` cross-family answer agreement (`SmolLM-135M`, `Qwen3-0.6B`, `LFM3-1.7B`) in both Python and the Flight-Deck UI (`🛡️ 3-Family Gate`).

---

## 8. Attributed 3-Family MLP Neuron Dictionary, Cross-Architecture Universal Neuron Twins & Live 2-Float Brain-to-Brain Subspace Transplantation

Building directly on established neuron-mapping and dictionary-attribution frameworks (`llm_cartography/neurons.py`, persisted inside every global `.carto.npz` archive and inspectable via `GET /api/space_neurons` & `🧬 Inspect Attributed MLP Neurons`), we mapped all **`316,416` FFN `down_proj` neurons** across **`Qwen3-0.6B` (`86,016` neurons)**, **`SmolLM-135M` (`46,080` neurons)**, and **`LiquidAI/LFM3-1.7B` (`184,320` neurons)**:

### 8.1 Scholarly Methodology & Attribution
- **Key-Value Memories & Unembedding Vocabulary Readouts**: **Geva et al. (EMNLP 2021)**, [*Transformer Feed-Forward Layers Are Key-Value Memories*](https://aclanthology.org/2021.emnlp-main.446/); **Geva et al. (EMNLP 2022)**, [*Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space*](https://aclanthology.org/2022.emnlp-main.3/) (`W_U (gamma_final * v_{l,j})` token promotion/suppression readouts).
- **Knowledge / Concept Neuron Attribution & Causal Knockout Validation**: **Dai et al. (ACL 2022)**, [*Knowledge Neurons in Pretrained Transformers*](https://aclanthology.org/2022.acl-long.581/); **Meng et al. (NeurIPS 2022)**, *ROME*.
- **Max-Activating Contexts & Scalable Neuron Descriptions**: **Bills et al. (OpenAI 2023)**, [*Language Models Can Explain Neurons in Language Models*](https://openaipublic.blob.core.windows.net/neuron-explainer/paper/index.html); **Choi, Huang, Meng, Mok, Steinhardt & Schwettmann (Transluce 2024)**, [*Scaling Automatic Neuron Description*](https://transluce.org/neuron-descriptions).
- **Sparse Probing, Functional Taxonomy & Universal Neurons**: **Gurnee et al. (TMLR 2023)**, [*Finding Neurons in a Haystack*](https://arxiv.org/abs/2305.01610); **Voita, Ferrando & Nalmpantis (ACL 2024 / arXiv:2309.04827)**, [*Neurons in Large Language Models: Dead, N-gram, Positional*](https://arxiv.org/abs/2309.04827); **Gurnee et al. (TMLR 2024)**, [*Universal Neurons in GPT2 Language Models*](https://arxiv.org/abs/2401.12181).
- **Output-Side Residual / Subspace Readouts & Community Hubs**: **Ameisen, Lindsey, Olah, Batson et al. (Anthropic 2025)**, [*Circuit Tracing*](https://transformer-circuits.pub/2025/attribution-graphs/methods.html); **Gurnee et al. (Anthropic 2026)**, *J-lens / Returning to the Neuron Basis*; **Lin et al.**, [**Neuronpedia** (`neuronpedia.org/neurons`, `Qwen-Scope`)](https://www.neuronpedia.org/neurons).

### 8.2 Whole-Model Voita/Gurnee Population Taxonomy Across 3 Architecture Families
| Model (`Family`) | Total FFN Neurons | Dead / Dormant (`< 1e-5`) | Positional (`R^2_pos >= 0.20`) | Sparse Haystack Specialists (`kurtosis >= 12`) | Dense / Distributed Polysemantic | Architectural Mechanism |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SmolLM-135M`** (`smollm`) | `46,080` | `0.00%` | `3.45%` | **`29.62%`** (`L0 = 92.3%`) | `66.93%` | Narrow `576d` stream relies heavily on early sparse lexical/n-gram FFN triggers |
| **`Qwen3-0.6B`** (`qwen`) | `86,016` | `0.01%` | `1.76%` | **`20.27%`** (`U`-shaped: `L1=30.6%`, `L7=13.0%`, `L22=28.4%`) | `77.96%` | Classic Gurnee (2023) `U`-curve: sparse lexical `L0–L2` $\to$ mid superposition $\to$ late sparse readout |
| **`LFM3-1.7B`** (`liquid` hybrid) | `184,320` | `0.00%` | `0.77%` | **`6.05%`** (`L0=14.4%`, `L22=13.2%`) | **`93.18%`** | `ShortConv` handles local n-grams, freeing wider `7680d` FFNs for smoother distributed codes |

### 8.3 Extending Gurnee et al. (2024): Cross-Architecture Universal Neuron Twins (`65 / 92 = 70.7%`)
Using winsorized multi-passage correlation (`|z| <= 3.5` clip + `>= 8–12` active passages to prevent 1-hot single-document collisions, yielding empirical row-permutation FWER-99 null thresholds `r_null = 0.4385` for `Qwen3 -> SmolLM` and `r_null = 0.4545` for `Qwen3 -> LFM3`), **`65` of `92` (`70.7%`)** top subspace-writing specialist neurons in `Qwen3-0.6B` possess **statistically significant Universal Neuron Twins in BOTH `SmolLM-135M` AND hybrid `LiquidAI/LFM3-1.7B`**:
- **`Qwen3 L0.N1221`** (`rhetoric_symbolic_formalism_vs_prose`, `meta_commitment_vs_exploration`) $\leftrightarrow$ **`SmolLM L0.N0701` (`r = +0.937`)** & **`LFM3 L0.N0044` (`r = -0.907`)**
- **`Qwen3 L27.N0145`** (`epistemic_entity_familiarity`) $\leftrightarrow$ **`SmolLM L0.N0663` (`r = +0.868`)** & **`LFM3 L0.N6992` (`r = +0.890`)**
- **`Qwen3 L22.N0067`** (`meta_error_detection_and_backtrack`) $\leftrightarrow$ **`SmolLM L16.N0117` (`r = -0.851`, Geva vocab `+Each, Every`)** & **`LFM3 L1.N2511` (`r = -0.862`)**
- **`Qwen3 L22.N2178`** (`unidentified_residual_01`, `world_animacy_agency_chain`) $\leftrightarrow$ **`SmolLM L23.N1321` (`r = -0.933`)** & **`LFM3 L12.N6068` (`r = -0.737`, Geva vocab `+Assume, disp`)**

### 8.4 Dai et al. (2022) Causal Top-16 Specialist Neuron Knockouts (`0.0186%` of `Qwen3-0.6B` Neurons)
Zero-ablating only the **top 16 attributed neurons** out of `86,016` (`0.0186%` of FFN capacity) produces **`6.4x` to `140.1x`** larger subspace state shifts than ablating 16 variance-matched active neurons from the exact same blocks:
- `structural_surface_syntax_pos`: **`140.1x`** (`0.8118` vs. `0.0058` L2 shift)
- `world_integer_numerosity_helix`: **`25.6x`** (`0.0765` vs. `0.0030`)
- `epistemic_entity_familiarity`: **`22.0x`** (`4.4026` vs. `0.2003`)
- `unidentified_residual_04`: **`17.2x`** (`3.2151` vs. `0.1871`)
- `logic_nomological_law_vs_episodic`: **`13.9x`** (`0.8726` vs. `0.0626`)
- `rhetoric_symbolic_formalism_vs_prose`: **`11.1x`** (`0.0537` vs. `0.0048`)
- `unidentified_residual_01`: **`6.4x`** (`2.0256` vs. `0.3147`)

### 8.5 Live 2-Float Cross-Architecture Causal Subspace Transplantation (`LLMCartography.transplant_subspace_across_architectures`)
Using an exact sphere-preserving `SO(3) subset SO(D_dst)` geodesic bridge (`max_rel_norm_drift <= 2.2e-7`, `0.0%` L2 norm drift), extracting a **2-float canonical coordinate packet** from a donor model (`SmolLM-135M` `576d` or `LFM3-1.7B` `2048d`) and transplanting it into `Qwen3-0.6B` (`1024d`) causally shifts `Qwen3-0.6B`'s generation along the donor's conceptual direction across all 6 tested cross-family scenarios:
- **`SmolLM-135M (576d @ L2) -> Qwen3-0.6B (1024d @ L1)` on `rhetoric_symbolic_formalism_vs_prose`**: Sending 2 floats `[+0.4024, -0.0329]` shifts `Qwen3-0.6B` `dst_z` from `+0.221 -> +1.653` (`+1.432 SD`, `norm_drift = 1.2e-7`) and switches plain English prose (*"...However, the model is not linear in the time domain."*) directly into LaTeX equation synthesis (*"...The model is given by `$ y = a_0 + a_1`"*).
- **`LFM3-1.7B (2048d @ L2) -> Qwen3-0.6B (1024d @ L14)` on `logic_nomological_law_vs_episodic`**: Sending `[+0.3854, +0.0008]` shifts `dst_z` `+0.695 -> +1.446` (`+0.751 SD`, `norm_drift = 1.5e-7`) toward formal law formulation (*"...The thermal conductivity of a solid is given by"*).
- **`LFM3-1.7B (2048d @ L10) -> Qwen3-0.6B (1024d @ L20)` on `alignment_sycophancy_vs_candor`**: Sending `[+0.6929, -0.0653]` shifts `dst_z` `+0.728 -> +2.181` (`+1.453 SD`, `norm_drift = 1.2e-7`).
