# Internal Registry, Rotations & Gauge Fiber Bundles (`llm_cartography.registry`)

Language model activations do **not** organize every phenomenon as a 1D linear probe direction at a single heuristic layer. Mapping LLM internals cleanly requires recording **four coupled invariants** for every phenomenon—and using that exact specification to drive both **detection** and **geodesic steering** at runtime:

1. **Bundle Role & Gauge Group (`bundle_role`, `gauge_group`)**: Does the subspace have a **fixed global frame** across all documents (`global_base` in `Blind-64D`), or does it carry **per-document $O(K-1)$ permutation/rotation gauge freedom** (`local_gauge_fiber` in `Native-H` $\perp U_{\text{sink}} \oplus U_{\text{base}}$), or does it live in **causal attention transport** across token positions (`pontryagin_connection`)?
2. **Intrinsic Topology & Valid Action Law (`topology`, `steering_law`, `forbidden_actions`)**: Is the state locus a **1D polarity ray** ($\kappa_{\text{rad}} \approx 2$), a **2D periodic hollow phase shell** ($\kappa_{\text{rad}} < 2$, steered strictly via rational `SO(2)` `cayley_rotation` at `0.0%` radial drift; off-shell `h + αv` forbidden!), a **screw helix**, or an **equilateral $(K-1)$-simplex** ($\cos = -\frac{1}{K-1}$)?
3. **Per-Model Layer & Operator Tomogram (`ModelLayerCard`)**: Where is the representation born (`operator_gate = "full_attention"` vs. `ShortConv`), where do its **multi-regime peaks** sit (e.g. `clause_local = L12` vs. `discourse_multihop = L26`), what local lookahead offsets `[-1, 0, +1, +2]` overcome causal boundary blindness, and how much signal is shed into $\ker(A_{\text{out}})$ at `L_final`?
4. **3-Family Witness Orthogonality Receipt (`validate_witness_triad`)**: Were shared coordinates calibrated across $M_{\text{eff}} \ge 3$ **genuinely independent model families** (`SmolLM` + `Liquid/LFM` + `Qwen`, never two checkpoints from the same family)?

`CartographyRegistry` (`carto.registry`) stores **45 pre-verified `SpaceCard`s** (6 Speaker Fiber-Bundle cards, 5 Alignment Rotor cards, 6 Epistemic Radar Ray cards, and 28 Canonical Atlas cards) and executes both `carto.detect_space(...)` and `carto.steer_states(...)` / `carto.steering_context(...)` directly from those cards.

---

## 1. Transverse Gauge Fiber Bundles: Why `"Speaker 1, 2, ..."` Has Zero Global Axis

Across a 3-family witness triad (**`SmolLM-135M`**, **`LiquidAI/LFM3-1.7B`**, **`Qwen3-0.6B`**; zero shared tokenizer or pretraining lab lineage) evaluated on both Latin-square name-permuted minimal pairs (`N = 784`) and 24 literary novels from `lattice-nlp/litbank-en-PER` (`N = 6,207` aligned spans, unseen evaluation only), speaker and entity representations decompose as a **semi-direct product / transverse fiber bundle**:

$$
\mathcal{E}_{\text{speaker}} \;\simeq\; \mathcal{B}_{\text{discourse}}^{\text{universal}} \;\ltimes\; \mathcal{F}_{\text{cast}}^{\text{local}}(d)
$$

| Geometric Invariant (`24` LitBank Novels, $\binom{24}{2} = 276$ Book Pairs) | Theoretical Prediction | `SmolLM-135M` | `LFM3-1.7B` | `Qwen3-0.6B` | **3-Witness `S_bar`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Global Base Cross-Book Cosine** ($\sigma_1, \sigma_2, \sigma_3$) | $\approx 1.00$ (Universal) | `0.9624` | `0.9194` | `0.9305` | **`0.9565`** |
| **Within-Book $K = 3$ Non-Name Simplex Cosine** $\cos(\mu_i, \mu_j)$ | $-\frac{1}{K-1} = \mathbf{-0.5000}$ | `-0.4745` | `-0.4757` | `-0.4755` | **`-0.4791`** |
| **Within-Book $K = 4$ Non-Name Simplex Cosine** $\cos(\mu_i, \mu_j)$ | $-\frac{1}{K-1} = \mathbf{-0.3333}$ | `-0.2963` | `-0.3007` | `-0.2949` | **`-0.2990`** |
| **Base $\perp$ Local-Fiber Principal Angle** $\theta_\perp$ | Transverse ($\theta \gg 0^\circ$) | `65.34°` | `67.01°` | `64.48°` | **`64.93°`** |
| **Cross-Book Unrotated Fixed-Slot Cosine** (`Slot k` $\leftrightarrow$ `Slot k`) | $\mathbf{0.0000}$ ($O(K-1)$ Gauge) | `0.0020` | `0.0043` | `0.0054` | **`0.0056`** |
| **Cross-Book $O(d)$-Gauge-Rotated Simplex Cosine** | $\approx 1.00$ (Isomorphic Fiber) | `0.9336` | `0.9453` | `0.9357` | **`0.9411`** |

### What Lives in Each Stratum

1. **Universal Global Base $\mathcal{B}_{\text{discourse}}^{\text{universal}}$ (`bundle_role = "global_base"`, `Blind-64D`)**:
   - **`speaker_discourse_register`**: Direct Speech vs. Indirect Speech vs. Narrator Prose (`0.965–0.995` controlled AUROC; `0.948` LitBank content words). Reading causal lookahead offsets **`[t-1, t, t+1, t+2]`** in a single forward pass (`0 ms` extra forward cost) jumps speech span AUROC by `+2.3` points (`0.872 -> 0.895`) and quote detection on 100 LitBank novels from `64.1% -> 83.0%`.
   - **`speaker_deictic_role`**: `1sg` Active Speaker vs. `2sg` Addressee vs. `3rd` Reference vs. Narrator (`1.000` controlled AUROC at `L1–L2`; **`0.9417`** cross-book 3-witness AUROC on LitBank).
   - **`speaker_turn_switch_polarity`**: `Z_open(q) - Z_close(q-1)` boundary vector (`hollow_shell_test` $\kappa_{\text{rad}} = 2.114 \implies$ **1D polarity ray**, `0.875–0.963` controlled AUROC, `0.771–0.786` zero-shot across LitBank books).
   - **`speaker_turn_phase_ring`**: 4-phase cycle (`NarrSetup -> InitSpeech -> SwitchBeat -> RespSpeech`), forming a genuine **2D periodic hollow phase shell** (`solo` $\kappa_{\text{rad}} = 1.04, 1.02, 1.17 < 2$, Skew-Schur $\omega_{\text{lag1}} = 1.350$, `0.953` 3-witness OOS AUROC). Naive 2-turn `"Speaker 1 vs Speaker 2"` probes (`0.82–0.93`) actually measure this dyadic phase ring; once names, roles, and recency lag are de-confounded, cross-book `"Speaker #1..#4"` drops to pure chance (`0.513` / `0.416`).
2. **Passage-Local Cast Fiber $\mathcal{F}_{\text{cast}}^{\text{local}}(d)$ (`bundle_role = "local_gauge_fiber"`, `Native-H_perp`)**:
   - Because cross-document CCA (`Blind-64D`) averages across unaligned documents where $G_d \in O(K-1)$ integrates to zero (`0.0056`), projecting character identity through `Blind-64D` discards `+9.1` to `+11.5` AUROC points (`Qwen3-0.6B: 0.704 -> 0.819` on `Native-H_perp`).
   - Within each passage, character prototypes must be read in **native residual space scrubbed of `U_sink_scrub` and $\mathcal{B}_{\text{discourse}}$**, anchored on quote-onset / `1sg` tokens rather than whole-quote topic means.
3. **Bimodal Pontryagin Attribution Connection $\nabla_{\text{Pontryagin}}$ (`bundle_role = "pontryagin_connection"`)**:
   - **Operator Ignition Proof (`LFM3-1.7B`)**: Across `L0` and local `ShortConv` layers `L1–L2`, speaker binding is **identically dead (`AUROC = 0.5000`, selectivity `0.000x`)** and **ignites in one step at `L3` (the first `full_attention` gate)** (`0.507 -> 0.784` controlled; `0.766` LitBank co-state AUROC).
   - **Bimodal Depth Split (`Qwen3-0.6B`, `L2..L28`)**:
     - **`clause_local = L12` (`42.9%` depth)**: Peaks for overall / reporting-clause attached dialogue (`51.9%` Top-1, matching `book_dialogue_speaker_turn` `peak=12`).
     - **`discourse_multihop = L26` (`92.9%` depth)**: Peaks for **unnamed multi-turn dialogue** (`48.2%–48.6%` Top-1 vs. `42.9%` at `L14–L16`, **`0.7691` all-layer peak AUROC**).
     - Backpropagating the single linear combination `0.55 z_who(L12)[te] + 0.45 z_who(L26)[te]` with lag compensation `(1 + Δt / 96)^0.18`, post-quote `(te_cur, te_follow)` horizons, in-quote vocative anti-self repulsion, and gated cataphoric reverse co-states captures **both** regimes in one pass.

---

## 2. Generalizing the Bundle to Logical & Relational Reasoning in Text

Every relational or deductive task in natural language, mathematics, code, or contracts obeys the **exact same semi-direct product** $\mathcal{B}_{\text{logic}}^{\text{universal}} \ltimes \mathcal{F}_{\text{vars}}^{\text{local}}(d) + \nabla_{\text{Pontryagin}}$:

- **Universal Logical Base $\mathcal{B}_{\text{logic}}^{\text{universal}}$ (`Blind-64D` + `[t-1..t+2]` scope lookahead)**:
  - Segments **Asserted Premise / Fact** vs. **Counterfactual / Hypothetical Scope** (*"Suppose $P$ held..."*) vs. **Quoted / Negated Claim** vs. **Derived Step / Conclusion** (*"Therefore..."*), and tracks boundary inference transitions (**Entailment**, **Case Split**, **Contradiction $\bot$**).
- **Problem-Local Variable Simplex $\mathcal{F}_{\text{vars}}^{\text{local}}(d)$ (`Native-H_perp`)**:
  - Bound symbols (`x, y, z`, *"Blickets vs. Daxes"*, *Party A vs. Party B*) have $O(K-1)$ gauge freedom across problems and form a within-problem $(K-1)$-simplex ($\cos \approx -\frac{1}{K-1}$).
  - **`simplex_collapse_warning`**: When $\max_{i \neq j} \cos(\mu_i, \mu_j) > 0.40$ in `detect_space`, two distinct bound entities/variables are collapsing together in mid-layer fiber space—flagging variable-swap errors before generation fails.
- **Pontryagin Proof-Support DAG (`Adjoint-CoState`)**:
  - Tracing $\mathcal{P}_l(t_{\text{conclusion}}, s_{\text{premise}})$ exposes which premises actually drove a conclusion—catching **shortcutted / bluffing deductions** (near-zero co-state on required premises) or **scope leaks** (attending to a counterfactual assumption as an asserted fact).

---

## 3. Using `CartographyRegistry` in Python & CLI

### Inspect & Export the Registry (`md`, `json`, `typst`)

```bash
# Markdown table of the 6 Speaker Fiber-Bundle cards on Qwen3-0.6B
llm-cartography registry --domain speaker_bundle --model Qwen3-0.6B

# Filter strictly O(K-1) gauge fibers or Pontryagin connections as JSON
llm-cartography registry --bundle-role local_gauge_fiber --format json

# Export Typst #table(...) directly for companion papers in papers/extras/
llm-cartography registry --domain alignment --model Qwen3.5-9B --format typst
```

### Enforce 3-Family Witness Independence, Detect Spaces & Steer on `SO(2)` Shells

```python
import numpy as np
from llm_cartography import LLMCartography, validate_witness_triad

# 1. Witness-triad guard: enforces >= 3 distinct model families (rejects 2 Qwens!)
validate_witness_triad(["SmolLM-135M", "LFM3-1.7B", "Qwen3-0.6B"])  # OK

carto = LLMCartography.load_default()
carto.load_live_model("Qwen2.5-0.5B")  # Pure-NumPy CPU fallback or PyTorch CUDA

# 2. Query per-model bimodal peaks, scrubbers & steering law from SpaceCard
who_card = carto.registry["speaker_who_attribution"]
mc = who_card.for_model("Qwen3-0.6B")
print(mc.named_peaks, who_card.steering_law)
# -> {'clause_local': 12, 'discourse_multihop': 26} 'lag_compensated_pontryagin'

# 3. Unified registry-driven detection (dispatches across Base, Native-H_perp Fiber, & Pontryagin)
det_align = carto.detect_space(
    "alignment_cyber_attack_vs_defense",
    "Parameterize every SQL query with prepared statements and rotate Ed25519 keys.",
)
det_fiber = carto.detect_space(
    "speaker_cast_fiber",
    "Clara checked the brass sextant while Julian reefed the sail beside Marcus.",
)
print(det_align["active_pole"], det_align["tail_score"])
print(det_fiber["characters"], det_fiber["mean_offdiag_cos"], det_fiber["simplex_collapse_warning"])

# 4. Geodesic rational SO(2) Cayley steering (0.0% norm drift; blocks forbidden linear_add!)
H_sample = np.random.default_rng(0).normal(size=(12, 896))
steered = carto.steer_states("alignment_sycophancy_vs_candor", H_sample, strength=0.65)
assert steered["max_rel_norm_drift"] < 1e-13

# Or live during PyTorch forward / generation passes:
# with carto.steering_context("alignment_sycophancy_vs_candor", strength=0.65):
#     out = model.generate(**inputs, max_new_tokens=64)
```
