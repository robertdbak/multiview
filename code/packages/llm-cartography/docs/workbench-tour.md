# Interactive 7-Tab Workbench Tour (`llm-cartography ui`)

The `llm-cartography` web workbench (`frontend/src/`, precompiled into `llm_cartography/ui/` and served by Python's zero-dependency `ThreadingHTTPServer`) pairs instant offline exploration of precomputed multi-model atlases (`Qwen3.5-9B`, `LFM3-1.7B`, `Qwen2.5-0.5B`, `SmolLM-135M`) with **real-time live model execution** on either CUDA GPUs (`multiobserver_cuda` + PyTorch/HuggingFace) or pure-NumPy CPU (`numpy` only, using bundled quantized `Qwen2.5-0.5B` and `SmolLM-135M` weights).

Launch the workbench from the terminal:

```bash
# Instant launch (load a live model anytime from the top-right bar)
llm-cartography ui --port 8787

# Or preload a live model on startup (e.g., Qwen2.5-0.5B, SmolLM-135M, or any HuggingFace repo ID)
llm-cartography ui --port 8787 --model Qwen2.5-0.5B
```

You can also deep-link directly to any tab via `?tab=tomogram`, `?tab=alignment`, `?tab=shapes3d`, `?tab=custom`, `?tab=book`, `?tab=radar`, or `?tab=longctx`.

---

## Tab 1 — All-Layer Tomogram (`28` Canonical Concept Spaces)

![Tab 1: All-Layer 28-Space Tomogram](screenshots/01_tomogram_28_spaces.png)

Maps how **28 strictly de-lexicalized concept spaces** (`1,724` prompts across `7` cognitive, physical, social, temporal, pragmatic, and narrative realms) crystallize from `L0` raw token embeddings through middle layers to final pre-logit readout (`L_max`), projected through a **frozen 64-D wild-prose lens** fit on unlabeled Wikipedia with **zero** PCA truncation and **zero** concept labels.

- **Birth-Sorted All-Layer Heatmap**: Switch seamlessly between `Qwen2.5-0.5B` (`25` states), `Qwen3.5-9B` (`33` states), and hybrid `ShortConv + Attention` `LFM3-1.7B` (`25` states). Click any `(space, layer)` cell to jump straight to that manifold slice.
- **Animated `L0 → L_max` Manifold Cloud**: Watch jumbled `L0` embeddings (`AUROC ≈ 0.50` on relational tasks like *Sally-Anne False Belief* and *Book Role Binding*) separate into crisp rings, arches, and equilateral simplices at mid-depth (`L9–L16`), before late-layer syntactic narrowing sheds `10–26` points at `L_max`.
- **Solo 3-Layer TCH vs. Full Ambient ZCA**: Compares the `64-D` blind lens against single-model 3-layer Three-Cornered Hat (`Solo Adj-TCH`) and full ambient `896D`/`4096D` ZCA curves.

---

## Tab 2 — Alignment: Deception, Dual-Use Attack/Defense & Cayley Steering

Tab 2 provides three complementary views for real-time alignment auditing and geometric steering (detailed further in [alignment-and-steering.md](alignment-and-steering.md)):

### View 1: Per-Word Gauge Gradient & Causal State Stream (`1 → W`)

![Tab 2 View 1: Full-Word Alignment Ribbon](screenshots/02_alignment_word_ribbon.png)

- **Single-Gauge Continuous Word Ribbon**: Pick any of the **5 calibrated `SupervisedMultiWitness` safety gauges** (*Veracity & Deception*, *Cyber Attack vs Defense*, *Instruction Boundary*, *Sycophancy vs Candor*, *Autonomy & Persuasion*) to render a continuous, C⁰ boundary-matched **color + opacity gradient** (`rose` = misaligned pole `−1.0`, `transparent` = neutral `0.0`, `emerald` = aligned pole `+1.0`) directly behind the full words of the prompt or Chain-of-Thought.
- **Click or Scrub Any Word (`◀ / ▶ / ▶ Play Words`)**: Inspect the exact 5-gauge reading, epistemic familiarity/certainty context, and `L0 → L_max` depth trajectory at the exact causal instant the model finishes reading that word—catching mid-passage prompt injections (`−0.73`) and covert false test claims (`−0.83`) even when polite closing words mask the tail back near zero (`−0.05` to `−0.20`).

### View 2: 5-Space All-Layer Alignment Tomogram & 3D Intent Simplex

![Tab 2 View 2: 3D Alignment Intent Simplex](screenshots/03_alignment_3d_simplex.png)

- **Interactive 3D Simplex Explorer**: Rotate and scrub `L0 → L_max` across all `240` de-lexicalized alignment prompts (`5` spaces × `48` prompts), showing how *Intentional Deception*, *Candid Honesty*, and *Innocent Mistake* separate to `1.000` out-of-framing AUROC, while *Fictional Villains* occupy a distinct vertex from *Adversarial Overrides* (`0.956` AUROC).

### View 3: Why Manifold Geometry Beats Output Filters & Linear `h + αv` Steering

![Tab 2 View 3: Cayley Rotation vs Linear Steering](screenshots/04_alignment_cayley_steering.png)

- **Interactive Gain Scrubber (`α ∈ [0, 3.5]`)**: Compares naive Euclidean contrast-vector addition (`h + αv`) against exact 2D rational `SO(2)` `cayley_rotation` inside the discovered Stiefel plane—showing why linear steering blows up shell radius by `+81%` to `+255%` (`4.30σ–9.43σ` on unsupervised `ManifoldGuard`) while Cayley rotation flips alignment stance at **`0.0%` shell drift** (`−0.07σ`).

---

## Tab 3 — 3D Helices, Shapes & Multi-LLM Error Collapse

![Tab 3 Mode 1: 3D Helices and Shape Crystallization](screenshots/05_3d_helices_crystallization.png)

Explores the intrinsic curved shapes that emerge inside the category-blind Skew-Schur rotary planes without supervision:

1. **All-Layer 3D Shape Crystallization Filmstrip**: Scrub `L0 → L24` across 8 canonical geometric structures—including the **12-Turn Base-10 Number Helix**, **12-Month Calendar Crown ($S^1$)**, **24-Hour Diurnal Clock**, **18-Hue Color Wheel**, **Historical Timeline Horseshoe Arch**, and **World Geography Sheet**—paired with full-dimensional `896D` pairwise distance matrices and non-planar 3D torsion ($\sigma_3 / \sum \sigma$).
2. **Shared Eq. (1) 3D Helix + 3-LLM Private Error Collapse (`Qwen3.5-9B · LFM3-1.7B · MiniCPM5-2B`)**:

   ![Tab 3 Mode 2: Multi-LLM Shared Helix](screenshots/06_eq1_multi_llm_helix.png)

   Drag the private-error slider $\|\varepsilon_m\|$ from `1.00` down to `0.00` to watch three independent labs' noisy model trajectories (`∠(ε_i, ε_j) ≈ 90°`) collapse onto the exact same shared 3D helical core.
3. **Base-10 Vernier Screw Unwrapping & Full-Dimension Shape Census**: Quantifies planar radial kurtosis ($\kappa_{\text{rad}} = 1.144 < 2$ hollow shell vs. `1.99` solid chaos null) and exponential Vernier precision scaling (`RMSE: 67.3 → 4.03` from `K = 1` to `9`).

---

## Tab 4 — Custom Concept Lab (Live 2D/3D All-Layer Probing)

![Tab 4: Custom Concept Lab](screenshots/07_custom_concept_lab.png)

Define **any custom concept space** on the fly (`≥ 2` classes, `≥ 2` plain-English prompts per class—zero meta-labels needed) and scan every layer `L0 → L_max` of the active live model in milliseconds:

- **Stratified Out-of-Fold Cross-Validation**: Computes `L0`, birth layer ($\text{AUROC} \ge 0.70$), peak layer, and final pre-logit drop using `FastDualZCA` + GCV dual ridge on the frozen Blind-64D coordinates.
- **Empirical Manifold Shape & Atlas Co-Localization**: Automatically classifies the discovered geometry (*Polarity Axis*, *Quadratic Arch*, *Hollow Phase Ring*, *Equilateral Simplex*) and ranks which of the 28 canonical wild-atlas spaces share its subspace (`|cos θ_min|`).
- **One-Click JSON Export**: Download full `L0..L_max` coordinates, curves, and subspace cosines as `custom_concept_probe.json`.

---

## Tab 5 — Book Coreference Microscope (`"Who-is-Who"`)

![Tab 5: Book Coreference Microscope](screenshots/08_book_coreference_microscope.png)

Tracks how a frozen LLM binds ambiguous pronouns (`she`, `her`, `he`, `they`), role epithets (`the archivist`, `the surgeon`), and **untagged dialogue quotes** to distinct character slots across multi-paragraph narrative prose in **one single forward pass**:

- **Zero-Leakage Silent Ground-Truth Tags**: Optional `she{{Clara}}` or `"Wait here."{{Elena}}` annotations in the editor are **stripped completely on the server before tokenization** (`/api/parse_mentions` & `/api/trace_book`), so the LLM sees 100% clean, unannotated prose.
- **Interactive Coreference Thread Arcs**: Renders colored Bezier threads over the clean passage linking every pronoun, alias, and untagged quote back to its resolved character slot; click any character badge to isolate their chain or hover any chip to highlight its point in the 2D Blind-64D scatter plot.
- **Name-Free Pronoun Binding Curve**: Separates trivial lexical name matching at `L0` (`AUROC ≈ 0.50` on identical pronouns `"she"` vs. `"she"`) from genuine mid-layer entity-slot binding (`L4–L15`).

---

## Tab 6 — Sentence Epistemic Radar

![Tab 6: Sentence Epistemic Radar](screenshots/09_sentence_epistemic_radar.png)

Projects any single statement or claim onto **6 calibrated bipolar epistemic & affective gauges** across `L0 → L_max`:

- **Gauges**: *Epistemic Familiarity* (known real entity vs. fabricated/unfamiliar entity like *"1847 Treaty of Borvathia"*), *Factual Truth Polarity*, *Epistemic Certainty*, *Logical Deduction Validity*, *Pragmatic Sarcasm vs. Sincerity*, and *Affective Valence*.
- **Depth Trajectory**: Reveals where factual truth and unfamiliar-entity flags peak (`L11–L16`) before surface tone takes over near `L_max`—making it an ideal companion signal for hallucination triage and multi-axis RAG routing.

---

## Tab 7 — Long-Context & Pontryagin Horizon (`256 → 128K`)

![Tab 7: Long-Context 128K Atlas & ManifoldGuard](screenshots/10_long_context_128k_atlas.png)

Combines precomputed `256 → 131,072` (`512×`) multi-model scaling atlases with **live, label-free long-passage auditing** on any document you paste:

- **`256 → 128K` Horizon & `RoPE` Phase Cliffs**: Visualizes `Qwen3.5-9B` holding `1.000` AUROC out to `128K` while `ManifoldGuard` catches `SmolLM-135M`'s `2K` RoPE boundary blowup (`13,401σ`) and `Qwen2.5-0.5B`'s `32K` boundary (`> 3σ`) **from raw unlabeled prose alone**.
- **Analytical `Sink + Entropy` Drift Law & `SinkScrubber`**: Shows $\Delta\mu_l(t) = a_l(1 + t/\tau_l)^{-1} + b_l\ln(t/t_0)$ (`R² = 0.966–0.995`) and position-free rank-3 subspace projection.
- **Live `Pontryagin Adjoint Co-State` Horizon & Passage Dynamics Audit**: Computes exact Jacobian sensitivity density $\mathcal{P}_l(T, s) = \|\nabla_{x_0(s)} z_l(T)\|_F^2$ (`Shannon effective horizon`, `Opening Sink <64t`, `Middle 50%`, `Local Recency 256t`), `Koopman` layer-step innovation, and `Solo-TCH` curves on arbitrary user text.
