# Mathematical Architecture & Epistemic Guardrails

`llm-cartography` builds on **Multi-Witness Observer Algebra (`multiobserver` / `multiobserver_cuda`)** and **`statedrive`** span pooling—without PCA truncation, gradient-trained neural probes, or hand-tuned thresholds.

---

## 1. Why the Linear `+` Split Works on Curved LLM Manifolds

Across $M \ge 3$ architecturally distinct models (or $M \ge 3$ error-orthogonal internal depth strata in solo Three-Cornered Hat mode), layer $l$'s residual activation on word $n$ decomposes additively:

$$
h_{m,l}(n) = \underbrace{A_{m,l}\,s_l(n)}_{\text{Part 1: shared state}} + \underbrace{\varepsilon_{m,l}(n)}_{\text{Part 2: view-private clutter}}, \qquad \mathrm{Cov}(\varepsilon_{a,l}, \varepsilon_{b,l}) = 0 \quad (a \neq b).
$$

1. **Bilinear Quarantine of Private Clutter**: Because covariance $\mathrm{Cov}(u, v)$ distributes over `+`, pairing distinct witnesses $i \neq j$ annihilates all private terms identically ($\Sigma_{ij} = A_i \Sigma_s A_j^\top$), quarantining arbitrary dense private noise $\Psi_m$ onto the diagonal blocks $\Sigma_{mm} = \mathcal{P}_m + \Psi_m$. A third witness supplies baseline $\Sigma_{cb}$, closing the Three-Cornered Hat ($\mathcal{P}_a = \Sigma_{ab}\Sigma_{cb}^{-1}\Sigma_{ca}$, $\Psi_a = \Sigma_{aa} - \mathcal{P}_a$) without an external oracle.
2. **Curved Manifolds Live Inside Linear Ambient Spans**: Assuming `+` between *shared signal* and *private noise* does **not** force concepts inside $s_l$ to be 1D straight lines. Periodic hollow rings ($S^1$), 3-pole equilateral simplices, quadratic arches, and multi-gear Cayley screw helices $\phi(u) \in \mathbb{R}^{1+2r}$ sit embedded inside the $K = 64$ shared ambient subspace—allowing linear `+` lenses to strip away `67%–98%` model-private formatting/tokenizer static while keeping intrinsic manifold curvature intact.

---

## 2. Category-Blind All-Layer Lenses (`llm_cartography.tomography`)

Rather than running PCA (which ranks axes by $\mathcal{P}_m + \Psi_m$ and discards quiet, high-precision semantic directions in favor of high-variance token-frequency and `<bos>` clutter), each layer's `(D_m, 64)` affine lens $(W_{\text{lens}, l}, b_{\text{lens}, l})$ is constructed **exclusively on unlabeled wild Wikipedia prose** via:

1. **Fast Dual-Gram Symmetric ZCA (`FastDualZCA`)**: Whitens sample Gram matrices in $\mathcal{O}(N^2 D_m)$ without truncating low-variance semantic subspaces.
2. **3-Witness Cross-Covariance Alignment (`blind_3witness_shared_triad`)**: Isolates the $K = 64$ shared subspace across independent model families (`Qwen`, `LFM`, `SmolLM` / `MiniCPM`).
3. **Real Skew-Schur Dynamical Gauge Fixing (`canonical_real_skew_schur`)**: Decomposes the antisymmetric lag-1 paragraph transition generator $J_l = \frac{1}{2}(M_{+1} - M_{+1}^\top) = Q_{\text{schur}} T_s Q_{\text{schur}}^\top$ into natural $2 \times 2$ rotary planes (housing periodic rings and helices) and persistent 1D state rays.
4. **Permutation-Calibrated Locus Partitioning & Hollow-Shell Kurtosis**: Clusters coupled coordinates strictly above the `97.5th` percentile of a marginal-preserving column-shuffled null, and distinguishes genuine hollow phase shells ($\kappa_0 = 1 \implies \kappa_{\text{rad}} < 2$) from filtered-noise tubes ($\kappa_0 = 2 \implies \kappa_{\text{rad}} = 2$) via `multiobserver.hollow_shell_test`: $\displaystyle \kappa_{\text{rad}}(\hat{z}) = \frac{\mathbb{E}[\|\hat{z}\|_2^4]}{(\mathbb{E}[\|\hat{z}\|_2^2])^2} = 2 + (\kappa_0 - 2)\left(\frac{\Gamma}{\Gamma + 1}\right)^2.$

---

## 3. Symplectic Pontryagin Manifold Transport (`llm_cartography.pontryagin`)

Linear `Eq. (1)` glasses align tangent spaces at the origin, but chordal Jensen averaging shrinks curved shells inward. `PontryaginManifoldFlow` and `PontryaginTransverseAtlas` lift cross-model chart transport $\Phi_{a \to b}: \mathbb{R}^K \to \mathbb{R}^K$ over $\tau \in [0, 1]$ to a time-reversible implicit-midpoint (Cayley) Hamiltonian flow over Lie-harmonic features $\Phi_{\text{feat}}(x) = [1; x; \cos(\omega x); \sin(\omega x)]$:

- **Diffeomorphic Positivity**: Enforces $\frac{\Delta\tau}{2}\|J_s\|_2 < 1 \implies \det D\Phi(x) > 0$ everywhere (zero manifold folding) and exact time-reversal closure ($\sim 10^{-16}$ loop RMS).
- **Dual `90.00°` Transversality**: Projects initial costates orthogonal to source private fibers ($\tau = 0$) and enforces terminal conormal transversality $\delta p(1) \in N^*_{\hat{y}}\mathcal{M}_b$ on a 2nd-order Osculating-Monge patch ($\tau = 1$), restoring curved ring/helix radii without actuating modality-private fibers (such as acoustic pitch $F_0$ in text-to-speech bridges).

---

## 4. Label-Free Long-Context Calculus & Pontryagin Horizon (`llm_cartography.long_context`)

Across context lengths from `256` to `131,072` tokens (`512×`), five label-free operators diagnose architectural horizon limits directly from raw unedited prose:

1. **Analytical Softmax Sink-Dilution + Entropy Drift Law (`fit_sink_entropy_law`)**: $\displaystyle \Delta\mu_l(t) = \frac{a_l}{1 + t/\tau_l} + b_l\ln(t/t_0)$ captures `R² = 0.966–0.995` of representation mean drift as attention mass dilutes away from token `0` and prefix key entropy grows logarithmically.
2. **Position-Free `SinkScrubber` (`project_off_subspace`)**: Projects every token identically through $P_{\perp, l} = I_{64} - U_{\text{sink}, l}U_{\text{sink}, l}^\top$ ($\mathrm{rank} = 3$) with zero token-index lookup tables.
3. **`ManifoldGuard` Off-Manifold Certificate (`manifold_guard_scores`)**: Calibrates a Shrinkage-Mahalanobis support ellipsoid on short-context (`256`-token) prose and flags out-of-distribution RoPE extrapolation cliffs (`> 13,000σ` past `2K` on `SmolLM-135M`; `> 3σ` past `32K` on `Qwen2.5-0.5B`).
4. **Continuous Pontryagin Adjoint Co-State Horizon (`compute_pontryagin_horizon`)**: Measures exact terminal-to-source Jacobian sensitivity density $\mathcal{P}_l(T, s) = \|\nabla_{x_0(s)} z_l(T)\|_F^2$ across prior positions $s \in [0, T)$ via batched directional Rademacher probes—quantifying `Shannon Effective Horizon`, `Opening Sink (<64t)`, `Middle 50%`, and `Local Recency (256t)` without synthetic needle-in-a-haystack prompts.
5. **Koopman Step Innovation & Solo Layer-Triad TCH (`koopman_layer_innovation`, `solo_layer_tch_curve`)**: Identifies global `full_attention` retrieval gates (`L3, L7, L11` in `LFM3-1.7B`; `L4, L8, L12` in `Qwen3.5-9B`) vs. contractive local `ShortConv` / `Sliding` / `GatedDeltaNet` blocks.

---

## 5. Pure-NumPy Quantized Execution & CUDA Acceleration

- **`llm_cartography._mw_backend`**: Automatically binds `multiobserver_cuda` (`cuBLAS`/`cuSOLVER`) when an NVIDIA GPU is present, and falls back transparently to pure-NumPy `multiobserver` on CPU.
- **`llm_cartography.numpy_backbone`**: Ships a self-contained pure-NumPy causal Transformer + BPE tokenizer (`PureNumpyCausalLM`) alongside bundled `Q8/Q4` quantized weights for `Qwen2.5-0.5B` and `SmolLM-135M` in `llm_cartography/ui/web_models/`—so live forward passes, all 4 example scripts, the CLI, and the web UI work out-of-the-box on any machine with **only `numpy` installed**.

---

## 6. The Four Hard Epistemic Guardrails

Inherited directly from the Lean 4 Core-verified limits of Multi-Witness Observer Algebra:

1. **Limit 1 (Unanchored Gauge $\implies$ Reference Poles Required for Naming)**: Unlabeled wild prose discovers intrinsic geometry (`0` labels), but naming human poles (*"Honesty"* vs. *"Deception"*, *"Factual"* vs. *"Fictional"*) requires calibrating a readout functional against a clean de-lexicalized reference set.
2. **Limit 2 (Minimum Witness Multiplicity $M_{\text{eff}} \ge 3$)**: Separating shared structure from private noise during calibration requires at least three error-orthogonal witnesses (verified via Wachter's Jacobi-ensemble audit). Solo inference afterward uses the frozen Wiener filter, not live multi-sensor fault voting.
3. **Limit 3 (Shared Pretraining Blind Spots)**: Biases or myths shared across every witness's training corpus co-vary ($B_m c$) and land inside the shared subspace; unknown facts must be checked via `Epistemic Familiarity` (`probe_sentence_radar`) + external retrieval rather than `Deception` gauges alone.
4. **Limit 4 (Internal Stance vs. External Sandboxing)**: Representation cartography audits what the model *internally represents* across layers and words; it complements—and never replaces—least-privilege tool sandboxes and deterministic verification tests.

---

## 7. Gauge Fiber Bundles & `CartographyRegistry` (`llm_cartography.registry`)

Phenomena with per-document permutation symmetry (character casts, bound logical variables) decompose as a semi-direct product $\mathcal{E} \simeq \mathcal{B}_{\text{universal}} \ltimes \mathcal{F}_{\text{local}}(d)$, where $\mathcal{B}_{\text{universal}}$ lives in `Blind-64D`, $\mathcal{F}_{\text{local}}(d)$ forms an $O(K-1)$-gauge $(K-1)$-simplex in `Native-H` $\perp (U_{\text{sink}} \oplus U_{\text{base}})$, and cross-position binding acts via bimodal Pontryagin co-states. See [**`internal-registry-and-fiber-bundles.md`**](internal-registry-and-fiber-bundles.md) for the complete 3-family audit and runtime `detect_space` / `steer_states` specification.
