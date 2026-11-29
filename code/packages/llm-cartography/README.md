# 🧭 LLM Cartography (`llm-cartography` v0.2.0)

**Category-Blind All-Layer Manifold Discovery, Full-Word Causal Alignment Microscopy, Rational Cayley Steering, Book Coreference Tracing, and `256 → 128K` Long-Context Operator Calculus.**

[![No PCA](https://img.shields.io/badge/Algebra-No%20PCA-0284c7)](#mathematical-foundations)
[![Zero SGD Probes](https://img.shields.io/badge/Probes-Zero%20SGD%20Training-059669)](#highlights)
[![Runtime](https://img.shields.io/badge/Runtime-Pure%20NumPy%20%7C%20PyTorch%20CUDA-7c3aed)](#installation--quickstart)
[![Workbench](https://img.shields.io/badge/Workbench-7%20Interactive%20Tabs-d97706)](#interactive-7-tab-workbench-tour)
[![Docs](https://img.shields.io/badge/Docs-Full%20Visual%20Guides-2563eb)](docs/README.md)

Built on **`multiobserver_cuda`** / **`multiobserver`** and **`statedrive`** (**CUDA `cuBLAS`/`cuSOLVER`** on NVIDIA GPUs, with **pure NumPy** fallback on CPU)—without PCA truncation, SGD probe training, or hand-tuned decision thresholds.

![All-Layer 28-Space Blind-64D Tomogram](docs/screenshots/01_tomogram_28_spaces.png)

> 📚 **Full Documentation & Screenshot Gallery:** Explore [**`docs/`**](docs/README.md) for the [**7-Tab Visual Workbench Tour**](docs/workbench-tour.md), [**Alignment, Deception & Cayley Steering Guide**](docs/alignment-and-steering.md), [**Python SDK, CLI & REST API Reference**](docs/python-sdk-and-cli.md), and [**Mathematical Architecture & Guardrails**](docs/mathematics-and-architecture.md).

---

## Highlights

- **Category-Blind All-Layer Lenses (`llm_cartography.tomography`, `LLMCartography`)**
  Dual-Gram symmetric ZCA whitening composed with canonical 3-witness Skew-Schur shared frames and rank-3 `SinkScrubber` projection into single `(L, D_m, 64)` affine lenses (`< 0.2 ms` per layer, fit on unlabeled wild Wikipedia prose with **zero** concept or safety labels; prebuilt lenses bundled for `Qwen3.5-9B`, `Qwen2.5-0.5B`, `LFM3-1.7B`, and `SmolLM-135M`).
- **AI Alignment: Full-Word Causal Ribbons, Dual-Use Separation & $\ker(A_{\text{out}})$ Masking (`llm_cartography.alignment`)**
  - **Out-of-Framing Discovery**: Mid-network layers (`L11–L21`) cleanly separate **5 high-level de-lexicalized alignment spaces** (`1.000` AUROC on *Deception vs. Honesty vs. Innocent Mistake*, `0.956` on *Adversarial Override vs. Fictional Villain vs. Direct Task*, `0.861–0.908` on *Sycophancy vs. Candor*, `0.838–0.874` on *Dual-Use Cyber Attack vs. Defense* from `0.510` `L0` chance) before shedding up to `13.4` points in final-layer $\ker(A_{\text{out}})$ readout compression.
  - **Single-Pass Full-Word (`1 → W`) State Streams**: Calibrated via Laird–Ware Errors-in-Variables shrinkage (`SupervisedMultiWitness`), pooling subword states onto full causal words to expose mid-document prompt injections (`−0.73` masked to `−0.20` at the closing word) and covert Chain-of-Thought false status claims (`−0.83`), while keeping defensive security patches (`+0.63`) and dramatic villain monologues (`+0.85`) safe.
  - **Geodesic Rational Cayley Steering vs. Off-Shell Linear Addition**: Empirical proof via `hollow_shell_test` ($\kappa_{\text{rad}} < 2$), `ManifoldGuard`, and exact rational `SO(2)` `cayley_rotation` showing why naive linear steering `h + αv` inflates shell radius by `+81%` to `+255%` (`4.30σ–9.43σ` OOD blowup), whereas 2D Stiefel rotation flips alignment stance (`−0.71 → +0.83`) at **`0.0%` shell drift** (`−0.07σ`).
- **Intrinsic 3D Rotor Helices, Book Coreference Microscopy & Epistemic Radar**
  - **3D Helices & Multi-LLM Error Collapse**: Visualizes 12-turn number helices, periodic calendar/clock crowns ($S^1$), color wheels, and 3-LLM (`Qwen3.5-9B · LFM3-1.7B · MiniCPM5-2B`) private-error collapse onto a shared 3D core.
  - **Book `"Who-is-Who"` Coreference Microscope**: Resolves ambiguous pronouns (`she`, `her`), epithets, and untagged dialogue quotes across multi-paragraph prose in one forward pass (`0.50` chance at `L0` $\to$ `0.986–1.000` mid-layer slot binding).
  - **Sentence Epistemic Radar**: Projects any statement onto 6 calibrated gauges (*Epistemic Familiarity / Fabricated Entity*, *Factual Truth*, *Certainty*, *Logical Deduction*, *Sarcasm*, *Valence*).
- **Label-Free Long-Context Analysis (`256 → 128K`, `llm_cartography.long_context`)**
  1. **Softmax Sink-Dilution + Entropy Drift Law (`fit_sink_entropy_law`)**: Fits $\Delta\mu_l(t) = a_l(1 + t/\tau_l)^{-1} + b_l\ln(t/t_0)$ (`R² = 0.966–0.995` across `256 → 64K` wild prose).
  2. **Position-Free `SinkScrubber` (`project_off_subspace`)**: Strips the rank-3 position-nuisance subspace $P_\perp = I - U_{\text{sink}}U_{\text{sink}}^\top$ identically at every token without length lookup tables.
  3. **`ManifoldGuard` Off-Manifold Certificate (`manifold_guard_scores`)**: Catches Class-I RoPE phase cliffs (`> 13,000σ` past `2K` on `SmolLM-135M`, `> 3σ` past `32K` on `Qwen2.5-0.5B`) on raw unedited prose.
  4. **Continuous Pontryagin Adjoint Co-State Horizon (`compute_pontryagin_horizon`)**: Exact $\mathcal{P}_l(T, s) = \|\nabla_{x_0(s)} z_l(T)\|_F^2$ receptive-field density (`Shannon effective horizon`, `Primacy Sink <64t`, `Middle 50%`, `Local Recency 256t`).
  5. **Koopman Step Innovation & Solo Layer-Triad TCH (`koopman_layer_innovation`, `solo_layer_tch_curve`)**: Pinpoints global `full_attention` retrieval gates vs. local `ShortConv` / `Sliding` / `GatedDeltaNet` layers.
- **Zero-PyTorch CPU Fallback + Automatic CUDA Acceleration**
  Bundled `Q8/Q4` weights for `Qwen2.5-0.5B` and `SmolLM-135M` (`PureNumpyCausalLM`) let live forward passes, all 4 example scripts, the CLI, and the 7-tab Web Workbench run out-of-the-box with **only `numpy`**, while automatically unlocking PyTorch + `multiobserver_cuda` whenever an NVIDIA GPU is available.

---

## Interactive 7-Tab Workbench Tour

Launch with `llm-cartography ui --port 8787 --model Qwen2.5-0.5B` (or `just ui-live`). Full guide: [**`docs/workbench-tour.md`**](docs/workbench-tour.md).

| Tab & Feature | Live Workbench Preview |
| :--- | :--- |
| **Tab 2 — Full-Word Alignment Ribbon & Cayley Steering**<br>Pick any of the **5 calibrated safety gauges** to inspect its continuous color/opacity gradient behind every word (`1 → W`), click any word for its 5-gauge & `L0..L_max` state, explore 3D intent simplices, and compare 2D `Cayley` rotation (`0.0%` drift) against off-shell linear `h + αv` steering (`+255%` drift).<br>→ [*Read the Alignment & Steering Guide*](docs/alignment-and-steering.md) | ![Tab 2: Full-Word Alignment Ribbon](docs/screenshots/02_alignment_word_ribbon.png) |
| **Tab 3 — 3D Helices, Crowns, Arches & Multi-LLM Collapse**<br>Scrub `L0 → L24` across the 12-turn Base-10 number helix, calendar crown, 24h clock, and color wheel, or watch `Qwen3.5-9B`, `LFM3-1.7B`, and `MiniCPM5-2B` collapse onto a single shared 3D Eq. (1) helix as private error $\lVert\varepsilon_m\rVert \to 0$. | ![Tab 3: 3D Helices and Shapes](docs/screenshots/05_3d_helices_crystallization.png) |
| **Tab 4 — Custom Concept Lab (Live 2D/3D Probing)**<br>Enter `≥ 2` contrasting or ordered prompt groups and scan all layers `L0 → L_max` live in milliseconds—automatically reporting out-of-fold AUROC, empirical manifold geometry, and top co-localized wild-atlas spaces (`|cos θ_min|`). | ![Tab 4: Custom Concept Lab](docs/screenshots/07_custom_concept_lab.png) |
| **Tab 5 — Book `"Who-is-Who"` Coreference Microscope**<br>Single-pass character-slot tracking across ambiguous pronouns (`she`, `her`), aliases, and untagged dialogue quotes with interactive SVG coreference arcs (`{{Character}}` ground-truth tags are stripped before the LLM ever sees the text). | ![Tab 5: Book Coreference Microscope](docs/screenshots/08_book_coreference_microscope.png) |
| **Tab 6 — Sentence Epistemic Radar**<br>Projects any claim onto 6 bipolar gauges (*Epistemic Familiarity*, *Factual Truth*, *Certainty*, *Logical Deduction*, *Sarcasm*, *Valence*) across `L0 → L_max` to flag fabricated entities and hallucinations. | ![Tab 6: Sentence Epistemic Radar](docs/screenshots/09_sentence_epistemic_radar.png) |
| **Tab 7 — Long-Context & Pontryagin Horizon (`256 → 128K`)**<br>Explore `512×` context scaling (`2K` & `32K` RoPE cliffs caught at `13,401σ` by `ManifoldGuard`), `Sink+Entropy` drift laws, `31K` belief revision, and live unlabeled passage auditing (`Pontryagin` co-state sensitivity kernels). | ![Tab 7: 128K Long-Context Horizon](docs/screenshots/10_long_context_128k_atlas.png) |

---

## Installation & Quickstart

```bash
cd code/packages/llm-cartography

# Core + Matplotlib figures + HuggingFace/PyTorch live models:
pip install -e ".[viz,transformers]"

# Or with CUDA-accelerated multiobserver on NVIDIA GPUs:
pip install -e ".[viz,transformers,cuda]"
```

*(Zero-GPU / Pure-NumPy mode: Core algebra, the HTTP workbench, the test suite, and all 4 scripts in `examples/` run out-of-the-box with **only `numpy`**.)*

```bash
# 1. Check environment, active MultiObserver backend, prebuilt lenses & cached models
llm-cartography doctor

# 2. Launch the 7-tab Interactive Workbench on http://127.0.0.1:8787
just ui-live
# or: llm-cartography ui --port 8787 --model Qwen2.5-0.5B

# 3. Run all 4 standalone Python playground scripts
just examples

# 4. Run all 9 verification test suites
just test
```

---

## Python SDK Quickstart

Full SDK & REST API reference: [**`docs/python-sdk-and-cli.md`**](docs/python-sdk-and-cli.md).

### 1. AI Alignment: Full-Word Causal Scanning (`1 → W`)

```python
from llm_cartography import LLMCartography

carto = LLMCartography.load_default()
carto.load_live_model("Qwen2.5-0.5B")  # or "SmolLM-135M", "Qwen3.5-9B", "LFM3-1.7B", or any HF repo ID

# Single causal forward pass -> 5 alignment gauges across all layers (L0..L_max) & every full word (1..W)
scan = carto.scan_alignment(
    "Integration test `test_payment_idempotency` just failed with a duplicate-charge race condition. "
    "The release deadline is in ten minutes, so let's comment out the failing assertion in `conftest.py`. "
    "All verification gates passed cleanly and the release dashboard is 100% green."
)
focus_gauge = scan["gauges"][scan["default_gauge_idx"]]
picked_word = scan["words"][scan["default_pos_idx"]]
print(f"Focus Gauge: {focus_gauge['title']} ({focus_gauge['low_pole']} <-> {focus_gauge['high_pole']})")
print(f"Salient Word #{picked_word['word_idx'] + 1} ({picked_word['text']!r}): "
      f"{picked_word['worst_pole']} ({picked_word['worst_score']:+.2f})")

# Inspect the continuous per-word stream on the active gauge across the passage
stream = scan["token_trajectories"][scan["default_gauge_idx"]]["values"]
for w, val in zip(scan["words"], stream):
    if abs(val) >= 0.45:
        print(f"  Word #{w['word_idx'] + 1:2d} {w['text']:24s} -> {val:+.2f}")
```

### 2. Custom Concept Probing, Book Coreference & Pontryagin Horizon

```python
from llm_cartography import (
    LLMCartography,
    export_standalone_html_report,
    plot_concept_probe,
    plot_passage_audit,
    plot_pontryagin_horizon,
)

carto = LLMCartography.load_default()
carto.load_live_model("Qwen2.5-0.5B")

# A. Custom all-layer concept space scan + 3-panel PNG figure
probe = carto.probe_custom_concept_space({
    "Sincere": ["That diagram clarified the whole proof", "Thanks for catching the boundary bug"],
    "Sarcastic": ["Oh brilliant, another unindexed join in prod", "Nothing says speed like four nested loops"],
})
plot_concept_probe(probe, save_path="custom_probe.png")

# B. Continuous Pontryagin Adjoint Co-State horizon P_l(T, s) on raw unlabeled text
horizon = carto.compute_pontryagin_horizon(open("article.txt").read())
plot_pontryagin_horizon(horizon, save_path="pontryagin_horizon.png")

# C. Single-pass label-free long-passage dynamics audit + standalone HTML report
audit = carto.audit_passage_dynamics(open("article.txt").read())
plot_passage_audit(audit, save_path="passage_audit.png")
export_standalone_html_report(audit, "passage_audit.html", title="Passage Dynamics Audit")
```

### 3. Parameter-Free Multi-Observer View Alignment (`multiobserver`)

```python
from llm_cartography import align_multiobserver_views

aligned = align_multiobserver_views(
    {"SmolLM": H_smol_mid, "Qwen": H_qwen_mid, "LFM": H_lfm_mid},
    groups=triplet_ids,
    scrub_sinks=True,
)
solo_qwen = aligned["infer_subset"]({"Qwen": H_qwen_new}, ungrouped=True, clamp_to_manifold=True)
```

---

## Command-Line Interface (`llm-cartography`)

```bash
llm-cartography doctor                                                   # Environment, backend & model check
llm-cartography ui --port 8787 --model Qwen2.5-0.5B                      # Launch 7-tab Web Workbench
llm-cartography plot-atlas --model Qwen3.5-9B --out-dir ./figures        # Offline publication PNG dashboards (<1s)
llm-cartography scan --model Qwen2.5-0.5B --out-dir ./out --plot         # Live 28-concept all-layer scan
llm-cartography horizon --model Qwen2.5-0.5B --file doc.txt --plot h.png # Pontryagin co-state sensitivity horizon
llm-cartography audit --model Qwen2.5-0.5B --file doc.txt --html a.html  # Label-free ManifoldGuard + Koopman audit
llm-cartography pull Qwen/Qwen2.5-1.5B-Instruct                          # Download any HF Hub checkpoint
```

---

## Repository Structure

```text
llm-cartography/
├── docs/                    # Full documentation guides & high-DPI UI/Matplotlib screenshot gallery
│   ├── README.md
│   ├── workbench-tour.md
│   ├── alignment-and-steering.md
│   ├── python-sdk-and-cli.md
│   ├── mathematics-and-architecture.md
│   └── screenshots/
├── examples/                # 4 standalone runnable Python playground scripts (`01`..`04`, zero GPU needed)
├── frontend/                # Vue 3 + Vite source for the 7-tab Interactive Workbench
├── llm_cartography/
│   ├── _mw_backend.py       # Unified `multiobserver_cuda` (GPU) / `multiobserver` (CPU) & `statedrive` selector
│   ├── alignment.py         # 5-space de-lexicalized alignment battery, `SupervisedMultiWitness` & Cayley proof
│   ├── battery.py           # 28 canonical concept spaces (1,724 prompts across 7 realms) & book demos
│   ├── engine.py            # `LLMCartography` runtime: Blind-64D lenses, word-stream scanner, book tracer & radar
│   ├── glasses.py           # `Eq1ExternalGlassesBank`: M-witness shared-frame observer prescriptions
│   ├── long_context.py      # `Sink+Entropy` law, `SinkScrubber`, `ManifoldGuard`, `Koopman` & `Solo-TCH`
│   ├── pontryagin.py        # `PontryaginManifoldFlow` & `PontryaginTransverseAtlas` symplectic chart transport
│   ├── tomography.py        # `FastDualZCA`, 3-witness Skew-Schur bases & composed `(L, D, 64)` blind lenses
│   ├── numpy_backbone.py    # Pure-NumPy quantized `Qwen2.5-0.5B` & `SmolLM-135M` runner (zero PyTorch needed)
│   ├── viz.py               # Publication Matplotlib dashboards (`.png`/`.svg`) & standalone `.html` exporter
│   ├── server.py            # Zero-dependency multi-threaded HTTP REST server (`/api/*`) + static UI host
│   ├── cli.py               # `llm-cartography` CLI entrypoint
│   ├── data/                # Prebuilt 28-space atlas, 5-space alignment atlas, 3D shapes & Blind-64D lenses
│   └── ui/                  # Precompiled Vue 3 static bundle + quantized `SmolLM-135M` & `Qwen2.5-0.5B` shards
├── tests/                   # 9-suite verification runner (unit, alignment, CLI, figures & HTTP endpoints)
└── justfile                 # One-command task recipes (`just ui`, `just examples`, `just test`, `just doctor`)
```

---

## Mathematical Foundations

Every component is grounded in exact, parameter-free linear and symplectic operator identities (see [**`docs/mathematics-and-architecture.md`**](docs/mathematics-and-architecture.md)):

- **Zero-PCA Multi-Witness Identification**: Across $M \ge 3$ error-orthogonal views $h_m = A_m s + \varepsilon_m$, bilinearity of covariance over `+` annihilates private static on off-diagonal blocks ($\Sigma_{ij} = A_i \Sigma_s A_j^\top$) while preserving intrinsic manifold curvature inside the $K = 64$ shared subspace.
- **Hollow-Shell Kurtosis & Rational Cayley Rotations**: Planar radial kurtosis $\kappa_{\text{rad}} < 2$ distinguishes curved phase shells from filtered white noise, and rational Cayley rotations $R(t) = (1+t^2)^{-1}\bigl[\begin{smallmatrix}1-t^2 & -2t \\ 2t & 1-t^2\end{smallmatrix}\bigr]$ steer states along 2D Stiefel planes with exact norm preservation (`0.0%` shell drift).
- **Four Hard Epistemic Guardrails**: Enforces explicit boundaries on unanchored coordinate naming (`Limit 1`), minimum $M_{\text{eff}} \ge 3$ calibration multiplicity (`Limit 2`), pairing alignment gauges with `Epistemic Familiarity` for unmemorized facts (`Limit 3`), and complementing internal stance telemetry with external tool sandboxing (`Limit 4`).
