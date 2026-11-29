# `code/packages` — Multi-Observer Algebra, Steering, Observer-LLM & Cartography Workspace


## Preface 

This started as an experiment in trying to move emotions in TTS models, and comparing ones that do not support emotion steering with ones that do. But as time went by the experiments pulled in different ways of trying to figure out the geometry inside, and then the mathematics started to become simpler.

None of this would be possible without the usage of Google Gemini models, which enabled using mathematical theories like programming libraries (as long as you know what they do), which was a surreal experience. 

There are probably issues here, and the implementations are in many places simple, but at this point I'm tired of trying to make it break on one hand, and on the second hand cleaning and testing what works. Most of the implementations around LLMs are proofs of concept (aligment, fact injections, epistemic hallucination detection).

I'm fully open to the idea of being wrong, but practical usage seems to show it working. 

## Description


A unified `uv` workspace of **6 active Python packages** built around one shared foundation: **closed-form Multi-Observer Algebra (`multiobserver`)**.

Whenever an underlying state $s(x)$ is observed through $M_{\text{eff}} \ge 3$ independent imperfect lenses (physical sensors, frozen foundation models, or neural layers), cross-observer covariance cancels observer-private noise $\Psi_m$ **in closed form without ground-truth labels or SGD**. Every layer of this workspace builds on that separation: separating signal from private noise on CPU & CUDA (`multiobserver`), interactive scientific auditing (`observer-lab`), separating reasoning from static facts (`unbundle`), reading and spherically steering LLM/voice/multimodal internal states (`statedrive`, `observer-llm`), and mapping all-layer LLM geometry (`llm-cartography`).

```mermaid
flowchart TD
    subgraph Core["1. Core Multi-Observer Algebra & Workbench"]
        MO["multiobserver v0.3.0 (Unified CPU NumPy + CUDA TorchBackend)"]
        OL["observer-lab (Scientific Observer Workbench + ECharts UI)"]
        MO --> OL
    end

    subgraph Epistemic["2. Provenance & Subspace Surgery"]
        UB["unbundle (pure NumPy)"]
        MO --> UB
    end

    subgraph Steering["3. Cross-Model Steering & Observer LLM Engine"]
        SD["statedrive"]
        OLLM["observer-llm (MultiObserverLLMEngine + OpenAI /v1)"]
        MO --> SD
        MO & SD --> OLLM
        UB -. optional .-> SD
        UB -. optional .-> OLLM
    end

    subgraph Carto["4. Representation Analysis & Alignment"]
        LC["llm-cartography (tomography + 7-tab UI)"]
        MO & SD --> LC
    end
```

---

## Package Catalog

### 1. Core Multi-Observer Algebra & Scientific Workbench

| Package | Runtime | CLI / UI | What it does |
| :--- | :--- | :--- | :--- |
| [**`multiobserver`**](multiobserver/README.md) | Pure NumPy + lazy PyTorch CUDA | — | Unified CPU & CUDA 4-step Multi-Observer Calculus (`MultiObserverCalculus`, `SupervisedMultiObserver`, `ClassificationMultiObserver`), H4 harmonic lifting (`HarmonicMultiObserverCalculus`, `HarmonicSupervisedMultiObserver`), causal structure & interventions (`MultiObserverStructure`), Kalman/RTS + Weak-SINDy dynamics (`MultiObserverDynamics`), closed-form full-dense-$\Psi_m$ Three-Cornered Hat (`MinimalCoreAlgebra`), pure-algebraic Cayley-CD helices & hollow-shell tests, sink scrubbing, and Rubin missing-channel marginalization. |
| [**`observer-lab`**](observer-lab/README.md) | Pure NumPy (+ optional Parquet/Excel/AnnData/FastAPI/ECharts/WASM Typst) | `observer` (`:8770`) | Scientific **Observer** workbench: multi-file CSV/TSV/Parquet/Excel/AnnData (`.h5ad` OpenProblems.bio)/HDF5/NPZ/PT ingestion with Sample-ID & `asof` timestamp alignment, exact dense-$\Psi_m$ calibration, Solo Glasses, Cross-Observer Translation, Corollary 2 falsification, K-Fold/LOGO CV, hollow-shell & helix diagnostics, Score New Data, in-browser **WebAssembly Typst** PDF builder, and a 5-workspace Vue 3 + ECharts UI. |

### 2. Provenance, Epistemic Routing & Weight Surgery

| Package | Runtime | CLI / UI | What it does |
| :--- | :--- | :--- | :--- |
| [**`unbundle`**](unbundle/README.md) | Pure NumPy | — | Separates LLM reasoning from static world facts. Provides `0`-GPU incremental intact-unit provenance indexing (`ProvenanceStore`, cryptographic `Citation` audits, `0.17 ms` single-file edits), hidden-state epistemic gates (`ThreeBandGate`, `HorizonGate`, `FamiliarityAxis`, `PointerHopEngine` with $O(1)$ KV traversal), and subspace-protected `INT2`/`INT3`/`INT4` weight surgery (`unbundle.optimize`) that preserves sink, $\Psi_m$, and epistemic axes at `FP16`. |

### 3. Cross-Model State Steering & Interactive Demos

> **Multi-LLM Cross-Use Cookbook:** See [**`MULTI_LLM_GUIDE.md`**](MULTI_LLM_GUIDE.md) for end-to-end recipes showing how multiple frozen LLMs calibrate and upgrade each other (`Eq1ExternalGlassesBank` `.npz` sidecars, bidirectional `0`-label classifier transfer, `StateBus` hidden-state translation & $O(1)$ model onboarding, and `1 Large + 2 Small` on-policy fleet calibration).

| Package | Runtime | CLI / UI | What it does |
| :--- | :--- | :--- | :--- |
| [**`statedrive`**](statedrive/README.md) | Pure NumPy (+ optional PyTorch) | — | State algebra for LLM, voice, audio, image, and 3D steering: paired common-mode-deconfounded stance banks (`StanceBank`), exact biorthogonal control dials (`DialBank`), cross-model transfer buses (`StateBus`, `O(1)` Woodbury onboarding, `ProcrustesBridge`), shared multi-model manifolds (`SharedCore`, `ContrastGeometry`), prosody enactment (`LLMToVoiceDriver`, `SpeechPatternEnactor`), calibrated `"known / unknown"` epistemic scales (`statedrive.epistemic`), and zero-wrapper PyTorch hooks (`TorchSteerPlug`, `HFSteer`). |
| [**`observer-llm`**](observer-llm/README.md) | PyTorch CUDA / Pure NumPy core | `observer-llm` (`:8000` / `/v1`) | Unified Multi-Observer LLM onboarding (`onboard`), GPU-native internal reading (`GpuObserverReader`), VJP-calibrated biorthogonal spherical steering (`SteerPlan`), `0`-MAC lossless suffix speculative decoding (`PromptSuffixLookupIndex`), and stdlib OpenAI-compatible `/v1` HTTP/SSE server (`llama-swap` ready). |

### 4. LLM Representation Geometry & Analysis

| Package | Runtime | CLI / UI | What it does |
| :--- | :--- | :--- | :--- |
| [**`llm-cartography`**](llm-cartography/README.md) | Pure NumPy (+ optional PyTorch / Vue 3 / WebGPU) | `llm-cartography` (`:8787`) | Category-blind all-layer (`L0 .. L_max`) LLM tomography (Zero-PCA Dual-QR SVD + `SinkScrubber`), AI alignment & deception / dual-use attack-vs-defense scanner (`llm_cartography.alignment`), symplectic Pontryagin transversality & curvature horizons (`256 → 128K` context calculus), 28-space canonical concept battery, runnable `examples/`, publication visualizers, and a 7-tab Vue 3 + WebGPU workbench. |

---

## Quickstart

### Install with `uv` (recommended)

The workspace root [`pyproject.toml`](pyproject.toml) wires all 6 active Python packages together as local `[tool.uv.sources]`:

```bash
cd code/packages
uv sync --all-packages
```

Or install only the pure-NumPy packages with `pip`:

```bash
pip install -e ./multiobserver -e ./unbundle -e ./statedrive -e ./observer-llm
```

### Launch Workbenches, Servers & Tests (`just`)

Run `just` in `code/packages/` to see all commands:

| Command | Action |
| :--- | :--- |
| `just observer-llm` | Launch `observer-llm` OpenAI `/v1` server (`:8000`, default `Qwen/Qwen3-0.6B`) |
| `just observer-llm-onboard Qwen/Qwen3-0.6B` | Pull, calibrate `.npz` bundle, and verify a new CausalLM |
| `just observer` | Launch Observer Lab Visual Scientific Workbench (`:8770`) |
| `just observer-demo` | Run Observer Lab OpenProblems.bio showcase audit in terminal |
| `just cartography` | Launch 7-tab LLM Cartography Workbench (`:8787`) |
| `just statedrive` | Run core `statedrive` examples (`01..03`) |
| `just statedrive-ui` | Launch `statedrive` interactive Marimo shared-manifold demo (`:2718`) |
| `just marimo-list` | List all 6 interactive Marimo notebooks across the workspace |
| `just marimo <name>` | Launch any Marimo notebook (`multiobserver`, `unbundle`, `statedrive-img`, `statedrive-bus`, `observer-llm`, `cartography`) |
| `just test-marimo` | Run `marimo check` + headless cell execution across all 6 Marimo notebooks |
| `just test-all` | Run pytest across the workspace |
| `just pull-presets` | Download lightweight HF presets (`Qwen2.5-0.5B-Instruct`, `SmolLM-135M`) |

---

## Related Scripts

- **[`scripts/pick_py.sh`](scripts/pick_py.sh)** — Shared Python interpreter selector used by all workspace `justfile`s (override with `PYTHON_BIN=/path/to/python`).
