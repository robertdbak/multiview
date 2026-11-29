# `statedrive`

State algebra for **LLM & voice steering**, **showing LLMs have internal emotions rather than acoustic speech patterns**, **emotion & state cloning**, **moving states between models**, and **model-to-model driving** — layered cleanly on top of [`multiobserver`](../multiobserver/README.md) and [`unbundle`](../unbundle/README.md).

---

## How `statedrive` Uses Our Other Packages

`statedrive` does **not** re-implement shared-manifold identification, EIV regression/classification, group-disjoint splitting, sink scrubbing, Mahalanobis support guards, or mixed-precision weight surgery. Instead, it builds directly on the sibling packages in `packages/`:

| Sibling Package | Dependency Role | What `statedrive` Delegates to It |
|---|---|---|
| **`multiobserver`** | **Required core** | `MultiObserverCalculus`, `SupervisedMultiObserver`, `ClassificationMultiObserver`, `audit_observers`, `Observer`, `orthonormal_basis`, `project_off`, `split_groups`, `SinkScrubber`, `scrub_observer_sinks`, `ManifoldGuard` |
| **`multiobserver`** | Optional (`[harmonic]`) | `HarmonicMultiObserverCalculus` (`StateBus.fit(..., harmonic=True)`) and `HarmonicSupervisedMultiObserver` (`decompose_affect_vs_speech_patterns(..., harmonic=True)`) for curved cross-model maps |
| **`multiobserver`** | Optional (`[cuda]`) | `multiobserver.*` (`cuda=True`) closed-form `cuBLAS`/`cuSOLVER` GPU acceleration (`100%` `.save_npz()` compatible with CPU) |
| **`unbundle`** | Optional (`[unbundle]`) | `decompose_mixed_subspace` via `sd.compress_weight_with_unbundle(...)` — quantizes private weights to `INT2`/`INT3`/`INT4` while keeping `StateBus`, `StanceBank`, and `DialBank` directions exact in `FP16` (`1.0000` cosine) |
| **`torch`** | Optional (`[torch]`) | `TorchSteerPlug` zero-wrapper forward hooks for Hugging Face LLMs (`SmolLM`, `Qwen`, `LFM`, `Llama`, `Mistral`, `RoBERTa`), TTS (`Pocket-TTS`, `Qwen3-TTS`, `Maya1`, `Chatterbox`), and `DiT` |

---

## Install

```bash
# Core pure-NumPy + multiobserver install
pip install -e ./multiobserver -e ./statedrive

# With optional harmonic, CUDA, unbundle, and PyTorch extras
pip install -e ./multiobserver -e ./multiobserver -e ./unbundle
pip install -e "./statedrive[torch]"
```

---

## The 5 Base Operations

### 1. Showing LLMs Have Internal Emotions, NOT Speech Patterns (`modality.py`)
Across unrelated text LLMs (`0.135B` to `123B`), paired `(scenario, emotion) - (scenario, neutral)` states share a universal affective geometry (`r = 0.83..0.998` RDM agreement) plus punctuation clause bar lines (`~1.6 bits/word`). Yet silent text is a musical *score*, not an acoustic waveform: text-only LLMs have never heard pitch contours (`F0`), glottal effort, breathiness, or cadence, leaving `~84–87%` of spoken melody variance undetermined (`speech_pattern_r2_from_llm ≈ 0.05..0.15`).

Predicting speech delivery from a text LLM via MSE `E[u_speech | h_LLM]` averages incompatible melodies into a flat `"newsreader"` voice (`~70%` variance loss). `SpeechPatternEnactor` and `shape_speech_contour` restore `1.0x` natural prosodic excursion with seed-locked determinism:

```python
import statedrive as sd

report = sd.decompose_affect_vs_speech_patterns(
    {"smollm": H_smol, "qwen": H_qwen},          # single (N, D) array OR multi-witness dict!
    {"pocket_tts": H_pock, "qwen_tts": H_qtts},
    emotion_targets=affect_ratings,
    speech_patterns=f0_and_cadence,
    groups=sentence_ids,
    content_features=lexical_embeddings,
    clause_timing=pause_durations,
)
print(report.summary())

# Enact full-variance prosody without MSE melody flattening:
enacted_speech_states = report.enactor.enact(H_smol_new, seed=0, commitment=1.0)
```

### 2. Voice, LLM & DiT Manifold Steering (`manifold.py`, `calibrate.py`, `stances.py`, `steering.py`)
- **`SharedCore` / `FactorisedCore` + `ModelLayerViews` / `fit_model_layer_views` + `ChartPlan` (`manifold.py`)**: curved shared-manifold steering via RealNVP diffeomorphism `G = V_shared @ phi`, per-layer view projections (`core_to_layer_map`), WLS shared-state readout (`read_shared_wls`), content-subspace decoupling (`v_phon` / `content_basis`), `FlowManifoldGuard`, `ManifoldSheet` local tangent sheets, `ImagePerceiver`, and `compile_chart_plan(..., ortho_mode="auto", ortho_metric="pullback")`.
- **Intrinsic Layer Coordinates & Cross-Model Alignment (`manifold.py`, `calibrate.py`)**:
  - **Zero `%`-depth heuristics**: `layer_fisher_information`, `intrinsic_layer_geometry`, `select_intrinsic_layers`, and `align_layers_across_models` replace fixed fractional-depth rules (`0.50 * L`, `0.78 * L`) with two dimensionless invariants: shared-core readability $R^2_{\text{style}}(l)$ and output-frame cosine $c_{\text{out}}(l) = \cos_F(A_{l,\text{style}}, A_{L-1,\text{style}})$ (plus Woodbury Fisher trace $\mathrm{tr}(P_{\text{style}} \mathcal{I}_l)$, which automatically rejects skip-diluted U-Net tail blocks and collapsed LLM unembedding heads).
  - **Image / DiT / U-Net / Vision-LLM**: `select_image_layers`, `ImageProfile`, and `late_step_schedule` — separates intrinsic block stage (`semantic` vs. `look_keep_shapes` readout cone) from denoising step crystallisation (`start_frac=0.55` holds `0.0` while 3D geometry & silhouettes crystallize at high noise, then ramps over late steps).
  - **Text LLMs**: `select_llm_layers_for_axis`, `fit_jacobian_weights`, and `fit_pullback_dirs` — finds each property's own decision depth `tau_k` (e.g. refusal/epistemic routing mid-stack vs. surface register/ending late) and VJP-weights layers strictly below `tau_k`.
  - **Speech TTS**: `select_tts_layers` (`frame_synchronous_layers` + retention decay for flow-matching/AR TTS + `TTSProfile`), plus `TrustRegion` and `PromptGate`.
- **`StanceBank` & `DialBank` (`stances.py`)**: paired `(pair, stance) - (pair, neutral)` vectors with `without_common_axis()` (for clean RDM geometry and active-set ridge `read()`) and exact scale-invariant biorthogonal control duals `D_bio` satisfying `W^T D_bio = I_m` (`+1 SD` on `energy` changes `pitch` and `warmth` by `0.0`).
- **`SteerPlan` + `compile_steer_plan` (`steering.py`)**: unifies automatic multi-axis mixing (`suggest_ortho_mode` -> `"none"` / Löwdin `"symmetric"` polar `U @ V^T` / priority `"sequential"` Gram-Schmidt), `FeedbackRegime` (`CLOSED_LOOP` vs `TRAJECTORY_SHIFT`), `NormRegime` (`RADIAL_AMPLITUDE`, `SPHERICAL`, `SINK_AWARE_SPHERICAL`), `floor=True` top-ups, `PinSpec(..., slow_decay=0.9)`, `project_off` content protection, and `multiobserver.ManifoldGuard`.

```python
dials = sd.DialBank.fit(H_train, {"pitch": f0_hz, "energy": rms_db, "warmth": warmth}, groups=speaker_ids)

plan = sd.SteerPlan(
    axes=[sd.AxisSpec(name="energy", strength=1.5, schedule=sd.ramp(0, 12, 0.3, 1.0))],
    pins=[sd.PinSpec(name="pitch", band=0.20, slow_decay=0.9)],
    protect_basis=content_basis,
    guard=sd.ManifoldGuard(quantile=0.99).fit(H_train),
    norm_regime=sd.NormRegime.SINK_AWARE_SPHERICAL,
    ortho_mode="auto",
    floor=True,
    read=["energy", "pitch"],
)
hook = sd.compile_steer_plan(plan, dial_bank=dials, default_layers=[12, 13, 14])
```

### 3. Emotion & State Cloning (`cloning.py`)
Extracts a donor's affective state (`~85%` held utterance-wide stance + `~15%` normalized dynamic contour) stripped of donor words (`content_basis`), speaker identity (`identity_basis` / `donor_baseline`), and `<bos>` attention sinks, then transplants it onto any target length or model:

```python
clone = sd.extract_state_clone(h_donor, bus=bus, donor_model="lfm_llm", drop_first_token=True)
h_target_steered = sd.apply_state_clone(h_target_dry, clone, bus=bus, target_model="qwen_tts")
```

### 4. Moving Emotions & States Between Models (`transfer.py`)
Covers all three cross-model regimes plus `unbundle` weight protection:
1. **`StateBus` & `ContrastGeometry` (`M >= 3` aligned views + `O(1)` `onboard`)**: backed by `multiobserver` (`MultiObserverCalculus`, `HarmonicMultiObserverCalculus`, or `multiobserver`), supporting Bayesian PoE (`encode_poe`), deterministic `move_state(..., realize="mmse")`, variance-preserving posterior draws `move_state(..., realize="sample")`, reusable multi-model contrast-axis extraction (`ContrastGeometry.fit(...)`), and zero-retraining `bus.onboard("new_model", H_new, reference_views=...)`.
2. **`ProcrustesBridge` (`M = 2` paired stance banks)**: rank-`r` orthogonal Procrustes rotation + median step-norm ratio transferring even unseen held-out emotions (`0.84–0.96` native efficacy).
3. **`CrossModalStanceBridge` (unpaired `Text LLM -> Speech TTS`)**: maps BPE text clause states to 12.5 Hz audio TTS emotion shifts + coupled pace/contrast hints with smooth neutrality gating.
4. **`compress_weight_with_unbundle` (`statedrive -> unbundle`)**: protects `StateBus`, `StanceBank`, and `DialBank` subspaces in `FP16` while quantizing remaining private weights to `INT2`/`INT3`/`INT4`.

### 5. Driving (`driving.py`, `torch_hooks.py`)
- **`LLMToVoiceDriver`**: segments text into prosodic clauses, reads clause-final emotional commitment from an LLM, crossfades smoothly across punctuation breaks, shapes voiced-gated pitch/energy contours, and emits a `VoiceDrivePlan` -> `TrajectoryDriver`.
- **`TrajectoryDriver`**: step-by-step or length-stretched `(T, D)` driving (plus streaming `.append_step(...)`).
- **`ClosedLoopDriver`**: live mid-generation feedback controller adjusting dials from internal scale readings.
- **`TorchSteerPlug`**: zero-wrapper context manager (`with plug.capture(...)`, `with plug.steer(hook)`) for any PyTorch Transformer or flow-LM.

---

## Layout & Runnable Examples

- `statedrive/linalg.py` — `multiobserver` re-exports (`Observer`, `SinkScrubber`, `ManifoldGuard`, `orthonormal_basis`, `project_off`, `split_groups`), `build_neural_witnesses`, `pool_token_spans`, `SubspaceOT`, GCV `ridge_regression`
- `statedrive/manifold.py` — `SharedCore`, `FactorisedCore`, `ModelLayerViews`, `fit_model_layer_views`, `StreamingLayerViewFitter`, `BiorthogonalDialBank`, `FlowManifoldGuard`, `ChartPlan` / `compile_chart_plan`, `ManifoldSheet`, `ImagePerceiver`
- `statedrive/calibrate.py` — `ImageProfile`, `select_image_layers`, `late_step_schedule`, `select_llm_layers_for_axis`, `TTSProfile`, `select_tts_layers`, `fit_jacobian_weights`, `fit_pullback_dirs`, `LayerStats`, `TrustRegion`, `PromptGate`
- `statedrive/stances.py` — `StanceBank` (common-mode deconfounding, RDM agreement) & `DialBank` (`W^T D_bio = I`)
- `statedrive/modality.py` — `decompose_affect_vs_speech_patterns`, `SpeechPatternEnactor`, `shape_speech_contour`
- `statedrive/transfer.py` — `StateBus`, `ModelPort`, `ProcrustesBridge`, `CrossModalStanceBridge`, `compress_weight_with_unbundle`
- `statedrive/cloning.py` — `ClonedState`, `extract_state_clone`, `apply_state_clone`
- `statedrive/steering.py` — `SteerPlan`, `AxisSpec`, `PinSpec`, `FeedbackRegime`, `NormRegime`, `suggest_ortho_mode`, `compile_steer_plan`
- `statedrive/driving.py` — `TrajectoryDriver`, `LLMToVoiceDriver`, `VoiceDrivePlan`, `ClosedLoopDriver`
- `statedrive/torch_hooks.py` — `TorchSteerPlug`, `CaptureBuffer`, `capture_text_clauses`
- `examples/01_emotions_not_speech_patterns.py` — Affect vs. speech-pattern audit + `SpeechPatternEnactor`
- `examples/02_clone_transfer_and_drive.py` — `StateBus` + `O(1)` onboarding + emotion cloning + `LLMToVoiceDriver`
- `examples/03_protected_unbundle_compression.py` — `INT3` weight compression protecting steering & bus subspaces
- `examples/04_shared_manifold_marimo_demo.py` — Interactive `marimo` notebook (`marimo edit examples/04_shared_manifold_marimo_demo.py`) comparing `Sana-0.6B` DiT & `SD-1.5` U-Net on the shared image core with live intrinsic layer selection & Sobel shape-lock telemetry
