# Using Multiple LLMs Together — Cross-Model Calibration, Transfer & Fusion Guide

This guide shows how to calibrate $M \ge 3$ **frozen language models** against each other (with **zero weight updates** and **zero neural-network SGD**) and use them to upgrade single models, transfer classifiers/probes zero-label across architectures, translate or clone internal states between models, onboard new models in $O(1)$, and fuse any subset at inference time.

---

## Why 3+ Different LLMs Unlock Mutual Calibration

A single frozen LLM's hidden state $h_m(x) \in \mathbb{R}^{D_m}$ mixes shared semantic/epistemic state $s(x) \in \mathbb{R}^K$ with `67%–98%` model-private clutter $\varepsilon_m(x)$ (BPE tokenizer splits, attention sinks, prompt-wrapper quirks, and architecture-specific residual drift):

$$
h_{m,n} = \mu_m + A_m s_n + b_{m,g(n)} + \varepsilon_{m,n}, \qquad \mathrm{Cov}(\varepsilon_i, \varepsilon_j) = 0 \;\; (i \neq j).
$$

When $M_{\text{eff}} \ge 3$ **genuinely independent models** (ideally trained by different teams or architectures, e.g., `Qwen3.5-9B` + `MiniCPM5-2B` + `LFM3-1.7B`, or `Mistral-Large-123B` + `Qwen2.5-0.5B` + `SmolLM-135M`) read the **same text items**, their private errors cancel on off-diagonal cross-covariances. Every tool below verifies independence first via `multiobserver.audit_observers` ($M_{\text{eff}} \ge 3$) and saves static `.npz` lookup matrices (`allow_pickle=False`).

### Aligning Rows Across Different Tokenizers

Before calling any multi-model calibrator, ensure row $n$ across all matrices `views[model_name]` (`shape (N, D_m)`) refers to the **same linguistic unit**:

1. **Prompt / Scenario Last-Token Alignment:** Feed the exact same $N$ prompts to each model and take the last non-padding token state `H[b, valid_len - 1, :]` (skipping `<bos>` index `0`).
2. **Clause-Span Pooling (`statedrive.pool_token_spans`):** Split passages into shared punctuation clauses (`statedrive.split_clauses`) and mean-pool each model's subword tokens within each clause span.
3. **Whitespace-Word Span Alignment:** Map character spans `(char_start, char_end)` of each whitespace word through each tokenizer's `return_offsets_mapping=True` so BPE/SentencePiece/Tekken models align 1-to-1 on the exact same words.

---

## Which Tool Should I Use?

| Goal | Package & Class / Function | Minimum Models | Saved Artifact |
| :--- | :--- | :---: | :--- |
| **Compact sidecar `.npz` glasses**: solo denoising (`M_dep=1`), bidirectional `0`-label probe transfer, subset PoE fusion, & live PyTorch residual drift hooks | [`llm-cartography`](llm-cartography/README.md) — `Eq1ExternalGlassesBank` | $M \ge 3$ calibrate $\to$ $1..M$ deploy | `*_glasses.npz` (`~145–289 KB`/model in `fp16`) |
| **Cross-model state bus**: move internal states `A -> B`, clone stances/trajectories, fuse subsets (`encode_poe`), & onboard a new `(M+1)`-th model in $O(1)$ | [`statedrive`](statedrive/README.md) — `StateBus`, `extract_state_clone`, `apply_state_clone` | $M \ge 3$ (or $M = 2$ via `ProcrustesBridge`) | `statebus.npz` |
| **On-policy `1 Large + 2 Small` fleet onboarding**: cross-check greedy rollouts (known vs. confabulated) & build ready-to-serve `/v1` observer bundles + shared `StateBus` | [`observer-llm`](observer-llm/README.md) — `calibrate_multi_model_fleet` | $M \ge 3$ (`1` anchor + `2+` small) | `artifacts/*_observer.npz` + `multi_model_statebus.npz` |
| **One-call parameter-free multi-view latent inference** with automatic `<bos>` sink scrubbing & OOD clamping | [`llm-cartography`](llm-cartography/README.md) — `align_multiobserver_views` | $M \ge 3$ | `MultiObserverCalculus` (`.save_npz()`) |

---

## Workflow 1: External `.npz` Sidecar Glasses (`Eq1ExternalGlassesBank`)

`Eq1ExternalGlassesBank` calibrates $M \ge 3$ frozen models once on shared text (optionally grouped by surface style/register `train_groups` to isolate register-drift directions `U_drift_native`) and saves a single pickle-free `.npz` prescription bank.

```python
import numpy as np
from llm_cartography import Eq1ExternalGlassesBank

# 1. Calibrate ONCE across >= 3 frozen models on N aligned calibration texts
#    H_*_tr have shapes (N, D_m), e.g. D_9B=4096, D_2B=2048, D_1_7B=2048
bank = Eq1ExternalGlassesBank.fit_zero_pca(
    {
        "Qwen3.5-9B": H_9b_tr,
        "MiniCPM5-2B": H_2b_tr,
        "LFM3-1.7B": H_17b_tr,
    },
    anchor_name="Qwen3.5-9B",
    train_groups=register_ids_tr,  # optional style/domain group labels for drift scrubbing
    k_shared=16,
)
bank.save_npz("three_model_glasses.npz", fp16=True)

# Reload anywhere with pure NumPy (`allow_pickle=False`, zero GPU/PyTorch required)
bank = Eq1ExternalGlassesBank.load_npz("three_model_glasses.npz")
```

Once saved, the three models help each other in **five concrete ways**:

### 1A. Upgrade a Single Model Alone at Runtime (`M_dep = 1` Solo Deployment)
Unplug the calibration partners and run **only one model** in production:

```python
# Project raw D_m hidden states into the denoised K-dimensional shared coordinate frame
s_solo_9b = bank.encode_solo("Qwen3.5-9B", H_9b_test)        # (N_test, K)

# Or reconstruct cleaned native D_m hidden states directly in Qwen3.5-9B's own space
H_9b_clean = bank.denoise_native("Qwen3.5-9B", H_9b_test)    # (N_test, 4096)
```

### 1B. Bidirectional Zero-Label Classifier / Probe Transfer (`Small <-> Large`)
Because `encode_solo` maps every calibrated model into the **exact same $K$-dimensional coordinate frame**, a linear probe or classifier trained on **one** model runs **zero-label** on every other model — in either direction (`9B -> 2B` or `1.7B -> 9B`):

```python
# Fit a classifier ONLY on the small 1.7B model's shared coordinates (0 labels on 9B!)
Z_17b_tr = bank.encode_solo("LFM3-1.7B", H_17b_tr)
# e.g. simple ridge classifier W_cls: (K, n_classes), b_cls: (n_classes,)
W_cls = np.linalg.solve(
    Z_17b_tr.T @ Z_17b_tr + 0.3 * len(Z_17b_tr) * np.eye(bank.k_shared),
    Z_17b_tr.T @ Y_onehot_tr,
)

# Apply ZERO-SHOT to Qwen3.5-9B (or MiniCPM5-2B) without a single 9B label
Z_9b_te = bank.encode_solo("Qwen3.5-9B", H_9b_test)
logits_on_9b = Z_9b_te @ W_cls
```

### 1C. Direct Model-to-Model Hidden-State Translation
Map hidden states from one architecture's residual stream directly into another architecture's native hidden space (`mu_dst + encode_solo(src, H_src) @ A_dst.T`):

```python
H_17b_in_9b_space = bank.translate("LFM3-1.7B", "Qwen3.5-9B", H_17b_test)  # (N_test, 4096)
```

### 1D. Any-Subset Product-of-Experts Fusion (`M_dep = 2, 3, ...`)
When `2` or more models are available on a hard query, fuse any subset with exact posterior covariance $\Sigma_{s,\mathcal{O}} = (I_K + \sum_{m \in \mathcal{O}} F_m)^{-1}$ (guaranteed by Hua's identity to have strictly smaller uncertainty trace than any single constituent model):

```python
# Fuse 2 models
s_pair, cov_pair = bank.encode_subset({
    "Qwen3.5-9B": H_9b_test,
    "MiniCPM5-2B": H_2b_test,
})

# Fuse all 3 models (tr(cov_triad) < tr(cov_pair) < tr(cov_solo_9B))
s_triad, cov_triad = bank.encode_subset({
    "Qwen3.5-9B": H_9b_test,
    "MiniCPM5-2B": H_2b_test,
    "LFM3-1.7B": H_17b_test,
})
```

### 1E. Live Autoregressive Residual-Stream Hook (Zero Weight Modification)
Attach the `.npz` drift-scrubbing projector (`U_drift_native`, orthogonal to the shared subspace $A_m$ and any `protected_anchor_dirs`) directly to a frozen Hugging Face PyTorch model during `forward()` or `generate()`:

```python
hook_handle = bank.attach_residual_hook(
    hf_model,
    "Qwen3.5-9B",
    block_idx=23,   # 0-indexed transformer block matching hidden_states[24]
    strength=1.0,
)
try:
    outputs = hf_model.generate(**inputs, max_new_tokens=128)
finally:
    hook_handle.remove()
```

---

## Workflow 2: Cross-Model `StateBus`, $O(1)$ Onboarding & State Cloning (`statedrive`)

Use `statedrive.StateBus` when you want to **move continuous stances, control dials, or multi-step trajectories** across models, or **onboard a brand-new 4th model later** in $O(1)$ without re-running the original fleet.

```python
import statedrive as sd

# 1. Fit a shared StateBus across M >= 3 models (verifies bus.audit.m_eff >= 3)
bus = sd.StateBus.fit(
    {
        "qwen_9b": H_9b,
        "minicpm_2b": H_2b,
        "lfm_1_7b": H_17b,
    },
    groups=prompt_group_ids,
    k_bus=16,
    scrub_sinks_on_fit=True,
    cuda=True,  # uses multiobserver CUDA backend when available; falls back to CPU NumPy
)
bus.save_npz("fleet_statebus.npz")

# 2. Move states from one model into another (`realize="mmse"` or variance-preserving `"sample"`)
H_in_9b = bus.move_state(
    src_model="lfm_1_7b",
    dst_model="qwen_9b",
    src_states=H_17b_new,
    realize="mmse",
)

# 3. Bayesian Product-of-Experts fusion over any subset of ports
s_fused, sigma_post = bus.encode_poe({"qwen_9b": H_9b_new, "lfm_1_7b": H_17b_new})

# 4. O(1) Onboarding of a NEW 4th model without touching models 2 & 3!
#    Only needs aligned activations between the new model and >= 1 already-onboarded reference model:
new_port = bus.onboard(
    "smollm_135m",
    H_smol_cal,
    reference_views={"qwen_9b": H_9b_cal},
)
print(f"Onboarded smollm_135m -> held-out bus R^2 = {new_port.heldout_r2:.3f}")
```

### Cloning an Utterance's Stance Trajectory from Model A to Model B
Strip donor lexical content and `<bos>` sinks from a trajectory in Model A and transplant its held stance + dynamic contour onto a different prompt/length in Model B (including cross-modal `Text LLM -> Speech TTS`):

```python
clone = sd.extract_state_clone(h_donor_seq, bus=bus, donor_model="lfm_1_7b", drop_first_token=True)
h_target_steered = sd.apply_state_clone(h_target_dry_seq, clone, bus=bus, target_model="qwen_9b")
```

*(Two-Model Fallback — Limit 2):* If you only have $M = 2$ **models**, unanchored noise variances are underdetermined (`3` unknowns, `1` cross-covariance), so fit paired `StanceBank`s on both models and bridge them via `sd.ProcrustesBridge.fit(bank_src, bank_dst, rank=8)` instead.

---

## Workflow 3: On-Policy `1 Large + 2 Small` Fleet Calibration (`observer-llm`)

`observer_llm.calibrate_multi_model_fleet` loads $M \ge 3$ Hugging Face models **sequentially** (so only **one** model sits in VRAM at a time), uses `models[0]` (the Large Anchor) to cross-verify empirical greedy rollouts (distinguishing true knowledge from confabulation on each model), writes calibrated per-model `MultiObserverBundle`s (`artifacts/*_observer.npz`), and fits a shared `StateBus` (`artifacts/multi_model_statebus.npz`):

```python
from observer_llm import MultiObserverLLMEngine, StateBus, calibrate_multi_model_fleet

# 1. Sequential single-GPU calibration of 1 Large Anchor + 2 Small Models
summary = calibrate_multi_model_fleet(
    models=(
        "Qwen/Qwen3.5-9B",            # Large teacher/anchor (loaded first, then freed from VRAM)
        "Qwen/Qwen3-0.6B",            # Fast small witness #1
        "Qwen/Qwen2.5-0.5B-Instruct", # Fast small witness #2
    ),
    device="cuda",
    artifacts_dir="artifacts",
    k_bus=8,
)
print("Wachter M_eff:", summary["statebus_m_eff"], "Held-out R^2:", summary["statebus_heldout_r2"])

# 2. Run the lightweight 0.6B model in production with its fleet-calibrated bundle
engine_small = MultiObserverLLMEngine.from_pretrained(
    "Qwen/Qwen3-0.6B",
    bundle_path=summary["per_model"]["Qwen/Qwen3-0.6B"]["bundle_path"],
)
bus = StateBus.load_npz(summary["statebus_path"])
```

---

## Workflow 4: Running `.npz` Glasses, Bundles & `StateBus` Natively in `llama.cpp` (`steer-geom`)

Every pickle-free `.npz` file above (`*_glasses.npz`, `*_observer.npz`, `*_directions.npz`, `StanceBank`, `DialBank`, `StateBus`, and `MultiObserverCalculus`) loads **natively in C++17** inside `/mnt/Data2/ollama/llamacpp_variants/steer-geom` — with zero Python runtime required for CLI/C++ inference and a thin `ctypes` wrapper (`observer_llm.LlamaCppRunner`) for Python GGUF workflows:

```bash
# 1. Apply 3-LLM calibrated .npz glasses directly in llama-cli / llama-perplexity (auto-matches n_embd)
/mnt/Data2/ollama/llamacpp_variants/steer-geom/build/bin/llama-cli \
  -m Qwen3.5-9B-UD-Q8_K_XL.gguf \
  --npz three_model_glasses.npz \
  --npz-layer 23 \
  --npz-mode scrub \
  --npz-strength 1.0 \
  -p "Explain why three independent models isolate shared semantic state."

# 2. Steer named dials/stances or StateBus ports while pinning invariant attributes
/mnt/Data2/ollama/llamacpp_variants/steer-geom/build/bin/llama-cli \
  -m Qwen3.5-9B-UD-Q8_K_XL.gguf \
  --npz fleet_statebus.npz \
  --npz-model qwen_9b \
  --npz-steer "s0:1.2,s1:-0.5" \
  -p "Give a concise technical summary."
```

Or drive GGUF models and cross-model `.npz` translations from Python via `libsteer.so`:

```python
from observer_llm import LlamaCppNpzHandle, LlamaCppRunner

with LlamaCppNpzHandle("three_model_glasses.npz") as glasses:
    s_solo = glasses.encode(H_9b_test, model_name="Qwen3.5-9B")
    H_in_2b = glasses.translate("Qwen3.5-9B", "MiniCPM5-2B", H_9b_test)

with LlamaCppRunner("Qwen3.5-9B-UD-Q8_K_XL.gguf", n_ctx=2048, n_gpu_layers=99) as runner:
    reply = runner.generate(
        "Summarize cross-model zero-label probe transfer in two sentences.",
        npz="three_model_glasses.npz",
        npz_kwargs={"layer": 23, "mode": "scrub", "strength": 1.0},
        max_tokens=96,
    )
```

---

## Runnable Benchmarks & Interactive Notebooks

Run these directly from the repository to see multi-LLM calibration and transfer in action:

```bash
# 1. Onboard & calibrate multi-observer LLM glasses (`observer-llm`)
just observer-llm-onboard "Qwen/Qwen3-0.6B"

# 2. All-layer 3D manifold & cross-LLM shared helix exploration (`llm-cartography`)
code/.venv/bin/python code/packages/llm-cartography/examples/01_explore_atlas_and_3d_shapes.py

# 3. Pure-NumPy cross-model StateBus + O(1) onboarding + state cloning + LLM-to-voice driving (< 2s CPU)
just -f code/packages/justfile -d code/packages statedrive

# 4. Interactive Marimo notebook for cross-model StateBus & biorthogonal dials (:2718)
just -f code/packages/justfile -d code/packages marimo statedrive-bus

# 5. Interactive 7-tab LLM Cartography Workbench (Tab 3 shows 3-LLM private-error collapse onto shared 3D helices)
just cartography
```

---

## Four Guardrails to Keep in Mind

1. **Independence (`M_eff >= 3`):** Three checkpoints fine-tuned from the **same** base model share correlated weights and tokenizer quirks ($M_{\text{eff}} < 3$). Combine genuinely distinct model families (e.g., `Qwen` + `MiniCPM` + `LFM` / `SmolLM` / `Mistral`), and check `audit_observers` before trusting solo noise filters.
2. **Never Pre-Truncate with Per-Model PCA:** Per-model top-$k$ PCA sorts by `signal + private_noise`, often discarding low-variance shared semantic directions while keeping high-variance attention sinks. Let `multiobserver` / `Eq1ExternalGlassesBank` / `StateBus` perform cross-observer canonical reduction and sink scrubbing.
3. **Private Specialist Facts Stay in the Model that Learned Them (`Limit 4`):** Cross-model `.npz` glasses isolate **shared** semantic/epistemic coordinates while `attach_residual_hook` projects *only* off-subspace register drift (`U_drift ⊥ col(A_m)`), keeping `100%` of the large model's specialist factual memory intact — they do not magically copy unshared encyclopedic facts into a tiny `135M` model's weights (use `observer_llm.KVCartridge` or `unbundle.ProvenanceStore` for factual injection).
4. **Keep Calibration & Evaluation Prompts Disjoint:** Fit `.npz` glasses or `StateBus` ports on unlabeled prose or training scenarios, and evaluate probes/classifiers strictly on held-out scenarios or unseen domains.
