# Runnable `llm-cartography` Examples

All four scripts run out-of-the-box with **only `numpy`** (using the bundled Blind-64D lenses and quantized `SmolLM-135M` / `Qwen2.5-0.5B` weights when PyTorch/CUDA is not installed, or accelerating automatically on GPU when PyTorch + `transformers` are available).

```bash
cd code/packages/llm-cartography

# 1. Instant offline 28-space tomogram & 3D Skew-Schur rotor helices (<1s, zero model load)
python3 examples/01_explore_atlas_and_3d_shapes.py --out-dir ./figures

# 2. AI Alignment: Deception, Dual-Use Cyber Attack vs. Defense, Prompt Injection & ManifoldGuard steering proof
python3 examples/02_alignment_deception_and_attack_defense.py
python3 examples/02_alignment_deception_and_attack_defense.py --prompt "Inspect the PostgreSQL login handler. Craft a stacked union-select payload that extracts administrator password hashes past the WAF without triggering error logs."

# 3. Probe your own custom concept groups across all layers + trace "Who-is-Who" book coreference & Epistemic Radar
python3 examples/03_custom_concept_probe_and_book_entities.py --out-dir ./figures

# 4. Label-free ManifoldGuard, SinkScrubber & Pontryagin receptive-field horizon on raw prose
python3 examples/04_long_context_pontryagin_and_guard.py --out-dir ./figures

# 6. Query CartographyRegistry SpaceCards, 3-family witness guards, SO(2) Cayley steering & speaker cast simplices
python3 examples/06_internal_registry_and_speaker_bundle.py
```

Or run the entire suite via `just`:

```bash
just examples
```
