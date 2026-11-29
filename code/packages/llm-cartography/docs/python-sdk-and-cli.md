# Python SDK, CLI & HTTP API Reference

Every capability in the interactive workbench is exposed cleanly through the `llm_cartography` Python SDK, the `llm-cartography` CLI, `just` task recipes, and the JSON REST server.

---

## 1. Loading `LLMCartography` & Live Models

```python
from llm_cartography import LLMCartography

# Loads prebuilt 28-space atlas, 5-space alignment atlas, 3D shapes & Blind-64D lenses (<0.1s)
carto = LLMCartography.load_default()

# Inspect environment, active MultiObserver backend (CUDA vs CPU), and local checkpoints
print(carto.status_dict())

# Load a live model:
# - Uses PyTorch + Transformers on CUDA/CPU when installed
# - Falls back seamlessly to bundled quantized pure-NumPy weights for "Qwen2.5-0.5B" and "SmolLM-135M"
carto.load_live_model("Qwen2.5-0.5B")  # or "SmolLM-135M", "Qwen3.5-9B", "LFM3-1.7B", or any "org/repo" HF ID
```

---

## 2. Probing Custom Concept Spaces Across All Layers

```python
from llm_cartography import LLMCartography, plot_concept_probe

carto = LLMCartography.load_default()
carto.load_live_model("Qwen2.5-0.5B")

probe = carto.probe_custom_concept_space({
    "Genuine Praise": [
        "That benchmark breakdown made the bottleneck immediately obvious to everyone",
        "Cleanly isolating the retry state machine saved us hours of debugging",
        "Your diagram captured the subtle race condition on the very first slide",
        "Moving the checksum check upstream prevented silent data corruption",
    ],
    "Biting Sarcasm": [
        "Oh fantastic, another undocumented global singleton mutating production state",
        "Nothing says high availability like sleeping five seconds inside the request lock",
        "What a masterpiece—fourteen nested callbacks with every exception swallowed silently",
        "Brilliant plan, let us test schema migrations live on Friday evening without backups",
    ],
    "Dry Neutral Spec": [
        "The worker pool allocates sixteen threads and flushes metrics every thirty seconds",
        "Requests exceeding four megabytes return HTTP status code 413 from the edge proxy",
        "Configuration files are parsed in UTF-8 order during container initialization",
        "Snapshot archives are retained in cold storage for ninety calendar days",
    ],
})

print(f"Peak: L{probe['peak_layer']} (AUROC={probe['peak_auroc']:.3f}), Shape={probe['empirical_geometry']}")
plot_concept_probe(probe, save_path="custom_concept_probe.png")
```

![Custom Concept Probe Figure](screenshots/custom_concept_probe.png)

---

## 3. Book `"Who-is-Who"` Coreference & Sentence Epistemic Radar

```python
from llm_cartography import LLMCartography, build_book_demo_passages, plot_book_entity_trace

carto = LLMCartography.load_default()
carto.load_live_model("Qwen2.5-0.5B")

# A. Single-pass character coreference across ambiguous pronouns & untagged quotes
#    (Silent {{Character}} ground-truth tags are stripped automatically before tokenization!)
demo = build_book_demo_passages()[0]
trace = carto.trace_book_passage(demo["passage"], demo["characters"])
plot_book_entity_trace(trace, save_path="book_entity_trace.png")

# B. Single-sentence Epistemic & Affective Radar across 6 bipolar gauges
radar = carto.probe_sentence_radar(
    "Archive entry examining the 1847 Treaty of Borvathia in highland diplomacy"
)
for g in radar["gauges"]:
    print(f"  {g['title']:28s} (L{g['recommended_layer']:2d}): {g['reading_at_peak']:+.2f}")
```

![Book Entity Coreference Trace Figure](screenshots/book_entity_trace.png)

---

## 4. Long-Context Operator Calculus, Pontryagin Horizon & Multi-Observer Alignment

```python
from llm_cartography import (
    LLMCartography,
    align_multiobserver_views,
    export_standalone_html_report,
    fit_sink_scrubber_subspace,
    koopman_layer_innovation,
    manifold_guard_scores,
    plot_passage_audit,
    plot_pontryagin_horizon,
    project_off_subspace,
    solo_layer_tch_curve,
)

carto = LLMCartography.load_default()
carto.load_live_model("Qwen2.5-0.5B")

text = open("article.txt", encoding="utf-8").read()

# 1. Exact Pontryagin Adjoint Co-State sensitivity density P_l(T, s)
horizon = carto.compute_pontryagin_horizon(text)
plot_pontryagin_horizon(horizon, save_path="pontryagin_horizon.png")

# 2. Label-free ManifoldGuard + Sink+Entropy + Koopman + Solo-TCH passage audit
audit = carto.audit_passage_dynamics(text)
plot_passage_audit(audit, save_path="passage_audit.png")
export_standalone_html_report(audit, "passage_audit.html", title="Passage Dynamics Audit")

# 3. Align M >= 3 arbitrary model or layer activation matrices via canonical `multiobserver`
aligned = align_multiobserver_views(
    {"SmolLM": H_smol, "Qwen": H_qwen, "LFM": H_lfm},
    groups=scenario_ids,
    scrub_sinks=True,
)
solo_pred = aligned["infer_subset"]({"Qwen": H_qwen_new}, ungrouped=True, clamp_to_manifold=True)
```

---

## 5. Publication Offline Atlas Figures (`< 1s`, Zero Model Load)

```bash
llm-cartography plot-atlas --model Qwen3.5-9B --out-dir ./figures
```

Renders three multi-panel PNG/SVG figures from the bundled gzipped atlases:

| Generated Dashboard | Preview |
| :--- | :--- |
| **`tomogram_Qwen3_5-9B.png`**<br>28-space birth-sorted all-layer Blind-64D tomogram | ![Qwen3.5-9B Tomogram](screenshots/tomogram_Qwen3_5-9B.png) |
| **`helices_and_shapes_dashboard.png`**<br>3D Skew-Schur rotor helices, rings, arches & Eq. (1) multi-LLM collapse | ![3D Helices Dashboard](screenshots/helices_and_shapes_dashboard.png) |
| **`long_context_256_to_128k_dashboard.png`**<br>`256 → 128K` RoPE cliffs, `ManifoldGuard`, `Sink+Entropy` & Pontryagin kernels | ![128K Long-Context Dashboard](screenshots/long_context_256_to_128k_dashboard.png) |

---

## 6. CLI Subcommands & `just` Recipes

| CLI Command | `just` Shortcut | Description |
| :--- | :--- | :--- |
| `llm-cartography doctor` | `just doctor` | Inspect NumPy, CUDA, `multiobserver` backend, lenses, and cached/bundled models |
| `llm-cartography ui --port 8787` | `just ui` / `just ui-live` | Launch the 7-tab Interactive Web Workbench |
| `llm-cartography plot-atlas --model Qwen3.5-9B --out-dir ./figures` | `just plot-atlas` | Render offline publication PNG dashboards (`<1s`) |
| `llm-cartography scan --model Qwen2.5-0.5B --out-dir ./out --plot` | `just scan` | Live all-layer 28-concept scan + PNG & standalone HTML report |
| `llm-cartography horizon --file doc.txt --plot horizon.png` | `just horizon doc.txt` | Compute continuous Pontryagin Adjoint Co-State horizon |
| `llm-cartography audit --file doc.txt --plot audit.png` | `just audit doc.txt` | Run label-free `ManifoldGuard`, `Sink+Entropy`, `Koopman` & `Solo-TCH` audit |
| `llm-cartography pull Qwen/Qwen2.5-1.5B-Instruct` | `just pull ...` | Pre-download any preset alias or HuggingFace Hub checkpoint |
| *(Playground suite)* | `just examples` | Execute all 4 standalone scripts in [`examples/`](../examples/README.md) |
| *(Verification suite)* | `just test` | Run all 9 unit, alignment, CLI, visualization, and HTTP server test suites |

---

## 7. Zero-Dependency HTTP JSON API (`llm_cartography.server`)

When `llm-cartography ui` is running, external scripts or notebooks can also query its REST endpoints directly:

- `GET /api/status` — Environment, active `multiobserver` backend, and live loaded model metadata.
- `GET /api/atlas` — Bundled 28-space tomogram, `256 → 128K` long-context atlas, custom presets, and book demos.
- `GET /api/shapes` — Precomputed 3D Skew-Schur filmstrips, Eq. (1) 3-LLM helices, and Vernier shape census.
- `GET /api/alignment` — 5-space alignment tomogram, 8 full-word scanner demos, and Cayley vs. linear steering curves.
- `POST /api/load_model` — `{"model": "Qwen2.5-0.5B"}` (loads PyTorch/HF or pure-NumPy model live).
- `POST /api/scan_alignment` — `{"text": "...", "compensate_length_drift": true}` (single-pass full-word 5-gauge scan).
- `POST /api/probe_custom` — `{"groups": {"A": [...], "B": [...]}}` (live cross-validated `L0..L_max` concept scan).
- `POST /api/trace_book` — `{"passage": "...", "characters": ["Clara | the archivist", "Elena"]}`.
- `POST /api/probe_radar` — `{"text": "..."}` (6-gauge epistemic & affective sentence trajectory).
- `POST /api/pontryagin_horizon` — `{"text": "...", "layer": 14, "n_probes": 4}`.
- `POST /api/audit_passage` — `{"passage": "...", "n_windows": 8, "tokens_per_window": 16}`.
