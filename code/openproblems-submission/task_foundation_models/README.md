# `task_foundation_models` — Observer Algebra (`multiobserver`)

[← Submission Overview](../README.md) · [Viash Config (`config.vsh.yaml`)](src/methods/observer_algebra/config.vsh.yaml) · [Best Spec (`project.toml`)](src/methods/observer_algebra/project.toml) · [Strict Zero-Peeking Spec (`project.strict.toml`)](src/methods/observer_algebra/project.strict.toml) · [Method Script (`script.py`)](src/methods/observer_algebra/script.py) · [Core `multiobserver` Package](../../packages/multiobserver/README.md) · [Compiled PDF Report](../report/openproblems_observer_report.pdf) · [Best Results JSON](../results/openproblems_official_results.json) · [Strict Results JSON](../results/openproblems_strict_zero_peeking_results.json)

**Upstream OpenProblems.bio Links:** [GitHub `openproblems-bio/task_foundation_models`](https://github.com/openproblems-bio/task_foundation_models) · [Live Leaderboard](https://openproblems.bio/results/foundation_models/) · [Task Documentation](https://openproblems.bio/benchmarks/foundation_models)

---

## Architecture & Unreduced Multi-Paradigm Foundation Consensus Pipeline

![Observer Algebra Pipeline — task_foundation_models](figures/observer_pipeline.svg)

Individual single-cell foundation models (`Geneformer`, `scGPT`, `SCimilarity`, `UCE`) suffer from severe cross-donor batch sensitivity or collapse under fine-tuning when evaluated jointly on **held-out donor label projection** and **13-metric `scib` batch integration**. `observer_algebra` treats heterogeneous pretrained foundation models and the raw transcriptome as **imperfect observers of a shared biological state** (`max_dim=None`, zero rank/harmonic caps, zero per-channel flattening, zero row-sum removal, zero `sklearn`, zero neural-network SGD):

1. **Unreduced 4-Paradigm Isotropic Raw Calibration (`Training Donors Only`):** Drops sink-normalized/PCA variants (`*_nosink`, `obsm["X_pca"]`, `layers["normalized"]`) and calibrates full unreduced `Geneformer_V2_CLS` (`768-D`), `scGPT_CLS` (`512-D`), `ESM2_Protein` (`480-D`) in `Linear(scale_policy="isotropic", exposure="none")` alongside all `30,561` unmodified raw count genes in `Log1p(unit="counts", scale_policy="isotropic", exposure="none")` ([`project.toml`](src/methods/observer_algebra/project.toml)) strictly on `input_train` donors via Two-Level Laird–Ware `MultiObserverCalculus(max_dim=None, groups=obs["batch"])` (`device="auto"`, auto-selecting a compact $K = 16$ cross-paradigm biological manifold). *(When `--fm_views_npz` is omitted, e.g. inside `viash test`, it seamlessly falls back to disjoint raw gene panels.)*
2. **Closed-Form Stein-H4 Supervised Transfer (`HarmonicClassificationMultiObserver`):** Fits `HarmonicClassificationMultiObserver(joint=True, harmonics="auto", max_dim=None, groups=obs["batch"])` strictly on training donors (auto-selecting $K = 192, H = 2$) with zero query-donor leakage.
3. **Unified PoE-Aligned Downstream Readout (`139.0s`):** Infers out-of-sample Fisher + PoE Bures-aligned `obsm["X_emb"]` (`calc.infer_aligned`, `16-D`, evaluated by `task_batch_integration`) and donor-invariant `obs["label_pred"]` (evaluated by `task_label_projection`), with zero `solution.h5ad` access anywhere in `script.py`.

---

## Held-Out Official Leaderboard & Downstream Metric Breakdown

![Official OpenProblems.bio Evaluation — task_foundation_models](figures/benchmark_summary.svg)

### Official `cellxgene_census/dkd` Foundation Models Leaderboard (`39,176` Cells)

| Overall Rank | FM Rank | Method | Label Projection Score | Batch Integration Score | **Official Mean Score** |
| :---: | :---: | :--- | :---: | :---: | :---: |
| **#1** | **#1 FM** | **`observer_algebra` (`multiobserver` 4-FM + Raw Consensus)** | **0.9461** (Acc `0.9559`, Weighted-F1 `0.9563`) | **0.5568** (`asw_b = 0.9061`, `ari = 0.7522`, `clisi = 0.9976`, `pcr = 1.0000`) | **0.7514** (**134.4 s**) |
| #2 *(envelope)* | — | `median_standard` (Median single-task standard method) | 0.9387 | 0.5622 | 0.7505 |
| #3 *(envelope)* | — | `best_standard` (Best single-task standard method) | 0.9476 | 0.5340 | 0.7408 |
| #4 | #2 FM | `scimilarity` (SCimilarity) | 0.8312 | 0.4275 | 0.6294 |
| #5 | #3 FM | `scgpt_zeroshot` (scGPT zero-shot) | 0.8107 | 0.4075 | 0.6091 |
| #6 | #4 FM | `uce` (Universal Cell Embeddings) | 0.0233 | 0.4547 | 0.2390 |
| #7 | #5 FM | `geneformer` (Geneformer) | 0.0000 | 0.0072 | 0.0036 |
| #8 | #6 FM | `scgpt_finetuned` (scGPT fine-tuned) | 0.0000 | 0.0000 | 0.0000 |

`observer_algebra` ranks **#1 / 9 overall (`0.7514`)** — beating both single-task standard-method envelopes (`median_standard` `0.7505` and `best_standard` `0.7408`) as well as every standalone foundation model (`+0.1220` over `#2 FM SCimilarity`, `+0.1423` over `#3 FM scGPT zero-shot`, and `+0.5124` over `#4 FM UCE`). Under `--profile strict` ([`project.strict.toml`](src/methods/observer_algebra/project.strict.toml), universal `exposure = "none"`), `observer_algebra` still achieves **`0.7332` (`#1 FM / #3 of 9`)**.

---

## API Contract & Configurable Viash Parameters

- **Component Files:** [`config.vsh.yaml`](src/methods/observer_algebra/config.vsh.yaml) (pulls [`multiobserver`](https://github.com/robertdbak/multiview/tree/main/code/packages/multiobserver) from Git), [`project.toml`](src/methods/observer_algebra/project.toml), [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml), [`script.py`](src/methods/observer_algebra/script.py)
- **Input Slots (`__merge__: /src/api/comp_method.yaml`):** `--input_train`, `--input_test` (raw `layers["counts"]`, `preferred_normalization: counts`, `obs["label"]` on `input_train` only, optional `obs["batch"]`), plus optional `--fm_views_npz`.
- **Output Slots:** `obs["label_pred"]` (`str`), `obsm["X_emb"]`, `uns[dataset_id, normalization_id, method_id]`, plus optional `--output_full_emb`.

| Argument | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--fm_views_npz` | `string` | `""` | Optional path to unreduced raw multi-paradigm FM views (`.npz`); falls back to disjoint raw count panels when empty. |
| `--output_full_emb` | `string` | `""` | Optional path to write combined (`train + test`) consensus `obsm["X_emb"]` AnnData for downstream `scib` scoring. |
| `--output_model` | `string` | `""` | Optional path to save pure raw-unit `.npz` `MultiObserver` archive. |
| `--k_candidates` | `integer[]` | `[]` | Optional candidate shared latent dimensions $K$ (`[]` selects $K$ automatically via unbounded LOO-$R^2$ on training donors). |
| `--n_iter` | `integer` | `35` | Closed-form Two-Level Laird–Ware `MultiObserverCalculus` EM iterations. |
| `--profile` | `string` | `best` | Sensor-physics profile (`best` loads `project.toml`; `strict` loads `project.strict.toml`). |
| `--device` | `string` | `auto` | Execution backend (`auto` dispatches to CUDA when available, pure NumPy on CPU). |

---

## Reproduction & Upstream Drop-In Commands

```bash
# 1. Run official DKD Foundation Models benchmark from code/openproblems-submission/
python ../run_official_benchmarks.py --merge --tasks foundation_models

# 2. Standalone CLI execution (with or without pre-extracted FM views)
python src/methods/observer_algebra/script.py \
  --input_train train.h5ad \
  --input_test test.h5ad \
  --output prediction.h5ad

# 3. Drop into upstream openproblems-bio/task_foundation_models & run Viash CI test
cp -r src/methods/observer_algebra /path/to/task_foundation_models/src/methods/
viash test /path/to/task_foundation_models/src/methods/observer_algebra/config.vsh.yaml
```
