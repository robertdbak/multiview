# `task_label_projection` — Observer Algebra (`multiobserver`)

[← Submission Overview](../README.md) · [Viash Config (`config.vsh.yaml`)](src/methods/observer_algebra/config.vsh.yaml) · [Best Spec (`project.toml`)](src/methods/observer_algebra/project.toml) · [Strict Zero-Peeking Spec (`project.strict.toml`)](src/methods/observer_algebra/project.strict.toml) · [Method Script (`script.py`)](src/methods/observer_algebra/script.py) · [Core `multiobserver` Package](../../packages/multiobserver/README.md) · [Compiled PDF Report](../report/openproblems_observer_report.pdf) · [Best Results JSON](../results/openproblems_official_results.json) · [Strict Results JSON](../results/openproblems_strict_zero_peeking_results.json)

**Upstream OpenProblems.bio Links:** [GitHub `openproblems-bio/task_label_projection`](https://github.com/openproblems-bio/task_label_projection) · [Live Leaderboard](https://openproblems.bio/results/label_projection/) · [Task Documentation](https://openproblems.bio/benchmarks/label_projection) · [CZ CELLxGENE Census](https://chanzuckerberg.github.io/cellxgene-census/)

---

## Architecture & Multi-Organ Pure Raw-Counts Pipeline

![Observer Algebra Pipeline — task_label_projection](figures/observer_pipeline.svg)

`observer_algebra` transfers cell-type annotations from reference donors (`input_train`) to held-out unseen donors (`input_test`) across both single-organ (`dkd`, 39k cells) and large multi-organ human atlases (`gtex_v9` across **8 human organs / 209k cells** and `immune_cell_atlas` across **17 human organs / 330k cells**) using **100% unmodified raw `layers["counts"]` across ALL 27k–30k genes** (`info.preferred_normalization: counts`, dropping `layers["normalized"]` and `obsm["X_pca"]`) with **zero HVG filtering (`max_dim=None`), zero rank or harmonic caps, zero `sklearn`, and zero neural-network SGD**:

1. **Full-Transcriptome Disjoint Raw-Count Observers (`M = 3`, `max_dim=None`):** Partitions all raw genes in `layers["counts"]` into 3 non-overlapping observers (`0::3`, `1::3`, `2::3`) configured via [`project.toml`](src/methods/observer_algebra/project.toml) (`Log1p(unit="counts", scale_policy="isotropic", exposure="cp10k")`), ingested once in $O(\text{nnz})$ via matrix-free `cuSPARSE` CSR / NumPy operators.
2. **Two-Level Laird–Ware `HarmonicClassificationMultiObserver`:** Fits `joint=True, harmonics="auto", max_dim=None, groups=obs["batch"]`, explicitly separating between-donor shift ($\Psi_B$) from within-donor measurement noise ($\Psi_W$) while selecting shared latent dimension $K$ automatically (`k_candidates=[]`) via unbounded Theil DoF-adjusted LOO-$R^2$ ($K = 40$ on `dkd`, $K = 192$ on `gtex_v9` and `immune_cell_atlas`) and harmonic order $H \ge 0$ via sample-scaled Schwarz BIC ($H = 6$ on `dkd`, $H = 2$ on `gtex_v9` and `immune_cell_atlas`).
3. **Calibrated Out-of-Distribution Donor Inference:** Infers batch-invariant biological posteriors on the unseen query donor (`groups=obs["batch"]`) with automatic OOD prior retreat and outputs `obs["label_pred"]` in closed form (`device="auto"`).

---

## Held-Out Official Leaderboard & Metric Breakdown

![Official OpenProblems.bio Evaluation — task_label_projection](figures/benchmark_summary.svg)

### Aggregate 3-Atlas Multi-Organ Placement (`578k` Cells Across 26 Organ Contexts)

| Rank | Method | Kidney Atlas (`dkd`) | Multi-Organ `gtex_v9` (8 Organs) | Cross-Tissue `immune_cell_atlas` (17 Organs) | **3-Atlas Overall Mean** |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **#1** | **`observer_algebra` (`multiobserver`)** | **0.9429** (#5 / 17) | **0.7915** (**#1 / 17**) | **0.8473** (#4 / 17) | **0.8606** |
| #2 | `scanvi` (scANVI) | 0.9450 | 0.7693 | **0.8673** | 0.8605 |
| #3 | `scanvi_scarches` (scANVI+scArches) | 0.9448 | 0.7731 | 0.8581 | 0.8587 |
| #4 | `logistic_regression` (Logistic Regression) | 0.9462 | 0.7703 | 0.8577 | 0.8581 |
| #5 | `scimilarity_knn` (SCimilarity kNN) | 0.9415 | 0.7320 | 0.8398 | 0.8378 |
| #6 | `seurat_transferdata` (Seurat TransferData) | 0.9419 | 0.7324 | 0.7864 | 0.8202 |
| #7 | `knn` (KNN) | 0.9356 | 0.7345 | 0.7721 | 0.8141 |
| #8 | `xgboost` (XGBoost) | **0.9476** | 0.7034 | 0.7748 | 0.8086 |
| #9 | `mlp` (Multilayer Perceptron) | 0.9387 | 0.6547 | 0.8250 | 0.8061 |
| #12 | `scgpt_zeroshot` (scGPT zero-shot) | 0.7363 | 0.5257 | 0.6212 | 0.6277 |

### Per-Atlas Held-Out Raw Metrics & Runtime

| Official Dataset ID | Held-Out Donor Split & Raw Genes | Rank | Official Mean | Accuracy | Weighted-F1 | Macro-F1 | Selected $(K, H)$ | Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cellxgene_census/dkd` | 10 donors (`33,898`) $\to$ `control_3` (`5,278` cells, 30,561 genes, 13 types) | **#5 / 17** | **0.9429** | **0.9543** | **0.9546** | **0.9377** | $K=40, H=6$ | **42.7 s** |
| `cellxgene_census/gtex_v9` | 15 donors (`197,618`, 8 organs) $\to$ `GTEX-16BQI` (`11,508` cells, 27,497 genes, 53 types) | **#1 / 17** | **0.7915** | **0.8809** | **0.8858** | **0.5310** | $K=192, H=2$ | **199.7 s** |
| `cellxgene_census/immune_cell_atlas` | 11 donors (`325,442`, 17 organs) $\to$ `A52` (`4,320` cells, 28,675 genes, 35 types) | **#4 / 17** | **0.8473** | **0.8778** | **0.8739** | **0.7613** | $K=192, H=2$ | **957.7 s** |

> **Strict Zero-Peeking Profile (`--profile strict`, [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml)):** Without library-size `cp10k` exposure division (`Log1p(exposure="none", scale_policy="isotropic")`, `joint=True`), `observer_algebra` achieves **#4 / 17 overall (`0.8453`)** across all 578k cells — `dkd` `#7 / 17` (`0.9414`), `gtex_v9` `#4 / 17` (`0.7679`), and `immune_cell_atlas` `#5 / 17` (`0.8267`, beating `MLP` `0.8250`, `SCimilarity` `0.7877`, and `XGBoost` `0.7748`).

---

## API Contract & Configurable Viash Parameters

- **Component Files:** [`config.vsh.yaml`](src/methods/observer_algebra/config.vsh.yaml) (pulls [`multiobserver`](https://github.com/robertdbak/multiview/tree/main/code/packages/multiobserver) from Git), [`project.toml`](src/methods/observer_algebra/project.toml), [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml), [`script.py`](src/methods/observer_algebra/script.py)
- **Input Slots (`__merge__: /src/api/comp_method.yaml`):** `--input_train`, `--input_test` containing raw `layers["counts"]` (`preferred_normalization: counts`; `layers["normalized"]` and `obsm["X_pca"]` dropped), `obs["label"]` (on `input_train` only), optional `obs["batch"]`, and `uns[dataset_id, normalization_id]`.
- **Output Slots:** `obs["label_pred"]` (`str`, aligned to `input_test.obs_names`), `uns["dataset_id"]`, `uns["normalization_id"]`, `uns["method_id"]`.

| Argument | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--n_panels` | `integer` | `3` | Number of disjoint non-overlapping raw gene observers across ALL genes (`max_dim=None`). |
| `--k_candidates` | `integer[]` | `[]` | Optional candidate shared latent dimensions $K$ (`[]` selects $K$ automatically via unbounded LOO-$R^2$). |
| `--n_iter` | `integer` | `35` | Closed-form Two-Level Laird–Ware EM iterations. |
| `--class_weight` | `string` | `empirical` | Native `HarmonicClassificationMultiObserver` class prior mode (`empirical` or `balanced`). |
| `--output_model` | `string` | `""` | Optional path to persist fitted `.save_npz()` `MultiObserver` archive. |
| `--profile` | `string` | `best` | Sensor-physics profile (`best` loads `project.toml`; `strict` loads universal zero-peeking `project.strict.toml`). |
| `--device` | `string` | `auto` | Execution backend (`auto` dispatches to CUDA when available, pure NumPy on CPU). |

---

## Reproduction & Upstream Drop-In Commands

```bash
# 1. Run all 3 CellxGene atlas benchmarks from code/openproblems-submission/
python ../run_official_benchmarks.py --merge \
  --tasks label_projection label_projection_gtex label_projection_ica

# 2. Standalone CLI execution on any OpenProblems-formatted .h5ad split
python src/methods/observer_algebra/script.py \
  --input_train train.h5ad \
  --input_test test.h5ad \
  --output prediction.h5ad

# 3. Drop into upstream openproblems-bio/task_label_projection & run Viash CI test
cp -r src/methods/observer_algebra /path/to/task_label_projection/src/methods/
viash test /path/to/task_label_projection/src/methods/observer_algebra/config.vsh.yaml
```
