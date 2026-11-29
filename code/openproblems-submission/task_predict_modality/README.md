# `task_predict_modality` — Observer Algebra (`multiobserver`)

[← Submission Overview](../README.md) · [Viash Config (`config.vsh.yaml`)](src/methods/observer_algebra/config.vsh.yaml) · [Best Spec (`project.toml`)](src/methods/observer_algebra/project.toml) · [Strict Zero-Peeking Spec (`project.strict.toml`)](src/methods/observer_algebra/project.strict.toml) · [Method Script (`script.py`)](src/methods/observer_algebra/script.py) · [Core `multiobserver` Package](../../packages/multiobserver/README.md) · [Compiled PDF Report](../report/openproblems_observer_report.pdf) · [Best Results JSON](../results/openproblems_official_results.json) · [Strict Results JSON](../results/openproblems_strict_zero_peeking_results.json)

**Upstream OpenProblems.bio Links:** [GitHub `openproblems-bio/task_predict_modality`](https://github.com/openproblems-bio/task_predict_modality) · [Live Leaderboard](https://openproblems.bio/results/predict_modality/) · [Task Documentation](https://openproblems.bio/benchmarks/predict_modality) · [NCBI GEO `GSE194122` (NeurIPS 2021 CITE-seq & Multiome)](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122)

---

## Architecture & Zero Pre-Processing Pipeline

![Observer Algebra Pipeline — task_predict_modality](figures/observer_pipeline.svg)

`observer_algebra` translates single-cell profiles across modalities (`GEX ↔ ADT` on CITE-seq and `GEX ↔ ATAC` across up to 116,490 chromatin peaks on Multiome) directly from **100% unmodified raw `layers["counts"]`** (`info.preferred_normalization: counts`, dropping `layers["normalized"]` on input) with **zero neural-network SGD, zero HVG/peak dropping (`max_dim=None`), zero rank or harmonic caps, zero `sklearn`, and zero ad-hoc regression slope tricks**:

1. **Disjoint Raw-Count Observer Panels (`M = 3`, `max_dim=None`):** Partitions all raw Modality-1 count channels (`0::3`, `1::3`, `2::3`) so every gene, protein, or ATAC peak enters once without column dropping or PCA truncation.
2. **Declarative `Log1p` Sensor Geometry (`project.toml`):** Configures physical count units declaratively via [`project.toml`](src/methods/observer_algebra/project.toml) (`Log1p` with `exposure = "cp10k"` + `scale_policy = "isotropic"` on full-transcriptome GEX, `exposure = "row_sum"` + `scale_policy = "isotropic"` on sparse/subsetted ATAC chromatin peaks, and `exposure = "none"` + `scale_policy = "per_channel"` on ADT surface proteins). `multiobserver` executes a single sparse-preserving $O(\text{nnz})$ CSR ingest without mutating `Observer.data`.
3. **Joint Cross-Modality Laird–Ware + Unbounded Algebraic H4 (`HarmonicSupervisedMultiObserver`):** Fits `joint = True` (`allow_joint = "force_true"`, including training Modality 2 as a fourth noisy observer so cross-observer covariance directly recovers the shared cross-modality biological subspace), separates donor/site batch drift (`groups=obs["batch"]`) from within-donor measurement noise, selects shared latent rank $K$ automatically (`k_candidates=[]`) via Theil DoF-adjusted held-out LOO-$R^2$, fixes the latent $O(K)$ gauge via Li's (1992) Stein Principal Hessian Directions, steps harmonic order $H \ge 0$ adaptively via MacKay's (1992) exact Gaussian log marginal evidence, persists the raw-counts model via `.save_npz()`, and maps `.load_npz()` raw-count predictions into OpenProblems' required `output.layers["normalized"]` evaluation slot (`clr`, `log_cp10k`, or `atac_tfidf` with `col_sum` IDF) strictly after prediction.

---

## Held-Out Official Leaderboard & Metric Breakdown

![Official OpenProblems.bio Evaluation — task_predict_modality](figures/benchmark_summary.svg)

### Aggregate Multi-Dataset Placement (`bmmc_cite` + `bmmc_multiome`, Normal & Swap)

| Rank | Method | CITE Normal (`GEX→ADT`) | CITE Swap (`ADT→GEX`) | **CITE Overall** | Multiome Normal (`GEX→ATAC`) | Multiome Swap (`ATAC→GEX`) | **Multiome Overall** | **All-4 Overall Mean** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`observer_algebra` (`multiobserver`)** | **0.6499** (**#1**) | **0.3506** (**#2**) | **0.5003** (**#1**) | **0.1522** (**#2**) | **0.2471** (**#2**) | **0.1996** (**#2**) | **0.3500** |
| #2 | `guanlab_dengkw_pm` (Guanlab-dengkw) | 0.6158 | **0.3678** | 0.4918 (#2) | **0.1603** | **0.2526** | **0.2064** (#1) | 0.3491 |
| #3 | `knnr_py` (KNNR Py) | 0.6042 | 0.3491 | 0.4767 (#3) | 0.1462 | 0.2452 | 0.1957 (#3) | 0.3362 |
| #4 | `knnr_r` (KNNR R) | 0.5644 | 0.3364 | 0.4504 (#4) | 0.1203 | 0.1726 | 0.1464 (#5) | 0.2984 |
| #5 | `lm` (Linear Model) | 0.5425 | 0.2351 | 0.3888 (#5) | 0.1489 | 0.2263 | 0.1876 (#4) | 0.2882 |

### Per-Split Held-Out Raw Metrics & Runtime (NVIDIA RTX 5090, `device="auto"`)

| Official Dataset ID | Split Dimensions | Rank | Official Mean | RMSE | MAE | Cell Pearson $r$ | Feature Pearson $r$ | Selected $(K, H)$ | Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `openproblems_neurips2021/bmmc_cite/normal` | 66,175 $\to$ 1,000 (13,953 GEX $\to$ 134 ADT) | **#1 / 5** | **0.6499** | **0.6120** | **0.4457** | **0.7718** | **0.6511** | $K=24, H=7$ | **50.2 s** |
| `openproblems_neurips2021/bmmc_cite/swap` | 66,175 $\to$ 1,000 (134 ADT $\to$ 13,953 GEX) | **#2 / 5** | **0.3506** | **0.3511** | **0.1650** | **0.7353** | **0.1808** | $K=32, H=3$ | **168.5 s** |
| `openproblems_neurips2021/bmmc_multiome/normal` | 26,745 $\to$ 1,000 (13,431 GEX $\to$ 10,000 ATAC) | **#2 / 5** | **0.1522** | **0.5110** | **0.1151** | **0.1581** | **0.1043** | $K=14, H=1$ | **48.5 s** |
| `openproblems_neurips2021/bmmc_multiome/swap` | 26,745 $\to$ 1,000 (116,490 ATAC $\to$ 13,431 GEX) | **#2 / 5** | **0.2471** | **0.5194** | **0.2549** | **0.4648** (#1) | **0.1479** | $K=28, H=1$ | **109.6 s** |

> **Strict Zero-Peeking Profile (`--profile strict`, [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml)):** Under a single universal blind `Log1p(exposure="none", scale_policy="isotropic")` rule across all modalities with `joint = True` (`allow_joint = "force_true"`), `observer_algebra` still places **#1 / 5** on `bmmc_cite/normal` (`0.6343`, cell $r = 0.7724$), `#4 / 5` on `bmmc_cite/swap` (`0.3051`), `#5 / 5` on `bmmc_multiome/normal` (`0.0788`), and `#4 / 5` on `bmmc_multiome/swap` (`0.2103`) — **#3 / 5 overall (`0.3071`)**.

---

## API Contract & Configurable Viash Parameters

- **Component Files:** [`config.vsh.yaml`](src/methods/observer_algebra/config.vsh.yaml) (pulls [`multiobserver`](https://github.com/robertdbak/multiview/tree/main/code/packages/multiobserver) from Git), [`project.toml`](src/methods/observer_algebra/project.toml), [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml), [`script.py`](src/methods/observer_algebra/script.py)
- **Input Slots (`__merge__: /src/api/comp_method.yaml`):** `--input_train_mod1`, `--input_train_mod2`, `--input_test_mod1` containing raw `layers["counts"]` (`preferred_normalization: counts`; `layers["normalized"]` is dropped on input), matching `obs_names` on training modalities, optional `obs["batch"]`, and `uns["dataset_id"]`.
- **Output Slots:** `layers["normalized"]` (`scipy.sparse.csc_matrix`, finite, mapped strictly post-`.npz` from predicted raw counts), `obs` aligned to `test_mod1`, `var` aligned to `train_mod2`, `uns["dataset_id"]`, `uns["method_id"]`.

| Argument | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--n_panels` | `integer` | `3` | Number of disjoint non-overlapping raw Modality-1 count observers (`max_dim=None`). |
| `--k_candidates` | `integer[]` | `[]` | Optional candidate latent dimensions $K$ (`[]` selects $K$ automatically via unbounded held-out LOO-$R^2$). |
| `--n_iter` | `integer` | `25` | Closed-form Two-Level Laird–Ware EM iterations. |
| `--readout` | `string` | `auto_h4` | `auto_h4` (unbounded MacKay marginal-evidence harmonic selection $H \ge 0$) or `linear` ($H=0$). |
| `--use_batch` | `boolean` | `true` | Pass `obs["batch"]` into `multiobserver`'s hierarchical `groups=` Laird–Ware option (`--no_batch` disables). |
| `--output_model` | `string` | `""` | Optional path to persist the pure raw-counts `.npz` `MultiObserver` archive. |
| `--profile` | `string` | `best` | Sensor-physics profile (`best` loads `project.toml`; `strict` loads universal zero-peeking `project.strict.toml`). |
| `--device` | `string` | `auto` | Execution backend (`auto` dispatches to CUDA when available, pure NumPy on CPU). |

---

## Reproduction & Upstream Drop-In Commands

```bash
# 1. Run all 4 official CITE-seq + Multiome benchmarks from code/openproblems-submission/
python ../run_official_benchmarks.py --merge \
  --tasks predict_modality_normal predict_modality_swap \
          predict_modality_multiome_normal predict_modality_multiome_swap

# 2. Standalone CLI execution on any OpenProblems-formatted .h5ad split
python src/methods/observer_algebra/script.py \
  --input_train_mod1 train_mod1.h5ad \
  --input_train_mod2 train_mod2.h5ad \
  --input_test_mod1 test_mod1.h5ad \
  --output prediction.h5ad

# 3. Drop into upstream openproblems-bio/task_predict_modality & run Viash CI test
cp -r src/methods/observer_algebra /path/to/task_predict_modality/src/methods/
viash test /path/to/task_predict_modality/src/methods/observer_algebra/config.vsh.yaml
```
