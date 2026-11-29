# `task_batch_integration` — Observer Algebra (`multiobserver`)

[← Submission Overview](../README.md) · [Viash Config (`config.vsh.yaml`)](src/methods/observer_algebra/config.vsh.yaml) · [Best Spec (`project.toml`)](src/methods/observer_algebra/project.toml) · [Strict Zero-Peeking Spec (`project.strict.toml`)](src/methods/observer_algebra/project.strict.toml) · [Method Script (`script.py`)](src/methods/observer_algebra/script.py) · [Core `multiobserver` Package](../../packages/multiobserver/README.md) · [Compiled PDF Report](../report/openproblems_observer_report.pdf) · [Best Results JSON](../results/openproblems_official_results.json) · [Strict Results JSON](../results/openproblems_strict_zero_peeking_results.json)

**Upstream OpenProblems.bio Links:** [GitHub `openproblems-bio/task_batch_integration`](https://github.com/openproblems-bio/task_batch_integration) · [Live Leaderboard](https://openproblems.bio/results/batch_integration/) · [Task Documentation](https://openproblems.bio/benchmarks/batch_integration) · [`scib` Metrics Suite](https://github.com/theislab/scib)

---

## Architecture & Strictly Unsupervised Full-Transcriptome Raw Pipeline

![Observer Algebra Pipeline — task_batch_integration](figures/observer_pipeline.svg)

`observer_algebra` integrates multi-donor single-cell atlases **strictly unsupervised** (**never** reading `obs["label"]` or `cell_type`) directly from **100% unmodified raw `layers["counts"]` across all 30,561 genes** (`info.preferred_normalization: counts`, `info.method_types: [embedding]`), with **zero HVG filtering (`max_dim=None`), zero PCA/k-means heuristics, zero count alteration, zero `sklearn`, and zero neural-network SGD**:

1. **Full-Transcriptome Disjoint Raw-Count Observers (`M = 3`, `max_dim=None`):** Drops `layers["normalized"]`, `obsm["X_pca"]`, and `var["hvg"]` subsets completely, partitioning all 30,561 raw count genes into 3 disjoint observers (`0::3`, `1::3`, `2::3`) configured via [`project.toml`](src/methods/observer_algebra/project.toml) (`Log1p(unit="counts", scale_policy="isotropic", exposure="cp10k")`).
2. **Closed-Form Two-Level Laird–Ware `MultiObserverCalculus`:** Decomposes donor/batch random offsets $b_{m, g(n)} \sim \mathcal{N}(0, \Psi_{B, m})$ (`groups=obs["batch"]`) from shared biological state $\delta s_n$ and within-donor sensor noise $\Psi_{W, m}$ in closed form (`device="auto"`), selecting shared latent dimension $K$ automatically (`k_candidates=[]`) via unbounded DoF-adjusted LOO-$R^2$ ($K = 56$ on `dkd`).
3. **Closed-Form Fisher-Metric + PoE Bures–Wasserstein Frame Alignment (`calc.infer_aligned`, `method_types: [embedding]`):** Expresses within-donor state in the shared-signal Fisher metric $\Lambda_W^{1/2}$ ($\Lambda_W = \sum_m A_m^\top \Psi_{W,m}^{-1} A_m$, preventing unit-prior tail whitening) and aligns donor covariances onto the Product-of-Experts harmonic-mean covariance $\Sigma_{\text{PoE}} = (\frac{1}{G}\sum_g C_g^{-1})^{-1}$ via minimum-$L^2$-distortion Bures–Wasserstein transport (`obsm["X_emb"]`, shape `(39176, 56)`, **60.5 seconds**, never altering raw expression counts).

---

## Held-Out Official Leaderboard & 13-Metric `scib` Breakdown

![Official OpenProblems.bio Evaluation — task_batch_integration](figures/benchmark_summary.svg)

### Official `cellxgene_census/dkd` Leaderboard (`39,176` Cells Across 11 Donors)

| Rank | Method | Output Type | **Official Control-Scaled Mean** | Notes |
| :---: | :--- | :---: | :---: | :--- |
| #1 | `liger` (LIGER) | Embedding | 0.5839 | Iterative NMF on pre-selected HVGs |
| #2 | `harmony` (Harmony) | Embedding | 0.5761 | Iterative soft k-means on PCA |
| #3 | `harmonypy` (Harmonypy) | Embedding | 0.5729 | Python Harmony |
| #4 | `pyliger` (pyliger) | Embedding | 0.5622 | Python LIGER |
| **#5 / 20** | **`observer_algebra` (`multiobserver`)** | **Embedding (`K = 56`)** | **0.5502** | **60.5s closed-form on all 30,561 raw count genes (zero HVG/PCA, zero labels)** |
| #6 | `batchelor_fastmnn` (fastMNN) | Embedding + Feature | 0.5485 | Mutual nearest neighbors |
| #7 | `combat` (ComBat) | Feature | 0.5451 | Empirical-Bayes gene-wise shift |
| #8 | `scanvi` (scANVI) | Embedding | 0.5367 | Semi-supervised variational autoencoder (uses labels) |
| #9 | `scvi` (scVI) | Embedding | 0.5226 | Variational autoencoder |

### Full Official `scib` Raw & Control-Scaled Metrics (`observer_algebra`)

| Metric Category | Metric ID | Raw Value | Official Scaled Score |
| :--- | :--- | :---: | :---: |
| **Batch Mixing** | `pcr` | **1.0000** | `1.0000` |
| **Batch Mixing** | `graph_connectivity` | **0.9797** | `0.9730` |
| **Batch Mixing** | `asw_batch` | **0.8996** | `0.7616` |
| **Batch Mixing** | `ilisi` | **0.2912** | `0.6027` |
| **Batch Mixing** | `kbet` | **0.2349** | `0.2379` |
| **Bio Conservation** | `clisi` | **0.9995** | `0.9982` |
| **Bio Conservation** | `nmi` | **0.8174** | `0.8172` |
| **Bio Conservation** | `cell_cycle_conservation` | **0.7103** | `0.8103` |
| **Bio Conservation** | `ari` | **0.7535** | `0.7536` |
| **Bio Conservation** | `asw_label` | **0.5885** | `0.1979` |
| **Feature Conservation** | `hvg_overlap` | `NA` *(embedding-only)* | `0.0000` |

*(Note: `isolated_label_asw` and `isolated_label_f1` are `NA` on `cellxgene_census/dkd` for all methods in OpenProblems because every cell type appears in multiple donors; `hvg_overlap` is `NA` for all `embedding`-only methods and imputed to `0.0` by OpenProblems' aggregate scaler. Under `--profile strict` ([`project.strict.toml`](src/methods/observer_algebra/project.strict.toml), `Log1p(exposure="none", scale_policy="isotropic")`), `observer_algebra` scores **`0.5312` (`#8 / 20`, `64.2s`)**, still outperforming `scVI` `0.5226`.)*

---

## API Contract & Configurable Viash Parameters

- **Component Files:** [`config.vsh.yaml`](src/methods/observer_algebra/config.vsh.yaml) (pulls [`multiobserver`](https://github.com/robertdbak/multiview/tree/main/code/packages/multiobserver) from Git), [`project.toml`](src/methods/observer_algebra/project.toml), [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml), [`script.py`](src/methods/observer_algebra/script.py)
- **Input Slots (`__merge__: /src/api/comp_method.yaml`):** `--input` containing raw `layers["counts"]` (`preferred_normalization: counts`), `obs["batch"]`, and `uns[dataset_id, normalization_id]`.
- **Output Slots:** `obsm["X_emb"]` (`float32`, `(n_obs, K)`), `uns["dataset_id"]`, `uns["normalization_id"]`, `uns["method_id"]`.

| Argument | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--n_panels` | `integer` | `3` | Number of disjoint non-overlapping raw gene observers across ALL genes (`max_dim=None`). |
| `--k_candidates` | `integer[]` | `[]` | Optional candidate shared latent dimensions $K$ (`[]` selects $K$ automatically via unbounded LOO-$R^2$). |
| `--n_iter` | `integer` | `35` | Closed-form Two-Level Laird–Ware `MultiObserverCalculus` EM iterations. |
| `--output_model` | `string` | `""` | Optional path to persist fitted `.save_npz()` `MultiObserverCalculus` archive. |
| `--profile` | `string` | `best` | Sensor-physics profile (`best` loads `project.toml`; `strict` loads universal zero-peeking `project.strict.toml`). |
| `--device` | `string` | `auto` | Execution backend (`auto` dispatches to CUDA when available, pure NumPy on CPU). |

---

## Reproduction & Upstream Drop-In Commands

```bash
# 1. Run official DKD 13-metric scib benchmark from code/openproblems-submission/
python ../run_official_benchmarks.py --merge --tasks batch_integration

# 2. Standalone CLI execution on any OpenProblems-formatted .h5ad dataset
python src/methods/observer_algebra/script.py \
  --input dataset.h5ad \
  --output integrated.h5ad

# 3. Drop into upstream openproblems-bio/task_batch_integration & run Viash CI test
cp -r src/methods/observer_algebra /path/to/task_batch_integration/src/methods/
viash test /path/to/task_batch_integration/src/methods/observer_algebra/config.vsh.yaml
```
