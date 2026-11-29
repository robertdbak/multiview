# `task_spatially_variable_genes` — Observer Algebra (`multiobserver`)

[← Submission Overview](../README.md) · [Viash Config (`config.vsh.yaml`)](src/methods/observer_algebra/config.vsh.yaml) · [Best Spec (`project.toml`)](src/methods/observer_algebra/project.toml) · [Strict Zero-Peeking Spec (`project.strict.toml`)](src/methods/observer_algebra/project.strict.toml) · [Method Script (`script.py`)](src/methods/observer_algebra/script.py) · [Core `multiobserver` Package](../../packages/multiobserver/README.md) · [Compiled PDF Report](../report/openproblems_observer_report.pdf) · [Best Results JSON](../results/openproblems_official_results.json) · [Strict Results JSON](../results/openproblems_strict_zero_peeking_results.json)

**Upstream OpenProblems.bio Links:** [GitHub `openproblems-bio/task_spatially_variable_genes`](https://github.com/openproblems-bio/task_spatially_variable_genes) · [Live Leaderboard](https://openproblems.bio/results/spatially_variable_genes/) · [Task Documentation](https://openproblems.bio/benchmarks/spatially_variable_genes) · [10x Genomics Visium Spatial Datasets](https://www.10xgenomics.com/datasets)

---

## Architecture & Pure-Data Spatial Harmonic Pipeline

![Observer Algebra Pipeline — task_spatially_variable_genes](figures/observer_pipeline.svg)

`observer_algebra` scores spatially variable genes directly from physical spot coordinates `obsm["spatial"]` and unmodified raw `layers["counts"]` (`preferred_normalization: counts`, dropping `layers["normalized"]` on input) in **~1.6–3.4 seconds per Visium tissue** with **zero denoising, zero row-sum removal (`exposure = "none"`), zero harmonic ceiling (`max_harmonics=0`), zero model averaging, and zero neural networks**:

1. **Isotropic Spatial Frame & Lattice-Step Epistemic Covariance:** Expresses `obsm["spatial"]` in uniform isotropic scalar-RMS distance units $r_n$ (`Linear("spatial_coord", scale_policy="isotropic")`, zero anisotropic axis warping) and estimates local spot-spacing epistemic covariance $\Sigma_{\text{step}}$ from nearest-neighbor spot displacements via `cKDTree`.
2. **Nyquist-Damped Algebraic H4 Spatial Harmonics & Unnormalized `Log1p` Count Chart:** Lifts spot coordinates through `multiobserver` Gaussian characteristic-function harmonics (`build_harmonic_wavevectors` + `harmonic_mean_only`), $\displaystyle \mathbb{E}[\cos(w^\top s_n), \sin(w^\top s_n)] = \exp\!\left(-\tfrac{1}{2} w^\top \Sigma_{\text{step}} w\right) [\cos(w^\top r_n), \sin(w^\top r_n)]$, automatically damping spatial frequencies above the physical Visium lattice Nyquist scale while mapping raw spot counts through `Log1p(unit="counts", scale_policy="isotropic", exposure="none")` ([`project.toml`](src/methods/observer_algebra/project.toml)) — preserving full spot amplitude across partial gene panels without dividing out co-localized spatial expression.
3. **Unbounded MacKay Marginal-Evidence Order Selection & Single-GEMM Scoring:** Steps harmonic order $H \ge 1$ adaptively (`--max_harmonics 0`) via MacKay's (1992) exact Gaussian log marginal evidence (`fit_harmonic_eb_readout`), orthonormalizes the centered spatial basis $Q_\phi$ once via SVD, and scores every gene $g$ in a single closed-form GEMM by its exact scale-invariant H4 spatial variance fraction $\|Q_\phi^\top (y_g - \bar{y}_g)\|_2^2 / \|y_g - \bar{y}_g\|_2^2 \in [0, 1]$.

---

## Held-Out Official Leaderboard & Metric Breakdown

![Official OpenProblems.bio Evaluation — task_spatially_variable_genes](figures/benchmark_summary.svg)

### Aggregate 10x Visium Leaderboard (`human_breast_cancer_1` + `mouse_brain_coronal`)

| Rank | Method | Human Breast Cancer (`4,263` spots) | Mouse Brain Coronal (`2,310` spots) | **Visium Overall Mean** | Total Wall Time (`observer_algebra`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **#1** | **`observer_algebra` (`multiobserver`)** | **0.9884** (**#1 / 15**) | **0.9801** (**#1 / 15**) | **0.9842** | **5.04 s** (`3.40s` + `1.64s`) |
| #2 | `spanve` (Spanve) | 0.9525 | 0.9352 | 0.9439 | — |
| #3 | `spark_x` (SPARK-X) | 0.9606 | 0.9062 | 0.9334 | — |
| #4 | `nnsvg` (nnSVG) | 0.6251 | 0.9777 | 0.8014 | — |
| #5 | `moran_i` (Moran's I) | 0.6194 | 0.9722 | 0.7958 | — |
| #6 | `gpcounts` (GPcounts) | 0.4990 | 0.9582 | 0.7286 | — |
| #7 | `spagft` (SpaGFT) | 0.5039 | 0.8763 | 0.6901 | — |
| #8 | `spatialde2` (SpatialDE2) | 0.3929 | 0.8510 | 0.6220 | — |

### Per-Dataset Official Metrics (Kendall $\tau$ Across 50 Ref Genes $\times$ 21 GP-Copula $\alpha$-Levels)

| Official Dataset ID | Tissue Spots $\times$ Simulated Features | Rank | Official Scaled Mean | Raw Kendall $\tau$ (`correlation`) | Selected $H$ ($D_\phi$) | Wall Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `tenx_visium/visium/human_breast_cancer_1` | `4,263` spots $\times$ `1,050` features | **#1 / 15** | **0.9884** | **0.9884** | $H = 3$ (`22`) | **3.40 s** |
| `tenx_visium/visium/mouse_brain_coronal` | `2,310` spots $\times$ `1,050` features | **#1 / 15** | **0.9801** | **0.9800** | $H = 6$ (`34`) | **1.64 s** |

> **Profile Identicality (`--profile best` = `--profile strict`):** Both [`project.toml`](src/methods/observer_algebra/project.toml) and [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml) use identical `Log1p(unit="counts", scale_policy="isotropic", exposure="none")` + isotropic spatial coordinates, achieving **#1 / 15 (`0.9842`)** under both profiles.

---

## API Contract & Configurable Viash Parameters

- **Component Files:** [`config.vsh.yaml`](src/methods/observer_algebra/config.vsh.yaml) (pulls [`multiobserver`](https://github.com/robertdbak/multiview/tree/main/code/packages/multiobserver) from Git), [`project.toml`](src/methods/observer_algebra/project.toml), [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml), [`script.py`](src/methods/observer_algebra/script.py)
- **Input Slots (`__merge__: /src/api/comp_method.yaml`):** `--input_data` containing `obsm["spatial"]`, raw `layers["counts"]` (`info.preferred_normalization: counts`; `layers["normalized"]` dropped), `var["feature_id"]`, and `uns["dataset_id"]`.
- **Output Slots:** `var["feature_id"]`, `var["pred_spatial_var_score"]` (finite `float64` in `[0, 1]`), `uns["dataset_id"]`, `uns["method_id"]`, `uns["selected_harmonics"]`.

| Argument | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--layer` | `string` | `counts` | Official raw count expression slot (`layers["normalized"]` variants are dropped). |
| `--harmonics` | `string` | `auto` | Spatial harmonic order $H$ (`auto` for MacKay marginal-evidence selection or positive integer). |
| `--max_harmonics` | `integer` | `0` | Optional ceiling on harmonic order when `--harmonics=auto` (`0` = unbounded adaptive MacKay stepping). |
| `--omega0` | `double` | `0.75` | Fundamental wavevector frequency in canonical isotropic spatial coordinates. |
| `--profile` | `string` | `best` | Sensor-physics profile (`best` loads `project.toml`; `strict` loads `project.strict.toml`). |
| `--device` | `string` | `auto` | Execution backend (`auto` dispatches to CUDA when available, pure NumPy on CPU). |

---

## Reproduction & Upstream Drop-In Commands

```bash
# 1. Run both official 10x Visium benchmarks from code/openproblems-submission/
python ../run_official_benchmarks.py --merge \
  --tasks spatially_variable_genes_breast_cancer spatially_variable_genes_mouse_brain

# 2. Standalone CLI execution on any spatial .h5ad dataset
python src/methods/observer_algebra/script.py \
  --input_data dataset.h5ad \
  --output prediction.h5ad

# 3. Drop into upstream openproblems-bio/task_spatially_variable_genes & run Viash CI test
cp -r src/methods/observer_algebra /path/to/task_spatially_variable_genes/src/methods/
viash test /path/to/task_spatially_variable_genes/src/methods/observer_algebra/config.vsh.yaml
```
