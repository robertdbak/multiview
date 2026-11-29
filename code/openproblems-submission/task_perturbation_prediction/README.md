# `task_perturbation_prediction` — Observer Algebra (`multiobserver`)

[← Submission Overview](../README.md) · [Viash Config (`config.vsh.yaml`)](src/methods/observer_algebra/config.vsh.yaml) · [Best Spec (`project.toml`)](src/methods/observer_algebra/project.toml) · [Strict Zero-Peeking Spec (`project.strict.toml`)](src/methods/observer_algebra/project.strict.toml) · [Method Script (`script.py`)](src/methods/observer_algebra/script.py) · [Core `multiobserver` Package](../../packages/multiobserver/README.md) · [Compiled PDF Report](../report/openproblems_observer_report.pdf) · [Best Results JSON](../results/openproblems_official_results.json) · [Strict Results JSON](../results/openproblems_strict_zero_peeking_results.json)

**Upstream OpenProblems.bio Links:** [GitHub `openproblems-bio/task_perturbation_prediction`](https://github.com/openproblems-bio/task_perturbation_prediction) · [Live Leaderboard](https://openproblems.bio/results/perturbation_prediction/) · [Task Documentation](https://openproblems.bio/benchmarks/perturbation_prediction) · [NeurIPS 2023 Single-Cell Perturbations (OP3)](https://openproblems.bio/events/2023-09_neurips) · [Arc Institute Virtual Cell / Replogle-Nadig Perturb-seq](https://arcinstitute.org/tools/virtualcellatlas)

---

## Architecture & Cross-Cell-Type Perturbation Pipeline

![Observer Algebra Pipeline — task_perturbation_prediction](figures/observer_pipeline.svg)

`observer_algebra` predicts unobserved transcriptome-wide perturbation responses (`layers["prediction"]`) across unseen `(perturbation, cell_type)` pairs for both **genetic CRISPRi Perturb-seq** (`610` essential-gene knockdowns $\times$ `6,642` genes) and **small-molecule drug screens** (`140` compounds $\times$ `5,317` genes on OP3) with **zero neural-network SGD, zero rank or harmonic caps, zero `sklearn`, and zero post-hoc shrinkage multipliers**:

1. **Declarative Sensor Units (`project.toml`) & Automated Observer Auditing (`audit_observers`):** Drops derived/normalized extra layers (`post_lognorm`, `fdr`, `P.Value`, `adj.P.Value`, `sign_log10_pval`, `is_de`), runs Wachter Jacobi-ensemble residual auditing (`audit_observers`) per cell type to prune deterministically synced statistical layers (`t`, `logFC`), wraps homogeneous differential-expression layers in `Linear(scale_policy="isotropic", exposure="none")`, wraps foundation-model `.obsm` views (`X_geneformer_v2`, `X_esm2_35m`) in `Linear(scale_policy="per_channel", exposure="none")`, and wraps pure-NumPy chemical `SMILES` character $(1..4)$-gram counts in `Log1p(scale_policy="per_channel", exposure="none")`.
2. **Joint Target-Anchored Algebraic H4 (`HarmonicSupervisedMultiObserver`):** Fits Round 0 strictly on observed target-cell-type rows (`joint=True` across all target genes simultaneously with `target_scale_policy="isotropic"`, `max_dim=None`, `k=None` auto-selecting latent rank $K$ via DoF-adjusted LOO-$R^2$, `harmonics="auto"` via unbounded MacKay marginal evidence, `nan_policy="marginalize"`) so abundant source cell types cannot precision-dominate block-missing perturbations.
3. **Cross-Cell-Type H4 Pseudolabel Refinement (with Explicit Warning & Inductive Toggle):**
   > **Note on Transductive `id_map` Pseudolabeling:** By default (`--pseudolabel_rounds 5`), `observer_algebra` iteratively refines unmeasured `(perturbation, cell_type)` pairs listed in `id_map.csv` across cell types (analogous to OpenProblems' #1 `nn_retraining_with_pseudolabels` baseline), never modifying observed `de_train` measurements. When active, `script.py` emits an explicit runtime `UserWarning` and console banner; pass `--disable_pseudolabel` (or `--pseudolabel_rounds 0`) for strictly inductive single-pass execution.

---

## Held-Out Official Leaderboard & Metric Breakdown

![Official OpenProblems.bio Evaluation — task_perturbation_prediction](figures/benchmark_summary.svg)

### 1. Genetic Perturbation Benchmark: Arc CRISPRi Perturb-seq (`arcinstitute/PIE_replogle_nadig_essential`)

Protein-complex-disjoint held-out split (`478` CORUM/String complexes: `HepG2` + `K562` source screens + `Geneformer-V2` + `ESM-2` $\to$ `266` held-out `Jurkat` & `RPE1` knockdowns across **all 6,642 genes**):

| Rank | Method | **Control-Scaled Mean Score** | MRRMSE $\downarrow$ | MAE $\downarrow$ | Rowwise Pearson $r \uparrow$ | Rowwise Cosine $\uparrow$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **#1** | **`observer_algebra` (`multiobserver`, `123.7s`, $K=\{16, 16\}$)** | **+0.1439** | **0.0688** | **0.0482** | **0.5411** | **0.5525** |
| #2 | `combat_eb` (ComBat Empirical-Bayes) | +0.0132 | 0.0789 | 0.0558 | 0.5172 | 0.5284 |
| #3 | `ridge_multimodal` (Concatenated Ridge: Cells + GF-V2 + ESM2) | -0.0374 | 0.0853 | 0.0604 | 0.4910 | 0.5015 |
| #4 | `cross_line_mean` (Unaligned HepG2 + K562 Mean) | -0.1497 | 0.0942 | 0.0649 | 0.4596 | 0.4530 |
| #5 | `fm_only_ridge` (Foundation-Only Ridge: GF-V2 + ESM2) | -0.2961 | 0.0846 | 0.0586 | 0.1945 | 0.2143 |

### 2. Small-Molecule Drug Benchmark: NeurIPS 2023 OP3 (`neurips-2023-data`)

Official held-out split (`402` training profiles across `T`, `NK`, `B`, `Myeloid` $\to$ `151` held-out `B cells` & `Myeloid cells` compounds across `5,317` genes):

| Rank | Method | **Official Mean Score** | MRRMSE $\downarrow$ | MAE $\downarrow$ | Rowwise Pearson $r \uparrow$ | Architecture Class |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | `nn_retraining_with_pseudolabels` | 0.4652 | 0.7279 | 0.5335 | 0.4718 | Deep NN ensemble + pseudolabels |
| #2 | `scape` (ScAPE) | 0.4456 | 0.7524 | 0.5499 | 0.4526 | Neural network ensemble |
| #3 | `pyboost` (Py-Boost) | 0.4395 | 0.7604 | 0.5567 | 0.4475 | GPU gradient-boosted trees |
| #4 | `lgc_ensemble` (LSTM-GRU-CNN Ensemble) | 0.4306 | 0.7709 | 0.5627 | 0.4375 | Multi-architecture deep ensemble |
| **#5** | **`observer_algebra` (`multiobserver`, `78.5s`, $K=\{6, 10\}$)** | **0.4062** | **0.7978** | **0.5799** | **0.4118** | **Closed-form H4 (zero neural SGD)** |
| #6 | `jn_ap_op2` (JN-AP-OP2) | 0.3254 | 0.8755 | 0.6429 | 0.3204 | Neural baseline |
| #7 | `transformer_ensemble` | 0.2694 | 0.9036 | 0.6775 | 0.2449 | Transformer ensemble |

> **Strictly Inductive Zero-Peeking Profile (`--profile strict`, [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml)):** With `pseudolabel_rounds = 0` (zero transductive `id_map` refinement) and universal `scale_policy = "isotropic"`, `observer_algebra` still ranks **#1 / 5 on Arc CRISPRi Perturb-seq (`+0.1402`, `11.6s`)** (MRRMSE `0.0686`, Pearson `0.5358`) and **#6 / 7 on NeurIPS 2023 OP3 (`0.3220`, `12.1s`)** (beating `transformer_ensemble` `0.2694` in a single closed-form pass).

---

## API Contract & Configurable Viash Parameters

- **Component Files:** [`config.vsh.yaml`](src/methods/observer_algebra/config.vsh.yaml) (pulls [`multiobserver`](https://github.com/robertdbak/multiview/tree/main/code/packages/multiobserver) from Git), [`project.toml`](src/methods/observer_algebra/project.toml), [`project.strict.toml`](src/methods/observer_algebra/project.strict.toml), [`script.py`](src/methods/observer_algebra/script.py)
- **Input Slots (`__merge__: /src/api/comp_method.yaml`):** `--de_train` (`.h5ad` with `obs["cell_type"]`, `obs["sm_name"]`, optional `obs["SMILES"]`, raw numeric `layers[*]`, optional `obsm[*]`), `--id_map` (`.csv` with `id, cell_type, sm_name`), `--layer`.
- **Output Slots:** `layers["prediction"]` (finite `float64`, `(len(id_map), n_genes)`), `obs` aligned to `id_map`, `var` aligned to `de_train`, `uns[dataset_id, method_id, pseudolabeling_enabled, pseudolabel_rounds]`.

| Argument | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `--k` | `integer` | `0` | Shared latent rank $K$ (`0` enables automatic unbounded `k=None` target-directed LOO-$R^2$ selection). |
| `--reg` | `double` | `0.0001` | Diagonal noise floor regularization inside `MultiObserverCalculus` (`1e-4` default). |
| `--student_t_df` | `double` | `0.0` | Optional degrees of freedom $\nu$ for Student-$t$ IRLS outlier robustness (`<= 0` uses Gaussian EIV). |
| `--pseudolabel_rounds` | `integer` | `5` | Iterative cross-cell-type H4 pseudolabeling rounds on unmeasured `id_map` pairs (warns when $>0$). |
| `--disable_pseudolabel` | `boolean` | `false` | Disable transductive `id_map` pseudolabeling (`pseudolabel_rounds = 0`). |
| `--readout` | `string` | `auto_h4` | `auto_h4` (`HarmonicSupervisedMultiObserver`, unbounded MacKay $H \ge 0$) or `linear` (`SupervisedMultiObserver`). |
| `--joint` | `boolean` | `true` | Fit the shared latent manifold jointly with target $y$ (`--no_joint` sets `joint=False`). |
| `--n_iter` | `integer` | `40` | Closed-form MAR EM iterations (`nan_policy="marginalize"`). |
| `--save_models_dir` | `string` | `""` | Optional directory to persist fitted per-cell-type `.save_npz()` archives. |
| `--profile` | `string` | `best` | Sensor-physics profile (`best` loads `project.toml`; `strict` loads strictly inductive `project.strict.toml` with `pseudolabel_rounds = 0`). |
| `--device` | `string` | `auto` | Execution backend (`auto`, `cpu`, or `cuda`). |

---

## Reproduction & Upstream Drop-In Commands

```bash
# 1. Run both CRISPRi Perturb-seq and NeurIPS 2023 OP3 benchmarks from code/openproblems-submission/
python ../run_official_benchmarks.py --merge \
  --tasks perturbation_prediction_crispri perturbation_prediction

# 2. Standalone CLI execution (default transductive H4 or strictly inductive --disable_pseudolabel)
python src/methods/observer_algebra/script.py \
  --de_train de_train.h5ad \
  --id_map id_map.csv \
  --layer clipped_sign_log10_pval \
  --output prediction.h5ad

# 3. Drop into upstream openproblems-bio/task_perturbation_prediction & run Viash CI test
cp -r src/methods/observer_algebra /path/to/task_perturbation_prediction/src/methods/
viash test /path/to/task_perturbation_prediction/src/methods/observer_algebra/config.vsh.yaml
```
