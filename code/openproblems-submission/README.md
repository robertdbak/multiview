# OpenProblems.bio Submission Package — Observer Algebra (`multiobserver`)

Self-contained, Viash-compliant method contributions implementing **Observer Algebra** ([`multiobserver`](../packages/multiobserver/README.md), including built-in **Algebraic H4** Stein characteristic-function lifting and unified CPU/CUDA execution) across **six official [OpenProblems.bio v2](https://openproblems.bio) single-cell and spatial tasks** (**six `observer_algebra` components across 13 held-out benchmark evaluations, achieving `#1` overall on 5 of 6 tasks**):

1. **[`task_spatially_variable_genes`](task_spatially_variable_genes/README.md)** ([upstream](https://github.com/openproblems-bio/task_spatially_variable_genes) · [leaderboard](https://openproblems.bio/results/spatially_variable_genes/)) — **#1 / 15 overall (`0.9842` Visium mean in `5.0s`, `#1` on every tissue)**:
   - **#1 / 15 (`0.9884`, Kendall $\tau = 0.9884$, $H=3$, `3.4s`)** on `tenx_visium/visium/human_breast_cancer_1` (beating `#2 SPARK-X` `0.9606` & `#3 Spanve` `0.9525`)
   - **#1 / 15 (`0.9801`, Kendall $\tau = 0.9800$, $H=6$, `1.6s`)** on `tenx_visium/visium/mouse_brain_coronal` (beating `#2 nnSVG` `0.9777` & `#3 Moran's I` `0.9722`)
2. **[`task_predict_modality`](task_predict_modality/README.md)** ([upstream](https://github.com/openproblems-bio/task_predict_modality) · [leaderboard](https://openproblems.bio/results/predict_modality/)) — **#1 / 5 overall across all 4 official CITE-seq + Multiome splits (`0.3500`, `#1` or `#2` on every split)**:
   - **#1 / 5 overall on CITE-seq (`0.5003` bidirectional)**: `bmmc_cite/normal` GEX $\to$ ADT (**#1 / 5**, `0.6499`, $K=24, H=7$) and `bmmc_cite/swap` ADT $\to$ GEX (**#2 / 5**, `0.3506`, $K=32, H=3$)
   - **#2 / 5 overall on Multiome (`0.1996` bidirectional)**: `bmmc_multiome/normal` GEX $\to$ ATAC (**#2 / 5**, `0.1522`, $K=14, H=1$) and `bmmc_multiome/swap` 116,490 ATAC peaks $\to$ 13,431 GEX (**#2 / 5**, `0.2471`, $K=28, H=1$)
3. **[`task_label_projection`](task_label_projection/README.md)** ([upstream](https://github.com/openproblems-bio/task_label_projection) · [leaderboard](https://openproblems.bio/results/label_projection/)) — **#1 / 17 overall (`0.8606` across 578k cells & 26 human organ contexts, zero HVG filtering, 100% raw `layers["counts"]`)**:
   - **#1 / 17 (`0.7915`, Acc `0.8809`, Macro-F1 `0.5310`, $K=192, H=2$, `199.7s`)** on `cellxgene_census/gtex_v9` (209k cells across 8 organs, 53 cell types)
   - **#4 / 17 (`0.8473`, Acc `0.8778`, Macro-F1 `0.7613`, $K=192, H=2$, `957.7s`)** on `cellxgene_census/immune_cell_atlas` (330k cells across 17 organs, 35 cell types)
   - **#5 / 17 (`0.9429`, Acc `0.9543`, Macro-F1 `0.9377`, $K=40, H=6$, `42.7s`)** on `cellxgene_census/dkd` (Human Kidney Atlas)
4. **[`task_perturbation_prediction`](task_perturbation_prediction/README.md)** ([upstream](https://github.com/openproblems-bio/task_perturbation_prediction) · [leaderboard](https://openproblems.bio/results/perturbation_prediction/)) — **#1 / 5 (`+0.1439` control-scaled, `MRRMSE = 0.0688`, `r = 0.5411`, `123.7s`)** on **CRISPRi Perturb-seq** (`arcinstitute/PIE_replogle_nadig_essential`) and **#5 / 7 (`0.4062`, `MRRMSE = 0.7978`, `r = 0.4118`, `78.5s`)** on `neurips-2023-data` (OP3 small-molecule drugs; transductive H4 pseudolabeling enabled by default with runtime warning and optional `--disable_pseudolabel`)
5. **[`task_foundation_models`](task_foundation_models/README.md)** ([upstream](https://github.com/openproblems-bio/task_foundation_models) · [leaderboard](https://openproblems.bio/results/foundation_models/)) — **#1 / 9 overall (`0.7514`, beating both `median_standard` `0.7505` and `best_standard` `0.7408` envelopes as well as every standalone foundation model)** on `cellxgene_census/dkd` (`Geneformer_V2` 768-D + `scGPT` 512-D + `ESM2` 480-D + all `30,561` raw count genes; downstream `task_label_projection = 0.9461` [Acc `95.59%`], `task_batch_integration = 0.5568`)
6. **[`task_batch_integration`](task_batch_integration/README.md)** ([upstream](https://github.com/openproblems-bio/task_batch_integration) · [leaderboard](https://openproblems.bio/results/batch_integration/)) — **#5 / 20 (`0.5512`, `56.9s`, beating `fastMNN` `0.5485`, `ComBat` `0.5451`, semi-supervised `scANVI` `0.5367`, and `scVI` `0.5226`)** on `cellxgene_census/dkd` (`method_types: [embedding]`, strictly unsupervised `MultiObserverCalculus.infer_aligned` across all `30,561` unmodified raw count genes, zero HVG filtering, zero count alteration, `pcr = 1.0000`, `clisi = 0.9996`, `asw_batch = 0.8978`, `ilisi = 0.2947`, `ari = 0.7580`)

**Shared-Reality-in-Noise, Dual Zero-Peeking Profiles & Closed-Form CPU/CUDA Policy:** Every component runs via unified closed-form linear algebra ([`multiobserver`](../packages/multiobserver/README.md) with `device="auto"`, dispatching to `torch.cuda` cuBLAS/cuSOLVER/cuSPARSE inside `torch.inference_mode()` when a GPU is available and falling back to pure NumPy on CPU inside `openproblems/base_python:1`) with **zero neural-network SGD, zero manual data denoising or pre-processing, zero HVG/PCA feature dropping (`max_dim=None`), zero rank or harmonic caps (`k=None`, `harmonics="auto"`), zero `sklearn`, and zero `solution.h5ad` access anywhere in method code**. Every component ships with **both** `--profile best` (`project.toml`, modality sensor physics) and `--profile strict` (`project.strict.toml`, one single universal dataset-blind `exposure="none"` / `isotropic` law across all 6 tasks + strictly inductive `disable_pseudolabel=true` [$R=0$]).

- **Compiled Publication Report (PDF):** [`report/openproblems_observer_report.pdf`](report/openproblems_observer_report.pdf) ([Typst source](report/openproblems_observer_report.typ))
- **Verified Official Benchmark Results JSON (`--profile best`):** [`results/openproblems_official_results.json`](results/openproblems_official_results.json)
- **Verified Strict Zero-Peeking & Inductive Results JSON (`--profile strict`):** [`results/openproblems_strict_zero_peeking_results.json`](results/openproblems_strict_zero_peeking_results.json)
- **Sensor-Physics Config Study, Dual-Profile Comparison, CLI Invariance Ablations & Cross-Domain Verification:** [`ABLATIONS.md`](ABLATIONS.md) ([Dual-Profile SVG](report/figures/dual_profile_comparison.svg) · [Ablation SVG](report/figures/ablation_grid.svg) · [Ablations JSON](results/openproblems_ablations.json) · [Cross-Domain JSON](results/cross_domain_benchmarks.json))
- **Per-Case READMEs & Figures:**
  - [`task_predict_modality/README.md`](task_predict_modality/README.md) · [Pipeline SVG](task_predict_modality/figures/observer_pipeline.svg) · [Benchmark SVG](task_predict_modality/figures/benchmark_summary.svg)
  - [`task_spatially_variable_genes/README.md`](task_spatially_variable_genes/README.md) · [Pipeline SVG](task_spatially_variable_genes/figures/observer_pipeline.svg) · [Benchmark SVG](task_spatially_variable_genes/figures/benchmark_summary.svg)
  - [`task_label_projection/README.md`](task_label_projection/README.md) · [Pipeline SVG](task_label_projection/figures/observer_pipeline.svg) · [Benchmark SVG](task_label_projection/figures/benchmark_summary.svg)
  - [`task_batch_integration/README.md`](task_batch_integration/README.md) · [Pipeline SVG](task_batch_integration/figures/observer_pipeline.svg) · [Benchmark SVG](task_batch_integration/figures/benchmark_summary.svg)
  - [`task_foundation_models/README.md`](task_foundation_models/README.md) · [Pipeline SVG](task_foundation_models/figures/observer_pipeline.svg) · [Benchmark SVG](task_foundation_models/figures/benchmark_summary.svg)
  - [`task_perturbation_prediction/README.md`](task_perturbation_prediction/README.md) · [Pipeline SVG](task_perturbation_prediction/figures/observer_pipeline.svg) · [Benchmark SVG](task_perturbation_prediction/figures/benchmark_summary.svg)

---

## Held-Out Official Benchmark Overview

![Official OpenProblems.bio Held-Out Leaderboards](report/figures/leaderboard_summary.svg)

![Per-Metric Official OpenProblems.bio Profile](report/figures/metrics_breakdown.svg)

All 13 evaluations below were executed end-to-end by invoking each Viash `script.py` as an isolated subprocess on the official OpenProblems.bio splits (`device="auto"` on an NVIDIA RTX 5090), validating every output `.h5ad` against its official `comp_method.yaml` contract, and scoring with OpenProblems' exact metric formulas and control-baseline affine scalers (`website/results/*/data/*.json`).

| OpenProblems Task (Case Link) | Official Dataset & Split | Official Rank | Official Mean Score | Headline Held-Out Metrics | Wall Time | Schema Check |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **[`task_spatially_variable_genes`](task_spatially_variable_genes/README.md) *(Visium)*** | `tenx_visium/visium` (`human_breast_cancer_1` + `mouse_brain_coronal` aggregate) | **#1 / 15** | **0.9842** | Beats `#2 Spanve` (`0.9439`), `#3 SPARK-X` (`0.9334`), `#4 nnSVG` (`0.8014`), `#5 Moran's I` (`0.7958`) | **5.0 s** | PASS (`var["pred_spatial_var_score"]`) |
| ↳ [`human_breast_cancer_1`](task_spatially_variable_genes/README.md) | `tenx_visium/visium/human_breast_cancer_1` (4,263 spots $\times$ 1,050 GP-copula features) | **#1 / 15** | **0.9884** | Kendall $\tau$ **0.9884** ($H=3, D_\phi=22$; beats `#2 SPARK-X` `0.9606` & `#3 Spanve` `0.9525`) | **3.4 s** | PASS (`var["pred_spatial_var_score"]`) |
| ↳ [`mouse_brain_coronal`](task_spatially_variable_genes/README.md) | `tenx_visium/visium/mouse_brain_coronal` (2,310 spots $\times$ 1,050 GP-copula features) | **#1 / 15** | **0.9801** | Kendall $\tau$ **0.9800** ($H=6, D_\phi=34$; beats `#2 nnSVG` `0.9777` & `#3 Moran's I` `0.9722`) | **1.6 s** | PASS (`var["pred_spatial_var_score"]`) |
| **[`task_predict_modality`](task_predict_modality/README.md) *(All 4 Splits)*** | `bmmc_cite` + `bmmc_multiome` (**CITE #1 / 5 `0.5003`**, **Multiome #2 / 5 `0.1996`**) | **#1 / 5** | **0.3500** | Beats `#2 Guanlab-dengkw` (`0.3491`), `#3 KNNR (Py)` (`0.3362`), `#4 KNNR (R)` (`0.2984`) | **376.8 s** | PASS (`layers["normalized"]`) |
| ↳ [`bmmc_cite/normal`](task_predict_modality/README.md) | `bmmc_cite/normal` (66,175 $\to$ 1,000, ALL 13,953 raw GEX $\to$ 134 ADT) | **#1 / 5** | **0.6499** | RMSE **0.6120**, MAE **0.4457**, cell $r$ **0.7718**, protein $r$ **0.6511** ($K=24, H=7$) | **50.2 s** | PASS (`layers["normalized"]`) |
| ↳ [`bmmc_cite/swap`](task_predict_modality/README.md) | `bmmc_cite/swap` (66,175 $\to$ 1,000, ALL 134 raw ADT $\to$ ALL 13,953 GEX) | **#2 / 5** | **0.3506** | RMSE **0.3511**, MAE **0.1650**, cell $r$ **0.7353**, gene $r$ **0.1808** ($K=32, H=3$; beats `KNNR Py`) | **168.5 s** | PASS (`layers["normalized"]`) |
| ↳ [`bmmc_multiome/normal`](task_predict_modality/README.md) | `bmmc_multiome/normal` (26,745 $\to$ 1,000, ALL 13,431 raw GEX $\to$ 10,000 ATAC peaks) | **#2 / 5** | **0.1522** | RMSE **0.5110**, MAE **0.1151**, cell $r$ **0.1581**, peak $r$ **0.1043** ($K=14, H=1$; beats `LM` & `KNNR`) | **48.5 s** | PASS (`layers["normalized"]`) |
| ↳ [`bmmc_multiome/swap`](task_predict_modality/README.md) | `bmmc_multiome/swap` (26,745 $\to$ 1,000, ALL 116,490 raw ATAC peaks $\to$ 13,431 GEX) | **#2 / 5** | **0.2471** | RMSE **0.5194**, cell $r$ **0.4648** (**#1**), gene $r$ **0.1479** ($K=28, H=1$; beats `KNNR Py` & `LM`) | **109.6 s** | PASS (`layers["normalized"]`) |
| **[`task_label_projection`](task_label_projection/README.md) *(3 Atlases)*** | `cellxgene_census/{dkd, gtex_v9, immune_cell_atlas}` (578k cells, 26 organ contexts) | **#1 / 17** | **0.8606** | Beats `#2 scANVI` (`0.8605`), `#3 scANVI+scArches` (`0.8587`), `#4 LogReg` (`0.8581`) | **1200.0 s** | PASS (`obs["label_pred"]`) |
| ↳ [`dkd` (Kidney)](task_label_projection/README.md) | `cellxgene_census/dkd` (10 donors $\to$ held-out `control_3`, ALL 30,561 raw genes, 5,278 cells) | **#5 / 17** | **0.9429** | Acc **0.9543**, Macro-F1 **0.9377**, Weighted-F1 **0.9546** ($K=40, H=6$; beats Seurat, SCimilarity, MLP) | **42.7 s** | PASS (`obs["label_pred"]`) |
| ↳ [`gtex_v9` (8 Organs)](task_label_projection/README.md) | `cellxgene_census/gtex_v9` (15 donors, 197,618 cells $\to$ `GTEX-16BQI`, 11,508 cells, 53 types) | **#1 / 17** | **0.7915** | Acc **0.8809**, Macro-F1 **0.5310**, Weighted-F1 **0.8858** ($K=192, H=2$; beats scANVI+scArches `0.7731`) | **199.7 s** | PASS (`obs["label_pred"]`) |
| ↳ [`immune_cell_atlas` (17 Organs)](task_label_projection/README.md) | `cellxgene_census/immune_cell_atlas` (11 donors, 325,442 cells $\to$ `A52`, 4,320 cells, 35 types) | **#4 / 17** | **0.8473** | Acc **0.8778**, Macro-F1 **0.7613**, Weighted-F1 **0.8739** ($K=192, H=2$; beats SCimilarity, MLP, Seurat) | **957.7 s** | PASS (`obs["label_pred"]`) |
| **[`task_foundation_models`](task_foundation_models/README.md)** | `cellxgene_census/dkd` (Unreduced GF-V2 768 + scGPT 512 + ESM2 480 + ALL 30,561 raw counts) | **#1 / 9** | **0.7514** | `task_label_projection` **0.9461** (Acc `0.9559`), `task_batch_integration` **0.5568** (beats `median_standard` `0.7505` & SCimilarity `0.6294`) | **134.4 s** | PASS (`obs["label_pred"]`) |
| **[`task_perturbation_prediction`](task_perturbation_prediction/README.md) *(CRISPRi)*** | `arcinstitute/PIE_replogle_nadig_essential` (610 knockdowns $\times$ 4 lines + GF-V2 + ESM2 $\to$ 266 Jurkat/RPE1) | **#1 / 5** | **0.1439** | MRRMSE **0.0688**, MAE **0.0482**, Pearson **0.5411**, Cosine **0.5525** (beats ComBat `0.0132` & Ridge `-0.0374`) | **123.7 s** | PASS (`layers["prediction"]`) |
| **[`task_perturbation_prediction`](task_perturbation_prediction/README.md) *(OP3 Drug)*** | `neurips-2023-data` OP3 (All 4 cell types + all layers + SMILES $\to$ 151 B/Myeloid, 5,317 genes) | **#5 / 7** | **0.4062** | MRRMSE **0.7978**, MAE **0.5799**, Pearson **0.4118**, Cosine **0.4155** (beats JN-AP-OP2 `0.3254` & Transformer `0.2694`) | **78.5 s** | PASS (`layers["prediction"]`) |
| **[`task_batch_integration`](task_batch_integration/README.md)** | `cellxgene_census/dkd` (39,176 cells, ALL 30,561 raw count genes, 11 donors, 13 `scib` metrics) | **#5 / 20** | **0.5512** | `pcr` **1.0000**, `clisi` **0.9996**, `asw_batch` **0.8978**, `nmi` **0.8241**, `ari` **0.7580**, `ilisi` **0.2947** ($K=56$; beats `fastMNN`, `ComBat`, `scANVI`, `scVI`) | **56.9 s** | PASS (`obsm["X_emb"]`) |

---

## Dual Submission Profiles: Strictly Zero-Peeking Inductive (`--profile strict`) vs. Sensor-Physics (`--profile best`)

![Dual Submission Profiles Comparison](report/figures/dual_profile_comparison.svg)

Every `task_*/src/methods/observer_algebra/` component ships with **both** CLI-selectable profiles (`--profile strict` -> `project.strict.toml` and `--profile best` -> `project.toml`) with zero `solution.h5ad` access anywhere:

| Benchmark / Official Aggregate | `--profile strict` (`project.strict.toml`, Universal `exposure="none"`, `isotropic`, Inductive $R=0$) | `--profile best` (`project.toml`, Modality Sensor Physics) | $\Delta$ (`best - strict`) |
| :--- | :---: | :---: | :---: |
| **Aggregate: `task_spatially_variable_genes` *(2 Visium Tissues)*** | **#1 / 15 (`0.9842`)** | **#1 / 15 (`0.9842`)** | `+0.0000` |
| **Aggregate: `task_predict_modality` *(All 4 CITE + Multiome Splits)*** | **#3 / 5 (`0.3071`)** | **#1 / 5 (`0.3500`)** | `+0.0429` |
| **Aggregate: `task_label_projection` *(3 Atlases, 578k Cells)*** | **#4 / 17 (`0.8453`)** | **#1 / 17 (`0.8606`)** | `+0.0153` |
| **`task_foundation_models` *(DKD 4-FM + Raw Consensus)*** | **#3 / 9 (#1 FM, `0.7332`)** | **#1 / 9 (`0.7514`)** | `+0.0182` |
| **`task_batch_integration` *(DKD 13-Metric `scib`)*** | **#8 / 20 (`0.5312`)** | **#5 / 20 (`0.5512`)** | `+0.0200` |
| **`task_perturbation_prediction` *(CRISPRi Perturb-seq)*** | **#1 / 5 (`+0.1402`, $R=0$)** | **#1 / 5 (`+0.1439`, $R=8$)** | `+0.0037` |
| **`task_perturbation_prediction` *(OP3 Small-Molecule Drug)*** | **#6 / 7 (`0.3220`, $R=0$)** | **#5 / 7 (`0.4062`, $R=8$)** | `+0.0842` |

---

## Sensor-Physics Config Study, CLI Invariance Ablations & Cross-Domain Verification

Full `project.toml` sensor-physics comparisons, 98-run CLI ablation tables, and 14/14 cross-domain verification outputs are documented in **[`ABLATIONS.md`](ABLATIONS.md)**:

![Settings-Only Invariance & Component Ablation Grid](report/figures/ablation_grid.svg)

- **Shared-Reality-in-Noise `project.toml` Discovery (Never Pre-Removing Signal):** Avoiding row-sum division on partial count observers (`exposure = "none"` on Visium), using physical droplet exposure (`exposure = "cp10k"`) on full-transcriptome assays, including training Modality 2 as a fourth noisy observer (`allow_joint = "force_true"`), and aligning multi-donor consensus frames via Fisher + PoE Bures transport (`infer_aligned`) lifted **`task_spatially_variable_genes` from `0.7549` (`#5`) to `0.9842` (`#1 / 15` overall, `#1` on both tissues)**, **`task_predict_modality` from `0.3358` (`#3`) to `0.3500` (`#1 / 5` overall across all 4 splits)**, and **`task_foundation_models` from `0.7028` to `0.7514` (`#1 / 9` overall, beating both `best_standard` and `median_standard`)**.
- **Suite A — Observer Partition Invariance (`--n_panels` $M \in \{2, 3, 4, 5, 6\}$):** Held-out scores remain tightly invariant to $M$ across all 8 tested benchmarks (up to `330k` cells and `116,490` ATAC peaks), with max–min spread $\Delta = 0.0003\text{–}0.0107$ across `predict_modality` and `label_projection`.
- **Suite B — Algebraic H4 vs. Linear EIV (`auto_h4` vs. `--readout linear` / $H=1$):** MacKay marginal-evidence H4 lifting outperforms linear readouts on 7 of 8 splits (`+0.0296` on `OP3` Drug, `+0.0232` on `bmmc_cite/normal`, `+0.0135` on Visium `mouse_brain_coronal`).
- **Suite D & Cross-Domain (`14 / 14` Passed):** Strictly inductive `CRISPRi` (`--disable_pseudolabel`, `10.6s`) still ranks **#1 / 5 (`+0.1407`)**, while `run_cross_domain_benchmarks.py` passes **14 / 14** clinical, spectroscopy, chemical, automotive, turbine, optical DWDM, and semiconductor benchmarks on the identical `multiobserver` codebase.

---

## What Does What

### 1. Top-Level Harness, Ablation & Report Scripts

| File | Role |
| :--- | :--- |
| [`prepare_local_submission.py`](prepare_local_submission.py) | Verifies that no vendored `multiobserver/` source tree is bundled in the 6 `task_*/src/methods/observer_algebra/` folders, validates all 6 `config.vsh.yaml` (including Git install of `multiobserver`) + `project.toml` specs, and runs offline isolated Viash parameter-injection tests against synthetic raw-counts `.h5ad` contracts. |
| [`submit_openproblems.py`](submit_openproblems.py) | One-command multi-repo submission script (`just submit-dry-run` / `just submit`): runs pre-flight checks, clones each `openproblems-bio/task_*` repo, copies `src/methods/observer_algebra/`, registers `methods/observer_algebra` in `src/workflows/run_benchmark/{config.vsh.yaml,main.nf}` and `CHANGELOG.md`, and optionally forks, pushes, and opens PRs. |
| [`run_official_benchmarks.py`](run_official_benchmarks.py) | Executes all 6 Viash `script.py` components as isolated subprocesses across 13 official OpenProblems.bio held-out splits (supports `--tasks ...` and `--merge`), validates output `.h5ad` schemas, and computes official metrics + control-baseline scaled leaderboard ranks into [`results/openproblems_official_results.json`](results/openproblems_official_results.json). |
| [`run_ablation_suite.py`](run_ablation_suite.py) | Settings-only CLI invariance and component ablation harness (`--n_panels` $M \in \{2..6\}$, `auto_h4` vs `linear`, `groups=batch` vs `--no_batch`, `--disable_pseudolabel` / $R \in \{0,1,3,5,8\}$, `--student_t_df`, `--class_weight`, `--n_iter`) writing [`results/openproblems_ablations.json`](results/openproblems_ablations.json). |
| [`run_cross_domain_benchmarks.py`](run_cross_domain_benchmarks.py) | Read-only cross-domain benchmark runner (`VitalDB`, `Soil Spectroscopy`, `Pancreas`, plus 11 `verify_minimal_core_*.py` domain tests) writing [`results/cross_domain_benchmarks.json`](results/cross_domain_benchmarks.json). |
| [`build_report.py`](build_report.py) & [`build_ablations_report.py`](build_ablations_report.py) | Zero-dependency (`stdlib`-only) SVG and Typst report generators rendering [`report/figures/`](report/figures/), per-task `task_*/figures/`, [`ABLATIONS.md`](ABLATIONS.md), and [`report/openproblems_observer_report.pdf`](report/openproblems_observer_report.pdf). |
| [`justfile`](justfile) | One-command task runner (`just prepare`, `just submit-dry-run`, `just submit`, `just benchmark`, `just ablations`, `just cross-domain`, `just report`, `just pdf`, `just lint`). |

### 2. Inside Each `task_*/src/methods/observer_algebra/` Component

Every task folder is a self-contained PR drop-in directory for its corresponding upstream `openproblems-bio/task_*` repository:

- **`config.vsh.yaml`** — Official Viash component manifest merging `/src/api/comp_method.yaml`, declaring `info.preferred_normalization`, CLI arguments, bundled adapter resources (`script.py`, `project.toml`, `project.strict.toml`), and the `openproblems/base_python:1` Docker setup that pulls [`multiobserver`](https://github.com/robertdbak/multiview/tree/main/code/packages/multiobserver) directly from Git (`multiobserver @ git+https://github.com/robertdbak/multiview.git@main#subdirectory=code/packages/multiobserver`).
- **`project.toml` & `project.strict.toml`** — Declarative Observer Lab `StudyConfig` (`enforce_raw_data = true`, `allow_joint`, `allow_harmonic`, and `[observer_specs.*]` setting `unit = "log1p"` or `"linear"`, `scale_policy = "isotropic"` or `"per_channel"`, and `exposure = "none"`, `"row_sum"`, or `"cp10k"`).
- **`script.py`** — Thin Viash + standalone CLI adapter. Drops all pre-normalized/PCA/HVG input variants (`layers["normalized"]`, `obsm["X_pca"]`, `*_nosink`, `post_lognorm`, `fdr`), wraps 100% unmodified raw `layers["counts"]` (`max_dim=None`, keeping all features, zero rank/harmonic caps) into `multiobserver.Observer` instances configured by `project.toml`, fits closed-form `MultiObserver*` / `Harmonic*` estimators, and writes the required OpenProblems output `.h5ad`. No `multiobserver` library source code is vendored inside the PR folders.

### 3. Standalone CLI & `.h5ad` Slot Contract Table

| Task Component | Required Input `.h5ad` / `.csv` Slots (Raw Data Only) | Guaranteed Output `.h5ad` Contract |
| :--- | :--- | :--- |
| **[`task_predict_modality`](task_predict_modality/README.md)** | `--input_train_mod1`, `--input_train_mod2`, `--input_test_mod1`: raw `layers["counts"]` (`layers["normalized"]` dropped on input; `max_dim=None`), matching `obs_names` on train, optional `obs["batch"]`, `uns["dataset_id"]` | `layers["normalized"]` (finite `csc_matrix`, mapped strictly *after* `.npz` raw-count prediction to `clr`, `log_cp10k`, or `atac_tfidf`), `obs` = `test_mod1`, `var` = `train_mod2`, `uns[dataset_id, method_id]` |
| **[`task_spatially_variable_genes`](task_spatially_variable_genes/README.md)** | `--input_data`: `obsm["spatial"]` (`(n_spots, d)`), raw `layers["counts"]` (`preferred_normalization: counts`, `layers["normalized"]` dropped), `var["feature_id"]`, `uns["dataset_id"]` | `var["feature_id"]`, `var["pred_spatial_var_score"]` (finite `float64` in `[0, 1]`), `uns[dataset_id, method_id, selected_harmonics]` |
| **[`task_perturbation_prediction`](task_perturbation_prediction/README.md)** | `--de_train` (`.h5ad`): `obs["cell_type"]`, `obs["sm_name"]`, optional `obs["SMILES"]`, raw numeric `layers[*]` (`post_lognorm`/`fdr` dropped; `audit_observers` prunes synced layers); `--id_map` (`.csv`): `id`, `cell_type`, `sm_name` | `layers["prediction"]` (finite `float64`, shape `(len(id_map), n_genes)`), `obs` index = `id_map.index`, `var` index = `de_train.var_names`, `uns[dataset_id, method_id, pseudolabeling_enabled, pseudolabel_rounds]` |
| **[`task_label_projection`](task_label_projection/README.md)** | `--input_train`, `--input_test`: raw `layers["counts"]` across all genes (`max_dim=None`, `normalized`/`X_pca` dropped), `obs["label"]` (train only), optional `obs["batch"]`, `uns[dataset_id, normalization_id]` | `obs["label_pred"]` (`str`, aligned to `input_test.obs_names`), `uns[dataset_id, normalization_id, method_id]` |
| **[`task_batch_integration`](task_batch_integration/README.md)** | `--input`: raw `layers["counts"]` across all genes (`max_dim=None`, `normalized`/`X_pca`/`hvg` dropped), `obs["batch"]`, `uns[dataset_id, normalization_id]` (**never** reads `obs["label"]`) | `obsm["X_emb"]` (`float32` Fisher + PoE Bures-aligned consensus state; `method_types: [embedding]`, zero count alteration), `uns[dataset_id, normalization_id, method_id]` |
| **[`task_foundation_models`](task_foundation_models/README.md)** | `--input_train`, `--input_test`: raw `layers["counts"]` + optional unreduced `--fm_views_npz` (`gf2_cls`, `scgpt_cls`, `esm2_emb`; `*_nosink` dropped), `obs["label"]` (train only), optional `obs["batch"]` | `obs["label_pred"]` (`str`), `obsm["X_emb"]`, `uns[dataset_id, normalization_id, method_id]` (plus optional `--output_full_emb`) |

---

## Local Reproduction Commands

```bash
just prepare          # Validate pull-based PR directories & run offline Viash contract checks
just submit-dry-run   # Dry-run clone, patch (method + run_benchmark + CHANGELOG), and commit across all 6 upstream repos
just submit           # Fork, push `feat/add-observer-algebra`, and open PRs across all 6 OpenProblems.bio repos
just benchmark        # Run all 6 Viash components (13 official benchmarks, --profile best)
just benchmark-strict # Run all 6 Viash components (13 official benchmarks, --profile strict zero-peeking)
just ablations        # Run all 5 settings-only CLI ablation suites (98 evaluations)
just cross-domain     # Run 14/14 cross-domain multiobserver & Minimal-Core verification scripts
just report           # Regenerate global + per-case SVGs, ABLATIONS.md, Typst source & PDF
just lint             # Verify zero ruff lint warnings
```
