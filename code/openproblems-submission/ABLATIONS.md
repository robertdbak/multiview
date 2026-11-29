# Dual Profiles (`strict` vs `best`), Settings-Only Invariance & Cross-Domain Verification

[← Submission Overview](README.md) · [Best Profile JSON (`best`)](results/openproblems_official_results.json) · [Strict Zero-Peeking JSON (`strict`)](results/openproblems_strict_zero_peeking_results.json) · [Ablations JSON](results/openproblems_ablations.json) · [Cross-Domain JSON](results/cross_domain_benchmarks.json) · [Compiled PDF Report](report/openproblems_observer_report.pdf)

All ablation runs in [`run_ablation_suite.py`](run_ablation_suite.py) invoke **only** the documented Viash CLI flags of each `task_*/src/methods/observer_algebra/script.py` component with **zero code changes** and **zero `project.toml` edits**, preserving the strict **Zero Heuristics** configuration on `main`.

![Settings-Only Invariance & Component Ablation Grid](report/figures/ablation_grid.svg)

---

## Dual Submission Profiles: Strictly Zero-Peeking Inductive (`--profile strict`) vs. Sensor-Physics (`--profile best`)

![Dual Submission Profiles Comparison](report/figures/dual_profile_comparison.svg)

- **`--profile strict` (`project.strict.toml`):** Single universal dataset-blind sensor law across all 6 tasks (`Log1p(scale_policy="isotropic", exposure="none")` on all count matrices, `Linear(scale_policy="isotropic", exposure="none")` on all continuous representations, `allow_joint="force_true"` on all supervised tasks, and **`disable_pseudolabel = true` ($R=0$, strictly inductive)** on `task_perturbation_prediction`). Zero `solution.h5ad` access and zero held-out involvement in either weights or config.
- **`--profile best` (`project.toml`):** Modality-physics sensor units (`cp10k` on full-transcriptome GEX, `row_sum` on ATAC, `none` on partial Visium / multi-paradigm FM / ADT / DE, `per_channel` on low-D ADT & SMILES, and 5-round `id_map` H4 pseudolabeling). Zero `solution.h5ad` access.

| Task / Official Benchmark | `--profile strict` (Rank & Mean) | `--profile best` (Rank & Mean) | $\Delta$ (`best - strict`) |
| :--- | :---: | :---: | :---: |
| **Aggregate: `task_spatially_variable_genes` (2 Visium)** | **`#1/15`** (`0.9842`) | **`#1/15`** (`0.9842`) | `+0.0000` |
| **Aggregate: `task_predict_modality` (All 4 Splits)** | **`#3/5`** (`0.3071`) | **`#1/5`** (`0.3500`) | `+0.0429` |
| **Aggregate: `task_label_projection` (3 Atlases, 578k)** | **`#4/17`** (`0.8453`) | **`#1/17`** (`0.8606`) | `+0.0153` |
| Spatial SVG: `visium/human_breast_cancer_1` | `#1/15` (`0.9884`, `3.4s`) | **`#1/15`** (`0.9884`, `4.2s`) | `+0.0000` |
| Spatial SVG: `visium/mouse_brain_coronal` | `#1/15` (`0.9801`, `0.9s`) | **`#1/15`** (`0.9801`, `2.3s`) | `+0.0000` |
| Predict Modality: `bmmc_cite/normal` (GEX → ADT) | `#1/5` (`0.6343`, `47.7s`) | **`#1/5`** (`0.6499`, `82.6s`) | `+0.0156` |
| Predict Modality: `bmmc_cite/swap` (ADT → GEX) | `#4/5` (`0.3051`, `163.7s`) | **`#2/5`** (`0.3506`, `206.1s`) | `+0.0455` |
| Predict Modality: `bmmc_multiome/normal` (GEX → ATAC) | `#5/5` (`0.0788`, `59.2s`) | **`#2/5`** (`0.1522`, `67.2s`) | `+0.0734` |
| Predict Modality: `bmmc_multiome/swap` (ATAC → GEX) | `#4/5` (`0.2103`, `125.8s`) | **`#2/5`** (`0.2471`, `138.8s`) | `+0.0368` |
| Label Projection: `cellxgene_census/dkd` (Kidney) | `#7/17` (`0.9414`, `42.1s`) | **`#5/17`** (`0.9429`, `49.4s`) | `+0.0015` |
| Label Projection: `cellxgene_census/gtex_v9` (8 Organs) | `#4/17` (`0.7679`, `263.5s`) | **`#1/17`** (`0.7915`, `240.4s`) | `+0.0236` |
| Label Projection: `immune_cell_atlas` (17 Organs) | `#5/17` (`0.8267`, `1149.9s`) | **`#4/17`** (`0.8473`, `1020.9s`) | `+0.0206` |
| Foundation Models: `cellxgene_census/dkd` (4-FM + Raw) | `#3/9` (`0.7332`, `134.0s`) | **`#1/9`** (`0.7514`, `134.3s`) | `+0.0182` |
| Perturbation (CRISPRi): `PIE_replogle_nadig` | `#1/5` (`0.1402`, `11.6s`) | **`#1/5`** (`0.1439`, `123.7s`) | `+0.0037` |
| Perturbation (Drug): `neurips-2023-data` (OP3) | `#6/7` (`0.3220`, `12.1s`) | **`#5/7`** (`0.4062`, `78.5s`) | `+0.0842` |
| Batch Integration: `cellxgene_census/dkd` (`scib`) | `#8/20` (`0.5312`, `64.2s`) | **`#5/20`** (`0.5512`, `56.9s`) | `+0.0200` |

---

## Sensor-Physics & Shared-Reality `project.toml` Study (Never Pre-Removing Signal)

Observer Algebra finds shared reality *across* noisy views, so pre-removing row sums (`exposure = "cp10k"`) on partial or multi-paradigm count panels or excluding training Modality 2 (`allow_joint = "force_false"`) discards genuine biological amplitude before cross-observer calibration runs:

| Task / Aggregate | Pre-Removal / Disjoint Input Only | **Shared-Reality `project.toml` (`--profile best`)** | $\Delta$ Official Mean | Key Mechanism |
| :--- | :---: | :---: | :---: | :--- |
| **`task_spatially_variable_genes` (Visium Mean)** | `0.7549` (`#5 / 15`, `exposure="cp10k"`) | **`0.9842` (`#1 / 15` overall; `#1` Breast `0.9884` & `#1` Brain `0.9801`)** | **`+0.2293`** | `Log1p(exposure="none")`: preserves spot amplitude across partial 50-gene panels |
| **`task_predict_modality` (All 4 Splits)** | `0.3358` (`#3 / 5`, `allow_joint="force_false"`) | **`0.3500` (`#1 / 5` overall; `#1` CITE `0.5003` & `#2` Multiome `0.1996`)** | **`+0.0142`** | `allow_joint="force_true"` + `atac_tfidf="row_sum"` (`col_sum` IDF) |
| **`task_foundation_models` (`dkd` 4-FM + Raw)** | `0.7028` (`#3 / 9`, `per_channel` + `cp10k`, $K_u=320$) | **`0.7514` (`#1 / 9` overall, `LP=0.9461`, `BI=0.5568`)** | **`+0.0486`** | `isotropic` on all 3 FMs + `Log1p(exposure="cp10k")` + PoE-Bures `infer_aligned` |
| **`task_label_projection` (3 Atlases, `578k` cells)** | `0.9414` on `dkd` (`exposure="none"`) | **`0.8606` (`#1 / 17` overall; `dkd=0.9429`, `gtex=0.7915 #1`, `ica=0.8473`)** | **Optimal** | Full-transcriptome `Log1p(isotropic, cp10k)` + `allow_joint="force_true"` |

*(Note: Suites A–E below record the 98-run pre-sensor-physics standalone CLI sweep holding all code and settings fixed within each suite, isolating CLI parameter invariance independently of the `project.toml` sensor-physics upgrade above.)*

---

## Suite A — Observer Panel-Partition Invariance (`--n_panels` $M \in \{2, 3, 4, 5, 6\}$)

Tests whether partitioning all unmodified raw `layers['counts']` channels (`p_idx::M`) into $M \in \{2, 3, 4, 5, 6\}$ disjoint observers yields stable inferred manifolds and held-out scores:

| Benchmark | $M = 2$ | **Default** ($M = 3$) | $M = 4$ | $M = 5$ | $M = 6$ | Max–Min Spread $\Delta$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Predict Modality: `bmmc_cite/normal` (GEX → ADT) | 0.6309 (`#1`) | **0.6342** (`#1`) | 0.6310 (`#1`) | 0.6406 (`#1`) | 0.6365 (`#1`) | `0.0097` |
| Predict Modality: `bmmc_cite/swap` (ADT → GEX) | 0.3472 (`#3`) | **0.3452** (`#3`) | 0.3454 (`#3`) | 0.3474 (`#3`) | 0.3473 (`#3`) | `0.0022` |
| Predict Modality: `bmmc_multiome/normal` (GEX → ATAC) | 0.1201 (`#5`) | **0.1200** (`#5`) | 0.1199 (`#5`) | 0.1198 (`#5`) | 0.1198 (`#5`) | `0.0003` |
| Predict Modality: `bmmc_multiome/swap` (ATAC → GEX) | 0.2443 (`#3`) | **0.2439** (`#3`) | 0.2436 (`#3`) | 0.2435 (`#3`) | 0.2433 (`#3`) | `0.0010` |
| Label Projection: `cellxgene_census/dkd` (Kidney) | 0.9412 (`#7`) | **0.9429** (`#5`) | 0.9420 (`#5`) | 0.9416 (`#6`) | 0.9392 (`#7`) | `0.0037` |
| Label Projection: `cellxgene_census/gtex_v9` (8 Organs) | 0.7921 (`#1`) | **0.7915** (`#1`) | 0.7835 (`#1`) | 0.7922 (`#1`) | 0.7942 (`#1`) | `0.0107` |
| Label Projection: `immune_cell_atlas` (17 Organs) | 0.8448 (`#4`) | **0.8473** (`#4`) | 0.8433 (`#4`) | 0.8445 (`#4`) | 0.8425 (`#4`) | `0.0048` |
| Batch Integration: `cellxgene_census/dkd` (`scib`) | 0.4619 (`#13`) | **0.4772** (`#12`) | 0.4800 (`#12`) | 0.4762 (`#12`) | 0.4757 (`#12`) | `0.0181` |

---

## Suite B — Algebraic H4 Characteristic-Function Lifting vs. Linear Readout

| Benchmark | Auto-H4 (`MacKay` Evidence) | Linear / $H=1$ Baseline | $\Delta$ Score | Selected $H$ |
| :--- | :---: | :---: | :---: | :---: |
| `bmmc_cite/normal` (GEX → ADT) | **0.6342** | 0.6110 | `+0.0232` | `auto` |
| `bmmc_cite/swap` (ADT → GEX) | **0.3452** | 0.3395 | `+0.0057` | `auto` |
| `bmmc_multiome/normal` (GEX → ATAC) | **0.1200** | 0.1203 | `-0.0003` | `auto` |
| `bmmc_multiome/swap` (ATAC → GEX) | **0.2439** | 0.2386 | `+0.0053` | `auto` |
| `neurips-2023-data` (OP3 Drug) | **0.3950** | 0.3654 | `+0.0296` | `auto` |
| `PIE_replogle_nadig` (CRISPRi) | **0.1518** | 0.1465 | `+0.0053` | `auto` |
| Visium `human_breast_cancer_1` ($H=\text{auto}$ vs $H=1$) | **0.5645** | 0.5563 | `+0.0082` | `auto` |
| Visium `mouse_brain_coronal` ($H=\text{auto}$ vs $H=1$) | **0.9453** | 0.9318 | `+0.0135` | `auto` |

### Spatial Harmonic Order Curve (`task_spatially_variable_genes`)

| Visium Dataset | $H = 1$ | $H = 2$ | $H = 3$ | $H = 6$ | **`--harmonics auto` (MacKay)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `human_breast_cancer_1` (`4,263` spots) | 0.5563 | 0.5615 | 0.5613 | 0.5679 | **0.5645** |
| `mouse_brain_coronal` (`2,310` spots) | 0.9318 | 0.9428 | 0.9470 | 0.9451 | **0.9453** |

---

## Suite C — Two-Level Laird-Ware Donor Shift (`groups=batch` vs. `--no_batch`)

| Benchmark | Two-Level `groups=batch` (Default) | Pooled Single-Level (`--no_batch`) | $\Delta$ Score |
| :--- | :---: | :---: | :---: |
| Predict Modality: `bmmc_cite/normal` (GEX → ADT) | **0.6342** | 0.6314 | `+0.0028` |
| Predict Modality: `bmmc_cite/swap` (ADT → GEX) | **0.3452** | 0.3473 | `-0.0021` |
| Predict Modality: `bmmc_multiome/normal` (GEX → ATAC) | **0.1200** | 0.1202 | `-0.0002` |
| Predict Modality: `bmmc_multiome/swap` (ATAC → GEX) | **0.2439** | 0.2448 | `-0.0009` |

---

## Suite D — Perturbation Pseudolabeling, Outlier Robustness & Class Priors

### Perturbation Prediction (`OP3` Drug & `Replogle-Nadig` CRISPRi)

| CLI Configuration | OP3 Drug `mean_score` (Rank) | OP3 `MRRMSE` | CRISPRi `mean_score` | CRISPRi `MRRMSE` | CRISPRi `Pearson` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `--disable_pseudolabel` ($R=0$, strictly inductive) | 0.3220 (`#6`) | 0.8802 | 0.1407 | 0.0687 | 0.5366 |
| `--pseudolabel_rounds 1` | 0.3559 (`#5`) | 0.8417 | 0.1600 | 0.0675 | 0.5496 |
| `--pseudolabel_rounds 3` | 0.3725 (`#5`) | 0.8213 | 0.1565 | 0.0677 | 0.5482 |
| **`--pseudolabel_rounds 5` (Default)** | 0.3950 (`#5`) | 0.8043 | 0.1518 | 0.0682 | 0.5458 |
| `--pseudolabel_rounds 8` | 0.4053 (`#5`) | 0.7981 | 0.1452 | 0.0688 | 0.5422 |
| `--readout linear` ($H=0$) | 0.3654 (`#5`) | 0.8301 | 0.1465 | 0.0686 | 0.5425 |
| `--no_joint` (`joint=False`) | 0.3265 (`#5`) | 0.8772 | 0.1385 | 0.0689 | 0.5357 |
| `--student_t_df 4.0` | 0.3259 (`#5`) | 0.8711 | 0.1173 | 0.0703 | 0.5212 |
| `--student_t_df 8.0` | 0.3259 (`#5`) | 0.8713 | 0.1220 | 0.0700 | 0.5239 |

### Label Projection Class Priors (`--class_weight empirical` vs. `balanced`)

| Atlas | `empirical` Mean (Acc / Macro-F1) | `balanced` Mean (Acc / Macro-F1) |
| :--- | :---: | :---: |
| Label Projection: `cellxgene_census/dkd` (Kidney) | **0.9429** (`0.9543` / `0.9377`) | 0.9398 (`0.9540` / `0.9265`) |
| Label Projection: `cellxgene_census/gtex_v9` (8 Organs) | **0.7915** (`0.8809` / `0.5310`) | 0.7770 (`0.8726` / `0.4897`) |
| Label Projection: `immune_cell_atlas` (17 Organs) | **0.8473** (`0.8778` / `0.7613`) | 0.8068 (`0.8380` / `0.6997`) |

---

## Suite E — Closed-Form EM Iteration Stability (`--n_iter`)

| Benchmark | `10` iters | `20/25` iters | `35/45` iters | `60` iters |
| :--- | :---: | :---: | :---: | :---: |
| `bmmc_cite/normal` (GEX → ADT) | 0.6346 (`71.2s`) | 0.6342 (`63.2s`) | 0.6391 (`74.1s`) | 0.6388 (`74.9s`) |
| `cellxgene_census/dkd` (Label Projection) | 0.9394 (`48.4s`) | 0.9376 (`46.2s`) | 0.9429 (`42.6s`) | 0.9413 (`47.0s`) |

---

## Cross-Domain `multiobserver` & Minimal-Core Verification (`14/14` Passed)

Executed via [`run_cross_domain_benchmarks.py`](run_cross_domain_benchmarks.py) against the exact cap-free `multiobserver` library:

| Domain Benchmark | Category | Status | Time | Key Verified Output |
| :--- | :---: | :---: | :---: | :--- |
| VitalDB ICU Arterial Blood Pressure (4 Transducers + Electrocautery Faults) | `multiobserver_cross_domain` | ✅ Passed | `3.63s` | `Student-t ECG weight: clean = 1.390 -> fault = 0.000` |
| 3-Physics Soil Spectroscopy + 4x MEMS Hardware Clique Audit | `multiobserver_cross_domain` | ✅ Passed | `4.39s` | `Mean empirical 95% CI coverage: 98.6% \| Done in 3.4s` |
| Human Pancreas 4-Chemistry Batch Integration (10x / Smart-seq2 / sci-RNA / Microwell) | `multiobserver_cross_domain` | ✅ Passed | `3.44s` | `3-Dial mean R^2    : MultiWitness PoE = +0.0125 \| Raw PCA = -11.5751` |
| Minimal-Core Domain Verification: Air Chemical | `minimal_core_domain` | ✅ Passed | `0.50s` | `Edge MCU Solo-$4-TiO2 Filter: 66 float32 params = 264 bytes, 49 MACs/sample, max\|diff\| = 1.14e-13, hos...` |
| Minimal-Core Domain Verification: Automotive Adas | `minimal_core_domain` | ✅ Passed | `1.91s` | `Genuine -2.63 m/s^2 Hard Braking (n=15 epochs): Regime med jumps 0.37 -> 3.23 (8.7x), Conflict med=33....` |
| Minimal-Core Domain Verification: Cnc Milling | `minimal_core_domain` | ✅ Passed | `3.47s` | `Zero-Impute Subset RMSEs: {'all_observers': {'observer_rmse': 0.17229, 'observer_r2': 0.34, 'naive_imp...` |
| Minimal-Core Domain Verification: Downhole Drilling | `minimal_core_domain` | ✅ Passed | `2.27s` | `Subset RMSEs (Mid-ROP): {'all_observers': {'observer_rmse': 43.23887, 'observer_r2': 0.5754, 'naive_im...` |
| Minimal-Core Domain Verification: Ev Battery | `minimal_core_domain` | ✅ Passed | `2.51s` | `[7] Observer-Lab Study: status=ready, M_eff=3, regime_ood=2.50, conflict_ood=2.50` |
| Minimal-Core Domain Verification: Gasturbine | `minimal_core_domain` | ✅ Passed | `5.59s` | `Zero-Impute Subset Metrics: {'all_observers': {'observer_rmse': 5.82087, 'observer_r2': 0.8888, 'naive...` |
| Minimal-Core Domain Verification: Gps Nav | `minimal_core_domain` | ✅ Passed | `1.93s` | `Tunnel: Ours Solo $0 CAN (M=1)    : vMAE=[0.065, 0.804, 0.578] (all=0.482 m/s) \| RMS= 6.62 m \| Exit= 1...` |
| Minimal-Core Domain Verification: Optical Dwdm | `minimal_core_domain` | ✅ Passed | `3.91s` | `Edge Optical Module MCU ($15 Solo Tap + Virtual OSA/DSP): 76 float32 params = 304 bytes (152 B collaps...` |
| Minimal-Core Domain Verification: Semicon Etch | `minimal_core_domain` | ✅ Passed | `0.12s` | `Ours + Eq. 5 Guard (10s OES Fogging!)    : MAE=0.615 s \| RMSE=0.854 s \| R2=+0.763` |
| Minimal-Core Domain Verification: Soil Probes | `minimal_core_domain` | ✅ Passed | `6.71s` | `All soil & water probe verifications passed in 6.35s.` |
| Minimal-Core Domain Verification: Vitaldb | `minimal_core_domain` | ✅ Passed | `0.06s` | `minimal_core (guarded)  : ['11.82', '12.07', '14.35', '10.77'] \| Overall MAE = 12.25 mmHg` |
