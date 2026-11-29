# `observer-lab` — Scientific Workbench for Imperfect Observers

Data-analysis CLI, Python library, and browser UI built on **Algebra for Multiple Views** (`multiobserver`) — for multi-instrument, multi-omics (**OpenProblems.bio**), tabular/clinical, time-series, or foundation-model representation data.

> **New to `observer-lab`?**
> - **For Scientists:** Read the **[Scientist's Guide (`docs/SCIENTIST_GUIDE.md`)](./docs/SCIENTIST_GUIDE.md)** for plain-language concepts, raw-data rules, declarative `study.toml` `[field_types]` configuration, interpreting Checks `V00`–`V13` & 2-axis OOD alerts, and three end-to-end playbooks (including Kaggle Titanic & OpenProblems.bio).
> - **For LLMs & Coding Agents:** Read **[`LLMS.md`](./LLMS.md)** (and workspace skill [`.agents/skills/observer-lab/SKILL.md`](../../../.agents/skills/observer-lab/SKILL.md)) for strict zero-preprocessing rules, row-wise MAR fast-path patterns, and exact CLI/Python idioms.

Whenever $M_{\text{eff}} \ge 3$ independent noisy observers measure the same underlying state $s(x)$:

$$
h_m = \mu_m + A_m s + b_{m,g} + \varepsilon_m, \qquad \mathrm{Cov}(\varepsilon_i, \varepsilon_j) = 0 \;\; (i \neq j),
$$

cross-observer covariance isolates each observer's shared signal $\mathcal{P}_m$ from its dense private noise $\Psi_m$ **in closed form without ground-truth labels or SGD**.

---

## Quickstart

```bash
# 1. Pure-NumPy core (CSV/TSV/NPZ/NPY + CLI + Typst reports)
pip install -e ../multiobserver -e .

# 2. Full workbench (Parquet/Excel, AnnData .h5ad / OpenProblems.bio, Harmonic H4, FastAPI + Vue 3 + ECharts UI)
pip install -e ".[all]"

# 3. Check available algebra engines, CUDA GPU, and file readers
observer doctor

# 4. Run an OpenProblems.bio showcase + evaluate its built-in unseen held-out cohort
observer audit-preset openproblems_cite_modality --eval-holdout --out ./results/op_cite

# 5. Auto-scaffold a MAR-grouped, sensor-physics-aware study.toml from any raw file(s), then audit & explain
observer init examples/data/Titanic-Dataset.csv --target Survived --out my_study.toml
observer audit --config my_study.toml --out ./results/titanic
observer explain ./results/titanic --top 15

# Or audit raw files (including single-matrix .h5ad files, auto-split M=1 -> M=3) directly:
observer audit nir.csv raman.csv massspec.csv \
  --join-on sample_id \
  --mode predict --target caffeine \
  --batch-col run_id --cv logo \
  --out ./results/my_study

# 6. Score, translate, or denoise brand-new unlabeled samples (even with 1 observer online!)
observer predict ./results/my_study new_samples.csv --observers nir --out preds.csv
observer translate ./results/my_study new_samples.csv --observers nir --to raman --out raman_hat.csv
observer denoise ./results/my_study new_samples.csv --out denoised.npz

# 7. Launch the 5-workspace Visual Workbench + Browser WebAssembly Typst PDF Preview (:8770)
observer ui --port 8770
```

From `code/packages/` you can also use `just`:

- `just observer` — launch the interactive Workbench at `http://127.0.0.1:8770`
- `just observer-demo` — run the OpenProblems.bio BMMC showcase + held-out evaluation in the terminal
- `cd observer-lab && just test` / `just lint` / `just build-ui`

---

## Supported Formats & Multi-File Ingestion (`observer_lab.io`)

| Format | Extensions | Extra | Notes |
| :--- | :--- | :--- | :--- |
| Delimited text | `.csv`, `.tsv`, `.txt` | Core (built-in) | Auto-detects delimiter, skips `#` instrument comment headers, maps missing sentinels (`NA`, `NaN`, `<LOD`, `-999`, `null`) to `NaN` |
| NumPy arrays | `.npz`, `.npy` | Core (built-in) | Multi-key matrices auto-mapped as separate observers |
| Columnar & Spreadsheets | `.parquet`, `.pq`, `.xlsx` | `.[tabular]` | Uses `pyarrow` / `openpyxl` |
| Single-Cell & Scientific HDF5 | `.h5ad` (AnnData / OpenProblems.bio), `.h5`, `.hdf5` | `.[bio]` | Reads sparse CSR/CSC `X` across 100% of raw features (zero HVG/column truncation), `obsm/*`, `layers/*`, and `obs/*` batch/cell-type columns without requiring `anndata` |
| PyTorch Tensors | `.pt`, `.pth` | `.[embeddings]` | Safe tensor-dict loading for frozen foundation-model embeddings |

### Multi-File Alignment Options

When passing multiple separate instrument files (CLI or UI Step 1A):

| Option (CLI / UI) | Behavior |
| :--- | :--- |
| `join_mode="auto"` | Automatically detects a shared Sample ID column (`sample_id`, `id`, `cell_id`, `obs_id`, `barcode`), else a shared timestamp column, else aligns by row order |
| `--join-on <col>` / `join_mode="id"` | Inner-join across files on an exact Sample ID column; reports dropped unmatched rows |
| `--time-col <col> --tolerance <sec>` / `join_mode="asof"` | Nearest-timestamp (`asof`) alignment for asynchronous sensors within `±tolerance` seconds; reports median clock offset |
| `join_mode="row"` | Aligns identically ordered files row-for-row |

---

## Scientific Modes

| Mode | Labels (`y`)? | Primary Outputs |
| :--- | :--- | :--- |
| `calibrate` | Not required | Closed-form dense-$\Psi_m$ separation (`MinimalCoreAlgebra`), per-observer & per-channel SNR, **Solo Glasses** self-denoising gain, Corollary 2 over-identification spread ($M \ge 4$), shared latent space |
| `translate` | Not required | Pairwise and all-others $\to$ target **Cross-Observer Translation** (`Observer A -> Observer B ± 95% CI`) with held-out $R^2$, RMSE, MRRMSE, and CI coverage |
| `predict` | Required (1D or multi-output 2D) | Auto-detects `regression` vs. `classification`, runs leak-free holdout or multi-fold CV, Mondrian conformal 95% intervals, honest baselines, and **zero-retraining solo-observer fallback** |
| `regression` / `classification` | Required | Forces explicit continuous or discrete target modeling |
| `structure` | Optional (uses `env_groups`) | Multi-environment causal graph discovery (`MultiObserverStructure`) + Pearl `do(Factor = v)` vs. observational $E[\cdot \mid \text{Factor} = v]$ simulation |
| `dynamics` | Optional (uses `timestamps`) | Kalman/RTS latent smoothing, multi-step forecasting with 95% bands, Weak-SINDy symbolic equations, and **Hollow-Shell / Helix Geometry Test** ($\kappa_{\text{rad}} < 2$) |

---

## Options Reference

### 1. Study & Solver Options (`StudySpec`, CLI `observer audit`, & UI Step 1B)

| Option (`StudySpec` / JSON) | CLI Flag | Values / Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | `--name` | `"observer_study"` | Study identifier embedded in `observer_recipe.json`, bundle filenames, and `report.typ` |
| `mode` | `--mode` | `"predict"` (`calibrate`, `translate`, `predict`, `regression`, `classification`, `structure`, `dynamics`) | Scientific analysis workflow |
| `k_shared` | `--k-shared` | `"auto"` or integer `>= 1` | Shared latent rank $K$; `"auto"` selects rank from cross-observer spectrum / CV evidence |
| `backend` | `--backend` | `"auto"`, `"cpu"`, `"cuda"` | Compute backend; `"auto"` uses `multiobserver` CUDA (`torch.cuda`) when available, else pure-NumPy CPU |
| `engine` | — | `"auto"`, `"minimal_core"`, `"calculus"` | Exact dense-$\Psi_m$ `MinimalCoreAlgebra` (when $M_{\text{eff}} \ge 3$, linear, finite, no batch groups) vs. general hierarchical `MultiObserverCalculus` |
| `nan_policy` | `--nan-policy` | `"auto"` (default), `"marginalize"`, `"raise"` | `"auto"` enables exact per-row Rubin marginalization automatically when `NaN`s exist; `"raise"` fails fast on `NaN`s |
| `allow_joint` | `--allow-joint` | `"auto"`, `"force_false"`, `"force_true"` | Whether to allow joint target-observer likelihood (`auto` is gated by Check **V08** and locked `False` in full-cohort mode) |
| `allow_harmonic` | `--allow-harmonic` | `"auto"`, `"force_linear"`, `"force_harmonic"` | Nonlinear $H_4$ harmonic readout (`auto` promotes $H_4$ only when Check **V09** proves held-out gain over linear) |
| `allow_student_t` | `--allow-student-t` | `"auto"`, `"force_gaussian"`, `"force_student_t"` | Heavy-tailed Student-$t$ glitch downweighting (`auto` enables Student-$t$ when Check **V10** detects sporadic spikes) |
| `student_t_candidate_df` | `--student-t-df` | `4.0` | Degrees of freedom $\nu$ used when Student-$t$ downweighting is active |
| `cv_strategy` | `--cv` | `"holdout"` (default), `"none"`, `"kfold"`, `"group_kfold"`, `"logo"`, `"walk_forward"` | Validation scheme (`"none"` = full-cohort descriptive mode with zero holdout; `"logo"` = Leave-One-Group-Out) |
| `cv_folds` | `--cv-folds` | `5` | Number of folds for `kfold`, `group_kfold`, and `walk_forward` |
| `test_fraction` | `--test-fraction` | `0.25` | Fraction held out for internal calibration evaluation & conformal calibration |
| `random_seed` | `--seed` | `42` | Seed for deterministic splitting, permutation nulls, and CV folds |
| `compute_translations` | `--no-translations` | `True` | Evaluate pairwise & all-others cross-observer translation matrix on calibration holdout |
| `compute_helix_geometry` | `--no-helix` | `True` | Run planar radial kurtosis ($\kappa_{\text{rad}}$) & phase-coherence hollow-shell test |

### 2. Per-Observer Options (`ObserverSpec` / CLI `--observer`, `--unit` / UI Step 1B)

| Option | Values / Default | Description |
| :--- | :--- | :--- |
| `columns` | Column names or glob (e.g. `NIR:nir_*`) | Columns or 2D matrices belonging to this physical/computational observer |
| `unit` | `"auto"` (default), `"linear"`, `"log1p"`, `"deg"`, `"rad"`, `"periodic:<P>"` | Measurement topology: `Log1p` maps multiplicative count/absorbance sensors once on ingest via $\log(1 + x)$ ($O(\text{nnz})$ sparse-preserving); circular channels lift onto $(\cos, \sin)$ (Check **V03**) |
| `scale_policy` | `"per_channel"` (default), `"isotropic"`, `"poisson_shot"` | Channel scaling policy (`isotropic` preserves relative variance across homogeneous high-D count panels when `max_dim=None`) |
| `exposure` | `"none"` (default), `"row_sum"`, `"cp10k"` | Row-wise sequencing-depth / total-exposure scaling applied once on ingest (`row_sum` = training mean depth, `cp10k` = `10,000` counts/row) |
| `scrub_sink` | `"false"` (default), `"true"`, `"auto"` | Optional opt-in rank-1/2 attention-sink scrubbing (by default raw channels are preserved untouched and private norm sinks are isolated into $\Psi_m$; Check **V04**) |

### 3. Data Role Columns (`ObserverDeck` / CLI / UI Step 1B)

| Role | CLI Flag | Purpose |
| :--- | :--- | :--- |
| `target` (`y`) | `--target` | One or multiple target columns (supports multi-output regression, e.g. 6 ADT surface proteins, or discrete classes) |
| `holdout_groups` | `--holdout-col` | Entity/subject/room/site ID kept strictly disjoint across train/test and CV folds (prevents entity leakage) |
| `batch_groups` | `--batch-col` | Nuisance batch/run/donor/plate ID for hierarchical offset removal ($b_{m,g}$); protected by Check **V05** against absorbing target signal |
| `env_groups` | `--env-col` | Experimental environment / perturbation ID used to orient causal edges in `structure` mode |
| `baseline_prior` | `--baseline-col` | Known physics or baseline predictor subtracted before residual learning and restored at prediction time |
| `timestamps` | `--timestamp-col` | Monotonic time index for `dynamics`, temporal `walk_forward` splits, and clock-leakage check **V02** |

---

## Built-In Scientific Showcases (`observer presets`)

### Featured Showcases

| Preset ID | Mode | Built-In Unseen Held-Out Cohort (Step 4 & `--eval-holdout`) | Highlights |
| :--- | :--- | :--- | :--- |
| `openproblems_cite_modality` | `predict` | **120 unseen BMMC cells** from unseen donors `s4d1`/`s4d2` (108 normal, 6 extreme-activation Regime OOD, 6 ATAC glitches Conflict OOD) + hidden 6 ADT proteins | Multi-output protein prediction (`R²`, `Pearson r`, `MRRMSE`), 6-donor LOGO CV, Solo `GEX_RNA` fallback |
| `openproblems_op3_perturbation` | `translate` | **80 unseen small-molecule drugs** across 4 immune cell types (72 normal, 4 extreme-MOA, 4 Myeloid glitches) | $M = 4$ Corollary 2 over-identification + leak-free cross-cell-type translation (`B_cells` / `Myeloid_cells`) |
| `coffee_spectroscopy` | `predict` | — (upload custom CSV) | 3 optical spectrometers across 6 roaster runs with batch drift removal + Solo Glasses denoising |
| `helix_oscillator_dynamics` | `dynamics` | — | Kalman/RTS smoothing, multi-step forecast bands, Weak-SINDy, hollow-shell test ($\kappa_{\text{rad}} < 2$) |
| `foundation_model_embeddings` | `calibrate` | — | 4 frozen foundation models (`scGPT`, `UCE`, `Geneformer`, `ESM`) isolating rank-1 private norm sinks into $\Psi_m$ + Corollary 2 |
| `cell_signaling_causal` | `structure` | — | 3 biological assays across perturbation environments + causal DAG & Pearl `do()` simulator |

### Guardrail Auto-Fix Showcases

- `wind_compass_periodic` — auto-lifts $360^\circ$ wrap-around (**V03**) and upgrades to curved $H_4$ readout (**V09**).
- `duplicate_camera_clone` — catches a derived camera copy sharing private noise and merges the clone (**V06**).
- `bridge_spike_glitches` — detects sporadic $14\sigma$ single-sensor spikes and activates Student-$t$ downweighting (**V10**).
- `batch_leak_trap` — blocks per-room batch demeaning when room IDs absorb $>90\%$ of target variance (**V05**).

---

## 14 Deterministic Validity Checks (`V00`–`V13`)

| Check | Name | What It Verifies / Auto-Fixes |
| :--- | :--- | :--- |
| **V00** | Pure Raw Data & Synced Copies | Warns on upstream Z-scoring, PCA whitening, or min-max clipping, and **automatically drops** deterministic/linear synced observer copies (`Azadkia–Chatterjee` $\xi_N$ + dual Woodbury identity) |
| **V01** | Row Alignment Null | Permutation null test verifying observers genuinely measure shared samples |
| **V02** | Split & Clock Leakage | Checks entity/temporal split integrity and monotonic timestamp hygiene |
| **V03** | Physical Units, Sensor Scale & Exposure Guard | Auto-lifts $\pm 180^\circ$ / $0^\circ\text{–}360^\circ$ wrap seams onto $(\cos, \sin)$, and warns with actionable fixes on partial-panel row-sum normalization (`exposure="cp10k"`/`"row_sum"` on $D < 250$), wide sparse `per_channel` noise amplification, and undeclared skewed integer counts |
| **V04** | Attention / Norm-Sink Diagnostic | Reports top singular energy fractions and preserves raw embeddings untouched by default (private norm sinks enter $\Psi_m$; `SinkScrubber` runs only on explicit `scrub_sink = true`) |
| **V05** | Batch Absorption & Burst Guard | Blocks `batch_groups` demeaning if batch IDs absorb target signal, and automatically enables Fisher + PoE Bures frame alignment (`infer_aligned`) when single-batch variance bursts ($>4\times$) or `calibrate` mode are detected |
| **V06** | Coupled Clone & Panel Check | Tests residual error orthogonality across observers, merges dependent clones into one block observer, and warns if tiny non-redundant panels are partitioned without cross-panel overlap |
| **V07** | Corollary 2 Over-Identification | For $M_{\text{eff}} \ge 4$, checks triple-to-triple consistency of recovered signal covariances |
| **V08** | Target Confounder Guard | Decides whether joint target-observer fitting is safe or must remain strictly observer-only |
| **V09** | Curved $H_4$ Readout Gate | Compares linear vs. $H_4$ harmonic readout on held-out data; promotes $H_4$ only on verified gain |
| **V10** | Heavy-Tail Spike Gate | Detects sporadic single-observer outliers and enables Student-$t$ downweighting |
| **V11** | Honest Baselines | Benchmarks Observer model against naive concatenation/ridge and mean-imputed solo-observer baselines |
| **V12** | Conformal Intervals & 2-Axis OOD | Calibrates Mondrian 95% intervals and separate **Regime OOD** (shared extreme state) vs. **Conflict OOD** (observer disagreement) thresholds |
| **V13** | Runtime Parity | Verifies exported zero-dependency `bundle/runtime.py` + `model.npz` matches full model predictions |

---

## Held-Out-Focused WebAssembly Typst Reports & Study Bundles

`observer-lab` compiles Typst reports in the browser via WebAssembly (`@myriaddreamin/typst.ts`, no local TeX or Typst install required):

- **Lead with Held-Out / Provided Data**: Once you score the built-in OpenProblems.bio held-out cohort or upload your own test dataset in **Step 4** (or pass `--eval-holdout` in CLI), Step 5 automatically promotes those strictly out-of-sample results to the **Executive Summary** and **Section 1 (`Results on Held-Out / Provided Data`)** of `report.typ`, complete with:
  - Held-out metrics ($R^2$, Pearson $r$, MRRMSE, RMSE, 95% CI coverage, Regime & Conflict OOD counts).
  - Embedded vector SVG figure (`figures/deployment_results.svg` — Predicted vs. Actual with 2-axis OOD coloring when labeled, or a 2-axis OOD profile when unlabeled).
  - Side-by-side comparison table when multiple Step 4 scenarios are run (e.g., Full Multi-Modal vs. Solo `GEX_RNA` Fallback vs. Cross-Observer Translation).
  - Flagged anomalies & sample-level prediction table naming the exact outlier sample IDs.
- **Exported Study Bundle (`.zip` or `--out <dir>`)**:
  - `report.typ` + `figures/*.svg` (`deployment_results.svg`, `observer_snr.svg`, `pred_vs_actual.svg`)
  - `held_out_runs.json` + `scored_outputs/run*.csv` (when Step 4 / `--eval-holdout` was run)
  - `observer_recipe.json` (immutable locked study recipe) + `report.json`
  - `calibration_data.npz`, `shared_latent.csv`, `run_locked_observer.py`
  - `bundle/model.npz` + `bundle/runtime.py` (zero-dependency pure-NumPy deployment runtime, when eligible)

---

## REST API Endpoints (`observer ui`)

FastAPI OpenAPI docs are served live at `http://127.0.0.1:8770/docs`.

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Probe installed engines (`multiobserver`, CUDA GPU) and file readers |
| `GET /api/presets` | List all featured & guardrail scientific showcases |
| `POST /api/sessions/from-preset/{preset_id}` | Load a preset session (including built-in held-out metadata for OpenProblems.bio) |
| `POST /api/sessions/upload` | Upload 1 or multiple files (`join_mode`, `join_on`, `time_col`, `tolerance_sec`) |
| `GET /api/sessions/{session_id}/group-preview` | Preview target ICC & holdout purity for Check V05 batch-leak warning |
| `POST /api/audit` | Fit calibrated `ObserverModel`, run Checks V01–V13, CV, and translation matrix |
| `POST /api/score-holdout` | Score (`predict` / `translate` / `denoise`) built-in unseen held-out cohort & auto-attach to `report.typ` |
| `POST /api/score-new` | Score uploaded new dataset file(s) & auto-attach to `report.typ` |
| `GET /api/sessions/{session_id}/holdout.csv` | Download raw built-in unseen held-out cohort as CSV |
| `GET /api/sessions/{session_id}/download-scored/{job_id}` | Download scored predictions/translations CSV or denoised NPZ |
| `POST /api/simulate` | What-if Fault & Extreme-Event simulator (observer dropout, glitch $\sigma$, shared extreme $\sigma$) |
| `POST /api/intervene` | Pearl `do(Factor = v)` vs. observational conditional query (`structure` mode) |
| `POST /api/forecast` | Multi-step latent trajectory forecast (`dynamics` mode) |
| `POST /api/export` | Generate `StudyExportManifest` (`report.typ`, virtual SVGs, recipe, script) or write bundle to disk |
| `GET /api/sessions/{session_id}/report.typ` | Download raw Typst report source |
| `GET /api/sessions/{session_id}/bundle.zip` | Download complete reproducible study package (`.zip`) |

---

## Python SDK Example

```python
import observer_lab as ol

# 1-Line Audit on any file(s), study.toml, dict, pandas/polars DataFrame, or live AnnData!
report, model = ol.audit("examples/titanic_study.toml", out_dir="./out_titanic")
top_drivers = model.explain(top_k=10)  # Native-unit channel attributions (no private `_` attrs needed)

# Or run an OpenProblems.bio showcase with custom StudySpec
preset = ol.load_preset("openproblems_cite_modality")
report, model = ol.audit(preset.deck, mode="predict", cv_strategy="logo")

# Deploy on unseen held-out cells (even with only GEX_RNA measured!)
pred_all = model.predict(preset.holdout_deck.observers)
pred_solo = model.predict(preset.holdout_deck.observers, observed=["GEX_RNA"])
atac_hat = model.translate(preset.holdout_deck.observers, to="ATAC_Peaks", observed=["GEX_RNA"])

# Reload locked model later for zero-audit scoring or native-unit explanations
locked_model = ol.load_model_from_bundle("./out_titanic")
```
```
