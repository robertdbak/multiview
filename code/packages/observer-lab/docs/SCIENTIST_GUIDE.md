# Scientist's Guide to `observer-lab`

A practical, domain-first manual for analyzing multi-instrument, multi-omics, clinical/tabular, sensor time-series, and foundation-model datasets using **Algebra for Imperfect Observers**.

---

## Table of Contents

1. [Core Concepts: What Is an "Observer"?](#1-core-concepts-what-is-an-observer)
2. [Input Rule: Pass Raw Data Without Pre-Processing](#2-input-rule-pass-raw-data-without-pre-processing)
3. [Choosing the Right Workflow Mode](#3-choosing-the-right-workflow-mode)
4. [Declarative Study Configuration (`study.toml` / `study.json`)](#4-declarative-study-configuration-studytoml--studyjson)
5. [CLI, Python SDK, and Visual Workbench Workflows](#5-cli-python-sdk-and-visual-workbench-workflows)
6. [How to Read Your Results & Validity Audit (`V00`–`V13`)](#6-how-to-read-your-results--validity-audit-v00v13)
7. [Worked Playbooks](#7-worked-playbooks)
   - [Playbook A: Mixed Tabular Records with Missingness (RMS Titanic)](#playbook-a-mixed-tabular-records-with-missingness-rms-titanic)
   - [Playbook B: Single-Cell Multi-Omics & Perturbations (`.h5ad` / OpenProblems.bio)](#playbook-b-single-cell-multi-omics--perturbations-h5ad--openproblemsbio)
   - [Playbook C: Asynchronous Multi-Sensor Streams & Circular Units](#playbook-c-asynchronous-multi-sensor-streams--circular-units)
8. [Publication Bundles, Edge Deployment & FAQ](#8-publication-bundles-edge-deployment--faq)

---

## 1. Core Concepts: What Is an "Observer"?

In almost every empirical science, you never observe the true underlying state $s(x)$ of a sample directly. Instead, you collect **multiple imperfect measurements** — different assays, physical sensors, clinical registries, cell types, or frozen foundation models — of the same underlying samples $x = 1, \dots, N$:

$$
h_m(x) = \mu_m + A_m s(x) + b_{m,g(x)} + \varepsilon_m(x), \qquad m = 1, \dots, M.
$$

Each measurement source $m$ is called an **Observer**:

| Symbol | Scientific Meaning | Concrete Examples |
| :--- | :--- | :--- |
| $s(x) \in \mathbb{R}^K$ | Shared underlying biological, physical, or socio-demographic state of sample $x$ | True cellular program, chemical concentration, patient severity, mechanical load |
| $h_m(x) \in \mathbb{R}^{D_m}$ | Raw readout of Observer $m$ in its native physical or count units | RNA counts, Raman spectrum, blood panel, ticket ledger, `scGPT` embedding |
| $A_m$ | How Observer $m$ responds to the shared state $s(x)$ | Wavelength sensitivities, gene-program loadings, demographic shifts |
| $b_{m,g}$ | Nuisance batch/plate/hospital/roaster-run baseline offset | Donor batch shift, scanner calibration drift |
| $\varepsilon_m(x)$ | **Private error / idiosyncratic variation** unique to Observer $m$ | Shot noise, assay dropout, individual passenger's given name or ticket serial number |

### Why Calibration Needs $M_{\text{eff}} \ge 3$ Independent Observers

When you only have **one** table (or concatenate everything into one flat matrix $X = [h_1, \dots, h_M]$), a model cannot tell whether variance in a column is genuine shared signal or private instrument noise — and when $D > N$, standard regression happily memorizes private noise (such as individual sample IDs or rare tokens).

When you have $M_{\text{eff}} \ge 3$ **observers whose private errors are independent** ($\mathrm{Cov}(\varepsilon_i, \varepsilon_j) = 0$ for $i \neq j$), cross-observer covariances $\Sigma_{ij} = A_i \Sigma_s A_j^\top$ contain **only** the shared signal, while diagonal blocks $\Sigma_{mm} = \mathcal{P}_m + \Psi_m$ contain signal plus private noise. By the **Matrix Three-Cornered Hat**, `observer-lab` separates $\mathcal{P}_m$ (shared signal) from $\Psi_m$ (private noise) **in closed form — without ground-truth labels, neural network training, or hyperparameter tuning**.

Once calibrated, one study unlocks four capabilities simultaneously:
1. **Signal vs. Noise Audit**: Exact fraction of each observer's (and each channel's) variance that is shared signal vs. private noise.
2. **Solo Glasses (`model.denoise(..., solo=True)`)**: A lightweight linear filter learned during multi-observer calibration that strips private noise off a cheap sensor **even when deployed alone** later.
3. **Cross-Observer Translation (`model.translate(..., to="Observer_B")`)**: Predict an expensive or unmeasured assay (e.g., surface proteins or Raman spectra) from a cheap assay with calibrated 95% intervals.
4. **Zero-Retraining Missing-Observer Prediction (`model.predict(...)`)**: Predict outcomes (`y`) cleanly even when half of your instruments or columns are missing (`NaN`) on a new sample, automatically widening uncertainty intervals when key observers are offline.

---

## 2. Input Rule: Pass Raw Data Without Pre-Processing

`observer-lab` is designed to replace fragile manual pre-processing pipelines. **Give it your raw measurements as recorded.**

| Common Habit | Do **NOT** Do This | What `observer-lab` Does Instead |
| :--- | :--- | :--- |
| **Imputing missing values** (`SimpleImputer`, median/mean/zero fill, `"Missing"` dummy category) | Fabricating numbers creates artificial cross-observer correlations and hides uncertainty on incomplete rows. | Leave missing cells blank / `NaN`. With `nan_policy = "auto"` (default), `observer-lab` activates **exact Rubin MAR marginalization**, integrating analytically over missing channels row-by-row. |
| **Z-scoring, min-max `[0, 1]` scaling, or PCA whitening** | Destroys physical units, alters noise geometry, and leaks test statistics if done globally. | Internal SI-isotropic scaling and cross-observer CCA compression (`ViewCompressor`) happen strictly inside training splits while preserving native units in all outputs. Check **V00** warns if upstream Z-scoring, PCA whitening, or min-max clipping is detected. |
| **Dropping "messy" or high-cardinality columns** (e.g., `Cabin` with 77% missing, `Name` or `Ticket` strings) | Discards real signal (such as cabin deck proximity or shared family tickets) by hand. | Declare column types in `[field_types]` (`"numeric"`, `"categorical"`, `"tokens"`). Private singleton tokens receive high private variance $\Psi_m$ and are suppressed automatically without overfitting. |
| **Feeding derived copies of the same data** (e.g., raw counts *and* log-normalized counts, or `Fare` in £ *and* `Fare` in cents) | Violates $\mathrm{Cov}(\varepsilon_i, \varepsilon_j) = 0$: two transformations of the same sensor share identical private noise and create a false "echo chamber". | Check **V00** (`prune_synced_observers`) tests exact functional determinism (Azadkia–Chatterjee rank correlation $\xi_N$) and multivariate linear/orthogonal identity, **automatically dropping redundant derived copies**, while Check **V06** merges noisy physical clones. |
| **Forcing latent dimension `k`** | Guessing `k = 2` or `k = 50` either underfits or injects noise modes. | Keep `k_shared = "auto"` (`k=None` in `multiobserver`), which selects $K$ automatically via held-out Leave-One-Observer-Out / target EIV cross-validation. |

---

## 3. Choosing the Right Workflow Mode

Pick `mode` based on the scientific question you want to answer:

| Mode | Needs Target `y`? | Choose This When You Want To... | Key Outputs |
| :--- | :---: | :--- | :--- |
| **`calibrate`** | No | Quantify signal vs. private noise across instruments/models and fit **Solo Glasses** self-denoising filters | Common share %, per-channel SNR, Solo Glasses error cut %, Corollary 2 falsification ($M_{\text{eff}} \ge 4$), shared latent CSV |
| **`translate`** | No | Predict one observer from another (e.g., `GEX_RNA -> ATAC_Peaks`, `Vis_NIR -> Raman`, cell type A $\to$ cell type B) | Full pairwise + all-others $\to$ target $R^2$, RMSE, MRRMSE, and 95% interval coverage |
| **`predict`** *(or explicit `regression` / `classification`)* | Yes | Predict 1D or multi-output continuous targets or discrete classes — **or** explain which factors drive an outcome across a cohort | Calibrated EIV predictions + 95% Mondrian intervals (or calibrated class probabilities), solo-observer fallback curve, latent loadings $A_m \Delta s$ |
| **`structure`** | Optional *(uses `env_groups`)* | Discover direct causal/structural connections among noise-cleaned factors and simulate interventions | CPDAG skeleton + directed edges (`EdgeConnection`), Pearl **`do(Factor = v)`** vs. observational $\mathbb{E}[\cdot \mid \text{Factor} = v]$ |
| **`dynamics`** | Optional *(uses `timestamps`)* | Smooth noisy trajectories, forecast future steps, extract governing ODEs, or test for genuine oscillatory/helical geometry | Rauch–Tung–Striebel (RTS) smoothed states, multi-step forecast fan, Weak-SINDy symbolic ODEs, Hollow-Shell test ($\kappa_{\text{rad}} < 2$) |

### Descriptive Full-Cohort vs. Predictive Cross-Validation (`cv_strategy`)

- **Descriptive / Explanatory Cohort Study (`cv_strategy = "none"`, `test_fraction = 0.0`)**:
  Use when your dataset **is** the complete cohort of interest and your goal is scientific explanation (*"What separated survivors from non-survivors?"*, *"Which assay channels carry shared biological signal?"*). All $N$ samples are analyzed together (`0` held out), and `ObserverStudy` automatically locks `joint = False` so target labels `y` never leak into latent calibration.
- **Predictive Generalization Study (`cv_strategy = "holdout" | "kfold" | "group_kfold" | "logo" | "walk_forward"`)**:
  Use when benchmarking out-of-sample predictive accuracy:
  - `"kfold"`: Stratified K-fold (for classification) or shuffled K-fold (for regression).
  - `"logo"` / `"group_kfold"`: Keeps `holdout_groups` (donors, patients, hospitals, chemical scaffolds) **100% disjoint** between train and test.
  - `"walk_forward"`: Expanding temporal windows ordered strictly by `timestamps` (zero future leakage).

---

## 4. Declarative Study Configuration (`study.toml` / `study.json`)

While `observer inspect data.csv` and `observer audit data.csv` auto-detect roles and column types out of the box, writing a small declarative **`.toml` (or `.json`) `StudyConfig` file** lets you explicitly state every column's role, data type, physical unit, and observer grouping in version-controlled plain text.

### Example `study.toml`

```toml
name = "titanic_kaggle"
files = ["data/Titanic-Dataset.csv"]
mode = "classification"          # calibrate | translate | predict | regression | classification | structure | dynamics
backend = "auto"                 # auto (uses CUDA GPU if available, else CPU) | cuda | cpu
nan_policy = "auto"              # auto (marginalizes if NaNs exist) | marginalize | raise
k_shared = "auto"                # auto | integer >= 1
cv_strategy = "none"             # none (full cohort) | holdout | kfold | group_kfold | logo | walk_forward
test_fraction = 0.0              # 0.0 for full-cohort descriptive mode; default 0.25 for holdout/CV

[roles]
sample_id = "PassengerId"        # Unique row / entity identifier (never used as a feature!)
target = "Survived"              # Target column (or list: ["CD3", "CD4", "CD8"] for multi-output)
# holdout_groups = "donor_id"    # Kept strictly disjoint across splits
# batch_groups = "plate_id"      # Nuisance batch offset removed hierarchically (guarded by Check V05)
# env_groups = "perturbation"    # Experimental condition for causal edge orientation (mode = "structure")
# baseline_prior = "null_pred"   # Physics/baseline prior subtracted before residual learning
# timestamps = "time_sec"        # Monotonic clock for dynamics & walk-forward splits

[field_types]
PassengerId = "id"               # Row identifier
Survived = "categorical"
Pclass = "numeric"
Name = "tokens"                  # Unstructured/semi-structured string -> binary alphanumeric token channels
Sex = "categorical"              # Exact discrete categories -> binary category channels (NaN rows stay NaN)
Age = "numeric"                  # Continuous/integer float64 (NaN cells stay NaN)
SibSp = "numeric"
Parch = "numeric"
Ticket = "tokens"
Fare = "numeric"
Cabin = "tokens"
Embarked = "categorical"

[observers]
# Group columns by independent measurement instrument / record system:
Sex = ["Sex"]
Age = ["Age"]
Name = ["Name"]
Pclass_Fare = ["Pclass", "Fare"]
Embarked = ["Embarked"]
Ticket = ["Ticket"]
Family = ["SibSp", "Parch"]
Cabin = ["Cabin"]

# Optional per-observer sensor-physics overrides (primarily for raw count matrices):
# [observer_specs.GEX_RNA]
# unit = "log1p"                 # "linear" | "log1p" | "deg" | "rad" | "periodic:<P>"
# scale_policy = "isotropic"     # "isotropic" (preserve natural contrast) | "per_channel"
# exposure = "cp10k"             # "cp10k" (full transcriptome) | "row_sum" | "none" (partial panels / embeddings)
```

> **Single-Matrix Auto-Partitioning (`auto_split_single_observer = true`):** If you point `observer-lab` at a single wide table or `.h5ad` file with only one observer block ($M = 1$, $D \ge 6$), `ObserverStudy` automatically partitions its channels into $M = 3$ disjoint interleaved sub-observers (`0::3`, `1::3`, `2::3`) so three-cornered-hat noise calibration works out of the box without hand-crafting `[observers]`.

### Supported `[field_types]` Reference

| `field_type` | How `observer-lab` Encodes the Column | Missing-Value (`NaN` / empty) Behavior |
| :--- | :--- | :--- |
| `"numeric"` | Raw `float64` values in native physical/count units | `NaN` cells remain `NaN` |
| `"categorical"` | One binary `{0, 1}` channel per observed whole-cell category (`Sex=female`, `Sex=male`) | Missing cell $\mapsto$ **entire row of `NaN`s** across that column's channels (exact row-wise MAR; never invents a fake `"Missing"` category) |
| `"tokens"` | One binary `{0, 1}` channel per observed alphanumeric token (`[A-Za-z]+\|\d+`), extracting titles, surnames, ticket prefixes, or deck codes without custom regexes | Missing cell $\mapsto$ **entire row of `NaN`s** across all token channels |
| `"deg"` | Circular angle in degrees (`[-180, 180]` or `[0, 360]`), automatically lifted onto $S^1$ $(\cos\theta, \sin\theta)$ so wrap-around seams never corrupt covariance | `NaN` cells remain `NaN` |
| `"rad"` | Circular angle in radians (`[-π, π]` or `[0, 2π]`), lifted onto $(\cos\theta, \sin\theta)$ | `NaN` cells remain `NaN` |
| `"periodic:<P>"` | General periodic quantity with period $P$ (e.g., `"periodic:24"` for 24-hour circadian time) | `NaN` cells remain `NaN` |
| `"timestamp"` | ISO-8601 datetime or numeric epoch seconds | `NaN` cells remain `NaN` |
| `"id"` | Unique sample identifier (`sample_ids`); excluded from observer features | Preserved as string ID |
| `"ignore"` | Explicitly excluded column | Ignored |

### How Should I Group Columns into `[observers]`?

- **Multi-instrument / multi-omics studies**: Each physical instrument, assay, or foundation model is one observer (`NIR = ["nir_*"]`, `Raman = ["ram_*"]`, `GEX = ["X"]`, `ATAC = ["obsm/X_atac"]`).
- **Tabular records**: Group columns that come from the same physical record or share the same missingness pattern (e.g., keeping `Age` separate from `Sex` ensures `Age` is row-wise observed/missing, unlocking `multiobserver`'s fast row-wise MAR solver). If two observers turn out to share correlated private errors, Check **V06** will detect and merge them automatically.

---

## 5. CLI, Python SDK, and Visual Workbench Workflows

### A. Command-Line Interface (`observer` / `python -m observer_lab.cli`)

```bash
# 1. Check installed algebra engines, CUDA GPU, and file readers (.parquet, .xlsx, .h5ad, .pt)
observer doctor

# 2. Inspect any dataset file(s) — or auto-generate an editable, commented study.toml!
observer inspect my_data.csv
observer init my_data.csv --target Survived --out study.toml

# 3. Run full scientific audit + fit + export bundle (automatically prints Auto-rescue & How-to-fix hints)
observer audit study.toml --out ./study_bundle

#    Or directly from raw file(s) without writing a config first:
observer audit rna.parquet atac.parquet adt_labels.csv \
  --join-on cell_id --mode predict --target CD3,CD4,CD8 \
  --batch-col donor_batch --cv logo --out ./bmmc_study

# 4. Explain what drives predictions or class separation in native physical units (A_m * Delta_s)
observer explain ./study_bundle --top-k 10

# 5. Compile the generated vector-SVG Typst report to a PDF report
typst compile ./study_bundle/report.typ ./study_bundle/report.pdf

# 6. Score, translate, or denoise brand-new unlabeled data (works even with a subset of observers!)
observer predict   ./study_bundle new_cohort.csv --observers Sex,Pclass_Fare --out predictions.csv
observer translate ./study_bundle new_cohort.csv --observers GEX_RNA --to ATAC_Peaks --out atac_predicted.csv
observer denoise   ./study_bundle new_cohort.csv --out solo_glasses_denoised.npz
```

### B. Python SDK (`import observer_lab as ol`)

```python
import observer_lab as ol

# 1. One-line audit from a CSV/Parquet/.h5ad path, a study.toml, a pandas DataFrame, or a live AnnData:
report, model = ol.audit("Titanic-Dataset.csv", target="Survived", sample_id="PassengerId")
# Or from a declarative config:
# report, model = ol.audit("examples/titanic_study.toml", out="./titanic_bundle")

print(report.summary())          # Also renders rich HTML scorecard automatically in Jupyter notebooks!
print(model.explain(top_k=8))    # Native-unit feature drivers (A_m @ Delta_s) across every observer

# 2. Scaffold an editable study.toml programmatically when you want version-controlled customization:
ol.scaffold_config("Titanic-Dataset.csv", out="study.toml", target="Survived")

# 3. Predict with all observers — or zero-retraining fallback when only a subset of observers is online!
deck = ol.load_files("Titanic-Dataset.csv", target_cols="Survived", sample_id_col="PassengerId")
pred_full = model.predict(deck.observers)
pred_partial = model.predict(deck.observers, observed=["Sex", "Pclass_Fare"])

# 4. Apply Solo Glasses self-denoising to each observer independently
denoised = model.denoise(deck.observers, solo=True)

# 5. Export complete reproducible study bundle (observer_recipe.json, report.typ, figures/*.svg, runtime.py)
manifest = ol.export_study_bundle("./titanic_bundle", report, model, deck=deck)
```

### C. Interactive Visual Workbench (`observer ui --port 8770`)

Launching `observer ui --port 8770` opens a 5-workspace browser studio:
1. **Data & Alignment**: Drag-and-drop CSV/Parquet/Excel/AnnData `.h5ad`/`.npz` files, inspect missingness & unit hints, and assign roles.
2. **Validity Audit (`V00`–`V13`)**: Traffic-light scorecard showing auto-fixes, synced-copy pruning, and `M_eff` identifiability.
3. **Signal vs. Private Noise & Translations**: Interactive SNR charts, Solo Glasses gains, and cross-observer translation scatter plots.
4. **Deploy, Fault Simulator & Counterfactuals**: Test sensor dropouts, inject $k\sigma$ sensor glitches, run Pearl `do()` interventions, or score uploaded test cohorts.
5. **Browser WebAssembly Typst PDF Preview**: Previews and compiles `report.typ` to PDF in the browser without a local TeX installation.

---

## 6. How to Read Your Results & Validity Audit (`V00`–`V13`)

Every `ObserverStudy` runs 14 deterministic checks before locking `observer_recipe.json`:

| Check | Title | Status Meanings & Automatic Actions |
| :--- | :--- | :--- |
| **V00** | **Pure Raw Data & Synced-Copy Check** | **`AUTO_FIXED`** if exact functional/linear derived observer copies were detected and pruned automatically (`dropped_observers`). **`WARN`** if columns look pre-standardized (mean 0, SD 1), PCA-whitened, or min-max clipped to `[0, 1]`. |
| **V01** | **Cross-Observer Row Alignment** | Compares cross-observer canonical correlation against a row-shuffled permutation null. **`FAIL`** (`Status: blocked`) means your files' rows are misaligned (wrong sort order or missing `--join-on` / `--time-col`) or measure completely unrelated phenomena. |
| **V02** | **Split & Clock Integrity** | Verifies zero row or `holdout_groups` overlap between train and test splits (or confirms full-cohort descriptive mode when `cv_strategy = "none"`), plus monotonic timestamps in `dynamics` mode. |
| **V03** | **Physical Units, Count Geometry & Circular Seams** | **`AUTO_FIXED`** if unwrapped degree/radian angles are promoted to $S^1$ $(\cos, \sin)$ **or** skewed non-negative integer counts (UMI RNA/ATAC) are auto-rescued from `"auto"` to `Log1p(isotropic, exposure="none")` (zero row-sum division unless explicitly configured). **`WARN`** if partial panels ($D_m < 250$) use `row_sum`/`cp10k` exposure or wide sparse matrices use `per_channel` standardization. |
| **V04** | **Attention / Norm-Sink Diagnostic** | Reports top singular energy concentration across high-D observers while preserving raw channels untouched by default (cross-observer calibration isolates private norm sinks into $\Psi_m$; `SinkScrubber` runs only when `scrub_sink = true` is explicitly set). |
| **V05** | **Batch Offset & Variance-Burst Guard** | **`AUTO_FIXED`** if `batch_groups` tracks `y` / coincides with `holdout_groups` (disables batch demeaning so target signal isn't subtracted out), **or** if severe cross-batch variance bursts ($\ge 4\times$ max/median variance or `mode = "calibrate"`) activate Fisher + PoE Bures–Wasserstein covariance alignment (`calc.infer_aligned`). |
| **V06** | **Observer Independence, Auto-Split & Clone Merge** | Audits private-residual coupling against the Wachter Jacobi random-matrix edge. **`AUTO_FIXED`** partitions a single wide observer ($D \ge 90$, $M = 1 \to 3$) or merges coupled clones; **`WARN`** if $M_{\text{eff}} < 3$ or if tiny non-redundant panels ($D_m \le 5$) risk lacking shared signal overlap. |
| **V07** | **Corollary 2 Over-Identification** | When $M_{\text{eff}} \ge 4$ and $D_m \le 160$, verifies that different observer triples recover the same shared signal covariance $\mathcal{P}_m$. |
| **V08** | **Target Confounder Guard (`joint`)** | Keeps `joint = False` (purely unsupervised latent calibration) in full-cohort mode or whenever $M_{\text{eff}} < 3$; only enables `joint = True` out-of-fold if it improves both multi-observer and solo-observer accuracy. |
| **V09** | **Linear vs. Curved $H_4$ Readout** | Promotes characteristic-function harmonic lifting (`HarmonicSupervisedMultiObserver` for regression or `HarmonicClassificationMultiObserver` for classification) only when it beats linear EIV out-of-fold. |
| **V10** | **Heavy-Tailed Student-$t$ Gate** | Enables Student-$t_\nu$ consensus IRLS downweighting when sporadic single-sensor spikes/glitches are present. |
| **V11** | **Honest Baseline Comparison** | Compares `ObserverModel` against Best Solo Observer and Concatenated Linear/Ridge baselines. |
| **V12** | **Mondrian 95% CI & 2-Axis OOD** | Calibrates prediction intervals and two distinct anomaly alarms (below). |
| **V13** | **Standalone Export Parity** | Verifies that zero-dependency `bundle/runtime.py` + `model.npz` reproduces model predictions to floating-point precision. |

### Understanding the Two OOD Alarms (`regime_flag` vs. `conflict_flag`)

Standard anomaly detectors give a single opaque "outlier score". `observer-lab` decomposes Mahalanobis surprise into **two orthogonal physical axes**:
- **Extreme-State Alert (`regime_ood` / `regime_flag`)**: *All* active observers agree consistently with one another, but the sample's shared state $\hat{s}(x)$ lies far outside the calibration distribution (e.g., a genuine extreme patient, rare cell state, or extreme weather event).
- **Observer-Disagreement Alert (`conflict_ood` / `conflict_flag`)**: Observer A says one thing while Observer B says the opposite beyond their calibrated private noise $\Psi_m$ (e.g., a clogged sensor, swapped sample tube, or corrupted modality).

---

## 7. Worked Playbooks

### Playbook A: Mixed Tabular Records with Missingness (RMS Titanic)

Ready-to-run files in [`examples/titanic_study.toml`](../examples/titanic_study.toml) and [`examples/titanic_kaggle_benchmark.py`](../examples/titanic_kaggle_benchmark.py) analyze all 891 passengers and all 12 raw columns of Kaggle's `Titanic-Dataset.csv` (`Age` 20% missing, `Cabin` 77% missing, `Embarked` 2 rows missing):

```bash
python examples/titanic_kaggle_benchmark.py
```

**Why this example is illuminating:**
1. **Zero-holdout resistance to memorization**: `Name` expands to `1,530` token columns across `891` passengers (`D > N`). An ordinary linear model on `Name` (or concatenated features) hits **100.0% in-sample accuracy** by memorizing every passenger's name. Because `ObserverStudy` calibrates the $K=4$ manifold across $M_{\text{eff}} = 8$ observers with `joint = False`, singleton names have zero cross-observer covariance — **Solo Glasses strips 89.8% of private noise from `Name` and 96.9% from `Ticket`**, retaining only the true social/ticket structure (`Miss`, `Mrs`, `Mr`, `Master`, `Ticket=PC` vs `SOTON`).
2. **Interpreting what drives survival in native units**: Projecting the class separation $\Delta s = \mu_{\text{survived}} - \mu_{\text{perished}}$ through each observer's lifted loading matrix $A_m \Delta s$ directly quantifies every factor in its original units (`Sex=female` `+0.53`, `Name=Miss` `+0.27` vs `Name=Mr` `-0.44`, `Pclass` `-0.45`, `Fare` `+£24.33`, upper decks `Cabin=B/D` positive vs lower steerage `Cabin=F/G` negative).

```python
import observer_lab as ol

model = ol.load_model_from_bundle("examples/data/titanic_study_bundle")
exp = model.explain(class_label="1", top_k=5)
for obs_name, drivers in exp["observers"].items():
    print(obs_name, "(+):", drivers["top_positive"], "(-):", drivers["top_negative"])
```

---

### Playbook B: Single-Cell Multi-Omics & Perturbations (`.h5ad` / OpenProblems.bio)

`observer-lab` streams AnnData `.h5ad` files directly via `h5py` (`X`, `layers/*`, `obsm/*`, `obs/*`) without requiring `scanpy`, keeping sparse `scipy.sparse.csr_matrix` count layers zero-copy end-to-end through `multiobserver`'s $O(\text{nnz})$ operators (and saving sparse `.npz` bundles without dense RAM blowups):

```toml
name = "bmmc_cite_multimodal"
files = ["bmmc_cite.h5ad"]
mode = "predict"
cv_strategy = "logo"             # Leave-One-Donor-Batch-Out CV

[roles]
sample_id = "obs_id"
target = "obsm/X_adt"            # Multi-output surface protein panel
holdout_groups = "obs/donor_id"
batch_groups = "obs/batch"       # Hierarchical Laird-Ware batch offset + PoE-Bures frame alignment

[observers]
GEX_RNA = ["layers/counts"]
Chromatin_ATAC = ["obsm/X_atac"]
scGPT_Foundation = ["obsm/X_scgpt"]

[observer_specs.GEX_RNA]
unit = "log1p"
scale_policy = "isotropic"
exposure = "cp10k"
```

- **Single-modality `.h5ad` files work automatically**: If an `.h5ad` only contains raw RNA counts (`layers/counts`), `ol.audit("atlas.h5ad", batch="obs/batch")` automatically drops derived `layers/normalized` / `obsm/X_pca`, rescues raw UMI counts to `Log1p(exposure="none", scale_policy="isotropic")` (**V03**), and partitions the transcriptome ($D \ge 90$) into $M = 3$ disjoint gene observers (**V06**).
- Check **V00** automatically prunes any duplicate normalized `.layers` that are exact monotone/clipped transforms of another layer.
- Check **V04** diagnoses rank-1 attention sinks in foundation-model embeddings (`obsm/X_scgpt`, `obsm/X_geneformer`) while keeping raw embeddings untouched so private sinks enter $\Psi_m$ (opt-in `scrub_sink = true` if explicit pre-scrubbing is desired).
- Check **V05** activates `infer_aligned` (Fisher metric + PoE Bures–Wasserstein donor covariance alignment) automatically when cross-donor variance bursts are present.
- At deployment time, `model.predict({"GEX_RNA": new_rna_matrix})` predicts the full surface-protein panel from RNA alone with zero retraining.

---

### Playbook C: Asynchronous Multi-Sensor Streams & Circular Units

When three physical instruments log at different sampling rates with slightly offset clocks and include circular angles (wind bearing `0°–360°`, phase `-π..π`, or 24-hour time):

```toml
name = "coastal_buoy_dynamics"
files = ["anemometer.csv", "wave_imu.csv", "barometer.csv"]
time_col = "timestamp_utc"
tolerance_sec = 0.5              # Nearest-timestamp (`asof`) match within ±0.5s
mode = "dynamics"
cv_strategy = "walk_forward"

[field_types]
wind_bearing_deg = "deg"         # Lifted automatically onto (cos, sin)
wave_phase_rad = "rad"
hour_utc = "periodic:24"
```

---

## 8. Publication Bundles, Edge Deployment & FAQ

### What Is Inside `--out ./study_bundle`?

| File | Purpose |
| :--- | :--- |
| `report.typ` + `figures/*.svg` | Typst report source & vector figures (`typst compile report.typ report.pdf`) |
| `observer_recipe.json` | Immutable JSON lock of selected $K$, $M_{\text{eff}}$, units, merged cliques, pruned observers, and OOD thresholds |
| `report.json` | Full machine-readable `V00`–`V13` metrics, SNR tables, CV folds, and translation matrices |
| `shared_latent.csv` | Calibrated shared latent coordinates $\hat{s}(x)$ + 2-axis OOD scores for every sample |
| `bundle/model.npz` + `bundle/runtime.py` | Pickle-free, **stdlib + NumPy-only** (`<= 450` lines) inference runtime for edge/production deployment without PyTorch or `observer-lab` |
| `run_locked_observer.py` | Ready-to-run Python script reloading the bundle on new data |

### Frequently Asked Questions

- **Why did `Status: blocked` happen on my study?**
  Check which `V00`–`V13` line printed `[FAIL]`. Most commonly, **V01** failed because two CSV files were aligned by row index (`join_mode="row"`) when their rows were actually in different orders — pass `--join-on <id_col>` (or `join_on` in `study.toml`).
- **What if Check V06 warns `M_eff = 2 (under-identified < 3)`?**
  Two observers can measure shared correlation, but mathematically cannot separate *which* of the two observers is noisy without a third independent reference. Add at least one independent measurement source (or split distinct physical subsystems stored in the same file into separate `[observers]` blocks).
- **Does `backend = "auto"` change numerical results between GPU and CPU?**
  No. Both `TorchBackend` (running inside `torch.inference_mode()` in `float64` on CUDA) and `NumPyBackend` execute the exact same closed-form linear algebra, and `.npz` bundles saved on GPU load seamlessly on CPU-only machines.
