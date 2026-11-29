---
name: observer-lab
description: >-
  Analyze multi-instrument, multi-omics (.h5ad / OpenProblems.bio), clinical/tabular (.csv/.parquet/.xlsx),
  time-series, or foundation-model embedding (.npz/.pt) datasets using Observer Algebra (`observer-lab` and
  `multiobserver`). Activate whenever the user asks to analyze, calibrate, denoise, translate across modalities,
  predict outcomes, discover causal structure, forecast dynamics, or explain factors in scientific or tabular
  datasets with `observer-lab` or `multiobserver`.
---

# `observer-lab` Agent Runbook

`observer-lab` is a complete, zero-heuristic scientific workbench layered on `multiobserver` (`Algebra for Imperfect Observers`). **Do not write custom `pandas` / `scikit-learn` preprocessing, imputation, scaling, or regex feature-engineering scripts** — `observer-lab` handles ingestion, alignment, typing, Rubin MAR missingness, synced-copy pruning, calibration, validation, and Typst PDF reporting natively.

---

## 1. Non-Negotiable Rules for Agents

1. **Pass 100% of Raw Data — Zero Manual Picking or Pre-Processing**:
   - **Never** drop "messy" or high-missingness columns (e.g., 77%-missing `Cabin` or free-text `Name` / `Ticket`). Include all raw columns/layers/modalities.
   - **Never** impute `NaN`s (`SimpleImputer`, median/mean/zero fill, or `"Missing"` dummy strings). Leave missing cells untouched (`nan_policy = "auto"` resolves to exact Rubin `"marginalize"` automatically).
   - **Never** Z-score, min-max scale, log-transform, or PCA-whiten inputs before passing them in.
   - **Never** force latent rank `k` (`k_shared = "auto"` / `k = None` selects $K$ via cross-observer LOO / EIV validation) and **never** hardcode arbitrary heuristic cutoffs.
   - **Never** feed row counters or IDs (`PassengerId`, `row_id`) as observer features — assign them `[roles] sample_id = "..."` and `[field_types] <col> = "id"`.
   - If raw data contains duplicate/derived layers (e.g., raw counts and clipped log-p-values, or £ and shillings), pass them in as-is: Check **V00** (`prune_synced_observers`) automatically detects and drops synced copies via Azadkia–Chatterjee $\xi_N$ and dual Woodbury identities.
2. **Preserve Row-Wise MAR Fast Paths When Grouping Tabular `[observers]`**:
   - Keep columns with **different missingness masks** in **separate observers** (e.g., `Age = ["Age"]` separate from `Sex = ["Sex"]`; `Embarked = ["Embarked"]` separate from `Pclass_Fare = ["Pclass", "Fare"]`).
   - Why: when every channel inside an observer is jointly observed or jointly `NaN` per row (`row_all == row_any`), `multiobserver` activates its precomputed $O(K^3)$ row-wise MAR Gram fast path and cross-observer CCA `ViewCompressor` (`10x` faster and prevents $D > N$ overfitting).
3. **Always Run on GPU Automatically**:
   - Keep `backend = "auto"` (or `device = "auto"` in direct `multiobserver` calls) so cuBLAS/cuSOLVER `float64` `torch.inference_mode()` runs whenever CUDA is available, falling back cleanly to pure NumPy on CPU.
4. **Match `cv_strategy` to the User's Question**:
   - **Explanatory / descriptive question on a fixed cohort** (*"What sorts of people survived?"*, *"Which channels carry shared biological signal?"*) $\rightarrow$ set `cv_strategy = "none"` and `test_fraction = 0.0` (uses 100% of rows, 0% held out, and locks `joint = False` so target `y` cannot cause $D > N$ memorization).
   - **Out-of-sample predictive benchmark** $\rightarrow$ use `"kfold"` (i.i.d.), `"logo"` / `"group_kfold"` (when `holdout_groups` like `donor_id` / `patient_id` exist), or `"walk_forward"` (when `timestamps` exist).

---

## 2. Standard 4-Step Execution Workflow

### Step 1: Inspect or Auto-Scaffold `study.toml`

Run `inspect` (or `init --out study.toml` to auto-generate a MAR-grouped, sensor-aware config):

```bash
PYTHONPATH="/home/robert/final/code/packages/observer-lab:/home/robert/final/code/packages/multiobserver" \
  /home/robert/final/code/.venv/bin/python -m observer_lab.cli init <file1> [<file2> ...] --out study.toml
```

### Step 2: Write a Declarative `study.toml` Config

Prefer a clean, reproducible `.toml` file over ad-hoc Python glue (full schema in [references/api_and_config.md](./references/api_and_config.md)):

```toml
name = "study_name"
files = ["path/to/data.csv"]
mode = "classification"          # calibrate | translate | predict | regression | classification | structure | dynamics
backend = "auto"
nan_policy = "auto"
k_shared = "auto"
cv_strategy = "none"             # none (full cohort) | holdout | kfold | group_kfold | logo | walk_forward
test_fraction = 0.0              # 0.0 when cv_strategy = "none"; 0.25 otherwise

[roles]
sample_id = "PassengerId"
target = "Survived"              # omit for unsupervised calibrate / translate / structure / dynamics

[field_types]
PassengerId = "id"               # numeric | categorical | tokens | deg | rad | periodic:<P> | timestamp | id | ignore
Survived = "categorical"
Sex = "categorical"
Age = "numeric"
Name = "tokens"
Pclass = "numeric"
Fare = "numeric"
Embarked = "categorical"
Ticket = "tokens"
SibSp = "numeric"
Parch = "numeric"
Cabin = "tokens"

[observers]
Sex = ["Sex"]
Age = ["Age"]
Name = ["Name"]
Pclass_Fare = ["Pclass", "Fare"]
Embarked = ["Embarked"]
Ticket = ["Ticket"]
Family = ["SibSp", "Parch"]
Cabin = ["Cabin"]
```

### Step 3: Run `audit` and Compile the Typst PDF Report

```bash
PYTHONPATH="/home/robert/final/code/packages/observer-lab:/home/robert/final/code/packages/multiobserver" \
  /home/robert/final/code/.venv/bin/python -u -m observer_lab.cli audit \
  --config study.toml --out ./study_bundle \
  && typst compile ./study_bundle/report.typ ./study_bundle/report.pdf
```

### Step 4: Verify Audit Status & Extract Native-Unit Interpretations

1. Confirm `Status: ready` or `ready_with_autofixes` (`0` `[FAIL]` checks across `V00`–`V13`) and verify `M_eff >= 3` (`identifiable = True`).
   - If **V01** fails (`Status: blocked`), your multi-file inputs are not row-aligned: set `join_on = "<id_col>"` or `time_col = "<ts_col>"`.
   - If **V03** warns on sensor physics, follow its printed `How to fix` line: wrap skewed count matrices in `unit = "log1p"` + `scale_policy = "isotropic"`, and keep `exposure = "none"` on partial panels ($D < 250$, e.g. targeted spatial genes, ADT proteins, or subsetted peaks) so genuine biological amplitude is not divided out.
   - If **V05** detects multi-batch variance bursts ($>4\times$) or `mode = "calibrate"`, `observer-lab` automatically activates `MultiObserverCalculus.infer_aligned` (Fisher metric + Product-of-Experts `Sigma_PoE` Bures transport).
   - If **V06** warns `M_eff < 3` or weak overlap across tiny panels, avoid splitting tiny non-redundant curated panels and add a genuinely independent measurement source.
2. To explain **what drives a class, target, or shared axis in native channel units** (including compressed `tokens` / `.h5ad` views), call `model.explain(top_k=20)` in Python (or `observer explain ./study_bundle --top 20` on the CLI) — no private `_` attributes required. Also use `ol.audit(source, ...)` in Python for one-line fitting on files, `study.toml`, DataFrames, or live `AnnData` objects.
3. To score, translate, or Solo-Glasses denoise brand-new unlabeled files (even with missing observers):
   - `observer predict ./study_bundle new.csv --observers Sex,Pclass_Fare --out preds.csv`
   - `observer translate ./study_bundle new.csv --observers GEX_RNA --to ATAC_Peaks --out atac_hat.csv`
   - `observer denoise ./study_bundle new.csv --out denoised.npz`

---

## References

- Detailed `StudyConfig` schema, Python SDK snippets, native-unit loading projection, and direct `multiobserver` estimators: [references/api_and_config.md](./references/api_and_config.md)
- Package LLM quick-reference: [LLMS.md](../../../code/packages/observer-lab/LLMS.md)
- Full domain scientist manual: [SCIENTIST_GUIDE.md](../../../code/packages/observer-lab/docs/SCIENTIST_GUIDE.md)
