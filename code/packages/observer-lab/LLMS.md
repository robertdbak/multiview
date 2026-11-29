# `observer-lab` — LLM & Coding-Agent Guide (`LLMS.md`)

 Drop-in instructions for any LLM or autonomous coding agent working with **`observer-lab`** and **`multiobserver`**.

---

## 1. Core Mental Model & Hard Rules

`observer-lab` models $M$ imperfect measurement sources ("Observers") of the same $N$ entities:

$$
h_m(x) = \mu_m + A_m s(x) + b_{m,g(x)} + \varepsilon_m(x), \qquad \mathrm{Cov}(\varepsilon_i, \varepsilon_j) = 0 \;\; (i \neq j).
$$

Whenever $M_{\text{eff}} \ge 3$, cross-observer covariance separates shared signal $\mathcal{P}_m$ from private instrument/singleton noise $\Psi_m$ in closed form without SGD or ground-truth labels.

### What an Agent MUST and MUST NOT Do

| Rule | Bad Agent Pattern (NEVER DO) | Correct `observer-lab` Pattern |
| :--- | :--- | :--- |
| **No custom pre-processing** | Writing `SimpleImputer`, `StandardScaler`, `MinMaxScaler`, `PCA`, `CountVectorizer`, or title/deck regexes | Feed raw files via `StudyConfig` (`.toml` / `.json`) or `ol.load_files(...)` |
| **No manual feature picking** | Dropping high-`NaN` columns (`Cabin`), rare text columns (`Name`, `Ticket`), or extra `.h5ad` layers | Pass **all** raw columns/layers; Check **V00** auto-prunes synced copies and $\Psi_m$ suppresses private noise |
| **No manual `NaN` imputation** | Filling `NaN` with medians, means, zeros, or `"Missing"` strings | Keep `NaN`s untouched (`nan_policy = "auto"` $\to$ exact Rubin `"marginalize"`) |
| **No mixed-`NaN` wide concatenation** | Concatenating a finite column (`Sex`) and a partial-`NaN` column (`Age`) into one matrix | Put columns with distinct missingness masks in separate `[observers]` entries so every observer is row-wise observed/missing (`O(K^3)` MAR fast path + `ViewCompressor`) |
| **No forced rank `k` or magic cutoffs** | Hardcoding `k=5`, `max_features=64`, `min_df=5`, or `corr > 0.95` | Keep `k_shared = "auto"` (`k = None` in `multiobserver`) |
| **No row-ID leakage** | Leaving `PassengerId` / `row_id` as a numeric feature | Set `[roles] sample_id = "PassengerId"` and `[field_types] PassengerId = "id"` |
| **Match sensor physics to modality** | Applying `exposure = "cp10k"`/`"row_sum"` on partial panels ($D < 250$), leaving skewed counts on `"linear"`, or using `scale_policy = "per_channel"` on wide sparse matrices | Check **V03** flags these traps automatically: use `unit = "log1p"`, `scale_policy = "isotropic"`, and set `exposure = "none"` on partial/multi-paradigm panels (`"cp10k"` only on full-transcriptome GEX) |
| **Multi-batch state geometry** | Manually scaling/whitening latent coordinates across batches | Let Check **V05** + `MultiObserverCalculus.infer_aligned` align group frames via Fisher coordinates and Product-of-Experts `Sigma_PoE` Bures transport |
| **Always enable GPU auto-dispatch** | Running CPU-only defaults when CUDA is present | Pass `backend = "auto"` (`device = "auto"` in `multiobserver`) |

---

## 2. Canonical CLI & Config Workflow

### Declarative `study.toml`

```toml
name = "titanic_kaggle"
files = ["examples/data/Titanic-Dataset.csv"]
mode = "classification"          # calibrate | translate | predict | regression | classification | structure | dynamics
backend = "auto"
nan_policy = "auto"
k_shared = "auto"
cv_strategy = "none"             # "none" + test_fraction = 0.0 for full-cohort explanation; "kfold" / "logo" / "walk_forward" for predictive CV
test_fraction = 0.0

[roles]
sample_id = "PassengerId"
target = "Survived"

[field_types]
# Supported: numeric | categorical | tokens | deg | rad | periodic:<P> | timestamp | id | ignore
PassengerId = "id"
Survived = "categorical"
Pclass = "numeric"
Name = "tokens"
Sex = "categorical"
Age = "numeric"
SibSp = "numeric"
Parch = "numeric"
Ticket = "tokens"
Fare = "numeric"
Cabin = "tokens"
Embarked = "categorical"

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

### CLI Commands

```bash
# 1. Profile raw file(s) or auto-scaffold a ready-to-run MAR-grouped study.toml
observer inspect data.csv
observer init data.csv --target Survived --out study.toml

# 2. Run V00-V13 validity audit, calibrate model, and export study bundle
observer audit --config study.toml --out ./study_bundle

# 3. Rank native-unit channels driving a class, target, or shared Fisher axis
observer explain ./study_bundle --top 20

# 4. Compile publication Typst report + vector SVGs to PDF
typst compile ./study_bundle/report.typ ./study_bundle/report.pdf

# 5. Zero-retraining deployment on new unlabeled samples (even with missing observers!)
observer predict   ./study_bundle new.csv --observers Sex,Pclass_Fare --out preds.csv
observer translate ./study_bundle new.csv --observers Sex,Name --to Pclass_Fare --out translated.csv
observer denoise   ./study_bundle new.csv --out solo_glasses.npz
```

---

## 3. Python API Quick Reference

```python
import observer_lab as ol

# One-line audit from study.toml, file(s), dict, pandas/polars DataFrame, or live anndata.AnnData:
report, model = ol.audit("study.toml", out_dir="./study_bundle")
# Also works directly in-memory:
# report, model = ol.audit(df, target="Survived")
# report, model = ol.audit(adata, mode="calibrate", batch_col="obs/batch")

# Rank native-unit channel drivers cleanly (automatically lifts compressed high-D views!):
drivers = model.explain(top_k=15)
for row in drivers["top_channels"]:
    print(row["observer"], row["channel"], row["native_shift"], row["standardized_effect"])
```

### API Gotchas to Avoid

- In `multiobserver`, `ClassificationMultiObserver.predict_proba(...)` returns `ClassificationResult` whose probability matrix attribute is **`.probs`** (`(N, C)`), not `.probabilities`.
- In `observer_lab`, `ObserverModel.predict(...)` returns `ObserverPrediction` where `.mean` holds predicted class labels (in classification) or target means (in regression), and `.class_probs` holds `(N, C)` probabilities.
- Passing `Linear` unit in `multiobserver` requires an **instance** `Linear("raw")` or string `"linear"`, never the bare class `Linear`.
- Full human documentation with 3 domain playbooks: [`docs/SCIENTIST_GUIDE.md`](./docs/SCIENTIST_GUIDE.md).
