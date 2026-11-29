# `observer-lab` & `multiobserver` Technical Reference for Agents

## 1. Complete `StudyConfig` (`.toml` / `.json`) Schema

```toml
name = "my_study"
files = ["file1.csv", "file2.csv"]
join_on = "sample_id"            # Optional: inner-join multiple files by ID
time_col = "timestamp_utc"       # Optional: nearest-timestamp (`asof`) multi-file alignment
tolerance_sec = 1.0              # Max clock offset (seconds) for `asof` alignment

mode = "predict"                 # calibrate | translate | predict | regression | classification | structure | dynamics
backend = "auto"                 # auto | cuda | cpu
nan_policy = "auto"              # auto | marginalize | raise
k_shared = "auto"                # auto | int >= 1
allow_joint = "auto"             # auto | force_false | force_true
allow_harmonic = "auto"          # auto | force_linear | force_harmonic
allow_student_t = "auto"         # auto | force_gaussian | force_student_t
student_t_candidate_df = 4.0
cv_strategy = "holdout"          # none | holdout | kfold | group_kfold | logo | walk_forward
cv_folds = 5
test_fraction = 0.25             # Set 0.0 with cv_strategy = "none" for 100%-cohort descriptive analysis
random_seed = 42
enforce_raw_data = true          # Prunes synced derived copies (V00) & drops AnnData normalized/PCA slots when raw counts exist
auto_split_single_observer = true # Automatically splits M=1 wide matrices (D >= 90) into M=3 disjoint observers (0::3, 1::3, 2::3)
auto_fix_sensor_units = true     # Auto-rescues unwrapped angles -> S^1 and skewed integer counts -> Log1p (V03)
target_unit = "linear"           # "linear" | "log1p" (optional target sensor chart for count regression)
target_exposure = "none"         # "none" | "row_sum" | "cp10k"
compute_translations = true
compute_helix_geometry = true

[roles]
sample_id = "sample_id"
target = "y"                     # String or list of strings (e.g. ["CD3", "CD4", "CD8"])
holdout_groups = "donor_id"      # Disjoint split entity key
batch_groups = "plate_id"        # Hierarchical nuisance offset removed via Laird-Ware EM (guarded by V05)
env_groups = "perturbation"      # Environment key for causal orientation in `structure` mode
baseline_prior = "prior_pred"    # Subtracted before residual regression and restored at predict()
timestamps = "time_sec"          # Monotonic time coordinate for `dynamics` / `walk_forward`

[field_types]
# Explicit per-column encoding:
# - "numeric"      : raw float64 (NaNs preserved)
# - "categorical"  : exact whole-cell category binary indicators (missing cell -> full row of NaNs)
# - "tokens"       : alphanumeric token `[A-Za-z]+|\d+` binary indicators (missing cell -> full row of NaNs)
# - "deg"          : circular degrees lifted to S^1 (cos, sin)
# - "rad"          : circular radians lifted to S^1 (cos, sin)
# - "periodic:<P>" : periodic variable with period P (e.g. "periodic:24")
# - "timestamp"    : ISO-8601 string or numeric epoch seconds
# - "id"           : sample identifier (never treated as feature)
# - "ignore"       : excluded column

[observers]
ObsA = ["col1", "col2"]
ObsB = ["nir_*"]                 # Supports fnmatch globs & AnnData keys ("X", "obsm/X_atac", "layers/counts")

[units]
Compass = "deg"                  # Optional observer-level unit shorthand

[observer_specs.GEX_RNA]         # Optional full sensor-physics spec per observer
unit = "log1p"                   # "auto" | "linear" | "log1p" | "deg" | "rad" | "periodic:<P>"
scale_policy = "isotropic"       # "isotropic" | "per_channel" | "poisson_shot"
exposure = "cp10k"               # "cp10k" | "row_sum" | "none"
scrub_sink = false               # false (default: isolate sinks into Psi_m) | true | "auto"
```

---

## 2. AnnData (`.h5ad`) Key Conventions (`observer_lab.io.load_file`)

When loading `.h5ad` files (`OpenProblems.bio`, Perturb-seq, CITE-seq, Multiome):
- Primary matrix: `"X"` (sparse CSR/CSC or dense — kept zero-copy as `scipy.sparse.csr_matrix` end-to-end)
- Embeddings / modalities: `"obsm/<key>"` (e.g. `"obsm/X_scgpt"`, `"obsm/X_uce"`, `"obsm/X_adt"`, `"obsm/X_atac"`)
- Additional count/normalized layers: `"layers/<key>"` (when `"layers/counts"` is present, derived `"layers/normalized"` and `"obsm/X_pca"` are omitted automatically unless explicitly requested)
- Cell/perturbation metadata: `"obs/<key>"` (e.g. `"obs/batch"`, `"obs/donor_id"`, `"obs/cell_type"`), cell index: `"obs_id"`

---

## 3. Python SDK Patterns

### One-Line Audit & Config Scaffolding (`ol.audit` / `ol.scaffold_config`)

```python
import observer_lab as ol

# Accepts file path(s), a .toml/.json StudyConfig path, a pandas DataFrame, an AnnData, or an ObserverDeck:
report, model = ol.audit(
    "study.toml",                # or "data.csv", ["rna.parquet", "adt.csv"], df, adata
    out="./out_bundle",          # optional: immediately exports report.typ, figures/*.svg, bundle/model.npz
)
print(report.summary())          # Plain-text V00-V13 + Auto-rescue / How-to-fix summary (or HTML in Jupyter)

# Generate a commented starter study.toml from any file:
ol.scaffold_config("data.csv", out="study.toml", target="y")
```

### Native-Unit Feature Attribution ($A_m \Delta s$) via `model.explain(...)`

Works seamlessly across uncompressed, `ViewCompressor`-compressed, sparse CSR, and `auto_split` observers:

```python
import observer_lab as ol

model = ol.load_model_from_bundle("./out_bundle")
exp = model.explain(top_k=10)    # Optional: target_index=0 (regression) or class_label="1" (classification)
for obs_name, info in exp["observers"].items():
    print(obs_name, "(+):", info["top_positive"][:5])
    print(obs_name, "(-):", info["top_negative"][:5])
```

### Direct Low-Level `multiobserver` Estimators (When Writing Custom Pipelines / Viash Components)

Only reach directly for `multiobserver` when embedding inside an external framework (such as an OpenProblems Viash `script.py` component):

```python
from multiobserver import (
    ClassificationMultiObserver,
    HarmonicClassificationMultiObserver,
    HarmonicSupervisedMultiObserver,
    Linear,
    Log1p,
    MultiObserverCalculus,
    MultiObserverDynamics,
    MultiObserverStructure,
    Observer,
    SupervisedMultiObserver,
    audit_observers,
)

# Always pass k=None, max_dim=None (for raw counts), nan_policy="marginalize" (if NaNs possible), and device="auto":
est = HarmonicSupervisedMultiObserver(k=None, joint=False, harmonics="auto", max_dim=None, nan_policy="marginalize", device="auto")
est.fit(views_dict, y_train, groups=batch_train)
pred = est.predict(test_views_dict, groups=batch_test)  # PredictionResult(.mean, .std, .ood_inflation)

# For unsupervised multi-batch embedding alignment under donor variance bursts:
# calc = MultiObserverCalculus(k=None, max_dim=None, device="auto").fit(views_dict, groups=batch_ids)
# aligned_emb = calc.infer_aligned(views_dict, groups=batch_ids).latent
```

> **Note on `ClassificationResult` fields**: `clf.predict_proba(...)` returns `ClassificationResult` with `.probs` (`(N, C)`), `.pred` (`(N,)`), `.classes`, `.entropy`, `.ood_inflation`, and `.latent` (the probability array attribute is `.probs`, **not** `.probabilities`).
