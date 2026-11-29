# `multiobserver` Architecture

## 1. Design Principles

1. **Single-Source Closed-Form Linear Algebra (`ArrayBackend`):**
   Historically, maintaining separate pure-NumPy (`multiwitness`, `multiwitness-harmonic`) and PyTorch GPU (`multiwitness-cuda`) packages duplicated ~7,500 lines of EM, Laird-Ware group scatter/gather, EIV readouts, harmonic lifting, PC-Stable structure learning, and Kalman/Weak-SINDy dynamics. In `multiobserver`, every algorithm is written **once** against `multiobserver.backend.ArrayBackend` and `GroupIndex`.
2. **Zero Mandatory Heavy Dependencies:**
   `multiobserver` depends solely on `numpy>=1.24`. Importing `multiobserver` (including `multiobserver.compat` and `Cuda*` subclasses) **never imports `torch`, `scipy`, or `scikit-learn`**. `TorchBackend` is loaded lazily via `importlib` only when a caller requests `device="cuda"` / `"auto"` / `torch.device(...)`, passes a `torch.Tensor`, or requests `as_tensor=True`.
3. **Zero Autograd / Zero Heuristic Optimizers:**
   On PyTorch/CUDA, `B.context()` enters `torch.inference_mode()`, executing closed-form cuBLAS GEMMs and batched cuSOLVER decompositions (`eigh`, `svd`, `qr`, `solve`, `inv`) with zero autograd tape allocation.
4. **Pickle-Free Cross-Device Serialization & Edge Deployment:**
   Every persisted `.npz` archive uses `allow_pickle=False` with a UTF-8 JSON `__meta_utf8__` byte payload and canonical `float64` NumPy arrays. Archives saved on CUDA load on CPU (and vice versa), legacy `MultiWitness*` archives load transparently, and `deploy.py` (`ForwardRuntime`) runs standalone inference in `<= 450` lines using **only** Python stdlib + `numpy`.

---

## 2. Package & Dataflow Topology

```mermaid
flowchart LR
    subgraph Inputs["Explicit Physical Units & Prep"]
        U["units/<br/>Observer, Linear, Log1p, Periodic<br/>LazyMatrix2D sparse CSR & S^1 lift"]
        P["prep.py<br/>split_groups, SinkScrubber<br/>ManifoldGuard, orthonormal_basis, project_off"]
    end

    subgraph Backend["Lazy Execution Backend (backend/)"]
        RB["resolve_backend()"]
        NB["NumPyBackend<br/>np.linalg + np.add.at"]
        TB["TorchBackend<br/>torch.inference_mode()<br/>cuBLAS/cuSOLVER + cuSPARSE"]
        RB --> NB
        RB -. "lazy import on GPU request" .-> TB
    end

    subgraph Core["Core & Readouts"]
        AU["core/audit.py<br/>Wachter Jacobi edge + M_eff"]
        CA["core/calculus.py + group_align.py<br/>MultiObserverCalculus, matrix-free CSR EM,<br/>Laird-Ware, PoE-Bures infer_aligned"]
        RO["readouts/<br/>SupervisedMultiObserver<br/>ClassificationMultiObserver"]
        HA["harmonic/<br/>Stein Frame + Bounded-VRAM H4 CF Lift<br/>Regression & Classification"]
        AU --> CA --> RO & HA
    end

    subgraph System["Structure, Dynamics & Theory"]
        ST["structure/<br/>MultiObserverStructure<br/>EIV Cov + PC-Stable + Pearl do()"]
        DY["dynamics/<br/>MultiObserverDynamics<br/>PoE RTS Kalman + Weak-SINDy + RK4"]
        MC["minimal/<br/>MinimalCoreAlgebra (3CH)"]
        HX["helices/<br/>Cayley Screws & Hollow-Shell Test"]
        CA --> ST & DY
    end

    subgraph Deploy["Edge & Compatibility"]
        DP["deploy.py<br/>ForwardRuntime (stdlib + numpy ONLY)"]
        CP["compat.py<br/>Witness & MultiWitness* aliases + Cuda* subclasses"]
    end

    Inputs --> Core & System
    Core & System --> Backend
    CA & RO -. ".save_npz() / .export_bundle()" .-> DP
    Core & System --> CP
```

---

## 3. Module Responsibilities

| Subpackage / File | Responsibility |
| :--- | :--- |
| `backend/` (`base.py`, `numpy_ops.py`, `torch_ops.py`, `__init__.py`) | `ArrayBackend` & `GroupIndex` ABCs, `NumPyBackend`, lazy `TorchBackend` (`torch.inference_mode()`), Ledoit-Wolf shrinkage covariance, and `resolve_backend()`. |
| `units/` (`types.py`, `encoding.py`, `lazy.py`) | `Observer`, `Linear`, `Log1p` (`scale_policy="isotropic" \| "per_channel" \| "poisson_shot"`, `exposure="none" \| "row_sum" \| "cp10k"`), `Periodic` (`RAD`, `DEG`, `TURN`), matrix-free `LazyMatrix2D` (`cuSPARSE` CSR / NumPy without densifying `(N, D_m)`), `SO(2)`-equivariant `(cos, sin)` lifting, and `atan2` / `expm1` decoding. |
| `prep.py` | Leak-free `split_groups()`, `SinkScrubber` / `scrub_observer_sinks()` for foundation-model activation sinks, `orthonormal_basis()`, `project_off()`, and `ManifoldGuard`. |
| `results.py` | Frozen result containers (`AuditReport`, `InferenceResult`, `PredictionResult`, `ClassificationResult`, `EdgeConnection`, `InterventionResult`, `SmoothResult`, `ForecastResult`) with legacy `witness_*` properties. |
| `core/` | Step 1 Wachter audit (`audit.py`), canonical cross-observer `ViewCompressor` (`compression.py`), dense & matrix-free `LazyMatrix2D` single-level / two-level Laird-Ware EM (`fit_single.py`, `fit_hier.py`, `fit_lazy.py`, `lazy_ops.py`), chunked Student-$t_\nu$ + MAR PoE inference (`infer_single.py`, `infer_hier.py`), Fisher-metric + burst-proof PoE Bures–Wasserstein covariance transport (`group_align.py`, `infer_aligned`), elliptical-$t$ OOD scale (`ood.py`), DoF-adjusted LOO-$R^2$ rank selection (`rank_selection.py`), linear weight collapsing (`export.py`), and `.npz` packing (`serialization.py`). |
| `readouts/` | Closed-form Bayesian EIV continuous readout (`SupervisedMultiObserver`) and simultaneous-diagonalization Gaussian-convolution classifier (`ClassificationMultiObserver`). |
| `harmonic/` | Bounded-VRAM chunked Gaussian characteristic-function moment propagation (`lift.py`), Stein $(H_2^2 + M_2^2)$ canonical subspace alignment & exact centered-Gram MacKay Empirical-Bayes readout (`eb.py`), `HarmonicMultiObserverCalculus`, `HarmonicSupervisedMultiObserver`, and `HarmonicClassificationMultiObserver` (`classification.py`). |
| `structure/` | Cross-observer Three-Cornered Hat clean covariance, Berkson orthogonal projection, Conservative PC-Stable with Isserlis-Schur Fréchet EIV variance, EBIC Graphical Lasso, Cochran invariance / LiNGAM orientation, and Pearl `do()` interventions (`MultiObserverStructure`). |
| `dynamics/` | Multivariate Student-$t_\nu$ PoE information fusion, information-form Kalman filter + RTS smoother + Shumway-Stoffer EM, scale-invariant Simpson Weak-SINDy selected by multi-step Schwarz BIC, and guarded RK4 rollouts (`MultiObserverDynamics`). |
| `minimal/` | Minimal Core closed-form full-covariance Matrix Three-Cornered Hat (`MinimalCoreAlgebra`, `fit_minimal_core`). |
| `helices/` | Division-free rational Cayley screws, discrete walk $S$-helices, Vernier precision bounds, and five-point rational hollow-shell kurtosis law (`HollowShellReport`). |
| `deploy.py` | Self-contained (`<= 450` lines, stdlib + `numpy` only) `ForwardRuntime` copied to `runtime.py` by `.export_bundle()`. |
| `compat.py` & `__init__.py` | Clean `Observer`-first top-level namespace plus `Witness`, `MultiWitness*`, and `Cuda*` (`device="cuda"` default) compatibility classes. |

---

## 4. Device Resolution Rules (`resolve_backend`)

1. **Explicit GPU (`device="cuda"`, `"cuda:0"`, `torch.device("cuda")`, or `Cuda*` subclass):** Uses `TorchBackend` on CUDA (raises a clear install/availability `RuntimeError` if PyTorch or CUDA is absent).
2. **Automatic (`device="auto"`):** Uses `TorchBackend("cuda")` when `torch.cuda.is_available()`, else falls back cleanly to `NumPyBackend`.
3. **Input-Driven Default (`device=None`):** Inspects input `views` / `Observer` payloads without importing `torch` (`sys.modules.get("torch")`). If any input is a `torch.Tensor` (or `as_tensor=True`), runs on that tensor's `TorchBackend` device; otherwise runs on zero-overhead `NumPyBackend`.
4. **Explicit CPU (`device="cpu"`):** Forces `NumPyBackend` on CPU (even if `Cuda*` was subclassed with a `device="cpu"` override), unless `as_tensor=True` is explicitly requested (which dispatches to `TorchBackend("cpu")` so outputs remain CPU `torch.Tensor`s).

---

## 5. Estimator & Archive Compatibility Matrix

| `.npz` `model_type` (Current & Legacy) | Loaded by Estimator `.load_npz()` | Loaded by `ForwardRuntime.load()` |
| :--- | :--- | :--- |
| `MultiObserverCalculus` / `MultiWitnessCalculus` | `MultiObserverCalculus`, `CudaMultiWitnessCalculus` | Yes (`.infer()`, `.reconstruct()`) |
| `SupervisedMultiObserver` / `SupervisedMultiWitness` | `SupervisedMultiObserver`, `CudaSupervisedMultiWitness` | Yes (`.infer()`, `.predict()`) |
| `ClassificationMultiObserver` / `ClassificationMultiWitness` | `ClassificationMultiObserver`, `CudaClassificationMultiWitness` | Yes (`.infer()`, `.predict_proba()`, `.predict()`) |
| `HarmonicMultiObserverCalculus` / `HarmonicMultiWitnessCalculus` | `HarmonicMultiObserverCalculus`, `CudaHarmonicMultiWitnessCalculus` | Use `HarmonicMultiObserverCalculus.load_npz()` |
| `HarmonicSupervisedMultiObserver` / `HarmonicSupervisedMultiWitness` | `HarmonicSupervisedMultiObserver`, `CudaHarmonicSupervisedMultiWitness` | Use `HarmonicSupervisedMultiObserver.load_npz()` |
| `HarmonicClassificationMultiObserver` / `HarmonicClassificationMultiWitness` | `HarmonicClassificationMultiObserver`, `CudaHarmonicClassificationMultiWitness` | Use `HarmonicClassificationMultiObserver.load_npz()` |
| `MultiObserverStructure` / `MultiWitnessStructure` | `MultiObserverStructure`, `CudaMultiWitnessStructure` | Use `MultiObserverStructure.load_npz()` |
| `MultiObserverDynamics` / `MultiWitnessDynamics` | `MultiObserverDynamics`, `CudaMultiWitnessDynamics` | Use `MultiObserverDynamics.load_npz()` |
