# `multiobserver` — Unified CPU & CUDA Multi-Observer Algebra

`multiobserver` unifies closed-form Multi-Observer Data-Analysis Calculus, Bayesian Errors-in-Variables (EIV) readouts, H4 Gaussian characteristic-function harmonic lifting, structural/causal discovery, state-space dynamics, Minimal Core Three-Cornered Hat, and Algebraic Helices into **one single-source package**:

- **Zero-dependency scientific core (`numpy>=1.24` only):** Never imports `scipy`, `scikit-learn`, or `torch` on CPU.
- **Lazy GPU acceleration (`pip install "multiobserver[cuda]"`):** Every estimator writes its linear algebra once against `ArrayBackend` (`NumPyBackend` on CPU, `TorchBackend` inside `torch.inference_mode()` on `torch.cuda`). Passing `device="cuda"`, `device="auto"`, or live `torch.Tensor` inputs dispatches directly to cuBLAS/cuSOLVER with `as_tensor=True` zero-copy outputs.
- **Cross-device & legacy `.npz` archive parity:** Fit on CUDA, `.save_npz("model.npz")`, and deploy on CPU (or copy `deploy.py` via `.export_bundle()` for standalone stdlib+NumPy edge inference via `ForwardRuntime`). Loads legacy `MultiWitness*` archives seamlessly.

> **Finite-Observer Contract:** By default (`nan_policy="raise"`), all observers must be strictly finite (`NaN` and `+/-inf` raise `ValueError`). Missing entire sensors at deployment is handled naturally by passing the observed subset `{"obs_a": X_a}`; channel-level missing-at-random entries are supported via `nan_policy="marginalize"` (Rubin zero-precision marginalization).

---

## Installation & Tests

```bash
pip install -e ".[dev]"          # Pure-NumPy CPU install + pytest
pip install -e ".[cuda,dev]"     # Optional PyTorch CUDA acceleration
just test                        # Full CPU + CUDA test suite
just test-cpu                    # Simulate CPU-only machine (CUDA_VISIBLE_DEVICES="")
```

---

## Quickstart (CPU NumPy, GPU `torch.Tensor`, & Standalone Edge Runtime)

```python
import numpy as np
from multiobserver import (
    DEG,
    ForwardRuntime,
    MultiObserverCalculus,
    Observer,
    SupervisedMultiObserver,
    audit_observers,
    split_groups,
)

# 1. Leak-free group split (keeps entity/patient/hospital/run IDs disjoint)
tr, te = split_groups(group_ids, test_frac=0.2, seed=0)

# Pass 100% raw sensor / embedding arrays directly (zero pre-PCA or sink projection:
# cross-observer calibration isolates private noise and norm sinks into Psi_m automatically)
views_tr = {
    "imu":     Observer(X_imu[tr], "m/s^2"),
    "compass": Observer(X_hdg[tr], DEG),          # S^1 periodic channel -> exact (cos, sin)
    "lidar":   Observer(X_lid[tr], "m"),
}

# 2. Epistemic Audit (Wachter Jacobi-ensemble edge: checks M_eff >= 3 & flags coupled clones)
report = audit_observers(views_tr, groups=group_ids[tr])
print(report.summary())

# 3. CPU Fit & Subset Inference (works identically with device="cuda" or GPU torch.Tensors!)
reg = SupervisedMultiObserver(k=None, joint=False, student_t_df=4.0).fit(
    views_tr, Observer(y[tr], "m/s"), groups=group_ids[tr]
)
pred = reg.predict({"imu": Observer(X_imu[te], "m/s^2")}, ungrouped=True)  # deploy on 1 observer!

# 4. GPU Zero-Copy Execution (when PyTorch + CUDA are installed)
# reg_gpu = SupervisedMultiObserver(k=4, device="cuda").fit(gpu_views_tr, y_gpu, units=..., y_units="m/s")
# pred_gpu = reg_gpu.predict({"imu": gpu_views_te["imu"]}, as_tensor=True)  # stays on CUDA!

# 5. Zero-Dependency Edge Bundle (copies standalone stdlib+numpy deploy.py -> runtime.py)
model_npz, _ = reg.export_bundle("edge_bundle/")
rt = ForwardRuntime.load(model_npz)
edge_out = rt.predict({"imu": X_imu[te]}, ungrouped=True)
assert np.allclose(edge_out["mean"], pred.mean)
```

---

## Estimator Decision Matrix

| Entry Point | Problem Class | Key Capabilities & Outputs |
| :--- | :--- | :--- |
| `audit_observers(views, ...)` | **Step 1 Epistemic Audit** (run first) | Wachter Jacobi edge + union-find echo-chamber detection (`AuditReport.m_eff >= 3`). |
| `MinimalCoreAlgebra` / `fit_minimal_core` | **Same-observable $M \ge 3$ sensor calibration** (`minimal_core.pdf`) | Exact closed-form full-covariance Matrix Three-Cornered Hat without diagonal $\Psi_m$ assumptions. |
| `MultiObserverCalculus` (`MultiObserverAlgebra`) | **Unsupervised latent manifold & cross-observer translation** | EM-MPCCA, two-level Laird-Ware `groups=`, Student-$t_\nu$ IRLS, MAR `nan_policy="marginalize"`, `max_dim="auto"` canonical compression, `.infer()`, `.infer_aligned()` (Fisher-metric + Product-of-Experts `Sigma_PoE` Bures-Wasserstein group covariance alignment), `.reconstruct()`, `.shared_basis()`, `.steer()`. |
| `SupervisedMultiObserver` | **Continuous target $y$ (`Linear`, `Log1p`, or `Periodic`)** | Exact Bayesian EIV linear readout accounting for posterior $\mathbb{E}[\text{Cov}(s \mid x_{\mathcal{O}})]$ + OOD uncertainty inflation (`PredictionResult`). |
| `ClassificationMultiObserver` | **Binary / multi-class target** $y$ | Closed-form Gaussian-convolution EIV classifier ($O(NKC)$ simultaneous diagonalization); missing views & OOD inputs relax smoothly toward priors (`ClassificationResult`). |
| `HarmonicMultiObserverCalculus` / `HarmonicSupervisedMultiObserver` / `HarmonicClassificationMultiObserver` | **Nonlinear / oscillatory readouts & classification (Algebraic H4)** | Exact Gaussian characteristic-function moment lifting $\mathbb{E}[e^{i\omega^\top s} \mid x_{\mathcal{O}}]$ + Stein canonical frame + Empirical-Bayes MacKay evidence & calibrated softmax. |
| `MultiObserverStructure` | **Graphical / causal discovery & `do()` interventions** | Cross-observer EIV clean covariance + Conservative PC-Stable (Isserlis-Schur Fréchet variance) + Cochran invariance / LiNGAM orientation + Pearl `do()` (`InterventionResult`). |
| `MultiObserverDynamics` | **Time-series smoothing, ODE discovery & forecasting** | Student-$t_\nu$ PoE Information Kalman/RTS smoother + Weak-Form Simpson SINDy (Schwarz BIC) + RK4 rollout with `ManifoldGuard` (`SmoothResult`, `ForecastResult`). |
| `helices` (`generate_screw`, `hollow_shell_test`, ...) | **Algebraic $SO(d)$ helices & shell diagnostics** (`minimal_core.pdf`, Appendix B) | Division-free rational Cayley screws, discrete walk $S$-helices, Vernier bounds, and five-point rational hollow-shell kurtosis test (`HollowShellReport`). |
| `ForwardRuntime` (`multiobserver.deploy`) | **Embedded / edge forward inference** | Single `<= 450`-line file importing ONLY stdlib + `numpy`; runs `.infer()`, `.reconstruct()`, `.predict()`, and `.predict_proba()` from `.npz` archives. |

---

## Architecture Overview

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full subsystem breakdown, `ArrayBackend` invariants, serialization schema, and numerical contracts.

```mermaid
flowchart TD
    U["units & prep<br/>Observer, Linear, Log1p, Periodic (RAD/DEG/TURN)<br/>scale_policy &amp; O(nnz) exposure ingest, SinkScrubber, ManifoldGuard"]
    subgraph Est["Unified Multi-Observer Estimators (Single-Source Math)"]
        C["core: audit_observers & MultiObserverCalculus"]
        R["readouts: SupervisedMultiObserver & ClassificationMultiObserver"]
        H["harmonic: HarmonicMultiObserverCalculus, HarmonicSupervisedMultiObserver & HarmonicClassificationMultiObserver"]
        S["structure: MultiObserverStructure (PC-Stable + Pearl do)"]
        D["dynamics: MultiObserverDynamics (RTS Kalman + Weak-SINDy)"]
        M["minimal & helices: MinimalCoreAlgebra & Cayley Screws"]
        C --> R & H & S & D
    end
    U --> C & M
    Est --> B["backend: resolve_backend(device, dtype, inputs)"]
    B --> NP["NumPyBackend (CPU default, zero torch import)"]
    B --> TC["TorchBackend (CUDA / torch.inference_mode, cuBLAS + cuSOLVER)"]
    C & R --> Z[".save_npz() / .export_bundle()"]
    Z --> FR["deploy.ForwardRuntime (stdlib + numpy only)"]
```

---

## Migration from `multiwitness`, `multiwitness-harmonic`, & `multiwitness-cuda`

`multiobserver` exports **100% drop-in compatibility aliases** in `multiobserver` (and `multiobserver.compat`), so existing scripts run unchanged while new code adopts the `Observer`-first API:

| Legacy Symbol (`multiwitness*`) | Idiomatic `multiobserver` Equivalent | Drop-In Alias in `multiobserver` |
| :--- | :--- | :--- |
| `Witness(X, "V")` | `Observer(X, "V")` | `Witness` (`= Observer`) |
| `audit_witnesses(views, ...)` | `audit_observers(views, ...)` | `audit_witnesses` |
| `scrub_witness_sinks(tr, te)` | `scrub_observer_sinks(tr, te)` | `scrub_witness_sinks` |
| `MultiWitnessCalculus` / `MultiWitnessAlgebra` | `MultiObserverCalculus` / `MultiObserverAlgebra` | `MultiWitnessCalculus`, `MultiWitnessAlgebra` |
| `SupervisedMultiWitness` | `SupervisedMultiObserver` | `SupervisedMultiWitness` |
| `ClassificationMultiWitness` | `ClassificationMultiObserver` | `ClassificationMultiWitness` |
| `HarmonicMultiWitnessCalculus` / `...Algebra` | `HarmonicMultiObserverCalculus` / `...Algebra` | `HarmonicMultiWitnessCalculus`, `...Algebra` |
| `HarmonicSupervisedMultiWitness` | `HarmonicSupervisedMultiObserver` | `HarmonicSupervisedMultiWitness` |
| `HarmonicClassificationMultiWitness` | `HarmonicClassificationMultiObserver` | `HarmonicClassificationMultiWitness` |
| `MultiWitnessStructure` | `MultiObserverStructure` | `MultiWitnessStructure` |
| `MultiWitnessDynamics` | `MultiObserverDynamics` | `MultiWitnessDynamics` |
| `multiwitness_cuda.Cuda*` / `device="cuda"` | Pass `device="cuda"` (or GPU `torch.Tensor`s) to any `MultiObserver*` class | `CudaMultiWitnessCalculus`, `CudaSupervisedMultiWitness`, `CudaClassificationMultiWitness`, `CudaHarmonic*`, `CudaMultiWitnessStructure`, `CudaMultiWitnessDynamics`, `CudaSinkScrubber`, `CudaManifoldGuard` |
| `.witness_names_`, `.witness_weights`, `.witness_mean` | `.observer_names_`, `.observer_weights`, `.observer_mean` | Preserved as properties on estimators, results, & `ForwardRuntime` |
