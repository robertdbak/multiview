# Seeing Through Imperfect Lenses — High-School Visual Companion

A self-contained, zero-prerequisite interactive visual companion to **"Algebra for Imperfect Views"** (`../papers/minimal_core_essay.pdf` & `../papers/minimal_core.pdf`).

## Open Directly in Any Browser (100% Offline)

No server, npm install, or internet connection is required — open `index.html` directly:

```text
file:///home/robert/final/visualizations/index.html
```

## Five-Step Visual Journey

1. **Step 1 — Warped Glasses + Private Glitches (`h = A·s + ε`):** A hidden 2D triangle `(3, 1)`, `(-3, 1)`, `(0, -2)` (visited twice = 6 snapshots) is viewed by **3 observers** through `{−1, 0, 1}` $2 \times 2$ lenses plus private shifts and glitches, with interactive **Falk Row × Column** and **2D Geometry** visualisers.
2. **Step 2 — Subtracting Averages (`μ`):** Shows how 1 observer alone centers their cloud to `(0, 0)`.
3. **Step 3 — Flip (`ᵀ`) & Multiply (`×`):** Interactive $3 \times 3$ grid of $2 \times 2$ covariance blocks showing why diagonal blocks (`i = i`) square glitches while off-diagonal blocks (`i ≠ j`) cancel them to **exact `0`**.
4. **Step 4 — The $4 \times 4$ Two-Observer Seesaw & Three-Cornered Hat (`P_a = Σ_ab Σ_cb⁻¹ Σ_ca`):** Live $\alpha$-slider showing Alice & Bob's frozen $4 \times 4$ covariance matrix alongside the $2 \times 2$ inverse recipe and two-step Falk recovery of integer `P_1` and `Ψ_1`.
5. **Step 5 — Getting Closer to `"Reality"` (Corrective Glasses & Multi-Sensor Precision Fusion):** Applies the same 2×2 matrix operations to example 2D sensor scenarios (**🚁 Drone Flight Cameras**, **🌡️ Greenhouse Climate Sensors**, **📱 Athlete Phone Accelerometers**, and **🎯 Exact 12-Point Benchmark**), stepping visually and quantitatively (`Raw` $\to$ `Corrective Glasses` $\to$ `Solo Denoised` $\to$ `Precision-Fused`) with 2D uncertainty ellipses, sensor subset toggles, and an interactive explanation of why `"reality"` is recovered up to a shared coordinate frame until anchored.

## Run Automated Tests

```bash
node --test test/companion.test.mjs
```
