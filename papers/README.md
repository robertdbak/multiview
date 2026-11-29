# Algebra for Imperfect Views — Papers & Lean 4 Formalisation

Self-contained `.pdf` editions, `.typ` sources, zero-dependency Lean 4 Core proofs (`lean/`), and applied companion papers (`extras/`).

## 1. Core Papers

- **`minimal_core_essay.pdf`** (`minimal_core_essay.typ`) — **Accessible Essay + Self-Contained Algebraic Core:** Explains in plain language how three imperfect views with pairwise orthogonal private errors calibrate each other without an external reference standard — isolating each other's common parts, translating view-to-view, self-denoising solo readings, and fusing precisions — followed by the complete ordered-field algebra (§§1–4), four hard limits, and Lean 4 formalisation (`lean/MinimalCore.lean`).
- **`minimal_core.pdf`** (`minimal_core.typ` + `minimal_core_shared.typ` + `lean/MinimalCore.lean`) — **Self-Contained Algebraic Core:** Minimal two-part additive model ($h_m = A_m s + \varepsilon_m$) over any ordered field $\mathbb{F}$ ($\mathbb{Q}$, $\mathbb{R}$), Three-Cornered Hat identifiability across baseline $\Sigma_{cb}$, rational aligned corrective glasses (zero square roots), precision fusion and $\Delta^2$ regime–conflict decomposition, solo deployment, target readout, the Four Hard Limits, zero-dependency Lean 4 Core formalisation (`0 sorry`, `0` custom axioms), and the continuum harmonic/manifold extension appendix.

## 2. Applied Companion Papers (`extras/`)

- **`extras/usability_guide.pdf`** (`extras/usability_guide.typ` + `extras/usability_figures/`) — *Using Imperfect Views in Practice*: Plain-language guide across hospital monitors (`VitalDB`), soil spectroscopy (`OSSL/NeoSpectra`), chemical gas sensing (`AirQualityUCI`), and open language models. Every example links to runnable code under `../code/` (repo-root paths: `code/packages/multiobserver/examples/`, `code/packages/observer-lab/`, `code/packages/llm-cartography/`, `code/packages/observer-llm/`) and to the public datasets it uses; the scripts take a `--data` path and do **not** auto-download — fetch the datasets from the linked sources first.
- **`extras/alignment_cartography.pdf`** (`extras/alignment_cartography.typ` + `extras/alignment_figures/` + `../code/packages/llm-cartography`) — *Closing the Output-Masking Loophole in Language Model Alignment*: Category-blind all-layer multi-view tomograms (`0` safety labels in lens), single-pass full-word (`1 .. W`) causal state streams catching masked mid-thought hijacks, and `ManifoldGuard` verification of 2D rational Cayley steering vs. off-shell linear addition.

## 3. Building PDFs & Checking Lean 4 Proofs

Compile every document (incremental via `typst --deps`):

```bash
./build.sh                        # build core + extras (incremental)
./build.sh --force                # rebuild everything
./build.sh --only minimal_core    # build only minimal_core & minimal_core_essay
./build.sh --only extras          # build only companion papers in extras/
./build.sh --list                 # list all detected Typst entry points
./watch.sh                        # auto-rebuild on file save
```

Or compile documents directly:

```bash
typst compile minimal_core.typ minimal_core.pdf
typst compile minimal_core_essay.typ minimal_core_essay.pdf
typst compile --root . extras/usability_guide.typ extras/usability_guide.pdf
typst compile --root . extras/alignment_cartography.typ extras/alignment_cartography.pdf
```

Verify the zero-dependency Lean 4 Core formalisation (`leanprover/lean4:v4.36.0`, `Init` only, `0 sorry`, `0` custom axioms):

```bash
lean lean/MinimalCore.lean
```

## 4. License

- **Papers, essays, and figures (`*.typ`, `*.pdf`, `*.svg`, `extras/*_figures/`):** [CC BY 4.0](LICENSE) © 2026 Robert Bąk.
- **Lean 4 formalisations (`lean/`) and build scripts (`build.sh`, `watch.sh`):** [Apache-2.0](../LICENSE) © 2026 Robert Bąk (see root [`NOTICE`](../NOTICE)).
