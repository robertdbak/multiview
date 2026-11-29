# Third-Party Notices

Code, scripts, and Lean 4 formalisations in this repository are released under
the Apache License, Version 2.0 (see `LICENSE` and `NOTICE`), and the papers,
essays, reports, and figures are released under CC BY 4.0 (see `papers/LICENSE`).
This repository also redistributes or bundles third-party components that carry
their own licenses. Those licenses apply to those components, not to the
original work in this repository.

## Bundled build artifacts

The following files are pre-built bundles checked into the repository. They
embed third-party code, so the upstream license texts must be retained when
redistributing this repository (in particular the Apache-2.0 components, which
require their notices to be preserved).

| Path | Contents | Upstream licenses |
| --- | --- | --- |
| `code/packages/observer-lab/observer_lab/ui_dist/assets/*.js` | Vue 3, naive-ui, ECharts, typst.ts | MIT (Vue, naive-ui), Apache-2.0 (ECharts, typst.ts) |
| `code/packages/observer-lab/observer_lab/ui_dist/assets/typst_ts_web_compiler_bg-*.wasm` | Typst compiler compiled to WebAssembly via typst.ts | Apache-2.0 |
| `code/packages/observer-lab/observer_lab/ui_dist/assets/typst_ts_renderer_bg-*.wasm` | Typst renderer (WebAssembly) via typst.ts | Apache-2.0 |
| `code/packages/llm-cartography/llm_cartography/ui/assets/*.js` | Front-end bundle | MIT / Apache-2.0 (as above) |
| `code/packages/observer-llm/observer_llm/ui_dist/assets/*.js` | Front-end bundle | MIT / Apache-2.0 (as above) |

Pinned versions of the Apache-2.0 components as bundled at the time of writing:

- ECharts 5.6.0 — Apache-2.0 — <https://github.com/apache/echarts>
- typst.ts 0.5.5-rc7, typst-ts-renderer 0.5.5-rc7, typst-ts-web-compiler 0.5.5-rc7
  — Apache-2.0 — <https://github.com/Myriad-Dreamin/typst.ts>
- Typst (compiler/renderer) — Apache-2.0 — <https://github.com/typst/typst>

MIT-licensed components in the same bundles: Vue 3.5.x, naive-ui 2.45.x,
Vite 6.x, TypeScript — full texts are available from their upstream
repositories and are reproduced in `node_modules` during a build.

## Build-time dependencies

Python and JavaScript dependencies are declared in `pyproject.toml` /
`uv.lock` and `package.json` / `pnpm-lock.yaml`. They are not vendored here
apart from the bundles listed above; consult each package for its license.

## Data and benchmarks

Some examples and benchmarks use public or restricted-access datasets. Those
datasets remain under their own terms and are **not** relicensed by this
repository.

- **Titanic** passenger data — public domain / Kaggle competition terms.
- **UCI gas turbine CO/NOx emission** — CC BY 4.0 (UCI Machine Learning Repository).
- **lam9600_plasma_etch** — `code/packages/multiobserver/examples/data/lam9600_plasma_etch.npz`
  is **not** redistributed here and is git-ignored. It is a derived per-wafer
  feature table (122 wafers × 72 machine + 137 OES + 284 RFM channels) built
  from the Eigenvector Research *Metal Etch Data for Fault Detection Evaluation*
  recording, which is downloaded at build time by
  `code/packages/multiobserver/examples/data/fetch_lam9600.py`
  (source: <https://eigenvector.com/resources/data-sets/metal-etch-data-for-fault-detection-evaluation/>).
  The raw recordings come from Texas Instruments / SEMATECH J-88 and remain
  under Eigenvector's terms; cite Wise, Gallagher, Butler, White & Barna,
  *J. Chemometrics* 13, 379–396 (1999). The script's docstring documents every
  derivation step, and `--check` (plus `test_fetch_lam9600.py`) re-derives the
  table and verifies it against the on-disk copy.
- **VitalDB** — PhysioNet credentialed-access database (data use agreement,
  CITI training required). No VitalDB records are redistributed in this
  repository: only the verification script
  (`code/packages/multiobserver/examples/verify_minimal_core_vitaldb.py`) and
  aggregate figures derived under the DUA are included. Users must obtain their
  own credentialed access to reproduce those results.
- **OpenProblems.bio** datasets — used through the OpenProblems framework
  (MIT); each task's underlying dataset keeps its own license.
