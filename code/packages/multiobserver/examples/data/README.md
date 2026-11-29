# Multi-Observer Example Data

Small derivative tables used by the `multiobserver` Marimo notebook and
domain verifiers (`code/packages/multiobserver/examples/`). Each file condenses a public (or
credentialed-access) benchmark into the `(view_*, y_*, metadata)` layout that
`Observer` / `SupervisedMultiObserver` expect.

| File | Upstream dataset | Status here |
| --- | --- | --- |
| `lam9600_plasma_etch.npz` | Eigenvector Research, *Metal Etch Data for Fault Detection Evaluation* (LAM 9600, 129 wafers) | **git-ignored, fetched on demand** — see below |
| `uci_gasturbine_cbm.npz` | UCI, gas turbine CO/NOx emission (CC BY 4.0) | committed |
| `comma2k19_sf_nav.npz`, `comma2k19_chassis_adas.npz` | comma.ai comma2k19 drives (see upstream terms) | committed |
| `santanna_optical_dwdm.npz` | Sant'Anna et al., optical DWDM link characterisation | committed |
| `mseel_drilling_wells.npz` | MSEEL drilling/well logs | committed |

## LAM 9600 (semiconductor plasma etch)

Not redistributed: the raw recordings come from Texas Instruments under the
SEMATECH J-88 project and are published by Eigenvector Research. Build the
derived table locally:

```bash
python code/packages/multiobserver/examples/data/fetch_lam9600.py
```

The script downloads `MACHINE_Data.mat`, `OES_DATA.mat` and `RFM_DATA.mat` into
`_data_cache/lam9600/` (git-ignored), converts them to
`lam9600_plasma_etch.npz` (122 wafers × 72 machine + 137 OES + 284 RFM channels
plus `y_etch`), and documents every derivation step in its module docstring.

Re-derive and diff against the table on disk at any time:

```bash
python code/packages/multiobserver/examples/data/fetch_lam9600.py --check
python -m pytest code/packages/multiobserver/examples/data/test_fetch_lam9600.py -q
```

The pytest module is the held-out acceptance test: it re-derives the table from
the raw recordings, then runs
`verify_minimal_core_semicon_etch.py` end to end and asserts the reported
*held-out* scores (faults caught on the 19 induced-fault wafers with 0 held-out
normal false alarms, AUROC ≥ 0.99, clear-time MAE ≤ 0.75 s). Both tests skip
cleanly when the raw files or the derived table are absent, so CI stays
network-free.

Offline use: point the script at an existing download with
`--raw-dir /path/to/mat/files`.
