"""Held-out acceptance tests for the LAM 9600 fetch/rebuild pipeline.

The LAM 9600 raw recordings are not redistributed with this repository. These
tests run whenever the derived table (and, for the rebuild test, the raw
downloads) are present, and they are skipped otherwise so the suite stays
network-free by default.

    # one-off: fetch raw + build the table
    python code/packages/multiobserver/examples/data/fetch_lam9600.py

    # run these tests
    python -m pytest code/packages/multiobserver/examples/data/test_fetch_lam9600.py -q
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import numpy as np
import pytest

DATA_DIR = pathlib.Path(__file__).resolve().parent
NPZ = DATA_DIR / "lam9600_plasma_etch.npz"
RAW_DIR = DATA_DIR.parents[4] / "_data_cache" / "lam9600"
VERIFY = DATA_DIR.parent / "verify_minimal_core_semicon_etch.py"

requires_npz = pytest.mark.skipif(not NPZ.is_file(), reason=f"{NPZ.name} not built; run fetch_lam9600.py")
requires_raw = pytest.mark.skipif(
    not (RAW_DIR / "MACHINE_Data.mat").is_file(), reason="raw Eigenvector .mat files not cached"
)


def _load() -> dict[str, np.ndarray]:
    with np.load(NPZ, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


@requires_npz
def test_structure_and_roles() -> None:
    d = _load()
    assert d["view_machine"].shape == (122, 72)
    assert d["view_oes"].shape == (122, 137)
    assert d["view_rfm"].shape == (122, 284)
    assert d["y_etch"].shape == (122, 4)
    for key in ("view_machine", "view_oes", "view_rfm", "y_etch"):
        assert np.isfinite(d[key]).all(), f"{key} contains non-finite values"

    roles = [str(x) for x in d["roles"]]
    assert roles.count("phase1") == 68  # normals of experiments 29 and 31
    assert roles.count("phase2") == 35  # normals of experiment 33
    assert roles.count("fault") == 19
    assert int(np.asarray(d["is_fault"]).sum()) == 19

    ids = [str(x) for x in d["wafer_ids"]]
    assert ids == sorted(ids, key=lambda w: (int(w[2:4]), int(w[:2])))
    assert len(set(ids)) == len(ids)


@requires_npz
@requires_raw
def test_rebuild_matches_shipped_table() -> None:
    """A full rebuild from the raw recordings must agree with the shipped table."""
    sys.path.insert(0, str(DATA_DIR))
    import fetch_lam9600 as fetch  # noqa: PLC0415

    rebuilt = fetch.build(fetch.load_raw(RAW_DIR))
    ref = _load()
    assert [str(x) for x in rebuilt["wafer_ids"]] == [str(x) for x in ref["wafer_ids"]]
    for key in ("view_machine", "view_oes", "view_rfm"):
        np.testing.assert_allclose(rebuilt[key], ref[key], atol=1e-9, rtol=0, err_msg=key)


@requires_npz
def test_heldout_fault_detection_and_endpoint_metrology() -> None:
    """End-to-end run: faults and clear time are scored on held-out wafers only."""
    out = subprocess.run(
        [sys.executable, str(VERIFY), "--data", str(NPZ)],
        capture_output=True,
        text=True,
        timeout=900,
        check=True,
    ).stdout

    fault_line = next(line for line in out.splitlines() if "Real 19 LAM-9600 Faults" in line)
    assert "Held-out Normal FA=0/26" in fault_line
    auroc = float(fault_line.split("AUROC=")[1].split()[0])
    assert auroc >= 0.99, fault_line
    caught = int(fault_line.split("Caught=")[1].split("/")[0])
    assert caught >= 18, fault_line

    metrology = next(line for line in out.splitlines() if "Ours: Full 3-Physics Fab Suite" in line)
    mae = float(metrology.split("MAE=")[1].split()[0].rstrip("s"))
    assert mae <= 0.75, metrology
