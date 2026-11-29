#!/usr/bin/env python3
"""Fetch and rebuild ``lam9600_plasma_etch.npz`` from the upstream raw recordings.

The LAM Research 9600 metal-etcher benchmark is published by Eigenvector Research
as three MATLAB files (129 wafers: 108 normal + 21 induced faults across
experiments 29/31/33). Those files are **not** redistributed here; this script
downloads them into a local cache and derives the compact per-wafer table used
by ``verify_minimal_core_semicon_etch.py`` and the ``multiobserver`` Marimo demo.

    python fetch_lam9600.py            # download (cached) + build the .npz next to this file
    python fetch_lam9600.py --force    # rebuild even if the .npz already exists
    python fetch_lam9600.py --raw-dir ~/lam9600_raw   # use local .mat files, no network
    python fetch_lam9600.py --check    # rebuild and diff against the on-disk .npz

Source
------
Eigenvector Research, *Metal Etch Data for Fault Detection Evaluation*,
https://eigenvector.com/resources/data-sets/metal-etch-data-for-fault-detection-evaluation/
Data collected by Texas Instruments under the SEMATECH J-88 project. Cite:

    B. M. Wise, N. B. Gallagher, S. W. Butler, D. D. White Jr., G. G. Barna,
    "A Comparison of Principal Components Analysis, Multi-way Principal
    Components Analysis, Tri-linear Decomposition and Parallel Factor Analysis
    for Fault Detection in a Semiconductor Etch Process",
    J. Chemometrics 13, 379-396 (1999).

Derivation
----------
Wafers are kept only when present in all three sensor systems and when the main
etch step is not truncated (< 10 samples). Each machine step record is
concatenated with a clock reset, so only the leading run of increasing
timestamps is used.

Machine state (18 non-endpoint engineering variables, step 4 = main etch,
step 5 = over-etch; ``Time``, ``Step Number`` and the endpoint detector
``Endpt A`` are screened out):

    mean and sample std (ddof=1) per variable and step                  -> 72 columns

RFM (radio-frequency monitor, 3 s cadence; steps assigned from the machine
main-etch time window): the 50 magnitude channels get mean/std, the 20 phase
channels are encoded as mean sin/cos of the phase angle in degrees, and two
total-harmonic-distortion ratios are added for stages 1 and 2:

    sqrt(sum_{h>=2} V_h^2) / |V_1|                                      -> 284 columns

OES (optical emission, 43 integrated peaks x 3 fibre positions, stored
position-major in the raw file): main-etch mean of every channel over
``[2, ep)`` where ``ep`` is the endpoint index -- the first sample at which the
mean Al line (394.4 + 395.8 nm, all three positions) drops below 50 % of its
maximum, i.e. the Al layer has cleared. Plus Al/Cl and AlCl/BCl ratios per
position and the Al position asymmetry ``(p1 - p3) / (p1 + p3)``:

    43 * 3 + 3 + 3 + 1 + 1                                              -> 137 columns

Targets (``y_etch``)
--------------------
    clear_time_s      end of the main etch, taken from the machine endpoint
                      detector: the last downward crossing of 90 % of the step 4
                      peak ``Endpt A`` level, linearly interpolated between
                      samples (fallback: last sample of the step)
    endpt_s4_au       mean Endpt A over the trimmed main-etch step
    endpt_plateau_au  mean Endpt A over the clear plateau, i.e. rows with
                      t in [t0 + 10 s, clear_time)
    endpt_slope_au_s  OLS slope of Endpt A vs sample index over that plateau

Requires ``numpy`` and ``scipy`` (``scipy.io.loadmat``).
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
import urllib.request

import numpy as np

BASE_URL = "https://eigenvector.com/data/Etch"
RAW_FILES = ("MACHINE_Data.mat", "OES_DATA.mat", "RFM_DATA.mat")
MAT_KEYS = {
    "MACHINE_Data.mat": "LAMDATA",
    "OES_DATA.mat": "OESDATA",
    "RFM_DATA.mat": "RFMDATA",
}

DEFAULT_OUT = pathlib.Path(__file__).resolve().parent / "lam9600_plasma_etch.npz"
DEFAULT_CACHE = pathlib.Path(__file__).resolve().parents[5] / "_data_cache" / "lam9600"

MACHINE_STEPS = (4, 5)
MACHINE_EXCLUDE = {"Time", "Step Number", "Endpt A"}
PLATEAU_LEAD_S = 10.0
CLEAR_LEVEL_FRAC = 0.90  # Endpt A level (fraction of the step-4 peak) marking the end of the clear plateau
OES_HEAD_ROWS = 2
MIN_STEP4_ROWS = 10
N_PEAKS = 43
PEAK_AL_A, PEAK_AL_B, PEAK_ALCL, PEAK_BCL, PEAK_CL = 14, 15, 1, 3, 33
TARGET_NAMES = ("clear_time_s", "endpt_s4_au", "endpt_plateau_au", "endpt_slope_au_s")


def _log(msg: str) -> None:
    print(f"[fetch_lam9600] {msg}", file=sys.stderr)


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(cache: pathlib.Path, force: bool = False) -> pathlib.Path:
    cache.mkdir(parents=True, exist_ok=True)
    for name in RAW_FILES:
        dst = cache / name
        if force or not dst.is_file() or dst.stat().st_size < 100_000:
            url = f"{BASE_URL}/{name}"
            _log(f"downloading {url}")
            with urllib.request.urlopen(url, timeout=300) as resp, dst.open("wb") as fh:
                fh.write(resp.read())
        if dst.stat().st_size < 100_000:
            raise RuntimeError(f"{dst} looks truncated ({dst.stat().st_size} bytes)")
        _log(f"{name}: {dst.stat().st_size / 1e6:.1f} MB sha256={sha256(dst)[:16]}")
    return cache


def _index(record: np.ndarray) -> dict[str, dict]:
    """Map four-digit wafer id -> {name, array, fault} for one .mat struct."""
    rec = record[0, 0]
    calib_names = [str(x).strip() for x in rec["calib_names"].ravel()]
    test_names = [str(x).strip() for x in rec["test_names"].ravel()]
    fault_names = [str(x).strip() for x in rec["fault_names"].ravel()]
    calib = np.concatenate([rec["calibration"][:, 0], rec["test"][:, 0]])
    wafers = {
        name[1:5]: {"name": name, "array": calib[i], "fault": "normal"}
        for i, name in enumerate(calib_names)
    }
    for j, name in enumerate(test_names):
        wafers[name[1:5]] = {
            "name": name,
            "array": calib[len(calib_names) + j],
            "fault": fault_names[j] if j < len(fault_names) else "unknown",
        }
    return {"wafers": wafers, "record": rec}


def load_raw(raw_dir: pathlib.Path) -> dict[str, dict]:
    try:
        from scipy.io import loadmat
    except ImportError as exc:  # pragma: no cover - environment guard
        raise SystemExit("scipy is required to read the Eigenvector .mat files (pip install scipy)") from exc

    out: dict[str, dict] = {}
    for name in RAW_FILES:
        path = raw_dir / name
        if not path.is_file():
            raise SystemExit(f"missing raw file: {path}")
        out[name] = _index(loadmat(path)[MAT_KEYS[name]])
    return out


def monotonic_prefix(times: np.ndarray) -> np.ndarray:
    keep = [0]
    for i in range(1, len(times)):
        if times[i] > times[i - 1]:
            keep.append(i)
        else:
            break
    return np.asarray(keep, dtype=int)


def oes_endpoint_index(spec: np.ndarray) -> int:
    idx = [
        pos * N_PEAKS + peak
        for peak in (PEAK_AL_A, PEAK_AL_B)
        for pos in range(3)
    ]
    al = spec[:, idx].mean(axis=1)
    threshold = 0.5 * float(np.max(al))
    for j in range(3, len(al)):
        if al[j] < threshold:
            return j
    return len(al) - 1


def column_layout(rfm_vars: list[str]) -> tuple[list[str], list[str], list[str]]:
    mags = sorted(
        name
        for s in ("1", "2", "3", "4", "34")
        for kind in ("V", "I")
        for h in range(1, 6)
        for name in (f"S{s}{kind}{h}",)
        if name in rfm_vars
    )
    phases = sorted(
        name
        for s in ("1", "2", "3", "4", "34")
        for kind in ("P", "PV", "PI")
        for h in range(1, 6)
        for name in (f"S{s}{kind}{h}",)
        if name in rfm_vars
    )
    return mags, phases, ["1", "2"]


def clear_time(times: np.ndarray, endpt: np.ndarray) -> float:
    """End of the clear plateau: last downward crossing of a fixed fraction of the peak.

    ``Endpt A`` is the tool's own endpoint detector. It jumps up when the plasma
    strikes, holds a plateau while the Al layer is being etched, and falls once
    the Al has cleared. The last crossing back down through ``CLEAR_LEVEL_FRAC``
    of the peak is the clear point; it is linearly interpolated so the target is
    continuous rather than quantised to the 1 s sampling grid.
    """
    level = CLEAR_LEVEL_FRAC * float(np.max(endpt))
    crossing = None
    for k in range(len(endpt) - 1):
        if endpt[k] >= level > endpt[k + 1]:
            gap = float(endpt[k] - endpt[k + 1])
            frac = (endpt[k] - level) / gap if gap > 1e-12 else 0.0
            crossing = times[k] + frac * (times[k + 1] - times[k])
    return float(times[-1] if crossing is None else crossing)


def build(raw: dict[str, dict]) -> dict[str, np.ndarray]:
    machine = raw["MACHINE_Data.mat"]
    oes = raw["OES_DATA.mat"]
    rfm = raw["RFM_DATA.mat"]
    m_vars = [str(x).strip() for x in machine["record"]["variables"].ravel()]
    r_vars = [str(x).strip() for x in rfm["record"]["variables"].ravel()]
    waves = np.ravel(oes["record"]["wave_axis"])[:N_PEAKS]

    m_features = sorted({v for v in m_vars if v not in MACHINE_EXCLUDE})
    mags, phases, thd_stages = column_layout(r_vars)

    machine_cols = [
        f"{v}_{stat}_s{step}" for v in m_features for stat in ("mean", "std") for step in MACHINE_STEPS
    ]
    rfm_cols = [
        f"{c}_{stat}_s{step}"
        for c, stats in [(c, ("mean", "std")) for c in mags] + [(c, ("sin", "cos")) for c in phases]
        for stat in stats
        for step in MACHINE_STEPS
    ]
    rfm_cols += [f"S{s}_thd_s{step}" for s in thd_stages for step in MACHINE_STEPS]
    oes_cols = [f"{w:g}nm_pos{p}" for w in waves for p in (1, 2, 3)]
    oes_cols += [f"ratio_Al_Cl_pos{p}" for p in (1, 2, 3)]
    oes_cols += [f"ratio_AlCl_BCl_pos{p}" for p in (1, 2, 3)]
    oes_cols += ["Al_asym_pos1_pos3", "oes_endpoint_idx"]

    shared = set(machine["wafers"]) & set(oes["wafers"]) & set(rfm["wafers"])
    rows = []
    for wid in sorted(shared, key=lambda w: (int(w[2:4]), int(w[:2]))):
        mrec = machine["wafers"][wid]["array"]
        spec = oes["wafers"][wid]["array"]
        rf = rfm["wafers"][wid]["array"]
        if mrec.ndim != 2 or mrec.shape[1] != len(m_vars) or len(rf) < 4:
            continue
        steps = mrec[:, 1]
        trim: dict[int, np.ndarray] = {}
        for step in MACHINE_STEPS:
            sel = np.where(steps == step)[0]
            if len(sel) < MIN_STEP4_ROWS:
                trim = {}
                break
            keep = monotonic_prefix(mrec[sel, 0])
            if len(keep) < MIN_STEP4_ROWS:
                trim = {}
                break
            trim[step] = sel[keep]
        if not trim:
            continue
        rows.append(
            {
                "id": wid,
                "experiment": wid[:2],
                "machine": mrec,
                "trim": trim,
                "spec": spec,
                "rfm": rf,
                "fault": machine["wafers"][wid]["fault"],
            }
        )

    n = len(rows)
    view_machine = np.zeros((n, len(machine_cols)))
    view_rfm = np.zeros((n, len(rfm_cols)))
    view_oes = np.zeros((n, len(oes_cols)))
    y_etch = np.zeros((n, len(TARGET_NAMES)))
    wafer_ids = np.empty(n, dtype="<U4")
    experiments = np.empty(n, dtype="<U2")
    roles = np.empty(n, dtype="<U6")
    fault_names = np.empty(n, dtype="<U8")

    for i, row in enumerate(rows):
        mrec, trim = row["machine"], row["trim"]
        t4 = mrec[trim[4], 0]
        t0 = float(t4[0])

        j = 0
        for var in m_features:
            col = m_vars.index(var)
            stats = {}
            for step in MACHINE_STEPS:
                x = mrec[trim[step], col]
                stats[(step, "mean")] = x.mean()
                stats[(step, "std")] = x.std(ddof=1)
            for stat in ("mean", "std"):
                for step in MACHINE_STEPS:
                    view_machine[i, j] = stats[(step, stat)]
                    j += 1

        rf = row["rfm"]
        t_rf = rf[:, 0]
        in_main = (t_rf >= t4.min()) & (t_rf <= t4.max())
        masks = {4: in_main, 5: ~in_main}
        # Column order is feature-major: mean_s4, mean_s5, std_s4, std_s5 per channel.
        j = 0
        for c in mags:
            col = r_vars.index(c)
            per_step = {step: rf[masks[step], col] for step in MACHINE_STEPS}
            for stat in ("mean", "std"):
                for step in MACHINE_STEPS:
                    x = per_step[step]
                    view_rfm[i, j] = x.mean() if stat == "mean" else x.std(ddof=1)
                    j += 1
        for c in phases:
            col = r_vars.index(c)
            per_step = {step: np.radians(rf[masks[step], col]) for step in MACHINE_STEPS}
            for stat in ("sin", "cos"):
                for step in MACHINE_STEPS:
                    ang = per_step[step]
                    view_rfm[i, j] = np.sin(ang).mean() if stat == "sin" else np.cos(ang).mean()
                    j += 1
        for s in thd_stages:
            cols = [r_vars.index(f"S{s}V{h}") for h in range(1, 6)]
            for step in MACHINE_STEPS:
                v = rf[masks[step]][:, cols]
                thd = np.sqrt((v[:, 1:] ** 2).sum(axis=1)) / np.abs(v[:, 0])
                view_rfm[i, j] = thd.mean()
                j += 1
        assert j == len(rfm_cols), (j, len(rfm_cols))

        # The column layout above is per-stat-then-step, so fill in that order.
        spec = row["spec"]
        ep = oes_endpoint_index(spec)
        window = spec[OES_HEAD_ROWS : ep - 1].mean(axis=0)
        for peak in range(N_PEAKS):
            for pos in range(3):
                view_oes[i, peak * 3 + pos] = window[pos * N_PEAKS + peak]
        base = N_PEAKS * 3

        def chan(peak: int, pos: int) -> float:
            return window[pos * N_PEAKS + peak]

        for pos in range(3):
            view_oes[i, base + pos] = chan(PEAK_AL_B, pos) / chan(PEAK_CL, pos)
            view_oes[i, base + 3 + pos] = chan(PEAK_ALCL, pos) / chan(PEAK_BCL, pos)
        al1, al3 = chan(PEAK_AL_B, 0), chan(PEAK_AL_B, 2)
        view_oes[i, base + 6] = (al1 - al3) / (al1 + al3)
        view_oes[i, base + 7] = float(ep)

        clear = clear_time(t4, mrec[trim[4], m_vars.index("Endpt A")])
        endpt = mrec[trim[4], m_vars.index("Endpt A")]
        plateau_mask = (t4 >= t0 + PLATEAU_LEAD_S) & (t4 < clear)
        if plateau_mask.sum() >= 3:
            plateau = endpt[plateau_mask]
            slope = float(np.polyfit(np.flatnonzero(plateau_mask), plateau, 1)[0])
            plateau_au = float(plateau.mean())
        else:
            plateau_au, slope = float(endpt.mean()), 0.0
        y_etch[i] = [clear, endpt.mean(), plateau_au, slope]

        wafer_ids[i] = row["id"]
        experiments[i] = row["experiment"]
        fault = row["fault"] or "normal"
        fault_names[i] = fault[:8]
        roles[i] = "fault" if fault != "normal" else ("phase2" if row["experiment"] == "33" else "phase1")

    return {
        "view_machine": view_machine,
        "view_oes": view_oes,
        "view_rfm": view_rfm,
        "machine_cols": np.asarray(machine_cols),
        "oes_cols": np.asarray(oes_cols),
        "rfm_cols": np.asarray(rfm_cols),
        "y_etch": y_etch,
        "target_names": np.asarray(TARGET_NAMES),
        "wafer_ids": wafer_ids,
        "experiments": experiments,
        "roles": roles,
        "fault_names": fault_names,
        "is_fault": roles == "fault",
    }


def compare(rebuilt: dict[str, np.ndarray], reference: pathlib.Path) -> bool:
    ok = True
    with np.load(reference, allow_pickle=False) as ref:
        for key in ("view_machine", "view_oes", "view_rfm", "y_etch"):
            a = np.asarray(ref[key], dtype=np.float64)
            b = np.asarray(rebuilt[key], dtype=np.float64)
            if a.shape != b.shape:
                print(f"  {key:<13} shape {a.shape} vs {b.shape}   MISMATCH")
                ok = False
                continue
            diff = np.abs(a - b)
            flag = ""
            if key.startswith("view_") and diff.max() > 1e-8:
                flag = "   MISMATCH"
                ok = False
            print(f"  {key:<13} max|d|={diff.max():.3e}  mean|d|={diff.mean():.3e}{flag}")
        same_ids = list(ref["wafer_ids"]) == list(rebuilt["wafer_ids"])
        print(f"  wafer_ids     {'identical' if same_ids else 'DIFFERENT'}")
        ok = ok and same_ids
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Fetch the Eigenvector LAM 9600 raw files and rebuild lam9600_plasma_etch.npz",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--cache-dir", type=pathlib.Path, default=DEFAULT_CACHE)
    ap.add_argument("--raw-dir", type=pathlib.Path, default=None, help="use existing .mat files, skip download")
    ap.add_argument("--force", action="store_true", help="rebuild even if --out already exists")
    ap.add_argument("--check", action="store_true", help="rebuild and diff against an existing --out")
    args = ap.parse_args()

    if args.out.is_file() and not (args.force or args.check):
        _log(f"{args.out} exists; pass --force to rebuild")
        return 0

    raw_dir = args.raw_dir if args.raw_dir is not None else download(args.cache_dir, force=args.force)
    data = build(load_raw(raw_dir))
    _log(
        f"{data['view_machine'].shape[0]} wafers x ("
        f"{data['view_machine'].shape[1]} machine + {data['view_oes'].shape[1]} OES + "
        f"{data['view_rfm'].shape[1]} RFM) = {int(data['is_fault'].sum())} faults"
    )

    if args.check:
        if not args.out.is_file():
            _log(f"--check needs an existing {args.out}")
            return 2
        print(f"diff vs {args.out}:")
        ok = compare(data, args.out)
        print("result:", "identical" if ok else "differences (see above)")
        return 0 if ok else 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    _log(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
