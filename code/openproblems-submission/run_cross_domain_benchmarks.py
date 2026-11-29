#!/usr/bin/env python3
"""Execute cross-domain Minimal-Core & `multiobserver` verification scripts in
`code/packages/multiobserver/examples/` against the cap-free `multiobserver` library.

Automatically discovers cached `.npz` archives under `code/packages/multiobserver/examples/data/`
and `--problems-root`, executes each verification subprocess, and records verified stdout
summaries, parsed metrics, and wall-clock runtimes into `results/cross_domain_benchmarks.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SUBMISSION_ROOT = Path(__file__).resolve().parent
CODE_ROOT = SUBMISSION_ROOT.parent
PACKAGES_ROOT = CODE_ROOT / "packages"
EXAMPLES_DIR = PACKAGES_ROOT / "multiobserver" / "examples"
DEFAULT_PROBLEMS_ROOT = Path("/mnt/Data2/data/research/geomsteer/problems")


def _find_npz(name: str, search_roots: list[Path]) -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / name
        if direct.is_file():
            return direct
        for hit in root.rglob(name):
            if hit.is_file():
                return hit
    return None


def _run_script(name: str, category: str, script: Path, args: list[str], env: dict[str, str], cwd: Path) -> dict[str, Any]:
    cmd = [sys.executable, str(script), *args]
    print(f"\n=== [{category}] {name}: {script.name} {' '.join(args)} ===", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, cwd=str(cwd), capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    out_lines = [ln.rstrip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    for ln in out_lines:
        print(f"  {ln}", flush=True)
    if proc.returncode != 0:
        print(f"  [ERROR exit={proc.returncode}] {proc.stderr[-600:]}", flush=True)
    return {
        "name": name,
        "category": category,
        "script": str(script.relative_to(CODE_ROOT)),
        "args": args,
        "returncode": proc.returncode,
        "status": "passed" if proc.returncode == 0 else "failed",
        "runtime_sec": elapsed,
        "stdout_lines": out_lines,
        "stderr_tail": proc.stderr.strip()[-600:] if proc.returncode != 0 else "",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run cross-domain multiobserver & minimal-core benchmarks.")
    parser.add_argument("--problems-root", type=Path, default=DEFAULT_PROBLEMS_ROOT)
    parser.add_argument(
        "--out",
        type=Path,
        default=SUBMISSION_ROOT / "results" / "cross_domain_benchmarks.json",
    )
    args = parser.parse_args()

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    py_paths = [str(PACKAGES_ROOT / "multiobserver"), str(PACKAGES_ROOT / "observer-lab")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(py_paths)

    search_roots = [
        EXAMPLES_DIR / "data",
        args.problems_root,
    ]

    records: list[dict[str, Any]] = []

    def _flush() -> None:
        payload = {
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_benchmarks": len(records),
            "passed": sum(1 for r in records if r["status"] == "passed"),
            "benchmarks": records,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Domain Verification Scripts (`code/packages/multiobserver/examples/verify_minimal_core_*.py`)
    ex_dir = EXAMPLES_DIR
    for script_p in sorted(ex_dir.glob("verify_minimal_core_*.py")):
        extra_args: list[str] = []
        if script_p.name == "verify_minimal_core_vitaldb.py":
            vdb_npz = _find_npz("vitaldb_arterial.npz", search_roots)
            if vdb_npz is None:
                continue
            extra_args = ["--data", str(vdb_npz)]
        elif script_p.name == "verify_minimal_core_semicon_etch.py":
            lam_npz = _find_npz("lam9600_plasma_etch.npz", search_roots)
            if lam_npz is None:
                continue
            extra_args = ["--data", str(lam_npz)]
        stem_title = script_p.stem.replace("verify_minimal_core_", "").replace("_", " ").title()
        records.append(
            _run_script(
                f"Minimal-Core Domain Verification: {stem_title}",
                "minimal_core_domain",
                script_p,
                extra_args,
                env,
                ex_dir,
            )
        )
        _flush()

    n_pass = sum(1 for r in records if r["status"] == "passed")
    print(f"\nCompleted {n_pass}/{len(records)} cross-domain benchmarks -> {args.out}", flush=True)
    return 0 if n_pass == len(records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
