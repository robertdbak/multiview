#!/usr/bin/env python3
"""Pure-NumPy + stdlib `ast` `unbundle` benchmark: Incremental Provenance & O(1)-KV Pointer Hop.

Measures on real workspace + optional site-packages source files (or `--quick` workspace-only subset):
  1. Full unified `ProvenanceStore.sync_files` across all source files (`0` GPU VRAM),
  2. Warm no-op `sync_files` stat-skip latency,
  3. Live single-file `upsert` latency + cryptographic `Citation` staleness detection (`verify_citation`),
  4. 10-file cross-file `O(1)`-KV `PointerHopEngine` traversal latency & peak KV token reduction.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import site
import sys
import sysconfig
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
PKG_DIR = BENCH_DIR.parent
PACKAGES_DIR = PKG_DIR.parent
for _p in (str(BENCH_DIR), str(PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _adapters import CodebaseProvenanceAdapter  # noqa: E402
from unbundle import HorizonGate, PointerHopEngine, ProvenanceStore  # noqa: E402

_SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".git", ".venv", "build", "dist"}


def _is_clean_source(p: Path, self_path: Path) -> bool:
    if not p.is_file() or p.resolve() == self_path:
        return False
    return not any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in p.parts)


def _collect_files(packages_dir: Path, include_site_packages: bool) -> List[Path]:
    self_path = Path(__file__).resolve()
    files: List[Path] = []
    if packages_dir.exists():
        for ext in ("*.py", "*.rs", "*.ts", "*.js", "*.go", "*.md"):
            for p in packages_dir.rglob(ext):
                if _is_clean_source(p, self_path):
                    files.append(p)
    if include_site_packages:
        candidate_roots = set(site.getsitepackages())
        purelib = sysconfig.get_paths().get("purelib")
        if purelib:
            candidate_roots.add(purelib)
        for root_str in sorted(candidate_roots):
            sp = Path(root_str)
            if sp.is_dir():
                for p in sp.rglob("*.py"):
                    if _is_clean_source(p, self_path):
                        files.append(p)
    return sorted(set(files))


class _DeterministicHopBackend:
    """Zero-GPU call-graph pointer backend for measuring pure `PointerHopEngine` + `ProvenanceStore` overhead."""

    def evaluate_binary_commit(self, prompt: str, choice_a: str, choice_b: str) -> Tuple[np.ndarray, float, float, int]:
        v = np.zeros(4, dtype=np.float32)
        if f"'{choice_a}'" in prompt:
            v[0] = -2.0
            return v, -0.05, -4.0, max(8, len(prompt.split()))
        if f"'{choice_b}'" in prompt:
            v[0] = -2.0
            return v, -4.0, -0.05, max(8, len(prompt.split()))
        v[0] = 2.0
        return v, -0.7, -0.7, max(8, len(prompt.split()))

    def score_pointer_targets(
        self, local_context: str, current_anchor: str, relation_query: str, candidates: Sequence[str]
    ) -> Dict[str, float]:
        return {c: (5.0 if f"{c}(" in local_context else -1.0) for c in candidates}


def main() -> None:
    ap = argparse.ArgumentParser(description="Incremental ProvenanceStore sync & O(1)-KV PointerHop benchmark")
    ap.add_argument("--root", type=Path, default=PACKAGES_DIR, help="Source directory to index")
    ap.add_argument("--quick", action="store_true", help="Index workspace files only (skip site-packages)")
    args = ap.parse_args()

    files = _collect_files(args.root, include_site_packages=not args.quick)
    ad = CodebaseProvenanceAdapter()
    store = ProvenanceStore()

    print(f"=== ProvenanceStore Scale & O(1)-KV Hop Benchmark ({len(files):,} real files) ===", flush=True)
    t0 = time.perf_counter()
    rep = store.sync_files(files, root=None, adapter=ad)
    dt_cold = time.perf_counter() - t0
    est_toks = int(round(store.total_weight * 1.35))
    print(
        f"[1/4] Cold index: {rep.total_sources:,} files -> {rep.total_units:,} AST units "
        f"(~{est_toks / 1e6:.2f}M tokens) in {dt_cold:.2f}s (0 GPU VRAM)",
        flush=True,
    )

    t1 = time.perf_counter()
    rep_warm = store.sync_files(files, root=None, adapter=ad)
    dt_warm_ms = (time.perf_counter() - t1) * 1e3
    print(
        f"[2/4] Warm stat-skip scan ({rep_warm.unchanged:,} unchanged, {rep_warm.updated} updated): {dt_warm_ms:.1f} ms",
        flush=True,
    )

    # Inject a 10-file cross-file chain (split string literal so this script itself doesn't contain it!)
    chain_len = 10
    target_tok = "VERIFIED_" + "CHAIN_END_99"
    for i in range(chain_len):
        sid = f"virtual_chain/hop_{i:02d}.py"
        if i + 1 < chain_len:
            src = f"def HopNode_{i:02d}(x):\n    return HopNode_{i + 1:02d}(x)\n"
        else:
            src = f"def HopNode_{i:02d}(x):\n    return '{target_tok}'\n"
        store.upsert(sid, src, adapter=ad)

    # Time single-file live edit + citation audit
    cite_v1 = store.units_for_anchor("HopNode_05", role="defines")[0].cite()
    t2 = time.perf_counter()
    store.upsert("virtual_chain/hop_05.py", "def HopNode_05(x):\n    # edited\n    return HopNode_06(x)\n", adapter=ad)
    dt_edit_ms = (time.perf_counter() - t2) * 1e3
    assert store.verify_citation(cite_v1).status == "source_modified"
    print(f"[3/4] Live single-file upsert inside {len(store.units):,}-unit store: {dt_edit_ms:.2f} ms", flush=True)

    gate = HorizonGate(
        w_unknown=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        u_explore=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        w_refusal=None,
        resolved_mean=-2.0,
        resolved_std=1.0,
        unknown_mean=2.0,
        unknown_std=1.0,
        tau_unknown=2.0,
    )
    eng = PointerHopEngine(gate=gate, max_hops=14, max_local_units=1)
    t3 = time.perf_counter()
    res = eng.solve(
        _DeterministicHopBackend(),
        store,
        start_anchor="HopNode_00",
        relation_query="final_token",
        choices=(target_tok, "WRONG_TOKEN"),
    )
    dt_hop_ms = (time.perf_counter() - t3) * 1e3
    assert res.answer == target_tok
    assert res.hops_taken == 9
    assert all(store.verify_citation(c).valid for c in res.citations)
    print(
        f"[4/4] 10-file O(1)-KV PointerHop: answer={res.answer} | hops={res.hops_taken} | "
        f"peak_kv={res.peak_kv_tokens} tok ({res.kv_reduction_x:,.0f}x KV cut) | latency={dt_hop_ms:.2f} ms",
        flush=True,
    )


if __name__ == "__main__":
    main()
