#!/usr/bin/env python3
"""Zero-GPU `unbundle` recollection benchmark: Natural-Language Docstrings & Cross-File 2-Hop Call Chains.

Evaluates retrieval recollection across a unified multi-file `ProvenanceStore`:
  - Suite A: Identifier-redacted natural-language docstring queries (`Recall@1`, `Recall@3`, `Recall@6`, `MRR`).
  - Suite B: Zero-hint cross-file 2-hop `(Caller in File A -> Unmentioned Callee in File B)` recall comparing
             Plain `BM25@6` vs. directed `ref -> def` `ProvenanceStore.retrieve_bridge_expansion@6`.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import site
import sys
import sysconfig
import time
from typing import Any, Dict, List, Set, Tuple

BENCH_DIR = Path(__file__).resolve().parent
PKG_DIR = BENCH_DIR.parent
PACKAGES_DIR = PKG_DIR.parent
for _p in (str(BENCH_DIR), str(PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _adapters import CodebaseProvenanceAdapter  # noqa: E402
from unbundle import ProvenanceStore  # noqa: E402

_SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".git", ".venv", "build", "dist"}


def _collect_files(packages_dir: Path, include_site_packages: bool) -> List[Path]:
    self_path = Path(__file__).resolve()
    files: List[Path] = []
    if packages_dir.exists():
        for p in packages_dir.rglob("*.py"):
            if (
                p.is_file()
                and p.resolve() != self_path
                and not any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in p.parts)
            ):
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
                    if p.is_file() and not any(part in _SKIP_DIRS for part in p.parts):
                        files.append(p)
    return sorted(set(files))


def _build_suite_a(store: ProvenanceStore, max_items: int = 80) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for uid, u in store.units.items():
        if not u.defines or not u.source_id.endswith(".py"):
            continue
        sym = u.defines[0]
        if sym.startswith("_") or len(sym) < 5 or sym.lower() in seen:
            continue
        try:
            tree = ast.parse(u.text)
            if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            doc = ast.get_docstring(tree.body[0])
        except SyntaxError:
            continue
        if not doc:
            continue
        first_line = " ".join(doc.strip().splitlines()[0].split())
        if len(first_line) < 40 or len(first_line) > 180:
            continue
        # Strip identifier name from query (0 lexical leakage of symbol name!)
        q = re.sub(re.escape(sym), "this function", first_line, flags=re.IGNORECASE)
        if len(q.split()) < 7:
            continue
        seen.add(sym.lower())
        items.append({"uid": uid, "sym": sym, "query": q})
        if len(items) >= max_items:
            break
    return items


def _build_suite_b(store: ProvenanceStore, max_items: int = 60) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    seen_pairs: Set[Tuple[int, int]] = set()
    for uid_a, ua in store.units.items():
        if not ua.defines or not ua.references:
            continue
        caller = ua.defines[0]
        if caller.startswith("_") or len(caller) < 5:
            continue
        if len(store.defined_postings.get(caller.lower(), ())) != 1:
            continue
        for ref in ua.references:
            rl = ref.lower()
            if rl == caller.lower() or len(ref) < 6 or ref.startswith("_"):
                continue
            def_uids = store.defined_postings.get(rl, ())
            if len(def_uids) != 1:
                continue
            uid_b = next(iter(def_uids))
            ub = store.units.get(uid_b)
            if ub is None or ub.source_id == ua.source_id:
                continue
            if (uid_a, uid_b) in seen_pairs:
                continue
            seen_pairs.add((uid_a, uid_b))
            items.append(
                {
                    "uid_a": uid_a,
                    "uid_b": uid_b,
                    "caller": caller,
                    "callee": ref,
                    "query": f"What implementation details are invoked inside `{caller}`?",
                }
            )
            break
        if len(items) >= max_items:
            break
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-GPU AST recollection & cross-file 2-hop benchmark")
    ap.add_argument("--root", type=Path, default=PACKAGES_DIR, help="Source directory to index")
    ap.add_argument("--quick", action="store_true", help="Evaluate on workspace files only (skip site-packages)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ad = CodebaseProvenanceAdapter()
    files = _collect_files(args.root, include_site_packages=not args.quick)
    store = ProvenanceStore()
    rep = store.sync_files(files, root=None, adapter=ad)
    print(f"=== ProvenanceStore Recollection Benchmark ({rep.total_sources:,} files, {rep.total_units:,} AST units) ===")

    # Suite A: Zero-identifier NL docstring queries
    suite_a = _build_suite_a(store, max_items=80)
    r1 = r3 = r6 = 0
    mrr_sum = 0.0
    for it in suite_a:
        hits = [u.unit_id for u in store.retrieve_seeds(it["query"], adapter=ad, top_k=6)]
        if it["uid"] in hits:
            rk = hits.index(it["uid"]) + 1
            mrr_sum += 1.0 / rk
            r1 += int(rk <= 1)
            r3 += int(rk <= 3)
            r6 += int(rk <= 6)
    na = max(len(suite_a), 1)
    print(
        f"[Suite A] Zero-Identifier NL Docstring Queries (N={len(suite_a)}): "
        f"Recall@1={100*r1/na:.1f}% | Recall@3={100*r3/na:.1f}% | Recall@6={100*r6/na:.1f}% | MRR={mrr_sum/na:.3f}"
    )

    # Suite B: Zero-hint cross-file 2-hop pairs
    suite_b = _build_suite_b(store, max_items=60)
    bm_both = br_both = 0
    for it in suite_b:
        bm_ids = {u.unit_id for u in store.retrieve_seeds(it["query"], adapter=ad, top_k=6)}
        seeds = store.retrieve_seeds(it["query"], adapter=ad, top_k=3)
        exp, _ = store.retrieve_bridge_expansion(it["query"], seeds, adapter=ad, top_k_total=6)
        br_ids = {u.unit_id for u in exp}
        bm_both += int(it["uid_a"] in bm_ids and it["uid_b"] in bm_ids)
        br_both += int(it["uid_a"] in br_ids and it["uid_b"] in br_ids)
    nb = max(len(suite_b), 1)
    print(
        f"[Suite B] Cross-File 2-Hop Pair Recall (Caller + Unmentioned Callee in Top-6, N={len(suite_b)}):\n"
        f"          Plain BM25@6                  = {100*bm_both/nb:5.1f}% ({bm_both}/{len(suite_b)})\n"
        f"          Ref->Def Bridge Expansion @6  = {100*br_both/nb:5.1f}% ({br_both}/{len(suite_b)})"
    )
    print(f"Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
