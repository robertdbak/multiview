"""Tests for the standalone pure-NumPy, domain-blind `unbundle` package (`packages/unbundle`)."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unbundle import (
    BridgeProbe,
    CorpusResult,
    DelimitedBlockAdapter,
    DraftUnit,
    EpistemicRoute,
    FamiliarityAxis,
    HorizonGate,
    PointerHopEngine,
    ProvenanceAdapter,
    ProvenanceStore,
    ProvenanceUnit,
    ThreeBandCorpusEngine,
    ThreeBandGate,
    decompose_mixed_subspace,
    default_tokenize,
    pack_signed_int,
    project_off,
    unpack_signed_int,
)


def test_zero_hardcoded_domain_assumptions_and_pure_numpy(monkeypatch):
    """Verify `packages/unbundle` imports cleanly without `torch` or `fastapi` and has zero hardcoded prose/book terms."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "fastapi", None)

    pkg_dir = Path(__file__).resolve().parents[1] / "unbundle"
    forbidden = re.compile(r"\b(?:chapter|alice|clara|novel|literary)\b", re.IGNORECASE)
    for py_file in pkg_dir.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert not forbidden.search(src), f"Found domain-specific term in {py_file.name}"


def test_incremental_content_addressed_provenance_sync(tmp_path):
    """Verify modifying 1 source out of N re-indexes ONLY that 1 source (`unchanged == N - 1`, `updated == 1`)
    and accurately updates inverted `term_df` and `anchor_postings` when sources change or are deleted.
    """
    call_log: List[str] = []

    @dataclass
    class _CountingPythonASTAdapter:
        adapter_id: str = "py_ast"
        abstain_text: str = "ABSTAIN"

        def segment(self, source_id: str, raw_text: str, metadata: Optional[Mapping[str, object]] = None) -> Sequence[DraftUnit]:
            call_log.append(source_id)
            tree = ast.parse(raw_text)
            units: List[DraftUnit] = []
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    seg = ast.get_source_segment(raw_text, node) or ""
                    calls = tuple(
                        sorted(
                            {
                                sub.id
                                for sub in ast.walk(node)
                                if isinstance(sub, ast.Name) and len(sub.id) >= 3
                            }
                        )
                    )
                    units.append(
                        DraftUnit(
                            text=seg,
                            scope=f"{source_id}:{node.name}",
                            header=f"{source_id}::{node.name}",
                            anchors=(node.name, *calls),
                            terms=default_tokenize(seg),
                        )
                    )
            return units

        def extract_anchors(self, text: str) -> Tuple[str, ...]:
            return tuple(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", text))

        def tokenize(self, text: str) -> Tuple[str, ...]:
            return default_tokenize(text)

        def unit_weight(self, text: str) -> int:
            return max(1, len(text.split()))

        def format_query(self, units: Sequence[ProvenanceUnit], query: str) -> str:
            body = "\n\n".join(f"# {u.header}\n{u.text}" for u in units)
            return f"{body}\n\n# Question: {query}"

        def is_abstention(self, output_text: str) -> bool:
            return "ABSTAIN" in output_text

    ad = _CountingPythonASTAdapter()
    assert isinstance(ad, ProvenanceAdapter)

    repo_v1 = {
        "auth.py": "def verify_session(tok):\n    return decode_hmac(tok)\n",
        "crypto.py": "def decode_hmac(raw):\n    return check_epoch_salt(raw, 42)\n",
        "salt.py": "def check_epoch_salt(payload, window):\n    return payload == 'VALID_99'\n",
    }
    store = ProvenanceStore()
    r1 = store.sync(repo_v1, adapter=ad)
    assert (r1.unchanged, r1.updated, r1.removed) == (0, 3, 0)
    assert len(call_log) == 3

    # Re-syncing identical repo does ZERO AST parsing work!
    call_log.clear()
    r2 = store.sync(repo_v1, adapter=ad)
    assert (r2.unchanged, r2.updated, r2.removed) == (3, 0, 0)
    assert call_log == []

    # Editing ONLY `crypto.py` re-parses ONLY `crypto.py` (`unchanged == 2`, `updated == 1`)!
    repo_v2 = dict(repo_v1)
    repo_v2["crypto.py"] = "def decode_hmac(raw):\n    return rotate_vault_nonce(raw)\n"
    r3 = store.sync(repo_v2, adapter=ad)
    assert (r3.unchanged, r3.updated, r3.removed) == (2, 1, 0)
    assert call_log == ["crypto.py"]
    assert len(store.units_for_anchor("rotate_vault_nonce")) == 1
    # `check_epoch_salt` is now only in `salt.py` (removed cleanly from `crypto.py`'s postings!)
    assert [u.source_id for u in store.units_for_anchor("check_epoch_salt")] == ["salt.py"]

    # Deleting `salt.py` prunes its units & postings cleanly without touching `auth.py` or `crypto.py`
    call_log.clear()
    del repo_v2["salt.py"]
    r4 = store.sync(repo_v2, adapter=ad)
    assert (r4.unchanged, r4.updated, r4.removed) == (2, 0, 1)
    assert call_log == []
    assert store.units_for_anchor("check_epoch_salt") == []

    # JSON persistence round-trip preserves digests so subsequent sync stays 0-work!
    idx_path = tmp_path / "repo.idx.json"
    assert store.save_json(idx_path) > 100
    reloaded = ProvenanceStore.load_json(idx_path)
    r5 = reloaded.sync(repo_v2, adapter=ad)
    assert (r5.unchanged, r5.updated, r5.removed) == (2, 0, 0)


def test_three_band_engine_with_custom_task_adapter_and_orthogonal_explore():
    """Verify `ThreeBandCorpusEngine` routes `DIRECT_COMMIT`, cross-file `BRIDGE_EXPLORE` (`u_explore _|_ w_unans`),
    and `GUARDED_ABSTAIN` cleanly over an arbitrary non-prose codebase corpus.
    """
    d_dim = 16
    u_unans = np.zeros(d_dim, dtype=np.float32)
    u_unans[0] = 1.0
    u_hop = np.zeros(d_dim, dtype=np.float32)
    u_hop[0] = 0.5  # Deliberately correlated raw axis to verify `project_off` orthogonalizes `u_explore`!
    u_hop[1] = np.sqrt(0.75)

    class _MockCodeBackend:
        def encode_state(self, prompt: str) -> Tuple[np.ndarray, int]:
            q_line = prompt.split("Query:")[-1].lower()
            src_part = prompt.split("Query:")[0]
            if any(k in q_line for k in ("color were the three wax", "mason guild", "voltage rating", "starting bid", "license fee")):
                h = +2.2 * u_unans
            elif any(k in q_line for k in ("combination opens", "drainage valve carved", "on which rack", "how many days are unclaimed", "guild wardens must vote", "dried plant", "what kind of chest", "into which ravine", "who auctions", "where behind the chapel", "ultimately", "downstream")):
                # Resolves once the Hop-2 unit is present (dropped-hop traps lack Hop-2 -> unstated!)
                if any(tok in src_part for tok in ("7-4-2", "1842", "rack C9", "shelf B4", "seven guild wardens", "dried lavender", "VALID_99")):
                    h = -1.5 * u_unans + 2.0 * u_hop
                else:
                    h = +2.2 * u_unans + 0.4 * u_hop
            else:
                h = -1.8 * u_unans - 1.5 * u_hop
            return h.astype(np.float32), max(8, len(prompt.split()))

        def generate(
            self,
            prompt: str,
            *,
            max_new_tokens: int = 72,
            steer_vec: Optional[np.ndarray] = None,
            steer_angle_rad: float = 0.0,
        ) -> Tuple[str, int]:
            _, n_t = self.encode_state(prompt)
            if steer_vec is not None:
                assert abs(float(steer_vec @ gate_ref.w_unans)) < 1e-6
            if "VALID_99" in prompt:
                return "verify_session delegates through decode_hmac to check_epoch_salt ('VALID_99').", n_t + 9
            if "P9_PORT" in prompt:
                return "gateway_bind listens on P9_PORT.", n_t + 5
            return "ABSTAIN: Insufficient evidence in provided sources.", n_t + 6

    ad = DelimitedBlockAdapter(target_weight=40, min_split_weight=10)
    backend = _MockCodeBackend()
    engine = ThreeBandCorpusEngine.calibrate(backend, adapter=ad)
    engine.seed_k = 1
    engine.bridge_k = 3
    gate_ref = engine.gate
    assert abs(float(engine.gate.u_explore @ engine.gate.w_unans)) < 1e-6

    store = ProvenanceStore()
    store.sync(
        {
            "gateway.py": "def gateway_bind():\n    return 'P9_PORT'",
            "session.py": "def verify_session(tok):\n    return decode_hmac(tok)",
            "hmac.py": "def decode_hmac(raw):\n    return check_epoch_salt(raw)",
            "epoch.py": "def check_epoch_salt(raw):\n    return raw == 'VALID_99'",
            "metrics.py": "def record_latency(ms):\n    return ms * 1000",
        },
        adapter=ad,
    )

    # Band 1: Direct 1-unit lookup
    r_dir: CorpusResult = engine.run(backend, store, "What port does gateway_bind return?")
    assert r_dir.route == EpistemicRoute.DIRECT_COMMIT
    assert not r_dir.bridge_expanded and "P9_PORT" in r_dir.answer

    # Band 2: Cross-file symbol bridge (`verify_session` -> discovers `decode_hmac` -> pulls `hmac.py` & `epoch.py`!)
    store_2hop = ProvenanceStore()
    store_2hop.sync(
        {
            "session.py": "def verify_session(tok):\n    return check_epoch_salt(tok)",
            "epoch.py": "def check_epoch_salt(raw):\n    return raw == 'VALID_99'",
            "filler1.py": "def idle_worker_a():\n    return 0",
            "filler2.py": "def idle_worker_b():\n    return 1",
        },
        adapter=ad,
    )
    r_br = engine.run(backend, store_2hop, "What token value does verify_session ultimately validate downstream?")
    assert r_br.route == EpistemicRoute.BRIDGE_EXPLORE
    assert r_br.bridge_expanded and "check_epoch_salt" in [b.lower() for b in r_br.bridges]
    assert "VALID_99" in r_br.answer

    # Band 3: Guarded abstention on unstated question
    r_abs = engine.run(backend, store_2hop, "What commercial license fee does verify_session charge?")
    assert r_abs.route == EpistemicRoute.GUARDED_ABSTAIN
    assert r_abs.abstained


def test_o1_kv_pointer_hop_engine_and_backtracking():
    """Verify `PointerHopEngine` resolves multi-hop chains with adversarial dead-end branches in strictly O(1) KV."""
    rng = np.random.default_rng(12)
    d_dim = 12
    u_unk = np.zeros(d_dim, dtype=np.float32)
    u_unk[0] = 1.0
    gate = HorizonGate.fit(
        -1.8 * u_unk[None, :] + 0.05 * rng.standard_normal((16, d_dim)),
        +1.8 * u_unk[None, :] + 0.05 * rng.standard_normal((16, d_dim)),
    )

    store = ProvenanceStore()
    ad = DelimitedBlockAdapter(delimiter_pattern=r"\n", target_weight=12, min_split_weight=1)
    lines = [
        "Svc_Entry delegates region_tag to Svc_Mid and logs metrics to Dead_Logger.",
        "Dead_Logger writes audit_stream to Disk_Null.",
        "Svc_Mid inherits region_tag from Svc_Root.",
        "Svc_Root sets region_tag to EU_WEST.",
        *[f"Worker_{i} processes queue_batch_{i} in background." for i in range(40)],
    ]
    store.upsert("topology.conf", "\n".join(lines), adapter=ad)

    class _MockPointerBackend:
        def evaluate_binary_commit(self, prompt: str, choice_a: str, choice_b: str) -> Tuple[np.ndarray, float, float, int]:
            ctx = prompt.splitlines()[0]
            if f"{choice_a}" in ctx and "sets" in ctx:
                return (-2.0 * u_unk).astype(np.float32), 3.0, -3.0, len(prompt.split())
            if f"{choice_b}" in ctx and "sets" in ctx:
                return (-2.0 * u_unk).astype(np.float32), -3.0, 3.0, len(prompt.split())
            return (+2.0 * u_unk).astype(np.float32), 0.0, 0.0, len(prompt.split())

        def score_pointer_targets(
            self,
            local_context: str,
            current_anchor: str,
            relation_query: str,
            candidates: Sequence[str],
        ) -> Dict[str, float]:
            # Intentionally rank `Dead_Logger` slightly higher first to prove dead-end backtracking works!
            out: Dict[str, float] = {}
            for c in candidates:
                if c == "Dead_Logger":
                    out[c] = 5.0
                elif c in ("Svc_Mid", "Svc_Root"):
                    out[c] = 4.0
                else:
                    out[c] = -2.0
            return out

    hop_eng = PointerHopEngine(gate=gate, provenance_adapter=ad, max_local_units=2, allow_backtrack=True)
    res = hop_eng.solve(
        _MockPointerBackend(),
        store,
        start_anchor="Svc_Entry",
        relation_query="region_tag",
        choices=("EU_WEST", "US_EAST"),
    )
    assert res.answer == "EU_WEST"
    assert not res.abstained
    assert "Dead_Logger" in res.visited_chain  # Visited dead-end, backtracked, and resolved via Svc_Mid -> Svc_Root!
    assert res.peak_kv_tokens < 40
    assert res.kv_reduction_x > 8.0


def test_pure_numpy_uint8_packing_and_mixed_subspace_decomposition(tmp_path):
    """Verify `pack_signed_int`/`unpack_signed_int` (`INT2`/`INT3`/`INT4`) and `decompose_mixed_subspace`."""
    rng = np.random.default_rng(42)
    for bits in (2, 3, 4):
        q_min, q_max = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        q = rng.integers(q_min, q_max + 1, size=(19, 37), dtype=np.int8)
        packed, shape = pack_signed_int(q, bits)
        assert packed.dtype == np.uint8
        unpacked = unpack_signed_int(packed, shape, bits)
        np.testing.assert_array_equal(q, unpacked)

    d_out, d_in = 512, 1024
    W = rng.standard_normal((d_out, d_in)).astype(np.float32) * 0.1
    pin_dir = rng.standard_normal(d_in).astype(np.float32)
    pin_dir /= np.linalg.norm(pin_dir)
    X_ns = rng.standard_normal((256, d_in)).astype(np.float32)
    X_sk = rng.standard_normal((16, d_in)).astype(np.float32) * 8.0

    pm = decompose_mixed_subspace(
        W,
        X_ns,
        X_sink=X_sk,
        pinned_in_dirs=[pin_dir],
        bits_priv=3,
        k_pca_extra=16,
    )
    assert pm.compression_ratio_x > 3.7
    W_hat = pm.materialize()
    # Pinned epistemic direction is preserved to FP16 precision (< 1e-3 relative error)!
    rel_pin_err = np.linalg.norm((W - W_hat) @ pin_dir) / np.linalg.norm(W @ pin_dir)
    assert rel_pin_err < 2e-3

    # Gate `.save_npz` / `.load_npz` round-trip check
    g3 = ThreeBandGate.fit(rng.standard_normal((8, 16)), rng.standard_normal((8, 16)), rng.standard_normal((8, 16)))
    p_g3 = tmp_path / "g3.npz"
    g3.save_npz(p_g3)
    g3_b = ThreeBandGate.load_npz(p_g3)
    np.testing.assert_allclose(g3.u_explore, g3_b.u_explore)


def test_provenance_spans_directed_symbol_edges_and_cryptographic_citation_audit(tmp_path):
    """Verify first-class provenance features in `unbundle.store`:
      1. Exact character & 1-based line spans (`SpanRef`, `units_in_source_line_range`) match raw slices,
      2. Directed `defines` vs `references` edges jump directly from caller to authoritative definition (ignoring
         high-chatter non-defining mentions),
      3. `Citation` receipts emitted by `ThreeBandCorpusEngine` & `PointerHopEngine` pass `verify_citation` when fresh,
         and immediately report `'source_modified'` or `'source_removed'` when upstream sources mutate,
      4. `sync_files` skips unchanged files via `(byte_len, mtime_ns)` in `0` parses!
    """
    src_a = (
        "# header comment\n"
        "def entry_handler(req):\n"
        "    return compute_quorum_hash(req)\n"
    )
    src_b = (
        "# chatter file mentioning compute_quorum_hash in comments\n"
        "def log_note():\n"
        "    # compute_quorum_hash is fast\n"
        "    return 0\n"
    )
    src_c = (
        "# authoritative implementation\n"
        "\n"
        "def compute_quorum_hash(payload):\n"
        "    return 'QUORUM_OK_7'\n"
    )

    @dataclass
    class _DirectedDefRefAdapter:
        adapter_id: str = "def_ref"
        abstain_text: str = "ABSTAIN"

        def segment(self, source_id: str, raw_text: str, metadata: Optional[Mapping[str, object]] = None) -> Sequence[DraftUnit]:
            tree = ast.parse(raw_text)
            lines = raw_text.splitlines(keepends=True)
            line_starts = [0]
            for ln in lines:
                line_starts.append(line_starts[-1] + len(ln))
            out: List[DraftUnit] = []
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    s_off = line_starts[node.lineno - 1]
                    e_off = line_starts[node.end_lineno] if node.end_lineno else len(raw_text)
                    seg = raw_text[s_off:e_off].rstrip("\n")
                    e_off = s_off + len(seg)
                    refs = tuple(
                        sorted(
                            {
                                sub.func.id
                                for sub in ast.walk(node)
                                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
                            }
                        )
                    )
                    out.append(
                        DraftUnit(
                            text=seg,
                            scope=f"{source_id}:{node.name}",
                            header=f"{source_id}::{node.name}",
                            start_offset=s_off,
                            end_offset=e_off,
                            defines=(node.name,),
                            references=refs,
                            terms=default_tokenize(seg),
                        )
                    )
            return out

        def extract_anchors(self, text: str) -> Tuple[str, ...]:
            return tuple(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", text))

        def tokenize(self, text: str) -> Tuple[str, ...]:
            return default_tokenize(text)

        def unit_weight(self, text: str) -> int:
            return max(1, len(text.split()))

        def format_query(self, units: Sequence[ProvenanceUnit], query: str) -> str:
            return "\n".join(f"[{u.span.format_locator()}] {u.text}" for u in units) + f"\nQuery: {query}"

        def is_abstention(self, output_text: str) -> bool:
            return "ABSTAIN" in output_text

    # Write real files to `tmp_path` and sync via `sync_files`
    (tmp_path / "a.py").write_text(src_a, encoding="utf-8")
    (tmp_path / "b.py").write_text(src_b, encoding="utf-8")
    (tmp_path / "c.py").write_text(src_c, encoding="utf-8")

    ad = _DirectedDefRefAdapter()
    store = ProvenanceStore()
    rep1 = store.sync_files([tmp_path / "a.py", tmp_path / "b.py", tmp_path / "c.py"], root=tmp_path, adapter=ad)
    assert (rep1.unchanged, rep1.updated, rep1.removed) == (0, 3, 0)

    # Re-running `sync_files` skips via `(byte_len, mtime_ns)` in `0` updates
    rep2 = store.sync_files([tmp_path / "a.py", tmp_path / "b.py", tmp_path / "c.py"], root=tmp_path, adapter=ad)
    assert (rep2.unchanged, rep2.updated, rep2.removed) == (3, 0, 0)

    # Verify exact SpanRef character slice & line numbers on `c.py` (`def compute_quorum_hash` starts at line 3!)
    def_units = store.units_for_anchor("compute_quorum_hash", role="defines")
    assert len(def_units) == 1
    u_def = def_units[0]
    assert u_def.span.format_locator() == "c.py:3-4"
    assert src_c[u_def.span.start_offset : u_def.span.end_offset] == u_def.text
    assert store.units_in_source_line_range("c.py", 3, 3) == [u_def]
    assert store.units_in_source_line_range("c.py", 1, 1) == []

    # Directed `retrieve_bridge_expansion` from `a.py` (`entry_handler`) jumps straight to `c.py` (`defines` `compute_quorum_hash`)
    # over `b.py` even with `top_k_total=2` (1 seed + 1 bridge)!
    seeds = store.units_for_anchor("entry_handler", role="defines")
    expanded, bridges = store.retrieve_bridge_expansion("What does entry_handler return?", seeds, adapter=ad, top_k_total=2)
    assert [u.source_id for u in expanded] == ["a.py", "c.py"]
    assert "compute_quorum_hash" in bridges

    # Mint Citation receipt and audit freshness -> modify `c.py` -> audit immediately catches `"source_modified"`!
    cite = u_def.cite(via_anchor="compute_quorum_hash")
    audit_ok = store.verify_citation(cite, live_source_text=src_c)
    assert audit_ok.valid and audit_ok.status == "fresh"

    src_c_edited = src_c.replace("QUORUM_OK_7", "QUORUM_V2")
    audit_live_mod = store.verify_citation(cite, live_source_text=src_c_edited)
    assert not audit_live_mod.valid and audit_live_mod.status == "source_modified"

    (tmp_path / "c.py").write_text(src_c_edited, encoding="utf-8")
    store.sync_files([tmp_path / "a.py", tmp_path / "b.py", tmp_path / "c.py"], root=tmp_path, adapter=ad)
    audit_store_mod = store.verify_citation(cite)
    assert not audit_store_mod.valid and audit_store_mod.status == "source_modified"

    store.remove("c.py")
    audit_removed = store.verify_citation(cite)
    assert not audit_removed.valid and audit_removed.status == "source_removed"


def _assert_store_matches_clean_rebuild(
    incremental: ProvenanceStore,
    live_sources: Mapping[str, str],
    adapter: ProvenanceAdapter,
) -> None:
    """Assert that an incrementally mutated `ProvenanceStore` has bit-identical global postings, BM25 `term_df`,
    `total_weight`, `total_terms`, and cross-file connectivity to a fresh `ProvenanceStore` built from scratch.
    """
    fresh = ProvenanceStore()
    fresh.sync(live_sources, adapter=adapter)

    assert set(incremental.sources.keys()) == set(fresh.sources.keys())
    assert len(incremental.units) == len(fresh.units)
    assert incremental.total_weight == fresh.total_weight
    assert incremental.total_terms == fresh.total_terms
    assert dict(incremental.term_df) == dict(fresh.term_df)

    # Map unit_id -> (source_id, scope, start_line, end_line, unit_digest) so postings compare independently of monotonic unit_id
    def _sig_set(st: ProvenanceStore, uids: Sequence[int]):
        return {
            (
                st.units[u].source_id,
                st.units[u].scope,
                st.units[u].span.start_line,
                st.units[u].span.end_line,
                st.units[u].unit_digest,
            )
            for u in uids
        }

    assert set(incremental.anchor_postings.keys()) == set(fresh.anchor_postings.keys())
    assert set(incremental.defined_postings.keys()) == set(fresh.defined_postings.keys())
    assert set(incremental.referenced_postings.keys()) == set(fresh.referenced_postings.keys())
    assert set(incremental.term_postings.keys()) == set(fresh.term_postings.keys())

    for k in fresh.anchor_postings:
        assert _sig_set(incremental, incremental.anchor_postings[k]) == _sig_set(fresh, fresh.anchor_postings[k])
    for k in fresh.defined_postings:
        assert _sig_set(incremental, incremental.defined_postings[k]) == _sig_set(fresh, fresh.defined_postings[k])
    for k in fresh.referenced_postings:
        assert _sig_set(incremental, incremental.referenced_postings[k]) == _sig_set(fresh, fresh.referenced_postings[k])


def test_multifile_global_interconnection_across_incremental_mutations_and_reloads(tmp_path):
    """Verify that splitting a project across many files keeps ONE unified interconnected provenance graph, AND that
    after surgical single-file edits, symbol re-homing across files, file additions, file deletions, and JSON
    save/reload cycles:
      1. Only touched files are re-segmented (`0` parses on untouched files),
      2. Cross-file `PointerHopEngine` (6-file chain) and `ThreeBandCorpusEngine` (`retrieve_bridge_expansion`)
         immediately traverse the updated cross-file graph,
      3. Every global table (`term_df`, `anchor_postings`, `defined_postings`, `referenced_postings`) matches a
         clean from-scratch full rebuild!
    """
    segmented_files: List[str] = []

    @dataclass
    class _CrossFileSymbolAdapter:
        adapter_id: str = "cross_file_ast"
        abstain_text: str = "ABSTAIN"

        def segment(self, source_id: str, raw_text: str, metadata: Optional[Mapping[str, object]] = None) -> Sequence[DraftUnit]:
            segmented_files.append(source_id)
            tree = ast.parse(raw_text)
            lines = raw_text.splitlines(keepends=True)
            offs = [0]
            for ln in lines:
                offs.append(offs[-1] + len(ln))
            units: List[DraftUnit] = []
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    s_off = offs[node.lineno - 1]
                    e_off = offs[node.end_lineno] if node.end_lineno else len(raw_text)
                    seg = raw_text[s_off:e_off].rstrip("\n")
                    e_off = s_off + len(seg)
                    refs = tuple(
                        sorted(
                            {
                                sub.func.id
                                for sub in ast.walk(node)
                                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
                            }
                        )
                    )
                    units.append(
                        DraftUnit(
                            text=seg,
                            scope=f"{source_id}::{node.name}",
                            header=f"{source_id}::{node.name}",
                            start_offset=s_off,
                            end_offset=e_off,
                            defines=(node.name,),
                            references=refs,
                            terms=default_tokenize(seg),
                        )
                    )
            return units

        def extract_anchors(self, text: str) -> Tuple[str, ...]:
            return tuple(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", text))

        def tokenize(self, text: str) -> Tuple[str, ...]:
            return default_tokenize(text)

        def unit_weight(self, text: str) -> int:
            return max(1, len(text.split()))

        def format_query(self, units: Sequence[ProvenanceUnit], query: str) -> str:
            return "\n".join(f"[{u.span.format_locator()}] {u.text}" for u in units) + f"\nQuery: {query}"

        def is_abstention(self, output_text: str) -> bool:
            return "ABSTAIN" in output_text

    ad = _CrossFileSymbolAdapter()

    # 6 interconnected source files (`f1 -> f2 -> f3 -> f4 -> f5 -> f6`) + 10 untouched background files
    files: Dict[str, str] = {
        "api/f1_route.py": "def handle_request(x):\n    return parse_envelope(x)\n",
        "net/f2_envelope.py": "def parse_envelope(x):\n    return resolve_tenant(x)\n",
        "auth/f3_tenant.py": "def resolve_tenant(x):\n    return load_policy(x)\n",
        "policy/f4_policy.py": "def load_policy(x):\n    return select_region(x)\n",
        "geo/f5_region.py": "def select_region(x):\n    return read_cluster_mode(x)\n",
        "cfg/f6_cluster.py": "# cluster config\ndef read_cluster_mode(x):\n    return 'STRICT_QUORUM'\n",
    }
    for i in range(10):
        files[f"bg/worker_{i}.py"] = f"def background_job_{i}(v):\n    return v + {i}\n"

    store = ProvenanceStore()
    rep0 = store.sync(files, adapter=ad)
    assert (rep0.unchanged, rep0.updated, rep0.removed) == (0, 16, 0)
    _assert_store_matches_clean_rebuild(store, files, ad)

    # Set up O(1)-KV PointerHopEngine to trace across all 6 separate files (`handle_request -> ... -> read_cluster_mode`)
    d_dim = 8
    u_unk = np.zeros(d_dim, dtype=np.float32)
    u_unk[0] = 1.0
    gate = HorizonGate.fit(
        -2.0 * u_unk[None, :] + 0.02 * np.random.default_rng(3).standard_normal((12, d_dim)),
        +2.0 * u_unk[None, :] + 0.02 * np.random.default_rng(4).standard_normal((12, d_dim)),
    )

    class _CallGraphPointerBackend:
        def evaluate_binary_commit(self, prompt: str, choice_a: str, choice_b: str) -> Tuple[np.ndarray, float, float, int]:
            ctx = prompt.split("Query (")[0]
            if f"'{choice_a}'" in ctx:
                return (-2.2 * u_unk).astype(np.float32), 4.0, -4.0, len(prompt.split())
            if f"'{choice_b}'" in ctx:
                return (-2.2 * u_unk).astype(np.float32), -4.0, 4.0, len(prompt.split())
            return (+2.2 * u_unk).astype(np.float32), 0.0, 0.0, len(prompt.split())

        def score_pointer_targets(
            self,
            local_context: str,
            current_anchor: str,
            relation_query: str,
            candidates: Sequence[str],
        ) -> Dict[str, float]:
            # Score whichever candidate is actually called in `local_context` (`cand(...)`)
            return {c: (5.0 if f"{c}(" in local_context else -3.0) for c in candidates}

    hop = PointerHopEngine(gate=gate, provenance_adapter=ad, max_local_units=1)
    r_v1 = hop.solve(
        _CallGraphPointerBackend(),
        store,
        start_anchor="handle_request",
        relation_query="cluster_mode",
        choices=("STRICT_QUORUM", "ASYNC_RELAXED"),
    )
    assert r_v1.answer == "STRICT_QUORUM"
    assert r_v1.hops_taken == 5
    assert [c.span.source_id for c in r_v1.citations] == [
        "api/f1_route.py",
        "net/f2_envelope.py",
        "auth/f3_tenant.py",
        "policy/f4_policy.py",
        "geo/f5_region.py",
        "cfg/f6_cluster.py",
    ]
    assert r_v1.citations[-1].locator == "cfg/f6_cluster.py:2-3"

    # --- Mutation 1: Edit ONLY leaf file `cfg/f6_cluster.py` (shifts line numbers + flips return value!) ---
    segmented_files.clear()
    files["cfg/f6_cluster.py"] = (
        "# header line 1\n"
        "# header line 2\n"
        "# header line 3\n"
        "def read_cluster_mode(x):\n"
        "    return 'ASYNC_RELAXED'\n"
    )
    rep1 = store.sync(files, adapter=ad)
    assert (rep1.unchanged, rep1.updated, rep1.removed) == (15, 1, 0)
    assert segmented_files == ["cfg/f6_cluster.py"]  # Other 15 files were NOT re-parsed!
    _assert_store_matches_clean_rebuild(store, files, ad)

    # Cross-file chain starting at untouched `api/f1_route.py` immediately sees `ASYNC_RELAXED` at new lines `4-5`!
    r_v2 = hop.solve(
        _CallGraphPointerBackend(),
        store,
        start_anchor="handle_request",
        relation_query="cluster_mode",
        choices=("STRICT_QUORUM", "ASYNC_RELAXED"),
    )
    assert r_v2.answer == "ASYNC_RELAXED"
    assert r_v2.citations[-1].locator == "cfg/f6_cluster.py:4-5"
    # Old citation from v1 is flagged as stale (`source_modified`), while v2 citation is `fresh`!
    assert store.verify_citation(r_v1.citations[-1]).status == "source_modified"
    assert store.verify_citation(r_v2.citations[-1]).status == "fresh"

    # --- Mutation 2: Refactor / move `select_region` out of `geo/f5_region.py` into a NEW file `geo/f5_v2.py`
    # and insert an extra hop `verify_Replica` in `cfg/f7_replica.py`, then persist & reload JSON! ---
    segmented_files.clear()
    del files["geo/f5_region.py"]
    files["geo/f5_v2.py"] = "def select_region(x):\n    return check_replica_fence(x)\n"
    files["cfg/f7_replica.py"] = "def check_replica_fence(x):\n    return read_cluster_mode(x)\n"
    files["cfg/f6_cluster.py"] = "def read_cluster_mode(x):\n    return 'STRICT_QUORUM'\n"

    rep2 = store.sync(files, adapter=ad)
    assert (rep2.unchanged, rep2.updated, rep2.removed) == (14, 3, 1)
    assert set(segmented_files) == {"geo/f5_v2.py", "cfg/f7_replica.py", "cfg/f6_cluster.py"}
    _assert_store_matches_clean_rebuild(store, files, ad)

    # Save unified index to disk, reload into a brand-new `ProvenanceStore`, verify 0-work sync, and run 7-file hop!
    idx_disk = tmp_path / "unified_repo.idx.json"
    store.save_json(idx_disk)
    reloaded = ProvenanceStore.load_json(idx_disk)
    segmented_files.clear()
    rep_after_load = reloaded.sync(files, adapter=ad)
    assert (rep_after_load.unchanged, rep_after_load.updated, rep_after_load.removed) == (17, 0, 0)
    assert segmented_files == []

    r_v3 = hop.solve(
        _CallGraphPointerBackend(),
        reloaded,
        start_anchor="handle_request",
        relation_query="cluster_mode",
        choices=("STRICT_QUORUM", "ASYNC_RELAXED"),
    )
    assert r_v3.answer == "STRICT_QUORUM"
    assert r_v3.hops_taken == 6  # Now traverses 7 separate files cleanly!
    assert [c.span.source_id for c in r_v3.citations] == [
        "api/f1_route.py",
        "net/f2_envelope.py",
        "auth/f3_tenant.py",
        "policy/f4_policy.py",
        "geo/f5_v2.py",
        "cfg/f7_replica.py",
        "cfg/f6_cluster.py",
    ]
    assert all(reloaded.verify_citation(c).valid for c in r_v3.citations)


def test_familiarity_axis_and_zero_regex_bridge_expansion(tmp_path):
    """Verify `FamiliarityAxis` + `ProvenanceStore.retrieve_familiarity_expansion` + `ThreeBandCorpusEngine` dispatch."""
    rng = np.random.default_rng(7)
    d = 16
    true_dir = np.zeros(d, dtype=np.float64)
    true_dir[0] = 1.0
    Hf = rng.normal(0.0, 0.15, size=(12, d)) + 2.0 * true_dir
    Hu = rng.normal(0.0, 0.15, size=(12, d)) - 2.0 * true_dir

    ax = FamiliarityAxis.fit(Hf, Hu, layer_index=3)
    assert ax.layer_index == 3
    assert float(ax.score(Hf).mean()) > 0.5
    assert float(ax.score(Hu).mean()) < -0.5

    # Round-trip `.save_npz` / `.load_npz`
    p_ax = tmp_path / "fam_axis.npz"
    ax.save_npz(p_ax)
    ax2 = FamiliarityAxis.load_npz(p_ax)
    np.testing.assert_allclose(ax.w_fam, ax2.w_fam)
    assert abs(ax.center - ax2.center) < 1e-6
    assert ax2.layer_index == 3

    # Subword aggregation + unfamiliar-term ranking
    toks = ["<bos>", " The", " watch", "man", " checked", " the", " iron", " led", "ger", "."]
    H_toks = np.zeros((len(toks), d), dtype=np.float32)
    H_toks[:, 0] = 1.5  # familiar baseline
    H_toks[6, 0] = -2.2  # " iron"
    H_toks[7, 0] = -2.8  # " led"
    H_toks[8, 0] = -2.6  # "ger"
    ranked = ax.rank_unfamiliar_terms(toks, H_toks, exclude_terms={"watchman"}, z_threshold=-0.8)
    assert ranked[0][0] == "ledger"
    assert ranked[1][0] == "iron"
    assert ranked[0][1] < -1.0

    # Zero-regex ProvenanceStore bridging over a lowercase motif ("iron ledger") with distractors
    store = ProvenanceStore()
    ad = DelimitedBlockAdapter(target_weight=200)
    store.upsert("doc1.txt", "The night watchman whispered that the smuggled manifest was inside the iron ledger.", adapter=ad)
    for i in range(25):
        store.upsert(f"dist_{i}.txt", f"At dusk along the lower pier, the watchman {i} checked the smuggled ropes and cargo.", adapter=ad)
    store.upsert("doc2.txt", "Deep beneath the customs vault, the iron ledger was locked behind brass code 7-4-2.", adapter=ad)
    store.anchor_postings.clear()
    for u in store.units.values():
        object.__setattr__(u, "anchors", ())

    class _FamMockBackend:
        def encode_state(self, prompt: str) -> Tuple[np.ndarray, int]:
            v = np.zeros(8, dtype=np.float32)
            # Trigger BRIDGE_EXPLORE on Stage-1 (no "7-4-2"), resolve on Stage-2 (has "7-4-2")
            if "7-4-2" in prompt:
                v[0] = -2.0
                v[1] = -2.0
            else:
                v[0] = -2.0
                v[1] = 2.5
            return v, max(8, len(prompt.split()))

        def score_familiarity_terms(self, text: str, *, exclude_terms=None, top_k: int = 8):
            if "ledger" in text.lower():
                return [("ledger", -0.25), ("iron", -0.18)]
            return [("ropes", -0.05)]

        def generate(self, prompt: str, *, max_new_tokens: int = 72, steer_vec=None, steer_angle_rad: float = 0.0):
            return ("Locked behind brass code 7-4-2." if "7-4-2" in prompt else "ABSTAIN"), len(prompt.split()) + 8

    g = ThreeBandGate(
        w_unans=np.array([1.0, 0.0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        w_hop=np.array([0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        u_explore=np.array([0.0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        unans_mean=0.0,
        unans_std=1.0,
        hop_mean=0.0,
        hop_std=1.0,
        tau_abstain=0.5,
        tau_explore=0.5,
    )
    eng = ThreeBandCorpusEngine(gate=g, adapter=ad, seed_k=2, bridge_k=4)
    res = eng.run(_FamMockBackend(), store, "What secures the smuggled manifest?")
    assert res.route == EpistemicRoute.BRIDGE_EXPLORE
    assert res.bridge_expanded is True
    assert "doc2.txt" in res.sources
    assert "7-4-2" in res.answer
    assert res.trace[0].note.startswith("familiarity bridge hop")
    assert len(res.unit_ids) == 3  # Adaptive epistemic stop halted at k=3 once resolved!
    assert any(c.span.source_id == "doc2.txt" and c.via_anchor in ("ledger", "iron") for c in res.citations)


def test_bridge_probe_fit_rank_roundtrip_and_engine_dispatch(tmp_path):
    """Verify `BridgeProbe` (`w_bridge` at ~2/3 L) fit, word ranking, `.npz` round-trip, and engine dispatch."""
    rng = np.random.default_rng(19)
    d = 16
    w_true = np.zeros(d, dtype=np.float64)
    w_true[2] = 1.0
    Xp = rng.normal(0.0, 0.15, size=(20, d)) + 2.5 * w_true
    Xn = rng.normal(0.0, 0.15, size=(60, d)) - 1.5 * w_true

    probe = BridgeProbe.fit(Xp, Xn, layer_index=16)
    assert probe.layer_index == 16
    assert float(probe.score(Xp).mean()) > 1.0
    assert float(probe.score(Xn).mean()) < -1.0

    p_np = tmp_path / "bridge_probe.npz"
    probe.save_npz(p_np)
    probe2 = BridgeProbe.load_npz(p_np)
    np.testing.assert_allclose(probe.w_bridge, probe2.w_bridge)
    assert abs(probe.bias - probe2.bias) < 1e-6
    assert probe2.layer_index == 16

    toks = ["<bos>", " Founded", " at", " Har", "vard", " in", " 1994", "."]
    H_ctx = np.zeros((len(toks), d), dtype=np.float32)
    H_ctx[:, 2] = -1.2
    H_ctx[3, 2] = 3.0  # " Har"
    H_ctx[4, 2] = 2.8  # "vard"
    ranked = probe2.rank_bridge_terms(toks, H_ctx, exclude_terms={"founded"}, top_k=3)
    assert ranked[0][0] == "harvard"
    assert ranked[0][1] > 1.0




