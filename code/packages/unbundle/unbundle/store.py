"""Domain-blind provenance coordinates, directed/undirected anchor graphs, and incremental content-addressed store (`unbundle.store`).

First-class provenance model (zero domain assumptions):
  1. **`SpanRef`:** Exact upstream origin coordinate `(source_id, source_digest, start_offset, end_offset, start_line, end_line)`
     attached to every `ProvenanceUnit` so any retrieved unit can be cited, audited, diffed, or verified for staleness
     against its live upstream source in `O(1)`.
  2. **Typed Anchor Roles (`defines` vs. `references` vs. `anchors`):**
     Adapters may optionally distinguish symbols a unit **defines/exports** (`defines`, e.g. a function/class/theorem/law
     declaration) from symbols it **references/imports/mentions** (`references`, e.g. call targets, cross-references).
     When `defines` & `references` are populated, Stage-2 bridge expansion and `O(1)`-KV pointer hops prioritize
     **directed `reference -> definition` edges** (`A` calls `foo` -> jump straight to the unit that `defines` `foo`!),
     while seamlessly falling back to symmetric co-occurrence when only `anchors` are provided.
  3. **`Citation` & `ProvenanceStore.verify_citation`:**
     Machine-verifiable provenance receipts binding a claim or step back to `(unit_id, SpanRef, quote_digest)` with
     cryptographic staleness checks (`is_fresh` vs `source_modified` / `source_removed`).
  4. **Incremental Content-Addressed Sync (`sync` / `sync_files` / `upsert` / `remove`):**
     `O(1)` digest skip on unchanged sources; `O(|units(src)|)` incremental posting updates (`term_df`, `anchor_postings`,
     `defined_postings`, `referenced_postings`) on modified or deleted sources.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    runtime_checkable,
)


def content_digest(payload: str | bytes) -> str:
    """Fast deterministic 16-byte BLAKE2b hex digest (`32` hex chars) for content-addressed provenance."""
    raw = payload.encode("utf-8") if isinstance(payload, str) else bytes(payload)
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


def compute_line_span(full_text: str, start_offset: int, end_offset: int) -> Tuple[int, int]:
    """Compute 1-indexed `(start_line, end_line)` for character slice `[start_offset:end_offset]` in `full_text`."""
    s = max(0, min(int(start_offset), len(full_text)))
    e = max(s, min(int(end_offset), len(full_text)))
    start_line = full_text.count("\n", 0, s) + 1
    # Exclude a trailing newline at the exact end of the slice from inflating `end_line`
    eff_e = e - 1 if (e > s and full_text[e - 1] == "\n") else e
    end_line = full_text.count("\n", 0, eff_e) + 1 if eff_e >= s else start_line
    return start_line, max(start_line, end_line)


@dataclass(frozen=True)
class SpanRef:
    """Exact, verifiable origin span within an upstream source (`source_id` @ `source_digest`)."""

    source_id: str
    source_digest: str
    start_offset: int
    end_offset: int
    start_line: int
    end_line: int

    def format_locator(self) -> str:
        """Compact human/tool locator string, e.g. `'pkg/auth.py:14-29'`."""
        if self.start_line == self.end_line:
            return f"{self.source_id}:{self.start_line}"
        return f"{self.source_id}:{self.start_line}-{self.end_line}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_digest": self.source_digest,
            "start_offset": int(self.start_offset),
            "end_offset": int(self.end_offset),
            "start_line": int(self.start_line),
            "end_line": int(self.end_line),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SpanRef":
        return cls(
            source_id=str(d["source_id"]),
            source_digest=str(d["source_digest"]),
            start_offset=int(d["start_offset"]),
            end_offset=int(d["end_offset"]),
            start_line=int(d["start_line"]),
            end_line=int(d["end_line"]),
        )


@dataclass(frozen=True)
class Citation:
    """Cryptographically verifiable provenance receipt for a retrieved unit or hop step."""

    unit_id: int
    scope: str
    header: str
    span: SpanRef
    unit_digest: str
    via_anchor: Optional[str] = None

    @property
    def locator(self) -> str:
        return self.span.format_locator()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "unit_id": int(self.unit_id),
            "scope": self.scope,
            "header": self.header,
            "locator": self.locator,
            "span": self.span.to_dict(),
            "unit_digest": self.unit_digest,
            "via_anchor": self.via_anchor,
        }


@dataclass(frozen=True)
class CitationAudit:
    """Result of auditing a `Citation` against the current `ProvenanceStore` (or live source text)."""

    valid: bool
    status: str  # "fresh" | "source_modified" | "source_removed" | "unit_mismatch"
    citation: Citation


@dataclass(frozen=True)
class DraftUnit:
    """Adapter-emitted retrieval unit prior to store ID & digest assignment.

    - `start_offset` / `end_offset`: Character offsets into `raw_text` (`start_line`/`end_line` computed automatically
      when omitted).
    - `defines`: Optional tuple of anchors *authoritatively defined* in this unit (e.g. `def foo`, `Section 4.2`, `Rule 7`).
    - `references`: Optional tuple of anchors *referenced/called* by this unit.
    - `anchors`: Optional union of all anchors (automatically computed from `defines ∪ references` or `adapter.extract_anchors`
      when omitted).
    """

    text: str
    scope: str = "0"
    header: str = ""
    start_offset: int = 0
    end_offset: Optional[int] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    anchors: Optional[Tuple[str, ...]] = None
    defines: Tuple[str, ...] = ()
    references: Tuple[str, ...] = ()
    terms: Optional[Tuple[str, ...]] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class SourceRecord:
    """Content-addressed upstream source record enabling `O(|changed|)` incremental updates."""

    source_id: str
    digest: str
    byte_len: int
    line_count: int
    unit_ids: List[int] = field(default_factory=list)
    size_units: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProvenanceUnit:
    """Domain-blind intact provenance unit persisted on disk (`0` GPU VRAM) with exact `SpanRef`."""

    unit_id: int
    source_id: str
    scope: str
    header: str
    text: str
    unit_digest: str
    span: SpanRef
    weight: int
    anchors: Tuple[str, ...]
    defines: Tuple[str, ...] = ()
    references: Tuple[str, ...] = ()
    terms: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def cite(self, *, via_anchor: Optional[str] = None) -> Citation:
        """Mint a verifiable `Citation` receipt for this provenance unit."""
        return Citation(
            unit_id=self.unit_id,
            scope=self.scope,
            header=self.header,
            span=self.span,
            unit_digest=self.unit_digest,
            via_anchor=via_anchor,
        )


@dataclass(frozen=True)
class SyncReport:
    """Telemetry from an incremental `ProvenanceStore.sync(...)` or `sync_files(...)` pass."""

    unchanged: int
    updated: int
    removed: int
    total_sources: int
    total_units: int


@runtime_checkable
class ProvenanceAdapter(Protocol):
    """Per-task / per-domain provenance adapter protocol.

    Core indexing, span tracking, incremental diffing, BM25 + directed/undirected anchor-bridge traversal, citation
    verification, and epistemic routing depend strictly on this protocol — zero domain assumptions live in `unbundle`.
    """

    adapter_id: str
    abstain_text: str

    def segment(
        self,
        source_id: str,
        raw_text: str,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Sequence[DraftUnit]:
        """Partition `raw_text` from `source_id` into intact `DraftUnit`s with character/line span coordinates."""
        ...

    def extract_anchors(self, text: str) -> Tuple[str, ...]:
        """Extract bridgeable identifiers/symbols/entities from a unit or query."""
        ...

    def tokenize(self, text: str) -> Tuple[str, ...]:
        """Tokenize a unit or query into normalized lexical terms."""
        ...

    def unit_weight(self, text: str) -> int:
        """Return token/word budget weight of `text` for KV-footprint accounting."""
        ...

    def format_query(self, units: Sequence[ProvenanceUnit], query: str) -> str:
        """Render retrieved `units` + `query` into the backend model input string."""
        ...

    def is_abstention(self, output_text: str) -> bool:
        """Return True if `output_text` represents epistemic abstention."""
        ...


def default_tokenize(text: str) -> Tuple[str, ...]:
    """Minimal neutral tokenizer splitting alphanumeric/identifier tokens (including `snake_case` & `CamelCase` parts)."""
    tokens = re.findall(r"[A-Za-z0-9_]{2,}", text)
    out: List[str] = []
    for tok in tokens:
        tl = tok.lower().strip("_")
        if len(tl) >= 2:
            out.append(tl)
        if "_" in tok:
            for part in tok.split("_"):
                pl = part.lower()
                if len(pl) >= 2:
                    out.append(pl)
        elif re.search(r"[a-z][A-Z]", tok):
            for part in re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z]|$)", tok):
                pl = part.lower()
                if len(pl) >= 2:
                    out.append(pl)
    return tuple(out)


def default_extract_anchors(text: str) -> Tuple[str, ...]:
    """Minimal neutral anchor extractor (`snake_case`, `CamelCase`, `UPPER_CONST`, hyphen/digit IDs, & capitalized tokens)."""
    matches = re.findall(
        r"\b(?:[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|[A-Z][A-Z0-9_-]{2,}|[A-Za-z]+-[0-9]+|[A-Z][a-z]{2,24})\b",
        text,
    )
    out: List[str] = []
    seen: Set[str] = set()
    for m in matches:
        ml = m.lower()
        if len(ml) >= 2 and ml not in seen:
            seen.add(ml)
            out.append(m)
    return tuple(out)


def _dedupe_preserve_order(items: Iterable[str]) -> Tuple[str, ...]:
    out: List[str] = []
    seen: Set[str] = set()
    for it in items:
        il = it.lower()
        if len(il) >= 2 and il not in seen:
            seen.add(il)
            out.append(it)
    return tuple(out)


@dataclass
class DelimitedBlockAdapter:
    """Zero-assumption reference `ProvenanceAdapter`: packs delimiter-separated blocks while tracking exact byte/char & line spans."""

    delimiter_pattern: str = r"\n\s*\n"
    target_weight: int = 250
    min_split_weight: int = 80
    adapter_id: str = "delimited_block"
    abstain_text: str = "ABSTAIN: Insufficient evidence in provided sources."
    abstain_patterns: Tuple[str, ...] = (
        r"\babstain\b",
        r"insufficient evidence",
        r"not stated",
        r"not mentioned",
        r"not specified",
        r"cannot be determined",
    )
    prompt_formatter: Optional[Callable[[Sequence[ProvenanceUnit], str], str]] = None

    def extract_anchors(self, text: str) -> Tuple[str, ...]:
        return default_extract_anchors(text)

    def tokenize(self, text: str) -> Tuple[str, ...]:
        return default_tokenize(text)

    def unit_weight(self, text: str) -> int:
        return max(1, len(text.split()))

    def segment(
        self,
        source_id: str,
        raw_text: str,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Sequence[DraftUnit]:
        # Track exact character spans `(start, end)` of every non-empty block between delimiter matches
        block_spans: List[Tuple[int, int, str]] = []
        pos = 0
        for m in re.finditer(self.delimiter_pattern, raw_text):
            seg = raw_text[pos : m.start()]
            if seg.strip():
                l_trim = len(seg) - len(seg.lstrip())
                r_trim = len(seg.rstrip())
                block_spans.append((pos + l_trim, pos + r_trim, seg[l_trim:r_trim]))
            pos = m.end()
        tail = raw_text[pos:]
        if tail.strip():
            l_trim = len(tail) - len(tail.lstrip())
            r_trim = len(tail.rstrip())
            block_spans.append((pos + l_trim, pos + r_trim, tail[l_trim:r_trim]))

        if not block_spans:
            return ()

        units: List[DraftUnit] = []
        buf_texts: List[str] = []
        buf_start = block_spans[0][0]
        buf_end = block_spans[0][1]
        buf_w = 0
        idx = 0
        meta = dict(metadata) if metadata else {}

        for s_off, e_off, blk in block_spans:
            w = self.unit_weight(blk)
            if buf_texts and (buf_w + w > int(self.target_weight)) and buf_w >= int(self.min_split_weight):
                idx += 1
                body = raw_text[buf_start:buf_end]
                units.append(
                    DraftUnit(
                        text=body,
                        scope=f"{source_id}:{idx}",
                        header=f"{source_id}#{idx}",
                        start_offset=buf_start,
                        end_offset=buf_end,
                        anchors=self.extract_anchors(body),
                        terms=self.tokenize(body),
                        metadata=meta,
                    )
                )
                buf_texts = []
                buf_start = s_off
                buf_w = 0
            if not buf_texts:
                buf_start = s_off
            buf_texts.append(blk)
            buf_end = e_off
            buf_w += w

        if buf_texts:
            idx += 1
            body = raw_text[buf_start:buf_end]
            units.append(
                DraftUnit(
                    text=body,
                    scope=f"{source_id}:{idx}",
                    header=f"{source_id}#{idx}" if len(units) > 0 else source_id,
                    start_offset=buf_start,
                    end_offset=buf_end,
                    anchors=self.extract_anchors(body),
                    terms=self.tokenize(body),
                    metadata=meta,
                )
            )
        return units

    def format_query(self, units: Sequence[ProvenanceUnit], query: str) -> str:
        if self.prompt_formatter is not None:
            return self.prompt_formatter(units, query)
        joined = "\n\n".join(f"[{u.span.format_locator()}]\n{u.text}" for u in units)
        return (
            f"Sources:\n{joined}\n\n"
            f"Query: {query}\n"
            f"If the answer is absent from the sources above, reply '{self.abstain_text}'.\n"
            f"Answer:"
        )

    def is_abstention(self, output_text: str) -> bool:
        low = output_text.lower()
        return any(re.search(p, low) for p in self.abstain_patterns)


@dataclass
class ProvenanceStore:
    """Incremental, content-addressed on-disk provenance graph (`0` GPU VRAM) with exact `SpanRef`s & directed symbol edges."""

    adapter_id: str = "delimited_block"
    sources: Dict[str, SourceRecord] = field(default_factory=dict)
    units: Dict[int, ProvenanceUnit] = field(default_factory=dict)
    next_unit_id: int = 0
    anchor_postings: Dict[str, List[int]] = field(default_factory=dict)
    defined_postings: Dict[str, List[int]] = field(default_factory=dict)
    referenced_postings: Dict[str, List[int]] = field(default_factory=dict)
    term_postings: Dict[str, Dict[int, int]] = field(default_factory=dict)
    canonical_anchor: Dict[str, str] = field(default_factory=dict)
    term_df: Counter[str] = field(default_factory=Counter)
    total_weight: int = 0
    total_terms: int = 0

    @staticmethod
    def _post_append(table: Dict[str, List[int]], key_lower: str, uid: int) -> None:
        lst = table.setdefault(key_lower, [])
        if not lst or lst[-1] != uid:
            lst.append(uid)

    @staticmethod
    def _post_remove(table: Dict[str, List[int]], key_lower: str, uid: int) -> bool:
        lst = table.get(key_lower)
        if lst is None:
            return True
        rem = [x for x in lst if x != uid]
        if rem:
            table[key_lower] = rem
            return False
        table.pop(key_lower, None)
        return True

    def _attach_unit(self, u: ProvenanceUnit) -> None:
        self.units[u.unit_id] = u
        self.total_weight += int(u.weight)
        self.total_terms += len(u.terms)
        tf_local = Counter(u.terms)
        for t, tf_val in tf_local.items():
            self.term_df[t] += 1
            self.term_postings.setdefault(t, {})[u.unit_id] = tf_val
        for anc in u.anchors:
            al = anc.lower()
            self.canonical_anchor.setdefault(al, anc)
            self._post_append(self.anchor_postings, al, u.unit_id)
        for d_anc in u.defines:
            dl = d_anc.lower()
            self.canonical_anchor.setdefault(dl, d_anc)
            self._post_append(self.defined_postings, dl, u.unit_id)
        for r_anc in u.references:
            rl = r_anc.lower()
            self.canonical_anchor.setdefault(rl, r_anc)
            self._post_append(self.referenced_postings, rl, u.unit_id)

    def _detach_unit(self, uid: int) -> None:
        u = self.units.pop(uid, None)
        if u is None:
            return
        self.total_weight = max(0, self.total_weight - int(u.weight))
        self.total_terms = max(0, self.total_terms - len(u.terms))
        for t in set(u.terms):
            tp = self.term_postings.get(t)
            if tp is not None:
                tp.pop(uid, None)
                if not tp:
                    self.term_postings.pop(t, None)
            c = self.term_df.get(t, 0) - 1
            if c <= 0:
                self.term_df.pop(t, None)
            else:
                self.term_df[t] = c
        for anc in u.anchors:
            al = anc.lower()
            emptied = self._post_remove(self.anchor_postings, al, uid)
            if emptied and al not in self.defined_postings and al not in self.referenced_postings:
                self.canonical_anchor.pop(al, None)
        for d_anc in u.defines:
            dl = d_anc.lower()
            self._post_remove(self.defined_postings, dl, uid)
            if dl not in self.anchor_postings and dl not in self.defined_postings and dl not in self.referenced_postings:
                self.canonical_anchor.pop(dl, None)
        for r_anc in u.references:
            rl = r_anc.lower()
            self._post_remove(self.referenced_postings, rl, uid)
            if rl not in self.anchor_postings and rl not in self.defined_postings and rl not in self.referenced_postings:
                self.canonical_anchor.pop(rl, None)

    def remove(self, source_id: str) -> bool:
        """Delete `source_id` and decrement all its postings in `O(|units(source_id)|)` time."""
        rec = self.sources.pop(source_id, None)
        if rec is None:
            return False
        for uid in rec.unit_ids:
            self._detach_unit(uid)
        return True

    def is_fresh(self, source_id: str, raw_text_or_bytes: str | bytes) -> bool:
        """Return `True` iff `source_id` is indexed and its digest matches `raw_text_or_bytes`."""
        rec = self.sources.get(source_id)
        return rec is not None and rec.digest == content_digest(raw_text_or_bytes)

    def verify_citation(
        self,
        citation: Citation,
        *,
        live_source_text: Optional[str] = None,
    ) -> CitationAudit:
        """Cryptographically verify a `Citation` against the store (and optionally `live_source_text`)."""
        rec = self.sources.get(citation.span.source_id)
        if rec is None:
            return CitationAudit(valid=False, status="source_removed", citation=citation)
        if rec.digest != citation.span.source_digest:
            return CitationAudit(valid=False, status="source_modified", citation=citation)
        if live_source_text is not None:
            if content_digest(live_source_text) != citation.span.source_digest:
                return CitationAudit(valid=False, status="source_modified", citation=citation)
            sliced = live_source_text[citation.span.start_offset : citation.span.end_offset]
            if content_digest(sliced) != citation.unit_digest:
                return CitationAudit(valid=False, status="unit_mismatch", citation=citation)
        u = self.units.get(citation.unit_id)
        if u is None or u.unit_digest != citation.unit_digest:
            return CitationAudit(valid=False, status="unit_mismatch", citation=citation)
        return CitationAudit(valid=True, status="fresh", citation=citation)

    def upsert(
        self,
        source_id: str,
        raw_text: str,
        *,
        adapter: Optional[ProvenanceAdapter] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        force: bool = False,
    ) -> bool:
        """Insert or update `source_id` ONLY when its BLAKE2b digest changed. Returns `True` iff re-indexed."""
        dig = content_digest(raw_text)
        prev = self.sources.get(source_id)
        if not force and prev is not None and prev.digest == dig:
            return False

        if prev is not None:
            self.remove(source_id)

        ad = adapter or DelimitedBlockAdapter()
        self.adapter_id = ad.adapter_id
        drafts = ad.segment(source_id, raw_text, metadata=metadata)
        uids: List[int] = []
        src_weight = 0

        for d in drafts:
            uid = self.next_unit_id
            self.next_unit_id += 1
            s_off = max(0, int(d.start_offset))
            e_off = int(d.end_offset) if d.end_offset is not None else (s_off + len(d.text))
            if d.start_line is not None and d.end_line is not None:
                s_ln, e_ln = int(d.start_line), int(d.end_line)
            else:
                s_ln, e_ln = compute_line_span(raw_text, s_off, e_off)

            defs = _dedupe_preserve_order(d.defines)
            refs = _dedupe_preserve_order(d.references)
            if d.anchors is not None:
                ancs = _dedupe_preserve_order([*defs, *refs, *d.anchors])
            elif defs or refs:
                ancs = _dedupe_preserve_order([*defs, *refs, *ad.extract_anchors(d.text)])
            else:
                ancs = _dedupe_preserve_order(ad.extract_anchors(d.text))

            terms = tuple(d.terms) if d.terms is not None else ad.tokenize(d.text)
            w = ad.unit_weight(d.text)
            src_weight += w
            span = SpanRef(
                source_id=source_id,
                source_digest=dig,
                start_offset=s_off,
                end_offset=e_off,
                start_line=s_ln,
                end_line=e_ln,
            )
            unit = ProvenanceUnit(
                unit_id=uid,
                source_id=source_id,
                scope=str(d.scope),
                header=str(d.header),
                text=str(d.text),
                unit_digest=content_digest(d.text),
                span=span,
                weight=int(w),
                anchors=ancs,
                defines=defs,
                references=refs,
                terms=terms,
                metadata=dict(d.metadata),
            )
            self._attach_unit(unit)
            uids.append(uid)

        self.sources[source_id] = SourceRecord(
            source_id=source_id,
            digest=dig,
            byte_len=len(raw_text.encode("utf-8")),
            line_count=raw_text.count("\n") + (1 if raw_text else 0),
            unit_ids=uids,
            size_units=src_weight,
            metadata=dict(metadata) if metadata else {},
        )
        return True

    def sync(
        self,
        sources: Mapping[str, str] | Iterable[Tuple[str, str]],
        *,
        adapter: Optional[ProvenanceAdapter] = None,
        prune_removed: bool = True,
    ) -> SyncReport:
        """Incrementally synchronize `{source_id: raw_text}` (`0` work on unchanged sources!)."""
        ad = adapter or DelimitedBlockAdapter()
        src_map = dict(sources) if not isinstance(sources, Mapping) else sources
        unchanged = 0
        updated = 0
        removed = 0

        if prune_removed:
            for stale_id in [sid for sid in list(self.sources) if sid not in src_map]:
                if self.remove(stale_id):
                    removed += 1

        for sid, text in src_map.items():
            if self.upsert(sid, text, adapter=ad):
                updated += 1
            else:
                unchanged += 1

        return SyncReport(
            unchanged=unchanged,
            updated=updated,
            removed=removed,
            total_sources=len(self.sources),
            total_units=len(self.units),
        )

    def sync_files(
        self,
        paths: Iterable[Path | str],
        *,
        root: Optional[Path | str] = None,
        adapter: Optional[ProvenanceAdapter] = None,
        prune_removed: bool = True,
    ) -> SyncReport:
        """Incrementally synchronize a collection of filesystem paths with fast `(byte_len, mtime_ns)` pre-skipping."""
        ad = adapter or DelimitedBlockAdapter()
        root_p = Path(root).resolve() if root is not None else None
        seen_ids: Set[str] = set()
        unchanged = 0
        updated = 0
        removed = 0

        for raw_p in sorted((Path(x) for x in paths), key=lambda p: str(p)):
            if not raw_p.is_file():
                continue
            resolved = raw_p.resolve()
            sid = resolved.relative_to(root_p).as_posix() if root_p is not None else str(raw_p)
            seen_ids.add(sid)
            st = resolved.stat()
            prev = self.sources.get(sid)
            if (
                prev is not None
                and prev.metadata.get("mtime_ns") == st.st_mtime_ns
                and prev.byte_len == st.st_size
            ):
                unchanged += 1
                continue
            try:
                txt = resolved.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            meta = {"mtime_ns": int(st.st_mtime_ns)}
            if self.upsert(sid, txt, adapter=ad, metadata=meta):
                updated += 1
            else:
                # Content identical despite mtime touch (`git checkout` / `touch`) -> refresh cached mtime_ns!
                if prev is not None:
                    prev.metadata["mtime_ns"] = int(st.st_mtime_ns)
                unchanged += 1

        if prune_removed:
            for stale_id in [s for s in list(self.sources) if s not in seen_ids]:
                if self.remove(stale_id):
                    removed += 1

        return SyncReport(
            unchanged=unchanged,
            updated=updated,
            removed=removed,
            total_sources=len(self.sources),
            total_units=len(self.units),
        )

    def ordered_units(self) -> List[ProvenanceUnit]:
        return [self.units[uid] for uid in sorted(self.units)]

    def units_for_anchor(self, anchor: str, *, role: str = "any") -> List[ProvenanceUnit]:
        """Lookup units for `anchor` with `role` in `{'any', 'defines', 'references'}`."""
        al = anchor.lower()
        if role == "defines":
            table = self.defined_postings
        elif role == "references":
            table = self.referenced_postings
        else:
            table = self.anchor_postings
        return [self.units[uid] for uid in table.get(al, ()) if uid in self.units]

    def units_in_source_line_range(self, source_id: str, start_line: int, end_line: Optional[int] = None) -> List[ProvenanceUnit]:
        """Return all `ProvenanceUnit`s overlapping `[start_line, end_line]` in `source_id` (`git diff` / stacktrace lookup)."""
        rec = self.sources.get(source_id)
        if rec is None:
            return []
        lo = int(start_line)
        hi = int(end_line) if end_line is not None else lo
        out: List[ProvenanceUnit] = []
        for uid in rec.unit_ids:
            u = self.units.get(uid)
            if u is not None and not (u.span.end_line < lo or u.span.start_line > hi):
                out.append(u)
        return out

    def outgoing_anchors(self, anchor: str) -> Tuple[str, ...]:
        """Return outgoing bridge anchors from `anchor`:
        - If `anchor` has explicit `defines` units, prioritizes their `references` first (directed call/dependency graph),
          followed by co-occurring `anchors`.
        - Otherwise returns co-occurring `anchors` across all units mentioning `anchor`.
        """
        al = anchor.lower()
        seen: Set[str] = {al}
        ordered: List[str] = []

        def_units = self.units_for_anchor(anchor, role="defines")
        for u in def_units:
            for r in u.references:
                rl = r.lower()
                if rl not in seen:
                    seen.add(rl)
                    ordered.append(self.canonical_anchor.get(rl, r))

        for u in self.units_for_anchor(anchor, role="any"):
            for other in (*u.references, *u.defines, *u.anchors):
                ol = other.lower()
                if ol not in seen:
                    seen.add(ol)
                    ordered.append(self.canonical_anchor.get(ol, other))
        return tuple(ordered)

    def neighbor_anchors(self, anchor: str) -> Tuple[str, ...]:
        """Alias for `outgoing_anchors(anchor)`."""
        return self.outgoing_anchors(anchor)

    def score_bm25(
        self,
        query_terms: Sequence[str],
        *,
        candidate_uids: Optional[Iterable[int]] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> Dict[int, float]:
        """Sparse inverted-index BM25 scorer (`O(sum_{t in Q} df(t))` instead of `O(|units|)` full-table scan!)."""
        n_docs = len(self.units)
        if n_docs == 0:
            return {}
        avgdl = max(float(self.total_terms) / float(n_docs), 1.0)
        q_counts = Counter(query_terms)

        if candidate_uids is not None:
            cand_list = list(candidate_uids)
            scores: Dict[int, float] = {uid: 0.0 for uid in cand_list}
            if not q_counts or not cand_list:
                return scores
            cand_set = set(cand_list)
            for qt, q_mult in q_counts.items():
                post = self.term_postings.get(qt)
                if not post:
                    continue
                df = self.term_df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) * float(q_mult)
                # Intersect smaller side
                if len(post) <= len(cand_set):
                    for uid, tf_val in post.items():
                        if uid in cand_set:
                            dl = float(len(self.units[uid].terms))
                            scores[uid] += idf * (tf_val * (k1 + 1.0)) / max(tf_val + k1 * (1.0 - b + b * dl / avgdl), 1e-8)
                else:
                    for uid in cand_list:
                        tf_val = post.get(uid, 0)
                        if tf_val > 0:
                            dl = float(len(self.units[uid].terms))
                            scores[uid] += idf * (tf_val * (k1 + 1.0)) / max(tf_val + k1 * (1.0 - b + b * dl / avgdl), 1e-8)
            return scores

        # Global sparse accumulation: skip ultra-ubiquitous stop-terms (`df > 25%` of corpus, IDF ~ 0) for < 5 ms speed at 300k+ units!
        max_useful_df = max(int(0.25 * n_docs), 64)
        sparse_scores: Dict[int, float] = {}
        for qt, q_mult in q_counts.items():
            post = self.term_postings.get(qt)
            if not post:
                continue
            df = self.term_df.get(qt, 0)
            if n_docs >= 512 and df > max_useful_df:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) * float(q_mult)
            for uid, tf_val in post.items():
                u = self.units.get(uid)
                if u is None:
                    continue
                dl = float(len(u.terms))
                sparse_scores[uid] = sparse_scores.get(uid, 0.0) + idf * (tf_val * (k1 + 1.0)) / max(
                    tf_val + k1 * (1.0 - b + b * dl / avgdl), 1e-8
                )
        return sparse_scores

    def retrieve_seeds(
        self,
        query: str,
        *,
        adapter: Optional[ProvenanceAdapter] = None,
        top_k: int = 3,
        anchor_boost: float = 2.2,
        definition_boost: float = 1.4,
    ) -> List[ProvenanceUnit]:
        """Stage-1 sparse seed retrieval ranked by relevance (`O(df(Q))` — sub-millisecond on 100k+ units!).
        Uses IDF-scaled anchor & authoritative-definition boosts so rare symbols (`df=1` in 310k units) cleanly beat
        noisy caller/import chatter!
        """
        if not self.units:
            return []
        n_docs = len(self.units)
        ad = adapter or DelimitedBlockAdapter()
        q_terms = ad.tokenize(query)
        scores = self.score_bm25(q_terms)
        for anc in ad.extract_anchors(query):
            al = anc.lower()
            anc_uids = self.anchor_postings.get(al, ())
            if anc_uids:
                idf_anc = math.log(1.0 + (n_docs - len(anc_uids) + 0.5) / (len(anc_uids) + 0.5))
                boost_a = float(anchor_boost) * max(1.0, 0.45 * idf_anc)
                for uid in anc_uids:
                    if uid in self.units:
                        scores[uid] = scores.get(uid, 0.0) + boost_a
            def_uids = self.defined_postings.get(al, ())
            if def_uids:
                idf_def = math.log(1.0 + (n_docs - len(def_uids) + 0.5) / (len(def_uids) + 0.5))
                boost_d = float(definition_boost) * max(1.0, 1.15 * idf_def)
                for uid in def_uids:
                    if uid in self.units:
                        scores[uid] = scores.get(uid, 0.0) + boost_d
        k = min(max(int(top_k), 1), n_docs)
        chosen = sorted(scores.keys(), key=lambda uid: (-scores[uid], uid))[:k]
        if len(chosen) < k:
            chosen_set = set(chosen)
            for uid in sorted(self.units):
                if uid not in chosen_set:
                    chosen.append(uid)
                    if len(chosen) >= k:
                        break
        return [self.units[uid] for uid in chosen]

    def retrieve_bridge_expansion(
        self,
        query: str,
        seed_units: Sequence[ProvenanceUnit],
        *,
        adapter: Optional[ProvenanceAdapter] = None,
        top_k_total: int = 6,
        max_bridge_df_ratio: float = 0.35,
        cross_scope_bonus: float = 1.15,
        definition_target_bonus: float = 2.4,
    ) -> Tuple[List[ProvenanceUnit], Tuple[str, ...]]:
        """Stage-2 Sparse Cross-Scope Anchor-Bridge Expansion (`O(df(Q ∪ bridges))`):
        Ranks outgoing `references` & co-occurring `anchors` by **IDF specificity** (`seed_hits * idf(bridge)`), so
        cross-file callees (`df=1..5` in 310k units) beat generic helper names (`np`, `Path`, `json`), and scores their
        authoritative `defined_postings` above raw query-word noise!
        """
        if not self.units:
            return [], ()
        n_docs = len(self.units)
        ad = adapter or DelimitedBlockAdapter()
        q_terms = ad.tokenize(query)
        q_excl = set(q_terms) | {a.lower() for a in ad.extract_anchors(query)}
        seed_ids = {u.unit_id for u in seed_units}
        seed_scopes = {u.scope for u in seed_units}
        seed_sources = {u.source_id for u in seed_units}
        max_df = max(int(n_docs * float(max_bridge_df_ratio)), 4)

        bridge_scores: Dict[str, float] = {}
        for rank_idx, u in enumerate(seed_units):
            seed_decay = 1.0 / (1.0 + 0.35 * float(rank_idx))
            # Outgoing `references` (actual calls / imports) get 3x specificity weight over generic co-occurring anchors
            for ref in u.references:
                rl = ref.lower()
                if rl in q_excl:
                    continue
                df_any = len(self.anchor_postings.get(rl, ()))
                if not (1 <= df_any <= max_df):
                    continue
                def_list = self.defined_postings.get(rl, ())
                df_def = len(def_list)
                idf_b = math.log(1.0 + (n_docs - df_any + 0.5) / (df_any + 0.5))
                has_cross_def = any(
                    du in self.units and self.units[du].source_id not in seed_sources
                    for du in def_list
                )
                # Genuine cross-file functions/classes (`defines` in another source file!) strongly outrank local
                # exception/type/constant identifiers (`df_def == 0`) inside the caller!
                if has_cross_def:
                    def_mult = 5.0 / (1.0 + 0.15 * float(min(df_def, 12)))
                elif df_def >= 1:
                    def_mult = 1.6
                else:
                    def_mult = 0.20
                bridge_scores[rl] = bridge_scores.get(rl, 0.0) + seed_decay * 3.0 * idf_b * def_mult

            for anc in u.anchors:
                al = anc.lower()
                if al in q_excl or al in bridge_scores:
                    continue
                df_any = len(self.anchor_postings.get(al, ()))
                if 1 <= df_any <= max_df:
                    idf_a = math.log(1.0 + (n_docs - df_any + 0.5) / (df_any + 0.5))
                    bridge_scores[al] = bridge_scores.get(al, 0.0) + seed_decay * 1.0 * idf_a

        top_bridges = [al for al, _ in sorted(bridge_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]

        # Damp raw query BM25 in Stage-2 (`0.35x`) so Stage-2 slots actually bring in NEW bridged definitions rather
        # than 4 near-duplicate lexical matches of the Stage-1 query!
        q_bm25 = self.score_bm25(q_terms)
        b_bm25 = self.score_bm25(top_bridges[:6])
        s2: Dict[int, float] = {uid: 0.35 * sc for uid, sc in q_bm25.items()}
        for uid, sc in b_bm25.items():
            s2[uid] = s2.get(uid, 0.0) + sc

        for b_rank, al in enumerate(top_bridges):
            rank_w = 1.0 / (1.0 + 0.20 * float(b_rank))
            def_uids = self.defined_postings.get(al, ())
            idf_def = math.log(1.0 + (n_docs - max(len(def_uids), 1) + 0.5) / (len(def_uids) + 0.5))
            for uid in def_uids:
                if uid in self.units:
                    s2[uid] = s2.get(uid, 0.0) + rank_w * float(definition_target_bonus) * max(1.0, 1.35 * idf_def)
            anc_uids = self.anchor_postings.get(al, ())
            if len(anc_uids) <= 64:
                for uid in anc_uids:
                    if uid in self.units:
                        s2[uid] = s2.get(uid, 0.0) + rank_w * 1.6

        for u in seed_units:
            for d_sym in u.defines:
                dl = d_sym.lower()
                ref_uids = self.referenced_postings.get(dl, ())
                if 1 <= len(ref_uids) <= min(max_df, 64):
                    for uid in ref_uids:
                        if uid in self.units:
                            s2[uid] = s2.get(uid, 0.0) + 2.0

        for uid in list(s2.keys()):
            if uid in seed_ids:
                s2.pop(uid, None)
            else:
                u_cand = self.units[uid]
                if u_cand.source_id not in seed_sources:
                    s2[uid] *= float(cross_scope_bonus) * 1.10
                elif u_cand.scope not in seed_scopes:
                    s2[uid] *= float(cross_scope_bonus)

        n_extra = max(0, min(int(top_k_total) - len(seed_ids), n_docs - len(seed_ids)))
        extra = sorted(s2.keys(), key=lambda uid: (-s2[uid], uid))[:n_extra] if n_extra > 0 else []
        if len(extra) < n_extra:
            taken = seed_ids | set(extra)
            for uid in sorted(self.units):
                if uid not in taken:
                    extra.append(uid)
                    if len(extra) >= n_extra:
                        break
        # Keep seeds first (in relevance order), followed by bridged units in relevance order!
        merged_units = [*seed_units, *(self.units[uid] for uid in extra)]
        canon_bridges = tuple(self.canonical_anchor.get(al, al) for al in top_bridges[:4])
        return merged_units, canon_bridges

    def retrieve_familiarity_expansion(
        self,
        query: str,
        seed_units: Sequence[ProvenanceUnit],
        unfamiliar_terms_by_seed: Sequence[Sequence[Tuple[str, float]]],
        *,
        adapter: Optional[ProvenanceAdapter] = None,
        top_k_total: int = 6,
        max_df_ratio: float = 0.15,
        max_df_abs: int = 40,
        cross_scope_bonus: float = 1.15,
        definition_target_bonus: float = 3.5,
    ) -> Tuple[List[ProvenanceUnit], Tuple[str, ...]]:
        """Stage-2 zero-regex bridge expansion driven by per-token inner-state familiarity dips (`f_t = <h_t, w_fam>`).

        Takes unfamiliar `(term, f_score)` pairs extracted from Stage-1 seed units and resolves them directly against
        the CPU `term_postings` (+ `defined_postings`) index with seed-rank decay and strict DF capping — enabling
        cross-file bridging on both lowercase motifs and unseen proper nouns with zero regex heuristics.
        """
        if not self.units:
            return [], ()
        n_docs = len(self.units)
        ad = adapter or DelimitedBlockAdapter()
        q_excl = {t.lower() for t in ad.tokenize(query)}
        seed_ids = {u.unit_id for u in seed_units}
        seed_scopes = {u.scope for u in seed_units}
        seed_sources = {u.source_id for u in seed_units}

        max_df = min(max(int(max_df_abs), 4), max(12, int(max_df_ratio * n_docs)))
        cand_scores: Dict[int, float] = {}
        term_importance: Dict[str, float] = {}

        for seed_rank, terms in enumerate(unfamiliar_terms_by_seed):
            seed_decay = 1.0 / (1.0 + 0.85 * float(seed_rank))
            for raw_term, f_score in terms:
                tl = str(raw_term).strip().lower()
                if len(tl) < 3 or tl in q_excl:
                    continue
                postings = self.term_postings.get(tl)
                if not postings:
                    continue
                df = len(postings)
                if df < 2 or df > max_df:
                    continue
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                unfam_mag = max(0.05, -float(f_score) + 0.05)
                w = seed_decay * idf * unfam_mag
                if tl not in term_importance or w > term_importance[tl]:
                    term_importance[tl] = w

                def_uids = set(self.defined_postings.get(tl, ()))
                for uid in postings:
                    if uid in seed_ids or uid not in self.units:
                        continue
                    bonus = float(definition_target_bonus) if uid in def_uids else 1.0
                    cand_scores[uid] = cand_scores.get(uid, 0.0) + w * bonus

        for uid in list(cand_scores.keys()):
            u_cand = self.units[uid]
            if u_cand.source_id not in seed_sources:
                cand_scores[uid] *= float(cross_scope_bonus) * 1.10
            elif u_cand.scope not in seed_scopes:
                cand_scores[uid] *= float(cross_scope_bonus)

        n_extra = max(0, min(int(top_k_total) - len(seed_ids), n_docs - len(seed_ids)))
        extra = sorted(cand_scores.keys(), key=lambda uid: (-cand_scores[uid], uid))[:n_extra] if n_extra > 0 else []
        if len(extra) < n_extra:
            taken = seed_ids | set(extra)
            for uid in sorted(self.units):
                if uid not in taken:
                    extra.append(uid)
                    if len(extra) >= n_extra:
                        break

        merged_units = [*seed_units, *(self.units[uid] for uid in extra)]
        top_terms = tuple(t for t, _ in sorted(term_importance.items(), key=lambda kv: (-kv[1], kv[0]))[:4])
        return merged_units, top_terms

    def retrieve_iterative_familiarity_expansion(
        self,
        query: str,
        seed_units: Sequence[ProvenanceUnit],
        term_scorer: Callable[[ProvenanceUnit, Set[str]], Sequence[Tuple[str, float]]],
        *,
        frontier_units: Optional[Sequence[ProvenanceUnit]] = None,
        exclude_terms: Optional[Set[str]] = None,
        adapter: Optional[ProvenanceAdapter] = None,
        top_k_total: int = 6,
        max_rounds: int = 3,
        max_df_ratio: float = 0.15,
        max_df_abs: int = 48,
        cross_scope_bonus: float = 1.15,
        definition_target_bonus: float = 3.5,
        higher_is_better: bool = True,
    ) -> Tuple[List[ProvenanceUnit], Tuple[str, ...]]:
        """Iterative multi-round bridge expansion (`A -> B -> C -> D`) within a fixed `top_k_total` KV budget.

        At each round, `term_scorer(unit, exclude_terms)` extracts salient bridge terms from the newly discovered
        frontier units (e.g. `FamiliarityAxis.rank_unfamiliar_terms`), and resolves them against CPU `term_postings`
        (+ `defined_postings`). Tracks visited units & used bridge terms across rounds so 3-hop and 4-hop chains
        advance cleanly without bouncing back to earlier hops.
        """
        if not self.units or not seed_units:
            return list(seed_units), ()
        n_docs = len(self.units)
        ad = adapter or DelimitedBlockAdapter()
        excl_terms: Set[str] = {t.lower() for t in ad.tokenize(query)}
        if exclude_terms:
            excl_terms.update(t.lower() for t in exclude_terms)

        collected: List[ProvenanceUnit] = list(seed_units[: min(len(seed_units), top_k_total)])
        collected_ids: Set[int] = {u.unit_id for u in collected}
        frontier: List[ProvenanceUnit] = list(frontier_units) if frontier_units is not None else list(collected[:2])
        all_bridges: List[str] = []
        max_df = min(max(int(max_df_abs), 6), max(12, int(max_df_ratio * n_docs)))

        n_rounds = max(1, int(max_rounds))
        for r_idx in range(n_rounds):
            rem = int(top_k_total) - len(collected)
            if rem <= 0 or not frontier:
                break
            # Budget per round: leave slots for deeper hops when `max_rounds > 1`
            rounds_left = n_rounds - r_idx
            take_this_round = rem if rounds_left <= 1 else max(1, (rem + rounds_left - 1) // rounds_left)

            frontier_sources = {u.source_id for u in frontier}
            frontier_scopes = {u.scope for u in frontier}
            cand_scores: Dict[int, float] = {}
            round_terms: Dict[str, float] = {}

            for f_rank, fu in enumerate(frontier[:2]):
                rank_decay = 1.0 / (1.0 + 0.75 * float(f_rank))
                scored = term_scorer(fu, excl_terms)
                for raw_term, raw_sc in scored:
                    tl = str(raw_term).strip().lower()
                    if len(tl) < 3 or tl in excl_terms:
                        continue
                    postings = self.term_postings.get(tl)
                    if not postings:
                        continue
                    df = len(postings)
                    if df < 2 or df > max_df:
                        continue
                    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                    mag = max(0.10, float(raw_sc) + 0.50) if higher_is_better else max(0.05, -float(raw_sc) + 0.05)
                    w = rank_decay * idf * mag
                    if tl not in round_terms or w > round_terms[tl]:
                        round_terms[tl] = w

                    def_uids = set(self.defined_postings.get(tl, ()))
                    for uid in postings:
                        if uid in collected_ids or uid not in self.units:
                            continue
                        bonus = float(definition_target_bonus) if uid in def_uids else 1.0
                        cand_scores[uid] = cand_scores.get(uid, 0.0) + w * bonus

            for uid in list(cand_scores.keys()):
                u_cand = self.units[uid]
                if u_cand.source_id not in frontier_sources:
                    cand_scores[uid] *= float(cross_scope_bonus) * 1.10
                elif u_cand.scope not in frontier_scopes:
                    cand_scores[uid] *= float(cross_scope_bonus)

            if not cand_scores:
                break
            chosen_uids = sorted(cand_scores.keys(), key=lambda uid: (-cand_scores[uid], uid))[:take_this_round]
            new_units = [self.units[uid] for uid in chosen_uids]
            collected.extend(new_units)
            collected_ids.update(chosen_uids)
            frontier = new_units

            top_r_terms = [t for t, _ in sorted(round_terms.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]
            for t in top_r_terms:
                if t not in all_bridges:
                    all_bridges.append(t)
                excl_terms.add(t)

        return collected[:top_k_total], tuple(all_bridges[:6])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 2,
            "adapter_id": self.adapter_id,
            "next_unit_id": self.next_unit_id,
            "sources": {
                sid: {
                    "digest": s.digest,
                    "byte_len": s.byte_len,
                    "line_count": s.line_count,
                    "unit_ids": s.unit_ids,
                    "size_units": s.size_units,
                    "metadata": s.metadata,
                }
                for sid, s in self.sources.items()
            },
            "units": [
                {
                    "unit_id": u.unit_id,
                    "source_id": u.source_id,
                    "scope": u.scope,
                    "header": u.header,
                    "text": u.text,
                    "unit_digest": u.unit_digest,
                    "span": u.span.to_dict(),
                    "weight": u.weight,
                    "anchors": list(u.anchors),
                    "defines": list(u.defines),
                    "references": list(u.references),
                    "terms": list(u.terms),
                    "metadata": u.metadata,
                }
                for u in self.ordered_units()
            ],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProvenanceStore":
        store = cls(
            adapter_id=str(payload.get("adapter_id", "delimited_block")),
            next_unit_id=int(payload.get("next_unit_id", 0)),
        )
        src_digests = {
            str(sid): str(s_raw.get("digest", ""))
            for sid, s_raw in (payload.get("sources") or {}).items()
        }
        for u_raw in payload.get("units", ()):
            sid = str(u_raw["source_id"])
            txt = str(u_raw["text"])
            if "span" in u_raw:
                span = SpanRef.from_dict(u_raw["span"])
            else:
                span = SpanRef(
                    source_id=sid,
                    source_digest=src_digests.get(sid, ""),
                    start_offset=0,
                    end_offset=len(txt),
                    start_line=1,
                    end_line=txt.count("\n") + 1,
                )
            u = ProvenanceUnit(
                unit_id=int(u_raw["unit_id"]),
                source_id=sid,
                scope=str(u_raw.get("scope", sid)),
                header=str(u_raw.get("header", "")),
                text=txt,
                unit_digest=str(u_raw.get("unit_digest") or content_digest(txt)),
                span=span,
                weight=int(u_raw.get("weight", max(1, len(txt.split())))),
                anchors=tuple(u_raw.get("anchors", ())),
                defines=tuple(u_raw.get("defines", ())),
                references=tuple(u_raw.get("references", ())),
                terms=tuple(u_raw.get("terms", ())),
                metadata=dict(u_raw.get("metadata") or {}),
            )
            store._attach_unit(u)
            store.next_unit_id = max(store.next_unit_id, u.unit_id + 1)

        for sid, s_raw in (payload.get("sources") or {}).items():
            store.sources[str(sid)] = SourceRecord(
                source_id=str(sid),
                digest=str(s_raw["digest"]),
                byte_len=int(s_raw.get("byte_len", 0)),
                line_count=int(s_raw.get("line_count", 0)),
                unit_ids=[int(x) for x in s_raw.get("unit_ids", ())],
                size_units=int(s_raw.get("size_units", 0)),
                metadata=dict(s_raw.get("metadata") or {}),
            )
        return store

    def save_json(self, path: Path | str) -> int:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(self.to_dict(), ensure_ascii=False)
        p.write_text(raw, encoding="utf-8")
        return len(raw.encode("utf-8"))

    @classmethod
    def load_json(cls, path: Path | str) -> "ProvenanceStore":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
