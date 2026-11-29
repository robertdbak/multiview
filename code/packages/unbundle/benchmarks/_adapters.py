"""Stdlib-only domain adapters for standalone `unbundle` benchmarks (`_adapters.py`).

Provides three zero-dependency `ProvenanceAdapter` implementations built strictly on Python's
standard library (`ast`, `re`) and `unbundle`:
  1. `CodebaseProvenanceAdapter` — Python `ast` (`FunctionDef`, `AsyncFunctionDef`, `ClassDef`)
     `defines` + call/name `references`, plus structural regex declarations/calls for `.rs`/`.ts`/`.js`/`.go`,
     and Markdown delegation for `.md`.
  2. `MarkdownSectionAdapter` — `#` ATX headings as `defines`, inline backticked identifiers as `references`.
  3. `ProseNarrativeAdapter` — Intact paragraph blocks + mid-sentence capitalized-noun regex baseline.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import re
from typing import Any, List, Mapping, Optional, Sequence, Set, Tuple

from unbundle import (
    DelimitedBlockAdapter,
    DraftUnit,
    ProvenanceUnit,
    default_extract_anchors,
    default_tokenize,
)

_PY_BUILTINS: Set[str] = {
    "abs", "all", "any", "bool", "bytes", "callable", "chr", "classmethod", "complex",
    "dict", "dir", "divmod", "enumerate", "Exception", "False", "filter", "float",
    "format", "frozenset", "getattr", "hasattr", "hash", "hex", "id", "int", "isinstance",
    "issubclass", "iter", "KeyError", "len", "list", "map", "max", "min", "next", "None",
    "NotImplementedError", "object", "oct", "open", "ord", "pow", "print", "property",
    "range", "repr", "reversed", "round", "RuntimeError", "self", "set", "setattr",
    "slice", "sorted", "staticmethod", "StopIteration", "str", "sum", "super", " True",
    "True", "tuple", "type", "TypeError", "ValueError", "vars", "zip",
}

_POLYGLOT_DECL_RE = re.compile(
    r"(?m)^[ \t]*(?:pub(?:\([^)]*\))?\s+|export\s+|default\s+|async\s+)*"
    r"(?:fn|struct|enum|trait|function|class|interface|type|func(?:\s*\([^)]*\))?)\s+"
    r"([A-Za-z_][A-Za-z0-9_]{2,})\b"
)
_CALL_SITE_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,})\s*\(")
_POLYGLOT_STOP: Set[str] = {
    "if", "for", "while", "switch", "match", "return", "catch", "sizeof", "typeof",
    "new", "some", "ok", "err", "vec", "fmt", "console", "log", "println", "make", "len",
}


def _line_start_offsets(raw_text: str) -> List[int]:
    offs = [0]
    for ln in raw_text.splitlines(keepends=True):
        offs.append(offs[-1] + len(ln))
    return offs


@dataclass
class MarkdownSectionAdapter:
    """`ProvenanceAdapter` splitting Markdown on `#` headings (`defines`) and backticks (`references`)."""

    adapter_id: str = "markdown_section"
    abstain_text: str = "ABSTAIN: Insufficient evidence in provided sources."
    max_section_words: int = 400

    def extract_anchors(self, text: str) -> Tuple[str, ...]:
        bt = [m.strip() for m in re.findall(r"`([A-Za-z0-9_.:/-]{2,64})`", text)]
        return tuple(dict.fromkeys([*bt, *default_extract_anchors(text)]))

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
        if not raw_text.strip():
            return ()
        meta = dict(metadata) if metadata else {}
        heading_re = re.compile(r"(?m)^(#{1,6})\s+(.+?)\s*$")
        matches = list(heading_re.finditer(raw_text))
        if not matches:
            fallback = DelimitedBlockAdapter(target_weight=self.max_section_words)
            return fallback.segment(source_id, raw_text, metadata=metadata)

        units: List[DraftUnit] = []
        if matches[0].start() > 0 and raw_text[: matches[0].start()].strip():
            pre = raw_text[: matches[0].start()]
            l_trim = len(pre) - len(pre.lstrip())
            r_trim = len(pre.rstrip())
            seg = raw_text[l_trim:r_trim]
            refs = tuple(dict.fromkeys(re.findall(r"`([A-Za-z_][A-Za-z0-9_]{2,64})`", seg)))
            units.append(
                DraftUnit(
                    text=seg,
                    scope=f"{source_id}:lead",
                    header=source_id,
                    start_offset=l_trim,
                    end_offset=r_trim,
                    defines=(),
                    references=refs,
                    terms=self.tokenize(seg),
                    metadata=meta,
                )
            )

        for idx, m in enumerate(matches):
            s_raw = m.start()
            e_raw = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
            chunk = raw_text[s_raw:e_raw]
            r_trim = len(chunk.rstrip())
            e_off = s_raw + r_trim
            seg = raw_text[s_raw:e_off]
            if not seg.strip():
                continue
            raw_hdr = m.group(2).strip()
            clean_hdr = re.sub(r"[`*_#\[\]()]", " ", raw_hdr).strip()
            bt_hdr = re.findall(r"`([A-Za-z_][A-Za-z0-9_]{2,64})`", raw_hdr)
            defs = tuple(
                dict.fromkeys(
                    x for x in [clean_hdr, *bt_hdr, *default_extract_anchors(raw_hdr)] if len(x) >= 2
                )
            )
            body = seg[len(m.group(0)) :]
            refs = tuple(
                dict.fromkeys(
                    r
                    for r in re.findall(r"`([A-Za-z_][A-Za-z0-9_]{2,64})`", body)
                    if r.lower() not in {d.lower() for d in defs}
                )
            )
            units.append(
                DraftUnit(
                    text=seg,
                    scope=f"{source_id}:{clean_hdr or idx + 1}",
                    header=f"{source_id}::{clean_hdr or idx + 1}",
                    start_offset=s_raw,
                    end_offset=e_off,
                    defines=defs,
                    references=refs,
                    terms=self.tokenize(seg),
                    metadata=meta,
                )
            )
        return units

    def format_query(self, units: Sequence[ProvenanceUnit], query: str) -> str:
        joined = "\n\n".join(f"[{u.span.format_locator()} | {u.header}]\n{u.text}" for u in units)
        return f"Sources:\n{joined}\n\nQuery: {query}\nAnswer:"

    def is_abstention(self, output_text: str) -> bool:
        low = output_text.lower()
        return "abstain" in low or "insufficient evidence" in low or "not stated" in low


@dataclass
class CodebaseProvenanceAdapter:
    """Stdlib-only codebase `ProvenanceAdapter` for Python (`ast`) and `.rs`/`.ts`/`.js`/`.go`/`.md`."""

    adapter_id: str = "codebase_ast"
    abstain_text: str = "ABSTAIN: Insufficient evidence in provided sources."
    _md_adapter: MarkdownSectionAdapter = field(default_factory=MarkdownSectionAdapter, repr=False)
    _fallback: DelimitedBlockAdapter = field(default_factory=lambda: DelimitedBlockAdapter(target_weight=260), repr=False)

    def extract_anchors(self, text: str) -> Tuple[str, ...]:
        idents = re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b", text)
        out: List[str] = []
        seen: Set[str] = set()
        for tok in (*default_extract_anchors(text), *idents):
            tl = tok.lower()
            if len(tl) >= 3 and tok not in _PY_BUILTINS and tl not in seen:
                seen.add(tl)
                out.append(tok)
        return tuple(out)

    def tokenize(self, text: str) -> Tuple[str, ...]:
        return default_tokenize(text)

    def unit_weight(self, text: str) -> int:
        return max(1, len(text.split()))

    def _segment_python(self, source_id: str, raw_text: str, meta: Mapping[str, Any]) -> Sequence[DraftUnit]:
        try:
            tree = ast.parse(raw_text)
        except SyntaxError:
            return self._fallback.segment(source_id, raw_text, metadata=meta)

        offs = _line_start_offsets(raw_text)
        units: List[DraftUnit] = []
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            first_line = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", ()))])
            end_line = getattr(node, "end_lineno", None) or node.lineno
            s_off = offs[max(0, first_line - 1)]
            e_raw = offs[min(len(offs) - 1, end_line)]
            seg = raw_text[s_off:e_raw].rstrip("\r\n")
            e_off = s_off + len(seg)
            if not seg.strip():
                continue

            defs: List[str] = [node.name]
            if isinstance(node, ast.ClassDef):
                for sub_n in node.body:
                    if isinstance(sub_n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not sub_n.name.startswith("__"):
                        defs.append(sub_n.name)
            def_lower = {d.lower() for d in defs}

            local_vars: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.arg):
                    local_vars.add(sub.arg)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    local_vars.add(sub.id)

            call_refs: List[str] = []
            name_refs: List[str] = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        fn_name = sub.func.id
                        if len(fn_name) >= 3 and fn_name not in _PY_BUILTINS and fn_name.lower() not in def_lower:
                            call_refs.append(fn_name)
                    elif isinstance(sub.func, ast.Attribute):
                        attr = sub.func.attr
                        if len(attr) >= 3 and attr not in _PY_BUILTINS and attr.lower() not in def_lower:
                            call_refs.append(attr)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    nm = sub.id
                    if (
                        len(nm) >= 3
                        and nm not in _PY_BUILTINS
                        and nm not in local_vars
                        and nm.lower() not in def_lower
                    ):
                        name_refs.append(nm)

            refs = tuple(dict.fromkeys([*call_refs, *name_refs]))
            units.append(
                DraftUnit(
                    text=seg,
                    scope=f"{source_id}:{node.name}",
                    header=f"{source_id}::{node.name}",
                    start_offset=s_off,
                    end_offset=e_off,
                    defines=tuple(dict.fromkeys(defs)),
                    references=refs,
                    terms=self.tokenize(seg),
                    metadata=meta,
                )
            )

        if units:
            return units
        return self._fallback.segment(source_id, raw_text, metadata=meta)

    def _segment_polyglot(self, source_id: str, raw_text: str, meta: Mapping[str, Any]) -> Sequence[DraftUnit]:
        matches = list(_POLYGLOT_DECL_RE.finditer(raw_text))
        if not matches:
            return self._fallback.segment(source_id, raw_text, metadata=meta)

        units: List[DraftUnit] = []
        for idx, m in enumerate(matches):
            s_off = m.start()
            e_raw = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
            seg = raw_text[s_off:e_raw].rstrip("\r\n")
            e_off = s_off + len(seg)
            if not seg.strip():
                continue
            sym = m.group(1)
            calls = [
                c
                for c in _CALL_SITE_RE.findall(seg)
                if c != sym and c.lower() not in _POLYGLOT_STOP and len(c) >= 3
            ]
            units.append(
                DraftUnit(
                    text=seg,
                    scope=f"{source_id}:{sym}",
                    header=f"{source_id}::{sym}",
                    start_offset=s_off,
                    end_offset=e_off,
                    defines=(sym,),
                    references=tuple(dict.fromkeys(calls)),
                    terms=self.tokenize(seg),
                    metadata=meta,
                )
            )
        return units or self._fallback.segment(source_id, raw_text, metadata=meta)

    def segment(
        self,
        source_id: str,
        raw_text: str,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Sequence[DraftUnit]:
        if not raw_text.strip():
            return ()
        meta = dict(metadata) if metadata else {}
        low = source_id.lower()
        if low.endswith(".py"):
            return self._segment_python(source_id, raw_text, meta)
        if low.endswith(".md"):
            return self._md_adapter.segment(source_id, raw_text, metadata=meta)
        if low.endswith((".rs", ".ts", ".tsx", ".js", ".jsx", ".go")):
            return self._segment_polyglot(source_id, raw_text, meta)
        return self._fallback.segment(source_id, raw_text, metadata=meta)

    def format_query(self, units: Sequence[ProvenanceUnit], query: str) -> str:
        joined = "\n\n".join(f"# {u.span.format_locator()} ({u.header})\n{u.text}" for u in units)
        return f"{joined}\n\n# Query: {query}\n# Answer:"

    def is_abstention(self, output_text: str) -> bool:
        low = output_text.lower()
        return "abstain" in low or "insufficient evidence" in low or "not stated" in low


_SENTENCE_INIT_STOP: Set[str] = {
    "the", "when", "whenever", "after", "before", "during", "while", "inside", "behind",
    "beneath", "under", "above", "along", "across", "near", "every", "later", "meanwhile",
    "however", "although", "because", "since", "until", "deep", "workers", "crews", "archive",
    "what", "where", "which", "who", "whose", "whom", "how", "why", "this", "that", "these", "those",
}


@dataclass
class ProseNarrativeAdapter:
    """Paragraph-preserving prose adapter with a capitalized-noun regex anchor baseline for comparison."""

    target_words: int = 250
    min_split_words: int = 80
    adapter_id: str = "prose_narrative"
    abstain_text: str = "ABSTAIN: Not stated in the provided excerpts."

    def extract_anchors(self, text: str) -> Tuple[str, ...]:
        out: List[str] = []
        seen: Set[str] = set()
        # 1. Multi-word capitalized phrases anywhere in the passage
        for m in re.finditer(r"\b[A-Z][a-z]{1,24}(?:\s+[A-Z][a-z]{1,24})+\b", text):
            phrase = m.group(0)
            first_w = phrase.split()[0].lower()
            if first_w in _SENTENCE_INIT_STOP:
                rest = " ".join(phrase.split()[1:])
                if len(rest) >= 3 and rest.lower() not in seen:
                    seen.add(rest.lower())
                    out.append(rest)
            elif phrase.lower() not in seen:
                seen.add(phrase.lower())
                out.append(phrase)

        # 2. Mid-sentence capitalized proper nouns (not sentence-initial)
        for m in re.finditer(r"(?<=[a-z0-9,;:\-\—\(\"]\s)([A-Z][a-z]{2,24})\b", text):
            w = m.group(1)
            wl = w.lower()
            if wl not in _SENTENCE_INIT_STOP and wl not in seen:
                seen.add(wl)
                out.append(w)
        return tuple(out)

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
        blk = DelimitedBlockAdapter(
            target_weight=self.target_words,
            min_split_weight=self.min_split_words,
            adapter_id=self.adapter_id,
            abstain_text=self.abstain_text,
        )
        raw_units = blk.segment(source_id, raw_text, metadata=metadata)
        return tuple(
            DraftUnit(
                text=u.text,
                scope=u.scope,
                header=u.header,
                start_offset=u.start_offset,
                end_offset=u.end_offset,
                anchors=self.extract_anchors(u.text),
                terms=self.tokenize(u.text),
                metadata=u.metadata,
            )
            for u in raw_units
        )

    def format_query(self, units: Sequence[ProvenanceUnit], query: str) -> str:
        joined = "\n\n".join(f"[{u.header}]\n{u.text}" for u in units)
        return (
            f"Excerpts:\n{joined}\n\n"
            f"Question: {query}\n"
            f"If not stated in the excerpts, reply '{self.abstain_text}'.\n"
            f"Answer:"
        )

    def is_abstention(self, output_text: str) -> bool:
        low = output_text.lower()
        return (
            "abstain" in low
            or "not stated" in low
            or "not mentioned" in low
            or "insufficient evidence" in low
        )
