// Architecture & Design Decisions: `unbundle` Standalone Calculus
// Compile: typst compile unbundle/architecture.typ unbundle/architecture.pdf

#set document(
  title: "unbundle: Why This Is Not RAG — Mathematical & Architectural Specification",
  author: "Robert Bąk",
)
#set page(paper: "a4", margin: (x: 1.85cm, y: 1.65cm), numbering: "1")
#set text(font: ("New Computer Modern", "Libertinus Serif"), size: 9.5pt, lang: "en")
#set par(justify: true, leading: 0.52em)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show heading.where(level: 1): it => { v(0.34em); it; v(0.12em) }
#show heading.where(level: 2): it => { v(0.22em); it; v(0.08em) }
#show raw.where(block: false): set text(size: 0.90em)
#set table(stroke: (x, y) => if y == 0 { (bottom: 0.7pt) } else { none }, inset: (x: 4.0pt, y: 2.5pt), align: left)
#show table.cell.where(y: 0): set text(weight: "bold")
#let tbl(..args) = block(breakable: false, align(center, text(size: 8.1pt, table(..args))))
#let box_(title, body) = block(fill: rgb("#f4f1e8"), inset: 7.5pt, radius: 3pt, width: 100%)[#text(weight: "bold")[#title] \ #text(size: 9.0pt, body)]

#align(center)[
  #text(size: 14.5pt, weight: "bold")[`unbundle`: Architectural Specification & Design Decisions]
  #v(0.16em)
  #text(size: 9.8pt)[Why This Is Not RAG · Where Subspace Weight Surgery & Hidden-State Routing Meet Exact Provenance]
  #v(0.28em)
  #text(size: 8.8pt)[Robert Bąk (#link("mailto:robert_d_bak@pm.me")[`robert_d_bak@pm.me`]) · Companion Mathematical & Engineering Specification to `README.md`]
]

#v(0.20em)
= Plain-English Overview (No Math Yet)

== Why "Unbundle"? Separating Thinking from Memorized Facts

A standard language model is forced to do *two completely different jobs inside the same giant block of weights*:
*(1) Thinking & Reading* (grammar, logic, connecting facts across passages, and sensing when a question cannot be answered from the text in front of it) and *(2) Memorizing Static Facts* (millions of internet facts baked into its weights during pretraining). That second job is what makes LLMs huge, expensive, and out-of-date the moment your files change.

`unbundle` separates those two jobs:
- *Your facts stay on disk* as ordinary files (code, books, docs, notes) — never baked into model weights and never duplicated into a giant GPU vector database.
- *The AI only needs to be a sharp reader and reasoner.* Because it reads the exact facts it needs from your files at question time, its weights no longer need high-precision copies of memorized pretraining facts.
- *Shrinking the model `4.8x` without breaking its judgment:* Ordinary compression blurs the whole model evenly, wiping out its sense of *"Wait, I don't know this"* so it starts bluffing. Instead, we locate the small set of internal pathways the AI uses for clear reasoning and uncertainty awareness, keep those pathways at full precision, and aggressively compress everything else.

== How Do We Know Who Calls, Cites, or Refers to Whom?

Standard "RAG" (search + AI) chops files into arbitrary 500-word scraps and searches them by vague similarity. If Scrap A points to another function or entity that was never named in your question, RAG misses Scrap B. `unbundle` keeps *whole units intact* with exact file/line receipts and builds a cross-file connection map via a pluggable reader (`ProvenanceAdapter`) matched to the type of text:

#tbl(
  columns: (1.15fr, 1.55fr, 2.9fr),
  [Document Type], [Adapter], [How Links ("Who Calls / Cites Whom") Are Extracted],
  [*Source Code* \ (`.py`, `.rs`, `.ts`, `.go`, `.js`)], [`CodebaseProvenanceAdapter`], [
    Python's built-in syntax parser (`ast`) records `def` / `class` declarations as *defines* and function calls, method attributes, and referenced symbols as *references*. Polyglot matchers extract `fn` / `struct` / `function` / `class` / `func` declarations and `name(...)` call sites. Following `open_channel -> seal_frame_crc` across files is exact and deterministic.
  ],
  [*Docs & Specs* \ (`.md`, runbooks)], [`MarkdownSectionAdapter`], [
    Every Markdown heading (`#`, `##`, `###`) becomes that section's *defines* anchor; backticked identifiers (`` `HorizonGate` ``) and distinctive terms in the body become *references*, linking mentions straight to the defining section.
  ],
  [*Narrative Prose* \ & Unstructured Text], [`FamiliarityAxis` (`L03`) \ + `retrieve_familiarity_expansion`], [
    Unstructured prose has no `def`/`call()` grammar. At index time, `ProvenanceStore` stays `0`-GPU and deterministic
    (flat `term_postings` + intact scenes). At read time, when `ThreeBandGate` fires `z_hop`, an early-layer familiarity
    axis $f_t = chevron.l h_t, w_"fam" chevron.r$ (`FamiliarityAxis`) pinpoints unfamiliar corpus-specific spans inside the
    Stage-1 seeds — catching *both* unseen proper nouns (`Marek`, `Oakhaven`) *and* lowercase motifs (`iron ledger`,
    `salt cistern`, `copper bell`, `amber vial`) with zero regexes — and resolves them via IDF-weighted `term_postings`
    (`8/8 = 100%` zero-leakage 2-hop recall over 816 scenes vs. `25%` BM25 and `50%` capitalized-noun regex).
    *(Limit: still requires at least one shared unfamiliar lexical handle across the linked passages.)*
  ],
  [*Custom Domains* \ (legal, papers, wikis)], [Custom `ProvenanceAdapter` \ (~30 lines)], [
    Because `unbundle` is domain-blind, any corpus with its own citation grammar (`Section 4.2(b)`, `[Smith2024]`, `[[WikiLink]]`) plugs in via a small adapter without changing the core engine.
  ],
)

Editing a single file on disk replaces only that file's units and links in the global map (`0.17 ms` on CPU, `0` GPUs), and immediately flags any old citation receipt from that file as stale.

== Reading the AI's Internal State *Before* It Speaks

When you ask a question, we hand the AI the top 3 intact units from disk — but we inspect its internal state *right before* its first word:
- *"I have everything I need"* $arrow.r$ Answer immediately with verifiable file & line-number receipts.
- *"I see step 1, and it points elsewhere"* $arrow.r$ Follow the link to the missing unit (e.g., `open_channel -> seal_frame_crc`) and gently steer the AI's focus to connect the two pieces *without* making it gun-shy.
- *"Even after checking links, this fact isn't here"* $arrow.r$ Stop cleanly and reply *"Not stated in the sources"* — zero bluffing.
- *Long multi-step trails (10+ files):* The AI walks one clue at a time with a tiny sticky-note memory (`O(1)` KV), clearing its desk at every step whether the library has 10 pages or 39 million words.

= Standard Vector RAG vs. `unbundle` Calculus

#tbl(
  columns: (1.2fr, 1.9fr, 2.5fr),
  [Axis], [Standard Vector RAG], [`unbundle`],
  [LLM Weights], [Unmodified FP16/INT8 weights; trivia & reasoning entangled; uniform INT2/3 collapses sinks & refusal axes], [
    Subspace-protected `INT2`/`INT3` surgery (`4.8x` smaller): FP16 $U_"keep"$ protects sinks + $Psi_m$ + epistemic axes;
    orthogonal complement packed in `uint8` (`unbundle.optimize.compression`)
  ],
  [Corpus Indexing], [Fixed-token chunks sever syntax; dense GPU embeddings; costly re-indexing; `1.7%` 2-hop cross-file recall], [
    `0`-GPU intact AST/section units; neutral dual identifier tokenizer (`default_tokenize`); directed `defines`/`references`
    bridges (`66.7%` zero-hint cross-file 2-hop recall at `39M` tokens; `0.17 ms` single-file edit)
  ],
  [Retrieval Loop], [External retriever guesses static top-$k$ once; LLM is passive consumer], [
    Closed-loop: LLM hidden state $h_0 in RR^D$ triggers Stage-2 `ref -> def` expansion *only* when $z_"hop"(h_0) >= tau_"exp"$,
    or steps `1–3` local units at a time in `O(1)` KV (`PointerHopEngine`)
  ],
  [Synthesis vs. Refusal], [Prompt-begging (*"say I don't know"*); multi-hop prompts either hallucinate or over-refuse], [
    Exact orthogonality $u_"explore"^top w_"unans" = 0$ (`project_off`) decouples Band-2 multi-unit synthesis from Band-3
    geometric abstention ($z_"unans"(h_1) >= tau_"abs"$)
  ],
  [Auditability], [Fuzzy chunk IDs; silent staleness after source edits], [
    `Citation(SpanRef, unit_digest, via_anchor)` verified in $O(1)$ against live files via `store.verify_citation`
  ],
)

= Modular Architecture (`unbundle.*` & Pluggable `ProvenanceAdapter`)

`unbundle` enforces a strict pure-NumPy, domain-blind core where every corpus structure and neural runtime connects via
minimal runtime-checkable protocols:

#tbl(
  columns: (1.5fr, 1.2fr, 2.9fr),
  [Module], [Dependencies], [Responsibilities & Guarantees],
  [`unbundle.store`], [`numpy >= 1.24` \ + Python stdlib], [
    `SpanRef`, `Citation`, `CitationAudit`, `DraftUnit`, `ProvenanceUnit`, `ProvenanceStore`, `ProvenanceAdapter`,
    `DelimitedBlockAdapter`, `default_tokenize`, `default_extract_anchors`. Incremental content-addressed `sync` /
    `sync_files` / `upsert` / `remove`, directed `defines` $arrow.r$ `references` bridges, and `retrieve_familiarity_expansion`.
  ],
  [`unbundle.gates` \ & `unbundle.linalg`], [`numpy >= 1.24`], [
    `HorizonGate`, `ThreeBandGate`, `FamiliarityAxis`, `BridgeProbe`, `EpistemicRoute`, HDLSS-safe `shrunk_lda_axis`,
    exact orthogonal projection `project_off`, and `binary_choice_entropy`.
  ],
  [`unbundle.engines`], [`numpy >= 1.24`], [
    `ThreeBandCorpusEngine` (adaptive epistemic stopping + refusal-orthogonalized `+u_explore` synthesis),
    `PointerHopEngine` (`O(1)`-KV register traversal with dead-end backtracking), `GenerativeBackend`, `PointerBackend`,
    and `DEFAULT_CALIBRATION_SUITE` (30 zero-leak calibration triples).
  ],
  [`unbundle.optimize`], [`numpy >= 1.24`], [
    `PackedMixedMatrix`, `decompose_mixed_subspace`, `pack_signed_int`, `unpack_signed_int` (`INT2`/`INT3`/`INT4` dense
    `uint8` packing with residual fold-back along protected basis $U_"keep"$).
  ],
  [`benchmarks/_adapters.py` \ & Custom Adapters], [Python stdlib \ (`ast`, `re`)], [
    Reference domain `ProvenanceAdapter` plugins (`CodebaseProvenanceAdapter`, `MarkdownSectionAdapter`,
    `ProseNarrativeAdapter`), illustrating how ~30 lines adapt `ProvenanceStore` to any structured or unstructured corpus.
  ],
)

= Exact Structural & Lexical Provenance (`unbundle.store`)

== Zero-Copy Span Coordinates, Cryptographic Receipts, & `default_tokenize`
1. *Intact-Provenance Units (`ProvenanceUnit`):* Adapters segment sources along syntactic boundaries (`ast.FunctionDef`,
   `ast.ClassDef`, polyglot `fn`/`struct`/`class`/`func`, Markdown headings, or paragraph blocks) rather than fixed-token
   windows.
2. *Exact `SpanRef` & `Citation` Audit:* Every unit stores `(source_id, source_digest, start_offset, end_offset, start_line, end_line)`
   satisfying `raw_text[start_offset:end_offset] == unit.text`, plus a 16-byte `BLAKE2b` `unit_digest`. Every engine answer
   mints `Citation` receipts verifiable in $O(1)$ via `store.verify_citation(citation, live_source_text=...)` (`"fresh"`,
   `"source_modified"`, `"source_removed"`, `"unit_mismatch"`), and `units_in_source_line_range` maps `git diff` / stacktrace
   line ranges back to affected units.
3. *Mechanics of `default_tokenize`:* Written in `unbundle/store.py` (pure Python `re`, zero external dependencies) as a
   *domain- and language-neutral dual identifier tokenizer*:
   - Emits *both* full normalized identifiers (`seal_frame_crc`, `horizongate`) *and* their `snake_case` / `CamelCase`
     constituent sub-tokens (`seal`, `frame`, `crc`, `horizon`, `gate`), bridging natural-language queries to code symbols.
   - Contains *zero hardcoded stopwords*: corpus-ubiquitous tokens (`the`, `def`, `return`) are neutralized automatically via
     BM25 IDF and the $"df" > 25%$ stop-term cutoff in `score_bm25` (for corpora $>= 512$ units). Custom adapters may
     override `adapter.tokenize(text)` for domain lexers or non-ASCII scripts.

== One Unified Global Graph + $O(|"changed"|)$ Surgical Per-File Sync
Splitting a repository into isolated per-file indexes breaks cross-file call traversal, whereas rebuilding one monolithic
index on every keystroke costs $O(N_"total")$. `ProvenanceStore` keeps *one global interconnected graph* (`term_postings`,
`term_df`, `anchor_postings`, `defined_postings`, `referenced_postings`) paired with a per-source ownership ledger
`sources[source_id].unit_ids`:
- *Unchanged files (`sync_files`):* Skipped in $O(1)$ via `(byte_len, mtime_ns)` `stat()` check without reading disk, with
  `BLAKE2b-128` fallback when `mtime` changes without content edits (`git checkout`).
- *Edited or deleted file:* `_detach_unit(uid)` removes *only* `sources[sid].unit_ids` from global postings in
  $O(|"units"("sid")|)$, and `_attach_unit` wires in the new units (`0.17 ms` for 1 file inside `310,339` units), matching a
  clean from-scratch rebuild bit-for-bit.

== Directed `defines` vs. `references` & Two-Stage Sparse Scoring
- *Stage-1 (`retrieve_seeds`):* Combines sparse inverted BM25 with IDF-scaled symbol & authoritative-definition boosts:
  $ "Score"_1(u) = "BM25"(Q, u) + sum_(a in Q inter "anc"(u)) 2.2 max(1, 0.45 "IDF"(a)) + sum_(a in Q inter "def"(u)) 1.4 max(1, 1.15 "IDF"_"def"(a)). $
- *Stage-2 (`retrieve_bridge_expansion`, triggered by `ThreeBandGate`):* Ranks unmentioned outgoing `u.references` $b in.not Q$
  at $3 times$ generic co-occurrence via $"seed\_decay" times "IDF"(b) times "def\_mult"$ (`def_mult = 5.0 / (1 + 0.15 df_def)`
  when $b$ has an authoritative `defines` unit in *another file*, vs. `0.20` when undefined locally), damps Stage-1 query
  BM25 by `0.35x`, and pulls `defined_postings[b]` tagged with `via_anchor = b`.

= Where Hidden-State & Subspace Math Govern Execution (`gates.py`, `engines.py`, `optimize/compression.py`)

== Residual-Stream Phase Plane (`ThreeBandGate` & `HorizonGate`)
Calibrated on $6$–$10$ synthetic triples `(direct, multihop, unstated)` with *zero* lexical overlap with the target
corpus, `shrunk_lda_axis` (automatic centroid-difference when $N_"cal" <= 2 D$, Ledoit trace-shrunk Fisher LDA when
$N_"cal" > 2 D$) extracts two unit directions in the LLM's answer-commitment hidden state $h in RR^D$:
$ w_"unans" = "LDA"(H_"ans", H_"unstated"), quad w_"hop" = "LDA"(H_"direct", H_"multihop"), quad u_"explore" = frac("project\_off"(w_"hop", w_"unans"), norm("project\_off"(w_"hop", w_"unans"))_2). $
Because $u_"explore"^top w_"unans" = 0$ to machine precision, rotating hidden states toward $+u_"explore"$ by
`explore_angle_rad` during `Band 2` (`BRIDGE_EXPLORE`) increases cross-unit composition *without adding any projection
onto $w_"unans"$*. In `PointerHopEngine`, `HorizonGate` combines $z_"unknown"(h_t)$ with 2-choice commitment entropy $H_2$
(guarded against high-entropy 1-hop baseline collapse) to execute deep $k$-hop chains in `O(1)` KV (`~24–300` tokens) with
automatic dead-end citation rollback.

== Subspace-Protected `uint8` Weight Surgery (`decompose_mixed_subspace`, `PackedMixedMatrix`)
For a linear weight matrix $W in RR^(d_"out" times d_"in")$, we separate sequence-boundary sink activations $X_"sink"$ from
content activations $X_"nonsink"$ and form an orthonormal FP16 basis $U_"keep" in RR^(d_"in" times k)$ spanning:
(i) top-2 sink directions $"SVD"(X_"sink")$, (ii) cross-model shared manifold $Psi_m$ (`multiwitness`), (iii) pinned epistemic
& familiarity axes $(w_"unans", w_"hop", w_"unknown", w_"fam")$, and (iv) top activation PCA / heavy-hitter input columns:
$ hat(W) = L_"keep" U_"keep"^top + accent(W, hat)_"priv", quad W_"priv" = W (I - U_"keep" U_"keep"^top), quad L_"keep" <- W U_"keep" - accent(W, hat)_"priv" U_"keep". $
Here $accent(W, hat)_"priv"$ is Group-128 activation-weighted MMSE quantized to signed `INT2`/`INT3`/`INT4` packed
densely into `uint8` (`4`, `8/3`, or `2` weights/byte), residual fold-back enforces $(W - hat(W)) U_"keep" = 0$ up to FP16,
and narrow GQA `k_proj`/`v_proj` heads ($d_"out" <= d_"in"/2$, $< 2%$ of bytes) stay FP16 to preserve long-range key matching.

= Empirical Scale & Recollection Verification

Verified via `benchmarks/bench_provenance_scale.py`, `benchmarks/bench_recollection_39m.py`,
`benchmarks/bench_familiarity_bridge.py`, and `benchmarks/bench_weight_surgery.py` up to `19,033` real files (`310,339` AST
units, `~39.02M` tokens):

#tbl(
  columns: (2.4fr, 1.5fr),
  [Benchmark Dimension], [Measured Result],
  [Single-File Live Edit Latency (`store.upsert` into 310k-unit graph)], [`0.17 ms` (`170 us`)],
  [Full `19,033`-File Stat-Scan (`sync_files` with `0` / `1` file edited)], [`470.8 ms` / `475.6 ms`],
  [Stage-1 Seed Retrieval / Stage-2 `Ref -> Def` Bridge Hop Latency], [`37.6 ms` / `97.4 ms` median],
  [10-File `O(1)`-KV Pointer Chain (`24` peak KV tokens vs. `39.0M` corpus)], [`0.80 ms` (`1,625,705x` KV cut)],
  [Suite A: Zero-Identifier Natural-Language Docstring Recall (`N = 80`)], [`86.2%` R\@1 · `92.5%` R\@3 · `95.0%` R\@6 (`MRR 0.897`)],
  [Suite B: Cross-File 2-Hop `(Caller, Unmentioned Callee)` Pair Recall (`N = 60`)], [`66.7%` Bridge\@6 vs. `1.7%` Plain BM25\@6 (`39x` gain)],
  [Zero-Leakage 816-Scene Prose Familiarity Bridge (`bench_familiarity_bridge.py`)], [`8/8 (100%)` vs. `25%` BM25 & `50%` regex],
  [Shared-Manifold Weight Surgery (`bench_weight_surgery.py`, `multiwitness` seam)], [`930x` lower $Psi_m$ error (`1.000000` pinned-axis cos)],
)
