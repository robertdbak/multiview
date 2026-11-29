# `unbundle` — Why This Is Not RAG (and How It Works)

## Plain-English Overview (No Math Yet)

### 1. Why "Unbundle"? (What Gets Separated from the AI)

A normal language model (like a 2B–70B LLM) is forced to do **two completely different jobs inside the same giant block of weights**:

1. **Thinking & Reading (Language Skill):** grammar, logic, following instructions, connecting two facts together, and sensing when a question cannot be answered from the text in front of it.
2. **Memorizing Static Facts (World Memory):** millions of facts absorbed during internet pretraining (historical dates, library APIs, company names, trivia, etc.).

That second job is what makes LLMs huge, expensive, and out-of-date the moment your files change.

**`unbundle` separates those two jobs:**
- **Your facts stay on disk** as ordinary files (your codebase, your book, your docs, your notes) — not baked into the AI's weights, and not duplicated into a giant GPU vector database.
- **The AI only needs to be a great reader and reasoner.** Because it will read the exact facts it needs from your files at question time, its weights no longer need to preserve high-precision copies of memorized pretraining facts.
- **So we can shrink the AI `4.8x` without breaking its judgment.** Ordinary compression blurs the whole model evenly, which destroys the model's sense of *"Wait, I don't know this"* and causes it to bluff. Instead, before shrinking the model, we locate the small set of internal pathways the AI uses for **clear reasoning** and **knowing when it is unsure**, keep those pathways at full precision, and aggressively compress everything else.

### 2. How Do We Know Who Calls, Cites, or Refers to Whom?

Standard "RAG" (search + AI) chops every file into arbitrary 500-word scraps and searches them by vague similarity. If Scrap A says *"delegate to `seal_frame_crc`"* or *"ask the Dormouse"*, and Scrap B doesn't repeat the words from your question, RAG never finds Scrap B.

`unbundle` keeps **whole units intact** (functions, sections, scenes) with exact file & line-number receipts, and builds a **cross-file connection map** using a pluggable reader (`ProvenanceAdapter`) tailored to the type of text you have:

- **In Source Code (`CodebaseProvenanceAdapter` in [`benchmarks/_adapters.py`](benchmarks/_adapters.py)):**
  - *Python:* Python's built-in syntax parser (`ast`) reads the actual code structure. When it sees `def open_channel(...)` in `socket_pool.py`, it records that this unit **defines** `open_channel`. When it sees `seal_frame_crc(host)` inside that function body (or a base class or referenced identifier), it records that this unit **references** `seal_frame_crc`.
  - *Rust / TypeScript / JavaScript / Go:* Structural matchers extract declaration headers (`fn`, `struct`, `function`, `class`, `interface`, `func`) as **defines** and `name(...)` call sites as **references**.
  - *Result:* Following a call from `socket_pool.py` to `crc_frame.py` is an exact, deterministic hop — even if the user never mentioned `crc_frame.py`.
- **In Documentation & Specs (`MarkdownSectionAdapter`):**
  - Every heading (`#`, `##`, `###`) is recorded as what that section **defines**.
  - Inline code references (like `` `HorizonGate` `` or `` `tau_abstain` ``) and distinctive identifiers inside the section body are recorded as what it **references**.
  - *Result:* A section that mentions `` `HorizonGate` `` links straight to the section titled `HorizonGate` in another doc file.
- **In Narrative Prose & General Unstructured Text (`FamiliarityAxis` + `retrieve_familiarity_expansion`):**
  - Unlike code or Markdown, unstructured prose has **no explicit `def`/`call()` syntax**. Instead of relying on fragile capitalized-noun regexes or running an LLM over the whole corpus at index time:
    1. **Index time stays `0`-GPU & deterministic (`0.17 ms`/file):** `ProvenanceStore` keeps scenes/sections intact and builds the flat `term_postings` word $\rightarrow$ span inverted index.
    2. **Read time uses the LLM's own inner state (`FamiliarityAxis`, Layer 3):** When `ThreeBandGate` fires `z_hop` (*"Stage-1 seeds are missing a link"*), a calibrated early-layer familiarity axis $f_t = \langle h_t, w_{\text{fam}} \rangle$ pinpoints the exact **unfamiliar, corpus-specific spans** inside the Stage-1 seeds — catching **both** unseen proper nouns (`Marek`, `Oakhaven`, `Korvath`, `Sallow`) **and** lowercase story motifs (`iron ledger`, `salt cistern`, `copper bell`, `amber vial`) with zero regexes or stopword lists.
    3. `ProvenanceStore.retrieve_familiarity_expansion` resolves those unfamiliar handles directly against `term_postings` + IDF (with seed-rank decay & DF capping) to pull the unmentioned linked scene (**`8/8 (100%)`** zero-leakage 2-hop recall over 816 scenes vs. `25%` plain BM25 and `50%–62.5%` capitalized-noun regex).
  - *Honest limit:* `retrieve_familiarity_expansion` bridges any two passages sharing an unfamiliar word or motif (capitalized or lowercase) without pre-building a graph; if two passages share zero words at all (pure synonym/allusion), lexical postings alone won't link them.
- **In Any Custom Domain (Legal, Academic, Wiki):**
  - Because `unbundle` is completely domain-blind, you can plug in a ~30-line `ProvenanceAdapter` for legal citations (`Section 4.2(b)`), academic BibTeX keys (`[Smith2024]`), or `[[WikiLinks]]` without changing the core engine.

If you edit a single file on disk, only that file's units and links are replaced in the global map — taking **0.17 milliseconds** on CPU (`0` GPUs), and any old citation receipt from that file is immediately flagged as out of date.

### 3. Reading the AI's Internal State *Before* It Speaks

When you ask a question, we hand the AI the top 3 intact units from disk — but we **don't** let it start generating an answer blindly. Right before its first word, we inspect its internal state:

- **"I have everything I need"** $\rightarrow$ It answers immediately and returns exact file & line-number receipts.
- **"I see step 1, and it points somewhere else"** $\rightarrow$ The system follows the link (e.g., `open_channel` $\rightarrow$ `seal_frame_crc`), hands the AI the missing unit, and gently steers its focus so it connects the two pieces **without** accidentally making it refuse.
- **"Even after checking the linked files, this fact isn't here"** $\rightarrow$ We stop cleanly and reply *"Not stated in the sources"* — no bluffing, no leaking old pretraining guesses.
- **For long trails (e.g., 10 hops across 10 files):** The AI walks one clue at a time with a tiny sticky-note memory — reading one unit, writing down the next target, and clearing its desk at every step — so its memory footprint stays constant (`O(1)` KV) whether your library has 10 pages or 39 million words.

---

> **Engineering TL;DR (mapping the 3 ideas above to code & math):**
> 1. **Skill & Language (`Axis 1` — [`unbundle/optimize/compression.py`](unbundle/optimize/compression.py)):** `4.8x` (`~3.3 bits/weight`) `uint8` weight surgery with an exact FP16 protected subspace $U_{\text{keep}}$ (attention sinks, shared manifold $\Psi_m$, and pinned epistemic axes, with quantization error folded back so $(W - \widehat{W})U_{\text{keep}} = 0$).
> 2. **World / Corpus Provenance (`Axis 2` — [`unbundle/store.py`](unbundle/store.py), [`benchmarks/_adapters.py`](benchmarks/_adapters.py)):** `0`-GPU unified global graph with intact AST/section/scene units, byte-exact `SpanRef`s, `BLAKE2b` `Citation` audits, pluggable `ProvenanceAdapter` links (`defines`/`references`/rare anchors), and `0.17 ms` incremental single-file sync.
> 3. **Epistemic Control (`Axis 3` — [`unbundle/gates.py`](unbundle/gates.py), [`unbundle/engines.py`](unbundle/engines.py)):** Pre-generation hidden-state routing (`ThreeBandGate` / `HorizonGate`) + refusal-orthogonalized steering $u_{\text{explore}} = \text{project\_off}(w_{\text{hop}}, w_{\text{unans}}) \perp w_{\text{unans}}$ over bounded `O(1)` KV (`~24–2,400` tokens).

For the formal mathematical & architectural specification, see [`architecture.pdf`](architecture.pdf) ([`architecture.typ`](architecture.typ)).

---

## 1. "Wait — Isn't `ProvenanceStore` Just RAG?"

If you look *only* at [`unbundle/store.py`](unbundle/store.py), you see AST/structural segmentation, BM25 lexical postings, and `defines -> references` symbol edges — with zero neural embeddings. **By itself, `store.py` is only Axis 2 (the `0`-VRAM external disk memory).**

Standard **RAG** is an open-loop text-stuffing pipeline:
1. Slice files into arbitrary 500-token chunks (cutting functions and paragraphs in half) and run a GPU embedding model over everything.
2. On a user query, take static cosine top-$k$, paste it into an **uncompressed** LLM, and generate blindly.
3. **Where RAG breaks:**
   - **Cross-file 2-hop blindness:** Ask *"What hash slice does `open_channel` return?"* when `open_channel` (in `socket_pool.py`) calls `seal_frame_crc` (in `crc_frame.py`). The user never mentioned `seal_frame_crc`, so `crc_frame.py` shares **zero** query words or embedding similarity (`1.7%` recall with plain BM25@6 at 39M tokens).
   - **No internal epistemic signal:** Static top-$k$ fetches too much on 1-hop questions, misses hop $2 \dots k$ on chains, and relies on prompt-begging (*"please say I don't know"*) to stop pretraining hallucinations.
   - **Full-weight bloat:** You still pay full FP16/INT8 VRAM for millions of memorized pretraining facts you aren't even using.

### Standard RAG vs. `unbundle` Side-by-Side

| Dimension | Standard Vector RAG | `unbundle` |
| :--- | :--- | :--- |
| **1. LLM Weights** | Unmodified dense weights (memorized trivia + reasoning tangled together) | **Subspace-protected `INT2`/`INT3` weight surgery (`4.8x` smaller):** FP16 protects attention sinks, shared manifold $\Psi_m$, & epistemic axes; private noise quantized to bit-packed `uint8` ([`optimize/compression.py`](unbundle/optimize/compression.py)) |
| **2. Indexing & Edits** | Dense GPU embeddings over fixed-token slices; expensive re-embedding on edits | **`0`-GPU structural + lexical graph:** intact AST/section units, exact `SpanRef` byte/line coordinates, directed `defines`/`references` edges, `0.17 ms` incremental single-file upsert ([`store.py`](unbundle/store.py)) |
| **3. Who Controls Retrieval?** | External retriever guesses static top-$k$ once | **The LLM's own hidden state** $h \in \mathbb{R}^D$ (at layer $\approx \frac{2}{3}L$, *before* generating a token) routes via `ThreeBandGate` / `HorizonGate` ([`gates.py`](unbundle/gates.py)) |
| **4. Multi-Hop Generation** | Hope the LLM chains chunks, or prompt-chain with growing $O(N)$ KV | **Refusal-orthogonalized geodesic steering** $u_{\text{explore}} = \text{project\_off}(w_{\text{hop}}, w_{\text{unans}})$ (`Band 2`) or **`O(1)`-KV pointer hops** with dead-end backtracking ([`engines.py`](unbundle/engines.py)) |
| **5. Unanswerable Traps** | Prompt-level refusal (fragile; leaks pretraining priors) | **Geometric `Band 3` (`z_unans >= tau_abstain`)** deterministic abstention after verifying bridge expansion |
| **6. Provenance Audit** | Fuzzy chunk IDs; goes stale silently when files change | **`Citation` receipts (`SpanRef` + `BLAKE2b` `unit_digest`)** with $O(1)$ cryptographic staleness check (`verify_citation`) |

---

## 2. How the Three Pieces Fit Together (Plain-English Walkthrough)

Suppose you ask a `4.8x`-compressed `1.7B` model a question over a `19,033`-file codebase (`310,339` AST units, `39M` tokens):

```text
User Query Q
     │
     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 1 — Stage-1 Sparse Seed Lookup (`ProvenanceStore.retrieve_seeds`)  │
│  • CPU inverted index (BM25 + IDF-boosted `defines` & `anchors`)        │
│  • Pulls 3 intact AST units (~600–900 tokens, 0 GPU indexing)           │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ STEP 2 — LLM Hidden-State Readout (`backend.encode_state` + Gate)       │
│  • Run 1 forward pass up to the answer-commitment token; read h_0 ∈ R^D │
│  • Project h_0 onto two calibrated residual-stream axes (`gates.py`):   │
│      z_unans = ⟨h_0, w_unans⟩   ("Is the answer missing from context?") │
│      z_hop   = ⟨h_0, w_hop⟩     ("Is an intermediate link missing?")    │
└───────────┬────────────────────────┴───────────────────────┬────────────┘
            │ z_unans < τ_abs                                │ z_hop ≥ τ_exp OR z_unans ≥ τ_abs
            │ AND z_hop < τ_exp                              ▼
            ▼                              ┌──────────────────────────────────────────────────┐
┌───────────────────────────┐              │ STEP 3 — Directed `Ref → Def` Bridge Expansion   │
│ BAND 1: `DIRECT_COMMIT`   │              │  • Inspect outgoing AST `references` of seeds    │
│  • Answer is already here │              │  • Rank unmentioned callees by IDF × cross-file  │
│  • Decode immediately     │              │    `defines` presence (`66.7%` vs `1.7%` BM25!)  │
│  • Mint `Citation` spans  │              │  • Fetch authoritative callee definitions        │
└───────────────────────────┘              └─────────────────────────┬────────────────────────┘
                                                                     │
                                                                     ▼
                                           ┌──────────────────────────────────────────────────┐
                                           │ STEP 4 — Re-Read Hidden State h_1 on Expanded    │
                                           │  • Re-score z_unans(h_1)                         │
                                           └───────────┬──────────────────────────┬───────────┘
                                    z_unans(h_1) < τ_abs│                          │z_unans(h_1) ≥ τ_abs
                                                       ▼                          ▼
                                      ┌────────────────────────────────┐  ┌───────────────────────────┐
                                      │ BAND 2: `BRIDGE_EXPLORE`       │  │ BAND 3: `GUARDED_ABSTAIN` │
                                      │  • Steer residual stream along │  │  • Still absent even after│
                                      │    +u_explore (orthogonal to   │  │    chasing symbol bridges │
                                      │    w_unans: zero refusal bleed)│  │  • Emit deterministic     │
                                      │  • Synthesize + cite `via` sym │  │    abstention (0 leaks!)  │
                                      └────────────────────────────────┘  └───────────────────────────┘
```

And when a task requires **deep $k$-step chain traversal** (e.g., `step_0 -> step_1 -> ... -> step_10` across 10 files), **`PointerHopEngine`** runs the LLM as an **`O(1)`-KV register machine**: at each hop it loads only `1–3` local units (`~24–300` KV tokens), checks `HorizonGate` (`z_unknown` + 2-choice entropy $H_2$) to backtrack out of dead ends, emits the next symbol pointer, and flushes the KV cache before the next step.

---

## 3. Where Our Math Lives (Code Map)

### Axis 1 — Subspace-Protected Weight Compression ([`unbundle/optimize/compression.py`](unbundle/optimize/compression.py))
Why does naive 2-bit/3-bit quantization break small models on reasoning and abstention? Because uniform quantization adds noise directly into:
1. **Token-0 attention sinks** ($X_{\text{sink}}$), collapsing long-range attention stability;
2. **Cross-model shared reasoning subspaces** ($\Psi_m$ identified via [`multiobserver`](../multiobserver) `MultiObserverCalculus`);
3. **Low-variance epistemic directions** ($w_{\text{unans}}, w_{\text{hop}}, w_{\text{unknown}}, w_{\text{fam}}$) that govern whether the model knows what it knows.

`decompose_mixed_subspace` constructs an orthonormal FP16 basis $U_{\text{keep}} \in \mathbb{R}^{d_{\text{in}} \times k}$ spanning those exact directions (plus top activation PCA / heavy-hitter input channels), quantizes only the orthogonal complement $W_{\text{priv}} = W(I - U_{\text{keep}}U_{\text{keep}}^\top)$ into true sub-byte `uint8` (`INT2` = 4 weights/byte, `INT3` = 8 weights/3 bytes, `INT4` = 2 weights/byte), and **folds residual quantization error back into** $L_{\text{keep}}$:

$$
L_{\text{keep}} \leftarrow W U_{\text{keep}} - \widehat{W}_{\text{priv}} U_{\text{keep}} \implies (W - \widehat{W}) U_{\text{keep}} = 0 \text{ (up to FP16)}.
$$

Narrow Grouped-Query Attention `k_proj`/`v_proj` heads ($d_{\text{out}} \le d_{\text{in}}/2$, $<2\%$ of model bytes) are kept lossless in FP16 so symbol/key matching never degrades.

### Axis 2 — Exact Structural & Lexical Provenance ([`unbundle/store.py`](unbundle/store.py), [`benchmarks/_adapters.py`](benchmarks/_adapters.py))
* **Zero domain assumptions in `unbundle`:** `ProvenanceStore` only knows `DraftUnit`, `SpanRef`, `Citation`, `defines`, `references`, `anchors`, and `terms`.
* **Exact byte/line `SpanRef` + `BLAKE2b` receipts:** Every unit satisfies `raw_text[start_offset:end_offset] == unit.text`. `store.verify_citation(citation, live_source_text=...)` detects `"fresh"`, `"source_modified"`, `"source_removed"`, or `"unit_mismatch"` in $O(1)$.
* **Neutral Dual Tokenizer (`default_tokenize`):** Written in pure Python `re` with **zero hardcoded English/domain stopword lists**:
  - Emits both full identifiers (`seal_frame_crc`, `HorizonGate`) and their `snake_case` / `CamelCase` parts (`seal`, `frame`, `crc`, `horizon`, `gate`).
  - Stopwords (`the`, `def`, `return`) are neutralized automatically by BM25 IDF and `df > 25%` pruning in `score_bm25`.
  - Any `ProvenanceAdapter` can override `.tokenize(text)` for custom scripts/lexers.
* **One Unified Global Graph + $O(|\text{changed}|)$ Per-File Sync:** All files share one global `term_postings` / `defined_postings` / `referenced_postings` graph, while `sources[source_id].unit_ids` tracks which unit IDs belong to each file. Editing 1 file inside a `19,033`-file / `310,339`-unit repo detaches and re-attaches only that file's units in **`0.17 ms`**, matching a clean full rebuild bit-for-bit.

### Axis 3 — Epistemic Phase-Plane & Refusal-Orthogonalized Steering ([`unbundle/gates.py`](unbundle/gates.py), [`unbundle/linalg.py`](unbundle/linalg.py), [`unbundle/engines.py`](unbundle/engines.py))
* **HDLSS-Safe Shrunk LDA (`shrunk_lda_axis`):** Calibrates $w_{\text{unans}}$ and $w_{\text{hop}}$ from just 6–10 tiny synthetic prompts (`0` overlap with your book or codebase) in $D = 2048\text{–}4096$ hidden space without covariance inversion blowup.
* **Exact Refusal Orthogonalization ($u_{\text{explore}} \perp w_{\text{unans}}$):** Multi-hop steering along raw $w_{\text{hop}}$ normally has positive inner product with $w_{\text{unans}}$, causing tiny models to over-refuse (*"Not stated..."*) on hard 2-hop questions. `ThreeBandGate.fit` computes $\displaystyle u_{\text{explore}} = \mathrm{unit}\!\big(\text{project\_off}(w_{\text{hop}},\, w_{\text{unans}})\big)$ with $u_{\text{explore}}^\top w_{\text{unans}} = 0$. Rotating the residual stream toward $+u_{\text{explore}}$ during `Band 2` boosts multi-unit synthesis with **zero** push toward abstention.

---

## 4. Quickstart (Pure NumPy, Zero PyTorch Required)

### A. Incremental Provenance, Custom `ProvenanceAdapter`, & Cryptographic Citations

```python
import ast
from dataclasses import dataclass
from unbundle import (
    DelimitedBlockAdapter,
    DraftUnit,
    ProvenanceAdapter,
    ProvenanceStore,
    default_extract_anchors,
    default_tokenize,
)

@dataclass
class MinimalPyAdapter:
    """Custom ~25-line Python AST ProvenanceAdapter extracting `defines` -> `references`."""
    adapter_id: str = "minimal_py"
    abstain_text: str = "ABSTAIN"

    def segment(self, source_id, raw_text, metadata=None):
        tree = ast.parse(raw_text)
        units = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                seg = ast.get_source_segment(raw_text, node) or ""
                s_off = raw_text.find(seg)
                calls = tuple(
                    sub.func.id for sub in ast.walk(node)
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
                )
                units.append(DraftUnit(
                    text=seg,
                    scope=f"{source_id}:{node.name}",
                    header=f"{source_id}::{node.name}",
                    start_offset=max(0, s_off),
                    end_offset=max(0, s_off) + len(seg),
                    defines=(node.name,),
                    references=calls,
                ))
        return units or DelimitedBlockAdapter().segment(source_id, raw_text)

    def extract_anchors(self, text): return default_extract_anchors(text)
    def tokenize(self, text): return default_tokenize(text)
    def unit_weight(self, text): return max(1, len(text.split()))
    def format_query(self, units, query):
        return "\n\n".join(f"# {u.span.format_locator()}\n{u.text}" for u in units) + f"\nQuery: {query}"
    def is_abstention(self, output_text): return "ABSTAIN" in output_text

adapter = MinimalPyAdapter()
assert isinstance(adapter, ProvenanceAdapter)

store = ProvenanceStore()
store.sync(
    {
        "net/pool.py": "def open_channel(host: str):\n    return seal_frame_crc(host)\n",
        "net/crc.py": "def seal_frame_crc(payload: str) -> str:\n    return 'CRC32_HEX_12'\n",
    },
    adapter=adapter,
)

seeds = store.retrieve_seeds("What does open_channel return?", adapter=adapter, top_k=1)
expanded, bridges = store.retrieve_bridge_expansion(
    "What does open_channel return?", seeds, adapter=adapter, top_k_total=2
)

cite = expanded[1].cite(via_anchor=bridges[0] if bridges else None)
print(cite.locator, cite.via_anchor)       # -> net/crc.py:1-2  seal_frame_crc
print(store.verify_citation(cite).status)  # -> "fresh"
```

### B. 3-Band Epistemic Routing, `O(1)`-KV Pointer Hops, & Subspace Weight Surgery

```python
import numpy as np
from unbundle import (
    HorizonGate,
    PointerHopEngine,
    ThreeBandCorpusEngine,
    ThreeBandGate,
    decompose_mixed_subspace,
)

rng = np.random.default_rng(0)

# 1. Calibrate 3-Band Gate (`u_explore @ w_unans == 0` guaranteed):
gate = ThreeBandGate.fit(
    H_direct=rng.normal(-1.5, 0.2, size=(12, 64)),
    H_multihop=rng.normal(+1.5, 0.2, size=(12, 64)),
    H_unstated=rng.normal(+3.0, 0.2, size=(12, 64)),
)
assert abs(float(gate.u_explore @ gate.w_unans)) < 1e-6
corpus_engine = ThreeBandCorpusEngine(gate=gate, adapter=adapter, seed_k=2, bridge_k=5)

# 2. Bounded O(1)-KV Pointer-Hop Engine (`HorizonGate` + dead-end backtracking):
h_gate = HorizonGate.fit(
    H_resolved=rng.normal(-2.0, 0.2, size=(16, 64)),
    H_unknown=rng.normal(+2.0, 0.2, size=(16, 64)),
)
hop_engine = PointerHopEngine(gate=h_gate, provenance_adapter=adapter, max_local_units=2)

# 3. 4.8x Subspace-Protected `INT3` Weight Surgery (`(W - W_hat) @ U_keep == 0` up to FP16):
W = rng.standard_normal((512, 1024)).astype(np.float32) * 0.05
X_nonsink = rng.standard_normal((256, 1024)).astype(np.float32)
X_sink = rng.standard_normal((16, 1024)).astype(np.float32) * 8.0
packed = decompose_mixed_subspace(
    W,
    X_nonsink,
    X_sink=X_sink,
    pinned_in_dirs=[rng.standard_normal(1024).astype(np.float32)],
    bits_priv=3,
)
print(f"Compression: {packed.compression_ratio_x:.2f}x")
```

---

## 5. Standalone Benchmarks & Sibling Package (`multiobserver`)

All self-contained `unbundle` benchmarks live under [`benchmarks/`](benchmarks/):

| Benchmark Script | Focus & Dependencies | Headline Result |
| :--- | :--- | :--- |
| [`bench_weight_surgery.py`](benchmarks/bench_weight_surgery.py) | Pure-NumPy **`multiobserver` $\rightarrow$ `unbundle` $\Psi_m$ seam** (`MultiObserverCalculus(k=None)` $\rightarrow$ `decompose_mixed_subspace(..., shared_in_basis=U_shared)`) | **`930x` lower $\Psi_m$ error** (`0.000295` vs `0.274` naive `INT3`), `1.000000` pinned-axis cosine (`w_unans`, `w_hop`, `w_fam`) (`~1.8s`, `0` GPU) |
| [`bench_provenance_scale.py`](benchmarks/bench_provenance_scale.py) | `0`-GPU incremental `ProvenanceStore` sync + `O(1)`-KV 10-file `PointerHopEngine` (`--quick` workspace-only or full site-packages scale) | **`0.06–0.17 ms`** live single-file upsert; **`9` hops in `< 1 ms`** at `17–24` peak KV tokens |
| [`bench_recollection_39m.py`](benchmarks/bench_recollection_39m.py) | Zero-identifier NL docstring recall (Suite A) + cross-file 2-hop `Caller -> Unmentioned Callee` (Suite B) | Suite A: `86–96%` `R@1`, `95–100%` `R@6`; Suite B: **`58–80%+`** `ref -> def` bridge vs **`1.7–5.0%`** plain `BM25@6` |
| [`bench_familiarity_bridge.py`](benchmarks/bench_familiarity_bridge.py) | Zero-leakage 816-scene prose 2-hop recollection (`4` lowercase motifs + `4` proper nouns; automatic zero-GPU rarity proxy or `--model`) | **`8/8 (100.0%)`** via `FamiliarityAxis` (`L03`, zero regex) vs **`25.0%`** plain BM25 & **`50.0%`** capitalized-noun regex |
| [`bench_musique.py`](benchmarks/bench_musique.py) | Official MuSiQue-Full v1.0 Dev (`--data musique_full_v1.0_dev.jsonl`): pooled Wikipedia unified-corpus `2/3/4`-hop recall + optional `--model` QA | Multi-round `FamiliarityAxis` & regex anchor bridges over `~2,000+` pooled Wikipedia paragraphs |

Both [`multiobserver`](../multiobserver) (identifiable multi-view shared manifold algebra) and `unbundle` (subspace weight surgery + incremental provenance + epistemic routing) are independently installable pure-NumPy packages, meeting cleanly at the shared-manifold basis seam $U_{\text{shared}} = \text{orth}(A_{\text{witness}}) \subset U_{\text{keep}}$.
