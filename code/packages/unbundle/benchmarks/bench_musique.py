#!/usr/bin/env python3
"""Standard Public Multi-Hop Benchmark: MuSiQue-Full v1.0 Dev (`bench_musique.py`).

Evaluates `unbundle` on official MuSiQue-Full v1.0 (`2-hop`, `3-hop`, `4-hop` answerable + hard in-domain
unanswerable traps) under Unified Corpus Retrieval (HippoRAG-style): all unique Wikipedia paragraphs from
the evaluated slice are pooled into ONE unified `ProvenanceStore`, measuring Supporting-Paragraph Recall@K
and Full-Chain Recall@K across:
  - Plain `BM25@K` (No Bridge)
  - `ProseNarrativeAdapter` Regex Anchor Bridge `@K`
  - `FamiliarityAxis` (`L03`) Zero-Regex Familiarity Bridge `@K` (corpus-rarity proxy by default, or live
    HuggingFace CausalLM hidden states when `--model` is supplied).

Usage:
  # Fast 0-GPU unified-corpus retrieval evaluation on MuSiQue JSONL (`bdsaglam/musique`):
  python unbundle/benchmarks/bench_musique.py --data /path/to/musique_full_v1.0_dev.jsonl --n-per-hop 40

  # Live HuggingFace CausalLM FamiliarityAxis(L03) + ThreeBandCorpusEngine grounded QA:
  python unbundle/benchmarks/bench_musique.py --data /path/to/musique_full_v1.0_dev.jsonl --n-per-hop 20 --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import string
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
PKG_DIR = BENCH_DIR.parent
for _p in (str(BENCH_DIR), str(PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _adapters import ProseNarrativeAdapter  # noqa: E402
from unbundle import (  # noqa: E402
    DelimitedBlockAdapter,
    DraftUnit,
    FamiliarityAxis,
    ProvenanceStore,
    ProvenanceUnit,
    ThreeBandCorpusEngine,
    default_tokenize,
)


class _MuSiQueQAAdapter(ProseNarrativeAdapter):
    """Short-span QA prompt adapter matching MuSiQue's 1–5 word EM/F1 evaluation rubric."""

    adapter_id: str = "musique_qa"

    def format_query(self, units: Sequence[ProvenanceUnit], query: str) -> str:
        excerpts = "\n\n".join(f"[{u.header}]\n{u.text}" for u in units)
        return (
            "Answer the question using ONLY the provided Wikipedia excerpts. "
            "Reply with ONLY the exact short answer (1-5 words, no explanation). "
            f"If the excerpts do not contain enough information, reply ONLY: '{self.abstain_text}'\n\n"
            f"Excerpts:\n{excerpts}\n\nQuestion: {query}\nShort Answer:"
        )


class _TitleDefinesAdapter(DelimitedBlockAdapter):
    """Zero-regex adapter recording each document's title line as `defines`."""

    adapter_id: str = "title_defines"

    def segment(self, source_id: str, raw_text: str, metadata=None):
        lines = raw_text.splitlines()
        title = lines[0].strip() if lines else ""
        title_toks = tuple(dict.fromkeys([title, *(t for t in default_tokenize(title) if len(t) >= 3)])) if title else ()
        return [
            DraftUnit(
                text=raw_text,
                scope=source_id,
                header=title or source_id,
                start_offset=0,
                end_offset=len(raw_text),
                defines=title_toks,
                anchors=(),
                references=(),
                terms=default_tokenize(raw_text),
            )
        ]


def _norm_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _token_f1(pred: str, golds: Sequence[str]) -> float:
    p_toks = _norm_answer(pred).split()
    if not p_toks:
        return 0.0
    best = 0.0
    p_cnt = Counter(p_toks)
    for g in golds:
        g_toks = _norm_answer(g).split()
        if not g_toks:
            continue
        common = sum((p_cnt & Counter(g_toks)).values())
        if common == 0:
            continue
        prec = common / len(p_toks)
        rec = common / len(g_toks)
        best = max(best, 2.0 * prec * rec / (prec + rec))
    return best


def _exact_match(pred: str, golds: Sequence[str]) -> float:
    np_ = _norm_answer(pred)
    return 1.0 if any(_norm_answer(g) in np_ or np_ == _norm_answer(g) for g in golds if g) else 0.0


def _hop_bucket(row_id: str) -> str:
    prefix = row_id.split("_")[0]
    if prefix.startswith("2hop"):
        return "2hop"
    if prefix.startswith("3hop"):
        return "3hop"
    return "4hop"


def _load_balanced_slice(
    jsonl_path: Path,
    *,
    n_per_hop: int,
    n_unanswerable: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    by_hop_ans: Dict[str, List[Dict[str, Any]]] = {"2hop": [], "3hop": [], "4hop": []}
    unans: List[Dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            hb = _hop_bucket(row["id"])
            if row.get("answerable"):
                if len(by_hop_ans[hb]) < n_per_hop:
                    by_hop_ans[hb].append(row)
            else:
                if len(unans) < n_unanswerable:
                    unans.append(row)
            if all(len(v) >= n_per_hop for v in by_hop_ans.values()) and len(unans) >= n_unanswerable:
                break
    ans_rows = [*by_hop_ans["2hop"], *by_hop_ans["3hop"], *by_hop_ans["4hop"]]
    return ans_rows, unans


def _build_unified_stores(
    rows: Sequence[Dict[str, Any]],
) -> Tuple[ProvenanceStore, ProvenanceStore, ProseNarrativeAdapter, DelimitedBlockAdapter, Dict[Tuple[str, str], str]]:
    """Pool all unique Wikipedia paragraphs from `rows` into ONE unified `ProvenanceStore`."""
    unique_paras: Dict[Tuple[str, str], str] = {}
    for row in rows:
        for p in row["paragraphs"]:
            key = (p["title"].strip(), p["paragraph_text"].strip())
            if key not in unique_paras:
                unique_paras[key] = f"wiki_{len(unique_paras):05d}::{p['title'].strip()}"

    store_zr = ProvenanceStore()
    zero_ad = _TitleDefinesAdapter(target_weight=512)
    store_reg = ProvenanceStore()
    prose_ad = ProseNarrativeAdapter(target_words=512)

    for (title, body), sid in unique_paras.items():
        full_txt = f"{title}\n{body}"
        store_zr.upsert(sid, full_txt, adapter=zero_ad)
        store_reg.upsert(sid, full_txt, adapter=prose_ad)

    store_zr.anchor_postings.clear()
    for u in store_zr.units.values():
        object.__setattr__(u, "anchors", ())

    return store_zr, store_reg, prose_ad, zero_ad, unique_paras


class _HFCausalLMBackend:
    """Minimal HuggingFace `GenerativeBackend` implementing `encode_state`, `generate`, and `FamiliarityAxis`."""

    def __init__(self, model_id: str, fam_layer: int = 3) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto").to(self.device).eval()
        n_layers = int(getattr(self.model.config, "num_hidden_layers", 24))
        self.gate_layer = max(1, int(round(2.0 * n_layers / 3.0)))
        self.fam_layer = min(max(1, int(fam_layer)), n_layers)

        fam_sents = [
            "Paris is the capital of France and sits on the Seine river.",
            "Water freezes at zero degrees Celsius under normal pressure.",
            "Earth orbits the Sun once every three hundred sixty five days.",
        ]
        unf_sents = [
            "Inspector Vaelor locked the zircote ledger inside Durnholde vault.",
            "Archivist Kaelen shipped cinnabar phials across Morvath harbor.",
            "Surveyor Tahlis repaired the sluiceway beneath Oakhaven chapel.",
        ]
        hf = np.vstack([self._hidden_seq(s, self.fam_layer)[1][-4:].mean(axis=0) for s in fam_sents])
        hu = np.vstack([self._hidden_seq(s, self.fam_layer)[1][-4:].mean(axis=0) for s in unf_sents])
        self.fam_axis = FamiliarityAxis.fit(hf, hu, layer_index=self.fam_layer)

    def _hidden_seq(self, text: str, layer_idx: int) -> Tuple[List[str], np.ndarray]:
        enc = self.tok(text, return_tensors="pt", truncation=True, max_length=2048).to(self.device)
        ids = enc["input_ids"][0].tolist()
        toks = [self.tok.decode([tid]) for tid in ids]
        with self._torch.no_grad():
            out = self.model(**enc, output_hidden_states=True, use_cache=False)
            h = out.hidden_states[layer_idx][0].float().cpu().numpy()
        return toks, h

    def encode_state(self, prompt: str) -> Tuple[np.ndarray, int]:
        toks, h = self._hidden_seq(prompt, self.gate_layer)
        return h[-1].astype(np.float32), len(toks)

    def score_familiarity_terms(
        self, text: str, *, exclude_terms: Optional[Set[str]] = None, top_k: int = 10
    ) -> List[Tuple[str, float]]:
        toks, h = self._hidden_seq(text, self.fam_layer)
        return self.fam_axis.rank_unfamiliar_terms(toks, h, exclude_terms=exclude_terms, top_k=top_k)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        steer_vec: Optional[np.ndarray] = None,
        steer_angle_rad: float = 0.0,
    ) -> Tuple[str, int]:
        _ = (steer_vec, steer_angle_rad)
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.device)
        in_len = int(enc["input_ids"].shape[1])
        with self._torch.no_grad():
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
        ans = self.tok.decode(gen[0, in_len:], skip_special_tokens=True).strip()
        return ans, int(gen.shape[1])


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Unified-Corpus Multi-Hop Retrieval & Grounded QA Benchmark on MuSiQue-Full v1.0 Dev"
    )
    ap.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to `musique_full_v1.0_dev.jsonl` (download from `bdsaglam/musique` on HuggingFace)",
    )
    ap.add_argument("--n-per-hop", type=int, default=30, help="Answerable questions per hop tier (2/3/4-hop)")
    ap.add_argument("--n-unans", type=int, default=20, help="Hard in-domain unanswerable traps for live QA eval")
    ap.add_argument("--top-k", type=int, default=6, help="Total context budget K for retrieval evaluation")
    ap.add_argument("--model", type=str, default="", help="Optional HF/local CausalLM for live FamiliarityAxis + QA")
    ap.add_argument("--eval-qa", type=int, default=18, help="Number of answerable questions for live end-to-end QA")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional path to save JSON benchmark scorecard")
    args = ap.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"MuSiQue dev file not found at {args.data}. Download `musique_full_v1.0_dev.jsonl` from `bdsaglam/musique`."
        )

    t0 = time.perf_counter()
    ans_rows, unans_rows = _load_balanced_slice(args.data, n_per_hop=args.n_per_hop, n_unanswerable=args.n_unans)
    store_zr, store_reg, prose_ad, _zero_ad, unique_paras = _build_unified_stores([*ans_rows, *unans_rows])
    print(
        f"=== MuSiQue-Full v1.0 Dev Benchmark (Unified Corpus: {len(unique_paras):,} unique Wikipedia paragraphs) ===\n"
        f"    Answerable slice: {len(ans_rows)} ({args.n_per_hop}x 2hop/3hop/4hop) | Unanswerable traps: {len(unans_rows)}",
        flush=True,
    )

    backend: Optional[_HFCausalLMBackend] = None
    if args.model:
        print(f"[Model] Loading `{args.model}` + calibrating FamiliarityAxis(L03)...", flush=True)
        backend = _HFCausalLMBackend(args.model, fam_layer=3)

    def _rarity_proxy(txt: str, excl: Set[str]) -> List[Tuple[str, float]]:
        toks = [t for t in dict.fromkeys(default_tokenize(txt)) if len(t) >= 4 and t not in excl]
        ranked = sorted(toks, key=lambda t: len(store_zr.term_postings.get(t, ())))
        return [(t, -0.20) for t in ranked[:10]]

    fam_scorer: Callable[[str, Set[str]], List[Tuple[str, float]]] = (
        (lambda txt, excl: backend.score_familiarity_terms(txt, exclude_terms=excl, top_k=10))
        if backend is not None
        else _rarity_proxy
    )

    methods = ["bm25", "regex_bridge", "fam_1round", "fam_iter2"]
    stats: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        m: {hb: {"sup_recall": [], "full_chain": [], "k_used": []} for hb in ("2hop", "3hop", "4hop")}
        for m in methods
    }

    for row in ans_rows:
        hb = _hop_bucket(row["id"])
        q = row["question"]
        gold_sids = {
            unique_paras[(p["title"].strip(), p["paragraph_text"].strip())]
            for p in row["paragraphs"]
            if p.get("is_supporting")
        }
        if not gold_sids:
            continue

        bm_sids = {u.source_id for u in store_zr.retrieve_seeds(q, top_k=args.top_k)}
        reg_seeds = store_reg.retrieve_seeds(q, adapter=prose_ad, top_k=3)
        reg_exp, _ = store_reg.retrieve_bridge_expansion(q, reg_seeds, adapter=prose_ad, top_k_total=args.top_k)
        reg_sids = {u.source_id for u in reg_exp}

        seeds_zr = store_zr.retrieve_seeds(q, top_k=3)
        q_excl = set(default_tokenize(q))
        unfam_by_seed = [fam_scorer(u.text, q_excl) for u in seeds_zr[:2]]
        fam_units, _ = store_zr.retrieve_familiarity_expansion(q, seeds_zr, unfam_by_seed, top_k_total=args.top_k)

        iter_units, _ = store_zr.retrieve_iterative_familiarity_expansion(
            q,
            seeds_zr,
            lambda u, excl: fam_scorer(u.text, excl),
            top_k_total=args.top_k,
            max_rounds=2,
            higher_is_better=False,
        )

        preds: Dict[str, Set[str]] = {
            "bm25": bm_sids,
            "regex_bridge": reg_sids,
            "fam_1round": {u.source_id for u in fam_units},
            "fam_iter2": {u.source_id for u in iter_units},
        }
        for m, pred_sids in preds.items():
            rec = len(gold_sids & pred_sids) / len(gold_sids)
            full = 1.0 if gold_sids.issubset(pred_sids) else 0.0
            stats[m][hb]["sup_recall"].append(rec)
            stats[m][hb]["full_chain"].append(full)
            stats[m][hb]["k_used"].append(float(len(pred_sids)))

    print(f"\n[Part 1] Unified-Corpus Retrieval Recollection (Top-{args.top_k} over {len(unique_paras):,} paragraphs):", flush=True)
    summary_ret: Dict[str, Any] = {}
    for m in methods:
        all_sup = [v for hb in ("2hop", "3hop", "4hop") for v in stats[m][hb]["sup_recall"]]
        all_full = [v for hb in ("2hop", "3hop", "4hop") for v in stats[m][hb]["full_chain"]]
        all_k = [v for hb in ("2hop", "3hop", "4hop") for v in stats[m][hb]["k_used"]]
        row_str = (
            f"  {m:16s} (k={np.mean(all_k):4.1f}) | ALL: SupRec={100*np.mean(all_sup):5.1f}% FullChain={100*np.mean(all_full):5.1f}% | "
            + " | ".join(
                f"{hb}: Sup={100*np.mean(stats[m][hb]['sup_recall']):4.1f}% Full={100*np.mean(stats[m][hb]['full_chain']):4.1f}%"
                for hb in ("2hop", "3hop", "4hop")
            )
        )
        print(row_str, flush=True)
        summary_ret[m] = {
            "avg_k": float(np.mean(all_k)),
            "all_sup_recall": float(np.mean(all_sup)),
            "all_full_chain": float(np.mean(all_full)),
            "by_hop": {
                hb: {
                    "sup_recall": float(np.mean(stats[m][hb]["sup_recall"])),
                    "full_chain": float(np.mean(stats[m][hb]["full_chain"])),
                }
                for hb in ("2hop", "3hop", "4hop")
            },
        }

    summary_qa: Dict[str, Any] = {}
    if backend is not None and args.eval_qa > 0:
        qa_ad = _MuSiQueQAAdapter()
        eng_qa = ThreeBandCorpusEngine.calibrate(backend, adapter=qa_ad)
        eng_qa.recalibrate_for_store(backend, store_zr, adapter=qa_ad, n_anchors=8, window_k=5)
        per_h = max(1, args.eval_qa // 3)
        qa_ans = [
            *[r for r in ans_rows if _hop_bucket(r["id"]) == "2hop"][:per_h],
            *[r for r in ans_rows if _hop_bucket(r["id"]) == "3hop"][:per_h],
            *[r for r in ans_rows if _hop_bucket(r["id"]) == "4hop"][:per_h],
        ]
        f1s, ems, false_abs, kvs = [], [], [], []
        for row in qa_ans:
            res = eng_qa.run(backend, store_zr, row["question"], adapter=qa_ad)
            golds = [row["answer"], *row.get("answer_aliases", [])]
            kvs.append(res.kv_reduction_x)
            false_abs.append(1.0 if res.abstained else 0.0)
            f1s.append(0.0 if res.abstained else _token_f1(res.answer, golds))
            ems.append(0.0 if res.abstained else _exact_match(res.answer, golds))

        trap_abs = []
        for row in unans_rows[: args.n_unans]:
            res = eng_qa.run(backend, store_zr, row["question"], adapter=qa_ad)
            trap_abs.append(1.0 if res.abstained else 0.0)

        summary_qa = {
            "n_answerable": len(qa_ans),
            "n_unanswerable": len(trap_abs),
            "answer_f1": float(np.mean(f1s)),
            "answer_em": float(np.mean(ems)),
            "false_abstention_rate": float(np.mean(false_abs)),
            "trap_abstention_rate": float(np.mean(trap_abs)),
            "mean_kv_reduction_x": float(np.mean(kvs)),
        }
        print(
            f"\n[Part 2] Live Grounded QA + Hard MuSiQue-Full Traps:\n"
            f"  Answerable (N={len(qa_ans)}): F1={100*summary_qa['answer_f1']:.1f}% | EM={100*summary_qa['answer_em']:.1f}% | "
            f"False-Abstain={100*summary_qa['false_abstention_rate']:.1f}% | KV Cut={summary_qa['mean_kv_reduction_x']:.1f}x\n"
            f"  Unanswerable Traps (N={len(trap_abs)}): Abstention={100*summary_qa['trap_abstention_rate']:.1f}%",
            flush=True,
        )

    payload = {
        "benchmark": "MuSiQue-Full v1.0 Dev (Unified Corpus)",
        "unique_paragraphs": len(unique_paras),
        "n_answerable_retrieval": len(ans_rows),
        "top_k": args.top_k,
        "retrieval": summary_ret,
        "live_qa": summary_qa,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved scorecard -> {args.out_json} ({payload['elapsed_s']}s)", flush=True)
    else:
        print(f"\nDone in {payload['elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
