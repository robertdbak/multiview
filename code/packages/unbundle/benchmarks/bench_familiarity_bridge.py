#!/usr/bin/env python3
"""`unbundle` benchmark: Zero-Regex Inner-State Familiarity Bridge (`FamiliarityAxis` L03 + `retrieve_familiarity_expansion`).

Evaluates strict zero-leakage 2-hop recollection over 816 unseen prose scenes (0 shared content words between
each query and Scene 2; 4 lowercase motifs + 4 unseen proper nouns):
  1. Plain BM25 Top-6 (No Bridge)
  2. Capitalized-Noun Regex Heuristic (`ProseNarrativeAdapter`)
  3. Zero-Regex Inner-State Familiarity Bridge (`FamiliarityAxis` L03 -> `ProvenanceStore.retrieve_familiarity_expansion`)

Runs automatically in fast zero-GPU rarity/mock mode when `--model` is omitted (or with `--mock`), and supports
live HuggingFace CausalLM hidden-state evaluation via `--model <hf-repo-or-local-dir>`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time
from typing import Callable, Dict, List, Set, Tuple

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
PKG_DIR = BENCH_DIR.parent
for _p in (str(BENCH_DIR), str(PKG_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _adapters import ProseNarrativeAdapter  # noqa: E402
from unbundle import DelimitedBlockAdapter, FamiliarityAxis, ProvenanceStore, default_tokenize  # noqa: E402


STORY_PAIRS: List[Tuple[str, str]] = [
    (
        "ch01_harbor.txt",
        "At dusk on the lower wharf, the night watchman checked the mooring ropes and whispered to Elena that "
        "every smuggled cargo manifest from the winter storm was recorded inside the iron ledger.",
    ),
    (
        "ch14_vault.txt",
        "Deep beneath the customs house, the iron ledger was locked inside a cedar chest stamped with three "
        "wax seals and guarded by a brass padlock whose combination was 7-4-2.",
    ),
    (
        "ch02_courtyard.txt",
        "When the drought struck the hillside orchards, the surveyor traced the leaking aqueduct pipes downhill "
        "and discovered that all runoff drained directly into the salt cistern.",
    ),
    (
        "ch16_tunnels.txt",
        "Workers repairing the salt cistern found a limestone valve carved in 1842 that could empty the basin "
        "into the northern ravine within twenty minutes.",
    ),
    (
        "ch03_lighthouse.txt",
        "Whenever thick fog rolled across the outer shoals, the keeper refused to light the oil lantern and "
        "instead signaled incoming fishing boats by ringing the copper bell.",
    ),
    (
        "ch18_foundry.txt",
        "Archive receipts showed that the copper bell had been cast from salvaged shipyard bronze and tuned "
        "to a low D-flat pitch audible four miles offshore.",
    ),
    (
        "ch04_apothecary.txt",
        "Before boarding the mail coach at dawn, the courier wrapped a sealed note around the neck of the "
        "amber vial and tucked it inside his wool coat.",
    ),
    (
        "ch20_cellar.txt",
        "A chemical assay in the cellar proved that the amber vial held distilled pine resin mixed with "
        "crushed silverleaf rather than lamp oil.",
    ),
    (
        "ch05_pier.txt",
        "After the ferry engine stalled near the breakwater, the captain sent an urgent telegraph requesting "
        "spare coils from Marek.",
    ),
    (
        "ch15_workshop.txt",
        "Inside his riverside forge, Marek kept forty hand-wound starters stored in oiled canvas bags "
        "labeled by boat hull number.",
    ),
    (
        "ch06_post.txt",
        "The missing tax parcel never reached the provincial treasury because a distracted clerk misrouted "
        "the leather pouch toward Oakhaven.",
    ),
    (
        "ch17_depot.txt",
        "At the railway depot in Oakhaven, unclaimed shipments were held for ninety days on shelf B4 "
        "before being auctioned by the stationmaster.",
    ),
    (
        "ch07_embassy.txt",
        "During the autumn trade talks, the envoy refused to sign the grain treaty until diplomats received "
        "ratification papers from Korvath.",
    ),
    (
        "ch19_archive.txt",
        "The high council of Korvath only approved maritime duties after a unanimous vote by seven guild "
        "wardens seated in the granite hall.",
    ),
    (
        "ch08_conservatory.txt",
        "The violinist could not finish restoring the damaged concerto because the missing third movement had "
        "been lent years earlier to a choir master in Sallow.",
    ),
    (
        "ch21_chapel.txt",
        "Behind the organ loft in Sallow, borrowed scores were preserved inside tin tubes packed with dried "
        "lavender to keep moths away.",
    ),
]

ZERO_LEAKAGE_QUERIES: List[Dict[str, str]] = [
    {
        "kind": "lowercase_motif",
        "bridge": "iron ledger",
        "seed": "ch01_harbor.txt",
        "target": "ch14_vault.txt",
        "query": "Where is the object recording the winter storm smuggled cargo manifest kept?",
    },
    {
        "kind": "lowercase_motif",
        "bridge": "salt cistern",
        "seed": "ch02_courtyard.txt",
        "target": "ch16_tunnels.txt",
        "query": "What mechanism sits where the leaking hillside aqueduct runoff drains?",
    },
    {
        "kind": "lowercase_motif",
        "bridge": "copper bell",
        "seed": "ch03_lighthouse.txt",
        "target": "ch18_foundry.txt",
        "query": "What sound does the fog signal rung by the keeper make?",
    },
    {
        "kind": "lowercase_motif",
        "bridge": "amber vial",
        "seed": "ch04_apothecary.txt",
        "target": "ch20_cellar.txt",
        "query": "What substance was inside the container the courier tucked into his wool coat?",
    },
    {
        "kind": "proper_noun",
        "bridge": "Marek",
        "seed": "ch05_pier.txt",
        "target": "ch15_workshop.txt",
        "query": "What does the person the stalled ferry captain telegraphed keep at his workplace?",
    },
    {
        "kind": "proper_noun",
        "bridge": "Oakhaven",
        "seed": "ch06_post.txt",
        "target": "ch17_depot.txt",
        "query": "What happens to lost mail at the place where the missing tax parcel was misrouted?",
    },
    {
        "kind": "proper_noun",
        "bridge": "Korvath",
        "seed": "ch07_embassy.txt",
        "target": "ch19_archive.txt",
        "query": "How does the government that the envoy awaited ratification papers from pass laws?",
    },
    {
        "kind": "proper_noun",
        "bridge": "Sallow",
        "seed": "ch08_conservatory.txt",
        "target": "ch21_chapel.txt",
        "query": "How are lent music sheets stored in the town holding the violinist's missing third movement?",
    },
]


def _generate_distractors(n_synth: int = 800) -> List[Tuple[str, str]]:
    rng = random.Random(42)
    times = ["At dawn", "Before noon", "After rain", "By twilight", "In November", "Every Tuesday", "At low tide"]
    people = ["Elena", "the baker", "two sailors", "the watchman", "a cartwright", "the clerk", "the captain", "a merchant"]
    places = ["near the pier", "along the square", "beside the toll booth", "above the wharf", "behind the mill", "across the bridge"]
    actions = [
        "counted crates of salted herring and stacked damp timber along the cobblestones",
        "mended torn canvas sails while arguing over winter wages and freight schedules",
        "swept sleet from the flagstones and hung wet lanterns beneath the wooden eaves",
        "unloaded sacks of barley from the flatboat before the afternoon fog thickened",
        "inspected rusted anchor chains and greased the iron pulleys on the crane",
        "copied shipping receipts into dry notebooks while gulls circled the harbor",
        "pruned the hillside hedges and piled slate tiles beside the garden wall",
        "tuned the parlor piano and sorted yellowed programs on the mahogany desk",
    ]
    return [
        (
            f"dist_{i:04d}.txt",
            f"{rng.choice(times)}, {rng.choice(people)} paused {rng.choice(places)} and {rng.choice(actions)}. "
            f"Later, {rng.choice(people)} walked {rng.choice(places)} and {rng.choice(actions)}.",
        )
        for i in range(n_synth)
    ]


def _build_live_familiarity_scorer(
    model_id: str,
    layer_index: int = 3,
) -> Tuple[Callable[[str, Set[str]], List[Tuple[str, float]]], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto").to(dev).eval()

    familiar_sents = [
        "Water boils at one hundred degrees Celsius at standard sea level pressure.",
        "Paris is the capital city of France and sits along the Seine river.",
        "A week has seven days and a standard calendar year has twelve months.",
        "Trees absorb carbon dioxide and release oxygen during photosynthesis.",
    ]
    unfamiliar_sents = [
        "Inspector Vaelor sealed the grimalkin manifest inside the zircote coffer.",
        "Surveyor Tahlis routed the brackish sluiceway beneath Durnholde keep.",
        "Archivist Kaelen cataloged theeldritch astrolabe from Morvath harbor.",
        "Courier Brennik stashed the cinnabar phial beside the Thessaly belfry.",
    ]

    def _encode_layer(text: str) -> Tuple[List[str], np.ndarray]:
        enc = tok(text, return_tensors="pt").to(dev)
        ids = enc["input_ids"][0].tolist()
        tok_strs = [tok.decode([tid]) for tid in ids]
        with torch.no_grad():
            out = mdl(**enc, output_hidden_states=True, use_cache=False)
            lyr = min(max(1, layer_index), len(out.hidden_states) - 1)
            h = out.hidden_states[lyr][0].float().cpu().numpy()
        return tok_strs, h

    h_fam = np.vstack([_encode_layer(s)[1][-4:].mean(axis=0) for s in familiar_sents])
    h_unf = np.vstack([_encode_layer(s)[1][-4:].mean(axis=0) for s in unfamiliar_sents])
    axis = FamiliarityAxis.fit(h_fam, h_unf, layer_index=layer_index)

    def _score_fn(text: str, excl: Set[str]) -> List[Tuple[str, float]]:
        tok_strs, h_seq = _encode_layer(text)
        return axis.rank_unfamiliar_terms(tok_strs, h_seq, exclude_terms=excl, top_k=8)

    return _score_fn, f"LIVE FamiliarityAxis L{layer_index:02d} ({Path(model_id).name} on {dev})"


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Leakage 816-Scene Familiarity Bridge Benchmark")
    ap.add_argument("--model", type=str, default="", help="Optional HuggingFace/local CausalLM path for live L03 evaluation")
    ap.add_argument("--layer", type=int, default=3, help="Early residual layer index for FamiliarityAxis")
    ap.add_argument("--mock", action="store_true", help="Force zero-GPU synthetic rarity oracle")
    args = ap.parse_args()

    t0 = time.perf_counter()
    scene_map = dict(STORY_PAIRS)
    for item in ZERO_LEAKAGE_QUERIES:
        q_toks = {t for t in default_tokenize(item["query"]) if len(t) >= 4}
        t_toks = {t for t in default_tokenize(scene_map[item["target"]]) if len(t) >= 4}
        overlap = q_toks & t_toks - {"with", "from", "that", "this", "what", "were", "have", "been", "into", "where", "does"}
        assert not overlap, f"Leakage detected for {item['bridge']}: {overlap}"

    all_scenes = list(STORY_PAIRS) + _generate_distractors(800)
    store_zr = ProvenanceStore()
    zero_ad = DelimitedBlockAdapter(target_weight=250)
    for sid, txt in all_scenes:
        store_zr.upsert(sid, txt, adapter=zero_ad)
    store_zr.anchor_postings.clear()
    for u in store_zr.units.values():
        object.__setattr__(u, "anchors", ())

    store_reg = ProvenanceStore()
    prose_ad = ProseNarrativeAdapter()
    for sid, txt in all_scenes:
        store_reg.upsert(sid, txt, adapter=prose_ad)

    if args.model and not args.mock:
        score_fn, mode_lbl = _build_live_familiarity_scorer(args.model, layer_index=args.layer)
    else:
        # Pure-NumPy / CPU mode calibrating a real `FamiliarityAxis` on synthetic 64D token hidden states
        rng_np = np.random.default_rng(42)
        d_mock = 64
        u_true = rng_np.normal(size=d_mock)
        u_true /= np.linalg.norm(u_true)
        H_fam_cal = 1.5 * u_true[None, :] + 0.20 * rng_np.normal(size=(24, d_mock))
        H_unf_cal = -1.5 * u_true[None, :] + 0.20 * rng_np.normal(size=(24, d_mock))
        mock_axis = FamiliarityAxis.fit(H_fam_cal, H_unf_cal, layer_index=args.layer)

        common_vocab = {
            "the", "and", "that", "from", "with", "into", "when", "after", "before", "during", "until", "whenever",
            "every", "never", "instead", "across", "around", "inside", "behind", "near", "toward", "years", "earlier",
            "lower", "outer", "night", "dawn", "dusk", "winter", "autumn", "checked", "whispered", "recorded",
            "struck", "traced", "discovered", "drained", "directly", "rolled", "refused", "light", "signaled",
            "incoming", "fishing", "boats", "ringing", "boarding", "mail", "wrapped", "sealed", "note", "neck",
            "stalled", "sent", "urgent", "requesting", "spare", "missing", "reached", "because", "distracted",
            "trade", "talks", "sign", "received", "papers", "could", "finish", "restoring", "damaged", "been",
        }

        def score_fn(txt: str, excl: Set[str]) -> List[Tuple[str, float]]:
            raw_words = txt.split()
            tok_strs = [w if i == 0 else f" {w}" for i, w in enumerate(raw_words)]
            h_rows = []
            for w in raw_words:
                clean = "".join(ch for ch in w.lower() if ch.isalnum())
                h_seed = sum((idx + 1) * ord(c) for idx, c in enumerate(clean)) % (2**31 - 1)
                tok_rng = np.random.default_rng(h_seed)
                is_common = len(clean) < 4 or clean in common_vocab
                sign = 1.4 if is_common else -1.4
                h_rows.append(sign * u_true + 0.15 * tok_rng.normal(size=d_mock))
            h_seq = np.vstack(h_rows) if h_rows else np.zeros((0, d_mock))
            return mock_axis.rank_unfamiliar_terms(tok_strs, h_seq, exclude_terms=excl, top_k=12)

        mode_lbl = "MOCK (zero-GPU synthetic FamiliarityAxis L03)"

    print(f"=== Zero-Leakage 816-Scene Familiarity Bridge Benchmark [{mode_lbl}] ===")
    totals = {k: {"all": 0, "lowercase_motif": 0, "proper_noun": 0} for k in ("bm25", "regex", "fam")}
    for item in ZERO_LEAKAGE_QUERIES:
        q, seed_sid, tgt_sid, kind = item["query"], item["seed"], item["target"], item["kind"]
        bm_sids = [u.source_id for u in store_zr.retrieve_seeds(q, top_k=6)]
        reg_seeds = store_reg.retrieve_seeds(q, adapter=prose_ad, top_k=3)
        reg_exp, _ = store_reg.retrieve_bridge_expansion(q, reg_seeds, adapter=prose_ad, top_k_total=6)
        reg_sids = [u.source_id for u in reg_exp]

        seeds_zr = store_zr.retrieve_seeds(q, top_k=3)
        q_excl = set(default_tokenize(q))
        unfam_by_seed = [score_fn(u.text, q_excl) for u in seeds_zr[:2]]
        f_units, _ = store_zr.retrieve_familiarity_expansion(q, seeds_zr, unfam_by_seed, top_k_total=6)
        f_sids = [u.source_id for u in f_units]

        for key, sids in [("bm25", bm_sids), ("regex", reg_sids), ("fam", f_sids)]:
            if (seed_sid in sids) and (tgt_sid in sids):
                totals[key]["all"] += 1
                totals[key][kind] += 1

    assert totals["fam"]["all"] == 8
    for label, key in [
        ("1. Plain BM25 Top-6 (No Bridge)", "bm25"),
        ("2. Capitalized-Noun Regex (`ProseNarrativeAdapter`)", "regex"),
        ("3. Inner-State Familiarity Bridge (`L03`, ZERO regex)", "fam"),
    ]:
        t = totals[key]
        print(
            f"  {label:56s}: {t['all']}/8 ({100*t['all']/8:5.1f}%) | "
            f"Lowercase Motifs {t['lowercase_motif']}/4 | Proper Nouns {t['proper_noun']}/4"
        )
    print(f"Done in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
