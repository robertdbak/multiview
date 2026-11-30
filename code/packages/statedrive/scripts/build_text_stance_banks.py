#!/usr/bin/env python
"""Build whole-reply text-LLM StanceBanks from the commercial Stance-21 corpus.

Each corpus reply is captured with `sd.capture_reply_mean` (prompt as the message, mean hidden
state over the reply's tokens). This is the same function the audiobook reader uses at read
time, so the bank is always read the way it was fitted. Per-reply features for every corpus row
are also saved to `<out>/features/` (input to `build_shared_text_stance_banks.py`). `StanceBank.fit_paired` subtracts each
scenario's neutral reply.

Scenarios are split by their corpus `split`: train/val fit the bank, test is held out. The
held-out check reports top-1 accuracy over the 20 emotions (chance = 5%).

Usage:
    python scripts/build_text_stance_banks.py --model Qwen/Qwen2.5-0.5B-Instruct --hidden-index 14
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PKG))

import statedrive as sd  # noqa: E402

DEFAULT_CORPUS = _PKG / "data" / "corpora" / "stance_21_commercial.json"
DEFAULT_OUT = _PKG.parents[2] / "_data_cache" / "stance_banks"
NEUTRAL = "neutral"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--name", default=None, help="bank file prefix (default: last path part of --model)")
    ap.add_argument("--hidden-index", type=int, required=True,
                    help="index into HF output_hidden_states (0 = embeddings, i = after block i-1)")
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    rows = json.loads(args.corpus.read_text())
    bad = [r["idx"] for r in rows if r.get("tier") != "commercial"]
    if bad:
        raise SystemExit(f"corpus has {len(bad)} non-commercial rows (e.g. idx {bad[:5]}); refusing")

    pair_split: dict[str, str] = {}
    for r in rows:
        prev = pair_split.setdefault(r["pair_key"], r["split"])
        if prev != r["split"]:
            raise SystemExit(f"scenario {r['pair_key']} spans splits {prev!r}/{r['split']!r}")
    fit_rows = [r for r in rows if pair_split[r["pair_key"]] in ("train", "val")]
    test_rows = [r for r in rows if pair_split[r["pair_key"]] == "test" and r["emotion"] != NEUTRAL]

    hf = sd.HFSteer(args.model, device=args.device)
    n_hidden = int(hf.model.config.num_hidden_layers) + 1
    if not 0 < args.hidden_index < n_hidden:
        raise SystemExit(f"--hidden-index {args.hidden_index} out of range (1..{n_hidden - 1})")
    name = args.name or Path(args.model.rstrip("/")).name
    tag = f"{name}-H{args.hidden_index}"

    def feat(r: dict) -> np.ndarray:
        return sd.capture_reply_mean(
            hf.model, hf.tok, r["reply"], context=r["prompt"], hidden_index=args.hidden_index
        )

    t0 = time.time()
    feats = np.zeros((len(rows), int(hf.model.config.hidden_size)), dtype=np.float64)
    for i, r in enumerate(rows):
        feats[i] = feat(r)
        if (i + 1) % 500 == 0:
            print(f"  captured {i + 1}/{len(rows)} replies ({time.time() - t0:.0f}s)", flush=True)
    pos = {r["idx"]: i for i, r in enumerate(rows)}
    H = feats[[pos[r["idx"]] for r in fit_rows]]
    print(f"fit: {len(fit_rows)} replies, dim {H.shape[1]}")

    bank = sd.StanceBank.fit_paired(
        H,
        [r["emotion"] for r in fit_rows],
        [r["pair_key"] for r in fit_rows],
        group_keys=[str(r["group_id"]) for r in fit_rows],
        neutral_label=NEUTRAL,
        modality="text_llm",
        model_name=tag,
        deconfound_common=True,
    )

    hits, confusion = 0, Counter()
    for r in test_rows:
        scores = bank.read(feats[pos[r["idx"]]], baseline=bank.neutral_mean, mode="ridge")
        pred = max(scores, key=scores.get)
        hits += pred == r["emotion"]
        confusion[pred] += 1
    acc = hits / max(len(test_rows), 1)
    print(f"held-out test: top-1 {acc:.1%} over {len(test_rows)} replies (chance {1 / 20:.0%})")
    print("  most-predicted:", ", ".join(f"{k}:{v}" for k, v in confusion.most_common(5)))

    args.out.mkdir(parents=True, exist_ok=True)
    out_p = args.out / f"{tag}_stance_bank_commercial.npz"
    bank.save_npz(out_p)
    meta = {
        "model": args.model,
        "hidden_index": args.hidden_index,
        "capture": "statedrive.capture_reply_mean (REPLY_TEMPLATE, mean over reply tokens)",
        "corpus": args.corpus.name,
        "fit_replies": len(fit_rows),
        "test_top1": round(acc, 4),
        "test_replies": len(test_rows),
    }
    out_p.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    feat_dir = args.out / "features"
    feat_dir.mkdir(exist_ok=True)
    np.savez_compressed(
        feat_dir / f"{tag}_reply_features_commercial.npz",
        features=feats.astype(np.float32),
        idx=np.array([r["idx"] for r in rows]),
    )
    print(f"saved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
