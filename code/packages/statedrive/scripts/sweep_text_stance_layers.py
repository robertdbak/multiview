#!/usr/bin/env python
"""Sweep every hidden layer of a text LLM for whole-reply StanceBank quality on Stance-21.

One forward pass per reply (`sd.capture_reply_mean_all`, the same capture the reader uses) gives
all layers. For each layer, a StanceBank is fitted on train/val scenarios and scored on held-out
test replies:
  top1   : exact emotion out of 20 (chance 5%)
  top3   : true emotion among the 3 highest scores (chance 15%)
  group  : top-1 mapped to coarse groups of near-synonyms (see GROUPS; chance ~1/9)

GPU only. Writes `<out>/sweeps/<name>_layer_sweep.json`.

Usage:
    python scripts/sweep_text_stance_layers.py --model Qwen/Qwen2.5-0.5B-Instruct
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PKG))

import statedrive as sd  # noqa: E402

DEFAULT_CORPUS = _PKG / "data" / "corpora" / "stance_21_commercial.json"
DEFAULT_OUT = _PKG.parents[2] / "_data_cache" / "stance_banks"
NEUTRAL = "neutral"
GROUPS = {
    "anger": ["angry", "furious"],
    "joy": ["happy", "amused", "playful", "excited"],
    "fear": ["fearful", "panicked", "worried"],
    "contempt": ["contemptuous", "disgusted", "sarcastic"],
    "sadness": ["sad", "disappointed"],
    "low_energy": ["tired", "bored", "calm"],
    "tender": ["tender"],
    "surprise": ["surprised"],
    "stern": ["stern"],
}
GROUP_OF = {e: g for g, es in GROUPS.items() for e in es}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; refusing to run on CPU")
    rows = json.loads(args.corpus.read_text())
    emos = sorted({r["emotion"] for r in rows} - {NEUTRAL})
    missing = set(emos) - set(GROUP_OF)
    if missing:
        raise SystemExit(f"emotions without a group: {sorted(missing)}")
    pair_split = {r["pair_key"]: r["split"] for r in rows}
    fit_i = [i for i, r in enumerate(rows) if pair_split[r["pair_key"]] in ("train", "val")]
    test_i = [i for i, r in enumerate(rows) if pair_split[r["pair_key"]] == "test" and r["emotion"] != NEUTRAL]

    hf = sd.HFSteer(args.model, device="cuda")
    name = args.name or Path(args.model.rstrip("/")).name
    t0 = time.time()
    feats = None
    for i, r in enumerate(rows):
        A = sd.capture_reply_mean_all(hf.model, hf.tok, r["reply"], context=r["prompt"])
        if feats is None:
            feats = np.zeros((len(rows),) + A.shape, dtype=np.float32)
            print(f"{name}: {A.shape[0]} hidden indices x dim {A.shape[1]} on cuda", flush=True)
        feats[i] = A
        if (i + 1) % 700 == 0:
            print(f"  captured {i + 1}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)

    res = []
    for h in range(1, feats.shape[1]):  # skip 0 = embeddings
        X = feats[:, h].astype(np.float64)
        bank = sd.StanceBank.fit_paired(
            X[fit_i], [rows[i]["emotion"] for i in fit_i], [rows[i]["pair_key"] for i in fit_i],
            group_keys=[str(rows[i]["group_id"]) for i in fit_i], neutral_label=NEUTRAL,
            modality="text_llm", model_name=f"{name}-H{h}", deconfound_common=True,
        )
        t1 = t3 = tg = 0
        for i in test_i:
            s = bank.read(X[i], baseline=bank.neutral_mean, mode="ridge")
            ranked = sorted(s, key=s.get, reverse=True)
            true = rows[i]["emotion"]
            t1 += ranked[0] == true
            t3 += true in ranked[:3]
            tg += GROUP_OF[ranked[0]] == GROUP_OF[true]
        n = len(test_i)
        res.append({"hidden_index": h, "depth": round(h / (feats.shape[1] - 1), 3),
                    "top1": round(t1 / n, 4), "top3": round(t3 / n, 4), "group": round(tg / n, 4)})
        print(f"  H{h:<3d} ({res[-1]['depth']:.0%})  top1 {t1 / n:6.1%}  top3 {t3 / n:6.1%}  group {tg / n:6.1%}", flush=True)

    best = max(res, key=lambda r: (r["top1"], r["top3"]))
    print(f"best {name}: H{best['hidden_index']} top1 {best['top1']:.1%} top3 {best['top3']:.1%} group {best['group']:.1%}")
    (args.out / "sweeps").mkdir(parents=True, exist_ok=True)
    (args.out / "sweeps" / f"{name}_layer_sweep.json").write_text(json.dumps(
        {"model": args.model, "test_replies": len(test_i), "groups": GROUPS, "best": best, "layers": res}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
