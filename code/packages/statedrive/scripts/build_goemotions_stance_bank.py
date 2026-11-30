#!/usr/bin/env python
"""Whole-text StanceBank from GoEmotions (human-labelled, Apache-2.0), checked on EmoBank.

Data (`_data_cache/text_corpora/`):
  - GoEmotions `simplified` (google-research-datasets/go_emotions, Apache-2.0): Reddit comments
    with 27 emotions + neutral. Only single-label comments are used. Native labels are kept.
  - EmoBank (JULIELab, CC-BY-SA 4.0): 10k sentences with human valence/arousal/dominance. Used for
    **evaluation only**, so nothing derived from it ends up in a bank (share-alike stays out).

Capture is `sd.capture_reply_mean` (each text as the reply, empty message), as in the reader.
GoEmotions has no matched neutral/emotion pairs, so the bank is fitted against the global
neutral mean (one pair group).

Stages:
  --sweep         capture every `--stride`-th layer on a train subset + val; pick the layer by
                  val top-1 (test untouched). Writes sweeps/<name>_goemotions_layer_sweep.json
  --hidden-index  fit on all single-label train at that layer; report GoEmotions test once and
                  EmoBank valence correlation (all, fiction). Saves
                  <name>-H<i>_goemotions_stance_bank_commercial.npz (+ .json)

GPU only.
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

_ROOT = _PKG.parents[2]
CORPORA = _ROOT / "_data_cache" / "text_corpora"
DEFAULT_OUT = _ROOT / "_data_cache" / "stance_banks"
NEUTRAL = "neutral"
# GoEmotions paper's sentiment grouping (Demszky et al. 2020); "ambiguous" labels count as 0.
POSITIVE = {"admiration", "amusement", "approval", "caring", "desire", "excitement", "gratitude",
            "joy", "love", "optimism", "pride", "relief"}
NEGATIVE = {"anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment", "fear",
            "grief", "nervousness", "remorse", "sadness"}


def label_names() -> list[str]:
    import re

    names = re.findall(r"^\s+'?(\d+)'?: (\w+)", (CORPORA / "go_emotions" / "README.md").read_text(), re.M)
    out = [n for _, n in sorted(((int(i), n) for i, n in names))][:28]
    if len(out) != 28 or out[27] != NEUTRAL:
        raise SystemExit(f"unexpected GoEmotions label list: {out}")
    return out


def load_split(split: str, names: list[str]) -> tuple[list[str], list[str]]:
    import pandas as pd

    df = pd.read_parquet(CORPORA / "go_emotions" / "simplified" / f"{split}-00000-of-00001.parquet")
    df = df[df.labels.map(len) == 1]
    return df.text.tolist(), [names[int(l[0])] for l in df.labels]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sweep", action="store_true")
    g.add_argument("--hidden-index", type=int)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--sweep-train", type=int, default=12000, help="train subset size for the sweep")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; refusing to run on CPU")
    names = label_names()
    hf = sd.HFSteer(args.model, device="cuda")
    name = args.name or Path(args.model.rstrip("/")).name
    n_hidden = int(hf.model.config.num_hidden_layers)

    def capture(texts: list[str], layers: list[int], tag: str) -> np.ndarray:
        X = np.zeros((len(texts), len(layers), int(hf.model.config.hidden_size)), dtype=np.float32)
        t0 = time.time()
        for i, t in enumerate(texts):
            if len(layers) == 1:
                X[i, 0] = sd.capture_reply_mean(hf.model, hf.tok, t, hidden_index=layers[0])
            else:
                X[i] = sd.capture_reply_mean_all(hf.model, hf.tok, t)[layers]
            if (i + 1) % 2000 == 0:
                el = time.time() - t0
                print(f"  {tag}: {i + 1}/{len(texts)} ({el:.0f}s, ~{el / (i + 1) * (len(texts) - i - 1):.0f}s left)", flush=True)
        return X

    def fit(X: np.ndarray, y: list[str], h: int) -> sd.StanceBank:
        return sd.StanceBank.fit_paired(
            X.astype(np.float64), y, ["all"] * len(y), neutral_label=NEUTRAL,
            modality="text_llm", model_name=f"{name}-H{h}", deconfound_common=True,
        )

    def acc(bank: sd.StanceBank, X: np.ndarray, y: list[str]) -> tuple[float, float]:
        t1 = t3 = n = 0
        for x, lab in zip(X, y):
            if lab == NEUTRAL:
                continue
            s = bank.read(x.astype(np.float64), baseline=bank.neutral_mean, mode="ridge")
            r = sorted(s, key=s.get, reverse=True)
            t1 += r[0] == lab
            t3 += lab in r[:3]
            n += 1
        return t1 / n, t3 / n

    tr_x, tr_y = load_split("train", names)
    va_x, va_y = load_split("validation", names)
    print(f"{name}: {n_hidden} layers; single-label train {len(tr_x)}, val {len(va_x)}", flush=True)

    if args.sweep:
        rng = np.random.default_rng(0)
        sub = rng.choice(len(tr_x), size=min(args.sweep_train, len(tr_x)), replace=False)
        layers = list(range(args.stride, n_hidden + 1, args.stride))
        Xtr = capture([tr_x[i] for i in sub], layers, "sweep-train")
        Xva = capture(va_x, layers, "sweep-val")
        ytr = [tr_y[i] for i in sub]
        res = []
        for j, h in enumerate(layers):
            v1, v3 = acc(fit(Xtr[:, j], ytr, h), Xva[:, j], va_y)
            res.append({"hidden_index": h, "depth": round(h / n_hidden, 3), "val_top1": round(v1, 4), "val_top3": round(v3, 4)})
            print(f"  H{h:<3d} ({h / n_hidden:.0%})  val top1 {v1:6.1%}  top3 {v3:6.1%}", flush=True)
        best = max(res, key=lambda r: (r["val_top1"], r["val_top3"]))
        print(f"best by val {name}: H{best['hidden_index']} top1 {best['val_top1']:.1%} top3 {best['val_top3']:.1%}")
        (args.out / "sweeps").mkdir(parents=True, exist_ok=True)
        (args.out / "sweeps" / f"{name}_goemotions_layer_sweep.json").write_text(json.dumps(
            {"model": args.model, "sweep_train": int(len(sub)), "val": len(va_x), "best": best, "layers": res}, indent=2))
        return 0

    h = int(args.hidden_index)
    te_x, te_y = load_split("test", names)
    bank = fit(capture(tr_x, [h], "train")[:, 0], tr_y, h)
    t1, t3 = acc(bank, capture(te_x, [h], "test")[:, 0], te_y)
    print(f"GoEmotions test (single-label, non-neutral): top1 {t1:.1%}  top3 {t3:.1%}  (27 classes, chance {1 / 27:.1%})")

    import pandas as pd

    eb = pd.read_csv(CORPORA / "emobank" / "emobank.csv").merge(
        pd.read_csv(CORPORA / "emobank" / "meta.tsv", sep="\t")[["id", "category"]], on="id", how="left")
    Xe = capture(eb.text.astype(str).tolist(), [h], "emobank")[:, 0]
    val = np.zeros(len(eb))
    for i, x in enumerate(Xe):
        s = bank.read(x.astype(np.float64), baseline=bank.neutral_mean, mode="ridge")
        val[i] = sum(v for k, v in s.items() if k in POSITIVE) - sum(v for k, v in s.items() if k in NEGATIVE)
    fic = (eb.category == "fiction").to_numpy()
    r_all, r_fic = spearman(val, eb.V.to_numpy()), spearman(val[fic], eb.V.to_numpy()[fic])
    print(f"EmoBank valence Spearman: all {r_all:+.3f} (n={len(eb)})  fiction {r_fic:+.3f} (n={int(fic.sum())})")

    out_p = args.out / f"{name}-H{h}_goemotions_stance_bank_commercial.npz"
    bank.save_npz(out_p)
    out_p.with_suffix(".json").write_text(json.dumps({
        "model": args.model, "hidden_index": h, "train": "GoEmotions simplified, single-label (Apache-2.0)",
        "capture": "statedrive.capture_reply_mean, empty message", "fit_rows": len(tr_x),
        "goemotions_test_top1": round(t1, 4), "goemotions_test_top3": round(t3, 4),
        "emobank_valence_spearman_all": round(r_all, 4), "emobank_valence_spearman_fiction": round(r_fic, 4),
        "emobank_licence_note": "EmoBank (CC-BY-SA 4.0) used for evaluation only",
    }, indent=2))
    print(f"saved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
