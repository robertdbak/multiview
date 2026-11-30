#!/usr/bin/env python
"""Cross-model shared-signal StanceBanks: 4 text LLMs as observers of the same replies.

Inputs are the per-reply features saved by `build_text_stance_banks.py`
(`<bank_dir>/features/*_reply_features_commercial.npz`). Every model reads the same Stance-21
replies, so each is an imperfect observer of one underlying state. `observer-lab` calibrates on
the train/val replies only (no emotion labels used), then each model's features are denoised
with **its own solo glasses** (`denoise(solo=True)`), i.e. using only that model, which is what
the audiobook reader has at read time. StanceBanks are fitted on the denoised train/val
features and scored on held-out test replies, next to the raw-feature banks.

Usage:
    python scripts/build_shared_text_stance_banks.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PKG))
sys.path.insert(0, str(_PKG.parent / "observer-lab"))
sys.path.insert(0, str(_PKG.parent / "multiobserver"))

import observer_lab as ol  # noqa: E402
import statedrive as sd  # noqa: E402

DEFAULT_CORPUS = _PKG / "data" / "corpora" / "stance_21_commercial.json"
DEFAULT_BANKS = _PKG.parents[2] / "_data_cache" / "stance_banks"
NEUTRAL = "neutral"


def fit_and_score(F: np.ndarray, rows: list[dict], fit_i: np.ndarray, test_i: np.ndarray, name: str):
    bank = sd.StanceBank.fit_paired(
        F[fit_i],
        [rows[i]["emotion"] for i in fit_i],
        [rows[i]["pair_key"] for i in fit_i],
        group_keys=[str(rows[i]["group_id"]) for i in fit_i],
        neutral_label=NEUTRAL,
        modality="text_llm",
        model_name=name,
        deconfound_common=True,
    )
    hits, conf = 0, Counter()
    for i in test_i:
        s = bank.read(F[i], baseline=bank.neutral_mean, mode="ridge")
        p = max(s, key=s.get)
        hits += p == rows[i]["emotion"]
        conf[p] += 1
    return bank, hits / max(len(test_i), 1), conf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--banks", type=Path, default=DEFAULT_BANKS)
    ap.add_argument("--save", action="store_true", help="save the shared-denoised banks (`*_shared_...npz`)")
    args = ap.parse_args()

    rows = json.loads(args.corpus.read_text())
    pos = {r["idx"]: i for i, r in enumerate(rows)}
    pair_split = {r["pair_key"]: r["split"] for r in rows}
    fit_i = np.array([i for i, r in enumerate(rows) if pair_split[r["pair_key"]] in ("train", "val")])
    test_i = np.array([i for i, r in enumerate(rows) if pair_split[r["pair_key"]] == "test" and r["emotion"] != NEUTRAL])

    obs: dict[str, np.ndarray] = {}
    for p in sorted((args.banks / "features").glob("*_reply_features_commercial.npz")):
        z = np.load(p)
        order = np.array([pos[int(k)] for k in z["idx"]])
        F = np.empty_like(z["features"], dtype=np.float64)
        F[order] = z["features"]
        obs[p.name.replace("_reply_features_commercial.npz", "")] = F
    if len(obs) < 3:
        raise SystemExit(f"need >= 3 models' features in {args.banks / 'features'}, found {list(obs)}")
    print("observers:", {k: v.shape[1] for k, v in obs.items()}, f"fit rows {len(fit_i)}", flush=True)

    deck = ol.ObserverDeck(observers={k: v[fit_i] for k, v in obs.items()}, name="stance21_text_llms")
    rep, mdl = ol.ObserverStudy(ol.StudySpec(mode="calibrate", cv_strategy="none", backend="cuda")).fit(deck)
    if rep.backend_used != "cuda":
        raise SystemExit(f"observer-lab ran on {rep.backend_used!r}, not CUDA; refusing to continue on CPU")
    print(f"calibrated on {rep.backend_used.upper()}: K_shared={rep.recipe.k_shared}", flush=True)
    print(rep.summary(), flush=True)

    results = {}
    for nm, F in obs.items():
        print(f"denoising {nm} ...", flush=True)
        den = mdl.denoise({nm: F}, solo=True)[nm]
        _, acc_raw, _ = fit_and_score(F, rows, fit_i, test_i, nm)
        bank, acc_den, conf = fit_and_score(den, rows, fit_i, test_i, f"{nm}-shared")
        results[nm] = {"raw_top1": round(acc_raw, 4), "shared_solo_top1": round(acc_den, 4),
                       "shared_most_predicted": conf.most_common(3)}
        print(f"{nm:28s} raw {acc_raw:6.1%}  ->  shared (solo) {acc_den:6.1%}   {conf.most_common(3)}")
        if args.save:
            bank.save_npz(args.banks / f"{nm}_shared_stance_bank_commercial.npz")

    (args.banks / "shared_text_stance_banks_commercial.json").write_text(json.dumps(
        {"observers": list(obs), "fit_replies": int(len(fit_i)), "test_replies": int(len(test_i)),
         "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
