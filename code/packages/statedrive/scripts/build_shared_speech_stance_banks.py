#!/usr/bin/env python
"""Cross-model shared-signal PocketTTS StanceBank: PocketTTS + independent speech models.

All observers hear the same CleanSpeechGrid-21-commercial recordings:
  - PocketTTS flow-LM layer `--layer` (teacher-forced; `build_pocket_stance_banks.py`)
  - WavLM, wav2vec2, Whisper encoder, CLAP audio (`build_speech_observer_features.py`)

`observer-lab` calibrates on train/val recordings only (no emotion labels), on CUDA. The
PocketTTS bank is only ever used for its emotion *directions* (steering targets), never to read
live audio, so PocketTTS features are denoised offline with the full consensus of all observers
(`denoise(solo=False)`). A StanceBank is fitted on the denoised train/val PocketTTS features and
compared with the raw-feature bank on held-out test recordings, read two ways:
  raw   : held-out raw PocketTTS features   (are the directions themselves better?)
  shared: held-out consensus-denoised ones

Usage:
    python scripts/build_shared_speech_stance_banks.py --layer 3 [--save]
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

_ROOT = _PKG.parents[2]
DEFAULT_CORPUS = _ROOT / "_data_cache" / "speech_corpora" / "clean_speech_grid_commercial"
DEFAULT_BANKS = _ROOT / "_data_cache" / "stance_banks"
NEUTRAL = "neutral"
POCKET = "PocketTTS"


def fit_bank(F, rows, idx, name):
    return sd.StanceBank.fit_paired(
        F[idx], [rows[i]["emotion"] for i in idx], [rows[i]["pair_key"] for i in idx],
        group_keys=[rows[i]["voice"] for i in idx], neutral_label=NEUTRAL,
        modality="speech_tts", model_name=name, deconfound_common=True,
    )


def score(bank, F, rows, idx):
    hits, conf = 0, Counter()
    for i in idx:
        s = bank.read(F[i], baseline=bank.neutral_mean, mode="ridge")
        p = max(s, key=s.get)
        hits += p == rows[i]["emotion"]
        conf[p] += 1
    return hits / max(len(idx), 1), conf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--banks", type=Path, default=DEFAULT_BANKS)
    ap.add_argument("--layer", type=int, default=3, help="PocketTTS flow-LM layer (steering layer)")
    ap.add_argument("--save", action="store_true", help="save PocketTTS-L<layer>_shared_stance_bank_commercial.npz")
    args = ap.parse_args()

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; refusing to run on CPU")

    rows = [json.loads(ln) for ln in (args.corpus / "manifest_commercial.jsonl").read_text().splitlines() if ln.strip()]
    pos = {r["key"]: i for i, r in enumerate(rows)}
    pair_split = {r["pair_key"]: r["split"] for r in rows}
    fit_i = np.array([i for i, r in enumerate(rows) if pair_split[r["pair_key"]] in ("train", "val")])
    test_i = np.array([i for i, r in enumerate(rows) if pair_split[r["pair_key"]] == "test" and r["emotion"] != NEUTRAL])

    fdir = args.banks / "features"

    def load(p: Path, layer: int | None = None) -> np.ndarray:
        z = np.load(p)
        F = z["features"] if layer is None else z["features"][:, layer]
        out = np.empty(F.shape, dtype=np.float64)
        out[np.array([pos[str(k)] for k in z["key"]])] = F
        return out

    obs = {POCKET: load(fdir / "PocketTTS_utt_features_commercial.npz", args.layer)}
    for p in sorted(fdir.glob("speech-*_utt_features_commercial.npz")):
        obs[p.name.replace("_utt_features_commercial.npz", "")] = load(p)
    if len(obs) < 4:
        raise SystemExit(f"need PocketTTS + >= 3 speech observers in {fdir}, found {list(obs)}")
    print("observers:", {k: v.shape[1] for k, v in obs.items()}, f"fit rows {len(fit_i)}", flush=True)

    deck = ol.ObserverDeck(observers={k: v[fit_i] for k, v in obs.items()}, name="cleanspeechgrid21_speech")
    rep, mdl = ol.ObserverStudy(ol.StudySpec(mode="calibrate", cv_strategy="none", backend="cuda")).fit(deck)
    if rep.backend_used != "cuda":
        raise SystemExit(f"observer-lab ran on {rep.backend_used!r}, not CUDA; refusing")
    print(rep.summary(), flush=True)

    den_all = mdl.denoise(obs, solo=False)
    pk = [k for k in den_all if k == POCKET or POCKET in k.split("+")]
    if not pk:
        raise SystemExit(f"no denoised PocketTTS output in {list(den_all)}")
    den = den_all[pk[0]]
    if pk[0] != POCKET:  # PocketTTS merged into a block by V06: take its columns back out
        parts = pk[0].split("+")
        off = sum(obs[n].shape[1] for n in parts[: parts.index(POCKET)])
        den = den[:, off: off + obs[POCKET].shape[1]]
        print(f"PocketTTS was merged into block {pk[0]!r}; using its own columns", flush=True)

    raw_bank = fit_bank(obs[POCKET], rows, fit_i, f"PocketTTS-L{args.layer}")
    sh_bank = fit_bank(den, rows, fit_i, f"PocketTTS-L{args.layer}-shared")
    res = {}
    for label, bank in (("raw bank", raw_bank), ("shared bank", sh_bank)):
        for rlabel, F in (("raw", obs[POCKET]), ("shared", den)):
            acc, conf = score(bank, F, rows, test_i)
            res[f"{label} | read {rlabel}"] = {"top1": round(acc, 4), "most_predicted": conf.most_common(3)}
            print(f"{label:12s} read {rlabel:6s}: {acc:6.1%}   {conf.most_common(3)}", flush=True)

    out = {"layer": args.layer, "observers": list(obs), "k_shared": rep.recipe.k_shared,
           "fit_utterances": int(len(fit_i)), "test_utterances": int(len(test_i)), "results": res}
    (args.banks / f"PocketTTS-L{args.layer}_shared_stance_bank_commercial.json").write_text(json.dumps(out, indent=2))
    if args.save:
        sh_bank.save_npz(args.banks / f"PocketTTS-L{args.layer}_shared_stance_bank_commercial.npz")
        print("saved shared bank", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
