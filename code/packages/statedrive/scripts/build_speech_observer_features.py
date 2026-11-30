#!/usr/bin/env python
"""Per-utterance features from independent speech models on CleanSpeechGrid-21-commercial.

These are extra *observers* of the same recordings PocketTTS is teacher-forced on, for the
cross-model shared-signal pass (`build_shared_speech_stance_banks.py`). Each recording is read
once, resampled with pocket_tts's `convert_audio`, and pooled over the whole utterance
(mean over frames at one hidden layer; CLAP uses its pooled audio embedding).

Observers (all commercial-friendly licences, recorded in the output metadata):
  wavlm     microsoft/wavlm-large          (UniSpeech, MIT)          hidden_states[12] of 24
  wav2vec2  facebook/wav2vec2-base         (Apache-2.0)              hidden_states[8]  of 12
  whisper   openai/whisper-small encoder   (MIT)                     hidden_states[8]  of 12
  clap      laion/clap-htsat-unfused audio (Apache-2.0)              pooled audio embedding

GPU only: refuses to run without CUDA.

Usage:
    python scripts/build_speech_observer_features.py --observer wavlm
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
_ROOT = _PKG.parents[2]
DEFAULT_CORPUS = _ROOT / "_data_cache" / "speech_corpora" / "clean_speech_grid_commercial"
DEFAULT_OUT = _ROOT / "_data_cache" / "stance_banks" / "features"
_EXT = Path("/mnt/Data2/data/research/geomsteer/research/data/external/audio_music")

OBSERVERS = {
    "wavlm": {"src": str(_EXT / "wavlm-large"), "id": "microsoft/wavlm-large", "licence": "MIT (UniSpeech)",
              "sr": 16000, "hidden_index": 12},
    "wav2vec2": {"src": "facebook/wav2vec2-base", "id": "facebook/wav2vec2-base", "licence": "Apache-2.0",
                 "sr": 16000, "hidden_index": 8},
    "whisper": {"src": "openai/whisper-small", "id": "openai/whisper-small", "licence": "MIT",
                "sr": 16000, "hidden_index": 8},
    "clap": {"src": str(_EXT / "clap-htsat-unfused"), "id": "laion/clap-htsat-unfused", "licence": "Apache-2.0",
             "sr": 48000, "hidden_index": None},
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--observer", required=True, choices=sorted(OBSERVERS))
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from pocket_tts.data.audio_utils import convert_audio

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; refusing to run on CPU")
    dev = "cuda"
    cfg = OBSERVERS[args.observer]
    rows = [json.loads(ln) for ln in (args.corpus / "manifest_commercial.jsonl").read_text().splitlines() if ln.strip()]
    if any(r.get("tier") != "commercial" for r in rows):
        raise SystemExit("manifest has non-commercial rows; refusing")

    name = args.observer
    if name == "wavlm":
        from transformers import WavLMModel
        model = WavLMModel.from_pretrained(cfg["src"]).to(dev).eval()
    elif name == "wav2vec2":
        from transformers import Wav2Vec2Model
        model = Wav2Vec2Model.from_pretrained(cfg["src"]).to(dev).eval()
    elif name == "whisper":
        from transformers import WhisperFeatureExtractor, WhisperModel
        fe = WhisperFeatureExtractor.from_pretrained(cfg["src"])
        model = WhisperModel.from_pretrained(cfg["src"]).encoder.to(dev).eval()
    else:
        from transformers import ClapModel, ClapProcessor
        proc = ClapProcessor.from_pretrained(cfg["src"])
        model = ClapModel.from_pretrained(cfg["src"]).to(dev).eval()

    def load(p: Path) -> np.ndarray:
        audio, sr = sf.read(str(p), dtype="float32")
        audio = audio if audio.ndim == 1 else audio.mean(1)
        return convert_audio(torch.as_tensor(audio)[None], sr, cfg["sr"], 1)[0].numpy()

    @torch.no_grad()
    def feat(wav: np.ndarray) -> np.ndarray:
        if name in ("wavlm", "wav2vec2"):
            x = torch.as_tensor(wav, device=dev)[None]
            x = (x - x.mean()) / (x.std() + 1e-7)  # the models' own feature-extractor normalisation
            hs = model(x, output_hidden_states=True).hidden_states[cfg["hidden_index"]][0]
            return hs.mean(0).float().cpu().numpy()
        if name == "whisper":
            inp = fe(wav, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
            hs = model(inp, output_hidden_states=True).hidden_states[cfg["hidden_index"]][0]
            n_frames = max(1, min(hs.shape[0], math.ceil(len(wav) / 16000 * 50)))  # 50 encoder frames/s
            return hs[:n_frames].mean(0).float().cpu().numpy()
        inp = proc(audio=wav, sampling_rate=48000, return_tensors="pt").to(dev)
        out = model.get_audio_features(**inp)
        emb = out if isinstance(out, torch.Tensor) else out.pooler_output  # transformers 5 returns an output object
        if emb.ndim != 2 or emb.shape[0] != 1:
            raise ValueError(f"unexpected CLAP audio embedding shape {tuple(emb.shape)}")
        return emb[0].float().cpu().numpy()

    t0 = time.time()
    feats = None
    for i, r in enumerate(rows):
        f = feat(load(args.corpus / r["wav_relpath"]))
        if feats is None:
            feats = np.zeros((len(rows), f.shape[0]), dtype=np.float32)
            print(f"{name}: dim {f.shape[0]} on {dev}", flush=True)
        feats[i] = f
        if (i + 1) % 1000 == 0:
            el = time.time() - t0
            print(f"  {i + 1}/{len(rows)} ({el:.0f}s, ~{el / (i + 1) * (len(rows) - i - 1):.0f}s left)", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    out_p = args.out / f"speech-{name}_utt_features_commercial.npz"
    np.savez_compressed(out_p, features=feats, key=np.array([r["key"] for r in rows]))
    out_p.with_suffix(".json").write_text(json.dumps(
        {"observer": name, "model": cfg["id"], "licence": cfg["licence"], "sample_rate": cfg["sr"],
         "hidden_index": cfg["hidden_index"], "pooling": "mean over utterance frames" if cfg["hidden_index"]
         is not None else "CLAP pooled audio embedding", "n": len(rows)}, indent=2))
    print(f"saved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
