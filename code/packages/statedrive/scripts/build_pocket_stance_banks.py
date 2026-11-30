#!/usr/bin/env python
"""Build PocketTTS speech StanceBanks (one per flow-LM layer) from CleanSpeechGrid-21-commercial.

Each recorded utterance is Mimi-encoded and teacher-forced through PocketTTS's flow LM
(voice prefix + text prompt + the recording's own latents), and every layer's output is
recorded. The utterance feature is the mean over frames after dropping the BOS frame and the
first `--settle` frames. `StanceBank.fit_paired` subtracts each (voice, sentence) pair's
neutral recording, cancelling speaker and content. Per-utterance features (all layers) are
also saved to `<out>/features/` for the cross-model speech observer pass.

Pairs are split by their corpus `split`: train/val fit the banks, test is held out. Each layer
reports held-out top-1 accuracy over the 20 emotions (chance = 5%).

Usage:
    python scripts/build_pocket_stance_banks.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PKG))

import statedrive as sd  # noqa: E402

_ROOT = _PKG.parents[2]
DEFAULT_CORPUS = _ROOT / "_data_cache" / "speech_corpora" / "clean_speech_grid_commercial"
DEFAULT_OUT = _ROOT / "_data_cache" / "stance_banks"
NEUTRAL = "neutral"


class PocketTeacherForcer:
    """Teacher-force recorded audio through PocketTTS's flow LM and record every layer's output."""

    def __init__(self, device: str = "cuda", voice: str = "alba", max_frames: int = 500):
        import torch
        from pocket_tts import TTSModel

        self.torch = torch
        self.dev = device
        self.max_frames = max_frames
        self.m = TTSModel.load_model().to(device).eval()
        self.lm, self.mimi = self.m.flow_lm, self.m.mimi
        self.layers = list(self.lm.transformer.layers)
        self.voice_state = self.m.get_state_for_audio_prompt(voice)
        self._rec: list | None = None
        for layer in self.layers:
            layer.register_forward_hook(self._hook)

    def _hook(self, _mod, _inp, out):
        if self._rec is not None:
            self._rec.append(out[0].float())
        return None

    def latents(self, wav_path: Path):
        import soundfile as sf
        from pocket_tts.data.audio_utils import convert_audio

        audio, sr = sf.read(str(wav_path), dtype="float32")
        audio = audio if audio.ndim == 1 else audio.mean(1)
        wav = convert_audio(self.torch.as_tensor(audio)[None], sr, self.m.sample_rate, 1)
        lat = self.mimi.encode_to_latent(wav[None].to(self.dev))[0].float()
        return ((lat - self.lm.emb_mean) / self.lm.emb_std)[: self.max_frames - 2]

    def states(self, text: str, lat) -> list[np.ndarray]:
        """Per-layer `(frames, D)` outputs for frames 1..N-1 (BOS input row dropped)."""
        from pocket_tts.models.tts_model import prepare_text_prompt
        from pocket_tts.modules.stateful_module import increment_steps

        torch, m = self.torch, self.m
        with torch.no_grad():
            prepared, _ = prepare_text_prompt(
                text, m.pad_with_spaces_for_short_inputs, m.remove_semicolons,
                m.append_terminal_punctuation, m.capitalize_first_letter, m.replace_characters,
            )
            tokens = self.lm.conditioner.prepare(prepared).to(self.dev)
            ms = copy.deepcopy(self.voice_state)
            end = m._flow_lm_current_end(ms)
            m._expand_kv_cache(ms, end + tokens.shape[1] + lat.shape[0] + 4)
            x = self.lm.conditioner(tokens)
            self.lm.transformer(x, ms)
            increment_steps(self.lm, ms, increment=x.shape[1])

            seq = torch.cat([self.lm.bos_emb.reshape(1, -1).to(lat.dtype), lat], 0)
            x = self.lm.input_linear(seq[None].to(self.lm.input_linear.weight.dtype))
            self._rec = []
            try:
                self.lm.transformer(x, ms)
                rec = self._rec
            finally:
                self._rec = None
        # rows: [BOS, f1..fN]; drop BOS input row and the last row (predicts past the recording)
        return [r[1:-1].cpu().numpy() for r in rec]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--settle", type=int, default=4, help="frames dropped at the start before averaging")
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in (args.corpus / "manifest_commercial.jsonl").read_text().splitlines() if ln.strip()]
    bad = [r["key"] for r in rows if r.get("tier") != "commercial"]
    if bad:
        raise SystemExit(f"manifest has {len(bad)} non-commercial rows (e.g. {bad[:3]}); refusing")
    missing = [r["wav_relpath"] for r in rows if not (args.corpus / r["wav_relpath"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} WAVs missing under {args.corpus} (e.g. {missing[:3]})")
    pair_split: dict[str, str] = {}
    for r in rows:
        if pair_split.setdefault(r["pair_key"], r["split"]) != r["split"]:
            raise SystemExit(f"pair {r['pair_key']} spans splits")

    tf = PocketTeacherForcer(device=args.device)
    n_layers = len(tf.layers)
    feats = np.zeros((len(rows), n_layers, tf.lm.dim), dtype=np.float64)
    t0 = time.time()
    for i, r in enumerate(rows):
        per_layer = tf.states(r["text"], tf.latents(args.corpus / r["wav_relpath"]))
        for li, arr in enumerate(per_layer):
            s0 = min(args.settle, max(0, len(arr) - 1))
            feats[i, li] = arr[s0:].mean(axis=0)
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f"  captured {i + 1}/{len(rows)} ({el:.0f}s, ~{el / (i + 1) * (len(rows) - i - 1):.0f}s left)", flush=True)

    feat_dir = args.out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        feat_dir / "PocketTTS_utt_features_commercial.npz",
        features=feats.astype(np.float32),  # (N, n_layers, D)
        key=np.array([r["key"] for r in rows]),
    )

    fit_idx = [i for i, r in enumerate(rows) if pair_split[r["pair_key"]] in ("train", "val")]
    test_idx = [i for i, r in enumerate(rows) if pair_split[r["pair_key"]] == "test" and r["emotion"] != NEUTRAL]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for li in range(n_layers):
        bank = sd.StanceBank.fit_paired(
            feats[fit_idx, li],
            [rows[i]["emotion"] for i in fit_idx],
            [rows[i]["pair_key"] for i in fit_idx],
            group_keys=[rows[i]["voice"] for i in fit_idx],
            neutral_label=NEUTRAL,
            modality="speech_tts",
            model_name=f"PocketTTS-L{li}",
            deconfound_common=True,
        )
        hits, conf = 0, Counter()
        for i in test_idx:
            s = bank.read(feats[i, li], baseline=bank.neutral_mean, mode="ridge")
            pred = max(s, key=s.get)
            hits += pred == rows[i]["emotion"]
            conf[pred] += 1
        acc = hits / max(len(test_idx), 1)
        out_p = args.out / f"PocketTTS-L{li}_stance_bank_commercial.npz"
        bank.save_npz(out_p)
        summary[f"L{li}"] = {"test_top1": round(acc, 4), "most_predicted": conf.most_common(3)}
        print(f"L{li}: held-out top-1 {acc:.1%} over {len(test_idx)} utterances (chance 5%) -> {out_p.name}")

    (args.out / "PocketTTS_stance_banks_commercial.json").write_text(json.dumps({
        "corpus": "CleanSpeechGrid-21-commercial",
        "capture": "teacher-forced flow LM, alba voice prefix, mean over frames after BOS + settle",
        "settle": args.settle,
        "fit_utterances": len(fit_idx),
        "test_utterances": len(test_idx),
        "layers": summary,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
