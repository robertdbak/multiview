#!/usr/bin/env python
"""Head-to-head: llm-cartography emotion spaces vs the whole-reply StanceBank, same LLM.

Both read Qwen2.5-0.5B-Instruct (cartography alias "Qwen2.5-0.5B").

Cartography side is used exactly as `detect_space` does on a global-base `.carto.npz` space:
per-model calibrated native plane at the card's layer, token scores `(h - mu) @ w + b` and 2-D
coords `((h - mu) @ U) * scale + shift`, averaged over tokens[1:] (detect_space's `mean_score`).
One forward per text serves all 8 emotion spaces. Nothing is refitted.

StanceBank side is `sd.capture_reply_mean` at the bank's layer + `bank.read(mode="ridge")`.

Tests
  1. EmoBank valence / arousal Spearman (zero-shot, evaluation only; CC-BY-SA, nothing saved):
       bank  : sum(scores of a-priori positive emotions) - sum(negative), same for arousal
       carto : valence ring coords projected on the axis given by the card's own class centroids
               (High-Valence minus Low-Valence centroids; same for arousal); tension_calm score
  2. Stance-21 held-out 20-way top-1 (fit on train+val pairs, score on test):
       bank read          : the bank as the reader uses it
       probe(bank 896-d)  : ridge classifier on the raw reply features (same probe as below)
       probe(carto 24-d)  : ridge classifier on 8 spaces x (score, x, y)
       probe(concat)      : both

GPU only. Writes `_data_cache/stance_banks/sweeps/carto_vs_bank_qwen2.5-0.5b.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PKG))
sys.path.insert(0, str(_PKG.parent / "llm-cartography"))

import statedrive as sd  # noqa: E402

_ROOT = _PKG.parents[2]
BANKS = _ROOT / "_data_cache" / "stance_banks"
EMOBANK = _ROOT / "_data_cache" / "text_corpora" / "emobank"
CORPUS = _PKG / "data" / "corpora" / "stance_21_commercial.json"
HF_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CARTO_MODEL = "Qwen2.5-0.5B"
BANK_FILE = "Qwen2.5-0.5B-Instruct-H14_stance_bank_commercial.npz"
SPACES = [
    "affect_valence_arousal_ring", "affect_primary_6simplex", "affect_tension_calm",
    "affect_empathy_warmth_vs_contempt", "affect_trust_openness_vs_suspicion",
    "affect_agency_resolve_vs_helplessness", "affect_curiosity_wonder_vs_apathy", "affect_irony_sincerity",
]
# a-priori (not fitted) valence / arousal sign of each Stance-21 emotion
POS = {"happy", "amused", "playful", "excited", "tender", "calm"}
NEG = {"angry", "furious", "fearful", "panicked", "worried", "contemptuous", "disgusted", "sad", "disappointed"}
HI_A = {"angry", "furious", "panicked", "excited", "fearful", "surprised", "playful"}
LO_A = {"tired", "bored", "calm", "sad", "tender"}
NEUTRAL = "neutral"


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def ridge_probe(Xtr, ytr, Xva, yva, Xte, yte, classes):
    """One-hot ridge classifier on standardised features; lambda picked on val, refit on train+val."""
    def fit(X, y, lam):
        mu, sd_ = X.mean(0), X.std(0) + 1e-8
        Z = (X - mu) / sd_
        Y = np.eye(len(classes))[[classes.index(c) for c in y]]
        W = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ (Y - Y.mean(0)))
        return lambda Xq: ((Xq - mu) / sd_) @ W

    def acc(f, X, y):
        p = np.asarray(classes)[f(X).argmax(1)]
        return float(np.mean(p == np.asarray(y)))

    lams = [10.0 ** k for k in range(-4, 2)]
    best = max(lams, key=lambda l: acc(fit(Xtr, ytr, l), Xva, yva))
    f = fit(np.vstack([Xtr, Xva]), list(ytr) + list(yva), best)
    return acc(f, Xte, yte), best


def main() -> int:
    import pandas as pd
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; refusing to run on CPU")
    from llm_cartography import LLMCartography
    from llm_cartography.speakers import _forward_selected_layers

    carto = LLMCartography.load_default()
    info = carto.load_live_model(CARTO_MODEL, device="cuda")
    if "cuda" not in str(info.get("device", "")):
        raise SystemExit(f"cartography model not on CUDA: {info}")
    print("carto:", info, flush=True)

    planes = {}
    for sid in SPACES:
        r = carto.registry.resolve_native_plane(carto, sid, model_name=CARTO_MODEL)
        if not r.get("has_calibrated_native") or r.get("w_native") is None:
            raise SystemExit(f"{sid}: no calibrated native plane for {CARTO_MODEL}")
        planes[sid] = r
        print(f"  {sid:42s} layer {int(r['layer'])}", flush=True)
    layers = sorted({int(p["layer"]) for p in planes.values()})

    def carto_feats(text: str) -> np.ndarray:
        enc, _, sl = carto._encode_single_text(text, max_len=512, with_offsets=False)
        hm = _forward_selected_layers(carto, enc, sl, layers)
        out = []
        for sid in SPACES:
            p = planes[sid]
            H = hm[int(p["layer"])].astype(np.float64)
            Hc = H - np.asarray(p["mu_native"], dtype=np.float64)[None]
            s = Hc @ np.asarray(p["w_native"], dtype=np.float64) + float(p["b_native"])
            c = Hc @ np.asarray(p["U_native"], dtype=np.float64)[:, :2]
            if p.get("coord_scale") is not None:
                c = c * np.asarray(p["coord_scale"])[:2][None]
            if p.get("coord_shift") is not None:
                c = c + np.asarray(p["coord_shift"])[:2][None]
            sel = slice(1, sl) if sl > 1 else slice(0, 1)
            out += [s[sel].mean(), *c[sel].mean(0)]
        return np.asarray(out)

    # valence / arousal axes from the ring card's own class centroids
    z = np.load(carto.registry._carto_paths["affect_valence_arousal_ring"], allow_pickle=False)
    cen, labs = z["class_centroids_xy"].astype(np.float64), json.loads(str(z["class_labels_json"]))
    def axis(hi: str, lo: str) -> np.ndarray:
        a = cen[[hi in l for l in labs]].mean(0) - cen[[lo in l for l in labs]].mean(0)
        return a / np.linalg.norm(a)
    v_ax, a_ax = axis("High-Valence", "Low-Valence"), axis("High-Arousal", "Low-Arousal")
    print("ring labels:", labs, flush=True)
    ring = SPACES.index("affect_valence_arousal_ring") * 3
    tens = SPACES.index("affect_tension_calm") * 3

    hf = sd.HFSteer(HF_MODEL, device="cuda")
    bank = sd.StanceBank.load_npz(BANKS / BANK_FILE)
    h_bank = 14

    def bank_scores(x):
        return bank.read(x.astype(np.float64), baseline=bank.neutral_mean, mode="ridge")

    # ---- 1. EmoBank
    eb = pd.read_csv(EMOBANK / "emobank.csv")
    eb = eb[eb.text.notna() & (eb.text.astype(str).str.strip() != "")].reset_index(drop=True)
    texts = [str(t) for t in eb.text]
    t0 = time.time()
    CF = np.zeros((len(texts), 3 * len(SPACES)))
    bv, ba = np.zeros(len(texts)), np.zeros(len(texts))
    for i, t in enumerate(texts):
        CF[i] = carto_feats(t)
        s = bank_scores(sd.capture_reply_mean(hf.model, hf.tok, t, hidden_index=h_bank))
        bv[i] = sum(v for k, v in s.items() if k in POS) - sum(v for k, v in s.items() if k in NEG)
        ba[i] = sum(v for k, v in s.items() if k in HI_A) - sum(v for k, v in s.items() if k in LO_A)
        if (i + 1) % 2000 == 0:
            print(f"  emobank {i + 1}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    ring_xy = CF[:, ring + 1: ring + 3]
    cv, ca, ct = ring_xy @ v_ax, ring_xy @ a_ax, CF[:, tens]
    eb_res = {}
    for split, m in (("all", np.ones(len(eb), bool)), ("test", (eb.split == "test").to_numpy())):
        V, A = eb.V.to_numpy()[m], eb.A.to_numpy()[m]
        eb_res[split] = {
            "n": int(m.sum()),
            "valence": {"bank": spearman(bv[m], V), "carto_ring": spearman(cv[m], V)},
            "arousal": {"bank": spearman(ba[m], A), "carto_ring": spearman(ca[m], A),
                        "carto_tension_score": spearman(ct[m], A)},
        }
        print(f"EmoBank {split} (n={int(m.sum())}): valence bank {eb_res[split]['valence']['bank']:+.3f} "
              f"carto {eb_res[split]['valence']['carto_ring']:+.3f} | arousal bank "
              f"{eb_res[split]['arousal']['bank']:+.3f} carto ring {eb_res[split]['arousal']['carto_ring']:+.3f} "
              f"tension {eb_res[split]['arousal']['carto_tension_score']:+.3f}", flush=True)

    # ---- 2. Stance-21
    rows = json.loads(CORPUS.read_text())
    ps = {r["pair_key"]: r["split"] for r in rows}
    BF = np.load(BANKS / "features" / BANK_FILE.replace("_stance_bank_", "_reply_features_"))["features"].astype(np.float64)
    SF = np.zeros((len(rows), 3 * len(SPACES)))
    for i, r in enumerate(rows):
        SF[i] = carto_feats(r["reply"])
    emo = [r["emotion"] for r in rows]
    idx = {s: [i for i, r in enumerate(rows) if ps[r["pair_key"]] == s and r["emotion"] != NEUTRAL]
           for s in ("train", "val", "test")}
    classes = sorted(set(emo) - {NEUTRAL})
    te = idx["test"]
    read_acc = float(np.mean([max((s := bank_scores(BF[i])), key=s.get) == emo[i] for i in te]))
    st_res = {"bank_read": read_acc}
    for name, F in (("probe_bank_896", BF), ("probe_carto_24", SF), ("probe_concat", np.hstack([BF, SF]))):
        a, lam = ridge_probe(*(x for s in ("train", "val", "test") for x in (F[idx[s]], [emo[i] for i in idx[s]])),
                             classes)
        st_res[name] = a
        st_res[name + "_lambda"] = lam
    print("Stance-21 test top-1 (20 classes, chance 5%):",
          {k: (round(v, 4) if isinstance(v, float) and not k.endswith("lambda") else v) for k, v in st_res.items()},
          flush=True)

    out = BANKS / "sweeps" / "carto_vs_bank_qwen2.5-0.5b.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"hf_model": HF_MODEL, "bank": BANK_FILE, "spaces": SPACES,
                               "space_layers": {s: int(planes[s]["layer"]) for s in SPACES},
                               "emobank": eb_res, "stance21": st_res,
                               "note": "EmoBank CC-BY-SA used for evaluation only; nothing fitted on it"}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
