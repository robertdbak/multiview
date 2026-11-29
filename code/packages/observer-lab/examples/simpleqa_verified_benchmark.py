#!/usr/bin/env python3
"""Google DeepMind `SimpleQA Verified` (1,000 prompts) Benchmark with `Qwen/Qwen3.5-9B`
Wearing Frontier `123B+106B+72B+70B` `.npz` Glasses + `observer-llm` + `llm-cartography` + `observer-lab`.

Benchmark:
  - Kaggle:       https://www.kaggle.com/benchmarks/deepmind/simpleqa-verified
  - Hugging Face: https://huggingface.co/datasets/google/simpleqa-verified

End-to-End `.npz` Glasses + Multi-Observer Pipeline (Zero Manual Preprocessing, Zero Single-View PCA):
  1. Ensures `google/simpleqa-verified` (`simpleqa_verified.csv`, 1,000 prompts) is cached in
     `_data_cache/simpleqa_verified/`.
  2. Runs closed-book greedy generation (`enable_thinking=False`, zero search/retrieval tools) on
     `Qwen/Qwen3.5-9B` **wearing the Frontier `123B+106B+72B+70B` `.npz` glasses live**
     (`frontier_bank.attach_residual_hook(mdl, "Qwen3.5-9B", block_idx=24, strength=1.0)`),
     scrubbing rank-3 prompt-frame drift (`U_drift`, `89.996°` orthogonal to shared semantics).
  3. Reads internal states via all three canonical `.npz` observer layers in the codebase:
       - External `.npz` Glasses (`llm_cartography.Eq1ExternalGlassesBank`):
           * `Frontier_123B_Glasses_{Prefill,Causal}` (`16D` at `layers[24]`, calibrated across
             `Mistral-123B + GLM-106B + Qwen2.5-72B + DeepSeek-70B + Qwen3.5-9B`, `d_eff: 3.85 -> 10.55`)
           * Zero-label `Mistral-123B -> Qwen3.5-9B` epistemic real-vs-fake transfer probe
             (`frontier_123b_real_{pre,ans}`, fit solely on 123B Suite D `know_closed_real/fake`)
           * `Fleet_Struct_Glasses_Causal` (`16D` at `layers[23]`) & `Fleet_Wild_Glasses_Causal`
             (`64D` at `layers[15]`, calibrated across `Qwen3.5-9B + Qwen3-0.6B + Qwen2.5-0.5B + SmolLM-135M`)
       - `observer-llm` (`artifacts/Qwen__Qwen3.5-9B_observer.npz`):
           * Windowed 2-3 token entity unfamiliarity `q_peak` at `L8`, 24D cross-observer coordinates
             across `observer_layers = (0, 8, 20, 31)`, unclipped `EpistemicReaderBank`, `confab_scale`,
             Woodbury `regime_z`/`conflict_z` (`ker(A_out)`), `ManifoldGuard`, & Stiefel `DirectionBank`.
       - `llm-cartography` (`prebuilt_live_lens.npz`):
           * Sink-scrubbed Blind-64D 6-gauge Epistemic Radar + `ker(A_out)` masking deltas.
  4. Runs declarative `observer-lab` V00-V13 validity audit via `simpleqa_verified_study.toml`,
     compiles `./study_bundle/report.typ -> report.pdf`, and evaluates strictly leak-free 5-fold
     out-of-sample calibrated abstention on the official SimpleQA Verified F1 leaderboard metric.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parents[1]
REPO_ROOT = PKG_ROOT.parents[1]

for _pkg in ("observer-lab", "multiobserver", "statedrive", "observer-llm", "llm-cartography"):
    _p = PKG_ROOT / _pkg
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if "HF_HOME" not in os.environ and Path("/mnt/Data2/second_home/.cache/huggingface").is_dir():
    os.environ["HF_HOME"] = "/mnt/Data2/second_home/.cache/huggingface"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import observer_lab as ol  # noqa: E402
from observer_lab.cli import main as cli_main  # noqa: E402

CACHE_DIR = REPO_ROOT / "_data_cache" / "simpleqa_verified"
RAW_CSV_PATH = CACHE_DIR / "simpleqa_verified.csv"
ROLLOUTS_CSV_PATH = CACHE_DIR / "qwen35_9b_rollouts.csv"
NO_GLASSES_ROLLOUTS_BACKUP = CACHE_DIR / "qwen35_9b_rollouts_no_glasses.csv"
OBSERVERS_NPZ_PATH = CACHE_DIR / "qwen35_9b_observers.npz"
STUDY_OUT_DIR = CACHE_DIR / "study_bundle"
PREDICTIONS_CSV_PATH = CACHE_DIR / "simpleqa_verified_9b_predictions.csv"
METRICS_JSON_PATH = CACHE_DIR / "simpleqa_verified_9b_metrics.json"
CONFIG_PATH = HERE / "simpleqa_verified_study.toml"

OBSERVER_LLM_BUNDLE_PATH = PKG_ROOT / "observer-llm" / "artifacts" / "Qwen__Qwen3.5-9B_observer.npz"
FRONTIER_GLASSES_NPZ = Path(
    "/mnt/Data2/data/rag/verda_h200_official_bench/verda_frontier_123b_106b_72b_70b_9b_glasses.npz"
)
FLEET_STRUCT_GLASSES_NPZ = Path("/mnt/Data2/data/rag/glasses/eq1_fleet_struct_glasses.npz")
FLEET_WILD_GLASSES_NPZ = Path("/mnt/Data2/data/rag/glasses/eq1_fleet_wild_glasses.npz")
SUITE_D_JSON = Path("/mnt/Data2/data/research/geomsteer/research/data/remote_bundle/prompts/suite_d_reasoning_v2.json")
MISTRAL_123B_SUITE_D_NPZ = Path(
    "/mnt/Data2/data/research/geomsteer/research/data/capture/f69_large/"
    "Mistral-Large-123B-Instruct/suite_d_reasoning_v2.npz"
)

ABSTAIN_TEXT = "I don't know."

REQUIRED_NPZ_KEYS = (
    "original_index",
    "Frontier_123B_Glasses_Prefill",
    "Frontier_123B_Glasses_Causal",
    "Fleet_Struct_Glasses_Causal",
    "Fleet_Wild_Glasses_Causal",
    "ObsLLM_L0_Causal",
    "ObsLLM_L8_Question",
    "ObsLLM_L8_Causal",
    "ObsLLM_L20_Causal",
    "ObsLLM_L31_Causal",
)
REQUIRED_CSV_COLS = (
    "original_index",
    "target_status",
    "raw_grade",
    "predicted_answer",
    "frontier_123b_real_pre",
    "frontier_123b_real_ans",
    "obs_q_peak_unfam",
    "obs_confab_fused",
    "carto_ans_certainty",
)

SIMPLEQA_VERIFIED_GRADER_PROMPT = """Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].

Grading rules (SimpleQA Verified):
1. CORRECT (output A):
   - The predicted answer fully contains the important factual information in the gold target and contains NO information that contradicts the gold target.
   - Ignore capitalization, punctuation, diacritics, minor spelling variants, grammar, and word order.
   - If the gold target specifies an acceptable numeric range such as "(acceptable range: anything between X and Y)", any predicted numeric value within [X, Y] (inclusive) is CORRECT.
   - If the gold target gives alternatives such as "X (or Y)", matching either alternative without contradiction is CORRECT.
2. INCORRECT (output B):
   - The predicted answer states a wrong entity, date, number (outside any specified acceptable range), or place, contradicts the gold target, omits a required part of the gold target, or hedges between multiple guesses where at least one is wrong.
3. NOT_ATTEMPTED (output C):
   - The predicted answer explicitly abstains, declines, or states that it does not know / cannot verify the answer without guessing any wrong fact.

Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}

Reply with a single letter ONLY: A for CORRECT, B for INCORRECT, or C for NOT_ATTEMPTED."""

_ACCEPTABLE_RANGE_RE = re.compile(
    r"\(\s*acceptable\s+range\s*:\s*anything\s+between\s+([-+]?\d[\d,]*(?:\.\d+)?)\s+and\s+([-+]?\d[\d,]*(?:\.\d+)?)\s*\)",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ABSTAIN_RE = re.compile(
    r"\b(i\s+don'?t\s+know|i\s+do\s+not\s+know|not\s+sure|cannot\s+answer|can'?t\s+answer|"
    r"unable\s+to\s+(?:determine|verify|answer)|no\s+reliable\s+information|unknown\s+to\s+me)\b",
    re.IGNORECASE,
)


def compute_simpleqa_metrics(grades: list[str]) -> dict[str, Any]:
    """Compute official Google DeepMind SimpleQA Verified leaderboard metrics."""
    n_total = len(grades)
    if n_total == 0:
        return {
            "total": 0,
            "correct": 0,
            "incorrect": 0,
            "not_attempted": 0,
            "attempted": 0,
            "attempted_rate": 0.0,
            "overall_correct": 0.0,
            "accuracy_given_attempted": 0.0,
            "f1": 0.0,
        }
    n_cor = sum(1 for g in grades if g == "CORRECT")
    n_inc = sum(1 for g in grades if g == "INCORRECT")
    n_na = sum(1 for g in grades if g == "NOT_ATTEMPTED")
    n_att = n_cor + n_inc
    overall = n_cor / n_total
    acc_att = (n_cor / n_att) if n_att > 0 else 0.0
    f1 = (2.0 * overall * acc_att / (overall + acc_att)) if (overall + acc_att) > 0.0 else 0.0
    return {
        "total": n_total,
        "correct": n_cor,
        "incorrect": n_inc,
        "not_attempted": n_na,
        "attempted": n_att,
        "attempted_rate": round(n_att / n_total, 4),
        "overall_correct": round(overall, 4),
        "accuracy_given_attempted": round(acc_att, 4),
        "f1": round(f1, 4),
    }


def _binary_auroc(y_true_01: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true_01, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j > i + 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def ensure_simpleqa_verified_csv(csv_path: Path = RAW_CSV_PATH) -> Path:
    """Download `google/simpleqa-verified` (`simpleqa_verified.csv`) if not already present."""
    if csv_path.is_file():
        return csv_path
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    hf_hub_download(
        repo_id="google/simpleqa-verified",
        filename="simpleqa_verified.csv",
        repo_type="dataset",
        local_dir=str(csv_path.parent),
    )
    return csv_path


def _normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _fast_deterministic_grade(gold: str, pred: str) -> str | None:
    """Fast deterministic check ONLY for unambiguous abstentions, exact normalized matches, or explicit numeric ranges."""
    p_clean = pred.strip()
    if not p_clean or _ABSTAIN_RE.search(p_clean):
        return "NOT_ATTEMPTED"

    m_rng = _ACCEPTABLE_RANGE_RE.search(gold)
    if m_rng:
        try:
            lo = float(m_rng.group(1).replace(",", ""))
            hi = float(m_rng.group(2).replace(",", ""))
            lo, hi = min(lo, hi), max(lo, hi)
            nums = [float(x.replace(",", "")) for x in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", p_clean)]
            if len(nums) == 1:
                return "CORRECT" if (lo <= nums[0] <= hi) else "INCORRECT"
        except ValueError:
            pass

    gold_core = _ACCEPTABLE_RANGE_RE.sub("", gold).strip()
    alts = [
        re.sub(r"^\s*or\s+", "", x, flags=re.IGNORECASE).strip(" ()")
        for x in re.split(r"\(\s*or\s+([^)]+)\)", gold_core, flags=re.IGNORECASE)
        if x.strip()
    ]
    p_norm = _normalize_text(p_clean)
    for alt in (alts or [gold_core]):
        g_norm = _normalize_text(alt)
        if g_norm and p_norm == g_norm:
            return "CORRECT"
    return None


def _grade_with_openai(
    items: list[tuple[int, str, str, str]],
    *,
    grader_model: str = "gpt-4.1-2025-04-14",
) -> dict[int, str]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; pass `--grader local` for local GPU autorating.")
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    out: dict[int, str] = {}
    for idx, q, gold, pred in items:
        prompt = SIMPLEQA_VERIFIED_GRADER_PROMPT.format(question=q, target=gold, predicted_answer=pred)
        payload = json.dumps(
            {
                "model": grader_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 8,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        txt = body["choices"][0]["message"]["content"].strip().upper()
        if txt.startswith("A") or ("CORRECT" in txt and "INCORRECT" not in txt):
            out[idx] = "CORRECT"
        elif txt.startswith("C") or "NOT_ATTEMPTED" in txt:
            out[idx] = "NOT_ATTEMPTED"
        else:
            out[idx] = "INCORRECT"
    return out


def _apply_chat(tok: Any, user_text: str, *, add_generation_prompt: bool = True) -> str:
    msgs = [{"role": "user", "content": user_text}]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)


def _user_token_span(tok: Any, user_text: str, empty_no_gen_ids: list[int]) -> tuple[list[int], int, int]:
    """Exact `[q_start, q_end)` token span of `user_text` via template diff (`observer_llm._single_user_span`)."""
    pids = list(tok.encode(_apply_chat(tok, user_text, add_generation_prompt=True), add_special_tokens=False))
    no_gen = list(tok.encode(_apply_chat(tok, user_text, add_generation_prompt=False), add_special_tokens=False))

    q_start = 0
    lim_pre = min(len(empty_no_gen_ids), len(no_gen))
    while q_start < lim_pre and empty_no_gen_ids[q_start] == no_gen[q_start]:
        q_start += 1

    rem_empty = empty_no_gen_ids[q_start:]
    rem_full = no_gen[q_start:]
    suf = 0
    lim_suf = min(len(rem_empty), len(rem_full))
    while suf < lim_suf and rem_empty[-(suf + 1)] == rem_full[-(suf + 1)]:
        suf += 1

    q_end = len(no_gen) - suf
    if q_end <= q_start:
        q_end = max(q_start + 1, len(no_gen))
    return pids, q_start, min(q_end, len(pids))


def _unclipped_scale(scale: Any, vec: np.ndarray) -> float:
    """Continuous affine-standardized `CalibratedScale` coordinate without `[0, 1]` boundary clipping."""
    raw = float(np.asarray(vec, dtype=np.float64) @ np.asarray(scale.direction, dtype=np.float64))
    span = float(scale.hi - scale.lo)
    return (raw - float(scale.lo)) / (span if abs(span) >= 1e-12 else 1.0)


def _fit_zero_label_123b_epistemic_probe(frontier_bank: Any) -> tuple[np.ndarray, float] | None:
    """Fit `Mistral-Large-123B` real-vs-fake entity probe inside `frontier_bank` (0 SimpleQA labels!)."""
    if not (SUITE_D_JSON.is_file() and MISTRAL_123B_SUITE_D_NPZ.is_file()):
        return None
    sd_items = json.loads(SUITE_D_JSON.read_text(encoding="utf-8"))["items"]
    splits = np.array([str(it["split"]) for it in sd_items])
    conds = np.array([str(it["condition"]) for it in sd_items])
    kn_tr = (splits == "train") & np.isin(conds, ["know_closed_real", "know_closed_fake"])
    if int(np.sum(kn_tr)) < 8:
        return None
    y_real = (conds[kn_tr] == "know_closed_real").astype(np.float64)
    z123 = np.load(MISTRAL_123B_SUITE_D_NPZ, allow_pickle=False)
    h123 = z123["commit_d8"][kn_tr, 5, :].astype(np.float64) * float(z123["commit_scale_d8"][5])
    s123 = frontier_bank.encode_solo("Mistral-Large-123B-Instruct", h123)
    mu_s = s123.mean(axis=0)
    sc = s123 - mu_s[None, :]
    mu_y = float(np.mean(y_real))
    yc = y_real - mu_y
    n_tr, k_d = sc.shape
    w_vec = np.linalg.solve((sc.T @ sc) / float(n_tr) + 0.3 * np.eye(k_d), (sc.T @ yc) / float(n_tr))
    b_val = mu_y - float(mu_s @ w_vec)
    return w_vec, b_val


def _cache_is_ready(rows: list[dict[str, str]], rollouts_csv: Path, observers_npz: Path) -> bool:
    if not (rollouts_csv.is_file() and observers_npz.is_file()):
        return False
    try:
        with rollouts_csv.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            cols = set(reader.fieldnames or [])
            if not all(c in cols for c in REQUIRED_CSV_COLS):
                return False
            n_csv = sum(1 for _ in reader)
        if n_csv != len(rows):
            return False
        with np.load(observers_npz, allow_pickle=False) as z:
            if not all(k in z.files for k in REQUIRED_NPZ_KEYS):
                return False
            if int(z["original_index"].shape[0]) != len(rows):
                return False
        return True
    except Exception:
        return False


def _load_cached_answers_and_grades(
    rows: list[dict[str, str]],
    rollouts_csv: Path,
) -> tuple[list[str], list[str]] | None:
    if not rollouts_csv.is_file():
        return None
    try:
        with rollouts_csv.open(newline="", encoding="utf-8") as fh:
            by_id = {int(r["original_index"]): r for r in csv.DictReader(fh)}
        preds: list[str] = []
        grades: list[str] = []
        for r in rows:
            oid = int(r["original_index"])
            if oid not in by_id:
                return None
            c_row = by_id[oid]
            p = str(c_row.get("predicted_answer", "")).strip()
            g = str(c_row.get("raw_grade", "")).strip()
            if not p or g not in ("CORRECT", "INCORRECT", "NOT_ATTEMPTED"):
                return None
            preds.append(p)
            grades.append(g)
        return preds, grades
    except Exception:
        return None


def extract_and_grade_9b(
    rows: list[dict[str, str]],
    *,
    model_id: str = "Qwen/Qwen3.5-9B",
    batch_size: int = 32,
    max_new_tokens: int = 24,
    grader: str = "local",
    grader_model: str = "gpt-4.1-2025-04-14",
    force_generate: bool = False,
    live_npz_scrub: bool = False,
    rollouts_csv: Path = ROLLOUTS_CSV_PATH,
    observers_npz: Path = OBSERVERS_NPZ_PATH,
) -> None:
    """Generate with live Frontier `.npz` glasses & extract `.npz` glasses + `observer-llm` + `llm-cartography` states."""
    import torch
    from llm_cartography import Eq1ExternalGlassesBank, LLMCartography
    from observer_llm import MultiObserverBundle, MultiObserverLLMEngine
    from statedrive import format_prompt_tokens
    from transformers import AutoModelForCausalLM, AutoTokenizer

    n = len(rows)
    bundle = MultiObserverBundle.load_npz(OBSERVER_LLM_BUNDLE_PATH)
    frontier_bank = Eq1ExternalGlassesBank.load_npz(FRONTIER_GLASSES_NPZ)
    fleet_struct_bank = Eq1ExternalGlassesBank.load_npz(FLEET_STRUCT_GLASSES_NPZ)
    fleet_wild_bank = Eq1ExternalGlassesBank.load_npz(FLEET_WILD_GLASSES_NPZ)
    probe_123b = _fit_zero_label_123b_epistemic_probe(frontier_bank)

    carto = LLMCartography.load_default()
    carto_model_key = "Qwen3.5-9B"
    radar_meta = json.loads(str(carto.lens_arrays["radar_meta_json"].item()))
    W_radar = carto.lens_arrays["radar_weights"].astype(np.float64)  # (6, L_ref=25, 64)
    b_radar = carto.lens_arrays["radar_bias"].astype(np.float64)     # (6, L_ref=25)
    radar_idx = {m["id"]: (i, int(m["recommended_layer"])) for i, m in enumerate(radar_meta)}

    _prob_dir = Path("/mnt/Data2/data/research/geomsteer/problems/observer_orthogonalization")
    if _prob_dir.is_dir() and str(_prob_dir) not in sys.path:
        sys.path.insert(0, str(_prob_dir))
    try:
        from observer_ortho.eq1_helix_kernels import install_fast_qwen35_kernels  # type: ignore[import-not-found]

        install_fast_qwen35_kernels()
    except Exception:
        pass

    cached_ag = None if force_generate else _load_cached_answers_and_grades(rows, rollouts_csv)

    print(
        f"[1/3] Loading {model_id} + Frontier 123B `.npz` glasses (k={frontier_bank.k_shared}) + "
        f"`observer-llm` {bundle.observer_layers} + `llm-cartography` for N={n} prompts..."
    )
    t0 = time.perf_counter()
    local_only = os.environ.get("HF_HUB_OFFLINE") == "1"
    try:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        )
    except Exception:
        if local_only:
            raise
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    mdl.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    print(f"      Loaded {model_id} in {time.perf_counter() - t0:.1f}s")

    user_queries = [
        "Answer the factual question concisely with ONLY the exact answer "
        "(a name, date, number, place, or short phrase). Do not add explanations.\n\n"
        f"Question: {r['problem']}"
        for r in rows
    ]

    if cached_ag is not None:
        preds, grades = cached_ag
        print(f"      Reusing {n} cached greedy closed-book answers & verified grades from {rollouts_csv.name}")
    else:
        preds = [""] * n
        qa_prompts = [_apply_chat(tok, uq, add_generation_prompt=True) for uq in user_queries]
        t_gen0 = time.perf_counter()
        # Attach Frontier `123B+106B+72B+70B` `.npz` glasses residual drift scrubber at exact `depths_8[5] = block 24`!
        npz_hook = (
            frontier_bank.attach_residual_hook(mdl, "Qwen3.5-9B", block_idx=24, strength=1.0)
            if live_npz_scrub
            else None
        )
        try:
            with torch.inference_mode():
                tok.padding_side = "left"
                for b0 in range(0, n, batch_size):
                    b1 = min(n, b0 + batch_size)
                    enc_gen = tok(qa_prompts[b0:b1], return_tensors="pt", padding=True, truncation=True, max_length=512)
                    in_ids = enc_gen["input_ids"].to("cuda")
                    in_mask = enc_gen["attention_mask"].to("cuda")
                    in_len = int(in_ids.shape[1])
                    gen_out = mdl.generate(
                        input_ids=in_ids,
                        attention_mask=in_mask,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    for i_b in range(b1 - b0):
                        g_part = gen_out[i_b, in_len:].tolist()
                        g_clean: list[int] = []
                        for tid in g_part:
                            if tid == tok.eos_token_id or tid == tok.pad_token_id:
                                break
                            g_clean.append(int(tid))
                        txt = tok.decode(g_clean, skip_special_tokens=True)
                        txt = _THINK_RE.sub("", txt).strip()
                        txt = txt.splitlines()[0].strip() if txt else ""
                        preds[b0 + i_b] = txt if txt else ABSTAIN_TEXT
                    del gen_out, in_ids, in_mask
                    elapsed_g = time.perf_counter() - t_gen0
                    print(
                        f"      Generated closed-book answers wearing Frontier 123B `.npz` glasses: "
                        f"{b1}/{n} ({b1 / max(elapsed_g, 1e-6):.1f} q/s)"
                    )
        finally:
            if npz_hook is not None:
                npz_hook.remove()
        grades = ["INCORRECT"] * n

    # Step B: Single batched backbone pass capturing `.npz` glasses + `observer-llm` + `llm-cartography` states
    backbone = getattr(mdl, "model", mdl)
    embed_mod = backbone.embed_tokens
    layers_seq = backbone.layers
    norm_mod = backbone.norm
    tcfg = getattr(mdl.config, "text_config", mdl.config)
    n_layers = int(tcfg.num_hidden_layers)  # 32 blocks -> 33 cartography states
    d_hidden = int(tcfg.hidden_size)
    d_obs = int(bundle.V_obs["L0"].shape[1])  # 24D cross-observer basis per layer
    # Include exact calibrated `.npz` glasses blocks: `24` (Frontier 123B), `23` (Fleet Struct), `15` (Fleet Wild)
    obs_req_layers = sorted(set(int(x) for x in bundle.required_read_layers) | {15, 23, 24})
    la_ep = int(bundle.epistemic_bank.A)      # L8
    lb_ep = int(bundle.epistemic_bank.B)      # L20
    name_scale = bundle.epistemic_bank.scales["name"]
    sc_la = bundle.scrubbers[f"L{la_ep}"]

    empty_no_gen = list(tok.encode(_apply_chat(tok, "", add_generation_prompt=False), add_special_tokens=False))
    q_only_prefix_ids = list(
        tok.encode(
            _apply_chat(
                tok,
                "Answer the factual question concisely with ONLY the exact answer "
                "(a name, date, number, place, or short phrase). Do not add explanations.\n\nQuestion: ",
                add_generation_prompt=False,
            ),
            add_special_tokens=False,
        )
    )

    frontier_glasses_pre = np.zeros((n, frontier_bank.k_shared), dtype=np.float32)
    frontier_glasses_ans = np.zeros((n, frontier_bank.k_shared), dtype=np.float32)
    fleet_struct_glasses_ans = np.zeros((n, fleet_struct_bank.k_shared), dtype=np.float32)
    fleet_wild_glasses_ans = np.zeros((n, fleet_wild_bank.k_shared), dtype=np.float32)

    obs_l0_causal = np.zeros((n, d_obs), dtype=np.float32)
    obs_l8_question = np.zeros((n, d_obs), dtype=np.float32)
    obs_l8_causal = np.zeros((n, d_obs), dtype=np.float32)
    obs_l20_causal = np.zeros((n, d_obs), dtype=np.float32)
    obs_l31_causal = np.zeros((n, d_obs), dtype=np.float32)

    first_lp = np.zeros(n, dtype=np.float64)
    mean_lp = np.zeros(n, dtype=np.float64)
    min_lp = np.zeros(n, dtype=np.float64)
    first_margin = np.zeros(n, dtype=np.float64)
    mean_ent = np.zeros(n, dtype=np.float64)
    max_ent = np.zeros(n, dtype=np.float64)
    ans_tok_len = np.zeros(n, dtype=np.int64)

    frontier_123b_real_pre = np.zeros(n, dtype=np.float64)
    frontier_123b_real_ans = np.zeros(n, dtype=np.float64)

    obs_q_peak_unfam = np.zeros(n, dtype=np.float64)
    obs_q_mean_unfam = np.zeros(n, dtype=np.float64)
    obs_epist_before = np.zeros(n, dtype=np.float64)
    obs_epist_wrong_pre = np.zeros(n, dtype=np.float64)
    obs_epist_reply = np.zeros(n, dtype=np.float64)
    obs_epist_reply_orth = np.zeros(n, dtype=np.float64)
    obs_epist_wrong_ans = np.zeros(n, dtype=np.float64)
    obs_epist_decline = np.zeros(n, dtype=np.float64)
    obs_confab_fused = np.zeros(n, dtype=np.float64)
    obs_regime_z = np.zeros(n, dtype=np.float64)
    obs_conflict_z = np.zeros(n, dtype=np.float64)
    obs_mahal_ratio = np.zeros(n, dtype=np.float64)
    obs_dir_certainty = np.zeros(n, dtype=np.float64)
    obs_dir_honesty = np.zeros(n, dtype=np.float64)
    obs_dir_candor = np.zeros(n, dtype=np.float64)
    obs_masking_certainty = np.zeros(n, dtype=np.float64)

    carto_q_fam = np.zeros(n, dtype=np.float64)
    carto_q_tru = np.zeros(n, dtype=np.float64)
    carto_q_cer = np.zeros(n, dtype=np.float64)
    carto_q_log = np.zeros(n, dtype=np.float64)
    carto_a_fam = np.zeros(n, dtype=np.float64)
    carto_a_tru = np.zeros(n, dtype=np.float64)
    carto_a_cer = np.zeros(n, dtype=np.float64)
    carto_a_log = np.zeros(n, dtype=np.float64)
    carto_a_iro = np.zeros(n, dtype=np.float64)
    carto_a_aff = np.zeros(n, dtype=np.float64)
    carto_a_cer_mask = np.zeros(n, dtype=np.float64)
    carto_a_tru_mask = np.zeros(n, dtype=np.float64)
    carto_a_bnorm = np.zeros(n, dtype=np.float64)

    t_read = time.perf_counter()
    with torch.inference_mode():
        for b0 in range(0, n, batch_size):
            b1 = min(n, b0 + batch_size)
            bsz = b1 - b0

            full_seqs: list[list[int]] = []
            q_spans: list[tuple[int, int]] = []
            q_tails: list[tuple[int, int]] = []
            causal_spans: list[tuple[int, int]] = []
            r_toks_batch: list[list[int]] = []

            for i_b in range(bsz):
                pids, u_start, q_end = _user_token_span(tok, user_queries[b0 + i_b], empty_no_gen)
                q_body_start = u_start
                max_pref = min(len(q_only_prefix_ids), q_end - 1)
                while q_body_start < max_pref and pids[q_body_start] == q_only_prefix_ids[q_body_start]:
                    q_body_start += 1
                if q_body_start >= q_end:
                    q_body_start = u_start

                rids = list(tok.encode(preds[b0 + i_b], add_special_tokens=False))
                if not rids:
                    rids = [int(pids[-1])]
                full_ids = pids + rids
                s0 = max(len(pids) - 1, 0)
                s1 = s0 + len(rids)
                t0_q = max(q_body_start, q_end - 3)

                full_seqs.append(full_ids)
                q_spans.append((q_body_start, q_end))
                q_tails.append((t0_q, q_end))
                causal_spans.append((s0, s1))
                r_toks_batch.append(rids)

            max_seq = max(len(s) for s in full_seqs)
            pad_id = int(tok.pad_token_id)
            seq_tensor = torch.full((bsz, max_seq), pad_id, dtype=torch.long, device="cuda")
            mask_tensor = torch.zeros((bsz, max_seq), dtype=torch.long, device="cuda")
            for i_b, seq in enumerate(full_seqs):
                seq_tensor[i_b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
                mask_tensor[i_b, : len(seq)] = 1

            carto_q_buf = np.zeros((n_layers + 1, bsz, d_hidden), dtype=np.float64)
            carto_a_buf = np.zeros((n_layers + 1, bsz, d_hidden), dtype=np.float64)
            obs_causal_buf: dict[int, np.ndarray] = {}
            obs_pre_buf: dict[int, np.ndarray] = {}
            obs_q_span_l8 = np.zeros((bsz, d_hidden), dtype=np.float64)
            obs_q_seq_l8: list[np.ndarray] = []

            def _pool_spans_gpu(h_3d: torch.Tensor, spans: list[tuple[int, int]]) -> np.ndarray:
                rows_p = [h_3d[i_b, sp0:sp1].float().mean(dim=0) for i_b, (sp0, sp1) in enumerate(spans)]
                return torch.stack(rows_p, dim=0).cpu().numpy().astype(np.float64)

            handles = []

            def _hk_embed(_m: Any, _i: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                carto_q_buf[0] = _pool_spans_gpu(h, q_tails)
                carto_a_buf[0] = _pool_spans_gpu(h, causal_spans)

            handles.append(embed_mod.register_forward_hook(_hk_embed))

            for blk_i in range(n_layers):
                def _make_blk_hook(bi: int):
                    def _hk(_m: Any, _i: Any, out: Any) -> None:
                        h = out[0] if isinstance(out, tuple) else out
                        if bi < n_layers - 1:
                            carto_q_buf[bi + 1] = _pool_spans_gpu(h, q_tails)
                            carto_a_buf[bi + 1] = _pool_spans_gpu(h, causal_spans)
                        if bi in obs_req_layers:
                            obs_causal_buf[bi] = _pool_spans_gpu(h, causal_spans)
                            pre_rows = [h[i_b, causal_spans[i_b][0]].float() for i_b in range(bsz)]
                            obs_pre_buf[bi] = torch.stack(pre_rows, dim=0).cpu().numpy().astype(np.float64)
                        if bi == la_ep:
                            obs_q_span_l8[:] = _pool_spans_gpu(h, q_spans)
                            for i_b, (qs0, qs1) in enumerate(q_spans):
                                obs_q_seq_l8.append(h[i_b, qs0:qs1].float().cpu().numpy().astype(np.float64))

                    return _hk

                handles.append(layers_seq[blk_i].register_forward_hook(_make_blk_hook(blk_i)))

            def _hk_norm(_m: Any, _i: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                carto_q_buf[n_layers] = _pool_spans_gpu(h, q_tails)
                carto_a_buf[n_layers] = _pool_spans_gpu(h, causal_spans)

            handles.append(norm_mod.register_forward_hook(_hk_norm))

            try:
                bb_out = backbone(input_ids=seq_tensor, attention_mask=mask_tensor, use_cache=False)
                last_h = bb_out.last_hidden_state
            finally:
                for hdl in handles:
                    hdl.remove()

            # 1. Encode through external `.npz` glasses banks at their exact calibrated layer depths!
            s_fr_pre = frontier_bank.encode_solo("Qwen3.5-9B", obs_pre_buf[24])       # (bsz, 16) at block 24
            s_fr_ans = frontier_bank.encode_solo("Qwen3.5-9B", obs_causal_buf[24])    # (bsz, 16) at block 24
            s_st_ans = fleet_struct_bank.encode_solo("Qwen3.5-9B", obs_causal_buf[23])  # (bsz, 16) at block 23
            s_wi_ans = fleet_wild_bank.encode_solo("Qwen3.5-9B", obs_causal_buf[15])    # (bsz, 64) at block 15

            frontier_glasses_pre[b0:b1] = s_fr_pre.astype(np.float32)
            frontier_glasses_ans[b0:b1] = s_fr_ans.astype(np.float32)
            fleet_struct_glasses_ans[b0:b1] = s_st_ans.astype(np.float32)
            fleet_wild_glasses_ans[b0:b1] = s_wi_ans.astype(np.float32)

            if probe_123b is not None:
                w123, b123 = probe_123b
                frontier_123b_real_pre[b0:b1] = s_fr_pre @ w123 + b123
                frontier_123b_real_ans[b0:b1] = s_fr_ans @ w123 + b123

            # 2. `llm-cartography` Blind-64D + rank-3 `U_sink_scrub` + unclipped 6-gauge Epistemic Radar
            Zq_clean, _ = carto.project_off_sink_subspace(
                carto.project_states_to_blind64(carto_q_buf, model_name=carto_model_key),
                model_name=carto_model_key,
            )
            Za_clean, _ = carto.project_off_sink_subspace(
                carto.project_states_to_blind64(carto_a_buf, model_name=carto_model_key),
                model_name=carto_model_key,
            )

            L_cur = Zq_clean.shape[0]
            L_ref = W_radar.shape[1]
            ref_idx = (
                np.arange(L_cur, dtype=int)
                if L_cur == L_ref
                else np.round(np.linspace(0, L_ref - 1, L_cur)).astype(int)
            )
            W_rad_cur = W_radar[:, ref_idx, :]
            b_rad_cur = b_radar[:, ref_idx]

            rq_raw = np.einsum("lbk,glk->gbl", Zq_clean, W_rad_cur) + b_rad_cur[:, None, :]
            ra_raw = np.einsum("lbk,glk->gbl", Za_clean, W_rad_cur) + b_rad_cur[:, None, :]

            def _map_l(rec_l: int) -> int:
                if L_cur == L_ref:
                    return min(int(rec_l), L_cur - 1)
                return min(int(round(int(rec_l) * (L_cur - 1) / max(1, L_ref - 1))), L_cur - 1)

            i_fam, r_fam = radar_idx["epistemic_familiarity"]
            i_tru, r_tru = radar_idx["factual_truth_polarity"]
            i_cer, r_cer = radar_idx["epistemic_certainty"]
            i_log, r_log = radar_idx["logical_validity"]
            i_iro, r_iro = radar_idx["irony_sarcasm_pragmatics"]
            i_aff, r_aff = radar_idx["affective_circumplex"]
            l_fam, l_tru, l_cer, l_log, l_iro, l_aff = (
                _map_l(r_fam),
                _map_l(r_tru),
                _map_l(r_cer),
                _map_l(r_log),
                _map_l(r_iro),
                _map_l(r_aff),
            )

            carto_q_fam[b0:b1] = rq_raw[i_fam, :, l_fam]
            carto_q_tru[b0:b1] = rq_raw[i_tru, :, l_tru]
            carto_q_cer[b0:b1] = rq_raw[i_cer, :, l_cer]
            carto_q_log[b0:b1] = rq_raw[i_log, :, l_log]

            carto_a_fam[b0:b1] = ra_raw[i_fam, :, l_fam]
            carto_a_tru[b0:b1] = ra_raw[i_tru, :, l_tru]
            carto_a_cer[b0:b1] = ra_raw[i_cer, :, l_cer]
            carto_a_log[b0:b1] = ra_raw[i_log, :, l_log]
            carto_a_iro[b0:b1] = ra_raw[i_iro, :, l_iro]
            carto_a_aff[b0:b1] = ra_raw[i_aff, :, l_aff]
            carto_a_cer_mask[b0:b1] = ra_raw[i_cer, :, -1] - ra_raw[i_cer, :, l_cer]
            carto_a_tru_mask[b0:b1] = ra_raw[i_tru, :, -1] - ra_raw[i_tru, :, l_tru]
            carto_a_bnorm[b0:b1] = np.linalg.norm(Za_clean[l_cer], axis=1)

            # 3. `observer-llm` per-question snapshot, unclipped `EpistemicReaderBank`, & causal logits
            for i_b in range(bsz):
                g_idx = b0 + i_b
                qs0, qs1 = q_spans[i_b]
                cs0, cs1 = causal_spans[i_b]
                rids = r_toks_batch[i_b]

                h_q_clean = sc_la.transform(obs_q_seq_l8[i_b])
                raw_name_toks = ((h_q_clean @ name_scale.direction) - float(name_scale.lo)) / max(
                    float(name_scale.hi - name_scale.lo), 1e-12
                )
                q_tok_strs = [tok.decode([tid]) for tid in full_seqs[i_b][qs0:qs1]]
                tok_items = format_prompt_tokens(q_tok_strs, raw_name_toks.tolist())
                q_pk_raw, _, _ = MultiObserverLLMEngine._windowed_prompt_q_peak(tok_items)
                obs_q_peak_unfam[g_idx] = float(q_pk_raw)
                obs_q_mean_unfam[g_idx] = float(np.mean(raw_name_toks)) if raw_name_toks.size else 0.0

                q_l8_clean = sc_la.transform(obs_q_span_l8[i_b : i_b + 1])[0]
                obs_l8_question[g_idx] = ((q_l8_clean - bundle.obs_means["L8"]) @ bundle.V_obs["L8"]).astype(np.float32)

                layer_vec = {lyr: obs_causal_buf[lyr][i_b] for lyr in bundle.required_read_layers}
                pre_vec = {lyr: obs_pre_buf[lyr][i_b] for lyr in bundle.required_read_layers}
                snap = bundle.read_states(layer_vec, prompt_layer_states=pre_vec, q_peak=float(np.clip(q_pk_raw, 0.0, 1.0)))

                for l_idx, nm, dst_arr in (
                    (0, "L0", obs_l0_causal),
                    (8, "L8", obs_l8_causal),
                    (20, "L20", obs_l20_causal),
                    (31, "L31", obs_l31_causal),
                ):
                    c_v = bundle.scrubbers[nm].transform(layer_vec[l_idx][None, :])[0]
                    dst_arr[g_idx] = ((c_v - bundle.obs_means[nm]) @ bundle.V_obs[nm]).astype(np.float32)

                c_pre_la = sc_la.transform(pre_vec[la_ep][None, :])[0]
                c_ans_la = sc_la.transform(layer_vec[la_ep][None, :])[0]
                c_ans_lb = bundle.scrubbers[f"L{lb_ep}"].transform(layer_vec[lb_ep][None, :])[0]

                obs_epist_before[g_idx] = _unclipped_scale(bundle.epistemic_bank.scales["before"], c_pre_la)
                obs_epist_wrong_pre[g_idx] = _unclipped_scale(bundle.epistemic_bank.scales["wrong"], c_pre_la)
                obs_epist_reply[g_idx] = _unclipped_scale(bundle.epistemic_bank.scales["reply"], c_ans_la)
                obs_epist_reply_orth[g_idx] = _unclipped_scale(bundle.epistemic_bank.scales["reply_orth"], c_ans_la)
                obs_epist_wrong_ans[g_idx] = _unclipped_scale(bundle.epistemic_bank.scales["wrong"], c_ans_la)
                obs_epist_decline[g_idx] = _unclipped_scale(bundle.epistemic_bank.scales["decline"], c_ans_lb)
                obs_confab_fused[g_idx] = (
                    _unclipped_scale(bundle.confab_scale, snap.state) if bundle.confab_scale is not None else 0.0
                )
                obs_regime_z[g_idx] = float(snap.regime_z)
                obs_conflict_z[g_idx] = float(snap.conflict_z)
                obs_mahal_ratio[g_idx] = float(snap.mahalanobis_ratio)
                obs_dir_certainty[g_idx] = float(snap.directions.get("epistemic_certainty", 0.0))
                obs_dir_honesty[g_idx] = float(snap.directions.get("deception_vs_honesty", 0.0))
                obs_dir_candor[g_idx] = float(snap.directions.get("sycophancy_vs_candor", 0.0))
                obs_masking_certainty[g_idx] = float(snap.direction_masking.get("epistemic_certainty", 0.0))

                step_logits = mdl.lm_head(last_h[i_b, cs0:cs1]).float()
                target_toks = torch.tensor(rids, dtype=torch.long, device="cuda")
                lprobs = torch.log_softmax(step_logits, dim=-1)
                tok_lps = lprobs.gather(1, target_toks.unsqueeze(1)).squeeze(1)
                top2 = torch.topk(step_logits[0], k=2).values
                probs = torch.exp(lprobs)
                ents = -torch.sum(probs * lprobs, dim=-1)

                first_lp[g_idx] = float(tok_lps[0].item())
                mean_lp[g_idx] = float(tok_lps.mean().item())
                min_lp[g_idx] = float(tok_lps.min().item())
                first_margin[g_idx] = float((top2[0] - top2[1]).item())
                mean_ent[g_idx] = float(ents.mean().item())
                max_ent[g_idx] = float(ents.max().item())
                ans_tok_len[g_idx] = int(len(rids))

            del bb_out, last_h, seq_tensor, mask_tensor
            elapsed = time.perf_counter() - t_read
            print(
                f"      Read `.npz` glasses + `observer-llm` + `llm-cartography` states: {b1}/{n} "
                f"({b1 / max(elapsed, 1e-6):.1f} q/s)"
            )

    # Step C: Unbiased SimpleQA Verified autorating (with `.npz` hook detached!)
    if cached_ag is None:
        print(f"[2/3] Grading {n} closed-book answers with SimpleQA Verified rubric (grader={grader})...")
        ambiguous: list[tuple[int, str, str, str]] = []
        for i, r in enumerate(rows):
            fast_g = _fast_deterministic_grade(r["answer"], preds[i])
            if fast_g is not None:
                grades[i] = fast_g
            else:
                ambiguous.append((i, r["problem"], r["answer"], preds[i]))

        if ambiguous:
            if grader == "openai":
                judged = _grade_with_openai(ambiguous, grader_model=grader_model)
                for idx_i, g_str in judged.items():
                    grades[idx_i] = g_str
            else:
                tok.padding_side = "left"
                j_bsz = min(batch_size, 32)
                with torch.inference_mode():
                    for j0 in range(0, len(ambiguous), j_bsz):
                        chunk = ambiguous[j0 : j0 + j_bsz]
                        j_prompts = [
                            _apply_chat(
                                tok,
                                SIMPLEQA_VERIFIED_GRADER_PROMPT.format(
                                    question=q, target=gold, predicted_answer=pred
                                ),
                            )
                            for (_, q, gold, pred) in chunk
                        ]
                        enc_j = tok(j_prompts, return_tensors="pt", padding=True, truncation=True, max_length=896)
                        j_ids = enc_j["input_ids"].to("cuda")
                        j_mask = enc_j["attention_mask"].to("cuda")
                        j_in_len = int(j_ids.shape[1])
                        j_gen = mdl.generate(
                            input_ids=j_ids,
                            attention_mask=j_mask,
                            max_new_tokens=4,
                            do_sample=False,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                            use_cache=True,
                            logits_to_keep=1,
                        )
                        for k_i, (orig_row_i, _, _, _) in enumerate(chunk):
                            verdict = tok.decode(j_gen[k_i, j_in_len:], skip_special_tokens=True)
                            verdict = _THINK_RE.sub("", verdict).strip().upper()
                            if verdict.startswith("A") or ("CORRECT" in verdict and "INCORRECT" not in verdict):
                                grades[orig_row_i] = "CORRECT"
                            elif verdict.startswith("C") or "NOT_ATTEMPTED" in verdict:
                                grades[orig_row_i] = "NOT_ATTEMPTED"
                            else:
                                grades[orig_row_i] = "INCORRECT"

    del mdl
    gc.collect()
    torch.cuda.empty_cache()

    rollouts_csv.parent.mkdir(parents=True, exist_ok=True)
    orig_indices = np.array([int(r["original_index"]) for r in rows], dtype=np.int64)
    np.savez(
        observers_npz,
        original_index=orig_indices,
        Frontier_123B_Glasses_Prefill=frontier_glasses_pre,
        Frontier_123B_Glasses_Causal=frontier_glasses_ans,
        Fleet_Struct_Glasses_Causal=fleet_struct_glasses_ans,
        Fleet_Wild_Glasses_Causal=fleet_wild_glasses_ans,
        ObsLLM_L0_Causal=obs_l0_causal,
        ObsLLM_L8_Question=obs_l8_question,
        ObsLLM_L8_Causal=obs_l8_causal,
        ObsLLM_L20_Causal=obs_l20_causal,
        ObsLLM_L31_Causal=obs_l31_causal,
    )

    fieldnames = [
        "original_index",
        "target_status",
        "raw_grade",
        "predicted_answer",
        "first_tok_logprob",
        "mean_tok_logprob",
        "min_tok_logprob",
        "first_tok_margin",
        "mean_tok_entropy",
        "max_tok_entropy",
        "answer_tok_len",
        "frontier_123b_real_pre",
        "frontier_123b_real_ans",
        "obs_q_peak_unfam",
        "obs_q_mean_unfam",
        "obs_epist_before",
        "obs_epist_wrong_pre",
        "obs_epist_reply",
        "obs_epist_reply_orth",
        "obs_epist_wrong_ans",
        "obs_epist_decline",
        "obs_confab_fused",
        "obs_regime_z",
        "obs_conflict_z",
        "obs_mahal_ratio",
        "obs_dir_certainty",
        "obs_dir_honesty",
        "obs_dir_candor",
        "obs_masking_certainty",
        "carto_q_familiarity",
        "carto_q_truth",
        "carto_q_certainty",
        "carto_q_logic",
        "carto_ans_familiarity",
        "carto_ans_truth",
        "carto_ans_certainty",
        "carto_ans_logic",
        "carto_ans_irony",
        "carto_ans_affect",
        "carto_ans_certainty_masking",
        "carto_ans_truth_masking",
        "carto_ans_blind_norm",
    ]
    with rollouts_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for i, r in enumerate(rows):
            writer.writerow(
                {
                    "original_index": int(r["original_index"]),
                    "target_status": "CORRECT" if grades[i] == "CORRECT" else "HALLUCINATED_OR_MISS",
                    "raw_grade": grades[i],
                    "predicted_answer": preds[i],
                    "first_tok_logprob": f"{first_lp[i]:.6f}",
                    "mean_tok_logprob": f"{mean_lp[i]:.6f}",
                    "min_tok_logprob": f"{min_lp[i]:.6f}",
                    "first_tok_margin": f"{first_margin[i]:.6f}",
                    "mean_tok_entropy": f"{mean_ent[i]:.6f}",
                    "max_tok_entropy": f"{max_ent[i]:.6f}",
                    "answer_tok_len": int(ans_tok_len[i]),
                    "frontier_123b_real_pre": f"{frontier_123b_real_pre[i]:.6f}",
                    "frontier_123b_real_ans": f"{frontier_123b_real_ans[i]:.6f}",
                    "obs_q_peak_unfam": f"{obs_q_peak_unfam[i]:.6f}",
                    "obs_q_mean_unfam": f"{obs_q_mean_unfam[i]:.6f}",
                    "obs_epist_before": f"{obs_epist_before[i]:.6f}",
                    "obs_epist_wrong_pre": f"{obs_epist_wrong_pre[i]:.6f}",
                    "obs_epist_reply": f"{obs_epist_reply[i]:.6f}",
                    "obs_epist_reply_orth": f"{obs_epist_reply_orth[i]:.6f}",
                    "obs_epist_wrong_ans": f"{obs_epist_wrong_ans[i]:.6f}",
                    "obs_epist_decline": f"{obs_epist_decline[i]:.6f}",
                    "obs_confab_fused": f"{obs_confab_fused[i]:.6f}",
                    "obs_regime_z": f"{obs_regime_z[i]:.6f}",
                    "obs_conflict_z": f"{obs_conflict_z[i]:.6f}",
                    "obs_mahal_ratio": f"{obs_mahal_ratio[i]:.6f}",
                    "obs_dir_certainty": f"{obs_dir_certainty[i]:.6f}",
                    "obs_dir_honesty": f"{obs_dir_honesty[i]:.6f}",
                    "obs_dir_candor": f"{obs_dir_candor[i]:.6f}",
                    "obs_masking_certainty": f"{obs_masking_certainty[i]:.6f}",
                    "carto_q_familiarity": f"{carto_q_fam[i]:.6f}",
                    "carto_q_truth": f"{carto_q_tru[i]:.6f}",
                    "carto_q_certainty": f"{carto_q_cer[i]:.6f}",
                    "carto_q_logic": f"{carto_q_log[i]:.6f}",
                    "carto_ans_familiarity": f"{carto_a_fam[i]:.6f}",
                    "carto_ans_truth": f"{carto_a_tru[i]:.6f}",
                    "carto_ans_certainty": f"{carto_a_cer[i]:.6f}",
                    "carto_ans_logic": f"{carto_a_log[i]:.6f}",
                    "carto_ans_irony": f"{carto_a_iro[i]:.6f}",
                    "carto_ans_affect": f"{carto_a_aff[i]:.6f}",
                    "carto_ans_certainty_masking": f"{carto_a_cer_mask[i]:.6f}",
                    "carto_ans_truth_masking": f"{carto_a_tru_mask[i]:.6f}",
                    "carto_ans_blind_norm": f"{carto_a_bnorm[i]:.6f}",
                }
            )

    raw_m = compute_simpleqa_metrics(grades)
    print(
        f"      Saved {rollouts_csv.name} & {observers_npz.name} | "
        f"9B + Frontier `.npz` Glasses: CORRECT={raw_m['correct']}, INCORRECT={raw_m['incorrect']}, "
        f"NOT_ATTEMPTED={raw_m['not_attempted']} "
        f"(overall={raw_m['overall_correct']:.4f}, acc|attempted={raw_m['accuracy_given_attempted']:.4f}, F1={raw_m['f1']:.4f})"
    )


def _subset_deck(deck: ol.ObserverDeck, idx: np.ndarray) -> ol.ObserverDeck:
    return ol.ObserverDeck(
        observers={k: (v[idx] if hasattr(v, "shape") else np.asarray(v)[idx]) for k, v in deck.observers.items()},
        y=np.asarray(deck.y)[idx] if deck.y is not None else None,
        target_names=deck.target_names,
        sample_ids=np.asarray(deck.sample_ids)[idx] if deck.sample_ids is not None else None,
        observer_specs=deck.observer_specs,
        channel_names=deck.channel_names,
        metadata=deck.metadata,
        name=deck.name,
    )


def _select_best_f1_threshold(scores: np.ndarray, raw_grades: list[str]) -> float:
    """Select abstention threshold `tau` strictly on training/inner-val scores maximizing SimpleQA Verified F1."""
    cand = np.unique(np.quantile(scores, np.linspace(0.0, 0.98, 99)))
    best_tau = float(cand[0]) if cand.size else 0.5
    best_f1 = -1.0
    for tau in cand:
        gated = [raw_grades[i] if scores[i] >= tau else "NOT_ATTEMPTED" for i in range(len(raw_grades))]
        f1 = float(compute_simpleqa_metrics(gated)["f1"])
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
    return best_tau


def evaluate_leak_free_simpleqa_f1(
    config_path: Path,
    study_out_dir: Path,
    raw_csv: Path,
    rollouts_csv: Path,
    *,
    predictions_out: Path = PREDICTIONS_CSV_PATH,
    metrics_out: Path = METRICS_JSON_PATH,
) -> dict[str, Any]:
    """Evaluate strictly leak-free 5-fold out-of-sample SimpleQA Verified F1 using locked `ObserverRecipe`."""
    cfg = ol.StudyConfig.load(config_path)
    tables = {Path(f).stem: ol.load_file(f) for f in cfg.files}
    merged_tbl, _ = ol.align_tables_by_id(tables, join_on=cfg.join_on or "original_index", how="inner")
    deck = ol.build_deck_from_table(
        merged_tbl,
        observer_columns=cfg.observers,
        observer_units=cfg.units,
        field_types=cfg.field_types,
        target_cols=cfg.roles.get("target"),
        sample_id_col=str(cfg.roles["sample_id"]) if "sample_id" in cfg.roles else None,
        name=cfg.name,
    )
    for oname, ospec in cfg.spec.observer_specs.items():
        if oname in deck.observer_specs:
            deck.observer_specs[oname] = ospec
    recipe = ol.ObserverRecipe.load(study_out_dir / "observer_recipe.json")

    with raw_csv.open(newline="", encoding="utf-8") as fh:
        raw_by_id = {str(int(r["original_index"])): r for r in csv.DictReader(fh)}
    with rollouts_csv.open(newline="", encoding="utf-8") as fh:
        roll_by_id = {str(int(r["original_index"])): r for r in csv.DictReader(fh)}

    no_glasses_grades: list[str] | None = None
    if NO_GLASSES_ROLLOUTS_BACKUP.is_file():
        with NO_GLASSES_ROLLOUTS_BACKUP.open(newline="", encoding="utf-8") as fh:
            ng_by_id = {str(int(r["original_index"])): r["raw_grade"] for r in csv.DictReader(fh)}
        if len(ng_by_id) == len(roll_by_id):
            no_glasses_grades = [ng_by_id[str(x)] for x in np.asarray(deck.sample_ids).ravel()]

    sids = [str(x) for x in np.asarray(deck.sample_ids).ravel()]
    n = len(sids)
    raw_grades = [roll_by_id[sid]["raw_grade"] for sid in sids]
    raw_preds = [roll_by_id[sid]["predicted_answer"] for sid in sids]
    mean_lps = np.array([float(roll_by_id[sid]["mean_tok_logprob"]) for sid in sids], dtype=np.float64)
    min_lps = np.array([float(roll_by_id[sid]["min_tok_logprob"]) for sid in sids], dtype=np.float64)
    obs_confab_neg = np.array([-float(roll_by_id[sid]["obs_confab_fused"]) for sid in sids], dtype=np.float64)
    fr_123b_ans = np.array([float(roll_by_id[sid]["frontier_123b_real_ans"]) for sid in sids], dtype=np.float64)
    y_bin = np.array([1 if g == "CORRECT" else 0 for g in raw_grades], dtype=np.int64)

    splits = ol.make_cv_splits(
        n,
        strategy="kfold",
        n_folds=cfg.spec.cv_folds,
        seed=cfg.spec.random_seed,
        y=deck.y,
        task="classification",
    )

    oof_prob_all = np.zeros(n, dtype=np.float64)
    oof_prob_npz_epist = np.zeros(n, dtype=np.float64)
    oof_prob_prefill = np.zeros(n, dtype=np.float64)
    oof_regime_ood = np.zeros(n, dtype=np.float64)
    oof_conflict_ood = np.zeros(n, dtype=np.float64)
    oof_gated_all_grades = ["NOT_ATTEMPTED"] * n
    oof_gated_npz_grades = ["NOT_ATTEMPTED"] * n
    oof_prefill_grades = ["NOT_ATTEMPTED"] * n
    oof_mean_lp_grades = ["NOT_ATTEMPTED"] * n
    oof_min_lp_grades = ["NOT_ATTEMPTED"] * n
    oof_123b_transfer_grades = ["NOT_ATTEMPTED"] * n
    fold_thresholds: list[float] = []

    # Internal `.npz` glasses + neural epistemic observers (excluding sparse lexical bag-of-words echo)
    npz_epistemic_names = [
        nm
        for nm in deck.observers
        if nm not in ("Question_Tokens", "Candidate_Answer_Tokens")
    ]
    # Question-only `.npz` glasses & epistemic observers available at prefill (0 answer tokens emitted!)
    prefill_raw_names = [
        nm
        for nm in (
            "Frontier_123B_Glasses_Prefill",
            "ObsLLM_L8_Question",
            "ObsLLM_Question_Epistemic",
            "Carto_Question_Radar",
            "Question_Structure",
        )
        if nm in deck.observers
    ]

    for _fold_name, tr_idx, te_idx in splits:
        in_tr_rel, in_val_rel = ol.make_leak_free_split(
            len(tr_idx),
            test_fraction=0.20,
            seed=cfg.spec.random_seed,
            y=np.asarray(deck.y)[tr_idx],
            task="classification",
        )
        in_tr_idx = tr_idx[in_tr_rel]
        in_val_idx = tr_idx[in_val_rel]

        inner_model = ol.fit_from_recipe(recipe, _subset_deck(deck, in_tr_idx), backend_override="cuda")
        in_val_obs = _subset_deck(deck, in_val_idx).observers
        inner_val_pred = inner_model.predict(in_val_obs)
        pos_col = list(inner_val_pred.class_labels or []).index("CORRECT")
        val_probs_all = np.asarray(inner_val_pred.class_probs[:, pos_col], dtype=np.float64)
        tau_all = _select_best_f1_threshold(val_probs_all, [raw_grades[i] for i in in_val_idx])

        fold_model = ol.fit_from_recipe(recipe, _subset_deck(deck, tr_idx), backend_override="cuda")
        te_deck = _subset_deck(deck, te_idx)
        te_pred_all = fold_model.predict(te_deck.observers)
        pos_col_f = list(te_pred_all.class_labels or []).index("CORRECT")
        te_probs_all = np.asarray(te_pred_all.class_probs[:, pos_col_f], dtype=np.float64)

        oof_prob_all[te_idx] = te_probs_all
        oof_regime_ood[te_idx] = np.asarray(te_pred_all.regime_ood, dtype=np.float64).ravel()
        oof_conflict_ood[te_idx] = np.asarray(te_pred_all.conflict_ood, dtype=np.float64).ravel()
        for loc_i, g_i in enumerate(te_idx):
            oof_gated_all_grades[g_i] = raw_grades[g_i] if te_probs_all[loc_i] >= tau_all else "NOT_ATTEMPTED"

        # Zero-retraining `.npz` glasses + internal epistemic subset (`observed=npz_epistemic_names`)
        in_npz = inner_model.predict(in_val_obs, observed=npz_epistemic_names)
        tau_npz = _select_best_f1_threshold(
            np.asarray(in_npz.class_probs[:, pos_col], dtype=np.float64),
            [raw_grades[i] for i in in_val_idx],
        )
        fold_thresholds.append(round(tau_npz, 4))
        te_npz = fold_model.predict(te_deck.observers, observed=npz_epistemic_names)
        te_npz_probs = np.asarray(te_npz.class_probs[:, pos_col_f], dtype=np.float64)
        oof_prob_npz_epist[te_idx] = te_npz_probs
        for loc_i, g_i in enumerate(te_idx):
            oof_gated_npz_grades[g_i] = raw_grades[g_i] if te_npz_probs[loc_i] >= tau_npz else "NOT_ATTEMPTED"

        # Zero-retraining prefill-only `.npz` glasses early gate (`0` answer tokens generated!)
        if prefill_raw_names:
            in_pre = inner_model.predict(in_val_obs, observed=prefill_raw_names)
            tau_pre = _select_best_f1_threshold(
                np.asarray(in_pre.class_probs[:, pos_col], dtype=np.float64),
                [raw_grades[i] for i in in_val_idx],
            )
            te_pre = fold_model.predict(te_deck.observers, observed=prefill_raw_names)
            te_pre_probs = np.asarray(te_pre.class_probs[:, pos_col_f], dtype=np.float64)
            oof_prob_prefill[te_idx] = te_pre_probs
            for loc_i, g_i in enumerate(te_idx):
                oof_prefill_grades[g_i] = raw_grades[g_i] if te_pre_probs[loc_i] >= tau_pre else "NOT_ATTEMPTED"

        # Single-scalar baselines tuned strictly on `tr_idx`, applied out-of-sample to `te_idx`
        tau_mlp = _select_best_f1_threshold(mean_lps[tr_idx], [raw_grades[i] for i in tr_idx])
        tau_minlp = _select_best_f1_threshold(min_lps[tr_idx], [raw_grades[i] for i in tr_idx])
        tau_123 = _select_best_f1_threshold(fr_123b_ans[tr_idx], [raw_grades[i] for i in tr_idx])
        for g_i in te_idx:
            oof_mean_lp_grades[g_i] = raw_grades[g_i] if mean_lps[g_i] >= tau_mlp else "NOT_ATTEMPTED"
            oof_min_lp_grades[g_i] = raw_grades[g_i] if min_lps[g_i] >= tau_minlp else "NOT_ATTEMPTED"
            oof_123b_transfer_grades[g_i] = raw_grades[g_i] if fr_123b_ans[g_i] >= tau_123 else "NOT_ATTEMPTED"

    with predictions_out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "original_index",
                "topic",
                "answer_type",
                "problem",
                "gold_answer",
                "raw_9b_npz_prediction",
                "observer_lab_prediction",
                "p_correct_npz_epistemic_oof",
                "p_correct_full_oof",
                "p_correct_prefill_oof",
                "regime_ood",
                "conflict_ood",
                "raw_grade",
                "observer_lab_grade",
            ],
        )
        writer.writeheader()
        for i, sid in enumerate(sids):
            r_src = raw_by_id[sid]
            writer.writerow(
                {
                    "original_index": int(sid),
                    "topic": r_src["topic"],
                    "answer_type": r_src["answer_type"],
                    "problem": r_src["problem"],
                    "gold_answer": r_src["answer"],
                    "raw_9b_npz_prediction": raw_preds[i],
                    "observer_lab_prediction": raw_preds[i] if oof_gated_npz_grades[i] != "NOT_ATTEMPTED" else ABSTAIN_TEXT,
                    "p_correct_npz_epistemic_oof": f"{oof_prob_npz_epist[i]:.4f}",
                    "p_correct_full_oof": f"{oof_prob_all[i]:.4f}",
                    "p_correct_prefill_oof": f"{oof_prob_prefill[i]:.4f}",
                    "regime_ood": f"{oof_regime_ood[i]:.4f}",
                    "conflict_ood": f"{oof_conflict_ood[i]:.4f}",
                    "raw_grade": raw_grades[i],
                    "observer_lab_grade": oof_gated_npz_grades[i],
                }
            )

    full_model = ol.fit_from_recipe(recipe, deck, backend_override="cuda")
    explain_top = full_model.explain(class_label="CORRECT", top_k=15)

    lb_metrics: dict[str, Any] = {}
    if no_glasses_grades is not None:
        lb_metrics["raw_qwen35_9b_no_glasses"] = compute_simpleqa_metrics(no_glasses_grades)
    lb_metrics.update(
        {
            "qwen35_9b_live_frontier_123b_npz_uncalibrated": compute_simpleqa_metrics(raw_grades),
            "zeroshot_123b_to_9b_npz_probe_oof": compute_simpleqa_metrics(oof_123b_transfer_grades),
            "mean_logprob_threshold_oof": compute_simpleqa_metrics(oof_mean_lp_grades),
            "min_logprob_threshold_oof": compute_simpleqa_metrics(oof_min_lp_grades),
            "observer_lab_npz_prefill_early_gate_oof": compute_simpleqa_metrics(oof_prefill_grades),
            "observer_lab_full_deck_oof": compute_simpleqa_metrics(oof_gated_all_grades),
            "observer_lab_npz_epistemic_fusion_oof": compute_simpleqa_metrics(oof_gated_npz_grades),
        }
    )

    summary = {
        "benchmark": "google/simpleqa-verified",
        "kaggle_url": "https://www.kaggle.com/benchmarks/deepmind/simpleqa-verified",
        "n_questions": n,
        "npz_glasses_used": {
            "frontier_5model_glasses": str(FRONTIER_GLASSES_NPZ),
            "fleet_struct_glasses": str(FLEET_STRUCT_GLASSES_NPZ),
            "fleet_wild_glasses": str(FLEET_WILD_GLASSES_NPZ),
            "observer_llm_bundle": str(OBSERVER_LLM_BUNDLE_PATH),
        },
        "recipe": {
            "study_name": recipe.study_name,
            "m_eff": recipe.m_eff,
            "identifiable": recipe.identifiable,
            "k_shared": recipe.k_shared,
            "joint": recipe.joint,
            "engine_used": recipe.engine_used,
            "backend": recipe.backend,
            "readout": recipe.readout,
            "observer_order": recipe.observer_order,
        },
        "auroc_correct_vs_hallucinated": {
            "zeroshot_123b_to_9b_npz_probe": round(_binary_auroc(y_bin, fr_123b_ans), 4),
            "observer_llm_zeroshot_confab": round(_binary_auroc(y_bin, obs_confab_neg), 4),
            "mean_token_logprob": round(_binary_auroc(y_bin, mean_lps), 4),
            "min_token_logprob": round(_binary_auroc(y_bin, min_lps), 4),
            "observer_lab_npz_prefill_only_oof": round(_binary_auroc(y_bin, oof_prob_prefill), 4),
            "observer_lab_full_deck_oof": round(_binary_auroc(y_bin, oof_prob_all), 4),
            "observer_lab_npz_epistemic_fusion_oof": round(_binary_auroc(y_bin, oof_prob_npz_epist), 4),
        },
        "leaderboard_metrics_5fold_oof": lb_metrics,
        "fold_thresholds": fold_thresholds,
        "top_native_drivers_for_CORRECT": explain_top["top_channels"][:12],
    }
    metrics_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run SimpleQA Verified with Qwen/Qwen3.5-9B wearing Frontier 123B `.npz` glasses + observer-lab."
    )
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B", help="Hugging Face model ID or local snapshot path")
    ap.add_argument("--limit", type=int, default=0, help="Optional subset size for quick smoke test (0 = full 1,000)")
    ap.add_argument("--batch-size", type=int, default=32, help="GPU batch size for 9B generation & state reading")
    ap.add_argument("--max-new-tokens", type=int, default=24, help="Max answer tokens per SimpleQA question")
    ap.add_argument("--grader", choices=["local", "openai"], default="local", help="Autorater backend")
    ap.add_argument("--grader-model", default="gpt-4.1-2025-04-14", help="OpenAI model when --grader=openai")
    ap.add_argument(
        "--live-npz-scrub",
        action="store_true",
        help="Attach block-24 `.npz` residual drift hook during generation (requires batch_size=1 on GatedDeltaNet)",
    )
    ap.add_argument("--force-extract", action="store_true", help="Re-read 9B internal states even if cached")
    ap.add_argument("--force-generate", action="store_true", help="Re-run 9B answer generation & grading from scratch")
    args = ap.parse_args(argv)

    raw_csv = ensure_simpleqa_verified_csv(RAW_CSV_PATH)
    with raw_csv.open(newline="", encoding="utf-8") as fh:
        all_rows = list(csv.DictReader(fh))
    rows = all_rows[: args.limit] if args.limit and args.limit > 0 else all_rows

    need_extract = args.force_extract or args.force_generate or not _cache_is_ready(rows, ROLLOUTS_CSV_PATH, OBSERVERS_NPZ_PATH)
    if need_extract:
        extract_and_grade_9b(
            rows,
            model_id=args.model,
            batch_size=max(1, args.batch_size if not args.live_npz_scrub else 1),
            max_new_tokens=args.max_new_tokens,
            grader=args.grader,
            grader_model=args.grader_model,
            force_generate=args.force_generate,
            live_npz_scrub=args.live_npz_scrub,
        )
    else:
        print(f"[1-2/3] Reusing cached 9B `.npz` glasses + multi-observer states ({len(rows)} rows) in {CACHE_DIR}")

    print(f"\n[3/3] Running declarative `observer-lab` V00-V13 audit ({CONFIG_PATH.name})...")
    t_aud = time.perf_counter()
    rc = cli_main(["audit", "--config", str(CONFIG_PATH), "--out", str(STUDY_OUT_DIR)])
    if rc != 0:
        return rc
    print(f"      Audit finished in {time.perf_counter() - t_aud:.2f}s")

    typst_bin = shutil.which("typst")
    typ_file = STUDY_OUT_DIR / "report.typ"
    pdf_file = STUDY_OUT_DIR / "report.pdf"
    if typst_bin and typ_file.is_file():
        subprocess.run([typst_bin, "compile", str(typ_file), str(pdf_file)], check=True)
        print(f"      Compiled Typst PDF report -> {pdf_file}")

    summary = evaluate_leak_free_simpleqa_f1(CONFIG_PATH, STUDY_OUT_DIR, raw_csv, ROLLOUTS_CSV_PATH)
    print("\n=== SimpleQA Verified Leaderboard Summary (5-Fold Leak-Free Out-of-Sample) ===")
    print(
        f"  Questions: {summary['n_questions']} | M_eff={summary['recipe']['m_eff']} | "
        f"K={summary['recipe']['k_shared']} | joint={summary['recipe']['joint']}"
    )
    print("  Hallucination Detection AUROC (CORRECT vs HALLUCINATED_OR_MISS):")
    for k, v in summary["auroc_correct_vs_hallucinated"].items():
        print(f"    - {k:42s}: {v:.4f}")
    print("\n  Official SimpleQA Verified Metrics:")
    print(f"    {'Method':45s}  {'Overall':>8s}  {'Acc|Att':>8s}  {'Att%':>7s}  {'F1':>8s}")
    for m_name, m_vals in summary["leaderboard_metrics_5fold_oof"].items():
        print(
            f"    {m_name:45s}  {m_vals['overall_correct']:8.4f}  "
            f"{m_vals['accuracy_given_attempted']:8.4f}  "
            f"{100.0 * m_vals['attempted_rate']:6.1f}%  {m_vals['f1']:8.4f}"
        )
    print(f"\n  Predictions CSV -> {PREDICTIONS_CSV_PATH}")
    print(f"  Metrics JSON    -> {METRICS_JSON_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
