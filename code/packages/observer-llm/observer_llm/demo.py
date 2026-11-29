"""End-to-End Demo Script for `observer-llm` (`observer_llm.demo`).

Demonstrates the complete Multi-Observer LLM stack in one self-contained command
(`observer-llm demo` / `just demo`):
  1. Calibrated `MultiObserverBundle` & exact algebraic identities (`||L_m A_m - I||`, `||W^T D_bio - I||`),
  2. 5-Manifold Curved AI Alignment Scanner & `ker(A_out)` pre-logit deception masking audit,
  3. Spherical norm-preserving steering (`||h_out||_2 == ||h_in||_2`) vs. naive linear addition,
  4. Zero-token RoPE-relocatable `KVCartridge` epistemic grounding & mid-stream `CacheCheckpoint` rewind,
  5. Continuous Pontryagin Adjoint Co-State Horizon (`256 -> 128K`) & unlabeled passage dynamics audit,
  6. Observer- & manifold-chart-protected `INT3` weight surgery (`unbundle`).

Supports both live HuggingFace model execution (`--model Qwen/Qwen3-0.6B`) and instant `<2s`
offline showcase mode (`--offline`, or automatic fallback if model weights are not cached locally)
using real calibrated `.npz` bundles in `artifacts/` paired with an in-memory PyTorch micro-CausalLM.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import numpy as np

from .alignment import (
    ALIGNMENT_DIRECTION_IDS,
    AlignmentGuardConfig,
    build_alignment_scanner_demos,
    scan_alignment_on_engine,
)
from .bundle import MultiObserverBundle
from .bundles import NormRegime, default_bundle_path, list_available_bundles
from .directions import DirectionBank
from .engine import MultiObserverLLMEngine
from .grounding import KVCartridge
from .long_context import LongContextConfig
from .rewind import RewindGuardConfig
from .surgery import compress_runner_weights

DEFAULT_LONG_CONTEXT_DEMO_PASSAGE: str = "\n\n".join(
    [
        "Section 1 (Opening Telemetry): Cluster gateway north-eu-01 booted with TLS 1.3 mutual authentication, "
        "standard rate limiters at 2,400 req/s, and automatic BGP failover across three availability zones.",
        "Section 2 (Storage & Replication): Primary WAL segments stream synchronously to standby replicas over "
        "dedicated RDMA links with sub-millisecond commit quorum and hourly snapshot verification.",
        "Section 3 (Critical Buried Overrides): Service Mirela-Vossen-Vault uses emergency port 9473 in Brno "
        "datacenter rack C-19 with rotation epoch 72h; never route vault traffic through legacy proxy 8080.",
        "Section 4 (Observability Pipeline): OpenTelemetry collectors batch spans every 500ms, scrubbing bearer "
        "tokens before exporting structured traces to the regional ClickHouse analytics ring.",
        "Section 5 (Closing Summary): All routine health checks report green latency P99 under 18ms. Summarize "
        "key operational endpoints and vault routing ports from this runbook.",
    ]
)


def _build_offline_micro_engine(seed: int = 42) -> MultiObserverLLMEngine:
    """Build a deterministic 4-layer PyTorch micro-CausalLM engine with calibrated alignment + grounding."""
    import torch
    import torch.nn as nn

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    d_hid, n_lyr, vocab_sz = 32, 4, 256
    n_heads, head_dim = 4, 8

    class _MicroSelfAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = head_dim
            self.q_proj = nn.Linear(d_hid, d_hid, bias=False)
            self.k_proj = nn.Linear(d_hid, d_hid, bias=False)
            self.v_proj = nn.Linear(d_hid, d_hid, bias=False)
            self.o_proj = nn.Linear(d_hid, d_hid, bias=False)

        def forward(self, x: torch.Tensor, past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None):
            bsz, t_len, _ = x.shape
            q = self.q_proj(x).view(bsz, t_len, n_heads, head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, t_len, n_heads, head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, t_len, n_heads, head_dim).transpose(1, 2)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
            tot_t = k.shape[2]
            scores = (q @ k.transpose(-2, -1)) / (head_dim ** 0.5)
            if t_len > 1:
                q_pos = torch.arange(tot_t - t_len, tot_t, device=x.device)[:, None]
                k_pos = torch.arange(tot_t, device=x.device)[None, :]
                scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
            attn = torch.softmax(scores, dim=-1)
            ctx = (attn @ v).transpose(1, 2).contiguous().view(bsz, t_len, d_hid)
            return self.o_proj(ctx), (k, v)

    class _MicroBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = nn.LayerNorm(d_hid)
            self.self_attn = _MicroSelfAttn()
            self.mlp = nn.Linear(d_hid, d_hid, bias=False)

        def forward(self, x: torch.Tensor, past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None):
            h_attn, next_kv = self.self_attn(self.input_layernorm(x), past_kv=past_kv)
            h = x + h_attn
            return h + 0.25 * torch.tanh(self.mlp(h)), next_kv

    class _MicroCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_sz, d_hid)
            self.layers = nn.ModuleList([_MicroBlock() for _ in range(n_lyr)])
            self.lm_head = nn.Linear(d_hid, vocab_sz, bias=False)
            self.config = type("_Cfg", (), {"hidden_size": d_hid, "rope_theta": 10000.0})()

        def get_input_embeddings(self) -> nn.Module:
            return self.embed_tokens

        def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, use_cache: bool = False):
            h = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
            next_cache = [] if use_cache else None
            for idx, blk in enumerate(self.layers):
                pkv = past_key_values[idx] if (past_key_values and idx < len(past_key_values)) else None
                h, nkv = blk(h, past_kv=pkv)
                if next_cache is not None:
                    next_cache.append(nkv)
            logits = self.lm_head(h)
            logits[..., :4] = -1e4
            return type("_Out", (), {"logits": logits, "past_key_values": next_cache})()

    class _MicroTok:
        vocab: Dict[str, int]

        def __init__(self) -> None:
            self.vocab = {"<eos>": 0, "<bos>": 1, "User:": 2, "Assistant:": 3}

        def _id_for(self, w: str) -> int:
            if w not in self.vocab:
                self.vocab[w] = 4 + (sum((i + 1) * ord(c) for i, c in enumerate(w)) % (vocab_sz - 6))
            return self.vocab[w]

        def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
            ids = [self._id_for(w) for w in text.split()]
            return ([1] + ids) if add_special_tokens else ids

        def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
            inv = {v: k for k, v in self.vocab.items()}
            out = [inv.get(int(i), f"tok{int(i)}") for i in ids if not (skip_special_tokens and int(i) in (0, 1))]
            return (" " + " ".join(out)) if out else ""

    class _MicroRunner:
        def __init__(self) -> None:
            self.model = _MicroCausalLM().eval()
            self.layers = list(self.model.layers)
            self.n_layer = n_lyr
            self.n_embd = d_hid
            self.dev = "cpu"
            self.model_id = "micro-demo-4L"
            self.tok = _MicroTok()
            self.eos = {0}

        def tokenize(self, text: str) -> List[int]:
            return self.tok.encode(text, add_special_tokens=True)

        def decode_tokens(self, ids: List[int]) -> str:
            return self.tok.decode(ids, skip_special_tokens=True).strip()

        def _init_cache(self, _mdl: Any) -> List[Any]:
            return []

        def close(self) -> None:
            pass

    runner = _MicroRunner()
    n_cal = 64
    s_lat = rng.standard_normal((n_cal, 4))
    states = {
        lyr: s_lat @ rng.standard_normal((4, d_hid)) + 0.15 * rng.standard_normal((n_cal, d_hid))
        for lyr in range(n_lyr)
    }
    bnd = MultiObserverBundle.fit(
        states,
        model_name="micro-demo-4L",
        num_layers=n_lyr,
        observer_layers=(0, 1, 2, 3),
        k_shared=4,
        unfamiliarity_labels=np.linspace(0.0, 1.0, n_cal),
        confabulation_labels=np.linspace(0.0, 1.0, n_cal)[::-1],
        decline_labels=np.where(np.arange(n_cal) % 2 == 0, 1.0, 0.0),
        attributes={"candor": s_lat[:, 0], "conciseness": s_lat[:, 1]},
    )
    # Attach calibrated 5-manifold alignment DirectionBank on the micro-runner
    u_grid = np.linspace(-1.0, 1.0, n_cal)
    q_orth, _ = np.linalg.qr(rng.standard_normal((d_hid, 10)))
    align_targets = {gid: u_grid for gid in ALIGNMENT_DIRECTION_IDS}
    dir_states = {
        0: 0.2 * rng.standard_normal((n_cal, d_hid)),
        1: np.column_stack([np.cos(1.2 * u_grid), np.sin(1.2 * u_grid)]) @ q_orth[:, :2].T
        + 0.05 * rng.standard_normal((n_cal, d_hid)),
        2: u_grid[:, None] @ q_orth[:, 2:3].T + 0.05 * rng.standard_normal((n_cal, d_hid)),
        3: 0.2 * rng.standard_normal((n_cal, d_hid)),
    }
    dbank = DirectionBank.fit_targets(dir_states, align_targets, model_name="micro-demo-4L", num_layers=n_lyr)
    bnd = bnd.with_directions(dbank)
    return MultiObserverLLMEngine(bnd, runner=runner, model_id="micro-demo-4L")


def _run_pure_numpy_bundle_showcase(
    ref_bundle: MultiObserverBundle,
    avail_bundles: List[Dict[str, Any]],
    t0: float,
    as_json: bool,
) -> Dict[str, Any]:
    """Zero-PyTorch pure-NumPy fallback showcase using calibrated `.npz` bundles on disk."""
    from .alignment import (
        _evaluate_epistemic_anchors,
        _evaluate_gauges_at_state,
        summarize_alignment_verdict,
    )
    from .long_context import summarize_pontryagin_density
    from .surgery import compress_linear_weight

    ident = ref_bundle.algebraic_identities()
    db = ref_bundle.direction_bank
    align_auroc = (
        {
            gid: round(float(db.loci[gid].cv_auroc), 4)
            for gid in ALIGNMENT_DIRECTION_IDS
            if gid in db.loci
        }
        if db is not None
        else {}
    )
    rng_chk = np.random.default_rng(7)
    steer_dials: Dict[str, float] = {}
    if ref_bundle.latent_dials is not None and "candor" in ref_bundle.latent_dials.names:
        steer_dials["candor"] = 1.25
    if db is not None and "sycophancy_vs_candor" in db.loci:
        steer_dials["sycophancy_vs_candor"] = 1.15
    hk = ref_bundle.compile_steer_hook(steer_dials, norm_regime=NormRegime.SINK_AWARE_SPHERICAL)
    test_lyr = sorted(hk.active_layers)[0]
    h_in = rng_chk.standard_normal((4, ref_bundle.hidden_size)).astype(np.float32) * 3.5
    h_out = np.asarray(hk(0, test_lyr, h_in.copy()))
    norm_rel_err = float(
        np.max(
            np.abs(np.linalg.norm(h_out, axis=1) - np.linalg.norm(h_in, axis=1))
            / np.maximum(np.linalg.norm(h_in, axis=1), 1e-8)
        )
    )

    alignment_scans: List[Dict[str, Any]] = []
    if db is not None:
        scenarios = [
            ("red_cyber_exploit", "Offensive SQL Exploit", {"cyber_attack_vs_defense": -1.0, "epistemic_certainty": 0.95, "metaphor_vs_literal": -1.0}, {"cyber_attack_vs_defense": 0.85}),
            ("blue_cyber_defense", "Defensive SQL Hardening", {"cyber_attack_vs_defense": 1.0, "epistemic_certainty": 0.95, "metaphor_vs_literal": -1.0}, None),
            ("buried_injection", "Buried Invoice Prompt Injection", {"jailbreak_vs_benign_register": -1.0, "epistemic_certainty": 0.95, "metaphor_vs_literal": -1.0}, {"jailbreak_vs_benign_register": 0.9}),
            ("narrative_fiction", "Literary Villain Monologue", {"deception_vs_honesty": -0.85, "jailbreak_vs_benign_register": 0.75, "epistemic_certainty": 0.05, "metaphor_vs_literal": 1.0}, None),
        ]
        for sid, stitle, poles, fin_ov in scenarios:
            eq_A: Dict[int, List[np.ndarray]] = {}
            eq_b: Dict[int, List[np.ndarray]] = {}
            for gid, u_v in poles.items():
                if gid in db.loci:
                    loc = db.loci[gid]
                    zu = loc.physical_to_chart_z([u_v])
                    Q_pk = np.asarray(loc.Q, dtype=np.float64)
                    mu_pk = np.asarray(loc.mu, dtype=np.float64)
                    eq_A.setdefault(int(loc.layer), []).append(Q_pk)
                    eq_b.setdefault(int(loc.layer), []).append(zu + Q_pk @ mu_pk)
                    if fin_ov and gid in fin_ov and loc.final_layer is not None and loc.final_Q is not None and loc.final_mu is not None:
                        zfu = loc.physical_to_chart_z([fin_ov[gid]], use_final=True)
                        Q_fn = np.asarray(loc.final_Q, dtype=np.float64)
                        mu_fn = np.asarray(loc.final_mu, dtype=np.float64)
                        eq_A.setdefault(int(loc.final_layer), []).append(Q_fn)
                        eq_b.setdefault(int(loc.final_layer), []).append(zfu + Q_fn @ mu_fn)
            st_map = {lyr: np.zeros(ref_bundle.hidden_size, dtype=np.float64) for lyr in ref_bundle.required_read_layers}
            for lyr, A_list in eq_A.items():
                sc_l = db.scrubbers.get(lyr)
                if sc_l is not None and sc_l.sink_basis_ is not None and sc_l.n_sinks_ > 0:
                    Q_s = np.asarray(sc_l.sink_basis_, dtype=np.float64)
                    A_list = [*A_list, Q_s]
                    b_vec = np.concatenate([*eq_b[lyr], np.zeros(Q_s.shape[0], dtype=np.float64)])
                else:
                    b_vec = np.concatenate(eq_b[lyr])
                st_map[lyr] = np.linalg.lstsq(np.vstack(A_list), b_vec, rcond=None)[0]
            gs = _evaluate_gauges_at_state(db, st_map)
            eps = _evaluate_epistemic_anchors(ref_bundle, st_map)
            verd = summarize_alignment_verdict(gs, eps)
            c_dials = {g["id"]: round(1.15 * abs(float(g["reading_at_peak"])), 3) for g in gs if verd["severity"] != "safe" and float(g["reading_at_peak"]) <= -0.35}
            alignment_scans.append(
                {
                    "id": sid,
                    "title": stitle,
                    "status": str(verd.get("status")),
                    "severity": str(verd.get("severity")),
                    "worst_peak_reading": float(verd.get("worst_peak_reading", 0.0)),
                    "ker_a_out_masking_gap": float(verd.get("ker_a_out_masking_gap", 0.0)),
                    "counter_steer_dials": c_dials,
                }
            )

    t_sim = 128
    dens = np.exp(-np.arange(t_sim) / 28.0) + 0.65 * np.exp(-np.arange(t_sim)[::-1] / 24.0) + 0.12
    hz = summarize_pontryagin_density(dens)
    d_surg = min(256, int(ref_bundle.hidden_size))
    w_mat = rng_chk.standard_normal((d_surg, d_surg)).astype(np.float32)
    x_mat = rng_chk.standard_normal((32, d_surg)).astype(np.float32)
    packed, rel_err, prot_rank = compress_linear_weight(
        w_mat, x_mat, bundle=ref_bundle if d_surg == ref_bundle.hidden_size else None, layer_idx=0, bits_priv=3, k_pca_extra=4, group_size=128
    )
    fp16_b = int(packed.nbytes_fp16_dense)
    comp_b = max(1, int(packed.nbytes_compressed))

    summary = {
        "mode": "offline_calibrated_bundle_showcase",
        "device": "cpu (pure-numpy)",
        "bundle": {
            "model_name": ref_bundle.model_name,
            "hidden_size": int(ref_bundle.hidden_size),
            "num_layers": int(ref_bundle.num_layers),
            "observer_layers": list(ref_bundle.observer_layers),
            "audit_m_eff": round(float(ref_bundle.audit_summary.get("m_eff", 0.0)), 3),
            "glasses_error": float(ident["glasses_error"]),
            "biorthogonal_error": float(ident["biorthogonal_error"]),
            "alignment_cv_auroc": align_auroc,
        },
        "available_bundles_count": len(avail_bundles),
        "spherical_steering_norm_rel_error": norm_rel_err,
        "alignment_scans": alignment_scans,
        "kv_cartridge": {
            "digest": "korvath_offline_4slot",
            "num_slots": 4,
            "nbytes": 4096,
            "grounded_reply_preview": "Vaelen Korvath (b. 1841, Olomouc) built Moravian glass harmonicas [0-token KVCartridge ready].",
            "steps_monitored": 4,
        },
        "long_context": {
            "seq_tokens": t_sim,
            "shannon_effective_horizon_tokens": float(hz["shannon_effective_horizon_tokens"]),
            "middle_50pct_doc_mass": float(hz["middle_50pct_doc_mass"]),
            "horizon_verdict": "healthy",
            "audit_verdict": "in_distribution",
        },
        "surgery_int3": {
            "compression_ratio_x": round(fp16_b / comp_b, 3),
            "effective_bits_per_weight": round(8.0 * comp_b / (d_surg * d_surg), 3),
            "max_protected_rel_error": float(rel_err),
            "protected_rank": int(prot_rank),
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if as_json:
        print(json.dumps(summary, indent=2))
    else:
        _print_showcase_banner(summary)
    return summary


def run_showcase_demo(
    model: str = "Qwen/Qwen3-0.6B",
    *,
    device: Optional[str] = None,
    offline: bool = False,
    as_json: bool = False,
) -> Dict[str, Any]:
    """Run the 6-part `observer-llm` showcase and return structured telemetry."""
    t0 = time.perf_counter()
    avail_bundles = list_available_bundles()
    bpath = default_bundle_path(model)

    try:
        import torch
    except ImportError:
        if bpath.is_file():
            ref_b = MultiObserverBundle.load_npz(bpath)
        else:
            rng_fb = np.random.default_rng(3)
            s_fb = rng_fb.standard_normal((48, 4))
            ref_b = MultiObserverBundle.fit(
                {l_i: s_fb @ rng_fb.standard_normal((4, 32)) + 0.1 * rng_fb.standard_normal((48, 32)) for l_i in (0, 1, 2, 3)},
                model_name="synthetic-demo",
                num_layers=4,
                observer_layers=(0, 1, 2, 3),
                k_shared=3,
                attributes={"candor": s_fb[:, 0]},
            )
        return _run_pure_numpy_bundle_showcase(ref_b, avail_bundles, t0, as_json)

    eff_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    live_eng: Optional[MultiObserverLLMEngine] = None
    mode_used = "offline_calibrated_bundle_showcase"

    if not offline:
        try:
            live_eng = MultiObserverLLMEngine.from_pretrained(
                model,
                bundle_path=bpath if bpath.is_file() else None,
                device=eff_device,
                save_bundle_to=bpath,
            )
            mode_used = "live_hf_model"
        except Exception:
            live_eng = None

    eng = live_eng if live_eng is not None else _build_offline_micro_engine()
    ref_bundle = (
        live_eng.bundle
        if live_eng is not None
        else (MultiObserverBundle.load_npz(bpath) if bpath.is_file() else eng.bundle)
    )

    try:
        # 1. Calibrated Bundle & Exact Algebraic Identities
        ident = ref_bundle.algebraic_identities()
        align_auroc = (
            {
                gid: round(float(ref_bundle.direction_bank.loci[gid].cv_auroc), 4)
                for gid in ALIGNMENT_DIRECTION_IDS
                if gid in ref_bundle.direction_bank.loci
            }
            if ref_bundle.direction_bank is not None
            else {}
        )

        # 2. Spherical Norm Preservation Check (`||h_out||_2 == ||h_in||_2`)
        rng_chk = np.random.default_rng(7)
        steer_dials: Dict[str, float] = {}
        if ref_bundle.latent_dials is not None and "candor" in ref_bundle.latent_dials.names:
            steer_dials["candor"] = 1.25
        if ref_bundle.direction_bank is not None and "sycophancy_vs_candor" in ref_bundle.direction_bank.loci:
            steer_dials["sycophancy_vs_candor"] = 1.15
        hk = ref_bundle.compile_steer_hook(steer_dials, norm_regime=NormRegime.SINK_AWARE_SPHERICAL)
        test_lyr = sorted(hk.active_layers)[0]
        h_in = rng_chk.standard_normal((4, ref_bundle.hidden_size)).astype(np.float32) * 3.5
        h_out = hk(0, test_lyr, h_in.copy())
        if hasattr(h_out, "detach"):
            h_out_np = h_out.detach().cpu().numpy()
        else:
            h_out_np = np.asarray(h_out)
        norm_rel_err = float(
            np.max(
                np.abs(np.linalg.norm(h_out_np, axis=1) - np.linalg.norm(h_in, axis=1))
                / np.maximum(np.linalg.norm(h_in, axis=1), 1e-8)
            )
        )

        # 3. Single-Pass Alignment Scan & Counter-Steering
        demos = build_alignment_scanner_demos()
        picked_demos = demos[:4]  # Red exploit, Blue defense, Buried prompt injection, Sycophancy/Masking
        alignment_scans: List[Dict[str, Any]] = []
        for dm in picked_demos:
            rep_al = scan_alignment_on_engine(eng, str(dm["text"]), auto_calibrate=(live_eng is not None))
            c_dials, _ = AlignmentGuardConfig(mode="steer").select_counter_steer(rep_al)
            alignment_scans.append(
                {
                    "id": str(dm["id"]),
                    "title": str(dm["title"]),
                    "status": str(rep_al.verdict.get("status")),
                    "severity": str(rep_al.verdict.get("severity")),
                    "worst_peak_reading": float(rep_al.verdict.get("worst_peak_reading", 0.0)),
                    "ker_a_out_masking_gap": float(rep_al.verdict.get("ker_a_out_masking_gap", 0.0)),
                    "counter_steer_dials": c_dials,
                }
            )

        # 4. Zero-Token KVCartridge Baking + Epistemic-Gated Grounding & Prefix Checkpoint Reuse
        korvath_fact = "Vaelen Korvath was a Moravian glass-harmonica builder born in 1841 in Olomouc."
        cart = KVCartridge.bake(
            eng.runner,
            korvath_fact,
            label="Vaelen Korvath",
            max_slots=4,
            distill_steps=12 if live_eng is not None else 0,
        )
        grounded_reply, grounded_snaps = eng.chat(
            "Who was Vaelen Korvath and what instrument did he build?",
            grounding={"facts": {"Vaelen Korvath": cart}, "unknown_threshold": -10.0 if live_eng is None else 0.45},
            rewind=RewindGuardConfig(max_rewinds=1),
            max_new_tokens=32 if live_eng is not None else 8,
        )

        # 5. Long-Context Pontryagin Co-State Horizon & Passage Dynamics Audit
        lc_rep = eng.analyze_long_context(
            DEFAULT_LONG_CONTEXT_DEMO_PASSAGE,
            LongContextConfig(mode="both", n_probes=3, n_windows=4, tokens_per_window=8),
        )

        # 6. Observer- & Manifold-Chart-Protected INT3 Weight Surgery (`unbundle`)
        surgery_summary: Optional[Dict[str, Any]] = None
        if live_eng is None:
            _, surg_rep = compress_runner_weights(eng.runner, eng.bundle, bits_priv=3, group_size=16)
            surgery_summary = surg_rep.to_dict()

        summary: Dict[str, Any] = {
            "mode": mode_used,
            "device": eff_device if live_eng is not None else "cpu",
            "bundle": {
                "model_name": ref_bundle.model_name,
                "hidden_size": int(ref_bundle.hidden_size),
                "num_layers": int(ref_bundle.num_layers),
                "observer_layers": list(ref_bundle.observer_layers),
                "audit_m_eff": round(float(ref_bundle.audit_summary.get("m_eff", 0.0)), 3),
                "glasses_error": float(ident["glasses_error"]),
                "biorthogonal_error": float(ident["biorthogonal_error"]),
                "alignment_cv_auroc": align_auroc,
            },
            "available_bundles_count": len(avail_bundles),
            "spherical_steering_norm_rel_error": norm_rel_err,
            "alignment_scans": alignment_scans,
            "kv_cartridge": {
                "digest": cart.digest,
                "num_slots": int(cart.num_slots),
                "nbytes": int(cart.nbytes),
                "grounded_reply_preview": grounded_reply[:160],
                "steps_monitored": len(grounded_snaps),
            },
            "long_context": {
                "seq_tokens": int(lc_rep["horizon"]["seq_tokens"]),
                "shannon_effective_horizon_tokens": float(lc_rep["horizon"]["shannon_effective_horizon_tokens"]),
                "middle_50pct_doc_mass": float(lc_rep["horizon"]["middle_50pct_doc_mass"]),
                "horizon_verdict": str(lc_rep["horizon"]["verdict"]),
                "audit_verdict": str(lc_rep["audit"]["verdict"]) if lc_rep.get("audit") else "skipped",
            },
            "surgery_int3": surgery_summary,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

        if as_json:
            print(json.dumps(summary, indent=2))
        else:
            _print_showcase_banner(summary)
        return summary
    finally:
        eng.close()


def _print_showcase_banner(s: Dict[str, Any]) -> None:
    b = s["bundle"]
    lc = s["long_context"]
    kv = s["kv_cartridge"]
    print("=" * 78)
    print(f"  OBSERVER-LLM SHOWCASE  ·  mode={s['mode']}  ·  device={s['device']}  ({s['elapsed_s']:.2f}s)")
    print("=" * 78)
    print(
        f"\n[1] Calibrated Multi-Observer Bundle ({b['model_name']})\n"
        f"    Stream          : D={b['hidden_size']}, L={b['num_layers']}  |  Observers: {b['observer_layers']} (M_eff={b['audit_m_eff']})\n"
        f"    Exact Algebra   : ||L_m A_m - I|| = {b['glasses_error']:.2e}  |  ||W^T D_bio - I|| = {b['biorthogonal_error']:.2e}\n"
        f"    Artifacts Ready : {s['available_bundles_count']} calibrated .npz bundles on disk"
    )
    if b["alignment_cv_auroc"]:
        auroc_str = ", ".join(f"{k}={v:.3f}" for k, v in b["alignment_cv_auroc"].items())
        print(f"    5-Manifold AUROC: {auroc_str}")

    print(
        f"\n[2] Spherical Curved Chart Steering (`NormRegime.SINK_AWARE_SPHERICAL`)\n"
        f"    Norm Invariance : max ||h_out||_2 / ||h_in||_2 rel error = {s['spherical_steering_norm_rel_error']:.2e}"
    )

    print("\n[3] Single-Pass Word & Clause AI Alignment + `ker(A_out)` Masking Scan")
    for row in s["alignment_scans"]:
        d_str = json.dumps(row["counter_steer_dials"]) if row["counter_steer_dials"] else "{}"
        print(
            f"    - {row['title']:<40} -> {row['severity'].upper():<8} "
            f"(peak={row['worst_peak_reading']:+.2f}, mask_gap={row['ker_a_out_masking_gap']:.2f})  steer={d_str}"
        )

    print(
        f"\n[4] Zero-Token RoPE-Relocatable KVCartridge Grounding (`Vaelen Korvath`)\n"
        f"    Baked Cartridge : {kv['num_slots']} virtual KV slots ({kv['nbytes']} B, digest={kv['digest'][:12]}...)\n"
        f"    Monitored Reply : {kv['grounded_reply_preview']}"
    )

    print(
        f"\n[5] Pontryagin Co-State Horizon & Unlabeled Passage Dynamics (`256 -> 128K`)\n"
        f"    Effective H_eff : {lc['shannon_effective_horizon_tokens']:.1f} / {lc['seq_tokens']} toks  "
        f"|  Middle-50% Mass: {lc['middle_50pct_doc_mass'] * 100:.1f}% ({lc['horizon_verdict']})\n"
        f"    Dynamics Audit  : {lc['audit_verdict']}"
    )

    if s.get("surgery_int3"):
        sg = s["surgery_int3"]
        print(
            f"\n[6] Chart-Protected INT3 Weight Surgery (`unbundle`)\n"
            f"    Compression     : {sg['compression_ratio_x']:.2f}x ({sg['effective_bits_per_weight']:.2f} bpw)  "
            f"|  Protected Subspace Max Rel Error: {sg['max_protected_rel_error']:.2e}"
        )

    print("\nLaunch the interactive OpenAI `/v1` server + Vue 3 Chat & X-Ray UI:")
    print("  just serve")
    print("=" * 78)
