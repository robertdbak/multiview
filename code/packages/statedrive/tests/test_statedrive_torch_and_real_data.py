"""PyTorch hook adapter, sibling `packages/` (`multiobserver`, `unbundle`)
seams, and real neural capture verification for `statedrive`."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for sib in ("multiobserver", "unbundle"):
    sib_dir = Path(__file__).resolve().parents[2] / sib
    if sib_dir.is_dir() and str(sib_dir) not in sys.path:
        sys.path.insert(0, str(sib_dir))

import statedrive as sd


def test_torch_steer_plug_capture_and_live_decode_steering():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class _ToyBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.lin = nn.Linear(dim, dim, bias=False)
            with torch.no_grad():
                self.lin.weight.copy_(torch.eye(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class _ToyLM(nn.Module):
        def __init__(self, dim: int = 12, n_layers: int = 4):
            super().__init__()
            self.layers = nn.ModuleList([_ToyBlock(dim) for _ in range(n_layers)])

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            for blk in self.layers:
                h = blk(h)
            return h

    model = _ToyLM(dim=12, n_layers=4).eval()
    plug = sd.TorchSteerPlug(model)
    assert plug.n_layers == 4

    x_prefill = torch.randn(1, 5, 12)
    with plug.capture([1, 3]) as buf:
        _ = model(x_prefill)
    merged = buf.merged(drop_first_token=True)
    assert merged[1].shape == (4, 12)

    axis_vec = np.zeros(12)
    axis_vec[0] = 2.0
    plan = sd.SteerPlan(
        axes=[sd.AxisSpec(vector=axis_vec, strength=1.5, layers=[1, 2])],
        norm_regime=sd.NormRegime.RADIAL_AMPLITUDE,
    )
    hook = sd.compile_steer_plan(plan, default_layers=[1, 2])

    # Prefill (`seq_len == 5 > 1`) is untouched by default (`steer_prefill=False`), while 1-token decode steps steer!
    model_bf16 = _ToyLM(dim=12, n_layers=4).to(torch.bfloat16).eval()
    plug_bf16 = sd.TorchSteerPlug(model_bf16)
    with plug_bf16.steer(hook, steer_prefill=False):
        x_pf_bf16 = x_prefill.to(torch.bfloat16)
        out_pf = model_bf16(x_pf_bf16)
        assert torch.allclose(out_pf, x_pf_bf16)
        x_step = torch.zeros(1, 1, 12, dtype=torch.bfloat16)
        out_step = model_bf16(x_step)
        assert out_step.dtype == torch.bfloat16
        assert abs(float(out_step[0, 0, 0].item()) - 6.0) < 0.05


def test_harmonic_cuda_and_unbundle_package_integrations(tmp_path):
    """Verify `statedrive` integrates natively with `multiobserver` (harmonic + CUDA) and `unbundle`."""
    pytest.importorskip("unbundle")

    rng = np.random.default_rng(17)
    n = 220
    S = rng.normal(0.0, 1.0, size=(n, 3))
    # Nonlinear curved target witness m3 (`cos/sin` curvature on top of linear backbone)
    views_np = {
        "m1": S @ rng.normal(size=(3, 64)) + rng.normal(0.0, 0.15, size=(n, 64)),
        "m2": S @ rng.normal(size=(3, 72)) + rng.normal(0.0, 0.15, size=(n, 72)),
        "m3": (S + 0.45 * np.cos(1.3 * S)) @ rng.normal(size=(3, 60)) + rng.normal(0.0, 0.15, size=(n, 60)),
    }

    # 1. `StateBus.fit(..., harmonic=True)` via `multiobserver`
    bus_h = sd.StateBus.fit(views_np, k_bus=3, harmonic=True)
    moved_h = bus_h.move_state("m1", "m3", views_np["m1"][:25], protect_content=False)
    assert moved_h.shape == (25, 60)
    assert sd.r2_score(moved_h, views_np["m3"][:25]) > 0.78

    reloaded_h = sd.StateBus.load_npz(bus_h.save_npz(tmp_path / "bus_harmonic.npz"))
    assert np.allclose(
        reloaded_h.move_state("m1", "m3", views_np["m1"][:5], protect_content=False),
        moved_h[:5],
        atol=1e-5,
    )

    # 2. `StateBus.fit(..., cuda=True)` via `multiobserver` CUDA backend (when CUDA is available)
    try:
        import torch
        import multiobserver as _mo  # noqa: F401

        has_cuda = bool(torch.cuda.is_available())
    except ImportError:
        has_cuda = False

    if has_cuda:
        bus_gpu = sd.StateBus.fit(views_np, k_bus=3, cuda=True)
        moved_gpu = bus_gpu.move_state("m1", "m2", views_np["m1"][:20], protect_content=False)
        assert sd.r2_score(moved_gpu, views_np["m2"][:20]) > 0.85

    # 3. `unbundle` seam (`sd.compress_weight_with_unbundle`):
    #    Quantize a `(192, 256)` projection matrix to 3-bit (`INT3`, >3x smaller) while protecting
    #    a `StateBus` model port + `DialBank` direction in FP16 -> ~1.0000 cosine preservation!
    d_out, d_in = 192, 256
    views_256 = {
        "llm": S @ rng.normal(size=(3, d_in)) + rng.normal(0.0, 0.2, size=(n, d_in)),
        "peer_a": S @ rng.normal(size=(3, 64)) + rng.normal(0.0, 0.2, size=(n, 64)),
        "peer_b": S @ rng.normal(size=(3, 64)) + rng.normal(0.0, 0.2, size=(n, 64)),
    }
    bus_256 = sd.StateBus.fit(views_256, k_bus=3)
    dials_256 = sd.DialBank.fit(views_256["llm"], {"warmth": S[:, 0], "tension": S[:, 1]})

    W_dense = rng.normal(0.0, 0.25, size=(d_out, d_in)).astype(np.float32)
    packed = sd.compress_weight_with_unbundle(
        W_dense,
        views_256["llm"],
        bus=bus_256,
        model_name="llm",
        dial_bank=dials_256,
        bits_priv=3,
        k_pca_extra=4,
        group_size=64,
    )
    assert packed.compression_ratio_x > 3.0
    W_hat = packed.materialize().astype(np.float64)

    warmth_dir = dials_256.direction("warmth", mode="biorthogonal", unit="sd")
    y_true = W_dense.astype(np.float64) @ warmth_dir
    y_hat = W_hat @ warmth_dir
    cos_protected = float((y_true @ y_hat) / (np.linalg.norm(y_true) * np.linalg.norm(y_hat)))
    assert cos_protected > 0.9999


_CAP_ENV = os.environ.get("STATEDRIVE_CAPTURE_DIR", "").strip()
CAP_DIR = Path(_CAP_ENV) if _CAP_ENV else None


@pytest.mark.skipif(
    CAP_DIR is None
    or not (CAP_DIR / "clean_text_llm" / "LFM3-1.7B_stance_bank_commercial.npz").is_file()
    or not (CAP_DIR / "cleangrid_pocket" / "stance_bank_commercial.npz").is_file()
    or not (CAP_DIR / "cleangrid_qwen_all" / "stance_bank_commercial.npz").is_file(),
    reason="Set STATEDRIVE_CAPTURE_DIR to run cached multi-model LLM & Speech stance bank tests.",
)
def test_real_captured_llm_and_speech_banks_and_omni_prosody():
    """Verify `statedrive` on real cached neural activations (`SmolLM`, `Qwen2.5`, `LFM3`, `MiniCPM`,
    `Pocket-TTS`, `Qwen3-TTS`, and 18,218 aligned `LibriTTS-R` spoken-vs-written words)."""
    lfm = sd.StanceBank.load_npz(CAP_DIR / "clean_text_llm" / "LFM3-1.7B_stance_bank_commercial.npz", deconfound_common=False)
    qwen_llm = sd.StanceBank.load_npz(CAP_DIR / "clean_text_llm" / "Qwen2.5-0.5B_stance_bank_commercial.npz", deconfound_common=False)
    minicpm = sd.StanceBank.load_npz(CAP_DIR / "clean_text_llm" / "MiniCPM-2B_stance_bank_commercial.npz", deconfound_common=False)

    pocket = sd.StanceBank.load_npz(CAP_DIR / "cleangrid_pocket" / "stance_bank_commercial.npz", deconfound_common=False)
    qwen_tts = sd.StanceBank.load_npz(CAP_DIR / "cleangrid_qwen_all" / "stance_bank_commercial.npz", deconfound_common=False)

    # 1. Within Text LLMs: universal 20-emotion geometry (> 0.90 agreement across unrelated architectures!)
    assert sd.rdm_agreement(lfm, qwen_llm)["pearson_r"] > 0.90
    assert sd.rdm_agreement(qwen_llm, minicpm)["pearson_r"] > 0.93

    # 2. Within Speech TTS: > 0.98 RDM agreement + high Leave-One-Out unseen emotion transfer via ProcrustesBridge!
    assert sd.rdm_agreement(pocket, qwen_tts)["pearson_r"] > 0.98
    loo_tts = sd.ProcrustesBridge.leave_one_out_eval(pocket, qwen_tts, rank=5, deconfound_common=True)
    assert loo_tts["mean_loo_cosine"] > 0.80

    # 3. Raw Speech <-> Text LLM RDM is low (~0.10-0.13) because raw speech stances are dominated by acoustic effort;
    #    common-mode deconfounding cleanly zeroes out the +0.28 positive acting bias in speech!
    raw_cross = sd.rdm_agreement(pocket, lfm)["pearson_r"]
    assert raw_cross < 0.25
    assert pocket.mean_off_diagonal_cosine > 0.20
    pocket_clean = pocket.without_common_axis()
    assert abs(pocket_clean.mean_off_diagonal_cosine) < 0.08

    # 4. CrossModalStanceBridge maps an excited LFM3-1.7B text state into Qwen3-TTS excited speech direction!
    bridge = sd.CrossModalStanceBridge.fit(lfm, qwen_tts)
    lfm_excited_state = lfm.neutral_mean + lfm.without_common_axis().direction("excited", normalized=False)
    mapped = bridge.map_clause(lfm_excited_state)
    assert mapped["dominant_emotion"] == "excited"
    assert mapped["pace_shift"] < 0.0  # faster pace for excited!

    # 5. Real LibriTTS-R spoken-vs-written words (`omni_prosody/libri_omni_aligned.npz`):
    #    Silent text representations know syntactic pause bar lines, NOT spoken F0 pitch excursion!
    omni_p = CAP_DIR / "omni_prosody" / "libri_omni_aligned.npz"
    if omni_p.is_file():
        z = np.load(omni_p)
        H_txt = z["word_txt_L12"][:3000].astype(np.float64)
        H_aud = z["word_aud_enc"][:3000].astype(np.float64)
        pros = z["word_prosody_phys"][:3000].astype(np.float64)
        f0_melody = pros[:, [0, 1, 2]]
        sent_ids = z["word_sent_id"][:3000]

        tr, te = sd.split_groups(sent_ids, test_frac=0.2, seed=0)
        enactor = sd.SpeechPatternEnactor.fit(H_txt, f0_melody, train_mask=tr, reg_rel="gcv")
        W_aud, mx_a, my_a = sd.ridge_regression(H_aud[tr], f0_melody[tr], reg_rel="gcv")
        r2_f0_aud = sd.r2_score(my_a[None, :] + (H_aud[te] - mx_a[None, :]) @ W_aud, f0_melody[te])

        assert 0.02 < enactor.deterministic_r2 < 0.18
        assert r2_f0_aud > 0.30
        assert r2_f0_aud > 2.5 * enactor.deterministic_r2
        mse_f0 = enactor.predict_mse(H_txt[te])
        enacted_f0 = enactor.enact(H_txt[te], seed=0, commitment=1.0)
        true_sd = np.std(f0_melody[te], axis=0)
        assert float(np.mean(np.std(mse_f0, axis=0) / true_sd)) < 0.60
        assert 0.85 <= float(np.mean(np.std(enacted_f0, axis=0) / true_sd)) <= 1.15



_APP_CACHE_ENV = os.environ.get("STATEDRIVE_APP_CACHE", "").strip()
APP_CACHE_DIR = Path(_APP_CACHE_ENV) if _APP_CACHE_ENV else None


def test_automatic_layer_selection_and_ortho_mixing():
    """Verify automatic TTS layer selection, VJP pullback `fit_jacobian_weights`, and `suggest_ortho_mode`."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    # 1. `select_tts_layers` drops phoneme encoder blocks (length 12 != 45 acoustic frames) and scores mid-blocks
    rng = np.random.default_rng(23)
    d = 24
    sig_dir = np.zeros(d)
    sig_dir[0] = 1.0
    trajs = {}
    stats = {}
    for l in range(6):
        seq_len = 12 if l in (0, 1) else 45
        gain = {0: 0.05, 1: 0.05, 2: 0.10, 3: 1.40, 4: 1.25, 5: 1.60}[l]
        seqs = []
        for _ in range(4):
            lat = rng.normal(0.0, 1.0, size=(seq_len, 1))
            seqs.append(gain * lat @ sig_dir[None, :] + rng.normal(0.0, 0.20, size=(seq_len, d)))
        trajs[l] = seqs
        stats[l] = sd.stats_from_direction(sig_dir * gain, np.zeros(d))

    steer_ls, read_l, end_ls, sheet_rl, diag = sd.select_tts_layers(6, trajs=trajs, stats=stats, settle=4)
    assert diag["excluded_encoder_layers"] == [0, 1]
    assert read_l == 5
    assert steer_ls == [3, 4]
    assert sheet_rl == 3
    assert 5 in end_ls

    # 2. `fit_jacobian_weights` via exact VJP pullback sensitivity on a multi-layer PyTorch Transformer
    class _LayerBlock(nn.Module):
        def __init__(self, dim: int, zero_read_subspace: bool = False):
            super().__init__()
            self.zero_read_subspace = zero_read_subspace

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            if self.zero_read_subspace:
                # Overwrite read dims [0:4] with zeros so upstream nudges at layers 0..1 cannot reach read_layer!
                mask = torch.ones(h.shape[-1], device=h.device, dtype=h.dtype)
                mask[:4] = 0.0
                return h * mask
            return h * 1.15

    class _MiniTransformer(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            # Block 2 wipes incoming dims [0:4], so output nudges at layers 0 and 1 have 0 sensitivity on
            # read_dir=[1,1,1,1,0...], whereas output nudges at layers 2 and 3 propagate cleanly into read_layer 4!
            self.layers = nn.ModuleList([
                _LayerBlock(dim, False),
                _LayerBlock(dim, False),
                _LayerBlock(dim, True),
                _LayerBlock(dim, False),
                _LayerBlock(dim, False),
            ])

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            h = self.emb(input_ids)
            for blk in self.layers:
                h = blk(h)
            return h

    class _TinyTok:
        chat_template = None

        def encode(self, txt: str, add_special_tokens: bool = True):
            vals = [(ord(c) % 28) + 2 for c in txt[:16]]
            return ([1] + vals) if add_special_tokens else vals

    mdl = _MiniTransformer().eval()
    tok = _TinyTok()
    pairs = [("hello world", "this is a calm reply"), ("good morning", "another steady sentence here")]
    read_dir = np.zeros(16, dtype=np.float32)
    read_dir[:4] = 1.0
    rel_w = sd.fit_jacobian_weights(
        mdl,
        pairs,
        candidate_layers=[0, 1, 2, 3],
        read_layer=4,
        read_dir=read_dir,
        tokenizer=tok,
        top_k=2,
        mode="relative",
    )
    assert set(rel_w.keys()) == {2, 3}
    assert abs(np.mean(list(rel_w.values())) - 1.0) < 1e-5

    # 3. `suggest_ortho_mode` & `compile_steer_plan(ortho_mode='auto')`
    v_a = np.array([1.0, 0.0, 0.0, 0.0])
    v_b_overlap = np.array([0.45, np.sqrt(1.0 - 0.45 ** 2), 0.0, 0.0])  # |cos| = 0.45 -> symmetric Löwdin
    v_b_allied = np.array([0.85, np.sqrt(1.0 - 0.85 ** 2), 0.0, 0.0])   # |cos| = 0.85 >= 0.70 -> none (reinforce)

    plan_sym = sd.SteerPlan(axes=[sd.AxisSpec(name="a", vector=v_a), sd.AxisSpec(name="b", vector=v_b_overlap)], ortho_mode="auto")
    hook_sym = sd.compile_steer_plan(plan_sym)
    assert hook_sym.ortho_suggestion is not None
    assert hook_sym.ortho_suggestion.mode == "symmetric"

    plan_seq = sd.SteerPlan(
        axes=[sd.AxisSpec(name="a", vector=v_a, priority=2), sd.AxisSpec(name="b", vector=v_b_overlap, priority=0)],
        ortho_mode="auto",
    )
    assert sd.suggest_ortho_mode(plan_seq).mode == "sequential"

    plan_allied = sd.SteerPlan(axes=[sd.AxisSpec(name="a", vector=v_a), sd.AxisSpec(name="b", vector=v_b_allied)], ortho_mode="auto")
    assert sd.suggest_ortho_mode(plan_allied).mode == "none"


@pytest.mark.skipif(
    APP_CACHE_DIR is None
    or not (APP_CACHE_DIR / "canonical_speech_core_drama3.pt").is_file()
    or not (APP_CACHE_DIR / "pockettts-camera-v1.pt").is_file()
    or not (APP_CACHE_DIR / "canonical_image_core.pt").is_file()
    or not (APP_CACHE_DIR / "sana-0.6b-512-camera-v1.pt").is_file(),
    reason="Set STATEDRIVE_APP_CACHE to run pre-calibrated SharedCore & ModelLayerViews checkpoint tests.",
)
def test_curved_manifold_cores_views_chart_plan_and_sheets():
    """Verify `SharedCore`, `FactorisedCore`, `ModelLayerViews`, `compile_chart_plan`, `ManifoldSheet`, and `ImagePerceiver`."""
    import pickle
    import torch

    assert sd.ModelCamera is sd.ModelLayerViews
    assert sd.fit_model_camera is sd.fit_model_layer_views

    # 1. Speech `SharedCore` + `ModelLayerViews` + `TTSProfile` + `compile_chart_plan`
    prof = sd.TTSProfile.load(APP_CACHE_DIR / "pockettts-profile.json")
    sp_core = sd.SharedCore.load(APP_CACHE_DIR / "canonical_speech_core_drama3.pt", device="cpu")
    pock_cam = sd.ModelLayerViews.load(APP_CACHE_DIR / "pockettts-camera-v1.pt", device="cpu", profile=prof)
    assert sp_core.d_latent == 32 and sp_core.k_ambient == 96
    assert sp_core.content_basis.shape == (12, 96)
    assert "excited" in sp_core.directions and "pitch" in sp_core.directions
    assert pock_cam.steer_layers == [3, 4] and pock_cam.read_layer == 5
    assert pock_cam.feedback_regime == sd.FeedbackRegime.CLOSED_LOOP
    assert pock_cam.norm_regime == sd.NormRegime.SPHERICAL
    assert abs(pock_cam.strength_scale - 3.4) < 1e-3

    vm = pickle.loads((APP_CACHE_DIR / "pockettts-alba-drymean-v1.pkl").read_bytes())
    c_plan = sd.ChartPlan(
        axes=[
            sd.ChartAxis(direction="excited", strength=1.0),
            sd.ChartAxis(direction="pitch", strength=0.4),
        ],
        protect_content=True,
        ortho_mode="auto",
        ortho_metric="pullback",
        baseline=vm,
        read=["excited", "pitch"],
    )
    hook = sd.compile_chart_plan(sp_core, pock_cam, c_plan, device="cpu")
    assert set(hook.active_layers) >= {3, 4, 5}

    row3 = torch.as_tensor(vm[3][None, :], dtype=torch.float32)
    row4 = torch.as_tensor(vm[4][None, :], dtype=torch.float32)
    out3 = hook(0, 3, row3)
    out4 = hook(0, 4, row4)
    # Spherical norm preservation + substantial displacement across BOTH layers 3 and 4
    assert torch.allclose(out3.norm(dim=-1), row3.norm(dim=-1), rtol=1e-4)
    assert torch.allclose(out4.norm(dim=-1), row4.norm(dim=-1), rtol=1e-4)
    assert float((out3 - row3).norm().item()) > 0.5
    assert float((out4 - row4).norm().item()) > 0.5

    # 2. Image `FactorisedCore` + `BiorthogonalDialBank` + `sana-0.6b-512` `ModelLayerViews` + `ImagePerceiver`
    im_core = sd.SharedCore.load(APP_CACHE_DIR / "canonical_image_core.pt", device="cpu")
    sana_cam = sd.ModelLayerViews.load(APP_CACHE_DIR / "sana-0.6b-512-camera-v1.pt", device="cpu")
    assert isinstance(im_core, sd.FactorisedCore)
    assert im_core.dials is not None and "warmth" in im_core.dials.names
    assert sana_cam.steer_layers == [9, 14]

    im_plan = sd.ChartPlan(
        axes=[
            sd.ChartAxis(direction="warmth", strength=1.2),
            sd.ChartAxis(direction="sunset", strength=0.8),
        ],
        protect_content=True,
        ortho_mode="auto",
        ortho_metric="pullback",
    )
    im_hook = sd.compile_chart_plan(im_core, sana_cam, im_plan, device="cpu")
    patches9 = torch.as_tensor(np.repeat(sana_cam.mu_layers[9][None, :], 256, axis=0), dtype=torch.float32)
    steered9 = im_hook(0, 9, patches9)
    assert float((steered9 - patches9).norm().item()) > 1.0

    perc_p = APP_CACHE_DIR / "image_ref_perceiver.pt"
    if perc_p.is_file():
        perceiver = sd.ImagePerceiver.load(perc_p, device="cpu")
        dummy_rgb = np.zeros((512, 512, 3), dtype=np.uint8)
        dummy_rgb[:, :, 0] = 210
        dummy_rgb[:, :, 1] = 140
        dummy_rgb[:, :, 2] = 60
        res = perceiver.perceive(dummy_rgb, core=im_core)
        assert res.u_mean.shape == (24,)
        assert "warmth" in res.dials

    # 3. Regression check: `SharedCore` / `FactorisedCore` on CUDA must accept CPU tensors & NumPy arrays seamlessly
    if torch.cuda.is_available():
        sp_cuda = sp_core.to("cuda")
        cpu_u = torch.zeros((1, sp_cuda.d_latent), dtype=torch.float32)  # CPU tensor!
        out_imm = sp_cuda.immerse(cpu_u)
        out_jac = sp_cuda.jacobian(np.zeros((1, sp_cuda.d_latent), dtype=np.float32))
        assert out_imm.is_cuda and out_imm.shape == (1, sp_cuda.k_ambient)
        assert out_jac.is_cuda and out_jac.shape == (1, sp_cuda.k_ambient, sp_cuda.d_latent)
        im_cuda = im_core.to("cuda")
        out_sh = im_cuda.shared_state(torch.zeros((2, im_cuda.content_dim)), torch.zeros((2, im_cuda.d_latent)))
        assert out_sh.is_cuda and out_sh.shape == (2, im_cuda.k_ambient)

    # 5. `load_pickle_compat` loads real `.pkl` caches (`SubspaceOT`, `TrustRegion`, `LayerStats`, `PromptGate`, `ClusterGuard`)
    pkl_files = sorted(APP_CACHE_DIR.glob("*.pkl"))
    if pkl_files:
        for pkl_p in pkl_files[:20]:
            obj = sd.load_pickle_compat(pkl_p)
            assert obj is not None
            if isinstance(obj, dict) and "scale" in obj:
                first_st = next(iter(obj["scale"].values()))
                assert isinstance(first_st, sd.LayerStats)
                assert isinstance(first_st.ot, sd.SubspaceOT)
                assert first_st.ot.A_map.ndim == 2

    # 6. Real Sana-0.6B per-layer `.pkl` stats -> `select_image_layers` + `ModelLayerViews(..., profile=ImageProfile)`
    sana_night_pkl = APP_CACHE_DIR / "sana-0.6b-512-night-preset-v1.pkl"
    if sana_night_pkl.is_file():
        night_obj = sd.load_pickle_compat(sana_night_pkl)
        sana_prof = sd.select_image_layers(28, stats=night_obj["scale"], goal="look_keep_shapes", max_steer_layers=2)
        assert sana_prof.steer_layers == [22, 26]
        assert sana_prof.diagnostics["requires_native_late_directions"] is True
        # Loading `sana-0.6b-512-camera-v1.pt` with `profile=sana_prof` shifts views to late block `[26]` + late step ramp!
        sana_late_cam = sd.ModelLayerViews.load(APP_CACHE_DIR / "sana-0.6b-512-camera-v1.pt", device="cpu", profile=sana_prof)
        assert sana_late_cam.steer_layers == [26]
        assert abs(sana_late_cam.start_frac - 0.55) < 1e-6

        late_plan = sd.ChartPlan(
            axes=[sd.ChartAxis(direction="night", strength=1.2)],
            protect_content=True,
            total_steps=14,
            floor=False,
        )
        late_hook = sd.compile_chart_plan(im_core, sana_late_cam, late_plan, device="cpu")
        patches26 = torch.as_tensor(np.repeat(sana_late_cam.mu_layers[26][None, :], 256, axis=0), dtype=torch.float32)
        # Unsteered at step 0 (shapes crystallizing), active at step 12 (late appearance readout)!
        assert torch.allclose(late_hook(0, 26, patches26), patches26)
        assert float((late_hook(12, 26, patches26) - patches26).norm().item()) > 1.0


def test_fit_model_layer_views_image_late_layers(tmp_path):
    """Verify `sd.fit_model_layer_views` fits multi-layer `ModelLayerViews` natively in `statedrive` and selects final readout layers for image models."""
    rng = np.random.default_rng(19)
    core = sd.SharedCore(d_latent=6, k_ambient=12, modality="image", delivery_mode="linear")
    u_trajs = [rng.normal(size=(8, 6)).astype(np.float32) for _ in range(10)]
    import torch

    with torch.no_grad():
        s_trajs = [core.immerse(torch.as_tensor(u)).numpy().astype(np.float32) for u in u_trajs]
    # Simulate a residual-stream DiT: mid blocks (4, 14) share semantic basis `W_sem`, while final readout
    # blocks (26, 27) rotate into `W_out` with higher readout gain (matching real Sana-0.6B / Lumina-Next).
    W_sem = rng.normal(scale=0.45, size=(12, 20))
    W_out = 0.35 * W_sem + rng.normal(scale=0.75, size=(12, 20))
    W_layers = {
        4: W_sem + rng.normal(scale=0.05, size=(12, 20)),
        14: 1.15 * W_sem + rng.normal(scale=0.05, size=(12, 20)),
        26: 0.92 * W_out + rng.normal(scale=0.05, size=(12, 20)),
        27: W_out,
    }
    layer_trajs = {
        l: [(s @ W_layers[l] + 0.05 * rng.normal(size=(8, 20))).astype(np.float32) for s in s_trajs]
        for l in (4, 14, 26, 27)
    }
    views = sd.fit_model_layer_views(
        core,
        layer_trajs,
        u_trajs=u_trajs,
        s_trajs=s_trajs,
        group_ids=list(range(10)),
        model_tag="synth-dit",
        modality="image",
        one_shot=True,
        read_reduce="mean",
        max_steer_layers=2,
        enc_steps=40,
        device="cpu",
    )
    # Must select the final 2 readout blocks `[26, 27]` (including `read_layer=27`), NOT `[4, 14, 26]`!
    assert views.steer_layers == [26, 27]
    assert views.read_layer == 27
    p_saved = views.save(tmp_path / "synth-dit-views.pt")
    views2 = sd.ModelLayerViews.load(p_saved, device="cpu")
    assert views2.steer_layers == [26, 27]

    # Verify `StreamingLayerViewFitter` produces exact `{mu_l, A_l, B_l, diag_var_l, r2_by_layer}` across all layers!
    streamer = sd.StreamingLayerViewFitter(
        core,
        model_tag="synth-dit",
        modality="image",
        one_shot=True,
        read_reduce="mean",
        priv_rank=16,
        k_dyn=0,
        clip_sinks=False,
        device="cpu",
    )
    for i in range(10):
        streamer.add_sequence(
            {l: layer_trajs[l][i] for l in (4, 14, 26, 27)},
            u_trajs[i],
            s_trajs[i],
            group_id=i,
        )
    s_views = streamer.finalize(max_steer_layers=2, enc_steps=40)
    assert s_views.scale_layers == [4, 14, 26, 27]
    assert s_views.steer_layers == [26, 27]
    for l in (4, 14, 26, 27):
        assert np.allclose(s_views.mu_layers[l], views.mu_layers[l], atol=1e-5)
        assert np.allclose(s_views.A_layers[l], views.A_layers[l], atol=1e-5)
        assert np.allclose(s_views.diag_var_layers[l], views.diag_var_layers[l], atol=1e-5)
        assert abs(s_views.r2_by_layer[l] - views.r2_by_layer[l]) <= 1e-3

    # Also verify streaming lag-1 `dyn_basis` equivalence on sequential (`one_shot=False`) trajectories!
    ar_views = sd.fit_model_layer_views(
        core,
        layer_trajs,
        u_trajs=u_trajs,
        s_trajs=s_trajs,
        group_ids=list(range(10)),
        model_tag="synth-ar",
        modality="speech",
        one_shot=False,
        k_dyn=4,
        enc_steps=10,
        device="cpu",
    )
    ar_stream = sd.StreamingLayerViewFitter(
        core,
        model_tag="synth-ar",
        modality="speech",
        one_shot=False,
        k_dyn=4,
        clip_sinks=False,
        device="cpu",
    )
    for i in range(10):
        ar_stream.add_sequence({l: layer_trajs[l][i] for l in (4, 14, 26, 27)}, u_trajs[i], s_trajs[i], group_id=i)
    ar_s_views = ar_stream.finalize(enc_steps=10)
    for l in (4, 14, 26, 27):
        P1 = ar_views.dyn_basis[l].T @ ar_views.dyn_basis[l]
        P2 = ar_s_views.dyn_basis[l].T @ ar_s_views.dyn_basis[l]
        assert np.allclose(P1, P2, atol=1e-5)


@pytest.mark.skipif(
    APP_CACHE_DIR is None
    or not (APP_CACHE_DIR / "canonical_image_core.pt").is_file()
    or not (APP_CACHE_DIR / "sana-0.6b-512-camera-v2.pt").is_file()
    or not (APP_CACHE_DIR / "sana-1.6b-512-camera-v2.pt").is_file()
    or not (APP_CACHE_DIR / "sd-1.5-camera-v2.pt").is_file()
    or not (APP_CACHE_DIR / "sdxl-ssd-1b-camera-v2.pt").is_file(),
    reason="Set STATEDRIVE_APP_CACHE to run full-stack v2 image ModelLayerViews checkpoint tests.",
)
def test_intrinsic_layer_geometry_and_cross_model_alignment():
    """Verify zero-heuristic `intrinsic_layer_geometry`, U-Net skip-connection rejection in `select_intrinsic_layers`,
    and cross-architecture Fisher alignment in `align_layers_across_models`.
    """
    im_core = sd.SharedCore.load(APP_CACHE_DIR / "canonical_image_core.pt", device="cpu")
    sana06 = sd.ModelLayerViews.load(APP_CACHE_DIR / "sana-0.6b-512-camera-v2.pt", device="cpu")
    sana16 = sd.ModelLayerViews.load(APP_CACHE_DIR / "sana-1.6b-512-camera-v2.pt", device="cpu")
    sd15 = sd.ModelLayerViews.load(APP_CACHE_DIR / "sd-1.5-camera-v2.pt", device="cpu")
    sdxl = sd.ModelLayerViews.load(APP_CACHE_DIR / "sdxl-ssd-1b-camera-v2.pt", device="cpu")

    # 1. DiTs (`is_residual_stream=True`): semantic selects mid-core peak; readout selects rotated final blocks
    g06 = sana06.layer_geometry(im_core)
    assert g06["is_residual_stream"] is True
    assert 12 <= g06["semantic_peak_layer"] <= 15
    assert 0.20 <= g06["output_alignment"][g06["semantic_peak_layer"]] <= 0.48
    assert sana06.select_layers(im_core, goal="semantic", max_steer_layers=2)[0] == [13, 14]
    assert sana06.select_layers(im_core, goal="look_keep_shapes", max_steer_layers=2)[0] == [26, 27]
    assert sana16.select_layers(im_core, goal="semantic", max_steer_layers=2)[0] == [7, 8]
    assert sana16.select_layers(im_core, goal="look_keep_shapes", max_steer_layers=2)[0] == [18, 19]

    # 2. Multi-scale U-Nets (`is_residual_stream=False`): automatically rejects skip-diluted final up_block!
    g_sd15 = sd15.layer_geometry(im_core)
    assert g_sd15["is_residual_stream"] is False
    assert sd15.select_layers(im_core, goal="look_keep_shapes", max_steer_layers=2)[0] == [6, 7]
    assert sdxl.select_layers(im_core, goal="look_keep_shapes", max_steer_layers=2)[0] == [4, 5]

    # 3. Cross-model Fisher alignment (`Sana-0.6B` 28L <-> `Sana-1.6B` 20L): monotone warping with high cosine
    align = sd.align_layers_across_models(im_core, sana06, sana16)
    assert align["similarity"].shape == (28, 20)
    assert align["mean_path_cosine"] > 0.68
    a_seq = [p[0] for p in align["monotone_path"]]
    b_seq = [p[1] for p in align["monotone_path"]]
    assert a_seq == sorted(a_seq) and b_seq == sorted(b_seq)
    assert a_seq[0] == 0 and a_seq[-1] == 27 and b_seq[0] == 0 and b_seq[-1] == 19

    # 4. Lossless custom direction teaching (`register_layer_contrast`) + multi-axis pullback `ortho_info`
    import copy

    core_cp = copy.deepcopy(im_core)
    views_cp = copy.deepcopy(sana06)
    rng_t = np.random.default_rng(123)
    synth_stats = {}
    for l, A_l in views_cp.A_layers.items():
        v_rand = rng_t.normal(size=A_l.shape[0])
        v_rand /= np.linalg.norm(v_rand)
        synth_stats[l] = sd.stats_from_direction(v_rand, np.zeros(A_l.shape[0]), size=22.0)

    wc_before = views_cp.pushforward_stats(core_cp, "watercolor")[14].whole_dir.copy()
    cd_new = views_cp.register_layer_contrast(core_cp, "Ukiyo-E Print", synth_stats, label="Ukiyo-E")
    assert cd_new.name == "ukiyo-e-print" and "ukiyo-e-print" in core_cp.directions
    # Existing directions & content_basis remain completely untouched (`< 1e-12`), while new direction matches `synth_stats`!
    wc_after = views_cp.pushforward_stats(core_cp, "watercolor")[14].whole_dir
    assert np.allclose(wc_before, wc_after, atol=1e-12)
    pf_new = views_cp.pushforward_stats(core_cp, "ukiyo-e-print")[14]
    assert abs(float(np.dot(pf_new.whole_dir, synth_stats[14].null_dir)) - 1.0) < 1e-10
    assert abs(pf_new.whole_size - 22.0) < 1e-9

    multi_plan = sd.ChartPlan(
        axes=[
            sd.ChartAxis(direction="ukiyo-e-print", layers=[13, 14], strength=1.2),
            sd.ChartAxis(direction="night", layers=[13, 14], strength=0.9),
        ],
        pins=[sd.ChartPin(name="warmth", free=True)],
        ortho_mode="auto",
        ortho_metric="pullback",
    )
    multi_hk = sd.compile_chart_plan(core_cp, views_cp, multi_plan, device="cpu")
    assert multi_hk.ortho_info["mode"] in ("none", "symmetric", "sequential")

