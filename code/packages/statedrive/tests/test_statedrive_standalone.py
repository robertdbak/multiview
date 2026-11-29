"""Standalone pure-NumPy + `multiobserver` unit tests for `packages/statedrive` (`sys.modules['torch'] = None`)."""

from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import statedrive as sd


def test_pure_numpy_and_terminology_discipline(monkeypatch):
    """Verify `statedrive` works cleanly with `torch=None` and uses 'algebra' (zero prose 'calculus')."""
    monkeypatch.setitem(sys.modules, "torch", None)

    pkg_dir = Path(__file__).resolve().parents[1] / "statedrive"
    for py_file in pkg_dir.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        # Strip only exact external `multiobserver` class/method symbols before checking English prose
        scrubbed = (
            src.replace("HarmonicMultiObserverCalculus", "")
            .replace("MultiObserverCalculus", "")
            .replace("to_cpu_calculus", "")
            .replace("calculus_", "")
        )
        assert not re.search(r"\bcalculus\b", scrubbed, re.IGNORECASE), (
            f"Found forbidden word 'calculus' in {py_file.name}; use 'algebra'."
        )

    X = np.random.default_rng(0).normal(size=(8, 12))
    dh = np.ones(12) * 0.5
    moved = sd.apply_displacement(X, dh, norm_regime=sd.NormRegime.SPHERICAL)
    assert np.allclose(np.linalg.norm(moved, axis=1), np.linalg.norm(X, axis=1), atol=1e-5)

    # Verify `ManifoldGuard` (re-exported directly from `multiobserver`) clamps extreme outliers cleanly
    guard = sd.ManifoldGuard(quantile=0.99).fit(X)
    outlier = X[0] * 25.0
    clamped = guard.clamp(outlier)
    assert guard.mahalanobis(clamped) <= guard.radius_ + 1e-6


def test_sink_scrubbing_neural_witnesses_and_span_pooling():
    rng = np.random.default_rng(7)
    tok_states = rng.normal(0.0, 1.0, size=(6, 16))
    tok_states[0] *= 30.0  # 30x <bos> attention sink

    prof = sd.SinkProfile.fit(tok_states, sink_mult=2.5)
    assert bool(prof.is_sink(tok_states)[0]) is True
    assert not np.any(prof.is_sink(tok_states)[1:])

    clipped = prof.transform(tok_states, mode="clip")
    assert np.linalg.norm(clipped[0]) <= prof.cap_norm + 1e-6
    assert np.allclose(clipped[1:], tok_states[1:])

    # Verify `build_neural_observers` drops token-0 `<bos>` sinks on 3D `(B, T, D)` batches
    # and scrubs constant foundation-model norm sinks strictly on train via `multiobserver.SinkScrubber`!
    sink_dir = sd.unit_vec(rng.normal(size=16))
    seq_tr = rng.normal(0.0, 1.0, size=(32, 5, 16)) + 25.0 * sink_dir[None, None, :]
    seq_tr[:, 0, :] *= 40.0
    seq_te = rng.normal(0.0, 1.0, size=(10, 5, 16)) + 25.0 * sink_dir[None, None, :]
    w_tr, w_te, scrubbers = sd.build_neural_observers(
        {"llm": seq_tr}, {"llm": seq_te}, drop_first_token=True
    )
    assert isinstance(w_tr["llm"], sd.Observer)
    assert scrubbers["llm"].n_sinks_ >= 1
    assert np.max(np.abs(w_te["llm"].data @ scrubbers["llm"].sink_basis_.T)) < 1e-12
    assert np.max(np.abs(w_te["llm"].data @ sink_dir)) < 0.05

    offsets = [(0, 0), (0, 3), (3, 5), (6, 11), (11, 12), (12, 12)]
    word_spans = [(0, 5), (6, 11)]
    pooled_last = sd.pool_token_spans(tok_states, offsets, word_spans, reduce="last", drop_first_token_sink=True)
    assert pooled_last.shape == (2, 16)
    assert np.allclose(pooled_last[0], tok_states[2])
    assert np.allclose(pooled_last[1], tok_states[3])


def test_stance_bank_common_mode_deconfounding_and_roundtrip(tmp_path):
    """Verify `StanceBank` cancels pair baselines and removes the positive 'acting' common-mode offset."""
    rng = np.random.default_rng(11)
    d = 24
    e0 = sd.unit_vec(rng.normal(size=d))
    e1 = sd.unit_vec(sd.project_off(rng.normal(size=d), e0[None, :]))
    e_common = sd.unit_vec(sd.project_off(rng.normal(size=d), np.vstack([e0, e1])))

    rows, labels, pairs, voices = [], [], [], []
    true_vecs = {
        "neutral": np.zeros(d),
        "excited": 1.2 * e0 + 2.2 * e_common,
        "sad": -1.2 * e0 + 2.2 * e_common,
        "angry": 1.2 * e1 + 2.2 * e_common,
        "calm": -1.2 * e1 + 2.2 * e_common,
    }
    for v_idx in range(4):
        v_base = rng.normal(0.0, 3.0, size=d)
        for s_idx in range(6):
            s_base = rng.normal(0.0, 2.0, size=d)
            pk = f"v{v_idx}_s{s_idx}"
            for emo, vec in true_vecs.items():
                rows.append(v_base + s_base + vec + rng.normal(0.0, 0.05, size=d))
                labels.append(emo)
                pairs.append(pk)
                voices.append(f"voice_{v_idx}")

    raw_bank = sd.StanceBank.fit_paired(
        np.stack(rows), labels, pairs, group_keys=voices, deconfound_common=False, model_name="test_tts"
    )
    raw_cos_opp = float(raw_bank.direction("excited", normalized=True) @ raw_bank.direction("sad", normalized=True))
    assert raw_cos_opp > 0.50

    clean_bank = raw_bank.without_common_axis()
    clean_cos_opp = float(clean_bank.direction("excited", normalized=True) @ clean_bank.direction("sad", normalized=True))
    assert clean_cos_opp < -0.95

    p = clean_bank.save_npz(tmp_path / "bank.npz")
    reloaded = sd.StanceBank.load_npz(p)
    assert reloaded.deconfounded is True
    assert np.allclose(reloaded.cosine_rdm, clean_bank.cosine_rdm, atol=1e-5)

    test_state = clean_bank.neutral_mean + clean_bank.direction("excited", normalized=False)
    read_w = clean_bank.read(test_state, top_k=2)
    assert read_w["excited"] > 0.85


def test_biorthogonal_dial_bank_and_content_protection(tmp_path):
    """Verify `DialBank` satisfies `W^T D_bio = I`, pins hold `0.0` drift, and content stays untouched."""
    rng = np.random.default_rng(23)
    n, d = 320, 16
    content_basis = np.eye(d)[:3]

    pitch_lat = rng.normal(0.0, 1.0, size=n)
    energy_lat = 0.65 * pitch_lat + rng.normal(0.0, 0.75, size=n)
    warmth_lat = -0.35 * energy_lat + rng.normal(0.0, 0.9, size=n)

    X = rng.normal(0.0, 0.2, size=(n, d))
    X[:, :3] = rng.normal(0.0, 2.5, size=(n, 3))
    X[:, 3] += 1.8 * pitch_lat
    X[:, 4] += 1.5 * energy_lat
    X[:, 5] += 1.4 * warmth_lat
    groups = ["spk_a"] * (n // 2) + ["spk_b"] * (n // 2)
    X[n // 2 :, 6] += 3.0

    dials = sd.DialBank.fit(
        X,
        {"pitch": pitch_lat, "energy": energy_lat, "warmth": warmth_lat},
        groups=groups,
        reg=1e-3,
        cov_shrink=0.01,
        protect_basis=content_basis,
    )

    ident = dials.readout_filters.T @ dials.biorthogonal_dirs
    assert np.allclose(ident, np.eye(3), atol=2e-2)

    shift_e = dials.compose({"energy": 2.0}, mode="biorthogonal", protect_basis=content_basis)
    readings = dials.read(dials.global_mean + shift_e)
    assert abs(readings["energy"] - 2.0) < 0.05
    assert abs(readings["pitch"]) < 0.05
    assert abs(readings["warmth"]) < 0.05
    assert np.linalg.norm(shift_e @ content_basis.T) < 1e-10

    haufe_unpinned = dials.read(dials.global_mean + dials.compose({"energy": 2.0}, mode="haufe"))
    raw_unpinned = dials.read(dials.global_mean + dials.compose({"energy": 2.0}, mode="raw"))
    gs_unpinned = dials.read(dials.global_mean + dials.compose({"energy": 2.0}, mode="gram_schmidt"))
    haufe_pinned = dials.read(dials.global_mean + dials.compose({"energy": 2.0}, mode="haufe", pins=["pitch"]))
    assert abs(haufe_unpinned["pitch"]) > 0.40
    assert np.isclose(raw_unpinned["pitch"], haufe_unpinned["pitch"])
    assert np.isfinite(gs_unpinned["energy"])
    assert abs(haufe_pinned["pitch"]) < 1e-6

    p = dials.save_npz(tmp_path / "dials.npz")
    d2 = sd.DialBank.load_npz(p)
    assert d2.names == ["pitch", "energy", "warmth"]


def test_llms_have_emotions_not_speech_patterns_single_and_multiobserver():
    """Verify `decompose_affect_vs_speech_patterns` & `SpeechPatternEnactor` on both single models and
    multi-model `multiobserver` (`SupervisedMultiObserver` / `ClassificationMultiObserver`) ensembles."""
    rng = np.random.default_rng(42)
    n_sents = 90
    n_per_sent = 4
    n = n_sents * n_per_sent
    sent_ids = np.repeat(np.arange(n_sents), n_per_sent)

    content = rng.normal(0.0, 1.0, size=(n, 4))
    clause_bar = rng.normal(0.0, 1.0, size=(n, 2))
    affect = rng.normal(0.0, 1.0, size=(n, 3))

    speech_only = rng.normal(0.0, 1.0, size=(n, 4))
    speech_patterns = 0.25 * affect[:, [1, 1, 0, 2]] + 0.96 * speech_only

    H_llm_a = np.hstack([content, clause_bar, affect]) @ rng.normal(size=(9, 24)) + rng.normal(0, 0.25, size=(n, 24))
    H_llm_b = np.hstack([content, clause_bar, affect]) @ rng.normal(size=(9, 20)) + rng.normal(0, 0.25, size=(n, 20))

    H_sp_a = np.hstack([content, clause_bar, affect, 2.2 * speech_patterns]) @ rng.normal(size=(13, 28)) + rng.normal(0, 0.25, size=(n, 28))
    H_sp_b = np.hstack([content, clause_bar, affect, 2.2 * speech_patterns]) @ rng.normal(size=(13, 26)) + rng.normal(0, 0.25, size=(n, 26))

    # 1. Single-model call
    report_single = sd.decompose_affect_vs_speech_patterns(
        H_llm_a,
        H_sp_a,
        emotion_targets=affect,
        speech_patterns=speech_patterns,
        groups=sent_ids,
        content_features=content,
        clause_timing=clause_bar,
        seed=0,
    )
    assert report_single.llm_emotion_score > 0.78
    assert report_single.speech_emotion_score > 0.75
    assert report_single.clause_timing_r2_from_llm is not None and report_single.clause_timing_r2_from_llm > 0.75
    assert report_single.speech_pattern_r2_from_llm < 0.16
    assert report_single.speech_pattern_r2_from_speech > 0.85
    assert report_single.speech_pattern_gap > 0.70
    assert report_single.mse_std_ratio < 0.42
    assert 0.88 <= report_single.enacted_std_ratio <= 1.12
    assert "Affective State vs. Speech-Pattern Audit" in report_single.summary()

    # 2. Multi-witness ensemble call (`SupervisedMultiObserver` + `ClassificationMultiObserver`)
    emo_binary = (affect[:, 0] > 0.0).astype(int)
    report_mw = sd.decompose_affect_vs_speech_patterns(
        {"llm_a": H_llm_a, "llm_b": H_llm_b},
        {"tts_a": H_sp_a, "tts_b": H_sp_b},
        emotion_targets=emo_binary,
        speech_patterns=speech_patterns,
        groups=sent_ids,
        content_features=content,
        seed=0,
    )
    assert report_mw.llm_emotion_score > 0.88   # binary AUROC via ClassificationMultiObserver
    assert report_mw.speech_emotion_score > 0.85
    assert report_mw.speech_pattern_r2_from_llm < 0.16
    assert report_mw.speech_pattern_r2_from_speech > 0.85


def test_cross_model_transfer_cloning_steering_and_driving(tmp_path):
    """End-to-end verification of `multiobserver`-backed `StateBus`, `onboard`, `realize='sample'`,
    `extract_state_clone` -> `apply_state_clone`, `ProcrustesBridge` LOO, `SteerPlan`, and `LLMToVoiceDriver`."""
    rng = np.random.default_rng(99)
    n = 300
    groups = np.repeat(np.arange(60), 5)
    k_true = 6

    S_true = rng.normal(0.0, 1.0, size=(n, k_true))
    content_f = S_true[:, :2]

    def _make_model_view(dim: int, seed_m: int) -> np.ndarray:
        rm = np.random.default_rng(seed_m)
        A = rm.normal(0.0, 1.0, size=(dim, k_true))
        B = rm.normal(0.0, 2.5, size=(dim, 4))
        P = rm.normal(0.0, 1.0, size=(n, 4))
        return S_true @ A.T + P @ B.T + rm.normal(0.0, 0.15, size=(n, dim))

    views = {
        "llm_small": _make_model_view(24, 1),
        "llm_mid": _make_model_view(32, 2),
        "tts_voice": _make_model_view(28, 3),
    }
    bus = sd.StateBus.fit(
        views,
        groups=groups,
        k_bus=6,
        priv_rank=4,
        content_features=content_f,
        attributes={"arousal": S_true[:, 2], "valence": S_true[:, 3]},
    )
    assert bus.audit is not None and bus.audit.m_eff == 3
    assert all(pt.heldout_r2 > 0.90 for pt in bus.ports.values())

    # Verify posterior trajectory sampling (`realize='sample'`) works cleanly
    sampled_move = bus.move_state(
        "llm_small", "tts_voice", views["llm_small"][:12], realize="sample", protect_content=False, seed=3
    )
    assert sampled_move.shape == (12, 28)

    H_large = _make_model_view(40, 4)
    port_large = bus.onboard(
        "llm_large",
        H_large,
        reference_views={"llm_small": views["llm_small"], "llm_mid": views["llm_mid"]},
        groups=groups,
    )
    assert port_large.heldout_r2 > 0.85

    bus_reloaded = sd.StateBus.load_npz(bus.save_npz(tmp_path / "bus.npz"))
    assert set(bus_reloaded.ports.keys()) == {"llm_small", "llm_mid", "tts_voice", "llm_large"}
    assert bus_reloaded.audit is not None and bus_reloaded.audit.m_eff == 3

    t_donor = 16
    arousal_dir = bus.dials.direction("arousal", mode="biorthogonal", unit="sd")
    c_donor = rng.normal(0.0, 2.0, size=(t_donor, len(bus.content_basis))) @ bus.content_basis
    arc = 2.5 + 0.35 * np.sin(np.linspace(0, np.pi, t_donor))
    s_donor = c_donor + arc[:, None] * arousal_dir[None, :]
    h_donor = bus.ports["llm_large"].decode(s_donor)

    clone = sd.extract_state_clone(h_donor, bus=bus, donor_model="llm_large", n_knots=12)
    assert clone.space == "bus"
    assert clone.static_energy_share > 0.85
    clone_reloaded = sd.ClonedState.load_npz(clone.save_npz(tmp_path / "clone.npz"))
    assert np.allclose(clone_reloaded.static_offset, clone.static_offset, atol=1e-5)

    t_target = 40
    s_tgt_dry = rng.normal(0.0, 1.5, size=(t_target, len(bus.content_basis))) @ bus.content_basis
    h_tgt_dry = bus.ports["tts_voice"].decode(s_tgt_dry)
    h_tgt_cloned = sd.apply_state_clone(h_tgt_dry, clone, bus=bus, target_model="tts_voice")

    s_after = bus.encode("tts_voice", h_tgt_cloned)
    s_before = bus.encode("tts_voice", h_tgt_dry)
    content_drift = np.linalg.norm((s_after - s_before) @ bus.content_basis.T) / np.sqrt(t_target)
    assert content_drift < 1e-5
    assert bus.dials.read(s_after.mean(axis=0))["arousal"] > 1.8

    stances_6 = ["angry", "calm", "excited", "fearful", "happy", "sad"]
    R_ortho, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    base_dirs = rng.normal(size=(6, 4))
    emb_a = base_dirs @ rng.normal(size=(4, 16))
    emb_b = 2.5 * (emb_a @ R_ortho)
    rows_a, rows_b, st_lbls, p_keys = [np.zeros(16)], [np.zeros(16)], ["neutral"], ["p0"]
    for i, s_nm in enumerate(stances_6):
        rows_a.append(emb_a[i])
        rows_b.append(emb_b[i])
        st_lbls.append(s_nm)
        p_keys.append("p0")
    bank_a = sd.StanceBank.fit_paired(np.stack(rows_a), st_lbls, p_keys, deconfound_common=True)
    bank_b = sd.StanceBank.fit_paired(np.stack(rows_b), st_lbls, p_keys, deconfound_common=True)
    loo = sd.ProcrustesBridge.leave_one_out_eval(bank_a, bank_b, rank=4)
    assert loo["mean_loo_cosine"] > 0.95

    cm_bridge = sd.CrossModalStanceBridge.fit(bank_a, bank_b)
    voice_driver = sd.LLMToVoiceDriver(
        stance_bridge=cm_bridge,
        pitch_dir=sd.unit_vec(rng.normal(size=16)),
        energy_dir=sd.unit_vec(rng.normal(size=16)),
    )
    text_2c = "Everything in the room remained quiet and calm, until the bright fireworks suddenly lit the sky!"
    words = text_2c.split()
    w_states = np.zeros((len(words), 16))
    w_states[:8] = bank_a.neutral_mean + bank_a.direction("calm", normalized=False)
    w_states[8:] = bank_a.neutral_mean + bank_a.direction("excited", normalized=False)

    v_plan = voice_driver.plan_from_word_states(text_2c, w_states, total_frames=48)
    assert len(v_plan.clauses) == 2
    assert v_plan.clauses[0]["dominant_emotion"] == "calm"
    assert v_plan.clauses[1]["dominant_emotion"] == "excited"
    assert v_plan.frame_trajectory.shape == (48, 16)

    td = v_plan.to_driver(layers=[0], floor=False)
    early_steered = td(2, 0, np.zeros((1, 16)))[0]
    late_steered = td(44, 0, np.zeros((1, 16)))[0]
    assert bank_b.read(early_steered)["calm"] > 0.4
    assert bank_b.read(late_steered)["excited"] > 0.4

    plan = sd.SteerPlan(
        axes=[sd.AxisSpec(name="excited", strength=1.0, schedule=sd.ramp(0, 4, 0.5, 1.0))],
        pins=[sd.PinSpec(direction=sd.project_off(bank_b.direction("angry"), bank_b.direction("excited")[None, :]), band=0.10, slow_decay=0.8)],
        baseline=np.zeros(16),
        floor=True,
        read=["excited"],
        read_layer=0,
    )
    hook = sd.compile_steer_plan(plan, stance_bank=bank_b, default_layers=[0])
    already_high = 2.0 * bank_b.direction("excited", normalized=False)
    after_floor = hook(4, 0, already_high.copy())
    assert np.dot(after_floor, bank_b.direction("excited", normalized=True)) >= np.dot(
        already_high, bank_b.direction("excited", normalized=True)
    ) - 1e-6
    assert len(hook.summary()) == 1


def test_contrast_geometry_single_and_multimodel_reuse_and_rms_sheet():
    """Verify `ContrastGeometry` extracts reusable `c perp u` axes across 1 or `M` models + `compile_rms_sheet_hook`."""
    rng = np.random.default_rng(2026)
    n_scenes, n_conds = 24, 5  # cond 0 = baseline, 1..4 = contrasting styles/emotions
    n_total = n_scenes * n_conds

    content_lat = rng.normal(0.0, 1.4, size=(n_scenes, 4))
    u_true = np.zeros((n_total, 4), dtype=np.float64)
    c_ids = np.repeat(np.arange(n_scenes), n_conds)
    cond_ids = np.tile(np.arange(n_conds), n_scenes)
    for ax in range(4):
        u_true[cond_ids == (ax + 1), ax] = 2.2
    s_true = np.hstack([content_lat[c_ids], u_true])  # (120, 8)

    views = {}
    for m_idx, (nm, d_m) in enumerate([("m1", 28), ("m2", 32), ("m3", 36), ("m4_new", 30)]):
        A_m = rng.normal(0.0, 1.0, size=(8, d_m))
        views[nm] = s_true @ A_m + rng.normal(0.0, 0.08, size=(n_total, d_m))

    contrasts = {f"ax_{i}": (cond_ids == (i + 1), cond_ids == 0) for i in range(4)}
    fit_m = c_ids < 18

    # 1. Single-model contrast geometry
    g_single = sd.ContrastGeometry.fit(views["m1"], content_ids=c_ids, contrasts=contrasts, fit_mask=fit_m, k_bus=8)
    ad1 = g_single.adapter_for("default")
    assert ad1.unit_dirs.shape == (4, 28)
    assert np.max(np.abs(ad1.unit_dirs @ ad1.content_basis.T)) < 1e-6

    # 2. Multi-model contrast geometry + O(1) reuse onto held-out model `m4_new`
    g_multi = sd.ContrastGeometry.fit(
        {"m1": views["m1"], "m2": views["m2"], "m3": views["m3"]},
        content_ids=c_ids,
        contrasts=contrasts,
        fit_mask=fit_m,
        k_bus=8,
    )
    assert np.allclose(g_multi.core_axes @ g_multi.core_axes.T, np.eye(4), atol=1e-6)
    assert np.max(np.abs(g_multi.core_axes @ g_multi.core_content_basis.T)) < 1e-6

    ad4 = g_multi.onboard_model("m4_new", views["m4_new"])
    assert np.max(np.abs(ad4.unit_dirs @ ad4.content_basis.T)) < 1e-6
    te_m = ~fit_m
    pred_u4 = ad4.read(views["m4_new"][te_m])
    for ax in range(4):
        corr = float(np.corrcoef(pred_u4[:, ax], u_true[te_m, ax])[0, 1])
        assert corr > 0.90

    # 3. Verify `compile_rms_sheet_hook` scales dynamically by live activation RMS on selected layers
    hk_curv = sd.compile_rms_sheet_hook([1.5, -1.0, 0.5, 0.0], ad4.unit_dirs, mode="curved", curved_layers=(9, 12))
    hk_tan = sd.compile_rms_sheet_hook([1.5, -1.0, 0.5, 0.0], ad4.unit_dirs, mode="linear_tangent", tangent_layers=(5, 9))
    base_rows = np.ones((6, 30), dtype=np.float64) * 2.0
    out_untouched = hk_curv(0, 5, base_rows)
    out_curv = hk_curv(0, 9, base_rows)
    out_tan = hk_tan(0, 5, base_rows)
    assert np.allclose(out_untouched, base_rows)
    assert not np.allclose(out_curv, base_rows)
    assert not np.allclose(out_tan, base_rows)


def test_image_and_llm_decision_depth_layer_selection_and_fast_ot(tmp_path):
    """Verify `select_image_layers`, `ImageProfile`, `late_step_schedule`, per-layer `compile_rms_sheet_hook`,
    per-axis `select_llm_layers_for_axis`, and fast Gram-SVD `fit_subspace_ot` / `build_layer_stats`.
    """
    import time

    rng = np.random.default_rng(7)
    d = 64

    # 1. Simulate a 28-block DiT (`0..27`) where blocks 2..17 align with block 14, while blocks 26..27
    # rotate ~55 deg into appearance space and double in effect size (`whole_size`: 25 -> 50).
    cand_blocks = [2, 4, 9, 12, 14, 17, 21, 24, 26, 27]
    d_mid = sd.unit_vec(rng.normal(size=d))
    d_orth = sd.unit_vec(sd.project_off(rng.normal(size=d), d_mid[None, :]))
    dit_stats = {}
    dit_trajs = {}
    for b in cand_blocks:
        if b <= 17:
            alpha = 0.995
            sz = 24.0 + 0.4 * b
        elif b <= 24:
            alpha = 0.78
            sz = 36.0
        else:
            alpha = 0.50  # ~55 deg relative rotation at final readout blocks (`cos(d_14, d_27) ~ 0.58`)
            sz = 49.0
        vec = sd.unit_vec(alpha * d_mid + np.sqrt(1.0 - alpha ** 2) * d_orth)
        tr_b = rng.normal(scale=10.0, size=(80, d))
        dit_trajs[b] = [tr_b]
        dit_stats[b] = sd.stats_from_direction(vec * sz, np.zeros(d), size=sz)

    prof_look = sd.select_image_layers(28, trajs=dit_trajs, stats=dit_stats, goal="look_keep_shapes", max_steer_layers=2)
    assert prof_look.steer_layers == [26, 27]
    assert prof_look.read_layer == 27
    assert prof_look.start_frac == 0.55 and prof_look.ramp_frac == 0.15
    assert prof_look.diagnostics["requires_native_late_directions"] is True
    assert prof_look.diagnostics["min_selected_mid_cos"] < 0.65

    # Round-trip serialization of ImageProfile
    prof_path = prof_look.save(tmp_path / "sana_profile.json")
    prof_loaded = sd.ImageProfile.load(prof_path)
    assert prof_loaded.steer_layers == [26, 27] and prof_loaded.start_frac == 0.55

    sched_14 = prof_look.step_schedule(14)
    assert sched_14(0) == 0.0 and sched_14(4) == 0.0  # early noise steps untouched (shapes kept!)
    assert 0.0 < sched_14(8) < 1.0
    assert sched_14(12) == 1.0 and sched_14(13) == 1.0

    # One-shot Image LLM / single-pass decoder sets `start_frac == 0.0` while still picking final blocks [26, 27]
    prof_oneshot = sd.select_image_layers(
        28, trajs=dit_trajs, stats=dit_stats, goal="look_keep_shapes", one_shot_decoder=True, max_steer_layers=2
    )
    assert prof_oneshot.steer_layers == [26, 27]
    assert prof_oneshot.start_frac == 0.0 and prof_oneshot.step_schedule(1)(0) == 1.0

    # Semantic lighting goal selects mid-stack blocks + skips early noise steps (`start_frac=0.45`)
    prof_sem = sd.select_image_layers(28, trajs=dit_trajs, stats=dit_stats, goal="semantic_keep_shapes", max_steer_layers=2)
    assert all(8 <= l <= 19 for l in prof_sem.steer_layers)
    assert prof_sem.start_frac == 0.45

    # 2. Per-layer `compile_rms_sheet_hook` with native `{26: d26, 27: d27}`, schedule, and norm preservation
    d26 = np.eye(4, d, dtype=np.float64)
    d27 = np.roll(np.eye(4, d, dtype=np.float64), shift=4, axis=1)
    hk_late = sd.compile_rms_sheet_hook(
        [1.2, -0.8, 0.0, 0.5],
        {26: d26, 27: d27},
        mode="curved",
        schedule=sched_14,
        preserve_norm=True,
    )
    assert hk_late.active_layers == [26, 27]
    rows_in = rng.normal(loc=1.0, scale=2.0, size=(16, d))
    # Step 0 (early noise) is untouched; step 13 (late appearance) steers each block along its own native basis & preserves L2 norm!
    assert np.allclose(hk_late(0, 26, rows_in), rows_in)
    out_26 = hk_late(13, 26, rows_in)
    out_27 = hk_late(13, 27, rows_in)
    assert not np.allclose(out_26, rows_in)
    assert not np.allclose(out_26 - rows_in, out_27 - rows_in)
    assert np.allclose(np.linalg.norm(out_26, axis=-1), np.linalg.norm(rows_in, axis=-1), rtol=1e-5)

    # 3. Per-axis LLM decision-depth selection (`select_llm_layers_for_axis`)
    llm_layers = [2, 5, 8, 11, 14, 17, 20, 23]
    u_axis = sd.unit_vec(rng.normal(size=d))
    # Axis A ("refusal" routing): saturates mid-network by layer 11
    stats_mid = {
        l: sd.stats_from_direction(u_axis * (12.0 if l >= 11 else 2.5 * (l / 11.0)), np.ones(d) * 10.0)
        for l in llm_layers
    }
    # Axis B ("end" / surface phrasing): emerges late at layer 23
    stats_late = {
        l: sd.stats_from_direction(u_axis * (12.0 if l >= 23 else 1.5 * (l / 23.0)), np.ones(d) * 10.0)
        for l in llm_layers
    }
    sl_mid, tau_mid, w_mid, _ = sd.select_llm_layers_for_axis(stats_mid, top_k=2)
    sl_late, tau_late, w_late, _ = sd.select_llm_layers_for_axis(stats_late, top_k=2)
    assert tau_mid == 11 and all(l < 11 for l in sl_mid)
    assert tau_late == 23 and max(sl_late) >= 17
    assert abs(np.mean(list(w_mid.values())) - 1.0) < 1e-3
    assert abs(np.mean(list(w_late.values())) - 1.0) < 1e-3

    # 4. Fast Gram-eigh `build_layer_stats` (`N >> D`) & `k_ot=0` fast path
    X0_big = rng.normal(size=(1600, 256))
    X1_big = X0_big + 0.5
    t0 = time.perf_counter()
    st_fast0 = sd.build_layer_stats(X0_big, X1_big, [X0_big[:400]], k_dyn=8, k_ot=0)
    st_ot16 = sd.build_layer_stats(X0_big, X1_big, [X0_big[:400]], k_dyn=8, k_ot=8)
    elapsed = time.perf_counter() - t0
    assert elapsed < 15.0
    assert st_fast0.ot.U.shape == (1, 256)
    assert st_ot16.ot.U.shape == (8, 256)
    assert st_fast0.ot.U.shape == (1, 256)
    assert st_ot16.ot.U.shape == (8, 256)


