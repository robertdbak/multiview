from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

import statedrive as sd


def test_spatial_sink_basis_and_views_persistence() -> None:
    rng = np.random.default_rng(7)
    n_prompts, n_steps, n_patches, d_hid = 8, 4, 64, 96

    # Ground-truth protected style axis (rank 2) + orthogonal 2D positional sink subspace (rank 3)
    q_all, _ = np.linalg.qr(rng.standard_normal((d_hid, 6)))
    u_style = q_all[:, :2].T        # (2, D)
    u_sink_true = q_all[:, 2:5].T   # (3, D)

    # Deterministic (step, patch) positional sink field shared identically across all prompts
    pos_coords = rng.standard_normal((n_steps, n_patches, 3)) * np.array([4.0, 2.8, 1.9])
    sink_field = pos_coords @ u_sink_true  # (T, P, D)

    # Prompt-varying semantic signal + small noise
    prompt_lat = rng.standard_normal((n_prompts, 1, 1, 2)) * 1.5
    grid = prompt_lat @ u_style + sink_field[None, ...] + 0.08 * rng.standard_normal((n_prompts, n_steps, n_patches, d_hid))

    sinks, diag = sd.fit_spatial_sink_basis(
        {3: grid},
        max_rank=4,
        min_sv_ratio=0.10,
        protect_basis_by_layer={3: u_style},
    )
    u_est = sinks[3]
    assert u_est.shape == (3, d_hid)
    # Protected style subspace is strictly untouched
    assert float(np.max(np.abs(u_est @ u_style.T))) < 1e-11
    # Subspace alignment with true 3D positional sink basis > 0.995
    sv_align = np.linalg.svd(u_est @ u_sink_true.T, compute_uv=False)
    assert float(np.min(sv_align)) > 0.99
    assert diag[3]["captured_sink_var_share"] > 0.50

    # Verify ModelLayerViews save/load + core_to_layer_map & read_shared_wls sink scrubbing
    core = sd.SharedCore(d_latent=4, k_ambient=6, delivery_mode="linear")
    enc = sd.manifold._ViewEncoder(obs_dim=d_hid, in_dim=d_hid, d_latent=4, hidden=16)
    A_3 = rng.standard_normal((d_hid, 6)) + u_sink_true[0][:, None] * 3.0
    views = sd.ModelLayerViews(
        model_tag="synth_dit",
        modality="image",
        chart_read_layer=3,
        steer_layers=[3],
        read_layer=3,
        scale_layers=[3],
        encoder=enc,
        mu_layers={3: np.zeros(d_hid)},
        A_layers={3: A_3},
        sink_basis={3: u_est},
    )
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cam.pt"
        views.save(p)
        reloaded = sd.ModelLayerViews.load(p)
        assert 3 in reloaded.sink_basis
        assert np.allclose(reloaded.sink_basis[3], u_est)
        C_map = reloaded.core_to_layer_map(3)
        # Steered displacements have zero component along positional sinks
        assert float(np.max(np.abs(C_map @ u_est.T))) < 1e-11


def test_procrustes_layer_bridge_recovers_rotated_gauge_and_lifts_fields() -> None:
    rng = np.random.default_rng(19)
    d_src, d_dst, r_true, n_anchors = 112, 176, 6, 18

    q_src, _ = np.linalg.qr(rng.standard_normal((d_src, r_true + 2)))
    q_dst, _ = np.linalg.qr(rng.standard_normal((d_dst, r_true + 2)))
    B_src = q_src[:, :r_true].T   # (r, D_src)
    B_dst = q_dst[:, :r_true].T   # (r, D_dst)

    # Arbitrary orthogonal gauge rotation + slight per-axis architectural anisotropy so independent SVDs scramble axes (`unrotated ~ 0`)
    g_raw, _ = np.linalg.qr(rng.standard_normal((r_true, r_true)))
    aniso = np.array([1.08, 0.94, 1.12, 0.91, 1.05, 0.96])
    lat = rng.standard_normal((n_anchors, r_true))
    lat = lat - lat.mean(axis=0, keepdims=True)

    X_src = lat @ B_src + 0.02 * rng.standard_normal((n_anchors, d_src))
    Y_dst = 1.75 * (((lat @ g_raw) * aniso[None, :]) @ B_dst) + 0.02 * rng.standard_normal((n_anchors, d_dst))

    bridge = sd.CrossModelLayerBridge.fit_from_anchor_contrasts(
        {11: X_src},
        {6: Y_dst},
        layer_pairing={6: 11},
        anchor_names=[f"anc_{i}" for i in range(n_anchors)],
        rank=r_true,
        deconfound_common=True,
    )
    gm = bridge.layer_maps[6]
    assert gm.procrustes_cosine > 0.985
    assert gm.loocv_cosine > 0.96
    assert gm.procrustes_cosine > gm.unrotated_cosine + 0.25

    # Lift an unseen off-anchor concept vector & spatial field (8x8 -> 16x16)
    z_unseen = np.array([0.8, -1.1, 0.5, 0.9, -0.4, 0.7])
    dh_src = z_unseen @ B_src
    dh_dst_true = 1.75 * (((z_unseen @ g_raw) * aniso) @ B_dst)
    dh_lifted = bridge.lift_layer_delta(6, dh_src)
    cos_unseen = float(np.dot(dh_lifted, dh_dst_true) / (np.linalg.norm(dh_lifted) * np.linalg.norm(dh_dst_true)))
    assert cos_unseen > 0.98
    assert abs(np.linalg.norm(dh_lifted) / np.linalg.norm(dh_dst_true) - 1.0) < 0.12

    spatial_8x8 = np.zeros((8, 8, d_src))
    spatial_8x8[:4, :4] = dh_src
    lifted_16x16 = bridge.lift_spatial_field(6, spatial_8x8, dst_hw=(16, 16))
    assert lifted_16x16.shape == (16, 16, d_dst)
    assert float(np.linalg.norm(lifted_16x16[1, 1])) > 10.0 * float(np.linalg.norm(lifted_16x16[14, 14]) + 1e-8)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bridge.npz"
        bridge.save_npz(p)
        b2 = sd.CrossModelLayerBridge.load_npz(p)
        assert np.allclose(b2.lift_layer_delta(6, dh_src), dh_lifted, atol=1e-5)


def test_spatial_slot_bank_procrustes_transfer_and_selective_spherical_steering() -> None:
    rng = np.random.default_rng(42)
    d_src, d_dst, r_slot = 80, 128, 4
    slot_names = ("cabin", "water", "pine", "mountain", "sky", "boat")

    q_s, _ = np.linalg.qr(rng.standard_normal((d_src, r_slot + 2)))
    q_d, _ = np.linalg.qr(rng.standard_normal((d_dst, r_slot + 2)))
    B_s = q_s[:, :r_slot].T
    B_d = q_d[:, :r_slot].T
    R_true, _ = np.linalg.qr(rng.standard_normal((r_slot, r_slot)))

    # 6-vertex centered simplex in R^4
    simplex_z = rng.standard_normal((len(slot_names), r_slot))
    simplex_z -= simplex_z.mean(axis=0, keepdims=True)
    simplex_z /= np.linalg.norm(simplex_z, axis=1, keepdims=True)

    raw_src = {nm: simplex_z[i] @ B_s for i, nm in enumerate(slot_names)}
    # Target model only calibrates first 5 anchor slots; "boat" is completely unseen on dst!
    raw_dst_all = {nm: (simplex_z[i] @ R_true) @ B_d for i, nm in enumerate(slot_names)}
    raw_dst_partial = {nm: raw_dst_all[nm] for nm in slot_names[:5]}

    bank_src = sd.SpatialSlotBank.fit_from_prototypes(raw_src, model_tag="sana_0_6b", read_layer=12)
    bank_dst_full = sd.SpatialSlotBank.fit_from_prototypes(raw_dst_all, model_tag="sana_1_6b", read_layer=7, deconfound_common=False)
    bank_dst_anc = sd.SpatialSlotBank.fit_from_prototypes(raw_dst_partial, model_tag="sana_1_6b", read_layer=7, deconfound_common=False)
    bank_src_nodec = sd.SpatialSlotBank.fit_from_prototypes(raw_src, model_tag="sana_0_6b", read_layer=12, deconfound_common=False)

    transferred, rep = bank_src_nodec.transfer_procrustes(bank_dst_anc, rank=r_slot)
    assert rep["procrustes_slot_cosine"] > 0.99
    # Verify unseen "boat" slot transferred accurately onto dst space!
    v_boat_est = transferred.prototypes[transferred.index("boat")]
    v_boat_gt = bank_dst_full.prototypes[bank_dst_full.index("boat")]
    assert float(np.dot(v_boat_est, v_boat_gt)) > 0.98

    # Build an 8x8 patch feature map where top-left 3x3 patches contain "cabin" and bottom-right contains "water"
    grid_8x8 = 0.05 * rng.standard_normal((8, 8, d_dst))
    grid_8x8[:3, :3] += 2.5 * transferred.prototypes[transferred.index("cabin")]
    grid_8x8[5:, 5:] += 2.5 * transferred.prototypes[transferred.index("water")]
    rows_t = torch.as_tensor(grid_8x8.reshape(64, d_dst) + 5.0, dtype=torch.float32)

    # Compile a ChartPlan with live SpatialSlotGate("cabin") + SINK_AWARE_SPHERICAL + direct_layer_deltas
    core = sd.SharedCore(d_latent=4, k_ambient=6, delivery_mode="linear")
    enc = sd.manifold._ViewEncoder(obs_dim=d_dst, in_dim=d_dst, d_latent=4, hidden=16)
    views = sd.ModelLayerViews(
        model_tag="sana_1_6b",
        modality="image",
        chart_read_layer=7,
        steer_layers=[7],
        read_layer=7,
        scale_layers=[7],
        encoder=enc,
        mu_layers={7: np.zeros(d_dst)},
        A_layers={7: rng.standard_normal((d_dst, 6)) * 0.1},
        norm_regime=sd.NormRegime.SINK_AWARE_SPHERICAL,
    )
    steer_vec = q_d[:, r_slot] * 1.8  # orthogonal style direction in dst space
    gate = transferred.make_gate("cabin", smooth_sigma=0.4, quantile_lo=0.65, quantile_hi=0.88)
    plan = sd.ChartPlan(
        spatial_mask=gate,
        direct_layer_deltas={7: steer_vec},
        norm_regime=sd.NormRegime.SINK_AWARE_SPHERICAL,
        floor=False,
    )
    hook = sd.compile_chart_plan(core, views, plan, device="cpu")
    out_t = hook(0, 7, rows_t)

    # 1. Exact spherical norm preservation on every steered patch!
    in_norms = rows_t.norm(dim=-1)
    out_norms = out_t.norm(dim=-1)
    assert float((in_norms - out_norms).abs().max().item()) < 1e-4

    # 2. Cabin patches (top-left) were strongly steered; water patches (bottom-right) are bit-exact untouched!
    diff_2d = (out_t - rows_t).norm(dim=-1).reshape(8, 8).numpy()
    assert float(diff_2d[:2, :2].mean()) > 0.5
    assert float(diff_2d[6:, 6:].max()) < 1e-6
