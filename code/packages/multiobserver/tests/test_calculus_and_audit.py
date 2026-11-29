"""Tests for `audit_observers`, `MultiObserverCalculus`, `prep`, `export_linear`, and `export_bundle`."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from multiobserver import (
    DEG,
    RAD,
    TURN,
    Linear,
    ManifoldGuard,
    MultiObserverCalculus,
    Observer,
    SinkScrubber,
    audit_observers,
    orthonormal_basis,
    project_off,
    scrub_observer_sinks,
    split_groups,
)


def _wrap_period(x: np.ndarray, period: float) -> np.ndarray:
    half = 0.5 * period
    return (x + half) % period - half


def test_audit_observers_echo_chamber_union_find_sorted_split_and_low_d_guard() -> None:
    """Verify echo-chamber union-find (`M_eff < M`), regime-sorted split invariance, and `k_shared >= D_m` guard."""
    rng = np.random.default_rng(7)
    n, k_true, d = 480, 2, 12
    s = rng.normal(size=(n, k_true))
    a_list = [rng.normal(size=(d, k_true)) for _ in range(5)]

    # 1. Pairwise echo chamber (cam1 <-> cam2): M=3 -> M_eff=2 (UNDERDETERMINED)
    glitch_12 = rng.normal(size=(n, 1)) @ rng.normal(scale=0.55, size=(d, 1)).T
    echo3 = {
        "cam1": s @ a_list[0].T + glitch_12 + rng.normal(0, 0.22, (n, d)),
        "cam2": s @ a_list[1].T + glitch_12 + rng.normal(0, 0.22, (n, d)),
        "cam3": s @ a_list[2].T + rng.normal(0, 0.22, (n, d)),
    }
    rep3 = audit_observers(echo3, units={k: "px" for k in echo3}, k_shared=2)
    assert rep3.n_observers == 3 and rep3.m_eff == 2 and not rep3.identifiable
    assert rep3.coupled_pairs[0][:2] == ("cam1", "cam2")
    assert "UNDERDETERMINED" in rep3.summary()

    # 2. Transitive union-find clique (o0 <-> o1 and o1 <-> o2) + 2 independent -> M=5, M_eff=3 (IDENTIFIABLE)
    g_01 = rng.normal(size=(n, 1)) @ rng.normal(scale=0.65, size=(d, 1)).T
    g_12 = rng.normal(size=(n, 1)) @ rng.normal(scale=0.65, size=(d, 1)).T
    echo5 = {
        "o0": Observer(s @ a_list[0].T + g_01 + rng.normal(0, 0.20, (n, d)), "V"),
        "o1": Observer(s @ a_list[1].T + g_01 + g_12 + rng.normal(0, 0.20, (n, d)), "V"),
        "o2": Observer(s @ a_list[2].T + g_12 + rng.normal(0, 0.20, (n, d)), "V"),
        "o3": Observer(s @ a_list[3].T + rng.normal(0, 0.20, (n, d)), "V"),
        "o4": Observer(s @ a_list[4].T + rng.normal(0, 0.20, (n, d)), "V"),
    }
    rep5 = audit_observers(echo5, k_shared=2)
    assert rep5.n_observers == 5 and rep5.m_eff == 3 and rep5.identifiable
    assert "IDENTIFIABLE" in rep5.summary()

    # 3. Shuffled regime-sorted split: first half mean -4, second half mean +4
    s_sorted = np.vstack([
        rng.normal(loc=-4.0, scale=0.8, size=(200, 2)),
        rng.normal(loc=+4.0, scale=0.8, size=(200, 2)),
    ])
    g_pers = rng.normal(scale=1.1, size=(400, 6))
    b0, b1, b2 = [rng.normal(size=(6, 2)) for _ in range(3)]
    sorted_views = {
        "w0": Observer(s_sorted @ b0.T + g_pers + rng.normal(0, 0.25, (400, 6)), "u"),
        "w1": Observer(s_sorted @ b1.T + g_pers + rng.normal(0, 0.25, (400, 6)), "u"),
        "w2": Observer(s_sorted @ b2.T + rng.normal(0, 0.25, (400, 6)), "u"),
    }
    perm = rng.permutation(400)
    shuf_views = {k: Observer(v.data[perm], "u") for k, v in sorted_views.items()}
    rep_sorted = audit_observers(sorted_views, k_shared=2, allow_monotonic=True)
    rep_shuf = audit_observers(shuf_views, k_shared=2, allow_monotonic=True)
    assert rep_sorted.m_eff == rep_shuf.m_eff == 2

    # 4. Low-D guard when default k_shared=8 > D_m=5 (must NOT zero out QR residuals to rho=0.0!)
    rng_low = np.random.default_rng(4004)
    s_low = rng_low.normal(size=(400, 2))
    al0, al1, al2 = rng_low.normal(size=(5, 2)), rng_low.normal(size=(5, 2)), rng_low.normal(size=(5, 2))
    clone_noise = rng_low.normal(scale=0.9, size=(400, 5))
    low_d_views = {
        "w0": Observer(s_low @ al0.T + clone_noise + rng_low.normal(0, 0.1, (400, 5)), "V"),
        "w1": Observer(s_low @ al1.T + clone_noise + rng_low.normal(0, 0.1, (400, 5)), "V"),
        "w2": Observer(s_low @ al2.T + rng_low.normal(0, 0.4, (400, 5)), "V"),
    }
    rep_low = audit_observers(low_d_views)  # default k_shared=8 > D_m=5
    assert rep_low.m_eff == 2 and rep_low.max_residual_rho > 0.60


def test_single_level_calculus_si_scale_auto_k_trajectories_and_shared_basis() -> None:
    """Verify SI scale invariance, `k=None` LOO R^2 rank selection, `sample_trajectories`, and `shared_basis`."""
    rng = np.random.default_rng(19)
    n = 520
    z = rng.normal(size=(n, 3))
    pose = (z + rng.normal(0, 0.05, (n, 3))) * np.array([11.0, 0.02, 0.25]) + np.array([18.0, 0.0, 0.0])
    imu = np.column_stack([
        0.8 * z[:, 0] + 1.2 * z[:, 2] + rng.normal(0, 0.15, n),
        0.02 * z[:, 1] + rng.normal(0, 0.0015, n),
        rng.normal(0, 2.0, n),
    ])
    can = np.column_stack([
        11.0 * z[:, 0] + rng.normal(0, 0.2, n),
        35.0 * z[:, 1] + rng.normal(0, 2.5, n),
    ])
    si_units = {"pose": ("m/s", "rad/s", "m/s"), "imu": ("m/s^2", "rad/s", "m/s^2"), "can": ("m/s", "deg")}
    calc_si = MultiObserverCalculus(k=3, reg=1e-4).fit(
        {"pose": pose[:400], "imu": imu[:400], "can": can[:400]}, units=si_units
    )
    pose_hat = calc_si.reconstruct({"imu": imu[400:], "can": can[400:]}, target="pose")

    u_p, u_i, u_c = np.array([1000.0, 57.2957795, 0.01]), np.array([0.1, 1e4, 50.0]), np.array([3.6, 0.0174533])
    calc_resc = MultiObserverCalculus(k=3, reg=1e-4).fit(
        {"pose": pose[:400] * u_p, "imu": imu[:400] * u_i, "can": can[:400] * u_c},
        units={"pose": ("mm/s", "deg/s", "hm/s"), "imu": ("da", "urad/s", "cm/s^2"), "can": ("km/h", "rad")},
    )
    pose_resc = calc_resc.reconstruct({"imu": imu[400:] * u_i, "can": can[400:] * u_c}, target="pose") / u_p
    np.testing.assert_allclose(pose_hat, pose_resc, rtol=1e-7, atol=1e-7)

    # Auto-k LOO R^2 ignores 6-D correlated private block on w0; k > sum(D)-max(D) raises
    rng_k = np.random.default_rng(88)
    s2 = rng_k.normal(size=(500, 2))
    a0, a1, a2 = rng_k.normal(size=(10, 2)), rng_k.normal(size=(8, 2)), rng_k.normal(size=(8, 2))
    priv0 = rng_k.normal(size=(500, 6)) @ rng_k.normal(scale=1.4, size=(10, 6)).T
    views = {
        "w0": s2 @ a0.T + priv0 + rng_k.normal(0, 0.2, (500, 10)),
        "w1": s2 @ a1.T + rng_k.normal(0, 0.35, (500, 8)),
        "w2": s2 @ a2.T + rng_k.normal(0, 0.35, (500, 8)),
    }
    units_v = {"w0": "V", "w1": "V", "w2": "V"}
    calc_auto = MultiObserverCalculus(k=None, n_iter=35).fit({k: v[:400] for k, v in views.items()}, units=units_v)
    assert calc_auto.k_ == 2
    with pytest.raises(ValueError, match="exceeds maximum cross-observer identifiable dimension"):
        MultiObserverCalculus(k=17).fit({k: v[:400] for k, v in views.items()}, units=units_v)

    # Posterior trajectories restore shared marginal variance vs shrunk MMSE
    noisy_tr = {
        "w0": views["w0"][:400],
        "w1": views["w1"][:400] + rng_k.normal(0, 2.2, (400, 8)),
        "w2": views["w2"][:400],
    }
    w1_te = views["w1"][400:] + rng_k.normal(0, 2.2, (100, 8))
    calc_sh = MultiObserverCalculus(k=2, n_iter=35).fit(noisy_tr, units=units_v)
    mmse_w2 = calc_sh.reconstruct({"w1": w1_te}, target="w2")
    draws = calc_sh.sample_trajectories({"w1": w1_te}, target="w2", n_samples=600, seed=12)
    draws_rep = calc_sh.sample_trajectories({"w1": w1_te}, target="w2", n_samples=600, seed=12)
    assert draws.shape == (600, 100, 8)
    np.testing.assert_array_equal(draws, draws_rep)
    np.testing.assert_allclose(draws.mean(axis=0), mmse_w2, atol=0.16)
    true_var = float(np.var(s2[400:] @ a2.T))
    mmse_var = float(np.var(mmse_w2))
    draw_var = float(np.mean([np.var(draws[i]) for i in range(600)]))
    assert mmse_var < 0.70 * true_var
    assert abs(draw_var - true_var) < abs(mmse_var - true_var) * 0.45

    # shared_basis on high-D compressed observer (rows=False and rows=True)
    d_hi = 150
    hi_views = {
        f"h{m}": Observer(s2[:100] @ rng.normal(size=(2, d_hi)) + rng.normal(0, 0.25, (100, d_hi)), "u")
        for m in range(3)
    }
    calc_hi = MultiObserverCalculus(k=2, n_iter=20).fit(hi_views)
    assert "h0" in calc_hi.compressed_dims_
    u_cols = calc_hi.shared_basis("h0", rows=False)
    u_rows = calc_hi.shared_basis("h0", rows=True)
    assert u_cols.shape == (d_hi, 2) and u_rows.shape == (2, d_hi)
    np.testing.assert_allclose(u_cols.T @ u_cols, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(u_rows @ u_rows.T, np.eye(2), atol=1e-10)


def test_two_level_laird_ware_groups_exactness_and_drift_cancellation() -> None:
    """Two-Level `groups=` matches dense Kronecker solve to `<1e-11`, enforces group discipline, and cancels drift."""
    rng = np.random.default_rng(31)
    n_groups, n_per_g, dt = 16, 180, 0.25
    pose_l, imu_l, can_l, gid_l = [], [], [], []
    for g in range(n_groups):
        t = np.arange(n_per_g) * dt
        w_true = rng.normal(0, 0.004) + 0.04 * np.sin(2.0 * np.pi * t / 12.0 + rng.uniform(0, 6.28)) + rng.normal(0, 0.008, n_per_g)
        v_true = 20.0 + 3.0 * np.cos(2.0 * np.pi * t / 20.0) + rng.normal(0, 0.2, n_per_g)
        pose_l.append(np.c_[v_true, w_true])
        imu_l.append(np.c_[np.gradient(v_true, dt) + rng.normal(0, 0.1, n_per_g), w_true + rng.normal(0, 0.015) + rng.normal(0, 0.001, n_per_g)])
        can_l.append(np.c_[v_true + rng.normal(0, 0.15, n_per_g), w_true + rng.normal(0, 0.0002) + rng.normal(0, 0.015, n_per_g)])
        gid_l.append(np.full(n_per_g, f"run_{g}", dtype=object))

    tr_pose, tr_imu, tr_can = np.vstack(pose_l[:12]), np.vstack(imu_l[:12]), np.vstack(can_l[:12])
    tr_gid = np.concatenate(gid_l[:12])
    perm = rng.permutation(len(tr_gid))
    units = {"pose": ("m/s", "rad/s"), "imu": ("m/s^2", "rad/s"), "can": ("m/s", "rad/s")}

    calc_hier = MultiObserverCalculus(k=2, n_iter=30).fit(
        {"pose": tr_pose[perm], "imu": tr_imu[perm], "can": tr_can[perm]}, units=units, groups=tr_gid[perm]
    )
    calc_flat = MultiObserverCalculus(k=2, n_iter=30).fit(
        {"pose": tr_pose[perm], "imu": tr_imu[perm], "can": tr_can[perm]}, units=units
    )
    assert len(calc_hier.loglik_history_) == 30
    assert float(np.min(np.diff(calc_hier.loglik_history_))) >= -1e-6

    # Brute-force dense (N_g * K) x (N_g * K) Gaussian posterior match
    ng = 8
    y_imu = imu_l[12][:ng] - calc_hier.means_[1]
    y_can = can_l[12][:ng] - calc_hier.means_[2]
    res_fast = calc_hier.infer({"imu": imu_l[12][:ng], "can": can_l[12][:ng]}, groups=["g_te"] * ng)
    ones = np.ones((ng, ng))
    assert calc_hier.Sigma_B_ is not None and calc_hier.psi_B_ is not None
    p_prior = np.kron(np.eye(ng), np.eye(2)) + np.kron(ones, calc_hier.Sigma_B_)
    n_imu = np.kron(np.eye(ng), np.diag(calc_hier.psi_W_[1])) + np.kron(ones, np.diag(calc_hier.psi_B_[1]))
    n_can = np.kron(np.eye(ng), np.diag(calc_hier.psi_W_[2])) + np.kron(ones, np.diag(calc_hier.psi_B_[2]))
    a_imu, a_can = np.kron(np.eye(ng), calc_hier.A_[1]), np.kron(np.eye(ng), calc_hier.A_[2])
    cov_d = np.linalg.inv(np.linalg.inv(p_prior) + a_imu.T @ np.linalg.inv(n_imu) @ a_imu + a_can.T @ np.linalg.inv(n_can) @ a_can)
    s_dense = (cov_d @ (a_imu.T @ np.linalg.inv(n_imu) @ y_imu.ravel() + a_can.T @ np.linalg.inv(n_can) @ y_can.ravel())).reshape(ng, 2)
    np.testing.assert_allclose(res_fast.latent, s_dense, rtol=1e-11, atol=1e-12)

    err_h, err_f = [], []
    for g in range(12, n_groups):
        ph_h = calc_hier.reconstruct({"imu": imu_l[g], "can": can_l[g]}, "pose", groups=[f"te_{g}"] * n_per_g)
        ph_f = calc_flat.reconstruct({"imu": imu_l[g], "can": can_l[g]}, "pose")
        err_h.append(abs(float(np.sum(ph_h[:, 1] - pose_l[g][:, 1]) * dt)))
        err_f.append(abs(float(np.sum(ph_f[:, 1] - pose_l[g][:, 1]) * dt)))
    assert np.mean(err_h) < np.mean(err_f) * 0.25

    with pytest.raises(ValueError, match="fit with hierarchical `groups=`"):
        calc_hier.infer({"imu": imu_l[12][:6]})
    with pytest.raises(ValueError, match="fit with hierarchical `groups=`"):
        calc_hier.reconstruct({"imu": imu_l[12][:6]}, target="pose")
    with pytest.raises(ValueError, match="fit with hierarchical `groups=`"):
        calc_hier.sample_trajectories({"imu": imu_l[12][:6]}, target="pose")
    res_ug = calc_hier.infer({"imu": imu_l[12][:6]}, ungrouped=True)
    res_one = calc_hier.infer({"imu": imu_l[12][:1]})
    np.testing.assert_allclose(res_ug.latent[0], res_one.latent[0], rtol=1e-11, atol=1e-12)


def test_periodic_deg_rad_turn_seam_wraparound_and_so2_equivariance() -> None:
    """`Periodic` `DEG`, `RAD`, and `TURN` fuse seamlessly across `-179 deg` / `+179 deg` without seam tearing."""
    rng = np.random.default_rng(11)
    n_tr = 450
    th_tr_deg = 90.0 + rng.normal(0, 16.0, n_tr)  # trained only in narrow cone!
    th_te_deg = np.concatenate([
        np.array([-179.0, 179.0, -179.5, 179.5, -180.0]),
        np.linspace(-180.0, 180.0, 90, endpoint=False),
    ])

    tr_deg = _wrap_period(th_tr_deg[:, None] + rng.normal(0, 3.0, (n_tr, 1)), 360.0)
    tr_rad = _wrap_period(np.deg2rad(th_tr_deg[:, None] + 35.0 + rng.normal(0, 4.0, (n_tr, 1))), 2.0 * np.pi)
    tr_turn = _wrap_period((th_tr_deg[:, None] - 60.0 + rng.normal(0, 4.0, (n_tr, 1))) / 360.0, 1.0)
    calc = MultiObserverCalculus(k=2, n_iter=40).fit({
        "c_deg": Observer(tr_deg, DEG),
        "c_rad": Observer(tr_rad, RAD),
        "c_turn": Observer(tr_turn, TURN),
    })

    te_sub = {
        "c_rad": Observer(_wrap_period(np.deg2rad(th_te_deg[:, None] + 35.0 + rng.normal(0, 3.5, (len(th_te_deg), 1))), 2.0 * np.pi), RAD),
        "c_turn": Observer(_wrap_period((th_te_deg[:, None] - 60.0 + rng.normal(0, 3.5, (len(th_te_deg), 1))) / 360.0, 1.0), TURN),
    }
    deg_hat = calc.reconstruct(te_sub, target="c_deg")[:, 0]
    seam_errs = np.abs(_wrap_period(deg_hat[:5] - th_te_deg[:5], 360.0))
    assert float(np.max(seam_errs)) < 8.0, f"Seam wraparound tore near +-179 deg: {deg_hat[:5]}"
    assert float(np.sqrt(np.mean(_wrap_period(deg_hat - th_te_deg, 360.0) ** 2))) < 5.5

    # Also test direct -179 deg vs +179 deg consensus fusion on identical-frame compasses
    th_full = rng.uniform(-180.0, 180.0, size=(300, 1))
    same_frame = MultiObserverCalculus(k=2, n_iter=35).fit({
        f"s{m}": Observer(_wrap_period(th_full + rng.normal(0, 3.0, (300, 1)), 360.0), DEG) for m in range(3)
    })
    fused_seam = same_frame.reconstruct(
        {"s0": np.array([[-179.0]]), "s1": np.array([[+179.0]])}, target="s2"
    )[0, 0]
    assert abs(_wrap_period(np.array([fused_seam - 180.0]), 360.0)[0]) < 5.0

    # Exact SO(2) compass-rotation equivariance
    shift = 73.4
    c_a = MultiObserverCalculus(k=2, n_iter=35).fit({
        "d1": Observer(_wrap_period(th_tr_deg[:, None] + rng.normal(0, 3.0, (n_tr, 1)), 360.0), DEG),
        "d2": Observer(_wrap_period(th_tr_deg[:, None] + 40.0, 360.0), DEG),
        "d3": Observer(_wrap_period(th_tr_deg[:, None] - 50.0, 360.0), DEG),
    })
    # Fit deterministic shifted replica
    d1_raw = tr_deg
    d2_raw = _wrap_period(th_tr_deg[:, None] + 40.0 + rng.normal(0, 5.0, (n_tr, 1)), 360.0)
    d3_raw = _wrap_period(th_tr_deg[:, None] - 50.0 + rng.normal(0, 5.0, (n_tr, 1)), 360.0)
    c0 = MultiObserverCalculus(k=2, n_iter=35).fit({"d1": d1_raw, "d2": d2_raw, "d3": d3_raw}, units={"d1": DEG, "d2": DEG, "d3": DEG})
    c1 = MultiObserverCalculus(k=2, n_iter=35).fit(
        {"d1": _wrap_period(d1_raw + shift, 360.0), "d2": _wrap_period(d2_raw + shift, 360.0), "d3": _wrap_period(d3_raw + shift, 360.0)},
        units={"d1": DEG, "d2": DEG, "d3": DEG},
    )
    q2, q3 = _wrap_period(th_te_deg[:, None] + 40.0, 360.0), _wrap_period(th_te_deg[:, None] - 50.0, 360.0)
    h0 = c0.reconstruct({"d2": q2, "d3": q3}, target="d1")[:, 0]
    h1 = c1.reconstruct({"d2": _wrap_period(q2 + shift, 360.0), "d3": _wrap_period(q3 + shift, 360.0)}, target="d1")[:, 0]
    np.testing.assert_allclose(_wrap_period(h1 - shift - h0, 360.0), 0.0, atol=1e-9)
    _ = c_a


def test_prep_split_groups_sink_scrubber_steer_and_manifold_guard() -> None:
    """Verify `split_groups`, `SinkScrubber` / `scrub_observer_sinks`, `project_off`, `steer`, and `ManifoldGuard`."""
    rng = np.random.default_rng(311)
    gids = np.repeat([f"pat_{i}" for i in range(15)], 10)
    tr_m, te_m = split_groups(gids, test_frac=0.25, seed=7)
    assert tr_m.dtype == bool and te_m.dtype == bool
    assert not np.any(tr_m & te_m) and np.all(tr_m | te_m)
    assert set(gids[tr_m]).isdisjoint(set(gids[te_m]))

    clean = rng.normal(size=(140, 28))
    sink_dir = orthonormal_basis(rng.normal(size=(1, 28)), rows=True)[0]
    spiked = Observer(clean + (25.0 + rng.normal(0, 1.2, (140, 1))) * sink_dir[None, :], "embed")

    sc_clean = SinkScrubber().fit(clean[:100])
    assert sc_clean.n_sinks_ == 0
    np.testing.assert_allclose(sc_clean.transform(clean[100:]), clean[100:])

    tr_sc, te_sc, scrubbers = scrub_observer_sinks(
        {"clean": clean[:100], "fm": spiked[:100]},
        {"clean": clean[100:], "fm": spiked[100:]},
    )
    assert scrubbers["clean"].n_sinks_ == 0 and scrubbers["fm"].n_sinks_ == 1
    assert isinstance(te_sc["fm"], Observer) and te_sc["fm"].units == ("embed",) * 28
    assert float(np.std(te_sc["fm"].data @ sink_dir)) < 0.5
    _ = tr_sc

    non_orth = np.array([[3.0, 0.0, 0.0, 0.0, 0.0], [2.5, 4.0, 0.0, 0.0, 0.0]])
    x0 = rng.normal(size=(10, 5))
    np.testing.assert_allclose(project_off(np.ones((10, 5)), non_orth) @ non_orth.T, 0.0, atol=1e-12)
    steered = MultiObserverCalculus.steer(x0, np.ones((10, 5)), protect_basis=non_orth, alpha=0.3)
    np.testing.assert_allclose((steered - x0) @ non_orth.T, 0.0, atol=1e-12)

    guard = ManifoldGuard(quantile=0.95).fit(rng.normal(size=(200, 5)))
    wild = MultiObserverCalculus.steer(x0, np.ones((10, 5)), guard=guard, alpha=50.0)
    assert float(np.max(guard.mahalanobis(wild))) <= guard.radius_ + 1e-9


def test_export_linear_and_isolated_standalone_forward_runtime_bundle(tmp_path: Path) -> None:
    """Verify `export_linear` and standalone `ForwardRuntime` loaded from exported `runtime.py` in an isolated module."""
    rng = np.random.default_rng(404)
    n_tr, n_te, d_hi = 110, 30, 84
    n = n_tr + n_te
    gids = [f"g_{i // 14}" for i in range(n)]
    s = rng.normal(size=(n, 2))
    views_lin = {
        "v0": Observer(s @ rng.normal(size=(2, d_hi)) + rng.normal(0, 0.25, (n, d_hi)), "u0"),
        "v1": Observer(s @ rng.normal(size=(2, 5)) + rng.normal(0, 0.25, (n, 5)), "u1"),
        "v2": Observer(s @ rng.normal(size=(2, 4)) + rng.normal(0, 0.25, (n, 4)), "u2"),
    }
    calc_lin = MultiObserverCalculus(k=2, n_iter=25).fit({k: v[:n_tr] for k, v in views_lin.items()})
    assert "v0" in calc_lin.compressed_dims_

    te_sub = {"v0": views_lin["v0"][n_tr:], "v1": views_lin["v1"][n_tr:]}
    x_cat = np.hstack([te_sub["v0"].data, te_sub["v1"].data])
    w_lat, b_lat, std_lat = calc_lin.export_linear(["v0", "v1"])
    inf_ref = calc_lin.infer(te_sub, ood_scale=False)
    np.testing.assert_allclose(x_cat @ w_lat.T + b_lat[None, :], inf_ref.latent, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(std_lat, inf_ref.std[0], rtol=1e-11, atol=1e-11)

    w_rec, b_rec, _ = calc_lin.export_linear(["v0", "v1"], target="v2")
    np.testing.assert_allclose(x_cat @ w_rec.T + b_rec[None, :], calc_lin.reconstruct(te_sub, "v2"), rtol=1e-11, atol=1e-11)
    with pytest.raises(ValueError, match="Duplicate"):
        calc_lin.export_linear(["v0", "v0"])

    # Hierarchical + high-D compressor + Periodic S^1 bundle loaded in isolated module namespace!
    views_mix = {
        "v0": views_lin["v0"],
        "v1": views_lin["v1"],
        "ang": Observer(_wrap_period(-25.0 + s[:, :1] * 35.0 + rng.normal(0, 3.0, (n, 1)), 360.0), DEG),
    }
    calc_h = MultiObserverCalculus(k=2, n_iter=25).fit({k: v[:n_tr] for k, v in views_mix.items()}, groups=gids[:n_tr])
    with pytest.raises(ValueError, match="Periodic"):
        calc_h.export_linear(["ang"])

    bundle_dir = tmp_path / "handoff_bundle"
    model_path, runtime_path = calc_h.export_bundle(bundle_dir)
    assert model_path.is_file() and runtime_path.is_file()

    spec = importlib.util.spec_from_file_location("_isolated_mo_runtime", runtime_path)
    assert spec is not None and spec.loader is not None
    rt_mod = importlib.util.module_from_spec(spec)
    sys.modules["_isolated_mo_runtime"] = rt_mod
    try:
        spec.loader.exec_module(rt_mod)
        rt = rt_mod.ForwardRuntime.load(model_path)
        te_mix = {"v0": views_mix["v0"][n_tr:].data, "ang": views_mix["ang"][n_tr:].data}
        ref_inf = calc_h.infer(te_mix, groups=gids[n_tr:])
        out_inf = rt.infer(te_mix, groups=gids[n_tr:])
        np.testing.assert_allclose(out_inf["latent"], ref_inf.latent, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(out_inf["std"], ref_inf.std, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            rt.reconstruct(te_mix, "ang", groups=gids[n_tr:]),
            calc_h.reconstruct(te_mix, "ang", groups=gids[n_tr:]),
            rtol=1e-11,
            atol=1e-11,
        )
    finally:
        sys.modules.pop("_isolated_mo_runtime", None)

    calc_reloaded = MultiObserverCalculus.load_npz(model_path)
    np.testing.assert_allclose(
        calc_reloaded.reconstruct(te_mix, "v0", groups=gids[n_tr:]),
        calc_h.reconstruct(te_mix, "v0", groups=gids[n_tr:]),
        rtol=1e-12,
        atol=1e-12,
    )


def test_log1p_sparse_ingest_exposure_and_scale_policies(tmp_path: Path) -> None:
    """Verify `Log1p` one-time CSR ingest (`O(nnz)`), `exposure='row_sum'`, `scale_policy`, and `.npz` / `ForwardRuntime`."""
    import scipy.sparse as sp
    from multiobserver import ForwardRuntime, HarmonicSupervisedMultiObserver, Log1p

    rng = np.random.default_rng(707)
    n, k_true = 140, 2
    s = rng.normal(size=(n, k_true))
    depth = np.exp(rng.normal(0.0, 0.45, size=(n, 1)))
    views_sp = {}
    orig_data = {}
    for m in range(3):
        a_m = rng.normal(0.0, 0.55, size=(k_true, 18))
        lam = depth * np.exp(-0.8 + s @ a_m)
        cnt = rng.poisson(lam).astype(np.float32)
        csr = sp.csr_matrix(cnt)
        orig_data[f"p{m}"] = csr.data.copy()
        views_sp[f"p{m}"] = Observer(csr, Log1p("counts", scale_policy="per_channel", exposure="row_sum"))

    calc = MultiObserverCalculus(k=2, max_dim=None, n_iter=20).fit({k: v[:100] for k, v in views_sp.items()})
    for m in range(3):
        np.testing.assert_array_equal(views_sp[f"p{m}"].data.data, orig_data[f"p{m}"])

    te_sub = {"p0": views_sp["p0"][100:], "p1": views_sp["p1"][100:]}
    rec_p2 = calc.reconstruct(te_sub, "p2")
    assert rec_p2.shape == (40, 18) and float(np.min(rec_p2)) >= 0.0

    # Sparse vs dense exact equivalence on Log1p + row_sum exposure
    views_dn = {
        k: Observer(v.data.toarray(), Log1p("counts", scale_policy="per_channel", exposure="row_sum"))
        for k, v in views_sp.items()
    }
    calc_dn = MultiObserverCalculus(k=2, max_dim=None, n_iter=25).fit({k: v[:100] for k, v in views_dn.items()})
    rec_p2_sp25 = MultiObserverCalculus(k=2, max_dim=None, n_iter=25).fit(
        {k: v[:100] for k, v in views_sp.items()}
    ).reconstruct(te_sub, "p2")
    np.testing.assert_allclose(
        rec_p2_sp25,
        calc_dn.reconstruct({"p0": views_dn["p0"][100:], "p1": views_dn["p1"][100:]}, "p2"),
        rtol=1e-4,
        atol=1e-4,
    )

    npz_p = calc.save_npz(tmp_path / "log1p_calc.npz")
    calc_rel = MultiObserverCalculus.load_npz(npz_p)
    rt = ForwardRuntime.load(npz_p)
    np.testing.assert_allclose(calc_rel.reconstruct(te_sub, "p2"), rec_p2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rt.reconstruct(te_sub, "p2"), rec_p2, rtol=1e-11, atol=1e-11)

    # HarmonicSupervisedMultiObserver with Log1p target y + scale_policy variants
    y_cnt = rng.poisson(depth * np.exp(-0.5 + s @ rng.normal(0.0, 0.5, size=(2, 6)))).astype(np.float64)
    hsup = HarmonicSupervisedMultiObserver(
        k=2, harmonics=1, max_dim=None, scale_policy="isotropic", y_exposure="row_sum", n_iter=15
    ).fit({k: v[:100] for k, v in views_sp.items()}, Observer(y_cnt[:100], Log1p("counts")))
    pred = hsup.predict(te_sub)
    assert pred.mean.shape == (40, 6) and float(np.min(pred.mean)) >= 0.0 and float(np.min(pred.std)) > 0.0

    calc_ps = MultiObserverCalculus(k=2, max_dim=None, scale_policy="poisson_shot", n_iter=15).fit(
        {k: v.data[:100] for k, v in views_sp.items()}, units={k: "counts" for k in views_sp}
    )
    assert calc_ps.k_ == 2

    bad = views_dn["p0"].data[:20].copy()
    bad[2, 3] = -0.5
    with pytest.raises(ValueError, match="non-negative"):
        MultiObserverCalculus(k=2).fit({"p0": bad, "p1": views_dn["p1"].data[:20]}, units={"p0": Log1p("counts"), "p1": Log1p("counts")})


def test_infer_aligned_poe_bures_collapses_single_group_variance_burst_and_npz_roundtrip(tmp_path) -> None:
    """`infer_aligned` restores Fisher-metric amplitude, suppresses single-batch variance spikes via
    Product-of-Experts `Sigma_PoE` + Bures transport, and aligns held-out singletons after `.load_npz()`."""
    rng = np.random.default_rng(314)
    n_per_g, n_g = 90, 6
    n_tot = n_per_g * n_g
    groups = np.repeat([f"donor_{g}" for g in range(n_g)], n_per_g)

    # True 2D state: axis 0 is genuine biology across all donors; axis 1 is a 400x burst in donor_0 only!
    s_bio = rng.normal(0.0, 2.0, size=(n_tot, 1))
    s_burst = rng.normal(0.0, 0.05, size=(n_tot, 1))
    s_burst[:n_per_g] = rng.normal(0.0, 1.0, size=(n_per_g, 1))  # 400x variance spike in donor_0
    s_lat_true = np.hstack([s_bio, s_burst])

    views = {
        f"p{m}": Observer(
            s_lat_true @ rng.normal(0.0, [[2.5], [0.8]], size=(2, 8)) + rng.normal(0.0, 0.15, size=(n_tot, 8)),
            Linear("expr", scale_policy="isotropic"),
        )
        for m in range(3)
    }

    calc = MultiObserverCalculus(k=2, max_dim=None, n_iter=25, device="cpu").fit(views, groups=groups)
    assert calc.Sigma_PoE_ is not None and calc.Sigma_PoE_.shape == (2, 2)

    raw_lat = calc.infer(views, groups=groups).latent
    raw_vars = np.stack([raw_lat[groups == f"donor_{g}"].var(axis=0) for g in range(n_g)], axis=0)
    assert float(np.max(raw_vars.max(axis=0) / np.median(raw_vars, axis=0))) > 40.0

    aligned = calc.infer_aligned(views, groups=groups).latent
    al_vars = np.stack([aligned[groups == f"donor_{g}"].var(axis=0) for g in range(n_g)], axis=0)
    assert float(np.max(al_vars.max(axis=0) / np.median(al_vars, axis=0))) < 1.25

    # Verify .save_npz() / .load_npz() preserves Sigma_PoE_ and aligns a single unseen held-out donor
    npz_p = tmp_path / "calc_poe.npz"
    calc.save_npz(npz_p)
    reloaded = MultiObserverCalculus.load_npz(npz_p, device="cpu")
    assert reloaded.Sigma_PoE_ is not None

    s_te = np.hstack([rng.normal(0.0, 2.0, size=(n_per_g, 1)), rng.normal(0.0, 1.2, size=(n_per_g, 1))])
    views_te = {
        f"p{m}": Observer(
            views[f"p{m}"].data[:n_per_g] * 0.0 + s_te @ (calc.A_[m].T * 0.8) + rng.normal(0.0, 0.15, size=(n_per_g, 8)),
            Linear("expr", scale_policy="isotropic"),
        )
        for m in range(3)
    }
    te_aligned = reloaded.infer_aligned(views_te, groups=np.repeat("unseen_donor", n_per_g)).latent
    assert te_aligned.shape == (n_per_g, 2)
    assert np.allclose(te_aligned.mean(axis=0), 0.0, atol=1e-10)

    # Subset Fisher projection on G=1 unseen donor + congruence-transformed cov & std
    sub_res = reloaded.infer_aligned(
        {"p0": views_te["p0"], "p1": views_te["p1"]},
        groups=np.repeat("unseen_donor", n_per_g),
    )
    assert sub_res.cov is not None and sub_res.cov.shape == (2, 2)
    np.testing.assert_allclose(
        sub_res.std, sub_res.ood_inflation[:, None] * np.sqrt(np.diag(sub_res.cov))[None, :], rtol=1e-10, atol=1e-10
    )
    raw_sub = reloaded.infer(
        {"p0": views_te["p0"], "p1": views_te["p1"]},
        groups=np.repeat("unseen_donor", n_per_g),
    )
    # Aligned frame amplifies Fisher scale >1x relative to shrunk raw posterior std
    assert float(np.mean(sub_res.std)) > float(np.mean(raw_sub.std))

