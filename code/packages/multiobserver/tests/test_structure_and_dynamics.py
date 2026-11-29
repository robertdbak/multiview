"""Tests for `MultiObserverStructure` and `MultiObserverDynamics`."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from multiobserver import (
    DEG,
    MultiObserverDynamics,
    MultiObserverStructure,
    MultiWitnessDynamics,
    MultiWitnessStructure,
    Observer,
)
from multiobserver.structure.causal import apply_meek_rules, cochran_invariance_z, lingam_wald_z


def test_structure_mediator_chain_cochran_wallace_mar_and_interventions(tmp_path: Path) -> None:
    """`MultiObserverStructure` cancels mediator attenuation (`skeleton_[0, 2] == False`), breaks
    symmetry via BOTH Cochran-Hoeffding (`Z_within`) and Wallace (`Z_between`) `groups=` invariance
    despite private batch drift, handles MAR missingness, separates `do=` vs `given=`, and saves `.npz`."""
    assert MultiObserverStructure().summary() == "MultiObserverStructure(unfitted)"
    with pytest.raises(RuntimeError, match="fit"):
        MultiObserverStructure().intervene(do={"x": 1.0})

    rng = np.random.default_rng(515)
    n_groups, n_per_group = 12, 60
    n = n_groups * n_per_group
    groups = [f"regime_{g}" for g in range(n_groups) for _ in range(n_per_group)]

    # (1) Heteroskedastic + mean-shifted upstream driver; mechanism z0 -> z1 -> z2 is invariant
    z0 = np.zeros(n, dtype=np.float64)
    for g in range(n_groups):
        sl = slice(g * n_per_group, (g + 1) * n_per_group)
        z0[sl] = (g - 5.5) * 0.75 + rng.normal(0.0, 0.25 if (g % 2 == 0) else 2.20, size=n_per_group)
    z1 = 1.35 * z0 + rng.normal(0.0, 0.90, size=n)
    z2 = -1.15 * z1 + rng.normal(0.0, 1.10, size=n)
    z_true = np.column_stack([z0, z1, z2])

    views: dict[str, Observer] = {}
    raw_panels: list[np.ndarray] = []
    for name in ("assay_A", "assay_B", "assay_C"):
        drift = np.vstack([
            np.broadcast_to(rng.normal(0.0, 1.4, size=(1, 3)), (n_per_group, 3)) for _ in range(n_groups)
        ])
        med_noise = np.column_stack([
            rng.normal(0.0, 0.35, size=n),
            rng.normal(0.0, 1.35, size=n),  # loud mediator noise on z1
            rng.normal(0.0, 0.35, size=n),
        ])
        mat = z_true + drift + med_noise
        raw_panels.append(mat)
        views[name] = Observer(mat, units=["uM", "uM", "uM"])

    # Raw single-observer partial correlation fails to block z0 -> z1 -> z2
    raw_prec = np.linalg.inv(np.corrcoef(views["assay_A"].data.T))
    assert abs(-raw_prec[0, 2] / np.sqrt(raw_prec[0, 0] * raw_prec[2, 2])) > 0.25

    struct = MultiObserverStructure().fit(
        views, variable_names=["driver", "mediator", "outcome"], groups=groups
    )
    assert struct.skeleton_[0, 1] and struct.skeleton_[1, 2] and not struct.skeleton_[0, 2]
    assert struct.fully_directed_ and "group_invariance" in struct.orientation_sources_
    assert struct.causal_order_ == ("driver", "mediator", "outcome")
    assert struct.structural_weights_ is not None
    assert abs(struct.structural_weights_[1, 0] - 1.35) < 0.22
    assert abs(struct.structural_weights_[2, 1] - (-1.15)) < 0.22

    z_dm = z_true - np.repeat(z_true.reshape(n_groups, n_per_group, 3).mean(axis=1), n_per_group, axis=0)
    zw, _ = cochran_invariance_z(0, 1, raw_panels, groups, np.cov(z_dm.T))
    assert zw > 2.0

    # (2) Pure homoskedastic mean-shift regimes: ONLY Wallace between-group `Z_between` breaks symmetry!
    z0_w = np.concatenate([rng.normal(loc=(g - 5.5) * 1.1, scale=0.7, size=50) for g in range(12)])
    z1_w = 0.85 * z0_w + rng.normal(0.0, 0.7, 600)
    z2_w = -0.80 * z1_w + rng.normal(0.0, 0.7, 600)
    zm_w = np.column_stack([z0_w, z1_w, z2_w])
    g_w = [f"env_{g}" for g in range(12) for _ in range(50)]
    panels_w = [
        zm_w
        + np.vstack([np.broadcast_to(rng.normal(0.0, 1.0, (1, 3)), (50, 3)) for _ in range(12)])
        + rng.normal(0.0, 0.25, (600, 3))
        for _ in range(3)
    ]
    st_wallace = MultiObserverStructure().fit(
        {f"s{m}": Observer(panels_w[m], "uM") for m in range(3)},
        variable_names=["driver", "mediator", "outcome"],
        groups=g_w,
    )
    zm_dm = zm_w - np.repeat(zm_w.reshape(12, 50, 3).mean(axis=1), 50, axis=0)
    _, zb_w = cochran_invariance_z(0, 1, panels_w, g_w, np.cov(zm_dm.T))
    assert zb_w > 2.0 and st_wallace.causal_order_ == ("driver", "mediator", "outcome")

    # (3) NaN guard vs Rubin MAR `nan_policy="marginalize"` structure recovery
    bad_a = views["assay_A"].data.copy()
    bad_a[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        MultiObserverStructure().fit(
            {**views, "assay_A": bad_a}, units={k: "uM" for k in views}, groups=groups
        )
    mar_views = {}
    for m_idx in range(3):
        arr_m = panels_w[m_idx].copy()
        arr_m[rng.random(arr_m.shape) < 0.12] = np.nan
        mar_views[f"s{m_idx}"] = Observer(arr_m, "uM", allow_nan=True)
    st_mar = MultiObserverStructure(nan_policy="marginalize").fit(
        mar_views, variable_names=["driver", "mediator", "outcome"], groups=g_w, known_roots=["driver"]
    )
    assert st_mar.skeleton_[0, 1] and st_mar.skeleton_[1, 2] and not st_mar.skeleton_[0, 2]
    assert st_mar.causal_order_ == ("driver", "mediator", "outcome")
    den_mar = st_mar.denoise({"s0": mar_views["s0"][:20], "s1": mar_views["s1"][:20]}, ungrouped=True)
    assert den_mar.shape == (20, 3) and np.all(np.isfinite(den_mar))

    # (4) .denoise() beats raw single-observer error
    den = struct.denoise({"assay_A": views["assay_A"], "assay_B": views["assay_B"]}, groups=groups)
    assert den.shape == (n, 3)
    assert float(np.mean((den - z_true) ** 2)) < 0.35 * float(np.mean((views["assay_A"].data - z_true) ** 2))

    # (5) Pearl do(mediator=8.0) vs observational given={"mediator": 8.0}
    do_res = struct.intervene(do={"mediator": 8.0})
    given_res = struct.intervene(given={"mediator": 8.0})
    cond_res = struct.intervene({"mediator": 8.0}, mode="conditional")
    assert do_res.mode_used == "do" and given_res.mode_used == "conditional"
    np.testing.assert_allclose(given_res.mean, cond_res.mean, rtol=1e-12, atol=1e-12)

    do_dict, given_dict = do_res.as_dict(), given_res.as_dict()
    assert abs(float(do_dict["driver"]) - float(struct.clean_mean_[0])) < 1e-10
    assert abs(float(given_dict["driver"]) - float(struct.clean_mean_[0])) > 1.5
    expected_outcome = float(struct.clean_mean_[2]) + float(struct.structural_weights_[2, 1]) * (
        8.0 - float(struct.clean_mean_[1])
    )
    assert abs(float(do_dict["outcome"]) - expected_outcome) < 1e-10
    assert float(do_res.std[0, 1]) == 0.0 and float(do_res.std[0, 2]) > 0.0
    assert float(do_res.ood_mahalanobis[0]) > 3.0 and any("Extrapolation notice" in w for w in do_res.warnings)

    joint_res = struct.intervene(do={"driver": [2.0, -2.0]}, given={"outcome": [-2.5, 2.5]})
    assert joint_res.mean.shape == (2, 3) and joint_res.mode_used == "do"
    mc_res = struct.intervene(do={"mediator": 1.5}, n_samples=250, seed=11)
    assert abs(float(mc_res.as_dict()["mediator"]) - 1.5) < 1e-12 and float(mc_res.std[0, 1]) == 0.0
    with pytest.raises(ValueError, match="at least one variable"):
        struct.intervene()
    with pytest.raises(ValueError, match="Overlapping"):
        struct.intervene(do={"mediator": 1.0}, given={"mediator": 1.0})

    summary_txt = struct.summary()
    assert "driver -> mediator" in summary_txt and "mediator -> outcome" in summary_txt

    p_st = tmp_path / "struct.npz"
    struct.save_npz(p_st)
    with np.load(p_st, allow_pickle=False) as archive:
        assert "__meta_utf8__" in archive.files
    struct2 = MultiObserverStructure.load_npz(p_st)
    np.testing.assert_allclose(struct2.intervene(do={"mediator": 8.0}).mean, do_res.mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        struct2.denoise({"assay_A": views["assay_A"]}, groups=groups),
        struct.denoise({"assay_A": views["assay_A"]}, groups=groups),
        rtol=1e-12,
        atol=1e-12,
    )


def test_structure_meek_r1_r3_lingam_markov_equivalence_and_reference_observer() -> None:
    """Verify: (a) pure Gaussian chain preserves honest undirected Markov equivalence even under
    `mode='lingam'`, (b) empirical Meek R1, R2, and R3 v-structure propagation, (c) Dodge-Rousson
    skewness AND Hyvarinen-Smith kurtosis LiNGAM orientation, and (d) `reference_observer`/`witness`."""
    rng = np.random.default_rng(616)
    n = 700

    # (a) Pure Gaussian chain a -> b -> c without groups/priors stays honestly undirected!
    ga = rng.normal(size=n)
    gb = 0.9 * ga + rng.normal(scale=0.6, size=n)
    gc = 0.9 * gb + rng.normal(scale=0.6, size=n)
    g_mat = np.column_stack([ga, gb, gc])
    g_views = {f"s{m}": Observer(g_mat + rng.normal(0, 0.3, (n, 3)), "V") for m in range(3)}

    for mode_eq in ("auto", "lingam"):
        st_eq = MultiObserverStructure(mode=mode_eq).fit(g_views, variable_names=["a", "b", "c"])
        assert st_eq.skeleton_[0, 1] and st_eq.skeleton_[1, 2] and not st_eq.skeleton_[0, 2]
        assert not st_eq.fully_directed_ and st_eq.orientation_sources_ == ()
        assert "Markov equivalence" in st_eq.summary()
        with pytest.raises(ValueError, match="Markov-equivalent"):
            st_eq.intervene(do={"b": 2.0}, mode="do")
    auto_fb = MultiObserverStructure(mode="auto").fit(g_views, variable_names=["a", "b", "c"]).intervene(
        do={"b": 2.0}, mode="auto"
    )
    assert auto_fb.mode_used == "conditional" and len(auto_fb.warnings) >= 1

    # (b1) Empirical unshielded collider + Meek R1 + Meek R2 on pure Gaussian data:
    # z0 -> z2 <- z1 (v-structure), z2 -> z3 (Meek R1 since z0 -/- z3), z1 -> z3 (Meek R2 via z1 -> z2 -> z3)!
    z0_g, z1_g = rng.normal(size=900), rng.normal(size=900)
    z2_g = 0.90 * z0_g + 0.90 * z1_g + rng.normal(scale=0.45, size=900)
    z3_g = 0.75 * z2_g + 0.65 * z1_g + rng.normal(scale=0.45, size=900)
    r12_mat = np.column_stack([z0_g, z1_g, z2_g, z3_g])
    r12_views = {f"s{m}": Observer(r12_mat + rng.normal(0, 0.20, (900, 4)), "V") for m in range(3)}
    st_r12 = MultiObserverStructure().fit(r12_views, variable_names=["z0", "z1", "z2", "z3"])
    assert not st_r12.skeleton_[0, 1] and not st_r12.skeleton_[0, 3]
    assert st_r12.fully_directed_ and st_r12.orientation_sources_ == ("v_structures",)
    assert st_r12.adjacency_[0, 2] == 1 and st_r12.adjacency_[1, 2] == 1
    assert st_r12.adjacency_[2, 3] == 1 and st_r12.adjacency_[3, 2] == 0  # Meek R1
    assert st_r12.adjacency_[1, 3] == 1 and st_r12.adjacency_[3, 1] == 0  # Meek R2

    # (b2) Direct Meek R2/R3 matrix checks + empirical Meek R3 diamond on pure Gaussian data
    adj_r2 = np.array([[0, 1, 1], [0, 0, 1], [1, 0, 0]], dtype=np.int8)
    assert apply_meek_rules(adj_r2) and adj_r2[0, 2] == 1 and adj_r2[2, 0] == 0
    adj_r3 = np.array([[0, 1, 1, 1], [1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 0]], dtype=np.int8)
    assert apply_meek_rules(adj_r3) and adj_r3[0, 3] == 1 and adj_r3[3, 0] == 0

    d0 = rng.normal(size=900)
    d1 = 0.65 * d0 + rng.normal(scale=0.65, size=900)
    d2 = 0.65 * d0 + rng.normal(scale=0.65, size=900)
    d3 = -0.45 * d0 + 1.15 * d1 + 1.15 * d2 + rng.normal(scale=0.55, size=900)
    dia_mat = np.column_stack([d0, d1, d2, d3])
    dia_views = {f"s{m}": Observer(dia_mat + rng.normal(0, 0.15, (900, 4)), "V") for m in range(3)}
    st_dia = MultiObserverStructure().fit(dia_views, variable_names=["d0", "d1", "d2", "d3"])
    assert not st_dia.skeleton_[1, 2] and not st_dia.fully_directed_
    assert st_dia.adjacency_[0, 1] == 1 and st_dia.adjacency_[1, 0] == 1
    assert st_dia.adjacency_[1, 3] == 1 and st_dia.adjacency_[2, 3] == 1
    assert st_dia.adjacency_[0, 3] == 1 and st_dia.adjacency_[3, 0] == 0  # Meek R3!

    # (c) Dodge-Rousson (skewed exponential) AND Hyvarinen-Smith (symmetric Laplace kurtosis) LiNGAM
    la = rng.exponential(scale=1.0, size=n) - 1.0
    lb = 0.85 * la + (rng.exponential(scale=0.7, size=n) - 0.7)
    lc = -0.80 * lb + (rng.exponential(scale=0.6, size=n) - 0.6)
    l_mat = np.column_stack([la, lb, lc])
    ind_views = {
        "w1": Observer(l_mat @ rng.normal(size=(3, 6)) + rng.normal(0, 0.25, (n, 6)), "a.u."),
        "w2": Observer(l_mat @ rng.normal(size=(3, 6)) + rng.normal(0, 0.25, (n, 6)), "a.u."),
        "obs_ref": Observer(l_mat + rng.normal(0, 0.30, (n, 3)), "mol/L"),
    }
    st_lg = MultiObserverStructure(orientation="lingam").fit(
        {"w1": ind_views["w1"], "w2": ind_views["w2"]},
        variables={"u0": la + rng.normal(0, 0.3, n), "u1": lb + rng.normal(0, 0.3, n), "u2": lc + rng.normal(0, 0.3, n)},
        variable_units="mol/L",
    )
    assert st_lg.fully_directed_ and "lingam" in st_lg.orientation_sources_
    assert st_lg.causal_order_ == ("u0", "u1", "u2")

    n_lap = 1600
    lap0 = rng.laplace(0.0, 1.0, size=n_lap)
    lap1 = 0.85 * lap0 + rng.laplace(0.0, 0.7, size=n_lap)
    lap2 = -0.80 * lap1 + rng.laplace(0.0, 0.6, size=n_lap)
    lap_mat = np.column_stack([lap0, lap1, lap2])
    st_kurt = MultiObserverStructure(mode="auto").fit(
        {f"s{m}": Observer(lap_mat + rng.normal(0, 0.2, (n_lap, 3)), "V") for m in range(3)},
        variable_names=["k0", "k1", "k2"],
    )
    z_skew, z_kurt = lingam_wald_z(lap_mat, st_kurt.clean_corr_, 0, 1)
    assert abs(z_skew) < 1.8 and z_kurt > 2.81
    assert st_kurt.fully_directed_ and st_kurt.causal_order_ == ("k0", "k1", "k2")

    # (d) `reference_observer` + legacy `reference_witness` + `MultiWitnessStructure` parity
    st_ref_obs = MultiObserverStructure(mode="lingam", reference_observer="obs_ref").fit(
        ind_views, variable_names=["u0", "u1", "u2"]
    )
    st_ref_wit = MultiWitnessStructure(orientation="lingam", reference_witness="obs_ref").fit(
        ind_views, variable_names=["u0", "u1", "u2"]
    )
    assert st_ref_obs.reference_observer_ == "obs_ref" and st_ref_wit.reference_witness == "obs_ref"
    assert st_ref_obs.causal_order_ == st_ref_wit.causal_order_ == ("u0", "u1", "u2")
    np.testing.assert_allclose(st_ref_obs.clean_cov_, st_ref_wit.clean_cov_, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="Conflicting"):
        MultiObserverStructure(reference_observer="w1", reference_witness="obs_ref")


def test_dynamics_student_t_kalman_glitches_and_periodic_deg_forecast(tmp_path: Path) -> None:
    """`MultiObserverDynamics(mode='linear')` downweights heavy-tailed glitches via Student-t_nu RTS
    smoothing (`reconstruct_smoothed` beating static PoE) and forecasts `Periodic` `DEG` compass angles."""
    assert MultiObserverDynamics().summary() == "MultiObserverDynamics(unfitted)"

    rng = np.random.default_rng(717)
    t_tot, t_tr = 220, 180
    omega, r_damp = 0.22, 0.994
    rot = r_damp * np.array([[np.cos(omega), -np.sin(omega)], [np.sin(omega), np.cos(omega)]])

    z = np.zeros((t_tot, 2), dtype=np.float64)
    z[0] = np.array([2.5, 0.0])
    for t in range(1, t_tot):
        z[t] = rot @ z[t - 1] + rng.normal(0.0, 0.03, size=2)
    heading_true = np.mod(np.degrees(np.arctan2(z[:, 1], z[:, 0])), 360.0)

    w_imu = z @ np.array([[1.2, -0.4, 0.7], [0.3, 1.1, -0.8]]) + rng.normal(0.0, 0.45, size=(t_tot, 3))
    w_opt = z + rng.normal(0.0, 0.15, size=(t_tot, 2))
    w_opt[33, :] += np.array([35.0, -30.0])
    w_opt[99, :] += np.array([-40.0, 28.0])
    w_deg = np.mod(heading_true + rng.normal(0.0, 6.0, size=t_tot), 360.0)[:, None]

    tr_views = {
        "imu": Observer(w_imu[:t_tr], "m/s2"),
        "opt": Observer(w_opt[:t_tr], "m"),
        "compass": Observer(w_deg[:t_tr], DEG),
    }

    dyn = MultiObserverDynamics(k=2, mode="linear", student_t_df=4.0, em_iter=30).fit(tr_views)
    opt_smooth = dyn.reconstruct_smoothed({"imu": tr_views["imu"], "compass": tr_views["compass"]}, "opt")
    opt_static = dyn.calculus_.reconstruct({"imu": tr_views["imu"], "compass": tr_views["compass"]}, "opt")
    assert float(np.mean((opt_smooth - z[:t_tr]) ** 2)) < 0.55 * float(np.mean((opt_static - z[:t_tr]) ** 2))

    # Even when glitch-corrupted `opt` is included at inference, Student-t RTS suppresses the 40-sigma spike
    opt_all_smooth = dyn.reconstruct_smoothed(tr_views, "opt")
    assert float(np.max(np.abs(opt_all_smooth[[33, 99]] - z[[33, 99]]))) < 1.5

    horizon = t_tot - t_tr
    hist = {"imu": Observer(w_imu[t_tr - 25 : t_tr], "m/s2"), "compass": Observer(w_deg[t_tr - 25 : t_tr], DEG)}
    fc = dyn.forecast(hist, horizon=horizon)
    opt_fc = fc.observer_mean["opt"]
    r2_fc = 1.0 - float(np.mean((opt_fc - z[t_tr:]) ** 2)) / float(np.var(z[t_tr:]))
    assert r2_fc > 0.78, f"Expected oscillatory forecast R^2 > 0.78, got {r2_fc:.3f}"

    ang_diff = (fc.observer_mean["compass"][:, 0] - heading_true[t_tr:] + 180.0) % 360.0 - 180.0
    assert float(np.sqrt(np.mean(ang_diff ** 2))) < 20.0
    assert np.all(fc.observer_std["compass"] > 0.0)
    np.testing.assert_allclose(fc.witness_mean["compass"], fc.observer_mean["compass"])
    np.testing.assert_allclose(fc.witness_std["compass"], fc.observer_std["compass"])

    eqs_lin = dyn.equations()
    assert len(eqs_lin) == 2 and all("[t+1] =" in eq for eq in eqs_lin)
    assert "MultiObserverDynamics(mode='linear'" in dyn.summary()

    p_dyn = tmp_path / "dyn_lin.npz"
    dyn.save_npz(p_dyn)
    dyn2 = MultiObserverDynamics.load_npz(p_dyn)
    fc2 = dyn2.forecast(hist, horizon=horizon)
    np.testing.assert_allclose(fc.observer_mean["opt"], fc2.observer_mean["opt"], rtol=1e-12, atol=1e-12)


def test_dynamics_weak_sindy_lotka_volterra_si_invariance_and_state_observer(tmp_path: Path) -> None:
    """`MultiObserverDynamics(mode='auto')` selects Weak-SINDy on Lotka-Volterra trajectories, recovers
    exact 4-term sparse ODEs, is SI unit-scale invariant, and supports `state_observer` + `state_witness`."""
    rng = np.random.default_rng(818)
    dt = 0.05
    n_tot, n_tr = 260, 210
    t_grid = np.arange(n_tot, dtype=np.float64) * dt

    def _lv_rhs(state: np.ndarray) -> np.ndarray:
        x, y = state[0], state[1]
        return np.array([1.1 * x - 0.4 * x * y, -0.8 * y + 0.2 * x * y], dtype=np.float64)

    z = np.zeros((n_tot, 2), dtype=np.float64)
    z[0] = np.array([2.2, 1.4])
    for i in range(n_tot - 1):
        k1 = _lv_rhs(z[i])
        k2 = _lv_rhs(z[i] + 0.5 * dt * k1)
        k3 = _lv_rhs(z[i] + 0.5 * dt * k2)
        k4 = _lv_rhs(z[i] + dt * k3)
        z[i + 1] = z[i] + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    views_tr = {
        "cam_A": Observer(z[:n_tr] + rng.normal(0.0, 0.08, size=(n_tr, 2)), "ind/km2"),
        "cam_B": Observer(z[:n_tr] + rng.normal(0.0, 0.09, size=(n_tr, 2)), "ind/km2"),
        "acoustic": Observer(z[:n_tr] + rng.normal(0.0, 0.08, size=(n_tr, 2)), "ind/km2"),
    }

    dyn = MultiObserverDynamics(mode="auto", poly_degree=2).fit(
        views_tr, time=t_grid[:n_tr], state_names=["prey", "predator"]
    )
    assert dyn.selected_mode_ == "sindy", f"Expected 'sindy', got {dyn.selected_mode_} ({dyn.rollout_bic_})"
    assert dyn.sindy_xi_ is not None

    terms = list(dyn.sindy_terms_)
    xi = dyn.sindy_xi_
    assert abs(xi[terms.index("prey"), 0] - 1.1) < 0.15
    assert abs(xi[terms.index("prey*predator"), 0] - (-0.4)) < 0.10
    assert abs(xi[terms.index("predator"), 1] - (-0.8)) < 0.15
    assert abs(xi[terms.index("prey*predator"), 1] - 0.2) < 0.10
    assert abs(xi[terms.index("1"), 0]) < 1e-8 and abs(xi[terms.index("1"), 1]) < 1e-8

    edges = {(e.source, e.target) for e in dyn.discovered_edges()}
    assert ("prey", "predator") in edges and ("predator", "prey") in edges
    eqs = dyn.equations()
    assert len(eqs) == 2 and eqs[0].startswith("d[prey]/dt =") and eqs[1].startswith("d[predator]/dt =")
    assert "d[prey]/dt =" in dyn.summary()

    horizon = n_tot - n_tr
    hist = {k: Observer(v.data[-20:], "ind/km2") for k, v in views_tr.items()}
    fc = dyn.forecast(hist, horizon=horizon, t_start=float(t_grid[n_tr - 1]), seed=42)
    r2_nl = 1.0 - float(np.mean((fc.state_mean - z[n_tr:]) ** 2)) / float(np.var(z[n_tr:]))
    assert r2_nl > 0.85, f"Expected Lotka-Volterra forecast R^2 > 0.85, got {r2_nl:.3f}"

    # SI unit-rescaling invariance + `state_observer` vs legacy `state_witness` parity
    scale_vec = np.array([1000.0, 1.0])
    views_scaled = {
        k: Observer(v.data * scale_vec[None, :], ["ind/1000km2", "ind/km2"])
        for k, v in views_tr.items()
    }
    dyn_so = MultiObserverDynamics(mode="sindy", poly_degree=2, state_observer="cam_A").fit(
        views_scaled, time=t_grid[:n_tr], state_names=["prey", "predator"]
    )
    dyn_sw = MultiWitnessDynamics(mode="sindy", poly_degree=2).fit(
        views_scaled, time=t_grid[:n_tr], state_witness="cam_A", state_names=["prey", "predator"]
    )
    assert dyn_so.state_observer_ == "cam_A" and dyn_sw.state_witness == "cam_A"
    assert dyn_so.sindy_xi_ is not None and dyn_sw.sindy_xi_ is not None
    np.testing.assert_allclose(dyn_so.sindy_xi_, dyn_sw.sindy_xi_, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(np.abs(dyn_so.sindy_xi_) > 0.0, np.abs(xi) > 0.0)
    with pytest.raises(ValueError, match="Conflicting"):
        MultiObserverDynamics(state_observer="cam_A", state_witness="cam_B")

    p_nl = tmp_path / "dyn_sindy.npz"
    dyn.save_npz(p_nl)
    dyn_loaded = MultiObserverDynamics.load_npz(p_nl)
    fc_loaded = dyn_loaded.forecast(hist, horizon=horizon, t_start=float(t_grid[n_tr - 1]), seed=42)
    np.testing.assert_allclose(fc.state_mean, fc_loaded.state_mean, rtol=1e-12, atol=1e-12)


def test_dynamics_mar_nan_policy_marginalize_sensor_dropout(tmp_path: Path) -> None:
    """`MultiObserverDynamics(nan_policy='marginalize')` fits, smooths, reconstructs, and forecasts
    cleanly across random MAR sensor dropouts and contiguous sensor blackouts."""
    rng = np.random.default_rng(919)
    t_tr, t_te = 180, 50
    t_tot = t_tr + t_te
    rot = 0.97 * np.array([[np.cos(0.22), -np.sin(0.22)], [np.sin(0.22), np.cos(0.22)]])
    z = np.zeros((t_tot, 2), dtype=np.float64)
    for t in range(1, t_tot):
        z[t] = rot @ z[t - 1] + rng.normal(0.0, 0.35, size=2)

    a_mats = [np.eye(2), np.array([[1.2, -0.3], [0.4, 0.9]]), np.array([[0.8, 0.5], [-0.6, 1.1]])]
    clean = {f"o{m}": z @ a_mats[m].T + rng.normal(0.0, 0.18, size=(t_tot, 2)) for m in range(3)}

    mar = {k: v.copy() for k, v in clean.items()}
    for k in mar:
        mar[k][rng.random(mar[k].shape) < 0.20] = np.nan
        mar[k][t_tr + 20 : t_tr + 26, :] = np.nan  # 6-step full-sensor blackout bridged by RTS

    tr_obs = {k: Observer(v[:t_tr], "m", allow_nan=True) for k, v in mar.items()}
    te_obs = {k: Observer(v[t_tr:], "m", allow_nan=True) for k, v in mar.items()}

    with pytest.raises(ValueError, match="NaN"):
        MultiObserverDynamics(k=2, mode="linear").fit({k: v[:t_tr] for k, v in mar.items()}, units={k: "m" for k in mar})

    dyn = MultiObserverDynamics(k=2, mode="linear", nan_policy="marginalize", student_t_df=None, em_iter=25).fit(
        tr_obs, state_observer="o0", state_names=["x", "y"]
    )
    sm = dyn.smooth(te_obs)
    assert sm.state_mean.shape == (t_te, 2) and np.all(np.isfinite(sm.state_mean))
    rec_o0 = dyn.reconstruct_smoothed(te_obs, "o0")
    rec_static = dyn.calculus_.reconstruct(te_obs, "o0")
    assert np.all(np.isfinite(rec_o0))
    assert float(np.mean((rec_o0 - z[t_tr:]) ** 2)) < 0.25 * float(np.mean((rec_static - z[t_tr:]) ** 2))

    # Exact subset equivalence when observer `o2` is 100% NaN at inference
    te_omit = {"o0": te_obs["o0"], "o1": te_obs["o1"]}
    te_nan_o2 = {**te_omit, "o2": Observer(np.full((t_te, 2), np.nan), "m", allow_nan=True)}
    np.testing.assert_allclose(dyn.smooth(te_nan_o2).state_mean, dyn.smooth(te_omit).state_mean, rtol=1e-11, atol=1e-11)

    fc = dyn.forecast(te_obs, horizon=12)
    assert fc.state_mean.shape == (12, 2) and np.all(np.isfinite(fc.state_mean))
    assert np.all(np.isfinite(fc.observer_mean["o0"]))

    p_mar = tmp_path / "dyn_mar.npz"
    dyn.save_npz(p_mar)
    dyn_reloaded = MultiObserverDynamics.load_npz(p_mar)
    assert dyn_reloaded.nan_policy == "marginalize"
    np.testing.assert_allclose(dyn_reloaded.smooth(te_obs).state_mean, sm.state_mean, rtol=1e-12, atol=1e-12)
