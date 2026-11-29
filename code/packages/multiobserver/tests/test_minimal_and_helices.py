"""Tests for `MinimalCoreAlgebra` (`minimal`) and Algebraic `helices` theorems (`minimal_core.pdf`)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from multiobserver import (
    HollowShellReport,
    MinimalCoreAlgebra,
    Observer,
    cayley_cd,
    cayley_compose,
    cayley_rotation,
    crystallize_screw,
    discrete_walk_covariance,
    discrete_walk_s_helix,
    fit_minimal_core,
    five_point_rational_null,
    generate_screw,
    hollow_shell_test,
    neumann_laplacian,
    radial_kurtosis_law,
    stencil_eigenvalue,
    vernier_precision_bound,
)


def test_minimal_core_dense_psi_corrective_glasses_woodbury_and_wiener() -> None:
    """Verify dense non-diagonal `Psi_m`, corrective glasses `G_m A_m = I_K`, Woodbury `Delta^2` split, and Wiener."""
    rng = np.random.default_rng(7)
    k = 3
    dims = {"o1": 5, "o2": 4, "o3": 6, "o4": 5}
    sigma_s = np.array([[2.0, 0.4, -0.3], [0.4, 1.5, 0.2], [-0.3, 0.2, 1.1]], dtype=np.float64)
    a_true = {m: rng.normal(size=(d, k)) for m, d in dims.items()}
    mu_true = {m: rng.normal(size=(d,)) for m, d in dims.items()}

    # Strongly non-diagonal full dense SPD private covariances Psi_m
    psi_true = {}
    for m, d in dims.items():
        b_mat = rng.normal(size=(d, d))
        psi_true[m] = b_mat @ b_mat.T + 0.35 * np.eye(d)

    cov_blocks = {
        (mi, mj): a_true[mi] @ sigma_s @ a_true[mj].T + (psi_true[mi] if mi == mj else 0.0)
        for mi in dims
        for mj in dims
    }

    with pytest.raises(ValueError, match="M >= 3"):
        MinimalCoreAlgebra(k=k).fit({"o1": np.zeros((10, 4)), "o2": np.zeros((10, 4))})

    alg = MinimalCoreAlgebra(k=None, psi_floor=0.0).fit_from_moments(means=mu_true, cov_blocks=cov_blocks)
    assert alg.k_ == k
    for m in dims:
        np.testing.assert_allclose(alg.P_[m], a_true[m] @ sigma_s @ a_true[m].T, atol=1e-10)
        np.testing.assert_allclose(alg.Psi_[m], psi_true[m], atol=1e-10)
        assert alg.overid_spread_[m] < 1e-11
        # Corrective glasses G_m A_tilde_m = I_K
        g_m = alg.glasses_[m]
        np.testing.assert_allclose(g_m @ alg.A_[m], np.eye(k), atol=1e-10)

    # Noiseless signal transformed through apply_glasses recovers exact anchor-gauge latent S_tilde
    s_clean = rng.normal(size=(20, k))
    h_noiseless = mu_true["o1"][None, :] + s_clean @ alg.A_["o1"].T
    np.testing.assert_allclose(alg.apply_glasses("o1", h_noiseless), s_clean, atol=1e-10)

    # Woodbury exact quadratic split: regime_sq + conflict_sq == delta_sq == direct stacked Sigma_O^{-1}
    n_obs = 320
    s_draws = rng.normal(size=(n_obs, k)) @ np.linalg.cholesky(sigma_s).T
    obs = {
        m: mu_true[m][None, :] + s_draws @ a_true[m].T + rng.normal(size=(n_obs, dims[m])) @ np.linalg.cholesky(psi_true[m]).T
        for m in dims
    }
    fused_all = alg.fuse(obs)
    fused_solo = alg.fuse({"o1": obs["o1"]})

    order = list(dims.keys())
    h_cat = np.hstack([obs[m] - mu_true[m][None, :] for m in order])
    a_cat = np.vstack([alg.A_[m] for m in order])
    psi_cat = np.zeros((sum(dims.values()), sum(dims.values())))
    off = 0
    for m in order:
        d = dims[m]
        psi_cat[off : off + d, off : off + d] = alg.Psi_[m]
        off += d
    sigma_o_inv = np.linalg.inv(a_cat @ alg.Sigma_s_ @ a_cat.T + psi_cat)
    delta_direct = np.einsum("ni,ij,nj->n", h_cat, sigma_o_inv, h_cat)
    np.testing.assert_allclose(fused_all.delta_sq, delta_direct, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(fused_all.regime_sq + fused_all.conflict_sq, fused_all.delta_sq, rtol=1e-12)

    # Sub-coordinate fusion & Hua's ensemble dominance & solo Wiener self-denoising identity
    sub_res = alg.fuse({"o1": obs["o1"], "o2": obs["o2"]}, active_coords={"o1": [0, 2, 4]})
    assert sub_res.state.shape == (n_obs, k)
    assert float(np.min(np.linalg.eigvalsh(fused_solo.posterior_cov - fused_all.posterior_cov))) > 1e-6

    harm_self = alg.harmonize({"o1": obs["o1"]}, target="o1")
    wiener_self = alg.denoise_solo("o1", obs["o1"])
    np.testing.assert_allclose(harm_self, wiener_self, atol=1e-10)


def test_fit_minimal_core_sample_eiv_readout_and_npz_roundtrip(tmp_path: Path) -> None:
    """Verify finite-sample `fit_minimal_core`, closed-form EIV target readout, and `.save_npz`/`load_npz`."""
    rng = np.random.default_rng(19)
    n, k = 3200, 2
    s = rng.normal(size=(n, k))
    obs = {}
    for i in range(3):
        a_m = rng.normal(size=(4, k))
        b_m = 0.25 * rng.normal(size=(4, 4))
        obs[f"w{i}"] = Observer(2.0 + s @ a_m.T + rng.normal(size=(n, 4)) @ b_m.T, "V")

    alg = fit_minimal_core(obs, k=k)
    assert alg.k_ == k
    y = 3.0 + s @ np.array([[1.5, -0.8], [0.4, 2.0]]).T + 0.15 * rng.normal(size=(n, 2))
    ro = alg.fit_readout(obs, y)
    pred_all = alg.predict_readout(ro, obs)
    pred_solo = alg.predict_readout(ro, {"w0": obs["w0"]})
    r2_all = 1.0 - float(np.mean((y - pred_all.mean) ** 2) / np.var(y))
    r2_solo = 1.0 - float(np.mean((y - pred_solo.mean) ** 2) / np.var(y))
    assert r2_all > 0.95 and r2_all > r2_solo
    assert np.all(pred_solo.std > pred_all.std)

    p_mc = tmp_path / "min_core.npz"
    alg.save_npz(p_mc)
    alg2 = MinimalCoreAlgebra.load_npz(p_mc)
    assert alg2.names_ == alg.names_ and alg2.k_ == alg.k_
    f1 = alg.fuse({"w0": obs["w0"][:30], "w1": obs["w1"][:30]})
    f2 = alg2.fuse({"w0": obs["w0"][:30], "w1": obs["w1"][:30]})
    np.testing.assert_allclose(f2.state, f1.state, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f2.delta_sq, f1.delta_sq, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(alg2.denoise_solo("w0", obs["w0"][:20]), alg.denoise_solo("w0", obs["w0"][:20]), rtol=1e-12, atol=1e-12)


def test_helices_exact_rational_cayley_screw_and_crystallization_stencil() -> None:
    """Verify `fractions.Fraction` exact `cayley_cd` & `cayley_compose`, `generate_screw`, and `crystallize_screw`."""
    # Exact rational Q arithmetic in cayley_cd & cayley_compose (zero float rounding!)
    c_q, d_q = cayley_cd(Fraction(1, 3))
    assert isinstance(c_q, Fraction) and isinstance(d_q, Fraction)
    assert c_q == Fraction(4, 5) and d_q == Fraction(3, 5)
    assert c_q * c_q + d_q * d_q == Fraction(1, 1)

    for num, den in [(2, 5), (-3, 7), (5, 12)]:
        cq, dq = cayley_cd(Fraction(num, den))
        assert cq * cq + dq * dq == Fraction(1, 1)

    t_comp = cayley_compose(Fraction(1, 3), Fraction(1, 2))
    assert isinstance(t_comp, Fraction) and t_comp == Fraction(1, 1)
    with pytest.raises(ZeroDivisionError, match="antipodal"):
        cayley_compose(Fraction(1, 2), Fraction(2, 1))
    np.testing.assert_allclose(cayley_rotation(1.0 / 3.0) @ cayley_rotation(0.5), cayley_rotation(1.0), atol=1e-14)

    # Single-gear & multi-gear Cayley screw invariants
    c_f, d_f = cayley_cd(1.0 / 3.0)
    pts = generate_screw(1.0 / 3.0, pitch=0.2, steps=25, radii=[np.sqrt(2.0)])
    np.testing.assert_allclose(pts[:, 1] ** 2 + pts[:, 2] ** 2, 2.0, atol=1e-13)
    chords = np.sum(np.diff(pts, axis=0) ** 2, axis=1)
    np.testing.assert_allclose(chords, 0.2**2 + 2.0 * (1.0 - c_f) * 2.0, atol=1e-13)
    np.testing.assert_allclose(pts[2:, 1] + pts[:-2, 1], 2.0 * c_f * pts[1:-1, 1], atol=1e-13)

    pts_multi = generate_screw([1.0 / 3.0, 1.0 / 5.0], pitch=0.15, steps=15, radii=[1.5, 0.8])
    assert pts_multi.shape == (15, 5)
    np.testing.assert_allclose(pts_multi[:, 1] ** 2 + pts_multi[:, 2] ** 2, 1.5**2, atol=1e-13)
    np.testing.assert_allclose(pts_multi[:, 3] ** 2 + pts_multi[:, 4] ** 2, 0.8**2, atol=1e-13)

    # Damped screw crystallization stencil & SOS multiplier
    assert abs(stencil_eigenvalue(c_f, d_f, c_f, d_f) - 1.0) < 1e-15
    assert abs(stencil_eigenvalue(c_f, d_f, -c_f, -d_f) - 0.0) < 1e-15
    z_exact, e_exact = crystallize_screw(pts, slope=1.0 / 3.0, pitch=0.2, steps=10)
    np.testing.assert_allclose(z_exact, pts, atol=1e-13)
    assert e_exact[0] < 1e-26 and e_exact[-1] < 1e-26

    rng = np.random.default_rng(11)
    z0 = rng.normal(size=(16, 3))
    _, energies = crystallize_screw(z0, slope=1.0 / 3.0, pitch=0.25, steps=120)
    assert np.all(np.diff(energies) <= 1e-14)
    assert energies[-1] < 0.05 * energies[0]


def test_helices_neumann_laplacian_s_helix_vernier_and_hollow_shell_kurtosis() -> None:
    """Verify `neumann_laplacian`, `discrete_walk_s_helix`, `vernier_precision_bound`, `five_point_rational_null`,
    `radial_kurtosis_law`, and `hollow_shell_test`."""
    with pytest.raises(ValueError, match=">= 2"):
        neumann_laplacian(1)
    for n_steps in (3, 6, 14):
        k_mat = discrete_walk_covariance(n_steps)
        l_mat = neumann_laplacian(n_steps)
        p0 = np.eye(n_steps) - np.ones((n_steps, n_steps)) / float(n_steps)
        np.testing.assert_allclose(p0 @ k_mat @ l_mat, p0, atol=1e-13)

    vecs, vals = discrete_walk_s_helix(24, k=3)
    np.testing.assert_allclose(vecs.T @ vecs, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(vecs.sum(axis=0), np.zeros(3), atol=1e-12)
    assert 3.8 < vals[0] / vals[1] < 4.1 and 8.5 < vals[0] / vals[2] < 9.2

    with pytest.raises(ValueError, match="odd >= 1"):
        vernier_precision_bound(gamma_tot=100.0, k=4)
    vb_hi = vernier_precision_bound(gamma_tot=1000.0, k=5, span=1.0, c_safe=2.0)
    vb_lo = vernier_precision_bound(gamma_tot=5.0, k=5, span=1.0, c_safe=2.0)
    assert vb_hi["exponential_regime"] == 1.0 and vb_hi["fisher_rippled"] > vb_hi["fisher_1d"]
    assert vb_lo["exponential_regime"] == 0.0

    # 5-point rational solid-tube null stencil & radial kurtosis law
    pts5, w5 = five_point_rational_null(sigma=1.5)
    assert abs(float(np.sum(w5)) - 1.0) < 1e-15
    np.testing.assert_allclose(w5 @ pts5, np.zeros(2), atol=1e-15)
    np.testing.assert_allclose((pts5.T * w5[None, :]) @ pts5, (1.5**2) * np.eye(2), atol=1e-14)
    r2_5 = np.sum(pts5 * pts5, axis=1)
    kappa_5 = float(np.sum(w5 * r2_5 * r2_5) / (np.sum(w5 * r2_5) ** 2))
    assert abs(kappa_5 - 2.0) < 1e-15

    assert abs(float(radial_kurtosis_law(1.0, kappa0=2.0)) - 2.0) < 1e-15
    assert abs(float(radial_kurtosis_law(1.0, kappa0=1.0)) - 1.75) < 1e-15
    arr_k = radial_kurtosis_law(np.array([0.0, 1.0]), kappa0=1.0)
    np.testing.assert_allclose(arr_k, np.array([2.0, 1.75]), atol=1e-15)

    # Empirical hollow_shell_test across hollow screw, Gaussian solid-tube null, and heavy-tailed spikes
    rng = np.random.default_rng(17)
    screw_2d = generate_screw(0.31, pitch=0.1, steps=420)[:, 1:3] + 0.15 * rng.normal(size=(420, 2))
    noise_2d = rng.normal(size=(420, 2))
    heavy_2d = rng.normal(size=(420, 2)) * np.where(rng.random((420, 1)) < 0.08, 9.0, 1.0)

    rep_shell = hollow_shell_test(screw_2d, n_boot=120, seed=0)
    rep_null = hollow_shell_test(noise_2d, n_boot=120, seed=0)
    rep_heavy = hollow_shell_test(heavy_2d, n_boot=120, seed=0)
    assert isinstance(rep_shell, HollowShellReport)
    assert rep_shell.verdict == "hollow_shell" and rep_shell.kappa_rad < 1.35 and (rep_shell.z_score or 0.0) < -2.0
    assert rep_null.verdict == "solid_tube_null" and abs(rep_null.kappa_rad - 2.0) < 0.25
    assert rep_heavy.verdict == "heavy_tailed" and rep_heavy.kappa_rad > 2.5
