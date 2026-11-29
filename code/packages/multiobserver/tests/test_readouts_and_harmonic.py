"""Tests for `SupervisedMultiObserver`, `ClassificationMultiObserver`, and H4 `harmonic` estimators."""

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
    RAD,
    ClassificationMultiObserver,
    ClassificationResult,
    ForwardRuntime,
    HarmonicClassificationMultiObserver,
    HarmonicMultiObserverCalculus,
    HarmonicSupervisedMultiObserver,
    MultiObserverCalculus,
    Observer,
    PredictionResult,
    SupervisedMultiObserver,
    build_harmonic_wavevectors,
    harmonic_lift_moments,
)


def test_supervised_multi_observer_joint_disjoint_periodic_and_uncertainty(tmp_path: Path) -> None:
    """Verify `joint=True` & `joint=False`, `Periodic` targets, subset uncertainty widening, and OOD inflation."""
    rng = np.random.default_rng(77)
    n_tr, n_te = 240, 80
    n = n_tr + n_te
    s = rng.normal(size=(n, 3))
    w1 = s @ rng.normal(size=(3, 5)) + rng.normal(0, 0.25, size=(n, 5))
    w2 = s @ rng.normal(size=(3, 5)) + rng.normal(0, 0.25, size=(n, 5))
    w3 = s @ rng.normal(size=(3, 5)) + rng.normal(0, 0.25, size=(n, 5))
    y_lin = s @ np.array([[2.0, -1.5], [0.5, 1.8], [-1.2, 0.4]]) + rng.normal(0, 0.2, size=(n, 2))
    theta = np.arctan2(s[:, 1], s[:, 0]) + rng.normal(0, 0.05, size=n)

    views_tr = {"w1": Observer(w1[:n_tr], "V"), "w2": Observer(w2[:n_tr], "V"), "w3": Observer(w3[:n_tr], "V")}
    views_te = {"w1": Observer(w1[n_tr:], "V"), "w2": Observer(w2[n_tr:], "V"), "w3": Observer(w3[n_tr:], "V")}

    with pytest.raises(ValueError, match="y_units"):
        SupervisedMultiObserver(k=3).fit(views_tr, y_lin[:n_tr])

    # 1. joint=True target-guided auto-k
    reg_joint = SupervisedMultiObserver(k=None, joint=True, k_candidates=[1, 2, 3, 4]).fit(
        views_tr, Observer(y_lin[:n_tr], ("mmHg", "mmHg"))
    )
    pred_3 = reg_joint.predict(views_te)
    pred_2 = reg_joint.predict({"w1": views_te["w1"], "w2": views_te["w2"]})
    pred_1 = reg_joint.predict({"w1": views_te["w1"]})
    assert isinstance(pred_3, PredictionResult)
    assert pred_3.units == ("mmHg", "mmHg")
    r2_all = 1.0 - float(np.mean((y_lin[n_tr:] - pred_3.mean) ** 2) / np.mean((y_lin[n_tr:] - y_lin[:n_tr].mean(0)) ** 2))
    assert r2_all > 0.90

    # Subset uncertainty widens monotonically as observers drop out
    assert float(np.median(pred_1.std)) > float(np.median(pred_2.std)) > float(np.median(pred_3.std))

    # OOD inflation when w1 suffers severe discordant sensor offset
    views_ood = dict(views_te)
    views_ood["w1"] = Observer(w1[n_tr:] + 14.0, "V")
    pred_ood = reg_joint.predict(views_ood)
    assert float(np.median(pred_ood.ood_inflation)) > 2.5 * float(np.median(pred_3.ood_inflation))
    assert float(np.median(pred_ood.std)) > 2.0 * float(np.median(pred_3.std))

    # 2. joint=False on Periodic target (RAD) + ForwardRuntime & save_npz parity
    reg_ang = SupervisedMultiObserver(k=3, joint=False).fit(views_tr, Observer(theta[:n_tr, None], RAD))
    pred_ang = reg_ang.predict(views_te)
    ang_err = np.abs(np.angle(np.exp(1j * (pred_ang.mean[:, 0] - theta[n_tr:]))))
    assert float(np.median(ang_err)) < 0.28
    assert np.all(pred_ang.std > 0.0)

    b_dir = tmp_path / "sup_bundle"
    m_path, _ = reg_ang.export_bundle(b_dir)
    rt_sup = ForwardRuntime.load(m_path)
    raw_te = {k: v.data for k, v in views_te.items()}
    out_rt = rt_sup.predict(raw_te)
    np.testing.assert_allclose(out_rt["mean"], pred_ang.mean, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out_rt["std"], pred_ang.std, rtol=1e-10, atol=1e-10)
    reg_ang2 = SupervisedMultiObserver.load_npz(m_path)
    np.testing.assert_allclose(reg_ang2.predict(views_te).mean, pred_ang.mean, rtol=1e-12, atol=1e-12)


def test_classification_classes_types_weights_2d_3d_cov_and_forward_runtime(tmp_path: Path) -> None:
    """Verify `str`/`int`/`bool` classes, `empirical`/`balanced` priors, 2D & Student-t 3D `cov`, and `ForwardRuntime`."""
    rng = np.random.default_rng(209)

    with pytest.raises(ValueError, match="class_weight"):
        ClassificationMultiObserver(k=2, class_weight="uniform")

    # 1. Multiclass `str` labels across drifted hospital groups + single-observer entropy + OOD prior retreat
    class_names = np.array(["benign", "atypical", "malignant"])
    centers = np.array([[-2.2, -1.0], [0.0, 2.0], [2.3, -0.8]])
    n_hosp, per_h = 8, 42
    n_tot = n_hosp * per_h
    y_codes = np.tile([0, 1, 2], n_tot // 3)
    y_str = class_names[y_codes]
    hosp_ids = np.repeat([f"H{h}" for h in range(n_hosp)], per_h)

    s = centers[y_codes] + rng.normal(0, 0.42, (n_tot, 2))
    a_mats = [rng.normal(size=(7, 2)) for _ in range(3)]
    views_h = {}
    for m_i, name in enumerate(("phikon", "plip", "dinov2")):
        stain = np.vstack([np.repeat(rng.normal(0, 1.7, (1, 7)), per_h, axis=0) for _ in range(n_hosp)])
        views_h[name] = Observer(s @ a_mats[m_i].T + stain + rng.normal(0, 0.28, (n_tot, 7)), "embed")

    tr, te = np.arange(6 * per_h), np.arange(6 * per_h, n_tot)
    clf_str = ClassificationMultiObserver(k=2, joint=False).fit(
        {k: v[tr] for k, v in views_h.items()}, y_str[tr], groups=hosp_ids[tr]
    )
    res_all = clf_str.predict_proba({k: v[te] for k, v in views_h.items()}, groups=hosp_ids[te])
    assert isinstance(res_all, ClassificationResult)
    np.testing.assert_allclose(res_all.probs.sum(axis=1), 1.0, atol=1e-12)
    assert float(np.mean(res_all.pred == y_str[te])) > 0.90

    res_one = clf_str.predict_proba({"phikon": views_h["phikon"][te]}, groups=hosp_ids[te])
    assert float(np.mean(res_one.entropy)) > float(np.mean(res_all.entropy))
    corrupt = Observer(rng.normal(0, 15.0, views_h["phikon"][te].shape), "embed")
    res_ood = clf_str.predict_proba({"phikon": corrupt}, groups=hosp_ids[te])
    assert float(np.mean(res_ood.entropy)) > float(np.mean(res_one.entropy)) * 1.35

    # 2. `int` & `bool` class dtypes + `empirical` vs `balanced` + 2D cov vs Student-t 3D cov + ForwardRuntime parity
    n_imb = 200
    y_bool = np.zeros(n_imb, dtype=bool)
    y_bool[:20] = True  # 10% True, 90% False!
    y_int = np.where(y_bool, 7, -3)
    s_imb = np.column_stack([np.where(y_bool, 2.2, -0.6), rng.normal(size=n_imb)]) + rng.normal(0, 0.4, (n_imb, 2))
    v_imb = {
        f"c{m}": Observer(s_imb @ rng.normal(size=(2, 4)) + rng.normal(0, 0.25, (n_imb, 4)), "V")
        for m in range(3)
    }

    clf_emp = ClassificationMultiObserver(k=2, class_weight="empirical").fit(v_imb, y_bool)
    clf_bal = ClassificationMultiObserver(k=2, class_weight="balanced").fit(v_imb, y_bool)
    assert clf_emp.classes_ is not None and np.issubdtype(clf_emp.classes_.dtype, np.bool_)
    assert clf_bal.log_priors_ is not None and clf_emp.log_priors_ is not None
    np.testing.assert_allclose(clf_bal.log_priors_, np.full(2, -np.log(2.0)), atol=1e-12)
    assert clf_emp.log_priors_[0] > clf_emp.log_priors_[1] + 1.5

    # Under extreme OOD static, empirical retreats toward [0.9, 0.1] while balanced retreats toward [0.5, 0.5]
    ood_q = {"c0": Observer(rng.normal(0, 80.0, (16, 4)), "V")}
    p_emp_ood = clf_emp.predict_proba(ood_q).probs[:, 1]
    p_bal_ood = clf_bal.predict_proba(ood_q).probs[:, 1]
    assert float(np.mean(p_bal_ood)) > float(np.mean(p_emp_ood)) + 0.25

    # 2D cov (Gaussian) ForwardRuntime + load_npz parity with bool labels
    p_bool = tmp_path / "clf_bool_2d.npz"
    clf_bal.save_npz(p_bool)
    rt_2d = ForwardRuntime.load(p_bool)
    te_raw = {"c0": v_imb["c0"][:25].data, "c1": v_imb["c1"][:25].data}
    assert clf_bal.infer(te_raw).cov.ndim == 2
    ref_2d = clf_bal.predict_proba(te_raw)
    out_2d = rt_2d.predict_proba(te_raw)
    assert np.issubdtype(out_2d["pred"].dtype, np.bool_)  # type: ignore[union-attr]
    np.testing.assert_allclose(out_2d["probs"], ref_2d.probs, rtol=1e-10, atol=1e-10)
    assert np.array_equal(out_2d["pred"], ref_2d.pred)

    # 3D cov (Student-t) ForwardRuntime + load_npz parity with int labels
    clf_int_t = ClassificationMultiObserver(k=2, student_t_df=4.0, joint=True).fit(v_imb, y_int)
    assert clf_int_t.classes_ is not None and np.issubdtype(clf_int_t.classes_.dtype, np.integer)
    assert clf_int_t.infer(te_raw).cov.ndim == 3
    b_int_dir = tmp_path / "clf_int_3d"
    m_int_path, _ = clf_int_t.export_bundle(b_int_dir)
    rt_3d = ForwardRuntime.load(m_int_path)
    ref_3d = clf_int_t.predict_proba(te_raw)
    out_3d = rt_3d.predict_proba(te_raw)
    assert np.issubdtype(out_3d["pred"].dtype, np.integer)  # type: ignore[union-attr]
    np.testing.assert_allclose(out_3d["probs"], ref_3d.probs, rtol=1e-10, atol=1e-10)
    assert np.array_equal(rt_3d.predict(te_raw), ref_3d.pred)
    clf_int_loaded = ClassificationMultiObserver.load_npz(m_int_path)
    assert np.array_equal(clf_int_loaded.predict(te_raw), ref_3d.pred)


def test_harmonic_lift_moments_monte_carlo_and_ood_damping() -> None:
    """Verify closed-form `harmonic_lift_moments` against 250,000 Monte Carlo draws and under OOD inflation."""
    rng = np.random.default_rng(101)
    m = np.array([[0.65, -0.42], [-1.15, 0.88]], dtype=np.float64)
    a0 = np.array([[0.55, -0.22], [0.18, 0.65]], dtype=np.float64)
    a1 = np.array([[0.35, 0.25], [-0.30, 0.48]], dtype=np.float64)
    cov = np.stack([a0 @ a0.T, a1 @ a1.T], axis=0)

    w_inter = build_harmonic_wavevectors(2, 2, omega0=0.9, include_interactions=True)
    phi_m, phi_c = harmonic_lift_moments(m, cov, harmonics=2, omega0=0.9, include_interactions=True)
    assert phi_m.shape == (2, 2 + 2 * len(w_inter))
    assert phi_c.shape == (2, 2 + 2 * len(w_inter), 2 + 2 * len(w_inter))

    n_mc = 250_000
    for row in range(2):
        draws = m[row][None, :] + rng.normal(size=(n_mc, 2)) @ np.linalg.cholesky(cov[row]).T
        ang = draws @ w_inter.T
        feats_i = np.hstack([draws, np.cos(ang), np.sin(ang)])
        mc_m_i = np.mean(feats_i, axis=0)
        df_i = feats_i - mc_m_i[None, :]
        mc_c_i = (df_i.T @ df_i) / float(n_mc - 1)
        assert float(np.max(np.abs(phi_m[row] - mc_m_i))) < 3.0e-3
        assert float(np.max(np.abs(phi_c[row] - mc_c_i))) < 3.5e-3
        assert float(np.min(np.linalg.eigvalsh(phi_c[row]))) >= -1e-12

    phi_m0, phi_c0 = harmonic_lift_moments(m, cov, harmonics=2, omega0=0.9, include_interactions=False)
    for row in range(2):
        draws = m[row][None, :] + rng.normal(size=(n_mc, 2)) @ np.linalg.cholesky(cov[row]).T
        feats = np.hstack([draws, np.cos(0.9 * draws), np.sin(0.9 * draws), np.cos(1.8 * draws), np.sin(1.8 * draws)])
        mc_mean = np.mean(feats, axis=0)
        df = feats - mc_mean[None, :]
        mc_cov = (df.T @ df) / float(n_mc - 1)
        assert float(np.max(np.abs(phi_m0[row] - mc_mean))) < 3.0e-3
        assert float(np.max(np.abs(phi_c0[row] - mc_cov))) < 3.5e-3
        assert float(np.min(np.linalg.eigvalsh(phi_c[row]))) >= -1e-12

    ood_m, ood_c = harmonic_lift_moments(np.array([[1.5, -2.0]]), np.eye(2) * 1e6, harmonics=3, omega0=1.0)
    assert np.all(np.isfinite(ood_m)) and np.all(np.isfinite(ood_c))
    np.testing.assert_allclose(ood_m[0, 2:], 0.0, atol=1e-15)
    np.testing.assert_allclose(np.diag(ood_c[0])[2:], 0.5, atol=1e-12)


def test_harmonic_supervised_occam_h0_nonlinear_recovery_and_persistence(tmp_path: Path) -> None:
    """`HarmonicSupervisedMultiObserver` recovers `H=0` on linear targets and beats linear EIV on curved targets."""
    rng = np.random.default_rng(202)
    n_tr, n_te = 320, 120
    n = n_tr + n_te
    s = rng.normal(size=(n, 2))
    views = {
        "w0": Observer(s @ np.array([[1.3, -0.4, 0.8], [0.2, 1.2, -0.7]]) + rng.normal(0, 0.22, (n, 3)), "V"),
        "w1": Observer(s @ np.array([[0.9, 0.7, -0.5], [-1.1, 0.4, 0.9]]) + rng.normal(0, 0.22, (n, 3)), "V"),
        "w2": Observer(s @ np.array([[-0.8, 1.1, 0.6], [0.7, -0.9, 1.0]]) + rng.normal(0, 0.22, (n, 3)), "V"),
    }
    tr_views = {k: v[:n_tr] for k, v in views.items()}
    te_single = {"w0": views["w0"][n_tr:]}

    y_curved = 1.8 * np.cos(1.6 * s[:, 0]) - 1.3 * np.sin(1.2 * s[:, 1]) + 0.55 * (s[:, 0] ** 2 - 1.0) + rng.normal(0, 0.12, n)
    lin_sup = SupervisedMultiObserver(k=2, joint=False).fit(tr_views, y_curved[:n_tr], y_units="eV")
    harm_sup = HarmonicSupervisedMultiObserver(k=2, harmonics="auto").fit(tr_views, y_curved[:n_tr], y_units="eV")
    assert harm_sup.harmonics_ >= 2

    y_te = y_curved[n_tr:]
    r2_lin = 1.0 - float(np.mean((lin_sup.predict(te_single).mean[:, 0] - y_te) ** 2) / np.var(y_te))
    r2_harm = 1.0 - float(np.mean((harm_sup.predict(te_single).mean[:, 0] - y_te) ** 2) / np.var(y_te))
    assert r2_harm > 0.88 and (r2_harm - r2_lin) > 0.50

    # MacKay Empirical-Bayes Occam razor selects H == 0 on strictly linear target
    y_linear = 2.1 * s[:, 0] - 1.4 * s[:, 1] + rng.normal(0, 0.20, n)
    harm_lin = HarmonicSupervisedMultiObserver(k=2, harmonics="auto").fit(tr_views, y_linear[:n_tr], y_units="eV")
    assert harm_lin.harmonics_ == 0

    gids = [f"b_{i // 20}" for i in range(n_tr)]
    y_deg = Observer(np.mod(180.0 + 75.0 * np.sin(1.4 * s[:n_tr, 0]), 360.0)[:, None], DEG)
    h_deg = HarmonicSupervisedMultiObserver(k=2, harmonics=2).fit(tr_views, y_deg, groups=gids)
    p_npz = tmp_path / "harm_sup.npz"
    h_deg.save_npz(p_npz)
    h_deg2 = HarmonicSupervisedMultiObserver.load_npz(p_npz)
    te_pair = {"w0": views["w0"][n_tr : n_tr + 12], "w1": views["w1"][n_tr : n_tr + 12]}
    r1, r2 = h_deg.predict(te_pair, ungrouped=True), h_deg2.predict(te_pair, ungrouped=True)
    np.testing.assert_allclose(r1.mean, r2.mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r1.std, r2.std, rtol=1e-12, atol=1e-12)


def test_harmonic_unsupervised_calculus_mar_observed_row_decoder_and_wide_d_gt_n(tmp_path: Path) -> None:
    """Verify `HarmonicMultiObserverCalculus` Occam per-observer H, MAR observed-row decoder, and wide `D >> N`."""
    rng = np.random.default_rng(303)
    n_tr, n_te = 280, 90
    n = n_tr + n_te
    s = rng.normal(size=(n, 2))
    w0 = Observer(s @ np.array([[1.2, -0.3], [0.4, 1.1]]) + rng.normal(0, 0.15, (n, 2)), "mV")
    w1 = Observer(s @ np.array([[-0.9, 0.8], [0.7, 0.9]]) + rng.normal(0, 0.15, (n, 2)), "mV")
    w_nl = Observer(
        np.column_stack([np.cos(1.5 * s[:, 0]) + 0.4 * s[:, 1], np.sin(1.5 * s[:, 1]) - 0.5 * (s[:, 0] ** 2 - 1.0)])
        + rng.normal(0, 0.12, (n, 2)),
        "a.u.",
    )
    tr = {"w0": w0[:n_tr], "w1": w1[:n_tr], "interferometer": w_nl[:n_tr]}
    te = {"w0": w0[n_tr:], "w1": w1[n_tr:]}

    lin_c = MultiObserverCalculus(k=2).fit(tr)
    harm_c = HarmonicMultiObserverCalculus(k=2, harmonics="auto").fit(tr)
    assert harm_c.harmonics_per_observer_["w0"] == 0 and harm_c.harmonics_per_observer_["w1"] == 0
    assert harm_c.harmonics_per_observer_["interferometer"] >= 2

    truth = w_nl[n_tr:].data
    r2_l = 1.0 - float(np.mean((lin_c.reconstruct(te, "interferometer") - truth) ** 2) / np.var(truth))
    pred_h = harm_c.predict_observer(te, "interferometer")
    r2_h = 1.0 - float(np.mean((pred_h.mean - truth) ** 2) / np.var(truth))
    assert r2_h > 0.84 and (r2_h - r2_l) > 0.50

    p_hc = tmp_path / "harm_calc.npz"
    harm_c.save_npz(p_hc)
    harm_c2 = HarmonicMultiObserverCalculus.load_npz(p_hc)
    np.testing.assert_allclose(harm_c2.reconstruct(te, "interferometer"), pred_h.mean, rtol=1e-12, atol=1e-12)

    # MAR observed-row H4 decoder (50% missing rows on nonlinear observer w3)
    s_m = rng.normal(size=(96, 2))
    v1 = s_m @ rng.normal(size=(2, 6)) + 0.10 * rng.normal(size=(96, 6))
    v2 = s_m @ rng.normal(size=(2, 6)) + 0.10 * rng.normal(size=(96, 6))
    v3_true = np.sin(1.4 * s_m[:, :1]) @ np.ones((1, 4)) + 0.6 * (s_m[:, 1:2] ** 2) @ np.ones((1, 4))
    v3_obs = v3_true + 0.08 * rng.normal(size=(96, 4))
    v3_obs[48:] = np.nan
    hc_mar = HarmonicMultiObserverCalculus(k=2, harmonics="auto", nan_policy="marginalize").fit({
        "w1": Observer(v1, "u"),
        "w2": Observer(v2, "u"),
        "w3": Observer(v3_obs, "u", allow_nan=True),
    })
    assert hc_mar.harmonics_per_observer_["w3"] >= 1
    pred_miss = hc_mar.reconstruct({"w1": Observer(v1, "u"), "w2": Observer(v2, "u")}, target="w3")[48:]
    assert 1.0 - float(np.mean((pred_miss - v3_true[48:]) ** 2) / np.var(v3_true[48:])) > 0.78

    # Wide D >> N (D=360, N=180) on HarmonicMultiObserverCalculus + MultiObserverCalculus(max_dim=None vs 'auto')
    s_w = rng.normal(size=(180, 2))
    wide_views = {
        f"raw_{m}": Observer(s_w @ rng.normal(size=(2, 360)) + 0.25 * rng.normal(size=(180, 360)), "raw")
        for m in range(3)
    }
    hc_wide = HarmonicMultiObserverCalculus(k=2, harmonics=1, n_iter=12).fit(wide_views)
    cw_none = MultiObserverCalculus(k=2, max_dim=None, n_iter=10).fit(wide_views)
    cw_auto = MultiObserverCalculus(k=2, max_dim="auto", n_iter=10).fit(wide_views)
    assert hc_wide.predict_observer({"raw_0": wide_views["raw_0"][:15]}, "raw_2").mean.shape == (15, 360)
    assert cw_none.compressed_dims_ == {} and cw_none.audit_ is not None
    assert cw_auto.audit_ is not None and cw_auto.audit_.m_eff == 3


class _DuckSparse2D:
    """Pure-NumPy duck-typed sparse 2D matrix (`toarray`, `tocsc`, `data`, `shape`) for tests."""

    def __init__(self, dense: np.ndarray) -> None:
        self._arr = np.asarray(dense)
        self.shape = self._arr.shape
        self.data = self._arr[self._arr != 0.0]

    def toarray(self) -> np.ndarray:
        return self._arr.copy()

    def tocsc(self) -> "_DuckSparse2D":
        return self

    def __getitem__(self, key: object) -> "_DuckSparse2D":
        return _DuckSparse2D(self._arr[key])  # type: ignore[index]


def test_harmonic_classification_curved_boundaries_occam_imbalance_and_sparse(tmp_path: Path) -> None:
    """Verify `HarmonicClassificationMultiObserver` on curved concentric shells, Occam H=0, imbalance, OOD, and sparse 2D."""
    rng = np.random.default_rng(808)
    n_tr, n_te = 360, 140
    n = n_tr + n_te
    # Concentric 3-shell curved manifold in R^2 where linear LDA collapses to ~chance
    shell = rng.integers(0, 3, size=n)
    radii = np.where(shell == 0, 0.35, np.where(shell == 1, 1.55, 2.85)) + rng.normal(0.0, 0.14, size=n)
    ang = rng.uniform(-np.pi, np.pi, size=n)
    s = np.column_stack([radii * np.cos(ang), radii * np.sin(ang)])
    labels = np.array(["core", "ring", "halo"])[shell]
    gids = [f"donor_{i % 6}" for i in range(n)]

    a0, a1, a2 = [rng.normal(scale=0.6, size=(72, 2)) for _ in range(3)]
    raw_v = [
        s @ a0.T + rng.normal(0.0, 0.25, (n, 72)),
        s @ a1.T + rng.normal(0.0, 0.25, (n, 72)),
        s @ a2.T + rng.normal(0.0, 0.25, (n, 72)),
    ]
    tr_sparse = {f"p{m}": Observer(_DuckSparse2D(raw_v[m][:n_tr]), "log1p_cp10k") for m in range(3)}
    te_sparse = {f"p{m}": Observer(_DuckSparse2D(raw_v[m][n_tr:]), "log1p_cp10k") for m in range(3)}

    lin_clf = ClassificationMultiObserver(k=2, joint=False).fit(tr_sparse, labels[:n_tr], groups=gids[:n_tr])
    harm_clf = HarmonicClassificationMultiObserver(k=2, harmonics="auto", joint=False).fit(
        tr_sparse, labels[:n_tr], groups=gids[:n_tr]
    )
    assert harm_clf.harmonics_ >= 1
    acc_lin = float(np.mean(lin_clf.predict(te_sparse, groups=gids[n_tr:]) == labels[n_tr:]))
    res_h = harm_clf.predict_proba(te_sparse, groups=gids[n_tr:])
    acc_harm = float(np.mean(res_h.pred == labels[n_tr:]))
    assert acc_harm > 0.88 and (acc_harm - acc_lin) > 0.30
    np.testing.assert_allclose(res_h.probs.sum(axis=1), 1.0, atol=1e-12)

    # Save/load roundtrip + OOD retreat toward prior
    p_hclf = tmp_path / "harm_clf.npz"
    harm_clf.save_npz(p_hclf)
    reloaded = HarmonicClassificationMultiObserver.load_npz(p_hclf)
    np.testing.assert_allclose(
        reloaded.predict_proba(te_sparse, groups=gids[n_tr:]).probs, res_h.probs, rtol=1e-11, atol=1e-11
    )
    ood_res = harm_clf.predict_proba({"p0": Observer(rng.normal(0.0, 60.0, (24, 72)), "log1p_cp10k")}, ungrouped=True)
    assert float(np.mean(ood_res.entropy)) > float(np.mean(res_h.entropy)) * 1.5

    # Occam H == 0 on strictly linear Gaussian class-conditional manifolds
    y_lin_cls = np.where(rng.random(240) > 0.35, 10, -5)
    s_lin = np.column_stack([np.where(y_lin_cls == 10, 1.4, -1.4), np.zeros(240)]) + rng.normal(0.0, 0.55, (240, 2))
    v_lin = {f"w{m}": Observer(s_lin @ rng.normal(size=(2, 5)) + rng.normal(0, 0.2, (240, 5)), "V") for m in range(3)}
    hc_lin = HarmonicClassificationMultiObserver(k=2, harmonics="auto", joint=False).fit(v_lin, y_lin_cls)
    assert hc_lin.harmonics_ == 0 and np.issubdtype(hc_lin.classes_.dtype, np.integer)


def test_float_classes_roundtrip_fixed_h_diagnostics_and_eb_two_pass_stability(tmp_path: Path) -> None:
    """Verify float class dtype preservation, fixed-H harmonic CV diagnostics, and two-pass EB cancellation safety."""
    from multiobserver import ForwardRuntime, SupervisedMultiObserver

    rng = np.random.default_rng(919)
    n = 150
    s = rng.normal(size=(n, 2))
    views = {f"v{m}": Observer(s @ rng.normal(size=(2, 4)) + 0.2 * rng.normal(size=(n, 4)), "u") for m in range(3)}
    y_flt = np.where(s[:, 0] > 0.3, 2.5, np.where(s[:, 0] < -0.3, 0.5, 1.5)).astype(np.float64)

    clf_l = ClassificationMultiObserver(k=2).fit(views, y_flt)
    p_l = clf_l.save_npz(tmp_path / "flt_lin.npz")
    assert isinstance(p_l, Path)
    rel_l = ClassificationMultiObserver.load_npz(p_l)
    rt_l = ForwardRuntime.load(p_l)
    assert np.issubdtype(rel_l.classes_.dtype, np.floating)
    assert np.issubdtype(rt_l.predict(views).dtype, np.floating)
    np.testing.assert_allclose(rel_l.classes_, np.array([0.5, 1.5, 2.5]))

    clf_h = HarmonicClassificationMultiObserver(k=2, harmonics=2, joint=False).fit(views, y_flt)
    assert 2 in clf_h.harmonic_evidence_ and np.isfinite(clf_h.harmonic_evidence_[2])
    assert 2 in clf_h.harmonic_loo_r2_ and clf_h.harmonic_loo_r2_[2] > 0.60
    p_h = clf_h.save_npz(tmp_path / "flt_harm.npz")
    assert isinstance(p_h, Path)
    rel_h = HarmonicClassificationMultiObserver.load_npz(p_h)
    assert np.issubdtype(rel_h.classes_.dtype, np.floating)

    # Large constant offset on target y (1e8 + signal) would suffer catastrophic cancellation in one-pass sum_y2 - N*y_bar^2
    y_huge_offset = (1e8 + 2.0 * s[:, 0] + 0.1 * rng.normal(size=n))[:, None]
    hsup_off = HarmonicSupervisedMultiObserver(k=2, harmonics=1, joint=False).fit(views, y_huge_offset, y_units="m")
    pred_off = hsup_off.predict(views).mean[:, 0]
    assert 1.0 - float(np.mean((pred_off - y_huge_offset[:, 0]) ** 2) / np.var(y_huge_offset[:, 0])) > 0.85
    p_s = SupervisedMultiObserver(k=2, joint=False).fit(views, y_huge_offset, y_units="m").save_npz(tmp_path / "sup_p.npz")
    assert isinstance(p_s, Path)

