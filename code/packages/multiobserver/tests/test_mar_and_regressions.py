"""Tests for Rubin MAR `nan_policy='marginalize'` and all 7 multi-observer regression cases."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from multiobserver import (
    DEG,
    ClassificationMultiObserver,
    ForwardRuntime,
    HarmonicMultiObserverCalculus,
    HarmonicSupervisedMultiObserver,
    Linear,
    MultiObserverCalculus,
    Observer,
    SupervisedMultiObserver,
    audit_observers,
)
from multiobserver.backend import NumPyBackend

try:
    import torch as _torch
except ImportError:
    _torch = None  # type: ignore[assignment]


def _make_mar_panel(seed: int = 2026, n: int = 240, k: int = 2):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(n, k))
    a0 = np.array([[1.4, -0.5], [0.8, 1.2], [-1.1, 0.7], [0.6, -1.3]])
    a1 = np.array([[-0.9, 1.1], [1.3, 0.4], [0.7, -1.2], [-1.0, -0.6]])
    a2 = np.array([[1.0, 0.9], [-1.2, 0.8], [0.5, -1.1], [0.9, -0.4]])
    views = {
        "w0": 3.0 + s @ a0.T + rng.normal(0.0, 0.20, (n, 4)),
        "w1": -2.0 + s @ a1.T + rng.normal(0.0, 0.22, (n, 4)),
        "w2": 1.5 + s @ a2.T + rng.normal(0.0, 0.18, (n, 4)),
    }
    y_reg = 5.0 + s @ np.array([[2.4], [-1.7]]) + rng.normal(0.0, 0.15, (n, 1))
    y_cls = np.where(s[:, 0] - 0.8 * s[:, 1] > 0.0, "high", "low")
    return s, views, y_reg, y_cls


def test_mar_subset_equivalence_prior_limit_and_partial_dropout(tmp_path: Path) -> None:
    """Verify Rubin MAR across `audit_observers`, `MultiObserverCalculus` (single & hier),
    `SupervisedMultiObserver`, `ClassificationMultiObserver`, `Harmonic*`, and `ForwardRuntime`."""
    rng = np.random.default_rng(303)
    s, views, y_reg, y_cls = _make_mar_panel(202, n=240, k=2)
    units = {k: "V" for k in views}
    tr = {k: v[:180] for k, v in views.items()}
    te_omit = {"w0": views["w0"][180:210], "w1": views["w1"][180:210]}
    te_nan_w2 = {**te_omit, "w2": np.full_like(views["w2"][180:210], np.nan)}

    # 1. audit_observers under MAR
    tr_aud = {k: v.copy() for k, v in tr.items()}
    tr_aud["w0"][rng.random(tr_aud["w0"].shape) < 0.15] = np.nan
    rep_mar = audit_observers(tr_aud, units=units, nan_policy="marginalize")
    assert rep_mar.m_eff == 3 and rep_mar.identifiable

    # 2. Single-level & hierarchical MultiObserverCalculus + ForwardRuntime + zero-info prior limit
    calc = MultiObserverCalculus(k=2, nan_policy="marginalize").fit(tr, units=units)
    r_omit, r_marg = calc.infer(te_omit), calc.infer(te_nan_w2)
    np.testing.assert_allclose(r_marg.latent, r_omit.latent, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_marg.std, r_omit.std, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r_marg.ood_inflation, r_omit.ood_inflation, rtol=1e-12, atol=1e-12)

    r_prior = calc.infer({k: np.full((4, 4), np.nan) for k in ("w0", "w1")})
    np.testing.assert_allclose(r_prior.latent, np.zeros((4, 2)), atol=1e-12)
    np.testing.assert_allclose(r_prior.cov, np.broadcast_to(np.eye(2), (4, 2, 2)), atol=1e-12)
    np.testing.assert_allclose(r_prior.ood_inflation, np.ones(4), atol=1e-12)

    m_calc, _ = calc.export_bundle(tmp_path / "b_calc")
    rt_calc = ForwardRuntime.load(m_calc)
    np.testing.assert_allclose(rt_calc.infer(te_nan_w2)["latent"], r_omit.latent, rtol=1e-12, atol=1e-12)

    gids = [f"grp_{i % 6}" for i in range(240)]
    ang = (np.rad2deg(np.arctan2(s[:, 1], s[:, 0])) + rng.normal(0.0, 4.0, 240)) % 360.0
    ang_v = np.column_stack([ang, s[:, 0] * 1.4 + rng.normal(0.0, 0.2, 240)])
    ang_v[rng.random(ang_v.shape) < 0.12] = np.nan
    calc_h = MultiObserverCalculus(k=2, nan_policy="marginalize", n_iter=25).fit(
        {"ang": ang_v[:180], "w1": tr_aud["w1"], "w2": tr["w2"]},
        units={"ang": [DEG, Linear("m")], "w1": "V", "w2": "V"},
        groups=gids[:180],
    )
    mh_omit = calc_h.infer({"ang": ang_v[180:210], "w1": views["w1"][180:210]}, groups=gids[180:210])
    mh_marg = calc_h.infer(
        {"ang": ang_v[180:210], "w1": views["w1"][180:210], "w2": np.full((30, 4), np.nan)},
        groups=gids[180:210],
    )
    np.testing.assert_allclose(mh_marg.latent, mh_omit.latent, rtol=1e-11, atol=1e-11)
    p_ch = tmp_path / "calc_h.npz"
    calc_h.save_npz(p_ch)
    np.testing.assert_allclose(
        ForwardRuntime.load(p_ch).infer({"ang": ang_v[180:210], "w1": views["w1"][180:210]}, groups=gids[180:210])["latent"],
        mh_omit.latent,
        rtol=1e-11,
        atol=1e-11,
    )

    # 3. Supervised (Gaussian & Student-t), Classification, HarmonicSupervised & HarmonicCalculus + ForwardRuntime
    sup = SupervisedMultiObserver(k=2, joint=False, nan_policy="marginalize").fit(tr, y_reg[:180], units=units, y_units="m")
    p_omit, p_marg = sup.predict(te_omit), sup.predict(te_nan_w2)
    np.testing.assert_allclose(p_marg.mean, p_omit.mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p_marg.std, p_omit.std, rtol=1e-12, atol=1e-12)
    m_sup, _ = sup.export_bundle(tmp_path / "b_sup")
    np.testing.assert_allclose(ForwardRuntime.load(m_sup).predict(te_nan_w2)["mean"], p_omit.mean, rtol=1e-12, atol=1e-12)

    sup_t = SupervisedMultiObserver(k=2, joint=False, student_t_df=4.0, nan_policy="marginalize").fit(tr, y_reg[:180], units=units, y_units="m")
    np.testing.assert_allclose(sup_t.predict(te_nan_w2).mean, sup_t.predict(te_omit).mean, rtol=1e-11, atol=1e-11)

    clf = ClassificationMultiObserver(k=2, nan_policy="marginalize").fit(tr, y_cls[:180], units=units)
    c_omit, c_marg = clf.predict_proba(te_omit), clf.predict_proba(te_nan_w2)
    np.testing.assert_allclose(c_marg.probs, c_omit.probs, rtol=1e-12, atol=1e-12)
    m_clf, _ = clf.export_bundle(tmp_path / "b_clf")
    np.testing.assert_allclose(ForwardRuntime.load(m_clf).predict_proba(te_nan_w2)["probs"], c_omit.probs, rtol=1e-12, atol=1e-12)

    hsup = HarmonicSupervisedMultiObserver(k=2, harmonics=1, nan_policy="marginalize").fit(tr, y_reg[:180], units=units, y_units="m")
    np.testing.assert_allclose(hsup.predict(te_nan_w2).mean, hsup.predict(te_omit).mean, rtol=1e-12, atol=1e-12)
    hcalc = HarmonicMultiObserverCalculus(k=2, harmonics=1, nan_policy="marginalize").fit(tr, units=units)
    np.testing.assert_allclose(hcalc.predict_observer(te_nan_w2, "w1").mean, hcalc.predict_observer(te_omit, "w1").mean, rtol=1e-12, atol=1e-12)

    # 4. Partial channel dropout on +4.5 sigma state beats mean-fill and widens posterior std monotonically
    s_ext = np.tile(np.array([[4.5, -3.5]]), (36, 1))
    y_ext = 5.0 + s_ext @ np.array([[2.4], [-1.7]])
    w0_f = 3.0 + s_ext @ np.array([[1.4, -0.5], [0.8, 1.2], [-1.1, 0.7], [0.6, -1.3]]).T + rng.normal(0, 0.15, (36, 4))
    w1_f = -2.0 + s_ext @ np.array([[-0.9, 1.1], [1.3, 0.4], [0.7, -1.2], [-1.0, -0.6]]).T + rng.normal(0, 0.15, (36, 4))
    w0_p = w0_f.copy()
    w0_p[:, 1:] = np.nan
    w0_fill = w0_p.copy()
    w0_fill[:, 1:] = tr["w0"].mean(axis=0)[1:]
    assert sup.calculus_ is not None
    i_full = sup.calculus_.infer({"w0": w0_f, "w1": w1_f}, ood_scale=False)
    i_part = sup.calculus_.infer({"w0": w0_p, "w1": w1_f}, ood_scale=False)
    i_none = sup.calculus_.infer({"w0": np.full_like(w0_f, np.nan), "w1": w1_f}, ood_scale=False)
    assert np.all(i_full.std < i_part.std - 1e-4) and np.all(i_part.std < i_none.std - 1e-4)
    rmse_m = float(np.sqrt(np.mean((y_ext - sup.predict({"w0": w0_p, "w1": w1_f}).mean) ** 2)))
    rmse_f = float(np.sqrt(np.mean((y_ext - sup.predict({"w0": w0_fill, "w1": w1_f}).mean) ** 2)))
    assert rmse_m < 0.35 * rmse_f


def test_reg1_max_dim_auto_preserves_sub1pct_shared_modes_beyond_pc64_and_uncaps_k() -> None:
    """Regression #1: Sub-1% shared signal beyond PC #64 is preserved by cross-observer CCA compression, and k > 64 works."""
    rng = np.random.default_rng(1001)
    n_tr, n_te, d_hi, k_true = 340, 90, 180, 3
    n = n_tr + n_te
    s = rng.normal(size=(n, k_true))
    y_target = s @ np.array([[2.5], [-1.8], [1.4]]) + rng.normal(0.0, 0.1, (n, 1))
    views = {}
    for name in ("w1", "w2", "w3"):
        q_full, _ = np.linalg.qr(rng.normal(size=(d_hi, 90)))
        priv = rng.normal(scale=4.0, size=(n, 80)) @ q_full[:, :80].T
        sig = (s * 2.0) @ q_full[:, 80 : 80 + k_true].T
        views[name] = Observer(sig + priv + rng.normal(scale=0.05, size=(n, d_hi)), "V")

    tr = {k: v[:n_tr] for k, v in views.items()}
    te = {"w1": views["w1"][n_tr:], "w2": views["w2"][n_tr:]}
    truth_y = y_target[n_tr:]
    for md in ("auto", 16):
        sup = SupervisedMultiObserver(k=k_true, joint=False, max_dim=md, n_iter=30).fit(tr, Observer(y_target[:n_tr], "m"))
        pred_y = sup.predict(te).mean
        r2 = 1.0 - float(np.sum((truth_y - pred_y) ** 2) / np.sum((truth_y - truth_y.mean(0)) ** 2))
        assert r2 > 0.85, f"max_dim={md!r} wiped out sub-1% shared signal (R^2={r2:.3f})"

    s_big = rng.normal(size=(300, 70))
    v_big = {
        f"b{m}": Observer(s_big @ rng.normal(scale=1.0 / np.sqrt(70), size=(70, 150)) + rng.normal(0, 0.15, (300, 150)), "u")
        for m in range(3)
    }
    assert MultiObserverCalculus(k=70, max_dim="auto", n_iter=12).fit(v_big).k_ == 70


def test_reg2_student_t_fit_per_row_cov_ood_inflation_and_agreed_extremes() -> None:
    """Regression #2: Student-t `.fit()` outlier resistance, 3D `cov`, active `ood_inflation`, and unshrunk `10-sigma` extremes."""
    rng = np.random.default_rng(2002)
    n_tr, n_te, k, d = 280, 70, 2, 24
    s_tr, s_te = rng.normal(size=(n_tr, k)), rng.normal(size=(n_te, k))
    a_true = [rng.normal(scale=0.9, size=(d, k)) for _ in range(3)]
    tr_clean = {f"w{m}": s_tr @ a_true[m].T + rng.normal(0, 0.2, (n_tr, d)) for m in range(3)}
    tr_corrupt = {k_n: v.copy() for k_n, v in tr_clean.items()}
    tr_corrupt["w0"][:12] += rng.normal(0, 250.0, (12, d))
    tr_corrupt["w1"][12:24] += rng.normal(0, 250.0, (12, d))
    units = {f"w{m}": "m3/s" for m in range(3)}

    calc_g = MultiObserverCalculus(k=k, student_t_df=None, n_iter=35).fit(tr_corrupt, units=units)
    calc_t = MultiObserverCalculus(k=k, student_t_df=4.0, n_iter=35).fit(tr_corrupt, units=units)
    te_clean = {f"w{m}": s_te @ a_true[m].T + rng.normal(0, 0.2, (n_te, d)) for m in range(3)}
    truth_w2 = s_te @ a_true[2].T
    r2_g = 1.0 - float(np.sum((truth_w2 - calc_g.reconstruct({"w0": te_clean["w0"], "w1": te_clean["w1"]}, "w2")) ** 2) / np.sum(truth_w2**2))
    r2_t = 1.0 - float(np.sum((truth_w2 - calc_t.reconstruct({"w0": te_clean["w0"], "w1": te_clean["w1"]}, "w2")) ** 2) / np.sum(truth_w2**2))
    assert r2_t > 0.88 and r2_t > r2_g + 0.25

    y_tr = s_tr[:, 0] * 3.0 - s_tr[:, 1] * 1.5 + rng.normal(0, 0.15, n_tr)
    sup_t = SupervisedMultiObserver(k=k, joint=False, student_t_df=4.0).fit(tr_clean, y_tr, units=units, y_units="m")
    clf_t = ClassificationMultiObserver(k=k, joint=False, student_t_df=4.0).fit(tr_clean, (s_tr[:, 0] > 0.0).astype(int), units=units)

    te_mixed = {k_n: te_clean[k_n].copy() for k_n in ("w0", "w1")}
    te_mixed["w0"][10:20] += 25.0
    inf_m = sup_t.infer(te_mixed)
    assert inf_m.cov.ndim == 3 and inf_m.cov.shape == (n_te, k, k)
    assert float(np.median(inf_m.ood_inflation[10:20])) > 2.0 * float(np.median(inf_m.ood_inflation[:10]))
    pred_m = sup_t.predict(te_mixed)
    assert float(np.median(pred_m.std[10:20, 0])) > 1.5 * float(np.median(pred_m.std[:10, 0]))
    assert float(np.median(clf_t.predict_proba(te_mixed).ood_inflation[10:20])) > 2.0 * float(np.median(inf_m.ood_inflation[:10]))

    s_flood = np.array([[10.0, -8.0]] * 25)
    flood_obs = {f"w{m}": s_flood @ a_true[m].T + rng.normal(0, 0.85, (25, d)) for m in range(2)}
    pred_flood = sup_t.predict(flood_obs)
    assert float(np.abs(np.mean(pred_flood.mean[:, 0]) - 42.0) / 42.0) < 0.15


def test_reg3_ood_on_manifold_extrapolation_in_high_d_and_harmonic_no_wrap() -> None:
    """Regression #3: 6-sigma on-manifold shift is not drowned in D_O=150 residuals, and Harmonic OOD does not wrap."""
    rng = np.random.default_rng(3003)
    s_tr = rng.normal(size=(280, 2))
    a0, a1, a2 = [rng.normal(scale=0.8, size=(75, 2)) for _ in range(3)]
    calc = MultiObserverCalculus(k=2).fit({
        "s0": Observer(s_tr @ a0.T + rng.normal(0, 0.3, (280, 75)), "V"),
        "s1": Observer(s_tr @ a1.T + rng.normal(0, 0.3, (280, 75)), "V"),
        "s2": Observer(s_tr @ a2.T + rng.normal(0, 0.3, (280, 75)), "V"),
    })
    s_id, s_ext = rng.normal(size=(30, 2)), np.full((30, 2), 6.0)
    inf_id = calc.infer({"s0": s_id @ a0.T + rng.normal(0, 0.3, (30, 75)), "s1": s_id @ a1.T + rng.normal(0, 0.3, (30, 75))})
    inf_ext = calc.infer({"s0": s_ext @ a0.T + rng.normal(0, 0.3, (30, 75)), "s1": s_ext @ a1.T + rng.normal(0, 0.3, (30, 75))})
    assert float(np.median(inf_ext.ood_inflation)) > 2.5
    assert float(np.median(inf_ext.ood_inflation)) > 2.2 * float(np.median(inf_id.ood_inflation))

    s1 = rng.normal(size=(300, 1))
    b0, b1, b2 = np.array([[1.2, -0.8, 0.6]]), np.array([[-0.9, 1.1, 0.7]]), np.array([[0.8, 0.9, -1.0]])
    vh = {
        "w0": Observer(s1 @ b0 + rng.normal(0, 0.1, (300, 3)), "m"),
        "w1": Observer(s1 @ b1 + rng.normal(0, 0.1, (300, 3)), "m"),
        "w2": Observer(s1 @ b2 + rng.normal(0, 0.1, (300, 3)), "m"),
    }
    yh = 2.5 * s1[:, 0] + 0.6 * np.sin(1.2 * s1[:, 0]) + rng.normal(0, 0.08, 300)
    h_sup = HarmonicSupervisedMultiObserver(k=1, harmonics=2).fit(vh, yh, y_units="m3/s")
    grid_ext = np.linspace(8.0, 16.0, 40)[:, None]
    pred_ext = h_sup.predict({"w0": grid_ext @ b0, "w1": grid_ext @ b1})
    assert np.all(np.diff(pred_ext.mean[:, 0]) > 0.0)
    pred_id = h_sup.predict({"w0": np.zeros((5, 3)), "w1": np.zeros((5, 3))})
    assert float(np.mean(pred_ext.std)) > 2.0 * float(np.mean(pred_id.std))

    hc = HarmonicMultiObserverCalculus(k=1, harmonics=2).fit({
        "w0": vh["w0"],
        "w1": vh["w1"],
        "curved": Observer(2.5 * s1 + 0.7 * np.sin(1.3 * s1) + rng.normal(0, 0.08, (300, 1)), "m3/s"),
    })
    assert np.all(np.diff(hc.predict_observer({"w0": grid_ext @ b0, "w1": grid_ext @ b1}, "curved").mean[:, 0]) > 0.0)


def test_reg4_reg5_and_reg6_audit_deploy_negative_periodic_and_joint_target_hygiene(tmp_path: Path) -> None:
    """Regressions #4, #5, #6: sorted/low-D `audit_observers`, `ForwardRuntime` negative `Periodic` & `Classification`,
    and `joint=True` target `y` excluded from `audit_` & `observer_names_`."""
    rng = np.random.default_rng(4004)
    # Reg #4: 5-D clone pair with default k_shared=8 (> D_m=5) + regime-sorted split invariance
    s4 = rng.normal(size=(360, 2))
    c_noise = rng.normal(scale=0.9, size=(360, 5))
    rep_low = audit_observers({
        "w0": Observer(s4 @ rng.normal(size=(2, 5)) + c_noise + rng.normal(0, 0.1, (360, 5)), "V"),
        "w1": Observer(s4 @ rng.normal(size=(2, 5)) + c_noise + rng.normal(0, 0.1, (360, 5)), "V"),
        "w2": Observer(s4 @ rng.normal(size=(2, 5)) + rng.normal(0, 0.4, (360, 5)), "V"),
    })
    assert rep_low.m_eff == 2 and rep_low.max_residual_rho > 0.60

    s_sort = np.vstack([rng.normal(-4.0, 0.8, (180, 2)), rng.normal(+4.0, 0.8, (180, 2))])
    g_p = rng.normal(scale=1.1, size=(360, 6))
    b_l = [rng.normal(size=(6, 2)) for _ in range(3)]
    sv = {
        "w0": Observer(s_sort @ b_l[0].T + g_p + rng.normal(0, 0.25, (360, 6)), "u"),
        "w1": Observer(s_sort @ b_l[1].T + g_p + rng.normal(0, 0.25, (360, 6)), "u"),
        "w2": Observer(s_sort @ b_l[2].T + rng.normal(0, 0.25, (360, 6)), "u"),
    }
    perm = rng.permutation(360)
    assert audit_observers(sv, k_shared=2, allow_monotonic=True).m_eff == audit_observers(
        {k: Observer(v.data[perm], "u") for k, v in sv.items()}, k_shared=2, allow_monotonic=True
    ).m_eff == 2

    # Reg #5: ForwardRuntime negative Periodic angles (-25 deg, NOT +335 deg) + Classification archive
    lin_s = rng.normal(size=(190, 2))
    w0 = Observer(lin_s @ np.array([[1.3, -0.5, 0.8], [0.4, 1.1, -0.6]]) + rng.normal(0, 0.15, (190, 3)), "V")
    w1 = Observer(lin_s @ np.array([[-0.7, 1.2, 0.5], [0.9, -0.4, 1.0]]) + rng.normal(0, 0.15, (190, 3)), "V")
    w_deg = Observer(-25.0 + 18.0 * lin_s[:, :1] + rng.normal(0, 2.0, (190, 1)), DEG)
    te_w, te_raw = {"w0": w0[150:], "w1": w1[150:]}, {"w0": w0[150:].data, "w1": w1[150:].data}

    c_deg = MultiObserverCalculus(k=2).fit({"w0": w0[:150], "w1": w1[:150], "ang": w_deg[:150]})
    p_cd = tmp_path / "c_deg.npz"
    c_deg.save_npz(p_cd)
    ref_ang = c_deg.reconstruct(te_w, "ang")
    assert np.any(ref_ang < -5.0)
    np.testing.assert_allclose(ForwardRuntime.load(p_cd).reconstruct(te_raw, "ang"), ref_ang, rtol=1e-10, atol=1e-10)

    sup_d = SupervisedMultiObserver(k=2, joint=False).fit({"w0": w0[:150], "w1": w1[:150]}, w_deg[:150])
    p_sd = tmp_path / "s_deg.npz"
    sup_d.save_npz(p_sd)
    np.testing.assert_allclose(ForwardRuntime.load(p_sd).predict(te_raw)["mean"], sup_d.predict(te_w).mean, rtol=1e-10, atol=1e-10)

    clf_d = ClassificationMultiObserver(k=2).fit({"w0": w0[:150], "w1": w1[:150], "ang": w_deg[:150]}, np.where(lin_s[:150, 0] > 0.0, "flood", "normal"))
    p_cl = tmp_path / "clf_d.npz"
    clf_d.save_npz(p_cl)
    rt_cl = ForwardRuntime.load(p_cl)
    ref_cl = clf_d.predict_proba(te_w)
    np.testing.assert_allclose(rt_cl.predict_proba(te_raw)["probs"], ref_cl.probs, rtol=1e-10, atol=1e-10)
    assert np.array_equal(rt_cl.predict(te_raw), ref_cl.pred)

    # Reg #6: joint=True with M=2 input observers must NOT count target y as a 3rd observer
    v2 = {"w1": w0[:160], "w2": w1[:160]}
    y2 = Observer(lin_s[:160] @ np.array([[1.5], [-0.9]]) + rng.normal(0, 0.1, (160, 1)), "m")
    yc2 = np.where(lin_s[:160, 0] > 0.0, "A", "B")
    for est in (
        SupervisedMultiObserver(k=2, joint=True).fit(v2, y2),
        ClassificationMultiObserver(k=1, joint=True).fit(v2, yc2),
        HarmonicSupervisedMultiObserver(k=2, joint=True, harmonics=1).fit(v2, y2),
    ):
        assert est.audit_ is not None and est.calculus_ is not None
        assert est.audit_.n_observers == 2 and est.audit_.m_eff <= 2
        assert est.calculus_.observer_names_ == ("w1", "w2")


def test_reg7_op3_rowwise_mar_view_compressor_and_torch_backend_clone_bool() -> None:
    """Regression #7: High-D (`D=240, N=100`) 3-observer panel where one observer has 1 all-NaN row and
    another has 4 all-NaN rows (`nan_policy='marginalize'`, `student_t_df=4.0`) compresses ALL 3 observers
    during both `k=3` fit and `k=None` (`select_k_loo_r2`), and `clone` preserves `bool` masks."""
    rng = np.random.default_rng(7007)
    n, d, k_true = 100, 240, 3
    s = rng.normal(size=(n, k_true))
    a_mats = [rng.normal(scale=1.0 / np.sqrt(k_true), size=(d, k_true)) for _ in range(3)]
    raw0 = s @ a_mats[0].T + rng.normal(0.0, 0.20, (n, d))
    raw1 = s @ a_mats[1].T + rng.normal(0.0, 0.20, (n, d))
    raw2 = s @ a_mats[2].T + rng.normal(0.0, 0.20, (n, d))
    raw0[7, :] = np.nan
    raw1[[3, 19, 55, 82], :] = np.nan

    panel = {
        "o0": Observer(raw0, "V", allow_nan=True),
        "o1": Observer(raw1, "V", allow_nan=True),
        "o2": Observer(raw2, "V"),
    }

    nb = NumPyBackend()
    b_mask = np.array([True, False, True], dtype=bool)
    assert nb.clone(b_mask).dtype == np.bool_

    devices = [None]
    if _torch is not None:
        from multiobserver.backend.torch_ops import TorchBackend

        tb = TorchBackend("torch-cpu")
        assert tb.clone(_torch.tensor([True, False], dtype=_torch.bool)).dtype == _torch.bool
        assert tb.clone(b_mask).dtype == _torch.bool
        devices.append("torch-cpu")
        if _torch.cuda.is_available():
            devices.append("cuda")

    for dev in devices:
        calc_k3 = MultiObserverCalculus(
            k=k_true, nan_policy="marginalize", student_t_df=4.0, n_iter=20, device=dev
        ).fit(panel)
        assert set(calc_k3.compressed_dims_.keys()) == {"o0", "o1", "o2"}
        assert all(r < d for r in calc_k3.compressed_dims_.values())
        rec2 = calc_k3.reconstruct({"o0": panel["o0"], "o1": panel["o1"]}, target="o2")
        truth2 = s @ a_mats[2].T
        assert 1.0 - float(np.sum((truth2 - rec2) ** 2) / np.sum(truth2**2)) > 0.80

        calc_auto = MultiObserverCalculus(
            k=None,
            k_candidates=[1, 2, 3, 4, 5],
            nan_policy="marginalize",
            student_t_df=4.0,
            n_iter=20,
            device=dev,
        ).fit(panel)
        assert set(calc_auto.compressed_dims_.keys()) == {"o0", "o1", "o2"}
        assert calc_auto.k_ == k_true
