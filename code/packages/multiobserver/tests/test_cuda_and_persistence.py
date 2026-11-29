"""Cross-package `.npz` persistence compatibility, `ForwardRuntime`, and live CUDA GPU parity suite."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

try:
    import torch
    HAS_CUDA = bool(torch.cuda.is_available())
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_CUDA = False

import multiobserver as mo


def _synth_panel(
    n: int = 300, k: int = 3, d: int = 6, n_groups: int = 0, seed: int = 7
) -> tuple[dict[str, np.ndarray], np.ndarray, list[str] | None]:
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(n, k))
    groups = [f"grp_{i % n_groups}" for i in range(n)] if n_groups > 0 else None
    if n_groups > 0:
        g_shift = rng.normal(scale=0.6, size=(n_groups, k))
        for i in range(n):
            s[i] += g_shift[i % n_groups]
    views: dict[str, np.ndarray] = {}
    for m, name in enumerate(("w1", "w2", "w3")):
        a_m = rng.normal(scale=0.9, size=(d, k))
        x_m = s @ a_m.T + rng.normal(scale=0.22 + 0.06 * m, size=(n, d))
        if n_groups > 0:
            priv_b = rng.normal(scale=1.0, size=(n_groups, d))
            for i in range(n):
                x_m[i] += priv_b[i % n_groups]
        views[name] = x_m
    return views, s, groups


def _rewrite_legacy_model_type(src_npz: Path, dst_npz: Path, legacy_type: str) -> Path:
    import json

    with np.load(src_npz, allow_pickle=False) as zf:
        arrays = {k: zf[k] for k in zf.files}
    meta = json.loads(bytes(arrays["__meta_utf8__"]).decode("utf-8"))
    meta["model_type"] = legacy_type
    arrays["__meta_utf8__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    np.savez_compressed(dst_npz, **arrays)
    return dst_npz


def test_npz_persistence_and_forward_runtime_compatibility(tmp_path: Path) -> None:
    """Fit `multiobserver` estimators on CPU, `.save_npz()`, and verify exact parity when loaded
    via `multiobserver.*.load_npz()`, legacy `model_type` archives, and `ForwardRuntime.load()`."""
    rng = np.random.default_rng(404)
    n_tr, n_te, d_hi = 120, 24, 96
    n = n_tr + n_te
    gids = [f"g_{i // 12}" for i in range(n)]
    s = rng.normal(size=(n, 2))
    v0 = s @ rng.normal(size=(2, d_hi)) + rng.normal(0, 0.25, (n, d_hi))
    v1 = s @ rng.normal(size=(2, 5)) + rng.normal(0, 0.25, (n, 5))
    v2 = np.mod(s[:, :1] * 40.0 + rng.normal(0, 4.0, (n, 1)), 360.0)

    mo_tr = {"v0": mo.Observer(v0[:n_tr], "u0"), "v1": mo.Observer(v1[:n_tr], "u1"), "v2": mo.Observer(v2[:n_tr], mo.DEG)}
    mo_te = {"v0": mo.Observer(v0[n_tr:], "u0"), "v2": mo.Observer(v2[n_tr:], mo.DEG)}
    raw_te = {"v0": v0[n_tr:], "v2": v2[n_tr:]}

    # 1. MultiObserverCalculus + legacy archive header + ForwardRuntime
    p_calc = tmp_path / "mo_calc.npz"
    c_mo = mo.MultiObserverCalculus(k=2, n_iter=25).fit(mo_tr, groups=gids[:n_tr])
    c_mo.save_npz(p_calc)
    p_calc_leg = _rewrite_legacy_model_type(p_calc, tmp_path / "mw_calc.npz", "MultiWitnessCalculus")
    ref_rec = c_mo.reconstruct(mo_te, "v1", groups=gids[n_tr:])
    np.testing.assert_allclose(mo.MultiObserverCalculus.load_npz(p_calc).reconstruct(mo_te, "v1", groups=gids[n_tr:]), ref_rec, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(mo.MultiObserverCalculus.load_npz(p_calc_leg).reconstruct(mo_te, "v1", groups=gids[n_tr:]), ref_rec, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(mo.ForwardRuntime.load(p_calc_leg).reconstruct(raw_te, "v1", groups=gids[n_tr:]), ref_rec, rtol=1e-11, atol=1e-11)

    # 2. SupervisedMultiObserver (Periodic RAD target) + ForwardRuntime
    p_sup = tmp_path / "mo_sup.npz"
    y_ang = np.arctan2(s[:n_tr, 1], s[:n_tr, 0])[:, None]
    s_mo = mo.SupervisedMultiObserver(k=2, joint=False, n_iter=25).fit(mo_tr, mo.Observer(y_ang, mo.RAD), groups=gids[:n_tr])
    s_mo.save_npz(p_sup)
    p_sup_leg = _rewrite_legacy_model_type(p_sup, tmp_path / "mw_sup.npz", "SupervisedMultiWitness")
    pr_ref = s_mo.predict(mo_te, groups=gids[n_tr:])
    pr_mo = mo.SupervisedMultiObserver.load_npz(p_sup_leg).predict(mo_te, groups=gids[n_tr:])
    pr_rt: Any = mo.ForwardRuntime.load(p_sup_leg).predict(raw_te, groups=gids[n_tr:])
    np.testing.assert_allclose(pr_mo.mean, pr_ref.mean, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(pr_mo.std, pr_ref.std, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(pr_rt["mean"], pr_ref.mean, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(pr_rt["std"], pr_ref.std, rtol=1e-11, atol=1e-11)

    # 3. ClassificationMultiObserver + ForwardRuntime
    p_clf = tmp_path / "mo_clf.npz"
    cl_mo = mo.ClassificationMultiObserver(k=2, joint=True, n_iter=25).fit(mo_tr, np.where(s[:n_tr, 0] > 0.0, "positive", "negative"), groups=gids[:n_tr])
    cl_mo.save_npz(p_clf)
    p_clf_leg = _rewrite_legacy_model_type(p_clf, tmp_path / "mw_clf.npz", "ClassificationMultiWitness")
    cr_ref, cr_mo = cl_mo.predict_proba(mo_te, groups=gids[n_tr:]), mo.ClassificationMultiObserver.load_npz(p_clf_leg).predict_proba(mo_te, groups=gids[n_tr:])
    cr_rt = mo.ForwardRuntime.load(p_clf_leg).predict_proba(raw_te, groups=gids[n_tr:])
    np.testing.assert_allclose(cr_mo.probs, cr_ref.probs, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(cr_rt["probs"], cr_ref.probs, rtol=1e-11, atol=1e-11)
    assert np.array_equal(cr_mo.pred, cr_ref.pred) and np.array_equal(cr_rt["pred"], cr_ref.pred)

    # 4. HarmonicSupervisedMultiObserver & HarmonicMultiObserverCalculus
    p_hs, p_hc = tmp_path / "mo_hsup.npz", tmp_path / "mo_hcalc.npz"
    y_h = (np.cos(1.3 * s[:n_tr, 0]) + 0.5 * s[:n_tr, 1])[:, None]
    hs_mo = mo.HarmonicSupervisedMultiObserver(k=2, harmonics="auto", n_iter=20).fit(mo_tr, y_h, y_units="bar", groups=gids[:n_tr])
    hs_mo.save_npz(p_hs)
    p_hs_leg = _rewrite_legacy_model_type(p_hs, tmp_path / "mw_hsup.npz", "HarmonicSupervisedMultiWitness")
    np.testing.assert_allclose(mo.HarmonicSupervisedMultiObserver.load_npz(p_hs_leg).predict(mo_te, groups=gids[n_tr:]).mean, hs_mo.predict(mo_te, groups=gids[n_tr:]).mean, rtol=1e-11, atol=1e-11)
    hc_mo = mo.HarmonicMultiObserverCalculus(k=2, harmonics=1, n_iter=20).fit(mo_tr, groups=gids[:n_tr])
    hc_mo.save_npz(p_hc)
    p_hc_leg = _rewrite_legacy_model_type(p_hc, tmp_path / "mw_hcalc.npz", "HarmonicMultiWitnessCalculus")
    np.testing.assert_allclose(mo.HarmonicMultiObserverCalculus.load_npz(p_hc_leg).reconstruct(mo_te, "v1", groups=gids[n_tr:]), hc_mo.reconstruct(mo_te, "v1", groups=gids[n_tr:]), rtol=1e-11, atol=1e-11)

    # 5. MultiObserverStructure
    p_st = tmp_path / "mo_struct.npz"
    z0 = np.concatenate([rng.normal(loc=0.7 * g, scale=0.4 + 0.4 * g, size=30) for g in range(4)])
    z1 = 1.2 * z0 + rng.normal(0, 0.5, 120)
    z_m = np.column_stack([z0, z1, -0.9 * z1 + rng.normal(0, 0.5, 120)])
    st_g = [f"e{g}" for g in range(4) for _ in range(30)]
    st_mo = mo.MultiObserverStructure().fit({f"s{m}": mo.Observer(z_m + rng.normal(0, 0.3, (120, 3)), "C") for m in range(3)}, groups=st_g, variable_names=["a", "b", "c"])
    st_mo.save_npz(p_st)
    p_st_leg = _rewrite_legacy_model_type(p_st, tmp_path / "mw_struct.npz", "MultiWitnessStructure")
    np.testing.assert_allclose(mo.MultiObserverStructure.load_npz(p_st_leg).intervene(do={"b": 3.0}).mean, st_mo.intervene(do={"b": 3.0}).mean, rtol=1e-11, atol=1e-11)

    # 6. MultiObserverDynamics
    p_dy = tmp_path / "mo_dyn.npz"
    dyn_raw = {f"o{m}": s[:80] + rng.normal(0, 0.15, (80, 2)) for m in range(3)}
    dy_mo = mo.MultiObserverDynamics(k=2, mode="linear", em_iter=15).fit({k: mo.Observer(v, "m") for k, v in dyn_raw.items()})
    dy_mo.save_npz(p_dy)
    p_dy_leg = _rewrite_legacy_model_type(p_dy, tmp_path / "mw_dyn.npz", "MultiWitnessDynamics")
    np.testing.assert_allclose(mo.MultiObserverDynamics.load_npz(p_dy_leg).forecast({"o0": mo.Observer(dyn_raw["o0"][-15:], "m")}, horizon=8).state_mean, dy_mo.forecast({"o0": mo.Observer(dyn_raw["o0"][-15:], "m")}, horizon=8).state_mean, rtol=1e-11, atol=1e-11)
    for arch in (p_calc, p_sup, p_clf, p_hs, p_hc, p_st, p_dy):
        with np.load(arch, allow_pickle=False) as zf:
            assert "__meta_utf8__" in zf.files


def test_cpu_native_persistence_minimal_core_and_forward_runtime_mar(tmp_path: Path) -> None:
    """Verify CPU `.save_npz()` / `.load_npz()` for `MinimalCoreAlgebra` and MAR + Student-t `ForwardRuntime`."""
    views, s, groups = _synth_panel(n=144, k=2, d=4, n_groups=6, seed=99)
    assert groups is not None
    rng = np.random.default_rng(100)

    mc = mo.MinimalCoreAlgebra(k=2).fit(views)
    rd = mc.fit_readout(views, s[:, :1] * 1.8)
    p_mc = tmp_path / "mc.npz"
    mc.save_npz(p_mc)
    mc2 = mo.MinimalCoreAlgebra.load_npz(p_mc)
    sub = {"w1": views["w1"][:24], "w2": views["w2"][:24]}
    np.testing.assert_allclose(mc2.fuse(sub).state, mc.fuse(sub).state, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(mc2.predict_readout(rd, sub).mean, mc.predict_readout(rd, sub).mean, rtol=1e-12, atol=1e-12)

    v_mar = {k: v.copy() for k, v in views.items()}
    for k in v_mar:
        v_mar[k][rng.random(v_mar[k].shape) < 0.15] = np.nan
    sup = mo.SupervisedMultiObserver(k=2, student_t_df=4.0, nan_policy="marginalize", n_iter=20).fit(
        v_mar, s[:, :1] * 2.0, units={k: "V" for k in v_mar}, y_units="m", groups=groups
    )
    p_sup = tmp_path / "sup_mar_t.npz"
    sup.save_npz(p_sup)
    sub_m = {"w1": v_mar["w1"][:24], "w2": v_mar["w2"][:24]}
    ref_p, out_p = sup.predict(sub_m, groups=groups[:24]), mo.ForwardRuntime.load(p_sup).predict(sub_m, groups=groups[:24])
    np.testing.assert_allclose(out_p["mean"], ref_p.mean, rtol=1e-10, atol=1e-10)  # type: ignore[index]
    np.testing.assert_allclose(out_p["std"], ref_p.std, rtol=1e-10, atol=1e-10)  # type: ignore[index]
    with pytest.raises(ValueError, match="Unsupported model_type"):
        mo.ForwardRuntime.load(p_mc)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required for live hardware parity tests.")
def test_cuda_backend_zero_copy_dtypes_tensor_groups_and_compat_wrappers(tmp_path: Path) -> None:
    """Verify `TorchBackend.clone` & `broadcast_to` preserve `torch.bool`/`torch.long`, zero-copy GPU
    tensors (`is_cuda`, `not requires_grad`), 1D `torch.Tensor` `groups=`, and all `Cuda*` wrappers."""
    from multiobserver.backend.torch_ops import TorchBackend

    B = TorchBackend("cuda")
    b_mask = torch.tensor([[True, False], [False, True]], device="cuda", dtype=torch.bool)
    l_idx = torch.tensor([3, 1, 4, 1], device="cuda", dtype=torch.long)
    b_cl, l_cl = B.clone(b_mask), B.clone(l_idx)
    assert b_cl.is_cuda and b_cl.dtype == torch.bool and b_cl.data_ptr() != b_mask.data_ptr()
    assert l_cl.is_cuda and l_cl.dtype == torch.long and l_cl.data_ptr() != l_idx.data_ptr()
    b_br, l_br = B.broadcast_to(b_mask[:, :1], (2, 5)), B.broadcast_to(l_idx[None, :], (3, 4))
    assert b_br.is_cuda and b_br.dtype == torch.bool and b_br.shape == (2, 5)
    assert l_br.is_cuda and l_br.dtype == torch.long and l_br.shape == (3, 4)
    assert B.clone(np.array([True, False])).dtype == torch.bool
    assert B.broadcast_to(np.array([[1], [2]], dtype=np.int64), (2, 3)).dtype == torch.long

    views, s, _ = _synth_panel(n=180, k=2, d=5, n_groups=6, seed=17)
    units = {"w1": "V", "w2": "V", "w3": "V"}
    g_codes = [i % 6 for i in range(180)]
    g_tensor = torch.tensor(g_codes, device="cuda", dtype=torch.long)

    for bad_val, pat in ((float("nan"), "NaN"), (float("inf"), "inf")):
        bad_t = torch.as_tensor(views["w1"], device="cuda").clone()
        bad_t[2, 1] = bad_val
        with pytest.raises(ValueError, match=pat):
            mo.CudaMultiWitnessCalculus(k=2).fit({"w1": bad_t, "w2": views["w2"], "w3": views["w3"]}, units=units)

    aud_cpu = mo.audit_observers(views, units=units, groups=g_codes, k_shared=2)
    aud_gpu = mo.audit_observers({k: torch.as_tensor(v, device="cuda") for k, v in views.items()}, units=units, groups=g_tensor, k_shared=2)
    assert aud_gpu.m_eff == aud_cpu.m_eff and abs(aud_gpu.max_residual_rho - aud_cpu.max_residual_rho) < 1e-4

    c_cpu = mo.MultiObserverCalculus(k=2, n_iter=25).fit(views, units=units, groups=g_codes)
    c_wrap = mo.CudaMultiWitnessCalculus(k=2, n_iter=25).fit(
        {k: torch.tensor(v, device="cuda", requires_grad=True) for k, v in views.items()}, units=units, groups=g_tensor
    )
    inf_g = c_wrap.infer({"w1": torch.tensor(views["w1"][:24], device="cuda", requires_grad=True)}, groups=g_tensor[:24], as_tensor=True)
    assert isinstance(inf_g.latent, torch.Tensor) and inf_g.latent.is_cuda and not inf_g.latent.requires_grad
    inf_c = c_cpu.infer({"w1": views["w1"][:24]}, groups=g_codes[:24])
    signs = np.sign(np.sum(c_wrap.A_[0] * c_cpu.A_[0], axis=0))
    np.testing.assert_allclose(inf_g.latent.cpu().numpy() * signs[None, :], inf_c.latent, rtol=1e-4, atol=1e-4)
    rec_wrap = c_wrap.reconstruct({"w1": torch.tensor(views["w1"][:24], device="cuda", requires_grad=True)}, "w2", groups=g_tensor[:24], as_tensor=True)
    assert isinstance(rec_wrap, torch.Tensor) and rec_wrap.is_cuda and not rec_wrap.requires_grad
    np.testing.assert_allclose(rec_wrap.cpu().numpy(), c_cpu.reconstruct({"w1": views["w1"][:24]}, "w2", groups=g_codes[:24]), rtol=1e-4, atol=1e-4)

    # Verify Cuda* compatibility wrappers (`__init__`, `steer`, `load_npz`, `Algebra` aliases)
    assert mo.CudaMultiWitnessAlgebra is mo.CudaMultiWitnessCalculus
    assert mo.CudaHarmonicMultiWitnessAlgebra is mo.CudaHarmonicMultiWitnessCalculus
    p_cw = tmp_path / "cw.npz"
    c_wrap.save_npz(p_cw)
    c_reloaded = mo.CudaMultiWitnessCalculus.load_npz(p_cw)
    assert isinstance(c_reloaded, mo.CudaMultiWitnessCalculus) and c_reloaded.device == "cuda"
    st_out = mo.CudaMultiWitnessCalculus.steer(views["w1"][:8], np.ones(5), alpha=0.2, as_tensor=True)
    assert isinstance(st_out, torch.Tensor) and st_out.is_cuda and not st_out.requires_grad

    y_reg, y_cls = s[:, :1] * 1.5, (s[:, 0] > 0.0).astype(int)
    assert mo.CudaSupervisedMultiWitness(k=2, n_iter=15).fit(views, y_reg, units=units, y_units="m").device == "cuda"
    assert mo.CudaClassificationMultiWitness(k=2, n_iter=15).fit(views, y_cls, units=units).device == "cuda"
    assert mo.CudaHarmonicSupervisedMultiWitness(k=2, harmonics=1, n_iter=15).fit(views, y_reg, units=units, y_units="m").device == "cuda"
    assert mo.CudaHarmonicMultiWitnessCalculus(k=2, harmonics=1, n_iter=15).fit(views, units=units).device == "cuda"
    assert mo.CudaMultiWitnessStructure(k=2, n_iter=15).fit(views, units=units).device == "cuda"
    assert mo.CudaMultiWitnessDynamics(k=2, mode="linear", n_iter=15, em_iter=10).fit(views, units=units).device == "cuda"
    assert mo.CudaSinkScrubber().fit(views["w1"]).device == "cuda"
    assert mo.CudaManifoldGuard(quantile=0.95).fit(views["w1"]).device == "cuda"


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required for live hardware parity tests.")
def test_cuda_cpu_parity_core_readouts_harmonic_minimal_and_prep(tmp_path: Path) -> None:
    """Exact CPU vs `device='cuda'` parity and bidirectional `GPU <-> CPU` `.npz` roundtrips across
    `MultiObserverCalculus`, `Supervised`, `Classification`, `Harmonic*`, `MinimalCoreAlgebra`, and `prep`."""
    views, s, groups = _synth_panel(n=300, k=3, d=6, n_groups=6, seed=21)
    assert groups is not None
    rng = np.random.default_rng(22)
    views["w_hd"] = s @ rng.normal(scale=0.5, size=(3, 96)) + rng.normal(scale=0.2, size=(300, 96))
    ang_deg = ((np.degrees(np.arctan2(s[:, 1], s[:, 0])) + rng.normal(scale=4.0, size=300) + 180.0) % 360.0) - 180.0
    views["w_ang"] = np.column_stack([ang_deg, s[:, 2] + rng.normal(scale=0.15, size=300)])
    units: dict[str, Any] = {"w1": "mm", "w2": "mm", "w3": "mm", "w_hd": "au", "w_ang": [mo.DEG, "mm"]}
    gpu_views = {k: torch.as_tensor(v, device="cuda", dtype=torch.float64) for k, v in views.items()}
    sub_c = {"w1": views["w1"], "w2": views["w2"]}
    sub_g = {"w1": gpu_views["w1"], "w2": gpu_views["w2"]}

    # 1. MultiObserverCalculus (single-level + groups + DEG + max_dim="auto" + student_t_df=4.0) + GPU<->CPU npz
    cs_cpu = mo.MultiObserverCalculus(k=3, n_iter=25).fit(views, units=units)
    cs_gpu = mo.MultiObserverCalculus(k=3, n_iter=25, device="cuda").fit(gpu_views, units=units)
    np.testing.assert_allclose(cs_gpu.reconstruct(sub_g, "w3", as_tensor=True).cpu().numpy(), cs_cpu.reconstruct(sub_c, "w3"), rtol=1e-4, atol=1e-4)

    c_cpu = mo.MultiObserverCalculus(k=3, n_iter=30, student_t_df=4.0).fit(views, units=units, groups=groups)
    c_gpu = mo.MultiObserverCalculus(k=3, n_iter=30, student_t_df=4.0, device="cuda").fit(gpu_views, units=units, groups=groups)
    rec_g = c_gpu.reconstruct(sub_g, "w3", groups=groups, as_tensor=True)
    assert isinstance(rec_g, torch.Tensor) and rec_g.is_cuda and not rec_g.requires_grad
    np.testing.assert_allclose(rec_g.cpu().numpy(), c_cpu.reconstruct(sub_c, "w3", groups=groups), rtol=2e-3, atol=2e-3)
    rec_ang_c, rec_ang_g = c_cpu.reconstruct(sub_c, "w_ang", ungrouped=True), c_gpu.reconstruct(sub_g, "w_ang", ungrouped=True)
    assert float(np.max(np.abs(((rec_ang_g[:, 0] - rec_ang_c[:, 0] + 180.0) % 360.0) - 180.0))) < 5e-2
    assert c_gpu.shared_basis("w_hd", as_tensor=True).shape == (96, 3)
    assert c_gpu.sample_trajectories({"w1": gpu_views["w1"][:6]}, "w3", n_samples=4, seed=3, ungrouped=True, as_tensor=True).shape == (4, 6, 6)

    p_cg, p_cc = tmp_path / "c_gpu.npz", tmp_path / "c_cpu.npz"
    c_gpu.save_npz(p_cg)
    c_cpu.save_npz(p_cc)
    np.testing.assert_allclose(mo.MultiObserverCalculus.load_npz(p_cg, device="cpu").reconstruct(sub_c, "w3", ungrouped=True), c_gpu.reconstruct(sub_c, "w3", ungrouped=True), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(mo.MultiObserverCalculus.load_npz(p_cc, device="cuda").reconstruct(sub_g, "w3", ungrouped=True, as_tensor=True).cpu().numpy(), c_cpu.reconstruct(sub_c, "w3", ungrouped=True), rtol=1e-9, atol=1e-9)

    # 2. Supervised & Classification parity + cross-device npz
    base_u = {"w1": "u", "w2": "u", "w3": "u"}
    base_c, base_g = {k: views[k] for k in base_u}, {k: gpu_views[k] for k in base_u}
    y_reg = s @ np.array([[1.4, -0.7], [0.5, 1.1], [-0.9, 0.4]]) + rng.normal(scale=0.15, size=(300, 2))
    y_cls = np.where(s[:, 0] - 0.7 * s[:, 1] > 0.0, "pos", "neg")

    sup_c = mo.SupervisedMultiObserver(k=3, joint=True).fit(base_c, y_reg, units=base_u, y_units="kg", groups=groups)
    sup_g = mo.SupervisedMultiObserver(k=3, joint=True, device="cuda").fit(base_g, torch.as_tensor(y_reg, device="cuda"), units=base_u, y_units="kg", groups=groups)
    pr_g = sup_g.predict({"w1": base_g["w1"]}, ungrouped=True, as_tensor=True)
    assert isinstance(pr_g.mean, torch.Tensor) and pr_g.mean.is_cuda and not pr_g.mean.requires_grad
    np.testing.assert_allclose(pr_g.mean.cpu().numpy(), sup_c.predict({"w1": base_c["w1"]}, ungrouped=True).mean, rtol=1e-4, atol=1e-4)
    p_sup_g = tmp_path / "sup_g.npz"
    sup_g.save_npz(p_sup_g)
    np.testing.assert_allclose(mo.SupervisedMultiObserver.load_npz(p_sup_g, device="cpu").predict({"w1": base_c["w1"]}, ungrouped=True).mean, pr_g.mean.cpu().numpy(), rtol=1e-9, atol=1e-9)

    clf_c = mo.ClassificationMultiObserver(k=3).fit(base_c, y_cls, units=base_u, groups=groups)
    clf_g = mo.ClassificationMultiObserver(k=3, device="cuda").fit(base_g, y_cls, units=base_u, groups=groups)
    cr_g = clf_g.predict_proba({"w1": base_g["w1"], "w2": base_g["w2"]}, ungrouped=True, as_tensor=True)
    assert isinstance(cr_g.probs, torch.Tensor) and cr_g.probs.is_cuda and not cr_g.probs.requires_grad
    np.testing.assert_allclose(cr_g.probs.cpu().numpy(), clf_c.predict_proba({"w1": base_c["w1"], "w2": base_c["w2"]}, ungrouped=True).probs, rtol=1e-4, atol=1e-4)

    # 3. HarmonicSupervised & HarmonicMultiObserverCalculus parity + GPU<->CPU npz
    v_h, s_h, _ = _synth_panel(n=360, k=2, d=5, n_groups=0, seed=31)
    y_h = (1.2 * np.cos(1.3 * s_h[:, 0]) + 0.8 * np.sin(1.1 * s_h[:, 1]) + 0.6 * s_h[:, 0] * s_h[:, 1] + rng.normal(0, 0.1, 360))[:, None]
    vh_tr_c = {k: v[:280] for k, v in v_h.items()}
    vh_tr_g = {k: torch.as_tensor(v[:280], device="cuda") for k, v in v_h.items()}
    hs_c = mo.HarmonicSupervisedMultiObserver(k=2, harmonics="auto").fit(vh_tr_c, y_h[:280], units=base_u, y_units="bar")
    hs_g = mo.HarmonicSupervisedMultiObserver(k=2, harmonics="auto", device="cuda").fit(vh_tr_g, torch.as_tensor(y_h[:280], device="cuda"), units=base_u, y_units="bar")
    assert hs_g.harmonics_ == hs_c.harmonics_ >= 1
    hp_g = hs_g.predict({"w1": torch.as_tensor(v_h["w1"][280:], device="cuda")}, as_tensor=True)
    np.testing.assert_allclose(hp_g.mean.cpu().numpy(), hs_c.predict({"w1": v_h["w1"][280:]}).mean, rtol=1e-4, atol=1e-4)
    p_hs = tmp_path / "hs_g.npz"
    hs_g.save_npz(p_hs)
    np.testing.assert_allclose(mo.HarmonicSupervisedMultiObserver.load_npz(p_hs, device="cpu").predict({"w1": v_h["w1"][280:]}).mean, hp_g.mean.cpu().numpy(), rtol=1e-9, atol=1e-9)

    hc_c = mo.HarmonicMultiObserverCalculus(k=2, harmonics=2).fit(vh_tr_c, units=base_u)
    hc_g = mo.HarmonicMultiObserverCalculus(k=2, harmonics=2, device="cuda").fit(vh_tr_g, units=base_u)
    hrec_g = hc_g.predict_observer({"w1": torch.as_tensor(v_h["w1"][280:], device="cuda")}, "w2", as_tensor=True)
    assert isinstance(hrec_g.mean, torch.Tensor) and hrec_g.mean.is_cuda
    np.testing.assert_allclose(hrec_g.mean.cpu().numpy(), hc_c.reconstruct({"w1": v_h["w1"][280:]}, "w2"), rtol=1e-4, atol=1e-4)

    # 4. MinimalCoreAlgebra parity (`fuse`, `harmonize`, `apply_glasses`, `denoise_solo`, `predict_readout`) + npz
    mc_c = mo.MinimalCoreAlgebra(k=2).fit(vh_tr_c)
    mc_g = mo.MinimalCoreAlgebra(k=2, device="cuda").fit(vh_tr_g)
    te_mc_c = {"w1": v_h["w1"][280:], "w2": v_h["w2"][280:]}
    te_mc_g = {k: torch.as_tensor(v, device="cuda") for k, v in te_mc_c.items()}
    fu_c, fu_g = mc_c.fuse(te_mc_c), mc_g.fuse(te_mc_g, as_tensor=True)
    assert isinstance(fu_g.state, torch.Tensor) and fu_g.state.is_cuda and not fu_g.state.requires_grad
    np.testing.assert_allclose(fu_g.state.cpu().numpy(), fu_c.state, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(mc_g.harmonize(te_mc_g, target="w3", as_tensor=True).cpu().numpy(), mc_c.harmonize(te_mc_c, target="w3"), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(mc_g.apply_glasses("w1", te_mc_g["w1"], as_tensor=True).cpu().numpy(), mc_c.apply_glasses("w1", te_mc_c["w1"]), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(mc_g.denoise_solo("w1", te_mc_g["w1"], as_tensor=True).cpu().numpy(), mc_c.denoise_solo("w1", te_mc_c["w1"]), rtol=1e-9, atol=1e-9)
    rd_g = mc_g.fit_readout(vh_tr_g, torch.as_tensor(y_h[:280], device="cuda"))
    rd_c = mc_c.fit_readout(vh_tr_c, y_h[:280])
    np.testing.assert_allclose(mc_g.predict_readout(rd_g, te_mc_g, as_tensor=True).mean.cpu().numpy(), mc_c.predict_readout(rd_c, te_mc_c).mean, rtol=1e-9, atol=1e-9)
    p_mc_g, p_mc_c = tmp_path / "mc_g.npz", tmp_path / "mc_c.npz"
    mc_g.save_npz(p_mc_g)
    mc_c.save_npz(p_mc_c)
    np.testing.assert_allclose(mo.MinimalCoreAlgebra.load_npz(p_mc_g, device="cpu").fuse(te_mc_c).state, fu_c.state, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(mo.MinimalCoreAlgebra.load_npz(p_mc_c, device="cuda").fuse(te_mc_g, as_tensor=True).state.cpu().numpy(), fu_c.state, rtol=1e-9, atol=1e-9)

    # 5. SinkScrubber, scrub_observer_sinks, ManifoldGuard & project_off GPU parity
    x_raw = rng.normal(size=(180, 16))
    x_sink = x_raw.copy()
    x_sink[:, 0] += 25.0 + rng.normal(0.0, 1.0, size=180)
    sc_c = mo.SinkScrubber().fit(x_sink)
    sc_g = mo.SinkScrubber(device="cuda").fit(torch.as_tensor(x_sink, device="cuda"))
    assert sc_g.n_sinks_ == sc_c.n_sinks_ == 1
    np.testing.assert_allclose(sc_g.transform(torch.as_tensor(x_sink, device="cuda"), as_tensor=True).cpu().numpy(), sc_c.transform(x_sink), rtol=1e-6, atol=1e-6)
    tr_s, scrub_map = mo.scrub_observer_sinks({"fm": torch.as_tensor(x_sink, device="cuda")}, device="cuda", as_tensor=True)
    assert scrub_map["fm"].n_sinks_ == 1 and tr_s["fm"].is_cuda
    mg_c = mo.ManifoldGuard(quantile=0.95).fit(x_raw[:, :4])
    mg_g = mo.ManifoldGuard(quantile=0.95, device="cuda").fit(torch.as_tensor(x_raw[:, :4], device="cuda"))
    q_pts = rng.normal(scale=2.5, size=(20, 4))
    np.testing.assert_allclose(mg_g.clamp(torch.as_tensor(q_pts, device="cuda"), as_tensor=True).cpu().numpy(), mg_c.clamp(q_pts), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(mo.project_off(torch.as_tensor(q_pts, device="cuda"), np.eye(2, 4), as_tensor=True).cpu().numpy(), mo.project_off(q_pts, np.eye(2, 4)), rtol=1e-9, atol=1e-9)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA GPU required for live hardware parity tests.")
def test_cuda_cpu_parity_structure_dynamics_and_chunked_large_n_vram(tmp_path: Path) -> None:
    """Verify CPU vs `device='cuda'` parity + cross-device `.npz` for `MultiObserverStructure` and
    `MultiObserverDynamics`, plus `N=65,000, K=32` chunked Student-t IRLS in `< 2.5 GB` peak VRAM."""
    rng = np.random.default_rng(42)

    # 1. MultiObserverStructure CPU vs CUDA + GPU<->CPU npz
    z_rows, groups = [], []
    for g in range(6):
        z0 = rng.normal(loc=0.6 * (g - 2.5), scale=0.4 + 0.45 * g, size=90)
        z1 = 1.25 * z0 + rng.normal(scale=0.45, size=90)
        z2 = -0.95 * z1 + rng.normal(scale=0.45, size=90)
        z_rows.append(np.column_stack([z0, z1, z2]))
        groups.extend([f"env_{g}"] * 90)
    z_clean = np.vstack(z_rows)
    st_views = {f"s{m}": z_clean + rng.normal(scale=0.35, size=z_clean.shape) for m in range(3)}
    st_units = {k: "C" for k in st_views}

    st_c = mo.MultiObserverStructure().fit(st_views, units=st_units, groups=groups, variable_names=["T0", "T1", "T2"])
    st_g = mo.MultiObserverStructure(device="cuda").fit(
        {k: torch.as_tensor(v, device="cuda") for k, v in st_views.items()}, units=st_units, groups=groups, variable_names=["T0", "T1", "T2"]
    )
    assert np.array_equal(st_g.skeleton_, st_c.skeleton_) and np.array_equal(st_g.adjacency_, st_c.adjacency_)
    den_g = st_g.denoise({"s0": torch.as_tensor(st_views["s0"][:16], device="cuda")}, ungrouped=True, as_tensor=True)
    assert isinstance(den_g, torch.Tensor) and den_g.is_cuda and not den_g.requires_grad
    iv_c, iv_g = st_c.intervene(do={"T1": [2.0]}), st_g.intervene(do={"T1": [2.0]}, as_tensor=True)
    assert isinstance(iv_g.mean, torch.Tensor) and iv_g.mean.is_cuda
    np.testing.assert_allclose(iv_g.mean.cpu().numpy(), iv_c.mean, rtol=1e-5, atol=1e-5)

    p_sg, p_sc = tmp_path / "st_g.npz", tmp_path / "st_c.npz"
    st_g.save_npz(p_sg)
    st_c.save_npz(p_sc)
    np.testing.assert_allclose(mo.MultiObserverStructure.load_npz(p_sg, device="cpu").intervene(do={"T1": [2.0]}).mean, iv_g.mean.cpu().numpy(), rtol=1e-10)
    np.testing.assert_allclose(mo.MultiObserverStructure.load_npz(p_sc, device="cuda").intervene(do={"T1": [2.0]}, as_tensor=True).mean.cpu().numpy(), iv_c.mean, rtol=1e-10)

    # 2. MultiObserverDynamics (Student-t + Weak-SINDy) CPU vs CUDA + GPU<->CPU npz
    t_steps, dt = 110, 0.08
    t_arr = np.arange(t_steps, dtype=np.float64) * dt
    z = np.zeros((t_steps, 2), dtype=np.float64)
    z[0] = np.array([1.2, 0.7])
    for t in range(t_steps - 1):
        x, y = z[t]
        for _ in range(4):
            h = dt / 4.0
            x, y = x + h * (0.9 * x - 0.6 * x * y), y + h * (-0.8 * y + 0.5 * x * y)
        z[t + 1] = [x, y]
    dy_views = {f"cam_{m}": z + rng.normal(scale=0.06, size=z.shape) for m in range(3)}
    dy_views["cam_1"][35] += np.array([6.0, -5.0])
    dy_u = {k: "pop" for k in dy_views}
    dy_gpu_v = {k: torch.as_tensor(v, device="cuda") for k, v in dy_views.items()}

    dy_c = mo.MultiObserverDynamics(k=2, mode="sindy", poly_degree=2, student_t_df=4.0, em_iter=15, n_iter=25).fit(
        dy_views, units=dy_u, time=t_arr, state_names=["prey", "predator"]
    )
    dy_g = mo.MultiObserverDynamics(k=2, mode="sindy", poly_degree=2, student_t_df=4.0, em_iter=15, n_iter=25, device="cuda").fit(
        dy_gpu_v, units=dy_u, time=torch.as_tensor(t_arr, device="cuda"), state_names=["prey", "predator"]
    )
    sm_g = dy_g.smooth(dy_gpu_v, as_tensor=True)
    assert isinstance(sm_g.state_mean, torch.Tensor) and sm_g.state_mean.is_cuda and not sm_g.state_mean.requires_grad
    np.testing.assert_allclose(sm_g.state_mean.cpu().numpy(), dy_c.smooth(dy_views).state_mean, rtol=2e-3, atol=2e-3)
    rec_sm_g = dy_g.reconstruct_smoothed({"cam_0": dy_gpu_v["cam_0"], "cam_2": dy_gpu_v["cam_2"]}, "cam_1", as_tensor=True)
    assert isinstance(rec_sm_g, torch.Tensor) and rec_sm_g.is_cuda and not rec_sm_g.requires_grad
    fc_c = dy_c.forecast({k: v[:60] for k, v in dy_views.items()}, horizon=12, seed=9)
    fc_g = dy_g.forecast({k: v[:60] for k, v in dy_gpu_v.items()}, horizon=12, seed=9, as_tensor=True)
    assert isinstance(fc_g.state_mean, torch.Tensor) and fc_g.state_mean.is_cuda and fc_g.observer_mean["cam_0"].is_cuda
    np.testing.assert_allclose(fc_g.state_mean.cpu().numpy(), fc_c.state_mean, rtol=5e-3, atol=5e-3)

    p_dg, p_dc = tmp_path / "dy_g.npz", tmp_path / "dy_c.npz"
    dy_g.save_npz(p_dg)
    dy_c.save_npz(p_dc)
    np.testing.assert_allclose(mo.MultiObserverDynamics.load_npz(p_dg, device="cpu").forecast({k: v[:60] for k, v in dy_views.items()}, horizon=12, seed=9).state_mean, fc_g.state_mean.cpu().numpy(), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(mo.MultiObserverDynamics.load_npz(p_dc, device="cuda").forecast({k: v[:60] for k, v in dy_gpu_v.items()}, horizon=12, seed=9, as_tensor=True).state_mean.cpu().numpy(), fc_c.state_mean, rtol=1e-9, atol=1e-9)

    # 3. Large-N (`N=65,000, K=32`) chunked Student-t IRLS on GPU with bounded peak VRAM delta < 2.5 GB
    n_large, k_large, d_large = 65_000, 32, 36
    c_large = mo.MultiObserverCalculus(k=k_large, max_dim=None, n_iter=5, student_t_df=4.0, device="cuda").fit(
        {f"w{m}": torch.randn((180, d_large), device="cuda", dtype=torch.float64) for m in range(3)},
        units={f"w{m}": "u" for m in range(3)},
    )
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    big_obs = {f"w{m}": torch.randn((n_large, d_large), device="cuda", dtype=torch.float64) for m in range(2)}
    res_big = c_large.infer(big_obs, student_t_df=4.0, as_tensor=True)
    peak_delta_gb = (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 ** 3)
    assert isinstance(res_big.latent, torch.Tensor) and res_big.latent.is_cuda and res_big.latent.shape == (n_large, k_large)
    assert peak_delta_gb < 2.5, f"Chunked GPU Student-t exceeded VRAM budget: {peak_delta_gb:.2f} GB"
