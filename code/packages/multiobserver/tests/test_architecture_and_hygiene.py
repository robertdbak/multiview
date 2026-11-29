"""Architecture, dependency isolation, file-length hygiene, and pre-flight guardrail tests."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import multiobserver as mo
from multiobserver import (
    DEG,
    RAD,
    TURN,
    ClassificationMultiObserver,
    HarmonicMultiObserverCalculus,
    HarmonicSupervisedMultiObserver,
    Linear,
    MultiObserverCalculus,
    MultiObserverDynamics,
    MultiObserverStructure,
    Observer,
    Periodic,
    SupervisedMultiObserver,
    audit_observers,
)

FORBIDDEN_FRAMEWORKS = {"scipy", "sklearn", "pandas", "jax", "tensorflow"}


def test_ast_backend_isolation_and_zero_heavy_framework_imports() -> None:
    """`torch` may ONLY be imported inside `multiobserver/backend/torch_ops.py`, and ZERO
    `scipy`, `sklearn`, `pandas`, `jax`, or `tensorflow` imports may exist anywhere in `multiobserver/`."""
    src_dir = PKG_ROOT / "multiobserver"
    py_files = sorted(src_dir.rglob("*.py"))
    assert len(py_files) >= 30

    torch_importers: set[Path] = set()
    for fpath in py_files:
        rel = fpath.relative_to(src_dir)
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            roots: list[str] = []
            if isinstance(node, ast.Import):
                roots.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.append(node.module.split(".")[0])
            for root in roots:
                assert root not in FORBIDDEN_FRAMEWORKS, (
                    f"{rel} imports forbidden dependency {root!r}"
                )
                if root == "torch":
                    torch_importers.add(rel)

    assert torch_importers == {Path("backend/torch_ops.py")}, (
        f"Expected `torch` import strictly in backend/torch_ops.py, got {sorted(torch_importers)}"
    )


def test_ast_deploy_zero_relative_imports_and_stdlib_plus_numpy_only() -> None:
    """`multiobserver/deploy.py` must be a standalone file with ZERO relative imports and
    must import strictly Python stdlib + `numpy`."""
    deploy_path = PKG_ROOT / "multiobserver" / "deploy.py"
    tree = ast.parse(deploy_path.read_text(encoding="utf-8"), filename=str(deploy_path))
    allowed_roots = set(sys.stdlib_module_names) | {"__future__", "numpy"}

    saw_numpy = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root in allowed_roots, f"deploy.py imports non-stdlib/numpy module {root!r}"
                if root == "numpy":
                    saw_numpy = True
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"deploy.py contains relative import (level={node.level})"
            assert node.module is not None
            root = node.module.split(".")[0]
            assert root in allowed_roots, f"deploy.py imports from non-stdlib/numpy module {root!r}"
            if root == "numpy":
                saw_numpy = True
    assert saw_numpy


def test_subprocess_import_and_end_to_end_fit_when_torch_is_blocked() -> None:
    """Blocking `torch` via `sys.modules['torch'] = None` must allow `multiobserver` to import
    cleanly and fit/infer end-to-end on pure NumPy CPU."""
    code = """
import sys
sys.modules["torch"] = None
import numpy as np
import multiobserver as mo

assert sys.modules.get("torch") is None
rng = np.random.default_rng(42)
s = rng.normal(size=(64, 2))
views = {
    f"o{m}": mo.Observer(s @ rng.normal(size=(2, 4)) + 0.15 * rng.normal(size=(64, 4)), "V")
    for m in range(3)
}
y = s[:, :1] * 2.0 + 0.1 * rng.normal(size=(64, 1))
y_cls = np.where(s[:, 0] > 0.0, "pos", "neg")

rep = mo.audit_observers(views)
assert rep.m_eff == 3
calc = mo.MultiObserverCalculus(k=2, n_iter=12).fit(views)
inf = calc.infer({"o0": views["o0"], "o1": views["o1"]})
assert inf.latent.shape == (64, 2)
sup = mo.SupervisedMultiObserver(k=2, n_iter=12).fit(views, y, y_units="m")
assert sup.predict({"o0": views["o0"]}).mean.shape == (64, 1)
clf = mo.ClassificationMultiObserver(k=2, n_iter=12).fit(views, y_cls)
assert clf.predict({"o0": views["o0"]}).shape == (64,)
hsup = mo.HarmonicSupervisedMultiObserver(k=2, harmonics=1, n_iter=12).fit(views, y, y_units="m")
assert hsup.predict({"o0": views["o0"]}).mean.shape == (64, 1)
mc = mo.fit_minimal_core(views, k=2)
assert mc.fuse({"o0": views["o0"], "o1": views["o1"]}).state.shape == (64, 2)
assert sys.modules.get("torch") is None
print("TORCH_BLOCKED_OK")
"""
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{PKG_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(PKG_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "TORCH_BLOCKED_OK" in proc.stdout


def test_all_package_and_test_python_files_strictly_at_most_700_lines() -> None:
    """Every `.py` file in `multiobserver/` and `tests/` must be `<= 700` lines, and `deploy.py <= 450` lines."""
    src_files = sorted((PKG_ROOT / "multiobserver").rglob("*.py"))
    test_files = sorted((PKG_ROOT / "tests").rglob("*.py"))
    assert len(src_files) >= 30
    assert len(test_files) >= 1

    deploy_lines = len((PKG_ROOT / "multiobserver" / "deploy.py").read_text(encoding="utf-8").splitlines())
    assert deploy_lines <= 450, f"deploy.py must be <= 450 lines, got {deploy_lines}"

    offenders: list[str] = []
    for fpath in [*src_files, *test_files]:
        n_lines = len(fpath.read_text(encoding="utf-8").splitlines())
        if n_lines > 700:
            offenders.append(f"{fpath.relative_to(PKG_ROOT)} ({n_lines} lines)")
    assert not offenders, f"Files exceeding 700-line ceiling: {offenders}"


def test_mandatory_unit_validation_and_observer_slicing() -> None:
    """Raw arrays require explicit non-empty unit labels; mismatches and bad shapes fail loudly."""
    rng = np.random.default_rng(5)
    x1 = rng.normal(size=(60, 3))
    x2 = rng.normal(size=(60, 2))

    with pytest.raises(ValueError, match="Missing unit specification"):
        audit_observers({"pose": x1, "can": x2})
    with pytest.raises(ValueError, match="Missing unit specification"):
        MultiObserverCalculus(k=2).fit({"pose": x1, "can": x2})
    with pytest.raises(ValueError, match="Missing unit specification for observer 'can'"):
        MultiObserverCalculus(k=2).fit({"pose": x1, "can": x2}, units={"pose": ("m/s", "rad/s", "m/s")})
    with pytest.raises(ValueError, match="Unknown observer names"):
        MultiObserverCalculus(k=2).fit(
            {"pose": x1, "can": x2},
            units={"pose": "m/s", "can": "m/s", "ghost": "V"},
        )
    with pytest.raises(ValueError, match="has 3 columns, but got 2"):
        MultiObserverCalculus(k=2).fit(
            {"pose": x1, "can": x2},
            units={"pose": ("m/s", "rad/s"), "can": ("m/s", "deg")},
        )

    for bad_unit in ("", "   "):
        with pytest.raises(ValueError, match="Empty unit string"):
            Observer(x1, bad_unit)
        with pytest.raises(ValueError, match="non-empty string"):
            Linear(bad_unit)
        with pytest.raises(ValueError, match="non-empty string"):
            Periodic(bad_unit, period=1.0)
    with pytest.raises(ValueError, match="Empty unit string"):
        Observer(x1, ("m/s", " ", "m/s"))
    with pytest.raises(TypeError):
        Observer(x1, 123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty 2D"):
        Observer(np.zeros((10,)), "V")
    with pytest.raises(ValueError, match="non-empty 2D"):
        Observer(np.zeros((0, 3)), "V")

    with pytest.raises(ValueError, match="Conflicting unit specifications"):
        MultiObserverCalculus(k=2).fit(
            {"pose": Observer(x1, ("m/s", "rad/s", "m/s")), "can": Observer(x2, ("m/s", "deg"))},
            units={"pose": ("km/h", "rad/s", "m/s")},
        )

    calc = MultiObserverCalculus(k=2).fit(
        {"pose": Observer(x1, ("m/s", "rad/s", "m/s")), "can": Observer(x2, ("m/s", "deg"))}
    )
    with pytest.raises(ValueError, match="Unit mismatch for observer 'can' at inference"):
        calc.infer({"can": Observer(x2[:10], ("km/h", "deg"))})
    with pytest.raises(ValueError, match="expected 2 columns"):
        calc.infer({"can": x1[:10]})

    obs_sub = Observer(x1, ("m/s", "rad/s", "cm/s"))[:, :2]
    assert obs_sub.units == ("m/s", "rad/s")
    assert obs_sub.shape == (60, 2)


def test_periodic_keyword_only_period_and_zero_string_heuristics() -> None:
    """`Periodic` requires keyword-only finite positive `period=`; unit strings are never guessed."""
    with pytest.raises(TypeError):
        Periodic("deg")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Periodic("deg", 360.0)  # type: ignore[misc]
    for bad_p in (0.0, -2.0, np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError, match="period"):
            Periodic("deg", period=bad_p)

    assert RAD.period == pytest.approx(2.0 * np.pi)
    assert DEG.period == 360.0
    assert TURN.period == 1.0

    rng = np.random.default_rng(41)
    x = rng.normal(size=(48, 2))
    obs_lin = Observer(x, (Linear("deg"), "rad"))
    assert obs_lin.units == ("deg", "rad")
    assert obs_lin.unit_labels == ("deg", "rad")

    obs_per = Observer(x, (DEG, RAD))
    assert obs_per.unit_labels == ("deg", "rad")
    calc = MultiObserverCalculus(k=2).fit(
        {"a": obs_lin, "b": Observer(rng.normal(size=(48, 2)), ("m", "s"))}
    )
    assert calc.A_[0].shape == (2, 2)


def test_monotonic_column_rejection_vs_allow_monotonic() -> None:
    """Monotonic counters/timestamps (global or per-group) raise unless `allow_monotonic=True`."""
    rng = np.random.default_rng(52)
    gids = ["g0"] * 24 + ["g1"] * 24 + ["g2"] * 24
    s = rng.normal(size=(72, 2))
    w1 = s @ np.array([[1.2, 0.3], [-0.4, 1.1]]) + rng.normal(0, 0.1, (72, 2))
    w2 = s @ np.array([[0.8, -0.7], [0.5, 0.9]]) + rng.normal(0, 0.1, (72, 2))

    # 1. Global monotonic timestamp (increasing and decreasing)
    for sign in (1.0, -1.0):
        w_global_clock = np.hstack([w1[:, :1], sign * np.linspace(0.0, 100.0, 72)[:, None]])
        with pytest.raises(ValueError, match="monotonic"):
            audit_observers(
                {"w1": w1, "w3": w_global_clock},
                units={"w1": "V", "w3": ("V", "s")},
            )
        with pytest.raises(ValueError, match="monotonic"):
            MultiObserverCalculus(k=2).fit(
                {"w1": w1, "w2": w2, "w3": w_global_clock},
                units={"w1": "V", "w2": "V", "w3": ("V", "s")},
            )
        audit_observers(
            {"w1": w1, "w3": w_global_clock},
            units={"w1": "V", "w3": ("V", "s")},
            allow_monotonic=True,
        )

    # 2. Per-group resetting elapsed clock [0, 1, ..., 23]
    clock_per_group = np.tile(np.arange(24, dtype=float), 3)[:, None]
    w3_bad = np.hstack([s[:, :1] + rng.normal(0, 0.1, (72, 1)), clock_per_group])
    with pytest.raises(ValueError, match="monotonic"):
        MultiObserverCalculus(k=2).fit(
            {"w1": w1, "w2": w2, "w3": w3_bad},
            units={"w1": "V", "w2": "V", "w3": ("V", "ms")},
            groups=gids,
        )
    calc_ok = MultiObserverCalculus(k=2).fit(
        {"w1": w1, "w2": w2, "w3": w3_bad},
        units={"w1": "V", "w2": "V", "w3": ("V", "ms")},
        groups=gids,
        allow_monotonic=True,
    )
    assert calc_ok.k_ == 2

    # 3. Constant zero-variance column or Periodic angle ramp is NOT rejected as linear clock
    w_const_per = np.hstack([np.ones((72, 1)) * 5.0, np.linspace(0.0, 350.0, 72)[:, None]])
    MultiObserverCalculus(k=2).fit(
        {"w1": w1, "w2": w2, "w3": w_const_per},
        units={"w1": "V", "w2": "V", "w3": ("V", DEG)},
    )


def test_strict_finite_observer_guardrails_nan_and_inf() -> None:
    """Default `nan_policy='raise'` rejects `NaN` and `+/-inf` across every estimator at fit & infer."""
    rng = np.random.default_rng(63)
    n, d = 96, 4
    s = rng.normal(size=(n, 2))
    w1 = s @ rng.normal(size=(2, d)) + rng.normal(0, 0.15, (n, d))
    w2 = s @ rng.normal(size=(2, d)) + rng.normal(0, 0.15, (n, d))
    w3 = s @ rng.normal(size=(2, d)) + rng.normal(0, 0.15, (n, d))
    units = {"w1": "V", "w2": "V", "w3": "V"}

    for bad_val, pat in [(np.nan, "NaN"), (np.inf, "inf"), (-np.inf, "inf")]:
        bad = w1.copy()
        bad[3, 2] = bad_val
        with pytest.raises(ValueError, match=pat):
            Observer(bad, "V")
        with pytest.raises(ValueError, match=pat):
            audit_observers({"w1": bad, "w2": w2}, units={"w1": "V", "w2": "V"})
        with pytest.raises(ValueError, match=pat):
            MultiObserverCalculus(k=2).fit({"w1": bad, "w2": w2, "w3": w3}, units=units)

    nan_arr = w1.copy()
    nan_arr[2, 1] = np.nan
    obs_nan = Observer(nan_arr, "V", allow_nan=True)
    assert np.isnan(obs_nan[:6].data[2, 1])
    inf_arr = w1.copy()
    inf_arr[0, 0] = -np.inf
    with pytest.raises(ValueError, match="inf"):
        Observer(inf_arr, "V", allow_nan=True)
    with pytest.raises(ValueError, match="nan_policy"):
        MultiObserverCalculus(k=2, nan_policy="fill_zero")

    tr = {"w1": w1[:72], "w2": w2[:72], "w3": w3[:72]}
    y_reg = s[:72, 0] + rng.normal(0, 0.1, 72)
    y_cls = (s[:72, 0] > 0.0).astype(int)
    calc = MultiObserverCalculus(k=2, n_iter=15).fit(tr, units=units)
    sup = SupervisedMultiObserver(k=2, n_iter=15).fit(tr, y_reg, units=units, y_units="m")
    clf = ClassificationMultiObserver(k=2, n_iter=15).fit(tr, y_cls, units=units)
    hsup = HarmonicSupervisedMultiObserver(k=2, harmonics=1, n_iter=15).fit(tr, y_reg, units=units, y_units="m")
    hcalc = HarmonicMultiObserverCalculus(k=2, harmonics=1, n_iter=15).fit(tr, units=units)
    struct = MultiObserverStructure(k=2, n_iter=15).fit(tr, units=units)
    dyn = MultiObserverDynamics(k=2, mode="linear", n_iter=15).fit(tr, units=units)

    for bad_val, pat in [(np.nan, "NaN"), (np.inf, "inf")]:
        te_bad = w1[72:].copy()
        te_bad[1, 0] = bad_val
        with pytest.raises(ValueError, match=pat):
            calc.infer({"w1": te_bad})
        with pytest.raises(ValueError, match=pat):
            sup.predict({"w1": te_bad})
        with pytest.raises(ValueError, match=pat):
            clf.predict({"w1": te_bad})
        with pytest.raises(ValueError, match=pat):
            hsup.predict({"w1": te_bad})
        with pytest.raises(ValueError, match=pat):
            hcalc.reconstruct({"w1": te_bad}, "w2")
        with pytest.raises(ValueError, match=pat):
            struct.denoise({"w1": te_bad})
        with pytest.raises(ValueError, match=pat):
            dyn.smooth({"w1": te_bad})

    for bad_y_val, pat in [(np.nan, "NaN"), (np.inf, "inf")]:
        y_bad = y_reg.copy()
        y_bad[4] = bad_y_val
        with pytest.raises(ValueError, match=pat):
            SupervisedMultiObserver(k=2, nan_policy="marginalize").fit(
                tr, y_bad, units=units, y_units="m"
            )
    _ = mo
