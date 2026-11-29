"""End-to-end numerical parity & live GGUF GPU tests for `steer-geom` `.npz` support."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

_PACKAGES_DIR = Path(__file__).resolve().parents[2]
for _pkg in ("multiobserver", "statedrive", "llm-cartography", "observer-llm"):
    _p = str(_PACKAGES_DIR / _pkg)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from llm_cartography import Eq1ExternalGlassesBank
from observer_llm import (
    DEFAULT_LIBSTEER_PATH,
    DialBank,
    DirectionBank,
    DirectionSpec,
    LlamaCppNpzHandle,
    LlamaCppRunner,
    MultiObserverBundle,
    StanceBank,
    StateBus,
)

LIB_PATH = Path(DEFAULT_LIBSTEER_PATH)
CLI_BIN = LIB_PATH.parent / "llama-cli"
QWEN35_GGUF = Path(
    "/mnt/Data2/second_home/.cache/huggingface/hub/"
    "models--unsloth--Qwen3.5-9B-GGUF/snapshots/3885219b6810b007914f3a7950a8d1b469d598a5/"
    "Qwen3.5-9B-UD-Q8_K_XL.gguf"
)

pytestmark = pytest.mark.skipif(not LIB_PATH.is_file(), reason="steer-geom libsteer.so not built locally")


def test_cpp_npz_glasses_and_statebus_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    n, k_true = 96, 6
    s = rng.normal(size=(n, k_true))
    groups = np.array([f"g{i % 3}" for i in range(n)])
    g_num = np.array([i % 3 for i in range(n)], dtype=np.float64) - 1.0

    views = {}
    for nm, d_m in (("m_alpha", 48), ("m_beta", 64), ("m_gamma", 56)):
        a_m = rng.normal(scale=0.6, size=(k_true, d_m))
        drift_m = rng.normal(scale=1.2, size=(1, d_m))
        views[nm] = s @ a_m + g_num[:, None] * drift_m + rng.normal(scale=0.15, size=(n, d_m))

    # 1. Eq1ExternalGlassesBank (`fp16=True` and `fp16=False`)
    bank = Eq1ExternalGlassesBank.fit_zero_pca(views, anchor_name="m_alpha", train_groups=groups, k_shared=4)
    glasses_p = bank.save_npz(tmp_path / "test_glasses.npz", fp16=True)
    bank_reloaded = Eq1ExternalGlassesBank.load_npz(glasses_p)

    with LlamaCppNpzHandle(glasses_p) as cpp_g:
        assert cpp_g.kind == "Eq1ExternalGlassesBank"
        assert cpp_g.summary["k_shared"] == bank_reloaded.k_shared
        x_test = views["m_alpha"][:8].astype(np.float32)
        s_py = bank_reloaded.encode_solo("m_alpha", x_test)
        s_cpp = cpp_g.encode(x_test, model_name="m_alpha")
        np.testing.assert_allclose(s_cpp, s_py, rtol=1e-4, atol=1e-4)

        tr_py = bank_reloaded.translate("m_alpha", "m_beta", x_test)
        tr_cpp = cpp_g.translate("m_alpha", "m_beta", x_test)
        np.testing.assert_allclose(tr_cpp, tr_py, rtol=1e-4, atol=1e-4)

    # 2. StateBus (with nested `dials_bytes` and `mw_engine_bytes`)
    attrs = {"formality": s[:, 0] + 0.05 * rng.normal(size=n), "warmth": s[:, 1] + 0.05 * rng.normal(size=n)}
    bus = StateBus.fit(views, k_bus=4, attributes=attrs, seed=0)
    bus_p = bus.save_npz(tmp_path / "test_bus.npz")
    bus_reloaded = StateBus.load_npz(bus_p)

    with LlamaCppNpzHandle(bus_p) as cpp_bus:
        assert cpp_bus.kind == "StateBus"
        assert set(cpp_bus.summary["dials"]) == {"formality", "warmth"}
        x_test = views["m_alpha"][:6].astype(np.float32)
        sb_py = bus_reloaded.encode("m_alpha", x_test)
        sb_cpp = cpp_bus.encode(x_test, model_name="m_alpha")
        np.testing.assert_allclose(sb_cpp, sb_py, rtol=1e-4, atol=1e-4)

        mv_py = bus_reloaded.move_state("m_alpha", "m_gamma", x_test, as_delta=True)
        mv_cpp = cpp_bus.translate("m_alpha", "m_gamma", x_test, as_delta=True)
        np.testing.assert_allclose(mv_cpp, mv_py, rtol=1e-4, atol=1e-4)


def test_cpp_npz_observer_bundle_stance_and_dial_loading(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n, d = 64, 32
    lat = rng.normal(size=(n, 4))
    layer_states = {
        lyr: lat @ rng.normal(size=(4, d)) + rng.normal(scale=0.2, size=(n, d))
        for lyr in (1, 2, 3, 4)
    }
    uf = (lat[:, 0] > 0.0).astype(np.float64)
    dec = (lat[:, 1] > 0.2).astype(np.float64)
    bnd = MultiObserverBundle.fit(
        layer_states,
        model_name="tiny",
        num_layers=6,
        observer_layers=(1, 2, 3, 4),
        k_shared=4,
        attributes={"clarity": lat[:, 2], "conciseness": lat[:, 3]},
        unfamiliarity_labels=uf,
        confabulation_labels=uf * (1.0 - dec),
        decline_labels=dec,
    )
    spec = DirectionSpec.from_poles("tone", ["a", "b", "c", "d"], ["e", "f", "g", "h"])
    dbank = DirectionBank.fit_from_states({"tone": {2: layer_states[2][:8], 5: layer_states[4][:8]}}, [spec], num_layers=6)
    bnd = bnd.with_directions(dbank)
    bnd_p = bnd.save_npz(tmp_path / "tiny_observer.npz")

    with LlamaCppNpzHandle(bnd_p) as cpp_bnd:
        assert cpp_bnd.kind == "MultiObserverBundle"
        assert cpp_bnd.summary["observer_layers"] == [1, 2, 3, 4]
        assert "tone" in cpp_bnd.summary["directions"]

    # StanceBank & DialBank
    pair_ids = [i // 3 for i in range(48)]
    st_labels = [["neutral", "calm", "urgent"][i % 3] for i in range(48)]
    X_st = rng.normal(size=(48, d))
    for i, lbl in enumerate(st_labels):
        if lbl == "calm":
            X_st[i, 0] += 2.0
        elif lbl == "urgent":
            X_st[i, 1] += 2.5
    sb_p = StanceBank.from_paired_states(X_st, pair_ids=pair_ids, stance_labels=st_labels).save_npz(tmp_path / "stances.npz")
    db_p = DialBank.fit(layer_states[2], {"clarity": lat[:, 2], "conciseness": lat[:, 3]}).save_npz(tmp_path / "dials.npz")

    with LlamaCppNpzHandle(sb_p) as h_sb, LlamaCppNpzHandle(db_p) as h_db:
        assert h_sb.kind == "StanceBank"
        assert set(h_sb.summary["stances"]) == {"calm", "urgent"}
        assert h_db.kind == "DialBank"
        assert h_db.summary["dials"] == ["clarity", "conciseness"]


@pytest.mark.skipif(not QWEN35_GGUF.is_file(), reason="Qwen3.5-9B GGUF not present locally")
def test_live_qwen35_gguf_subspace_glasses_and_cli(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # Build a 3-observer glasses .npz matching Qwen3.5-9B (`D = 4096`) with explicit drift subspace
    n, k_sh = 48, 8
    z = rng.normal(size=(n, k_sh))
    groups = np.array(["wrap_a" if i % 2 == 0 else "wrap_b" for i in range(n)])
    g_sign = np.where(groups == "wrap_a", 1.0, -1.0)[:, None]
    views = {
        "Qwen3.5-9B": z @ rng.normal(scale=0.3, size=(k_sh, 4096)) + g_sign * rng.normal(scale=0.8, size=(1, 4096)) + rng.normal(scale=0.1, size=(n, 4096)),
        "MiniCPM5-2B": z @ rng.normal(scale=0.3, size=(k_sh, 256)) + rng.normal(scale=0.1, size=(n, 256)),
        "LFM3-1.7B": z @ rng.normal(scale=0.3, size=(k_sh, 256)) + rng.normal(scale=0.1, size=(n, 256)),
    }
    bank = Eq1ExternalGlassesBank.fit_zero_pca(views, anchor_name="Qwen3.5-9B", train_groups=groups, k_shared=6)
    npz_p = bank.save_npz(tmp_path / "qwen35_glasses.npz", fp16=True)
    bank_f16 = Eq1ExternalGlassesBank.load_npz(npz_p)

    with LlamaCppRunner(QWEN35_GGUF, n_ctx=512, n_gpu_layers=12) as runner:
        toks = runner.tokenize("Mutual calibration across three independent observers cancels private noise.", add_special=True)
        assert len(toks) >= 6

        # 1. Capture raw states at layer 23
        runner.clear_steering()
        raw_l23 = runner.capture_states(toks, layers=[23])[23]

        # 2. Apply `.npz` drift scrubbing at layer 23 (`skip_bos=True`) + watch `subspace_z`
        runner.apply_npz(npz_p, model_name="Qwen3.5-9B", mode="scrub", layer=23, strength=1.0, skip_bos=True)
        runner.watch_subspace(23)
        scrub_l23 = runner.capture_states(toks, layers=[23])[23]
        sub_z = runner.subspace_readings()
        runner.watch_subspace(-1)
        runner.clear_steering()

        # Verify BOS (index 0) is untouched (`skip_bos=True`) and tokens `1:` match `bank.scrub_drift_native`!
        np.testing.assert_allclose(scrub_l23[0], raw_l23[0], atol=1e-5)
        expected_tail = bank_f16.scrub_drift_native("Qwen3.5-9B", raw_l23[1:], strength=1.0).astype(np.float32)
        np.testing.assert_allclose(scrub_l23[1:], expected_tail, rtol=2e-4, atol=2e-3)
        assert sub_z.shape == (len(toks), bank_f16.prescriptions["Qwen3.5-9B"].U_drift_native.shape[1])

        # 3. Generate reply with `.npz` glasses active
        reply = runner.generate("Reply with the single word OK.", npz=npz_p, npz_kwargs={"layer": 23, "mode": "scrub"}, max_tokens=8)
        assert len(reply.strip()) > 0

        # 4. Calibrate a MultiObserverBundle on live Qwen3.5-9B states & check C++ vs Python `read_states` parity!
        obs_ls = (6, 14, 23, 30)
        cal_prompts = [
            f"Sample calibration sentence number {i} about physics, algebra, and geometry."
            for i in range(20)
        ]
        cal_states = {l: [] for l in obs_ls}
        for cp in cal_prompts:
            ctoks = runner.tokenize(cp, add_special=True)
            st_map = runner.capture_states(ctoks, layers=obs_ls)
            for l in obs_ls:
                cal_states[l].append(st_map[l][-1])
        cal_mats = {l: np.stack(cal_states[l], axis=0) for l in obs_ls}
        uf = np.array([float(i % 2) for i in range(20)])
        dec = np.array([float((i // 2) % 2) for i in range(20)])
        obs_bnd = MultiObserverBundle.fit(
            cal_mats,
            model_name="Qwen3.5-9B",
            num_layers=runner.n_layer,
            observer_layers=obs_ls,
            k_shared=4,
            attributes={"concise": np.linspace(-1.0, 1.0, 20)},
            unfamiliarity_labels=uf,
            confabulation_labels=uf * (1.0 - dec),
            decline_labels=dec,
        )
        obs_p = obs_bnd.save_npz(tmp_path / "qwen35_observer.npz")
        obs_reloaded = MultiObserverBundle.load_npz(obs_p)

        probe_txt = "Calibration probe on unseen sentence about multi-observer precision fusion."
        probe_toks = runner.tokenize(probe_txt, add_special=True)
        cpp_snap = runner.observe_prompt(probe_toks, obs_p)
        raw_probe = runner.capture_states(probe_toks, layers=obs_ls)
        py_snap = obs_reloaded.read_states({l: raw_probe[l][-1] for l in obs_ls})

        np.testing.assert_allclose(np.asarray(cpp_snap["state"]), py_snap.state, rtol=1e-3, atol=1e-3)
        assert abs(cpp_snap["regime_z"] - py_snap.regime_z) < 5e-3
        assert abs(cpp_snap["conflict_z"] - py_snap.conflict_z) < 5e-3
        assert abs(cpp_snap["mahalanobis_ratio"] - py_snap.mahalanobis_ratio) < 5e-3
        assert cpp_snap["verdict"] == py_snap.verdict["code"]

        steered_reply = runner.generate(
            "Reply with one short phrase.",
            npz=obs_p,
            npz_kwargs={"steer": {"concise": 1.2}},
            max_tokens=8,
        )
        assert len(steered_reply.strip()) > 0

    # 5. Smoke-test `llama-completion --npz ...` AND `--control-vector-scaled *.npz#axis:scale`
    comp_bin = LIB_PATH.parent / "llama-completion"
    if comp_bin.is_file():
        for extra_args in (
            ["--npz", str(npz_p), "--npz-layer", "23", "--npz-mode", "scrub"],
            ["--control-vector-scaled", f"{obs_p}#concise:1.0"],
        ):
            proc = subprocess.run(
                [
                    str(comp_bin),
                    "-m", str(QWEN35_GGUF),
                    *extra_args,
                    "-n", "4",
                    "--temp", "0",
                    "--no-warmup",
                    "-p", "2 + 2 =",
                ],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            assert proc.returncode == 0, f"llama-completion failed ({extra_args}): {proc.stderr}"
            assert "applied .npz adapter" in proc.stderr or "control-vector" in " ".join(extra_args)
