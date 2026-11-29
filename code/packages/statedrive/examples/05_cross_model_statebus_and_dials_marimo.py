import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import html
    from pathlib import Path
    import sys

    _PKG_DIR = Path(__file__).resolve().parents[1]
    _PACKAGES_ROOT = _PKG_DIR.parent
    for _p in (_PACKAGES_ROOT / "multiobserver", _PACKAGES_ROOT / "unbundle", _PKG_DIR):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    import marimo as mo
    import numpy as np
    import statedrive as sd

    # Pre-build correlated attribute data for Tab 1 (DialBank) & multi-model views for Tab 2 (StateBus)
    _rng = np.random.default_rng(7)
    N_CAL, K_BUS = 320, 6
    GROUPS = np.repeat(np.arange(64), 5)

    # Correlated human attributes (e.g. warmth & formality correlate negatively; urgency & conciseness correlate positively)
    _cov_attr = np.array(
        [
            [1.00, 0.42, -0.48, -0.20],
            [0.42, 1.00, -0.15, 0.52],
            [-0.48, -0.15, 1.00, 0.35],
            [-0.20, 0.52, 0.35, 1.00],
        ]
    )
    _L_attr = np.linalg.cholesky(_cov_attr)
    ATTR_MAT = _rng.standard_normal((N_CAL, 4)) @ _L_attr.T
    CONTENT_MAT = _rng.standard_normal((N_CAL, 2))
    S_TRUE = np.hstack([CONTENT_MAT, ATTR_MAT])

    ATTR_DICT = {
        "warmth": ATTR_MAT[:, 0],
        "urgency": ATTR_MAT[:, 1],
        "formality": ATTR_MAT[:, 2],
        "conciseness": ATTR_MAT[:, 3],
    }

    def mk_model_view(dim: int, seed_m: int, noise_sd: float = 0.16) -> np.ndarray:
        rm = np.random.default_rng(seed_m)
        A = rm.normal(0.0, 1.0, size=(dim, K_BUS))
        B = rm.normal(0.0, 2.0, size=(dim, 4))
        P = rm.normal(0.0, 1.0, size=(N_CAL, 4))
        return S_TRUE @ A.T + P @ B.T + rm.normal(0.0, noise_sd, size=(N_CAL, dim))

    return ATTR_DICT, CONTENT_MAT, GROUPS, K_BUS, S_TRUE, html, mk_model_view, mo, np, sd


@app.cell(hide_code=True)
def _(mo):
    warmth_ui = mo.ui.slider(start=-2.5, stop=2.5, step=0.25, value=1.5, label="warmth (SD)")
    urgency_ui = mo.ui.slider(start=-2.5, stop=2.5, step=0.25, value=0.0, label="urgency (SD)")
    formality_ui = mo.ui.slider(start=-2.5, stop=2.5, step=0.25, value=0.0, label="formality (SD)")
    concise_ui = mo.ui.slider(start=-2.5, stop=2.5, step=0.25, value=0.0, label="conciseness (SD)")
    dial_mode_ui = mo.ui.radio(
        options={
            "Exact Biorthogonal DialBank (W^T D_bio = I_M · zero crosstalk)": "biorthogonal",
            "Naive Single-Attribute / Haufe Vectors (correlated crosstalk!)": "haufe",
        },
        value="Exact Biorthogonal DialBank (W^T D_bio = I_M · zero crosstalk)",
        label="Steering Composition Mode",
    )
    noise_bus_ui = mo.ui.slider(start=0.05, stop=0.60, step=0.05, value=0.18, label="Model-Private Noise σ")
    clone_arousal_ui = mo.ui.slider(start=-2.5, stop=2.5, step=0.25, value=2.0, label="Donor Clone Warmth/Urgency Gain")
    story_ui = mo.ui.text(
        value="The harbor stayed quiet and misty, until the bright rescue flare suddenly burst overhead!",
        full_width=True,
        label="Multi-Clause Text Input (punctuation bar-lines guide prosodic clause transitions)",
    )
    first_stance_ui = mo.ui.dropdown(
        options={"calm": "calm", "sad": "sad", "excited": "excited", "angry": "angry"},
        value="calm",
        label="Clause 1 Stance",
    )
    second_stance_ui = mo.ui.dropdown(
        options={"excited": "excited", "angry": "angry", "calm": "calm", "sad": "sad"},
        value="excited",
        label="Clause 2+ Stance",
    )
    return (
        clone_arousal_ui,
        concise_ui,
        dial_mode_ui,
        first_stance_ui,
        formality_ui,
        noise_bus_ui,
        second_stance_ui,
        story_ui,
        urgency_ui,
        warmth_ui,
    )


@app.cell(hide_code=True)
def _(
    ATTR_DICT,
    CONTENT_MAT,
    GROUPS,
    K_BUS,
    clone_arousal_ui,
    concise_ui,
    dial_mode_ui,
    first_stance_ui,
    formality_ui,
    html,
    mk_model_view,
    mo,
    noise_bus_ui,
    np,
    sd,
    second_stance_ui,
    story_ui,
    urgency_ui,
    warmth_ui,
):
    # --- TAB 1: Biorthogonal DialBank vs Correlated Raw Vectors ---
    _H_llm = mk_model_view(40, 10, noise_sd=float(noise_bus_ui.value))
    _content_proj = np.linalg.lstsq(CONTENT_MAT, _H_llm - _H_llm.mean(0), rcond=None)[0]
    _content_basis = sd.orthonormal_basis(_content_proj, rows=True)
    _dials = sd.DialBank.fit(_H_llm, ATTR_DICT, groups=GROUPS, protect_basis=_content_basis)

    _req = {
        "warmth": float(warmth_ui.value),
        "urgency": float(urgency_ui.value),
        "formality": float(formality_ui.value),
        "conciseness": float(concise_ui.value),
    }
    _delta = _dials.compose(_req, mode=dial_mode_ui.value, unit="sd", protect_basis=_content_basis)
    _base_pt = _H_llm.mean(axis=0)
    _after_read = _dials.read(_base_pt + _delta, baseline=_base_pt, unit="sd")
    _content_leak = float(np.linalg.norm(_delta @ _content_basis.T))

    _bars_svg = []
    for _i, _nm in enumerate(("warmth", "urgency", "formality", "conciseness")):
        _tgt = _req[_nm]
        _act = float(_after_read[_nm])
        _y0 = 34 + _i * 44
        _x_t = 250 + 55.0 * np.clip(_tgt, -3.0, 3.0)
        _x_a = 250 + 55.0 * np.clip(_act, -3.0, 3.0)
        _bars_svg.append(
            f'<text x="12" y="{_y0 + 14}" font-size="12" font-family="monospace" fill="#1e293b">{_nm:12s}</text>'
            f'<rect x="{min(250.0, _x_t):.1f}" y="{_y0}" width="{abs(_x_t - 250.0):.1f}" height="10" fill="#94a3b8"/>'
            f'<rect x="{min(250.0, _x_a):.1f}" y="{_y0 + 13}" width="{abs(_x_a - 250.0):.1f}" height="10" fill="#2563eb"/>'
            f'<text x="430" y="{_y0 + 18}" font-size="11" font-family="monospace" fill="#334155">req={_tgt:+.2f} | got={_act:+.2f}</text>'
        )
    _svg_dials = (
        '<svg width="560" height="220" viewBox="0 0 560 220" xmlns="http://www.w3.org/2000/svg">'
        '<text x="12" y="18" font-size="13" font-weight="bold" font-family="sans-serif" fill="#0f172a">'
        "Requested Dial Target (gray) vs. Measured Post-Steer Readout (blue)</text>"
        '<line x1="250" y1="26" x2="250" y2="206" stroke="#475569" stroke-dasharray="3,3"/>'
        + "".join(_bars_svg)
        + "</svg>"
    )

    _max_crosstalk = max(abs(float(_after_read[k]) - _req[k]) for k in _req)
    _tab_dials = mo.vstack(
        [
            dial_mode_ui,
            mo.hstack([warmth_ui, urgency_ui, formality_ui, concise_ui], justify="start", gap=1.0),
            mo.md(
                f"**Max Off-Target Crosstalk Error:** **`{_max_crosstalk:.4f} SD`** · "
                f"**Protected Content Basis Drift:** **`{_content_leak:.2e}`**"
            ),
            mo.Html(_svg_dials),
        ]
    )

    # --- TAB 2: Cross-Model StateBus + O(1) Woodbury Onboarding + Emotion Cloning ---
    _sd_n = float(noise_bus_ui.value)
    _views = {
        "smollm_135m": mk_model_view(28, 1, _sd_n),
        "qwen_0_6b": mk_model_view(36, 2, _sd_n),
        "pocket_tts": mk_model_view(30, 3, _sd_n),
    }
    _bus = sd.StateBus.fit(
        _views,
        groups=GROUPS,
        k_bus=K_BUS,
        content_features=CONTENT_MAT,
        attributes={"warmth": ATTR_DICT["warmth"], "urgency": ATTR_DICT["urgency"]},
    )
    _H_lfm = mk_model_view(40, 4, _sd_n)
    _p_lfm = _bus.onboard(
        "lfm_onboarded",
        _H_lfm,
        reference_views={"smollm_135m": _views["smollm_135m"], "qwen_0_6b": _views["qwen_0_6b"]},
        groups=GROUPS,
    )

    _w_vec = _bus.dials.direction("warmth", mode="biorthogonal", unit="sd")
    _rng_c = np.random.default_rng(14)
    _t_steps = 36
    _donor_c = _rng_c.normal(0.0, 1.5, size=(_t_steps, len(_bus.content_basis))) @ _bus.content_basis
    _gain = float(clone_arousal_ui.value)
    _wave = (_gain * (0.65 + 0.35 * np.sin(np.linspace(0, 2.0 * np.pi, _t_steps))))[:, None] * _w_vec[None, :]
    _h_donor = _bus.ports["lfm_onboarded"].decode(_donor_c + _wave)
    _clone = sd.extract_state_clone(_h_donor, bus=_bus, donor_model="lfm_onboarded", n_knots=12)

    _target_c = _rng_c.normal(0.0, 1.3, size=(_t_steps, len(_bus.content_basis))) @ _bus.content_basis
    _h_tts_dry = _bus.ports["pocket_tts"].decode(_target_c)
    _h_tts_cloned = sd.apply_state_clone(_h_tts_dry, _clone, bus=_bus, target_model="pocket_tts")

    _s_dry = _bus.encode("pocket_tts", _h_tts_dry)
    _s_cln = _bus.encode("pocket_tts", _h_tts_cloned)
    _drift_c = float(np.linalg.norm((_s_cln - _s_dry) @ _bus.content_basis.T) / np.sqrt(_t_steps))

    _port_rows = "\n".join(
        f"| `{nm}` | `{pt.obs_dim}D` | **`{pt.heldout_r2:.4f}`** | `{'O(1) Woodbury onboarded' if nm == 'lfm_onboarded' else 'Core calibrated'}` |"
        for nm, pt in _bus.ports.items()
    )
    _tab_bus = mo.vstack(
        [
            mo.hstack([noise_bus_ui, clone_arousal_ui], justify="start", gap=2.0),
            mo.md(
                f"### `StateBus` Ports (`k_bus = {_bus.k_bus}`, `m_eff = {_bus.audit.m_eff}`)\n"
                f"| Model Port | Ambient Dim | Held-Out Shared $R^2$ | Calibration Mode |\n"
                f"| :--- | :---: | :---: | :--- |\n"
                f"{_port_rows}\n\n"
                f"**Cross-Architecture State Clone (`lfm_onboarded → pocket_tts`):** "
                f"Post-transplant `warmth = {_bus.dials.read(_s_cln.mean(0))['warmth']:+.2f} SD` · "
                f"Lexical Content Drift = **`{_drift_c:.2e}`**"
            ),
        ]
    )

    # --- TAB 3: LLM Internal Emotion -> Voice Clause Enactment ---
    _rng_v = np.random.default_rng(5)
    _stances = ["angry", "calm", "excited", "sad"]
    _b_llm = sd.StanceBank.fit_paired(
        np.vstack([np.zeros((1, 20)), _rng_v.normal(size=(4, 20))]), ["neutral"] + _stances, ["p0"] * 5, deconfound_common=True
    )
    _b_tts = sd.StanceBank.fit_paired(
        np.vstack([np.zeros((1, 24)), _rng_v.normal(size=(4, 24))]), ["neutral"] + _stances, ["p0"] * 5, deconfound_common=True
    )
    _bridge = sd.CrossModalStanceBridge.fit(_b_llm, _b_tts)
    _pitch_dir = sd.unit_vec(_rng_v.normal(size=24))
    _energy_dir = sd.unit_vec(_rng_v.normal(size=24))
    _driver = sd.LLMToVoiceDriver(stance_bridge=_bridge, pitch_dir=_pitch_dir, energy_dir=_energy_dir)

    _txt = story_ui.value.strip() or "Calm water, then sudden thunder!"
    _words = _txt.split()
    _split_idx = max(1, len(_words) // 2)
    _w_states = np.zeros((len(_words), 20))
    _w_states[:_split_idx] = _b_llm.neutral_mean + _b_llm.direction(first_stance_ui.value)
    _w_states[_split_idx:] = _b_llm.neutral_mean + _b_llm.direction(second_stance_ui.value)
    _plan = _driver.plan_from_word_states(_txt, _w_states, total_frames=60)

    _p_curve = _plan.frame_trajectory @ _pitch_dir
    _p_mse = 0.22 * _p_curve  # Naive conditional mean E[F0 | text] flattens excursion
    _p_lim = max(float(np.max(np.abs(_p_curve))), 0.5)
    _pts_enacted = " ".join(f"{40 + 440.0 * i / 59.0:.1f},{95 - 65.0 * (_p_curve[i] / _p_lim):.1f}" for i in range(60))
    _pts_mse = " ".join(f"{40 + 440.0 * i / 59.0:.1f},{95 - 65.0 * (_p_mse[i] / _p_lim):.1f}" for i in range(60))
    _svg_voice = (
        '<svg width="510" height="180" viewBox="0 0 510 180" xmlns="http://www.w3.org/2000/svg">'
        '<text x="12" y="18" font-size="13" font-weight="bold" font-family="sans-serif" fill="#0f172a">'
        "Enacted Prosody Trajectory (blue) vs. Flattened MSE Conditional Mean (gray)</text>"
        '<rect x="40" y="28" width="440" height="130" fill="#f8fafc" stroke="#94a3b8"/>'
        f'<polyline fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="4,3" points="{_pts_mse}"/>'
        f'<polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="{_pts_enacted}"/>'
        "</svg>"
    )
    _cl_desc = " → ".join(
        f"`{html.escape(c['text'][:28])}…` (**{c['dominant_emotion']}**, pace `{c['pace_shift']:+.2f}`)"
        for c in _plan.clauses
    )
    _tab_voice = mo.vstack(
        [
            story_ui,
            mo.hstack([first_stance_ui, second_stance_ui], justify="start", gap=2.0),
            mo.md(f"**Detected Clause Bar-Lines:** {_cl_desc}"),
            mo.Html(_svg_voice),
        ]
    )

    mo.vstack(
        [
            mo.md("## `statedrive` · Biorthogonal `DialBank`, Cross-Model `StateBus` & Prosody Enactment"),
            mo.ui.tabs(
                {
                    "1. Biorthogonal DialBank": _tab_dials,
                    "2. Cross-Model StateBus & Onboarding": _tab_bus,
                    "3. Clause Emotion → Voice Driver": _tab_voice,
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
