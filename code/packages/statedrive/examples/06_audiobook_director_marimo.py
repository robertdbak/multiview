import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import html
    import importlib.util
    import os
    from pathlib import Path
    import re
    import sys

    if not os.environ.get("HF_HOME") and Path("/mnt/Data2/second_home/.cache/huggingface").is_dir():
        os.environ["HF_HOME"] = "/mnt/Data2/second_home/.cache/huggingface"

    _PKG_DIR = Path(__file__).resolve().parents[1]
    _PACKAGES_ROOT = _PKG_DIR.parent
    for _p in (_PACKAGES_ROOT / "multiobserver", _PACKAGES_ROOT / "llm-cartography", _PKG_DIR):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    import llm_cartography as lc
    import marimo as mo
    import numpy as np
    import statedrive as sd

    # Pure-NumPy / Pyodide WASM compatible by default; upgrades to PyTorch + Pocket-TTS when present!
    HAS_TORCH = importlib.util.find_spec("torch") is not None
    HAS_POCKET_TTS = HAS_TORCH and (importlib.util.find_spec("pocket_tts") is not None)
    _cache_env = os.environ.get("STATEDRIVE_CACHE_DIR", "").strip()
    APP_CACHE = Path(_cache_env) if _cache_env else Path("/mnt/Data2/data/research/geomsteer/app/cache")
    _cap_env = os.environ.get("STATEDRIVE_CAPTURE_DIR", "").strip()
    CAP_LLM_DIR = (
        (Path(_cap_env) / "clean_text_llm" if (Path(_cap_env) / "clean_text_llm").is_dir() else Path(_cap_env))
        if _cap_env
        else Path("/mnt/Data2/data/research/geomsteer/research/data/capture/clean_text_llm")
    )

    VOICES = ["alba", "azelma", "fantine", "marius", "javert", "eponine", "george", "eve"]
    CHAPTERS = lc.build_book_demo_passages()

    CARTO = lc.LLMCartography.load_default()
    CARTO.load_live_model("SmolLM-135M")

    # Load commercial-clean StanceBank if cached on workstation, else deterministic pure-NumPy StanceBank
    _sb_path = CAP_LLM_DIR / "SmolLM-135M_stance_bank_commercial.npz"
    if _sb_path.is_file():
        STANCE_LLM = sd.StanceBank.load_npz(_sb_path, deconfound_common=True)
    else:
        _rng = np.random.default_rng(21)
        _emos = ["calm", "excited", "angry", "sad", "warm", "tense"]
        STANCE_LLM = sd.StanceBank.fit_paired(
            np.vstack([np.zeros((1, 64)), _rng.standard_normal((len(_emos), 64))]),
            ["neutral", *_emos],
            ["p0"] * (len(_emos) + 1),
            deconfound_common=True,
        )

    _rng_t = np.random.default_rng(22)
    STANCE_TTS = sd.StanceBank.fit_paired(
        np.vstack([np.zeros((1, 32)), _rng_t.standard_normal((len(STANCE_LLM.stances), 32))]),
        ["neutral", *list(STANCE_LLM.stances)],
        ["p0"] * (len(STANCE_LLM.stances) + 1),
        deconfound_common=True,
    )
    BRIDGE = sd.CrossModalStanceBridge.fit(STANCE_LLM, STANCE_TTS)
    DRIVER = sd.LLMToVoiceDriver(
        stance_bridge=BRIDGE,
        pitch_dir=sd.unit_vec(_rng_t.standard_normal(32)),
        energy_dir=sd.unit_vec(_rng_t.standard_normal(32)),
    )
    TTS_CACHE: dict = {}

    return (
        APP_CACHE,
        CARTO,
        CHAPTERS,
        DRIVER,
        HAS_POCKET_TTS,
        STANCE_LLM,
        TTS_CACHE,
        VOICES,
        html,
        lc,
        mo,
        np,
        re,
        sd,
    )


@app.cell(hide_code=True)
def _(CHAPTERS, HAS_POCKET_TTS, STANCE_LLM, VOICES, mo):
    _ch_opts = {c["title"]: idx for idx, c in enumerate(CHAPTERS)}
    chapter_ui = mo.ui.dropdown(options=_ch_opts, value=next(iter(_ch_opts.keys())), label="Story Chapter")
    narrator_voice_ui = mo.ui.dropdown(options={v.capitalize(): v for v in VOICES}, value="Alba", label="Narrator Voice")
    emotion_ui = mo.ui.dropdown(
        options={s: s for s in STANCE_LLM.stances[:12]},
        value=STANCE_LLM.stances[0],
        label="Steered Emotion Override",
    )
    intensity_ui = mo.ui.slider(start=0.0, stop=2.2, step=0.2, value=1.2, label="Curved Steering Intensity (×)")
    synth_btn = mo.ui.run_button(
        label="🔊 Synthesize Selected Quote in 24 kHz Pocket-TTS (Dry vs. SharedCore Steered)"
        if HAS_POCKET_TTS
        else "ℹ️ Pocket-TTS requires local PyTorch `.venv` (Coref & Prosody Director active in pure NumPy/WASM)"
    )
    return chapter_ui, emotion_ui, intensity_ui, narrator_voice_ui, synth_btn


@app.cell(hide_code=True)
def _(
    APP_CACHE,
    CARTO,
    CHAPTERS,
    DRIVER,
    HAS_POCKET_TTS,
    STANCE_LLM,
    TTS_CACHE,
    VOICES,
    chapter_ui,
    emotion_ui,
    html,
    intensity_ui,
    mo,
    narrator_voice_ui,
    np,
    re,
    sd,
    synth_btn,
):
    _ch = CHAPTERS[int(chapter_ui.value)]
    # 1. Coreference & Untagged Quote Resolution via `llm_cartography.trace_book_passage` (zero reinvented JS!)
    _trace = CARTO.trace_book_passage(_ch["passage"], _ch["characters"])
    _chars = list(_trace["character_names"])
    _cast = {"Narrator": narrator_voice_ui.value}
    for _ci, _cnm in enumerate(_chars):
        _cast[_cnm] = VOICES[(_ci + 1) % len(VOICES)]

    # 2. Prosody Trajectory Planning via `statedrive.LLMToVoiceDriver`
    _clean_txt = _trace["clean_passage"]
    _quotes = [m.group(1) for m in re.finditer(r'"([^"]{6,180})"', _clean_txt)]
    _sample_line = _quotes[0] if _quotes else _clean_txt[:140]
    _words = _sample_line.split()
    _emo_vec = STANCE_LLM.neutral_mean + float(intensity_ui.value) * STANCE_LLM.direction(emotion_ui.value)
    _w_states = np.repeat(_emo_vec[None, :], max(1, len(_words)), axis=0)
    _plan = DRIVER.plan_from_word_states(_sample_line, _w_states, total_frames=48)

    _ment_rows = "\n".join(
        f"| `#{m['token_idx']}` `{m['surface']}` (`{m['mention_kind']}`) | **{m['name']}** (`{_cast.get(m['name'], 'alba')}`) | _{html.escape(m['snippet'])}_ |"
        for m in _trace["mentions"][:10]
    )

    # 3. Optional 24 kHz Pocket-TTS Synthesis via `statedrive.get_adapter("pocket_tts")` + `SharedCore`
    _audio_panel = mo.callout(
        mo.md(
            f"**Selected Line for Synthesis:** *\"{html.escape(_sample_line)}\"* · "
            f"Click the button above to render **24 kHz Dry vs. `SharedCore` Curved-Manifold Steered** audio."
        ),
        kind="info",
    )
    if synth_btn.value and HAS_POCKET_TTS:
        import torch

        _adapter = sd.get_adapter("pocket_tts")
        if "tts" not in TTS_CACHE:
            _dev = "cuda" if torch.cuda.is_available() else "cpu"
            TTS_CACHE["tts"] = _adapter.load(device=_dev)
            TTS_CACHE["dev"] = _dev
        _tts = TTS_CACHE["tts"]
        _dev = TTS_CACHE["dev"]
        _sr = _adapter.sample_rate(_tts)
        _vs_dry = _adapter.get_voice_state(_tts, _cast.get(_chars[0], narrator_voice_ui.value))
        _wav_dry = _adapter.generate_audio(_tts, _vs_dry, _sample_line)

        _core_p = APP_CACHE / "canonical_speech_core_commercial.pt"
        _cam_p = APP_CACHE / "pockettts-camera-commercial-v2.pt"
        if _core_p.is_file() and _cam_p.is_file() and float(intensity_ui.value) > 0.0:
            _core = sd.SharedCore.load(_core_p, device=_dev)
            _cam = sd.ModelLayerViews.load(_cam_p, device=_dev)
            _dir_nm = emotion_ui.value if emotion_ui.value in _core.directions else next(iter(_core.directions.keys()))
            _cplan = sd.ChartPlan(
                axes=[sd.ChartAxis(direction=_dir_nm, layers=list(_cam.steer_layers), strength=float(intensity_ui.value))],
                pins=[sd.ChartPin(name="formants", free=True)] if "formants" in _core.directions else [],
                protect_content=True,
            )
            _hk = _adapter.compile_chart(_core, _cam, _adapter.scale_plan(_cplan), device=_dev)
            _plug = _adapter.make_plug(_tts, device=_dev)
            _vs_st = _adapter.get_voice_state(_tts, _cast.get(_chars[0], narrator_voice_ui.value))
            with _plug.steer(_hk):
                _wav_st = _adapter.generate_audio(_tts, _vs_st, _sample_line)
        else:
            _wav_st = _wav_dry

        _audio_panel = mo.hstack(
            [
                mo.vstack([mo.md("**Dry Pocket-TTS (24 kHz)**"), mo.audio(_wav_dry, rate=_sr)]),
                mo.vstack(
                    [
                        mo.md(f"**Steered (`{emotion_ui.value}` × `{intensity_ui.value:.1f}`, `formants` pinned)**"),
                        mo.audio(_wav_st, rate=_sr),
                    ]
                ),
            ],
            justify="start",
            gap=2.0,
        )

    mo.vstack(
        [
            mo.md(
                "## `statedrive` + `llm-cartography` · Neural Audiobook Director\n"
                "*Zero reinvented JS/WASM: uses `LLMCartography.trace_book_passage`, `StanceBank`, `LLMToVoiceDriver`, and `PocketTTSAdapter` directly.*"
            ),
            mo.hstack([chapter_ui, narrator_voice_ui, emotion_ui, intensity_ui], justify="start", gap=1.2),
            synth_btn,
            _audio_panel,
            mo.md(
                f"### Character Casting & Coreference (`L0 = {_trace['L0_non_name_auroc']}` → Peak `L{_trace['peak_layer']} = {_trace['peak_auroc']:.3f}`)\n"
                f"**Auto-Cast Voices:** " + ", ".join(f"**{k}** → `{v}`" for k, v in _cast.items()) + "\n\n"
                f"| Token & Mention Kind | Resolved Speaker (Voice) | Context |\n"
                f"| :--- | :--- | :--- |\n"
                f"{_ment_rows}"
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
