import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import importlib.util
    import json
    import os
    from pathlib import Path
    import sys

    if not os.environ.get("HF_HOME") and Path("/mnt/Data2/second_home/.cache/huggingface").is_dir():
        os.environ["HF_HOME"] = "/mnt/Data2/second_home/.cache/huggingface"

    _PKG_DIR = Path(__file__).resolve().parents[1]
    _PACKAGES_DIR = _PKG_DIR.parent
    for _p in (_PACKAGES_DIR / "multiobserver", _PKG_DIR):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    import marimo as mo
    import numpy as np
    from PIL import Image
    import torch
    import statedrive as sd

    def _build_synthetic_image_demo(dev: str):
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        core = sd.SharedCore(d_latent=8, k_ambient=16, modality="image", delivery_mode="curved").to(dev).eval()
        core.set_content_basis(rng.normal(size=(3, 16)))

        u_samples = rng.normal(size=(160, 8)).astype(np.float32)
        core.dials = sd.BiorthogonalDialBank.fit(
            u_samples,
            {
                "warmth": u_samples[:, 0] + 0.25 * u_samples[:, 1],
                "brightness": u_samples[:, 1],
                "contrast": u_samples[:, 2],
                "saturation": u_samples[:, 3],
            },
        )
        u0_t = torch.zeros((1, 8), dtype=torch.float32, device=dev)
        with torch.no_grad():
            s0 = core.immerse(u0_t)[0].detach().cpu().numpy().astype(np.float64)
        cb = core.content_basis.detach().cpu().numpy().astype(np.float64)

        dir_coords = {
            "watercolor": [0.3, 0.4, -0.2, 1.1, 1.2, 0.0, 0.0, 0.0],
            "night": [-0.5, -1.3, 0.8, -0.2, 0.0, 1.1, 0.0, 0.0],
            "snow": [-1.2, 0.7, 0.2, -0.6, 0.0, 0.0, 1.1, 0.0],
            "sunset": [1.3, 0.3, 0.4, 0.8, 0.0, 0.0, 0.0, 1.0],
            "autumn": [1.1, 0.1, 0.2, 0.7, 0.5, 0.0, -0.4, 0.6],
        }
        for nm, vec in dir_coords.items():
            du = np.asarray(vec, dtype=np.float32)
            with torch.no_grad():
                s1 = core.immerse(torch.as_tensor(du[None, :], dtype=torch.float32, device=dev))[0].detach().cpu().numpy().astype(np.float64)
            ds = s1 - s0
            ds = ds - (ds @ cb.T) @ cb
            core.register_direction(
                sd.ChartDirection(
                    name=nm,
                    label=nm.capitalize(),
                    category="style",
                    delta_u=du,
                    mu0_s=s0,
                    mu1_s=s0 + ds,
                    pairs=24,
                )
            )

        u_trajs = [rng.normal(size=(6, 8)).astype(np.float32) for _ in range(12)]
        with torch.no_grad():
            s_trajs = [
                core.immerse(torch.as_tensor(u, dtype=torch.float32, device=dev)).detach().cpu().numpy().astype(np.float32)
                for u in u_trajs
            ]

        # 1. Synthetic 28-block DiT (`sana_0_6b`): additive residual stream rotating toward output cone
        W_sem = rng.normal(scale=0.45, size=(16, 24))
        W_out = 0.35 * W_sem + rng.normal(scale=0.70, size=(16, 24))
        dit_trajs = {}
        for l in range(28):
            frac = l / 27.0
            gain = 0.55 + 0.75 * np.sin(np.pi * min(frac / 0.85, 1.0)) if l < 24 else 1.15
            W_l = gain * ((1.0 - frac ** 2) * W_sem + (frac ** 2) * W_out)
            dit_trajs[l] = [(s @ W_l + 0.06 * rng.normal(size=(6, 24))).astype(np.float32) for s in s_trajs]
        v_sana = sd.fit_model_layer_views(
            core,
            dit_trajs,
            u_trajs=u_trajs,
            s_trajs=s_trajs,
            group_ids=list(range(12)),
            model_tag="sana-0.6b-synth",
            modality="image",
            one_shot=True,
            read_reduce="mean",
            max_steer_layers=4,
            enc_steps=15,
            device=dev,
        )

        # 2. Synthetic 9-block U-Net (`sd_1_5`): multi-scale widths with skip-diluted final block L=8
        unet_dims = [16, 16, 20, 24, 28, 28, 24, 20, 16]
        unet_trajs = {}
        for l, d_l in enumerate(unet_dims):
            W_u = rng.normal(scale=0.06 if l == 8 else (0.55 if l in (5, 6, 7) else 0.30), size=(16, d_l))
            if l == 8:
                W_u[:3, :] *= 8.0
            unet_trajs[l] = [(s @ W_u + 0.08 * rng.normal(size=(6, d_l))).astype(np.float32) for s in s_trajs]
        v_sd15 = sd.fit_model_layer_views(
            core,
            unet_trajs,
            u_trajs=u_trajs,
            s_trajs=s_trajs,
            group_ids=list(range(12)),
            model_tag="sd-1.5-synth",
            modality="image",
            one_shot=True,
            read_reduce="mean",
            max_steer_layers=2,
            enc_steps=15,
            device=dev,
        )
        guard = sd.FlowManifoldGuard.analytical(core.d_latent, q=0.995)
        return core, {"sana_0_6b": v_sana, "sd_1_5": v_sd15}, guard

    _cache_env = os.environ.get("STATEDRIVE_CACHE_DIR", "").strip()
    if _cache_env:
        CACHE = Path(_cache_env)
    else:
        CACHE = next(
            (
                cand
                for cand in (
                    _PKG_DIR / "artifacts",
                    _PKG_DIR / "cache",
                    Path("/mnt/Data2/data/research/geomsteer/app/cache"),
                )
                if (cand / "canonical_image_core.pt").is_file()
            ),
            None,
        )
    _dirs_env = os.environ.get("STATEDRIVE_DIRECTIONS_DIR", "").strip()
    if _dirs_env:
        DIRS_DIR = Path(_dirs_env)
    elif CACHE is not None:
        DIRS_DIR = (CACHE.parent / "directions") if (CACHE.parent / "directions").is_dir() else (CACHE / "directions")
    else:
        DIRS_DIR = None
    _has_diffusers = importlib.util.find_spec("diffusers") is not None
    _force_synth = os.environ.get("STATEDRIVE_SYNTHETIC_DEMO", "").strip().lower() in ("1", "true", "yes")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cam_files = {
        "sana_0_6b": "sana-0.6b-512-camera-v2.pt",
        "sana_1_6b": "sana-1.6b-512-camera-v2.pt",
        "sd_1_5": "sd-1.5-camera-v2.pt",
        "sdxl_ssd_1b": "sdxl-ssd-1b-camera-v2.pt",
        "lumina_next": "lumina-next-camera-v2.pt",
    }

    if not _force_synth and _has_diffusers and CACHE is not None and (CACHE / "canonical_image_core.pt").is_file():
        core = sd.SharedCore.load(CACHE / "canonical_image_core.pt", device=dev)
        views_map = {
            k: sd.ModelLayerViews.load(CACHE / fn, device=dev)
            for k, fn in cam_files.items()
            if (CACHE / fn).is_file()
        }
        if not views_map:
            _, views_map, _ = _build_synthetic_image_demo(dev)
        presets_p = CACHE / "image_style_presets.pt"
        if presets_p.is_file():
            guard_blob = torch.load(presets_p, map_location="cpu", weights_only=False)
            guard = sd.FlowManifoldGuard(
                base_radius_max=float(guard_blob["base_radius_max"]),
                logp_floor=float(guard_blob["logp_floor"]),
            )
        else:
            guard = sd.FlowManifoldGuard.analytical(core.d_latent, q=0.995)
        perceiver = (
            sd.ImagePerceiver.load(CACHE / "image_ref_perceiver.pt", device=dev)
            if (CACHE / "image_ref_perceiver.pt").is_file()
            else None
        )
        in_memory_demo = False
        demo_reason = ""
    else:
        core, views_map, guard = _build_synthetic_image_demo(dev)
        perceiver = None
        in_memory_demo = True
        if _force_synth:
            demo_reason = "`STATEDRIVE_SYNTHETIC_DEMO=1` is set"
        elif not _has_diffusers:
            demo_reason = "`diffusers` is not installed in the active Python environment"
        else:
            demo_reason = "no `canonical_image_core.pt` found (set `STATEDRIVE_CACHE_DIR`)"

    pipe_cache = {}
    live_strengths = {"watercolor": 1.3}

    get_selected, set_selected = mo.state(["watercolor"])
    get_pins, set_pins = mo.state([])
    get_rev, set_rev = mo.state(0)
    get_status, set_status = mo.state("")
    return (
        CACHE,
        DIRS_DIR,
        Image,
        cam_files,
        core,
        demo_reason,
        dev,
        get_pins,
        get_rev,
        get_selected,
        get_status,
        guard,
        in_memory_demo,
        json,
        live_strengths,
        mo,
        np,
        perceiver,
        pipe_cache,
        sd,
        set_pins,
        set_rev,
        set_selected,
        set_status,
        torch,
        views_map,
    )


@app.cell(hide_code=True)
def _(demo_reason, in_memory_demo, mo, views_map):
    _model_labels = {
        "sana_0_6b": "Sana-0.6B (28-block DiT)",
        "sana_1_6b": "Sana-1.6B (20-block DiT)",
        "sd_1_5": "Stable Diffusion 1.5 (9-block U-Net)",
        "sdxl_ssd_1b": "SDXL SSD-1B (7-block U-Net)",
        "lumina_next": "Lumina-Next 1.7B (24-block Next-DiT)",
    }
    _model_opts = {lbl: k for k, lbl in _model_labels.items() if k in views_map}
    _default_lbl = next(iter(_model_opts.keys()))
    model_ui = mo.ui.dropdown(
        options=_model_opts,
        value="Sana-0.6B (28-block DiT)" if "Sana-0.6B (28-block DiT)" in _model_opts else _default_lbl,
        label="Backbone",
    )
    prompt_ui = mo.ui.text(
        value="a wooden cabin beside a calm mountain lake with pine trees",
        full_width=True,
        label="Prompt",
    )
    seed_ui = mo.ui.number(start=0, stop=9999, step=1, value=42, label="Seed")
    ortho_ui = mo.ui.dropdown(
        options={
            "Auto (Riemannian Pullback Metric)": "auto",
            "Symmetric (Löwdin Polar)": "symmetric",
            "Sequential (Priority Gram-Schmidt)": "sequential",
            "None (Raw Chart Sum)": "none",
        },
        value="Auto (Riemannian Pullback Metric)",
        label="Multi-Axis Mixing",
    )
    regime_ui = mo.ui.radio(
        options={
            "Intrinsic Semantic Core + Late Step (clean style + shapes locked)": "semantic_late",
            "Intrinsic Semantic Core · All Steps (full artistic restyling)": "semantic_all",
            "Intrinsic Final Readout + Late Step (subtle photometric grade)": "look_keep_shapes",
        },
        value="Intrinsic Semantic Core + Late Step (clean style + shapes locked)",
        label="Layer & Step Regime",
    )
    _mode_note = (
        mo.callout(
            mo.md(
                f"Running with **in-memory synthetic `SharedCore` + `ModelLayerViews`** ({demo_reason})."
            ),
            kind="warn",
        )
        if in_memory_demo
        else mo.md("")
    )

    mo.vstack(
        [
            mo.md("## `statedrive` Curved Shared-Manifold · Multi-Direction Mixer & Style Teacher"),
            _mode_note,
            prompt_ui,
            mo.hstack([model_ui, seed_ui, ortho_ui], justify="start", gap=1.5),
            regime_ui,
        ]
    )
    return model_ui, ortho_ui, prompt_ui, regime_ui, seed_ui


@app.cell(hide_code=True)
def _(CACHE, mo):
    teach_form = (
        mo.md(
            """
            **Create a New Style Direction from Description** *(self-taught on conditional CFG trajectories; edit fields & click button)*
            {name} &nbsp; {neutral} &nbsp; {persist}
            {target}
            """
        )
        .batch(
            name=mo.ui.text(value="", placeholder="e.g. ukiyo-e, cyberpunk, stained-glass", label="New Style Name"),
            neutral=mo.ui.text(value="photograph", label="Neutral Baseline (optional)"),
            persist=mo.ui.checkbox(value=bool(CACHE is not None), label="Save to STATEDRIVE_CACHE_DIR"),
            target=mo.ui.text(
                value="",
                placeholder="e.g. Japanese ukiyo-e woodblock print by Hokusai, bold sumi ink outlines and flat mineral pigments",
                full_width=True,
                label="Target Style Description (phrase added to prompts)",
            ),
        )
        .form(
            submit_button_label="✨ Create & Add Style (~8s on GPU)",
            bordered=True,
            clear_on_submit=True,
            validate=lambda v: (
                "Enter both a Style Name and a Target Style Description."
                if not v or not str(v.get("name", "")).strip() or not str(v.get("target", "")).strip()
                else None
            ),
        )
    )
    teach_form
    return (teach_form,)


@app.cell(hide_code=True)
def _(
    CACHE,
    DIRS_DIR,
    cam_files,
    core,
    dev,
    get_status,
    guard,
    in_memory_demo,
    json,
    live_strengths,
    mo,
    model_ui,
    np,
    perceiver,
    pipe_cache,
    sd,
    set_rev,
    set_selected,
    set_status,
    teach_form,
    views_map,
):
    if teach_form.value is not None:
        _vals = teach_form.value
        _nm_raw = str(_vals.get("name", "")).strip()
        _tg_raw = str(_vals.get("target", "")).strip()
        if _nm_raw and _tg_raw:
            _mkey = model_ui.value
            _views = views_map[_mkey]
            if in_memory_demo:
                _rng = np.random.default_rng(abs(hash(_nm_raw + _tg_raw)) % (2 ** 31))
                _synth_stats = {
                    l: sd.stats_from_direction(_rng.normal(size=A_l.shape[0]), np.zeros(A_l.shape[0]), size=4.0)
                    for l, A_l in _views.A_layers.items()
                }
                _cd = _views.register_layer_contrast(core, _nm_raw, _synth_stats, label=_nm_raw)
            else:
                _adapter = sd.get_adapter(_mkey)
                if _mkey not in pipe_cache:
                    pipe_cache[_mkey] = _adapter.load(device=dev)
                _pipe = pipe_cache[_mkey]
                _cd = sd.teach_image_direction(
                    core,
                    _views,
                    _adapter,
                    _pipe,
                    name=_nm_raw,
                    target=_tg_raw,
                    neutral=str(_vals.get("neutral", "")).strip(),
                    guard=guard,
                    perceiver=perceiver,
                    device=dev,
                )
            if bool(_vals.get("persist", False)) and CACHE is not None and DIRS_DIR is not None:
                DIRS_DIR.mkdir(parents=True, exist_ok=True)
                CACHE.mkdir(parents=True, exist_ok=True)
                (DIRS_DIR / f"image-{_cd.name}.json").write_text(
                    json.dumps(
                        {
                            "name": _cd.name,
                            "label": _nm_raw,
                            "neutral": str(_vals.get("neutral", "")).strip(),
                            "target": _tg_raw,
                            "prompts": list(sd.DEFAULT_IMAGE_SUBJECTS),
                        },
                        indent=2,
                    )
                )
                core.save(CACHE / "canonical_image_core.pt")
                _views.save(CACHE / cam_files[_mkey])
                _saved_note = " and saved to disk."
            else:
                _saved_note = " (in-memory)."

            live_strengths[_cd.name] = 1.3
            set_selected(lambda cur: cur if _cd.name in cur else list(cur) + [_cd.name])
            set_status(
                f"Created & selected `{_cd.name}` (`||Δu|| = {float((_cd.delta_u ** 2).sum() ** 0.5):.2f}`) "
                f"on `{_mkey}`{_saved_note}"
            )
            set_rev(lambda r: r + 1)

    mo.callout(mo.md(get_status()), kind="success") if get_status() else None
    return


@app.cell(hide_code=True)
def _(core, get_pins, get_rev, get_selected, mo, set_pins, set_selected):
    _ = get_rev()
    _dirs = sorted(core.directions.keys())
    _dials = list(core.dials.names) if core.dials is not None else []
    _all_axes = _dirs + [d for d in _dials if d not in _dirs]

    _cur_sel = [x for x in get_selected() if x in _all_axes]
    _cur_pin = [x for x in get_pins() if x in _all_axes]

    active_dirs_ui = mo.ui.multiselect(
        options=_all_axes,
        value=_cur_sel,
        label="Active Steered Directions (click to add/remove multiple)",
        on_change=set_selected,
    )
    pinned_dirs_ui = mo.ui.multiselect(
        options=_all_axes,
        value=_cur_pin,
        label="Pinned Invariant Axes (optional)",
        on_change=set_pins,
    )

    mo.hstack([active_dirs_ui, pinned_dirs_ui], justify="start", gap=2.0)
    return active_dirs_ui, pinned_dirs_ui


@app.cell(hide_code=True)
def _(active_dirs_ui, live_strengths, mo):
    selected_names = list(active_dirs_ui.value)

    def _save_str(nm: str, val: float) -> None:
        live_strengths[nm] = float(val)

    strength_sliders = mo.ui.array(
        [
            mo.ui.slider(
                start=-2.0,
                stop=2.0,
                step=0.1,
                value=float(live_strengths.get(nm, 1.1)),
                debounce=True,
                label=f"`{nm}` strength",
                on_change=lambda v, name=nm: _save_str(name, v),
            )
            for nm in selected_names
        ]
    )

    (
        mo.vstack([mo.md("**Per-Direction Strengths:**"), *list(strength_sliders)])
        if selected_names
        else mo.callout(
            mo.md("No directions selected — pick one or more in **Active Steered Directions** above."),
            kind="info",
        )
    )
    return selected_names, strength_sliders


@app.cell(hide_code=True)
def _(core, get_rev, mo, model_ui, regime_ui, sd, views_map):
    _ = get_rev()
    active_views = views_map[model_ui.value]
    geom = active_views.layer_geometry(core)
    _max_sem = 3 if len(geom["layers"]) <= 10 else 4

    if regime_ui.value == "semantic_all":
        chosen_layers, chosen_read, _ = active_views.select_layers(
            core, goal="semantic", max_steer_layers=_max_sem
        )
        start_f, ramp_f = 0.0, 0.0
    elif regime_ui.value == "look_keep_shapes":
        chosen_layers, chosen_read, _ = active_views.select_layers(
            core, goal="look_keep_shapes", max_steer_layers=2
        )
        start_f, ramp_f = 0.65, 0.15
    else:
        chosen_layers, chosen_read, _ = active_views.select_layers(
            core, goal="semantic", max_steer_layers=_max_sem
        )
        start_f, ramp_f = 0.35, 0.15

    if "sana_0_6b" in views_map and "sd_1_5" in views_map:
        align_info = sd.align_layers_across_models(core, views_map["sana_0_6b"], views_map["sd_1_5"])
        _align_note = f"*(Cross-architecture `Sana-0.6B ↔ SD-1.5` Fisher path mean cosine: `{align_info['mean_path_cosine']:.3f}`)*"
    else:
        _align_note = ""
    _pk = geom["semantic_peak_layer"]

    mo.md(
        f"""
        **Intrinsic Layer Diagnostics (`0..{geom['layers'][-1]}` stored, zero `%` rules):**
        `chart_read_layer = L{active_views.chart_read_layer}` ·
        `semantic_peak = L{_pk}` (`R²_style = {geom['style_r2'][_pk]:.3f}`, `c_out = {geom['output_alignment'][_pk]:+.3f}`) ·
        **Active `steer_layers = {chosen_layers}`** ·
        `step_window = start_frac {start_f:.2f}` ·
        {_align_note}
        """
    )
    return active_views, chosen_layers, ramp_f, start_f


@app.cell(hide_code=True)
def _(
    Image,
    active_views,
    chosen_layers,
    core,
    dev,
    get_rev,
    guard,
    in_memory_demo,
    mo,
    model_ui,
    np,
    ortho_ui,
    pinned_dirs_ui,
    pipe_cache,
    prompt_ui,
    ramp_f,
    sd,
    seed_ui,
    selected_names,
    start_f,
    strength_sliders,
    torch,
):
    _ = get_rev()
    steps = 14 if model_ui.value in ("sana_0_6b", "sana_1_6b") else 20

    sched = sd.late_step_schedule(steps, start_frac=start_f, ramp_frac=ramp_f) if start_f > 0 else None
    slider_vals = list(strength_sliders.value)

    chart_axes = [
        sd.ChartAxis(
            direction=nm,
            layers=chosen_layers,
            strength=float(slider_vals[idx]),
            priority=len(selected_names) - idx,
            schedule=sched,
            floor=False,
        )
        for idx, nm in enumerate(selected_names)
        if idx < len(slider_vals) and abs(float(slider_vals[idx])) > 1e-6
    ]
    active_set = {ax.direction for ax in chart_axes}
    chart_pins = [
        sd.ChartPin(name=p_nm, free=True)
        for p_nm in pinned_dirs_ui.value
        if p_nm not in active_set
    ]

    if chart_axes or chart_pins:
        plan = sd.ChartPlan(
            axes=chart_axes,
            pins=chart_pins,
            protect_content=True,
            ortho_mode=ortho_ui.value,
            ortho_metric="pullback",
            guard=guard,
            feedback_regime=sd.FeedbackRegime.CLOSED_LOOP,
            floor=False,
        )
        hook = sd.compile_chart_plan(core, active_views, plan, device=dev)
        oinfo = getattr(hook, "ortho_info", {"mode": "none", "max_abs_cos": 0.0})
    else:
        hook = None
        oinfo = {"mode": "none", "max_abs_cos": 0.0}

    def _render_synthetic_pair(seed_val: int, hk) -> tuple:
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 512), np.linspace(-1.0, 1.0, 512), indexing="ij")
        phase = 0.25 * (int(seed_val) % 7)
        mtn = (yy > (-0.28 + 0.16 * np.sin(3.5 * xx + phase))).astype(np.float32)
        lake = (yy > 0.34).astype(np.float32)
        cabin = ((np.abs(xx + 0.08) < 0.18) & (yy > 0.04) & (yy < 0.34)).astype(np.float32)
        base_rgb = np.stack(
            [
                0.42 - 0.12 * yy + 0.18 * mtn * (1.0 - lake) + 0.28 * cabin,
                0.56 - 0.08 * yy + 0.14 * mtn * (1.0 - lake) + 0.12 * cabin - 0.06 * lake,
                0.74 - 0.06 * yy - 0.08 * cabin + 0.08 * lake,
            ],
            axis=-1,
        )
        im_dry = Image.fromarray((np.clip(base_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        if hk is None:
            return im_dry, im_dry
        crl = int(active_views.chart_read_layer)
        l_eval = chosen_layers[0]
        row_crl = torch.as_tensor(active_views.mu_layers[crl][None, :], dtype=torch.float32, device=dev)
        row_st = torch.as_tensor(active_views.mu_layers[l_eval][None, :], dtype=torch.float32, device=dev)
        with torch.no_grad():
            _ = hk(steps - 1, crl, row_crl)
            out_st = hk(steps - 1, l_eval, row_st)
        s_shift = active_views.read_shared_wls(l_eval, out_st)[0]
        tint = np.array(
            [
                0.10 * float(s_shift[0]) - 0.06 * float(s_shift[1]),
                0.05 * float(s_shift[1]) + 0.04 * float(s_shift[2]),
                -0.08 * float(s_shift[0]) + 0.10 * float(s_shift[2]),
            ],
            dtype=np.float32,
        )
        contrast = float(np.clip(1.0 + 0.08 * float(s_shift[3]), 0.75, 1.35))
        steered_rgb = (base_rgb - 0.5) * contrast + 0.5 + tint[None, None, :]
        im_st = Image.fromarray((np.clip(steered_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        return im_dry, im_st

    if in_memory_demo:
        dry_img, steered_img = _render_synthetic_pair(int(seed_ui.value), hook)
    else:
        adapter = sd.get_adapter(model_ui.value)
        if model_ui.value not in pipe_cache:
            pipe_cache[model_ui.value] = adapter.load(device=dev)
        pipe = pipe_cache[model_ui.value]
        dry_img = adapter.generate_image(
            pipe, prompt_ui.value, edit_fn=None, device=dev, num_inference_steps=steps, seed=int(seed_ui.value)
        )
        steered_img = (
            adapter.generate_image(
                pipe, prompt_ui.value, edit_fn=hook, device=dev, num_inference_steps=steps, seed=int(seed_ui.value)
            )
            if hook is not None
            else dry_img
        )

    edge_r = sd.sobel_edge_correlation(np.asarray(dry_img), np.asarray(steered_img))
    parts = [f"`{ax.direction}` ({ax.strength:+.1f})" for ax in chart_axes]
    parts += [f"📌 `{p.name}`" for p in chart_pins]
    mix_desc = " + ".join(parts) if parts else "`(unsteered)`"

    mo.vstack(
        [
            mo.md(
                f"### Side-by-Side · Sobel Shape-Lock `r = {edge_r:.3f}` · "
                f"Pullback Mixing: `{oinfo['mode']}` (`max |cos_g| = {oinfo['max_abs_cos']:.3f}`)"
            ),
            mo.hstack(
                [
                    mo.vstack([mo.md("**Unsteered Baseline**"), dry_img], align="center"),
                    mo.vstack(
                        [
                            mo.md(f"**Steered: {mix_desc} @ `{chosen_layers}`**"),
                            steered_img,
                        ],
                        align="center",
                    ),
                ],
                justify="center",
                gap=2.0,
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
