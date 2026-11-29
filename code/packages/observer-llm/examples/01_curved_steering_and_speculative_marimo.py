import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import html
    from pathlib import Path
    import re
    import sys

    _PKG_DIR = Path(__file__).resolve().parents[1]
    _PACKAGES_ROOT = _PKG_DIR.parent
    for _p in (
        _PACKAGES_ROOT / "multiobserver",
        _PACKAGES_ROOT / "statedrive",
        _PACKAGES_ROOT / "unbundle",
        _PACKAGES_ROOT / "llm-cartography",
        _PKG_DIR,
    ):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    import marimo as mo
    import multiobserver as mobs
    import numpy as np
    import observer_llm as ollm

    # Discover pre-calibrated MultiObserverBundle archives in artifacts/
    _avail = [b for b in ollm.list_available_bundles() if b["kind"] == "MultiObserverBundle"]
    BUNDLES = {}
    for _b in _avail:
        try:
            _loaded = ollm.MultiObserverBundle.load_npz(_b["path"])
            BUNDLES[f"{_loaded.model_name} ({_b['size_kb']} KB)"] = _loaded
        except Exception:
            pass

    if not BUNDLES:
        # Guaranteed self-contained synthetic fallback
        _rng_b = np.random.default_rng(3)
        _S = _rng_b.standard_normal((96, 6))
        _ls = {
            lyr: _S @ _rng_b.standard_normal((6, 64)) + 0.25 * _rng_b.standard_normal((96, 64))
            for lyr in (1, 4, 8, 12)
        }
        BUNDLES["Synthetic-12L (in-memory)"] = ollm.MultiObserverBundle.fit(
            _ls,
            model_name="Synthetic-12L",
            observer_layers=(1, 4, 8, 12),
            k_shared=6,
            attributes={"candor": _S[:, 0], "conciseness": _S[:, 1]},
        )

    # Pre-calibrate curved 2D hollow phase shell + 3D rotary screw DirectionBank for Tab 2
    _rng = np.random.default_rng(17)
    N_SH, D_SH = 64, 32
    U_GRID = np.linspace(-1.0, 1.0, N_SH)
    SHELL_2D = np.column_stack([np.cos(1.35 * U_GRID), np.sin(1.35 * U_GRID)])
    SCREW_3D = mobs.generate_screw(slopes=0.32, pitch=0.12, steps=N_SH, z0=-3.8)
    Q_BASIS, _ = np.linalg.qr(_rng.standard_normal((D_SH, 6)))
    H_SHELL_L3 = SHELL_2D @ Q_BASIS[:, :2].T + 0.015 * _rng.standard_normal((N_SH, D_SH))
    H_SCREW_L5 = SCREW_3D @ Q_BASIS[:, 2:5].T + 0.015 * _rng.standard_normal((N_SH, D_SH))
    DB_CURVED = ollm.DirectionBank.fit_targets(
        {1: 0.2 * _rng.standard_normal((N_SH, D_SH)), 3: H_SHELL_L3, 7: 0.2 * _rng.standard_normal((N_SH, D_SH))},
        {"phase_shell": U_GRID},
    ).merge(
        ollm.DirectionBank.fit_targets(
            {1: 0.2 * _rng.standard_normal((N_SH, D_SH)), 5: H_SCREW_L5, 7: 0.2 * _rng.standard_normal((N_SH, D_SH))},
            {"rotary_screw": U_GRID},
        )
    )

    return BUNDLES, DB_CURVED, D_SH, H_SHELL_L3, Q_BASIS, SHELL_2D, U_GRID, html, mo, mobs, np, ollm, re


@app.cell(hide_code=True)
def _(BUNDLES, mo):
    _b_keys = list(BUNDLES.keys())
    bundle_ui = mo.ui.dropdown(options={k: k for k in _b_keys}, value=_b_keys[0], label="Calibrated LLM Bundle")
    conflict_inj_ui = mo.ui.slider(
        start=0.0,
        stop=8.0,
        step=0.5,
        value=0.0,
        label="Injected Single-Layer Conflict Perturbation (σ)",
    )
    start_idx_ui = mo.ui.slider(start=4, stop=58, step=2, value=14, label="Starting Shell Point Index")
    delta_u_ui = mo.ui.slider(start=-1.4, stop=1.4, step=0.1, value=0.9, label="Target Intrinsic Shift Δu")
    spec_doc_ui = mo.ui.text_area(
        value=(
            "The MultiObserverBundle calibrates MinimalCoreAlgebra across four non-redundant transformer layers "
            "using cross-observer covariance with zero single-view PCA. During greedy generation, "
            "PromptSuffixLookupIndex proposes zero-MAC multi-token draft bursts from prompt n-grams."
        ),
        rows=4,
        full_width=True,
        label="Context Document / Prompt Stream (indexed in <10 µs by `PromptSuffixLookupIndex`)",
    )
    spec_prefix_ui = mo.ui.text(
        value="MinimalCoreAlgebra across four",
        full_width=True,
        label="Current Generation Tail (type any 3-4 word phrase from the context above!)",
    )
    max_k_ui = mo.ui.slider(start=1, stop=8, step=1, value=5, label="Max Speculative Draft Burst (max_k)")
    return bundle_ui, conflict_inj_ui, delta_u_ui, max_k_ui, spec_doc_ui, spec_prefix_ui, start_idx_ui


@app.cell(hide_code=True)
def _(
    BUNDLES,
    DB_CURVED,
    D_SH,
    Q_BASIS,
    SHELL_2D,
    bundle_ui,
    conflict_inj_ui,
    delta_u_ui,
    html,
    max_k_ui,
    mo,
    np,
    ollm,
    re,
    spec_doc_ui,
    spec_prefix_ui,
    start_idx_ui,
):
    # --- TAB 1: Real Calibrated Qwen / Synthetic MultiObserverBundle Inspector ---
    _bnd = BUNDLES[bundle_ui.value]
    _ident = _bnd.algebraic_identities()
    _rng_s = np.random.default_rng(9)
    _z_lat = 0.65 * _rng_s.standard_normal(_bnd.core.k_)

    # Synthesize a consistent multi-layer hidden state at the bundle's calibrated observer layers, plus optional layer conflict
    _layer_states = {}
    for _idx, (_lyr, _onm) in enumerate(zip(_bnd.observer_layers, _bnd.observer_names)):
        _obs_coord = _bnd.core.mu_[_onm] + _bnd.core.A_[_onm] @ _z_lat
        if _idx == len(_bnd.observer_layers) - 1 and float(conflict_inj_ui.value) > 0.0:
            _obs_coord = _obs_coord + float(conflict_inj_ui.value) * np.ones_like(_obs_coord)
        _layer_states[int(_lyr)] = _bnd.obs_means[_onm] + _bnd.V_obs[_onm] @ _obs_coord

    _snap = _bnd.read_states(_layer_states)
    _dial_str = (
        ", ".join(f"`{k} = {v:+.2f} SD`" for k, v in _snap.dials.items()) if _snap.dials else "*(none calibrated)*"
    )
    _sink_rows = "\n".join(
        f"| Layer `L{lyr}` (`{onm}`) | `{_bnd.V_obs[onm].shape[1]}D` | `{_bnd.scrubbers[onm].n_sinks_}` | "
        f"`{tuple(round(float(r), 4) for r in _bnd.scrubbers[onm].sink_energy_ratios_) if _bnd.scrubbers[onm].sink_energy_ratios_ else f'{_bnd.scrubbers[onm].n_sinks_}D basis scrubbed'}` |"
        for lyr, onm in zip(_bnd.observer_layers, _bnd.observer_names)
    )
    _align_md = ""
    if _bnd.direction_bank is not None and _bnd.direction_bank.loci:
        _loc_rows = "\n".join(
            f"| `{loc.id}` | `L{loc.layer}` | `{loc.shape_family}` (`{loc.ambient_dim}D`) | `{loc.cv_auroc:.4f}` |"
            for loc in _bnd.direction_bank.loci.values()
        )
        _align_md = (
            "\n\n#### Calibrated Curved `DirectionBank` & Alignment Manifolds\n"
            "| Locus ID | Peak Layer | Harmonic Chart Family | Held-Out `cv_auroc` |\n"
            "| :--- | :---: | :---: | :---: |\n"
            f"{_loc_rows}"
        )
    _tab_bnd = mo.vstack(
        [
            mo.hstack([bundle_ui, conflict_inj_ui], justify="start", gap=2.0),
            mo.md(
                f"### Bundle `{_bnd.model_name}` · `{_bnd.hidden_size}D` Hidden Stream · `{_bnd.num_layers}` Layers\n"
                f"- **Algebraic Identities:** `glasses_error = {_ident.get('glasses_error', 0.0):.2e}` · "
                f"`biorthogonal_error = {_ident.get('biorthogonal_error', 0.0):.2e}`\n"
                f"- **Live `ObserverSnapshot` Reading:** `regime_z = {_snap.regime_z:+.2f}` · "
                f"**`conflict_z = {_snap.conflict_z:+.2f}`** · `verdict = {_snap.verdict}` · Dials: {_dial_str}\n\n"
                f"| Selected Observer Layer | Cross-Observer Basis Dim | Scrubbed Norm Sinks | Sink Energy Ratios |\n"
                f"| :--- | :---: | :---: | :--- |\n"
                f"{_sink_rows}"
                f"{_align_md}"
            ),
        ]
    )

    # --- TAB 2: Curved Manifold Chart Transport vs. Naive Linear Vector Addition ---
    _i0 = int(start_idx_ui.value)
    _du = float(delta_u_ui.value)
    _ambient_perp = 5.0 * Q_BASIS[:, 5]
    _h_start = SHELL_2D[_i0] @ Q_BASIS[:, :2].T + _ambient_perp

    # 1) Uniform harmonic manifold chart transport + spherical norm absorption
    _hk = DB_CURVED.compile_steer_hook({"phase_shell": _du})
    _h_chart = _hk(0, 3, _h_start.copy())

    # 2) Naive linear chord vector addition h + du * chord_dir
    _chord_dir = (SHELL_2D[-1] - SHELL_2D[0]) @ Q_BASIS[:, :2].T
    _chord_dir /= max(float(np.linalg.norm(_chord_dir)), 1e-12)
    _h_lin = _h_start + _du * _chord_dir

    _r_start, _off_start, _ = DB_CURVED.read_states({3: _h_start, 7: np.zeros(D_SH)})
    _r_chart, _off_chart, _ = DB_CURVED.read_states({3: _h_chart, 7: np.zeros(D_SH)})
    _r_lin, _off_lin, _ = DB_CURVED.read_states({3: _h_lin, 7: np.zeros(D_SH)})

    _norm_0 = float(np.linalg.norm(_h_start))
    _norm_chart = float(np.linalg.norm(_h_chart))
    _norm_lin = float(np.linalg.norm(_h_lin))

    def _xy_svg(pt_2d: np.ndarray) -> tuple[float, float]:
        return 190.0 + 125.0 * float(pt_2d[0]), 165.0 - 115.0 * float(pt_2d[1])

    _arc_pts = " ".join(f"{_xy_svg(p)[0]:.1f},{_xy_svg(p)[1]:.1f}" for p in SHELL_2D)
    _p0 = _xy_svg(_h_start @ Q_BASIS[:, :2])
    _pc = _xy_svg(_h_chart @ Q_BASIS[:, :2])
    _pl = _xy_svg(_h_lin @ Q_BASIS[:, :2])

    _svg_shell = (
        '<svg width="420" height="295" viewBox="0 0 420 295" xmlns="http://www.w3.org/2000/svg">'
        '<rect x="15" y="15" width="390" height="265" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>'
        f'<polyline fill="none" stroke="#94a3b8" stroke-width="2.5" points="{_arc_pts}"/>'
        f'<line x1="{_p0[0]:.1f}" y1="{_p0[1]:.1f}" x2="{_pl[0]:.1f}" y2="{_pl[1]:.1f}" stroke="#dc2626" stroke-width="2" stroke-dasharray="4,3"/>'
        f'<circle cx="{_p0[0]:.1f}" cy="{_p0[1]:.1f}" r="6" fill="#0f172a"/>'
        f'<circle cx="{_pc[0]:.1f}" cy="{_pc[1]:.1f}" r="6.5" fill="#16a34a"/>'
        f'<circle cx="{_pl[0]:.1f}" cy="{_pl[1]:.1f}" r="6.5" fill="#dc2626"/>'
        '<text x="26" y="36" font-size="12" font-weight="bold" font-family="sans-serif" fill="#0f172a">2D Hollow Phase Shell Projection</text>'
        '<text x="26" y="254" font-size="11" font-family="sans-serif" fill="#0f172a">● Start  🟢 Manifold Chart Transport  🔴 Linear h + Δu·v</text>'
        "</svg>"
    )

    _tab_curved = mo.vstack(
        [
            mo.hstack([start_idx_ui, delta_u_ui], justify="start", gap=2.0),
            mo.hstack(
                [
                    mo.Html(_svg_shell),
                    mo.md(
                        f"### Chart Geometry (`phase_shell` dim=`{DB_CURVED.loci['phase_shell'].ambient_dim}D`, `rotary_screw` dim=`{DB_CURVED.loci['rotary_screw'].ambient_dim}D`)\n"
                        f"| Metric | Start State | 🟢 `DirectionBank` Transport | 🔴 Linear `h + Δu·v` |\n"
                        f"| :--- | :---: | :---: | :---: |\n"
                        f"| **Decoded `u`** | `{_r_start['phase_shell']:+.2f}` | **`{_r_chart['phase_shell']:+.2f}`** | `{_r_lin['phase_shell']:+.2f}` |\n"
                        f"| **Off-Manifold Ratio** | `{_off_start['phase_shell']:.2f}` | **`{_off_chart['phase_shell']:.2f}`** | `{_off_lin['phase_shell']:.2f}` |\n"
                        f"| **Total Norm `‖h‖₂`** | `{_norm_0:.5f}` | **`{_norm_chart:.5f}`** | `{_norm_lin:.5f}` |"
                    ),
                ],
                justify="start",
                gap=1.5,
            ),
        ]
    )

    # --- TAB 3: Zero-MAC Prompt Suffix Speculative Decoding ---
    _word_re = re.compile(r"\S+")
    _ctx_words = _word_re.findall(spec_doc_ui.value)
    _tail_words = _word_re.findall(spec_prefix_ui.value)
    _vocab: dict[str, int] = {}
    for _w in [*_ctx_words, *_tail_words]:
        if _w not in _vocab:
            _vocab[_w] = len(_vocab) + 1
    _inv_vocab = {i: w for w, i in _vocab.items()}

    _ctx_ids = [_vocab[w] for w in _ctx_words]
    _tail_ids = [_vocab[w] for w in _tail_words]
    _idx_spec = ollm.PromptSuffixLookupIndex(_ctx_ids)
    _draft_ids = _idx_spec.lookup(_tail_ids, max_k=int(max_k_ui.value))
    _draft_words = [_inv_vocab[i] for i in _draft_ids]

    _tab_spec = mo.vstack(
        [
            spec_doc_ui,
            mo.hstack([spec_prefix_ui, max_k_ui], justify="start", gap=1.5),
            mo.callout(
                mo.md(
                    f"**Zero-MAC `O(1)` Suffix Draft Burst (`{len(_draft_ids)}` tokens proposed in 1 forward verification pass):**\n\n"
                    + (
                        f"`{html.escape(spec_prefix_ui.value)}` → **`{' '.join(html.escape(w) for w in _draft_words)}`** "
                        f"*(up to `{1 + len(_draft_ids)}x` tokens verified in a single GPU step with exact `rollback_kv_cache` parity!)*"
                        if _draft_words
                        else "*(No 3-gram/4-gram suffix match for current tail — try typing 3–4 consecutive words from the context above.)*"
                    )
                ),
                kind="success" if _draft_words else "neutral",
            ),
        ]
    )

    mo.vstack(
        [
            mo.md("## `observer-llm` · Calibrated Bundles, Curved `DirectionBank` Steering & `0`-MAC Speculative Drafts"),
            mo.ui.tabs(
                {
                    "1. Calibrated Bundle Inspector": _tab_bnd,
                    "2. Curved Manifold vs. Linear Steering": _tab_curved,
                    "3. Zero-MAC Suffix Speculative Drafter": _tab_spec,
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
