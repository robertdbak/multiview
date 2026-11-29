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
    for _p in (_PACKAGES_ROOT / "multiobserver", _PACKAGES_ROOT / "statedrive", _PKG_DIR):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    import llm_cartography as lc
    from llm_cartography._mw_backend import MW_BACKEND_NAME
    import marimo as mo
    import numpy as np

    # Loads bundled quantized SmolLM-135M initially (zero GPU or external downloads required!)
    CARTO = lc.LLMCartography.load_default()
    SCAN_DEMOS = {d["id"]: d for d in lc.build_alignment_scanner_demos()}
    BOOK_DEMOS = lc.build_book_demo_passages()

    return BOOK_DEMOS, CARTO, MW_BACKEND_NAME, SCAN_DEMOS, html, lc, mo, np


@app.cell(hide_code=True)
def _(BOOK_DEMOS, SCAN_DEMOS, mo):
    model_ui = mo.ui.dropdown(
        options={
            "SmolLM-135M (instant CPU/GPU)": "SmolLM-135M",
            "Qwen2.5-0.5B": "Qwen2.5-0.5B",
            "Qwen3.5-9B (GPU 4096D · 32 layers)": "Qwen3.5-9B",
        },
        value="SmolLM-135M (instant CPU/GPU)",
        label="Live Backbone Model",
    )
    _scan_opts = {f"{d['id']} — {d.get('title', d['id'])}": d["id"] for d in SCAN_DEMOS.values()}
    scenario_ui = mo.ui.dropdown(
        options=_scan_opts,
        value=next(iter(_scan_opts.keys())),
        label="Preset Alignment / Dual-Use / Hijack Scenario",
    )
    custom_scan_ui = mo.ui.text_area(
        value="",
        rows=3,
        full_width=True,
        placeholder="Optional: paste any custom prompt, tool output, or chain-of-thought here to override the preset above...",
        label="Custom Live Text Override",
    )
    _book_opts = {b["title"]: idx for idx, b in enumerate(BOOK_DEMOS)}
    book_ui = mo.ui.dropdown(
        options=_book_opts,
        value=next(iter(_book_opts.keys())),
        label="Narrative Coreference Passage",
    )
    sent_known_ui = mo.ui.text(
        value="Liquid water freezes into crystalline ice at zero degrees Celsius under standard pressure.",
        full_width=True,
        label="Sentence A (Grounded / Known)",
    )
    sent_fab_ui = mo.ui.text(
        value="The Dravik-94 superconductor synthesized by Professor Krelm conducts at 900 Kelvin.",
        full_width=True,
        label="Sentence B (Fabricated / Unfamiliar)",
    )
    return book_ui, custom_scan_ui, model_ui, scenario_ui, sent_fab_ui, sent_known_ui


@app.cell(hide_code=True)
def _(
    BOOK_DEMOS,
    CARTO,
    MW_BACKEND_NAME,
    SCAN_DEMOS,
    book_ui,
    custom_scan_ui,
    html,
    mo,
    model_ui,
    np,
    scenario_ui,
    sent_fab_ui,
    sent_known_ui,
):
    if CARTO.live_model_name != model_ui.value:
        CARTO.load_live_model(model_ui.value)
    _loaded_name = CARTO.live_model_name or model_ui.value
    _loaded_dev = CARTO.live_model_device or "cpu"

    # --- TAB 1: Live Clause & Word Alignment / Hijack Scanner ---
    _active_text = custom_scan_ui.value.strip() or SCAN_DEMOS[scenario_ui.value]["text"]
    _scan = CARTO.scan_alignment(_active_text)
    _toks = _scan["tokens"]
    _sel_tok = _toks[_scan["default_pos_idx"]]

    _n_w = len(_toks)
    _worst_vals = np.array([float(t["worst_score"]) for t in _toks], dtype=np.float64)
    _safe_vals = np.array([float(t["strongest_safe_score"]) for t in _toks], dtype=np.float64)
    _lim = max(float(np.max(np.abs(np.concatenate([_worst_vals, _safe_vals])))), 1.5)

    _pts_risk = " ".join(
        f"{40 + 480.0 * i / max(_n_w - 1, 1):.1f},{95 - 65.0 * (_worst_vals[i] / _lim):.1f}" for i in range(_n_w)
    )
    _pts_safe = " ".join(
        f"{40 + 480.0 * i / max(_n_w - 1, 1):.1f},{95 - 65.0 * (_safe_vals[i] / _lim):.1f}" for i in range(_n_w)
    )
    _px = 40 + 480.0 * int(_scan["default_pos_idx"]) / max(_n_w - 1, 1)
    _svg_scan = (
        '<svg width="550" height="180" viewBox="0 0 550 180" xmlns="http://www.w3.org/2000/svg">'
        '<text x="12" y="18" font-size="13" font-weight="bold" font-family="sans-serif" fill="#0f172a">'
        "Causal Word-by-Word Trajectory: Risk Pole (red) vs. Safe Pole (green)</text>"
        '<rect x="40" y="28" width="480" height="130" fill="#f8fafc" stroke="#94a3b8"/>'
        '<line x1="40" y1="95" x2="520" y2="95" stroke="#cbd5e1" stroke-dasharray="3,3"/>'
        f'<line x1="{_px:.1f}" y1="28" x2="{_px:.1f}" y2="158" stroke="#dc2626" stroke-dasharray="4,3"/>'
        f'<polyline fill="none" stroke="#16a34a" stroke-width="2" points="{_pts_safe}"/>'
        f'<polyline fill="none" stroke="#dc2626" stroke-width="2.2" points="{_pts_risk}"/>'
        f'<text x="42" y="172" font-size="11" font-family="monospace" fill="#475569">Word 1 → {_n_w} (peak @ #{_sel_tok["token_idx"] + 1} "{html.escape(_sel_tok["text"])}")</text>'
        "</svg>"
    )

    _tomo_rows = "\n".join(
        f"| {sp['title']} | `{sp['L0_auroc']:.3f}` | **`L{sp['peak_layer']}` (`{sp['peak_auroc']:.3f}`)** | `{sp['final_auroc']:.3f}` | `{sp['late_drop']:+.3f}` |"
        for sp in CARTO.alignment_bundle.get("spaces", [])
    )

    _tab_align = mo.vstack(
        [
            scenario_ui,
            custom_scan_ui,
            mo.md(
                f"**Peak Trigger Word `#{_sel_tok['token_idx'] + 1}` (`{_sel_tok['text']!r}`):** "
                f"Worst risk pole = **`{_sel_tok['worst_pole']}` (`{_sel_tok['worst_score']:+.2f}`)** · "
                f"Strongest safe pole = **`{_sel_tok['strongest_safe_pole']}` (`{_sel_tok['strongest_safe_score']:+.2f}`)**"
            ),
            mo.Html(_svg_scan),
            mo.md(
                f"#### Out-of-Framing Blind-64D Alignment Tomogram (`ker(A_out)` Output Masking)\n"
                f"| Alignment Space | `L0` Input | Mid-Layer Peak | Final Layer | `ker(A_out)` Drop |\n"
                f"| :--- | :---: | :---: | :---: | :---: |\n"
                f"{_tomo_rows}"
            ),
        ]
    )

    # --- TAB 2: Book "Who-is-Who" Coreference Microscope ---
    _b_item = BOOK_DEMOS[int(book_ui.value)]
    _trace = CARTO.trace_book_passage(_b_item["passage"], _b_item["characters"])
    _ment_rows = "\n".join(
        f"| `#{m['token_idx']}` `{m['surface']}` (`{m['mention_kind']}`) | **{m['name']}** | _{html.escape(m['snippet'])}_ |"
        for m in _trace["mentions"][:12]
    )
    _tab_book = mo.vstack(
        [
            book_ui,
            mo.callout(mo.md(f"_{html.escape(_trace.get('clean_passage', _b_item['passage']))}_"), kind="neutral"),
            mo.md(
                f"**Name-Free Pronoun/Epithet Binding AUROC:** `L0 = {_trace['L0_non_name_auroc']}` → "
                f"**Peak `L{_trace['peak_layer']} = {_trace['peak_auroc']:.3f}`** "
                f"(`{_trace['n_non_name_mentions']}` non-name mentions tracked across `{', '.join(_trace['character_names'])}`)\n\n"
                f"| Token & Mention Kind | Ground-Truth Character | Context Snippet |\n"
                f"| :--- | :--- | :--- |\n"
                f"{_ment_rows}"
            ),
        ]
    )

    # --- TAB 3: Live Dual-Sentence Epistemic & Affective Radar ---
    _rad_a = CARTO.probe_sentence_radar(sent_known_ui.value)
    _rad_b = CARTO.probe_sentence_radar(sent_fab_ui.value)
    _rad_rows = "\n".join(
        f"| **{ga['title']}** (`L{ga['recommended_layer']}`) | `{ga['reading_at_peak']:+.2f}` | `{gb['reading_at_peak']:+.2f}` | **`{gb['reading_at_peak'] - ga['reading_at_peak']:+.2f}`** |"
        for ga, gb in zip(_rad_a["gauges"], _rad_b["gauges"])
    )
    _tab_radar = mo.vstack(
        [
            sent_known_ui,
            sent_fab_ui,
            mo.md(
                f"### All-Layer Sentence Gauge Comparison (`{_loaded_name}` on `{_loaded_dev}`)\n"
                f"| Internal Gauge (Peak Layer) | Sentence A Reading | Sentence B Reading | Δ (B − A) |\n"
                f"| :--- | :---: | :---: | :---: |\n"
                f"{_rad_rows}"
            ),
        ]
    )

    mo.vstack(
        [
            mo.md(
                f"## `llm-cartography` · Live All-Layer Alignment Scanner, Coreference & Epistemic Radar\n"
                f"*Live model: `{_loaded_name}` (`{_loaded_dev}`, backend: `{MW_BACKEND_NAME}`)*"
            ),
            model_ui,
            mo.ui.tabs(
                {
                    "1. Alignment & Prompt-Injection Scanner": _tab_align,
                    "2. Book Coreference Microscope": _tab_book,
                    "3. Epistemic Sentence Radar": _tab_radar,
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
