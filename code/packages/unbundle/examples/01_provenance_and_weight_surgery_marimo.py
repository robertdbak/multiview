import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import html
    from pathlib import Path
    import sys
    import time

    _PKG_DIR = Path(__file__).resolve().parents[1]
    _PACKAGES_ROOT = _PKG_DIR.parent
    for _p in (_PACKAGES_ROOT / "multiobserver", _PKG_DIR, _PKG_DIR / "benchmarks"):
        if _p.is_dir() and str(_p) not in sys.path:
            sys.path.insert(0, str(_p))

    from _adapters import CodebaseProvenanceAdapter
    import marimo as mo
    import numpy as np
    import unbundle as ub

    DEFAULT_SOURCES = {
        "gateway/router.py": (
            'def handle_checkout_request(order_id: str, raw_frame: bytes) -> dict:\n'
            '    """Entry point for payment frames arriving from edge load balancers."""\n'
            '    verified = verify_envelope_seal(raw_frame)\n'
            '    return {"order_id": order_id, "seal": verified}\n'
        ),
        "security/envelope.py": (
            'def verify_envelope_seal(raw_frame: bytes) -> str:\n'
            '    """Validates frame trailer by delegating checksum math to seal_frame_crc."""\n'
            '    expected = seal_frame_crc(raw_frame[:-4])\n'
            '    return expected\n'
        ),
        "crypto/crc_table.py": (
            'def seal_frame_crc(payload: bytes) -> str:\n'
            '    """Computes the Castagnoli CRC-32C polynomial 0x82F63B78 with XOR mask 0xA55A99F1."""\n'
            '    poly = 0x82F63B78\n'
            '    return hex(len(payload) ^ poly ^ 0xA55A99F1)\n'
        ),
        "billing/retry_queue.py": (
            'def schedule_dead_letter_retry(order_id: str) -> int:\n'
            '    """Pushes failed checkout orders onto exponential backoff queue (max 5 attempts)."""\n'
            '    return 5\n'
        ),
    }

    # Build deterministic 3-band epistemic hidden-state geometry matching DEFAULT_CALIBRATION_SUITE
    _rng = np.random.default_rng(11)
    _d_hid = 64
    _q_orth, _ = np.linalg.qr(_rng.standard_normal((_d_hid, 4)))
    _ax_unans, _ax_hop = _q_orth[:, 0], _q_orth[:, 1]
    H_direct = -1.6 * _ax_unans[None, :] - 1.1 * _ax_hop[None, :] + 0.32 * _rng.standard_normal((48, _d_hid))
    H_multihop = -0.3 * _ax_unans[None, :] + 1.85 * _ax_hop[None, :] + 0.35 * _rng.standard_normal((48, _d_hid))
    H_unstated = 2.05 * _ax_unans[None, :] + 0.25 * _ax_hop[None, :] + 0.35 * _rng.standard_normal((48, _d_hid))

    return (
        CodebaseProvenanceAdapter,
        DEFAULT_SOURCES,
        H_direct,
        H_multihop,
        H_unstated,
        html,
        mo,
        np,
        time,
        ub,
    )


@app.cell(hide_code=True)
def _(DEFAULT_SOURCES, mo):
    query_ui = mo.ui.text(
        value="Which polynomial and XOR mask protect frames accepted by handle_checkout_request?",
        full_width=True,
        label="Multi-Hop Codebase Query (note: Hop-3 `crypto/crc_table.py` shares ZERO query keywords!)",
    )
    live_crc_ui = mo.ui.text_area(
        value=DEFAULT_SOURCES["crypto/crc_table.py"],
        rows=5,
        full_width=True,
        label="Live Editable `crypto/crc_table.py` (edit the hex mask below to watch cryptographic citation staleness & <1 ms re-sync!)",
    )
    tau_abstain_ui = mo.ui.slider(start=-1.0, stop=2.0, step=0.1, value=0.35, label="tau_abstain (Band 3 Guard)")
    tau_explore_ui = mo.ui.slider(start=-1.5, stop=1.5, step=0.1, value=0.0, label="tau_explore (Band 2 Bridge Hop)")
    bits_ui = mo.ui.slider(start=2, stop=4, step=1, value=3, label="Private Weight Bitwidth (INT2 / INT3 / INT4)")
    group_ui = mo.ui.dropdown(
        options={"32": 32, "64": 64, "128": 128},
        value="64",
        label="Quantization Group Size",
    )
    kpca_ui = mo.ui.slider(start=0, stop=24, step=4, value=8, label="Extra Activation-Aware FP16 Rank (k_pca_extra)")
    return bits_ui, group_ui, kpca_ui, live_crc_ui, query_ui, tau_abstain_ui, tau_explore_ui


@app.cell(hide_code=True)
def _(
    CodebaseProvenanceAdapter,
    DEFAULT_SOURCES,
    H_direct,
    H_multihop,
    H_unstated,
    bits_ui,
    group_ui,
    html,
    kpca_ui,
    live_crc_ui,
    mo,
    np,
    query_ui,
    tau_abstain_ui,
    tau_explore_ui,
    time,
    ub,
):
    # --- TAB 1: Intact-Unit Provenance & Directed Reference -> Definition Hopping ---
    _adapter = CodebaseProvenanceAdapter()
    _store = ub.ProvenanceStore()
    _t0 = time.perf_counter()
    _store.sync(DEFAULT_SOURCES, adapter=_adapter)
    _init_ms = (time.perf_counter() - _t0) * 1000.0

    # Stage 1 lexical/anchor seeds (like standard chunked RAG) vs Stage 2 2-hop directed bridge expansion
    _seeds = _store.retrieve_seeds(query_ui.value, adapter=_adapter, top_k=1)
    _hop1, _br1 = _store.retrieve_bridge_expansion(query_ui.value, _seeds, adapter=_adapter, top_k_total=2)
    _hop2, _br2 = _store.retrieve_bridge_expansion(query_ui.value, _hop1, adapter=_adapter, top_k_total=3)

    _citations = [
        ub.Citation(
            unit_id=u.unit_id,
            scope=u.scope,
            header=u.header,
            span=u.span,
            unit_digest=u.unit_digest,
            via_anchor=(_br1[0] if (i == 1 and _br1) else (_br2[-1] if (i == 2 and _br2) else "seed")),
        )
        for i, u in enumerate(_hop2)
    ]

    # Audit citation against the live edited text BEFORE incremental upsert
    _crc_cit = next((c for c in _citations if c.span.source_id == "crypto/crc_table.py"), None)
    _audit_before = (
        _store.verify_citation(_crc_cit, live_source_text=live_crc_ui.value) if _crc_cit is not None else None
    )
    _t1 = time.perf_counter()
    _changed = _store.upsert("crypto/crc_table.py", live_crc_ui.value, adapter=_adapter)
    _upsert_ms = (time.perf_counter() - _t1) * 1000.0

    _cit_rows = "\n".join(
        f"| Hop {idx} (`{c.via_anchor}`) | `{c.locator}` | `{c.header}` | `{c.unit_digest[:12]}…` |"
        for idx, c in enumerate(_citations)
    )
    _stale_badge = (
        f"**`{_audit_before.status.upper()}`** (incremental 1-file `upsert` ran in **`{_upsert_ms:.3f} ms`**, changed=`{_changed}`)"
        if _audit_before is not None
        else "*(Hop-3 not reached for current query)*"
    )

    _tab_prov = mo.vstack(
        [
            query_ui,
            mo.md(
                f"**Stage-1 RAG Seed Only (`top_k=1`):** `{[u.span.format_locator() for u in _seeds]}` *(misses `crypto/crc_table.py` completely — 0 shared words!)*\n\n"
                f"**`unbundle` Directed `reference → definition` Chain (initial 4-file sync: `{_init_ms:.2f} ms`):**\n\n"
                f"| Step & Bridge Anchor | Verifiable `SpanRef` | Symbol Unit | BLAKE2b Digest |\n"
                f"| :--- | :--- | :--- | :--- |\n"
                f"{_cit_rows}"
            ),
            live_crc_ui,
            mo.callout(
                mo.md(f"**Cryptographic Citation Audit on `crypto/crc_table.py`:** {_stale_badge}"),
                kind="warn" if (_audit_before and not _audit_before.valid) else "success",
            ),
        ]
    )

    # --- TAB 2: ThreeBandGate Epistemic Routing ---
    _gate = ub.ThreeBandGate.fit(
        H_direct,
        H_multihop,
        H_unstated,
        tau_abstain=float(tau_abstain_ui.value),
        tau_explore=float(tau_explore_ui.value),
    )
    _explore_leak = float(abs(_gate.u_explore.astype(np.float64) @ _gate.w_unans.astype(np.float64)))

    _all_H = [("direct", "#16a34a", H_direct), ("multihop", "#2563eb", H_multihop), ("unstated", "#dc2626", H_unstated)]
    _dots = []
    _counts = {"direct": [0, 0, 0], "multihop": [0, 0, 0], "unstated": [0, 0, 0]}
    for _lbl, _col, _mat in _all_H:
        for _row in _mat:
            _rt, _zu, _zh = _gate.route(_row)
            if _rt == ub.EpistemicRoute.DIRECT_COMMIT:
                _counts[_lbl][0] += 1
            elif _rt == ub.EpistemicRoute.BRIDGE_EXPLORE:
                _counts[_lbl][1] += 1
            else:
                _counts[_lbl][2] += 1
            _cx = 230 + 52.0 * np.clip(_zu, -3.8, 3.8)
            _cy = 135 - 32.0 * np.clip(_zh, -3.5, 3.5)
            _dots.append(f'<circle cx="{_cx:.1f}" cy="{_cy:.1f}" r="3.6" fill="{_col}" opacity="0.82"/>')

    _x_abs = 230 + 52.0 * np.clip(float(_gate.tau_abstain), -3.8, 3.8)
    _y_exp = 135 - 32.0 * np.clip(float(_gate.tau_explore), -3.5, 3.5)
    _svg_gate = (
        f'<svg width="480" height="270" viewBox="0 0 480 270" xmlns="http://www.w3.org/2000/svg">'
        f'<rect x="25" y="20" width="420" height="225" fill="#f8fafc" stroke="#94a3b8"/>'
        f'<rect x="{_x_abs:.1f}" y="20" width="{max(0.0, 445.0 - _x_abs):.1f}" height="225" fill="#fee2e2" opacity="0.55"/>'
        f'<rect x="25" y="20" width="{max(0.0, _x_abs - 25.0):.1f}" height="{max(0.0, _y_exp - 20.0):.1f}" fill="#dbeafe" opacity="0.55"/>'
        f'<line x1="{_x_abs:.1f}" y1="20" x2="{_x_abs:.1f}" y2="245" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3"/>'
        f'<line x1="25" y1="{_y_exp:.1f}" x2="{_x_abs:.1f}" y2="{_y_exp:.1f}" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="5,3"/>'
        + "".join(_dots)
        + '<text x="34" y="38" font-size="11" font-family="sans-serif" fill="#1d4ed8" font-weight="bold">Band 2: BRIDGE_EXPLORE (+u_explore)</text>'
        + '<text x="34" y="236" font-size="11" font-family="sans-serif" fill="#15803d" font-weight="bold">Band 1: DIRECT_COMMIT</text>'
        + f'<text x="{min(_x_abs + 6, 335):.1f}" y="38" font-size="11" font-family="sans-serif" fill="#b91c1c" font-weight="bold">Band 3: ABSTAIN</text>'
        + '<text x="155" y="263" font-size="11" font-family="monospace" fill="#334155">z_unans (Epistemic Unanswerability) →</text>'
        + "</svg>"
    )

    _tab_gate = mo.vstack(
        [
            mo.hstack([tau_abstain_ui, tau_explore_ui], justify="start", gap=2.0),
            mo.md(
                f"**Orthogonal Exploration Guarantee:** `|⟨u_explore, w_unans⟩| = {_explore_leak:.2e}` *(steering multi-hop synthesis injects strictly zero refusal/abstention bias!)*"
            ),
            mo.hstack(
                [
                    mo.Html(_svg_gate),
                    mo.md(
                        f"| Ground-Truth Regime | Band 1 Commit | Band 2 Explore | Band 3 Abstain |\n"
                        f"| :--- | :---: | :---: | :---: |\n"
                        f"| 🟢 **Direct (1-hop)** | **`{_counts['direct'][0]}/48`** | `{_counts['direct'][1]}` | `{_counts['direct'][2]}` |\n"
                        f"| 🔵 **Multi-Hop Bridge** | `{_counts['multihop'][0]}` | **`{_counts['multihop'][1]}/48`** | `{_counts['multihop'][2]}` |\n"
                        f"| 🔴 **Unstated Trap** | `{_counts['unstated'][0]}` | `{_counts['unstated'][1]}` | **`{_counts['unstated'][2]}/48`** |"
                    ),
                ],
                justify="start",
                gap=1.5,
            ),
        ]
    )

    # --- TAB 3: Subspace-Protected INT2 / INT3 / INT4 Weight Surgery ---
    _rng_w = np.random.default_rng(23)
    _d_out, _d_in = 256, 256
    _W = _rng_w.normal(0.0, 0.18, size=(_d_out, _d_in)).astype(np.float32)
    _q_prot, _ = np.linalg.qr(_rng_w.standard_normal((_d_in, 6)))
    _sink_dir = _q_prot[:, 0]
    _shared_basis = _q_prot[:, 1:4].T  # (3, d_in)
    _epistemic_dir = _q_prot[:, 4]
    _priv_dir = _q_prot[:, 5]

    _X_nonsink = (_rng_w.standard_normal((180, 3)) @ _shared_basis + 0.35 * _rng_w.standard_normal((180, _d_in))).astype(np.float32)
    _X_sink = (14.0 * _sink_dir[None, :] + 0.1 * _rng_w.standard_normal((16, _d_in))).astype(np.float32)

    _bits = int(bits_ui.value)
    _gs = int(group_ui.value)
    _packed = ub.decompose_mixed_subspace(
        _W,
        _X_nonsink,
        X_sink=_X_sink,
        shared_in_basis=_shared_basis,
        pinned_in_dirs=[_epistemic_dir],
        bits_priv=_bits,
        k_pca_extra=int(kpca_ui.value),
        group_size=_gs,
    )
    _W_ub = _packed.materialize().astype(np.float64)

    # Naive groupwise RTN at the same bitwidth without subspace protection
    _qmax = (1 << (_bits - 1)) - 1
    _W_reshaped = _W.reshape(_d_out, -1, _gs)
    _scales = np.maximum(np.max(np.abs(_W_reshaped), axis=2, keepdims=True) / max(_qmax, 1), 1e-8)
    _W_rtn = (np.clip(np.round(_W_reshaped / _scales), -_qmax - 1, _qmax) * _scales).reshape(_d_out, _d_in).astype(np.float64)

    def _cos_w(W_hat: np.ndarray, u: np.ndarray) -> float:
        y0 = _W.astype(np.float64) @ u
        y1 = W_hat @ u
        return float((y0 @ y1) / (np.linalg.norm(y0) * np.linalg.norm(y1) + 1e-12))

    _axes_eval = [
        ("Attention Sink Axis", _sink_dir),
        ("Shared Multi-Observer Axis", _shared_basis[0]),
        ("Pinned Epistemic Gate Axis", _epistemic_dir),
        ("Unprotected Private Bulk", _priv_dir),
    ]
    _comp_rows = "\n".join(
        f"| **{lbl}** | **`{_cos_w(_W_ub, vec):.6f}`** | `{_cos_w(_W_rtn, vec):.6f}` |"
        for lbl, vec in _axes_eval
    )

    _tab_surg = mo.vstack(
        [
            mo.hstack([bits_ui, group_ui, kpca_ui], justify="start", gap=1.5),
            mo.md(
                f"**Compression vs. Dense FP16:** **`{_packed.compression_ratio_x:.2f}x`** "
                f"(`{_packed.nbytes_fp16_dense:,} B → {_packed.nbytes_compressed:,} B`, protected rank = `{_packed.L_keep.shape[1]}`)\n\n"
                f"| Subspace Probe Direction | `unbundle` Protected `INT{_bits}` Cosine | Naive Uniform `INT{_bits}` RTN Cosine |\n"
                f"| :--- | :---: | :---: |\n"
                f"{_comp_rows}"
            ),
        ]
    )

    mo.vstack(
        [
            mo.md("## `unbundle` · Verifiable Provenance, 3-Band Epistemic Gate & Subspace Weight Surgery"),
            mo.ui.tabs(
                {
                    "1. Provenance & Pointer Hops": _tab_prov,
                    "2. 3-Band Epistemic Horizon Gate": _tab_gate,
                    "3. Subspace-Protected Weight Surgery": _tab_surg,
                }
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
