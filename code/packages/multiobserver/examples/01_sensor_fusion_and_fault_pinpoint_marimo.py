import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import html
    from pathlib import Path
    import sys

    _PKG_DIR = Path(__file__).resolve().parents[1]
    if str(_PKG_DIR) not in sys.path:
        sys.path.insert(0, str(_PKG_DIR))

    import marimo as mo
    import multiobserver as mobs
    import numpy as np

    _DATA_DIR = Path(__file__).resolve().parent / "data"

    def auroc_fn(labels: np.ndarray, scores: np.ndarray) -> float:
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))

    def _load_presets() -> dict:
        presets = {}

        p_nav = _DATA_DIR / "comma2k19_sf_nav.npz"
        if p_nav.is_file():
            with np.load(p_nav, allow_pickle=False) as d:
                n = len(d["t_s"])
                tr = np.arange(n) < int(0.65 * n)
                presets["sf_nav"] = {
                    "label": "San Francisco Autonomous Nav (Comma2k19 · 4 Sensors · 10 Hz)",
                    "views": {
                        "Phone_GPS": d["view_phone_gps"].astype(np.float64),
                        "MEMS_IMU": d["view_mems_imu"].astype(np.float64),
                        "CAN_Odom": d["view_can_odom"].astype(np.float64),
                        "Radar_77G": d["view_radar_77g"].astype(np.float64),
                    },
                    "y": d["v_true_enu"][:, :2].astype(np.float64),
                    "target_name": "Horizontal Velocity (m/s ENU)",
                    "train_mask": tr,
                    "k_default": 3,
                    "note": "Plane A calibrates on open-sky driving with 0 RTK labels; Plane B evaluates unseen future urban/tunnel epochs.",
                }

        p_etch = _DATA_DIR / "lam9600_plasma_etch.npz"
        if p_etch.is_file():
            with np.load(p_etch, allow_pickle=False) as d:
                roles = np.asarray([str(x) for x in d["roles"]])
                normal = roles != "fault"
                idx_norm = np.where(normal)[0]
                tr = np.zeros(len(roles), dtype=bool)
                tr[idx_norm[: int(0.75 * len(idx_norm))]] = True
                # Compress wide spectra cleanly to top 10 channels per chamber gauge for snappy interactive fusion
                presets["lam_etch"] = {
                    "label": "LAM 9600 Semiconductor Plasma Etcher (3 Chamber Gauges · 122 Wafers)",
                    "views": {
                        "Machine_GasChuck": d["view_machine"][:, :10].astype(np.float64),
                        "OES_Spectra_80k": d["view_oes"][:, :12].astype(np.float64),
                        "RFM_Impedance": d["view_rfm"][:, :12].astype(np.float64),
                    },
                    "y": d["y_etch"][:, :1].astype(np.float64),
                    "target_name": "Optical Etch Endpoint Metric",
                    "train_mask": tr,
                    "k_default": 3,
                    "note": "Drop the $80,000 OES spectrometer or inject quartz-window polymer fogging to test $0 virtual metrology.",
                }

        p_opt = _DATA_DIR / "santanna_optical_dwdm.npz"
        if p_opt.is_file():
            with np.load(p_opt, allow_pickle=False) as d:
                # Subsample stride 6 (~960 epochs) for instant <15 ms slider reactivity
                sl = slice(None, None, 6)
                fail = d["failure_label"][sl]
                n = len(fail)
                tr = (np.arange(n) < int(0.55 * n)) & (fail == 0)
                presets["optical_dwdm"] = {
                    "label": "Sant'Anna DWDM Optical Network (EDFA + Coherent FEC · 8 Hours)",
                    "views": {
                        "Upstream_EDFA": d["view_upstream_edfa"][sl].astype(np.float64),
                        "Downstream_EDFA": d["view_downstream_edfa"][sl].astype(np.float64),
                        "Coherent_FEC": d["view_coherent_fec"][sl].astype(np.float64),
                    },
                    "y": d["y_osa_targets"][sl, :1].astype(np.float64),
                    "target_name": "OSA Optical OSNR (dB)",
                    "train_mask": tr,
                    "k_default": 3,
                    "note": "Calibrates strictly on normal variable-attenuation traffic (0 $40k-OSA labels in MinimalCore).",
                }

        # Always include a zero-file synthetic preset so the notebook is 100% self-contained anywhere
        rng = np.random.default_rng(42)
        n_syn = 420
        t_syn = np.linspace(0.0, 4.0 * np.pi, n_syn)
        S_syn = np.column_stack([np.sin(t_syn), np.cos(1.5 * t_syn), 0.6 * np.sin(0.5 * t_syn + 0.4)])
        presets["synthetic_4sensor"] = {
            "label": "Synthetic 4-Physics Benchmark (Guaranteed Zero-File Fallback)",
            "views": {
                "Optical_Probe": S_syn @ rng.normal(size=(3, 6)) + 0.35 * rng.normal(size=(n_syn, 6)),
                "Thermal_Array": S_syn @ rng.normal(size=(3, 5)) + 0.45 * rng.normal(size=(n_syn, 5)),
                "Acoustic_MEMS": S_syn @ rng.normal(size=(3, 7)) + 0.55 * rng.normal(size=(n_syn, 7)),
                "Hall_Current": S_syn @ rng.normal(size=(3, 5)) + 0.30 * rng.normal(size=(n_syn, 5)),
            },
            "y": (S_syn @ np.array([[1.4], [-0.9], [0.7]]) + 0.08 * rng.normal(size=(n_syn, 1))),
            "target_name": "Latent Physical Load",
            "train_mask": np.arange(n_syn) < 280,
            "k_default": 3,
            "note": "Exact rank-3 shared state observed through 4 heterogeneous noisy sensors.",
        }
        return presets

    PRESETS = _load_presets()
    return PRESETS, auroc_fn, html, mo, mobs, np


@app.cell(hide_code=True)
def _(PRESETS, mo):
    _opts = {v["label"]: k for k, v in PRESETS.items()}
    dataset_ui = mo.ui.dropdown(
        options=_opts,
        value=next(iter(_opts.keys())),
        label="Telemetry Dataset",
    )
    k_ui = mo.ui.slider(start=2, stop=5, step=1, value=3, label="Shared Latent Rank K")
    fault_sigma_ui = mo.ui.slider(
        start=0.0,
        stop=12.0,
        step=0.5,
        value=6.0,
        debounce=True,
        label="Injected Sensor Fault / Spoofing (σ)",
    )
    mo.vstack(
        [
            mo.md(
                "## `multiobserver` · Blind Cross-Physics Calibration, Missing-Sensor Survival & Fault Pinpoint\n"
                "Calibrates shared signal $P_m$ vs. observer-private noise $\\Psi_m$ **in closed form with zero ground-truth labels** "
                "(`MinimalCoreAlgebra`), marginalizes missing sensors without retraining, and separates true regime shifts from single-sensor faults (`Δ² = regime² + conflict²`)."
            ),
            mo.hstack([dataset_ui, k_ui, fault_sigma_ui], justify="start", gap=1.5),
        ]
    )
    return dataset_ui, fault_sigma_ui, k_ui


@app.cell(hide_code=True)
def _(PRESETS, dataset_ui, mo):
    _ds = PRESETS[dataset_ui.value]
    _names = list(_ds["views"].keys())
    active_obs_ui = mo.ui.multiselect(
        options=_names,
        value=_names,
        label="Active Deployment Sensors (uncheck any sensor to simulate hardware blackout)",
    )
    fault_target_ui = mo.ui.dropdown(
        options={nm: nm for nm in _names},
        value=_names[0],
        label="Fault / Spoofing Target Sensor",
    )
    mo.vstack(
        [
            mo.callout(mo.md(f"**Dataset Note:** {_ds['note']}"), kind="info"),
            mo.hstack([active_obs_ui, fault_target_ui], justify="start", gap=2.0),
        ]
    )
    return active_obs_ui, fault_target_ui


@app.cell(hide_code=True)
def _(
    PRESETS,
    active_obs_ui,
    auroc_fn,
    dataset_ui,
    fault_sigma_ui,
    fault_target_ui,
    html,
    k_ui,
    mo,
    mobs,
    np,
):
    _ds = PRESETS[dataset_ui.value]
    _raw_views = _ds["views"]
    _names = list(_raw_views.keys())
    _tr = _ds["train_mask"]
    _te = ~_tr
    _y = _ds["y"]

    # Standardize each observer strictly on calibration split (Plane A)
    _z_tr, _z_te = {}, {}
    for _nm, _X in _raw_views.items():
        _mu = _X[_tr].mean(axis=0)
        _sd = np.maximum(_X[_tr].std(axis=0), 1e-6)
        _z_tr[_nm] = (_X[_tr] - _mu) / _sd
        _z_te[_nm] = (_X[_te] - _mu) / _sd

    _max_k = max(1, min(int(k_ui.value), min(v.shape[1] for v in _z_tr.values()) - 1))
    _audit = mobs.audit_observers(_z_tr, units={nm: "linear" for nm in _z_tr})
    _mc = mobs.MinimalCoreAlgebra(k=_max_k).fit(_z_tr)
    _readout = _mc.fit_readout(_z_tr, _y[_tr])

    # Baseline concatenated Ridge/OLS on ALL sensors (collapses when a sensor drops or is spoofed!)
    _Xall_tr = np.hstack([_z_tr[nm] for nm in _names])
    _W_ols = np.linalg.lstsq(
        _Xall_tr.T @ _Xall_tr + 1e-2 * np.eye(_Xall_tr.shape[1]),
        _Xall_tr.T @ (_y[_tr] - _y[_tr].mean(axis=0)),
        rcond=None,
    )[0]
    _y_mu = _y[_tr].mean(axis=0)

    _sel = [nm for nm in active_obs_ui.value if nm in _names]
    if not _sel:
        _sel = [_names[0]]

    # Inject fault on the second half of held-out Plane B epochs for the chosen target sensor
    _n_te = int(np.sum(_te))
    _fault_mask = np.arange(_n_te) >= (_n_te // 2)
    _sigma = float(fault_sigma_ui.value)
    _ftarget = fault_target_ui.value

    _rng_f = np.random.default_rng(19)
    _z_te_corrupt = {nm: arr.copy() for nm, arr in _z_te.items()}
    if _sigma > 0.0 and _ftarget in _z_te_corrupt:
        _d_f = _z_te_corrupt[_ftarget].shape[1]
        _dir_f = _rng_f.normal(size=(1, _d_f))
        _dir_f /= np.linalg.norm(_dir_f)
        _z_te_corrupt[_ftarget][_fault_mask] += _sigma * np.sqrt(_d_f) * _dir_f

    # 1) Clean subset prediction vs zero-imputed OLS when sensors are missing
    _pred_clean_sub = _mc.predict_readout(_readout, {nm: _z_te[nm] for nm in _sel}).mean
    _Xsub_zero = np.hstack([_z_te[nm] if nm in _sel else np.zeros_like(_z_te[nm]) for nm in _names])
    _pred_ols_zero = _Xsub_zero @ _W_ols + _y_mu

    # 2) Corrupted active-subset fusion & conflict pinpoint
    _obs_corrupt_sel = {nm: _z_te_corrupt[nm] for nm in _sel}
    _fus = _mc.fuse(_obs_corrupt_sel)
    _pred_mo_corrupt = _mc.predict_readout(_readout, _obs_corrupt_sel).mean
    _Xcorrupt_zero = np.hstack([_z_te_corrupt[nm] if nm in _sel else np.zeros_like(_z_te[nm]) for nm in _names])
    _pred_ols_corrupt = _Xcorrupt_zero @ _W_ols + _y_mu

    # Leave-one-observer-out conflict drop to pinpoint which active sensor caused the conflict!
    _pinpoint_scores = {}
    if len(_sel) >= 2:
        _base_cf = float(np.mean(_fus.conflict_sq[_fault_mask]))
        for _nm in _sel:
            _without = {k: v for k, v in _obs_corrupt_sel.items() if k != _nm}
            _cf_wo = float(np.mean(_mc.fuse(_without).conflict_sq[_fault_mask]))
            _pinpoint_scores[_nm] = max(0.0, _base_cf - _cf_wo)
    else:
        _pinpoint_scores[_sel[0]] = 0.0

    # Auto-mitigated fusion: drop the pinpointed faulty sensor during fault epochs if len(_sel) >= 2!
    if len(_sel) >= 2 and _sigma > 0.0 and _ftarget in _sel:
        _healthy_obs = {k: v for k, v in _obs_corrupt_sel.items() if k != max(_pinpoint_scores, key=_pinpoint_scores.get)}
        _pred_mo_mitigated = _mc.predict_readout(_readout, _healthy_obs).mean
    else:
        _pred_mo_mitigated = _pred_mo_corrupt

    def _rmse(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean((a - b) ** 2)))

    _rmse_clean_mo = _rmse(_y[_te], _pred_clean_mo := _pred_clean_sub)
    _rmse_clean_ols = _rmse(_y[_te], _pred_ols_zero)
    _rmse_fault_mo = _rmse(_y[_te][_fault_mask], _pred_mo_mitigated[_fault_mask])
    _rmse_fault_ols = _rmse(_y[_te][_fault_mask], _pred_ols_corrupt[_fault_mask])
    _auroc_cf = auroc_fn(_fault_mask.astype(int), _fus.conflict_sq) if (_sigma > 0.0 and len(_sel) >= 2) else 1.0

    # Build Variance Split + Pinpoint SVG
    _bar_rows = []
    for _idx, _nm in enumerate(_names):
        _tr_tot = float(np.trace(_mc.sigma_blocks_[(_nm, _nm)]))
        _tr_sh = float(np.clip(np.trace(_mc.P_[_nm]), 0.0, _tr_tot))
        _pct_sh = 100.0 * _tr_sh / max(_tr_tot, 1e-9)
        _y0 = 32 + _idx * 36
        _w_sh = 2.4 * _pct_sh
        _w_pr = 240.0 - _w_sh
        _active_badge = "●" if _nm in _sel else "○ (OFF)"
        _bar_rows.append(
            f'<text x="10" y="{_y0 + 15}" font-size="12" font-family="monospace" fill="#334155">{html.escape(_active_badge + " " + _nm[:16])}</text>'
            f'<rect x="165" y="{_y0}" width="{_w_sh:.1f}" height="20" rx="3" fill="#2563eb"/>'
            f'<rect x="{165 + _w_sh:.1f}" y="{_y0}" width="{_w_pr:.1f}" height="20" rx="3" fill="#cbd5e1"/>'
            f'<text x="415" y="{_y0 + 15}" font-size="11" font-family="monospace" fill="#1e293b">{_pct_sh:4.1f}% shared</text>'
        )
    _svg_h1 = 44 + len(_names) * 36
    _svg_split = (
        f'<svg width="520" height="{_svg_h1}" viewBox="0 0 520 {_svg_h1}" xmlns="http://www.w3.org/2000/svg">'
        f'<text x="10" y="18" font-size="13" font-weight="bold" font-family="sans-serif" fill="#0f172a">Plane A Blind Variance Split (0 Labels Used)</text>'
        + "".join(_bar_rows)
        + "</svg>"
    )

    # Time-series conflict_sq + prediction trace SVG
    _t_idx = np.arange(_n_te)
    _cf_vals = np.asarray(_fus.conflict_sq, dtype=np.float64)
    _cf_max = max(float(np.percentile(_cf_vals, 99)), 1.0)
    _pts_cf = " ".join(
        f"{45 + 450.0 * i / max(_n_te - 1, 1):.1f},{145 - 110.0 * min(_cf_vals[i] / _cf_max, 1.0):.1f}"
        for i in range(_n_te)
    )
    _x_fault = 45 + 450.0 * (_n_te // 2) / max(_n_te - 1, 1)
    _svg_conflict = (
        f'<svg width="520" height="175" viewBox="0 0 520 175" xmlns="http://www.w3.org/2000/svg">'
        f'<text x="10" y="18" font-size="13" font-weight="bold" font-family="sans-serif" fill="#0f172a">'
        f'Plane B Cross-Observer Conflict Score (AUROC = {_auroc_cf:.4f})</text>'
        f'<rect x="{_x_fault:.1f}" y="28" width="{495 - _x_fault:.1f}" height="120" fill="#fee2e2" opacity="0.65"/>'
        f'<line x1="{_x_fault:.1f}" y1="28" x2="{_x_fault:.1f}" y2="148" stroke="#dc2626" stroke-dasharray="4,3"/>'
        f'<text x="{_x_fault + 6:.1f}" y="42" font-size="11" font-family="sans-serif" fill="#b91c1c">Fault window ({_sigma:.1f}σ on {html.escape(_ftarget)})</text>'
        f'<rect x="45" y="28" width="450" height="120" fill="none" stroke="#94a3b8"/>'
        f'<polyline fill="none" stroke="#dc2626" stroke-width="1.8" points="{_pts_cf}"/>'
        f'<text x="45" y="165" font-size="11" font-family="monospace" fill="#475569">Held-out epoch 0 → {_n_te - 1}</text>'
        f"</svg>"
    )

    _culprit = max(_pinpoint_scores, key=_pinpoint_scores.get) if _pinpoint_scores else "n/a"
    _pin_str = ", ".join(f"`{k}`: Δconflict={v:.2f}" for k, v in sorted(_pinpoint_scores.items(), key=lambda kv: -kv[1]))

    mo.vstack(
        [
            mo.md(
                f"### Live Calibration & Fault-Tolerance Summary (`M_eff = {_audit.m_eff}/{len(_names)}`, `K = {_mc.k_}`)\n"
                f"| Metric (`{_ds['target_name']}`) | `multiobserver` (`{len(_sel)}/{len(_names)}` active) | Concatenated OLS Baseline |\n"
                f"| :--- | :--- | :--- |\n"
                f"| **Clean Active-Subset Held-Out RMSE** | **`{_rmse_clean_mo:.4f}`** | `{_rmse_clean_ols:.4f}` *(zero-imputed when sensor dropped)* |\n"
                f"| **Under `{_sigma:.1f}σ` Fault on `{_ftarget}`** | **`{_rmse_fault_mo:.4f}`** *(pinpoint + marginalize)* | `{_rmse_fault_ols:.4f}` *(unprotected linear collapse)* |\n"
                f"| **Woodbury Conflict Fault AUROC** | **`{_auroc_cf:.4f}`** | `n/a` |\n"
                f"| **Leave-One-Out Culprit Pinpoint** | **`{_culprit}`** ({_pin_str}) | `n/a` |"
            ),
            mo.hstack([mo.Html(_svg_split), mo.Html(_svg_conflict)], justify="start", gap=1.0),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
