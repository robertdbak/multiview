"""Comprehensive pure-NumPy test suite for `observer-lab` (I/O, alignment, 6 modes, V01-V13, CV, reports, CLI)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import observer_lab as ol
from observer_lab.cli import main as cli_main
from observer_lab.report import load_model_from_bundle


def test_multi_file_csv_id_and_timestamp_alignment() -> None:
    rng = np.random.default_rng(11)
    n = 60
    s = rng.normal(size=(n, 2))
    obs_a = s @ rng.normal(size=(2, 3)) + 0.2 * rng.normal(size=(n, 3))
    obs_b = s @ rng.normal(size=(2, 3)) + 0.2 * rng.normal(size=(n, 3))
    obs_c = s @ rng.normal(size=(2, 3)) + 0.2 * rng.normal(size=(n, 3))
    y = 2.0 * s[:, 0] - 1.5 * s[:, 1] + 0.1 * rng.normal(size=n)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        # Write 3 separate CSVs with instrument '#' comment header, missing sentinel '<LOD', and shuffled IDs
        p_a = d / "nir.csv"
        p_b = d / "raman.csv"
        p_c = d / "massspec.csv"
        p_y = d / "assays.csv"

        lines_a = ["# Instrument: Handheld NIR v2", "sample_id,nir_1,nir_2,nir_3"]
        for i in range(n):
            lines_a.append(f"S{i:03d},{obs_a[i,0]:.5f},{obs_a[i,1]:.5f},{obs_a[i,2]:.5f}")
        p_a.write_text("\n".join(lines_a) + "\n")

        # Drop 2 rows in B and reverse order to test true ID join!
        lines_b = ["sample_id;ram_1;ram_2;ram_3"]
        for i in reversed(range(2, n)):
            lines_b.append(f"S{i:03d};{obs_b[i,0]:.5f};{obs_b[i,1]:.5f};{obs_b[i,2]:.5f}")
        p_b.write_text("\n".join(lines_b) + "\n")

        lines_c = ["sample_id\tms_1\tms_2\tms_3"]
        for i in range(n):
            lines_c.append(f"S{i:03d}\t{obs_c[i,0]:.5f}\t{obs_c[i,1]:.5f}\t{obs_c[i,2]:.5f}")
        p_c.write_text("\n".join(lines_c) + "\n")

        lines_y = ["sample_id,concentration"]
        for i in range(n):
            lines_y.append(f"S{i:03d},{y[i]:.5f}")
        p_y.write_text("\n".join(lines_y) + "\n")

        deck = ol.load_files(
            {"NIR": p_a, "Raman": p_b, "MassSpec": p_c},
            targets=p_y,
            join_on="sample_id",
        )
        assert deck.n_samples == n - 2
        assert set(deck.observer_names) == {"NIR", "Raman", "MassSpec"}
        assert deck.y is not None and deck.y.shape[0] == n - 2

        # Test asynchronous nearest-timestamp (`asof`) alignment with ISO-8601 clocks
        ts_a = d / "clock_a.csv"
        ts_b = d / "clock_b.csv"
        ta_lines = ["timestamp,ax,ay"]
        tb_lines = ["timestamp,bx,by"]
        for i in range(30):
            ta_lines.append(f"2026-05-01T12:00:{i:02d}Z,{obs_a[i,0]:.4f},{obs_a[i,1]:.4f}")
            # Offset by 200 ms
            tb_lines.append(f"2026-05-01T12:00:{i:02d}.200Z,{obs_b[i,0]:.4f},{obs_b[i,1]:.4f}")
        ts_a.write_text("\n".join(ta_lines) + "\n")
        ts_b.write_text("\n".join(tb_lines) + "\n")

        merged_ts, rep_ts = ol.align_tables_by_timestamp(
            {"A": ol.load_file(ts_a), "B": ol.load_file(ts_b)},
            time_col="timestamp",
            tolerance_sec=0.5,
        )
        assert rep_ts.n_aligned_rows == 30
        assert rep_ts.median_time_offset_sec is not None and abs(rep_ts.median_time_offset_sec - 0.2) < 1e-3
        assert merged_ts.n_rows == 30


def test_openproblems_cite_multimodal_predict_and_logo_cv() -> None:
    preset = ol.load_preset("openproblems_cite_modality")
    spec = ol.default_spec_for_preset(preset)
    report, model = ol.ObserverStudy(spec).fit(preset.deck)

    assert report.overall_status in ("ready", "ready_with_autofixes")
    assert report.recipe.m_eff == 3
    assert report.recipe.use_batch_groups is True
    assert report.headlines["r2"] > 0.70
    assert "mrrmse" in report.headlines
    assert report.cv_summary is not None and report.cv_summary["strategy"] == "logo"
    assert report.cv_summary["n_folds"] == 6

    # Zero-retraining solo-observer deployment (GEX_RNA only -> 6 ADT surface proteins)
    solo_pred = model.predict({"GEX_RNA": preset.deck.observers["GEX_RNA"][:12]})
    assert solo_pred.mean.shape == (12, 6)
    assert solo_pred.lower_95.shape == (12, 6)
    assert np.all(solo_pred.upper_95 >= solo_pred.lower_95)

    # Cross-observer translation (GEX_RNA -> ATAC_Peaks)
    tr = model.translate({"GEX_RNA": preset.deck.observers["GEX_RNA"][:12]}, to="ATAC_Peaks")
    assert tr.predicted.shape == (12, 6)
    assert tr.target_observer == "ATAC_Peaks"


def test_openproblems_op3_m4_corollary2_and_translation() -> None:
    preset = ol.load_preset("openproblems_op3_perturbation")
    spec = ol.default_spec_for_preset(preset)
    report, model = ol.ObserverStudy(spec).fit(preset.deck)

    assert report.recipe.m_eff == 4
    # M=4 unlocks Corollary 2 over-identification falsification spread!
    v07 = next(c for c in report.checks if c.check_id == "V07_overid_falsification")
    assert v07.status == "pass"
    assert v07.metrics["overid_available"] is True
    assert len(report.overid_spread) == 4
    assert report.translation_matrix["Myeloid_cells"]["all_other_observers"]["r2"] > 0.45

    # Solo Glasses self-denoising works on any individual cell type
    denoised = model.denoise({"T_cells": preset.deck.observers["T_cells"][:10]}, solo=True)
    assert denoised["T_cells"].shape == (10, 6)
    assert report.solo_glasses_gain["T_cells"]["solo_error_reduction_pct"] > 0.0


def test_foundation_models_sink_scrub_and_unsupervised_calibrate() -> None:
    preset = ol.load_preset("foundation_model_embeddings")
    spec_def = ol.default_spec_for_preset(preset)
    report, _ = ol.ObserverStudy(spec_def).fit(preset.deck)
    v04 = next(c for c in report.checks if c.check_id == "V04_sink_scrub")
    assert v04.status == "pass"
    assert report.recipe.scrubbed_observers == []
    assert report.recipe.m_eff == 4
    # Without destructive sink scrubbing, MinimalCoreAlgebra isolates the rank-1 sink into dense Psi_m
    # while preserving >85% shared biological variance across all 24 channels!
    assert report.observer_snr["scGPT_emb"]["common_share"] > 0.80
    assert report.dense_psi_corr["scGPT_emb"]["max_offdiag_psi_corr"] > report.dense_psi_corr["UCE_emb"]["max_offdiag_psi_corr"]
    assert all(info["common_share"] > 0.25 for name, info in report.observer_snr.items())

    # Explicit opt-in scrub_sink=True still scrubs constant-direction norm sink cleanly
    spec_opt = ol.default_spec_for_preset(preset)
    spec_opt.observer_specs["scGPT_emb"] = ol.ObserverSpec(name="scGPT_emb", scrub_sink=True)
    rep_opt, _ = ol.ObserverStudy(spec_opt).fit(preset.deck)
    v04_opt = next(c for c in rep_opt.checks if c.check_id == "V04_sink_scrub")
    assert v04_opt.status == "auto_fixed"
    assert "scGPT_emb" in rep_opt.recipe.scrubbed_observers


def test_dynamics_forecast_and_part2_hollow_shell_helix() -> None:
    preset = ol.load_preset("helix_oscillator_dynamics")
    report, model = ol.ObserverStudy(ol.default_spec_for_preset(preset)).fit(preset.deck)
    assert report.dynamics_summary is not None
    assert len(report.dynamics_summary["forecast_time"]) == 24
    assert report.geometry_summary is not None and report.geometry_summary["available"] is True
    # True rotational oscillator must trigger hollow-shell detection (kappa_rad < 2.0)!
    assert report.geometry_summary["kappa_rad"] < 1.85
    assert report.geometry_summary["is_hollow_shell"] is True

    fc = model.forecast(preset.deck.observers, horizon=10, time=preset.deck.timestamps)
    assert len(fc["forecast_time"]) == 10


def test_causal_structure_and_do_intervention() -> None:
    preset = ol.load_preset("cell_signaling_causal")
    report, model = ol.ObserverStudy(ol.default_spec_for_preset(preset)).fit(preset.deck)
    assert report.structure_summary is not None
    assert len(report.structure_summary["skeleton_edges"]) >= 1
    first_node = report.structure_summary["nodes"][0]
    res_do = model.intervene({first_node: 2.0}, do=True)
    res_obs = model.intervene({first_node: 2.0}, do=False)
    assert res_do["mode"] == "do" and res_obs["mode"] == "conditional"
    assert len(res_do["variables"]) == len(report.structure_summary["nodes"])


def test_guardrail_traps_v03_v05_v06_v10() -> None:
    # V03 periodic + V09 harmonic
    r_wind, _ = ol.ObserverStudy(ol.default_spec_for_preset(ol.load_preset("wind_compass_periodic"))).fit(
        ol.load_preset("wind_compass_periodic").deck
    )
    assert next(c for c in r_wind.checks if c.check_id == "V03_units_seam").status == "auto_fixed"

    # V06 clone collapse
    p_dup = ol.load_preset("duplicate_camera_clone")
    r_dup, _ = ol.ObserverStudy(ol.default_spec_for_preset(p_dup)).fit(p_dup.deck)
    assert r_dup.recipe.m_eff == 3
    assert len(r_dup.recipe.merged_cliques) == 1

    # V05 batch-leak block
    p_leak = ol.load_preset("batch_leak_trap")
    r_leak, _ = ol.ObserverStudy(ol.default_spec_for_preset(p_leak)).fit(p_leak.deck)
    assert r_leak.recipe.use_batch_groups is False
    assert next(c for c in r_leak.checks if c.check_id == "V05_group_roles").status == "auto_fixed"

    # V10 spike-resistant Student-t
    p_sp = ol.load_preset("bridge_spike_glitches")
    r_sp, _ = ol.ObserverStudy(ol.default_spec_for_preset(p_sp)).fit(p_sp.deck)
    assert r_sp.recipe.student_t_df is not None


def test_end_to_end_cli_and_report_bundle() -> None:
    preset = ol.load_preset("coffee_spectroscopy")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        study_dir = root / "coffee_out"
        assert cli_main(["audit-preset", "coffee_spectroscopy", "--out", str(study_dir)]) == 0
        assert (study_dir / "observer_recipe.json").is_file()
        assert (study_dir / "report.typ").is_file()
        assert (study_dir / "figures" / "observer_snr.svg").is_file()
        assert (study_dir / "figures" / "pred_vs_actual.svg").is_file()
        assert (study_dir / "shared_latent.csv").is_file()
        assert "#figure(" in (study_dir / "report.typ").read_text()

        # Verify generated Typst report + SVG figures compile cleanly to PDF when typst binary is present
        import shutil
        import subprocess
        if shutil.which("typst"):
            pdf_out = study_dir / "report.pdf"
            res = subprocess.run(
                ["typst", "compile", str(study_dir / "report.typ"), str(pdf_out)],
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"typst compile failed: {res.stderr}"
            assert pdf_out.is_file() and pdf_out.stat().st_size > 2000

        # Write brand-new unlabeled samples with ONLY Vis_NIR online and score + translate + denoise via CLI!
        new_csv = root / "new_beans.csv"
        nir_cols = preset.deck.channel_names["Vis_NIR"]
        X_new = preset.deck.observers["Vis_NIR"][:15]
        rows = ["sample_id," + ",".join(nir_cols)]
        for i in range(15):
            rows.append(f"NEW_{i:02d}," + ",".join(f"{v:.5f}" for v in X_new[i]))
        new_csv.write_text("\n".join(rows) + "\n")

        pred_csv = root / "preds.csv"
        trans_csv = root / "raman_hat.csv"
        den_npz = root / "denoised.npz"
        assert cli_main(["predict", str(study_dir), str(new_csv), "--observers", "Vis_NIR", "--out", str(pred_csv)]) == 0
        assert cli_main(["translate", str(study_dir), str(new_csv), "--observers", "Vis_NIR", "--to", "Raman", "--out", str(trans_csv)]) == 0
        assert cli_main(["denoise", str(study_dir), str(new_csv), "--out", str(den_npz)]) == 0

        pred_lines = pred_csv.read_text().strip().splitlines()
        assert len(pred_lines) == 16  # header + 15 rows
        assert "pred_caffeine_mg_per_g" in pred_lines[0]
        assert "extreme_state_alert" in pred_lines[0]
        assert len(trans_csv.read_text().strip().splitlines()) == 16
        with np.load(den_npz) as z:
            assert "Vis_NIR" in z.files and z["Vis_NIR"].shape == (15, 4)

        # Also verify programmatic bundle export & reload
        reloaded = load_model_from_bundle(study_dir)
        p_check = reloaded.predict({"Vis_NIR": X_new})
        assert p_check.mean.shape == (15, 1)


def test_real_anndata_h5ad_openproblems_loader_and_audit() -> None:
    """Write a real AnnData-layout .h5ad (sparse CSR X + obsm/X_scgpt, obsm/X_uce, obsm/X_geneformer + obs/batch) and run full audit."""
    try:
        import h5py
        from scipy import sparse
    except ImportError:
        return

    rng = np.random.default_rng(77)
    n = 120
    s = rng.normal(size=(n, 3))
    x_dense = np.maximum(0.0, 2.0 + s @ rng.normal(size=(3, 12)) + 0.3 * rng.normal(size=(n, 12)))
    x_csr = sparse.csr_matrix(x_dense)
    emb_scgpt = s @ rng.normal(size=(3, 8)) + 0.25 * rng.normal(size=(n, 8))
    emb_uce = s @ rng.normal(size=(3, 8)) + 0.30 * rng.normal(size=(n, 8))
    emb_gf = s @ rng.normal(size=(3, 8)) + 0.35 * rng.normal(size=(n, 8))
    adt = 1.5 + s @ rng.normal(size=(3, 4)) + 0.2 * rng.normal(size=(n, 4))
    batches = np.repeat(["s1d1", "s1d2", "s2d1", "s2d2"], n // 4)
    cell_ids = np.array([f"CELL_{i:04d}" for i in range(n)], dtype="S12")

    with tempfile.TemporaryDirectory() as td:
        h5_path = Path(td) / "openproblems_bmmc.h5ad"
        with h5py.File(h5_path, "w") as hf:
            gx = hf.create_group("X")
            gx.attrs["encoding-type"] = "csr_matrix"
            gx.attrs["shape"] = np.array(x_csr.shape, dtype=np.int64)
            gx.create_dataset("data", data=x_csr.data)
            gx.create_dataset("indices", data=x_csr.indices)
            gx.create_dataset("indptr", data=x_csr.indptr)

            obsm = hf.create_group("obsm")
            obsm.create_dataset("X_scgpt", data=emb_scgpt)
            obsm.create_dataset("X_uce", data=emb_uce)
            obsm.create_dataset("X_geneformer", data=emb_gf)
            obsm.create_dataset("X_adt", data=adt)

            obs = hf.create_group("obs")
            obs.create_dataset("_index", data=cell_ids)
            b_grp = obs.create_group("batch")
            uniq_b, codes_b = np.unique(batches, return_inverse=True)
            b_grp.create_dataset("categories", data=uniq_b.astype("S8"))
            b_grp.create_dataset("codes", data=codes_b.astype(np.int8))

            var = hf.create_group("var")
            var.create_dataset("_index", data=np.array([f"GENE_{j}" for j in range(12)], dtype="S8"))

        tbl = ol.load_file(h5_path)
        assert tbl.n_rows == n
        assert {"X", "obsm/X_scgpt", "obsm/X_uce", "obsm/X_geneformer", "obsm/X_adt", "obs/batch", "obs_id"}.issubset(set(tbl.arrays))
        deck = ol.build_deck_from_table(
            tbl,
            observer_columns={"scGPT": ["obsm/X_scgpt"], "UCE": ["obsm/X_uce"], "Geneformer": ["obsm/X_geneformer"]},
            target_cols="obsm/X_adt",
            batch_col="obs/batch",
            name="openproblems_h5ad_test",
        )
        rep, mod = ol.ObserverStudy(mode="predict", k_shared=3).fit(deck)
        assert rep.recipe.m_eff == 3
        assert rep.headlines["r2"] > 0.70
        solo = mod.predict({"scGPT": emb_scgpt[:8]})
        assert solo.mean.shape == (8, 4)


def test_v00_raw_data_hygiene_detects_preprocessing() -> None:
    """V00 passes clean raw measurements and warns on Z-scored, PCA-whitened, min-max, and derived copies."""
    from observer_lab.checks.hygiene import inspect_raw_data_hygiene

    rng = np.random.default_rng(7)
    n = 150
    s = rng.normal(0.0, 1.0, size=(n, 2))
    raw_a = 12.0 + s @ np.array([[2.0, -1.5, 0.8, 3.1, 1.2], [0.5, 2.2, -1.7, 0.9, -2.5]]) + rng.normal(0, 0.4, (n, 5))
    raw_b = 5.0 + s @ np.array([[-1.1, 1.8, 2.4, -0.7, 1.5], [1.9, -0.6, 1.1, 2.8, 0.3]]) + rng.normal(0, 0.5, (n, 5))

    clean = inspect_raw_data_hygiene({"SensorA": raw_a, "SensorB": raw_b})
    assert clean["status"] == "pass"
    assert clean["is_clean_raw"] is True

    # 1. Z-scored observer
    z_a = (raw_a - raw_a.mean(axis=0)) / raw_a.std(axis=0)
    res_z = inspect_raw_data_hygiene({"SensorA": z_a, "SensorB": raw_b})
    assert res_z["status"] == "warn"
    assert "pre_standardized" in res_z["per_observer"]["SensorA"]["flags"]

    # 2. PCA-reduced / orthogonalized observer
    u, sv, _ = np.linalg.svd(raw_a - raw_a.mean(axis=0), full_matrices=False)
    pca_a = u * sv[None, :]
    res_pca = inspect_raw_data_hygiene({"SensorA": pca_a, "SensorB": raw_b})
    assert res_pca["status"] == "warn"
    assert "pre_reduced_pca_or_whitened" in res_pca["per_observer"]["SensorA"]["flags"]

    # 3. Min-max scaled to [0, 1]
    mm_a = (raw_a - raw_a.min(axis=0)) / (raw_a.max(axis=0) - raw_a.min(axis=0))
    res_mm = inspect_raw_data_hygiene({"SensorA": mm_a, "SensorB": raw_b})
    assert res_mm["status"] == "warn"
    assert "clipped_or_minmax" in res_mm["per_observer"]["SensorA"]["flags"]

    # 4. Derived copy of another observer
    derived_b = raw_a @ np.array([[1.0, 0.2, 0.0, 0.0, 0.0], [0.0, 1.0, 0.3, 0.0, 0.0], [0.0, 0.0, 1.0, 0.1, 0.0], [0.0, 0.0, 0.0, 1.0, 0.2], [0.1, 0.0, 0.0, 0.0, 1.0]]) + 3.0
    res_dup = inspect_raw_data_hygiene({"SensorA": raw_a, "DerivedCopy": derived_b})
    assert res_dup["status"] == "warn"
    assert len(res_dup["derived_pairs"]) == 1

    # 5. Included as V00 in full ObserverStudy.fit report
    ps = ol.load_preset("openproblems_cite_modality")
    rep, _ = ol.ObserverStudy(mode="predict", k_shared=3).fit(ps.deck)
    v00 = next(c for c in rep.checks if c.check_id == "V00_raw_data_hygiene")
    assert v00.status == "pass"


def test_v00_no_64_cap_and_auto_prunes_synced_observers() -> None:
    """V00 inspects wide matrices (D=120 > 64 and D > 0.45*N) with zero channel cap and automatically drops synced copies."""
    rng = np.random.default_rng(2026)
    n, d = 180, 120
    s = rng.normal(0.0, 1.0, size=(n, 3))
    obs_t = s @ rng.normal(0.0, 1.2, size=(3, d)) + rng.normal(0.0, 0.55, size=(n, d))
    obs_nk = s @ rng.normal(0.0, 1.1, size=(3, d)) + rng.normal(0.0, 0.60, size=(n, d))
    obs_b = s @ rng.normal(0.0, 1.0, size=(3, d)) + rng.normal(0.0, 0.65, size=(n, d))
    y = 1.8 * s[:, 0] - 1.1 * s[:, 1] + 0.6 * s[:, 2] + rng.normal(0.0, 0.15, size=n)

    # Monotone + symmetric +/-4.0 clipped copy of obs_t (mirrors OP3 `t` vs `clipped_sign_log10_pval`)
    obs_t_clipped = np.clip(np.sign(obs_t) * np.log1p(np.abs(obs_t) * 8.0), -4.0, 4.0)
    # High-D orthogonal/affine synced copy of obs_nk (D=120 > 64 and D=120 > 0.45*180=81!)
    q_orth, _ = np.linalg.qr(rng.normal(size=(d, d)))
    obs_nk_rot = 2.5 * (obs_nk @ q_orth) - 1.0

    deck = ol.ObserverDeck(
        observers={
            "T_cells_raw": obs_t,
            "T_cells_clipped": obs_t_clipped,
            "NK_cells_raw": obs_nk,
            "NK_cells_synced": obs_nk_rot,
            "B_cells_raw": obs_b,
        },
        y=y,
        name="wide_synced_hygiene_test",
    )
    info = ol.inspect_raw_data_hygiene(deck.observers)
    assert "clipped_or_minmax" in info["per_observer"]["T_cells_clipped"]["flags"]
    synced_pairs = {(p["observer_a"], p["observer_b"]) for p in info["derived_pairs"] if p["is_synced"]}
    assert ("T_cells_raw", "T_cells_clipped") in synced_pairs
    assert ("NK_cells_raw", "NK_cells_synced") in synced_pairs

    rep, mdl = ol.ObserverStudy(mode="predict").fit(deck)
    v00 = next(c for c in rep.checks if c.check_id == "V00_raw_data_hygiene")
    assert v00.status == "auto_fixed"
    assert set(rep.recipe.dropped_observers) == {"T_cells_clipped", "NK_cells_synced"}
    assert rep.recipe.observer_order == ["T_cells_raw", "NK_cells_raw", "B_cells_raw"]
    assert rep.recipe.m_eff == 3
    pred = mdl.predict(deck.observers)
    assert pred.mean.shape == (n, 1)


def test_study_config_field_types_and_mixed_tabular_csv() -> None:
    """Declarative StudyConfig (.toml) handles `id`, `categorical`, `tokens`, and `numeric` (with NaN MAR) cleanly."""
    rng = np.random.default_rng(1912)
    n = 120
    s = rng.normal(0.0, 1.0, size=(n, 2))
    y = (1.4 * s[:, 0] - 0.9 * s[:, 1] + rng.normal(0.0, 0.3, size=n) > 0.0).astype(int)
    sex = np.where(s[:, 0] + rng.normal(0.0, 0.5, size=n) > 0.0, "female", "male")
    port = np.where(s[:, 1] > 0.4, "C", np.where(s[:, 1] < -0.4, "Q", "S")).astype(object)
    port[rng.choice(n, size=4, replace=False)] = ""
    age = 30.0 - 6.0 * s[:, 0] + 4.0 * s[:, 1] + rng.normal(0.0, 3.0, size=n)
    age[rng.choice(n, size=18, replace=False)] = np.nan
    fare = np.maximum(5.0, 35.0 + 12.0 * s[:, 0] - 8.0 * s[:, 1] + rng.normal(0.0, 4.0, size=n))
    titles = np.where(y == 1, "Mrs Honor", "Mr Passenger")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        csv_p = root / "passengers.csv"
        lines = ["PassengerId,Survived,Sex,Age,Fare,Embarked,Name"]
        for i in range(n):
            age_s = "" if np.isnan(age[i]) else f"{age[i]:.2f}"
            lines.append(f"{i + 1},{y[i]},{sex[i]},{age_s},{fare[i]:.2f},{port[i]},\"{titles[i]} Fam{i % 15}\"")
        csv_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

        toml_p = root / "study.toml"
        toml_p.write_text(
            "\n".join(
                [
                    'name = "mixed_tabular_test"',
                    'files = ["passengers.csv"]',
                    'mode = "classification"',
                    'cv_strategy = "kfold"',
                    'cv_folds = 3',
                    "",
                    "[roles]",
                    'sample_id = "PassengerId"',
                    'target = "Survived"',
                    "",
                    "[field_types]",
                    'PassengerId = "id"',
                    'Sex = "categorical"',
                    'Embarked = "categorical"',
                    'Name = "tokens"',
                    'Age = "numeric"',
                    'Fare = "numeric"',
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        out_dir = root / "out"
        assert cli_main(["audit", "--config", str(toml_p), "--out", str(out_dir)]) == 0
        rec = ol.ObserverRecipe.load(out_dir / "observer_recipe.json")
        assert rec.nan_policy == "marginalize"
        assert rec.m_eff >= 3
        assert "PassengerId" not in rec.observer_order


def test_raw_axiom_enforced_drops_normalized_variants_and_blocks_pure_preprocessed() -> None:
    """Axiom enforcement drops normalized .h5ad / observer variants automatically and blocks studies with only normalized inputs."""
    rng = np.random.default_rng(31415)
    n = 140
    s = rng.normal(0.0, 1.0, size=(n, 2))
    raw_1 = np.maximum(0.0, 10.0 + s @ rng.normal(0.0, 2.0, size=(2, 8)) + rng.normal(0.0, 0.8, size=(n, 8)))
    raw_2 = np.maximum(0.0, 8.0 + s @ rng.normal(0.0, 1.8, size=(2, 8)) + rng.normal(0.0, 0.9, size=(n, 8)))
    raw_3 = np.maximum(0.0, 12.0 + s @ rng.normal(0.0, 2.2, size=(2, 8)) + rng.normal(0.0, 0.7, size=(n, 8)))
    y = 2.0 * s[:, 0] - 1.3 * s[:, 1] + rng.normal(0.0, 0.2, size=n)

    # 1. Mixed raw + normalized variants -> normalized variants are automatically dropped!
    z_norm = (raw_1 - raw_1.mean(axis=0)) / raw_1.std(axis=0)
    deck_mixed = ol.ObserverDeck(
        observers={
            "RawPanel_1": raw_1,
            "RawPanel_2": raw_2,
            "RawPanel_3": raw_3,
            "Panel_normalized": raw_1 * 0.5,
            "Panel_zscored": z_norm,
        },
        y=y,
        name="mixed_norm_drop_test",
    )
    rep_mixed, _ = ol.ObserverStudy(mode="predict", enforce_raw_data=True).fit(deck_mixed)
    v00_mixed = next(c for c in rep_mixed.checks if c.check_id == "V00_raw_data_hygiene")
    assert v00_mixed.status == "auto_fixed"
    assert {"Panel_normalized", "Panel_zscored"}.issubset(set(rep_mixed.recipe.dropped_observers))
    assert rep_mixed.recipe.observer_order == ["RawPanel_1", "RawPanel_2", "RawPanel_3"]
    assert rep_mixed.overall_status in ("ready", "ready_with_autofixes")

    # 2. All observers pre-standardized (Z-scored) -> V00 enforces status='fail' and overall_status='blocked'!
    z1 = (raw_1 - raw_1.mean(axis=0)) / raw_1.std(axis=0)
    z2 = (raw_2 - raw_2.mean(axis=0)) / raw_2.std(axis=0)
    z3 = (raw_3 - raw_3.mean(axis=0)) / raw_3.std(axis=0)
    deck_all_norm = ol.ObserverDeck(
        observers={"Z1": z1, "Z2": z2, "Z3": z3},
        y=y,
        name="all_norm_blocked_test",
    )
    rep_blocked, _ = ol.ObserverStudy(mode="predict", enforce_raw_data=True).fit(deck_all_norm)
    v00_blocked = next(c for c in rep_blocked.checks if c.check_id == "V00_raw_data_hygiene")
    assert v00_blocked.status == "fail"
    assert rep_blocked.overall_status == "blocked"


def test_toml_study_config_log1p_scale_and_exposure_policies(tmp_path) -> None:
    """Verify declarative `.toml` `StudyConfig` parses `unit='log1p'`, `scale_policy`, and `exposure='row_sum'`."""
    import observer_lab as ol

    toml_path = tmp_path / "project.toml"
    toml_path.write_text(
        """
name = "scrna_log1p_demo"
mode = "predict"
target_unit = "log1p"
target_exposure = "row_sum"

[observer_specs.Panel_1]
unit = "log1p"
scale_policy = "per_channel"
exposure = "row_sum"

[observer_specs.Panel_2]
unit = "log1p"
scale_policy = "per_channel"
exposure = "row_sum"

[observer_specs.Panel_3]
unit = "log1p"
scale_policy = "per_channel"
exposure = "row_sum"
""",
        encoding="utf-8",
    )
    cfg = ol.StudyConfig.load(toml_path)
    assert cfg.spec.target_unit == "log1p"
    assert cfg.spec.target_exposure == "row_sum"
    assert cfg.spec.observer_specs["Panel_1"].unit_token() == "log1p|per_channel|row_sum"

    rng = np.random.default_rng(91)
    s = rng.normal(size=(180, 2))
    depth = np.exp(rng.normal(0.0, 0.4, size=(180, 1)))
    obs = {
        f"Panel_{m + 1}": rng.poisson(depth * np.exp(0.6 + s @ rng.normal(0, 0.5, (2, 18)))).astype(np.float64)
        for m in range(3)
    }
    y = rng.poisson(depth * np.exp(0.4 + s @ rng.normal(0, 0.5, (2, 3)))).astype(np.float64)
    deck = ol.ObserverDeck(observers=obs, y=y, observer_specs=cfg.spec.observer_specs, name=cfg.name)
    rep, mdl = ol.ObserverStudy(spec=cfg.spec).fit(deck)
    assert rep.overall_status in ("ready", "ready_with_autofixes")
    assert all(v == "log1p|per_channel|row_sum" for v in rep.recipe.units.values())
    pred = mdl.predict({k: v[:12] for k, v in obs.items()})
    assert pred.mean.shape == (12, 3) and float(np.min(pred.mean)) >= 0.0


def test_unsupervised_calibrate_resolves_single_batch_variance_burst_automatically() -> None:
    """`ObserverStudy(mode='calibrate')` detects second-order batch variance bursts in V05,
    enables `align_batch_frames=True`, and returns PoE-Bures-aligned latent states."""
    rng = np.random.default_rng(2026)
    n_per, n_b = 70, 5
    n = n_per * n_b
    batches = np.repeat([f"batch_{b}" for b in range(n_b)], n_per)

    s_bio = rng.normal(0.0, 2.0, size=(n, 1))
    s_burst = rng.normal(0.0, 0.05, size=(n, 1))
    s_burst[:n_per] = rng.normal(0.0, 1.2, size=(n_per, 1))  # >500x burst in batch_0
    s_all = np.hstack([s_bio, s_burst])

    obs = {
        f"Panel_{m + 1}": s_all @ rng.normal(0.0, [[2.2], [0.9]], size=(2, 6)) + rng.normal(0.0, 0.15, size=(n, 6))
        for m in range(3)
    }
    deck = ol.ObserverDeck(observers=obs, batch_groups=batches, name="batch_burst_calibrate")
    rep, mdl = ol.ObserverStudy(ol.StudySpec(mode="calibrate", k_shared=2, cv_strategy="none")).fit(deck)

    v05 = next(c for c in rep.checks if c.check_id == "V05_group_roles")
    assert v05.status == "pass"
    assert v05.metrics["max_batch_var_burst_ratio"] > 10.0
    assert rep.recipe.align_batch_frames is True

    z = mdl.infer_latent(obs, batch_groups=batches)["latent"]
    b_vars = np.stack([z[batches == f"batch_{b}"].var(axis=0) for b in range(n_b)], axis=0)
    assert float(np.max(b_vars.max(axis=0) / np.median(b_vars, axis=0))) < 1.25


def test_v03_sensor_physics_escape_hatches_and_cli_remedy_output(capsys) -> None:
    """Verify V03 catches partial-panel `cp10k` exposure, wide sparse `per_channel` noise amplification,
    and undeclared skewed raw count matrices — and CLI `_print_report_summary` prints remedies."""
    from observer_lab.cli import _print_report_summary

    rng = np.random.default_rng(1337)
    n = 160
    s = rng.normal(size=(n, 2))
    depth = np.exp(rng.normal(0.0, 0.8, size=(n, 1)))

    # 1) Partial 12-gene spatial panel with destructive `cp10k`
    partial_panel = rng.poisson(depth * np.exp(0.5 + s @ rng.normal(0, 0.6, (2, 12)))).astype(np.float64)
    # 2) Wide 80-channel sparse panel where 60 channels are near-dead (0.005 rate) and 20 are strong (25 rate) -> >15x std spread
    rates_wide = np.hstack([
        np.exp(2.8 + s @ rng.normal(0, 0.7, (2, 20))),
        np.full((n, 60), 0.01),
    ])
    wide_sparse = rng.poisson(rates_wide).astype(np.float64)
    # 3) Undeclared skewed non-negative integer counts left on default `linear`
    undeclared_counts = rng.poisson(depth * np.exp(0.2 + s @ rng.normal(0, 1.2, (2, 16)))).astype(np.float64)

    spec = ol.StudySpec(
        name="sensor_escape_audit",
        mode="calibrate",
        k_shared=2,
        cv_strategy="none",
        observer_specs={
            "Spatial_Partial": ol.ObserverSpec(name="Spatial_Partial", unit="log1p", scale_policy="isotropic", exposure="cp10k"),
            "Wide_Sparse": ol.ObserverSpec(name="Wide_Sparse", unit="log1p", scale_policy="per_channel", exposure="none"),
        },
    )
    deck = ol.ObserverDeck(
        observers={
            "Spatial_Partial": partial_panel,
            "Wide_Sparse": wide_sparse,
            "Raw_Counts_Linear": undeclared_counts,
        },
        name="sensor_escape_audit",
    )
    rep, _ = ol.ObserverStudy(spec).fit(deck)
    v03 = next(c for c in rep.checks if c.check_id == "V03_units_seam")
    assert v03.status == "auto_fixed"
    assert v03.metrics["locked_units"]["Raw_Counts_Linear"] == "log1p|isotropic|none"
    assert "Spatial_Partial" in v03.metrics["partial_exposure_observers"]
    assert "Wide_Sparse" in v03.metrics["wide_sparse_per_channel_observers"]
    assert "Raw_Counts_Linear" in v03.metrics["skewed_count_observers"]
    assert v03.recommendation is not None and "exposure = 'none'" in v03.recommendation

    # When unit='linear' is explicitly locked by the caller, V03 respects the lock and emits status='warn'
    spec_locked = ol.StudySpec(
        name="sensor_escape_locked",
        mode="calibrate",
        k_shared=2,
        cv_strategy="none",
        observer_specs={
            "Spatial_Partial": ol.ObserverSpec(name="Spatial_Partial", unit="log1p", scale_policy="isotropic", exposure="cp10k"),
            "Wide_Sparse": ol.ObserverSpec(name="Wide_Sparse", unit="log1p", scale_policy="per_channel", exposure="none"),
            "Raw_Counts_Linear": ol.ObserverSpec(name="Raw_Counts_Linear", unit="linear"),
        },
    )
    rep_locked, _ = ol.ObserverStudy(spec_locked).fit(deck)
    v03_locked = next(c for c in rep_locked.checks if c.check_id == "V03_units_seam")
    assert v03_locked.status == "warn"
    assert v03_locked.metrics["locked_units"]["Raw_Counts_Linear"] == "linear"

    _print_report_summary(rep)
    out = capsys.readouterr().out
    assert "Auto-rescue" in out
    assert "How to fix" in out
    assert "exposure = 'none'" in out


def test_ergonomic_upgrades_init_audit_sparse_autosplit_and_explain(tmp_path, capsys) -> None:
    """End-to-end test of all 6 ergonomic upgrades:
      1) `ol.audit(...)` on in-memory DataFrame-like & AnnData-like objects + `_repr_html_()` / `.summary()`
      2) `observer init` (`ol.scaffold_config`) MAR-grouped & count-aware TOML generation -> `ol.audit(toml_path)`
      3) Wide single-matrix sparse CSR `.h5ad` (`M=1, D=120`) auto-splitting into `M=3` panels + count auto-rescue
      4) Pickle-free CSR bundle export/reload + single-matrix `model.predict` & CLI `observer predict`
      5) `model.explain(...)` + CLI `observer explain` native-unit channel attribution
    """
    rng = np.random.default_rng(2027)
    n = 150
    s = rng.normal(size=(n, 2))

    # --- A. CSV -> `observer init` -> `ol.audit(toml)` -> `observer explain` ---
    csv_p = tmp_path / "clinical.csv"
    a1 = 2.4 * s[:, 0] + 0.15 * rng.normal(size=n)
    a2 = -1.8 * s[:, 0] + 0.8 * s[:, 1] + 0.15 * rng.normal(size=n)
    b1 = 1.9 * s[:, 0] + 0.2 * rng.normal(size=n)
    b1[::5] = np.nan  # distinct MAR mask -> `observer init` must keep `b1` in its own observer!
    c1 = -2.1 * s[:, 0] + 0.2 * rng.normal(size=n)
    y_cls = np.where(s[:, 0] > 0.0, "Responder", "NonResponder")

    lines = ["patient_id,lab_a1,lab_a2,vitals_b1,assay_c1,outcome"]
    for i in range(n):
        b_str = "NA" if np.isnan(b1[i]) else f"{b1[i]:.5f}"
        lines.append(f"P{i:04d},{a1[i]:.5f},{a2[i]:.5f},{b_str},{c1[i]:.5f},{y_cls[i]}")
    csv_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    toml_p = tmp_path / "study.toml"
    assert cli_main(["init", str(csv_p), "--target", "outcome", "--out", str(toml_p)]) == 0
    assert toml_p.is_file()
    capsys.readouterr()

    bundle_dir = tmp_path / "clinical_bundle"
    rep_csv, mdl_csv = ol.audit(toml_p, out_dir=bundle_dir)
    assert rep_csv.overall_status in ("ready", "ready_with_autofixes")
    assert "ObserverReport" in rep_csv._repr_html_()
    assert "Study:" in rep_csv.summary()

    exp = mdl_csv.explain(class_label="Responder", top_k=3)
    assert len(exp["top_channels"]) == 3
    top_names = {r["channel"] for r in exp["top_channels"]}
    assert top_names & {"lab_a1", "assay_c1", "vitals_b1"}

    assert cli_main(["explain", str(bundle_dir), "--top", "3", "--json"]) == 0
    exp_cli = capsys.readouterr().out
    assert '"top_channels"' in exp_cli

    # --- B. In-memory DataFrame-like object via `ol.audit(...)` ---
    class _MiniDF:
        columns = ["sample_id", "x_1", "x_2", "z_1", "w_1", "target_y"]
        dtypes = {}

        def __init__(self, data: dict[str, list]) -> None:
            self._d = data

        def __len__(self) -> int:
            return len(self._d["sample_id"])

        def __getitem__(self, key: str):
            return self._d[key]

    df_mem = _MiniDF({
        "sample_id": [f"ID_{i}" for i in range(n)],
        "x_1": a1.tolist(),
        "x_2": a2.tolist(),
        "z_1": (1.5 * s[:, 0] + 0.2 * rng.normal(size=n)).tolist(),
        "w_1": c1.tolist(),
        "target_y": (3.0 * s[:, 0] + 0.1 * rng.normal(size=n)).tolist(),
    })
    rep_df, mdl_df = ol.audit(df_mem, target="target_y")
    assert rep_df.headlines["r2"] > 0.80
    assert len(mdl_df.explain(top_k=2)["top_channels"]) == 2

    # --- C. Single wide sparse CSR matrix (`M=1, D=120`) auto-split + count auto-rescue + bundle reload ---
    try:
        from scipy import sparse
    except ImportError:
        return

    # Generate sparse skewed integer counts: median positive = 1, top markers > 30 -> p99/med > 15x on all 3 panels
    w_genes = rng.uniform(0.3, 1.0, size=(2, 120))
    s_pos = np.abs(s)
    rates = np.full((n, 120), 0.35, dtype=np.float64)
    rates[:, :24] = np.exp(1.5 + s_pos @ w_genes[:, :24])
    counts_csr = sparse.csr_matrix(rng.poisson(rates).astype(np.float64))

    deck_sp = ol.ObserverDeck(
        observers={"counts": counts_csr},
        y=np.where(s_pos[:, 0] > np.median(s_pos[:, 0]), "High", "Low"),
        channel_names={"counts": [f"GENE_{j:03d}" for j in range(120)]},
        name="single_csr_autosplit",
    )
    sp_bundle = tmp_path / "csr_bundle"
    rep_sp, mdl_sp = ol.audit(deck_sp, mode="classification", out_dir=sp_bundle)
    assert rep_sp.recipe.auto_split_source == "counts"
    assert rep_sp.recipe.m_eff >= 2
    assert all("log1p|isotropic|none" in str(u) for u in rep_sp.recipe.units.values())
    assert rep_sp.headlines["accuracy"] > 0.72

    # Reload from pickle-free CSR bundle and predict + denoise directly from single unsplit `"counts"` CSR matrix!
    reloaded_sp = load_model_from_bundle(sp_bundle)
    pred_sp = reloaded_sp.predict({"counts": counts_csr[:10]})
    assert pred_sp.mean.shape == (10, 1)
    assert len(reloaded_sp.explain(top_k=5)["top_channels"]) == 5
    den_sp = reloaded_sp.denoise({"counts": counts_csr[:8]}, solo=False)
    assert "counts" in den_sp and den_sp["counts"].shape == (8, 120)


def test_explain_regression_periodic_dict_target_and_positional_cli(tmp_path: Path) -> None:
    """Verify regression `readout_C_` attribution, Periodic `(cos, sin)` collapsing, dict `target`, and positional CLI."""
    rng = np.random.default_rng(909)
    n = 120
    s = rng.normal(size=(n, 2))
    # Target depends strictly on latent axis 1 (not axis 0!)
    o1 = np.column_stack([2.0 * s[:, 0], 0.1 * s[:, 0]]) + 0.15 * rng.normal(size=(n, 2))
    o2 = np.column_stack([0.1 * s[:, 1], 2.5 * s[:, 1]]) + 0.15 * rng.normal(size=(n, 2))
    o3 = np.column_stack([1.2 * s[:, 0], 1.8 * s[:, 1]]) + 0.15 * rng.normal(size=(n, 2))
    y = 4.0 * s[:, 1] + 0.1 * rng.normal(size=n)

    rep_d, mdl_d = ol.audit(
        {"obs1": o1, "obs2": o2, "obs3": o3, "outcome": y},
        target="outcome",
        allow_harmonic="force_linear",
    )
    assert rep_d.headlines["r2"] > 0.85
    exp_d = mdl_d.explain(target="outcome", top_k=4)
    assert "observers" in exp_d and "obs2" in exp_d["observers"]
    # obs2[1] (driven by s[:, 1]) must dominate over obs1[0] (driven only by s[:, 0])
    eff_map = {r["channel"]: r["abs_effect"] for r in exp_d["top_channels"]}
    assert eff_map["obs2[1]"] > eff_map.get("obs1[0]", 0.0)

    # Periodic wind compass: explain() and observer_snr must collapse (cos, sin) to 1 channel per sensor
    p_wind = ol.load_preset("wind_compass_periodic")
    rep_w, mdl_w = ol.ObserverStudy(ol.default_spec_for_preset(p_wind)).fit(p_wind.deck)
    assert rep_w.observer_snr["Nacelle_Vane"]["dim"] == 1
    assert rep_w.observer_snr["Nacelle_Vane"]["channels"][0]["name"] == "nacelle_deg"
    exp_w = mdl_w.explain(top_k=3)
    assert {r["channel"] for r in exp_w["top_channels"]} == {"nacelle_deg", "tower_deg", "yaw_deg"}

    # Positional `observer audit study.toml` + `--top-k` alias on `observer explain`
    csv_p = tmp_path / "mini.csv"
    lines = ["sample_id,a_1,a_2,b_1,b_2,c_1,c_2,target"]
    for i in range(60):
        lines.append(f"S{i},{o1[i,0]:.4f},{o1[i,1]:.4f},{o2[i,0]:.4f},{o2[i,1]:.4f},{o3[i,0]:.4f},{o3[i,1]:.4f},{y[i]:.4f}")
    csv_p.write_text("\n".join(lines) + "\n")
    toml_p = tmp_path / "study.toml"
    ol.scaffold_config(csv_p, out=toml_p, target="target")
    b_dir = tmp_path / "pos_bundle"
    assert cli_main(["audit", str(toml_p), "--out", str(b_dir)]) == 0
    assert cli_main(["explain", str(b_dir), "--top-k", "2"]) == 0







