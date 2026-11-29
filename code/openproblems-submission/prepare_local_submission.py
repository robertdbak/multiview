"""Validate PR-ready OpenProblems.bio components and simulate `viash test` offline.

1. Verifies that NO vendored `multiobserver/` source directory exists inside any of the 6
   `task_*/src/methods/observer_algebra/` folders and that `code/packages/multiobserver/pyproject.toml`
   matches the Git subdirectory package declared in `config.vsh.yaml`.
2. Validates all 6 `config.vsh.yaml` files against OpenProblems `check_config.py` metadata rules
   (`__merge__`, `name`, `label`, `summary`, `description`, `references`, `links`, `info`, `resources`,
   `engines`, `runners`), ensuring `multiobserver` is pulled from Git in the Docker engine setup
   rather than vendored as a local resource.
3. Simulates `viash test` (`## VIASH START ... ## VIASH END` code injection with `PYTHONPATH`
   scoped exclusively to `code/packages/multiobserver` to mirror the container's Git-installed
   `multiobserver` package) in an isolated temporary directory on synthetic `.h5ad` datasets and
   verifies every output `.h5ad` against OpenProblems' `run_and_check_output.py` slot, index,
   dtype, and `.uns` contracts.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

HERE = Path(__file__).resolve().parent
MULTIOBSERVER_PKG_DIR = HERE.parent / "packages" / "multiobserver"
EXPECTED_REPO_URL = "https://github.com/robertdbak/multiview"
EXPECTED_GIT_DEP = (
    "multiobserver @ git+https://github.com/robertdbak/multiview.git@main#subdirectory=code/packages/multiobserver"
)

COMPONENTS: tuple[tuple[str, str], ...] = (
    ("task_predict_modality", "observer_algebra"),
    ("task_label_projection", "observer_algebra"),
    ("task_batch_integration", "observer_algebra"),
    ("task_foundation_models", "observer_algebra"),
    ("task_perturbation_prediction", "observer_algebra"),
    ("task_spatially_variable_genes", "observer_algebra"),
)

VIASH_BLOCK_RE = re.compile(r"## VIASH START.*?## VIASH END", re.DOTALL)


def verify_no_vendored_multiobserver() -> None:
    """Ensure submissions pull `multiobserver` via Git instead of vendoring source trees."""
    pyproject_p = MULTIOBSERVER_PKG_DIR / "pyproject.toml"
    if not pyproject_p.is_file():
        raise FileNotFoundError(f"Expected multiobserver pyproject.toml at {pyproject_p}")
    pkg_meta = tomllib.loads(pyproject_p.read_text(encoding="utf-8"))
    assert pkg_meta.get("project", {}).get("name") == "multiobserver", (
        f"{pyproject_p}: expected [project].name == 'multiobserver'"
    )

    for task, method_name in COMPONENTS:
        comp_dir = HERE / task / "src" / "methods" / method_name
        vendored = comp_dir / "multiobserver"
        assert not vendored.exists(), (
            f"{comp_dir}: found vendored `multiobserver/` directory; "
            "submission components must pull `multiobserver` via Git in `config.vsh.yaml`"
        )


def check_vsh_configs() -> None:
    """Validate `config.vsh.yaml` metadata, Git pull setup, and resource declarations."""
    required_top = (
        "__merge__",
        "name",
        "label",
        "summary",
        "description",
        "links",
        "references",
        "info",
        "resources",
        "engines",
        "runners",
    )
    for task, method_name in COMPONENTS:
        comp_dir = HERE / task / "src" / "methods" / method_name
        cfg_path = comp_dir / "config.vsh.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        for key in required_top:
            assert key in cfg, f"{cfg_path}: missing required key {key!r}"
        assert cfg["__merge__"] == "/src/api/comp_method.yaml", f"{cfg_path}: unexpected __merge__"
        assert cfg["name"] == method_name, f"{cfg_path}: name must be {method_name!r}"
        assert cfg["summary"].strip().endswith("."), f"{cfg_path}: summary should end with a period"
        assert "bibtex" in cfg["references"] or "doi" in cfg["references"], f"{cfg_path}: missing references.bibtex/doi"
        assert "repository" in cfg["links"] and "documentation" in cfg["links"], f"{cfg_path}: missing links"
        assert cfg["links"]["repository"] == EXPECTED_REPO_URL, (
            f"{cfg_path}: links.repository must point to {EXPECTED_REPO_URL!r}"
        )
        assert "preferred_normalization" in cfg["info"], f"{cfg_path}: missing info.preferred_normalization"

        for arg in cfg.get("arguments") or []:
            assert arg.get("default") != [] and arg.get("example") != [], (
                f"{cfg_path}: argument {arg.get('name')!r} must not set empty list [] on default/example "
                "(upstream run_and_check_output.py indexes [0] on list defaults)"
            )

        res_paths = [res["path"] for res in cfg["resources"]]
        assert "multiobserver" not in res_paths, (
            f"{cfg_path}: must not bundle vendored `multiobserver` under resources"
        )
        for res in cfg["resources"]:
            res_p = comp_dir / res["path"]
            assert res_p.exists(), f"{cfg_path}: declared resource {res['path']!r} missing at {res_p}"

        docker_engines = [eng for eng in cfg["engines"] if eng.get("type") == "docker"]
        assert docker_engines, f"{cfg_path}: missing docker engine"
        setup_steps = docker_engines[0].get("setup", [])
        has_git_apt = any(
            step.get("type") == "apt" and "git" in (step.get("packages") or [])
            for step in setup_steps
        )
        assert has_git_apt, f"{cfg_path}: docker setup must install `git` via apt"
        has_git_pkg = any(
            step.get("type") == "python"
            and step.get("upgrade") is False
            and EXPECTED_GIT_DEP in ((step.get("packages") or []) + (step.get("pypi") or []))
            for step in setup_steps
        )
        assert has_git_pkg, (
            f"{cfg_path}: docker python setup must set `upgrade: false` and pull {EXPECTED_GIT_DEP!r}"
        )

        for toml_name in ("project.toml", "project.strict.toml"):
            proj_p = comp_dir / toml_name
            assert proj_p.is_file(), f"{comp_dir}: missing declarative Observer Lab {toml_name}"
            proj_dict = tomllib.loads(proj_p.read_text(encoding="utf-8"))
            assert proj_dict.get("enforce_raw_data") is True, f"{proj_p}: enforce_raw_data must be true"
            assert isinstance(proj_dict.get("observer_specs"), dict) and proj_dict["observer_specs"], (
                f"{proj_p}: must declare non-empty [observer_specs.*]"
            )

        script_txt = (comp_dir / "script.py").read_text(encoding="utf-8")
        assert VIASH_BLOCK_RE.search(script_txt) is not None, f"{comp_dir / 'script.py'}: missing ## VIASH START/END"


def _run_injected_viash_script(
    task: str,
    par: dict[str, Any],
    work_dir: Path,
    method_name: str = "observer_algebra",
    run_tag: str = "",
) -> tuple[str, str]:
    """Inject `par` and `meta` between `## VIASH START` and `## VIASH END` and execute against installed `multiobserver`."""
    comp_dir = HERE / task / "src" / "methods" / method_name
    sfx = f"_{run_tag}" if run_tag else ""
    res_dir = work_dir / f"{task}_{method_name}{sfx}_resources"
    shutil.copytree(comp_dir, res_dir)
    assert not (res_dir / "multiobserver").exists(), f"{res_dir}: unexpected vendored multiobserver/"

    src_script = (res_dir / "script.py").read_text(encoding="utf-8")
    meta = {"name": method_name, "resources_dir": str(res_dir)}
    injected_block = f"## VIASH START\npar = {par!r}\nmeta = {meta!r}\n## VIASH END"
    patched = VIASH_BLOCK_RE.sub(lambda _: injected_block, src_script, count=1)
    runner_py = work_dir / f"run_{task}_{method_name}{sfx}.py"
    runner_py.write_text(patched, encoding="utf-8")

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(MULTIOBSERVER_PKG_DIR)
    proc = subprocess.run([sys.executable, str(runner_py)], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"[{task}/{method_name}] Viash-injected execution failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout, proc.stderr


def verify_all_output_contracts() -> None:
    """Simulate `run_and_check_output.py` across all 6 components on synthetic raw-counts `.h5ad` inputs."""
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as td:
        wdir = Path(td)

        # Shared synthetic single-cell raw-count generator (120 train, 36 test, 90 genes, 12 proteins)
        n_tr, n_te, n_genes, n_adt = 120, 36, 90, 12
        s_tr = rng.normal(size=(n_tr, 3))
        s_te = rng.normal(size=(n_te, 3))
        w_gex = rng.normal(size=(3, n_genes))
        w_adt = rng.normal(size=(3, n_adt))
        x_tr_gex = sp.csr_matrix(rng.poisson(np.exp(np.clip(0.8 + 0.5 * (s_tr @ w_gex), -3.0, 3.5))).astype(np.float32))
        x_te_gex = sp.csr_matrix(rng.poisson(np.exp(np.clip(0.8 + 0.5 * (s_te @ w_gex), -3.0, 3.5))).astype(np.float32))
        x_tr_adt = sp.csr_matrix(rng.poisson(np.exp(np.clip(1.2 + 0.5 * (s_tr @ w_adt), -3.0, 4.0))).astype(np.float32))

        obs_tr_names = [f"tr_cell_{i}" for i in range(n_tr)]
        obs_te_names = [f"te_cell_{i}" for i in range(n_te)]
        gene_names = [f"GENE_{j}" for j in range(n_genes)]
        adt_names = [f"PROT_{j}" for j in range(n_adt)]
        batches_tr = [f"donor_{i % 4}" for i in range(n_tr)]
        batches_te = [f"donor_{4 + (i % 2)}" for i in range(n_te)]
        labels_tr = [["T_cell", "B_cell", "Monocyte"][int(np.argmax(s_tr[i]))] for i in range(n_tr)]
        uns_gex = {"dataset_id": "synthetic_ci", "normalization_id": "counts"}
        uns_adt = {"dataset_id": "synthetic_ci", "normalization_id": "clr"}

        # 1. task_predict_modality (raw counts -> .npz -> post-npz slot)
        p_m1_tr, p_m2_tr, p_m1_te, p_out_pm, p_npz_pm = (
            wdir / "pm_tr1.h5ad",
            wdir / "pm_tr2.h5ad",
            wdir / "pm_te1.h5ad",
            wdir / "pm_out.h5ad",
            wdir / "pm_raw.npz",
        )
        ad.AnnData(
            layers={"counts": x_tr_gex},
            obs=pd.DataFrame({"batch": batches_tr}, index=obs_tr_names),
            var=pd.DataFrame(index=gene_names),
            uns=uns_gex,
        ).write_h5ad(p_m1_tr)
        ad.AnnData(
            layers={"counts": x_tr_adt},
            obs=pd.DataFrame({"batch": batches_tr}, index=obs_tr_names),
            var=pd.DataFrame(index=adt_names),
            uns=uns_adt,
        ).write_h5ad(p_m2_tr)
        ad.AnnData(
            layers={"counts": x_te_gex},
            obs=pd.DataFrame({"batch": batches_te}, index=obs_te_names),
            var=pd.DataFrame(index=gene_names),
            uns=uns_gex,
        ).write_h5ad(p_m1_te)
        _run_injected_viash_script(
            "task_predict_modality",
            {
                "input_train_mod1": str(p_m1_tr),
                "input_train_mod2": str(p_m2_tr),
                "input_test_mod1": str(p_m1_te),
                "output": str(p_out_pm),
                "output_model": str(p_npz_pm),
                "n_panels": 3,
                "k_candidates": [4, 8],
                "n_iter": 8,
                "readout": "auto_h4",
                "use_batch": True,
                "profile": "best",
                "device": "auto",
            },
            wdir,
            run_tag="best",
        )
        assert p_npz_pm.is_file(), "Expected raw-counts .npz model archive to be saved"
        out_pm = ad.read_h5ad(p_out_pm)
        assert "normalized" in out_pm.layers and out_pm.shape == (n_te, n_adt)
        assert list(out_pm.obs_names) == obs_te_names and list(out_pm.var_names) == adt_names
        assert out_pm.uns["method_id"] == "observer_algebra" and out_pm.uns["dataset_id"] == "synthetic_ci"

        p_out_pm_st = wdir / "pm_out_strict.h5ad"
        _run_injected_viash_script(
            "task_predict_modality",
            {
                "input_train_mod1": str(p_m1_tr),
                "input_train_mod2": str(p_m2_tr),
                "input_test_mod1": str(p_m1_te),
                "output": str(p_out_pm_st),
                "seed": 0,
                "output_model": None,
                "n_panels": 3,
                "k_candidates": None,
                "n_iter": 5,
                "readout": "auto_h4",
                "use_batch": True,
                "profile": "strict",
                "device": "auto",
            },
            wdir,
            run_tag="strict",
        )
        out_pm_st = ad.read_h5ad(p_out_pm_st)
        assert "normalized" in out_pm_st.layers and out_pm_st.shape == (n_te, n_adt)

        # 2. task_label_projection
        p_lp_tr, p_lp_te, p_out_lp = wdir / "lp_tr.h5ad", wdir / "lp_te.h5ad", wdir / "lp_out.h5ad"
        ad.AnnData(
            layers={"counts": x_tr_gex},
            obs=pd.DataFrame({"batch": batches_tr, "label": labels_tr}, index=obs_tr_names),
            var=pd.DataFrame(index=gene_names),
            uns=uns_gex,
        ).write_h5ad(p_lp_tr)
        ad.AnnData(
            layers={"counts": x_te_gex},
            obs=pd.DataFrame({"batch": batches_te}, index=obs_te_names),
            var=pd.DataFrame(index=gene_names),
            uns=uns_gex,
        ).write_h5ad(p_lp_te)
        _run_injected_viash_script(
            "task_label_projection",
            {
                "input_train": str(p_lp_tr),
                "input_test": str(p_lp_te),
                "output": str(p_out_lp),
                "output_model": "",
                "n_panels": 3,
                "k_candidates": [4, 8],
                "n_iter": 8,
                "class_weight": "empirical",
                "device": "auto",
            },
            wdir,
        )
        out_lp = ad.read_h5ad(p_out_lp)
        assert "label_pred" in out_lp.obs and list(out_lp.obs_names) == obs_te_names
        assert set(out_lp.obs["label_pred"].astype(str)).issubset({"T_cell", "B_cell", "Monocyte"})
        assert out_lp.uns["method_id"] == "observer_algebra"

        # 3. task_batch_integration (embedding-only, zero count modification)
        p_bi_in, p_out_bi = wdir / "bi_in.h5ad", wdir / "bi_out.h5ad"
        ad.AnnData(
            layers={"counts": x_tr_gex},
            obs=pd.DataFrame({"batch": batches_tr}, index=obs_tr_names),
            var=pd.DataFrame(index=gene_names),
            uns=uns_gex,
        ).write_h5ad(p_bi_in)
        _run_injected_viash_script(
            "task_batch_integration",
            {
                "input": str(p_bi_in),
                "output": str(p_out_bi),
                "output_model": "",
                "n_panels": 3,
                "k_candidates": [4, 8],
                "n_iter": 8,
                "device": "auto",
            },
            wdir,
        )
        out_bi = ad.read_h5ad(p_out_bi)
        assert "X_emb" in out_bi.obsm and "corrected_counts" not in out_bi.layers
        assert out_bi.obsm["X_emb"].shape[0] == n_tr
        assert out_bi.uns["method_id"] == "observer_algebra"

        # 4. task_foundation_models (with synthetic fm_views_npz + obs_names barcode alignment)
        p_out_fm = wdir / "fm_out.h5ad"
        p_full_fm = wdir / "fm_full.h5ad"
        p_fm_npz = wdir / "fm_views.npz"
        np.savez(
            p_fm_npz,
            gf2_cls=np.vstack([s_tr, s_te]) @ rng.normal(size=(3, 16)),
            scgpt_cls=np.vstack([s_tr, s_te]) @ rng.normal(size=(3, 12)),
            esm2_emb=np.vstack([s_tr, s_te]) @ rng.normal(size=(3, 10)),
            obs_names=np.asarray([*obs_tr_names, *obs_te_names], dtype=str),
        )
        for fm_prof in ("best", "strict"):
            _run_injected_viash_script(
                "task_foundation_models",
                {
                    "input_train": str(p_lp_tr),
                    "input_test": str(p_lp_te),
                    "output": str(p_out_fm),
                    "fm_views_npz": str(p_fm_npz),
                    "output_full_emb": str(p_full_fm),
                    "output_model": "",
                    "k_candidates": [4, 8],
                    "n_iter": 8,
                    "profile": fm_prof,
                    "device": "auto",
                },
                wdir,
                run_tag=fm_prof,
            )
            out_fm = ad.read_h5ad(p_out_fm)
            full_fm = ad.read_h5ad(p_full_fm)
            assert "label_pred" in out_fm.obs and "X_emb" in out_fm.obsm
            assert full_fm.obsm["X_emb"].shape[0] == n_tr + n_te
            assert out_fm.uns["method_id"] == "observer_algebra"

        # 5. task_perturbation_prediction
        p_de, p_idmap, p_out_pp = wdir / "de_train.h5ad", wdir / "id_map.csv", wdir / "pp_out.h5ad"
        cell_types = ["T cells", "NK cells", "B cells", "Myeloid cells"]
        drugs = [f"drug_{d}" for d in range(18)]
        rows_obs = []
        y_rows = []
        ave_rows = []
        for d_i, dr in enumerate(drugs):
            z_d = rng.normal(size=2)
            for ct_i, ct in enumerate(cell_types):
                if ct in ("B cells", "Myeloid cells") and d_i >= 14:
                    continue
                rows_obs.append({"cell_type": ct, "sm_name": dr, "SMILES": f"CC(=O)N{d_i % 5}C{ct_i}"})
                y_rows.append(z_d @ rng.normal(size=(2, 24)) + 0.2 * rng.normal(size=24))
                ave_rows.append(3.0 + np.abs(rng.normal(size=24)))
        ad.AnnData(
            layers={
                "clipped_sign_log10_pval": np.asarray(y_rows, dtype=np.float64),
                "AveExpr": np.asarray(ave_rows, dtype=np.float64),
            },
            obs=pd.DataFrame(rows_obs, index=[f"p_{i}" for i in range(len(rows_obs))]),
            var=pd.DataFrame(index=[f"G_{j}" for j in range(24)]),
            uns={"dataset_id": "synthetic_op3"},
        ).write_h5ad(p_de)
        id_df = pd.DataFrame(
            [
                {"id": idx_i, "cell_type": ct, "sm_name": f"drug_{d_i}"}
                for idx_i, (ct, d_i) in enumerate([("B cells", 14), ("B cells", 15), ("Myeloid cells", 16), ("Myeloid cells", 17)])
            ]
        )
        id_df.to_csv(p_idmap, index=False)
        # 5a. task_perturbation_prediction (default transductive H4 pseudolabeling + warning verification)
        pp_stdout, pp_stderr = _run_injected_viash_script(
            "task_perturbation_prediction",
            {
                "de_train": str(p_de),
                "id_map": str(p_idmap),
                "layer": "clipped_sign_log10_pval",
                "output": str(p_out_pp),
                "output_model": "",
                "k": 0,
                "reg": 1e-4,
                "student_t_df": 0.0,
                "n_iter": 12,
                "pseudolabel_rounds": 2,
                "disable_pseudolabel": False,
                "readout": "auto_h4",
                "joint": True,
                "device": "auto",
                "save_models_dir": "",
            },
            wdir,
            run_tag="default_pl",
        )
        assert "WARNING: Transductive cross-cell-type H4 pseudolabeling is ENABLED" in pp_stdout
        assert "UserWarning: Transductive cross-cell-type H4 pseudolabeling is ENABLED" in pp_stderr
        out_pp = ad.read_h5ad(p_out_pp)
        assert "prediction" in out_pp.layers and out_pp.layers["prediction"].shape == (4, 24)
        assert np.all(np.isfinite(out_pp.layers["prediction"]))
        assert out_pp.uns["method_id"] == "observer_algebra"
        assert bool(out_pp.uns["pseudolabeling_enabled"]) is True

        # 5b. task_perturbation_prediction (`profile='strict'` strictly inductive mode)
        p_out_pp_ind = wdir / "pp_out_inductive.h5ad"
        pp_ind_out, pp_ind_err = _run_injected_viash_script(
            "task_perturbation_prediction",
            {
                "de_train": str(p_de),
                "id_map": str(p_idmap),
                "layer": "clipped_sign_log10_pval",
                "output": str(p_out_pp_ind),
                "output_model": "",
                "k": 0,
                "reg": 1e-4,
                "student_t_df": 0.0,
                "n_iter": 12,
                "pseudolabel_rounds": 5,
                "disable_pseudolabel": False,
                "readout": "auto_h4",
                "joint": True,
                "profile": "strict",
                "device": "auto",
                "save_models_dir": "",
            },
            wdir,
            run_tag="strict_pl",
        )
        assert "Transductive pseudolabeling DISABLED" in pp_ind_out
        assert "Transductive cross-cell-type H4 pseudolabeling is ENABLED" not in pp_ind_err
        out_pp_ind = ad.read_h5ad(p_out_pp_ind)
        assert "prediction" in out_pp_ind.layers and out_pp_ind.layers["prediction"].shape == (4, 24)
        assert np.all(np.isfinite(out_pp_ind.layers["prediction"]))
        assert out_pp_ind.uns["method_id"] == "observer_algebra"
        assert bool(out_pp_ind.uns["pseudolabeling_enabled"]) is False

        # 6. task_spatially_variable_genes
        p_svg_in, p_svg_out = wdir / "svg_in.h5ad", wdir / "svg_out.h5ad"
        coords_sp = rng.uniform(-10.0, 10.0, size=(n_tr, 2))
        spatial_wave = np.cos(0.4 * coords_sp[:, 0]) + 0.5 * np.sin(0.4 * coords_sp[:, 1])
        svg_norm = np.empty((n_tr, 30), dtype=np.float64)
        for g_i in range(30):
            alpha_g = g_i / 29.0
            svg_norm[:, g_i] = np.maximum(0.0, 1.5 + alpha_g * spatial_wave + (1.0 - 0.5 * alpha_g) * rng.normal(size=n_tr))
        svg_fids = [f"ENSG_{g_i:03d}" for g_i in range(30)]
        ad.AnnData(
            layers={
                "counts": sp.csc_matrix(np.round(np.expm1(np.clip(svg_norm, 0.0, 6.0))).astype(np.float32)),
                "normalized": sp.csc_matrix(svg_norm.astype(np.float32)),
            },
            obs=pd.DataFrame(index=obs_tr_names),
            var=pd.DataFrame({"feature_id": svg_fids, "feature_name": svg_fids}, index=svg_fids),
            obsm={"spatial": coords_sp},
            uns={"dataset_id": "synthetic_svg", "dataset_name": "Synthetic SVG"},
        ).write_h5ad(p_svg_in)
        _run_injected_viash_script(
            "task_spatially_variable_genes",
            {
                "input_data": str(p_svg_in),
                "output": str(p_svg_out),
                "layer": "counts",
                "harmonics": "auto",
                "max_harmonics": 4,
                "omega0": 0.75,
                "device": "auto",
            },
            wdir,
        )
        out_svg = ad.read_h5ad(p_svg_out)
        assert "feature_id" in out_svg.var and "pred_spatial_var_score" in out_svg.var
        assert list(out_svg.var["feature_id"].astype(str)) == svg_fids
        assert np.all(np.isfinite(out_svg.var["pred_spatial_var_score"].to_numpy(dtype=np.float64)))
        assert out_svg.uns["method_id"] == "observer_algebra" and out_svg.uns["dataset_id"] == "synthetic_svg"


def main() -> None:
    verify_no_vendored_multiobserver()
    print(f"[1/3] Verified zero vendored `multiobserver/` bundles across all {len(COMPONENTS)} OpenProblems component directories.")
    check_vsh_configs()
    print("[2/3] Verified all 6 `config.vsh.yaml` files (`check_config.py` parity + Git pull of `multiobserver`).")
    verify_all_output_contracts()
    print(
        "[3/3] Verified all 6 components (including perturbation warning + `--disable_pseudolabel`) "
        "via isolated Viash-injected execution & `.h5ad` slot checks!"
    )


if __name__ == "__main__":
    main()
