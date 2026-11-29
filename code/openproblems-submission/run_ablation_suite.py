#!/usr/bin/env python3
"""Settings-only Invariance & Component Ablation Suite across all 6 OpenProblems.bio components.

Executes the exact staged `task_*/src/methods/observer_algebra/script.py` components using ONLY
their documented Viash CLI arguments (zero code changes, zero `project.toml` modifications),
recording official OpenProblems control-scaled scores, raw metrics, selected `(K, H)`, and
wall-clock runtimes incrementally to `results/openproblems_ablations.json`.

Ablation Suites:
  A. Panel-Partition Invariance (`--n_panels` in {2, 3, 4, 5, 6}) across `predict_modality`
     (4 splits), `label_projection` (3 atlases up to 330k cells), and `batch_integration` (13 scib metrics).
  B. Algebraic H4 Characteristic-Function Lifting vs. Linear EIV (`--readout linear` vs `auto_h4`
     and `--harmonics` orders {1, 2, 3, 6, auto}).
  C. Two-Level Laird-Ware Donor Shift (`groups=batch` vs `--no_batch`).
  D. Inductive vs. Transductive Pseudolabeling (`--disable_pseudolabel` / `--pseudolabel_rounds` 0..8),
     Student-t IRLS (`--student_t_df` 4, 8), `--no_joint`, and `--class_weight balanced` vs `empirical`.
  E. Closed-form EM Iteration Stability (`--n_iter` in {10, 25, 35, 60}).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

SUBMISSION_ROOT = Path(__file__).resolve().parent
PACKAGES_ROOT = SUBMISSION_ROOT.parent / "packages"
DEFAULT_PROBLEMS_ROOT = Path("/mnt/Data2/data/research/geomsteer/problems")

_RE_SELECTED_KH = re.compile(r"k_=(\d+).*?harmonics_=(\d+)")
_RE_SELECTED_K = re.compile(r"k_=(\d+)")
_RE_SELECTED_H_SVG = re.compile(r"H=(\d+)")
_RE_ROUND_K = re.compile(r"\[Round (\d+)/(\d+)\]\s+k_=(\{[^}]+\})")


def _parse_stdout_meta(stdout: str) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    m_kh = _RE_SELECTED_KH.search(stdout)
    if m_kh:
        meta["selected_k"] = int(m_kh.group(1))
        meta["selected_h"] = int(m_kh.group(2))
    else:
        m_k = _RE_SELECTED_K.search(stdout)
        if m_k:
            meta["selected_k"] = int(m_k.group(1))
    m_svg = _RE_SELECTED_H_SVG.search(stdout)
    if m_svg:
        meta["selected_h"] = int(m_svg.group(1))
    m_rk = _RE_ROUND_K.findall(stdout)
    if m_rk:
        last_rnd, tot_rnd, k_dict_str = m_rk[-1]
        meta["final_round"] = f"{last_rnd}/{tot_rnd}"
        meta["round_k_summary"] = k_dict_str
    return meta


def _run_cli(script: Path, cli_args: list[str], env: dict[str, str]) -> tuple[float, dict[str, Any]]:
    cmd = [sys.executable, str(script), *cli_args]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0 and "OutOfMemoryError" in proc.stderr and "--device" not in cli_args:
        print("  >> [VRAM contended] Retrying with documented CLI flag `--device cpu` (exact float64 parity)...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([*cmd, "--device", "cpu"], env=env, capture_output=True, text=True)
        elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Ablation run failed ({script.parent.parent.parent.name} {cli_args}, exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return elapsed, _parse_stdout_meta(proc.stdout)


def _eval_svg(ad_sol: ad.AnnData, ad_pred: ad.AnnData) -> dict[str, float]:
    df = pd.DataFrame(
        {
            "orig": ad_sol.var["orig_feature_name"].astype(str).to_numpy(),
            "true": ad_sol.var["true_spatial_var_score"].to_numpy(dtype=np.float64),
            "pred": ad_pred.var.loc[ad_sol.var_names, "pred_spatial_var_score"].to_numpy(dtype=np.float64),
        }
    )
    taus = [float(kendalltau(g["true"], g["pred"]).statistic) for _, g in df.groupby("orig", observed=True)]
    return {"correlation": float(np.mean(taus))}


def _build_crispri_inputs(problems_root: Path, out_dir: Path) -> tuple[Path, Path, np.ndarray, dict[str, float]]:
    """Construct the deterministic protein-complex-disjoint CRISPRi split & negative-control baseline."""
    vc_cache = problems_root / "virtual_cell/data/cache"
    vc_npz = np.load(vc_cache / "virtual_cell_views.npz")
    vc_meta = json.loads((vc_cache / "virtual_cell_meta.json").read_text(encoding="utf-8"))
    ctx_names = list(vc_meta["ctx_names"])
    pert_names = list(vc_meta["pert_names"])
    genes_vc = list(vc_meta["genes"])
    cgroups = np.asarray(vc_meta["complex_groups"], dtype=object)

    delta_all = vc_npz["delta_by_ctx"].astype(np.float64)
    gf_mean = vc_npz["gf_ctx_by_ctx"].astype(np.float64).mean(axis=0)
    esm_embs = vc_npz["esm_embs"].astype(np.float64)

    uniq_g = sorted(set(cgroups.tolist()))
    rng_vc = np.random.default_rng(0)
    perm_g = rng_vc.permutation(len(uniq_g))
    n_te_g = int(round(0.20 * len(uniq_g)))
    te_group_set = {uniq_g[int(i)] for i in perm_g[:n_te_g]}
    te_pert_mask = np.array([g in te_group_set for g in cgroups], dtype=bool)
    tr_pert_mask = ~te_pert_mask

    src_lines = {"hepg2", "k562"}
    tgt_lines = ["jurkat", "rpe1"]

    tr_rows_d, tr_obs_ct, tr_obs_pert, tr_gf, tr_esm = [], [], [], [], []
    te_rows_true, te_obs_ct, te_obs_pert = [], [], []
    for ci, cname in enumerate(ctx_names):
        for pi, pname in enumerate(pert_names):
            if cname in src_lines or bool(tr_pert_mask[pi]):
                tr_rows_d.append(delta_all[ci, pi])
                tr_obs_ct.append(cname)
                tr_obs_pert.append(pname)
                tr_gf.append(gf_mean[pi])
                tr_esm.append(esm_embs[pi])
            elif cname in tgt_lines and bool(te_pert_mask[pi]):
                te_rows_true.append(delta_all[ci, pi])
                te_obs_ct.append(cname)
                te_obs_pert.append(pname)

    crispri_tr_h5 = out_dir / "crispri_de_train.h5ad"
    ad.AnnData(
        layers={"delta": np.vstack(tr_rows_d)},
        obs=pd.DataFrame(
            {"cell_type": tr_obs_ct, "sm_name": tr_obs_pert},
            index=[f"tr_{i}" for i in range(len(tr_obs_ct))],
        ),
        var=pd.DataFrame(index=genes_vc),
        obsm={"X_geneformer_v2": np.vstack(tr_gf), "X_esm2_35m": np.vstack(tr_esm)},
        uns={"dataset_id": "arcinstitute/PIE_replogle_nadig_essential"},
    ).write_h5ad(crispri_tr_h5)

    crispri_id_csv = out_dir / "crispri_id_map.csv"
    pd.DataFrame(
        {"cell_type": te_obs_ct, "sm_name": te_obs_pert},
        index=pd.Index(range(len(te_obs_ct)), name="id"),
    ).to_csv(crispri_id_csv)

    y_te_vc = np.vstack(te_rows_true)
    tr_pi = np.flatnonzero(tr_pert_mask)
    mu_tgt = {cname: delta_all[ctx_names.index(cname), tr_pi].mean(axis=0) for cname in tgt_lines}
    pred_neg_ctrl = np.vstack([mu_tgt[c] for c in te_obs_ct])

    from official_eval import eval_perturbation_prediction_metrics

    raw_neg = eval_perturbation_prediction_metrics(y_te_vc, pred_neg_ctrl)
    return crispri_tr_h5, crispri_id_csv, y_te_vc, raw_neg


def _scale_crispri(rm: dict[str, float], raw_neg: dict[str, float]) -> tuple[dict[str, float], float]:
    out_s: dict[str, float] = {}
    for mk, val in rm.items():
        neg_v = float(raw_neg[mk])
        pos_v = 0.0 if ("rmse" in mk or "mae" in mk) else 1.0
        denom = pos_v - neg_v
        out_s[mk] = round((float(val) - neg_v) / denom, 4) if abs(denom) > 1e-12 else 0.0
    return out_s, round(float(np.mean(list(out_s.values()))), 4)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run settings-only OpenProblems invariance & ablation suite.")
    parser.add_argument("--problems-root", type=Path, default=DEFAULT_PROBLEMS_ROOT)
    parser.add_argument(
        "--official-json",
        type=Path,
        default=SUBMISSION_ROOT / "results" / "openproblems_official_results.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=SUBMISSION_ROOT / "results" / "openproblems_ablations.json",
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["A_panels", "B_harmonics", "C_batch", "D_perturbation_and_priors", "E_iterations"],
    )
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    official_dir = args.problems_root / "_openproblems_official"
    sys.path.insert(0, str(official_dir))
    sys.path.insert(0, str(official_dir / "scib"))
    from official_eval import (
        OfficialLeaderboard,
        eval_batch_integration_metrics,
        eval_label_projection_metrics,
        eval_perturbation_prediction_metrics,
        eval_predict_modality_metrics,
    )

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("OPENBLAS_NUM_THREADS", "8")
    env.setdefault("MKL_NUM_THREADS", "8")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    py_paths = [str(PACKAGES_ROOT / "multiobserver"), str(PACKAGES_ROOT / "observer-lab")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(py_paths)

    base_res: dict[str, Any] = {}
    if args.official_json.is_file():
        base_res = json.loads(args.official_json.read_text(encoding="utf-8")).get("benchmarks", {})

    store: dict[str, Any] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "description": "Settings-only CLI ablation & panel-invariance study (zero code or project.toml changes)",
        "runs": {},
    }
    if args.resume and args.out.is_file():
        try:
            prev = json.loads(args.out.read_text(encoding="utf-8"))
            if isinstance(prev.get("runs"), dict):
                store["runs"] = prev["runs"]
        except Exception:
            pass

    def _flush() -> None:
        store["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(store, indent=2) + "\n", encoding="utf-8")

    def _from_base(bkey: str, suite: str, setting_label: str, cli_flags: list[str]) -> dict[str, Any] | None:
        if bkey not in base_res:
            return None
        b = base_res[bkey]
        return {
            "suite": suite,
            "benchmark_key": bkey,
            "dataset_id": b["dataset_id"],
            "setting": setting_label,
            "cli_flags": cli_flags,
            "is_default": True,
            "our_rank": b["our_rank"],
            "total_methods": b["total_methods"],
            "mean_score": b["our_mean_score"],
            "raw_metrics": b["raw_metrics"],
            "runtime_sec": b["runtime_sec"],
            "meta": {"source": "official_default_run"},
        }

    pm_script = SUBMISSION_ROOT / "task_predict_modality/src/methods/observer_algebra/script.py"
    lp_script = SUBMISSION_ROOT / "task_label_projection/src/methods/observer_algebra/script.py"
    bi_script = SUBMISSION_ROOT / "task_batch_integration/src/methods/observer_algebra/script.py"
    pp_script = SUBMISSION_ROOT / "task_perturbation_prediction/src/methods/observer_algebra/script.py"
    svg_script = SUBMISSION_ROOT / "task_spatially_variable_genes/src/methods/observer_algebra/script.py"

    pm_cite_dir = args.problems_root / "predict_modality/data/external/official/bmmc_cite_prepared"
    pm_mm_dir = args.problems_root / "predict_modality/data/external/official/bmmc_multiome_prepared"
    pm_splits = [
        ("predict_modality_normal", "openproblems_neurips2021/bmmc_cite/normal", pm_cite_dir / "train_gex.h5ad", pm_cite_dir / "train_adt.h5ad", pm_cite_dir / "test_gex.h5ad", pm_cite_dir / "test_adt.h5ad"),
        ("predict_modality_swap", "openproblems_neurips2021/bmmc_cite/swap", pm_cite_dir / "train_adt.h5ad", pm_cite_dir / "train_gex.h5ad", pm_cite_dir / "test_adt.h5ad", pm_cite_dir / "test_gex.h5ad"),
        ("predict_modality_multiome_normal", "openproblems_neurips2021/bmmc_multiome/normal", pm_mm_dir / "normal_train_gex.h5ad", pm_mm_dir / "normal_train_atac.h5ad", pm_mm_dir / "normal_test_gex.h5ad", pm_mm_dir / "normal_test_atac.h5ad"),
        ("predict_modality_multiome_swap", "openproblems_neurips2021/bmmc_multiome/swap", pm_mm_dir / "swap_train_atac.h5ad", pm_mm_dir / "swap_train_gex.h5ad", pm_mm_dir / "swap_test_atac.h5ad", pm_mm_dir / "swap_test_gex.h5ad"),
    ]

    lp_splits = [
        ("label_projection", "cellxgene_census/dkd", args.problems_root / "sc_foundation_consensus/data/external/official/dkd_label_projection"),
        ("label_projection_gtex", "cellxgene_census/gtex_v9", args.problems_root / "sc_foundation_consensus/data/external/official/gtex_v9_label_projection"),
        ("label_projection_ica", "cellxgene_census/immune_cell_atlas", args.problems_root / "sc_foundation_consensus/data/external/official/immune_cell_atlas_label_projection"),
    ]

    svg_splits = [
        ("spatially_variable_genes_breast_cancer", "tenx_visium/visium/human_breast_cancer_1", args.problems_root / "spatially_variable_genes/data/external/official/human_breast_cancer_1_prepared"),
        ("spatially_variable_genes_mouse_brain", "tenx_visium/visium/mouse_brain_coronal", args.problems_root / "spatially_variable_genes/data/external/official/mouse_brain_coronal_prepared"),
    ]

    with tempfile.TemporaryDirectory(prefix="op_ablations_") as td:
        tmp = Path(td)

        def _run_pm(run_id: str, suite: str, bkey: str, ds_id: str, tr1: Path, tr2: Path, te1: Path, sol_p: Path, setting: str, extra_flags: list[str], is_def: bool = False) -> None:
            if run_id in store["runs"]:
                return
            if is_def:
                cached = _from_base(bkey, suite, setting, extra_flags)
                if cached is not None:
                    store["runs"][run_id] = cached
                    _flush()
                    return
            print(f"\n[Ablation {run_id}] {ds_id} | {setting} ({extra_flags})", flush=True)
            out_h5 = tmp / f"{run_id}.h5ad"
            elapsed, meta = _run_cli(
                pm_script,
                ["--input_train_mod1", str(tr1), "--input_train_mod2", str(tr2), "--input_test_mod1", str(te1), "--output", str(out_h5), *extra_flags],
                env,
            )
            ad_sol = ad.read_h5ad(sol_p)
            ad_pred = ad.read_h5ad(out_h5)
            out_h5.unlink(missing_ok=True)
            raw_m = eval_predict_modality_metrics(ad_sol.layers["normalized"], ad_pred.layers["normalized"])
            ranked = OfficialLeaderboard("predict_modality").rank_entry(ds_id, "observer_algebra", "Observer Algebra", raw_m)
            rec = {
                "suite": suite,
                "benchmark_key": bkey,
                "dataset_id": ds_id,
                "setting": setting,
                "cli_flags": extra_flags,
                "is_default": is_def,
                "our_rank": ranked["our_rank"],
                "total_methods": ranked["total_methods"],
                "mean_score": ranked["our_entry"]["mean_score"],
                "raw_metrics": {k: round(float(v), 6) for k, v in raw_m.items()},
                "runtime_sec": elapsed,
                "meta": meta,
            }
            store["runs"][run_id] = rec
            _flush()
            print(f"  => #{rec['our_rank']}/{rec['total_methods']} | score={rec['mean_score']:.4f} | meta={meta} | {elapsed}s", flush=True)

        def _run_lp(run_id: str, suite: str, bkey: str, ds_id: str, lp_dir: Path, setting: str, extra_flags: list[str], is_def: bool = False) -> None:
            if run_id in store["runs"]:
                return
            if is_def:
                cached = _from_base(bkey, suite, setting, extra_flags)
                if cached is not None:
                    store["runs"][run_id] = cached
                    _flush()
                    return
            print(f"\n[Ablation {run_id}] {ds_id} | {setting} ({extra_flags})", flush=True)
            out_h5 = tmp / f"{run_id}.h5ad"
            elapsed, meta = _run_cli(
                lp_script,
                ["--input_train", str(lp_dir / "train.h5ad"), "--input_test", str(lp_dir / "test.h5ad"), "--output", str(out_h5), *extra_flags],
                env,
            )
            ad_sol = ad.read_h5ad(lp_dir / "solution.h5ad")
            ad_pred = ad.read_h5ad(out_h5)
            out_h5.unlink(missing_ok=True)
            raw_m = eval_label_projection_metrics(ad_sol.obs["label"], ad_pred.obs["label_pred"])
            ranked = OfficialLeaderboard("label_projection").rank_entry(ds_id, "observer_algebra", "Observer Algebra", raw_m)
            rec = {
                "suite": suite,
                "benchmark_key": bkey,
                "dataset_id": ds_id,
                "setting": setting,
                "cli_flags": extra_flags,
                "is_default": is_def,
                "our_rank": ranked["our_rank"],
                "total_methods": ranked["total_methods"],
                "mean_score": ranked["our_entry"]["mean_score"],
                "raw_metrics": {k: round(float(v), 6) for k, v in raw_m.items()},
                "runtime_sec": elapsed,
                "meta": meta,
            }
            store["runs"][run_id] = rec
            _flush()
            print(f"  => #{rec['our_rank']}/{rec['total_methods']} | score={rec['mean_score']:.4f} | Acc={raw_m['accuracy']:.4f} | MacroF1={raw_m['f1_macro']:.4f} | meta={meta} | {elapsed}s", flush=True)

        # ------------------------------------------------------------------
        # SUITE A: Observer Panel-Partition Invariance (--n_panels in {2..6})
        # ------------------------------------------------------------------
        if "A_panels" in args.suites:
            for bkey, ds_id, tr1, tr2, te1, sol_p in pm_splits:
                for m_pan in (2, 3, 4, 5, 6):
                    _run_pm(
                        f"A_panels__{bkey}__M{m_pan}",
                        "A_panels",
                        bkey,
                        ds_id,
                        tr1,
                        tr2,
                        te1,
                        sol_p,
                        f"n_panels={m_pan}",
                        ["--n_panels", str(m_pan)],
                        is_def=(m_pan == 3),
                    )

            for bkey, ds_id, lp_dir in lp_splits:
                for m_pan in (2, 3, 4, 5, 6):
                    _run_lp(
                        f"A_panels__{bkey}__M{m_pan}",
                        "A_panels",
                        bkey,
                        ds_id,
                        lp_dir,
                        f"n_panels={m_pan}",
                        ["--n_panels", str(m_pan)],
                        is_def=(m_pan == 3),
                    )

            # Batch integration on DKD across M in {2, 3, 4, 5, 6}
            bi_dir = args.problems_root / "batch_integration/data/external/official/dkd"
            ad_sol_bi = ad.read_h5ad(bi_dir / "solution.h5ad")
            raw_bi_in = tmp / "dkd_raw_counts_unlabeled.h5ad"
            uns_bi_in = {"dataset_id": str(ad_sol_bi.uns.get("dataset_id", "cellxgene_census/dkd")), "normalization_id": "counts"}
            if "dataset_organism" in ad_sol_bi.uns:
                uns_bi_in["dataset_organism"] = ad_sol_bi.uns["dataset_organism"]
            ad.AnnData(
                layers={"counts": ad_sol_bi.layers["counts"]},
                obs=ad_sol_bi.obs[["batch"]].copy(),
                var=ad_sol_bi.var[[]].copy(),
                uns=uns_bi_in,
            ).write_h5ad(raw_bi_in)

            for m_pan in (2, 3, 4, 5, 6):
                run_id = f"A_panels__batch_integration__M{m_pan}"
                if run_id in store["runs"]:
                    continue
                if m_pan == 3:
                    cached_bi = _from_base("batch_integration", "A_panels", "n_panels=3", ["--n_panels", "3"])
                    if cached_bi is not None:
                        store["runs"][run_id] = cached_bi
                        _flush()
                        continue
                print(f"\n[Ablation {run_id}] cellxgene_census/dkd (batch_integration) | n_panels={m_pan}", flush=True)
                out_bi = tmp / f"{run_id}.h5ad"
                elapsed, meta = _run_cli(bi_script, ["--input", str(raw_bi_in), "--output", str(out_bi), "--n_panels", str(m_pan)], env)
                ad_int = ad.read_h5ad(out_bi)
                out_bi.unlink(missing_ok=True)
                raw_m = eval_batch_integration_metrics(ad_sol_bi, X_emb=ad_int.obsm["X_emb"], corrected_counts=None)
                ranked = OfficialLeaderboard("batch_integration").rank_entry("cellxgene_census/dkd", "observer_algebra", "Observer Algebra", raw_m)
                clean_raw = {k: (round(float(v), 6) if isinstance(v, (int, float, np.floating)) else v) for k, v in raw_m.items()}
                rec = {
                    "suite": "A_panels",
                    "benchmark_key": "batch_integration",
                    "dataset_id": "cellxgene_census/dkd",
                    "setting": f"n_panels={m_pan}",
                    "cli_flags": ["--n_panels", str(m_pan)],
                    "is_default": (m_pan == 3),
                    "our_rank": ranked["our_rank"],
                    "total_methods": ranked["total_methods"],
                    "mean_score": ranked["our_entry"]["mean_score"],
                    "raw_metrics": clean_raw,
                    "runtime_sec": elapsed,
                    "meta": meta,
                }
                store["runs"][run_id] = rec
                _flush()
                print(f"  => #{rec['our_rank']}/{rec['total_methods']} | score={rec['mean_score']:.4f} | meta={meta} | {elapsed}s", flush=True)

        # ------------------------------------------------------------------
        # SUITE B: Algebraic H4 Lifting vs. Linear EIV / Fixed Spatial H
        # ------------------------------------------------------------------
        if "B_harmonics" in args.suites:
            for bkey, ds_id, tr1, tr2, te1, sol_p in pm_splits:
                _run_pm(f"B_harmonics__{bkey}__auto_h4", "B_harmonics", bkey, ds_id, tr1, tr2, te1, sol_p, "readout=auto_h4", ["--readout", "auto_h4"], is_def=True)
                _run_pm(f"B_harmonics__{bkey}__linear", "B_harmonics", bkey, ds_id, tr1, tr2, te1, sol_p, "readout=linear", ["--readout", "linear"], is_def=False)

            for bkey, ds_id, svg_dir in svg_splits:
                ad_sol_svg = ad.read_h5ad(svg_dir / "solution.h5ad")
                for h_val in ("1", "2", "3", "6", "auto"):
                    run_id = f"B_harmonics__{bkey}__H_{h_val}"
                    if run_id in store["runs"]:
                        continue
                    if h_val == "auto":
                        cached_svg = _from_base(bkey, "B_harmonics", "harmonics=auto", ["--harmonics", "auto"])
                        if cached_svg is not None:
                            store["runs"][run_id] = cached_svg
                            _flush()
                            continue
                    print(f"\n[Ablation {run_id}] {ds_id} | harmonics={h_val}", flush=True)
                    out_svg = tmp / f"{run_id}.h5ad"
                    elapsed, meta = _run_cli(svg_script, ["--input_data", str(svg_dir / "dataset.h5ad"), "--output", str(out_svg), "--harmonics", h_val], env)
                    ad_pred_svg = ad.read_h5ad(out_svg)
                    out_svg.unlink(missing_ok=True)
                    raw_m = _eval_svg(ad_sol_svg, ad_pred_svg)
                    ranked = OfficialLeaderboard("spatially_variable_genes").rank_entry(ds_id, "observer_algebra", "Observer Algebra", raw_m)
                    rec = {
                        "suite": "B_harmonics",
                        "benchmark_key": bkey,
                        "dataset_id": ds_id,
                        "setting": f"harmonics={h_val}",
                        "cli_flags": ["--harmonics", h_val],
                        "is_default": (h_val == "auto"),
                        "our_rank": ranked["our_rank"],
                        "total_methods": ranked["total_methods"],
                        "mean_score": ranked["our_entry"]["mean_score"],
                        "raw_metrics": {k: round(float(v), 6) for k, v in raw_m.items()},
                        "runtime_sec": elapsed,
                        "meta": meta,
                    }
                    store["runs"][run_id] = rec
                    _flush()
                    print(f"  => #{rec['our_rank']}/{rec['total_methods']} | score={rec['mean_score']:.4f} | tau={raw_m['correlation']:.4f} | {elapsed}s", flush=True)

        # ------------------------------------------------------------------
        # SUITE C: Two-Level Laird-Ware Donor Random Effects (--no_batch)
        # ------------------------------------------------------------------
        if "C_batch" in args.suites:
            for bkey, ds_id, tr1, tr2, te1, sol_p in pm_splits:
                _run_pm(f"C_batch__{bkey}__with_batch", "C_batch", bkey, ds_id, tr1, tr2, te1, sol_p, "use_batch=True", [], is_def=True)
                _run_pm(f"C_batch__{bkey}__no_batch", "C_batch", bkey, ds_id, tr1, tr2, te1, sol_p, "use_batch=False", ["--no_batch"], is_def=False)

        # ------------------------------------------------------------------
        # SUITE D: Inductive vs. Transductive, Student-t, Joint & Class Priors
        # ------------------------------------------------------------------
        if "D_perturbation_and_priors" in args.suites:
            # 1) OP3 Drug Perturbation
            op3_dir = args.problems_root / "drug_perturbation/data/external/official/neurips-2023-data"
            ad_te_op3 = ad.read_h5ad(op3_dir / "de_test.h5ad")
            te_cols: dict[str, Any] = {
                "sm_name": ad_te_op3.obs["sm_name"].astype(str).to_numpy(),
                "cell_type": ad_te_op3.obs["cell_type"].astype(str).to_numpy(),
            }
            if "SMILES" in ad_te_op3.obs.columns:
                te_cols["SMILES"] = ad_te_op3.obs["SMILES"].astype(str).to_numpy()
            op3_id_csv = tmp / "op3_id_map.csv"
            pd.DataFrame(te_cols, index=pd.Index(range(ad_te_op3.n_obs), name="id")).to_csv(op3_id_csv)
            lb_op3 = OfficialLeaderboard("perturbation_prediction")
            op3_ds_id = next(iter(lb_op3.datasets.keys()))

            op3_configs: list[tuple[str, str, list[str], bool]] = [
                ("inductive_R0", "pseudolabel_rounds=0 (--disable_pseudolabel)", ["--disable_pseudolabel"], False),
                ("pl_R1", "pseudolabel_rounds=1", ["--pseudolabel_rounds", "1"], False),
                ("pl_R3", "pseudolabel_rounds=3", ["--pseudolabel_rounds", "3"], False),
                ("default_R5", "pseudolabel_rounds=5 (default)", ["--pseudolabel_rounds", "5"], True),
                ("pl_R8", "pseudolabel_rounds=8", ["--pseudolabel_rounds", "8"], False),
                ("readout_linear", "readout=linear (H=0)", ["--readout", "linear"], False),
                ("no_joint", "joint=False (--no_joint)", ["--no_joint"], False),
                ("student_t_4", "student_t_df=4.0", ["--student_t_df", "4.0"], False),
                ("student_t_8", "student_t_df=8.0", ["--student_t_df", "8.0"], False),
            ]
            for tag, label, flags, is_def in op3_configs:
                run_id = f"D_pert__op3__{tag}"
                if run_id in store["runs"]:
                    continue
                if is_def:
                    cached_op3 = _from_base("perturbation_prediction", "D_perturbation_and_priors", label, flags)
                    if cached_op3 is not None:
                        store["runs"][run_id] = cached_op3
                        _flush()
                        continue
                print(f"\n[Ablation {run_id}] OP3 Drug Perturbation | {label}", flush=True)
                out_op3 = tmp / f"{run_id}.h5ad"
                elapsed, meta = _run_cli(
                    pp_script,
                    ["--de_train", str(op3_dir / "de_train.h5ad"), "--id_map", str(op3_id_csv), "--layer", "clipped_sign_log10_pval", "--output", str(out_op3), *flags],
                    env,
                )
                ad_p = ad.read_h5ad(out_op3)
                out_op3.unlink(missing_ok=True)
                raw_m = eval_perturbation_prediction_metrics(ad_te_op3.layers["clipped_sign_log10_pval"], ad_p.layers["prediction"])
                ranked = lb_op3.rank_entry(op3_ds_id, "observer_algebra", "Observer Algebra", raw_m)
                rec = {
                    "suite": "D_perturbation_and_priors",
                    "benchmark_key": "perturbation_prediction",
                    "dataset_id": op3_ds_id,
                    "setting": label,
                    "cli_flags": flags,
                    "is_default": is_def,
                    "our_rank": ranked["our_rank"],
                    "total_methods": ranked["total_methods"],
                    "mean_score": ranked["our_entry"]["mean_score"],
                    "raw_metrics": {k: round(float(v), 6) for k, v in raw_m.items()},
                    "runtime_sec": elapsed,
                    "meta": meta,
                }
                store["runs"][run_id] = rec
                _flush()
                print(f"  => #{rec['our_rank']}/{rec['total_methods']} | score={rec['mean_score']:.4f} | MRRMSE={raw_m['mean_rowwise_rmse']:.4f} | {elapsed}s", flush=True)

            # 2) CRISPRi Perturbation (Replogle-Nadig Essential)
            crispri_tr_h5, crispri_id_csv, y_te_vc, raw_neg_vc = _build_crispri_inputs(args.problems_root, tmp)
            for tag, label, flags, is_def in op3_configs:
                run_id = f"D_pert__crispri__{tag}"
                if run_id in store["runs"]:
                    continue
                if is_def:
                    cached_vc = _from_base("perturbation_prediction_crispri", "D_perturbation_and_priors", label, flags)
                    if cached_vc is not None:
                        store["runs"][run_id] = cached_vc
                        _flush()
                        continue
                print(f"\n[Ablation {run_id}] CRISPRi Replogle-Nadig | {label}", flush=True)
                out_vc = tmp / f"{run_id}.h5ad"
                elapsed, meta = _run_cli(
                    pp_script,
                    ["--de_train", str(crispri_tr_h5), "--id_map", str(crispri_id_csv), "--layer", "delta", "--output", str(out_vc), *flags],
                    env,
                )
                ad_p_vc = ad.read_h5ad(out_vc)
                out_vc.unlink(missing_ok=True)
                raw_m_vc = eval_perturbation_prediction_metrics(y_te_vc, ad_p_vc.layers["prediction"])
                _, sc_mean_vc = _scale_crispri(raw_m_vc, raw_neg_vc)
                crispri_PeerScores = [0.0132, -0.0374, -0.1497, -0.2961]
                vc_rank = 1 + sum(1 for ps in crispri_PeerScores if ps > sc_mean_vc)
                rec = {
                    "suite": "D_perturbation_and_priors",
                    "benchmark_key": "perturbation_prediction_crispri",
                    "dataset_id": "arcinstitute/PIE_replogle_nadig_essential",
                    "setting": label,
                    "cli_flags": flags,
                    "is_default": is_def,
                    "our_rank": vc_rank,
                    "total_methods": 5,
                    "mean_score": sc_mean_vc,
                    "raw_metrics": {k: round(float(v), 6) for k, v in raw_m_vc.items()},
                    "runtime_sec": elapsed,
                    "meta": meta,
                }
                store["runs"][run_id] = rec
                _flush()
                print(f"  => CRISPRi score={sc_mean_vc:.4f} | MRRMSE={raw_m_vc['mean_rowwise_rmse']:.4f} | Pearson={raw_m_vc['mean_rowwise_pearson']:.4f} | {elapsed}s", flush=True)

            # 3) Class prior weighting (--class_weight balanced vs empirical) across all 3 label_projection atlases
            for bkey, ds_id, lp_dir in lp_splits:
                _run_lp(f"D_priors__{bkey}__empirical", "D_perturbation_and_priors", bkey, ds_id, lp_dir, "class_weight=empirical", ["--class_weight", "empirical"], is_def=True)
                _run_lp(f"D_priors__{bkey}__balanced", "D_perturbation_and_priors", bkey, ds_id, lp_dir, "class_weight=balanced", ["--class_weight", "balanced"], is_def=False)

        # ------------------------------------------------------------------
        # SUITE E: Closed-Form EM Iteration Convergence (--n_iter in {10, 25, 35, 60})
        # ------------------------------------------------------------------
        if "E_iterations" in args.suites:
            bkey_pm, ds_pm, tr1_pm, tr2_pm, te1_pm, sol_pm = pm_splits[0]
            for n_it in (10, 25, 45, 60):
                _run_pm(
                    f"E_iter__cite_normal__iter{n_it}",
                    "E_iterations",
                    bkey_pm,
                    ds_pm,
                    tr1_pm,
                    tr2_pm,
                    te1_pm,
                    sol_pm,
                    f"n_iter={n_it}",
                    ["--n_iter", str(n_it)],
                    is_def=(n_it == 25),
                )
            bkey_lp, ds_lp, dir_lp = lp_splits[0]
            for n_it in (10, 20, 35, 60):
                _run_lp(
                    f"E_iter__dkd_lp__iter{n_it}",
                    "E_iterations",
                    bkey_lp,
                    ds_lp,
                    dir_lp,
                    f"n_iter={n_it}",
                    ["--n_iter", str(n_it)],
                    is_def=(n_it == 35),
                )

    print(f"\nCompleted {len(store['runs'])} ablation evaluations -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
