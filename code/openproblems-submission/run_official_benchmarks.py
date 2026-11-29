#!/usr/bin/env python3
"""Run and score all 6 OpenProblems.bio Viash method components (13 official benchmarks).

Executes each `task_*/src/methods/observer_algebra/script.py` directly via subprocess using
exact OpenProblems CLI contracts, validates each output `.h5ad` against OpenProblems' API
schemas, and computes exact official metrics + control-baseline scaled leaderboard ranks.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import kendalltau

SUBMISSION_ROOT = Path(__file__).resolve().parent
PACKAGES_ROOT = SUBMISSION_ROOT.parent / "packages"
DEFAULT_PROBLEMS_ROOT = Path("/mnt/Data2/data/research/geomsteer/problems")


def _run_component(script: Path, args: list[str], env: dict[str, str]) -> float:
    cmd = [sys.executable, str(script), *args]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.stdout.strip():
        for line in proc.stdout.strip().splitlines():
            print(f"    {line}", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Component {script} failed (exit={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return round(elapsed, 2)


def _compact_leaderboard(ranked: dict[str, Any], top_n: int = 8) -> dict[str, Any]:
    lb = ranked["leaderboard"]
    ours = ranked["our_entry"]
    selected = list(lb[:top_n])
    if not any(r["method_id"] == ours["method_id"] for r in selected):
        selected.append(ours)
    return {
        "task": ranked["task"],
        "dataset_id": ranked["dataset_id"],
        "our_rank": ranked["our_rank"],
        "total_methods": ranked["total_methods"],
        "our_mean_score": ours["mean_score"],
        "raw_metrics": ours["metric_values"],
        "scaled_scores": ours["scaled_scores"],
        "top_and_ours": [
            {
                "rank": r["rank"],
                "method_id": r["method_id"],
                "method_name": r["method_name"],
                "mean_score": r["mean_score"],
                "is_ours": bool(r.get("is_ours", False)),
            }
            for r in selected
        ],
    }


def _check_schema_predict_modality(pred_path: Path, expected_obs: int, expected_vars: int) -> dict[str, Any]:
    a = ad.read_h5ad(pred_path)
    assert "normalized" in a.layers, "Missing required layer 'normalized'"
    assert a.shape == (expected_obs, expected_vars), f"Shape mismatch: {a.shape} vs {(expected_obs, expected_vars)}"
    assert "dataset_id" in a.uns and "method_id" in a.uns, "Missing required uns keys"
    mat = a.layers["normalized"]
    arr = mat.toarray() if sp.issparse(mat) else np.asarray(mat)
    assert np.isfinite(arr).all(), "Non-finite values in prediction"
    return {"schema_valid": True, "shape": list(a.shape), "layer": "normalized", "uns_keys": sorted(a.uns.keys())}


def _check_schema_perturbation(pred_path: Path, expected_obs: int, expected_vars: int) -> dict[str, Any]:
    a = ad.read_h5ad(pred_path)
    assert "prediction" in a.layers, "Missing required layer 'prediction'"
    assert a.shape == (expected_obs, expected_vars), f"Shape mismatch: {a.shape} vs {(expected_obs, expected_vars)}"
    assert "dataset_id" in a.uns and "method_id" in a.uns, "Missing required uns keys"
    arr = np.asarray(a.layers["prediction"])
    assert np.isfinite(arr).all(), "Non-finite values in perturbation prediction"
    return {"schema_valid": True, "shape": list(a.shape), "layer": "prediction", "uns_keys": sorted(a.uns.keys())}


def _check_schema_label_projection(pred_path: Path, expected_obs: int) -> dict[str, Any]:
    a = ad.read_h5ad(pred_path)
    assert "label_pred" in a.obs.columns, "Missing required obs['label_pred']"
    assert a.n_obs == expected_obs, f"n_obs mismatch: {a.n_obs} vs {expected_obs}"
    for key in ("dataset_id", "normalization_id", "method_id"):
        assert key in a.uns, f"Missing required uns[{key!r}]"
    assert not a.obs["label_pred"].isna().any(), "NaN values in label_pred"
    return {
        "schema_valid": True,
        "n_obs": int(a.n_obs),
        "n_classes_pred": int(a.obs["label_pred"].nunique()),
        "uns_keys": sorted(a.uns.keys()),
    }


def _check_schema_batch_integration(int_path: Path, expected_obs: int) -> dict[str, Any]:
    a = ad.read_h5ad(int_path)
    assert "X_emb" in a.obsm, "Missing required obsm['X_emb']"
    assert a.obsm["X_emb"].shape[0] == expected_obs, f"n_obs mismatch: {a.obsm['X_emb'].shape[0]} vs {expected_obs}"
    for key in ("dataset_id", "normalization_id", "method_id"):
        assert key in a.uns, f"Missing required uns[{key!r}]"
    assert np.isfinite(a.obsm["X_emb"]).all(), "Non-finite values in X_emb"
    has_cc = "corrected_counts" in a.layers
    if has_cc:
        cc = a.layers["corrected_counts"]
        cc_arr = cc.data if sp.issparse(cc) else np.asarray(cc)
        assert np.isfinite(cc_arr).all(), "Non-finite values in layers['corrected_counts']"
    return {
        "schema_valid": True,
        "x_emb_shape": list(a.obsm["X_emb"].shape),
        "has_corrected_counts": has_cc,
        "method_type": "embedding+feature" if has_cc else "embedding",
        "uns_keys": sorted(a.uns.keys()),
    }


def _check_schema_spatially_variable_genes(pred_path: Path, expected_vars: int) -> dict[str, Any]:
    a = ad.read_h5ad(pred_path)
    assert a.n_vars == expected_vars, f"n_vars mismatch: {a.n_vars} vs {expected_vars}"
    for col in ("feature_id", "pred_spatial_var_score"):
        assert col in a.var.columns, f"Missing required var[{col!r}]"
    for key in ("dataset_id", "method_id"):
        assert key in a.uns, f"Missing required uns[{key!r}]"
    scores = a.var["pred_spatial_var_score"].to_numpy(dtype=np.float64)
    assert np.isfinite(scores).all(), "Non-finite values in pred_spatial_var_score"
    return {
        "schema_valid": True,
        "n_vars": int(a.n_vars),
        "var_columns": sorted(a.var.columns.tolist()),
        "uns_keys": sorted(a.uns.keys()),
    }


def _eval_spatially_variable_genes_metrics(ad_sol: ad.AnnData, ad_pred: ad.AnnData) -> dict[str, float]:
    """Exact OpenProblems `task_spatially_variable_genes/src/metrics/correlation/script.py` Kendall tau."""
    df = pd.DataFrame(
        {
            "orig": ad_sol.var["orig_feature_name"].astype(str).to_numpy(),
            "true": ad_sol.var["true_spatial_var_score"].to_numpy(dtype=np.float64),
            "pred": ad_pred.var.loc[ad_sol.var_names, "pred_spatial_var_score"].to_numpy(dtype=np.float64),
        }
    )
    taus = [float(kendalltau(g["true"], g["pred"]).statistic) for _, g in df.groupby("orig", observed=True)]
    return {"correlation": float(np.mean(taus))}


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute and officially score all 6 OpenProblems.bio Viash components.")
    parser.add_argument("--problems-root", type=Path, default=DEFAULT_PROBLEMS_ROOT)
    parser.add_argument(
        "--profile",
        choices=["best", "strict"],
        default="best",
        help="Sensor-physics profile ('best' = project.toml; 'strict' = universal zero-peeking & strictly inductive project.strict.toml)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "predict_modality_normal",
            "predict_modality_swap",
            "predict_modality_multiome_normal",
            "predict_modality_multiome_swap",
            "perturbation_prediction",
            "perturbation_prediction_crispri",
            "label_projection",
            "label_projection_gtex",
            "label_projection_ica",
            "batch_integration",
            "foundation_models",
            "spatially_variable_genes_breast_cancer",
            "spatially_variable_genes_mouse_brain",
        ],
        help="Subset of benchmarks to run",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge newly run tasks into existing --out JSON instead of overwriting other tasks",
    )
    args = parser.parse_args()
    if args.out is None:
        args.out = (
            SUBMISSION_ROOT / "results" / "openproblems_strict_zero_peeking_results.json"
            if args.profile == "strict"
            else SUBMISSION_ROOT / "results" / "openproblems_official_results.json"
        )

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
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    py_paths = [
        str(PACKAGES_ROOT / "multiobserver"),
        str(PACKAGES_ROOT / "observer-lab"),
    ]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(py_paths)

    existing_benchmarks: dict[str, Any] = {}
    if args.merge and args.out.is_file():
        try:
            existing_benchmarks = json.loads(args.out.read_text(encoding="utf-8")).get("benchmarks", {})
        except Exception:
            existing_benchmarks = {}

    hw_mode = "CPU (pure NumPy/SciPy, zero neural-net SGD)"
    try:
        import torch

        if torch.cuda.is_available():
            hw_mode = (
                f"CUDA ({torch.cuda.get_device_name(0)} via multiobserver device='auto' inside "
                "torch.inference_mode(); pure-NumPy CPU fallback in Docker, zero neural-net SGD)"
            )
    except ImportError:
        pass

    results: dict[str, Any] = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method_id": "observer_algebra",
        "method_label": (
            "Observer Algebra (Strict Zero-Peeking & Inductive)"
            if args.profile == "strict"
            else "Observer Algebra (MultiObserver + Algebraic H4)"
        ),
        "profile": args.profile,
        "hardware_mode": hw_mode,
        "benchmarks": existing_benchmarks,
    }

    def _flush_results() -> None:
        results["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    def _p_args(extra: list[str]) -> list[str]:
        return [*extra, "--profile", args.profile]

    with tempfile.TemporaryDirectory(prefix="op_verify_") as td:
        tmp = Path(td)

        # 1a. task_predict_modality — bmmc_cite/normal (GEX -> ADT)
        if "predict_modality_normal" in args.tasks:
            print(f"\n=== [1/6] task_predict_modality ({args.profile}): openproblems_neurips2021/bmmc_cite/normal (GEX -> ADT) ===", flush=True)
            pm_dir = args.problems_root / "predict_modality/data/external/official/bmmc_cite_prepared"
            out_h5 = tmp / "pred_bmmc_normal.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_predict_modality/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_train_mod1", str(pm_dir / "train_gex.h5ad"),
                    "--input_train_mod2", str(pm_dir / "train_adt.h5ad"),
                    "--input_test_mod1", str(pm_dir / "test_gex.h5ad"),
                    "--output", str(out_h5),
                ]),
                env,
            )
            ad_sol = ad.read_h5ad(pm_dir / "test_adt.h5ad")
            schema = _check_schema_predict_modality(out_h5, ad_sol.n_obs, ad_sol.n_vars)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = eval_predict_modality_metrics(ad_sol.layers["normalized"], ad_pred.layers["normalized"])
            lb = OfficialLeaderboard("predict_modality")
            ranked = lb.rank_entry(
                "openproblems_neurips2021/bmmc_cite/normal",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Predict Modality: BMMC CITE-seq (GEX -> ADT)",
                "split": "66,175 train -> 1,000 held-out test cells (134 proteins)",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["predict_modality_normal"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| RMSE={raw_m['rmse']:.4f} | cell_r={raw_m['mean_pearson_per_cell']:.4f} | time={elapsed}s",
                flush=True,
            )

        # 1b. task_predict_modality — bmmc_cite/swap (ADT -> GEX)
        if "predict_modality_swap" in args.tasks:
            print("\n=== [2/6] task_predict_modality: openproblems_neurips2021/bmmc_cite/swap (ADT -> GEX) ===", flush=True)
            pm_dir = args.problems_root / "predict_modality/data/external/official/bmmc_cite_prepared"
            out_h5 = tmp / "pred_bmmc_swap.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_predict_modality/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_train_mod1", str(pm_dir / "train_adt.h5ad"),
                    "--input_train_mod2", str(pm_dir / "train_gex.h5ad"),
                    "--input_test_mod1", str(pm_dir / "test_adt.h5ad"),
                    "--output", str(out_h5),
                ]),
                env,
            )
            ad_sol = ad.read_h5ad(pm_dir / "test_gex.h5ad")
            schema = _check_schema_predict_modality(out_h5, ad_sol.n_obs, ad_sol.n_vars)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = eval_predict_modality_metrics(ad_sol.layers["normalized"], ad_pred.layers["normalized"])
            lb = OfficialLeaderboard("predict_modality")
            ranked = lb.rank_entry(
                "openproblems_neurips2021/bmmc_cite/swap",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Predict Modality: BMMC CITE-seq Swap (ADT -> GEX)",
                "split": "66,175 train -> 1,000 held-out test cells (13,953 genes)",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["predict_modality_swap"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| RMSE={raw_m['rmse']:.4f} | cell_r={raw_m['mean_pearson_per_cell']:.4f} | time={elapsed}s",
                flush=True,
            )

        # 1c. task_predict_modality — bmmc_multiome/normal (GEX -> ATAC)
        if "predict_modality_multiome_normal" in args.tasks:
            print(
                "\n=== [1c] task_predict_modality: openproblems_neurips2021/bmmc_multiome/normal (GEX -> ATAC) ===",
                flush=True,
            )
            mm_dir = args.problems_root / "predict_modality/data/external/official/bmmc_multiome_prepared"
            out_h5 = tmp / "pred_multiome_normal.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_predict_modality/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_train_mod1", str(mm_dir / "normal_train_gex.h5ad"),
                    "--input_train_mod2", str(mm_dir / "normal_train_atac.h5ad"),
                    "--input_test_mod1", str(mm_dir / "normal_test_gex.h5ad"),
                    "--output", str(out_h5),
                ]),
                env,
            )
            ad_tr1 = ad.read_h5ad(mm_dir / "normal_train_gex.h5ad", backed="r")
            ad_sol = ad.read_h5ad(mm_dir / "normal_test_atac.h5ad")
            schema = _check_schema_predict_modality(out_h5, ad_sol.n_obs, ad_sol.n_vars)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = eval_predict_modality_metrics(ad_sol.layers["normalized"], ad_pred.layers["normalized"])
            lb = OfficialLeaderboard("predict_modality")
            ranked = lb.rank_entry(
                "openproblems_neurips2021/bmmc_multiome/normal",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Predict Modality: BMMC Multiome (GEX -> ATAC)",
                "split": f"{ad_tr1.n_obs:,} train -> {ad_sol.n_obs:,} held-out test cells ({ad_tr1.n_vars:,} GEX -> {ad_sol.n_vars:,} ATAC peaks)",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["predict_modality_multiome_normal"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| RMSE={raw_m['rmse']:.4f} | cell_r={raw_m['mean_pearson_per_cell']:.4f} | time={elapsed}s",
                flush=True,
            )

        # 1d. task_predict_modality — bmmc_multiome/swap (ATAC -> GEX)
        if "predict_modality_multiome_swap" in args.tasks:
            print(
                "\n=== [1d] task_predict_modality: openproblems_neurips2021/bmmc_multiome/swap (ATAC -> GEX) ===",
                flush=True,
            )
            mm_dir = args.problems_root / "predict_modality/data/external/official/bmmc_multiome_prepared"
            out_h5 = tmp / "pred_multiome_swap.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_predict_modality/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_train_mod1", str(mm_dir / "swap_train_atac.h5ad"),
                    "--input_train_mod2", str(mm_dir / "swap_train_gex.h5ad"),
                    "--input_test_mod1", str(mm_dir / "swap_test_atac.h5ad"),
                    "--output", str(out_h5),
                ]),
                env,
            )
            ad_tr1 = ad.read_h5ad(mm_dir / "swap_train_atac.h5ad", backed="r")
            ad_sol = ad.read_h5ad(mm_dir / "swap_test_gex.h5ad")
            schema = _check_schema_predict_modality(out_h5, ad_sol.n_obs, ad_sol.n_vars)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = eval_predict_modality_metrics(ad_sol.layers["normalized"], ad_pred.layers["normalized"])
            lb = OfficialLeaderboard("predict_modality")
            ranked = lb.rank_entry(
                "openproblems_neurips2021/bmmc_multiome/swap",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Predict Modality: BMMC Multiome Swap (ATAC -> GEX)",
                "split": f"{ad_tr1.n_obs:,} train -> {ad_sol.n_obs:,} held-out test cells ({ad_tr1.n_vars:,} ATAC peaks -> {ad_sol.n_vars:,} GEX)",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["predict_modality_multiome_swap"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| RMSE={raw_m['rmse']:.4f} | cell_r={raw_m['mean_pearson_per_cell']:.4f} | time={elapsed}s",
                flush=True,
            )

        # 2. task_perturbation_prediction — neurips-2023-data (OP3)
        if "perturbation_prediction" in args.tasks:
            print("\n=== [3/6] task_perturbation_prediction: neurips-2023-data (OP3) ===", flush=True)
            op3_dir = args.problems_root / "drug_perturbation/data/external/official/neurips-2023-data"
            ad_te = ad.read_h5ad(op3_dir / "de_test.h5ad")
            te_cols: dict[str, Any] = {
                "sm_name": ad_te.obs["sm_name"].astype(str).to_numpy(),
                "cell_type": ad_te.obs["cell_type"].astype(str).to_numpy(),
            }
            if "SMILES" in ad_te.obs.columns:
                te_cols["SMILES"] = ad_te.obs["SMILES"].astype(str).to_numpy()
            te_id_map = pd.DataFrame(te_cols, index=pd.Index(range(ad_te.n_obs), name="id"))
            id_map_path = tmp / "op3_test_id_map.csv"
            te_id_map.to_csv(id_map_path)
            out_h5 = tmp / "pred_op3.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_perturbation_prediction/src/methods/observer_algebra/script.py",
                _p_args([
                    "--de_train", str(op3_dir / "de_train.h5ad"),
                    "--id_map", str(id_map_path),
                    "--layer", "clipped_sign_log10_pval",
                    "--output", str(out_h5),
                ]),
                env,
            )
            schema = _check_schema_perturbation(out_h5, ad_te.n_obs, ad_te.n_vars)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = eval_perturbation_prediction_metrics(
                ad_te.layers["clipped_sign_log10_pval"],
                ad_pred.layers["prediction"],
            )
            lb = OfficialLeaderboard("perturbation_prediction")
            ds_id = next(iter(lb.datasets.keys()))
            ranked = lb.rank_entry(
                ds_id,
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Perturbation Prediction: NeurIPS 2023 OP3",
                "split": "402 train -> 151 held-out (B/Myeloid) perturbations (5,317 genes)",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["perturbation_prediction"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| MRRMSE={raw_m['mean_rowwise_rmse']:.4f} | Pearson={raw_m['mean_rowwise_pearson']:.4f} | time={elapsed}s",
                flush=True,
            )

        # 2b. task_perturbation_prediction — Arc CRISPRi Perturb-seq (`PIE_replogle_nadig_essential`)
        if "perturbation_prediction_crispri" in args.tasks:
            print(
                "\n=== [3b] task_perturbation_prediction (CRISPRi): arcinstitute/PIE_replogle_nadig_essential ===",
                flush=True,
            )
            vc_cache = args.problems_root / "virtual_cell/data/cache"
            vc_npz = np.load(vc_cache / "virtual_cell_views.npz")
            vc_meta = json.loads((vc_cache / "virtual_cell_meta.json").read_text(encoding="utf-8"))
            ctx_names = list(vc_meta["ctx_names"])  # ['hepg2', 'jurkat', 'k562', 'rpe1']
            pert_names = list(vc_meta["pert_names"])  # 610 essential-gene knockdowns
            genes_vc = list(vc_meta["genes"])  # ALL 6,642 genes
            cgroups = np.asarray(vc_meta["complex_groups"], dtype=object)

            delta_all = vc_npz["delta_by_ctx"].astype(np.float64)  # (4, 610, 6642)
            fdr_all = vc_npz["fdr_by_ctx"].astype(np.float64)      # (4, 610, 6642)
            ctrl_all = vc_npz["ctrl_means"].astype(np.float64)     # (4, 6642)
            gf_mean = vc_npz["gf_ctx_by_ctx"].astype(np.float64).mean(axis=0)  # (610, 768)
            esm_embs = vc_npz["esm_embs"].astype(np.float64)       # (610, 480)

            # Deterministic protein-complex-disjoint split (matches virtual_cell Stage 03, seed=0)
            uniq_g = sorted(set(cgroups.tolist()))
            rng_vc = np.random.default_rng(0)
            perm_g = rng_vc.permutation(len(uniq_g))
            n_te_g = int(round(0.20 * len(uniq_g)))
            te_group_set = {uniq_g[int(i)] for i in perm_g[:n_te_g]}
            te_pert_mask = np.array([g in te_group_set for g in cgroups], dtype=bool)
            tr_pert_mask = ~te_pert_mask

            # Source lines (`hepg2`, `k562`) observed across all 610 knockdowns; target lines (`jurkat`, `rpe1`)
            # observed strictly on complex-disjoint training knockdowns and held out on `te_pert_mask` (266 profiles)
            src_lines = {"hepg2", "k562"}
            tgt_lines = ["jurkat", "rpe1"]

            tr_rows_d, tr_rows_fdr, tr_rows_post = [], [], []
            tr_obs_ct, tr_obs_pert = [], []
            tr_gf, tr_esm = [], []
            te_rows_true, te_obs_ct, te_obs_pert = [], [], []

            for ci, cname in enumerate(ctx_names):
                for pi, pname in enumerate(pert_names):
                    if cname in src_lines or bool(tr_pert_mask[pi]):
                        tr_rows_d.append(delta_all[ci, pi])
                        tr_rows_fdr.append(fdr_all[ci, pi])
                        tr_rows_post.append(ctrl_all[ci] + delta_all[ci, pi])
                        tr_obs_ct.append(cname)
                        tr_obs_pert.append(pname)
                        tr_gf.append(gf_mean[pi])
                        tr_esm.append(esm_embs[pi])
                    elif cname in tgt_lines and bool(te_pert_mask[pi]):
                        te_rows_true.append(delta_all[ci, pi])
                        te_obs_ct.append(cname)
                        te_obs_pert.append(pname)

            crispri_tr_h5 = tmp / "crispri_de_train.h5ad"
            ad_crispri_tr = ad.AnnData(
                layers={
                    "delta": np.vstack(tr_rows_d),
                },
                obs=pd.DataFrame(
                    {"cell_type": tr_obs_ct, "sm_name": tr_obs_pert},
                    index=[f"tr_{i}" for i in range(len(tr_obs_ct))],
                ),
                var=pd.DataFrame(index=genes_vc),
                obsm={
                    "X_geneformer_v2": np.vstack(tr_gf),
                    "X_esm2_35m": np.vstack(tr_esm),
                },
                uns={"dataset_id": "arcinstitute/PIE_replogle_nadig_essential"},
            )
            ad_crispri_tr.write_h5ad(crispri_tr_h5)

            crispri_id_map = pd.DataFrame(
                {"cell_type": te_obs_ct, "sm_name": te_obs_pert},
                index=pd.Index(range(len(te_obs_ct)), name="id"),
            )
            crispri_id_csv = tmp / "crispri_id_map.csv"
            crispri_id_map.to_csv(crispri_id_csv)
            crispri_out_h5 = tmp / "pred_crispri.h5ad"
            elapsed_vc = _run_component(
                SUBMISSION_ROOT / "task_perturbation_prediction/src/methods/observer_algebra/script.py",
                _p_args([
                    "--de_train", str(crispri_tr_h5),
                    "--id_map", str(crispri_id_csv),
                    "--layer", "delta",
                    "--output", str(crispri_out_h5),
                ]),
                env,
            )
            y_te_vc = np.vstack(te_rows_true)
            schema_vc = _check_schema_perturbation(crispri_out_h5, y_te_vc.shape[0], y_te_vc.shape[1])
            ad_pred_vc = ad.read_h5ad(crispri_out_h5)
            raw_our_vc = eval_perturbation_prediction_metrics(y_te_vc, ad_pred_vc.layers["prediction"])

            # Reference baselines on the exact same complex-disjoint split (zero test leakage)
            idx_h, idx_k = ctx_names.index("hepg2"), ctx_names.index("k562")
            te_pi = np.array([pert_names.index(p) for p in te_obs_pert], dtype=np.int64)
            tr_pi = np.flatnonzero(tr_pert_mask)

            # 1) Negative control: per-target-cell-line training mean perturbation response
            mu_tgt = {
                cname: delta_all[ctx_names.index(cname), tr_pi].mean(axis=0)
                for cname in tgt_lines
            }
            pred_neg_ctrl = np.vstack([mu_tgt[c] for c in te_obs_ct])

            # 2) Cross-cell-line unharmonized mean (`0.5 * (HepG2 + K562)`)
            pred_cross_mean = 0.5 * (delta_all[idx_h, te_pi] + delta_all[idx_k, te_pi])

            # 3) Empirical-Bayes location-scale ComBat across training cell lines
            cb_preds_by_ct: dict[str, np.ndarray] = {}
            for cname in tgt_lines:
                ci_t = ctx_names.index(cname)
                mu_h, sd_h = delta_all[idx_h, tr_pi].mean(0), np.maximum(delta_all[idx_h, tr_pi].std(0), 1e-6)
                mu_k, sd_k = delta_all[idx_k, tr_pi].mean(0), np.maximum(delta_all[idx_k, tr_pi].std(0), 1e-6)
                mu_t, sd_t = delta_all[ci_t, tr_pi].mean(0), np.maximum(delta_all[ci_t, tr_pi].std(0), 1e-6)
                z_pool = 0.5 * ((delta_all[idx_h] - mu_h) / sd_h + (delta_all[idx_k] - mu_k) / sd_k)
                # Shrink location-scale toward pooled prior
                cb_preds_by_ct[cname] = mu_t[None, :] + 0.5 * (sd_t + 0.5 * (sd_h + sd_k))[None, :] * z_pool
            pred_combat = np.vstack([cb_preds_by_ct[cname][pi] for cname, pi in zip(te_obs_ct, te_pi)])

            # 4) Multi-output Ridge on concatenated [HepG2, K562, Geneformer-V2, ESM-2] via dual kernel
            x_tr_cat = np.hstack([delta_all[idx_h, tr_pi], delta_all[idx_k, tr_pi], gf_mean[tr_pi], esm_embs[tr_pi]])
            x_all_cat = np.hstack([delta_all[idx_h], delta_all[idx_k], gf_mean, esm_embs])
            mx_c = x_tr_cat.mean(0, keepdims=True)
            xc_tr = x_tr_cat - mx_c
            xc_all = x_all_cat - mx_c
            lam_r = 0.1 * float(np.trace(xc_tr @ xc_tr.T)) / max(1, len(tr_pi))
            k_inv = np.linalg.inv(xc_tr @ xc_tr.T + lam_r * np.eye(len(tr_pi)))
            ridge_by_ct: dict[str, np.ndarray] = {}
            for cname in tgt_lines:
                ci_t = ctx_names.index(cname)
                yt_tr = delta_all[ci_t, tr_pi]
                my_t = yt_tr.mean(0, keepdims=True)
                ridge_by_ct[cname] = my_t + (xc_all @ xc_tr.T) @ (k_inv @ (yt_tr - my_t))
            pred_ridge = np.vstack([ridge_by_ct[cname][pi] for cname, pi in zip(te_obs_ct, te_pi)])

            # 5) Foundation-only Ridge (`Geneformer-V2 + ESM-2`, zero Perturb-seq source screens)
            xf_tr = np.hstack([gf_mean[tr_pi], esm_embs[tr_pi]])
            xf_all = np.hstack([gf_mean, esm_embs])
            mxf = xf_tr.mean(0, keepdims=True)
            xfc_tr, xfc_all = xf_tr - mxf, xf_all - mxf
            lam_f = 0.1 * float(np.trace(xfc_tr @ xfc_tr.T)) / max(1, len(tr_pi))
            kf_inv = np.linalg.inv(xfc_tr @ xfc_tr.T + lam_f * np.eye(len(tr_pi)))
            fm_by_ct: dict[str, np.ndarray] = {}
            for cname in tgt_lines:
                ci_t = ctx_names.index(cname)
                yt_tr = delta_all[ci_t, tr_pi]
                my_t = yt_tr.mean(0, keepdims=True)
                fm_by_ct[cname] = my_t + (xfc_all @ xfc_tr.T) @ (kf_inv @ (yt_tr - my_t))
            pred_fm_only = np.vstack([fm_by_ct[cname][pi] for cname, pi in zip(te_obs_ct, te_pi)])

            raw_neg = eval_perturbation_prediction_metrics(y_te_vc, pred_neg_ctrl)
            competitors_raw = [
                ("observer_algebra", "Observer Algebra (MultiObserver)", raw_our_vc, True),
                ("ridge_multimodal", "Concatenated Ridge (Cells + GF + ESM2)", eval_perturbation_prediction_metrics(y_te_vc, pred_ridge), False),
                ("combat_eb", "ComBat Empirical-Bayes", eval_perturbation_prediction_metrics(y_te_vc, pred_combat), False),
                ("cross_line_mean", "Cross-Cell-Line Mean (HepG2 + K562)", eval_perturbation_prediction_metrics(y_te_vc, pred_cross_mean), False),
                ("fm_only_ridge", "Foundation-Only Ridge (Geneformer + ESM2)", eval_perturbation_prediction_metrics(y_te_vc, pred_fm_only), False),
            ]

            # OpenProblems affine control-baseline scaling: negative_control -> 0.0, ideal noiseless limit -> 1.0
            # (RMSE/MAE lower-is-better with ideal 0.0; correlations higher-is-better with ideal 1.0)
            def _scale_vc(rm: dict[str, float]) -> dict[str, float]:
                out_s: dict[str, float] = {}
                for mk, val in rm.items():
                    neg_v = float(raw_neg[mk])
                    pos_v = 0.0 if ("rmse" in mk or "mae" in mk) else 1.0
                    denom = pos_v - neg_v
                    out_s[mk] = round((float(val) - neg_v) / denom, 4) if abs(denom) > 1e-12 else 0.0
                return out_s

            board_vc = []
            for mid, mname, rm, is_o in competitors_raw:
                sc_m = _scale_vc(rm)
                board_vc.append(
                    {
                        "method_id": mid,
                        "method_name": mname,
                        "mean_score": round(float(np.mean(list(sc_m.values()))), 4),
                        "is_ours": is_o,
                        "_raw": rm,
                        "_scaled": sc_m,
                    }
                )
            board_vc.sort(key=lambda r: r["mean_score"], reverse=True)
            for rk_i, r in enumerate(board_vc, start=1):
                r["rank"] = rk_i
            ours_vc = next(r for r in board_vc if r["is_ours"])
            entry_vc = {
                "display_name": "Perturbation Prediction (CRISPRi): Replogle-Nadig Essential",
                "split": f"{len(tr_obs_ct)} train -> {len(te_obs_ct)} complex-disjoint held-out (Jurkat/RPE1, 6,642 genes + GF-V2 + ESM2)",
                "runtime_sec": elapsed_vc,
                "schema": schema_vc,
                "task": "perturbation_prediction",
                "dataset_id": "arcinstitute/PIE_replogle_nadig_essential",
                "our_rank": ours_vc["rank"],
                "total_methods": len(board_vc),
                "our_mean_score": ours_vc["mean_score"],
                "raw_metrics": {k: round(float(v), 6) for k, v in ours_vc["_raw"].items()},
                "scaled_scores": ours_vc["_scaled"],
                "top_and_ours": [
                    {
                        "rank": r["rank"],
                        "method_id": r["method_id"],
                        "method_name": r["method_name"],
                        "mean_score": r["mean_score"],
                        "is_ours": r["is_ours"],
                    }
                    for r in board_vc
                ],
            }
            results["benchmarks"]["perturbation_prediction_crispri"] = entry_vc
            _flush_results()
            print(
                f"  => Rank #{entry_vc['our_rank']}/{entry_vc['total_methods']} | Scaled mean_score={entry_vc['our_mean_score']:.4f} "
                f"| MRRMSE={raw_our_vc['mean_rowwise_rmse']:.4f} | Pearson={raw_our_vc['mean_rowwise_pearson']:.4f} | time={elapsed_vc}s",
                flush=True,
            )

        # 3. task_label_projection — cellxgene_census/dkd
        if "label_projection" in args.tasks:
            print("\n=== [4/6] task_label_projection: cellxgene_census/dkd (10 donors -> held-out control_3) ===", flush=True)
            lp_dir = args.problems_root / "sc_foundation_consensus/data/external/official/dkd_label_projection"
            out_h5 = tmp / "pred_dkd_lp.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_label_projection/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_train", str(lp_dir / "train.h5ad"),
                    "--input_test", str(lp_dir / "test.h5ad"),
                    "--output", str(out_h5),
                ]),
                env,
            )
            ad_sol = ad.read_h5ad(lp_dir / "solution.h5ad")
            schema = _check_schema_label_projection(out_h5, ad_sol.n_obs)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = eval_label_projection_metrics(ad_sol.obs["label"], ad_pred.obs["label_pred"])
            lb = OfficialLeaderboard("label_projection")
            ranked = lb.rank_entry(
                "cellxgene_census/dkd",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Label Projection: Human Kidney Atlas (DKD)",
                "split": "10 training donors -> unseen held-out donor control_3",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["label_projection"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| Acc={raw_m['accuracy']:.4f} | Macro-F1={raw_m['f1_macro']:.4f} | time={elapsed}s",
                flush=True,
            )

        # 3b. task_label_projection — cellxgene_census/gtex_v9 (8 human organs, 209k cells)
        if "label_projection_gtex" in args.tasks:
            print(
                "\n=== [4b] task_label_projection: cellxgene_census/gtex_v9 (15 donors, 8 organs -> held-out GTEX-16BQI) ===",
                flush=True,
            )
            lp_dir = args.problems_root / "sc_foundation_consensus/data/external/official/gtex_v9_label_projection"
            out_h5 = tmp / "pred_gtex_lp.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_label_projection/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_train", str(lp_dir / "train.h5ad"),
                    "--input_test", str(lp_dir / "test.h5ad"),
                    "--output", str(out_h5),
                ]),
                env,
            )
            ad_sol = ad.read_h5ad(lp_dir / "solution.h5ad")
            schema = _check_schema_label_projection(out_h5, ad_sol.n_obs)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = eval_label_projection_metrics(ad_sol.obs["label"], ad_pred.obs["label_pred"])
            lb = OfficialLeaderboard("label_projection")
            ranked = lb.rank_entry(
                "cellxgene_census/gtex_v9",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Label Projection: Multi-Organ GTEx v9 (8 Organs)",
                "split": "197,618 train cells (15 donors, 8 organs) -> held-out GTEX-16BQI (11,508 cells, 53 types)",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["label_projection_gtex"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| Acc={raw_m['accuracy']:.4f} | Macro-F1={raw_m['f1_macro']:.4f} | time={elapsed}s",
                flush=True,
            )

        # 3c. task_label_projection — cellxgene_census/immune_cell_atlas (17 human organs, 330k cells)
        if "label_projection_ica" in args.tasks:
            print(
                "\n=== [4c] task_label_projection: cellxgene_census/immune_cell_atlas (11 donors, 17 organs -> held-out A52) ===",
                flush=True,
            )
            lp_dir = args.problems_root / "sc_foundation_consensus/data/external/official/immune_cell_atlas_label_projection"
            out_h5 = tmp / "pred_ica_lp.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_label_projection/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_train", str(lp_dir / "train.h5ad"),
                    "--input_test", str(lp_dir / "test.h5ad"),
                    "--output", str(out_h5),
                ]),
                env,
            )
            ad_sol = ad.read_h5ad(lp_dir / "solution.h5ad")
            schema = _check_schema_label_projection(out_h5, ad_sol.n_obs)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = eval_label_projection_metrics(ad_sol.obs["label"], ad_pred.obs["label_pred"])
            lb = OfficialLeaderboard("label_projection")
            ranked = lb.rank_entry(
                "cellxgene_census/immune_cell_atlas",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Label Projection: Cross-Tissue Immune Atlas (17 Organs)",
                "split": "325,442 train cells (11 donors, 17 organs) -> held-out donor A52 (4,320 cells, 35 types)",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["label_projection_ica"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| Acc={raw_m['accuracy']:.4f} | Macro-F1={raw_m['f1_macro']:.4f} | time={elapsed}s",
                flush=True,
            )

        # 4. task_batch_integration — cellxgene_census/dkd (ALL 30,561 raw count genes, full 13 scib metrics)
        if "batch_integration" in args.tasks:
            print(
                "\n=== [5/6] task_batch_integration: cellxgene_census/dkd "
                "(39,176 cells, ALL 30,561 raw count genes, 11 donors, 13 scib metrics) ===",
                flush=True,
            )
            bi_dir = args.problems_root / "batch_integration/data/external/official/dkd"
            ad_sol = ad.read_h5ad(bi_dir / "solution.h5ad")
            # Build strictly unlabeled raw-counts input across ALL 30,561 genes (dropping 2,000-HVG filter, normalized, X_pca, cell_type)
            raw_bi_in = tmp / "dkd_raw_counts_unlabeled.h5ad"
            uns_bi_in = {
                "dataset_id": str(ad_sol.uns.get("dataset_id", "cellxgene_census/dkd")),
                "normalization_id": "counts",
            }
            if "dataset_organism" in ad_sol.uns:
                uns_bi_in["dataset_organism"] = ad_sol.uns["dataset_organism"]
            ad.AnnData(
                layers={"counts": ad_sol.layers["counts"]},
                obs=ad_sol.obs[["batch"]].copy(),
                var=ad_sol.var[[]].copy(),
                uns=uns_bi_in,
            ).write_h5ad(raw_bi_in)

            out_h5 = tmp / "int_dkd.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_batch_integration/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input", str(raw_bi_in),
                    "--output", str(out_h5),
                ]),
                env,
            )
            schema = _check_schema_batch_integration(out_h5, ad_sol.n_obs)
            ad_int = ad.read_h5ad(out_h5)
            cc_layer = ad_int.layers["corrected_counts"] if "corrected_counts" in ad_int.layers else None
            print("  >> Running official 13-metric scib v1.1.7 + kBET + hvg_overlap suite...", flush=True)
            t_ev = time.perf_counter()
            raw_m = eval_batch_integration_metrics(ad_sol, X_emb=ad_int.obsm["X_emb"], corrected_counts=cc_layer)
            if cc_layer is not None and raw_m.get("hvg_overlap") == "NA":
                # Exact scib v1.1.7 hvg_overlap formula (avoids scib `i.obs[batch][0]` KeyError on pandas >= 3.0)
                import scanpy as sc

                hm = ad_sol.var["batch_hvg"].to_numpy(dtype=bool) if "batch_hvg" in ad_sol.var else np.ones(ad_sol.n_vars, dtype=bool)
                sol_hvg = ad.AnnData(X=ad_sol.layers["normalized"][:, hm].copy(), obs=ad_sol.obs[["batch"]].copy(), var=ad_sol.var.loc[hm].copy())
                int_hvg = ad.AnnData(X=cc_layer.copy(), obs=ad_sol.obs[["batch"]].copy(), var=ad_sol.var.loc[hm].copy())
                overlaps: list[float] = []
                for b_val in sol_hvg.obs["batch"].unique():
                    i_pre = sol_hvg[sol_hvg.obs["batch"] == b_val, int_hvg.var_names].copy()
                    sc.pp.filter_genes(i_pre, min_cells=1)
                    n_hvg_tmp = min(500, int(0.5 * i_pre.n_vars))
                    if n_hvg_tmp < 500:
                        continue
                    h_pre = sc.pp.highly_variable_genes(i_pre, flavor="cell_ranger", n_top_genes=n_hvg_tmp, inplace=False)
                    tmp_pre = i_pre.var.index[h_pre["highly_variable"]]
                    i_post = int_hvg[int_hvg.obs["batch"] == b_val].copy()
                    sc.pp.filter_genes(i_post, min_cells=1)
                    h_post = sc.pp.highly_variable_genes(i_post, flavor="cell_ranger", n_top_genes=len(tmp_pre), inplace=False)
                    tmp_post = i_post.var.index[h_post["highly_variable"]]
                    overlaps.append(len(set(tmp_pre).intersection(set(tmp_post))) / min(len(tmp_pre), len(tmp_post)))
                if overlaps:
                    raw_m["hvg_overlap"] = float(np.mean(overlaps))
            eval_sec = round(time.perf_counter() - t_ev, 1)
            lb = OfficialLeaderboard("batch_integration")
            ranked = lb.rank_entry(
                "cellxgene_census/dkd",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Batch Integration: Human Kidney Atlas (DKD)",
                "split": "39,176 cells across 11 donors (13 official scib metrics)",
                "runtime_sec": elapsed,
                "eval_runtime_sec": eval_sec,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["batch_integration"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| ASW_batch={raw_m['asw_batch']:.4f} | iLISI={raw_m['ilisi']:.4f} | HVG={raw_m['hvg_overlap']} "
                f"| ARI={raw_m['ari']:.4f} | method={elapsed}s (scib={eval_sec}s)",
                flush=True,
            )

        # 5. task_foundation_models — cellxgene_census/dkd (unreduced raw GF-V2 768-D + scGPT 512-D + ESM2 480-D + ALL 30,561 raw counts)
        if "foundation_models" in args.tasks:
            print(
                "\n=== [6/6] task_foundation_models: cellxgene_census/dkd "
                "(4-Paradigm Unreduced Raw FM + 30,561 Raw Counts Consensus, 39,176 cells) ===",
                flush=True,
            )
            lp_dir = args.problems_root / "sc_foundation_consensus/data/external/official/dkd_label_projection"
            bi_dir = args.problems_root / "batch_integration/data/external/official/dkd"
            fm_cache = args.problems_root / "sc_foundation_consensus/data/cache/official_dkd_fm_views.npz"
            # Attach cell barcode IDs from the unlabeled official dataset.h5ad (zero solution.h5ad reference)
            ad_ds_unlabeled = ad.read_h5ad(bi_dir / "dataset.h5ad", backed="r")
            ds_obs_names = np.asarray(ad_ds_unlabeled.obs_names, dtype=str)
            ad_ds_unlabeled.file.close()
            raw_fm_z = np.load(fm_cache, allow_pickle=False)
            fm_aligned_npz = tmp / "dkd_fm_views_with_obs_names.npz"
            np.savez(
                fm_aligned_npz,
                gf2_cls=raw_fm_z["gf2_cls"],
                scgpt_cls=raw_fm_z["scgpt_cls"],
                esm2_emb=raw_fm_z["esm2_emb"],
                obs_names=ds_obs_names,
            )
            out_pred = tmp / "fm_pred_dkd.h5ad"
            out_emb = tmp / "fm_full_emb_dkd.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_foundation_models/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_train", str(lp_dir / "train.h5ad"),
                    "--input_test", str(lp_dir / "test.h5ad"),
                    "--fm_views_npz", str(fm_aligned_npz),
                    "--output", str(out_pred),
                    "--output_full_emb", str(out_emb),
                ]),
                env,
            )
            ad_sol_lp = ad.read_h5ad(lp_dir / "solution.h5ad")
            schema = _check_schema_label_projection(out_pred, ad_sol_lp.n_obs)
            ad_pred = ad.read_h5ad(out_pred)
            ad_full = ad.read_h5ad(out_emb)
            assert "X_emb" in ad_full.obsm and np.isfinite(ad_full.obsm["X_emb"]).all()

            raw_lp = eval_label_projection_metrics(ad_sol_lp.obs["label"], ad_pred.obs["label_pred"])
            _, ms_lp = OfficialLeaderboard("label_projection").scale_raw_metrics("cellxgene_census/dkd", raw_lp)

            ad_sol_bi = ad.read_h5ad(bi_dir / "solution.h5ad")
            print("  >> Running official 13-metric scib suite on frozen-prototype consensus embedding...", flush=True)
            t_ev = time.perf_counter()
            raw_bi = eval_batch_integration_metrics(ad_sol_bi, X_emb=ad_full.obsm["X_emb"], corrected_counts=None)
            eval_sec = round(time.perf_counter() - t_ev, 1)
            _, ms_bi = OfficialLeaderboard("batch_integration").scale_raw_metrics("cellxgene_census/dkd", raw_bi)

            raw_fm = {
                "task_label_projection": ms_lp,
                "task_batch_integration": ms_bi,
            }
            lb_fm = OfficialLeaderboard("foundation_models")
            ranked = lb_fm.rank_entry(
                "cellxgene_census/dkd",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_fm,
            )
            entry = {
                "display_name": "Foundation Models: Human Kidney Atlas (DKD)",
                "split": "4-paradigm raw consensus (GF-V2 768-D + scGPT 512-D + ESM2 480-D + 30,561 raw counts), 10 -> 1 donor",
                "runtime_sec": elapsed,
                "eval_runtime_sec": eval_sec,
                "schema": schema,
                "downstream_label_projection_raw": raw_lp,
                "downstream_batch_integration_raw": raw_bi,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["foundation_models"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| LP={ms_lp:.4f} (Acc={raw_lp['accuracy']:.4f}) | BI={ms_bi:.4f} | method={elapsed}s (scib={eval_sec}s)",
                flush=True,
            )

        # 6a. task_spatially_variable_genes — tenx_visium/visium/human_breast_cancer_1
        if "spatially_variable_genes_breast_cancer" in args.tasks:
            print(
                "\n=== [7a] task_spatially_variable_genes: tenx_visium/visium/human_breast_cancer_1 ===",
                flush=True,
            )
            svg_dir = args.problems_root / "spatially_variable_genes/data/external/official/human_breast_cancer_1_prepared"
            out_h5 = tmp / "pred_svg_breast_cancer.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_spatially_variable_genes/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_data", str(svg_dir / "dataset.h5ad"),
                    "--output", str(out_h5),
                ]),
                env,
            )
            ad_sol = ad.read_h5ad(svg_dir / "solution.h5ad")
            schema = _check_schema_spatially_variable_genes(out_h5, ad_sol.n_vars)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = _eval_spatially_variable_genes_metrics(ad_sol, ad_pred)
            lb = OfficialLeaderboard("spatially_variable_genes")
            ranked = lb.rank_entry(
                "tenx_visium/visium/human_breast_cancer_1",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Spatially Variable Genes: 10x Visium Human Breast Cancer",
                "split": "4,263 tissue spots x 1,050 GP-copula features (50 ref genes x 21 alpha levels)",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["spatially_variable_genes_breast_cancer"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| Kendall_tau={raw_m['correlation']:.4f} | time={elapsed}s",
                flush=True,
            )

        # 6b. task_spatially_variable_genes — tenx_visium/visium/mouse_brain_coronal
        if "spatially_variable_genes_mouse_brain" in args.tasks:
            print(
                "\n=== [7b] task_spatially_variable_genes: tenx_visium/visium/mouse_brain_coronal ===",
                flush=True,
            )
            svg_dir = args.problems_root / "spatially_variable_genes/data/external/official/mouse_brain_coronal_prepared"
            out_h5 = tmp / "pred_svg_mouse_brain.h5ad"
            elapsed = _run_component(
                SUBMISSION_ROOT / "task_spatially_variable_genes/src/methods/observer_algebra/script.py",
                _p_args([
                    "--input_data", str(svg_dir / "dataset.h5ad"),
                    "--output", str(out_h5),
                ]),
                env,
            )
            ad_sol = ad.read_h5ad(svg_dir / "solution.h5ad")
            schema = _check_schema_spatially_variable_genes(out_h5, ad_sol.n_vars)
            ad_pred = ad.read_h5ad(out_h5)
            raw_m = _eval_spatially_variable_genes_metrics(ad_sol, ad_pred)
            lb = OfficialLeaderboard("spatially_variable_genes")
            ranked = lb.rank_entry(
                "tenx_visium/visium/mouse_brain_coronal",
                "observer_algebra",
                "Observer Algebra (MultiObserver)",
                raw_m,
            )
            entry = {
                "display_name": "Spatially Variable Genes: 10x Visium Mouse Brain Coronal",
                "split": "2,310 tissue spots x 1,050 GP-copula features (50 ref genes x 21 alpha levels)",
                "runtime_sec": elapsed,
                "schema": schema,
                **_compact_leaderboard(ranked),
            }
            results["benchmarks"]["spatially_variable_genes_mouse_brain"] = entry
            _flush_results()
            print(
                f"  => Rank #{entry['our_rank']}/{entry['total_methods']} | Official mean_score={entry['our_mean_score']:.4f} "
                f"| Kendall_tau={raw_m['correlation']:.4f} | time={elapsed}s",
                flush=True,
            )

    def _compute_multi_dataset_aggregate(
        task_name: str,
        key_ds_pairs: list[tuple[str, str]],
    ) -> dict[str, Any] | None:
        bm_local = results["benchmarks"]
        if not all(k in bm_local for k, _ in key_ds_pairs):
            return None
        lb_obj = OfficialLeaderboard(task_name)
        per_ds: list[dict[str, tuple[str, float, bool]]] = []
        for b_key, ds_id in key_ds_pairs:
            store = {
                r["method_id"]: (r["method_name"], float(r["mean_score"]), bool(r.get("is_ours", False)))
                for r in bm_local[b_key]["top_and_ours"]
            }
            for r in lb_obj.results:
                if r["dataset_id"] == ds_id and not lb_obj.methods.get(r["method_id"], {}).get("is_baseline", False):
                    mid = r["method_id"]
                    if mid not in store and isinstance(r.get("mean_score"), (int, float)):
                        store[mid] = (lb_obj.methods.get(mid, {}).get("method_name", mid), float(r["mean_score"]), False)
            per_ds.append(store)
        common_mids = sorted(set.intersection(*(set(s.keys()) for s in per_ds)))
        agg_rows = []
        for mid in common_mids:
            nm, _, is_o = per_ds[0][mid]
            scores = [s[mid][1] for s in per_ds]
            row: dict[str, Any] = {
                "method_id": mid,
                "method_name": nm,
                "per_dataset_scores": {ds_id: round(sc, 4) for (_, ds_id), sc in zip(key_ds_pairs, scores, strict=True)},
                "mean_score": round(float(np.mean(scores)), 4),
                "is_ours": is_o,
            }
            if len(scores) == 2 and task_name == "predict_modality":
                row["normal_score"] = round(scores[0], 4)
                row["swap_score"] = round(scores[1], 4)
            agg_rows.append(row)
        agg_rows.sort(key=lambda x: x["mean_score"], reverse=True)
        for i_r, r in enumerate(agg_rows, start=1):
            r["rank"] = i_r
        ours_agg = next(r for r in agg_rows if r["is_ours"])
        return {
            "our_rank": ours_agg["rank"],
            "total_methods": len(agg_rows),
            "our_mean_score": ours_agg["mean_score"],
            "datasets": [ds_id for _, ds_id in key_ds_pairs],
            "leaderboard": agg_rows,
        }

    # Compute official multi-dataset aggregates
    cite_agg = _compute_multi_dataset_aggregate(
        "predict_modality",
        [
            ("predict_modality_normal", "openproblems_neurips2021/bmmc_cite/normal"),
            ("predict_modality_swap", "openproblems_neurips2021/bmmc_cite/swap"),
        ],
    )
    if cite_agg is not None:
        results["predict_modality_cite_overall"] = cite_agg
        results["predict_modality_overall"] = cite_agg

    multiome_agg = _compute_multi_dataset_aggregate(
        "predict_modality",
        [
            ("predict_modality_multiome_normal", "openproblems_neurips2021/bmmc_multiome/normal"),
            ("predict_modality_multiome_swap", "openproblems_neurips2021/bmmc_multiome/swap"),
        ],
    )
    if multiome_agg is not None:
        results["predict_modality_multiome_overall"] = multiome_agg

    pm_all4_agg = _compute_multi_dataset_aggregate(
        "predict_modality",
        [
            ("predict_modality_normal", "openproblems_neurips2021/bmmc_cite/normal"),
            ("predict_modality_swap", "openproblems_neurips2021/bmmc_cite/swap"),
            ("predict_modality_multiome_normal", "openproblems_neurips2021/bmmc_multiome/normal"),
            ("predict_modality_multiome_swap", "openproblems_neurips2021/bmmc_multiome/swap"),
        ],
    )
    if pm_all4_agg is not None:
        results["predict_modality_all4_overall"] = pm_all4_agg
        print(
            f"\n  => Aggregate task_predict_modality (All 4 CITE + Multiome Splits): "
            f"Rank #{pm_all4_agg['our_rank']}/{pm_all4_agg['total_methods']} | Mean={pm_all4_agg['our_mean_score']:.4f}",
            flush=True,
        )

    lp_all3_agg = _compute_multi_dataset_aggregate(
        "label_projection",
        [
            ("label_projection", "cellxgene_census/dkd"),
            ("label_projection_gtex", "cellxgene_census/gtex_v9"),
            ("label_projection_ica", "cellxgene_census/immune_cell_atlas"),
        ],
    )
    if lp_all3_agg is not None:
        results["label_projection_overall"] = lp_all3_agg
        print(
            f"  => Aggregate task_label_projection (DKD + GTEx v9 + Immune Cell Atlas): "
            f"Rank #{lp_all3_agg['our_rank']}/{lp_all3_agg['total_methods']} | Mean={lp_all3_agg['our_mean_score']:.4f}",
            flush=True,
        )

    svg_agg = _compute_multi_dataset_aggregate(
        "spatially_variable_genes",
        [
            ("spatially_variable_genes_breast_cancer", "tenx_visium/visium/human_breast_cancer_1"),
            ("spatially_variable_genes_mouse_brain", "tenx_visium/visium/mouse_brain_coronal"),
        ],
    )
    if svg_agg is not None:
        results["spatially_variable_genes_overall"] = svg_agg
        print(
            f"  => Aggregate task_spatially_variable_genes (Breast Cancer + Mouse Brain): "
            f"Rank #{svg_agg['our_rank']}/{svg_agg['total_methods']} | Mean={svg_agg['our_mean_score']:.4f}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved verified OpenProblems.bio official results -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
