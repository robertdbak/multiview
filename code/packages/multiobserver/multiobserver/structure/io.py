"""Serialization, external variable hygiene, SEM finalization, and summary helpers for `MultiObserverStructure`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

import numpy as np

from ..backend import ArrayBackend
from ..core import pack_calculus_state, unpack_calculus_state
from ..results import EdgeConnection
from ..units import (
    NormalizedUnit,
    Observer,
    Periodic,
    UnitSpec,
    deserialize_unit_tuple,
    normalize_unit_spec,
    serialize_unit_tuple,
)

if TYPE_CHECKING:
    from .estimator import MultiObserverStructure

VALID_STRUCTURE_MODES = (
    "auto",
    "none",
    "undirected",
    "pc",
    "cpdag",
    "glasso",
    "invariance",
    "lingam",
    "do",
    "conditional",
)


def validate_structure_params(
    *,
    k: Optional[int],
    alpha: float,
    alpha_ci: Optional[float],
    max_cond_set: int,
    mode: str,
    orientation: Optional[str],
    lingam_threshold: Optional[float],
    invariance_threshold: Optional[float],
    reference_observer: Optional[str],
    reference_witness: Optional[str],
    sparsity_alpha: Union[str, float],
    edge_threshold: Optional[float],
    ebic_gamma: float,
    n_iter: int,
    reg: float,
    student_t_df: Optional[float],
) -> tuple[float, str, Optional[str]]:
    """Validate `MultiObserverStructure.__init__` arguments and resolve legacy aliases."""
    if k is not None and (not isinstance(k, (int, np.integer)) or isinstance(k, bool) or int(k) < 1):
        raise ValueError(f"`k` must be None or a positive integer >= 1, got {k!r}.")
    if alpha_ci is not None:
        if alpha != 0.01 and float(alpha) != float(alpha_ci):
            raise ValueError(f"Conflicting `alpha={alpha!r}` and `alpha_ci={alpha_ci!r}`.")
        alpha = float(alpha_ci)
    if not np.isfinite(alpha) or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"`alpha` must be a significance level in (0, 1), got {alpha!r}.")
    if isinstance(max_cond_set, bool) or not isinstance(max_cond_set, (int, np.integer)) or int(max_cond_set) < 0:
        raise ValueError(f"`max_cond_set` must be an integer >= 0, got {max_cond_set!r}.")
    if orientation is not None:
        if mode != "auto" and mode != orientation:
            raise ValueError(f"Conflicting `mode={mode!r}` and `orientation={orientation!r}`.")
        mode = orientation
    if mode not in VALID_STRUCTURE_MODES:
        raise ValueError(f"`mode` must be one of {VALID_STRUCTURE_MODES}, got {mode!r}.")
    if lingam_threshold is not None and (not np.isfinite(lingam_threshold) or float(lingam_threshold) < 0.0):
        raise ValueError(f"`lingam_threshold` must be None or finite >= 0, got {lingam_threshold!r}.")
    if invariance_threshold is not None and (not np.isfinite(invariance_threshold) or float(invariance_threshold) < 0.0):
        raise ValueError(f"`invariance_threshold` must be None or finite >= 0, got {invariance_threshold!r}.")
    if reference_observer is not None and reference_witness is not None and reference_observer != reference_witness:
        raise ValueError(
            f"Conflicting `reference_observer={reference_observer!r}` and `reference_witness={reference_witness!r}`."
        )
    if sparsity_alpha != "auto":
        if isinstance(sparsity_alpha, (bool, str)) or not np.isfinite(float(sparsity_alpha)) or float(sparsity_alpha) < 0.0:
            raise ValueError(f"`sparsity_alpha` must be 'auto' or a non-negative float, got {sparsity_alpha!r}.")
    if edge_threshold is not None and (not np.isfinite(edge_threshold) or not (0.0 <= float(edge_threshold) < 1.0)):
        raise ValueError(f"`edge_threshold` must be None or in [0, 1), got {edge_threshold!r}.")
    if not np.isfinite(ebic_gamma) or not (0.0 <= float(ebic_gamma) <= 1.0):
        raise ValueError(f"`ebic_gamma` must be in [0, 1], got {ebic_gamma!r}.")
    if int(n_iter) < 1:
        raise ValueError(f"`n_iter` must be >= 1, got {n_iter!r}.")
    if not np.isfinite(reg) or float(reg) <= 0.0:
        raise ValueError(f"`reg` must be finite and > 0, got {reg!r}.")
    if student_t_df is not None and (not np.isfinite(student_t_df) or float(student_t_df) <= 0.0):
        raise ValueError(f"`student_t_df` must be None or > 0, got {student_t_df!r}.")
    ref_obs = reference_observer if reference_observer is not None else reference_witness
    return float(alpha), str(mode), ref_obs


def parse_external_variables(
    B: ArrayBackend,
    variables: Any,
    resolved_var_names: Optional[tuple[str, ...]],
    variable_units: Optional[UnitSpec],
    n_rows: int,
) -> tuple[Any, tuple[NormalizedUnit, ...], Optional[tuple[str, ...]]]:
    """Validate and convert optional external `variables` onto `ArrayBackend` `B`."""
    if isinstance(variables, Mapping):
        if not variables:
            raise ValueError("`variables` mapping cannot be empty.")
        dict_names = tuple(str(k) for k in variables.keys())
        if resolved_var_names is not None and resolved_var_names != dict_names:
            raise ValueError("`variable_names` does not match keys of `variables` mapping.")
        resolved_var_names = dict_names
        cols_b: list[Any] = []
        for k_n, raw_col in variables.items():
            c_12 = B.to_1d_or_2d(raw_col, f"variables[{k_n!r}]", allow_nan=False)
            c_2d = c_12[:, None] if c_12.ndim == 1 else c_12
            if int(c_2d.shape[1]) != 1:
                raise ValueError(f"`variables[{k_n!r}]` must be a 1D column, got shape {tuple(c_2d.shape)}.")
            cols_b.append(c_2d)
        ext_b = B.cat(cols_b, axis=1)
        u_spec: UnitSpec = variable_units if variable_units is not None else "unit"
        ext_units = normalize_unit_spec(u_spec, int(ext_b.shape[1]), "variables")
    elif isinstance(variables, Observer) or (hasattr(variables, "data") and hasattr(variables, "units")):
        ext_b = B.to_2d(variables.data, "variables", allow_nan=False)
        ext_units = normalize_unit_spec(list(variables.units), int(ext_b.shape[1]), "variables")
        if variable_units is not None:
            norm_u = normalize_unit_spec(variable_units, int(ext_b.shape[1]), "variables")
            if norm_u != ext_units:
                raise ValueError("Conflicting units on `Observer` and `variable_units`.")
    else:
        if variable_units is None:
            raise ValueError(
                "Missing `variable_units` for raw `variables` array/tensor: pass `variable_units=...` "
                "or wrap `variables` in `Observer(data, units=...)`."
            )
        z_12 = B.to_1d_or_2d(variables, "variables", allow_nan=False)
        ext_b = z_12[:, None] if z_12.ndim == 1 else z_12
        ext_units = normalize_unit_spec(variable_units, int(ext_b.shape[1]), "variables")

    if int(ext_b.shape[0]) != n_rows:
        raise ValueError(f"`variables` has {int(ext_b.shape[0])} rows, expected {n_rows}.")
    if any(isinstance(u, Periodic) for u in ext_units):
        raise ValueError("`MultiObserverStructure` requires linear (non-periodic) variable units.")
    if int(ext_b.shape[1]) < 2:
        raise ValueError(f"`MultiObserverStructure` needs >= 2 variables, got {int(ext_b.shape[1])}.")
    return ext_b, ext_units, resolved_var_names


def finalize_structural_sem(est: "MultiObserverStructure") -> None:
    """Populate topological `causal_order_`, SEM `structural_weights_`, `effect_matrix_`, and `edges_`."""
    p = len(est.variable_names_)
    adj = est.adjacency_
    has_undirected = bool(np.any((adj == 1) & (adj.T == 1)))

    if not has_undirected and p >= 1:
        indeg = np.sum(adj, axis=0).astype(int)
        queue = [i for i in range(p) if indeg[i] == 0]
        order: list[int] = []
        while queue:
            u = queue.pop(0)
            order.append(u)
            for v in range(p):
                if adj[u, v] == 1:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        queue.append(v)
        if len(order) == p:
            est.fully_directed_ = True
            est.causal_order_ = tuple(est.variable_names_[i] for i in order)
            b_mat = np.zeros((p, p), dtype=np.float64)
            innov_var = np.zeros(p, dtype=np.float64)
            for j in range(p):
                parents = [i for i in range(p) if adj[i, j] == 1]
                if not parents:
                    innov_var[j] = float(est.clean_cov_[j, j])
                else:
                    c_pp = est.clean_cov_[np.ix_(parents, parents)]
                    vals, vecs = np.linalg.eigh(0.5 * (c_pp + c_pp.T))
                    c_pp_inv = (vecs * (1.0 / np.maximum(vals, 1e-10))[None, :]) @ vecs.T
                    c_jp = est.clean_cov_[j, parents]
                    beta = c_jp @ c_pp_inv
                    b_mat[j, parents] = beta
                    innov_var[j] = max(1e-10, float(est.clean_cov_[j, j] - beta @ c_jp))
            est.structural_weights_ = b_mat
            est.innovation_var_ = innov_var
            est.effect_matrix_ = np.linalg.inv(np.eye(p, dtype=np.float64) - b_mat).T
        else:
            est.fully_directed_ = False
            est.causal_order_ = None
            est.structural_weights_ = None
            est.innovation_var_ = None
            est.effect_matrix_ = None
    else:
        est.fully_directed_ = False
        est.causal_order_ = None
        est.structural_weights_ = None
        est.innovation_var_ = None
        est.effect_matrix_ = None

    std_z = np.sqrt(np.maximum(1e-12, np.diag(est.clean_cov_)))
    edge_list: list[EdgeConnection] = []
    for i in range(p):
        for j in range(i + 1, p):
            if adj[i, j] == 0 and adj[j, i] == 0:
                continue
            pc = float(est.partial_corr_[i, j])
            if adj[i, j] == 1 and adj[j, i] == 0:
                w = float(est.structural_weights_[j, i]) if est.structural_weights_ is not None else None
                sw = float(w * std_z[i] / std_z[j]) if w is not None else None
                edge_list.append(
                    EdgeConnection(
                        source=est.variable_names_[i],
                        target=est.variable_names_[j],
                        directed=True,
                        partial_corr=pc,
                        structural_weight=w,
                        standardized_weight=sw,
                    )
                )
            elif adj[j, i] == 1 and adj[i, j] == 0:
                w = float(est.structural_weights_[i, j]) if est.structural_weights_ is not None else None
                sw = float(w * std_z[j] / std_z[i]) if w is not None else None
                edge_list.append(
                    EdgeConnection(
                        source=est.variable_names_[j],
                        target=est.variable_names_[i],
                        directed=True,
                        partial_corr=pc,
                        structural_weight=w,
                        standardized_weight=sw,
                    )
                )
            else:
                edge_list.append(
                    EdgeConnection(
                        source=est.variable_names_[i],
                        target=est.variable_names_[j],
                        directed=False,
                        partial_corr=pc,
                        structural_weight=None,
                        standardized_weight=None,
                    )
                )
    edge_list.sort(key=lambda e: abs(e.partial_corr), reverse=True)
    est.edges_ = tuple(edge_list)


def format_structure_summary(est: "MultiObserverStructure") -> str:
    """Format a human- and agent-readable summary of `MultiObserverStructure`."""
    if est.calculus_ is None:
        return "MultiObserverStructure(unfitted)"
    orient_str = (
        f"DAG identified via {', '.join(est.orientation_sources_)}"
        if est.fully_directed_
        else (
            f"CPDAG (partial orientation via {', '.join(est.orientation_sources_)})"
            if est.orientation_sources_
            else "Undirected Markov equivalence class (no symmetry-breaker active)"
        )
    )
    lines = [
        f"MultiObserverStructure(P={len(est.variable_names_)}, k={est.calculus_.k_}, "
        f"M_eff={est.calculus_.audit_.m_eff if est.calculus_.audit_ else '?'}/{len(est.calculus_.observer_names_)}, "
        f"alpha={est.alpha:.3g}): {orient_str}"
    ]
    if not est.edges_:
        lines.append("  (no direct connections significant at alpha)")
    for e in est.edges_:
        arrow = "->" if e.directed else "--"
        w_str = f", structural_slope={e.structural_weight:+.4f}" if e.structural_weight is not None else ""
        lines.append(f"  {e.source} {arrow} {e.target}  (partial_corr={e.partial_corr:+.3f}{w_str})")
    return "\n".join(lines)


def save_structure_npz(est: "MultiObserverStructure", path: Union[str, Path]) -> Path:
    """Persist fitted `MultiObserverStructure` to a pickle-free `.npz` archive and return its `Path`."""
    if est.calculus_ is None:
        raise RuntimeError("Cannot serialize an unfitted `MultiObserverStructure`.")
    calc_meta, arrays = pack_calculus_state(est.calculus_, prefix="calc_")
    arrays["reliabilities"] = np.asarray(est.reliabilities_, dtype=np.float64)
    arrays["var_mean"] = np.asarray(est.var_mean_, dtype=np.float64)
    arrays["var_loading"] = np.asarray(est.var_loading_, dtype=np.float64)
    arrays["clean_mean"] = np.asarray(est.clean_mean_, dtype=np.float64)
    arrays["clean_cov"] = np.asarray(est.clean_cov_, dtype=np.float64)
    arrays["clean_corr"] = np.asarray(est.clean_corr_, dtype=np.float64)
    arrays["precision"] = np.asarray(est.precision_, dtype=np.float64)
    arrays["partial_corr"] = np.asarray(est.partial_corr_, dtype=np.float64)
    arrays["skeleton"] = np.asarray(est.skeleton_, dtype=bool).astype(np.uint8)
    arrays["adjacency"] = np.asarray(est.adjacency_, dtype=np.int8)

    compat_orient = est.mode if est.mode in ("auto", "none", "invariance", "lingam") else "auto"
    meta: dict[str, object] = {
        "model_type": "MultiObserverStructure",
        "version": 1,
        "k": est.k,
        "k_candidates": list(est.k_candidates) if est.k_candidates is not None else None,
        "alpha": est.alpha,
        "alpha_ci": est.alpha,
        "max_cond_set": est.max_cond_set,
        "mode": est.mode,
        "orientation": compat_orient,
        "lingam_threshold": est.lingam_threshold,
        "invariance_threshold": est.invariance_threshold,
        "reference_observer": est.reference_observer,
        "reference_witness": est.reference_observer,
        "reference_observer_": est.reference_observer_,
        "sparsity_alpha": est.sparsity_alpha,
        "sparsity_alpha_": est.sparsity_alpha_,
        "edge_threshold": est.edge_threshold,
        "ebic_gamma": est.ebic_gamma,
        "max_dim": est.max_dim,
        "n_iter": est.n_iter,
        "reg": est.reg,
        "student_t_df": est.student_t_df,
        "nan_policy": est.nan_policy,
        "has_external_variables_": est.has_external_variables_,
        "variable_names_": list(est.variable_names_),
        "units_": serialize_unit_tuple(est.units_),
        "orientation_sources_": list(est.orientation_sources_),
        "calc_meta": calc_meta,
    }
    arrays["__meta_utf8__"] = np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
    out_path = Path(path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_name(out_path.name + ".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), **arrays)
    return out_path


def load_structure_npz(
    cls: type["MultiObserverStructure"],
    path: Union[str, Path],
    *,
    device: Optional[Any] = None,
    dtype: Optional[Any] = None,
) -> "MultiObserverStructure":
    """Load a `MultiObserverStructure` or legacy `MultiWitnessStructure` `.npz` archive onto `device`."""
    with np.load(str(path), allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8"))
        if meta.get("model_type") not in ("MultiObserverStructure", "MultiWitnessStructure"):
            raise ValueError(f"Expected MultiObserverStructure archive, got {meta.get('model_type')!r}.")

        ref_obs = meta.get("reference_observer", meta.get("reference_witness", None))
        k_cands: Optional[Sequence[int]] = meta.get("k_candidates", None)  # type: ignore[assignment]
        eff_dtype = "float64" if dtype is None else dtype

        obj = cls(
            k=meta.get("k", None),  # type: ignore[arg-type]
            alpha=float(meta.get("alpha", meta.get("alpha_ci", 0.01))),
            max_cond_set=int(meta.get("max_cond_set", 3)),
            mode=str(meta.get("mode", meta.get("orientation", "auto"))),
            lingam_threshold=(
                float(meta["lingam_threshold"]) if meta.get("lingam_threshold") is not None else None
            ),
            invariance_threshold=(
                float(meta["invariance_threshold"]) if meta.get("invariance_threshold") is not None else None
            ),
            reference_observer=(str(ref_obs) if ref_obs is not None else None),
            k_candidates=k_cands,
            max_dim=meta.get("max_dim", "auto"),  # type: ignore[arg-type]
            n_iter=int(meta.get("n_iter", 40)),
            reg=float(meta.get("reg", 1e-4)),
            student_t_df=meta.get("student_t_df", None),  # type: ignore[arg-type]
            nan_policy=str(meta.get("nan_policy", "raise")),
            device=device,
            dtype=dtype,
            sparsity_alpha=meta.get("sparsity_alpha", "auto"),  # type: ignore[arg-type]
            edge_threshold=meta.get("edge_threshold", None),  # type: ignore[arg-type]
            ebic_gamma=float(meta.get("ebic_gamma", 0.25)),
        )
        calc_meta_raw = meta.get("calc_meta", meta.get("calc"))
        if not isinstance(calc_meta_raw, Mapping):
            raise ValueError("Structure archive missing `calc_meta`.")
        calc = unpack_calculus_state(calc_meta_raw, npz, prefix="calc_", device=device, dtype=eff_dtype)
        calc.device = device
        obj.calculus_ = calc
        ref_fit = meta.get("reference_observer_", ref_obs)
        obj.reference_observer_ = str(ref_fit) if ref_fit is not None else None
        obj.k_ = calc.k_
        obj.k_cv_scores_ = dict(calc.k_cv_scores_)
        obj.audit_ = calc.audit_
        obj.sparsity_alpha_ = float(meta.get("sparsity_alpha_", 0.0))
        obj.has_external_variables_ = bool(meta.get("has_external_variables_", False))
        obj.variable_names_ = tuple(str(x) for x in meta["variable_names_"])  # type: ignore[union-attr]
        obj.units_ = deserialize_unit_tuple(meta["units_"])  # type: ignore[arg-type]
        obj.orientation_sources_ = tuple(str(x) for x in meta.get("orientation_sources_", ()))  # type: ignore[union-attr]
        obj.reliabilities_ = np.asarray(npz["reliabilities"], dtype=np.float64)
        obj.var_mean_ = np.asarray(npz["var_mean"], dtype=np.float64)
        obj.var_loading_ = np.asarray(npz["var_loading"], dtype=np.float64)
        obj.clean_mean_ = np.asarray(npz["clean_mean"], dtype=np.float64)
        obj.clean_cov_ = np.asarray(npz["clean_cov"], dtype=np.float64)
        obj.clean_corr_ = np.asarray(npz["clean_corr"], dtype=np.float64)
        obj.precision_ = np.asarray(npz["precision"], dtype=np.float64)
        obj.partial_corr_ = np.asarray(npz["partial_corr"], dtype=np.float64)
        obj.skeleton_ = np.asarray(npz["skeleton"], dtype=np.uint8).astype(bool)
        obj.adjacency_ = np.asarray(npz["adjacency"], dtype=np.int8)
        finalize_structural_sem(obj)
        return obj
