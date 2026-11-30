"""Core 6-Mode Observer Engine (`ObserverStudy`, `ObserverModel`, Solo Glasses, & Cross-Observer Translation)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from multiobserver import MinimalCoreAlgebra, SinkScrubber
from multiobserver.backend import NumPyBackend
from multiobserver.units import Log1p, Periodic, collapse_target_std, decode_observer_matrix

from .backend import ObserverDispatcher
from .checks import (
    apply_observer_merges,
    compute_split_ood_scores,
    prepare_observer_arrays,
    prune_synced_observers,
    run_v00_raw_data_hygiene,
    run_v01_alignment,
    run_v02_split_clock,
    run_v03_units_seam,
    run_v04_sink_scrub,
    run_v05_group_roles,
    run_v06_observer_independence,
    run_v07_overid_falsification,
    run_v08_confounder_joint,
    run_v09_harmonic_readout,
    run_v10_student_t_tails,
    run_v11_baselines,
    run_v12_calibration_ood_fallback,
    run_v13_export_parity,
)
from .checks.hygiene import has_any_nan, is_sparse_matrix
from .cv import (
    eval_classification_metrics,
    eval_regression_metrics,
    make_cv_splits,
    make_leak_free_split,
)
from .geometry import analyze_latent_geometry
from .spec import (
    BackendChoice,
    ObserverDeck,
    ObserverRecipe,
    ObserverReport,
    StudySpec,
    ValidityCheck,
    parse_unit_spec,
)


def _mod_finite(arr: np.ndarray, period: float) -> np.ndarray:
    if not np.isnan(arr).any():
        return np.mod(arr, period)
    out = arr.copy()
    fin = np.isfinite(out)
    out[fin] = np.mod(out[fin], period)
    return out


def _canonicalize_periodic(observers: dict[str, Any], units_spec: dict[str, str | list[str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for nm, arr in observers.items():
        if is_sparse_matrix(arr):
            out[nm] = arr
            continue
        u = units_spec.get(nm, "linear")
        if u == "deg":
            out[nm] = _mod_finite(arr, 360.0)
        elif u == "rad":
            out[nm] = _mod_finite(arr, 2.0 * np.pi)
        elif isinstance(u, str) and u.startswith("periodic:"):
            out[nm] = _mod_finite(arr, float(u.split(":", 1)[1]))
        elif isinstance(u, list):
            cp = arr.copy()
            for j, uj in enumerate(u):
                if uj == "deg":
                    cp[:, j] = _mod_finite(cp[:, j], 360.0)
                elif uj == "rad":
                    cp[:, j] = _mod_finite(cp[:, j], 2.0 * np.pi)
                elif isinstance(uj, str) and uj.startswith("periodic:"):
                    cp[:, j] = _mod_finite(cp[:, j], float(uj.split(":", 1)[1]))
            out[nm] = cp
        else:
            out[nm] = arr
    return out


def _resolve_merged_units(
    merged_obs: dict[str, np.ndarray],
    merged_cliques: dict[str, list[str]],
    raw_units: dict[str, str | list[str]],
    raw_obs: dict[str, np.ndarray],
) -> tuple[dict[str, str | list[str]], dict[str, Any]]:
    locked_units: dict[str, str | list[str]] = {}
    mw_units: dict[str, Any] = {}
    for nm in merged_obs:
        if nm in merged_cliques:
            ch_u: list[str] = []
            for m in merged_cliques[nm]:
                um = raw_units.get(m, "linear")
                dm = raw_obs[m].shape[1]
                ch_u.extend(um if isinstance(um, list) else [um] * dm)
            if len(set(ch_u)) == 1:
                locked_units[nm] = ch_u[0]
                mw_units[nm] = parse_unit_spec(ch_u[0])
            else:
                locked_units[nm] = ch_u
                mw_units[nm] = [parse_unit_spec(u) for u in ch_u]
        else:
            us = raw_units.get(nm, "linear")
            locked_units[nm] = us
            mw_units[nm] = [parse_unit_spec(u) for u in us] if isinstance(us, list) else parse_unit_spec(us)
    return locked_units, mw_units


def _resolve_merged_channels(
    merged_obs: dict[str, np.ndarray],
    merged_cliques: dict[str, list[str]],
    raw_channels: dict[str, list[str]],
    raw_obs: dict[str, np.ndarray],
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for nm, arr in merged_obs.items():
        if nm in merged_cliques:
            ch: list[str] = []
            for m in merged_cliques[nm]:
                ch.extend(raw_channels.get(m) or [f"{m}[{j}]" for j in range(raw_obs[m].shape[1])])
            out[nm] = ch
        else:
            out[nm] = raw_channels.get(nm) or [f"{nm}[{j}]" for j in range(arr.shape[1])]
    return out


def _infer_task_from_mode(mode: str, y: Any | None) -> str:
    if mode in ("calibrate", "translate"):
        return "unsupervised"
    if mode in ("regression", "classification", "structure", "dynamics"):
        return mode
    # mode == "predict"
    if y is None:
        return "unsupervised"
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] > 1:
        return "regression"
    flat = arr.ravel()
    if flat.dtype.kind not in ("i", "u", "f"):
        return "classification"
    if flat.dtype.kind in ("i", "u") and np.unique(flat).size <= 12:
        return "classification"
    return "regression"


def _expand_auto_split_dict(observers: dict[str, Any], src_name: str | None) -> dict[str, Any]:
    """Expand a single wide source matrix `src_name` into 3 disjoint interleaved panels (`0::3`, `1::3`, `2::3`)."""
    if not src_name or src_name not in observers or f"{src_name}_p1" in observers:
        return observers
    mat = observers[src_name]
    out = {k: v for k, v in observers.items() if k != src_name}
    for i in range(3):
        out[f"{src_name}_p{i + 1}"] = mat[:, i::3]
    return out


def _int_dim(arr: Any, u: str | list[str]) -> int:
    def _is_p(tok: str) -> bool:
        return tok in ("deg", "rad") or (isinstance(tok, str) and tok.startswith("periodic:"))

    if isinstance(u, list):
        return sum(2 if _is_p(tok) else 1 for tok in u)
    return arr.shape[1] * (2 if _is_p(u) else 1)


@dataclass
class ObserverPrediction:
    """Calibrated prediction with 95% Mondrian intervals and 2-axis OOD alerts."""

    mean: np.ndarray
    raw_std: np.ndarray
    half_width: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    regime_ood: np.ndarray
    conflict_ood: np.ndarray
    regime_flag: np.ndarray
    conflict_flag: np.ndarray
    class_probs: np.ndarray | None = None
    class_labels: list[str] | None = None


@dataclass
class ObserverTranslation:
    """Cross-observer translation output `h_O -> h_target ± std`."""

    target_observer: str
    source_observers: list[str]
    predicted: np.ndarray
    std: np.ndarray
    lower_95: np.ndarray
    upper_95: np.ndarray
    regime_ood: np.ndarray
    conflict_ood: np.ndarray
    channel_names: list[str]


def _decode_from_calculus(
    calc: Any,
    target_observer: str,
    s_mean: np.ndarray,
    s_cov: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map fused latent state `(N, K)` back into `target_observer`'s native channel coordinates & std."""
    idx = calc._name_to_idx[target_observer]
    A_t = np.asarray(calc.A_[idx], dtype=np.float64)
    mu_t = np.asarray(calc.means_[idx], dtype=np.float64)
    psi_w = np.asarray(calc.psi_W_[idx], dtype=np.float64)
    psi_b_list = getattr(calc, "psi_B_", None)
    psi_t = psi_w + np.asarray(psi_b_list[idx], dtype=np.float64) if psi_b_list is not None else psi_w

    pred_int = mu_t[None, :] + s_mean @ A_t.T  # (N, D_comp)
    if s_cov is not None:
        if s_cov.ndim == 2:
            lat_var = np.broadcast_to(np.einsum("dj,jk,dk->d", A_t, s_cov, A_t)[None, :], pred_int.shape)
        else:
            lat_var = np.einsum("dj,njk,dk->nd", A_t, s_cov, A_t)
        var_int = np.maximum(lat_var + psi_t[None, :], 1e-12)
    else:
        var_int = np.broadcast_to(np.maximum(psi_t, 1e-12)[None, :], pred_int.shape).copy()

    comps = getattr(calc, "_compressors", None)
    vc = comps[idx] if (comps is not None and idx < len(comps)) else None
    if vc is not None:
        # Lift from compressed SVD subspace back to full encoded space
        pred_enc = vc.mu0[None, :] + (pred_int @ vc.V_r.T) * vc.sc0[None, :]
        std_enc = np.sqrt(np.maximum((var_int @ (vc.V_r.T ** 2)) * (vc.sc0[None, :] ** 2), 1e-12))
    else:
        pred_enc = pred_int
        std_enc = np.sqrt(var_int)

    units_t = calc.units_[target_observer]
    if any(isinstance(u, (Periodic, Log1p)) for u in units_t):
        nb = NumPyBackend()
        pred_nat = decode_observer_matrix(nb, pred_enc, units_t)
        std_nat = collapse_target_std(nb, pred_enc, std_enc, units_t)
        return pred_nat, std_nat

    return pred_enc, std_enc


class ObserverModel:
    """Production scientific model produced by ``ObserverStudy.fit()`` or ``ObserverRecipe.fit()``.

    Supports all 6 scientific operations from a single calibrated object:
      - ``infer_latent``: shared latent coordinates + 2-axis OOD
      - ``predict``: calibrated predictions with 95% Mondrian intervals + solo-observer fallback
      - ``translate``: cross-observer translation (`Observer A -> Observer B`)
      - ``denoise``: Solo Glasses Wiener self-denoising or full multi-observer denoising
      - ``intervene``: Pearl `do()` vs observational queries (in `structure` mode)
      - ``forecast``: Kalman/RTS smoothing + future trajectory forecasting (in `dynamics` mode)
    """

    def __init__(
        self,
        recipe: ObserverRecipe,
        dispatcher: ObserverDispatcher,
        estimator: Any,
        calculus_estimator: Any,
        scrubbers: dict[str, SinkScrubber],
        *,
        minimal_core: MinimalCoreAlgebra | None = None,
        raw_observer_dims: dict[str, int] | None = None,
        class_labels: list[str] | None = None,
    ) -> None:
        self.recipe = recipe
        self.dispatcher = dispatcher
        self.estimator = estimator
        self.calculus_estimator = calculus_estimator
        self.scrubbers = scrubbers
        self.minimal_core = minimal_core
        self.raw_observer_dims: dict[str, int] = dict(raw_observer_dims or recipe.observer_dims or {})
        self.class_labels = class_labels or recipe.class_labels

    def _preprocess_subset(
        self,
        observers: dict[str, Any],
        *,
        observed: list[str] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        cleaned, _, _ = prepare_observer_arrays(observers, nan_policy=self.recipe.nan_policy)
        if self.recipe.auto_split_source:
            cleaned = _expand_auto_split_dict(cleaned, self.recipe.auto_split_source)
            if observed is not None and self.recipe.auto_split_source in observed:
                src_s = self.recipe.auto_split_source
                observed = [o for o in observed if o != src_s] + [f"{src_s}_p1", f"{src_s}_p2", f"{src_s}_p3"]
        if self.recipe.dropped_observers:
            drop_set = set(self.recipe.dropped_observers)
            kept = {k: v for k, v in cleaned.items() if k not in drop_set}
            if kept:
                cleaned = kept
        for nm, sc in self.scrubbers.items():
            if nm in cleaned and not is_sparse_matrix(cleaned[nm]) and not has_any_nan(cleaned[nm]):
                cleaned[nm] = sc.transform(cleaned[nm])

        obs_set = set(cleaned.keys()) if observed is None else set(observed)
        n_rows = next(iter(cleaned.values())).shape[0]
        merged: dict[str, np.ndarray] = {}
        partial_clique = False

        for o_locked in self.recipe.observer_order:
            if o_locked in self.recipe.merged_cliques:
                members = self.recipe.merged_cliques[o_locked]
                present = [m for m in members if m in cleaned and m in obs_set]
                if len(present) == len(members):
                    blks = [cleaned[m] for m in members]
                    if any(is_sparse_matrix(b) for b in blks):
                        from scipy import sparse

                        merged[o_locked] = sparse.hstack(
                            [b if is_sparse_matrix(b) else sparse.csr_matrix(b) for b in blks], format="csr"
                        )
                    else:
                        merged[o_locked] = np.hstack(blks)
                elif present:
                    blocks: list[np.ndarray] = []
                    ok = True
                    for m in members:
                        if m in cleaned and m in obs_set:
                            bm = cleaned[m]
                            blocks.append(np.asarray(bm.toarray(), dtype=np.float64) if is_sparse_matrix(bm) else bm)
                        else:
                            dm = cleaned[m].shape[1] if m in cleaned else self.raw_observer_dims.get(m)
                            if dm is None:
                                ok = False
                                break
                            blocks.append(np.full((n_rows, int(dm)), np.nan, dtype=np.float64))
                    if ok:
                        merged[o_locked] = np.hstack(blocks)
                        partial_clique = True
            elif o_locked in cleaned and o_locked in obs_set:
                merged[o_locked] = cleaned[o_locked]

        if not merged:
            raise ValueError(
                f"No calibrated observers found in {sorted(obs_set)} "
                f"(expected at least one of {self.recipe.observer_order})."
            )
        return _canonicalize_periodic(merged, self.recipe.units), partial_clique

    def infer_latent(
        self,
        observers: dict[str, Any],
        *,
        observed: list[str] | None = None,
        batch_groups: Any | None = None,
        align_groups: bool | None = None,
    ) -> dict[str, np.ndarray]:
        """Extract fused shared latent state `hat_s(x)`, posterior std, and 2-axis OOD diagnostics."""
        sub, partial = self._preprocess_subset(observers, observed=observed)
        eff_nan: Any = "marginalize" if partial else self.recipe.nan_policy
        has_hier = (
            getattr(self.calculus_estimator, "psi_B_", None) is not None
            or getattr(self.calculus_estimator, "_psi_B_t", None) is not None
        )
        bg_list = (
            np.asarray(batch_groups).tolist()
            if (self.recipe.use_batch_groups and has_hier and batch_groups is not None)
            else None
        )
        ug = False if bg_list is not None else bool(self.recipe.use_batch_groups or has_hier)
        reg_ood, conf_ood = compute_split_ood_scores(
            self.dispatcher, self.calculus_estimator, sub, observed=list(sub.keys()), groups=bg_list, ungrouped=ug, nan_policy=eff_nan
        )
        use_align = bool(self.recipe.align_batch_frames) if align_groups is None else bool(align_groups)
        if use_align and hasattr(self.calculus_estimator, "infer_aligned"):
            inf = self.calculus_estimator.infer_aligned(sub, groups=bg_list, nan_policy=eff_nan)
        else:
            inf = self.calculus_estimator.infer(sub, groups=bg_list, ungrouped=ug, nan_policy=eff_nan)
        lat = self.dispatcher.to_numpy(inf.latent)
        std = self.dispatcher.to_numpy(inf.std)
        if std.shape[0] == 1 and lat.shape[0] > 1:
            std = np.tile(std, (lat.shape[0], 1))
        return {
            "latent": lat,
            "std": std,
            "regime_ood": reg_ood,
            "conflict_ood": conf_ood,
            "regime_flag": reg_ood > self.recipe.regime_ood_threshold,
            "conflict_flag": conf_ood > self.recipe.conflict_ood_threshold,
        }

    def predict(
        self,
        observers: dict[str, Any],
        *,
        observed: list[str] | None = None,
        batch_groups: Any | None = None,
        baseline_prior: Any | None = None,
    ) -> ObserverPrediction:
        """Predict with Mondrian-calibrated 95% intervals, zero-retraining subset fallback, and 2-axis OOD flags."""
        sub, partial = self._preprocess_subset(observers, observed=observed)
        eff_nan: Any = "marginalize" if partial else self.recipe.nan_policy
        has_hier = (
            getattr(self.calculus_estimator, "psi_B_", None) is not None
            or getattr(self.calculus_estimator, "_psi_B_t", None) is not None
        )
        bg_list = (
            np.asarray(batch_groups).tolist()
            if (self.recipe.use_batch_groups and has_hier and batch_groups is not None)
            else None
        )
        ug = False if bg_list is not None else bool(self.recipe.use_batch_groups or has_hier)
        reg_ood, conf_ood = compute_split_ood_scores(
            self.dispatcher, self.calculus_estimator, sub, observed=list(sub.keys()), groups=bg_list, ungrouped=ug, nan_policy=eff_nan
        )
        reg_flag = reg_ood > self.recipe.regime_ood_threshold
        conf_flag = conf_ood > self.recipe.conflict_ood_threshold

        if self.recipe.resolved_task == "regression":
            pred = self.estimator.predict(sub, groups=bg_list, ungrouped=ug, nan_policy=eff_nan)
            mean = self.dispatcher.to_numpy(pred.mean)
            std = self.dispatcher.to_numpy(pred.std)
            if mean.ndim == 1:
                mean, std = mean[:, None], std[:, None]
            if self.recipe.use_baseline_prior and baseline_prior is not None:
                bp = np.asarray(baseline_prior, dtype=np.float64)
                if bp.ndim == 1:
                    bp = bp[:, None]
                mean = mean + bp
            eff_std = np.maximum(std, 1e-6)
            bins = np.digitize(reg_ood, self.recipe.mondrian_edges)
            q_mult = np.array([self.recipe.mondrian_quantiles[min(i, len(self.recipe.mondrian_quantiles) - 1)] for i in bins])[:, None]
            hw = q_mult * eff_std
            return ObserverPrediction(
                mean=mean,
                raw_std=std,
                half_width=hw,
                lower_95=mean - hw,
                upper_95=mean + hw,
                regime_ood=reg_ood,
                conflict_ood=conf_ood,
                regime_flag=reg_flag,
                conflict_flag=conf_flag,
            )

        if self.recipe.resolved_task == "classification":
            clf = self.estimator.predict_proba(sub, groups=bg_list, ungrouped=ug, nan_policy=eff_nan)
            probs = self.dispatcher.to_numpy(clf.probs)
            labels = self.dispatcher.to_numpy(clf.pred)
            unc = 1.0 - np.max(probs, axis=1, keepdims=True)
            return ObserverPrediction(
                mean=labels[:, None],
                raw_std=unc,
                half_width=unc,
                lower_95=probs,
                upper_95=probs,
                regime_ood=reg_ood,
                conflict_ood=conf_ood,
                regime_flag=reg_flag,
                conflict_flag=conf_flag,
                class_probs=probs,
                class_labels=self.class_labels,
            )

        lat_res = self.infer_latent(observers, observed=observed, batch_groups=batch_groups)
        hw = 1.96 * lat_res["std"]
        return ObserverPrediction(
            mean=lat_res["latent"],
            raw_std=lat_res["std"],
            half_width=hw,
            lower_95=lat_res["latent"] - hw,
            upper_95=lat_res["latent"] + hw,
            regime_ood=lat_res["regime_ood"],
            conflict_ood=lat_res["conflict_ood"],
            regime_flag=lat_res["regime_flag"],
            conflict_flag=lat_res["conflict_flag"],
        )

    def translate(
        self,
        observers: dict[str, Any],
        *,
        to: str,
        observed: list[str] | None = None,
        batch_groups: Any | None = None,
    ) -> ObserverTranslation:
        """Translate any subset of observers directly into `to`'s measurement space with 95% intervals."""
        target = to
        if target not in self.recipe.observer_order:
            # Resolve clique member name -> merged block name
            for merged_nm, members in self.recipe.merged_cliques.items():
                if target in members:
                    target = merged_nm
                    break
        if target not in self.recipe.observer_order:
            raise KeyError(f"Unknown target observer {to!r}; available: {self.recipe.observer_order}")

        sub, partial = self._preprocess_subset(observers, observed=observed)
        # Drop target itself if other observers are present so translation is genuinely cross-observer
        src_keys = [k for k in sub.keys() if k != target] or list(sub.keys())
        src_sub = {k: sub[k] for k in src_keys}
        eff_nan: Any = "marginalize" if partial else self.recipe.nan_policy
        has_hier = getattr(self.calculus_estimator, "psi_B_", None) is not None
        bg_list = (
            np.asarray(batch_groups).tolist()
            if (self.recipe.use_batch_groups and has_hier and batch_groups is not None)
            else None
        )
        ug = False if bg_list is not None else bool(self.recipe.use_batch_groups or has_hier)

        reg_ood, conf_ood = compute_split_ood_scores(
            self.dispatcher, self.calculus_estimator, src_sub, observed=src_keys, groups=bg_list, ungrouped=ug, nan_policy=eff_nan
        )

        # Use exact dense-Psi_m MinimalCoreAlgebra when available, linear, and finite!
        use_mc = (
            self.minimal_core is not None
            and not partial
            and all(k in self.minimal_core.A_ for k in src_keys)
            and target in self.minimal_core.A_
            and all(not is_sparse_matrix(src_sub[k]) and not has_any_nan(src_sub[k]) for k in src_keys)
            and self.recipe.units.get(target, "linear") == "linear"
            and all(self.recipe.units.get(k, "linear") == "linear" for k in src_keys)
        )
        if use_mc:
            assert self.minimal_core is not None
            fused = self.minimal_core.fuse(src_sub)
            pred = self.minimal_core.mu_[target][None, :] + fused.state @ self.minimal_core.A_[target].T
            cov_y = self.minimal_core.A_[target] @ fused.posterior_cov @ self.minimal_core.A_[target].T + self.minimal_core.Psi_[target]
            sd = np.sqrt(np.maximum(np.diag(cov_y), 1e-12))
            std_mat = np.broadcast_to(sd[None, :], pred.shape).copy()
        else:
            inf = self.calculus_estimator.infer(src_sub, groups=bg_list, ungrouped=ug, nan_policy=eff_nan)
            s_hat = self.dispatcher.to_numpy(inf.latent)
            s_cov = getattr(inf, "cov", None)
            s_cov_np = self.dispatcher.to_numpy(s_cov) if s_cov is not None else None
            pred, std_mat = _decode_from_calculus(self.calculus_estimator, target, s_hat, s_cov_np)

        ch_names = self.recipe.channel_names.get(target) or [f"{target}[{j}]" for j in range(pred.shape[1])]
        return ObserverTranslation(
            target_observer=target,
            source_observers=src_keys,
            predicted=pred,
            std=std_mat,
            lower_95=pred - 1.96 * std_mat,
            upper_95=pred + 1.96 * std_mat,
            regime_ood=reg_ood,
            conflict_ood=conf_ood,
            channel_names=ch_names,
        )

    def denoise(
        self,
        observers: dict[str, Any],
        *,
        solo: bool = True,
        batch_groups: Any | None = None,
    ) -> dict[str, np.ndarray]:
        """Denoise each observer using its calibrated Solo Glasses (`solo=True`) or full consensus (`solo=False`)."""
        src_s = self.recipe.auto_split_source
        reassemble_split = bool(src_s and src_s in observers and f"{src_s}_p1" not in observers)
        sub, partial = self._preprocess_subset(observers)
        eff_nan: Any = "marginalize" if partial else self.recipe.nan_policy
        has_hier = getattr(self.calculus_estimator, "psi_B_", None) is not None
        bg_list = (
            np.asarray(batch_groups).tolist()
            if (self.recipe.use_batch_groups and has_hier and batch_groups is not None)
            else None
        )
        ug = False if bg_list is not None else bool(self.recipe.use_batch_groups or has_hier)

        out: dict[str, np.ndarray] = {}
        if solo:
            for nm, arr in sub.items():
                if (
                    self.minimal_core is not None
                    and nm in self.minimal_core.P_
                    and not is_sparse_matrix(arr)
                    and not has_any_nan(arr)
                    and self.recipe.units.get(nm, "linear") == "linear"
                ):
                    out[nm] = self.minimal_core.denoise_solo(nm, arr)
                else:
                    inf = self.calculus_estimator.infer({nm: arr}, groups=bg_list, ungrouped=ug, nan_policy=eff_nan)
                    pred, _ = _decode_from_calculus(self.calculus_estimator, nm, self.dispatcher.to_numpy(inf.latent))
                    out[nm] = pred
        else:
            inf_all = self.calculus_estimator.infer(sub, groups=bg_list, ungrouped=ug, nan_policy=eff_nan)
            s_all = self.dispatcher.to_numpy(inf_all.latent)
            for nm in sub:
                pred, _ = _decode_from_calculus(self.calculus_estimator, nm, s_all)
                out[nm] = pred

        if reassemble_split and src_s is not None:
            p_keys = [f"{src_s}_p1", f"{src_s}_p2", f"{src_s}_p3"]
            if all(pk in out for pk in p_keys):
                p_arrs = [out.pop(pk) for pk in p_keys]
                d_tot = sum(int(a.shape[1]) for a in p_arrs)
                full = np.empty((p_arrs[0].shape[0], d_tot), dtype=np.float64)
                for i_p, pa in enumerate(p_arrs):
                    full[:, i_p::3] = pa
                out[src_s] = full
        return out

    def intervene(self, interventions: dict[str, float], *, do: bool = True) -> dict[str, Any]:
        """Run exact Pearl `do(factor = v)` vs observational `E[. | factor = v]` query (requires `structure` mode)."""
        if self.recipe.resolved_task != "structure":
            raise RuntimeError(f"intervene() requires mode='structure' (current mode={self.recipe.resolved_task!r}).")
        res = self.estimator.intervene(interventions, mode="do" if do else "conditional")
        means = self.dispatcher.to_numpy(res.mean).ravel()
        stds = self.dispatcher.to_numpy(res.std).ravel()
        return {
            "mode": "do" if do else "conditional",
            "intervened": list(res.intervened),
            "variables": [
                {"name": nm, "mean": round(float(m), 4), "std": round(float(s), 4)}
                for nm, m, s in zip(res.variable_names, means, stds)
            ],
            "ood_mahalanobis": round(float(np.asarray(res.ood_mahalanobis).ravel()[0]), 4),
        }

    def forecast(self, observers: dict[str, Any], *, horizon: int = 20, time: Any | None = None) -> dict[str, Any]:
        """RTS-smooth observed history and extrapolate `horizon` steps forward (requires `dynamics` mode)."""
        if self.recipe.resolved_task != "dynamics":
            raise RuntimeError(f"forecast() requires mode='dynamics' (current mode={self.recipe.resolved_task!r}).")
        sub, _ = self._preprocess_subset(observers)
        sm = self.estimator.smooth(sub)
        dt_val: float | None = None
        t_start: float | None = None
        if time is not None:
            t_arr = np.asarray(time, dtype=np.float64).ravel()
            if t_arr.size >= 2:
                diffs = np.diff(t_arr)
                pos = diffs[diffs > 0]
                if pos.size > 0:
                    dt_val = float(np.median(pos))
                t_start = float(t_arr[-1])
        fc = self.estimator.forecast(sub, horizon=int(horizon), dt=dt_val, t_start=t_start)
        return {
            "mode_used": str(fc.mode_used),
            "smooth_latent": self.dispatcher.to_numpy(sm.latent_mean).tolist(),
            "forecast_time": self.dispatcher.to_numpy(fc.time).tolist(),
            "forecast_latent_mean": self.dispatcher.to_numpy(fc.latent_mean).tolist(),
            "forecast_latent_std": self.dispatcher.to_numpy(fc.latent_std).tolist(),
            "forecast_observers": {
                k: {
                    "mean": self.dispatcher.to_numpy(v).tolist(),
                    "std": self.dispatcher.to_numpy(fc.observer_obs_std[k]).tolist(),
                }
                for k, v in fc.observer_mean.items()
            },
            "ood_mahalanobis": [round(float(x), 4) for x in self.dispatcher.to_numpy(fc.ood_mahalanobis).ravel()],
            "guard_radius": round(float(fc.guard_radius), 4),
        }

    def explain(
        self,
        *,
        target: str | int | None = None,
        target_index: int | None = None,
        class_label: str | int | None = None,
        contrast_from: str | int | None = None,
        top_k: int = 20,
    ) -> dict[str, Any]:
        """Rank native-unit channels across all observers driving a class contrast, target, or shared axis."""
        calc = self.calculus_estimator
        k_dim = int(calc.k_)
        task = self.recipe.resolved_task
        est = self.estimator

        delta_s: np.ndarray
        contrast_desc: str
        if task == "classification":
            classes = [str(c) for c in (getattr(est, "classes_", None) if getattr(est, "classes_", None) is not None else (self.class_labels or []))]
            if hasattr(est, "class_means_") and est.class_means_ is not None:
                c_means = np.asarray(est.class_means_, dtype=np.float64)
            elif hasattr(est, "c_y_") and est.c_y_ is not None and hasattr(est, "latent_proj_") and est.latent_proj_ is not None:
                cy_full = np.asarray(est.c_y_, dtype=np.float64)
                proj = np.asarray(est.latent_proj_, dtype=np.float64)
                d_proj = proj.shape[0]
                lin_part = cy_full[:, :d_proj].copy()
                if getattr(est, "wavevectors_", None) is not None:
                    wv = np.asarray(est.wavevectors_, dtype=np.float64)
                    m_wv = wv.shape[0]
                    if cy_full.shape[1] >= d_proj + 2 * m_wv:
                        lin_part = lin_part + (cy_full[:, d_proj + m_wv : d_proj + 2 * m_wv] @ wv)
                c_means = lin_part @ proj.T
            else:
                c_means = np.eye(max(2, len(classes)), k_dim, dtype=np.float64)

            cls_str = str(class_label) if class_label is not None else None
            tgt_str = str(target) if target is not None else None
            cf_str = str(contrast_from) if contrast_from is not None else None
            if cls_str is not None:
                if cls_str not in classes:
                    raise ValueError(f"Unknown class_label {class_label!r}; available classes: {classes}")
                pos_idx = classes.index(cls_str)
            elif tgt_str is not None and tgt_str in classes:
                pos_idx = classes.index(tgt_str)
            elif len(classes) == 2:
                pos_idx = 1
            else:
                norms = np.linalg.norm(c_means - c_means.mean(axis=0, keepdims=True), axis=1)
                pos_idx = int(np.argmax(norms))

            pos_lbl = classes[pos_idx] if pos_idx < len(classes) else f"class_{pos_idx}"
            if cf_str is not None:
                if cf_str not in classes:
                    raise ValueError(f"Unknown contrast_from {contrast_from!r}; available classes: {classes}")
                neg_idx = classes.index(cf_str)
                delta_s = c_means[pos_idx] - c_means[neg_idx]
                contrast_desc = f"{pos_lbl} vs {cf_str}"
            elif c_means.shape[0] == 2:
                other_idx = 1 - pos_idx
                other_lbl = classes[other_idx] if other_idx < len(classes) else f"class_{other_idx}"
                delta_s = c_means[pos_idx] - c_means[other_idx]
                contrast_desc = f"{pos_lbl} vs {other_lbl}"
            else:
                mask_oth = np.arange(c_means.shape[0]) != pos_idx
                ref = c_means[mask_oth].mean(axis=0) if np.any(mask_oth) else np.zeros(k_dim)
                delta_s = c_means[pos_idx] - ref
                contrast_desc = f"{pos_lbl} vs rest"
        elif task == "regression":
            tnames = self.recipe.target_names or ["target_0"]
            if target_index is not None:
                t_idx = max(0, min(int(target_index), len(tnames) - 1))
            elif isinstance(target, int) and not isinstance(target, bool):
                t_idx = max(0, min(target, len(tnames) - 1))
            elif isinstance(target, str):
                if target not in tnames:
                    raise ValueError(f"Unknown target {target!r}; available targets: {tnames}")
                t_idx = tnames.index(target)
            else:
                t_idx = 0
            tlbl = tnames[t_idx] if t_idx < len(tnames) else f"target_{t_idx}"
            if hasattr(est, "C_") and est.C_ is not None:
                c_mat = np.asarray(est.C_, dtype=np.float64)
                if c_mat.ndim == 1:
                    c_mat = c_mat[None, :]
                delta_s = c_mat[min(t_idx, c_mat.shape[0] - 1), :k_dim]
            elif hasattr(est, "readout_C_") and est.readout_C_ is not None:
                rc = np.asarray(est.readout_C_, dtype=np.float64)
                if rc.ndim == 1:
                    rc = rc[None, :]
                row_rc = rc[min(t_idx, rc.shape[0] - 1)]
                if hasattr(est, "latent_proj_") and est.latent_proj_ is not None:
                    proj = np.asarray(est.latent_proj_, dtype=np.float64)
                    d_proj = proj.shape[0]
                    grad_z = row_rc[:d_proj].copy()
                    if getattr(est, "wavevectors_", None) is not None:
                        wv = np.asarray(est.wavevectors_, dtype=np.float64)
                        m_wv = wv.shape[0]
                        if row_rc.size >= d_proj + 2 * m_wv:
                            grad_z = grad_z + (row_rc[d_proj + m_wv : d_proj + 2 * m_wv] @ wv)
                    delta_s = grad_z @ proj.T
                else:
                    delta_s = row_rc[:k_dim]
            else:
                delta_s = np.zeros(k_dim, dtype=np.float64)
                delta_s[0] = 1.0
            contrast_desc = f"target={tlbl}"
        else:
            info_w = np.zeros((k_dim, k_dim), dtype=np.float64)
            for idx_m in range(len(calc.A_)):
                am = np.asarray(calc.A_[idx_m], dtype=np.float64)
                pw = np.asarray(calc.psi_W_[idx_m], dtype=np.float64)
                pinv = np.where(np.isfinite(pw) & (pw > 0.0), 1.0 / pw, 0.0)
                info_w += am.T @ (am * pinv[:, None])
            evals, evecs = np.linalg.eigh(0.5 * (info_w + info_w.T))
            ax_in = target_index if target_index is not None else target
            ax_i = int(ax_in) if isinstance(ax_in, int) and not isinstance(ax_in, bool) and 0 <= int(ax_in) < k_dim else 0
            col_pick = max(0, evecs.shape[1] - 1 - ax_i)
            delta_s = evecs[:, col_pick]
            contrast_desc = f"shared_fisher_axis_{ax_i} (lambda={float(evals[col_pick]):.3f})"

        all_items: list[dict[str, Any]] = []
        per_obs: dict[str, list[dict[str, Any]]] = {}
        obs_directional: dict[str, dict[str, list[dict[str, Any]]]] = {}
        comps = getattr(calc, "_compressors", None)
        psi_b_l = getattr(calc, "psi_B_", None)
        sig_b = getattr(calc, "Sigma_B_", None)
        cov_s = np.eye(k_dim) + np.asarray(sig_b, dtype=np.float64) if (psi_b_l is not None and sig_b is not None) else None

        for obs_name in self.recipe.observer_order:
            idx = calc._name_to_idx[obs_name]
            a_m = np.asarray(calc.A_[idx], dtype=np.float64)
            psi_w = np.asarray(calc.psi_W_[idx], dtype=np.float64)
            if cov_s is not None and psi_b_l is not None:
                p_comp = np.maximum(np.einsum("di,ij,dj->d", a_m, cov_s, a_m), 0.0)
                psi_comp = np.maximum(psi_w + np.asarray(psi_b_l[idx], dtype=np.float64), 1e-12)
            else:
                p_comp = np.maximum(np.sum(a_m * a_m, axis=1), 0.0)
                psi_comp = np.maximum(psi_w, 1e-12)

            vc = comps[idx] if (comps is not None and idx < len(comps)) else None
            if vc is not None:
                a_nat = vc.lift_loadings(a_m)
                v2 = vc.V_r ** 2
                sc2 = vc.sc0 ** 2
                p_diag = np.maximum((v2 @ p_comp) * sc2, 0.0)
                psi_diag = np.maximum((v2 @ psi_comp) * sc2, 1e-12)
                shifts = a_nat @ delta_s
            else:
                p_diag, psi_diag, shifts = _collapse_periodic_channel_stats(
                    calc, obs_name, p_comp, psi_comp, a_m @ delta_s
                )
                assert shifts is not None

            tot_sd = np.sqrt(np.maximum(p_diag + psi_diag, 1e-12))
            std_eff = shifts / tot_sd
            snr_v = p_diag / psi_diag
            share_v = p_diag / np.maximum(p_diag + psi_diag, 1e-12)
            d_n = int(p_diag.shape[0])
            ch_list = self.recipe.channel_names.get(obs_name) or []
            cnames = ch_list if len(ch_list) == d_n else [f"{obs_name}[{j}]" for j in range(d_n)]

            obs_entries = [
                {
                    "observer": obs_name,
                    "channel": cnames[j],
                    "native_shift": round(float(shifts[j]), 5),
                    "standardized_effect": round(float(std_eff[j]), 5),
                    "abs_effect": round(float(abs(std_eff[j])), 5),
                    "snr": round(float(snr_v[j]), 4),
                    "common_share": round(float(share_v[j]), 4),
                }
                for j in range(d_n)
            ]
            obs_entries.sort(key=lambda r: (-r["abs_effect"], -abs(r["native_shift"])))
            cap_k = max(1, int(top_k))
            per_obs[obs_name] = obs_entries[:cap_k]
            pos_sorted = sorted([r for r in obs_entries if r["native_shift"] > 0], key=lambda r: (-r["standardized_effect"], -r["native_shift"]))[:cap_k]
            neg_sorted = sorted([r for r in obs_entries if r["native_shift"] < 0], key=lambda r: (r["standardized_effect"], r["native_shift"]))[:cap_k]
            obs_directional[obs_name] = {
                "top_channels": per_obs[obs_name],
                "top_positive": pos_sorted,
                "top_negative": neg_sorted,
            }
            all_items.extend(obs_entries)

        all_items.sort(key=lambda r: (-r["abs_effect"], -abs(r["native_shift"])))
        return {
            "study_name": self.recipe.study_name,
            "task": task,
            "contrast": contrast_desc,
            "k_shared": k_dim,
            "top_channels": all_items[: max(1, int(top_k))],
            "per_observer": per_obs,
            "observers": obs_directional,
        }


def _collapse_periodic_channel_stats(
    calc: Any,
    obs_name: str,
    p_comp: np.ndarray,
    psi_comp: np.ndarray,
    shifts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Collapse internal `(cos, sin)` pairs of `Periodic` units back into 1-per-raw-channel native stats."""
    from multiobserver import Periodic

    u_map = getattr(calc, "units_", None)
    u_seq = u_map.get(obs_name) if isinstance(u_map, dict) else None
    if not u_seq or not any(isinstance(u, Periodic) for u in u_seq):
        return p_comp, psi_comp, shifts
    expected_int = sum(2 if isinstance(u, Periodic) else 1 for u in u_seq)
    if expected_int != int(p_comp.shape[0]):
        return p_comp, psi_comp, shifts

    p_out: list[float] = []
    psi_out: list[float] = []
    sh_out: list[float] = []
    pos = 0
    for u in u_seq:
        if isinstance(u, Periodic):
            p_out.append(float(p_comp[pos] + p_comp[pos + 1]))
            psi_out.append(max(float(psi_comp[pos] + psi_comp[pos + 1]), 1e-12))
            if shifts is not None:
                sc_v, ss_v = float(shifts[pos]), float(shifts[pos + 1])
                mag = float(np.hypot(sc_v, ss_v)) * (float(u.period) / (2.0 * np.pi))
                sgn = 1.0 if (ss_v >= 0.0 if abs(ss_v) >= abs(sc_v) else sc_v >= 0.0) else -1.0
                sh_out.append(sgn * mag)
            pos += 2
        else:
            p_out.append(float(p_comp[pos]))
            psi_out.append(max(float(psi_comp[pos]), 1e-12))
            if shifts is not None:
                sh_out.append(float(shifts[pos]))
            pos += 1
    return (
        np.asarray(p_out, dtype=np.float64),
        np.asarray(psi_out, dtype=np.float64),
        np.asarray(sh_out, dtype=np.float64) if shifts is not None else None,
    )


def _compute_observer_snr(
    calc: Any,
    minimal_core: MinimalCoreAlgebra | None,
    recipe: ObserverRecipe,
) -> dict[str, dict[str, Any]]:
    """Compute per-observer common vs private variance and channel-level SNR."""
    out: dict[str, dict[str, Any]] = {}
    for nm in recipe.observer_order:
        ch_names = recipe.channel_names.get(nm) or []
        if minimal_core is not None and nm in minimal_core.P_:
            p_diag = np.maximum(np.diag(minimal_core.P_[nm]), 0.0)
            psi_diag = np.maximum(np.diag(minimal_core.Psi_[nm]), 1e-12)
        else:
            idx = calc._name_to_idx[nm]
            A_m = np.asarray(calc.A_[idx], dtype=np.float64)
            psi_w = np.asarray(calc.psi_W_[idx], dtype=np.float64)
            psi_b_l = getattr(calc, "psi_B_", None)
            sig_b = getattr(calc, "Sigma_B_", None)
            if psi_b_l is not None and sig_b is not None:
                cov_s = np.eye(int(calc.k_)) + np.asarray(sig_b, dtype=np.float64)
                p_comp = np.maximum(np.einsum("di,ij,dj->d", A_m, cov_s, A_m), 0.0)
                psi_comp = np.maximum(psi_w + np.asarray(psi_b_l[idx], dtype=np.float64), 1e-12)
            else:
                p_comp = np.maximum(np.sum(A_m * A_m, axis=1), 0.0)
                psi_comp = np.maximum(psi_w, 1e-12)

            comps = getattr(calc, "_compressors", None)
            vc = comps[idx] if (comps is not None and idx < len(comps)) else None
            if vc is not None:
                # Project diagonal variance back to native channel space
                v2 = vc.V_r ** 2
                sc2 = vc.sc0 ** 2
                p_diag = (v2 @ p_comp) * sc2
                psi_diag = np.maximum((v2 @ psi_comp) * sc2, 1e-12)
            else:
                p_diag, psi_diag, _ = _collapse_periodic_channel_stats(calc, nm, p_comp, psi_comp)

        tot_common = float(np.sum(p_diag))
        tot_private = float(np.sum(psi_diag))
        share = tot_common / max(tot_common + tot_private, 1e-12)
        snr_ch = p_diag / np.maximum(psi_diag, 1e-12)
        d = len(p_diag)
        names_j = ch_names if len(ch_names) == d else [f"{nm}[{j}]" for j in range(d)]

        # Cap per-channel payload at top 32 channels (by SNR) so huge bio matrices stay crisp in JSON/UI
        order = np.argsort(-snr_ch)[:32]
        channels = [
            {
                "name": names_j[int(j)],
                "common_var": round(float(p_diag[int(j)]), 4),
                "private_var": round(float(psi_diag[int(j)]), 4),
                "snr": round(float(snr_ch[int(j)]), 3),
                "common_share": round(float(p_diag[int(j)] / max(p_diag[int(j)] + psi_diag[int(j)], 1e-12)), 4),
            }
            for j in order
        ]
        out[nm] = {
            "dim": int(d),
            "common_var": round(tot_common, 4),
            "private_var": round(tot_private, 4),
            "common_share": round(share, 4),
            "private_share": round(1.0 - share, 4),
            "mean_snr": round(float(np.mean(snr_ch)), 3),
            "median_snr": round(float(np.median(snr_ch)), 3),
            "channels": channels,
        }
    return out


def _compute_translations_and_glasses(
    model_train: ObserverModel,
    raw_observers: dict[str, Any],
    test_idx: np.ndarray,
    *,
    batch_groups: np.ndarray | None = None,
    compute_translations: bool = True,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, float]]]:
    """Evaluate held-out cross-observer translation matrix & Solo Glasses noise-reduction gain."""
    if any(is_sparse_matrix(v) or int(v.shape[1]) > 1024 for v in raw_observers.values()):
        return {}, {}
    w_te_raw = {k: v[test_idx] for k, v in raw_observers.items()}
    w_te_proc, _ = model_train._preprocess_subset(w_te_raw)
    bg_te = batch_groups[test_idx] if batch_groups is not None else None
    locked_names = model_train.recipe.observer_order

    # 1. Solo Glasses gain: compare Raw Observer vs Solo-Glasses Denoised against Full Consensus denoised signal
    denoised_solo = model_train.denoise(w_te_raw, solo=True, batch_groups=bg_te)
    denoised_full = model_train.denoise(w_te_raw, solo=False, batch_groups=bg_te)
    glasses_gain: dict[str, dict[str, float]] = {}
    for nm in locked_names:
        if nm not in w_te_proc or nm not in denoised_solo or nm not in denoised_full:
            continue
        raw_x = w_te_proc[nm]
        solo_x = denoised_solo[nm]
        cons_x = denoised_full[nm]
        if np.isnan(raw_x).any() or raw_x.shape != cons_x.shape:
            continue
        err_raw = float(np.sqrt(np.mean((raw_x - cons_x) ** 2)))
        err_solo = float(np.sqrt(np.mean((solo_x - cons_x) ** 2)))
        noise_cut = max(0.0, 1.0 - err_solo / max(err_raw, 1e-12))
        glasses_gain[nm] = {
            "raw_rmse_to_consensus": round(err_raw, 5),
            "solo_glasses_rmse_to_consensus": round(err_solo, 5),
            "solo_error_reduction_pct": round(100.0 * noise_cut, 1),
        }

    # 2. Cross-Observer Translation Matrix (Pairwise A -> B + All-Others -> B)
    trans_mat: dict[str, dict[str, dict[str, float]]] = {}
    if compute_translations and len(locked_names) >= 2:
        for dst in locked_names:
            y_dst = w_te_proc[dst]
            if np.isnan(y_dst).any():
                continue
            trans_mat[dst] = {}
            # All other observers -> dst
            others = [o for o in locked_names if o != dst]
            try:
                tr_all = model_train.translate(w_te_raw, to=dst, observed=others, batch_groups=bg_te)
                if tr_all.predicted.shape == y_dst.shape:
                    m_all = eval_regression_metrics(y_dst, tr_all.predicted)
                    cov = float(np.mean((y_dst >= tr_all.lower_95) & (y_dst <= tr_all.upper_95)))
                    m_all["ci95_coverage"] = round(cov, 4)
                    trans_mat[dst]["all_other_observers"] = m_all
            except Exception:
                pass
            # Pairwise src -> dst (cap at 6 observers so UI stays instantaneous)
            for src in locked_names[:6]:
                if src == dst:
                    continue
                try:
                    tr_pair = model_train.translate(w_te_raw, to=dst, observed=[src], batch_groups=bg_te)
                    if tr_pair.predicted.shape == y_dst.shape:
                        mp = eval_regression_metrics(y_dst, tr_pair.predicted)
                        cov = float(np.mean((y_dst >= tr_pair.lower_95) & (y_dst <= tr_pair.upper_95)))
                        mp["ci95_coverage"] = round(cov, 4)
                        trans_mat[dst][src] = mp
                except Exception:
                    continue
    return trans_mat, glasses_gain


def fit_from_recipe(
    recipe: ObserverRecipe,
    deck: ObserverDeck,
    *,
    backend_override: BackendChoice | None = None,
) -> ObserverModel:
    """Fast single-shot fit using a locked ``ObserverRecipe`` (zero diagnostic checks run)."""
    dispatcher = ObserverDispatcher(backend=backend_override or recipe.backend)
    cleaned, _, missing_rates = prepare_observer_arrays(deck.observers, nan_policy=recipe.nan_policy)
    if recipe.auto_split_source:
        cleaned = _expand_auto_split_dict(cleaned, recipe.auto_split_source)
    eff_nan_policy = (
        ("marginalize" if any(v > 0.0 for v in missing_rates.values()) else "raise")
        if recipe.nan_policy == "auto"
        else recipe.nan_policy
    )
    if eff_nan_policy != recipe.nan_policy:
        recipe = replace(recipe, nan_policy=eff_nan_policy)
    if recipe.dropped_observers:
        drop_set = set(recipe.dropped_observers)
        kept = {k: v for k, v in cleaned.items() if k not in drop_set}
        if kept:
            cleaned = kept
    raw_dims = {k: v.shape[1] for k, v in cleaned.items()}

    scrubbers: dict[str, SinkScrubber] = {}
    for nm in recipe.scrubbed_observers:
        if nm in cleaned and not is_sparse_matrix(cleaned[nm]) and not has_any_nan(cleaned[nm]):
            sc = SinkScrubber(max_sinks=2).fit(cleaned[nm])
            cleaned[nm] = sc.transform(cleaned[nm])
            scrubbers[nm] = sc

    merged = apply_observer_merges(cleaned, recipe.merged_cliques)
    ordered = {k: merged[k] for k in recipe.observer_order if k in merged}
    ordered = _canonicalize_periodic(ordered, recipe.units)

    units_mw = {
        k: (
            [parse_unit_spec(u) for u in recipe.units[k]]
            if isinstance(recipe.units.get(k, "linear"), list)
            else parse_unit_spec(recipe.units.get(k, "linear"))
        )
        for k in ordered
    }

    bg = np.asarray(deck.batch_groups).tolist() if (recipe.use_batch_groups and deck.batch_groups is not None) else None
    y_arr = np.asarray(deck.y) if deck.y is not None else None
    y_work = y_arr
    if (
        recipe.resolved_task == "regression"
        and recipe.use_baseline_prior
        and y_arr is not None
        and deck.baseline_prior is not None
    ):
        y2 = y_arr.astype(np.float64)
        bp = np.asarray(deck.baseline_prior, dtype=np.float64)
        if y2.ndim == 1:
            y2 = y2[:, None]
        if bp.ndim == 1:
            bp = bp[:, None]
        y_work = y2 - bp

    # Fit exact dense-Psi_m MinimalCoreAlgebra alongside general calculus when conditions hold
    minimal_core: MinimalCoreAlgebra | None = None
    all_linear = all(recipe.units.get(k, "linear") == "linear" for k in ordered)
    all_finite = all(not is_sparse_matrix(ordered[k]) and not has_any_nan(ordered[k]) for k in ordered)
    max_d = max((ordered[k].shape[1] for k in ordered), default=0)
    eligible_mc = [k for k in ordered if ordered[k].shape[1] >= max(1, int(recipe.k_shared))]
    if len(ordered) >= 3 and len(eligible_mc) >= 3 and all_linear and all_finite and max_d <= 160 and bg is None:
        try:
            minimal_core = dispatcher.fit_minimal_core(ordered, k_shared=int(recipe.k_shared))
        except Exception:
            minimal_core = None

    if recipe.resolved_task == "regression":
        assert y_work is not None
        y_u = parse_unit_spec(recipe.target_unit, exposure=recipe.target_exposure)
        if recipe.readout == "harmonic":
            est = dispatcher.fit_harmonic_supervised(
                ordered, y_work, units=units_mw, y_units=y_u, y_exposure=recipe.target_exposure,
                k_shared=recipe.k_shared, joint=recipe.joint,
                student_t_df=recipe.student_t_df, groups=bg, nan_policy=recipe.nan_policy,
            )
        else:
            est = dispatcher.fit_supervised(
                ordered, y_work, units=units_mw, y_units=y_u, y_exposure=recipe.target_exposure,
                k_shared=recipe.k_shared, joint=recipe.joint,
                student_t_df=recipe.student_t_df, groups=bg, nan_policy=recipe.nan_policy,
            )
        calc = est.calculus_
    elif recipe.resolved_task == "classification":
        assert y_work is not None
        if recipe.readout == "harmonic" and len(ordered) >= 2:
            est = dispatcher.fit_harmonic_classifier(
                ordered, y_work, units=units_mw, k_shared=recipe.k_shared, joint=recipe.joint,
                student_t_df=recipe.student_t_df, groups=bg, nan_policy=recipe.nan_policy,
            )
        else:
            est = dispatcher.fit_classifier(
                ordered, y_work, units=units_mw, k_shared=recipe.k_shared, joint=recipe.joint,
                student_t_df=recipe.student_t_df, groups=bg, nan_policy=recipe.nan_policy,
            )
        calc = est.calculus_
    elif recipe.resolved_task == "structure":
        eg = np.asarray(deck.env_groups).tolist() if deck.env_groups is not None else bg
        est = dispatcher.fit_structure(
            ordered, units=units_mw, k_shared=recipe.k_shared, environments=eg, nan_policy=recipe.nan_policy,
        )
        calc = est.calculus_
    elif recipe.resolved_task == "dynamics":
        est = dispatcher.fit_dynamics(
            ordered, units=units_mw, k_shared=recipe.k_shared, student_t_df=recipe.student_t_df,
            time=deck.timestamps, nan_policy=recipe.nan_policy,
        )
        calc = est.calculus_
    else:
        est = dispatcher.fit_calculus(
            ordered, units=units_mw, k_shared=recipe.k_shared, student_t_df=recipe.student_t_df,
            groups=bg, nan_policy=recipe.nan_policy,
        )
        calc = est

    return ObserverModel(
        recipe=recipe,
        dispatcher=dispatcher,
        estimator=est,
        calculus_estimator=calc,
        scrubbers=scrubbers,
        minimal_core=minimal_core,
        raw_observer_dims=raw_dims,
        class_labels=recipe.class_labels,
    )


class ObserverStudy:
    """Scientific Observer study runner: Validity Audit V01-V13 -> CV -> Calibrate -> Lock Recipe."""

    def __init__(self, spec: StudySpec | None = None, **kwargs: Any) -> None:
        if spec is not None:
            self.spec = spec
        else:
            self.spec = StudySpec(**kwargs)
        self.last_report: ObserverReport | None = None
        self.last_model: ObserverModel | None = None

    def fit(self, deck: ObserverDeck) -> tuple[ObserverReport, ObserverModel]:
        spec = self.spec
        if spec.name == "observer_study" and deck.name:
            spec = replace(spec, name=deck.name)
        if not spec.observer_specs and deck.observer_specs:
            spec = replace(spec, observer_specs=dict(deck.observer_specs))

        task = _infer_task_from_mode(spec.mode, deck.y)
        dispatcher = ObserverDispatcher(backend=spec.backend)
        cleaned, _, missing_rates = prepare_observer_arrays(deck.observers, nan_policy=spec.nan_policy)
        if spec.nan_policy == "auto":
            resolved_nan_policy = "marginalize" if any(v > 0.0 for v in missing_rates.values()) else "raise"
            spec = replace(spec, nan_policy=resolved_nan_policy)

        auto_split_source: str | None = None
        work_ch_names = dict(deck.channel_names)
        if len(cleaned) == 1 and bool(getattr(spec, "auto_split_single_observer", True)):
            only_nm, only_mat = next(iter(cleaned.items()))
            if int(only_mat.shape[1]) >= 90:
                auto_split_source = only_nm
                cleaned = _expand_auto_split_dict(cleaned, only_nm)
                m_rate = missing_rates[only_nm]
                missing_rates = {k: m_rate for k in cleaned}
                src_ch = work_ch_names.get(only_nm) or [f"{only_nm}[{j}]" for j in range(int(only_mat.shape[1]))]
                for p_i in range(3):
                    work_ch_names[f"{only_nm}_p{p_i + 1}"] = src_ch[p_i::3]
                if only_nm in spec.observer_specs:
                    base_os = spec.observer_specs[only_nm]
                    new_os = dict(spec.observer_specs)
                    for p_i in range(3):
                        pn = f"{only_nm}_p{p_i + 1}"
                        new_os[pn] = replace(
                            base_os,
                            name=pn,
                            channel_units=(base_os.channel_units[p_i::3] if base_os.channel_units else None),
                            channel_names=work_ch_names[pn],
                        )
                    spec = replace(spec, observer_specs=new_os)

        cleaned, dropped_synced, pre_hygiene_info = prune_synced_observers(
            cleaned,
            channel_names=work_ch_names,
            drop_normalized=bool(spec.enforce_raw_data),
            device=dispatcher.active,
        )
        missing_rates = {k: missing_rates[k] for k in cleaned}
        raw_dims = {k: v.shape[1] for k, v in cleaned.items()}
        n_samples = next(iter(cleaned.values())).shape[0]
        y_arr = np.asarray(deck.y) if deck.y is not None else None
        class_labels: list[str] | None = None
        if task == "classification" and y_arr is not None:
            class_labels = [str(c) for c in np.unique(y_arr.ravel())]

        full_cohort = spec.cv_strategy == "none" or float(spec.test_fraction) <= 0.0
        if full_cohort:
            train_idx = np.arange(n_samples, dtype=np.int64)
            test_idx = train_idx
        else:
            # Primary split for validity checks
            train_idx, test_idx = make_leak_free_split(
                n_samples,
                test_fraction=spec.test_fraction,
                seed=spec.random_seed,
                holdout_groups=deck.holdout_groups,
                timestamps=deck.timestamps,
                y=y_arr,
                task=task,
            )

        checks: list[ValidityCheck] = []
        checks.append(
            run_v00_raw_data_hygiene(
                cleaned,
                channel_names=work_ch_names,
                dropped_observers=dropped_synced,
                pre_prune_info=pre_hygiene_info,
                enforce_raw_data=bool(spec.enforce_raw_data),
            )
        )
        checks.append(run_v01_alignment(
            cleaned, missing_rates, seed=spec.random_seed, holdout_groups=deck.holdout_groups, device=dispatcher.active
        ))
        checks.append(
            run_v02_split_clock(
                n_samples=n_samples,
                task=task,
                train_idx=train_idx,
                test_idx=test_idx,
                timestamps=np.asarray(deck.timestamps) if deck.timestamps is not None else None,
                holdout_groups=np.asarray(deck.holdout_groups) if deck.holdout_groups is not None else None,
                full_cohort=full_cohort,
            )
        )
        v03, raw_units = run_v03_units_seam(cleaned, spec)
        checks.append(v03)

        v04, scrubbed_obs, scrubbed_names = run_v04_sink_scrub(cleaned, train_idx, spec)
        checks.append(v04)

        v05, use_batch_groups = run_v05_group_roles(
            observers=scrubbed_obs,
            train_idx=train_idx,
            y=y_arr,
            holdout_groups=deck.holdout_groups,
            batch_groups=deck.batch_groups,
            env_groups=deck.env_groups,
            task=task,
        )
        checks.append(v05)

        bg_tr = np.asarray(deck.batch_groups)[train_idx].tolist() if (use_batch_groups and deck.batch_groups is not None) else None
        v06, merged_obs, merged_cliques, coupled_matrix, m_eff, identifiable = run_v06_observer_independence(
            scrubbed_obs, train_idx, spec, raw_units=raw_units, batch_groups_tr=bg_tr
        )
        checks.append(v06)

        locked_units, mw_units = _resolve_merged_units(merged_obs, merged_cliques, raw_units, scrubbed_obs)
        locked_channels = _resolve_merged_channels(merged_obs, merged_cliques, work_ch_names, scrubbed_obs)
        merged_obs = _canonicalize_periodic(merged_obs, locked_units)

        # Inner train/val split for leak-free model selection & Mondrian conformal calibration
        hg_tr = np.asarray(deck.holdout_groups)[train_idx] if deck.holdout_groups is not None else None
        ts_tr = np.asarray(deck.timestamps)[train_idx] if deck.timestamps is not None else None
        y_tr_raw = y_arr[train_idx] if y_arr is not None else None
        if train_idx.size >= 16:
            in_tr_rel, in_va_rel = make_leak_free_split(
                train_idx.size, test_fraction=0.25, seed=spec.random_seed + 101,
                holdout_groups=hg_tr, timestamps=ts_tr, y=y_tr_raw, task=task,
            )
            inner_tr, inner_va = train_idx[in_tr_rel], train_idx[in_va_rel]
        else:
            inner_tr, inner_va = train_idx, test_idx

        bg_in_tr = np.asarray(deck.batch_groups)[inner_tr].tolist() if (use_batch_groups and deck.batch_groups is not None) else None

        use_prior = bool(task == "regression" and deck.baseline_prior is not None and y_arr is not None)
        y_work = y_arr
        if use_prior and y_arr is not None and deck.baseline_prior is not None:
            y2 = y_arr.astype(np.float64)
            bp = np.asarray(deck.baseline_prior, dtype=np.float64)
            if y2.ndim == 1:
                y2 = y2[:, None]
            if bp.ndim == 1:
                bp = bp[:, None]
            y_work = y2 - bp

        # Resolve K_shared safely
        dims_inner = sorted(_int_dim(merged_obs[k], locked_units.get(k, "linear")) for k in merged_obs)
        max_ident = max(1, sum(dims_inner) - dims_inner[-1]) if len(dims_inner) >= 2 else max(1, dims_inner[0])
        spec_g8 = (
            spec
            if spec.k_shared == "auto"
            else replace(spec, k_shared=max(1, min(int(spec.k_shared), int(inner_tr.size) - 2, max_ident)))
        )

        # Probe K first so V07 Corollary 2 falsification uses the exact shared rank K
        eff_spec_v8 = (
            replace(spec_g8, allow_joint="force_false")
            if (full_cohort and spec_g8.allow_joint == "auto")
            else spec_g8
        )
        v08, locked_joint = run_v08_confounder_joint(
            dispatcher, merged_obs, y_work, train_idx=inner_tr, val_idx=inner_va,
            spec=eff_spec_v8, task=task, units_mw=mw_units, batch_groups_tr=bg_in_tr, identifiable=identifiable,
        )

        if spec.k_shared == "auto":
            if locked_joint and task == "regression" and y_work is not None:
                probe = dispatcher.fit_supervised({k: v[train_idx] for k, v in merged_obs.items()}, y_work[train_idx], units=mw_units, k_shared="auto", joint=True, groups=bg_tr, nan_policy=spec.nan_policy)
                resolved_k = int(getattr(probe, "k_", 1))
            elif locked_joint and task == "classification" and y_work is not None:
                probe = dispatcher.fit_classifier({k: v[train_idx] for k, v in merged_obs.items()}, y_work[train_idx], units=mw_units, k_shared="auto", joint=True, groups=bg_tr, nan_policy=spec.nan_policy)
                resolved_k = int(getattr(probe, "k_", 1))
            else:
                probe = dispatcher.fit_calculus({k: v[train_idx] for k, v in merged_obs.items()}, units=mw_units, k_shared="auto", groups=bg_tr, nan_policy=spec.nan_policy)
                resolved_k = int(getattr(probe, "k_", 1))
        else:
            resolved_k = max(1, min(int(spec.k_shared), max_ident))

        # V07 (NEW): Corollary 2 Over-Identification Falsification & Dense Psi_m audit
        v07, overid_spread, dense_psi_corr = run_v07_overid_falsification(
            merged_obs, train_idx, units_locked=locked_units, k_shared=resolved_k
        )
        checks.append(v07)
        checks.append(v08)

        k_inner = max(1, min(resolved_k, int(inner_tr.size) - 2, max_ident))
        spec_in = replace(spec, k_shared=k_inner)

        v09, locked_readout = run_v09_harmonic_readout(
            dispatcher, merged_obs, y_work, train_idx=inner_tr, val_idx=inner_va,
            spec=spec_in, task=task, units_mw=mw_units, batch_groups_tr=bg_in_tr, locked_joint=locked_joint,
        )
        checks.append(v09)

        v10, locked_df = run_v10_student_t_tails(
            dispatcher, merged_obs, y_work, train_idx=inner_tr, val_idx=inner_va,
            spec=spec_in, task=task, units_mw=mw_units, batch_groups_tr=bg_in_tr,
            locked_joint=locked_joint, locked_readout=locked_readout,
        )
        checks.append(v10)

        t_names = deck.target_names or (
            [f"target_{j}" for j in range(1 if y_arr.ndim == 1 else y_arr.shape[1])] if y_arr is not None else []
        )

        # Determine engine label
        all_lin = all(locked_units.get(k, "linear") == "linear" for k in merged_obs)
        all_fin = all(not is_sparse_matrix(merged_obs[k]) and not has_any_nan(merged_obs[k]) for k in merged_obs)
        max_d = max((merged_obs[k].shape[1] for k in merged_obs), default=0)
        engine_used = (
            "minimal_core+calculus"
            if (len(merged_obs) >= 3 and all_lin and all_fin and max_d <= 160 and not use_batch_groups)
            else ("harmonic_calculus" if locked_readout == "harmonic" else "calculus")
        )

        auto_notes = ([f"Auto-partitioned wide single observer {auto_split_source!r} into 3 disjoint panels"] if auto_split_source else []) + [
            c.action_taken for c in checks if c.action_taken
        ]
        temp_recipe = ObserverRecipe(
            study_name=spec.name,
            mode=spec.mode,
            resolved_task=task,
            backend=dispatcher.active,
            engine_used=engine_used,
            observer_order=list(merged_obs.keys()),
            merged_cliques=merged_cliques,
            units=locked_units,
            scrubbed_observers=scrubbed_names,
            use_batch_groups=use_batch_groups,
            use_baseline_prior=use_prior,
            nan_policy=spec.nan_policy,
            k_shared=resolved_k,
            joint=locked_joint,
            readout=locked_readout,
            student_t_df=locked_df,
            identifiable=identifiable,
            m_eff=m_eff,
            observer_dims=raw_dims,
            channel_names=locked_channels,
            target_names=t_names,
            class_labels=class_labels,
            notes=auto_notes,
            dropped_observers=dropped_synced,
            enforce_raw_data=bool(spec.enforce_raw_data),
            target_unit=spec.target_unit,
            target_exposure=spec.target_exposure,
            align_batch_frames=bool(v05.metrics.get("align_batch_frames", False)),
            auto_split_source=auto_split_source,
        )

        def _slice_deck(idxs: np.ndarray) -> ObserverDeck:
            return ObserverDeck(
                observers={k: (v[idxs] if is_sparse_matrix(v) else np.asarray(v)[idxs]) for k, v in deck.observers.items()},
                y=y_arr[idxs] if y_arr is not None else None,
                target_names=t_names,
                holdout_groups=np.asarray(deck.holdout_groups)[idxs] if deck.holdout_groups is not None else None,
                batch_groups=np.asarray(deck.batch_groups)[idxs] if deck.batch_groups is not None else None,
                env_groups=np.asarray(deck.env_groups)[idxs] if deck.env_groups is not None else None,
                baseline_prior=np.asarray(deck.baseline_prior)[idxs] if deck.baseline_prior is not None else None,
                timestamps=np.asarray(deck.timestamps)[idxs] if deck.timestamps is not None else None,
                channel_names=work_ch_names,
                name=deck.name,
            )

        model_train = fit_from_recipe(temp_recipe, _slice_deck(train_idx))
        bg_eval = np.asarray(deck.batch_groups) if (use_batch_groups and deck.batch_groups is not None) else None

        cal_model: ObserverModel | None = None
        if task == "regression" and y_arr is not None and inner_tr.size >= 16 and inner_va.size >= 9:
            cal_model = fit_from_recipe(replace(temp_recipe, k_shared=k_inner), _slice_deck(inner_tr))

        v11, baseline_comp = run_v11_baselines(
            dispatcher, model_train.estimator, merged_obs, y_arr,
            train_idx=train_idx, test_idx=test_idx, spec=spec, task=task,
            baseline_prior=np.asarray(deck.baseline_prior) if deck.baseline_prior is not None else None,
            use_baseline_prior=use_prior, batch_groups=bg_eval, ungrouped=use_batch_groups,
        )
        checks.append(v11)

        v12, subset_metrics, mond_q, mond_edges, reg_th, conf_th = run_v12_calibration_ood_fallback(
            dispatcher, model_train.estimator, model_train.calculus_estimator, merged_obs, y_arr,
            train_idx=train_idx, test_idx=test_idx, spec=spec, task=task,
            baseline_prior=np.asarray(deck.baseline_prior) if deck.baseline_prior is not None else None,
            use_baseline_prior=use_prior, batch_groups=bg_eval, ungrouped=use_batch_groups,
            cal_idx=inner_va if cal_model is not None else None,
            cal_estimator=cal_model.estimator if cal_model is not None else None,
            cal_calculus=cal_model.calculus_estimator if cal_model is not None else None,
        )
        checks.append(v12)

        v13 = run_v13_export_parity(
            dispatcher, model_train.estimator, merged_obs, test_idx,
            task=task, readout=locked_readout, student_t_df=locked_df,
            ungrouped=use_batch_groups, nan_policy=spec.nan_policy,
            has_view_remap=bool(auto_split_source or merged_cliques or scrubbed_names),
        )
        checks.append(v13)

        final_recipe = replace(
            temp_recipe,
            mondrian_quantiles=mond_q,
            mondrian_edges=mond_edges,
            regime_ood_threshold=reg_th,
            conflict_ood_threshold=conf_th,
            notes=([f"Auto-partitioned wide single observer {auto_split_source!r} into 3 disjoint panels"] if auto_split_source else [])
            + [c.action_taken for c in checks if c.action_taken],
        )

        # Held-out translations, Solo Glasses gain, and evaluation scatter preview (using train-fitted model!)
        model_train.recipe = final_recipe
        raw_obs_eval = {k: (v if is_sparse_matrix(v) else np.asarray(v)) for k, v in deck.observers.items()}
        trans_matrix, glasses_gain = _compute_translations_and_glasses(
            model_train,
            raw_obs_eval,
            test_idx,
            batch_groups=bg_eval,
            compute_translations=spec.compute_translations or spec.mode == "translate",
        )

        # Compact held-out visual preview (predicted vs actual + 95% CI + 2-axis OOD, or confusion matrix)
        eval_preview: dict[str, Any] = {}
        w_te_raw = {k: v[test_idx] for k, v in raw_obs_eval.items()}
        bp_te = np.asarray(deck.baseline_prior)[test_idx] if deck.baseline_prior is not None else None
        bg_te = bg_eval[test_idx] if bg_eval is not None else None
        if task == "regression" and y_arr is not None:
            pred_te = model_train.predict(w_te_raw, batch_groups=bg_te, baseline_prior=bp_te)
            y_te2 = y_arr[test_idx].astype(np.float64)
            if y_te2.ndim == 1:
                y_te2 = y_te2[:, None]
            # Per-target summary + sampled scatter points for target 0 (up to 250 points)
            per_target = [
                {"name": t_names[j] if j < len(t_names) else f"target_{j}", **eval_regression_metrics(y_te2[:, j], pred_te.mean[:, j])}
                for j in range(y_te2.shape[1])
            ]
            step = max(1, y_te2.shape[0] // 250)
            eval_preview = {
                "kind": "regression",
                "target_name": t_names[0] if t_names else "target",
                "per_target_metrics": per_target,
                "actual": [round(float(x), 4) for x in y_te2[::step, 0]],
                "predicted": [round(float(x), 4) for x in pred_te.mean[::step, 0]],
                "lower_95": [round(float(x), 4) for x in pred_te.lower_95[::step, 0]],
                "upper_95": [round(float(x), 4) for x in pred_te.upper_95[::step, 0]],
                "regime_ood": [round(float(x), 3) for x in pred_te.regime_ood[::step]],
                "conflict_ood": [round(float(x), 3) for x in pred_te.conflict_ood[::step]],
                "regime_flag": [bool(x) for x in pred_te.regime_flag[::step]],
                "conflict_flag": [bool(x) for x in pred_te.conflict_flag[::step]],
            }
        elif task == "classification" and y_arr is not None:
            pred_te = model_train.predict(w_te_raw, batch_groups=bg_te)
            cm_res = eval_classification_metrics(y_arr[test_idx].ravel(), pred_te.mean.ravel())
            eval_preview = {"kind": "classification", **cm_res}

        # Optional multi-fold cross-validation (`kfold`, `group_kfold`, `logo`, `walk_forward`)
        cv_summary: dict[str, Any] | None = None
        if spec.cv_strategy not in ("none", "holdout") and task in ("regression", "classification") and y_arr is not None:
            cv_splits = make_cv_splits(
                n_samples,
                strategy=spec.cv_strategy,
                n_folds=spec.cv_folds,
                test_fraction=spec.test_fraction,
                seed=spec.random_seed,
                holdout_groups=deck.holdout_groups,
                batch_groups=deck.batch_groups,
                timestamps=deck.timestamps,
                y=y_arr,
                task=task,
            )
            fold_rows: list[dict[str, Any]] = []
            for flabel, f_tr, f_te in cv_splits:
                try:
                    fm = fit_from_recipe(final_recipe, _slice_deck(f_tr))
                    fp = fm.predict(
                        {k: v[f_te] for k, v in raw_obs_eval.items()},
                        batch_groups=bg_eval[f_te] if bg_eval is not None else None,
                        baseline_prior=np.asarray(deck.baseline_prior)[f_te] if deck.baseline_prior is not None else None,
                    )
                    if task == "regression":
                        met = eval_regression_metrics(y_arr[f_te], fp.mean)
                    else:
                        cmf = eval_classification_metrics(y_arr[f_te].ravel(), fp.mean.ravel())
                        met = {"accuracy": cmf["accuracy"], "macro_f1": cmf["macro_f1"]}
                    fold_rows.append({"fold": flabel, "n_train": int(f_tr.size), "n_test": int(f_te.size), **met})
                except Exception:
                    continue
            if fold_rows:
                metric_keys = [k for k in fold_rows[0] if k not in ("fold", "n_train", "n_test")]
                agg = {
                    mk: {
                        "mean": round(float(np.mean([r[mk] for r in fold_rows])), 4),
                        "std": round(float(np.std([r[mk] for r in fold_rows])), 4),
                    }
                    for mk in metric_keys
                }
                cv_summary = {"strategy": spec.cv_strategy, "n_folds": len(fold_rows), "folds": fold_rows, "aggregate": agg}

        # Fit final production model on full dataset (reuse `model_train` when already fit on full cohort)
        model_full = model_train if full_cohort else fit_from_recipe(final_recipe, deck)
        observer_snr = _compute_observer_snr(model_full.calculus_estimator, model_full.minimal_core, final_recipe)

        # Latent space preview + Helix / Hollow-Shell Geometry test
        lat_full = model_full.infer_latent(deck.observers, batch_groups=bg_eval)
        z_lat = lat_full["latent"]
        step_l = max(1, z_lat.shape[0] // 350)
        color_vals: list[Any] | None = None
        color_label = "Regime OOD"
        if y_arr is not None:
            color_label = t_names[0] if t_names else "target"
            yv = y_arr[:, 0] if y_arr.ndim == 2 else y_arr
            color_vals = [
                round(float(x), 4) if isinstance(x, (float, np.floating)) else (int(x) if isinstance(x, (int, np.integer)) else str(x))
                for x in yv[::step_l]
            ]
        elif deck.env_groups is not None:
            color_label = "Environment"
            color_vals = [str(x) for x in np.asarray(deck.env_groups).ravel()[::step_l]]
        elif deck.batch_groups is not None:
            color_label = "Batch"
            color_vals = [str(x) for x in np.asarray(deck.batch_groups).ravel()[::step_l]]

        latent_preview = {
            "k_dim": int(z_lat.shape[1]),
            "s0": [round(float(x), 4) for x in z_lat[::step_l, 0]],
            "s1": [round(float(x), 4) for x in (z_lat[::step_l, 1] if z_lat.shape[1] >= 2 else np.zeros(len(z_lat[::step_l])))],
            "s2": [round(float(x), 4) for x in (z_lat[::step_l, 2] if z_lat.shape[1] >= 3 else np.zeros(len(z_lat[::step_l])))],
            "regime_ood": [round(float(x), 3) for x in lat_full["regime_ood"][::step_l]],
            "conflict_ood": [round(float(x), 3) for x in lat_full["conflict_ood"][::step_l]],
            "color_label": color_label,
            "color": color_vals,
        }

        geometry_summary: dict[str, Any] | None = None
        if spec.compute_helix_geometry or task == "dynamics":
            geometry_summary = analyze_latent_geometry(
                z_lat,
                timestamps=np.asarray(deck.timestamps) if deck.timestamps is not None else None,
                seed=spec.random_seed,
            )

        # Causal discovery summary (structure mode)
        structure_summary: dict[str, Any] | None = None
        if task == "structure":
            st = model_full.estimator
            skel = dispatcher.to_numpy(st.skeleton_)
            pcorr = dispatcher.to_numpy(st.partial_corr_)
            adj = dispatcher.to_numpy(st.adjacency_)
            edges_list = getattr(st, "edges_", [])
            var_names = list(getattr(st, "variable_names_", [f"Factor {i}" for i in range(skel.shape[0])]))
            structure_summary = {
                "nodes": var_names,
                "skeleton_edges": [
                    {"u": int(i), "v": int(j), "src_name": var_names[i], "dst_name": var_names[j], "partial_corr": round(float(pcorr[i, j]), 4)}
                    for i in range(skel.shape[0])
                    for j in range(i + 1, skel.shape[1])
                    if bool(skel[i, j])
                ],
                "directed_edges": [
                    {"src": int(i), "dst": int(j), "src_name": var_names[i], "dst_name": var_names[j], "partial_corr": round(float(pcorr[i, j]), 4)}
                    for i in range(adj.shape[0])
                    for j in range(adj.shape[1])
                    if bool(adj[i, j]) and not bool(adj[j, i])
                ],
                "edges_detailed": [
                    {
                        "source": e.source,
                        "target": e.target,
                        "directed": bool(e.directed),
                        "partial_corr": round(float(e.partial_corr), 4),
                        "structural_weight": round(float(e.structural_weight), 4) if e.structural_weight is not None else None,
                    }
                    for e in edges_list
                ],
            }

        # Dynamics summary: RTS smooth + forecast fan + eigenvalues + Weak-SINDy terms
        dynamics_summary: dict[str, Any] | None = None
        if task == "dynamics":
            dyn = model_full.estimator
            f_mat = getattr(dyn, "F_", None)
            if f_mat is not None:
                eigs = np.linalg.eigvals(dispatcher.to_numpy(f_mat))
                mags = [round(float(x), 4) for x in np.sort(np.abs(eigs))[::-1]]
                spec_rad = round(float(np.max(np.abs(eigs))), 4)
            else:
                mags, spec_rad = [], 0.0
            fc_pack: dict[str, Any] = {}
            try:
                fc_pack = model_full.forecast(deck.observers, horizon=24, time=deck.timestamps)
            except Exception:
                pass
            obs_t = (
                [round(float(x), 4) for x in np.asarray(deck.timestamps, dtype=np.float64).ravel()]
                if deck.timestamps is not None
                else list(range(n_samples))
            )
            equations: list[str] = []
            if hasattr(dyn, "equations") and callable(dyn.equations):
                try:
                    equations = list(dyn.equations())
                except Exception:
                    equations = []
            dynamics_summary = {
                "k_latent": int(getattr(dyn.calculus_, "k_", 0)),
                "mode_used": str(fc_pack.get("mode_used", getattr(dyn, "mode_used_", "linear"))),
                "spectral_radius": spec_rad,
                "eigenvalue_magnitudes": mags,
                "observed_time": obs_t,
                "smooth_latent": fc_pack.get("smooth_latent", []),
                "forecast_time": fc_pack.get("forecast_time", []),
                "forecast_latent_mean": fc_pack.get("forecast_latent_mean", []),
                "forecast_latent_std": fc_pack.get("forecast_latent_std", []),
                "ood_mahalanobis": fc_pack.get("ood_mahalanobis", []),
                "guard_radius": fc_pack.get("guard_radius"),
                "equations": equations,
            }

        has_fail = any(c.status == "fail" for c in checks)
        has_fix = any(c.status == "auto_fixed" for c in checks)
        overall = "blocked" if has_fail else ("ready_with_autofixes" if has_fix else "ready")

        mean_common_share = (
            round(float(np.mean([v["common_share"] for v in observer_snr.values()])), 4)
            if observer_snr
            else 0.0
        )
        headlines: dict[str, Any] = {
            "m_eff": m_eff,
            "identifiable": identifiable,
            "k_latent": int(resolved_k),
            "backend": dispatcher.active,
            "engine": engine_used,
            "mean_common_share": mean_common_share,
            "checks_passed": sum(1 for c in checks if c.status in ("pass", "auto_fixed")),
            "checks_warned": sum(1 for c in checks if c.status == "warn"),
            "checks_failed": sum(1 for c in checks if c.status == "fail"),
        }
        if "observer_model" in baseline_comp:
            headlines.update(baseline_comp["observer_model"])
        if trans_matrix:
            all_r2s = [
                v["all_other_observers"]["r2"]
                for v in trans_matrix.values()
                if "all_other_observers" in v and "r2" in v["all_other_observers"]
            ]
            if all_r2s:
                headlines["mean_translation_r2"] = round(float(np.mean(all_r2s)), 4)

        report = ObserverReport(
            study_name=spec.name,
            mode=spec.mode,
            resolved_task=task,
            overall_status=overall,
            backend_used=dispatcher.active,
            engine_used=engine_used,
            n_samples=n_samples,
            n_train=int(train_idx.size),
            n_test=0 if full_cohort else int(test_idx.size),
            checks=checks,
            recipe=final_recipe,
            headlines=headlines,
            observer_snr=observer_snr,
            dense_psi_corr=dense_psi_corr,
            overid_spread=overid_spread,
            solo_glasses_gain=glasses_gain,
            coupled_matrix=coupled_matrix,
            translation_matrix=trans_matrix,
            baseline_comparison=baseline_comp,
            cv_summary=cv_summary,
            subset_metrics=subset_metrics,
            eval_preview=eval_preview,
            latent_preview=latent_preview,
            structure_summary=structure_summary,
            dynamics_summary=dynamics_summary,
            geometry_summary=geometry_summary,
        )
        self.last_report = report
        self.last_model = model_full
        return report, model_full
