"""Pearl `do(z_D = v_D)` and conditional `p(z | do(z_D = v_D), z_G = v_G)` execution for `MultiObserverStructure`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional

import numpy as np

from ..results import InterventionResult
from ..units import is_torch_tensor
from .glasso import norm_ppf

if TYPE_CHECKING:
    from .estimator import MultiObserverStructure


def execute_intervention(
    est: "MultiObserverStructure",
    do: Optional[Mapping[str, Any]] = None,
    *,
    given: Optional[Mapping[str, Any]] = None,
    mode: Optional[str] = None,
    n_samples: int = 0,
    seed: int = 0,
    as_tensor: bool = False,
    interventions: Optional[Mapping[str, Any]] = None,
) -> InterventionResult:
    """Predict variable values under Pearl `do(z_D = v_D)` and/or conditional `z_G = v_G`."""
    if est.calculus_ is None:
        raise RuntimeError("Call `.fit()` before `.intervene()`.")
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)) or int(n_samples) < 0:
        raise ValueError(f"`n_samples` must be an integer >= 0, got {n_samples!r}.")
    if interventions is not None:
        if do is not None:
            raise ValueError("Pass either `do` or `interventions`, not both.")
        do = interventions

    has_do = do is not None and len(do) > 0
    has_given = given is not None and len(given) > 0
    if not has_do and not has_given:
        raise ValueError("`intervene` requires at least one variable in `do` or `given`.")
    if has_do and has_given and (set(do.keys()) & set(given.keys())):  # type: ignore[union-attr]
        overlap = sorted(set(do.keys()) & set(given.keys()))  # type: ignore[union-attr]
        raise ValueError(f"Overlapping variable(s) in `do` and `given`: {overlap}.")

    if mode is not None:
        if mode not in ("auto", "do", "conditional"):
            raise ValueError(f"`mode` must be 'auto', 'do', or 'conditional', got {mode!r}.")
        eff_mode = mode
    elif not has_do:
        eff_mode = "conditional"
    else:
        eff_mode = est.mode if est.mode in ("do", "conditional") else "auto"
    if eff_mode == "do" and not has_do:
        raise ValueError("`mode='do'` requires non-empty `do` interventions.")

    name_to_idx = {n: i for i, n in enumerate(est.variable_names_)}
    n_q: Optional[int] = None

    def _unpack(mp: Optional[Mapping[str, Any]]) -> tuple[list[int], list[np.ndarray]]:
        nonlocal n_q
        idxs: list[int] = []
        arrs: list[np.ndarray] = []
        if not mp:
            return idxs, arrs
        for k_name, raw_v in mp.items():
            if k_name not in name_to_idx:
                raise KeyError(f"Unknown variable {k_name!r}; available variables are {est.variable_names_}.")
            raw_np = raw_v.detach().cpu().numpy() if is_torch_tensor(raw_v) else raw_v
            arr = np.atleast_1d(np.asarray(raw_np, dtype=np.float64))
            if arr.ndim != 1 or arr.size < 1 or not np.all(np.isfinite(arr)):
                raise ValueError(f"Values for {k_name!r} must be a finite scalar or 1D array.")
            if n_q is None:
                n_q = int(arr.shape[0])
            elif int(arr.shape[0]) != n_q:
                raise ValueError("All intervention/conditioning value arrays must have the same length.")
            idxs.append(name_to_idx[k_name])
            arrs.append(arr)
        return idxs, arrs

    do_idx, do_arrs = _unpack(do)
    given_idx, given_arrs = _unpack(given)
    assert n_q is not None
    all_idx = do_idx + given_idx
    v_all = np.column_stack(do_arrs + given_arrs)
    p = len(est.variable_names_)

    c_ss = est.clean_cov_[np.ix_(all_idx, all_idx)]
    vals_s, vecs_s = np.linalg.eigh(0.5 * (c_ss + c_ss.T))
    c_ss_inv = (vecs_s * (1.0 / np.maximum(vals_s, 1e-10))[None, :]) @ vecs_s.T
    dv_all = v_all - est.clean_mean_[None, all_idx]
    mahal = np.sqrt(np.maximum(0.0, np.sum((dv_all @ c_ss_inv) * dv_all, axis=1)) / float(len(all_idx)))

    warnings_out: list[str] = []
    if float(np.max(mahal)) > norm_ppf(1.0 - 0.5 * min(0.01, est.alpha)):
        warnings_out.append(
            f"Extrapolation notice: clamped value(s) reach {float(np.max(mahal)):.2f}x RMS Mahalanobis "
            f"distance outside the training distribution; predictions rely on linear structural invariance."
        )

    use_do = False
    if has_do and eff_mode == "do":
        if not est.fully_directed_ or est.structural_weights_ is None or est.innovation_var_ is None:
            undir = [f"{e.source} -- {e.target}" for e in est.edges_ if not e.directed]
            raise ValueError(
                f"Causal `do()` intervention is not uniquely identifiable because edge(s) {undir} "
                f"are Markov-equivalent; provide `groups=`, `known_roots=`, or pass `mode='conditional'`."
            )
        use_do = True
    elif has_do and eff_mode == "auto":
        if est.fully_directed_ and est.structural_weights_ is not None and est.innovation_var_ is not None:
            use_do = True
        else:
            warnings_out.append(
                "Causal edge directions are only partially identified (Markov equivalence); "
                "falling back to clean EIV observational `mode='conditional'`."
            )

    if use_do:
        assert est.structural_weights_ is not None and est.innovation_var_ is not None
        v_do = np.column_stack(do_arrs)
        b_do = est.structural_weights_.copy()
        innov_do = est.innovation_var_.copy()
        b_do[do_idx, :] = 0.0
        innov_do[do_idx] = 0.0
        inv_ib = np.linalg.inv(np.eye(p, dtype=np.float64) - b_do)
        u_shift = np.zeros((n_q, p), dtype=np.float64)
        u_shift[:, do_idx] = v_do - est.clean_mean_[None, do_idx]
        mean_out = est.clean_mean_[None, :] + u_shift @ inv_ib.T
        cov_out = (inv_ib * innov_do[None, :]) @ inv_ib.T
        if given_idx:
            v_given = np.column_stack(given_arrs)
            c_gg = cov_out[np.ix_(given_idx, given_idx)]
            vg, qg = np.linalg.eigh(0.5 * (c_gg + c_gg.T))
            gain_g = cov_out[:, given_idx] @ ((qg * (1.0 / np.maximum(vg, 1e-10))[None, :]) @ qg.T)
            mean_out = mean_out + (v_given - mean_out[:, given_idx]) @ gain_g.T
            cov_out = cov_out - gain_g @ cov_out[given_idx, :]
        mean_out[:, all_idx] = v_all
        mode_used = "do"
    else:
        gain = est.clean_cov_[:, all_idx] @ c_ss_inv
        mean_out = est.clean_mean_[None, :] + dv_all @ gain.T
        mean_out[:, all_idx] = v_all
        cov_out = est.clean_cov_ - gain @ est.clean_cov_[all_idx, :]
        mode_used = "conditional"

    std_vec = np.sqrt(np.maximum(0.0, np.diag(cov_out)))
    std_vec[all_idx] = 0.0
    std_out = np.broadcast_to(std_vec[None, :], (n_q, p)).copy()

    if int(n_samples) > 0:
        cov_sym = 0.5 * (cov_out + cov_out.T)
        cov_sym[all_idx, :] = 0.0
        cov_sym[:, all_idx] = 0.0
        vc, qc = np.linalg.eigh(cov_sym)
        l_cov = qc * np.sqrt(np.maximum(vc, 0.0))[None, :]
        eps = np.random.default_rng(int(seed)).standard_normal((int(n_samples), n_q, p))
        draws = mean_out[None, :, :] + eps @ l_cov.T
        draws[:, :, all_idx] = v_all[None, :, :]
        mean_out = np.mean(draws, axis=0)
        mean_out[:, all_idx] = v_all
        if int(n_samples) >= 2:
            std_out = np.std(draws, axis=0, ddof=1)
            std_out[:, all_idx] = 0.0

    intervened_names = tuple(do.keys()) if (do and has_do) else tuple(given.keys())  # type: ignore[union-attr]
    if as_tensor:
        B = est.calculus_._active_backend(inputs=(do, given), as_tensor=True)
        with B.context():
            return InterventionResult(
                mean=B.to_output(B.asarray(mean_out), as_tensor=True),
                std=B.to_output(B.asarray(std_out), as_tensor=True),
                variable_names=est.variable_names_,
                units=est.units_,
                intervened=intervened_names,
                mode_used=mode_used,
                ood_mahalanobis=B.to_output(B.asarray(mahal), as_tensor=True),
                warnings=tuple(warnings_out),
            )
    return InterventionResult(
        mean=mean_out,
        std=std_out,
        variable_names=est.variable_names_,
        units=est.units_,
        intervened=intervened_names,
        mode_used=mode_used,
        ood_mahalanobis=mahal,
        warnings=tuple(warnings_out),
    )
