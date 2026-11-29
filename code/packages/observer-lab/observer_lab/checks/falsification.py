"""Checks V06 & V07: Observer error-orthogonality audit, clone collapse, & Corollary 2 falsification."""

from __future__ import annotations

from typing import Any

import numpy as np
from multiobserver import (
    MinimalCoreAlgebra,
    audit_observers,
)

from ..spec import StudySpec, ValidityCheck, parse_unit_spec
from .hygiene import _top_canonical_corr, is_sparse_matrix


def _diag_fill(arr: np.ndarray) -> np.ndarray:
    if not np.isnan(arr).any():
        return arr
    mask = np.isnan(arr)
    valid = np.any(~mask, axis=0)
    cm = np.zeros(arr.shape[1], dtype=np.float64)
    if np.any(valid):
        cm[valid] = np.nanmean(arr[:, valid], axis=0)
    out = arr.copy()
    r, c = np.where(mask)
    out[r, c] = cm[c]
    return out


def _top_cca(a: np.ndarray, b: np.ndarray) -> float:
    return _top_canonical_corr(a, b, seed=0)


def _is_periodic_tok(u: str) -> bool:
    return u in ("deg", "rad") or (isinstance(u, str) and u.startswith("periodic:"))


def _encode_periodic(arr: Any, unit_tok: str | list[str]) -> Any:
    if is_sparse_matrix(arr):
        return arr
    if unit_tok == "deg":
        rad = np.deg2rad(arr)
        return np.hstack([np.cos(rad), np.sin(rad)])
    if unit_tok == "rad":
        return np.hstack([np.cos(arr), np.sin(arr)])
    if isinstance(unit_tok, str) and unit_tok.startswith("periodic:"):
        per = float(unit_tok.split(":", 1)[1])
        ang = arr * (2.0 * np.pi / per)
        return np.hstack([np.cos(ang), np.sin(ang)])
    if isinstance(unit_tok, list):
        return np.hstack([_encode_periodic(arr[:, j : j + 1], u) for j, u in enumerate(unit_tok)])
    return arr


def _internal_dim(arr: np.ndarray, unit_tok: str | list[str]) -> int:
    if isinstance(unit_tok, list):
        return sum(2 if _is_periodic_tok(u) else 1 for u in unit_tok)
    return arr.shape[1] * (2 if _is_periodic_tok(unit_tok) else 1)


def apply_observer_merges(
    observers: dict[str, Any],
    merged_cliques: dict[str, list[str]],
) -> dict[str, Any]:
    if not merged_cliques:
        return dict(observers)
    out: dict[str, Any] = {}
    consumed: set[str] = set()
    for merged_name, members in merged_cliques.items():
        blocks = [observers[m] for m in members if m in observers]
        if blocks:
            if any(is_sparse_matrix(b) for b in blocks):
                from scipy import sparse

                out[merged_name] = sparse.hstack(
                    [b if is_sparse_matrix(b) else sparse.csr_matrix(b) for b in blocks], format="csr"
                )
            else:
                out[merged_name] = np.hstack(blocks)
            consumed.update(members)
    for name, arr in observers.items():
        if name not in consumed:
            out[name] = arr
    return out


def _low_dim_heywood_tetrad(
    obs_perm: dict[str, np.ndarray],
    unit_tokens: dict[str, str | list[str]],
) -> tuple[dict[str, dict[str, float]], list[tuple[str, str, float, float]]]:
    names = list(obs_perm.keys())
    enc = {k: _encode_periodic(obs_perm[k], unit_tokens.get(k, "linear")) for k in names}
    m_cnt = len(names)
    corrs = np.eye(m_cnt, dtype=np.float64)
    for i in range(m_cnt):
        for j in range(i + 1, m_cnt):
            r = _top_cca(enc[names[i]], enc[names[j]])
            corrs[i, j] = corrs[j, i] = r

    matrix: dict[str, dict[str, float]] = {m: {m2: (1.0 if m == m2 else 0.0) for m2 in names} for m in names}
    coupled: list[tuple[str, str, float, float]] = []
    for i in range(m_cnt):
        for j in range(i + 1, m_cnt):
            rij = float(corrs[i, j])
            others = [k for k in range(m_cnt) if k not in (i, j)]
            heywood_excess = 0.0
            max_ext = 0.0
            for k in others:
                rik, rjk = float(corrs[i, k]), float(corrs[j, k])
                max_ext = max(max_ext, rik, rjk)
                if min(rik, rjk) > 0.12:
                    lam_sq = max((rij * rik) / max(rjk, 1e-6), (rij * rjk) / max(rik, 1e-6))
                    heywood_excess = max(heywood_excess, max(0.0, lam_sq - 1.0))

            tetrad_excess = 0.0
            if len(others) >= 2:
                for a_i in range(len(others)):
                    for b_i in range(a_i + 1, len(others)):
                        ka, kb = others[a_i], others[b_i]
                        rab = float(corrs[ka, kb])
                        if rij >= rab:
                            tet = rij * rab - 0.5 * (
                                float(corrs[i, ka] * corrs[j, kb]) + float(corrs[i, kb] * corrs[j, ka])
                            )
                            tetrad_excess = max(tetrad_excess, tet)

            est_resid = round(float(np.clip(max(heywood_excess, tetrad_excess), 0.0, 1.0)), 4)
            is_clone = (rij > 0.96 and rij > max_ext + 0.08) or heywood_excess > 0.08 or tetrad_excess > 0.16
            if is_clone:
                est_resid = max(est_resid, round(rij, 4))
                coupled.append((names[i], names[j], est_resid, 0.35))
            matrix[names[i]][names[j]] = est_resid
            matrix[names[j]][names[i]] = est_resid
    return matrix, coupled


def _average_linkage_cliques(
    names: list[str],
    edges: list[tuple[str, str, float, float]],
    coupled_matrix: dict[str, dict[str, float]],
    obs_tr: dict[str, np.ndarray] | None = None,
) -> dict[str, list[str]]:
    if not edges:
        return {}
    pair_score: dict[tuple[str, str], float] = {}
    for a in names:
        for b in names:
            if a != b:
                pair_score[(a, b)] = float(coupled_matrix.get(a, {}).get(b, 0.0))
    for u, v, r, th in edges:
        sc = max(float(r), float(th))
        pair_score[(u, v)] = max(pair_score.get((u, v), 0.0), sc)
        pair_score[(v, u)] = max(pair_score.get((v, u), 0.0), sc)

    row_fin_map = {
        n: (np.ones(int(obs_tr[n].shape[0]), dtype=bool) if is_sparse_matrix(obs_tr[n]) else np.isfinite(obs_tr[n]).all(axis=1))
        for n in names
    } if obs_tr is not None else {}
    dim_map = {n: int(obs_tr[n].shape[1]) for n in names} if obs_tr is not None else {}

    clusters: list[list[str]] = [[n] for n in names]
    while len(clusters) > 2:
        best_score = -1.0
        best_pair: tuple[int, int] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                cand_union = clusters[i] + clusters[j]
                if obs_tr is not None and sum(dim_map[m] for m in cand_union) > 64:
                    f0 = row_fin_map[cand_union[0]]
                    if any(not np.array_equal(f0, row_fin_map[m]) for m in cand_union[1:]):
                        continue
                vals = [pair_score.get((u, v), 0.0) for u in clusters[i] for v in clusters[j]]
                avg = float(np.mean(vals)) if vals else 0.0
                if avg > best_score:
                    best_score = avg
                    best_pair = (i, j)
        if best_pair is None or best_score < 0.35:
            break
        i, j = best_pair
        merged = set(clusters[i]) | set(clusters[j])
        clusters[i] = [m for m in names if m in merged]
        clusters.pop(j)

    return {"+".join(c): c for c in clusters if len(c) >= 2}


def run_v06_observer_independence(
    observers: dict[str, np.ndarray],
    train_idx: np.ndarray,
    spec: StudySpec,
    *,
    raw_units: dict[str, str | list[str]] | None = None,
    batch_groups_tr: Any | None = None,
) -> tuple[ValidityCheck, dict[str, np.ndarray], dict[str, list[str]], dict[str, dict[str, float]], int, bool]:
    """V06: Audits private-error orthogonality, merges duplicate/derived observer cliques, verifies M_eff >= 3."""
    names = list(observers.keys())
    m_raw = len(names)
    unit_tokens = raw_units or {k: "linear" for k in names}
    rng = np.random.default_rng(spec.random_seed)
    perm_rel = rng.permutation(train_idx.size)
    perm_idx = train_idx[perm_rel]
    obs_tr = {k: observers[k][perm_idx] for k in names}

    if m_raw < 3:
        mat = {a: {b: (1.0 if a == b else 0.0) for b in names} for a in names}
        return (
            ValidityCheck(
                check_id="V06_observer_independence",
                title="Observer Error-Orthogonality & Clone Check",
                status="warn",
                summary=(
                    f"Only M={m_raw} observer(s) supplied. Limit 2 (two-observer barrier): "
                    "separating common signal from private error requires M >= 3 error-orthogonal observers."
                ),
                metrics={"m_raw": m_raw, "m_eff": m_raw, "identifiable": False},
                recommendation="Add at least one more genuinely independent observer (instrument, assay, or model).",
            ),
            dict(observers),
            {},
            mat,
            m_raw,
            False,
        )

    int_dims = [_internal_dim(obs_tr[k], unit_tokens.get(k, "linear")) for k in names]
    bg_perm = np.asarray(batch_groups_tr)[perm_rel].tolist() if batch_groups_tr is not None else None

    if len(names) >= 3 and sum(1 for d in int_dims if d >= 3) >= 2:
        units_mw = {
            k: ([parse_unit_spec(u) for u in unit_tokens[k]] if isinstance(unit_tokens[k], list) else parse_unit_spec(unit_tokens[k]))
            for k in names
        }
        max_k_ident = max(1, sum(int_dims) - max(int_dims))
        k_audit = min(max_k_ident, int(spec.k_shared) if isinstance(spec.k_shared, int) else 8)
        audit_dev = "cpu" if spec.backend == "cpu" else "auto"
        rep = audit_observers(
            obs_tr,
            units=units_mw,
            groups=bg_perm,
            k_shared=k_audit,
            allow_monotonic=True,
            nan_policy=spec.nan_policy,
            device=audit_dev,
        )
        coupled_matrix = {a: {b: (1.0 if a == b else 0.0) for b in names} for a in names}
        coupled_edges = []
        for pair in rep.coupled_pairs:
            a, b, r = pair[0], pair[1], float(pair[2])
            coupled_matrix[a][b] = round(r, 4)
            coupled_matrix[b][a] = round(r, 4)
            coupled_edges.append((a, b, r, 0.35))
    else:
        coupled_matrix, coupled_edges = _low_dim_heywood_tetrad(obs_tr, unit_tokens)

    cliques = _average_linkage_cliques(names, coupled_edges, coupled_matrix, obs_tr=obs_tr)
    merged_obs = apply_observer_merges(observers, cliques)
    m_eff = len(merged_obs)
    identifiable = m_eff >= 3

    metrics = {
        "m_raw": m_raw,
        "m_eff": m_eff,
        "identifiable": identifiable,
        "merged_cliques": cliques,
        "coupled_pairs": [[a, b, round(r, 4)] for a, b, r, _ in coupled_edges],
    }

    if cliques:
        desc = ", ".join(f"{'+'.join(v)}" for v in cliques.values())
        status = "auto_fixed" if identifiable else "warn"
        return (
            ValidityCheck(
                check_id="V06_observer_independence",
                title="Observer Error-Orthogonality & Clone Check",
                status=status,
                summary=(
                    f"Detected correlated private residuals and merged {len(cliques)} coupled group(s) ({desc}), "
                    f"leaving M_eff={m_eff} independent observers "
                    f"({'identifiable' if identifiable else 'under-identified < 3'})."
                ),
                metrics=metrics,
                action_taken=f"Merged coupled observers into block(s): {desc}",
                recommendation=None if identifiable else "Add another independent observer so M_eff >= 3.",
            ),
            merged_obs,
            cliques,
            coupled_matrix,
            m_eff,
            identifiable,
        )

    max_off = max(
        (coupled_matrix[a][b] for a in names for b in names if a != b),
        default=0.0,
    )
    tot_int_dim = int(sum(int_dims))
    pair_ccas = [
        _top_cca(
            _encode_periodic(obs_tr[names[i]], unit_tokens.get(names[i], "linear")),
            _encode_periodic(obs_tr[names[j]], unit_tokens.get(names[j], "linear")),
        )
        for i in range(len(names))
        for j in range(i + 1, len(names))
    ]
    mean_pair_cca = round(float(np.mean(pair_ccas)) if pair_ccas else 0.0, 4)
    metrics["mean_pairwise_cca"] = mean_pair_cca
    metrics["total_internal_dim"] = tot_int_dim

    if tot_int_dim <= 60 and max(int_dims, default=0) <= 25 and mean_pair_cca < 0.22:
        return (
            ValidityCheck(
                check_id="V06_observer_independence",
                title="Observer Error-Orthogonality & Clone Check",
                status="warn",
                summary=(
                    f"M_eff={m_eff} small observers (total D={tot_int_dim}) have weak cross-observer overlap "
                    f"(mean canonical corr={mean_pair_cca:.3f}): unique single-channel markers may lack cross-panel partners."
                ),
                metrics=metrics,
                recommendation=(
                    "Avoid splitting a tiny curated non-redundant marker panel into arbitrary sub-blocks; instead pair "
                    "genuinely distinct instruments/modalities (e.g. expression + spatial neighborhood or protein + RNA)."
                ),
            ),
            merged_obs,
            {},
            coupled_matrix,
            m_eff,
            identifiable,
        )

    return (
        ValidityCheck(
            check_id="V06_observer_independence",
            title="Observer Error-Orthogonality & Clone Check",
            status="pass",
            summary=(
                f"All M_eff={m_eff} observers show orthogonal private errors "
                f"(max off-diagonal residual coupling={max_off:.3f} < 0.35)."
            ),
            metrics=metrics,
        ),
        merged_obs,
        {},
        coupled_matrix,
        m_eff,
        identifiable,
    )


def run_v07_overid_falsification(
    merged_obs: dict[str, np.ndarray],
    train_idx: np.ndarray,
    *,
    units_locked: dict[str, str | list[str]],
    k_shared: int,
) -> tuple[ValidityCheck, dict[str, float], dict[str, dict[str, Any]]]:
    """V07 (NEW): Corollary 2 Over-Identification Falsification & Dense-Psi_m Intra-Observer Correlation.

    When M_eff >= 4, distinct observer triples give independent estimates of each observer's
    shared-signal covariance P_m. Non-zero spread directly falsifies pairwise error orthogonality
    from the data alone without any external ground truth.
    """
    names = list(merged_obs.keys())
    enc_tr: dict[str, np.ndarray] = {}
    max_d_raw = max((int(a.shape[1]) for a in merged_obs.values()), default=0)
    if max_d_raw > 160 or any(is_sparse_matrix(a) for a in merged_obs.values()):
        return (
            ValidityCheck(
                check_id="V07_overid_falsification",
                title="Corollary 2 Over-Identification & Dense-Psi Check",
                status="skipped",
                summary=f"Dense Three-Cornered Hat check skipped (high-D / sparse observers, max D={max_d_raw}); using compressed/matrix-free calculus.",
                metrics={"m_eff": len(names), "max_dim": max_d_raw},
            ),
            {},
            {},
        )
    for nm in names:
        arr = _encode_periodic(merged_obs[nm][train_idx], units_locked.get(nm, "linear"))
        if np.isnan(arr).any():
            arr = _diag_fill(arr)
        enc_tr[nm] = arr

    max_d = max(a.shape[1] for a in enc_tr.values()) if enc_tr else 0
    eligible = [nm for nm, a in enc_tr.items() if a.shape[1] >= max(1, k_shared)]

    if len(names) < 3 or len(eligible) < 3 or max_d > 160:
        reason = (
            f"high-D observers (max D={max_d} > 160)"
            if max_d > 160
            else f"need >= 3 observers with D >= K={k_shared} (found {len(eligible)})"
        )
        return (
            ValidityCheck(
                check_id="V07_overid_falsification",
                title="Corollary 2 Over-Identification & Dense-Psi Check",
                status="skipped",
                summary=f"Dense Three-Cornered Hat check skipped ({reason}); using compressed calculus.",
                metrics={"m_eff": len(names), "max_dim": max_d},
            ),
            {},
            {},
        )

    try:
        mc = MinimalCoreAlgebra(k=max(1, k_shared), psi_floor=1e-7).fit(enc_tr)
    except Exception as exc:
        return (
            ValidityCheck(
                check_id="V07_overid_falsification",
                title="Corollary 2 Over-Identification & Dense-Psi Check",
                status="warn",
                summary=f"Exact dense Three-Cornered Hat could not lock ({exc}); falling back to iterative calculus.",
                metrics={"error": str(exc)},
                recommendation=(
                    "Iterative compressed calculus fallback is active automatically; if observers are nearly collinear "
                    "or rank-deficient, check V00/V06 for duplicate views or increase sample size."
                ),
            ),
            {},
            {},
        )

    spreads = {nm: round(float(v), 4) for nm, v in mc.overid_spread_.items()}
    # Extract compact intra-observer off-diagonal private noise correlation summaries (shows why dense Psi_m matters!)
    dense_psi_info: dict[str, dict[str, Any]] = {}
    max_intra_corr = 0.0
    for nm in names:
        psi = mc.Psi_[nm]
        d = psi.shape[0]
        sd = np.sqrt(np.maximum(np.diag(psi), 1e-12))
        corr = psi / np.outer(sd, sd)
        np.fill_diagonal(corr, 0.0)
        off_max = float(np.max(np.abs(corr))) if d > 1 else 0.0
        max_intra_corr = max(max_intra_corr, off_max)
        # Keep full correlation matrix for UI heatmap if d <= 24
        entry: dict[str, Any] = {"dim": d, "max_offdiag_psi_corr": round(off_max, 4)}
        if d <= 24:
            full_c = psi / np.outer(sd, sd)
            np.fill_diagonal(full_c, 1.0)
            entry["corr_matrix"] = [[round(float(x), 3) for x in row] for row in full_c]
        dense_psi_info[nm] = entry

    if len(names) < 4:
        return (
            ValidityCheck(
                check_id="V07_overid_falsification",
                title="Corollary 2 Over-Identification & Dense-Psi Check",
                status="pass",
                summary=(
                    f"Exact dense-Psi_m calibration succeeded for M_eff=3 (exactly identified; "
                    f"max intra-observer noise correlation={max_intra_corr:.2f}). "
                    "Add a 4th observer to unlock over-identification falsification."
                ),
                metrics={
                    "m_eff": len(names),
                    "overid_available": False,
                    "max_intra_observer_psi_corr": round(max_intra_corr, 4),
                },
            ),
            spreads,
            dense_psi_info,
        )

    max_spread = max(spreads.values()) if spreads else 0.0
    mean_spread = float(np.mean(list(spreads.values()))) if spreads else 0.0
    worst_obs = max(spreads, key=lambda k: spreads[k]) if spreads else ""

    if max_spread > 0.35:
        return (
            ValidityCheck(
                check_id="V07_overid_falsification",
                title="Corollary 2 Over-Identification & Dense-Psi Check",
                status="warn",
                summary=(
                    f"Partner-triple spread reached {max_spread:.3f} on {worst_obs!r} (mean={mean_spread:.3f}). "
                    "Different observer triples disagree on shared variance — check for a subtle unmodeled confounder "
                    "or nonlinear distortion."
                ),
                metrics={
                    "m_eff": len(names),
                    "overid_available": True,
                    "max_overid_spread": round(max_spread, 4),
                    "mean_overid_spread": round(mean_spread, 4),
                    "per_observer_spread": spreads,
                    "max_intra_observer_psi_corr": round(max_intra_corr, 4),
                },
                recommendation="Inspect the residual coupling heatmap, try Harmonic H4 readout, or group correlated instruments.",
            ),
            spreads,
            dense_psi_info,
        )

    return (
        ValidityCheck(
            check_id="V07_overid_falsification",
            title="Corollary 2 Over-Identification & Dense-Psi Check",
            status="pass",
            summary=(
                f"All observer triples agree tightly (max Corollary 2 spread={max_spread:.3f}, mean={mean_spread:.3f}; "
                f"max intra-observer noise correlation={max_intra_corr:.2f}). Orthogonal-error model is consistent with data."
            ),
            metrics={
                "m_eff": len(names),
                "overid_available": True,
                "max_overid_spread": round(max_spread, 4),
                "mean_overid_spread": round(mean_spread, 4),
                "per_observer_spread": spreads,
                "max_intra_observer_psi_corr": round(max_intra_corr, 4),
            },
        ),
        spreads,
        dense_psi_info,
    )
