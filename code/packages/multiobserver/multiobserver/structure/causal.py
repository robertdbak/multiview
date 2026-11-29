"""Conservative PC-Stable, Meek (1995) CPDAG propagation, Cochran invariance, and LiNGAM Wald tests."""

from __future__ import annotations

import itertools
import math
from typing import Any, Optional, Sequence

import numpy as np

from .glasso import _as_f64_numpy, norm_ppf


def pc_stable_conservative(
    corr_mat: np.ndarray,
    n_dof: float,
    reliabilities: Optional[np.ndarray] = None,
    *,
    n_observers: int = 3,
    n_views: Optional[int] = None,
    alpha: float = 0.01,
    alpha_ci: Optional[float] = None,
    edge_threshold: Optional[float] = None,
    max_cond_size: int = 3,
    max_cond_set: Optional[int] = None,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Order-independent Conservative PC-Stable (Colombo & Maathuis 2014; Ramsey et al. 2006).

    Uses Fisher's (1924) `arctanh(rho)` z-test with the exact Isserlis-Schur Frechet derivative
    variance inflation `tau^2(i, j | S)` induced by finite observer noise `eta_q = (1 - r_q) / r_q`.
    """
    c_in = _as_f64_numpy(corr_mat)
    p = int(c_in.shape[0])
    rel_in = np.ones(p, dtype=np.float64) if reliabilities is None else _as_f64_numpy(reliabilities).reshape(-1)
    if p > 0 and rel_in.shape[0] != p:
        raise ValueError(f"`reliabilities` length {rel_in.shape[0]} does not match variable count {p}.")
    eff_alpha = float(alpha_ci if alpha_ci is not None else alpha)
    eff_m = int(n_views if n_views is not None else n_observers)
    eff_max_cond = int(max_cond_set if max_cond_set is not None else max_cond_size)
    if eff_max_cond < 0:
        raise ValueError(f"`max_cond_size` must be >= 0, got {eff_max_cond!r}.")

    z_crit = norm_ppf(1.0 - 0.5 * eff_alpha)
    skel = np.ones((p, p), dtype=bool)
    np.fill_diagonal(skel, False)
    if p <= 1:
        return skel, []

    rel_clipped = np.clip(rel_in, 1e-3, 1.0)
    eta_all = (1.0 - rel_clipped) / rel_clipped
    tch_diag_factor = 1.0 + 1.0 / float(max(1, eff_m - 1))
    all_sep_sets: dict[tuple[int, int], list[tuple[int, ...]]] = {}

    def _is_independent(i: int, j: int, cond: tuple[int, ...]) -> bool:
        if not cond:
            rho = float(np.clip(c_in[i, j], -0.999999, 0.999999))
            tau_sq = (1.0 + float(eta_all[i])) * (1.0 + float(eta_all[j]))
        else:
            r_ss = c_in[np.ix_(cond, cond)]
            vals, vecs = np.linalg.eigh(0.5 * (r_ss + r_ss.T))
            floor = max(1e-10, float(np.max(vals)) * 1e-10)
            r_ss_inv = (vecs * (1.0 / np.maximum(vals, floor))[None, :]) @ vecs.T
            r_si = c_in[list(cond), i]
            r_sj = c_in[list(cond), j]
            gam_i = r_ss_inv @ r_si
            gam_j = r_ss_inv @ r_sj
            sig_i_sq = max(1e-8, 1.0 - float(r_si @ gam_i))
            sig_j_sq = max(1e-8, 1.0 - float(r_sj @ gam_j))
            c_ij_s = float(c_in[i, j] - r_si @ gam_j)
            rho = float(np.clip(c_ij_s / math.sqrt(sig_i_sq * sig_j_sq), -0.999999, 0.999999))

            eta_s = eta_all[list(cond)]
            wi_eta_wi = float(eta_all[i]) + float(np.sum((gam_i * gam_i) * eta_s))
            wj_eta_wj = float(eta_all[j]) + float(np.sum((gam_j * gam_j) * eta_s))
            wi_eta_wj = float(np.sum((gam_i * gam_j) * eta_s))
            diag_tch_var = tch_diag_factor * float(np.sum((gam_i * gam_i) * (gam_j * gam_j) * (eta_s * eta_s)))
            tau_sq = (
                (1.0 + wi_eta_wi / sig_i_sq) * (1.0 + wj_eta_wj / sig_j_sq)
                + (wi_eta_wj * wi_eta_wj + diag_tch_var) / (sig_i_sq * sig_j_sq)
            )

        if edge_threshold is not None and abs(rho) < float(edge_threshold):
            return True
        n_eff_s = float(n_dof) / max(1.0, tau_sq)
        dof_z = n_eff_s - float(len(cond)) - 3.0
        if dof_z <= 1.0:
            return False
        z_stat = math.sqrt(dof_z) * abs(math.atanh(max(-0.999999, min(0.999999, rho))))
        return z_stat <= z_crit

    max_l = min(eff_max_cond, p - 2)
    for ell in range(0, max_l + 1):
        adj_frozen = [sorted(int(u) for u in np.where(skel[v])[0]) for v in range(p)]
        if all(len(adj_frozen[v]) - 1 < ell for v in range(p)):
            break

        to_remove: list[tuple[int, int]] = []
        for i in range(p):
            for j in range(i + 1, p):
                if not skel[i, j]:
                    continue
                nbrs_i = [u for u in adj_frozen[i] if u != j]
                nbrs_j = [u for u in adj_frozen[j] if u != i]
                cand_sets: set[tuple[int, ...]] = set()
                if len(nbrs_i) >= ell:
                    cand_sets.update(itertools.combinations(nbrs_i, ell))
                if len(nbrs_j) >= ell:
                    cand_sets.update(itertools.combinations(nbrs_j, ell))
                if not cand_sets:
                    continue

                valid_seps = [s_tup for s_tup in sorted(cand_sets) if _is_independent(i, j, s_tup)]
                if valid_seps:
                    to_remove.append((i, j))
                    all_sep_sets[(i, j)] = valid_seps
                    all_sep_sets[(j, i)] = valid_seps

        for i, j in to_remove:
            skel[i, j] = skel[j, i] = False

    v_structs: list[tuple[int, int, int]] = []
    for k in range(p):
        nbrs_k = [u for u in range(p) if skel[u, k]]
        for a_idx in range(len(nbrs_k)):
            for b_idx in range(a_idx + 1, len(nbrs_k)):
                i, j = nbrs_k[a_idx], nbrs_k[b_idx]
                if skel[i, j]:
                    continue
                seps = all_sep_sets.get((i, j))
                if seps and all(k not in s_tup for s_tup in seps):
                    v_structs.append((i, k, j))

    return skel, v_structs


def _has_directed_path(adj: np.ndarray, start: int, goal: int) -> bool:
    p = int(adj.shape[0])
    visited = [False] * p
    stack = [int(start)]
    visited[int(start)] = True
    while stack:
        u = stack.pop()
        if u == goal:
            return True
        for v in range(p):
            if adj[u, v] == 1 and adj[v, u] == 0 and not visited[v]:
                visited[v] = True
                stack.append(v)
    return False


def try_orient(adj: np.ndarray, u: int, v: int) -> bool:
    """Orient undirected `u -- v` as `u -> v` iff doing so creates no directed cycle."""
    if adj[u, v] == 1 and adj[v, u] == 1:
        if not _has_directed_path(adj, v, u):
            adj[v, u] = 0
            return True
    return False


def apply_meek_rules(adj: np.ndarray) -> bool:
    """Meek's (1995) sound and complete CPDAG orientation propagation rules R1-R4."""
    p = int(adj.shape[0])
    changed_any = False
    while True:
        changed = False
        for a in range(p):
            for b in range(p):
                if not (adj[a, b] == 1 and adj[b, a] == 1):
                    continue
                # R1: c -> a and c not adjacent to b => a -> b
                for c in range(p):
                    if c != b and adj[c, a] == 1 and adj[a, c] == 0 and adj[c, b] == 0 and adj[b, c] == 0:
                        if try_orient(adj, a, b):
                            changed = True
                            break
                if adj[b, a] == 0:
                    continue
                # R2: a -> c -> b => a -> b
                for c in range(p):
                    if adj[a, c] == 1 and adj[c, a] == 0 and adj[c, b] == 1 and adj[b, c] == 0:
                        if try_orient(adj, a, b):
                            changed = True
                            break
                if adj[b, a] == 0:
                    continue
                # R3: non-adjacent c1, c2 with a - c1 -> b and a - c2 -> b => a -> b
                undir_into_b = [
                    c
                    for c in range(p)
                    if c != a and c != b and adj[a, c] == 1 and adj[c, a] == 1 and adj[c, b] == 1 and adj[b, c] == 0
                ]
                for idx1 in range(len(undir_into_b)):
                    for idx2 in range(idx1 + 1, len(undir_into_b)):
                        c1, c2 = undir_into_b[idx1], undir_into_b[idx2]
                        if adj[c1, c2] == 0 and adj[c2, c1] == 0:
                            if try_orient(adj, a, b):
                                changed = True
                                break
                    if adj[b, a] == 0:
                        break
                if adj[b, a] == 0:
                    continue
                # R4 (background knowledge): a - c -> d -> b with c non-adjacent to b and d adjacent to a => a -> b
                for c in range(p):
                    if c in (a, b) or not (adj[a, c] == 1 and adj[c, a] == 1 and adj[c, b] == 0 and adj[b, c] == 0):
                        continue
                    for d in range(p):
                        if d in (a, b, c):
                            continue
                        if (
                            adj[c, d] == 1
                            and adj[d, c] == 0
                            and adj[d, b] == 1
                            and adj[b, d] == 0
                            and (adj[a, d] == 1 or adj[d, a] == 1)
                        ):
                            if try_orient(adj, a, b):
                                changed = True
                                break
                    if adj[b, a] == 0:
                        break
        if not changed:
            break
        changed_any = True
    return changed_any


def cochran_invariance_z(
    u: int,
    v: int,
    z_observer_panels: Sequence[Any],
    g_lists: Sequence[np.ndarray],
    clean_cov_w: Any,
) -> tuple[float, float]:
    """Cochran-orthogonal Three-Cornered Hat multi-environment invariance tests `(Z_within, Z_between)`.

    1. `Z_within` (Hoeffding 1948 order-2 U-statistic on group-demeaned observer cross-products):
       tests heteroskedastic mechanism invariance `E_g[c_{uv} - rho c_{uu}] == 0`, invariant to
       arbitrarily large per-group observer calibration offsets `b_{m,g}`.
    2. `Z_between` (Cross-observer group-mean attenuation Student-t transformed via Wallace 1959):
       tests mean-shift intervention invariance `E[M_{g,uu} - M_{g,vv}] = (1 - rho^2) mu_{g,u}^2 > 0`
       while cancelling independent observer batch drift `E[b_{m,g} b_{m',g}] == 0`.
    """
    panels_np = [_as_f64_numpy(mat) for mat in z_observer_panels]
    cov_np = _as_f64_numpy(clean_cov_w)
    m_views = len(panels_np)
    if m_views < 2 or not g_lists:
        return 0.0, 0.0
    n_rows = int(panels_np[0].shape[0])
    first_g = g_lists[0]
    if isinstance(first_g, (str, bytes)) or not hasattr(first_g, "__len__"):
        if len(g_lists) != n_rows:
            raise ValueError(f"`g_lists` label sequence length {len(g_lists)} does not match {n_rows} rows.")
        buckets: dict[object, list[int]] = {}
        for r_i, g_lbl in enumerate(g_lists):
            key = g_lbl.item() if isinstance(g_lbl, np.generic) else g_lbl
            buckets.setdefault(key, []).append(r_i)
        raw_lists: Sequence[Any] = [np.asarray(ix, dtype=np.int64) for ix in buckets.values()]
    else:
        raw_lists = g_lists
    valid_ix = [np.asarray(ix, dtype=np.int64) for ix in raw_lists if len(ix) >= 4]
    g_cnt = len(valid_ix)
    if g_cnt < 3:
        return 0.0, 0.0

    sd_u = math.sqrt(max(1e-12, float(cov_np[u, u])))
    sd_v = math.sqrt(max(1e-12, float(cov_np[v, v])))
    rho = float(np.clip(cov_np[u, v] / (sd_u * sd_v), -0.995, 0.995))
    inv_sd = np.array([1.0 / sd_u, 1.0 / sd_v], dtype=np.float64)

    panels_2d = [mat[:, [u, v]] * inv_sd[None, :] for mat in panels_np]
    n_pairs = m_views * (m_views - 1) // 2

    t_sum = 0.0
    var_sum = 0.0
    gms_per_view = [np.zeros((g_cnt, 2), dtype=np.float64) for _ in range(m_views)]

    for g_i, ix in enumerate(valid_ix):
        m_g = len(ix)
        sc_dof = math.sqrt(float(m_g) / float(m_g - 1))
        dms = []
        for w_i in range(m_views):
            sub = panels_2d[w_i][ix]
            gm_w = np.mean(sub, axis=0)
            gms_per_view[w_i][g_i] = gm_w
            dms.append((sub - gm_w[None, :]) * sc_dof)

        c_row = np.zeros((m_g, 2, 2), dtype=np.float64)
        for i_w in range(m_views):
            for j_w in range(i_w + 1, m_views):
                c_row += 0.5 * (
                    dms[i_w][:, :, None] * dms[j_w][:, None, :]
                    + dms[j_w][:, :, None] * dms[i_w][:, None, :]
                )
        c_row /= float(n_pairs)

        a_vec = c_row[:, 0, 0] - c_row[:, 1, 1]
        b_vec = rho * (2.0 * c_row[:, 0, 1] - rho * (c_row[:, 0, 0] + c_row[:, 1, 1]))
        t_g = (float(np.sum(a_vec)) * float(np.sum(b_vec)) - float(np.sum(a_vec * b_vec))) / float(m_g - 1)
        ad = a_vec - float(np.mean(a_vec))
        bd = b_vec - float(np.mean(b_vec))
        va = float(np.var(ad, ddof=1))
        vb = float(np.var(bd, ddof=1))
        cab = float(np.sum(ad * bd)) / float(m_g - 1)
        var_g = (float(m_g) / float(m_g - 1)) * (va * vb + cab * cab)
        t_sum += t_g
        var_sum += var_g

    z_within = t_sum / math.sqrt(max(1e-24, var_sum))

    for w_i in range(m_views):
        gms_per_view[w_i] -= np.mean(gms_per_view[w_i], axis=0, keepdims=True)
    m_between = np.zeros((g_cnt, 2, 2), dtype=np.float64)
    for i_w in range(m_views):
        for j_w in range(i_w + 1, m_views):
            m_between += 0.5 * (
                gms_per_view[i_w][:, :, None] * gms_per_view[j_w][:, None, :]
                + gms_per_view[j_w][:, :, None] * gms_per_view[i_w][:, None, :]
            )
    m_between *= float(g_cnt) / (float(n_pairs) * float(g_cnt - 1))
    diff_b = m_between[:, 0, 0] - m_between[:, 1, 1]
    sd_b = float(np.std(diff_b, ddof=1))
    if sd_b > 1e-12 and abs(rho) > 1e-6:
        t_b = float(np.mean(diff_b)) / (sd_b / math.sqrt(float(g_cnt)))
        nu = float(g_cnt - 1)
        z_between = math.copysign(math.sqrt(nu * math.log(1.0 + (t_b * t_b) / nu)), t_b)
    else:
        z_between = 0.0

    return float(z_within), float(z_between)


def lingam_wald_z(
    z_denoised: Any,
    clean_corr: Any,
    u: int,
    v: int,
) -> tuple[float, float]:
    """Pairwise DirectLiNGAM Wald z-statistics `(Z_skew, Z_kurt)` (Dodge & Rousson 2001; Hyvarinen & Smith 2013)."""
    z_np = _as_f64_numpy(z_denoised)
    corr_np = _as_f64_numpy(clean_corr)
    n = int(z_np.shape[0])
    if n < 20:
        return 0.0, 0.0
    zu_raw = z_np[:, u]
    zv_raw = z_np[:, v]
    su = float(np.std(zu_raw))
    sv = float(np.std(zv_raw))
    if su <= 1e-12 or sv <= 1e-12:
        return 0.0, 0.0

    zu = (zu_raw - float(np.mean(zu_raw))) / su
    zv = (zv_raw - float(np.mean(zv_raw))) / sv
    rho = float(np.clip(corr_np[u, v], -0.995, 0.995))

    s_res = math.sqrt(max(1e-6, 1.0 - rho * rho))
    r_v_given_u = (zv - rho * zu) / s_res
    r_u_given_v = (zu - rho * zv) / s_res
    t_zu = np.tanh(zu)
    t_zv = np.tanh(zv)
    t_rvu = np.tanh(r_v_given_u)
    t_ruv = np.tanh(r_u_given_v)

    k3_sum = float(np.mean(zu ** 3) + np.mean(zv ** 3))
    s3 = 1.0 if k3_sum >= 0.0 else -1.0
    if rho >= 0.0:
        psi3 = s3 * (t_zv * (t_ruv * t_ruv) - t_zu * (t_rvu * t_rvu))
    else:
        psi3 = s3 * ((t_zv * t_zv) * t_ruv - (t_zu * t_zu) * t_rvu)
    sd3 = float(np.std(psi3, ddof=1))
    z3 = float(np.mean(psi3)) / (sd3 / math.sqrt(float(n))) if sd3 > 1e-12 else 0.0

    k4_comb = float((np.mean(zu ** 4) - 3.0) + (np.mean(zv ** 4) - 3.0))
    s4 = 1.0 if k4_comb >= 0.0 else -1.0
    psi4 = s4 * rho * (zu * np.tanh(zv) - zv * np.tanh(zu))
    sd4 = float(np.std(psi4, ddof=1))
    z4 = float(np.mean(psi4)) / (sd4 / math.sqrt(float(n))) if sd4 > 1e-12 else 0.0

    return float(z3), float(z4)


__all__ = [
    "apply_meek_rules",
    "cochran_invariance_z",
    "lingam_wald_z",
    "pc_stable_conservative",
    "try_orient",
]
