"""Step 1 Wachter Jacobi-ensemble epistemic independence and echo-chamber audit (`audit_observers`).

Detects pairwise residual coupling (`rho_1 >= rho_threshold`) after projecting out the common
multi-observer manifold, collapsing clone/echo-chamber clusters via union-find into `m_eff`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..backend import resolve_backend
from ..results import AuditReport
from ..units import (
    LazyMatrix2D,
    ObserverInput,
    UnitSpec,
    check_monotonic_columns,
    compute_internal_mean_and_scale,
    resolve_views_and_units,
    slice_rows_2d,
    validate_nan_policy,
)
from .compression import MaxDimSpec, fit_view_compressor, target_compressed_rank, validate_max_dim
from .fit_hier import fit_two_level_mpcca_core
from .fit_single import fit_mpcca_core
from .infer_hier import infer_two_level
from .infer_single import infer_single_level
from .lazy_ops import prepare_encoded_view


def audit_observers(
    views: Mapping[str, ObserverInput],
    *,
    units: Optional[Mapping[str, UnitSpec]] = None,
    groups: Optional[Sequence[object]] = None,
    k_shared: int = 8,
    rho_threshold: float = 0.35,
    max_dim: MaxDimSpec = "auto",
    allow_monotonic: bool = False,
    nan_policy: str = "raise",
    device: Optional[Any] = None,
    dtype: Any = "float64",
) -> AuditReport:
    """Run Step 1 Wachter Jacobi-ensemble independence & echo-chamber audit across observers."""
    max_dim = validate_max_dim(max_dim)
    eff_nan = validate_nan_policy(nan_policy)
    B = resolve_backend(device, dtype, inputs=views)

    with B.context():
        names, mats, resolved_units = resolve_views_and_units(
            B, views, units, allow_nan=(eff_nan == "marginalize"), allow_lazy=True
        )
        n_observers = len(names)
        if n_observers < 2:
            return AuditReport(
                n_observers=n_observers,
                m_eff=n_observers,
                max_residual_rho=0.0,
                coupled_pairs=(),
                warnings=(),
                units=resolved_units,
            )

        n_rows = int(mats[0].shape[0])
        if n_rows < 4:
            raise ValueError(f"`audit_observers` requires at least 4 rows, got {n_rows}.")

        g_all = B.group_index(groups, n_rows) if groups is not None else None
        if not allow_monotonic:
            check_monotonic_columns(B, mats, names, resolved_units, g_all)

        encoded = [prepare_encoded_view(B, m, resolved_units[n])[:2] for n, m in zip(names, mats)]
        mats_int = [e[0] for e in encoded]
        pairs_list = [e[1] for e in encoded]

        # Deterministic permutation prevents regime-sorted tables from leaking mean shifts into test residuals
        rng_aud = np.random.default_rng(0)
        if g_all is not None and g_all.n_groups >= 4 and groups is not None:
            g_perm = rng_aud.permutation(g_all.n_groups)
            half_g = g_all.n_groups // 2
            tr_np = np.concatenate([g_all.host_lists[int(gi)] for gi in g_perm[:half_g]])
            te_np = np.concatenate([g_all.host_lists[int(gi)] for gi in g_perm[half_g:]])
            tr_idx = B.as_int(tr_np)
            te_idx = B.as_int(te_np)
            tr_g = B.group_index([groups[int(i)] for i in tr_np], len(tr_np))
            te_g = B.group_index([groups[int(i)] for i in te_np], len(te_np))
        else:
            perm = rng_aud.permutation(n_rows)
            tr_np = perm[: n_rows // 2]
            te_np = perm[n_rows // 2 :]
            tr_idx = B.as_int(tr_np)
            te_idx = B.as_int(te_np)
            tr_g = None
            te_g = None

        n_tr = len(tr_np)
        n_te = len(te_np)
        if n_te < 2:
            raise ValueError("Insufficient held-out rows in `audit_observers` (need >= 2 test rows).")

        n_eff_tr = max(2, (n_tr - tr_g.n_groups) if tr_g is not None else (n_tr - 1))
        wachter_cap = max(4, min(64, int(0.35 * n_eff_tr), int(0.75 * n_tr / max(2, n_observers - 1))))

        # Audit ALWAYS compresses per-observer (`other_mats=None`) so pairwise clone glitches aren't absorbed!
        tr_work, te_work, pairs_work = [], [], []
        for i in range(n_observers):
            m_cur = mats_int[i]
            d_i = int(m_cur.shape[1])
            has_p_i = bool(pairs_list[i])
            has_nan_i = m_cur.has_nan if isinstance(m_cur, LazyMatrix2D) else (not B.all(B.isfinite(m_cur)))
            r_comp = target_compressed_rank(d_i, has_p_i, n_eff_tr, max_dim)
            tr_sl = slice_rows_2d(B, m_cur, tr_np, tr_idx)
            te_sl = slice_rows_2d(B, m_cur, te_np, te_idx)
            if not has_nan_i and not has_p_i and (max_dim is not None or isinstance(m_cur, LazyMatrix2D)) and d_i > wachter_cap:
                r_aud = wachter_cap if r_comp is None else min(r_comp, wachter_cap)
                vc = fit_view_compressor(B, tr_sl, r_aud, other_mats=None)
                tr_work.append(vc.encode(B, tr_sl))
                te_work.append(vc.encode(B, te_sl))
                pairs_work.append(())
            elif not has_nan_i and r_comp is not None:
                vc = fit_view_compressor(B, tr_sl, min(r_comp, wachter_cap), other_mats=None)
                tr_work.append(vc.encode(B, tr_sl))
                te_work.append(vc.encode(B, te_sl))
                pairs_work.append(())
            elif has_nan_i and not has_p_i and max_dim is not None and d_i > wachter_cap:
                r_aud = wachter_cap if r_comp is None else min(r_comp, wachter_cap)
                tr_sub = tr_sl.to_dense_backend(B) if isinstance(tr_sl, LazyMatrix2D) else tr_sl
                mu_f, _, _ = compute_internal_mean_and_scale(B, tr_sub, ())
                tr_fill = B.where(B.isfinite(tr_sub), tr_sub, mu_f[None, :])
                vc = fit_view_compressor(B, tr_fill, r_aud, other_mats=None)
                tr_work.append(vc.encode(B, tr_sub))
                te_work.append(vc.encode(B, te_sl))
                pairs_work.append(())
            else:
                tr_work.append(tr_sl.to_dense_backend(B) if isinstance(tr_sl, LazyMatrix2D) else tr_sl)
                te_work.append(te_sl.to_dense_backend(B) if isinstance(te_sl, LazyMatrix2D) else te_sl)
                pairs_work.append(pairs_list[i])

        has_multirow_groups = (
            tr_g is not None
            and te_g is not None
            and n_tr > tr_g.n_groups
            and n_te > te_g.n_groups
        )

        z_tr_list, z_te_list = [], []
        for i in range(n_observers):
            mu_tr, sc_tr, act_tr = compute_internal_mean_and_scale(B, tr_work[i], pairs_work[i])
            m_tr_i = B.isfinite(tr_work[i])
            m_te_i = B.isfinite(te_work[i])
            ztr = B.where(m_tr_i, (tr_work[i] - mu_tr[None, :]) / sc_tr[None, :], 0.0)
            zte = B.where(m_te_i, (te_work[i] - mu_tr[None, :]) / sc_tr[None, :], 0.0)
            if has_multirow_groups and tr_g is not None and te_g is not None:
                cnt_tr = B.clip(tr_g.group_sums(B.to_float(m_tr_i)), min_val=1.0)
                gbar_tr = tr_g.group_sums(ztr) / cnt_tr
                g_mult_tr = (tr_g.counts >= 2.0)[tr_g.codes][:, None] & m_tr_i
                ztr = B.where(g_mult_tr, ztr - gbar_tr[tr_g.codes], B.where(m_tr_i, ztr, 0.0))

                cnt_te = B.clip(te_g.group_sums(B.to_float(m_te_i)), min_val=1.0)
                gbar_te = te_g.group_sums(zte) / cnt_te
                g_mult_te = (te_g.counts >= 2.0)[te_g.codes][:, None] & m_te_i
                zte = B.where(g_mult_te, zte - gbar_te[te_g.codes], B.where(m_te_i, zte, 0.0))

            act_f = B.to_float(act_tr)[None, :]
            z_tr_list.append(ztr * act_f)
            z_te_list.append(zte * act_f)

        def _split_half_cca(ri: Any, rj: Any) -> float:
            def _whiten_svd(ra: Any) -> tuple[Any, Any, Any]:
                na_f = float(max(1, int(ra.shape[0])))
                d_col = max(1, int(ra.shape[1]))
                reg_a = max(1e-4, B.scalar(B.sum(ra * ra)) / (na_f * float(d_col)) * 0.25)
                ua, sa, vha = B.svd(ra)
                nu_a = B.clip((sa * sa) / na_f + reg_a, min_val=1e-6)
                inv_sq = 1.0 / B.sqrt(nu_a)
                qa = ua * (sa * inv_sq)[None, :]
                return qa, vha, inv_sq

            def _eval_orient(ra_i: Any, rb_i: Any, ra_j: Any, rb_j: Any) -> float:
                na_int = max(1, int(ra_i.shape[0]))
                na = float(na_int)
                di, dj = int(ra_i.shape[1]), int(ra_j.shape[1])
                if di > 2 * na_int or dj > 2 * na_int:
                    qa_i, vhi, inv_i = _whiten_svd(ra_i)
                    qa_j, vhj, inv_j = _whiten_svd(ra_j)
                    u_s, _, vh_s = B.svd((qa_i.T @ qa_j) / na)
                    p_i = rb_i @ (vhi.T @ (inv_i * u_s[:, 0]))
                    p_j = rb_j @ (vhj.T @ (inv_j * vh_s[0, :]))
                else:
                    raw_ci = (ra_i.T @ ra_i) / na
                    raw_cj = (ra_j.T @ ra_j) / na
                    reg_i = max(1e-4, B.scalar(B.sum(B.diag_vec(raw_ci))) / max(1, di) * 0.25)
                    reg_j = max(1e-4, B.scalar(B.sum(B.diag_vec(raw_cj))) / max(1, dj) * 0.25)
                    vi, qi = B.eigh(raw_ci + B.eye(di) * reg_i)
                    vj, qj = B.eigh(raw_cj + B.eye(dj) * reg_j)
                    wi = (qi * (1.0 / B.sqrt(B.clip(vi, min_val=1e-6)))[None, :]) @ qi.T
                    wj = (qj * (1.0 / B.sqrt(B.clip(vj, min_val=1e-6)))[None, :]) @ qj.T
                    cross = ((ra_i @ wi).T @ (ra_j @ wj)) / na
                    u, _, vh = B.svd(cross)
                    p_i = rb_i @ (wi @ u[:, 0])
                    p_j = rb_j @ (wj @ vh[0, :])
                pi_c = p_i - B.mean(p_i)
                pj_c = p_j - B.mean(p_j)
                denom = B.scalar(B.std(pi_c, ddof=0) * B.std(pj_c, ddof=0)) + 1e-9
                return float(abs(B.scalar(B.mean(pi_c * pj_c))) / denom)

            if te_g is not None and te_g.n_groups >= 2:
                hg = te_g.n_groups // 2
                ix_a = B.as_int(np.concatenate(te_g.host_lists[:hg]))
                ix_b = B.as_int(np.concatenate(te_g.host_lists[hg:]))
                ri_a, ri_b = ri[ix_a], ri[ix_b]
                rj_a, rj_b = rj[ix_a], rj[ix_b]
            else:
                m_te = int(ri.shape[0])
                h2 = max(1, m_te // 2)
                ri_a, ri_b = ri[:h2], ri[h2:]
                rj_a, rj_b = rj[:h2], rj[h2:]
            if int(ri_b.shape[0]) < 2 or int(ri_a.shape[0]) < 2:
                return _eval_orient(ri, ri, rj, rj)
            return 0.5 * (_eval_orient(ri_a, ri_b, rj_a, rj_b) + _eval_orient(ri_b, ri_a, rj_b, rj_a))

        mpcca_resids: Optional[list[Any]] = None

        def _get_mpcca_resids() -> list[Any]:
            nonlocal mpcca_resids
            if mpcca_resids is not None:
                return mpcca_resids
            d_list = [int(m.shape[1]) for m in tr_work]
            if k_shared in d_list and all(d == d_list[0] for d in d_list):
                k_bound = k_shared
            else:
                sorted_d = sorted(d_list)
                k_bound = max(1, sorted_d[-2] - 1) if len(sorted_d) >= 2 and sorted_d[-2] >= 2 else 1
                if k_shared < min(d_list):
                    k_bound = k_shared
            k_cap = max(1, min(k_shared, k_bound, sum(d_list) - max(d_list), n_tr - 1))

            if tr_g is not None and te_g is not None and n_tr > tr_g.n_groups:
                means_f, a_f, pw_f, pb_f, sb_f, _ = fit_two_level_mpcca_core(
                    B, tr_work, pairs_work, tr_g, k_cap, n_iter=35
                )
                obs_te = {m_i: te_work[m_i] - means_f[m_i][None, :] for m_i in range(n_observers)}
                s_te, _, _, _, _, _ = infer_two_level(B, obs_te, te_g, a_f, pw_f, pb_f, sb_f, None)
            else:
                means_f, a_f, pw_f = fit_mpcca_core(B, tr_work, pairs_work, k_cap, n_iter=40)
                obs_te = {m_i: te_work[m_i] - means_f[m_i][None, :] for m_i in range(n_observers)}
                s_te, _, _, _, _ = infer_single_level(B, obs_te, a_f, pw_f, B.eye(k_cap), None)

            out_r = []
            for m_i in range(n_observers):
                _, sc_tr, act_tr = compute_internal_mean_and_scale(B, tr_work[m_i], pairs_work[m_i])
                d_act_m = int(B.scalar(B.sum(B.to_float(act_tr))))
                fin_te = B.isfinite(obs_te[m_i])
                r_std = B.where(fin_te, (obs_te[m_i] - s_te @ a_f[m_i].T) / sc_tr[None, :], 0.0)
                if has_multirow_groups and te_g is not None:
                    cnt_te = B.clip(te_g.group_sums(B.to_float(fin_te)), min_val=1.0)
                    gbar_te = te_g.group_sums(r_std) / cnt_te
                    g_mult_te = (te_g.counts >= 2.0)[te_g.codes][:, None] & fin_te
                    r_std = B.where(g_mult_te, r_std - gbar_te[te_g.codes], B.where(fin_te, r_std, 0.0))
                act_f = B.to_float(act_tr)
                r_std = r_std * act_f[None, :]
                a_s = (a_f[m_i] / sc_tr[:, None]) * act_f[:, None]
                if k_cap < d_act_m:
                    q_mat, _ = B.qr(a_s)
                    out_r.append(r_std - (r_std @ q_mat) @ q_mat.T)
                elif d_act_m >= 2:
                    u_a, _, _ = B.svd(a_s)
                    q_sub = u_a[:, : d_act_m - 1]
                    out_r.append(r_std - (r_std @ q_sub) @ q_sub.T)
                else:
                    out_r.append(r_std)
            mpcca_resids = out_r
            return out_r

        def _wachter_orth_resid(z_tr_m: Any, z_te_m: Any, others_tr: Any) -> Optional[Any]:
            nt, dm = int(z_tr_m.shape[0]), int(z_tr_m.shape[1])
            do = int(others_tr.shape[1])
            p = dm / float(nt)
            q = do / float(nt)
            if dm < 2 or (p + q) >= 0.95:
                return None
            cm = (z_tr_m.T @ z_tr_m) / float(nt) + 1e-4 * B.eye(dm)
            co = (others_tr.T @ others_tr) / float(nt) + 1e-4 * B.eye(do)
            vm, qm = B.eigh(cm)
            vo, qo = B.eigh(co)
            wm_inv = (qm * (1.0 / B.sqrt(B.clip(vm, min_val=1e-6)))[None, :]) @ qm.T
            wm_sq = (qm * B.sqrt(B.clip(vm, min_val=1e-6))[None, :]) @ qm.T
            wo_inv = (qo * (1.0 / B.sqrt(B.clip(vo, min_val=1e-6)))[None, :]) @ qo.T
            u_cca, sig, _ = B.svd(((z_tr_m @ wm_inv).T @ (others_tr @ wo_inv)) / float(nt))
            edge = math.sqrt(p * (1.0 - q)) + math.sqrt(q * (1.0 - p))
            n_sig = int(B.scalar(B.sum(B.to_float(sig > edge))))
            if n_sig >= dm:
                return None
            if n_sig == 0:
                return z_te_m
            q_orth, _ = B.qr(wm_sq @ u_cca[:, :n_sig])
            return z_te_m - (z_te_m @ q_orth) @ q_orth.T

        coupled: list[tuple[str, str, float]] = []
        parent = list(range(n_observers))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        max_rho = 0.0
        for i in range(n_observers):
            for j in range(i + 1, n_observers):
                ri_opt = None
                rj_opt = None
                if n_observers >= 4:
                    others = B.cat([z_tr_list[m] for m in range(n_observers) if m not in (i, j)], axis=1)
                    ri_opt = _wachter_orth_resid(z_tr_list[i], z_te_list[i], others)
                    rj_opt = _wachter_orth_resid(z_tr_list[j], z_te_list[j], others)
                if ri_opt is None or rj_opt is None:
                    fb = _get_mpcca_resids()
                    ri_p, rj_p = fb[i], fb[j]
                else:
                    ri_p, rj_p = ri_opt, rj_opt
                rho = _split_half_cca(ri_p, rj_p)
                max_rho = max(max_rho, rho)
                if rho >= rho_threshold:
                    coupled.append((names[i], names[j], round(rho, 4)))
                    pi, pj = find(i), find(j)
                    if pi != pj:
                        parent[pj] = pi

        m_eff = len({find(i) for i in range(n_observers)})
        warns = []
        if m_eff < 3:
            warns.append(f"M_eff={m_eff} < 3: cross-observer noise separation is underdetermined.")
        for a, b, r_val in coupled:
            warns.append(f"Coupled observers ({a}, {b}) share residual ρ₁={r_val:.3f}.")
        return AuditReport(
            n_observers=n_observers,
            m_eff=m_eff,
            max_residual_rho=round(max_rho, 4),
            coupled_pairs=tuple(coupled),
            warnings=tuple(warns),
            units=resolved_units,
        )
