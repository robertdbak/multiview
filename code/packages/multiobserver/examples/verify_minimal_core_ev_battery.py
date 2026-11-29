#!/usr/bin/env python3
"""Zero-iteration pure-NumPy verification of `minimal_core.pdf` Eqs. (1)-(8)
and `witnessbox-hub` Gates 1-12 on the official NASA Ames PCoE 18650 Li-Ion
Battery Aging Dataset (`N = 636` cycles across `4` physical battery cells:
`B0005`, `B0006`, `B0007`, `B0018`).

Reproduces every metric in `papers/patent_ev_battery_bms.typ` using strictly:
  - Fixed 4-minute (`240 s`) mid-pack (`V <= 3.80 V`) partial highway cruise
    features (`Terminal_VI`, `Thermal_NTC`) + pre-discharge multi-frequency
    `AC_Impedance_EIS` (`0` full-drain `Time[-1]` leakage, `0` Savitzky-Golay
    smoothing, `0` pre-PCA / Gram-Schmidt, all physical capacity regeneration
    jumps preserved).
  - Disjoint whole-cell holdout (`468` cycles across `B0005`, `B0006`, `B0018`
    -> zero-shot deployment on all `168` cycles of unseen cell `B0007`,
    `0` Capacity labels in Plane A calibration, `0` per-cell demeaning).
"""

from __future__ import annotations

import argparse
import glob
import os
import pathlib
import sys
import time

import numpy as np
import scipy.io as sio

REPO_PACKAGES = pathlib.Path(__file__).resolve().parents[3] / "packages"
for pkg in ("multiobserver", "observer-lab"):
    cand = REPO_PACKAGES / pkg
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))


def cov(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A.T @ B) / len(A)


def pinv_rank(M: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return (Vt[:k].T / s[:k]) @ U[:, :k].T


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def load_nasa_battery_cohort(data_dir: pathlib.Path):
    """Extract raw partial-window multi-witness arrays and full-drain audit ground truth."""
    mat_files = sorted(glob.glob(str(data_dir / "*.mat")))
    if not mat_files:
        raise FileNotFoundError(f"No NASA battery .mat files found in {data_dir}")

    by_name = {}
    eis_bins = [1, 4, 8, 12, 16, 20, 24, 29, 34, 39, 44]  # 11 frequencies -> D_3 = 22

    for p in mat_files:
        nm = os.path.basename(p).replace(".mat", "")
        mat = sio.loadmat(p)
        cycs = mat[nm][0, 0]["cycle"][0]
        types = [str(c["type"][0]) for c in cycs]
        pre_imp = [i for i in range(1, len(types)) if types[i] == "impedance" and types[i - 1] == "charge"]
        last_imp = cycs[pre_imp[0]]["data"][0, 0]
        last_chg = None

        vi_l, th_l, eis_l, y_l, r_l, cyc_l = [], [], [], [], [], []
        dn = 0
        for idx, c in enumerate(cycs):
            tp = types[idx]
            d = c["data"][0, 0]
            if tp == "charge":
                last_chg = d
            elif tp == "impedance" and idx > 0 and types[idx - 1] == "charge":
                last_imp = d
            elif tp == "discharge":
                dn += 1
                t = d["Time"].ravel().astype(float)
                v = d["Voltage_measured"].ravel().astype(float)
                im = d["Current_measured"].ravel().astype(float)
                vl = d["Voltage_load"].ravel().astype(float)
                tm = d["Temperature_measured"].ravel().astype(float)
                cap = float(d["Capacity"].flat[0])

                # Full-drain ground-truth observables (NEVER seen by any witness feature!)
                dt_f = np.diff(t, prepend=t[0])
                wh = float(np.sum(v * np.abs(im) * dt_f) / 3600.0)
                hi_mask = (v >= 3.20) & (im < -0.5)
                q_usable = float(np.sum(np.abs(im[hi_mask]) * dt_f[hi_mask]) / 3600.0)
                deep_mask = (v < 3.55) & (v >= 2.70) & (im < -0.5)
                q_deep = float(np.sum(np.abs(im[deep_mask]) * dt_f[deep_mask]) / 3600.0)

                # Fixed 240 s (4-min) mid-pack highway cruise window starting at V <= 3.80 V
                # (V stays in ~3.80 V -> 3.63 V; NEVER approaches deep-discharge 2.70 V cutoff!)
                k_on = int(np.where(im < -1.0)[0][0])
                below = np.where((np.arange(len(v)) >= k_on) & (v <= 3.80))[0]
                ks = int(below[0]) if len(below) else k_on + 5
                tau_s = t[ks:] - t[ks]

                # Witness 1: Terminal_VI (D_1 = 10, $0 onboard BMS voltage/current sense ADC)
                g_vi = np.array([20.0, 60.0, 110.0, 160.0, 200.0, 240.0])
                idx_vi = [ks + int(np.argmin(np.abs(tau_s - gt))) for gt in g_vi]
                idx_vl = [ks + int(np.argmin(np.abs(tau_s - gt))) for gt in (35.0, 135.0, 225.0)]
                vocv = float(v[max(0, k_on - 1)])
                ir_drop = (vocv - float(v[k_on])) / max(abs(float(im[k_on])), 0.5)
                f_vi = np.concatenate([[ir_drop], v[idx_vi] - float(v[ks]), vl[idx_vl]])

                # Witness 2: Thermal_NTC (D_2 = 7, $0.50 surface NTC thermistor)
                g_th = np.array([30.0, 80.0, 140.0, 190.0, 240.0])
                idx_th = [ks + int(np.argmin(np.abs(tau_s - gt))) for gt in g_th]
                t_cv = float(tm[0])
                if last_chg is not None:
                    tc = last_chg["Time"].ravel().astype(float)
                    vc = last_chg["Voltage_measured"].ravel().astype(float)
                    tmc = last_chg["Temperature_measured"].ravel().astype(float)
                    cidx = np.where((tc > 30.0) & (vc >= 4.19))[0]
                    if len(cidx) > 0:
                        k_cv = cidx[0] + int(np.argmin(np.abs((tc[cidx[0] :] - tc[cidx[0]]) - 300.0)))
                        t_cv = float(tmc[min(k_cv, len(tmc) - 1)])
                f_th = np.array(
                    [
                        float(tm[0]),
                        float(tm[ks]) - float(tm[k_on]),
                        float(tm[idx_th[0]] - tm[ks]),
                        float(tm[idx_th[1]] - tm[ks]),
                        float(tm[idx_th[2]] - tm[ks]),
                        float(tm[idx_th[4]] - tm[ks]),
                        t_cv,
                    ],
                    dtype=float,
                )

                # Witness 3: AC_Impedance_EIS (D_3 = 22, $5,000+ Lab/Station EIS Potentiostat)
                zb = last_imp["Battery_impedance"].ravel()
                f_eis = np.concatenate([np.real(zb[eis_bins]), np.imag(zb[eis_bins])])

                re_v = float(last_imp["Re"].flat[0])
                rct_v = float(last_imp["Rct"].flat[0])
                y_l.append(
                    [
                        100.0 * cap / 2.00,       # Capacity SoH (%)
                        100.0 * wh / 7.20,        # Deliverable Energy SoE (%)
                        100.0 * q_usable / 1.90,  # Usable Highway Range >=3.2V (%)
                        100.0 * q_deep / 0.85,    # Deep Knee Reserve <3.55V (%)
                    ]
                )
                r_l.append([1000.0 * cap, 1000.0 * rct_v, 1000.0 * (re_v + rct_v)])
                vi_l.append(f_vi)
                th_l.append(f_th)
                eis_l.append(f_eis)
                cyc_l.append(dn)

        by_name[nm] = (
            nm,
            np.array(vi_l, dtype=float),
            np.array(th_l, dtype=float),
            np.array(eis_l, dtype=float),
            np.array(y_l, dtype=float),
            np.array(r_l, dtype=float),
            np.array(cyc_l, dtype=int),
        )

    # Cohort order: 3 reference cells (B0005, B0006, B0018 = 468 cycles) -> 1 unseen cell (B0007 = 168 cycles)
    ordered = [by_name[k] for k in ("B0005", "B0006", "B0018", "B0007")]
    X_vi = np.vstack([c[1] for c in ordered])
    X_th = np.vstack([c[2] for c in ordered])
    X_eis = np.vstack([c[3] for c in ordered])
    y_pct = np.vstack([c[4] for c in ordered])
    r_aux = np.vstack([c[5] for c in ordered])  # [Cap_mAh, Rct_mOhm, R_tot_mOhm]
    cyc_idx = np.concatenate([c[6] for c in ordered])
    grp = np.concatenate([np.full(len(c[4]), f"G{i}_{c[0]}") for i, c in enumerate(ordered)])
    return X_vi, X_th, X_eis, y_pct, r_aux, cyc_idx, grp


def fit_and_run_minimal_core(Z_tr: list[np.ndarray], K: int = 3):
    partners = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    P_hat, Psi_hat = [], []
    for m in range(3):
        b, c = partners[m]
        Pm = 0.5 * (cov(Z_tr[m], Z_tr[b]) @ pinv_rank(cov(Z_tr[c], Z_tr[b]), K) @ cov(Z_tr[c], Z_tr[m]))
        Pm = Pm + Pm.T
        Smm = cov(Z_tr[m], Z_tr[m])
        ew, ev = np.linalg.eigh(Pm)
        Pm_psd = (ev * np.clip(ew, 0.0, None)) @ ev.T
        ew2, ev2 = np.linalg.eigh(Smm - Pm_psd)
        P_hat.append(Pm_psd)
        Psi_hat.append((ev2 * np.maximum(ew2, 0.08)) @ ev2.T)

    ew_b, ev_b = np.linalg.eigh(P_hat[0])
    S_b = ev_b[:, -K:].T
    Sigma_s = np.diag(np.maximum(ew_b[-K:], 1e-2))
    Sigma_s_inv = np.linalg.inv(Sigma_s)
    A_tilde = [(P_hat[0] if m == 0 else cov(Z_tr[m], Z_tr[0])) @ S_b.T @ Sigma_s_inv for m in range(3)]

    def fuse(Z_list: list[np.ndarray], active_idx: list[int]):
        Lam = Sigma_s_inv.copy()
        rhs = np.zeros((len(Z_list[0]), K))
        for m in active_idx:
            Psi_inv = np.linalg.inv(Psi_hat[m])
            Lam = Lam + A_tilde[m].T @ Psi_inv @ A_tilde[m]
            rhs = rhs + Z_list[m] @ Psi_inv @ A_tilde[m]
        Lam_inv = np.linalg.inv(Lam)
        s_hat = rhs @ Lam_inv.T
        F_mat = Lam - Sigma_s_inv
        G_F = np.linalg.pinv(F_mat, rcond=1e-6)
        s_ls = rhs @ G_F.T
        reg_mat = F_mat - F_mat @ Lam_inv @ F_mat
        reg_score = np.einsum("ni,ij,nj->n", s_ls, reg_mat, s_ls)
        per_mon = [
            np.sum(((Z_list[m] - s_ls @ A_tilde[m].T) @ np.linalg.inv(Psi_hat[m])) * (Z_list[m] - s_ls @ A_tilde[m].T), axis=1)
            for m in active_idx
        ]
        return s_hat, Lam_inv, sum(per_mon), per_mon, reg_score

    return P_hat, Psi_hat, Sigma_s, A_tilde, fuse


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure minimal_core Eqs. 1-8 on NASA 18650 EV/Grid Battery Cohort.")
    ap.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/mw_practical_data/nasa_bat_repo"),
    )
    args = ap.parse_args()

    X_vi, X_th, X_eis, y_pct, r_aux, cyc_idx, grp = load_nasa_battery_cohort(args.data_dir)
    views_raw = [
        ("Terminal_VI", X_vi),       # D_1 = 10 ($0 onboard BMS ADC)
        ("Thermal_NTC", X_th),       # D_2 = 7  ($0.50 surface thermistor)
        ("AC_Impedance_EIS", X_eis), # D_3 = 22 ($5,000+ Lab/Station EIS)
    ]
    ug = np.unique(grp)
    n_te = max(1, int(round(len(ug) * 0.25)))
    te = np.isin(grp, ug[-n_te:])
    tr = ~te

    mus = [X[tr].mean(0) for _, X in views_raw]
    sds = [np.maximum(X[tr].std(0), 1e-6) for _, X in views_raw]
    Z_tr = [(X[tr] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]
    Z_te = [(X[te] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]

    y_mu = y_pct[tr].mean(0)
    y_tr, y_te = y_pct[tr] - y_mu, y_pct[te] - y_mu
    r_mu = r_aux[tr].mean(0)
    r_tr, r_te = r_aux[tr] - r_mu, r_aux[te] - r_mu

    K = 3
    P_hat, Psi_hat, Sigma_s, A_tilde, fuse = fit_and_run_minimal_core(Z_tr, K=K)

    print(f"=== NASA Ames 18650 Battery Cohort (N={len(y_pct)} cycles: {tr.sum()} train [3 cells] / {te.sum()} unseen-cell test [B0007]) ===")
    print(f"  Unseen B0007 Capacity span: {r_aux[te, 0][0]:.1f} mAh ({y_pct[te, 0][0]:.1f}% SoH) -> {r_aux[te, 0].min():.1f} mAh ({y_pct[te, 0].min():.1f}% SoH)")
    print("\n[1] Theorem 1.1 Blind Cross-Physics Variance Split (0 Capacity / EIS labels used):")
    for m, (nm, _) in enumerate(views_raw):
        Smm = cov(Z_tr[m], Z_tr[m])
        sh = float(np.trace(P_hat[m]) / np.trace(Smm))
        print(
            f"  {nm:16s} (D={Z_tr[m].shape[1]:2d}): tr(Sigma)={np.trace(Smm):5.2f} -> "
            f"Shared={np.trace(P_hat[m]):5.2f} ({sh:5.1%}), Private={np.trace(Smm)-np.trace(P_hat[m]):5.2f} ({1.0-sh:5.1%})"
        )

    s_tr_3, L3_inv, conf_tr, _, reg_tr = fuse(Z_tr, [0, 1, 2])
    thresh_tr99 = float(np.percentile(conf_tr, 99))
    A_y = cov(y_tr, s_tr_3) @ np.linalg.inv(cov(s_tr_3, s_tr_3))
    A_r = cov(r_tr, s_tr_3) @ np.linalg.inv(cov(s_tr_3, s_tr_3))

    s_te_3, _, conf_te_clean, _, reg_te_clean = fuse(Z_te, [0, 1, 2])
    s_te_bms, L2_inv, _, _, _ = fuse(Z_te, [0, 1])
    s_te_vi, L1_inv, _, _, _ = fuse(Z_te, [0])
    _, L_th_inv, _, _, _ = fuse(Z_te, [1])
    _, L_eis_inv, _, _, _ = fuse(Z_te, [2])

    print("\n[2] Section 3.2 Hua Posterior Precision Cascade:")
    prior_tr = float(np.trace(Sigma_s))
    for lbl, Linv in [
        ("Prior (0 active sensors)", Sigma_s),
        ("AC_Impedance_EIS alone ($5,000, D=22)", L_eis_inv),
        ("Thermal_NTC alone ($0.50, D=7)", L_th_inv),
        ("Solo Terminal_VI ADC ($0, D=10)", L1_inv),
        ("Onboard Pack BMS: VI + NTC ($0.50, D=17)", L2_inv),
        ("Full 3-Physics Station: VI+NTC+EIS ($5k, D=39)", L3_inv),
    ]:
        rem = 100.0 * float(np.trace(Linv)) / prior_tr
        print(f"  {lbl:46s}: {rem:5.1f}% rem. variance ({100.0/rem:5.2f}x precision)")

    # 10-sigma loose BMS sense-wire glitch on Terminal_VI (30% of unseen cycles)
    rng = np.random.default_rng(0)
    fault_cycles = rng.random(len(y_te)) < 0.30
    Z_te_fault = [z.copy() for z in Z_te]
    Z_te_fault[0][fault_cycles] += rng.normal(0.0, 10.0, size=(fault_cycles.sum(), Z_te[0].shape[1]))

    s_te_f, _, conf_te_f, per_mon_f, _ = fuse(Z_te_fault, [0, 1, 2])
    worst_mon = np.argmax(np.stack(per_mon_f, axis=1), axis=1)
    s_drop = {m: fuse(Z_te_fault, [j for j in range(3) if j != m])[0] for m in range(3)}
    s_guarded = np.array([s_drop[int(worst_mon[i])][i] if conf_te_f[i] > thresh_tr99 else s_te_f[i] for i in range(len(s_te_f))])

    _, _, conf_tr_bms, _, _ = fuse(Z_tr, [0, 1])
    th_bms99 = float(np.percentile(conf_tr_bms, 99))
    s_bms_f, _, conf_bms_f, pm_bms_f, _ = fuse(Z_te_fault, [0, 1])
    wm_bms = np.argmax(np.stack(pm_bms_f, axis=1), axis=1)
    s_bms_drop = {0: fuse(Z_te_fault, [1])[0], 1: fuse(Z_te_fault, [0])[0]}
    s_bms_guarded = np.array([s_bms_drop[int(wm_bms[i])][i] if conf_bms_f[i] > th_bms99 else s_bms_f[i] for i in range(len(s_bms_f))])

    # Check single-sensor fault ID across all 3 sensors independently
    id_hits = []
    for m_fault in range(3):
        Zf_m = [z.copy() for z in Z_te]
        Zf_m[m_fault][fault_cycles] += rng.normal(0.0, 10.0, size=(fault_cycles.sum(), Z_te[m_fault].shape[1]))
        _, _, _, pm_m, _ = fuse(Zf_m, [0, 1, 2])
        wm_m = np.argmax(np.stack(pm_m, axis=1), axis=1)
        id_hits.append(float(np.mean(wm_m[fault_cycles] == m_fault)))

    # Baselines: 3-Sensor Unsupervised PCA & 39-Channel Raw OLS
    X_cat_tr, X_cat_te_c, X_cat_te_f = np.hstack(Z_tr), np.hstack(Z_te), np.hstack(Z_te_fault)
    w_ols = np.linalg.pinv(X_cat_tr) @ y_tr
    w_ols_r = np.linalg.pinv(X_cat_tr) @ r_tr
    _, _, Vt_pca = np.linalg.svd(X_cat_tr, full_matrices=False)
    w_pca = np.linalg.pinv(X_cat_tr @ Vt_pca[:K].T) @ y_tr
    w_pca_r = np.linalg.pinv(X_cat_tr @ Vt_pca[:K].T) @ r_tr

    # PCA Mahalanobis / residual threshold (99th train percentile)
    pca_res_tr = np.sum((X_cat_tr - (X_cat_tr @ Vt_pca[:K].T) @ Vt_pca[:K]) ** 2, axis=1)
    pca_th99 = float(np.percentile(pca_res_tr, 99))
    pca_res_te_c = np.sum((X_cat_te_c - (X_cat_te_c @ Vt_pca[:K].T) @ Vt_pca[:K]) ** 2, axis=1)
    # Standard joint Mahalanobis threshold on concatenated 39 channels
    S_cat_inv = np.linalg.pinv(cov(X_cat_tr, X_cat_tr))
    mahal_tr99 = float(np.percentile(np.sum((X_cat_tr @ S_cat_inv) * X_cat_tr, axis=1), 99))
    mahal_te_f = np.sum((X_cat_te_f @ S_cat_inv) * X_cat_te_f, axis=1)

    mae = lambda a, b: float(np.mean(np.abs(a - b)))
    print("\n[3] Unseen Cell B0007 Multi-Target Accuracy (% of Nominal Rating + mAh + Virtual EIS mOhm):")
    t_hdr = "Cap.SoH% | SoE_Wh% | Usable% | DeepRes% || Overall% || Cap(mAh) | Rct(mOhm) | Re+Rct(mOhm)"
    print(f"  {'System':34s}: {t_hdr}")
    for name, pred_y, pred_r, mask in [
        ("$5k 3-Sensor PCA (clean)", (X_cat_te_c @ Vt_pca[:K].T) @ w_pca, (X_cat_te_c @ Vt_pca[:K].T) @ w_pca_r, slice(None)),
        ("$5k 39-Channel Raw OLS (clean)", X_cat_te_c @ w_ols, X_cat_te_c @ w_ols_r, slice(None)),
        ("Ours Tier A: $5k 3-Physics (clean)", s_te_3 @ A_y.T, s_te_3 @ A_r.T, slice(None)),
        ("Ours Tier B: $0.50 VI+NTC BMS", s_te_bms @ A_y.T, s_te_bms @ A_r.T, slice(None)),
        ("Ours Tier C: $0 Solo VI ADC", s_te_vi @ A_y.T, s_te_vi @ A_r.T, slice(None)),
        ("$5k 39-Ch OLS (10s sense-wire)", X_cat_te_f @ w_ols, X_cat_te_f @ w_ols_r, fault_cycles),
        ("$5k 3-Sensor PCA (10s sense-wire)", (X_cat_te_f @ Vt_pca[:K].T) @ w_pca, (X_cat_te_f @ Vt_pca[:K].T) @ w_pca_r, fault_cycles),
        ("Ours Tier B + Eq.5 Guard (10s)", s_bms_guarded @ A_y.T, s_bms_guarded @ A_r.T, fault_cycles),
        ("Ours Tier A + Eq.5 Guard (10s)", s_guarded @ A_y.T, s_guarded @ A_r.T, fault_cycles),
    ]:
        cols_y = " | ".join(f"{mae(y_te[mask, j], pred_y[mask, j]):7.2f}%" for j in range(4))
        ov = mae(y_te[mask], pred_y[mask])
        c_mah = mae(r_te[mask, 0], pred_r[mask, 0])
        c_rct = mae(r_te[mask, 1], pred_r[mask, 1])
        c_rtot = mae(r_te[mask, 2], pred_r[mask, 2])
        print(f"  {name:34s}: {cols_y} ||  {ov:6.2f}% || {c_mah:7.1f}  |  {c_rct:7.2f}  |   {c_rtot:7.2f}")

    fp_eq5 = 100.0 * float(np.mean(conf_te_clean > thresh_tr99))
    fp_pca = 100.0 * float(np.mean(pca_res_te_c > pca_th99))
    mahal_glitch_fire = 100.0 * float(np.mean(mahal_te_f[fault_cycles] > mahal_tr99))
    print(
        f"\n[4] Eq. (5) Limp-Mode Guard: Clean med={np.median(conf_te_clean):.1f}, Train99%={thresh_tr99:.1f}, "
        f"Fault med={np.median(conf_te_f[fault_cycles]):.1f} ({int(np.sum(conf_te_f[fault_cycles] > thresh_tr99))}/{int(fault_cycles.sum())} caught), "
        f"AUROC={auroc(fault_cycles.astype(int), conf_te_f):.4f}"
    )
    print(
        f"  False crisis/limp alarms: Joint Mahal on glitch={mahal_glitch_fire:.1f}% | PCA clean={fp_pca:.1f}% | "
        f"Disclosed Eq.5={fp_eq5:.1f}% | 3-Sensor Fault ID={100.0*np.mean(id_hits):.1f}% ({[round(100*x,1) for x in id_hits]})"
    )

    # [5] Reference-cohort sample-size convergence N = 45 -> 468 cycles & Edge BMS MCU footprint
    tr_idx = np.where(tr)[0]
    rng_n = np.random.default_rng(42)
    N_grid = [45, 75, 150, 300, len(tr_idx)]
    print("\n[5] Unlabeled Reference-Cohort Sample-Size Convergence (N cycles):")
    for N_sub in N_grid:
        n_rep = 1 if N_sub == len(tr_idx) else 20
        vals = []
        for _ in range(n_rep):
            sub = tr_idx if N_sub == len(tr_idx) else rng_n.choice(tr_idx, size=N_sub, replace=False)
            m_s = [X[sub].mean(0) for _, X in views_raw]
            s_s = [np.maximum(X[sub].std(0), 1e-6) for _, X in views_raw]
            Ztr_s = [(X[sub] - mu) / sd for (_, X), mu, sd in zip(views_raw, m_s, s_s)]
            Zte_s = [(X[te] - mu) / sd for (_, X), mu, sd in zip(views_raw, m_s, s_s)]
            ytr_s, yte_s = y_pct[sub] - y_pct[sub].mean(0), y_pct[te] - y_pct[sub].mean(0)
            _, _, _, _, fuse_s = fit_and_run_minimal_core(Ztr_s, K=K)
            str_s, _, _, _, _ = fuse_s(Ztr_s, [0, 1, 2])
            ste_s, _, _, _, _ = fuse_s(Zte_s, [0, 1, 2])
            Ay_s = cov(ytr_s, str_s) @ np.linalg.inv(cov(str_s, str_s))
            vals.append(float(np.mean(np.abs(yte_s - ste_s @ Ay_s.T))))
        print(f"  N = {N_sub:3d} cycles: Overall MAE = {np.mean(vals):.2f}% (±{np.std(vals):.2f}%)")

    # Edge BMS compiled operator: W_bms (4 x 17) + mu_bms (17) + sd_bms (17) + y_mu (4) + L2_inv (3x3) in float32
    Psi0_inv, Psi1_inv = np.linalg.inv(Psi_hat[0]), np.linalg.inv(Psi_hat[1])
    W_bms = A_y @ L2_inv @ np.hstack([A_tilde[0].T @ Psi0_inv, A_tilde[1].T @ Psi1_inv])  # (4, 17)
    W_vi = A_y @ L1_inv @ (A_tilde[0].T @ Psi0_inv)  # (4, 10)
    bms_bytes = (W_bms.size + 17 + 17 + 4 + L2_inv.size) * 4   # float32 static flash bytes
    vi_bytes = (W_vi.size + 10 + 10 + 4 + L1_inv.size) * 4     # float32 static flash bytes
    x17 = np.hstack([Z_te[0], Z_te[1]]).astype(np.float32)
    W_bms32 = W_bms.T.astype(np.float32)
    y_mu32 = y_mu.astype(np.float32)
    # Benchmark per-cycle inference latency
    t0 = time.perf_counter()
    for _ in range(2000):
        _ = y_mu32 + x17 @ W_bms32
    us_per_cycle = ((time.perf_counter() - t0) / (2000 * len(x17))) * 1e6
    print(
        f"\n[6] Onboard Edge BMS Runtime: $0.50 VI+NTC filter={bms_bytes} B ({W_bms.size} MACs, {us_per_cycle:.2f} us/cycle) | "
        f"$0 Solo VI filter={vi_bytes} B ({W_vi.size} MACs)"
    )

    # [7] Observer-Lab Audit Verification (if observer_lab available)
    try:
        _pkg_mw = pathlib.Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(_pkg_mw))
        sys.path.insert(0, str(_pkg_mw.parent / "observer-lab"))
        from observer_lab import ObserverDeck, ObserverSpec, ObserverStudy, StudySpec

        spec = StudySpec(
            name="ev_battery_bms",
            mode="regression",
            observer_specs={
                "Terminal_VI": ObserverSpec("Terminal_VI", unit="V", scrub_sink=False),
                "Thermal_NTC": ObserverSpec("Thermal_NTC", unit="C", scrub_sink=False),
                "AC_Impedance_EIS": ObserverSpec("AC_Impedance_EIS", unit="Ohm", scrub_sink=False),
            },
            k_shared=10,
            allow_joint="force_false",
            allow_student_t="force_gaussian",
            test_fraction=0.25,
        )
        deck = ObserverDeck(
            observers={"Terminal_VI": X_vi, "Thermal_NTC": X_th, "AC_Impedance_EIS": X_eis},
            y=y_pct,
            holdout_groups=grp,
        )
        rep, _ = ObserverStudy(spec).fit(deck)
        print(
            f"\n[7] Observer-Lab Study: status={rep.overall_status}, M_eff={rep.recipe.m_eff}, "
            f"regime_ood={rep.recipe.regime_ood_threshold:.2f}, conflict_ood={rep.recipe.conflict_ood_threshold:.2f}"
        )
    except ImportError:
        pass


if __name__ == "__main__":
    main()
