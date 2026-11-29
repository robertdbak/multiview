#!/usr/bin/env python3
"""Zero-iteration pure-NumPy verification of `minimal_core.pdf` Eqs. (1)-(7)
on the ENEA Italian Street-Canyon Multi-Sensor Chemical Field Dataset (`AirQualityUCI.csv`,
De Vito et al., Sensors and Actuators B, 2008: `9,357` hourly outdoor recordings across 12 months).

Reproduces every number in `papers/patent_chemical_gas_sensing.typ` using ONLY `numpy`
matrix multiplication, SVD `{1}`-inverse, and matrix inversion (zero EM loops, zero
centered/future smoothing, zero week/month target demeaning, zero external ML dependencies).
"""

from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import time
import numpy as np


def cov(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A.T @ B) / len(A)


def pinv_safe(M: np.ndarray, k: int, rcond: float = 0.01) -> np.ndarray:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    k_eff = min(k, len(s))
    keep = s[:k_eff] >= (s[0] * rcond)
    return (Vt[:k_eff][keep].T / s[:k_eff][keep]) @ U[:, :k_eff][:, keep].T


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def top_cca(A: np.ndarray, B: np.ndarray) -> float:
    a0 = A - A.mean(axis=0, keepdims=True)
    b0 = B - B.mean(axis=0, keepdims=True)
    qa, _ = np.linalg.qr(a0, mode="reduced")
    qb, _ = np.linalg.qr(b0, mode="reduced")
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return float(np.clip(s[0], 0.0, 1.0))


def load_air_quality_uci(csv_path: pathlib.Path):
    """Parse `AirQualityUCI.csv` (`;` delimiter, `,` decimal separator, `-200` sentinel trap)."""
    lines = csv_path.read_text(encoding="latin-1").splitlines()
    ts_list: list[dt.datetime] = []
    vals_list: list[list[float]] = []
    for line in lines[1:]:
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < 15 or not parts[0]:
            continue
        dd, mm, yyyy = map(int, parts[0].split("/"))
        hh, mi, ss = map(int, parts[1].split("."))
        ts_list.append(dt.datetime(yyyy, mm, dd, hh, mi, ss))
        vals_list.append([float(p.replace(",", ".")) for p in parts[2:15]])

    arr = np.asarray(vals_list, dtype=np.float64)
    ts = np.asarray(ts_list)

    # Columns in `arr` (indices 0..12):
    #   0: CO(GT) [mg/m3 NDIR]          6: PT08.S3(NOx) [WO3 #1]
    #   1: PT08.S1(CO) [SnO2]           7: NO2(GT) [ug/m3 Chemilum.]
    #   2: NMHC(GT) [>90% -200, drop]   8: PT08.S4(NO2) [WO3 #2]
    #   3: C6H6(GT) [ug/m3 GC Benzene]  9: PT08.S5(O3) [In2O3]
    #   4: PT08.S2(NMHC) [TiO2]        10: T [C], 11: RH [%], 12: AH [g/m3]
    sensor_cols = [1, 4, 6, 8, 9, 10, 11, 12]
    target_cols = [0, 3, 5, 7]

    # Gate 1 Strict Finite Contract: require 4 consecutive live sensor hours (t-3..t > -199)
    # so backward differences NEVER cross a -200 hardware-offline gap!
    L = 4
    live_raw = np.all(arr[:, sensor_cols] > -199.0, axis=1)
    causal_valid = live_raw.copy()
    for lag in range(1, L):
        causal_valid[lag:] &= live_raw[:-lag]
    causal_valid[: L - 1] = False
    targ_valid = np.all(arr[:, target_cols] > -199.0, axis=1)

    def d1(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        out[1:] = x[1:] - x[:-1]
        return out

    def spread4(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        win = np.column_stack([x[3:], x[2:-1], x[1:-2], x[:-3]])
        out[3:] = np.max(win, axis=1) - np.min(win, axis=1)
        return out

    # M = 4 heterogeneous semiconductor & microclimate witnesses (D_1=5, D_2=3, D_3=4, D_4=6; total D=18)
    w1 = np.column_stack([arr[:, 1], d1(arr[:, 1]), arr[:, 9], d1(arr[:, 9]), spread4(arr[:, 1])])
    w2 = np.column_stack([arr[:, 4], d1(arr[:, 4]), spread4(arr[:, 4])])
    w3 = np.column_stack([arr[:, 6], d1(arr[:, 6]), arr[:, 8], d1(arr[:, 8])])
    w4 = np.column_stack([arr[:, 10], arr[:, 11], arr[:, 12], d1(arr[:, 10]), d1(arr[:, 11]), d1(arr[:, 12])])

    views_full = [
        ("SnO2_In2O3", w1),   # D_1 = 5 (~$6 dual SnO2 + In2O3 MOX)
        ("TiO2", w2),         # D_2 = 3 (~$4 solo TiO2 photo-active MOX)
        ("WO3_Pair", w3),     # D_3 = 4 (~$8 stacked dual WO3 array, Gate 6 merged)
        ("ThermoHygro", w4),  # D_4 = 6 (~$7 T / RH / AH microclimate sensor)
    ]
    y_all = arr[:, target_cols]
    t_names = ["CO (mg/m3)", "C6H6 (ug/m3)", "NOx (ppb)", "NO2 (ug/m3)"]
    weeks_all = np.asarray([f"{t.isocalendar()[0]}-W{t.isocalendar()[1]:02d}" for t in ts])
    return arr, ts, weeks_all, causal_valid, targ_valid, views_full, y_all, t_names


def fit_minimal_core_air(Z_tr_s: list[np.ndarray], K: int = 7, max_shared: float = 0.90):
    """Closed-form Theorem 1.1 & 1.2 calibration on unlabeled multi-sensor stream `Z_tr_s`."""
    disjoint_splits = {
        0: ([1, 3], [2]),
        1: ([0], [2, 3]),
        2: ([0], [1, 3]),
        3: ([0, 1], [2]),
    }
    P_hat: list[np.ndarray] = []
    Psi_hat: list[np.ndarray] = []
    for m in range(4):
        b_idx, c_idx = disjoint_splits[m]
        Zb = np.hstack([Z_tr_s[j] for j in b_idx])
        Zc = np.hstack([Z_tr_s[j] for j in c_idx])
        Pm = 0.5 * (cov(Z_tr_s[m], Zb) @ pinv_safe(cov(Zc, Zb), K, rcond=0.01) @ cov(Zc, Z_tr_s[m]))
        Pm = Pm + Pm.T
        Smm = cov(Z_tr_s[m], Z_tr_s[m])
        sw, sv = np.linalg.eigh(Smm)
        sw_pos = np.maximum(sw, 1e-8)
        S_inv_half = (sv / np.sqrt(sw_pos)) @ sv.T
        S_half = (sv * np.sqrt(sw_pos)) @ sv.T
        P_wh = 0.5 * (S_inv_half @ Pm @ S_inv_half + (S_inv_half @ Pm @ S_inv_half).T)
        pw, pv = np.linalg.eigh(P_wh)
        Pm_psd = S_half @ ((pv * np.clip(pw, 0.0, max_shared)) @ pv.T) @ S_half
        Psi_m = Smm - Pm_psd + 1e-6 * np.eye(Smm.shape[0])
        P_hat.append(Pm_psd)
        Psi_hat.append(0.5 * (Psi_m + Psi_m.T))

    # Common K-dimensional shared basis across all M=4 noise-scrubbed blocks
    C_sh = cov(np.hstack(Z_tr_s), np.hstack(Z_tr_s))
    off = 0
    for m in range(4):
        dm = Z_tr_s[m].shape[1]
        C_sh[off : off + dm, off : off + dm] = P_hat[m]
        off += dm
    ew_g, ev_g = np.linalg.eigh(0.5 * (C_sh + C_sh.T))
    Sigma_s = np.diag(np.maximum(ew_g[-K:], 1e-4))
    Sigma_s_inv = np.linalg.inv(Sigma_s)
    A_tilde: list[np.ndarray] = []
    off = 0
    for m in range(4):
        dm = Z_tr_s[m].shape[1]
        A_tilde.append(ev_g[off : off + dm, -K:])
        off += dm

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
        s_ls = rhs @ np.linalg.pinv(F_mat, rcond=1e-6).T
        reg_mat = F_mat - F_mat @ Lam_inv @ F_mat
        reg_sq = np.einsum("ni,ij,nj->n", s_ls, reg_mat, s_ls)
        per_mon = [
            np.sum(
                ((Z_list[m] - s_ls @ A_tilde[m].T) @ np.linalg.inv(Psi_hat[m]))
                * (Z_list[m] - s_ls @ A_tilde[m].T),
                axis=1,
            )
            for m in active_idx
        ]
        return s_hat, Lam_inv, reg_sq, sum(per_mon), per_mon

    return P_hat, Psi_hat, Sigma_s, Sigma_s_inv, A_tilde, fuse


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure minimal_core Eqs. 1-7 on ENEA AirQualityUCI.")
    ap.add_argument(
        "--data",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/mw_practical_data/air_quality/AirQualityUCI.csv"),
    )
    args = ap.parse_args()

    arr, ts, weeks_all, causal_valid, targ_valid, views_full, y_all, t_names = load_air_quality_uci(args.data)
    idx_sens = np.where(causal_valid)[0]
    idx_both = np.where(causal_valid & targ_valid)[0]

    u_weeks: list[str] = []
    for w in weeks_all[idx_both]:
        if not u_weeks or u_weeks[-1] != w:
            u_weeks.append(w)

    # Gate 2 & Gate 5: Hold out last 25% of contiguous calendar weeks (14 unseen weeks: 2005-W01..2005-W14)
    n_te_w = max(1, int(round(len(u_weeks) * 0.25)))
    te_weeks = u_weeks[-n_te_w:]
    tr_sens = idx_sens[~np.isin(weeks_all[idx_sens], te_weeks)]     # 6,890 unlabeled hours in Plane A
    tr_lab_all = idx_both[~np.isin(weeks_all[idx_both], te_weeks)]  # 5,002 labeled hours in 2004
    te_lab = idx_both[np.isin(weeks_all[idx_both], te_weeks)]       # 1,898 unseen winter/spring 2005 hours
    cal_idx = tr_lab_all[:280]  # Initial 2-week Mobile EPA Reference Van co-location (De Vito et al. 2008)

    n_nmhc_miss = int(np.sum(arr[:, 2] <= -199.0))
    n_offline_in_plane_a = len(tr_sens) - len(tr_lab_all)
    print(f"=== ENEA Street-Canyon Chemical Sensing ({len(arr)} raw hrs: {ts[0]} -> {ts[-1]}) ===")
    print(f"  Gate 1 Hygiene: NMHC(GT) offline {n_nmhc_miss}/{len(arr)} hrs ({n_nmhc_miss/len(arr):.1%}) -> dropped;")
    print(f"                  {len(idx_sens)} causal 4h live-sensor hrs across {len(u_weeks)} calendar weeks.")
    print(f"  Plane A Unlabeled Cohort (43 wks, 2004-W11..W53): {len(tr_sens)} hrs "
          f"(includes {n_offline_in_plane_a} hrs [{n_offline_in_plane_a/len(tr_sens):.1%}] where $100k analyzer was -200 offline!).")
    print(f"  Eq. 7 Mobile EPA Van Co-Location: {len(cal_idx)} hrs (initial 2 wks) -> Unseen Test: {len(te_lab)} hrs "
          f"({n_te_w} future wks: {te_weeks[0]}..{te_weeks[-1]}, 0 recalibration).")

    mus = [X[tr_sens].mean(0) for _, X in views_full]
    sds = [np.maximum(X[tr_sens].std(0), 1e-6) for _, X in views_full]
    Z_tr_s = [(X[tr_sens] - mu) / sd for (_, X), mu, sd in zip(views_full, mus, sds)]
    Z_cal  = [(X[cal_idx] - mu) / sd for (_, X), mu, sd in zip(views_full, mus, sds)]
    Z_te   = [(X[te_lab]  - mu) / sd for (_, X), mu, sd in zip(views_full, mus, sds)]

    rng_null = np.random.default_rng(42)
    cca_aligned = top_cca(Z_tr_s[0], Z_tr_s[1])
    cca_null = top_cca(Z_tr_s[0], Z_tr_s[1][rng_null.permutation(len(Z_tr_s[1]))])
    print(f"  Gate 1 Sync CCA (SnO2_In2O3 vs TiO2): aligned = {cca_aligned:.3f} vs permuted null = {cca_null:.3f}")

    # 1. Theorem 1: Blind Variance Split & Shared Basis (K = 7, 0 Reference Labels)
    K = 7
    P_hat, Psi_hat, Sigma_s, Sigma_s_inv, A_tilde, fuse = fit_minimal_core_air(Z_tr_s, K=K, max_shared=0.90)
    print("\n--- Theorem 1 Blind Cross-Semiconductor Variance Split (0 Reference Analyzer Labels) ---")
    for m, (nm, _) in enumerate(views_full):
        Smm = cov(Z_tr_s[m], Z_tr_s[m])
        sh = float(np.trace(P_hat[m]) / np.trace(Smm))
        print(f"  {nm:12s} (D={Smm.shape[0]}): tr(Sigma)={np.trace(Smm):4.2f} -> "
              f"Shared={np.trace(P_hat[m]):4.2f} ({sh:5.1%}), Private={np.trace(Smm)-np.trace(P_hat[m]):4.2f} ({1-sh:5.1%})")

    # 2. Hua's Theorem Reference-Free Posterior Precision Cascade
    tr_prior = float(np.trace(Sigma_s))
    print("\n--- Hua Posterior Uncertainty Cascade tr(Lambda_O^{-1}) / tr(Sigma_s) ---")
    for tier_lbl, act in [
        ("Prior (0 sensors, $0)          ", []),
        ("ThermoHygro alone ($7, D=6)    ", [3]),
        ("Solo $4 TiO2 Chip (D=3)        ", [1]),
        ("$6 SnO2+In2O3 Dual Chip (D=5)  ", [0]),
        ("$10 Dual MOX Pod (SnO2+TiO2)   ", [0, 1]),
        ("Full $25 4-Witness Node (D=18) ", [0, 1, 2, 3]),
    ]:
        rem = 100.0 if not act else 100.0 * float(np.trace(fuse([z[:2] for z in Z_te], act)[1])) / tr_prior
        print(f"  {tier_lbl}: {rem:6.2f}% remaining variance ({100.0/rem:5.2f}x precision gain)")

    # 3. Eq. (7) Linear Readout on 2-Week Mobile Van Co-Location -> Zero-Shot Unseen 2005 Weeks
    y_sd = y_all[tr_lab_all].std(0)
    y_mu = y_all[cal_idx].mean(0)
    y_cal = y_all[cal_idx] - y_mu
    y_te = y_all[te_lab] - y_mu

    s_cal, _, _, _, _ = fuse(Z_cal, [0, 1, 2, 3])
    A_y = cov(y_cal, s_cal) @ np.linalg.inv(cov(s_cal, s_cal) + 1e-5 * np.eye(K))

    s_te_4, _, reg_te_c, conf_te_c, _ = fuse(Z_te, [0, 1, 2, 3])
    s_te_dual, _, _, _, _ = fuse(Z_te, [0, 1])
    s_te_tio2, _, _, _, _ = fuse(Z_te, [1])

    X_cal_c = np.hstack(Z_cal)
    X_te_c = np.hstack(Z_te)
    w_ols = np.linalg.pinv(X_cal_c) @ y_cal
    _, _, Vt_pca = np.linalg.svd(X_cal_c, full_matrices=False)
    w_pca = np.linalg.pinv(X_cal_c @ Vt_pca[:4].T) @ y_cal
    X_te_0fill = np.hstack([np.zeros_like(Z_te[0]), Z_te[1], np.zeros_like(Z_te[2]), np.zeros_like(Z_te[3])])

    print(f"\n--- Zero-Shot Unseen Winter/Spring 2005 Accuracy ({len(te_lab)} hrs across 14 Unseen Weeks) ---")
    print(f"  Target stds {t_names}: {[round(float(v), 3) for v in y_sd]}")
    for nm, pred in [
        ("Baseline 1: $25 4-Witness PCA     ", (X_te_c @ Vt_pca[:4].T) @ w_pca),
        ("Baseline 2: $25 18-Channel Raw OLS", X_te_c @ w_ols),
        ("Baseline 3: 3-Unplugged OLS 0-fill", X_te_0fill @ w_ols),
        ("Disclosed: $10 Dual MOX Pod       ", s_te_dual @ A_y.T),
        ("Disclosed Tier A: $25 Full Node   ", s_te_4 @ A_y.T),
        ("Disclosed Tier B: Solo $4 TiO2    ", s_te_tio2 @ A_y.T),
    ]:
        maes = [float(np.mean(np.abs(y_te[:, j] - pred[:, j]))) for j in range(4)]
        zmae = float(np.mean([maes[j] / y_sd[j] for j in range(4)]))
        print(f"  {nm}: CO={maes[0]:5.3f}, C6H6={maes[1]:5.2f}, NOx={maes[2]:6.2f}, NO2={maes[3]:5.2f} | z-MAE = {zmae:5.3f}")

    # 4. Eq. (5) Two-Axis Toxic-Plume vs. 10-Sigma Siloxane/Heater Poisoning Alarm Splitter & Hot-Swap
    _, _, reg_trs, conf_trs, _ = fuse(Z_tr_s, [0, 1, 2, 3])
    tau_conf = float(np.percentile(conf_trs, 99.0))
    tau_reg = float(np.percentile(reg_trs, 99.0))

    X_trs_cat = np.hstack(Z_tr_s)
    S_tot_inv = np.linalg.inv(cov(X_trs_cat, X_trs_cat))
    tau_maha = float(np.percentile(np.einsum("ni,ij,nj->n", X_trs_cat, S_tot_inv, X_trs_cat), 99.0))
    pca_trs = X_trs_cat @ Vt_pca[:4].T
    pca_cov_inv = np.linalg.inv(cov(pca_trs, pca_trs))
    tau_pca = float(np.percentile(np.einsum("ni,ij,nj->n", pca_trs, pca_cov_inv, pca_trs), 99.0))

    rng = np.random.default_rng(0)
    fault_mask = rng.random(len(y_te)) < 0.30
    calm_air = np.max((y_all[te_lab] - y_all[tr_lab_all].mean(0)) / y_sd, axis=1) < 1.5
    calm_fault = calm_air & fault_mask

    Z_te_fault = [z.copy() for z in Z_te]
    Z_te_fault[0][fault_mask] += rng.normal(0.0, 10.0, size=(fault_mask.sum(), Z_te[0].shape[1]))
    s_f, _, reg_f, conf_f, _ = fuse(Z_te_fault, [0, 1, 2, 3])
    drop_res = {m: fuse(Z_te_fault, [j for j in range(4) if j != m]) for m in range(4)}
    wm_loo = np.argmin(np.column_stack([drop_res[m][3] for m in range(4)]), axis=1)
    s_guarded = np.array([drop_res[int(wm_loo[i])][0][i] if conf_f[i] > tau_conf else s_f[i] for i in range(len(s_f))])
    reg_guarded = np.array([drop_res[int(wm_loo[i])][2][i] if conf_f[i] > tau_conf else reg_f[i] for i in range(len(s_f))])

    X_te_f = np.hstack(Z_te_fault)
    fa_maha = float(np.mean(np.einsum("ni,ij,nj->n", X_te_f[calm_fault], S_tot_inv, X_te_f[calm_fault]) > tau_maha))
    pca_f = X_te_f[calm_fault] @ Vt_pca[:4].T
    fa_pca = float(np.mean(np.einsum("ni,ij,nj->n", pca_f, pca_cov_inv, pca_f) > tau_pca))
    fa_ours = float(np.mean(reg_guarded[calm_fault] > tau_reg))

    print(f"\n--- Eq. (5) Alarm Separation & Hot-Swap Under 10-Sigma SnO2/In2O3 Siloxane Poisoning ---")
    print(f"  Conflict Eq. 5: Clean med={np.median(conf_te_c):.2f}, Train99%={tau_conf:.2f}, "
          f"Poisoned med={np.median(conf_f[fault_mask]):.1f}, AUROC={auroc(fault_mask.astype(int), conf_f):.4f}, "
          f"Caught={np.mean(conf_f[fault_mask] > tau_conf):.2%}, Exact Chip ID={np.mean(wm_loo[fault_mask] == 0):.2%}")
    print(f"  False Hazmat Crisis Alarms on Calm Ambient Air ({int(calm_fault.sum())} fault hrs): "
          f"18-Ch Mahalanobis={fa_maha:.1%}, 4-Wit PCA={fa_pca:.1%}, Disclosed Eq.5+HotSwap={fa_ours:.2%}")
    for nm, pred, msk in [
        ("18-Ch Raw OLS (10s fault hrs) ", X_te_f @ w_ols, fault_mask),
        ("4-Witness PCA (10s fault hrs) ", (X_te_f @ Vt_pca[:4].T) @ w_pca, fault_mask),
        ("Disclosed Guarded (fault hrs) ", s_guarded @ A_y.T, fault_mask),
        ("18-Ch Raw OLS (all 1898h)     ", X_te_f @ w_ols, slice(None)),
        ("4-Witness PCA (all 1898h)     ", (X_te_f @ Vt_pca[:4].T) @ w_pca, slice(None)),
        ("Disclosed Guarded (all 1898h) ", s_guarded @ A_y.T, slice(None)),
    ]:
        maes = [float(np.mean(np.abs(y_te[msk, j] - pred[msk, j]))) for j in range(4)]
        zmae = float(np.mean([maes[j] / y_sd[j] for j in range(4)]))
        print(f"  {nm}: CO={maes[0]:5.3f}, C6H6={maes[1]:5.2f}, NOx={maes[2]:6.2f}, NO2={maes[3]:5.2f} | z-MAE = {zmae:5.3f}")

    # Audit across all 4 single-chip 10-sigma faults
    aucs_all, ids_all = [], []
    for mf in range(4):
        Zf_m = [z.copy() for z in Z_te]
        Zf_m[mf][fault_mask] += rng.normal(0.0, 10.0, size=(fault_mask.sum(), Z_te[mf].shape[1]))
        _, _, _, cf_m, _ = fuse(Zf_m, [0, 1, 2, 3])
        dr_m = [fuse(Zf_m, [j for j in range(4) if j != m])[3] for m in range(4)]
        aucs_all.append(auroc(fault_mask.astype(int), cf_m))
        ids_all.append(float(np.mean(np.argmin(np.column_stack(dr_m), axis=1)[fault_mask] == mf)))
    print(f"  All-4-Chip Fault Audit: mean AUROC = {np.mean(aucs_all):.4f}, mean Exact Chip ID = {np.mean(ids_all):.2%}")

    # 5. Unlabeled Plane A Hour-Count Convergence (N = 30 -> 6,890 hrs) & Static Edge Filter Parity
    rng_n = np.random.default_rng(42)
    N_grid = [30, 150, 450, 1350, 3200, len(tr_sens)]
    n_means = []
    for N_sub in N_grid:
        n_rep = 1 if N_sub == len(tr_sens) else 40
        vals = []
        for _ in range(n_rep):
            sub = tr_sens if N_sub == len(tr_sens) else rng_n.choice(tr_sens, size=N_sub, replace=False)
            m_s = [X[sub].mean(0) for _, X in views_full]
            s_s = [np.maximum(X[sub].std(0), 1e-6) for _, X in views_full]
            Zs = [(X[sub] - mu) / sd for (_, X), mu, sd in zip(views_full, m_s, s_s)]
            Zc = [(X[cal_idx] - mu) / sd for (_, X), mu, sd in zip(views_full, m_s, s_s)]
            Zt = [(X[te_lab] - mu) / sd for (_, X), mu, sd in zip(views_full, m_s, s_s)]
            _, _, _, _, _, fuse_s = fit_minimal_core_air(Zs, K=K, max_shared=0.90)
            sc_s = fuse_s(Zc, [0, 1, 2, 3])[0]
            st_s = fuse_s(Zt, [0, 1, 2, 3])[0]
            Ay_s = cov(y_cal, sc_s) @ np.linalg.inv(cov(sc_s, sc_s) + 1e-5 * np.eye(K))
            pred_s = st_s @ Ay_s.T
            vals.append(float(np.mean([np.mean(np.abs(y_te[:, j] - pred_s[:, j])) / y_sd[j] for j in range(4)])))
        n_means.append(round(float(np.mean(vals)), 4))
    print(f"\n--- Unlabeled Plane A Hour Convergence (N={N_grid}) ---")
    print(f"  Unseen z-MAE: {n_means}")

    # Static compiled filter for Solo $4 TiO2 Chip (m=1, D_2=3, K=7, D_y=4):
    # Stores mu_1(3) + inv_sd_1(3) + W_{1}(7x3=21) + A_y(4x7=28) + y_mu(4) + post_std(7) = 66 float32s = 264 bytes!
    Psi1_inv = np.linalg.inv(Psi_hat[1])
    W_solo = np.linalg.inv(Sigma_s_inv + A_tilde[1].T @ Psi1_inv @ A_tilde[1]) @ A_tilde[1].T @ Psi1_inv
    raw_tio2_te = views_full[1][1][te_lab]
    pred_full = y_mu + s_te_tio2 @ A_y.T
    t0 = time.perf_counter()
    for _ in range(500):
        s_fast = ((raw_tio2_te - mus[1]) / sds[1]) @ W_solo.T
        pred_fast = y_mu + s_fast @ A_y.T
    us_per_hr = (time.perf_counter() - t0) * 1e6 / (500 * len(raw_tio2_te))
    max_diff = float(np.max(np.abs(pred_full - pred_fast)))
    print(f"  Edge MCU Solo-$4-TiO2 Filter: 66 float32 params = 264 bytes, 49 MACs/sample, "
          f"max|diff| = {max_diff:.2e}, host vectorized = {us_per_hr:.3f} us/sample")


if __name__ == "__main__":
    main()
