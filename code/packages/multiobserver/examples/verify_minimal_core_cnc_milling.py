#!/usr/bin/env python3
"""Zero-iteration pure-NumPy verification of `minimal_core.pdf` Eqs. (1)-(8)
on the UC Berkeley / NASA Ames Industrial CNC Milling Dataset (`mill.mat`:
`N = 165` valid physical cuts across `16` tool-life cases on cast iron and
stainless steel; `122` unlabeled training cuts on `12` reference cases ->
zero-shot deployment on `35` microscope-audited cuts across `4` completely
unseen tool-life cases `#7`, `#8`, `#11`, `#16`).

Reproduces every number in `papers/patent_cnc_virtual_metrology.typ` using ONLY
`numpy` matrix multiplication, SVD `{1}`-inverse, and matrix inversion (plus
`scipy.io.loadmat` to read the raw `.mat` waveforms, and optional `witnessbox-hub`
12-gate verification).
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
import numpy as np
import scipy.io as sio


SIG_NAMES = ("smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle")
TE_CASES = (7, 8, 11, 16)  # Exact WitnessBox Hub leak-free 25% group split (seed=42)


def cov(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A.T @ B) / len(A)


def pinv_rank(M: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return (Vt[:k].T / s[:k]) @ U[:, :k].T


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def extract_raw_3physics(r: np.void) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract honest raw physical features of unequal channel counts (D_1=11, D_2=12, D_3=9)
    from the steady full-immersion cutting window [2500:6500] and pre-cut air spin [0:750].
    Zero smoothing, zero filtering, zero PCA, zero Gram-Schmidt orthogonalization.
    """
    def band_pow(x: np.ndarray, f0: float, f1: float) -> float:
        spec = (np.abs(np.fft.rfft(x - np.mean(x))) ** 2) / len(x)
        freqs = np.fft.rfftfreq(len(x), d=1.0 / 250.0)
        return float(np.log1p(np.mean(spec[(freqs >= f0) & (freqs < f1)])))

    # Witness 1: Motor_Drive ($0 BOM VFD Spindle Current + NC DOC/Feed) -> D_1 = 11
    ac = r["smcAC"].ravel().astype(np.float64)
    dc = r["smcDC"].ravel().astype(np.float64)
    w_ac, air_ac = ac[2500:6500], ac[0:750]
    w_dc, air_dc = dc[2500:6500], dc[0:750]
    ac_rms = float(np.sqrt(np.mean(w_ac ** 2)))
    f_motor = np.array([
        ac_rms,                                                  # 1. Steady AC RMS current
        ac_rms - float(np.sqrt(np.mean(air_ac ** 2))),           # 2. Net cutting AC RMS
        float(np.max(np.abs(w_ac)) / max(ac_rms, 1e-6)),         # 3. AC crest factor
        float(np.percentile(w_ac, 98) - np.percentile(w_ac, 2)), # 4. AC 98-2% envelope
        band_pow(w_ac, 10.0, 22.0),                              # 5. Spindle shaft band (13.8 Hz)
        band_pow(w_ac, 22.0, 65.0),                              # 6. Stator harmonics (22-65 Hz)
        band_pow(w_ac, 75.0, 95.0),                              # 7. 6-flute tooth-pass (82.6 Hz)
        float(np.mean(w_dc)),                                    # 8. Steady DC armature current
        float(np.mean(w_dc) - np.mean(air_dc)),                  # 9. Net cutting DC load step
        float(r["DOC"].item()),                                  # 10. NC Depth of Cut (mm)
        float(r["feed"].item()),                                 # 11. NC Feed rate (mm/rev)
    ], dtype=np.float64)

    # Witness 2: Vibration (~$1,500 BOM Table + Spindle Accelerometers) -> D_2 = 12
    f_vib_list: list[float] = []
    for k in ("vib_table", "vib_spindle"):
        v = r[k].ravel().astype(np.float64)
        wv, airv = v[2500:6500], v[0:750]
        v_rms = float(np.sqrt(np.mean(wv ** 2)))
        f_vib_list.extend([
            v_rms,
            v_rms - float(np.sqrt(np.mean(airv ** 2))),
            float(np.max(np.abs(wv)) / max(v_rms, 1e-6)),
            band_pow(wv, 10.0, 35.0),
            band_pow(wv, 35.0, 75.0),
            band_pow(wv, 75.0, 120.0),
        ])
    f_vib = np.array(f_vib_list, dtype=np.float64)

    # Witness 3: Ultrasonic_AE (~$13,500 BOM Table + Spindle AE Piezos) -> D_3 = 9
    at = r["AE_table"].ravel().astype(np.float64)
    as_ = r["AE_spindle"].ravel().astype(np.float64)
    wat, airat = at[2500:6500], at[0:750]
    was, airas = as_[2500:6500], as_[0:750]
    f_ae = np.array([
        float(np.mean(wat)),
        float(np.mean(wat) - np.mean(airat)),
        float(np.std(wat)),
        float(np.percentile(wat, 95)),
        band_pow(wat, 10.0, 95.0),
        float(np.mean(was)),
        float(np.mean(was) - np.mean(airas)),
        float(np.std(was)),
        band_pow(was, 10.0, 95.0),
    ], dtype=np.float64)
    return f_motor, f_vib, f_ae


def load_cnc_dataset(mat_path: pathlib.Path):
    mat = sio.loadmat(mat_path)
    data = mat["mill"]
    valid_rows, dropped = [], []
    for i in range(data.shape[1]):
        r = data[0, i]
        maxs = [float(np.max(np.abs(r[k]))) for k in SIG_NAMES]
        stds = [float(np.std(r[k])) for k in SIG_NAMES]
        # Reject only corrupted ADC hardware buffers (row 17 w/ 1e34 overflow; row 94 w/ dead 0.0 AE + 2771V spike)
        if all(np.isfinite(v) and v <= 20.0 for v in maxs) and all(v > 0.0 for v in stds):
            valid_rows.append(r)
        else:
            dropped.append(i)

    feats = [extract_raw_3physics(r) for r in valid_rows]
    views_raw = [
        ("Motor_Drive",   np.vstack([f[0] for f in feats])),  # D_1 = 11 ($0 BOM)
        ("Vibration",     np.vstack([f[1] for f in feats])),  # D_2 = 12 (~$1,500 BOM)
        ("Ultrasonic_AE", np.vstack([f[2] for f in feats])),  # D_3 = 9  (~$13,500 BOM)
    ]
    cases = np.array([int(r["case"].item()) for r in valid_rows])
    runs = np.array([int(r["run"].item()) for r in valid_rows])
    vb = np.array([float(r["VB"].item()) for r in valid_rows])
    mat_id = np.array([int(r["material"].item()) for r in valid_rows])  # 1=Cast Iron, 2=Stainless Steel
    return views_raw, cases, runs, vb, mat_id, dropped


def fit_minimal_core(Z_tr_all: list[np.ndarray], K: int = 4):
    """Plane A: Closed-form Theorem 1 calibration on ALL unlabeled training cuts (0 VB labels)."""
    partners = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    P_hat, Psi_hat = [], []
    for m in range(3):
        b, c = partners[m]
        Pm = 0.5 * (cov(Z_tr_all[m], Z_tr_all[b]) @ pinv_rank(cov(Z_tr_all[c], Z_tr_all[b]), K) @ cov(Z_tr_all[c], Z_tr_all[m]))
        Pm = Pm + Pm.T
        Smm = cov(Z_tr_all[m], Z_tr_all[m])
        ew, ev = np.linalg.eigh(Pm)
        Pm_psd = (ev * np.clip(ew, 0.0, None)) @ ev.T
        ew2, ev2 = np.linalg.eigh(Smm - Pm_psd)
        P_hat.append(Pm_psd)
        Psi_hat.append((ev2 * np.maximum(ew2, 0.08)) @ ev2.T)

    # Theorem 1.2: Lock aligned lenses in Motor_Drive anchor basis (m = 0)
    ew_b, ev_b = np.linalg.eigh(P_hat[0])
    S_b = ev_b[:, -K:].T
    Sigma_s = np.diag(np.maximum(ew_b[-K:], 1e-2))
    Sigma_s_inv = np.linalg.inv(Sigma_s)
    A_tilde = [(P_hat[0] if m == 0 else cov(Z_tr_all[m], Z_tr_all[0])) @ S_b.T @ Sigma_s_inv for m in range(3)]

    def fuse(Z_list: list[np.ndarray], active_idx: list[int]):
        Lam = Sigma_s_inv.copy()
        rhs = np.zeros((len(Z_list[0]), K))
        for m in active_idx:
            Psi_inv = np.linalg.inv(Psi_hat[m])
            Lam = Lam + A_tilde[m].T @ Psi_inv @ A_tilde[m]
            rhs = rhs + Z_list[m] @ Psi_inv @ A_tilde[m]
        Lam_inv = np.linalg.inv(Lam)
        s_hat = rhs @ Lam_inv.T
        F = Lam - Sigma_s_inv
        s_ls = rhs @ np.linalg.pinv(F, rcond=1e-6).T
        reg_mat = F - F @ Lam_inv @ F
        reg_q = np.sum((s_ls @ reg_mat) * s_ls, axis=1)
        per_mon = [
            np.sum(((Z_list[m] - s_ls @ A_tilde[m].T) @ np.linalg.inv(Psi_hat[m])) * (Z_list[m] - s_ls @ A_tilde[m].T), axis=1)
            for m in active_idx
        ]
        return s_hat, Lam_inv, sum(per_mon), per_mon, reg_q

    return P_hat, Psi_hat, Sigma_s, A_tilde, fuse


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure minimal_core Eqs. 1-8 on UC Berkeley / NASA CNC Milling.")
    ap.add_argument(
        "--data",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/mw_practical_data/milling/mill.mat"),
    )
    args = ap.parse_args()

    views_raw, cases, runs, vb, mat_id, dropped = load_cnc_dataset(args.data)
    lbl = np.isfinite(vb)
    te = np.isin(cases, TE_CASES)
    tr = ~te
    tr_lbl = tr & lbl
    te_lbl = te & lbl

    mus = [X[tr].mean(0) for _, X in views_raw]
    sds = [np.maximum(X[tr].std(0), 1e-6) for _, X in views_raw]
    Z_tr_all = [(X[tr] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]
    Z_tr_lbl = [(X[tr_lbl] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]
    Z_te_lbl = [(X[te_lbl] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]

    y_mu = float(vb[tr_lbl].mean())
    y_tr = (vb[tr_lbl] - y_mu)[:, None]
    y_te = (vb[te_lbl] - y_mu)[:, None]

    K = 4
    P_hat, Psi_hat, Sigma_s, A_tilde, fuse = fit_minimal_core(Z_tr_all, K=K)

    print(
        f"=== UC Berkeley / NASA CNC Milling (N={len(vb)} valid cuts [dropped corrupt ADC rows {dropped}]: "
        f"{tr.sum()} unlabeled train [{tr_lbl.sum()} w/ VB, {(tr & ~lbl).sum()} VB=NaN] -> "
        f"{te.sum()} unseen-case cuts [{te_lbl.sum()} w/ VB] across Cases {TE_CASES}) ==="
    )
    for m, (nm, _) in enumerate(views_raw):
        Smm = cov(Z_tr_all[m], Z_tr_all[m])
        sh = float(np.trace(P_hat[m]) / np.trace(Smm))
        print(
            f"  {nm:14s} (D={Z_tr_all[m].shape[1]:2d}): tr(Sigma)={np.trace(Smm):5.2f} -> "
            f"Shared={np.trace(P_hat[m]):5.2f} ({sh:5.1%}), Private={np.trace(Smm)-np.trace(P_hat[m]):5.2f} ({1-sh:5.1%})"
        )

    # EIV readout (Eq. 7) on labeled training cuts + locked 99% conflict threshold on unlabeled training cuts
    s_tr_lbl, L3_inv, _, _, _ = fuse(Z_tr_lbl, [0, 1, 2])
    _, _, conf_tr_all, _, reg_tr_all = fuse(Z_tr_all, [0, 1, 2])
    thresh_tr99 = float(np.percentile(conf_tr_all, 99))
    reg_th95 = float(np.percentile(reg_tr_all, 95))
    A_y = cov(y_tr, s_tr_lbl) @ np.linalg.inv(cov(s_tr_lbl, s_tr_lbl))

    s_te_3, _, conf_te_clean, _, _ = fuse(Z_te_lbl, [0, 1, 2])
    s_te_mv, Lmv_inv, _, _, _ = fuse(Z_te_lbl, [0, 1])
    s_te_m, Lm_inv, _, _, _ = fuse(Z_te_lbl, [0])
    _, Lv_inv, _, _, _ = fuse(Z_te_lbl, [1])
    _, La_inv, _, _, _ = fuse(Z_te_lbl, [2])

    prior_tr = float(np.trace(Sigma_s))
    print("\n=== Hua Precision Cascade (Zero Microscope Labels) ===")
    for tier_nm, Linv in [
        ("Prior (0 active sensors)     ", Sigma_s),
        ("Vibration alone (D_2=12)     ", Lv_inv),
        ("Ultrasonic_AE alone (D_3=9)  ", La_inv),
        ("Solo $0 Motor_Drive (D_1=11) ", Lm_inv),
        ("$1.5k Motor + Vibration      ", Lmv_inv),
        ("$15k Full 3-Physics CNC Rig  ", L3_inv),
    ]:
        rem = 100.0 * float(np.trace(Linv)) / prior_tr
        print(f"  {tier_nm}: {rem:5.1f}% remaining uncertainty ({100.0 / rem:5.2f}x precision gain)")

    # 10-sigma shop-floor stamping-press / forklift shock on Vibration (m = 1)
    rng = np.random.default_rng(0)
    fault_cuts = rng.random(len(y_te)) < 0.30
    Z_te_fault = [z.copy() for z in Z_te_lbl]
    Z_te_fault[1][fault_cuts] += rng.normal(0.0, 10.0, size=(fault_cuts.sum(), Z_te_lbl[1].shape[1]))

    s_te_f, _, conf_te_f, per_mon_f, reg_te_f = fuse(Z_te_fault, [0, 1, 2])
    worst_mon = np.argmax(np.stack(per_mon_f, axis=1), axis=1)
    s_drop = {m: fuse(Z_te_fault, [j for j in range(3) if j != m])[0] for m in range(3)}
    reg_drop_v = fuse(Z_te_fault, [0, 2])[4]
    s_guarded = np.array(
        [s_drop[int(worst_mon[i])][i] if conf_te_f[i] > thresh_tr99 else s_te_f[i] for i in range(len(s_te_f))]
    )
    guarded_reg = np.where(conf_te_f > thresh_tr99, reg_drop_v, reg_te_f)

    # Single-sensor fault localization check across all 3 physical modalities
    id_rates = []
    for m_hit in range(3):
        Zf_m = [z.copy() for z in Z_te_lbl]
        Zf_m[m_hit] += rng.normal(0.0, 10.0, size=Zf_m[m_hit].shape)
        _, _, _, pm_m, _ = fuse(Zf_m, [0, 1, 2])
        id_rates.append(float(np.mean(np.argmax(np.stack(pm_m, axis=1), axis=1) == m_hit)))

    # Baselines: Unsupervised 3-Physics PCA (on all 122 unlabeled cuts), 32-Ch OLS, and 32-Ch Ridge
    X_cat_tr_all = np.hstack(Z_tr_all)
    X_cat_tr = np.hstack(Z_tr_lbl)
    X_cat_te_c = np.hstack(Z_te_lbl)
    X_cat_te_f = np.hstack(Z_te_fault)
    w_ols = np.linalg.pinv(X_cat_tr) @ y_tr
    w_ridge = np.linalg.solve(X_cat_tr.T @ X_cat_tr + 10.0 * np.eye(X_cat_tr.shape[1]), X_cat_tr.T @ y_tr)
    _, _, Vt_pca = np.linalg.svd(X_cat_tr_all, full_matrices=False)
    w_pca = np.linalg.pinv(X_cat_tr @ Vt_pca[:K].T) @ y_tr

    mah_th95 = float(np.percentile(np.sum(X_cat_tr_all ** 2, axis=1), 95))
    mah_false = float(np.mean(np.sum(X_cat_te_f[fault_cuts] ** 2, axis=1) > mah_th95))
    pca_rec_tr = np.sum((X_cat_tr_all - (X_cat_tr_all @ Vt_pca[:K].T) @ Vt_pca[:K]) ** 2, axis=1)
    pca_th95 = float(np.percentile(pca_rec_tr, 95))
    pca_rec_f = np.sum((X_cat_te_f[fault_cuts] - (X_cat_te_f[fault_cuts] @ Vt_pca[:K].T) @ Vt_pca[:K]) ** 2, axis=1)
    pca_false = float(np.mean(pca_rec_f > pca_th95))
    guarded_false = float(np.mean(guarded_reg[fault_cuts] > reg_th95))

    print(
        f"\n=== Shop-Floor Shock Guard (Eq. 5, {fault_cuts.sum()}/{len(fault_cuts)} unseen cuts w/ 10s Vibration shock) ===\n"
        f"  Conflict Eq. 5: Clean med={np.median(conf_te_clean):.1f}, Train99%={thresh_tr99:.1f}, "
        f"Shock med={np.median(conf_te_f[fault_cuts]):.1f}, AUROC={auroc(fault_cuts.astype(int), conf_te_f):.4f}\n"
        f"  Caught shocks={(conf_te_f[fault_cuts] > thresh_tr99).sum()}/{fault_cuts.sum()} | "
        f"Exact Fault ID across 3 modalities={np.mean(id_rates):.1%} ({id_rates})\n"
        f"  False E-Stop / Crisis Rate on Shocked Cuts: Mahalanobis={mah_false:.1%}, PCA={pca_false:.1%}, Guarded Eq.5={guarded_false:.1%}"
    )

    ci = mat_id[te_lbl] == 1
    ss = mat_id[te_lbl] == 2
    eol = vb[te_lbl] >= 0.30  # ISO 3685 tool-life replacement criterion (VB >= 0.30 mm)
    mae = lambda a, b: float(np.mean(np.abs(a - b)))
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))

    print("\n=== Unseen Tool-Life Cases Accuracy (0 Per-Case Recalibration; Cast Iron | Stainless Steel | VB>=0.30 | RMSE | Overall MAE) ===")
    for name, pred in [
        ("$15k 3-Physics PCA (clean)   ", (X_cat_te_c @ Vt_pca[:K].T) @ w_pca),
        ("$15k 32-Ch Raw OLS (clean)   ", X_cat_te_c @ w_ols),
        ("$15k 32-Ch Ridge (clean)     ", X_cat_te_c @ w_ridge),
        ("Disclosed $0 Solo Motor M=1  ", s_te_m @ A_y.T),
        ("Disclosed $15k 3-Physics M=3 ", s_te_3 @ A_y.T),
        ("$15k 32-Ch OLS (30% 10s shk) ", X_cat_te_f @ w_ols),
        ("$15k 32-Ch Ridge (30% 10s)   ", X_cat_te_f @ w_ridge),
        ("$15k 3-Phys PCA (30% 10s shk)", (X_cat_te_f @ Vt_pca[:K].T) @ w_pca),
        ("Disclosed M=3 + Eq.5 Guard   ", s_guarded @ A_y.T),
    ]:
        print(
            f"  {name}: CI={mae(y_te[ci], pred[ci]):.4f} | SS={mae(y_te[ss], pred[ss]):.4f} | "
            f">=0.30={mae(y_te[eol], pred[eol]):.4f} | RMSE={rmse(y_te, pred):.4f} | Overall MAE={mae(y_te, pred):.4f} mm"
        )
    print(
        f"  Shocked-cuts-only MAE ({fault_cuts.sum()} cuts): "
        f"OLS={mae(y_te[fault_cuts], (X_cat_te_f @ w_ols)[fault_cuts]):.4f} mm | "
        f"Ridge={mae(y_te[fault_cuts], (X_cat_te_f @ w_ridge)[fault_cuts]):.4f} mm | "
        f"PCA={mae(y_te[fault_cuts], ((X_cat_te_f @ Vt_pca[:K].T) @ w_pca)[fault_cuts]):.4f} mm | "
        f"Ours Guarded={mae(y_te[fault_cuts], (s_guarded @ A_y.T)[fault_cuts]):.4f} mm"
    )

    # Edge PLC / VFD MCU footprint & runtime
    W_solo = Lm_inv @ A_tilde[0].T @ np.linalg.inv(Psi_hat[0])  # (4, 11)
    n_scalars = mus[0].size + sds[0].size + W_solo.size + Lm_inv.size + A_y.size + 1  # 87 scalars
    x_one = Z_te_lbl[0][0]
    t0 = time.perf_counter()
    for _ in range(100000):
        _ = W_solo @ x_one
    us_per_cut = (time.perf_counter() - t0) / 100000 * 1e6
    print(
        f"\n=== Edge VFD/PLC Footprint (Solo $0 Motor_Drive) ===\n"
        f"  W_solo={W_solo.shape} ({W_solo.size} MACs/cut), {n_scalars} scalars = "
        f"{n_scalars * 4} B (float32) / {n_scalars * 8} B (float64), {us_per_cut:.2f} us/cut"
    )

    # Cohort sample-size convergence across unlabeled reference cuts N
    tr_all_idx = np.where(tr)[0]
    rng_n = np.random.default_rng(42)
    N_grid = [35, 55, 80, 100, len(tr_all_idx)]
    print("\n=== Unlabeled Reference Cut-Count Convergence (N) ===")
    for N_sub in N_grid:
        n_rep = 1 if N_sub == len(tr_all_idx) else 80
        vals = []
        for _ in range(n_rep):
            sub = tr_all_idx if N_sub == len(tr_all_idx) else rng_n.choice(tr_all_idx, size=N_sub, replace=False)
            m_s = [X[sub].mean(0) for _, X in views_raw]
            s_s = [np.maximum(X[sub].std(0), 1e-6) for _, X in views_raw]
            Ztr_s = [(X[sub] - mu) / sd for (_, X), mu, sd in zip(views_raw, m_s, s_s)]
            Ztrl_s = [(X[tr_lbl] - mu) / sd for (_, X), mu, sd in zip(views_raw, m_s, s_s)]
            Ztel_s = [(X[te_lbl] - mu) / sd for (_, X), mu, sd in zip(views_raw, m_s, s_s)]
            _, _, _, _, fuse_s = fit_minimal_core(Ztr_s, K=K)
            str_s = fuse_s(Ztrl_s, [0, 1, 2])[0]
            ste_s = fuse_s(Ztel_s, [0, 1, 2])[0]
            Ay_s = cov(y_tr, str_s) @ np.linalg.inv(cov(str_s, str_s))
            vals.append(mae(y_te, ste_s @ Ay_s.T))
        print(f"  N={N_sub:3d} unlabeled cuts: Unseen MAE = {np.mean(vals):.4f} ± {np.std(vals):.4f} mm")

    # Optional Observer-Lab V00-V13 Firewall verification if installed in environment
    pkgs_root = pathlib.Path(__file__).resolve().parents[3] / "packages"
    for _pkg in ("multiobserver", "observer-lab"):
        _cand = pkgs_root / _pkg
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
    if (pkgs_root / "observer-lab").is_dir():
        from observer_lab import ObserverDeck, ObserverStudy, StudySpec
        w6 = {
            "smcAC": views_raw[0][1][:, :7],
            "smcDC_NC": views_raw[0][1][:, 7:],
            "vib_table": views_raw[1][1][:, :6],
            "vib_spindle": views_raw[1][1][:, 6:],
            "AE_table": views_raw[2][1][:, :5],
            "AE_spindle": views_raw[2][1][:, 5:],
        }
        w3 = dict(views_raw)
        sc6, _ = ObserverStudy(StudySpec(name="cnc_naive_6", mode="calibrate", allow_student_t="force_gaussian", random_seed=42)).fit(
            ObserverDeck(observers=w6, holdout_groups=cases)
        )
        sc3, _ = ObserverStudy(StudySpec(name="cnc_physics_3", mode="calibrate", allow_student_t="force_gaussian", random_seed=42)).fit(
            ObserverDeck(observers=w3, holdout_groups=cases)
        )
        sc3_sup, _ = ObserverStudy(StudySpec(name="cnc_sup_3", mode="regression", allow_joint="force_false", allow_student_t="force_gaussian", random_seed=42)).fit(
            ObserverDeck(observers={k: v[lbl] for k, v in w3.items()}, y=vb[lbl], holdout_groups=cases[lbl])
        )
        c6 = {c.check_id.split("_")[0]: c for c in sc6.checks}
        c3 = {c.check_id.split("_")[0]: c for c in sc3.checks}
        print("\n=== Observer-Lab V00-V13 Firewall Verification ===")
        print(f"  Naive M=6 V06 [{c6['V06'].status}]: {c6['V06'].summary}")
        print(f"  Phys  M=3 V01 [{c3['V01'].status}]: {c3['V01'].summary}")
        print(f"  Phys  M=3 V06 [{c3['V06'].status}]: {c3['V06'].summary}")
        print(f"  Phys  M=3 V12 [{c3['V12'].status}]: {c3['V12'].summary}")
        print(f"  Phys  M=3 V13 [{c3['V13'].status}]: {c3['V13'].summary}")
        print(f"  Zero-Impute Subset RMSEs: {sc3_sup.subset_metrics}")


if __name__ == "__main__":
    main()
