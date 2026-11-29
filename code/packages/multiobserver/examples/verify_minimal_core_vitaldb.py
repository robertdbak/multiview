#!/usr/bin/env python3
"""Zero-iteration pure-NumPy verification of `minimal_core.pdf` Eqs. (1)-(7)
on real VitalDB Operating-Room Arterial Pressure (`N = 1,022` heartbeats, `13` patients).

Reproduces every number in Part IV of `papers/note_monty_hall.typ` using ONLY
`numpy` matrix multiplication, SVD `{1}`-inverse, and matrix inversion (zero EM loops,
zero external ML dependencies).
"""

from __future__ import annotations

import argparse
import pathlib
import numpy as np


def cov(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A.T @ B) / len(A)


def pinv_rank(M: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return (Vt[:k].T / s[:k]) @ U[:, :k].T


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure minimal_core Eqs. 1-7 on VitalDB Surgical BP.")
    ap.add_argument(
        "--data",
        type=pathlib.Path,
        default=pathlib.Path("/mnt/Data2/data/research/geomsteer/problems/indirect_measurement/data/cache/vitaldb_arterial.npz"),
    )
    args = ap.parse_args()

    vdb = np.load(args.data, allow_pickle=True)
    views_raw = [
        ("ECG",   vdb["view_ecg"].astype(float)),          # D_1 = 8
        ("PPG",   vdb["view_ppg"].astype(float)),          # D_2 = 10
        ("Capno", vdb["view_capno_airway"].astype(float)), # D_3 = 7
        ("EEG",   vdb["view_eeg"].astype(float)),          # D_4 = 7
    ]
    y_bp = vdb["y_bp"].astype(float)  # [Mean, Systolic, Diastolic, Pulse Pressure] in mmHg
    t_names = [str(x) for x in vdb["target_names"]]
    grp = vdb["group_ids"]
    ug = np.unique(grp)
    n_te = max(1, int(round(len(ug) * 0.25)))
    te = np.isin(grp, ug[-n_te:])
    tr = ~te

    mus = [X[tr].mean(0) for _, X in views_raw]
    sds = [np.maximum(X[tr].std(0), 1e-6) for _, X in views_raw]
    Z_tr = [(X[tr] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]
    Z_te = [(X[te] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]
    y_tr, y_te = y_bp[tr] - y_bp[tr].mean(0), y_bp[te] - y_bp[tr].mean(0)

    # 1. Theorem 1.1: Matrix Three-Cornered Hat (P_m = Sigma_{mb} G Sigma_{cm}, Psi_m = Sigma_{mm} - P_m)
    K = 4
    partners = {0: (1, 2), 1: (0, 2), 2: (0, 1), 3: (0, 1)}
    P_hat, Psi_hat = [], []
    print(f"=== VitalDB Operating Room (N={len(y_bp)} beats: {tr.sum()} train / {te.sum()} unseen-patient test) ===")
    for m, (nm, _) in enumerate(views_raw):
        b, c = partners[m]
        Pm = 0.5 * (cov(Z_tr[m], Z_tr[b]) @ pinv_rank(cov(Z_tr[c], Z_tr[b]), K) @ cov(Z_tr[c], Z_tr[m]))
        Pm = Pm + Pm.T
        Smm = cov(Z_tr[m], Z_tr[m])
        ew, ev = np.linalg.eigh(Pm)
        Pm_psd = (ev * np.clip(ew, 0.0, None)) @ ev.T
        ew2, ev2 = np.linalg.eigh(Smm - Pm_psd)
        P_hat.append(Pm_psd)
        Psi_hat.append((ev2 * np.maximum(ew2, 0.08)) @ ev2.T)
        sh = np.trace(Pm_psd) / np.trace(Smm)
        print(f"  {nm:6s} (D={Z_tr[m].shape[1]:2d}): tr(Sigma)={np.trace(Smm):5.2f} -> Shared={np.trace(Pm_psd):4.2f} ({sh:4.1%}), Private={np.trace(Smm)-np.trace(Pm_psd):4.2f} ({1-sh:4.1%})")

    # 2. Theorem 1.2: Aligned lenses in PPG anchor basis (m = 1)
    ew_b, ev_b = np.linalg.eigh(P_hat[1])
    S_b = ev_b[:, -K:].T
    Sigma_s_inv = np.linalg.inv(S_b @ P_hat[1] @ S_b.T)
    A_tilde = [(P_hat[1] if m == 1 else cov(Z_tr[m], Z_tr[1])) @ S_b.T @ Sigma_s_inv for m in range(4)]

    # 3. Section 3.1: Precision fusion (Eq. 4) & Conflict quadratic form (Eq. 5)
    def fuse(Z_list: list[np.ndarray], active_idx: list[int]):
        Lam = Sigma_s_inv.copy()
        rhs = np.zeros((len(Z_list[0]), K))
        for m in active_idx:
            Psi_inv = np.linalg.inv(Psi_hat[m])
            Lam = Lam + A_tilde[m].T @ Psi_inv @ A_tilde[m]
            rhs = rhs + Z_list[m] @ Psi_inv @ A_tilde[m]
        s_hat = rhs @ np.linalg.inv(Lam).T
        s_ls = rhs @ np.linalg.pinv(Lam - Sigma_s_inv, rcond=1e-6).T
        per_mon = [
            np.sum(((Z_list[m] - s_ls @ A_tilde[m].T) @ np.linalg.inv(Psi_hat[m])) * (Z_list[m] - s_ls @ A_tilde[m].T), axis=1)
            for m in active_idx
        ]
        return s_hat, sum(per_mon), per_mon

    # 4. Section 3.3: De-attenuated EIV readout (Eq. 7) & train-only 99th-percentile conflict guard
    s_tr_hat, conf_tr, _ = fuse(Z_tr, [0, 1, 2, 3])
    thresh_tr99 = float(np.percentile(conf_tr, 99))
    A_y = cov(y_tr, s_tr_hat) @ np.linalg.inv(cov(s_tr_hat, s_tr_hat))

    s_te_clean, conf_te_clean, _ = fuse(Z_te, [0, 1, 2, 3])
    s_te_ppg, _, _ = fuse(Z_te, [1])

    # 10-sigma surgical electrocautery burst on ECG (Monitor 0)
    rng = np.random.default_rng(0)
    fault_beats = rng.random(len(y_te)) < 0.30
    Z_te_fault = [z.copy() for z in Z_te]
    Z_te_fault[0][fault_beats] += rng.normal(0.0, 10.0, size=(fault_beats.sum(), Z_te[0].shape[1]))

    s_te_f, conf_te_f, per_mon_f = fuse(Z_te_fault, [0, 1, 2, 3])
    worst_mon = np.argmax(np.stack(per_mon_f, axis=1), axis=1)
    s_drop = {m: fuse(Z_te_fault, [j for j in range(4) if j != m])[0] for m in range(4)}
    s_guarded = np.array([s_drop[int(worst_mon[i])][i] if conf_te_f[i] > thresh_tr99 else s_te_f[i] for i in range(len(s_te_f))])

    # Baselines: Top-4 Unsupervised PCA & 32-Channel OLS
    X_cat_tr, X_cat_te_c, X_cat_te_f = np.hstack(Z_tr), np.hstack(Z_te), np.hstack(Z_te_fault)
    w_ols = np.linalg.pinv(X_cat_tr) @ y_tr
    _, _, Vt_pca = np.linalg.svd(X_cat_tr, full_matrices=False)
    w_pca = np.linalg.pinv(X_cat_tr @ Vt_pca[:K].T) @ y_tr

    mae = lambda a, b: float(np.mean(np.abs(a - b)))
    print(f"\nConflict Eq. 5: Clean med={np.median(conf_te_clean):.1f}, Train99%={thresh_tr99:.1f}, Fault med={np.median(conf_te_f[fault_beats]):.1f}, AUROC={auroc(fault_beats.astype(int), conf_te_f):.4f}")
    for name, pred, mask in [
        ("Top-4 PCA (clean)       ", (X_cat_te_c @ Vt_pca[:K].T) @ w_pca, slice(None)),
        ("32-Ch OLS (clean)       ", X_cat_te_c @ w_ols, slice(None)),
        ("minimal_core (clean)    ", s_te_clean @ A_y.T, slice(None)),
        ("Solo PPG M=1 (clean)    ", s_te_ppg @ A_y.T, slice(None)),
        ("32-Ch OLS (10s cautery) ", X_cat_te_f @ w_ols, fault_beats),
        ("Top-4 PCA (10s cautery) ", (X_cat_te_f @ Vt_pca[:K].T) @ w_pca, fault_beats),
        ("minimal_core (guarded)  ", s_guarded @ A_y.T, fault_beats),
    ]:
        cols = [f"{mae(y_te[mask, j], pred[mask, j]):5.2f}" for j in range(4)]
        print(f"  {name}: {cols} | Overall MAE = {mae(y_te[mask], pred[mask]):5.2f} mmHg")


if __name__ == "__main__":
    main()
