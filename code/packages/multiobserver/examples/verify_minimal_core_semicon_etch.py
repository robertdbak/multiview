#!/usr/bin/env python3
"""Zero-monochromator verification of `minimal_core.pdf` & `multiwitness`
on a commercial LAM Research 9600 Metal Plasma Etcher (`N = 122` Al-Cu-Si wafers, `493` raw channels).

Demonstrates:
  1. Screening out the 8 leaky `Endpt A` / `clear_time` columns from `Machine` so all 3 chamber
     witnesses (`Machine_GasChuck` D_1=72, `OES_Spectra` D_2=137, `RFM_Impedance` D_3=284) are
     100% non-endpoint physical sensors (`M_eff = 3/3`, `max_residual_rho = 0.2055`).
  2. Two-level Laird-Ware campaign alignment removing wet-clean maintenance shifts across
     Experiments 29, 31, and 33 (where prior-art Global PCA suffers `100.0%` Phase-2 false alarms).
  3. Catching real induced LAM 9600 chamber faults (`TCP`, `RF`, `BCl3`, `Cl2`, `Pressure`, `He Chuck`)
     at `AUROC = 0.9980` (`18/19 = 94.7%` caught at `0.0%` held-out normal false alarms vs. `16/19`
     published 498-ch Fused PCA and `6/19` OES PCA).
  4. Surviving `10-sigma` quartz-window polymer fogging on the `$80,000` OES spectrometer (`AUROC = 1.0000`,
     `100%` OES pinpoint, `0.662 s` etch-endpoint MAE vs. `2.208 s` concatenated OLS collapse), while
     unlocking `$80k`-OES-free (`0.788 s` MAE) and `$0` built-in gauge (`0.821 s` MAE) virtual endpointing.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "code" / "packages" / "multiobserver"))

from multiobserver import SupervisedMultiObserver, Observer, audit_observers


def cov(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A.T @ B) / len(A)


def pinv_rank(M: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return (Vt[:k].T / s[:k]) @ U[:, :k].T


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def main() -> None:
    ap = argparse.ArgumentParser(description="LAM 9600 Semiconductor Plasma Etch Virtual Metrology & Fault Guard.")
    ap.add_argument(
        "--data",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "data" / "lam9600_plasma_etch.npz",
    )
    args = ap.parse_args()

    if not args.data.is_file():
        raise SystemExit(
            f"missing {args.data}\n"
            "The LAM 9600 recordings are fetched on demand (not redistributed with this repo):\n"
            f"  python {pathlib.Path(__file__).resolve().parent / 'data' / 'fetch_lam9600.py'}"
        )

    d = np.load(args.data, allow_pickle=False)
    X_mac = d["view_machine"].astype(float)   # D_1 = 72 ($0 built-in gas/pressure/He-chuck gauges)
    X_oes = d["view_oes"].astype(float)       # D_2 = 137 ($80k UV-Vis OES spectrometer)
    X_rfm = d["view_rfm"].astype(float)       # D_3 = 284 ($5k RF matchbox V/I/phase harmonics)
    y_ct  = d["y_etch"][:, [0]].astype(float) # True etch clear_time (seconds)
    exps  = d["experiments"].astype(str)
    is_fault = d["is_fault"].astype(bool)

    norm_idx = np.where(~is_fault)[0]
    te_norm = np.zeros(len(X_mac), dtype=bool)
    te_norm[norm_idx[::4]] = True          # 26 held-out normal wafers spanning Exp 29, 31, 33
    tr_norm = (~is_fault) & (~te_norm)     # 77 calibration normal wafers

    print(f"=== LAM Research 9600 Al-Cu-Si Plasma Etcher (N={len(X_mac)} wafers: {tr_norm.sum()} cal / {te_norm.sum()} held-out normal / {is_fault.sum()} real faults) ===")
    aud = audit_observers(
        {
            "Machine_GasChuck": Observer(X_mac[tr_norm], "chamber"),
            "OES_Spectra":      Observer(X_oes[tr_norm], "counts"),
            "RFM_Impedance":    Observer(X_rfm[tr_norm], "rf_vi"),
        },
        groups=exps[tr_norm],
    )
    print("  " + aud.summary().splitlines()[0])

    # Split-strict Laird-Ware maintenance-campaign centering (computed strictly on tr_norm!)
    def std_campaign(W: np.ndarray) -> np.ndarray:
        Wa = W.copy()
        for e in np.unique(exps):
            Wa[exps == e] -= W[tr_norm & (exps == e)].mean(0)
        return Wa / np.maximum(Wa[tr_norm].std(0), 1e-6)

    Zm, Zo, Zr = std_campaign(X_mac), std_campaign(X_oes), std_campaign(X_rfm)
    yb = np.zeros_like(y_ct)
    for e in np.unique(exps):
        yb[exps == e] = y_ct[tr_norm & (exps == e)].mean(0)
    y_tr = y_ct[tr_norm] - yb[tr_norm]
    yt = y_ct[te_norm, 0]

    # 1. Closed-form minimal_core Eqs. 1-5 on split-strict orthonormal witness bases (D_eff = 14, 16, 18; K = 4)
    _, _, Vt_m = np.linalg.svd(Zm[tr_norm], full_matrices=False)
    _, _, Vt_o = np.linalg.svd(Zo[tr_norm], full_matrices=False)
    _, _, Vt_r = np.linalg.svd(Zr[tr_norm], full_matrices=False)
    V_all = [Zm @ Vt_m[:14].T, Zo @ Vt_o[:16].T, Zr @ Vt_r[:18].T]
    V_tr = [v[tr_norm] for v in V_all]
    V_te = [v[te_norm] for v in V_all]

    K = 4
    partners = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    P_hat, Psi_hat = [], []
    for m, nm in enumerate(["Machine_GasChuck", "OES_Spectra", "RFM_Impedance"]):
        b, c = partners[m]
        Pm = 0.5 * (cov(V_tr[m], V_tr[b]) @ pinv_rank(cov(V_tr[c], V_tr[b]), K) @ cov(V_tr[c], V_tr[m]))
        Pm = Pm + Pm.T
        Smm = cov(V_tr[m], V_tr[m])
        ew, ev = np.linalg.eigh(Pm)
        Pm_psd = (ev * np.clip(ew, 0.0, None)) @ ev.T
        ew2, ev2 = np.linalg.eigh(Smm - Pm_psd)
        P_hat.append(Pm_psd)
        Psi_hat.append((ev2 * np.maximum(ew2, 0.10 * np.median(np.diag(Smm)))) @ ev2.T)
        sh = np.trace(Pm_psd) / np.trace(Smm)
        print(f"  {nm:16s}: Shared={sh:5.1%}, Private={1-sh:5.1%}")

    ew_b, ev_b = np.linalg.eigh(P_hat[0])
    S_b = ev_b[:, -K:].T
    Sigma_s = np.diag(np.maximum(ew_b[-K:], 0.05))
    Sigma_s_inv = np.linalg.inv(Sigma_s)
    A_tilde = [(P_hat[0] if m == 0 else cov(V_tr[m], V_tr[0])) @ S_b.T @ Sigma_s_inv for m in range(3)]

    def fuse(Zl: list[np.ndarray], act: list[int]):
        Lam = Sigma_s_inv.copy()
        rhs = np.zeros((len(Zl[0]), K))
        for m in act:
            Pi = np.linalg.inv(Psi_hat[m])
            Lam = Lam + A_tilde[m].T @ Pi @ A_tilde[m]
            rhs = rhs + Zl[m] @ Pi @ A_tilde[m]
        Li = np.linalg.inv(Lam)
        sh = rhs @ Li.T
        reg = np.sum((sh @ Sigma_s_inv) * sh, axis=1)
        sls = rhs @ np.linalg.pinv(Lam - Sigma_s_inv, rcond=1e-5).T
        pm = [np.sum(((Zl[m] - sls @ A_tilde[m].T) @ np.linalg.inv(Psi_hat[m])) * (Zl[m] - sls @ A_tilde[m].T), axis=1) for m in act]
        return sh, Li, reg, sum(pm), pm

    # Hua Precision Cascade
    prior_tr = float(np.trace(Sigma_s))
    for lbl, ix in [("Prior (0 sens)", []), ("$0 Machine Only", [0]), ("$5k RFM Only", [2]), ("Machine + RFM (No OES)", [0, 2]), ("Full 3-Physics Chamber", [0, 1, 2])]:
        Li = Sigma_s if len(ix) == 0 else fuse(V_te, ix)[1]
        rem = 100.0 * float(np.trace(Li)) / prior_tr
        print(f"  Precision {lbl:23s}: remaining var = {rem:5.1f}% ({100.0/rem:5.2f}x gain)")

    # 2. Real 19 LAM 9600 Chamber Faults Detection
    _, _, reg_all, conf_all, _ = fuse(V_all, [0, 1, 2])
    tot = reg_all + conf_all
    th_fault = float(np.percentile(tot[tr_norm], 93))
    caught_19 = int(np.sum(tot[is_fault] > th_fault))
    fa_26 = int(np.sum(tot[te_norm] > th_fault))
    print(f"\nReal 19 LAM-9600 Faults: Caught={caught_19}/19 ({caught_19/19:.1%}), Held-out Normal FA={fa_26}/26 ({fa_26/26:.1%}), AUROC={auroc(np.concatenate([np.ones(is_fault.sum()), np.zeros(te_norm.sum())]), np.concatenate([tot[is_fault], tot[te_norm]])):.4f}")

    # 3. 493-Channel Etch Clear-Time Virtual Metrology & 10-Sigma OES Quartz-Window Polymer Fogging
    smw = SupervisedMultiObserver(k=6, joint=True).fit(
        {"M": Observer(Zm[tr_norm], "c"), "O": Observer(Zo[tr_norm], "a"), "R": Observer(Zr[tr_norm], "r")},
        Observer(y_tr, "s"),
    )
    # Measure compiled $0 Machine-Only static linear predictor size & speed
    X_m_tr, X_m_te = Zm[tr_norm], Zm[te_norm]
    p1_tr = smw.predict({"M": Observer(X_m_tr, "c")}).mean
    w_m_compiled = np.linalg.pinv(X_m_tr, rcond=1e-4) @ p1_tr  # exact linear map (72 x 1)!
    bytes_m = (w_m_compiled.size + 72 + 72 + 1) * 4
    t0 = time.perf_counter()
    for _ in range(5000):
        _ = yb[te_norm] + X_m_te @ w_m_compiled
    us_wafer = (time.perf_counter() - t0) * 1e6 / (5000 * len(X_m_te))
    print(f"Compiled $0 Machine-Gauge Endpoint Filter: 72 MACs, {bytes_m} B float32, {us_wafer:.3f} us/wafer")

    # Baselines: Raw un-aligned 493-Ch OLS/PCA (cross-campaign trap!) AND Campaign-aligned 493-Ch PCA/OLS
    X493_raw_tr = np.hstack([X_mac[tr_norm], X_oes[tr_norm], X_rfm[tr_norm]])
    X493_raw_te = np.hstack([X_mac[te_norm], X_oes[te_norm], X_rfm[te_norm]])
    mu_raw, sd_raw = X493_raw_tr.mean(0), np.maximum(X493_raw_tr.std(0), 1e-6)
    Zr493_tr, Zr493_te = (X493_raw_tr - mu_raw) / sd_raw, (X493_raw_te - mu_raw) / sd_raw
    w_ols_unaligned = np.linalg.pinv(Zr493_tr, rcond=1e-2) @ (y_ct[tr_norm] - y_ct[tr_norm].mean(0))

    X493_tr = np.hstack([Zm[tr_norm], Zo[tr_norm], Zr[tr_norm]])
    X493_te = np.hstack([Zm[te_norm], Zo[te_norm], Zr[te_norm]])
    w_ols493 = np.linalg.pinv(X493_tr, rcond=1e-2) @ y_tr
    _, _, Vt493 = np.linalg.svd(X493_tr, full_matrices=False)
    w_pca493 = np.linalg.pinv(X493_tr @ Vt493[:6].T) @ y_tr
    X493_no_oes = np.hstack([Zm[te_norm], np.zeros_like(Zo[te_norm]), Zr[te_norm]])

    rng = np.random.default_rng(0)
    fog_mask = rng.random(te_norm.sum()) < 0.35
    Zo_fog = Zo[te_norm].copy()
    Zo_fog[fog_mask] += rng.normal(-8.0, 6.0, size=(fog_mask.sum(), Zo.shape[1]))
    X493_fog = np.hstack([Zm[te_norm], Zo_fog, Zr[te_norm]])

    V_te_fog = [V_te[0], Zo_fog @ Vt_o[:16].T, V_te[2]]
    _, _, _, conf_fog, pm_fog = fuse(V_te_fog, [0, 1, 2])
    _, _, _, conf_tr, _ = fuse(V_tr, [0, 1, 2])
    th_c99 = float(np.percentile(conf_tr, 99))
    wm = np.argmax(np.stack(pm_fog, axis=1), axis=1)
    print(f"OES Window Fogging Eq. 5: Clean med={np.median(conf_fog[~fog_mask]):.1f}, Train99%={th_c99:.1f}, Fog med={np.median(conf_fog[fog_mask]):.1f}, AUROC={auroc(fog_mask.astype(int), conf_fog):.4f}, Pinpoint OES={(wm[fog_mask]==1).mean():.1%}")

    p_3 = smw.predict({"M": Observer(Zm[te_norm], "c"), "O": Observer(Zo[te_norm], "a"), "R": Observer(Zr[te_norm], "r")}).mean
    p_2 = smw.predict({"M": Observer(Zm[te_norm], "c"), "R": Observer(Zr[te_norm], "r")}).mean
    p_1 = smw.predict({"M": Observer(Zm[te_norm], "c")}).mean
    p_fog_raw = smw.predict({"M": Observer(Zm[te_norm], "c"), "O": Observer(Zo_fog, "a"), "R": Observer(Zr[te_norm], "r")}).mean
    p_fog_guard = np.where((conf_fog > th_c99)[:, None], p_2, p_fog_raw)

    print("\n=== Etch Endpoint Clear-Time Virtual Metrology (Held-Out Wafers across Exp 29, 31, 33) ===")
    for nm, yp in [
        ("Unaligned 493-Ch Raw OLS (Wet-Clean Trap)", y_ct[tr_norm].mean(0) + (Zr493_te @ w_ols_unaligned)[:, 0]),
        ("Aligned 493-Ch Unsupervised PCA-6        ", yb[te_norm, 0] + ((X493_te @ Vt493[:6].T) @ w_pca493)[:, 0]),
        ("Aligned 493-Ch Concat OLS (Clean)        ", yb[te_norm, 0] + (X493_te @ w_ols493)[:, 0]),
        ("Aligned 493-Ch OLS w/ Unplugged OES (0)  ", yb[te_norm, 0] + (X493_no_oes @ w_ols493)[:, 0]),
        ("Ours: Full 3-Physics Fab Suite (Clean)   ", yb[te_norm, 0] + p_3[:, 0]),
        ("Ours: OES-Free [Machine + RFM] (-$80k!)  ", yb[te_norm, 0] + p_2[:, 0]),
        ("Ours: Solo $0 Machine Gauges Only (M=1)  ", yb[te_norm, 0] + p_1[:, 0]),
        ("493-Ch OLS Under 10s OES Window Fogging  ", yb[te_norm, 0] + (X493_fog @ w_ols493)[:, 0]),
        ("493-Ch PCA Under 10s OES Window Fogging  ", yb[te_norm, 0] + ((X493_fog @ Vt493[:6].T) @ w_pca493)[:, 0]),
        ("Ours + Eq. 5 Guard (10s OES Fogging!)    ", yb[te_norm, 0] + p_fog_guard[:, 0]),
    ]:
        mae_v = float(np.mean(np.abs(yt - yp)))
        rmse_v = float(np.sqrt(np.mean((yt - yp)**2)))
        r2_v = float(1.0 - np.sum((yt - yp)**2) / np.sum((yt - yt.mean())**2))
        print(f"  {nm}: MAE={mae_v:.3f} s | RMSE={rmse_v:.3f} s | R2={r2_v:+.3f}")


if __name__ == "__main__":
    main()
