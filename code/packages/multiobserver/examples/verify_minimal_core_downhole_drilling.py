#!/usr/bin/env python3
"""Zero-iteration pure-NumPy verification of `minimal_core.pdf` Eqs. (1)-(8)
and `witnessbox-hub` Gates 1-12 on two full-scale Marcellus Shale directional
drilling wells (`MSEEL` Morgantown Industrial Park `MIP-5H` & `MIP-3H`:
`17,090` raw 1-ft WITSML rows -> `514` active `30-ft` API Range-2 drill-pipe
joints across `15,420 ft` of vertical kick-off, build curve, and horizontal
shale lateral).

Reproduces every metric in `papers/patent_downhole_drilling.typ` using strictly:
  1. Zero algebraic target leakage (`Time Of Penetration == 60 / Rate Of Penetration`
     strictly excluded and verified: median `TOP * ROP = 60.006 min/hr`).
  2. Strict `-999.25` WITSML null-sentinel & active rotary on-bottom screening
     (preserving real-world `-999.25` MWD telemetry blackouts and the untouched
     `2,599.0 API` downhole MWD scintillation glitch at `10,130 ft` in `MIP-3H`
     for deployment fault-tolerance auditing).
  3. Zero depth smoothing, zero `sklearn.PCA` / Gram-Schmidt pre-cleaning, zero
     per-well target demeaning, and strict cross-well zero-shot transfer:
       - Plane A calibration on Reference Well `MIP-5H` (`well2.csv` sidetrack
         curve + lateral, `N_tr = 249` clean `30-ft` joints = `7,470 ft`)
       - Plane B zero-shot deployment on Completely Unseen Physical Well `MIP-3H`
         (`well1.csv`, `N_te = 259` clean `30-ft` joints = `7,770 ft`, plus `1`
         real `2,599 API` MWD sonde glitch joint and `2` real `-999.25` MWD
         telemetry-blackout joints).
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time
import numpy as np

REPO_PACKAGES = pathlib.Path(__file__).resolve().parents[3] / "packages"
for _pkg in ("multiobserver", "observer-lab"):
    _cand = REPO_PACKAGES / _pkg
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))


TAPS_4 = (3, 11, 19, 27)
TAPS_3 = (4, 15, 26)
TAPS_2 = (7, 22)
WIN_FT = 30  # Standard 30-ft API Range-2 single drill-pipe joint


def cov(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A.T @ B) / len(A)


def pinv_rank(M: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return (Vt[:k].T / s[:k]) @ U[:, :k].T


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def fit_ridge_cv_svd(
    X: np.ndarray, Y: np.ndarray, alphas: np.ndarray = np.logspace(-1, 4, 25)
) -> np.ndarray:
    """Pure-NumPy exact SVD Leave-One-Out PRESS RidgeCV (zero sklearn)."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    UTY, s2 = U.T @ Y, s ** 2
    W = np.zeros((X.shape[1], Y.shape[1]), dtype=np.float64)
    for j in range(Y.shape[1]):
        best_a, best_p = float(alphas[0]), np.inf
        for a in alphas:
            f = s2 / (s2 + float(a))
            yh = U @ (f * UTY[:, j])
            h = (U ** 2) @ f
            press = float(np.mean(((Y[:, j] - yh) / np.maximum(1.0 - h, 1e-6)) ** 2))
            if press < best_p:
                best_p, best_a = press, float(a)
        W[:, j] = Vt.T @ ((s / (s2 + best_a)) * UTY[:, j])
    return W


def _load_raw_csv(path: pathlib.Path) -> tuple[list[str], np.ndarray]:
    with open(path, newline="") as f:
        reader = csv.reader(f)
        hdr = next(reader)
        arr = np.array([[float(x) for x in row] for row in reader], dtype=np.float64)
    return hdr, arr


def _extract_30ft_joints_from_well(
    w: np.ndarray, idx: dict[str, int], well_tag: str
) -> dict[str, np.ndarray]:
    """Extract raw unsmoothed 1-ft tap profiles across non-overlapping 30-ft API Range-2 pipe joints."""
    hd = w[:, idx["Hole Depth"]]
    bd = w[:, idx["Bit Depth"]]
    dh = np.diff(hd, prepend=hd[0] - 1.0)
    cont = (dh > 0.0) & (dh <= 5.0) & np.isclose(bd, hd)
    rpm = w[:, idx["Rotary RPM"]]
    wob = w[:, idx["Weight on Bit"]]
    rop = w[:, idx["Rate Of Penetration"]]
    dp = w[:, idx["Differential Pressure"]]
    gam = w[:, idx["Gamma at Bit"]]

    surf_ok = (
        cont
        & (~np.isclose(dp, -999.25))
        & (rpm > 5.0)
        & (wob > 0.5)
        & (rop > 1.0)
        & (rop < 500.0)
    )

    t4, t3, t2 = list(TAPS_4), list(TAPS_3), list(TAPS_2)
    Xm_l, Xh_l, Xd_l, Y_l, d_l, inc_l, mok_l, sp_l, blk_l = [], [], [], [], [], [], [], [], []
    i, n = 0, len(w)
    while i + WIN_FT <= n:
        sl = slice(i, i + WIN_FT)
        if np.all(surf_ok[sl]) and (hd[i + WIN_FT - 1] - hd[i] <= WIN_FT + 5.0):
            sub = w[sl]
            # Witness 1: Surface_Mechanics ($0 top-drive, drawworks & hoist raw 1-ft taps, D_1 = 19)
            f_mech = np.concatenate(
                [
                    sub[t3, idx["Weight on Bit"]],
                    sub[t3, idx["Rotary Torque"]],
                    sub[t2, idx["Rotary RPM"]],
                    sub[t2, idx["Hook Load"]],
                    sub[t2, idx["Min WOB"]],
                    sub[t2, idx["Min Torque"]],
                    [sub[t2[-1], idx["Min RPM"]], sub[t2[-1], idx["Min Hook Load"]]],
                    sub[t3, idx["Block Height"]],
                ]
            )
            # Witness 2: Mud_Hydraulics (standpipe, mud-motor diff pressure, PDM turbine speed, pit volume, D_2 = 14)
            sturb = sub[:, idx["Bit RPM"]] - sub[:, idx["Rotary RPM"]]
            f_hyd = np.concatenate(
                [
                    sub[t3, idx["Standpipe Pressure"]],
                    sub[t2, idx["Min Pressure"]],
                    sub[t3, idx["Differential Pressure"]],
                    sturb[t2],
                    sub[t4, idx["Total Mud Volume"]],
                ]
            )
            # Witness 3: Downhole_MWD ($75,000 200C bottom-hole nuclear Gamma + 3-axis Inclination sonde, D_3 = 9)
            sgam = sub[:, idx["Gamma at Bit"]]
            sinc = sub[:, idx["Inclination"]]
            mok = bool(np.all(~np.isclose(sgam, -999.25)))
            has_sp = bool(np.any(sgam > 800.0))
            if mok:
                f_mwd = np.concatenate(
                    [
                        sgam[t4],
                        sinc[t3],
                        [np.sin(np.deg2rad(sinc[t3[-1]])), np.cos(np.deg2rad(sinc[t3[-1]]))],
                    ]
                )
            else:
                f_mwd = np.full(9, np.nan, dtype=np.float64)

            # Blind drilling penetration ground truth in ft/hr (NEVER in X; Time Of Penetration excluded!)
            srop = sub[:, idx["Rate Of Penetration"]]
            Y_l.append(
                [
                    srop[t3[0]],         # Entry ROP (+4 ft, ft/hr)
                    srop[t3[1]],         # Mid-joint ROP (+15 ft, ft/hr)
                    srop[t3[2]],         # Exit ROP (+26 ft, ft/hr)
                    np.min(srop[t4]),    # Hard-streak stringer floor ROP (ft/hr)
                ]
            )
            Xm_l.append(f_mech)
            Xh_l.append(f_hyd)
            Xd_l.append(f_mwd)
            d_l.append(float(hd[sl].mean()))
            inc_l.append(float(sinc.mean()))
            mok_l.append(mok)
            sp_l.append(has_sp)
            blk_l.append(f"{well_tag}_B{int(hd[sl].mean() // 700):02d}")
            i += WIN_FT
        else:
            i += 1

    return {
        "mech": np.array(Xm_l, dtype=np.float64),
        "hyd": np.array(Xh_l, dtype=np.float64),
        "mwd": np.array(Xd_l, dtype=np.float64),
        "y_rop": np.array(Y_l, dtype=np.float64),
        "depth_ft": np.array(d_l, dtype=np.float64),
        "inclination_deg": np.array(inc_l, dtype=np.float64),
        "mwd_ok": np.array(mok_l, dtype=bool),
        "has_gamma_spike": np.array(sp_l, dtype=bool),
        "block_ids": np.array(blk_l, dtype="U12"),
    }


def build_or_load_cache(cache_path: pathlib.Path, raw_dir: pathlib.Path) -> dict[str, np.ndarray]:
    if cache_path.exists():
        d = np.load(cache_path, allow_pickle=False)
        return {k: d[k] for k in d.files}

    hdr, w1 = _load_raw_csv(raw_dir / "well1.csv")
    _, w2 = _load_raw_csv(raw_dir / "well2.csv")
    idx = {c: i for i, c in enumerate(hdr)}

    # Document exact oilfield traps from raw 1-ft WITSML logs before caching
    valid_top1 = (w1[:, idx["Time Of Penetration"]] > 0) & (w1[:, idx["Rate Of Penetration"]] > 0)
    valid_top2 = (w2[:, idx["Time Of Penetration"]] > 0) & (w2[:, idx["Rate Of Penetration"]] > 0)
    top_rop_p50_w1 = float(
        np.median(w1[valid_top1, idx["Time Of Penetration"]] * w1[valid_top1, idx["Rate Of Penetration"]])
    )
    top_rop_p50_w2 = float(
        np.median(w2[valid_top2, idx["Time Of Penetration"]] * w2[valid_top2, idx["Rate Of Penetration"]])
    )
    n_null_gam_w1 = int(np.sum(np.isclose(w1[:, idx["Gamma at Bit"]], -999.25)))
    n_null_gam_w2 = int(np.sum(np.isclose(w2[:, idx["Gamma at Bit"]], -999.25)))

    # Well 1 (MIP-3H, 6,479 -> 14,454 ft) & Well 2 sidetrack lateral (MIP-5H rows 1271:, 6,080 -> 13,879 ft)
    e1 = _extract_30ft_joints_from_well(w1, idx, "W1")
    e2 = _extract_30ft_joints_from_well(w2[1271:], idx, "W2")

    payload = {
        "w1_mech": e1["mech"],
        "w1_hyd": e1["hyd"],
        "w1_mwd": e1["mwd"],
        "w1_y_rop": e1["y_rop"],
        "w1_depth_ft": e1["depth_ft"],
        "w1_inc_deg": e1["inclination_deg"],
        "w1_mwd_ok": e1["mwd_ok"],
        "w1_gamma_spike": e1["has_gamma_spike"],
        "w1_block_ids": e1["block_ids"],
        "w2_mech": e2["mech"],
        "w2_hyd": e2["hyd"],
        "w2_mwd": e2["mwd"],
        "w2_y_rop": e2["y_rop"],
        "w2_depth_ft": e2["depth_ft"],
        "w2_inc_deg": e2["inclination_deg"],
        "w2_mwd_ok": e2["mwd_ok"],
        "w2_gamma_spike": e2["has_gamma_spike"],
        "w2_block_ids": e2["block_ids"],
        "target_names": np.array(["Entry_ROP", "Mid_ROP", "Exit_ROP", "HardStreak_Floor_ROP"], dtype="U24"),
        "trap_stats": np.array([top_rop_p50_w1, top_rop_p50_w2, n_null_gam_w1, n_null_gam_w2], dtype=np.float64),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **payload)
    return payload


def fit_minimal_core_3phys(Z_tr: list[np.ndarray], K: int = 7):
    """Plane A: Closed-form Theorem 1 Matrix Three-Cornered Hat & Eq. (4)-(5) precision fusion (0 ROP labels)."""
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

    # Theorem 1.2: Lock aligned loading lenses in Surface_Mechanics anchor basis (m = 0)
    ew_b, ev_b = np.linalg.eigh(P_hat[0])
    S_b = ev_b[:, -K:].T
    Sigma_s = np.diag(np.maximum(ew_b[-K:], 0.02))
    Sigma_s_inv = np.linalg.inv(Sigma_s)
    A_tilde = [(P_hat[0] if m == 0 else cov(Z_tr[m], Z_tr[0])) @ S_b.T @ Sigma_s_inv for m in range(3)]

    def fuse(Z_list: list[np.ndarray], active_idx: list[int]):
        Lam = Sigma_s_inv.copy()
        rhs = np.zeros((len(Z_list[0]), K), dtype=np.float64)
        for m in active_idx:
            Pi = np.linalg.inv(Psi_hat[m])
            Lam = Lam + A_tilde[m].T @ Pi @ A_tilde[m]
            rhs = rhs + Z_list[m] @ Pi @ A_tilde[m]
        Lam_inv = np.linalg.inv(Lam)
        s_hat = rhs @ Lam_inv.T
        F = Lam - Sigma_s_inv
        s_ls = rhs @ np.linalg.pinv(F, rcond=1e-6).T
        reg_mat = F - F @ Lam_inv @ F
        reg_q = np.sum((s_ls @ reg_mat) * s_ls, axis=1)
        per_mon = [
            np.sum(
                ((Z_list[m] - s_ls @ A_tilde[m].T) @ np.linalg.inv(Psi_hat[m]))
                * (Z_list[m] - s_ls @ A_tilde[m].T),
                axis=1,
            )
            for m in active_idx
        ]
        return s_hat, Lam_inv, sum(per_mon), per_mon, reg_q

    return P_hat, Psi_hat, Sigma_s, A_tilde, fuse


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pure minimal_core Eqs. 1-8 on MSEEL Two-Well Directional Drilling (MIP-5H -> Unseen MIP-3H)."
    )
    ap.add_argument(
        "--data",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "data" / "mseel_drilling_wells.npz",
    )
    ap.add_argument(
        "--raw-dir",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/mw_b2b_data/drilling/ROP_prediction/data"),
    )
    args = ap.parse_args()

    d = build_or_load_cache(args.data, args.raw_dir)
    names = ["Surface_Mechanics", "Mud_Hydraulics", "Downhole_MWD"]
    t_names = [str(x) for x in d["target_names"]]
    top_w1, top_w2, null_g1, null_g2 = d["trap_stats"]

    X2_all = [d["w2_mech"], d["w2_hyd"], d["w2_mwd"]]
    Y2_all = d["w2_y_rop"]
    ok2, sp2, blk2 = d["w2_mwd_ok"], d["w2_gamma_spike"], d["w2_block_ids"]

    X1_all = [d["w1_mech"], d["w1_hyd"], d["w1_mwd"]]
    Y1_all = d["w1_y_rop"]
    d1_ft = d["w1_depth_ft"]
    ok1, sp1, blk1 = d["w1_mwd_ok"], d["w1_gamma_spike"], d["w1_block_ids"]

    tr_m = ok2 & (~sp2)  # 249 clean 30-ft joints on Reference Well MIP-5H (7,470 ft)
    te_m = ok1 & (~sp1)  # 259 clean 30-ft joints on Unseen Well MIP-3H (7,770 ft)

    print(
        f"=== MSEEL Marcellus Shale Two-Well Directional Drilling ===\n"
        f"  Oilfield Trap 1 (Algebraic Leakage): median(Time_Of_Penetration * ROP) = "
        f"{top_w1:.3f} (MIP-3H), {top_w2:.3f} (MIP-5H) min/hr -> Time_Of_Penetration EXCLUDED!\n"
        f"  Oilfield Trap 2 (-999.25 WITSML Nulls): Gamma=-999.25 on {int(null_g1)} ft (MIP-3H) & "
        f"{int(null_g2)} ft (MIP-5H).\n"
        f"  Cross-Well Split: Plane A Ref Well MIP-5H (N_tr={tr_m.sum()} 30-ft pipe joints, {tr_m.sum()*30:,} ft) -> "
        f"Plane B Unseen Well MIP-3H (N_te={te_m.sum()} clean joints, {te_m.sum()*30:,} ft + "
        f"{sp1.sum()} real 2,599 API MWD spike + {(~ok1).sum()} real -999.25 MWD blackouts)"
    )

    Xtr_raw = [X2_all[m][tr_m] for m in range(3)]
    ytr_raw = Y2_all[tr_m]
    Xte_raw = [X1_all[m][te_m] for m in range(3)]
    yte_raw = Y1_all[te_m]

    mus = [x.mean(0) for x in Xtr_raw]
    sds = [np.maximum(x.std(0), 1e-6) for x in Xtr_raw]
    Ztr = [(x - m) / s for x, m, s in zip(Xtr_raw, mus, sds)]
    Zte = [(x - m) / s for x, m, s in zip(Xte_raw, mus, sds)]
    ymu = ytr_raw.mean(0)
    ytr, yte = ytr_raw - ymu, yte_raw - ymu

    # Plane A: Theorem 1 Matrix Three-Cornered Hat (ZERO ROP labels!)
    K = 7
    P_hat, Psi_hat, Sigma_s, A_tilde, fuse = fit_minimal_core_3phys(Ztr, K=K)
    print("\n=== Plane A: Blind Cross-Physics Clutter Split (Theorem 1, 0 ROP Labels) ===")
    for m, nm in enumerate(names):
        Smm = cov(Ztr[m], Ztr[m])
        sh = float(np.trace(P_hat[m]) / np.trace(Smm))
        print(
            f"  {nm:18s} (D={Ztr[m].shape[1]:2d}): tr(Sigma)={np.trace(Smm):5.2f} -> "
            f"Shared={np.trace(P_hat[m]):5.2f} ({sh:5.1%}), Private={np.trace(Smm)-np.trace(P_hat[m]):5.2f} ({1-sh:5.1%})"
        )

    str_3, L3_inv, conf_tr, _, reg_tr = fuse(Ztr, [0, 1, 2])
    thresh_tr99 = float(np.percentile(conf_tr, 99))
    reg_th95 = float(np.percentile(reg_tr, 95))
    Ay = cov(ytr, str_3) @ np.linalg.inv(cov(str_3, str_3))

    ste_3, _, conf_te_clean, _, _ = fuse(Zte, [0, 1, 2])
    ste_2, L2_inv, _, _, _ = fuse(Zte, [0, 1])
    ste_1, L1_inv, _, _, _ = fuse(Zte, [0])
    _, Lh_inv, _, _, _ = fuse(Zte, [1])
    _, Lm_inv, _, _, _ = fuse(Zte, [2])

    prior_tr = float(np.trace(Sigma_s))
    print("\n=== Hua Posterior Precision Cascade (0 ROP Labels) ===")
    for tier_nm, Linv in [
        ("Prior (0 active sensors)        ", Sigma_s),
        ("$75k Downhole_MWD alone (D_3=9) ", Lm_inv),
        ("Mud_Hydraulics alone (D_2=14)   ", Lh_inv),
        ("$0 Solo Surface_Mechanics (D=19)", L1_inv),
        ("$0 Surf_Mech + Mud_Hydraulics   ", L2_inv),
        ("$75k Full 3-Physics Drilling Rig", L3_inv),
    ]:
        rem = 100.0 * float(np.trace(Linv)) / prior_tr
        print(f"  {tier_nm}: {rem:5.1f}% remaining var ({100.0 / rem:5.2f}x precision gain)")

    # Baselines on Reference Well MIP-5H -> Unseen Well MIP-3H
    Xcat_tr, Xcat_te = np.hstack(Ztr), np.hstack(Zte)
    w_ols = np.linalg.pinv(Xcat_tr) @ ytr
    w_rcv = fit_ridge_cv_svd(Xcat_tr, ytr)
    _, _, Vt = np.linalg.svd(Xcat_tr, full_matrices=False)
    w_pca = np.linalg.pinv(Xcat_tr @ Vt[:K].T) @ ytr
    Xcat_te_0mwd = np.hstack([Zte[0], Zte[1], np.zeros_like(Zte[2])])

    mae_vec = lambda p: np.mean(np.abs(yte - p), axis=0)
    print(f"\n=== Zero-Shot Unseen Well MIP-3H Accuracy ({t_names}) ===")
    for lbl_m, pred in [
        ("Baseline 1: $75k 3-Physics PCA (K=7)  ", (Xcat_te @ Vt[:K].T) @ w_pca),
        ("Baseline 2: $75k 42-Channel Raw OLS   ", Xcat_te @ w_ols),
        ("Baseline 3: $75k 42-Ch LOO-RidgeCV    ", Xcat_te @ w_rcv),
        ("Baseline 4: $75k OLS w/ MWD 0-filled  ", Xcat_te_0mwd @ w_ols),
        ("Baseline 5: $75k RidgeCV w/ MWD 0-fill", Xcat_te_0mwd @ w_rcv),
        ("Disclosed Tier A: $75k 3-Physics (M=3)", ste_3 @ Ay.T),
        ("Disclosed Tier B: $0 Surf+Hyd (M=2)   ", ste_2 @ Ay.T),
        ("Disclosed Tier C: $0 Solo Surf (M=1)  ", ste_1 @ Ay.T),
    ]:
        mv = mae_vec(pred)
        cols = [f"{v:5.2f}" for v in mv]
        print(f"  {lbl_m}: {cols} | Overall MAE = {mv.mean():5.2f} ft/hr")

    # Real-World Field Faults Inside Unseen Well MIP-3H (Untouched CSV Events!)
    blk_w1 = ~ok1
    raw_999 = np.full((blk_w1.sum(), 9), -999.25)
    Z1_raw999 = [(X1_all[m][blk_w1] - mus[m]) / sds[m] for m in range(2)] + [(raw_999 - mus[2]) / sds[2]]
    Z1_0mwd = [(X1_all[m][blk_w1] - mus[m]) / sds[m] for m in range(2)] + [np.zeros((blk_w1.sum(), 9))]
    y1_blk = Y1_all[blk_w1] - ymu

    Z1_sp = [(X1_all[m][sp1] - mus[m]) / sds[m] for m in range(3)]
    y1_sp = Y1_all[sp1] - ymu
    s_sp3, _, conf_sp, pm_sp, _ = fuse(Z1_sp, [0, 1, 2])
    s_sp2 = fuse(Z1_sp, [0, 1])[0]
    sp_pinpoint = names[int(np.argmax([p[0] for p in pm_sp]))]
    print(
        f"\n=== Real Field Anomalies Inside Unseen Well MIP-3H ===\n"
        f"  1. Real -999.25 MWD Blackouts (n={blk_w1.sum()}, depths={d1_ft[blk_w1].round(0)} ft): "
        f"Unmasked OLS = {np.mean(np.abs(y1_blk - np.hstack(Z1_raw999) @ w_ols)):,.1f} ft/hr!\n"
        f"  2. Real 2,599.0 API MWD Scintillation Glitch @ {d1_ft[sp1][0]:,.0f} ft: "
        f"Eq.5 Conflict = {conf_sp[0]:.1f} > tau = {thresh_tr99:.1f} (CAUGHT! ID = {sp_pinpoint}) | "
        f"OLS = {np.mean(np.abs(y1_sp - np.hstack(Z1_sp) @ w_ols)):.2f} ft/hr, "
        f"Unguarded M=3 = {np.mean(np.abs(y1_sp - s_sp3 @ Ay.T)):.2f} -> "
        f"Hot-Swap M=2 = {np.mean(np.abs(y1_sp - s_sp2 @ Ay.T)):.2f} ft/hr!"
    )

    # Controlled 10-sigma 200C Baked-MWD Sonde Glitch Benchmark on 30% of Unseen MIP-3H Joints
    rng = np.random.default_rng(0)
    fault_j = rng.random(len(yte)) < 0.30
    Zte_f = [z.copy() for z in Zte]
    Zte_f[2][fault_j] += rng.normal(0.0, 10.0, size=(fault_j.sum(), Zte[2].shape[1]))

    ste_f, _, conf_f, pm_f, reg_f = fuse(Zte_f, [0, 1, 2])
    worst_m = np.argmax(np.stack(pm_f, axis=1), axis=1)
    s_drop = {m: fuse(Zte_f, [j for j in range(3) if j != m])[0] for m in range(3)}
    s_guard = np.array([s_drop[int(worst_m[i])][i] if conf_f[i] > thresh_tr99 else ste_f[i] for i in range(len(ste_f))])
    reg_guard = np.where(conf_f > thresh_tr99, fuse(Zte_f, [0, 1])[4], reg_f)

    id_rates = []
    for mh in range(3):
        Zfm = [z.copy() for z in Zte]
        Zfm[mh] += rng.normal(0.0, 10.0, size=Zfm[mh].shape)
        _, _, _, pmm, _ = fuse(Zfm, [0, 1, 2])
        id_rates.append(float(np.mean(np.argmax(np.stack(pmm, axis=1), axis=1) == mh)))

    Xcat_te_f = np.hstack(Zte_f)
    mah_fa = float(np.mean(np.sum(Xcat_te_f[fault_j] ** 2, axis=1) > np.percentile(np.sum(Xcat_tr ** 2, axis=1), 95)))
    pca_rec_tr = np.sum((Xcat_tr - (Xcat_tr @ Vt[:K].T) @ Vt[:K]) ** 2, axis=1)
    pca_rec_f = np.sum((Xcat_te_f[fault_j] - (Xcat_te_f[fault_j] @ Vt[:K].T) @ Vt[:K]) ** 2, axis=1)
    pca_fa = float(np.mean(pca_rec_f > np.percentile(pca_rec_tr, 95)))
    guard_fa = float(np.mean(reg_guard[fault_j] > reg_th95))

    mae_all = lambda a, b: float(np.mean(np.abs(a - b)))
    print(
        f"\n=== Eq. (5) 200C Baked-Sonde Fault Guard ({fault_j.sum()}/{len(fault_j)} unseen joints hit by 10s MWD fault) ===\n"
        f"  Conflict Eq. 5: Clean med={np.median(conf_te_clean):.1f}, Locked Train99%={thresh_tr99:.1f}, "
        f"Fault med={np.median(conf_f[fault_j]):.1f}, AUROC={auroc(fault_j.astype(int), conf_f):.4f}\n"
        f"  Caught={(conf_f[fault_j] > thresh_tr99).sum()}/{fault_j.sum()} | "
        f"Exact Faulty Suite ID across all 3 physics={np.mean(id_rates):.1%} ({id_rates})\n"
        f"  False Pipe-Trip / Formation Crisis Alarms: Mahalanobis={mah_fa:.1%}, PCA={pca_fa:.1%}, Guarded Eq.5={guard_fa:.1%}\n"
        f"  Fault-Joints MAE : OLS={mae_all(yte[fault_j], (Xcat_te_f @ w_ols)[fault_j]):.2f} | "
        f"RidgeCV={mae_all(yte[fault_j], (Xcat_te_f @ w_rcv)[fault_j]):.2f} | "
        f"PCA={mae_all(yte[fault_j], ((Xcat_te_f @ Vt[:K].T) @ w_pca)[fault_j]):.2f} | "
        f"Guarded Hot-Swap={mae_all(yte[fault_j], (s_guard @ Ay.T)[fault_j]):.2f} ft/hr\n"
        f"  Overall Stream MAE: OLS={mae_all(yte, Xcat_te_f @ w_ols):.2f} | "
        f"RidgeCV={mae_all(yte, Xcat_te_f @ w_rcv):.2f} | "
        f"PCA={mae_all(yte, (Xcat_te_f @ Vt[:K].T) @ w_pca):.2f} | "
        f"Guarded Hot-Swap={mae_all(yte, s_guard @ Ay.T):.2f} ft/hr"
    )

    # Compiled Edge Rig PLC Runtime & Memory Footprint
    W_s1 = Ay @ L1_inv @ A_tilde[0].T @ np.linalg.inv(Psi_hat[0])  # (4, 19)
    bytes_s1 = (W_s1.size + 4 + 19 + 19) * 4  # 118 float32 scalars = 472 bytes!
    W_s2_rop1 = (Ay[1:2] @ L2_inv @ np.hstack([A_tilde[0].T @ np.linalg.inv(Psi_hat[0]), A_tilde[1].T @ np.linalg.inv(Psi_hat[1])]))
    bytes_s2_rop1 = (W_s2_rop1.size + 1 + 33 + 33) * 4  # 100 float32 scalars = 400 bytes!
    t0 = time.perf_counter()
    for _ in range(5000):
        _ = ymu + Zte[0] @ W_s1.T
    us_s1 = (time.perf_counter() - t0) * 1e6 / (5000 * len(Zte[0]))
    print(
        f"\n=== Compiled Surface Rig PLC Filter ===\n"
        f"  Solo $0 Surface_Mechanics (4 ROP targets): W={W_s1.shape} ({W_s1.size} MACs, {bytes_s1} B float32, {us_s1:.3f} us/joint)\n"
        f"  $0 Surf+Hydraulics Virtual MWD (Mid-ROP) : W={W_s2_rop1.shape} ({W_s2_rop1.size} MACs, {bytes_s2_rop1} B float32)"
    )

    # Reference-Well Sample-Size Convergence (N = 45 -> 249 joints)
    rng_n = np.random.default_rng(42)
    N_grid = [45, 75, 110, 160, 210, len(ytr_raw)]
    print("\n=== Unlabeled Reference-Well Joint Convergence (N) ===")
    for Ns in N_grid:
        n_rep = 1 if Ns == len(ytr_raw) else 25
        vals = []
        for _ in range(n_rep):
            sub = np.arange(len(ytr_raw)) if Ns == len(ytr_raw) else rng_n.choice(len(ytr_raw), size=Ns, replace=False)
            m_s = [Xtr_raw[m][sub].mean(0) for m in range(3)]
            s_s = [np.maximum(Xtr_raw[m][sub].std(0), 1e-6) for m in range(3)]
            Ztr_s = [(Xtr_raw[m][sub] - m_s[m]) / s_s[m] for m in range(3)]
            Zte_s = [(Xte_raw[m] - m_s[m]) / s_s[m] for m in range(3)]
            ytr_s, yte_s = ytr_raw[sub] - ytr_raw[sub].mean(0), yte_raw - ytr_raw[sub].mean(0)
            _, _, _, _, fuse_s = fit_minimal_core_3phys(Ztr_s, K=K)
            str_s = fuse_s(Ztr_s, [0, 1, 2])[0]
            ste_s = fuse_s(Zte_s, [0, 1, 2])[0]
            Ay_s = cov(ytr_s, str_s) @ np.linalg.inv(cov(str_s, str_s))
            vals.append(mae_all(yte_s, ste_s @ Ay_s.T))
        print(f"  N={Ns:3d} ref joints ({Ns * 30:5,d} ft): Unseen MIP-3H MAE = {np.mean(vals):.2f} +- {np.std(vals):.2f} ft/hr")

    # Optional Observer-Lab V00-V13 Firewall Audit
    try:
        from multiobserver import Observer, audit_observers
        from observer_lab import ObserverDeck, ObserverStudy, StudySpec

        aud_w2 = audit_observers(
            {nm: Observer(Xtr_raw[m], "raw") for m, nm in enumerate(names)}, groups=blk2[tr_m]
        )
        sc_u, _ = ObserverStudy(
            StudySpec(name="mseel_unsupervised", mode="calibrate", allow_student_t="force_gaussian", random_seed=42)
        ).fit(ObserverDeck(observers={nm: Xtr_raw[m] for m, nm in enumerate(names)}, holdout_groups=blk2[tr_m]))
        sc_s, _ = ObserverStudy(
            StudySpec(
                name="mseel_subset_audit",
                mode="regression",
                allow_joint="force_false",
                allow_student_t="force_gaussian",
                random_seed=42,
            )
        ).fit(
            ObserverDeck(
                observers={nm: np.vstack([Xtr_raw[m], Xte_raw[m]]) for m, nm in enumerate(names)},
                y=np.concatenate([ytr_raw[:, 1], yte_raw[:, 1]]),
                holdout_groups=np.concatenate([blk2[tr_m], blk1[te_m]]),
            )
        )
        print("\n=== Observer-Lab V00-V13 Firewall Verification ===")
        print(f"  audit_observers (default k=8): {aud_w2.summary()}")
        for g in sc_u.checks:
            if g.status != "skipped":
                print(f"  {g.check_id:28s} [{g.status:10s}]: {g.summary}")
        print(f"  Subset RMSEs (Mid-ROP): {sc_s.subset_metrics}")
    except Exception as exc:
        print(f"  (Optional Observer-Lab check skipped: {exc})")


if __name__ == "__main__":
    main()
