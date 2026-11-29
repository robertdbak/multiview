#!/usr/bin/env python3
"""Zero-iteration pure-NumPy verification of `minimal_core.pdf` Eqs. (1)-(7) and
`witnessbox-hub` Gates 1-12 on the official Scuola Superiore Sant'Anna InRete DWDM
Optical Network Testbed (`SoftFailure_dataset.csv`: `53,697` SNMP/Netconf telemetry
records across `8.02` continuous hours on coherent transponders `SPO1/18/11`,
`SPO2/18/11` and inline EDFA optical amplifiers `Ampli1`..`Ampli4`).

Reproduces every metric in `papers/patent_optical_transceivers.typ` using strictly:
  - Gate 1 causal `5-second` (`0.2 Hz`) hardware-timestamp alignment (resolving `4,155`
    out-of-order SNMP arrival rows and `1 s` polling skew with zero future lookahead).
  - Gate 3 physical logarithmic optical units (`dBm` optical power, `dB` OSNR, decades
    `log10(BER)`, and Acklam inverse-erfc optical `Q-factor` in `dB`).
  - Zero centered rolling smoothing, zero Savitzky-Golay filtering, zero pre-PCA,
    zero Gram-Schmidt orthogonalization, and zero block target demeaning.
  - Chronological operating-window holdout: `Plane A` calibrates strictly on the
    initial `3.95 hours` (`N_tr = 2,846` causal `5 s` epochs, `100%` normal `Failure == ''`
    variable WSS attenuation, `0` `$40,000`-OSA labels in Theorem 1!), followed by
    zero-shot deployment across the unseen future `4.06 hours` (`N_te = 2,921` epochs:
    `2,334` normal variable-attenuation epochs + `587` real `Failure == '1'` soft-failure
    degradation epochs across all `46` experimental WSS/fiber-pinch events).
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

DEFAULT_CACHE = pathlib.Path(__file__).resolve().parent / "data" / "santanna_optical_dwdm.npz"
DEFAULT_RAW_CSV = pathlib.Path("/tmp/mw_b2b_data/optical_dwdm/optical-failure-dataset/SoftFailure_dataset.csv")


def q_factor_db(ber: np.ndarray) -> np.ndarray:
    """Pure-NumPy Acklam rational inverse-normal for optical Q-factor (dB):
    BER = 0.5 * erfc(Q_lin / sqrt(2))  =>  Q_dB = 20 * log10(Q_lin).
    """
    p = np.clip(np.asarray(ber, dtype=np.float64), 1e-15, 0.49)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    q_lin = np.empty_like(p, dtype=np.float64)
    low = p < plow
    if np.any(low):
        ql = np.sqrt(-2.0 * np.log(p[low]))
        x = (((((c[0] * ql + c[1]) * ql + c[2]) * ql + c[3]) * ql + c[4]) * ql + c[5]) / (
            (((d[0] * ql + d[1]) * ql + d[2]) * ql + d[3]) * ql + 1.0
        )
        q_lin[low] = -x
    mid = ~low
    if np.any(mid):
        qm = p[mid] - 0.5
        r = qm * qm
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * qm
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
        q_lin[mid] = -x
    return 20.0 * np.log10(np.maximum(q_lin, 1e-6))


def build_cache_from_raw_csv(csv_path: pathlib.Path, out_npz: pathlib.Path, bin_sec: int = 5) -> None:
    """Align asynchronous SNMP/Netconf optical telemetry onto strictly causal `5 s` bins."""
    with csv_path.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("Failure") is not None]
    n_raw_rows = len(rows)
    n_out_of_order = sum(
        int(rows[i]["Timestamp"]) > int(rows[i + 1]["Timestamp"]) for i in range(len(rows) - 1)
    )
    # Sort strictly by hardware Timestamp (preserving arrival order on ties)
    rows.sort(key=lambda r: int(r["Timestamp"]))
    t0 = (int(rows[0]["Timestamp"]) // bin_sec) * bin_sec
    devs = ("Ampli1", "Ampli2", "Ampli3", "Ampli4", "SPO1/18/11", "SPO2/18/11")
    n_bins = (int(rows[-1]["Timestamp"]) - t0) // bin_sec + 1
    by_bin: list[list[dict[str, str]]] = [[] for _ in range(n_bins)]
    for r in rows:
        by_bin[(int(r["Timestamp"]) - t0) // bin_sec].append(r)

    last: dict[str, dict[str, str]] = {}
    last_bin: dict[str, int] = {}
    recs: list[dict[str, float | int]] = []
    for b in range(n_bins):
        per_d: dict[str, list[dict[str, str]]] = {d: [] for d in devs}
        for r in by_bin[b]:
            did = r["ID"]
            if did in per_d:
                per_d[did].append(r)
                last[did] = r
                last_bin[did] = b
        # Strict causal contract: reject warmup & require every device fresh within <= 1 bin (5 s)
        if len(last) == 6 and all(b - last_bin[d] <= 1 for d in devs):
            rec: dict[str, float | int] = {"b": b, "ts": t0 + b * bin_sec, "t_rel_s": b * bin_sec}
            fail = 0
            for d in devs:
                rs = per_d[d] if per_d[d] else [last[d]]
                if any(x["Failure"].strip() == "1" for x in rs):
                    fail = 1
                if d.startswith("Ampli"):
                    rec[d + "_Pin"] = float(rs[-1]["InputPower"])
                    rec[d + "_Pout"] = float(rs[-1]["OutputPower"])
                else:
                    s = "SPO1" if "SPO1" in d else "SPO2"
                    ber = max(float(rs[-1]["BER"]), 1e-15)
                    rec[s + "_OSNR"] = float(rs[-1]["OSNR"])
                    rec[s + "_lBER"] = float(np.log10(ber))
                    rec[s + "_Q"] = float(q_factor_db(np.array(ber)))
            rec["Fail"] = fail
            recs.append(rec)

    def col(k: str) -> np.ndarray:
        return np.asarray([r[k] for r in recs], dtype=np.float64)

    def d1(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        out[1:] = x[1:] - x[:-1]
        return out

    def d2(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        out[2:] = x[2:] - x[:-2]
        return out

    def causal_rc(x: np.ndarray, alpha: float = 0.50) -> np.ndarray:
        out = np.empty_like(x)
        out[0] = x[0]
        for i in range(1, len(x)):
            out[i] = alpha * out[i - 1] + (1.0 - alpha) * x[i]
        return out

    def spread3(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        w = np.column_stack([x[2:], x[1:-1], x[:-2]])
        out[2:] = np.max(w, axis=1) - np.min(w, axis=1)
        return out

    a1_p = col("Ampli1_Pin")
    a4_p = col("Ampli4_Pin")
    s1_osnr = col("SPO1_OSNR")
    s1_lber = col("SPO1_lBER")
    s2_osnr = col("SPO2_OSNR")
    s2_lber = col("SPO2_lBER")
    s2_q = col("SPO2_Q")
    fails = col("Fail").astype(np.int32)
    t_rel_s = col("t_rel_s")

    # M = 3 Physically Distinct Non-OSA Optical Witnesses of Strictly Unequal Dimensions (D_1=5, D_2=4, D_3=7):
    #   1. Upstream_EDFA   (~$15 Span-1 InGaAs analog input power tap diode on Ampli1, D_1 = 5)
    #   2. Downstream_EDFA (~$15 Span-4 Receiver-Preamp InGaAs tap diode on Ampli4, D_2 = 4)
    #   3. Coherent_FEC    ($0 built-in digital pre-FEC slicer BER/Q counters on SPO2 + SPO1, D_3 = 7)
    w_up = np.column_stack([a1_p, d1(a1_p), d2(a1_p), causal_rc(a1_p, 0.50), spread3(a1_p)])
    w_dn = np.column_stack([a4_p, d1(a4_p), causal_rc(a4_p, 0.50), spread3(a4_p)])
    w_dsp = np.column_stack([
        s2_lber, s2_q, d1(s2_lber), causal_rc(s2_lber, 0.50), spread3(s2_lber), s1_lber, d1(s1_lber)
    ])

    # Valid causal slice (after 4-bin causal warmup, leaving 1-bin t+5s pre-flap horizon)
    valid = slice(4, len(recs) - 1)
    y_osa = np.column_stack([
        s2_osnr[4:-1],                  # 0: RX Optical OSNR (dB) [measured by $40k grating OSA/OCM]
        s1_osnr[4:-1] - s2_osnr[4:-1],  # 1: 4-Span ASE Penalty ΔOSNR (dB) [TX - RX OSNR]
        s2_osnr[5:],                    # 2: 5s-Ahead Pre-Flap RX OSNR(t+5s) (dB)
        s2_q[5:],                       # 3: 5s-Ahead Pre-Flap Coherent Q-Factor(t+5s) (dB)
    ])
    F_v = fails[valid]
    post_rec = np.zeros_like(F_v, dtype=bool)
    for lag in range(1, 6):  # 25-second post-failure WSS step-recovery ringdown flag
        post_rec[lag:] |= F_v[:-lag] == 1

    t_v = t_rel_s[valid]
    win_ids = np.asarray([f"win_{int(t // 300):03d}" for t in t_v])  # 5-min chronological blocks

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        t_rel_s=t_v,
        window_ids=win_ids,
        failure_label=F_v,
        post_recovery_25s=post_rec,
        view_upstream_edfa=w_up[valid],
        view_downstream_edfa=w_dn[valid],
        view_coherent_fec=w_dsp[valid],
        y_osa_targets=y_osa,
        target_names=np.asarray(
            ["RX OSNR (dB)", "Span dOSNR (dB)", "Pre-Flap OSNR+5s (dB)", "Pre-Flap Q+5s (dB)"]
        ),
        meta_counts=np.asarray([n_raw_rows, n_out_of_order, bin_sec], dtype=np.int64),
    )


def cov(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A.T @ B) / len(A)


def pinv_safe(M: np.ndarray, k: int, rcond: float = 0.03) -> np.ndarray:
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


def fit_minimal_core_optical(Z_tr: list[np.ndarray], K: int = 5):
    """Closed-form Theorem 1.1 & 1.2 calibration on unlabeled multi-witness optical stream."""
    partners = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    P_hat: list[np.ndarray] = []
    Psi_hat: list[np.ndarray] = []
    for m in range(3):
        b, c = partners[m]
        Pm = 0.5 * (cov(Z_tr[m], Z_tr[b]) @ pinv_safe(cov(Z_tr[c], Z_tr[b]), K, rcond=0.03) @ cov(Z_tr[c], Z_tr[m]))
        Pm = Pm + Pm.T
        Smm = cov(Z_tr[m], Z_tr[m])
        sw, sv = np.linalg.eigh(Smm)
        S_ih = (sv / np.sqrt(np.maximum(sw, 1e-8))) @ sv.T
        S_h = (sv * np.sqrt(np.maximum(sw, 1e-8))) @ sv.T
        P_w = 0.5 * (S_ih @ Pm @ S_ih + (S_ih @ Pm @ S_ih).T)
        pw, pv = np.linalg.eigh(P_w)
        Pm_psd = S_h @ ((pv * np.clip(pw, 0.0, 0.85)) @ pv.T) @ S_h
        Psi_m = 0.5 * (Smm - Pm_psd + (Smm - Pm_psd).T) + 0.12 * np.eye(Smm.shape[0])
        P_hat.append(Pm_psd)
        Psi_hat.append(Psi_m)

    C_sh = cov(np.hstack(Z_tr), np.hstack(Z_tr))
    off = 0
    for m in range(3):
        dm = Z_tr[m].shape[1]
        C_sh[off : off + dm, off : off + dm] = P_hat[m]
        off += dm
    ew_g, ev_g = np.linalg.eigh(0.5 * (C_sh + C_sh.T))
    Sigma_s = np.diag(np.maximum(ew_g[-K:], 1e-3))
    Sigma_s_inv = np.linalg.inv(Sigma_s)
    A_tilde: list[np.ndarray] = []
    off = 0
    for m in range(3):
        dm = Z_tr[m].shape[1]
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
        s_ls = rhs @ np.linalg.pinv(F_mat, rcond=1e-5).T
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
    ap = argparse.ArgumentParser(description="Pure minimal_core Eqs. 1-7 on Sant'Anna InRete DWDM Testbed.")
    ap.add_argument("--data", type=pathlib.Path, default=DEFAULT_CACHE)
    ap.add_argument("--raw-csv", type=pathlib.Path, default=DEFAULT_RAW_CSV)
    ap.add_argument("--build-cache", action="store_true", help="Rebuild .npz cache from raw CSV.")
    args = ap.parse_args()

    if args.build_cache or (not args.data.exists() and args.raw_csv.exists()):
        build_cache_from_raw_csv(args.raw_csv, args.data, bin_sec=5)
        print(f"Built self-contained optical DWDM cache: {args.data}")

    d = np.load(args.data, allow_pickle=False)
    t_s = d["t_rel_s"].astype(np.float64)
    win_ids = d["window_ids"].astype(str)
    F_v = d["failure_label"].astype(np.int32)
    post_rec = d["post_recovery_25s"].astype(bool)
    views_raw = [
        ("Upstream_EDFA", d["view_upstream_edfa"].astype(np.float64)),      # D_1 = 5 (~$15 Span-1 InGaAs tap)
        ("Downstream_EDFA", d["view_downstream_edfa"].astype(np.float64)),  # D_2 = 4 (~$15 Span-4 InGaAs tap)
        ("Coherent_FEC", d["view_coherent_fec"].astype(np.float64)),        # D_3 = 7 ($0 Pre-FEC BER/Q counters)
    ]
    y_all = d["y_osa_targets"].astype(np.float64)
    t_names = [str(x) for x in d["target_names"]]
    n_raw_rows, n_ooo, bin_sec = [int(x) for x in d["meta_counts"]]

    # Gate 2 & Gate 5: Strictly chronological split at onset of unseen 4.06h test regime
    first_fail = int(np.where(F_v == 1)[0][0])
    tr = np.arange(len(F_v)) < first_fail  # Initial 3.95h (2,846 epochs, 100% normal Failure == '')
    te = ~tr                               # Unseen future 4.06h (2,921 epochs: 2,334 normal + 587 Fail == 1)

    c_te = F_v[te] == 0
    sc_te = (F_v[te] == 0) & (~post_rec[te])
    f_te = F_v[te] == 1

    print(
        f"=== Sant'Anna InRete DWDM Optical Testbed ({n_raw_rows:,} raw SNMP rows -> {len(F_v):,} causal {bin_sec}s epochs) ==="
    )
    print(
        f"  Gate 1 Hygiene: Sorted {n_ooo:,} out-of-order SNMP timestamps; strict <=5s causal freshness, 0 future lookahead."
    )
    print(
        f"  Chronological Split: Plane A = {tr.sum():,} normal epochs ({tr.sum()*bin_sec/3600:.2f} h, 0 Fail==1, 0 $40k-OSA labels in Thm 1)"
    )
    print(
        f"                       Plane B = {te.sum():,} unseen future epochs ({te.sum()*bin_sec/3600:.2f} h: "
        f"{c_te.sum():,} normal [{sc_te.sum():,} steady + {(c_te & ~sc_te).sum()} post-step 25s] + {f_te.sum()} real Fail==1 across 46 events)."
    )

    # Optional MultiObserver + Observer-Lab V00-V13 Firewall Audit
    try:
        from multiobserver import Linear, audit_observers
        from observer_lab import ObserverDeck, ObserverStudy, StudySpec

        w_tr_dict = {nm: X[tr] for nm, X in views_raw}
        aud = audit_observers(w_tr_dict, units={nm: Linear("dB") for nm, _ in views_raw})
        sc, fit = ObserverStudy(StudySpec(mode="regression")).fit(
            ObserverDeck(observers=w_tr_dict, y=y_all[tr, 0], holdout_groups=win_ids[tr])
        )
        print(
            f"  Observer-Lab V00-V13 Audit: status={sc.overall_status} | m_eff={aud.m_eff} "
            f"(max_rho={aud.max_residual_rho:.3f}) | identifiable={sc.recipe.identifiable}"
        )
    except Exception as exc:
        print(f"  (Observer-Lab optional audit note: {exc})")

    mus = [X[tr].mean(0) for _, X in views_raw]
    sds = [np.maximum(X[tr].std(0), 1e-6) for _, X in views_raw]
    Z_tr = [(X[tr] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]
    Z_te = [(X[te] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]

    rng_null = np.random.default_rng(42)
    cca_al = top_cca(Z_tr[0], Z_tr[2])
    cca_nu = top_cca(Z_tr[0], Z_tr[2][rng_null.permutation(len(Z_tr[2]))])
    print(f"  Gate 1 Sync CCA (Upstream_EDFA vs Coherent_FEC): aligned = {cca_al:.3f} vs permuted null = {cca_nu:.3f}")

    # 1. Theorem 1 Blind Cross-Physics Variance Split (K = 5, 0 $40,000-OSA Labels)
    K = 5
    P_hat, Psi_hat, Sigma_s, Sigma_s_inv, A_tilde, fuse = fit_minimal_core_optical(Z_tr, K=K)
    print("\n--- Theorem 1 Blind Optical Variance Split (0 $40,000-OSA Labels) ---")
    for m, (nm, _) in enumerate(views_raw):
        Smm = cov(Z_tr[m], Z_tr[m])
        sh = float(np.trace(P_hat[m]) / np.trace(Smm))
        print(
            f"  {nm:16s} (D={Smm.shape[0]}): tr(Sigma)={np.trace(Smm):4.2f} -> "
            f"Shared={np.trace(P_hat[m]):4.2f} ({sh:5.1%}), Private={np.trace(Smm)-np.trace(P_hat[m]):4.2f} ({1-sh:5.1%})"
        )

    # 2. Hua's Theorem Reference-Free Posterior Precision Cascade
    tr_prior = float(np.trace(Sigma_s))
    print("\n--- Hua Posterior Uncertainty Cascade tr(Lambda_O^{-1}) / tr(Sigma_s) ---")
    for tier_lbl, act in [
        ("Prior (0 active taps, $0)                ", []),
        ("Downstream_EDFA Tap alone (~$15, D=4)    ", [1]),
        ("Coherent_FEC Counters alone ($0, D=7)    ", [2]),
        ("Solo $15 Upstream_EDFA Tap (LPO, D=5)    ", [0]),
        ("$30 Dual-Span Analog EDFA Taps (LPO, D=9)", [0, 1]),
        ("Full OSA-Free 3-Witness Suite (D=16)     ", [0, 1, 2]),
    ]:
        rem = 100.0 if not act else 100.0 * float(np.trace(fuse([z[:2] for z in Z_te], act)[1])) / tr_prior
        print(f"  {tier_lbl}: {rem:6.2f}% remaining variance ({100.0/rem:5.2f}x precision gain)")

    # 3. Eq. (7) Linear Readout onto $40,000 Grating OSA / Pre-Flap Margin -> Unseen Future 4.06h
    y_mu = y_all[tr].mean(0)
    y_tr = y_all[tr] - y_mu
    y_te = y_all[te] - y_mu

    s_tr_3, L3_inv, reg_tr, conf_tr, _ = fuse(Z_tr, [0, 1, 2])
    A_y = cov(y_tr, s_tr_3) @ np.linalg.inv(cov(s_tr_3, s_tr_3) + 1e-5 * np.eye(K))

    s_te_3, _, reg_te, conf_te, _ = fuse(Z_te, [0, 1, 2])
    s_te_edfa, _, _, _, _ = fuse(Z_te, [0, 1])
    s_te_up, _, _, _, _ = fuse(Z_te, [0])

    X_tr_c, X_te_c = np.hstack(Z_tr), np.hstack(Z_te)
    w_ols = np.linalg.pinv(X_tr_c) @ y_tr
    _, _, Vt_pca = np.linalg.svd(X_tr_c, full_matrices=False)
    w_pca = np.linalg.pinv(X_tr_c @ Vt_pca[:K].T) @ y_tr
    X_te_0fill_dsp = np.hstack([np.zeros_like(Z_te[0]), np.zeros_like(Z_te[1]), Z_te[2]])
    X_te_0fill_dn = np.hstack([np.zeros_like(Z_te[0]), Z_te[1], np.zeros_like(Z_te[2])])

    print(f"\n--- Zero-Shot Unseen Future 4.06h Optical Accuracy (Steady Normal, Real Failure==1 & All 2,921 Epochs) ---")
    print(f"  Targets: {t_names}")
    for nm, pred in [
        ("Baseline 1: 3-Witness Unsupervised PCA   ", (X_te_c @ Vt_pca[:K].T) @ w_pca),
        ("Baseline 2: 16-Channel Concatenated OLS  ", X_te_c @ w_ols),
        ("Baseline 3a: 2-Unplugged OLS (DSP 0-fill)", X_te_0fill_dsp @ w_ols),
        ("Baseline 3b: 2-Unplugged OLS (Dn 0-fill) ", X_te_0fill_dn @ w_ols),
        ("Disclosed Tier A: Full 3-Witness Suite   ", s_te_3 @ A_y.T),
        ("Disclosed Tier B: $30 Dual EDFA Taps LPO ", s_te_edfa @ A_y.T),
        ("Disclosed Tier C: $15 Solo Upstream Tap  ", s_te_up @ A_y.T),
    ]:
        msc = [float(np.mean(np.abs(y_te[sc_te, j] - pred[sc_te, j]))) for j in range(4)]
        mf = [float(np.mean(np.abs(y_te[f_te, j] - pred[f_te, j]))) for j in range(4)]
        ma = [float(np.mean(np.abs(y_te[:, j] - pred[:, j]))) for j in range(4)]
        print(
            f"  {nm}: Steady=[{msc[0]:.3f}, {msc[1]:.3f}, {msc[2]:.3f}, {msc[3]:.3f}] (avg={np.mean(msc):.3f} dB) | "
            f"RealFail1=[{mf[0]:.2f}, {mf[1]:.2f}, {mf[2]:.2f}, {mf[3]:.2f}] (avg={np.mean(mf):.3f} dB) | All2921={np.mean(ma):.3f} dB"
        )

    # Virtual Coherent Receiver Synthesis from $15-$30 Analog InGaAs Photodiode Taps Alone (Claim 3b)
    dsp_true_te = views_raw[2][1][te]
    dsp_virt_edfa = mus[2] + (s_te_edfa @ A_tilde[2].T) * sds[2]
    dsp_virt_solo = mus[2] + (s_te_up @ A_tilde[2].T) * sds[2]
    print(
        f"\n--- Virtual Coherent DSP Synthesis from Analog Photodiode Taps Alone (0 OSA, 0 Coherent DSP) ---\n"
        f"  $30 Dual EDFA Taps -> Virtual RX Q-Factor MAE = {np.mean(np.abs(dsp_true_te[c_te, 1] - dsp_virt_edfa[c_te, 1])):.4f} dB, "
        f"log10(BER) MAE = {np.mean(np.abs(dsp_true_te[c_te, 0] - dsp_virt_edfa[c_te, 0])):.4f} dec\n"
        f"  $15 Solo Upstream  -> Virtual RX Q-Factor MAE = {np.mean(np.abs(dsp_true_te[c_te, 1] - dsp_virt_solo[c_te, 1])):.4f} dB, "
        f"log10(BER) MAE = {np.mean(np.abs(dsp_true_te[c_te, 0] - dsp_virt_solo[c_te, 0])):.4f} dec"
    )

    # 4. Two-Axis Eq. (5) Pre-Flap Optical Guard: Real Failure==1 Soft-Failures vs 10-Sigma Sensor Glitches
    tau_reg = float(np.percentile(reg_tr, 99.0))
    tau_conf = float(np.percentile(conf_tr, 99.0))
    tot_tr = reg_tr + conf_tr
    tau_tot = float(np.percentile(tot_tr, 99.0))
    tot_te = reg_te + conf_te

    in_ep, eps = False, []
    for i, fv in enumerate(F_v[te]):
        if fv == 1 and not in_ep:
            s0 = i
            in_ep = True
        elif fv == 0 and in_ep:
            eps.append((s0, i - 1))
            in_ep = False
    if in_ep:
        eps.append((s0, len(F_v[te]) - 1))
    ep_caught = sum(bool(np.any(reg_te[s0 : s1 + 1] > tau_reg)) for s0, s1 in eps)
    ep_onset = sum(bool(reg_te[s0] > tau_reg or conf_te[s0] > tau_conf) for s0, s1 in eps)

    print(f"\n--- Axis 1: Real Experimental Optical Soft-Failures (Failure=='1': {len(eps)} events, {f_te.sum()} epochs) ---")
    print(
        f"  On-Subspace Regime AUROC: vs steady normal ({sc_te.sum()} ep) = {auroc(f_te[sc_te | f_te].astype(int), reg_te[sc_te | f_te]):.4f} | "
        f"vs all F==0 ({c_te.sum()} ep incl. 25s post-step ringdown) = {auroc(f_te.astype(int), tot_te):.4f}"
    )
    print(
        f"  Soft-Failure Episodes Caught: {ep_caught}/{len(eps)} ({ep_caught/len(eps):.1%}); "
        f"Instantaneous t=0 Onset Catch (pre-BER crash): {ep_onset}/{len(eps)} ({ep_onset/len(eps):.1%}); "
        f"Epoch Catch: {np.mean(reg_te[f_te] > tau_reg):.2%}; Steady Clean False-Flap: {np.mean(reg_te[sc_te] > tau_reg):.2%}"
    )

    # Axis 2: 10-Sigma Photodiode TIA / Coherent Counter Glitches on Unseen Steady Normal Spans
    S_tot_inv = np.linalg.inv(cov(X_tr_c, X_tr_c))
    tau_maha = float(np.percentile(np.einsum("ni,ij,nj->n", X_tr_c, S_tot_inv, X_tr_c), 99.0))
    pca_tr = X_tr_c @ Vt_pca[:K].T
    pca_cov_inv = np.linalg.inv(cov(pca_tr, pca_tr))
    tau_pca = float(np.percentile(np.einsum("ni,ij,nj->n", pca_tr, pca_cov_inv, pca_tr), 99.0))

    rng = np.random.default_rng(0)
    Z_sc = [z[sc_te].copy() for z in Z_te]
    y_sc = y_te[sc_te]
    n_sc = len(y_sc)
    g_mask = rng.random(n_sc) < 0.30

    print(f"\n--- Axis 2: 10-Sigma Monitor Hardware Glitches on Healthy Spans ({n_sc} epochs, {int(g_mask.sum())} glitched) ---")
    aucs_all, ids_all, fas_all = [], [], []
    for mf, (mname, _) in enumerate(views_raw):
        Zg = [z.copy() for z in Z_sc]
        Zg[mf][g_mask] += rng.normal(0.0, 10.0, size=(int(g_mask.sum()), Zg[mf].shape[1]))
        sg, _, reg_g, conf_g, _ = fuse(Zg, [0, 1, 2])
        drop_g = {m: fuse(Zg, [j for j in range(3) if j != m]) for m in range(3)}
        wm = np.argmin(np.column_stack([drop_g[m][3] for m in range(3)]), axis=1)
        s_guard = np.array([drop_g[int(wm[i])][0][i] if conf_g[i] > tau_conf else sg[i] for i in range(n_sc)])
        reg_guard = np.array([drop_g[int(wm[i])][2][i] if conf_g[i] > tau_conf else reg_g[i] for i in range(n_sc)])

        Xg = np.hstack(Zg)
        fa_maha = float(np.mean(np.einsum("ni,ij,nj->n", Xg[g_mask], S_tot_inv, Xg[g_mask]) > tau_maha))
        pf = Xg[g_mask] @ Vt_pca[:K].T
        fa_pca = float(np.mean(np.einsum("ni,ij,nj->n", pf, pca_cov_inv, pf) > tau_pca))
        fa_ours = float(np.mean(reg_guard[g_mask] > tau_reg))
        auc_m = auroc(g_mask.astype(int), conf_g)
        id_m = float(np.mean(wm[g_mask] == mf))
        aucs_all.append(auc_m)
        ids_all.append(id_m)
        fas_all.append(fa_ours)

        ols_all = float(np.mean(np.abs(y_sc[g_mask] - Xg[g_mask] @ w_ols)))
        pca_all = float(np.mean(np.abs(y_sc[g_mask] - pf @ w_pca)))
        ours_all = float(np.mean(np.abs(y_sc[g_mask] - s_guard[g_mask] @ A_y.T)))
        ols_osnr = float(np.mean(np.abs(y_sc[g_mask, 0] - (Xg[g_mask] @ w_ols)[:, 0])))
        pca_osnr = float(np.mean(np.abs(y_sc[g_mask, 0] - (pf @ w_pca)[:, 0])))
        ours_osnr = float(np.mean(np.abs(y_sc[g_mask, 0] - (s_guard[g_mask] @ A_y.T)[:, 0])))
        print(
            f"  10s {mname:15s}: clean_med={np.median(conf_g[~g_mask]):.2f}, glitch_med={np.median(conf_g[g_mask]):.1f} (tau={tau_conf:.2f}) | "
            f"AUROC={auc_m:.4f}, ExactID={id_m:.2%} | FalseFlap: Maha={fa_maha:.1%}, PCA={fa_pca:.1%}, Ours={fa_ours:.2%} | "
            f"OSNR MAE: OLS={ols_osnr:.2f}, PCA={pca_osnr:.2f}, Ours={ours_osnr:.3f} dB (4-Targ MAE: OLS={ols_all:.2f}, PCA={pca_all:.3f}, Ours={ours_all:.3f} dB)"
        )
    print(
        f"  3-Node Glitch Summary: mean AUROC = {np.mean(aucs_all):.4f}, "
        f"mean Exact Node ID = {np.mean(ids_all):.2%}, mean False Link-Flap = {np.mean(fas_all):.2%}"
    )

    # 5. Unlabeled Plane A Epoch Convergence (N = 45 -> 2,846 epochs) & Transceiver MCU Filter Parity
    rng_n = np.random.default_rng(42)
    tr_idx = np.where(tr)[0]
    N_grid = [45, 100, 250, 600, 1400, len(tr_idx)]
    conv_clean, conv_all = [], []
    for N_sub in N_grid:
        n_rep = 1 if N_sub == len(tr_idx) else 25
        vc, va = [], []
        for _ in range(n_rep):
            sub = tr_idx if N_sub == len(tr_idx) else rng_n.choice(tr_idx, size=N_sub, replace=False)
            m_s = [X[sub].mean(0) for _, X in views_raw]
            s_s = [np.maximum(X[sub].std(0), 1e-6) for _, X in views_raw]
            Ztr_s = [(X[sub] - mu) / sd for (_, X), mu, sd in zip(views_raw, m_s, s_s)]
            Zte_s = [(X[te] - mu) / sd for (_, X), mu, sd in zip(views_raw, m_s, s_s)]
            ytr_s = y_all[sub] - y_all[sub].mean(0)
            yte_s = y_all[te] - y_all[sub].mean(0)
            _, _, _, _, _, fuse_s = fit_minimal_core_optical(Ztr_s, K=K)
            str_s = fuse_s(Ztr_s, [0, 1, 2])[0]
            ste_s = fuse_s(Zte_s, [0, 1, 2])[0]
            Ay_s = cov(ytr_s, str_s) @ np.linalg.inv(cov(str_s, str_s) + 1e-5 * np.eye(K))
            pred_s = ste_s @ Ay_s.T
            vc.append(float(np.mean(np.abs(yte_s[c_te] - pred_s[c_te]))))
            va.append(float(np.mean(np.abs(yte_s - pred_s))))
        conv_clean.append(round(float(np.mean(vc)), 4))
        conv_all.append(round(float(np.mean(va)), 4))
    print(f"\n--- Plane A Calibration Convergence (N={N_grid} 5s epochs) ---")
    print(f"  Unseen Clean 4-Target MAE (dB): {conv_clean}")
    print(f"  Unseen All-2921 4-Target MAE  : {conv_all}")

    # Static compiled filter for Solo $15 Upstream_EDFA Tap (D_1=5 -> K=5 -> D_y=4):
    # Stores mu_0(5) + inv_sd_0(5) + W_solo_y(4x5=20) + y_mu(4) + post_std(4) = 38 float32s = 152 bytes
    # (or full latent + readout + virtual Q/lBER: mu_0(5)+inv_sd(5)+W_s(25)+A_y(20)+A_dsp(10)+mu_out(6)+std(5) = 76 float32s = 304 bytes!)
    Psi0_inv = np.linalg.inv(Psi_hat[0])
    W_solo_s = np.linalg.inv(Sigma_s_inv + A_tilde[0].T @ Psi0_inv @ A_tilde[0]) @ A_tilde[0].T @ Psi0_inv
    W_solo_y = A_y @ W_solo_s  # (4, 5)
    raw_up_te = views_raw[0][1][te]
    pred_up_full = y_mu + s_te_up @ A_y.T
    t0 = time.perf_counter()
    for _ in range(1000):
        pred_up_fast = y_mu + ((raw_up_te - mus[0]) / sds[0]) @ W_solo_y.T
    us_per_ep = (time.perf_counter() - t0) * 1e6 / (1000 * len(raw_up_te))
    max_diff = float(np.max(np.abs(pred_up_full - pred_up_fast)))
    print(
        f"  Edge Optical Module MCU ($15 Solo Tap + Virtual OSA/DSP): 76 float32 params = 304 bytes "
        f"(152 B collapsed OSA-only), 20 collapsed MACs (55 full MACs), max|diff| = {max_diff:.2e}, host = {us_per_ep:.3f} us/epoch"
    )


if __name__ == "__main__":
    main()
