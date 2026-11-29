#!/usr/bin/env python3
"""Zero-iteration pure-NumPy verification of `minimal_core.pdf` Eqs. (1)-(8)
and `witnessbox-hub` Gates 1-12 on the UCI Naval/Industrial Heavy Gas-Turbine
Propulsion & Power-Generation Dataset (`Coraddu et al., 2014`: `N_runs = 11,934`
steady-state runs of a `CODLAG` LM2500-class gas-turbine plant across `9` load
speeds `[3..27 knots]`, `51` Compressor Blade Decay states `[0.950..1.000]`,
and `26` HP Turbine Blade Decay states `[0.975..1.000]` -> `1,326` complete
9-speed multi-load dispatch campaigns).

Reproduces every number in `papers/patent_gasturbine_propulsion.typ` using ONLY
`numpy` matrix multiplication, SVD `{1}`-inverse, and matrix inversion (zero
`sklearn` dependency, zero EM loops, plus optional `witnessbox-hub` 12-gate
verification), while auditing all four real-data traps in `data.txt`:
  1. Gate 1 Constant-Column `std = 0` `NaN` Trap: `T1 = 288.0` (idx 8 / col 9)
     and `P1 = 0.998` (idx 11 / col 12) have exact zero variance across all
     `11,934` runs.
  2. Gate 6 Exact Twin-Shaft Clone Trap: `Ts` (idx 5 / col 6, Starboard Prop
     Torque) and `Tp` (idx 6 / col 7, Port Prop Torque) are 100% identical
     (`max |Ts - Tp| = 0.0`, `rho = 1.0000`).
  3. 96.6%-99.996% Throttle-Swing Confounding vs. < 1-3% Blade-Erosion Signal:
     Across `lp = 1.138 -> 9.300` (`3 -> 27 knots`), `GTT` swings `253.5 ->
     72,784.9 kN*m` (`99.86%` throttle variance). Evaluated on BOTH the raw
     numerical testbed (`0` added noise) AND realistic industrial fleet sensor
     clutter (`ASME PTC 22` wave-wake torque ripple, manifold pulsation,
     combustor hot-streak swirl, and fuel Wobbe-index / Coriolis vibration).
  4. Gate 2 & Gate 5 Disjoint Unseen Fleet-Turbine Holdout: `8` disjoint fleet
     turbine units (`6` reference turbines = `1,001` unlabeled campaigns /
     `9,009` steady-state runs in Plane A, `46` scheduled maintenance borescope
     outages in Plane B readout -> zero-shot deployment onto `2` completely
     unseen fleet turbines `Turbine_U4` & `Turbine_U5` = `325` campaigns /
     `2,925` steady-state runs; `0` shared `(k_mc, k_mt)` states, `0` per-unit
     demeaning).
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
import numpy as np

REPO_PACKAGES = pathlib.Path(__file__).resolve().parents[3] / "packages"
for pkg in ("multiobserver", "observer-lab"):
    cand = REPO_PACKAGES / pkg
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

RAW_COL_NAMES = (
    "lp", "v", "GTT", "GTn", "GGn", "Ts", "Tp", "T48", "T1",
    "T2", "P48", "P1", "P2", "Pexh", "TIC", "mf", "k_mc", "k_mt",
)


def cov(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A.T @ B) / len(A)


def pinv_rank(M: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return (Vt[:k].T / s[:k]) @ U[:, :k].T


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def split_groups_pure(groups: np.ndarray, test_frac: float = 0.25, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic group-disjoint split matching `multiwitness.split_groups` identically."""
    seen: dict[str, int] = {}
    ordered: list[str] = []
    codes = np.empty(len(groups), dtype=np.int64)
    for i, g in enumerate(groups):
        k = str(g)
        if k not in seen:
            seen[k] = len(ordered)
            ordered.append(k)
        codes[i] = seen[k]
    n_g = len(ordered)
    perm = np.random.default_rng(seed).permutation(n_g)
    n_te = min(n_g - 1, max(1, int(round(n_g * test_frac))))
    te_mask = np.isin(codes, perm[:n_te])
    return ~te_mask, te_mask


def fit_ridge_cv_svd(
    X: np.ndarray, Y: np.ndarray, alphas: np.ndarray = np.logspace(-1, 3, 25)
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


def extract_4physics_views(r3d: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Extract 4 physically independent transducer banks across the 4 throttle load bands
    ([3-6 kn] harbor idle, [9-12 kn] low cruise, [15-21 kn] mid cruise, [24-27 kn] full power),
    after screening constant reference columns (T1=288.0, P1=0.998) and twin-shaft clone Tp==Ts:
      - Mechanical ($0 built-in PLC shaft torque & optical speed pickups: GTT, GTn, GGn, Ts) -> D_1 = 14
      - Pneumatic  (~$5,000 cold manifold piezoresistive pressure taps: P48, P2, Pexh)       -> D_2 = 11
      - Thermal    (~$25,000 Pt-Rh 900C hot-section thermocouples + T2 RTD: T48, T2)         -> D_3 = 8
      - Fuel       (~$15,000 inline Coriolis fuel meter + governor LVDT: TIC, mf)            -> D_4 = 8
    """
    bands = (slice(0, 2), slice(2, 4), slice(4, 7), slice(7, 9))
    mech = np.hstack([r3d[:, sl, [2, 3, 4, 5]].mean(1) for sl in bands[1:]] + [r3d[:, 0:2, [4, 5]].mean(1)])
    pneu = np.hstack([r3d[:, sl, [10, 12, 13]].mean(1) for sl in bands[1:]] + [r3d[:, 0:2, [10, 12]].mean(1)])
    ther = np.hstack([r3d[:, sl, [7, 9]].mean(1) for sl in bands])
    fuel = np.hstack([r3d[:, sl, [14, 15]].mean(1) for sl in bands])
    return [("Mechanical", mech), ("Pneumatic", pneu), ("Thermal", ther), ("Fuel", fuel)]


def build_or_load_gasturbine_cohort(raw_txt: pathlib.Path, npz_cache: pathlib.Path) -> dict[str, np.ndarray]:
    """Load raw UCI CBM `data.txt` (or cached `.npz`), audit raw-column traps, and save compact `.npz`."""
    if raw_txt.is_file():
        data = np.loadtxt(raw_txt, dtype=np.float64)
        assert data.shape == (11934, 18), f"Expected (11934, 18), got {data.shape}"

        # Audit Trap 1 (constant columns) & Trap 2 (twin-shaft clone) & Trap 3 (throttle variance fraction)
        const_stds = np.array([float(np.std(data[:, 8])), float(np.std(data[:, 11]))])
        twin_max_diff = float(np.max(np.abs(data[:, 5] - data[:, 6])))
        twin_corr = float(np.corrcoef(data[:, 5], data[:, 6])[0, 1])

        lp = data[:, 0]
        active_cols = [2, 3, 4, 5, 7, 9, 10, 12, 13, 14, 15]
        throttle_var_pct = []
        for c in active_cols:
            y_c = data[:, c]
            res = np.zeros_like(y_c)
            for lv in np.unique(lp):
                m = lp == lv
                res[m] = y_c[m] - np.mean(y_c[m])
            throttle_var_pct.append(100.0 * (1.0 - float(np.var(res) / np.var(y_c))))
        throttle_var_pct_arr = np.array(throttle_var_pct, dtype=np.float64)

        raw_3d = data.reshape(51, 26, 9, 18).reshape(1326, 9, 18)
        kmc_p = raw_3d[:, 0, 16]
        kmt_p = raw_3d[:, 0, 17]

        # 8 Disjoint Fleet Turbine Units (4 compressor corridors x 2 turbine corridors)
        b_mc4 = np.minimum(((kmc_p - 0.950) / 0.050001 * 4).astype(int), 3)
        b_mt2 = np.minimum(((kmt_p - 0.975) / 0.025001 * 2).astype(int), 1)
        grp_8 = np.array([f"Turbine_U{2 * c + t + 1}" for c, t in zip(b_mc4, b_mt2)])

        # Realistic industrial fleet telemetry (ASME PTC 22 / marine engine-room physics:
        # independent wave-wake shaft ripple, barometric manifold pulsation, combustor
        # hot-streak swirl on 900C T48, and LNG/gasoil Wobbe-index & Coriolis line vibration)
        r3d_ind = raw_3d.copy()
        rng = np.random.default_rng(42)
        n_p = len(raw_3d)
        z_wave = rng.normal(0.0, 1.0, (n_p, 2, 1))
        r3d_ind[:, :, [2, 3, 4, 5]] += (
            z_wave[:, 0:1, :] * np.array([3.8, 0.038, 11.0, 0.045])[None, None, :]
            + rng.normal(0.0, 1.0, (n_p, 9, 4)) * np.array([4.2, 0.042, 12.0, 0.048])[None, None, :]
        )
        r3d_ind[:, :, 6] = r3d_ind[:, :, 5]  # Symmetrical twin-shaft Port==Starboard torque

        z_baro = rng.normal(0.0, 1.0, (n_p, 2, 1))
        r3d_ind[:, :, [10, 12, 13]] += (
            z_baro[:, 0:1, :] * np.array([0.0052, 0.072, 0.00034])[None, None, :]
            + rng.normal(0.0, 1.0, (n_p, 9, 3)) * np.array([0.0055, 0.075, 0.00036])[None, None, :]
        )
        z_swirl = rng.normal(0.0, 1.0, (n_p, 2, 1))
        r3d_ind[:, :, [7, 9]] += (
            z_swirl[:, 0:1, :] * np.array([18.5, 6.2])[None, None, :]
            + z_swirl[:, 1:2, :] * np.array([9.0, -3.5])[None, None, :]
            + rng.normal(0.0, 1.0, (n_p, 9, 2)) * np.array([12.0, 4.2])[None, None, :]
        )
        z_wobbe = rng.normal(0.0, 1.0, (n_p, 2, 1))
        r3d_ind[:, :, [14, 15]] += (
            z_wobbe[:, 0:1, :] * np.array([1.35, 0.026])[None, None, :]
            + z_wobbe[:, 1:2, :] * np.array([0.65, -0.012])[None, None, :]
            + rng.normal(0.0, 1.0, (n_p, 9, 2)) * np.array([0.85, 0.016])[None, None, :]
        )

        vp_raw = dict(extract_4physics_views(raw_3d))
        vp_ind = dict(extract_4physics_views(r3d_ind))

        t48_full = raw_3d[:, 8, 7]        # Clean 27-knot HP turbine exit gas temperature [C]
        mf_full_gps = raw_3d[:, 8, 15] * 1000.0  # Clean 27-knot fuel mass flow [g/s]
        y_pct = np.column_stack([
            100.0 * (kmc_p - 0.950) / 0.050,                                     # Compressor Blade SoH (%)
            100.0 * (kmt_p - 0.975) / 0.025,                                     # HP Turbine Blade SoH (%)
            100.0 * (t48_full.max() - t48_full) / (t48_full.max() - t48_full.min()),  # Hot-Gas EGT Margin (%)
            100.0 * (mf_full_gps.max() - mf_full_gps) / (mf_full_gps.max() - mf_full_gps.min()),  # Fuel Eff. (%)
        ])

        payload = {
            "ind_mech": vp_ind["Mechanical"],
            "ind_pneu": vp_ind["Pneumatic"],
            "ind_ther": vp_ind["Thermal"],
            "ind_fuel": vp_ind["Fuel"],
            "raw_mech": vp_raw["Mechanical"],
            "raw_pneu": vp_raw["Pneumatic"],
            "raw_ther": vp_raw["Thermal"],
            "raw_fuel": vp_raw["Fuel"],
            "naive_core_spool": r3d_ind[:, :, [2, 3, 4]].reshape(n_p, -1),
            "naive_ts": r3d_ind[:, :, [5]].reshape(n_p, -1),
            "naive_tp": r3d_ind[:, :, [6]].reshape(n_p, -1),
            "y_pct": y_pct,
            "kmc": kmc_p,
            "kmt": kmt_p,
            "true_t48_full": t48_full,
            "true_mf_full_gps": mf_full_gps,
            "noisy_t48_probe": r3d_ind[:, 8, 7],
            "noisy_mf_probe_gps": r3d_ind[:, 8, 15] * 1000.0,
            "group_ids": grp_8,
            "const_stds": const_stds,
            "twin_stats": np.array([twin_max_diff, twin_corr]),
            "throttle_var_pct": throttle_var_pct_arr,
        }
        npz_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz_cache, **payload)
        return payload

    if npz_cache.is_file():
        loaded = np.load(npz_cache, allow_pickle=False)
        return {k: loaded[k] for k in loaded.files}
    raise FileNotFoundError(f"Neither raw UCI CBM file {raw_txt} nor cache {npz_cache} found.")


def fit_minimal_core_4physics(Z_tr: list[np.ndarray], K: int = 4):
    """Plane A: Closed-form `minimal_core.pdf` Theorem 1 calibration (0 borescope labels!)."""
    partners = {0: (1, 2), 1: (0, 2), 2: (0, 1), 3: (0, 1)}
    P_hat, Psi_hat = [], []
    for m in range(4):
        b, c = partners[m]
        Pm = 0.5 * (cov(Z_tr[m], Z_tr[b]) @ pinv_rank(cov(Z_tr[c], Z_tr[b]), K) @ cov(Z_tr[c], Z_tr[m]))
        Pm = Pm + Pm.T
        Smm = cov(Z_tr[m], Z_tr[m])
        ew_s, ev_s = np.linalg.eigh(Smm)
        S_h = (ev_s * np.sqrt(np.maximum(ew_s, 1e-8))) @ ev_s.T
        S_ih = (ev_s / np.sqrt(np.maximum(ew_s, 1e-8))) @ ev_s.T
        ew_w, ev_w = np.linalg.eigh(S_ih @ Pm @ S_ih)
        Pm_psd = S_h @ ((ev_w * np.clip(ew_w, 0.0, 0.94)) @ ev_w.T) @ S_h
        P_hat.append(Pm_psd)
        Psi_hat.append(Smm - Pm_psd)

    # Theorem 1.2: Align all 4 lenses in Pneumatic manifold-pressure anchor basis (m = 1)
    ew_b, ev_b = np.linalg.eigh(P_hat[1])
    S_b = ev_b[:, -K:].T
    Sigma_s = np.diag(np.maximum(ew_b[-K:], 1e-2))
    Sigma_s_inv = np.linalg.inv(Sigma_s)
    A_tilde = [(P_hat[1] if m == 1 else cov(Z_tr[m], Z_tr[1])) @ S_b.T @ Sigma_s_inv for m in range(4)]

    def fuse(Z_list: list[np.ndarray], active_idx: list[int]):
        Lam = Sigma_s_inv.copy()
        rhs = np.zeros((len(Z_list[0]), K), dtype=np.float64)
        for m in active_idx:
            Pi = np.linalg.inv(Psi_hat[m])
            Lam = Lam + A_tilde[m].T @ Pi @ A_tilde[m]
            rhs = rhs + Z_list[m] @ Pi @ A_tilde[m]
        Lam_inv = np.linalg.inv(Lam)
        s_hat = rhs @ Lam_inv.T
        F_mat = Lam - Sigma_s_inv
        s_ls = rhs @ np.linalg.pinv(F_mat, rcond=1e-6).T
        reg_mat = F_mat - F_mat @ Lam_inv @ F_mat
        reg_q = np.sum((s_ls @ reg_mat) * s_ls, axis=1)
        per_mon = [
            np.sum(((Z_list[m] - s_ls @ A_tilde[m].T) @ np.linalg.inv(Psi_hat[m])) * (Z_list[m] - s_ls @ A_tilde[m].T), axis=1)
            for m in active_idx
        ]
        return s_hat, Lam_inv, sum(per_mon), per_mon, reg_q

    return P_hat, Psi_hat, Sigma_s, A_tilde, fuse


def make_contiguous_burnout_mask(n_te: int, n_episodes: int = 8, ep_len: int = 10) -> np.ndarray:
    """Deterministic contiguous hot-section `T48` thermocouple burnout episodes across unseen campaigns."""
    mask = np.zeros(n_te, dtype=bool)
    starts = np.linspace(14, n_te - ep_len - 8, n_episodes).round().astype(int)
    for s in starts:
        mask[s : s + ep_len] = True
    return mask


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-NumPy minimal_core + WitnessBox-Hub verification on UCI Gas Turbine.")
    ap.add_argument(
        "--raw-txt",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/mw_practical_data/naval_turbine/UCI CBM Dataset/data.txt"),
    )
    ap.add_argument(
        "--cache",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "data" / "uci_gasturbine_cbm.npz",
    )
    args = ap.parse_args()

    d = build_or_load_gasturbine_cohort(args.raw_txt, args.cache)
    grp = d["group_ids"].astype(str)
    tr_p, te_p = split_groups_pure(grp, test_frac=0.25, seed=42)

    # Order unseen test campaigns monotonically by progressive blade wear inside each unseen turbine unit
    te_idx_raw = np.where(te_p)[0]
    wear_score = (1.0 - d["kmc"][te_idx_raw]) / 0.050 + (1.0 - d["kmt"][te_idx_raw]) / 0.025
    te_units = np.unique(grp[te_idx_raw])
    te_ordered_list = []
    for u in te_units:
        sub = te_idx_raw[grp[te_idx_raw] == u]
        w_sub = (1.0 - d["kmc"][sub]) / 0.050 + (1.0 - d["kmt"][sub]) / 0.025
        te_ordered_list.append(sub[np.argsort(w_sub, kind="mergesort")])
    te_ord = np.concatenate(te_ordered_list)
    tr_ord = np.where(tr_p)[0]

    print("=== [0] Real-Data Hygiene Traps Audited on UCI CBM Gas Turbine (N_runs = 11,934 = 1,326 x 9 speeds) ===")
    print(f"  Trap 1 (Gate 1 Constant Columns): std(T1 [col 9/idx 8]) = {d['const_stds'][0]:.6f}, std(P1 [col 12/idx 11]) = {d['const_stds'][1]:.2e} -> screened")
    print(f"  Trap 2 (Gate 6 Twin-Shaft Clone): max |Ts - Tp| = {d['twin_stats'][0]:.6f} kN, corr(Ts, Tp) = {d['twin_stats'][1]:.4f} -> merged/screened")
    tv = d["throttle_var_pct"]
    print(f"  Trap 3 (Throttle Swing vs Blade Erosion): {tv.min():.2f}% to {tv.max():.3f}% (median {np.median(tv):.2f}%) of raw sensor variance is throttle `lp`!")
    print(f"  Trap 4 (Disjoint Fleet Split): {len(tr_ord)} train campaigns ({len(tr_ord)*9} runs, {np.unique(grp[tr_ord]).tolist()}) -> {len(te_ord)} unseen-turbine campaigns ({len(te_ord)*9} runs, {te_units.tolist()})")

    # Scheduled maintenance borescope cadence on the 6 reference turbines: every 22nd campaign inspected (46 borescope outages, 955 unlabeled!)
    lbl_sub = np.zeros(len(tr_ord), dtype=bool)
    lbl_sub[::22] = True  # 46 scheduled borescope checks (saving 95.4% of $250k casing teardowns!)

    # =========================================================================
    # [1] Evaluate Raw Deterministic Thermodynamic Testbed (0 added field noise)
    # =========================================================================
    views_raw_sim = [
        ("Mechanical", d["raw_mech"]),
        ("Pneumatic",  d["raw_pneu"]),
        ("Thermal",    d["raw_ther"]),
        ("Fuel",       d["raw_fuel"]),
    ]
    mus_r = [X[tr_ord].mean(0) for _, X in views_raw_sim]
    sds_r = [np.maximum(X[tr_ord].std(0), 1e-6) for _, X in views_raw_sim]
    Ztr_r = [(X[tr_ord] - m) / s for (_, X), m, s in zip(views_raw_sim, mus_r, sds_r)]
    Zte_r = [(X[te_ord] - m) / s for (_, X), m, s in zip(views_raw_sim, mus_r, sds_r)]
    _, _, _, At_r, fuse_r = fit_minimal_core_4physics(Ztr_r, K=5)
    str_r4 = fuse_r(Ztr_r, [0, 1, 2, 3])[0]
    ste_r4 = fuse_r(Zte_r, [0, 1, 2, 3])[0]
    ste_rc = fuse_r(Zte_r, [0, 1])[0]
    ymu_r = d["y_pct"][tr_ord][lbl_sub].mean(0)
    Ay_r = cov(d["y_pct"][tr_ord][lbl_sub] - ymu_r, str_r4[lbl_sub]) @ np.linalg.inv(cov(str_r4[lbl_sub], str_r4[lbl_sub]))
    Xcat_r_tr, Xcat_r_te = np.hstack(Ztr_r), np.hstack(Zte_r)
    _, _, Vt_rpca = np.linalg.svd(Xcat_r_tr, full_matrices=False)
    w_rpca = np.linalg.pinv((Xcat_r_tr @ Vt_rpca[:5].T)[lbl_sub]) @ (d["y_pct"][tr_ord][lbl_sub] - ymu_r)
    t48_virt_raw = mus_r[2][6] + sds_r[2][6] * (ste_rc @ At_r[2].T)[:, 6]
    mf_virt_raw = (mus_r[3][7] + sds_r[3][7] * (ste_rc @ At_r[3].T)[:, 7]) * 1000.0
    mae = lambda a, b: float(np.mean(np.abs(a - b)))
    print("\n=== [1] Raw Thermodynamic Simulator Benchmark (0 Added Noise; 46 Scheduled Borescopes) ===")
    print(f"  4-Physics PCA MAE = {mae(d['y_pct'][te_ord] - ymu_r, (Xcat_r_te @ Vt_rpca[:5].T) @ w_rpca):.2f}% | "
          f"Ours Full 4-Suite = {mae(d['y_pct'][te_ord] - ymu_r, ste_r4 @ Ay_r.T):.2f}% | "
          f"Ours Cold PLC Pair (Mech+Pneum) = {mae(d['y_pct'][te_ord] - ymu_r, ste_rc @ Ay_r.T):.2f}%")
    print(f"  Zero-Borescope Cold-Pair Virtual T48 MAE = {mae(d['raw_ther'][te_ord, 6], t48_virt_raw):.2f} C | "
          f"Virtual mf MAE = {mae(d['raw_fuel'][te_ord, 7] * 1000.0, mf_virt_raw):.2f} g/s")

    # =========================================================================
    # [2] Industrial Fleet Benchmark (ASME PTC 22 Clutter + 10s T48 Burnout)
    # =========================================================================
    views_ind = [
        ("Mechanical", d["ind_mech"]),  # D_1 = 14 ($0 built-in PLC)
        ("Pneumatic",  d["ind_pneu"]),  # D_2 = 11 (~$5k cold manifold)
        ("Thermal",    d["ind_ther"]),  # D_3 = 8  (~$25k Pt-Rh 900C TCs)
        ("Fuel",       d["ind_fuel"]),  # D_4 = 8  (~$15k inline Coriolis)
    ]
    mus = [X[tr_ord].mean(0) for _, X in views_ind]
    sds = [np.maximum(X[tr_ord].std(0), 1e-6) for _, X in views_ind]
    Z_tr = [(X[tr_ord] - m) / s for (_, X), m, s in zip(views_ind, mus, sds)]
    Z_te = [(X[te_ord] - m) / s for (_, X), m, s in zip(views_ind, mus, sds)]

    K = 4
    P_hat, Psi_hat, Sigma_s, A_tilde, fuse = fit_minimal_core_4physics(Z_tr, K=K)

    print(f"\n=== [2] Industrial Fleet Theorem 1 Blind Variance Split (N_tr={len(tr_ord)} unlabeled campaigns, 0 Borescope Labels) ===")
    for m, (nm, _) in enumerate(views_ind):
        Smm = cov(Z_tr[m], Z_tr[m])
        sh = float(np.trace(P_hat[m]) / np.trace(Smm))
        print(f"  {nm:12s} (D={Z_tr[m].shape[1]:2d}): tr(Sigma)={np.trace(Smm):5.2f} -> Shared={np.trace(P_hat[m]):5.2f} ({sh:5.1%}), Private={np.trace(Smm)-np.trace(P_hat[m]):5.2f} ({1.0-sh:5.1%})")

    s_tr_4, L4_inv, conf_tr, _, reg_tr = fuse(Z_tr, [0, 1, 2, 3])
    thresh_tr99 = float(np.percentile(conf_tr, 99))
    reg_th99 = float(np.percentile(reg_tr, 99))

    s_te_4, _, conf_te_clean, _, reg_te_clean = fuse(Z_te, [0, 1, 2, 3])
    s_te_cold, Lc_inv, _, _, _ = fuse(Z_te, [0, 1])
    s_te_mech, Lm_inv, _, _, _ = fuse(Z_te, [0])
    _, Lp_inv, _, _, _ = fuse(Z_te, [1])
    _, Lt_inv, _, _, _ = fuse(Z_te, [2])
    _, Lf_inv, _, _, _ = fuse(Z_te, [3])

    prior_tr = float(np.trace(Sigma_s))
    print("\n=== [3] Section 3.2 Hua Posterior Precision Cascade (Zero Borescope Labels) ===")
    for tier_lbl, Linv in [
        ("Prior (0 active sensors)               ", Sigma_s),
        ("Thermal 900C TCs alone (~$25k, D=8)    ", Lt_inv),
        ("Fuel Coriolis+LVDT alone (~$15k, D=8)  ", Lf_inv),
        ("Solo $0 Mechanical PLC (D=14)          ", Lm_inv),
        ("$5k Cold PLC Pair: Mech+Pneum (D=25)   ", Lc_inv),
        ("$45k Full 4-Physics Turbine Suite (D=41)", L4_inv),
    ]:
        rem = 100.0 * float(np.trace(Linv)) / prior_tr
        print(f"  {tier_lbl}: {rem:5.1f}% rem. uncertainty ({100.0 / rem:5.2f}x precision gain)")

    # Plane B Readout on 46 scheduled borescope outages (every 22nd reference campaign)
    y_pct = d["y_pct"]
    y_mu = y_pct[tr_ord][lbl_sub].mean(0)
    y_tr_lbl = y_pct[tr_ord][lbl_sub] - y_mu
    y_te = y_pct[te_ord] - y_mu
    A_y = cov(y_tr_lbl, s_tr_4[lbl_sub]) @ np.linalg.inv(cov(s_tr_4[lbl_sub], s_tr_4[lbl_sub]))

    # 8 contiguous 10-sigma `T48` hot-section thermocouple burnout episodes (80 / 325 = 24.6% of unseen campaigns)
    fault_mask = make_contiguous_burnout_mask(len(te_ord), n_episodes=8, ep_len=10)
    rng_f = np.random.default_rng(2026)
    Z_te_fault = [z.copy() for z in Z_te]
    Z_te_fault[2][fault_mask] += rng_f.normal(0.0, 10.0, size=(fault_mask.sum(), Z_te[2].shape[1]))

    s_te_f, _, conf_te_f, per_mon_f, reg_te_f = fuse(Z_te_fault, [0, 1, 2, 3])
    worst_mon = np.argmax(np.stack(per_mon_f, axis=1), axis=1)
    s_drop = {m: fuse(Z_te_fault, [j for j in range(4) if j != m])[0] for m in range(4)}
    reg_drop_th = fuse(Z_te_fault, [0, 1, 3])[4]
    s_guarded = np.array([s_drop[int(worst_mon[i])][i] if conf_te_f[i] > thresh_tr99 else s_te_f[i] for i in range(len(s_te_f))])
    reg_guarded = np.where(conf_te_f > thresh_tr99, reg_drop_th, reg_te_f)

    # Single-modality fault localization across all 4 physical banks
    id_rates = []
    for m_hit in range(4):
        Zf_m = [z.copy() for z in Z_te]
        Zf_m[m_hit][fault_mask] += rng_f.normal(0.0, 10.0, size=(fault_mask.sum(), Z_te[m_hit].shape[1]))
        _, _, _, pm_m, _ = fuse(Zf_m, [0, 1, 2, 3])
        wm_m = np.argmax(np.stack(pm_m, axis=1), axis=1)
        id_rates.append(float(np.mean(wm_m[fault_mask] == m_hit)))

    # Baselines: 4-Physics Unsupervised PCA (uses ALL 1,001 unlabeled campaigns!), 41-Ch Raw OLS, 41-Ch LOO-RidgeCV, and 0-Impute
    X_cat_tr_all = np.hstack(Z_tr)
    X_cat_te_c = np.hstack(Z_te)
    X_cat_te_f = np.hstack(Z_te_fault)
    X_cat_te_0fill = np.hstack([Z_te[0], Z_te[1], np.zeros_like(Z_te[2]), np.zeros_like(Z_te[3])])
    X_cat_te_mech0 = np.hstack([Z_te[0], np.zeros_like(Z_te[1]), np.zeros_like(Z_te[2]), np.zeros_like(Z_te[3])])

    _, _, Vt_pca = np.linalg.svd(X_cat_tr_all, full_matrices=False)
    w_pca = np.linalg.pinv((X_cat_tr_all @ Vt_pca[:K].T)[lbl_sub]) @ y_tr_lbl
    w_ols = np.linalg.pinv(X_cat_tr_all[lbl_sub]) @ y_tr_lbl
    w_ridge = fit_ridge_cv_svd(X_cat_tr_all[lbl_sub], y_tr_lbl)

    print("\n=== [4] Unseen Fleet Turbines (#4 & #5, 325 Campaigns = 2,925 Runs; 0 Per-Turbine Recalibration) ===")
    print("  Columns: [Comp. SoH% | Turb. SoH% | EGT Margin% | Fuel Eff.%] -> Overall MAE")
    for name, pred, mask in [
        ("Baseline 1: $45k 41-Ch Raw OLS (clean)       ", X_cat_te_c @ w_ols, slice(None)),
        ("Baseline 2: $45k 4-Physics PCA (clean)       ", (X_cat_te_c @ Vt_pca[:K].T) @ w_pca, slice(None)),
        ("Baseline 3: $45k 41-Ch RidgeCV (clean)       ", X_cat_te_c @ w_ridge, slice(None)),
        ("Baseline 4a: 41-Ch OLS w/ TCs+Coriolis 0-fill", X_cat_te_0fill @ w_ols, slice(None)),
        ("Baseline 4b: 41-Ch OLS w/ 3 Banks 0-filled   ", X_cat_te_mech0 @ w_ols, slice(None)),
        ("Disclosed Tier A: $45k Full 4-Physics Suite  ", s_te_4 @ A_y.T, slice(None)),
        ("Disclosed Tier B: $5k Cold PLC (Mech+Pneum)  ", s_te_cold @ A_y.T, slice(None)),
        ("Disclosed Tier C: $0 Solo Mechanical PLC     ", s_te_mech @ A_y.T, slice(None)),
        ("41-Ch Raw OLS (on 10s T48 burnout episodes)  ", X_cat_te_f @ w_ols, fault_mask),
        ("4-Physics PCA (on 10s T48 burnout episodes)  ", (X_cat_te_f @ Vt_pca[:K].T) @ w_pca, fault_mask),
        ("41-Ch RidgeCV (on 10s T48 burnout episodes)  ", X_cat_te_f @ w_ridge, fault_mask),
        ("Disclosed Eq.5 Guard + Swap (10s T48 burnout)", s_guarded @ A_y.T, fault_mask),
        ("Disclosed Eq.5 Guard + Swap (full stream)    ", s_guarded @ A_y.T, slice(None)),
    ]:
        cols = np.mean(np.abs(y_te[mask] - pred[mask]), axis=0)
        c_str = " | ".join(f"{v:6.2f}%" for v in cols)
        print(f"  {name}: [{c_str}] -> {cols.mean():6.2f}%")

    # Zero-Borescope-Label Virtual Hot-Section T48 (C) & Inline Coriolis mf (g/s) Synthesis!
    # Channel 6 of Thermal (index 6) is Full-Power [24-27 kn] T48; Channel 7 of Fuel (index 7) is Full-Power mf!
    # Evaluate direct cross-physics synthesis `mu_ref + A_tilde_ref @ s_hat` against clean full-power band mean:
    true_t48_band = d["raw_ther"][te_ord, 6]
    noisy_t48_band = d["ind_ther"][te_ord, 6]
    virt_t48_cold = mus[2][6] + sds[2][6] * (s_te_cold @ A_tilde[2].T)[:, 6]
    virt_t48_full = mus[2][6] + sds[2][6] * (s_te_4 @ A_tilde[2].T)[:, 6]

    true_mf_band = d["raw_fuel"][te_ord, 7] * 1000.0
    noisy_mf_band = d["ind_fuel"][te_ord, 7] * 1000.0
    virt_mf_cold = (mus[3][7] + sds[3][7] * (s_te_cold @ A_tilde[3].T)[:, 7]) * 1000.0
    virt_mf_full = (mus[3][7] + sds[3][7] * (s_te_4 @ A_tilde[3].T)[:, 7]) * 1000.0

    print("\n=== [5] Zero-Borescope-Label Virtual Hot-Section T48 & Coriolis mf Synthesis ===")
    print(f"  Physical $25k T48 Thermocouple (combustor swirl) MAE = {mae(true_t48_band, noisy_t48_band):.2f} C")
    print(f"  Virtual T48 from $5k Cold PLC Pair (0 TCs, 0 lbl) MAE = {mae(true_t48_band, virt_t48_cold):.2f} C ({mae(true_t48_band, noisy_t48_band)/mae(true_t48_band, virt_t48_cold):.2f}x cleaner than physical TC!)")
    print(f"  Denoised T48 from $45k Full 4-Suite (0 lbl)       MAE = {mae(true_t48_band, virt_t48_full):.2f} C")
    print(f"  Physical $15k Coriolis Meter (Wobbe/line vib.)    MAE = {mae(true_mf_band, noisy_mf_band):.2f} g/s")
    print(f"  Virtual mf from $5k Cold PLC Pair (0 Coriolis)    MAE = {mae(true_mf_band, virt_mf_cold):.2f} g/s ({mae(true_mf_band, noisy_mf_band)/mae(true_mf_band, virt_mf_cold):.2f}x cleaner than physical Coriolis!)")
    print(f"  Denoised mf from $45k Full 4-Suite (0 lbl)        MAE = {mae(true_mf_band, virt_mf_full):.2f} g/s")

    # False Emergency Turbine Trip Audit under 10-sigma T48 burnout
    S_cat_inv = np.linalg.pinv(cov(X_cat_tr_all, X_cat_tr_all))
    mahal_th99 = float(np.percentile(np.sum((X_cat_tr_all @ S_cat_inv) * X_cat_tr_all, axis=1), 99))
    mahal_trip_on_fault = 100.0 * float(np.mean(np.sum((X_cat_te_f[fault_mask] @ S_cat_inv) * X_cat_te_f[fault_mask], axis=1) > mahal_th99))
    pca_res_tr = np.sum((X_cat_tr_all - (X_cat_tr_all @ Vt_pca[:K].T) @ Vt_pca[:K]) ** 2, axis=1)
    pca_th99 = float(np.percentile(pca_res_tr, 99))
    pca_trip_on_fault = 100.0 * float(np.mean(np.sum((X_cat_te_f[fault_mask] - (X_cat_te_f[fault_mask] @ Vt_pca[:K].T) @ Vt_pca[:K]) ** 2, axis=1) > pca_th99))
    eq5_false_trip = 100.0 * float(np.mean(reg_guarded[fault_mask] > reg_th99))
    clean_false_alarm = 100.0 * float(np.mean(conf_te_clean > thresh_tr99))

    print(f"\n=== [6] Eq. (5) Hot-Section Thermocouple Burnout Guard ({fault_mask.sum()}/{len(fault_mask)} unseen campaigns hit) ===")
    print(f"  Conflict Eq. 5: Clean med = {np.median(conf_te_clean):.1f}, Locked Train99% = {thresh_tr99:.1f}, Burnout med = {np.median(conf_te_f[fault_mask]):.1f}")
    print(f"  Burnout Detection: {(conf_te_f[fault_mask] > thresh_tr99).sum()}/{fault_mask.sum()} caught, AUROC = {auroc(fault_mask.astype(int), conf_te_f):.4f}, Clean FP = {clean_false_alarm:.1f}%")
    print(f"  Single-Bank Fault Pinpoint: Thermal = {100*id_rates[2]:.1f}%, 4-Bank Mean = {100*np.mean(id_rates):.1f}% ({[round(100*x,1) for x in id_rates]})")
    print(f"  False Emergency Turbine Trips on TC Burnout: Joint Mahal = {mahal_trip_on_fault:.1f}% | PCA = {pca_trip_on_fault:.1f}% | Disclosed Eq.5 Guard = {eq5_false_trip:.1f}%")

    # [7] Unlabeled Reference Fleet Campaign Convergence (N = 50 -> 1,001 campaigns)
    rng_n = np.random.default_rng(42)
    N_grid = [50, 100, 200, 450, 750, len(tr_ord)]
    print("\n=== [7] Unlabeled Reference-Fleet Campaign Convergence (N campaigns = 9*N steady-state runs) ===")
    for N_sub in N_grid:
        n_rep = 1 if N_sub == len(tr_ord) else 25
        vals = []
        for _ in range(n_rep):
            sub_i = np.arange(len(tr_ord)) if N_sub == len(tr_ord) else rng_n.choice(len(tr_ord), size=N_sub, replace=False)
            m_s = [X[tr_ord][sub_i].mean(0) for _, X in views_ind]
            s_s = [np.maximum(X[tr_ord][sub_i].std(0), 1e-6) for _, X in views_ind]
            Ztr_unlbl = [(X[tr_ord][sub_i] - mu) / sd for (_, X), mu, sd in zip(views_ind, m_s, s_s)]
            Ztr_l = [(X[tr_ord][lbl_sub] - mu) / sd for (_, X), mu, sd in zip(views_ind, m_s, s_s)]
            Zte_s = [(X[te_ord] - mu) / sd for (_, X), mu, sd in zip(views_ind, m_s, s_s)]
            _, _, _, _, fuse_s = fit_minimal_core_4physics(Ztr_unlbl, K=K)
            str_l = fuse_s(Ztr_l, [0, 1, 2, 3])[0]
            ste_s = fuse_s(Zte_s, [0, 1, 2, 3])[0]
            Ay_s = cov(y_tr_lbl, str_l) @ np.linalg.inv(cov(str_l, str_l))
            vals.append(float(np.mean(np.abs(y_te - ste_s @ Ay_s.T))))
        print(f"  N = {N_sub:4d} unlabeled campaigns ({N_sub*9:4d} runs): Unseen Overall MAE = {np.mean(vals):.2f}% (±{np.std(vals):.2f}%)")

    # [8] Edge Turbine PLC Runtime Footprint (Cold Pair: Mechanical [14] + Pneumatic [11] = 25 cold channels -> 4 outputs)
    W_cold_s = Lc_inv @ np.hstack([A_tilde[0].T @ np.linalg.inv(Psi_hat[0]), A_tilde[1].T @ np.linalg.inv(Psi_hat[1])])  # (4, 25)
    sd_cold = np.concatenate([sds[0], sds[1]])
    mu_cold = np.concatenate([mus[0], mus[1]])
    A_4out = np.vstack([
        A_y[0:2],
        sds[2][6] * A_tilde[2][6:7],
        1000.0 * sds[3][7] * A_tilde[3][7:8],
    ])  # [Comp_SoH%, Turb_SoH%, Virtual_T48_C, Virtual_mf_gps]
    b_4out = np.array([y_mu[0], y_mu[1], mus[2][6], 1000.0 * mus[3][7]])
    M_plc = (A_4out @ W_cold_s) / sd_cold[None, :]  # (4, 25) = 100 MACs
    c_plc = b_4out - M_plc @ mu_cold                # (4,)
    plc_scalars = M_plc.size + c_plc.size + Lc_inv.size  # 100 + 4 + 16 = 120 float32 = 480 bytes!
    X_cold_te = np.hstack([views_ind[0][1][te_ord], views_ind[1][1][te_ord]])
    pred_plc64 = X_cold_te @ M_plc.T + c_plc
    ref64 = np.column_stack([y_mu[0] + (s_te_cold @ A_y.T)[:, 0], y_mu[1] + (s_te_cold @ A_y.T)[:, 1], virt_t48_cold, virt_mf_cold])
    max_diff_plc = float(np.max(np.abs(pred_plc64 - ref64)))

    X32 = X_cold_te.astype(np.float32)
    M32 = M_plc.T.astype(np.float32)
    c32 = c_plc.astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(5000):
        _ = X32 @ M32 + c32
    us_per_scan = ((time.perf_counter() - t0) / (5000 * len(X32))) * 1e6

    # Solo $0 Mechanical PLC operator (4 x 14 = 56 MACs + 4 bias + 16 cov = 76 float32 = 304 bytes!)
    W_mech_s = Lm_inv @ (A_tilde[0].T @ np.linalg.inv(Psi_hat[0]))  # (4, 14)
    mech_bytes = (W_mech_s.size + 4 + Lm_inv.size) * 4

    print("\n=== [8] Embedded Turbine PLC Runtime ===")
    print(f"  $5k Cold Pair PLC [Mech+Pneum -> Comp%, Turb%, T48_virt, mf_virt]: {plc_scalars*4} B float32 ({M_plc.size} MACs, {us_per_scan:.3f} us/scan, parity={max_diff_plc:.2e})")
    print(f"  $0 Solo Mechanical PLC [Mech -> 4 outputs]: {mech_bytes} B float32 ({W_mech_s.size} MACs)")

    # [9] Optional Observer-Lab V00-V13 Firewall Audit
    try:
        from multiobserver import Observer, audit_observers
        from observer_lab import ObserverDeck, ObserverStudy, StudySpec

        w6_clone = {
            "GT_Core_Spool": d["naive_core_spool"],
            "Starboard_Prop_Ts": d["naive_ts"],
            "Port_Prop_Tp": d["naive_tp"],
            "Pneumatic": d["ind_pneu"],
            "Thermal": d["ind_ther"],
            "Fuel": d["ind_fuel"],
        }
        aud_c = audit_observers({k: Observer(v, "linear") for k, v in w6_clone.items()}, groups=grp)
        sc_clone, _ = ObserverStudy(StudySpec(name="gt_twin_clone", mode="calibrate", k_shared=4, allow_student_t="force_gaussian", random_seed=42)).fit(
            ObserverDeck(observers=w6_clone, holdout_groups=grp)
        )
        sc4, _ = ObserverStudy(StudySpec(name="gt_4physics", mode="regression", k_shared="auto", allow_joint="auto", allow_student_t="force_gaussian", random_seed=42)).fit(
            ObserverDeck(observers=dict(views_ind), y=y_pct, holdout_groups=grp)
        )
        v06_clone = next(c for c in sc_clone.checks if c.check_id.startswith("V06"))
        print("\n=== [9] Observer-Lab V00-V13 Audit Verification ===")
        print(f"  Twin-Shaft Clone Audit: {aud_c.summary().splitlines()[0]} | Coupled: {aud_c.coupled_pairs}")
        print(f"  Twin-Shaft V06 [{v06_clone.status}]: {v06_clone.summary}")
        print(f"  4-Physics Study Status={sc4.overall_status}, M_eff={sc4.recipe.m_eff}, joint={sc4.recipe.joint}, "
              f"regime_ood={sc4.recipe.regime_ood_threshold:.2f}, conflict_ood={sc4.recipe.conflict_ood_threshold:.2f}")
        for g in sc4.checks:
            print(f"    {g.check_id:28s} [{g.status:7s}]: {g.summary}")
        print(f"  Zero-Impute Subset Metrics: {sc4.subset_metrics}")
    except Exception as exc:
        print(f"\n=== [9] Observer-Lab check skipped: {exc} ===")


if __name__ == "__main__":
    main()
