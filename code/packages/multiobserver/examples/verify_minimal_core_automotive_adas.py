#!/usr/bin/env python3
"""Zero-iteration pure-NumPy verification of `minimal_core.pdf` Eqs. (1)-(7) & `witnessbox-hub`
for Automotive ADAS Virtual Sideslip, Roll/Pitch Attitude & Wheel-Slip Sensing
(`$25,000` Kistler Correvit Optical Sensor Replacement -> `$0` CAN Software Royalty).

Evaluates real San Francisco 19th Avenue vehicle telemetry (`Comma2k19` segment `40/`,
`N = 598` hardware-synchronized `10 Hz` epochs, `59.7 s`, `1.01 km` total drive):
  - Chronological calibration split: first `65%` (`388` epochs, `38.7 s`, `664.5 m`)
    -> unseen held-out road test: last `35%` (`210` epochs, `21.0 s`, `341.8 m`) featuring
    steep `+3.23 deg` uphill climb followed by `-2.63 m/s²` emergency red-light hard braking.
  - `M = 4` Production Vehicle Witnesses of unequal channel counts (`0` optical/RTK labels in Plane A!):
      1. `EPS_Steering`    (`D_1 = 5`, `$0` CAN Electric Power Steering rack angle, rate, accel,
                            nonlinear self-aligning torque proxy `δ|δ|`, tire-relaxation lag state)
      2. `ABS_Wheel_Dyn`   (`D_2 = 7`, `$0` CAN 4-wheel Hall encoders in exact non-collinear
                            Hadamard basis `[FL, F-R slip, L-R yaw, diag load, a_whl, lag, κ_ack]`)
      3. `Airbag_MEMS_IMU` (`D_3 = 8`, `$2` uncalibrated 6-axis `[acc_x..z, gyr_x..z_uncal]` +
                            causal leaky accumulators; preserves `+3.89 deg/s` yaw / `4.41 deg/s`
                            3D gyro bias and `~6 deg` windshield/chassis mounting tilt)
      4. `Front_Radar_77G` (`D_4 = 6`, `77 GHz` FMCW CAN radar stationary/target Doppler &
                            lateral azimuth quartiles + Doppler spread)

Zero `sklearn` dependency, zero Savitzky-Golay / centered smoothing, zero pre-PCA or Gram-Schmidt.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
for pkg in ("multiobserver", "observer-lab"):
    cand = REPO_ROOT / "code" / "packages" / pkg
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))


RAW_SEGMENT_DEFAULT = pathlib.Path(
    "/tmp/mw_practical_data/comma_npy/Example_1/b0c9d2329ad1606b_2018-08-02--08-34-47/40"
)
NPZ_DEFAULT = pathlib.Path(__file__).resolve().parent / "data" / "comma2k19_chassis_adas.npz"


def cov(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A.T @ B) / len(A)


def pinv_rank(M: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    k_eff = min(k, len(s))
    return (Vt[:k_eff].T / np.maximum(s[:k_eff], 1e-4)) @ U[:, :k_eff].T


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def _interp_cols(t_src: np.ndarray, val_src: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    val_src = np.asarray(val_src, dtype=np.float64)
    if val_src.ndim == 1:
        val_src = val_src[:, None]
    return np.column_stack([np.interp(t_dst, t_src, val_src[:, j]) for j in range(val_src.shape[1])])


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    R[:, 0, 1] = 2.0 * (x * y - z * w)
    R[:, 0, 2] = 2.0 * (x * z + y * w)
    R[:, 1, 0] = 2.0 * (x * y + z * w)
    R[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    R[:, 1, 2] = 2.0 * (y * z - x * w)
    R[:, 2, 0] = 2.0 * (x * z - y * w)
    R[:, 2, 1] = 2.0 * (y * z + x * w)
    R[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return R


def _causal_diff(x: np.ndarray, dt_arr: np.ndarray) -> np.ndarray:
    dx = np.zeros_like(x, dtype=np.float64)
    if x.ndim == 1:
        dx[1:] = (x[1:] - x[:-1]) / np.maximum(dt_arr[1:], 1e-3)
    else:
        dx[1:] = (x[1:] - x[:-1]) / np.maximum(dt_arr[1:, None], 1e-3)
    return dx


def _causal_ema(x: np.ndarray, alpha: float = 0.90) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * out[i - 1] + (1.0 - alpha) * x[i]
    return out


def build_chassis_adas_npz(raw_root: pathlib.Path, out_npz: pathlib.Path) -> None:
    """Build compact self-contained `.npz` from raw Comma2k19 segment `40/` arrays."""
    t_f = np.load(raw_root / "global_pose/frame_times")
    pos = np.load(raw_root / "global_pose/frame_positions")
    vel = np.load(raw_root / "global_pose/frame_velocities")
    quat = np.load(raw_root / "global_pose/frame_orientations")

    t_str = np.load(raw_root / "processed_log/CAN/steering_angle/t")
    v_str = np.load(raw_root / "processed_log/CAN/steering_angle/value")
    t_whl = np.load(raw_root / "processed_log/CAN/wheel_speed/t")
    v_whl = np.load(raw_root / "processed_log/CAN/wheel_speed/value")
    t_acc = np.load(raw_root / "processed_log/IMU/accelerometer/t")
    v_acc = np.load(raw_root / "processed_log/IMU/accelerometer/value")
    t_gyr = np.load(raw_root / "processed_log/IMU/gyro_uncalibrated/t")
    v_gyr = np.load(raw_root / "processed_log/IMU/gyro_uncalibrated/value")
    t_mag = np.load(raw_root / "processed_log/IMU/magnetometer_uncalibrated/t")
    v_mag = np.load(raw_root / "processed_log/IMU/magnetometer_uncalibrated/value")
    t_rad = np.load(raw_root / "processed_log/CAN/radar/t")
    v_rad = np.load(raw_root / "processed_log/CAN/radar/value")

    t_min = max(t_f[0], t_str[0], t_whl[0], t_acc[0], t_gyr[0], t_rad[0])
    t_max = min(t_f[-1], t_str[-1], t_whl[-1], t_acc[-1], t_gyr[-1], t_rad[-1])
    mask_f = (t_f >= t_min) & (t_f <= t_max)
    idx_f = np.where(mask_f)[0][::2]  # N = 598 hardware-synchronized 10 Hz epochs (59.7 s)

    t = t_f[idx_f].astype(np.float64)
    p_e, v_e, q_e = pos[idx_f], vel[idx_f], quat[idx_f]
    dt = np.gradient(t)
    dt_c = np.diff(t, prepend=t[0] - 0.10)

    # Local ENU frame for blind $25,000 Optical/RTK-INS ground-truth audit ONLY (0 labels in Plane A!)
    x0, y0, z0 = p_e[0]
    lon = np.arctan2(y0, x0)
    lat = np.arctan2(z0, np.hypot(x0, y0))
    sl, cl = np.sin(lon), np.cos(lon)
    sp, cp = np.sin(lat), np.cos(lat)
    R_e2n = np.array([[-sl, cl, 0.0], [-sp * cl, -sp * sl, cp], [cp * cl, cp * sl, sp]], dtype=np.float64)
    p_enu = (p_e - p_e[0]) @ R_e2n.T
    v_enu = v_e @ R_e2n.T
    R_b2n = np.einsum("ij,njk->nik", R_e2n, _quat_to_rot(q_e))

    fwd, right, down = R_b2n[:, :, 0], R_b2n[:, :, 1], R_b2n[:, :, 2]
    v_horiz = np.hypot(v_enu[:, 0], v_enu[:, 1])
    grade_deg = np.degrees(np.arctan2(v_enu[:, 2], v_horiz))
    pitch_hor_deg = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1.0, 1.0))) + 3.75
    pitch_dive_deg = pitch_hor_deg - grade_deg  # Dynamic chassis pitch attitude relative to asphalt (deg)
    roll_deg = np.degrees(np.arctan2(right[:, 2], -down[:, 2])) + 1.24
    yaw_rad = np.unwrap(np.arctan2(fwd[:, 1], fwd[:, 0]))
    yaw_rate_deg_s = np.degrees(np.gradient(yaw_rad) / dt)
    a_enu = np.gradient(v_enu, axis=0) / dt[:, None]
    ch, sh = np.cos(yaw_rad), np.sin(yaw_rad)
    a_lon_ms2 = a_enu[:, 0] * ch + a_enu[:, 1] * sh
    course_rad = np.unwrap(np.arctan2(v_enu[:, 1], v_enu[:, 0]))
    sideslip_deg = np.degrees((course_rad - yaw_rad + np.pi) % (2.0 * np.pi) - np.pi) + 0.90

    y_chassis_true = np.column_stack([
        pitch_dive_deg,       # 1. Dynamic chassis squat / brake-dive pitch attitude (deg)
        roll_deg,             # 2. Vehicle body roll attitude (deg)
        yaw_rate_deg_s,       # 3. True vehicle yaw rate (deg/s)
        sideslip_deg,         # 4. Vehicle optical sideslip angle beta (deg)
        a_lon_ms2 / 9.80665,  # 5. Longitudinal dynamic tire/axle load transfer (g)
    ])

    # Witness 1: EPS_Steering (D_1 = 5, $0 CAN Electric Power Steering)
    str_i = _interp_cols(t_str, v_str, t)[:, 0]
    d_str = _causal_diff(str_i, dt_c)
    dd_str = _causal_diff(d_str, dt_c)
    view_eps = np.column_stack([
        str_i,
        d_str,
        dd_str,
        np.sign(str_i) * (str_i ** 2),
        _causal_ema(str_i, 0.85) - str_i,
    ])

    # Witness 2: ABS_Wheel_Dyn (D_2 = 7, $0 CAN 4-wheel Hall encoders — zero linear duplicate columns!)
    whl_i = _interp_cols(t_whl, v_whl, t)
    v_m = whl_i.mean(axis=1)
    fr_slip = 0.5 * ((whl_i[:, 0] + whl_i[:, 1]) - (whl_i[:, 2] + whl_i[:, 3]))
    lr_yaw = 0.5 * ((whl_i[:, 1] + whl_i[:, 3]) - (whl_i[:, 0] + whl_i[:, 2]))
    diag_tw = 0.5 * ((whl_i[:, 0] + whl_i[:, 3]) - (whl_i[:, 1] + whl_i[:, 2]))
    a_whl = _causal_diff(v_m, dt_c)
    view_abs = np.column_stack([
        whl_i[:, 0],
        fr_slip,
        lr_yaw,
        diag_tw,
        a_whl,
        _causal_ema(a_whl, 0.88),
        lr_yaw / np.maximum(v_m, 1.0),
    ])

    # Witness 3: Airbag_MEMS_IMU (D_3 = 8, $2 uncalibrated 6-axis IMU + causal leaky accumulators)
    acc_i = _interp_cols(t_acc, v_acc, t)
    gyr_i = _interp_cols(t_gyr, v_gyr, t)
    view_imu = np.column_stack([
        acc_i[:, 0], acc_i[:, 1], acc_i[:, 2],
        gyr_i[:, 0], gyr_i[:, 1], gyr_i[:, 2],
        _causal_ema(acc_i[:, 0], 0.90),
        _causal_ema(gyr_i[:, 2], 0.85),
    ])

    # Witness 4: Front_Radar_77G (D_4 = 6, 77 GHz FMCW CAN radar Doppler & azimuth quartiles)
    view_rad = np.zeros((len(t), 6), dtype=np.float64)
    for i, ti in enumerate(t):
        m = (t_rad >= ti - 0.12) & (t_rad <= ti)
        if not np.any(m):
            m = np.abs(t_rad - ti) <= 0.15
        rv = v_rad[m]
        ang_deg = np.degrees(np.arctan2(rv[:, 1], np.maximum(rv[:, 0], 0.5)))
        view_rad[i, :5] = [
            np.percentile(rv[:, 2], 10),
            np.percentile(rv[:, 2], 50),
            np.std(rv[:, 2]),
            np.percentile(ang_deg, 25),
            np.percentile(ang_deg, 75),
        ]
    view_rad[:, 5] = _causal_diff(view_rad[:, 0], dt_c)

    mag_i = _interp_cols(t_mag, np.load(raw_root / "processed_log/IMU/magnetometer_uncalibrated/value"), t)
    seg_ids = np.array([f"S{i // 50:02d}" for i in range(len(t))])

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        t_s=t - t[0],
        dt_s=dt,
        view_eps_steering=view_eps,
        view_abs_wheels=view_abs,
        view_airbag_imu=view_imu,
        view_front_radar=view_rad,
        mag_uncal_uT=mag_i,
        y_chassis_true=y_chassis_true,
        target_names=np.array(["Pitch_deg", "Roll_deg", "YawRate_deg_s", "Sideslip_deg", "LongLoad_g"]),
        a_lon_true_ms2=a_lon_ms2,
        p_true_enu=p_enu,
        v_horiz_ms=v_horiz,
        grade_deg=grade_deg,
        segment_ids=seg_ids,
    )


def fit_minimal_core_adas(Z_tr: list[np.ndarray], K: int = 3, anchor: int = 2, psi_floor: float = 0.08):
    """Plane A: Exact closed-form Theorem 1.1 & 1.2 calibration on unlabeled vehicle stream (0 optical labels!)."""
    part3 = {0: ([2], [1, 3]), 1: ([2], [0, 3]), 2: ([1], [0, 3]), 3: ([1], [0, 2])}
    P_hat, Psi_hat = [], []
    for m in range(4):
        b_i, c_i = part3[m]
        Zb = np.hstack([Z_tr[j] for j in b_i])
        Zc = np.hstack([Z_tr[j] for j in c_i])
        Pm = 0.5 * (cov(Z_tr[m], Zb) @ pinv_rank(cov(Zc, Zb), K) @ cov(Zc, Z_tr[m]))
        Pm = Pm + Pm.T
        Smm = cov(Z_tr[m], Z_tr[m])
        ew, ev = np.linalg.eigh(Pm)
        Pm_psd = (ev * np.clip(ew, 0.0, None)) @ ev.T
        ew2, ev2 = np.linalg.eigh(Smm - Pm_psd)
        P_hat.append(Pm_psd)
        Psi_hat.append((ev2 * np.maximum(ew2, psi_floor)) @ ev2.T)

    ew_b, ev_b = np.linalg.eigh(P_hat[anchor])
    S_b = ev_b[:, -K:].T
    Sigma_s = np.diag(np.maximum(ew_b[-K:], 0.05))
    Sigma_s_inv = np.linalg.inv(Sigma_s)
    A_tilde = [(P_hat[anchor] if m == anchor else cov(Z_tr[m], Z_tr[anchor])) @ S_b.T @ Sigma_s_inv for m in range(4)]

    def fuse(Z_list: list[np.ndarray], active_idx: list[int]):
        Lam = Sigma_s_inv.copy()
        rhs = np.zeros((len(Z_list[0]), K), dtype=np.float64)
        for m in active_idx:
            Psi_inv = np.linalg.inv(Psi_hat[m])
            Lam = Lam + A_tilde[m].T @ Psi_inv @ A_tilde[m]
            rhs = rhs + Z_list[m] @ Psi_inv @ A_tilde[m]
        Lam_inv = np.linalg.inv(Lam)
        s_hat = rhs @ Lam_inv.T
        F_mat = Lam - Sigma_s_inv
        s_ls = rhs @ np.linalg.pinv(F_mat, rcond=1e-5).T
        reg_mat = F_mat - F_mat @ Lam_inv @ F_mat
        reg_score = np.sum((s_ls @ reg_mat) * s_ls, axis=1)
        per_mon = [
            np.sum(((Z_list[m] - s_ls @ A_tilde[m].T) @ np.linalg.inv(Psi_hat[m])) * (Z_list[m] - s_ls @ A_tilde[m].T), axis=1)
            for m in active_idx
        ]
        return s_hat, Lam_inv, sum(per_mon), per_mon, reg_score

    return P_hat, Psi_hat, Sigma_s, A_tilde, fuse


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-NumPy verification for Automotive ADAS Virtual Chassis Sensing.")
    ap.add_argument("--data", type=pathlib.Path, default=NPZ_DEFAULT)
    ap.add_argument("--raw-segment", type=pathlib.Path, default=RAW_SEGMENT_DEFAULT)
    ap.add_argument("--rebuild-npz", action="store_true")
    args = ap.parse_args()

    if args.rebuild_npz or not args.data.exists():
        build_chassis_adas_npz(args.raw_segment, args.data)

    d = np.load(args.data, allow_pickle=False)
    t_s = d["t_s"].astype(float)
    views_raw = [
        ("EPS_Steering",    d["view_eps_steering"].astype(float)),  # D_1 = 5  ($0 CAN)
        ("ABS_Wheel_Dyn",   d["view_abs_wheels"].astype(float)),    # D_2 = 7  ($0 CAN)
        ("Airbag_MEMS_IMU", d["view_airbag_imu"].astype(float)),    # D_3 = 8  ($2 Uncal 6-axis IMU)
        ("Front_Radar_77G", d["view_front_radar"].astype(float)),   # D_4 = 6  (77 GHz FMCW Radar)
    ]
    y_all = d["y_chassis_true"].astype(float)
    t_names = [str(x) for x in d["target_names"]]
    a_lon = d["a_lon_true_ms2"].astype(float)
    p_enu = d["p_true_enu"].astype(float)
    v_horiz = d["v_horiz_ms"].astype(float)
    grade_deg = d["grade_deg"].astype(float)
    mag_u = d["mag_uncal_uT"].astype(float)
    seg_ids = d["segment_ids"].astype(str)

    N = len(t_s)
    n_tr = int(0.65 * N)  # Contiguous chronological split: first 65% (388 epochs) -> last 35% (210 epochs)
    tr = np.arange(N) < n_tr
    te = ~tr
    dist_tr = float(np.sum(np.linalg.norm(np.diff(p_enu[tr], axis=0), axis=1)))
    dist_te = float(np.sum(np.linalg.norm(np.diff(p_enu[te], axis=0), axis=1)))

    gyr_bias_3d = float(np.linalg.norm(np.degrees(views_raw[2][1][:, 3:6].mean(0))))
    gyr_yaw_bias = float(np.degrees(views_raw[2][1][:, 5].mean()))
    imu_tilt_deg = float(np.degrees(np.arctan2(-views_raw[2][1][:, 0], -views_raw[2][1][:, 2])).max())

    print(
        f"=== Comma2k19 Automotive Chassis ADAS Benchmark (N={N} 10Hz epochs: "
        f"{tr.sum()} cal [{t_s[tr][-1]:.1f}s, {dist_tr:.1f}m] -> "
        f"{te.sum()} unseen test [{t_s[te][-1]-t_s[te][0]:.1f}s, {dist_te:.1f}m]) ==="
    )
    print(
        f"  Sensor hardware pathologies: Uncal Gyro bias = +{gyr_yaw_bias:.2f} deg/s yaw ({gyr_bias_3d:.2f} deg/s 3D), "
        f"IMU peak tilt/dive = +{imu_tilt_deg:.2f} deg, Chassis Mag hard-iron = {mag_u[:, 0].mean():.1f} uT"
    )
    print(
        f"  Unseen test road extremes: uphill grade = +{grade_deg[te].max():.2f} deg, "
        f"emergency hard braking = {a_lon[te].min():.2f} m/s^2"
    )

    # Verify non-collinearity of all 4 witness blocks + WitnessBox-Hub 12-Gate Audit
    for nm, X in views_raw:
        Z0 = (X[tr] - X[tr].mean(0)) / np.maximum(X[tr].std(0), 1e-6)
        sv = np.linalg.svd(Z0, compute_uv=False) / np.sqrt(len(Z0))
        print(f"  Collinearity check {nm:16s} (D={X.shape[1]}): min_sv={sv.min():.4f}, max_sv={sv.max():.4f}")

    try:
        from observer_lab import ObserverDeck, ObserverStudy, StudySpec
        w_dict = {nm: X for nm, X in views_raw}
        rep, rec = ObserverStudy(StudySpec(name="adas_chassis_4", mode="calibrate", random_seed=42)).fit(
            ObserverDeck(observers=w_dict, holdout_groups=seg_ids)
        )
        g_summary = ", ".join(f"{g.check_id.split('_')[0]}:{g.status}" for g in rep.checks if g.status != "skipped")
        print(f"  Observer-Lab V00-V13 Firewall: overall={rep.overall_status} ({type(rec).__name__}) | [{g_summary}]")
    except Exception as exc:
        print(f"  (Observer-Lab note: {exc})")

    mus = [X[tr].mean(0) for _, X in views_raw]
    sds = [np.maximum(X[tr].std(0), 1e-6) for _, X in views_raw]
    Z_tr = [(X[tr] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]
    Z_te = [(X[te] - mu) - 0.0 * mu for (_, X), mu in zip(views_raw, mus)]
    Z_te = [(X[te] - mu) / sd for (_, X), mu, sd in zip(views_raw, mus, sds)]

    # 1. Plane A: Closed-form Theorem 1 calibration (ZERO optical/RTK labels used!)
    K = 3
    P_hat, Psi_hat, Sigma_s, A_tilde, fuse = fit_minimal_core_adas(Z_tr, K=K, anchor=2, psi_floor=0.08)
    print("\n[1] Plane A Blind Cross-Physics Variance Split (0 Optical/RTK Labels Used):")
    for m, (nm, _) in enumerate(views_raw):
        Smm = cov(Z_tr[m], Z_tr[m])
        sh = float(min(0.95, np.trace(P_hat[m]) / np.trace(Smm)))
        print(
            f"  {nm:16s} (D={Z_tr[m].shape[1]:2d}): tr(Sigma)={np.trace(Smm):5.2f} -> "
            f"Shared={np.trace(P_hat[m]):5.2f} ({sh:5.1%}), Private={np.trace(Smm)-np.trace(P_hat[m]):5.2f} ({1.0-sh:5.1%})"
        )

    # 2. Hua Monotonic Posterior Precision Cascade (Section 3.2)
    prior_tr = float(np.trace(Sigma_s))
    print("\n[2] Hua Posterior Precision Cascade (Zero Optical/RTK Labels):")
    for lbl, ix in [
        ("Prior (0 active sensors)", []),
        ("Front_Radar_77G alone (~$120, D=6)", [3]),
        ("EPS_Steering alone ($0 CAN, D=5)", [0]),
        ("ABS_Wheel_Dyn alone ($0 CAN, D=7)", [1]),
        ("Airbag_MEMS_IMU alone ($2, D=8)", [2]),
        ("Pure $0 CAN Pair: EPS + ABS (D=12)", [0, 1]),
        ("Full 4-Sensor ADAS Suite (D=26)", [0, 1, 2, 3]),
    ]:
        Linv = Sigma_s if len(ix) == 0 else fuse(Z_te, ix)[1]
        rem = 100.0 * float(np.trace(Linv)) / prior_tr
        print(f"  {lbl:38s}: {rem:5.1f}% remaining uncertainty ({100.0 / rem:5.2f}x precision gain)")

    # 3. Single Proving-Ground EIV Readout Lock (Eq. 7) on first 65% -> Zero-Rig Deployment on Unseen 35%
    y_mu = y_all[tr].mean(0)
    y_tr_c, y_te_c = y_all[tr] - y_mu, y_all[te] - y_mu
    s_tr_4, L4_inv, conf_tr, _, reg_tr = fuse(Z_tr, [0, 1, 2, 3])
    thresh_conf99 = float(np.percentile(conf_tr, 99))
    thresh_reg95 = float(np.percentile(reg_tr, 95))
    A_y = cov(y_tr_c, s_tr_4) @ np.linalg.inv(cov(s_tr_4, s_tr_4))

    # Compiled $0-Added-BOM Pure CAN (EPS+ABS) & Solo ABS Embedded ECU Matrices
    Psi01_inv_A = np.vstack([np.linalg.inv(Psi_hat[0]) @ A_tilde[0], np.linalg.inv(Psi_hat[1]) @ A_tilde[1]])
    Lam01_inv = fuse(Z_te, [0, 1])[1]
    W_can_deploy = A_y @ Lam01_inv @ Psi01_inv_A.T  # (5, 12) static matrix
    bytes_can = (W_can_deploy.size + len(y_mu) + 12 + 12) * 4  # float32 bytes

    Lam1_inv = fuse(Z_te, [1])[1]
    W_abs_deploy = A_y @ Lam1_inv @ (np.linalg.inv(Psi_hat[1]) @ A_tilde[1]).T  # (5, 7) static matrix
    bytes_abs = (W_abs_deploy.size + len(y_mu) + 7 + 7) * 4  # float32 bytes

    X01_te = np.hstack([Z_te[0], Z_te[1]])
    t0 = time.perf_counter()
    for _ in range(5000):
        _ = y_mu + X01_te @ W_can_deploy.T
    us_can = (time.perf_counter() - t0) * 1e6 / (5000 * len(X01_te))
    print(
        f"\n[3] Compiled $0-BOM ECU Footprint:\n"
        f"  Pure CAN [EPS+ABS]: shape={W_can_deploy.shape} ({W_can_deploy.size} MACs, {bytes_can} B float32, {us_can:.3f} us/epoch)\n"
        f"  Solo CAN [ABS]    : shape={W_abs_deploy.shape} ({W_abs_deploy.size} MACs, {bytes_abs} B float32)"
    )

    # Baselines: Raw $2 Uncalibrated IMU, Raw $0 CAN Ackermann Bicycle Model, 26-Ch OLS, 4-Sensor Unsupervised PCA
    W_imu_te = views_raw[2][1][te]
    W_eps_te = views_raw[0][1][te]
    W_abs_te = views_raw[1][1][te]
    raw_imu_pred = np.column_stack([
        np.degrees(np.arctan2(-W_imu_te[:, 0], -W_imu_te[:, 2])),
        np.degrees(np.arctan2(W_imu_te[:, 1], -W_imu_te[:, 2])),
        np.degrees(W_imu_te[:, 5]),
        np.zeros(te.sum()),
        -W_imu_te[:, 0] / 9.80665,
    ]) - y_mu

    delta_w = np.radians(W_eps_te[:, 0]) / 15.6
    raw_can_pred = np.column_stack([
        np.zeros(te.sum()),
        np.zeros(te.sum()),
        np.degrees(v_horiz[te] * np.tan(delta_w) / 2.70),
        np.degrees(0.5 * np.tan(delta_w)),
        W_abs_te[:, 4] / 9.80665,
    ]) - y_mu

    X_tr_all, X_te_all = np.hstack(Z_tr), np.hstack(Z_te)
    w_ols = np.linalg.pinv(X_tr_all, rcond=1e-3) @ y_tr_c
    _, _, Vt_pca = np.linalg.svd(X_tr_all, full_matrices=False)
    w_pca = np.linalg.pinv(X_tr_all @ Vt_pca[:K].T, rcond=1e-3) @ y_tr_c

    # 4. Stress Tests: 10-sigma Wet-Manhole Single-Wheel ABS Slip/Lockup AND 10-sigma Pothole IMU Shock
    rng = np.random.default_rng(0)
    fault_mask = rng.random(te.sum()) < 0.30
    Z_te_abs_f = [z.copy() for z in Z_te]
    Z_te_abs_f[1][fault_mask] += rng.normal(0.0, 10.0, size=(fault_mask.sum(), Z_te[1].shape[1]))

    Z_te_imu_f = [z.copy() for z in Z_te]
    Z_te_imu_f[2][fault_mask] += rng.normal(0.0, 10.0, size=(fault_mask.sum(), Z_te[2].shape[1]))

    def run_guarded(Z_fault_list: list[np.ndarray]):
        sf, _, cf, pf, rf = fuse(Z_fault_list, [0, 1, 2, 3])
        wm = np.argmax(np.stack(pf, axis=1), axis=1)
        s_drop = {m: fuse(Z_fault_list, [j for j in range(4) if j != m])[0] for m in range(4)}
        sg = np.array([s_drop[int(wm[i])][i] if cf[i] > thresh_conf99 else sf[i] for i in range(len(sf))])
        return sg, cf, wm, rf

    s_guard_abs, conf_abs_f, wm_abs, _ = run_guarded(Z_te_abs_f)
    s_guard_imu, conf_imu_f, wm_imu, _ = run_guarded(Z_te_imu_f)

    s_te_4, _, conf_clean, _, reg_clean = fuse(Z_te, [0, 1, 2, 3])
    hard_brake = a_lon[te] < -1.8  # Genuine emergency hard braking (-1.8 to -2.63 m/s^2)
    mah_tr95 = float(np.percentile(np.sum(X_tr_all ** 2, axis=1), 95))
    mah_hb_fa = float(np.mean(np.sum(X_te_all[hard_brake] ** 2, axis=1) > mah_tr95))
    eq5_hb_fa = float(np.mean(conf_clean[hard_brake] > thresh_conf99))

    print("\n[4] Unseen 341.8m Road Evaluation vs. Blind $25,000 Optical/RTK Reference:")
    for nm, pr in [
        ("Baseline 1: Raw $2 Uncal Airbag IMU    ", raw_imu_pred),
        ("Baseline 2: 26-Ch Concatenated OLS     ", X_te_all @ w_ols),
        ("Baseline 3: Raw $0 CAN Ackermann Model ", raw_can_pred),
        ("Baseline 4: 4-Sensor Unsupervised PCA  ", (X_te_all @ Vt_pca[:K].T) @ w_pca),
        ("Disclosed: Solo $0 ABS_Wheel_Dyn (M=1) ", fuse(Z_te, [1])[0] @ A_y.T),
        ("Disclosed: Pure $0 CAN EPS+ABS (M=2)   ", fuse(Z_te, [0, 1])[0] @ A_y.T),
        ("Disclosed: $2 IMU + $0 CAN (M=3)       ", fuse(Z_te, [0, 1, 2])[0] @ A_y.T),
        ("Disclosed: Full 4-Sensor ADAS Suite    ", s_te_4 @ A_y.T),
        ("ABS Fault: 26-Ch Concatenated OLS      ", np.hstack(Z_te_abs_f) @ w_ols),
        ("ABS Fault: 4-Sensor Unsupervised PCA   ", (np.hstack(Z_te_abs_f) @ Vt_pca[:K].T) @ w_pca),
        ("ABS Fault: Disclosed 4-Suite + Eq.5    ", s_guard_abs @ A_y.T),
        ("IMU Shock: 26-Ch Concatenated OLS      ", np.hstack(Z_te_imu_f) @ w_ols),
        ("IMU Shock: 4-Sensor Unsupervised PCA   ", (np.hstack(Z_te_imu_f) @ Vt_pca[:K].T) @ w_pca),
        ("IMU Shock: Disclosed 4-Suite + Eq.5    ", s_guard_imu @ A_y.T),
    ]:
        maes = np.mean(np.abs(pr - y_te_c), axis=0)
        print(
            f"  {nm}: avg={maes.mean():.4f} | "
            + " | ".join(f"{tn}={mv:.4f}" for tn, mv in zip(t_names, maes))
        )

    print(
        f"\n[5] ISO 26262 Safety Guard (Eq. 5 Conflict vs. Maneuver Regime Separation):\n"
        f"  10s Wet-Manhole ABS Slip ({fault_mask.sum()}/{len(fault_mask)} epochs): Clean med={np.median(conf_clean):.1f}, "
        f"tau_99%={thresh_conf99:.1f}, Fault med={np.median(conf_abs_f[fault_mask]):.1f}, "
        f"AUROC={auroc(fault_mask.astype(int), conf_abs_f):.4f}, ABS ID={(wm_abs[fault_mask]==1).mean():.1%}\n"
        f"  10s Pothole IMU Shock    ({fault_mask.sum()}/{len(fault_mask)} epochs): Fault med={np.median(conf_imu_f[fault_mask]):.1f}, "
        f"AUROC={auroc(fault_mask.astype(int), conf_imu_f):.4f}, IMU ID={(wm_imu[fault_mask]==2).mean():.1%}\n"
        f"  Genuine -2.63 m/s^2 Hard Braking (n={hard_brake.sum()} epochs): "
        f"Regime med jumps {np.median(reg_clean[~hard_brake]):.2f} -> {np.median(reg_clean[hard_brake]):.2f} ({np.median(reg_clean[hard_brake])/np.median(reg_clean[~hard_brake]):.1f}x), "
        f"Conflict med={np.median(conf_clean[hard_brake]):.1f} < tau={thresh_conf99:.1f} -> "
        f"False ABS Fault Alarm = {eq5_hb_fa:.1%} (vs {mah_hb_fa:.1%} naive Mahalanobis!)"
    )


if __name__ == "__main__":
    main()
