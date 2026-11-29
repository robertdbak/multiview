"""Symplectic Pontryagin's Maximum Principle & Dual Transversality (`llm_cartography.pontryagin`).

Constructs invertible diffeomorphic mappings `Phi_{a -> b}: M_a -> M_b` (without PCA truncation)
via an Implicit-Midpoint Cayley symplectic flow paired with `90.00°` initial private-fiber,
2nd-order Osculating-Monge terminal conormal, and cross-modal free-fiber transversality.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .glasses import Eq1ExternalGlassesBank, ObserverPrescription


def _lie_harmonic_features_and_jac(
    X: np.ndarray,
    omegas: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    Xf = np.asarray(X, dtype=np.float64)
    if Xf.ndim == 1:
        Xf = Xf[None, :]
    N, K = Xf.shape
    H = len(omegas)
    M = 1 + K * (1 + 2 * H)

    Phi = np.empty((N, M), dtype=np.float64)
    DPhi = np.zeros((N, M, K), dtype=np.float64)

    Phi[:, 0] = 1.0
    Phi[:, 1 : 1 + K] = Xf
    idx_k = np.arange(K)
    DPhi[:, 1 + idx_k, idx_k] = 1.0

    offset = 1 + K
    for w in omegas:
        wf = float(w)
        wx = wf * Xf
        cw = np.cos(wx)
        sw = np.sin(wx)
        Phi[:, offset : offset + K] = cw
        Phi[:, offset + K : offset + 2 * K] = sw
        DPhi[:, offset + idx_k, idx_k] = -wf * sw
        DPhi[:, offset + K + idx_k, idx_k] = wf * cw
        offset += 2 * K

    return Phi, DPhi


def _fit_diffeomorphic_affine_base(X0: np.ndarray, X1: np.ndarray, reg: float = 0.12) -> Tuple[np.ndarray, np.ndarray]:
    N, K = X0.shape
    mu0 = X0.mean(axis=0)
    mu1 = X1.mean(axis=0)
    C0 = X0 - mu0[None, :]
    C1 = X1 - mu1[None, :]
    var0 = float(np.mean(np.sum(C0 ** 2, axis=1))) / float(max(K, 1))
    lam = max(float(reg) * var0, 1e-5)
    W = np.linalg.solve((C0.T @ C0) / float(max(N, 1)) + lam * np.eye(K), (C0.T @ C1) / float(max(N, 1)))
    T0 = W.T
    U, sv, Vh = np.linalg.svd(T0, full_matrices=False)
    sv_safe = np.clip(sv, 0.20, 4.0)
    if np.linalg.det(U @ Vh) < 0.0:
        U = U.copy()
        U[:, -1] *= -1.0
    T0_safe = (U * sv_safe[None, :]) @ Vh
    b0 = mu1 - mu0 @ T0_safe.T
    return T0_safe, b0


def estimate_osculating_monge_patch(
    anchor_cloud: np.ndarray,
    query_pts: np.ndarray,
    manifold_dim: int,
    k_neighbors: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimates 2nd-order osculating Monge footpoints `y_hat`, curved tangents `T_y`, and normal projectors `P_norm`."""
    Z_ref = np.asarray(anchor_cloud, dtype=np.float64)
    Y_q = np.asarray(query_pts, dtype=np.float64)
    N_ref, K = Z_ref.shape
    Q = Y_q.shape[0]
    d_man = max(1, min(int(manifold_dim), K - 1)) if K > 1 else 1

    if k_neighbors is None:
        k_nn = min(max(2 * d_man + 4, 6), max(4, N_ref // 2), 12)
    else:
        k_nn = int(k_neighbors)
    k_nn = min(max(k_nn, d_man + 2), N_ref)

    footpoints = np.empty((Q, K), dtype=np.float64)
    tangents = np.zeros((Q, K, d_man), dtype=np.float64)
    P_norms = np.zeros((Q, K, K), dtype=np.float64)

    d2 = (
        np.sum(Y_q ** 2, axis=1, keepdims=True)
        + np.sum(Z_ref ** 2, axis=1)[None, :]
        - 2.0 * (Y_q @ Z_ref.T)
    )
    d2 = np.maximum(d2, 0.0)
    quad_pairs = [(i, j) for i in range(d_man) for j in range(i, d_man)]
    n_quad = len(quad_pairs)

    for q in range(Q):
        nn_idx = np.argpartition(d2[q], k_nn - 1)[:k_nn]
        nbrs = Z_ref[nn_idx]
        loc_d2 = d2[q, nn_idx]
        bw2 = max(float(np.median(loc_d2)), 1e-5)
        w = np.exp(-0.5 * loc_d2 / bw2)
        w /= max(float(np.sum(w)), 1e-12)

        y_bar = np.sum(nbrs * w[:, None], axis=0)
        if K == 1:
            footpoints[q] = y_bar
            tangents[q, 0, 0] = 1.0
            continue

        sec = (nbrs - y_bar[None, :]) * np.sqrt(w[:, None])
        _, _, Vh = np.linalg.svd(sec, full_matrices=False)
        T0 = Vh[:d_man].T
        N0 = Vh[d_man:].T

        tau_nbr = (nbrs - y_bar[None, :]) @ T0
        nu_nbr = (nbrs - y_bar[None, :]) @ N0
        tau_q = (Y_q[q] - y_bar) @ T0
        max_tau = np.maximum(np.max(np.abs(tau_nbr), axis=0), 1e-4)
        tau_q_clamped = np.clip(tau_q, -1.15 * max_tau, 1.15 * max_tau)

        B_monge = np.empty((k_nn, 1 + d_man + n_quad), dtype=np.float64)
        B_monge[:, 0] = 1.0
        B_monge[:, 1 : 1 + d_man] = tau_nbr
        for p_idx, (i_p, j_p) in enumerate(quad_pairs):
            B_monge[:, 1 + d_man + p_idx] = 0.5 * tau_nbr[:, i_p] * tau_nbr[:, j_p]

        sw = np.sqrt(w)[:, None]
        Bw = B_monge * sw
        reg_m = np.diag([1e-4] + [2e-2] * d_man + [8e-2] * n_quad)
        coef = np.linalg.solve(Bw.T @ Bw + reg_m, Bw.T @ (nu_nbr * sw))

        b_q = np.empty(1 + d_man + n_quad, dtype=np.float64)
        b_q[0] = 1.0
        b_q[1 : 1 + d_man] = tau_q_clamped
        d_b_dtau = np.zeros((1 + d_man + n_quad, d_man), dtype=np.float64)
        d_b_dtau[1 : 1 + d_man, :] = np.eye(d_man, dtype=np.float64)
        for p_idx, (i_p, j_p) in enumerate(quad_pairs):
            b_q[1 + d_man + p_idx] = 0.5 * tau_q_clamped[i_p] * tau_q_clamped[j_p]
            d_b_dtau[1 + d_man + p_idx, i_p] += 0.5 * tau_q_clamped[j_p]
            d_b_dtau[1 + d_man + p_idx, j_p] += 0.5 * tau_q_clamped[i_p]

        nu_hat = b_q @ coef
        dnu_dtau = coef.T @ d_b_dtau

        footpoints[q] = y_bar + T0 @ tau_q + N0 @ nu_hat
        T_curv, _ = np.linalg.qr(T0 + N0 @ dnu_dtau)
        tangents[q] = T_curv[:, :d_man]
        P_norms[q] = np.eye(K, dtype=np.float64) - (tangents[q] @ tangents[q].T)

    return footpoints, tangents, P_norms


@dataclass(frozen=True)
class TransversalityAudit:
    initial_drift_angle_deg: float
    terminal_tangent_angle_deg: float
    terminal_null_angle_deg: float
    min_jacobian_det: float
    max_jacobian_det: float
    min_fiber_transversality_sin: float
    cycle_consistency_rms: float


class PontryaginManifoldFlow:
    """Symplectic Pontryagin Maximum Principle (PMP) + Transversality Diffeomorphism `R^K -> R^K`."""

    def __init__(
        self,
        k_dim: int,
        L_0: np.ndarray,
        U_steps: np.ndarray,
        omegas: Sequence[float] = (0.65, 1.30),
        Q_terminal: Optional[np.ndarray] = None,
        anchor_target: Optional[np.ndarray] = None,
        manifold_dim: Optional[int] = None,
        T_base: Optional[np.ndarray] = None,
        b_base: Optional[np.ndarray] = None,
        recommended_shoot_gain: float = 0.0,
    ) -> None:
        self.k_dim = int(k_dim)
        self.L_0 = np.asarray(L_0, dtype=np.float64)
        self.U_steps = np.asarray(U_steps, dtype=np.float64)
        self.n_steps = int(self.U_steps.shape[0])
        self.omegas = tuple(float(w) for w in omegas)
        self.Q_terminal = (
            np.eye(self.k_dim, dtype=np.float64)
            if Q_terminal is None
            else np.asarray(Q_terminal, dtype=np.float64)
        )
        self.anchor_target = None if anchor_target is None else np.asarray(anchor_target, dtype=np.float64)
        self.manifold_dim = manifold_dim
        self.T_base = np.eye(self.k_dim, dtype=np.float64) if T_base is None else np.asarray(T_base, dtype=np.float64)
        self.b_base = np.zeros(self.k_dim, dtype=np.float64) if b_base is None else np.asarray(b_base, dtype=np.float64)
        self.T_base_inv = np.linalg.inv(self.T_base)
        self.recommended_shoot_gain = float(recommended_shoot_gain)
        self.action_history_: List[float] = []

    def _apply_base(self, Z: np.ndarray) -> np.ndarray:
        return Z @ self.T_base.T + self.b_base[None, :]

    def _invert_base(self, X: np.ndarray) -> np.ndarray:
        return (X - self.b_base[None, :]) @ self.T_base_inv.T

    def _velocity_and_jac(self, m: np.ndarray, s_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xf = np.asarray(m, dtype=np.float64)
        N, K = Xf.shape
        H = len(self.omegas)
        M = 1 + K * (1 + 2 * H)
        Phi = np.empty((N, M), dtype=np.float64)
        Phi[:, 0] = 1.0
        Phi[:, 1 : 1 + K] = Xf

        U_s = self.U_steps[s_idx]
        J = np.broadcast_to(self.L_0 + U_s[:, 1 : 1 + K], (N, K, K)).copy()
        offset = 1 + K
        for w in self.omegas:
            wf = float(w)
            wx = wf * Xf
            cw = np.cos(wx)
            sw = np.sin(wx)
            Phi[:, offset : offset + K] = cw
            Phi[:, offset + K : offset + 2 * K] = sw
            U_c = U_s[:, offset : offset + K]
            U_sn = U_s[:, offset + K : offset + 2 * K]
            J += wf * (-U_c[None, :, :] * sw[:, None, :] + U_sn[None, :, :] * cw[:, None, :])
            offset += 2 * K

        v = Xf @ self.L_0.T + Phi @ U_s.T
        return v, J, Phi

    def _midpoint_step(self, X_in: np.ndarray, s_idx: int, dt: float, n_fp: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        m = X_in.copy()
        eye = np.eye(self.k_dim, dtype=np.float64)[None, :, :]
        for _ in range(n_fp):
            v, J, _ = self._velocity_and_jac(m, s_idx)
            res = m - X_in - 0.5 * dt * v
            if float(np.max(np.abs(res))) < 1e-14:
                break
            dm = np.linalg.solve(eye - 0.5 * dt * J, res[:, :, None])[:, :, 0]
            m = m - dm
        return 2.0 * m - X_in, m

    def forward_trajectory(self, Z0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Zf = np.asarray(Z0, dtype=np.float64)
        if Zf.ndim == 1:
            Zf = Zf[None, :]
        X0 = self._apply_base(Zf)
        N = X0.shape[0]
        dt = 1.0 / float(self.n_steps)
        traj = np.empty((self.n_steps + 1, N, self.k_dim), dtype=np.float64)
        mids = np.empty((self.n_steps, N, self.k_dim), dtype=np.float64)
        traj[0] = X0
        cur = X0
        for s in range(self.n_steps):
            cur, mid = self._midpoint_step(cur, s, dt=dt)
            traj[s + 1] = cur
            mids[s] = mid
        return traj, mids

    def morph_trajectory_from_source(self, Z0: np.ndarray, *, shoot_gain: Optional[float] = None) -> np.ndarray:
        Zf = np.asarray(Z0, dtype=np.float64)
        if Zf.ndim == 1:
            Zf = Zf[None, :]
        S = self.n_steps
        out = np.empty((S + 1, len(Zf), self.k_dim), dtype=np.float64)
        traj_flow, mids = self.forward_trajectory(Zf)
        X0_base = traj_flow[0]
        for s in range(S + 1):
            tau = float(s) / float(S)
            out[s] = (1.0 - tau) * Zf + tau * X0_base + (traj_flow[s] - X0_base)
        g_eff = self.recommended_shoot_gain if shoot_gain is None else float(shoot_gain)
        if g_eff > 0.0 and self.anchor_target is not None and self.manifold_dim is not None:
            X1_c, _, _ = self.shoot_conormal_bvp(Zf, X1_init=traj_flow[-1], mids_init=mids, shoot_gain=g_eff)
            corr = X1_c - traj_flow[-1]
            for s in range(S + 1):
                tau = float(s) / float(S)
                out[s] = out[s] + (tau ** 2) * corr
        return out

    def forward(
        self,
        Z0: np.ndarray,
        *,
        transverse_shoot_gain: Optional[float] = None,
        source_cov: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        Zf = np.asarray(Z0, dtype=np.float64)
        single = Zf.ndim == 1
        if single:
            Zf = Zf[None, :]
        traj, mids = self.forward_trajectory(Zf)
        X1 = traj[-1]
        g_eff = self.recommended_shoot_gain if transverse_shoot_gain is None else float(transverse_shoot_gain)
        if g_eff > 0.0 and self.anchor_target is not None and self.manifold_dim is not None:
            X1, _, _ = self.shoot_conormal_bvp(Zf, X1_init=X1, mids_init=mids, shoot_gain=g_eff, source_cov=source_cov)
        return X1[0] if single else X1

    def inverse(self, X1: np.ndarray) -> np.ndarray:
        Xf = np.asarray(X1, dtype=np.float64)
        single = Xf.ndim == 1
        if single:
            Xf = Xf[None, :]
        dt = -1.0 / float(self.n_steps)
        cur = Xf.copy()
        for s in range(self.n_steps - 1, -1, -1):
            cur, _ = self._midpoint_step(cur, s, dt=dt)
        Z0 = self._invert_base(cur)
        return Z0[0] if single else Z0

    def jacobian_and_det(self, Z0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Zf = np.asarray(Z0, dtype=np.float64)
        if Zf.ndim == 1:
            Zf = Zf[None, :]
        _, mids = self.forward_trajectory(Zf)
        N = Zf.shape[0]
        dt = 1.0 / float(self.n_steps)
        eye = np.eye(self.k_dim, dtype=np.float64)[None, :, :]
        Jac = np.repeat(self.T_base[None, :, :], N, axis=0)
        for s in range(self.n_steps):
            _, J_s, _ = self._velocity_and_jac(mids[s], s)
            rhs = np.matmul(eye + 0.5 * dt * J_s, Jac)
            Jac = np.linalg.solve(eye - 0.5 * dt * J_s, rhs)
        return Jac, np.linalg.det(Jac)

    def backward_costates(self, mids: np.ndarray, P1: np.ndarray, *, control_cost_r: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        S, N, K = mids.shape
        dt = 1.0 / float(S)
        eye = np.eye(K, dtype=np.float64)[None, :, :]
        P = np.empty((S + 1, N, K), dtype=np.float64)
        Pi = np.empty((S, N, K), dtype=np.float64)
        P[S] = P1
        p_next = P1
        r_c = float(control_cost_r)
        for s in range(S - 1, -1, -1):
            _, J_s, Phi_s = self._velocity_and_jac(mids[s], s)
            U_s = self.U_steps[s]
            JT = np.swapaxes(J_s, 1, 2)
            if r_c > 0.0:
                u_val = Phi_s @ U_s.T
                J_u = J_s - self.L_0[None, :, :]
                g_ms = r_c * np.einsum("nk,nkd->nd", u_val, J_u)
            else:
                g_ms = 0.0
            rhs_p = p_next - 0.5 * dt * g_ms
            pi_s = np.linalg.solve(eye - 0.5 * dt * JT, rhs_p[:, :, None])[:, :, 0]
            p_s = np.matmul(eye + 0.5 * dt * JT, pi_s[:, :, None])[:, :, 0] - 0.5 * dt * g_ms
            Pi[s] = pi_s
            P[s] = p_s
            p_next = p_s
        return P, Pi

    def shoot_conormal_bvp(
        self,
        Z0: np.ndarray,
        *,
        X1_init: Optional[np.ndarray] = None,
        mids_init: Optional[np.ndarray] = None,
        shoot_gain: float = 0.50,
        source_cov: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        Zf = np.asarray(Z0, dtype=np.float64)
        if Zf.ndim == 1:
            Zf = Zf[None, :]
        if self.anchor_target is None or self.manifold_dim is None or self.k_dim <= 1:
            traj, _ = self.forward_trajectory(Zf)
            return traj[-1], np.zeros_like(Zf), 90.0

        if X1_init is None or mids_init is None:
            traj, mids = self.forward_trajectory(Zf)
            X1 = traj[-1]
        else:
            X1, mids = X1_init, mids_init

        foot, tangents, P_norms = estimate_osculating_monge_patch(self.anchor_target, X1, manifold_dim=self.manifold_dim)
        delta_p1 = -np.einsum("nkd,nd->nk", P_norms, X1 - foot)

        tang_proj = np.einsum("nkd,nk->nd", tangents, delta_p1)
        nrm_dp = np.linalg.norm(delta_p1, axis=1)
        valid = nrm_dp > 1e-12
        if np.any(valid):
            cos_t = np.linalg.norm(tang_proj[valid], axis=1) / nrm_dp[valid]
            mean_ang_deg = float(np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0))).mean())
        else:
            mean_ang_deg = 90.0

        g = float(np.clip(shoot_gain, 0.0, 1.0))
        if g <= 0.0:
            return X1, delta_p1, mean_ang_deg

        P_corr, _ = self.backward_costates(mids, delta_p1, control_cost_r=0.0)
        Sig_a = np.eye(self.k_dim, dtype=np.float64) if source_cov is None else np.asarray(source_cov, dtype=np.float64)
        tr_scale = float(np.trace(Sig_a)) / float(max(self.k_dim, 1))
        Sig_norm = Sig_a / max(tr_scale, 1e-8)

        dX0 = 0.20 * g * (P_corr[0] @ Sig_norm.T)
        Z0_shot = Zf + dX0 @ self.T_base_inv.T
        X1_flow = self.forward_trajectory(Z0_shot)[0][-1]
        foot2, _, P_norms2 = estimate_osculating_monge_patch(self.anchor_target, X1_flow, manifold_dim=self.manifold_dim)
        normal_res = np.einsum("nkd,nd->nk", P_norms2, X1_flow - foot2)
        return X1_flow - g * normal_res, delta_p1, mean_ang_deg

    def bolza_action(self, Z0: np.ndarray, X1_target: np.ndarray, *, control_cost_r: float = 0.08, reg_u: float = 5e-3) -> float:
        traj, mids = self.forward_trajectory(Z0)
        err = traj[-1] - X1_target
        term_cost = 0.5 * float(np.mean(np.sum((err @ self.Q_terminal) * err, axis=1)))
        dt = 1.0 / float(self.n_steps)
        run_cost = 0.0
        for s in range(self.n_steps):
            Phi_s, _ = _lie_harmonic_features_and_jac(mids[s], self.omegas)
            u_eval = Phi_s @ self.U_steps[s].T
            run_cost += dt * 0.5 * (
                float(control_cost_r) * float(np.mean(np.sum(u_eval ** 2, axis=1)))
                + float(reg_u) * float(np.sum(self.U_steps[s] ** 2))
            )
        return term_cost + run_cost

    @classmethod
    def _solve_pmp_given_hyperparams(
        cls,
        Z0: np.ndarray,
        X1: np.ndarray,
        T_base: np.ndarray,
        b_base: np.ndarray,
        *,
        n_steps: int,
        omegas: Sequence[float],
        Q_terminal: Optional[np.ndarray],
        control_cost_r: float,
        reg_u: float,
        max_iter: int,
        anchor_target: Optional[np.ndarray],
        manifold_dim: Optional[int],
        time_smooth_basis: bool = True,
    ) -> "PontryaginManifoldFlow":
        N, K = Z0.shape
        M = 1 + K * (1 + 2 * len(omegas))
        flow = cls(
            k_dim=K,
            L_0=np.zeros((K, K), dtype=np.float64),
            U_steps=np.zeros((int(n_steps), K, M), dtype=np.float64),
            omegas=omegas,
            Q_terminal=Q_terminal,
            anchor_target=X1.copy() if anchor_target is None else anchor_target,
            manifold_dim=manifold_dim,
            T_base=T_base,
            b_base=b_base,
        )
        cur_J = flow.bolza_action(Z0, X1, control_cost_r=control_cost_r, reg_u=reg_u)
        flow.action_history_.append(cur_J)

        r_eff = max(float(control_cost_r), 1e-5)
        eye_M = np.eye(M, dtype=np.float64)
        taus = (np.arange(n_steps, dtype=np.float64) + 0.5) / float(n_steps) - 0.5

        for _ in range(max_iter):
            traj, mids = flow.forward_trajectory(Z0)
            P1 = -((traj[-1] - X1) @ flow.Q_terminal.T)
            _, Pi = flow.backward_costates(mids, P1, control_cost_r=r_eff)

            U_cand = np.empty_like(flow.U_steps)
            for s in range(flow.n_steps):
                Phi_s, _ = _lie_harmonic_features_and_jac(mids[s], flow.omegas)
                G_phi = (Phi_s.T @ Phi_s) / float(N) + (float(reg_u) / r_eff) * eye_M
                rhs = (Pi[s].T @ Phi_s) / (float(N) * r_eff)
                U_star_s = np.linalg.solve(G_phi, rhs.T).T
                s_nrm = float(np.linalg.norm(U_star_s, ord=2))
                if s_nrm > 1.8:
                    U_star_s = U_star_s * (1.8 / s_nrm)
                U_cand[s] = U_star_s

            if time_smooth_basis and flow.n_steps >= 3:
                U_mean = U_cand.mean(axis=0, keepdims=True)
                denom_t = max(float(np.sum(taus ** 2)), 1e-8)
                U_slope = np.sum(U_cand * taus[:, None, None], axis=0, keepdims=True) / denom_t
                U_cand = U_mean + taus[:, None, None] * U_slope

            U_prev = flow.U_steps.copy()
            improved = False
            for alpha in (1.0, 0.55, 0.30, 0.15, 0.06):
                flow.U_steps = (1.0 - alpha) * U_prev + alpha * U_cand
                cand_J = flow.bolza_action(Z0, X1, control_cost_r=control_cost_r, reg_u=reg_u)
                if cand_J <= cur_J - 1e-10:
                    cur_J = cand_J
                    flow.action_history_.append(cur_J)
                    improved = True
                    break
            if not improved:
                flow.U_steps = U_prev
                break

        return flow

    @classmethod
    def fit_pontryagin(
        cls,
        X0_train: np.ndarray,
        X1_train: np.ndarray,
        *,
        n_steps: int = 8,
        omegas: Sequence[float] = (0.65, 1.30),
        Q_terminal: Optional[np.ndarray] = None,
        control_cost_r: Optional[float] = None,
        reg_u: float = 5e-3,
        max_iter: int = 16,
        anchor_target: Optional[np.ndarray] = None,
        manifold_dim: Optional[int] = None,
        auto_tune_cv: bool = True,
    ) -> "PontryaginManifoldFlow":
        Z0 = np.asarray(X0_train, dtype=np.float64)
        X1 = np.asarray(X1_train, dtype=np.float64)
        if Z0.shape != X1.shape or Z0.ndim != 2:
            raise ValueError(f"X0_train {Z0.shape} and X1_train {X1.shape} must have matching 2D shape (N, K).")
        N, K = Z0.shape

        if not auto_tune_cv or control_cost_r is not None or N < 12:
            T_b, b_b = _fit_diffeomorphic_affine_base(Z0, X1, reg=0.10)
            r_use = 0.08 if control_cost_r is None else float(control_cost_r)
            return cls._solve_pmp_given_hyperparams(
                Z0, X1, T_b, b_b,
                n_steps=n_steps, omegas=omegas, Q_terminal=Q_terminal,
                control_cost_r=r_use, reg_u=reg_u, max_iter=max_iter,
                anchor_target=anchor_target, manifold_dim=manifold_dim,
                time_smooth_basis=(control_cost_r is None),
            )

        fa, fb = np.arange(0, N, 2), np.arange(1, N, 2)
        candidates_r = (0.025, 0.08, 0.30, 1.50, 50.0)
        shoot_candidates = (0.0, 0.25, 0.55) if (manifold_dim is not None and K > 1) else (0.0,)

        best_val_mse = float("inf")
        best_cfg = (0.10, 50.0, 0.0)

        for base_reg in (0.03, 0.14, 0.40):
            for r_cand in candidates_r:
                reg_eff = max(float(reg_u), 0.12 * r_cand * float(K) / float(max(N, 1)))
                errs_by_g = {g_s: [] for g_s in shoot_candidates}
                for fit_i, val_i in ((fa, fb), (fb, fa)):
                    Tb_f, bb_f = _fit_diffeomorphic_affine_base(Z0[fit_i], X1[fit_i], reg=base_reg)
                    fl_f = cls._solve_pmp_given_hyperparams(
                        Z0[fit_i], X1[fit_i], Tb_f, bb_f,
                        n_steps=n_steps, omegas=omegas, Q_terminal=Q_terminal,
                        control_cost_r=r_cand, reg_u=reg_eff, max_iter=max_iter,
                        anchor_target=X1[fit_i], manifold_dim=manifold_dim, time_smooth_basis=True,
                    )
                    for g_s in shoot_candidates:
                        pred_v = fl_f.forward(Z0[val_i], transverse_shoot_gain=g_s)
                        errs_by_g[g_s].append(float(np.mean((pred_v - X1[val_i]) ** 2)))
                for g_s, ms_list in errs_by_g.items():
                    v_mse = float(np.mean(ms_list))
                    if v_mse < best_val_mse:
                        best_val_mse = v_mse
                        best_cfg = (base_reg, r_cand, g_s)

        best_breg, best_r, best_g = best_cfg
        reg_final = max(float(reg_u), 0.12 * best_r * float(K) / float(max(N, 1)))
        T_b, b_b = _fit_diffeomorphic_affine_base(Z0, X1, reg=best_breg)
        flow = cls._solve_pmp_given_hyperparams(
            Z0, X1, T_b, b_b,
            n_steps=n_steps, omegas=omegas, Q_terminal=Q_terminal,
            control_cost_r=best_r, reg_u=reg_final, max_iter=max_iter,
            anchor_target=X1.copy() if anchor_target is None else anchor_target,
            manifold_dim=manifold_dim, time_smooth_basis=True,
        )
        flow.recommended_shoot_gain = best_g
        return flow


class PontryaginTransverseAtlas:
    """Multi-LLM Atlas combining Zero-PCA `Eq1ExternalGlassesBank` with Symplectic Pontryagin Diffeomorphisms."""

    def __init__(
        self,
        glasses_bank: Eq1ExternalGlassesBank,
        to_hub_flows: Mapping[str, PontryaginManifoldFlow],
        *,
        manifold_dim: Optional[int] = None,
    ) -> None:
        self.glasses_bank = glasses_bank
        self.to_hub_flows: Dict[str, PontryaginManifoldFlow] = dict(to_hub_flows)
        self.manifold_dim = manifold_dim

    @property
    def observer_names(self) -> Tuple[str, ...]:
        return self.glasses_bank.observer_names

    @staticmethod
    def _info_gain_matrix(info_matrix: np.ndarray, *, deattenuate: float = 0.55, inverse: bool = False) -> np.ndarray:
        F = 0.5 * (info_matrix + info_matrix.T)
        ev, Q = np.linalg.eigh(F)
        ev_pos = np.maximum(ev, 0.0)
        gain = (1.0 + ev_pos) / (ev_pos + 0.35)
        blend = 1.0 + float(deattenuate) * (np.minimum(gain, 2.2) - 1.0)
        diag_sc = (1.0 / blend) if inverse else blend
        return (Q * diag_sc[None, :]) @ Q.T

    def extract_transverse_chart(self, name: str, H: np.ndarray, *, deattenuate: float = 0.55) -> np.ndarray:
        p = self.glasses_bank.prescriptions[name]
        H_clean = self.glasses_bank.scrub_drift_native(name, H, strength=1.0)
        s_solo = self.glasses_bank.encode_solo(name, H_clean)
        if deattenuate <= 0.0:
            return s_solo
        M_deatt = self._info_gain_matrix(p.info_matrix, deattenuate=deattenuate, inverse=False)
        return s_solo @ M_deatt.T

    def encode_hub_pontryagin(self, name: str, H: np.ndarray, *, transverse_shoot_gain: Optional[float] = None) -> np.ndarray:
        z_m = self.extract_transverse_chart(name, H)
        p = self.glasses_bank.prescriptions[name]
        return self.to_hub_flows[name].forward(z_m, transverse_shoot_gain=transverse_shoot_gain, source_cov=p.post_cov_solo)

    def map_manifold_coords(
        self, src_name: str, dst_name: str, Z_src: np.ndarray, *, transverse_shoot_gain: Optional[float] = 0.0
    ) -> np.ndarray:
        if src_name == dst_name:
            return np.asarray(Z_src, dtype=np.float64).copy()
        p_src = self.glasses_bank.prescriptions[src_name]
        z_hub = self.to_hub_flows[src_name].forward(Z_src, transverse_shoot_gain=transverse_shoot_gain, source_cov=p_src.post_cov_solo)
        return self.to_hub_flows[dst_name].inverse(z_hub)

    def translate_ambient(
        self, src_name: str, dst_name: str, H_src: np.ndarray, *, transverse_shoot_gain: Optional[float] = None
    ) -> np.ndarray:
        z_src = self.extract_transverse_chart(src_name, H_src)
        z_dst = self.map_manifold_coords(src_name, dst_name, z_src, transverse_shoot_gain=transverse_shoot_gain)
        p_dst = self.glasses_bank.prescriptions[dst_name]
        M_inv = self._info_gain_matrix(p_dst.info_matrix, deattenuate=0.55, inverse=True)
        s_dst = z_dst @ M_inv.T
        if s_dst.ndim == 1:
            return p_dst.mu_native + s_dst @ p_dst.A_native.T
        return p_dst.mu_native[None, :] + s_dst @ p_dst.A_native.T

    def audit_transversality(self, src_name: str, dst_name: str, H_src_eval: np.ndarray) -> TransversalityAudit:
        p_src = self.glasses_bank.prescriptions[src_name]
        p_dst = self.glasses_bank.prescriptions[dst_name]
        flow_src = self.to_hub_flows[src_name]

        z_src = self.extract_transverse_chart(src_name, H_src_eval)
        if p_src.U_drift_native.shape[1] > 0:
            W_eff = p_src.W_solo - (p_src.W_solo @ p_src.U_drift_native) @ p_src.U_drift_native.T
            leak = np.linalg.norm(W_eff @ p_src.U_drift_native) / max(float(np.linalg.norm(W_eff)), 1e-12)
            init_ang = float(np.degrees(np.arccos(np.clip(leak, 0.0, 1.0))))
        else:
            init_ang = 90.0

        _, _, term_ang = flow_src.shoot_conormal_bvp(z_src, shoot_gain=0.5, source_cov=p_src.post_cov_solo)

        ev_d, Q_d = np.linalg.eigh(0.5 * (p_dst.info_matrix + p_dst.info_matrix.T))
        null_mask = ev_d <= 1e-6
        if np.any(null_mask):
            V_null = Q_d[:, null_mask]
            P1_test = z_src @ flow_src.Q_terminal.T
            proj_n = np.linalg.norm(P1_test @ V_null) / max(float(np.linalg.norm(P1_test)), 1e-12)
            null_ang = float(np.degrees(np.arccos(np.clip(proj_n, 0.0, 1.0))))
        else:
            null_ang = 90.0

        _, dets_src = flow_src.jacobian_and_det(z_src)
        z_dst = self.map_manifold_coords(src_name, dst_name, z_src, transverse_shoot_gain=0.0)
        z_roundtrip = self.map_manifold_coords(dst_name, src_name, z_dst, transverse_shoot_gain=0.0)
        cyc_rms = float(np.sqrt(np.mean((z_roundtrip - z_src) ** 2)))

        W_n = p_src.W_solo / np.maximum(np.linalg.norm(p_src.W_solo, axis=1, keepdims=True), 1e-12)
        A_n = p_src.A_native / np.maximum(np.linalg.norm(p_src.A_native, axis=0, keepdims=True), 1e-12)
        sv = np.linalg.svd(W_n @ A_n, compute_uv=False)

        return TransversalityAudit(
            initial_drift_angle_deg=init_ang,
            terminal_tangent_angle_deg=term_ang,
            terminal_null_angle_deg=null_ang,
            min_jacobian_det=float(np.min(dets_src)),
            max_jacobian_det=float(np.max(dets_src)),
            min_fiber_transversality_sin=float(np.min(sv)),
            cycle_consistency_rms=cyc_rms,
        )

    @classmethod
    def fit_from_aligned_views(
        cls,
        views: Mapping[str, np.ndarray],
        *,
        k_shared: int = 16,
        groups: Optional[Sequence[str]] = None,
        glasses_bank: Optional[Eq1ExternalGlassesBank] = None,
        n_steps: int = 8,
        omegas: Sequence[float] = (0.65, 1.30),
        control_cost_r: Optional[float] = None,
        reg_u: float = 5e-3,
        max_iter: int = 16,
        manifold_dim: Optional[int] = None,
    ) -> "PontryaginTransverseAtlas":
        bank = (
            Eq1ExternalGlassesBank.fit_zero_pca(views, k_shared=k_shared, train_groups=groups)
            if glasses_bank is None
            else glasses_bank
        )
        Z_per_m: Dict[str, np.ndarray] = {}
        k = bank.k_shared
        info_sum = np.zeros((k, k), dtype=np.float64)
        first_arr = next(iter(views.values()))
        rhs_sum = np.zeros((len(first_arr), k), dtype=np.float64)

        temp_atlas = cls(bank, {}, manifold_dim=manifold_dim)
        for nm, H in views.items():
            p = bank.prescriptions[nm]
            zm = temp_atlas.extract_transverse_chart(nm, H)
            Z_per_m[nm] = zm
            F_m = 0.5 * (p.info_matrix + p.info_matrix.T) + 0.1 * np.eye(k, dtype=np.float64)
            info_sum = info_sum + F_m
            rhs_sum = rhs_sum + (zm @ F_m.T)

        Z_hub = np.linalg.solve(info_sum, rhs_sum.T).T
        m_dim = manifold_dim if manifold_dim is not None else max(1, min(k - 1, k // 2))

        flows: Dict[str, PontryaginManifoldFlow] = {}
        for nm in bank.observer_names:
            p = bank.prescriptions[nm]
            F_norm = 0.5 * (p.info_matrix + p.info_matrix.T)
            tr_f = float(np.trace(F_norm)) / float(max(k, 1))
            Q_term = (F_norm / max(tr_f, 1e-6)) + 0.25 * np.eye(k, dtype=np.float64)
            flows[nm] = PontryaginManifoldFlow.fit_pontryagin(
                Z_per_m[nm], Z_hub,
                n_steps=n_steps, omegas=omegas, Q_terminal=Q_term,
                control_cost_r=control_cost_r, reg_u=reg_u, max_iter=max_iter,
                auto_tune_cv=(control_cost_r is None), anchor_target=Z_hub, manifold_dim=m_dim,
            )
        return cls(bank, flows, manifold_dim=m_dim)

    def save_npz(self, path: Union[str, Path], *, fp16: bool = True) -> Path:
        names = list(self.observer_names)
        if not names or names[0] not in self.to_hub_flows:
            raise ValueError("Cannot save an empty PontryaginTransverseAtlas without fitted observer flows.")
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        dt = np.float16 if fp16 else np.float32
        first_flow = self.to_hub_flows[names[0]]
        meta = {
            "k_shared": self.glasses_bank.k_shared,
            "names": names,
            "fp16": bool(fp16),
            "n_steps": first_flow.n_steps,
            "omegas": list(first_flow.omegas),
            "manifold_dim": self.manifold_dim,
            "shoot_gains": [self.to_hub_flows[nm].recommended_shoot_gain for nm in names],
        }
        arrays: Dict[str, Any] = {"meta_json": np.array(json.dumps(meta))}
        if first_flow.anchor_target is not None:
            anc = first_flow.anchor_target
            if len(anc) > 256:
                anc = anc[np.linspace(0, len(anc) - 1, 256, dtype=int)]
            arrays["hub_anchor"] = anc.astype(np.float32)

        for idx, nm in enumerate(names):
            p = self.glasses_bank.prescriptions[nm]
            fl = self.to_hub_flows[nm]
            arrays[f"m{idx}_mu"] = p.mu_native.astype(dt)
            arrays[f"m{idx}_W_solo"] = p.W_solo.astype(dt)
            arrays[f"m{idx}_A_native"] = p.A_native.astype(dt)
            arrays[f"m{idx}_post_cov"] = p.post_cov_solo.astype(np.float32)
            arrays[f"m{idx}_info"] = p.info_matrix.astype(np.float32)
            arrays[f"m{idx}_U_drift"] = p.U_drift_native.astype(dt)
            arrays[f"m{idx}_L0"] = fl.L_0.astype(np.float32)
            arrays[f"m{idx}_U_steps"] = fl.U_steps.astype(np.float32)
            arrays[f"m{idx}_Q_term"] = fl.Q_terminal.astype(np.float32)
            arrays[f"m{idx}_T_base"] = fl.T_base.astype(np.float32)
            arrays[f"m{idx}_b_base"] = fl.b_base.astype(np.float64).astype(np.float32)

        np.savez_compressed(out_p, **arrays)
        return out_p

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "PontryaginTransverseAtlas":
        with np.load(Path(path), allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"].item()))
            k = int(meta["k_shared"])
            omegas = tuple(float(w) for w in meta["omegas"])
            m_dim = meta.get("manifold_dim")
            shoot_gains = meta.get("shoot_gains", [0.0] * len(meta["names"]))
            anc = d["hub_anchor"].astype(np.float64) if "hub_anchor" in d else None

            presc: Dict[str, ObserverPrescription] = {}
            flows: Dict[str, PontryaginManifoldFlow] = {}
            for idx, nm in enumerate(meta["names"]):
                mu = d[f"m{idx}_mu"].astype(np.float64)
                presc[nm] = ObserverPrescription(
                    name=nm,
                    d_native=int(mu.shape[0]),
                    k_shared=k,
                    mu_native=mu,
                    W_solo=d[f"m{idx}_W_solo"].astype(np.float64),
                    A_native=d[f"m{idx}_A_native"].astype(np.float64),
                    post_cov_solo=d[f"m{idx}_post_cov"].astype(np.float64),
                    info_matrix=d[f"m{idx}_info"].astype(np.float64),
                    U_drift_native=d[f"m{idx}_U_drift"].astype(np.float64),
                )
                flows[nm] = PontryaginManifoldFlow(
                    k_dim=k,
                    L_0=d[f"m{idx}_L0"].astype(np.float64),
                    U_steps=d[f"m{idx}_U_steps"].astype(np.float64),
                    omegas=omegas,
                    Q_terminal=d[f"m{idx}_Q_term"].astype(np.float64),
                    anchor_target=anc,
                    manifold_dim=m_dim,
                    T_base=d[f"m{idx}_T_base"].astype(np.float64),
                    b_base=d[f"m{idx}_b_base"].astype(np.float64),
                    recommended_shoot_gain=float(shoot_gains[idx]),
                )
        return cls(Eq1ExternalGlassesBank(presc, k_shared=k), flows, manifold_dim=m_dim)
