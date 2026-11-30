"""Curved-Manifold Core, ModelLayerViews, ChartPlan, ManifoldSheet, and ImagePerceiver (`statedrive.manifold`).

Provides the complete curved-manifold steering, perception, and multi-axis chart mixing algebra:
  1. `SharedCore` & `FactorisedCore`:
     - `RealNVPFlow` chart prior `p_phi(u)` on `R^d`,
     - Smooth immersion `s = G_theta(u)` (`curved` GELU MLP + skip, `additive_arcs`, or `linear`) into `R^K`,
     - Exact analytical Jacobian `J_G(u)` and Riemannian pullback metric `g(u) = J_G(u)^T J_G(u)`,
     - Content-invariance subspace `content_basis` (`v_phon` phonemes in speech, lexemes in text, 3D geometry/Sobel in vision),
     - `ChartDirection` bank and `BiorthogonalDialBank` (`W^T D_bio = I_m`).
  2. `ModelLayerViews` & `fit_model_layer_views`:
     - Per-layer generative view layouts `{mu_l, A_l}`, Woodbury private covariance `{B_l, diag_var_l}`,
     - Dynamics nullspace `dyn_basis[l]`, PoE chart encoder `encode_chart`, and unbiased Gauss-Markov WLS reader `read_shared_wls`.
  3. `ChartPlan`, `suggest_chart_ortho_mode`, & `compile_chart_plan`:
     - Composes all active axes inside intrinsic chart space `R^d` BEFORE evaluating `G_theta(u)` once per step,
     - Supports `ortho_mode='auto' | 'symmetric' | 'sequential' | 'none'` under the Riemannian `'pullback'`,
       `'mahalanobis'`, or `'euclidean'` chart metric,
     - Protects `content_basis` and exact view layer-pullback pins (`layer_pullback_subspace`),
     - Clamps extreme chart coordinates along curved high-density support via `FlowManifoldGuard`.
  4. `ManifoldSheet`, `fit_manifold_sheet`, `calibrate_sheet_delta`, `direction_sheet_delta`:
     - Autoencoder coordinate sheets (`.sheet.pt`) with per-layer closed-loop planar rotation vs. trajectory shift.
  5. `ImagePerceiver` & `sobel_edge_correlation`:
     - Perceived `(c_norm, u_patch)` decomposition for reference-image mood/lighting extraction without subject leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F

from .calibrate import LayerStats, late_step_schedule, stats_from_direction
from .linalg import SubspaceOT, dynamics_nullspace, orthonormal_basis, project_off, r2_score, ridge_regression
from .steering import FeedbackRegime, NormRegime


def _sym_pow(M: np.ndarray, p: float, eps: float = 1e-6) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (M + M.T))
    vals = np.maximum(vals, eps) ** p
    return (vecs * vals) @ vecs.T


def subspace_basis(dirs: Sequence[np.ndarray], tol: float = 1e-4) -> np.ndarray:
    """Orthonormalize a non-empty sequence of 1-D direction vectors into a `(k, d)` float32 basis."""
    mat = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in dirs], axis=0)
    _, s, vt = np.linalg.svd(mat, full_matrices=False)
    thresh = float(tol) * float(s[0]) if (len(s) and s[0] > 0) else float(tol)
    keep = s > thresh
    return vt[keep].astype(np.float32) if np.any(keep) else vt[:1].astype(np.float32)


def clamp_corridor_torch(
    rows: torch.Tensor,
    d: torch.Tensor,
    base: float,
    size: float,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    strength: float = 1.0,
) -> torch.Tensor:
    """Keep projection along unit `d` inside normalized corridor `[lo, hi]` via norm-preserving rotation."""
    if lo is None and hi is None:
        return rows
    wd = torch.float64 if rows.dtype == torch.float64 else torch.float32
    rf = rows.to(wd)
    df = d.to(device=rf.device, dtype=wd)
    sz = max(float(size), 1e-12)
    lvl = (rf @ df - float(base)) / sz
    target = lvl
    out_mask = torch.zeros_like(lvl, dtype=torch.bool)
    if lo is not None:
        low_mask = lvl < float(lo)
        target = torch.where(low_mask, lvl + float(strength) * (float(lo) - lvl), target)
        out_mask = out_mask | low_mask
    if hi is not None:
        high_mask = lvl > float(hi)
        target = torch.where(high_mask, lvl + float(strength) * (float(hi) - lvl), target)
        out_mask = out_mask | high_mask
    if not bool(out_mask.any()):
        return rows
    r_par = rf @ df
    norm = rf.norm(dim=-1)
    lim = 0.99 * norm
    t_par = (float(base) + target * sz).clamp(-lim, lim)
    r_perp = rf - r_par[:, None] * df[None, :]
    perp_norm = r_perp.norm(dim=-1)
    t_perp = torch.sqrt((norm * norm - t_par * t_par).clamp(min=0.0))
    scale = torch.where(perp_norm > 1e-7, t_perp / perp_norm.clamp(min=1e-7), torch.zeros_like(perp_norm))
    rotated = t_par[:, None] * df[None, :] + scale[:, None] * r_perp
    return torch.where(out_mask[:, None], rotated, rf).to(rows.dtype)


def detect_sink_mask(rows: torch.Tensor, sink_mult: float = 2.5) -> torch.Tensor:
    if rows.shape[0] < 3 or sink_mult <= 0.0:
        return torch.zeros(rows.shape[0], dtype=torch.bool, device=rows.device)
    norms = rows.float().norm(dim=-1)
    med = torch.median(norms).clamp(min=1e-8)
    return norms > (float(sink_mult) * med)


def apply_layer_displacement(
    rows: torch.Tensor,
    dh: torch.Tensor,
    *,
    feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT,
    norm_regime: NormRegime = NormRegime.RADIAL_AMPLITUDE,
    layer_baseline: Optional[torch.Tensor] = None,
    floor: bool = False,
    band: float = 0.0,
    pull: float = 1.0,
    sink_mult: float = 2.5,
) -> torch.Tensor:
    """Apply decoded layer displacement `dh` `(N, D_l)` to `rows` `(N, D_l)` under `(feedback_regime, norm_regime)`."""
    rf = rows.float()
    df = dh.float()
    sz = df.norm(dim=-1)
    active = sz > 1e-8
    if not bool(active.any()):
        return rows

    sink_mask = (
        detect_sink_mask(rf, sink_mult=sink_mult)
        if norm_regime == NormRegime.SINK_AWARE_SPHERICAL
        else torch.zeros(rf.shape[0], dtype=torch.bool, device=rf.device)
    )
    use_spherical = norm_regime in (NormRegime.SPHERICAL, NormRegime.SINK_AWARE_SPHERICAL)

    if feedback_regime == FeedbackRegime.CLOSED_LOOP and layer_baseline is not None:
        v_hat = df / sz[:, None].clamp(min=1e-8)
        vm_l = layer_baseline.to(rf.device, torch.float32)
        if vm_l.ndim == 1:
            vm_l = vm_l[None, :]
        r_par = (rf * v_hat).sum(dim=-1)
        b_par = (vm_l * v_hat).sum(dim=-1)
        gap = (b_par + sz) - r_par
        if band > 0.0:
            lim_b = float(band) * sz
            gap = gap - torch.clamp(gap, min=-lim_b, max=lim_b)
        if floor:
            gap = gap.clamp(min=0.0)
        if float(pull) < 1.0:
            gap = float(pull) * gap
        gap = torch.clamp(gap, min=-sz, max=sz)

        if use_spherical:
            norm = rf.norm(dim=-1)
            lim = 0.99 * norm
            t_par = torch.clamp(r_par + gap, min=-lim, max=lim)
            r_perp = rf - r_par[:, None] * v_hat
            perp_norm = r_perp.norm(dim=-1)
            t_perp = torch.sqrt((norm * norm - t_par * t_par).clamp(min=0.0))
            scale = torch.where(perp_norm > 1e-7, t_perp / perp_norm.clamp(min=1e-7), torch.zeros_like(perp_norm))
            moved = t_par[:, None] * v_hat + scale[:, None] * r_perp
        else:
            moved = rf + gap[:, None] * v_hat
    else:
        eff_df = float(pull) * df if float(pull) < 1.0 else df
        if use_spherical:
            eff_sz = eff_df.norm(dim=-1)
            v_hat = eff_df / eff_sz[:, None].clamp(min=1e-8)
            r_par = (rf * v_hat).sum(dim=-1)
            norm = rf.norm(dim=-1)
            lim = 0.99 * norm
            t_par = torch.clamp(r_par + eff_sz, min=-lim, max=lim)
            r_perp = rf - r_par[:, None] * v_hat
            perp_norm = r_perp.norm(dim=-1)
            t_perp = torch.sqrt((norm * norm - t_par * t_par).clamp(min=0.0))
            scale = torch.where(perp_norm > 1e-7, t_perp / perp_norm.clamp(min=1e-7), torch.zeros_like(perp_norm))
            moved = t_par[:, None] * v_hat + scale[:, None] * r_perp
        else:
            moved = rf + eff_df

    apply_mask = active & (~sink_mask)
    out = torch.where(apply_mask[:, None], moved, rf)
    return out.to(rows.dtype)


# ---------------------------------------------------------------------------
# 1. Normalizing Flow Prior, Additive Arcs, & FlowManifoldGuard
# ---------------------------------------------------------------------------


class RealNVPFlow(nn.Module):
    """Conditional or unconditional RealNVP normalizing flow on chart `R^d`."""

    def __init__(self, dim: int, cond_dim: int = 0, hidden: int = 128, n_layers: int = 4):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive.")
        self.dim = int(dim)
        self.cond_dim = int(cond_dim)
        self.n_layers = int(n_layers)
        masks = []
        for i in range(self.n_layers):
            m = torch.zeros(self.dim)
            if self.dim > 1:
                m[i % 2 :: 2] = 1.0
                if m.sum() == 0 or m.sum() == self.dim:
                    m[: self.dim // 2] = 1.0
                    m[self.dim // 2 :] = 0.0
                    if i % 2 == 1:
                        m = 1.0 - m
            masks.append(m)
        self.register_buffer("masks", torch.stack(masks))
        in_d = self.dim + self.cond_dim
        self.nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_d, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, 2 * self.dim),
                )
                for _ in range(self.n_layers)
            ]
        )
        for net in self.nets:
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)

    def forward_to_base(self, z: torch.Tensor, cond: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        u = z
        logdet = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        for i, net in enumerate(self.nets):
            mask = self.masks[i]
            u_masked = u * mask
            inp = u_masked if cond is None else torch.cat([u_masked, cond], dim=-1)
            s_raw, t = net(inp).chunk(2, dim=-1)
            s = 1.5 * torch.tanh(s_raw) * (1.0 - mask)
            t = t * (1.0 - mask)
            u = u_masked + (1.0 - mask) * (u * torch.exp(s) + t)
            logdet = logdet + s.sum(dim=-1)
        return u, logdet

    def inverse_from_base(self, u: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = u
        for i in reversed(range(self.n_layers)):
            mask = self.masks[i]
            z_masked = z * mask
            inp = z_masked if cond is None else torch.cat([z_masked, cond], dim=-1)
            s_raw, t = self.nets[i](inp).chunk(2, dim=-1)
            s = 1.5 * torch.tanh(s_raw) * (1.0 - mask)
            t = t * (1.0 - mask)
            z = z_masked + (1.0 - mask) * ((z - t) * torch.exp(-s))
        return z

    def log_prob(self, z: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        u, logdet = self.forward_to_base(z, cond=cond)
        lp_base = -0.5 * (u.pow(2).sum(dim=-1) + self.dim * math.log(2.0 * math.pi))
        return lp_base + logdet


class AdditiveArcMap(nn.Module):
    """Sum of `q` low-dimensional smooth scalar arcs: `sum_{j=1}^q C_j gamma_j(u_j)`."""

    def __init__(self, q_vars: int, k_ambient: int, arc_rank: int = 4, hidden: int = 32):
        super().__init__()
        self.q_vars = int(q_vars)
        self.k_ambient = int(k_ambient)
        self.arcs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(1, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, arc_rank),
                )
                for _ in range(self.q_vars)
            ]
        )
        self.layouts = nn.Parameter(torch.randn(self.q_vars, arc_rank, self.k_ambient) * (0.2 / math.sqrt(arc_rank)))
        self.skip = nn.Linear(self.q_vars, self.k_ambient)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        arc_feats = torch.stack([self.arcs[j](u[:, j : j + 1]) for j in range(self.q_vars)], dim=1)
        curved = torch.einsum("nqr,qrk->nk", arc_feats, self.layouts)
        return self.skip(u) + curved


def chi_quantile_radius(dim: int, q: float = 0.995) -> float:
    """Wilson-Hilferty approximation to the `q`-quantile of `||z||` for `z ~ N(0, I_dim)`."""
    d = max(int(dim), 1)
    p = min(max(float(q), 1e-6), 1.0 - 1e-6)
    t = math.sqrt(-2.0 * math.log(1.0 - p)) if p >= 0.5 else -math.sqrt(-2.0 * math.log(p))
    t_a = abs(t)
    num = 2.515517 + 0.802853 * t_a + 0.010328 * t_a * t_a
    den = 1.0 + 1.432788 * t_a + 0.189269 * t_a * t_a + 0.001308 * t_a * t_a * t_a
    z_p = (t_a - num / den) if p >= 0.5 else -(t_a - num / den)
    wh = 1.0 - 2.0 / (9.0 * d) + z_p * math.sqrt(2.0 / (9.0 * d))
    return math.sqrt(max(d * (max(wh, 0.05) ** 3), 1e-6))


@dataclass
class FlowManifoldGuard:
    """Curved-chart guardrail using `RealNVPFlow` base-Gaussian radius + optional off-manifold residual bound."""

    base_radius_max: Optional[float] = None
    logp_floor: Optional[float] = None
    strength: float = 1.0
    off_manifold_max: Optional[Dict[int, float]] = None

    @classmethod
    def from_chart_samples(
        cls,
        flow: RealNVPFlow,
        u_samples: Union[np.ndarray, torch.Tensor],
        *,
        q: float = 0.995,
        strength: float = 1.0,
    ) -> "FlowManifoldGuard":
        dev = next(flow.parameters()).device
        with torch.no_grad():
            u_t = torch.as_tensor(u_samples, dtype=torch.float32, device=dev)
            z_b, logdet = flow.forward_to_base(u_t)
            radii = z_b.norm(dim=-1).cpu().numpy()
            lp = (-0.5 * (z_b.pow(2).sum(dim=-1) + flow.dim * math.log(2.0 * math.pi)) + logdet).cpu().numpy()
        return cls(
            base_radius_max=max(float(np.quantile(radii, float(q))), 1e-3),
            logp_floor=float(np.quantile(lp, max(1.0 - float(q), 1e-4))),
            strength=float(strength),
        )

    @classmethod
    def analytical(cls, dim: int, q: float = 0.995, strength: float = 1.0) -> "FlowManifoldGuard":
        return cls(base_radius_max=chi_quantile_radius(dim, q=q), strength=float(strength))

    @torch.no_grad()
    def clamp_chart(
        self,
        flow: Optional[RealNVPFlow],
        u_target: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if flow is None or (self.base_radius_max is None and self.logp_floor is None):
            return u_target
        s = min(max(float(self.strength), 0.0), 1.0)
        if s <= 0.0:
            return u_target

        flow_dev = next(flow.parameters()).device
        orig_dev = u_target.device
        uf = u_target.to(device=flow_dev, dtype=torch.float32)
        cond_d = cond.to(device=flow_dev, dtype=torch.float32) if cond is not None else None
        z_base, logdet = flow.forward_to_base(uf, cond=cond_d)
        r = z_base.norm(dim=-1)
        r_lim = float(self.base_radius_max) if self.base_radius_max is not None else float("inf")
        c_const = (
            float(self.logp_floor) + 0.5 * flow.dim * math.log(2.0 * math.pi)
            if self.logp_floor is not None
            else None
        )

        outside = (r > r_lim + 1e-6) if math.isfinite(r_lim) else torch.zeros_like(r, dtype=torch.bool)
        if c_const is not None:
            lp0 = -0.5 * r.pow(2) + logdet
            outside = outside | (lp0 < c_const - 1e-6)
        if not bool(outside.any()):
            return u_target

        z_sub = z_base[outside]
        r_sub = r[outside]
        ld_sub = logdet[outside]
        cond_sub = cond_d[outside] if cond_d is not None else None
        u_hat = z_sub / r_sub[:, None].clamp(min=1e-12)
        rho_cap = torch.clamp(r_sub, max=r_lim) if math.isfinite(r_lim) else r_sub

        if c_const is None:
            rho_eff = (1.0 - s) * r_sub + s * rho_cap
            u_sub = flow.inverse_from_base(rho_eff[:, None] * u_hat, cond=cond_sub)
        else:
            rho = torch.minimum(rho_cap, torch.sqrt((2.0 * (ld_sub - c_const - 2e-5)).clamp(min=0.0)))
            u_1 = flow.inverse_from_base(rho[:, None] * u_hat, cond=cond_sub)
            _, ld_1 = flow.forward_to_base(u_1, cond=cond_sub)
            rho_1 = torch.minimum(rho_cap, torch.sqrt((2.0 * (ld_1 - c_const - 2e-5)).clamp(min=0.0)))
            u_2 = flow.inverse_from_base(rho_1[:, None] * u_hat, cond=cond_sub)
            _, ld_2 = flow.forward_to_base(u_2, cond=cond_sub)
            lp_2 = -0.5 * rho_1.pow(2) + ld_2
            viol = (lp_2 < c_const) & (rho_1 > 1e-6)
            if bool(viol.any()):
                rho_fp2 = torch.sqrt((2.0 * (ld_2 - c_const - 5e-5)).clamp(min=0.0))
                rho_2 = torch.where(viol, torch.minimum(rho_fp2, 0.85 * rho_1), rho_1)
                rho_eff = rho_2 if s >= 1.0 - 1e-8 else ((1.0 - s) * r_sub + s * rho_2)
                u_sub = flow.inverse_from_base(rho_eff[:, None] * u_hat, cond=cond_sub)
            elif s >= 1.0 - 1e-8:
                u_sub = u_2
            else:
                rho_eff = (1.0 - s) * r_sub + s * rho_1
                u_sub = flow.inverse_from_base(rho_eff[:, None] * u_hat, cond=cond_sub)

        out = uf.clone()
        out[outside] = u_sub
        return out.to(device=orig_dev, dtype=u_target.dtype)

    @torch.no_grad()
    def clamp_step(
        self,
        flow: Optional[RealNVPFlow],
        u_base: torch.Tensor,
        du: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Clamp step `du` from `u_base` along the ray `u_base + alpha * du` (`alpha in [0, 1]`).

        Why ray-clamping instead of `clamp_chart(u_base + du) - clamp_chart(u_base)`:
          - `clamp_chart` scales base-Gaussian `z` radially toward the global origin `z = 0`.
          - When `u_base` is off-center (`z_base != 0`) and `u_base + du` crosses `(base_radius_max, logp_floor)`,
            pulling `z_cand` toward `0` introduces a spurious component along `-z_base` (rotating style directions
            up to ~85 deg sideways along the guard boundary).
          - Solving `alpha in [0, 1]` along `u_base + alpha * du` keeps `u_target` strictly inside the flow
            manifold density/radius support while preserving 100% directional alignment (`cos == 1.0`).
        """
        orig_dev = u_base.device
        u_b = self.clamp_chart(flow, u_base, cond=cond)
        du_exp = du.expand(u_b.shape[0], -1).to(device=orig_dev, dtype=torch.float32) if du.shape[0] != u_b.shape[0] else du.to(device=orig_dev, dtype=torch.float32)
        if flow is None or (self.base_radius_max is None and self.logp_floor is None):
            return u_b, du_exp.to(u_base.dtype)
        s = min(max(float(self.strength), 0.0), 1.0)
        if s <= 0.0:
            return u_b, du_exp.to(u_base.dtype)

        flow_dev = next(flow.parameters()).device
        r_lim = float(self.base_radius_max) if self.base_radius_max is not None else float("inf")
        c_const = (
            float(self.logp_floor) + 0.5 * flow.dim * math.log(2.0 * math.pi)
            if self.logp_floor is not None
            else None
        )

        def _violates(u_eval: torch.Tensor, cond_eval: Optional[torch.Tensor]) -> torch.Tensor:
            zb, ld = flow.forward_to_base(u_eval, cond=cond_eval)
            rad = zb.norm(dim=-1)
            bad = (rad > r_lim + 1e-6) if math.isfinite(r_lim) else torch.zeros_like(rad, dtype=torch.bool)
            if c_const is not None:
                bad = bad | ((-0.5 * rad.pow(2) + ld) < c_const - 1e-6)
            return bad

        u_b_f = u_b.to(device=flow_dev, dtype=torch.float32)
        du_f = du_exp.to(device=flow_dev, dtype=torch.float32)
        cond_f = cond.to(device=flow_dev, dtype=torch.float32) if cond is not None else None
        outside = _violates(u_b_f + du_f, cond_f)
        if not bool(outside.any()):
            return u_b, du_exp.to(u_base.dtype)

        ub_sub = u_b_f[outside]
        du_sub = du_f[outside]
        cond_sub = cond_f[outside] if cond_f is not None else None
        lo = torch.zeros(ub_sub.shape[0], dtype=torch.float32, device=flow_dev)
        hi = torch.ones(ub_sub.shape[0], dtype=torch.float32, device=flow_dev)
        for _ in range(8):
            mid = 0.5 * (lo + hi)
            bad_m = _violates(ub_sub + mid[:, None] * du_sub, cond_sub)
            hi = torch.where(bad_m, mid, hi)
            lo = torch.where(bad_m, lo, mid)

        alpha_eff = lo if s >= 1.0 - 1e-8 else ((1.0 - s) + s * lo)
        step_out = du_f.clone()
        step_out[outside] = alpha_eff[:, None] * du_sub
        return u_b, step_out.to(device=orig_dev, dtype=u_base.dtype)

    @torch.no_grad()
    def clamp_layer_residual(
        self,
        layer: int,
        rows: torch.Tensor,
        mu_l: torch.Tensor,
        A_l: torch.Tensor,
    ) -> torch.Tensor:
        if not self.off_manifold_max or int(layer) not in self.off_manifold_max:
            return rows
        rmax = float(self.off_manifold_max[int(layer)])
        rf = rows.float()
        c = rf - mu_l.to(rf.device, torch.float32)
        A = A_l.to(rf.device, torch.float32)
        q_basis, _ = torch.linalg.qr(A, mode="reduced")
        c_on = (c @ q_basis) @ q_basis.T
        c_off = c - c_on
        off_norm = c_off.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        outside = off_norm > rmax
        if not bool(outside.any()):
            return rows
        s = min(max(float(self.strength), 0.0), 1.0)
        scale = (1.0 - s) + s * (rmax / off_norm).clamp(max=1.0)
        rebuilt = mu_l.to(rf.device, torch.float32) + c_on + c_off * scale
        return torch.where(outside, rebuilt, rf).to(rows.dtype)

    def to_dict(self) -> dict:
        return {
            "base_radius_max": float(self.base_radius_max) if self.base_radius_max is not None else None,
            "logp_floor": float(self.logp_floor) if self.logp_floor is not None else None,
            "strength": float(self.strength),
            "off_manifold_max": {int(k): float(v) for k, v in self.off_manifold_max.items()} if self.off_manifold_max else None,
        }

    @classmethod
    def from_dict(cls, blob: Mapping[str, Any]) -> "FlowManifoldGuard":
        omm = blob.get("off_manifold_max")
        return cls(
            base_radius_max=float(blob["base_radius_max"]) if blob.get("base_radius_max") is not None else None,
            logp_floor=float(blob["logp_floor"]) if blob.get("logp_floor") is not None else None,
            strength=float(blob.get("strength", 1.0)),
            off_manifold_max={int(k): float(v) for k, v in omm.items()} if omm else None,
        )

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix.lower() == ".json":
            p.write_text(json.dumps(self.to_dict(), indent=2))
        else:
            torch.save(self.to_dict(), p)
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FlowManifoldGuard":
        p = Path(path)
        blob = json.loads(p.read_text()) if p.suffix.lower() == ".json" else torch.load(p, map_location="cpu", weights_only=True)
        return cls.from_dict(blob)


# ---------------------------------------------------------------------------
# 2. BiorthogonalDialBank (100% Checkpoint-Compatible with SharedCore)
# ---------------------------------------------------------------------------


@dataclass
class BiorthogonalDialBank:
    """Group centroids, linear readout filters `W`, Haufe directions, and biorthogonal duals in chart `R^d`."""

    dim: int
    names: List[str]
    global_mean: np.ndarray
    cov_u: np.ndarray
    readout_filters: np.ndarray
    haufe_dirs: np.ndarray
    gram_schmidt_dirs: np.ndarray
    biorthogonal_dirs: np.ndarray
    attr_stds: np.ndarray
    centroids: Dict[str, np.ndarray] = field(default_factory=dict)

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError as e:
            raise KeyError(f"unknown dial {name!r} (available: {self.names})") from e

    def direction(self, name: str, *, mode: str = "biorthogonal", unit: str = "sd") -> np.ndarray:
        j = self.index(name)
        if mode == "biorthogonal":
            vec = self.biorthogonal_dirs[:, j]
        elif mode in ("haufe", "raw"):
            vec = self.haufe_dirs[:, j]
        elif mode == "gram_schmidt":
            vec = self.gram_schmidt_dirs[:, j]
        else:
            raise ValueError(
                f"unknown dial mode {mode!r} (expected 'biorthogonal', 'haufe', 'gram_schmidt', or 'raw')"
            )
        scale = float(self.attr_stds[j]) if unit == "sd" else 1.0
        return (vec * scale).astype(np.float32)

    def read(self, u: np.ndarray, *, baseline: Optional[np.ndarray] = None, unit: str = "sd") -> Dict[str, Union[np.ndarray, float]]:
        u_arr = np.asarray(u, dtype=np.float64)
        base = self.global_mean if baseline is None else np.asarray(baseline, dtype=np.float64)
        raw = (u_arr - base) @ self.readout_filters
        vals = raw / np.maximum(self.attr_stds, 1e-12) if unit == "sd" else raw
        if u_arr.ndim == 1:
            return {nm: float(vals[j]) for j, nm in enumerate(self.names)}
        return {nm: vals[:, j] for j, nm in enumerate(self.names)}

    def decouple_against(self, delta_u: np.ndarray, pin_names: Sequence[str]) -> np.ndarray:
        du = np.asarray(delta_u, dtype=np.float64)
        if not pin_names:
            return du.astype(np.float32)
        idxs = [self.index(nm) for nm in pin_names]
        W_p = self.readout_filters[:, idxs]
        gram = W_p.T @ self.cov_u @ W_p
        reg = 1e-8 * max(float(np.trace(gram)) / max(len(idxs), 1), 1.0)
        proj = self.cov_u @ W_p @ np.linalg.solve(gram + reg * np.eye(len(idxs)), W_p.T @ du.T)
        out = du - proj.T if du.ndim > 1 else du - proj.reshape(-1)
        return out.astype(np.float32)

    def compose_offset(
        self,
        dials: Mapping[str, float],
        *,
        mode: str = "biorthogonal",
        unit: str = "sd",
        pins: Sequence[str] = (),
        group: Optional[str] = None,
    ) -> np.ndarray:
        total = np.zeros(self.dim, dtype=np.float64)
        if group is not None:
            if group not in self.centroids:
                raise KeyError(f"unknown centroid {group!r} (available: {sorted(self.centroids)})")
            total = total + self.centroids[group].astype(np.float64)
        for nm, val in dials.items():
            if abs(float(val)) > 1e-12:
                total = total + float(val) * self.direction(nm, mode=mode, unit=unit).astype(np.float64)
        if pins:
            base = self.centroids[group].astype(np.float64) if group is not None else np.zeros(self.dim, dtype=np.float64)
            shift = self.decouple_against(total - base, pins).astype(np.float64)
            total = base + shift
        return total.astype(np.float32)

    @classmethod
    def fit(
        cls,
        u_states: np.ndarray,
        attributes: Mapping[str, np.ndarray],
        *,
        groups: Optional[Sequence[str]] = None,
        reg: float = 1.0,
        cov_shrink: float = 0.05,
    ) -> "BiorthogonalDialBank":
        U = np.asarray(u_states, dtype=np.float64)
        if U.ndim != 2 or len(U) < 4:
            raise ValueError("u_states must have shape (N, d) with N >= 4")
        N, d = U.shape
        names = list(attributes.keys())
        if not names or len(names) > d:
            raise ValueError(f"invalid attribute count {len(names)} for dim d={d}")

        global_mean = U.mean(axis=0)
        centroids: Dict[str, np.ndarray] = {}
        if groups is not None:
            g_arr = np.asarray(list(groups))
            U_within = np.zeros_like(U)
            for g in sorted(set(g_arr.tolist())):
                mask = g_arr == g
                mu_g = U[mask].mean(axis=0)
                centroids[str(g)] = mu_g.astype(np.float32)
                U_within[mask] = U[mask] - mu_g
        else:
            g_arr = None
            U_within = U - global_mean

        S_raw = (U_within.T @ U_within) / max(N - 1, 1)
        tr_avg = max(float(np.trace(S_raw)) / max(d, 1), 1e-6)
        cov_u = (1.0 - float(cov_shrink)) * S_raw + float(cov_shrink) * tr_avg * np.eye(d)

        m = len(names)
        W = np.zeros((d, m), dtype=np.float64)
        H = np.zeros((d, m), dtype=np.float64)
        attr_stds = np.ones(m, dtype=np.float64)

        for j, nm in enumerate(names):
            y_raw = np.asarray(attributes[nm], dtype=np.float64).reshape(-1)
            valid = np.isfinite(y_raw)
            yv = y_raw.copy()
            if g_arr is not None:
                for g in set(g_arr[valid].tolist()):
                    mg = valid & (g_arr == g)
                    yv[mg] = (yv[mg] - yv[mg].mean()) if int(mg.sum()) >= 2 else 0.0
            else:
                yv[valid] = yv[valid] - yv[valid].mean()

            Xv = U_within[valid]
            yv_fit = yv[valid]
            gram_x = (Xv.T @ Xv) / len(Xv)
            lam = float(reg) * max(float(np.trace(gram_x)) / max(d, 1), 1e-6)
            w_j = np.linalg.solve(gram_x + lam * np.eye(d), (Xv.T @ yv_fit) / len(Xv))
            pred_var = float(w_j.T @ gram_x @ w_j)
            cov_uy = float((Xv @ w_j) @ yv_fit) / max(len(Xv), 1)
            if pred_var > 1e-12 and cov_uy > 1e-12:
                w_j = w_j * (cov_uy / pred_var)
            W[:, j] = w_j
            denom_h = max(float(w_j.T @ cov_u @ w_j), 1e-12)
            attr_stds[j] = math.sqrt(denom_h)
            H[:, j] = (cov_u @ w_j) / denom_h

        G = np.zeros((d, m), dtype=np.float64)
        ortho_cols: List[np.ndarray] = []
        for j in range(m):
            v = H[:, j].copy()
            for b in ortho_cols:
                v = v - float(v @ b) * b
            nrm = float(np.linalg.norm(v))
            unit_v = v / nrm if nrm > 1e-10 else H[:, j] / max(float(np.linalg.norm(H[:, j])), 1e-12)
            ortho_cols.append(unit_v)
            gain_j = float(W[:, j] @ unit_v)
            G[:, j] = unit_v / gain_j if abs(gain_j) > 1e-6 else unit_v

        safe_stds = np.maximum(attr_stds, 1e-12)
        W_sd = W / safe_stds[None, :]
        R_corr = 0.5 * (W_sd.T @ cov_u @ W_sd + (W_sd.T @ cov_u @ W_sd).T)
        eig_min = float(np.linalg.eigvalsh(R_corr).min()) if m > 1 else 1.0
        eps_bio = 1e-6 if eig_min >= 0.05 else max(0.05 - eig_min, 1e-3)
        D_bio_sd = cov_u @ W_sd @ np.linalg.solve(R_corr + eps_bio * np.eye(m), np.eye(m))
        D_bio = D_bio_sd / safe_stds[None, :]

        return cls(
            dim=d,
            names=names,
            global_mean=global_mean,
            cov_u=cov_u,
            readout_filters=W,
            haufe_dirs=H,
            gram_schmidt_dirs=G,
            biorthogonal_dirs=D_bio,
            attr_stds=attr_stds,
            centroids=centroids,
        )

    def to_dict(self) -> dict:
        return {
            "dim": int(self.dim),
            "names": list(self.names),
            "global_mean": torch.as_tensor(np.asarray(self.global_mean, dtype=np.float64)),
            "cov_u": torch.as_tensor(np.asarray(self.cov_u, dtype=np.float64)),
            "readout_filters": torch.as_tensor(np.asarray(self.readout_filters, dtype=np.float64)),
            "haufe_dirs": torch.as_tensor(np.asarray(self.haufe_dirs, dtype=np.float64)),
            "gram_schmidt_dirs": torch.as_tensor(np.asarray(self.gram_schmidt_dirs, dtype=np.float64)),
            "biorthogonal_dirs": torch.as_tensor(np.asarray(self.biorthogonal_dirs, dtype=np.float64)),
            "attr_stds": torch.as_tensor(np.asarray(self.attr_stds, dtype=np.float64)),
            "centroids": {str(k): torch.as_tensor(np.asarray(v, dtype=np.float32)) for k, v in self.centroids.items()},
        }

    @classmethod
    def from_dict(cls, blob: Mapping[str, Any]) -> "BiorthogonalDialBank":
        def _np64(x: Any) -> np.ndarray:
            return x.detach().cpu().numpy().astype(np.float64) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)

        def _np32(x: Any) -> np.ndarray:
            return x.detach().cpu().numpy().astype(np.float32) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float32)

        cents = {str(k): _np32(v) for k, v in (blob.get("centroids") or {}).items()}
        return cls(
            dim=int(blob["dim"]),
            names=[str(n) for n in blob["names"]],
            global_mean=_np64(blob["global_mean"]),
            cov_u=_np64(blob["cov_u"]),
            readout_filters=_np64(blob["readout_filters"]),
            haufe_dirs=_np64(blob["haufe_dirs"]),
            gram_schmidt_dirs=_np64(blob["gram_schmidt_dirs"]),
            biorthogonal_dirs=_np64(blob["biorthogonal_dirs"]),
            attr_stds=_np64(blob["attr_stds"]),
            centroids=cents,
        )

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_dict(), p)
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "BiorthogonalDialBank":
        blob = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls.from_dict(blob)


# ---------------------------------------------------------------------------
# 3. SharedCore & FactorisedCore
# ---------------------------------------------------------------------------


@dataclass
class ChartDirection:
    """Universal steering & reading specification in shared chart `R^d` and ambient `R^K`."""

    name: str
    label: str
    category: str = "general"
    delta_u: np.ndarray = None
    mu0_s: np.ndarray = None
    mu1_s: np.ndarray = None
    cov0_s: Optional[np.ndarray] = None
    cov1_s: Optional[np.ndarray] = None
    readout_w: Optional[np.ndarray] = None
    pairs: int = 1

    @property
    def delta_s(self) -> np.ndarray:
        return np.asarray(self.mu1_s, dtype=np.float64) - np.asarray(self.mu0_s, dtype=np.float64)


def _gelu_deriv(x: torch.Tensor) -> torch.Tensor:
    inv_sqrt2 = 0.7071067811865475
    inv_sqrt2pi = 0.3989422804014327
    cdf = 0.5 * (1.0 + torch.erf(x * inv_sqrt2))
    pdf = inv_sqrt2pi * torch.exp(-0.5 * x * x)
    return cdf + x * pdf


class SharedCore(nn.Module):
    """Universal curved manifold `u in R^d -> s = G_theta(u) in R^K` + `RealNVPFlow` prior."""

    def __init__(
        self,
        d_latent: int = 32,
        k_ambient: int = 96,
        *,
        modality: str = "generic",
        delivery_mode: str = "curved",
        hidden: int = 256,
        flow_layers: int = 4,
        flow_hidden: Optional[int] = None,
        arc_rank: int = 4,
        arc_hidden: Optional[int] = None,
        anchor_in_dim: int = 0,
        anchor_obs_dim: int = 0,
    ):
        super().__init__()
        self.d_latent = int(d_latent)
        self.k_ambient = int(k_ambient)
        self.modality = str(modality)
        self.delivery_mode = str(delivery_mode)
        self.hidden = int(hidden)
        self.flow_layers = int(flow_layers)
        self.flow_hidden = int(flow_hidden) if flow_hidden is not None else min(self.hidden, 128)
        self.arc_rank = int(arc_rank)
        self.arc_hidden = int(arc_hidden) if arc_hidden is not None else max(32, self.hidden // 4)
        self.anchor_in_dim = int(anchor_in_dim)
        self.anchor_obs_dim = int(anchor_obs_dim)

        self.prior_flow = RealNVPFlow(dim=self.d_latent, hidden=self.flow_hidden, n_layers=self.flow_layers)
        if self.delivery_mode == "curved":
            self.immersion_skip: Optional[nn.Linear] = nn.Linear(self.d_latent, self.k_ambient)
            self.immersion_mlp: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.d_latent, self.hidden),
                nn.GELU(),
                nn.Linear(self.hidden, self.hidden),
                nn.GELU(),
                nn.Linear(self.hidden, self.k_ambient),
            )
            nn.init.zeros_(self.immersion_mlp[-1].weight)
            nn.init.zeros_(self.immersion_mlp[-1].bias)
            self.arc_map: Optional[AdditiveArcMap] = None
        elif self.delivery_mode == "additive_arcs":
            self.immersion_skip = None
            self.immersion_mlp = None
            self.arc_map = AdditiveArcMap(self.d_latent, self.k_ambient, arc_rank=self.arc_rank, hidden=self.arc_hidden)
        elif self.delivery_mode == "linear":
            self.immersion_skip = nn.Linear(self.d_latent, self.k_ambient)
            self.immersion_mlp = None
            self.arc_map = None
        else:
            raise ValueError(f"unknown delivery_mode={delivery_mode!r}")

        if self.anchor_in_dim > 0 and self.anchor_obs_dim > 0:
            self.register_buffer("anchor_pca_mean", torch.zeros(self.anchor_obs_dim))
            self.register_buffer("anchor_pca_mat", torch.zeros(self.anchor_obs_dim, self.anchor_in_dim))
            self.anchor_enc_skip: Optional[nn.Linear] = nn.Linear(self.anchor_in_dim, 2 * self.d_latent)
            self.anchor_enc_mlp: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.anchor_in_dim, self.hidden),
                nn.GELU(),
                nn.Linear(self.hidden, self.hidden),
                nn.GELU(),
                nn.Linear(self.hidden, 2 * self.d_latent),
            )
        else:
            self.register_buffer("anchor_pca_mean", torch.zeros(0))
            self.register_buffer("anchor_pca_mat", torch.zeros(0, 0))
            self.anchor_enc_skip = None
            self.anchor_enc_mlp = None

        self.register_buffer("content_basis", torch.zeros(0, self.k_ambient))
        self.directions: Dict[str, ChartDirection] = {}
        self.dials: Optional[BiorthogonalDialBank] = None

    def _to_core_float(self, x: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        p = next(self.parameters(), None)
        dev = p.device if p is not None else self.content_basis.device
        if isinstance(x, torch.Tensor):
            return x.to(device=dev, dtype=torch.float32)
        return torch.as_tensor(x, dtype=torch.float32, device=dev)

    def immerse(self, u: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        uf = self._to_core_float(u)
        if self.delivery_mode == "curved":
            return self.immersion_skip(uf) + self.immersion_mlp(uf)
        if self.delivery_mode == "additive_arcs":
            orig_shape = uf.shape[:-1]
            flat = uf.reshape(-1, self.d_latent)
            return self.arc_map(flat).reshape(*orig_shape, self.k_ambient)
        return self.immersion_skip(uf)

    @torch.no_grad()
    def jacobian(self, u: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        uf = self._to_core_float(u).reshape(-1, self.d_latent)
        N = uf.shape[0]
        if self.delivery_mode == "linear":
            return self.immersion_skip.weight.unsqueeze(0).expand(N, -1, -1).clone()
        if self.delivery_mode == "curved":
            l1, l2, l3 = self.immersion_mlp[0], self.immersion_mlp[2], self.immersion_mlp[4]
            a1 = F.linear(uf, l1.weight, l1.bias)
            h1 = F.gelu(a1)
            g1 = _gelu_deriv(a1)
            J1 = g1[:, :, None] * l1.weight[None, :, :]
            a2 = F.linear(h1, l2.weight, l2.bias)
            g2 = _gelu_deriv(a2)
            J2 = g2[:, :, None] * torch.matmul(l2.weight[None, :, :], J1)
            J_mlp = torch.matmul(l3.weight[None, :, :], J2)
            return self.immersion_skip.weight[None, :, :] + J_mlp
        with torch.enable_grad():
            ug = uf.detach().requires_grad_(True)
            s = self.immerse(ug)
            cols = [
                torch.autograd.grad(s[:, k].sum(), ug, retain_graph=(k + 1 < self.k_ambient))[0]
                for k in range(self.k_ambient)
            ]
            return torch.stack(cols, dim=1).detach()

    @torch.no_grad()
    def pullback_metric(self, u: torch.Tensor) -> torch.Tensor:
        J = self.jacobian(u)
        return torch.matmul(J.transpose(1, 2), J)

    @torch.no_grad()
    def encode_anchor(self, h_anchor: Union[np.ndarray, torch.Tensor]) -> Tuple[np.ndarray, np.ndarray]:
        if self.anchor_enc_skip is None or self.anchor_enc_mlp is None:
            raise RuntimeError("SharedCore has no embedded anchor encoder")
        dev = next(self.parameters()).device
        x = torch.as_tensor(h_anchor, dtype=torch.float32, device=dev)
        xp = (x - self.anchor_pca_mean) @ self.anchor_pca_mat
        raw = self.anchor_enc_skip(xp) + self.anchor_enc_mlp(xp)
        nu, raw_tau = raw.chunk(2, dim=-1)
        tau = F.softplus(raw_tau) + 1e-3
        mu_u = (tau * nu) / (1e-2 + tau)
        s = self.immerse(mu_u)
        return mu_u.cpu().numpy(), s.cpu().numpy()

    def fit_chart_pullback(
        self,
        u_anchors: Union[np.ndarray, torch.Tensor],
        ds_target: Union[np.ndarray, torch.Tensor],
        *,
        du_init: Optional[Union[np.ndarray, torch.Tensor]] = None,
        steps: int = 90,
        lr: float = 0.03,
    ) -> Tuple[np.ndarray, np.ndarray]:
        dev = next(self.parameters()).device
        ds_np = np.asarray(ds_target, dtype=np.float64).reshape(-1)
        target_norm = float(np.linalg.norm(ds_np))
        if target_norm <= 1e-8:
            return np.zeros(self.d_latent, dtype=np.float32), np.zeros(self.k_ambient, dtype=np.float64)

        u_t = torch.as_tensor(u_anchors, dtype=torch.float32, device=dev).reshape(-1, self.d_latent)
        ds_t = torch.as_tensor(ds_np, dtype=torch.float32, device=dev)
        with torch.no_grad():
            s_base = self.immerse(u_t).detach()
            if du_init is None:
                J_mean = self.jacobian(u_t[: min(len(u_t), 256)]).mean(dim=0)
                du0 = torch.linalg.lstsq(J_mean, ds_t).solution
            else:
                du0 = torch.as_tensor(du_init, dtype=torch.float32, device=dev).reshape(-1)
            cur0 = float((self.immerse(u_t + du0[None, :]) - s_base).mean(dim=0).norm().item())
            if cur0 > 1e-8:
                du0 = du0 * (target_norm / cur0)

        with torch.enable_grad():
            du_p = nn.Parameter(du0.clone())
            opt = torch.optim.Adam([du_p], lr=float(lr))
            for _ in range(max(int(steps), 1)):
                opt.zero_grad()
                dg = self.immerse(u_t + du_p[None, :]) - s_base
                loss = ((dg - ds_t[None, :]) ** 2).mean() + 1e-4 * ((du_p - du0) ** 2).mean()
                loss.backward()
                opt.step()

        with torch.no_grad():
            dg_mean = (self.immerse(u_t + du_p.detach()[None, :]) - s_base).mean(dim=0)
            dg_norm = float(dg_mean.norm().item())
            du_final = du_p.detach() * (target_norm / max(dg_norm, 1e-8))
            dg_final = (self.immerse(u_t + du_final[None, :]) - s_base).mean(dim=0).cpu().numpy().astype(np.float64)
        return du_final.cpu().numpy().astype(np.float32), dg_final

    def register_direction(self, direction: ChartDirection) -> None:
        self.directions[str(direction.name)] = direction

    @property
    def v_phon(self) -> torch.Tensor:
        return self.content_basis

    def set_content_basis(self, basis: Optional[Union[np.ndarray, torch.Tensor]]) -> None:
        if basis is None:
            self.content_basis = torch.zeros(0, self.k_ambient, device=self.content_basis.device)
            return
        arr = np.atleast_2d(np.asarray(basis, dtype=np.float64))
        if arr.size == 0:
            self.content_basis = torch.zeros(0, self.k_ambient, device=self.content_basis.device)
            return
        _, sv, vt = np.linalg.svd(arr, full_matrices=False)
        keep = sv > (1e-5 * float(sv[0]) if len(sv) and sv[0] > 0 else 1e-5)
        orth = vt[keep].astype(np.float32) if np.any(keep) else vt[:1].astype(np.float32)
        self.content_basis = torch.as_tensor(orth, dtype=torch.float32, device=self.content_basis.device)

    def _serialize_payload(self) -> dict:
        dirs_blob = {
            k: {
                "name": str(d.name),
                "label": str(d.label),
                "category": str(d.category),
                "delta_u": torch.as_tensor(np.asarray(d.delta_u, dtype=np.float32)),
                "mu0_s": torch.as_tensor(np.asarray(d.mu0_s, dtype=np.float64)),
                "mu1_s": torch.as_tensor(np.asarray(d.mu1_s, dtype=np.float64)),
                "cov0_s": torch.as_tensor(np.asarray(d.cov0_s, dtype=np.float64)) if d.cov0_s is not None else None,
                "cov1_s": torch.as_tensor(np.asarray(d.cov1_s, dtype=np.float64)) if d.cov1_s is not None else None,
                "readout_w": torch.as_tensor(np.asarray(d.readout_w, dtype=np.float64)) if d.readout_w is not None else None,
                "pairs": int(d.pairs),
            }
            for k, d in self.directions.items()
        }
        return {
            "kind": type(self).__name__,
            "cfg": {
                "d_latent": self.d_latent,
                "k_ambient": self.k_ambient,
                "modality": self.modality,
                "delivery_mode": self.delivery_mode,
                "hidden": self.hidden,
                "flow_layers": self.flow_layers,
                "flow_hidden": self.flow_hidden,
                "arc_rank": self.arc_rank,
                "arc_hidden": self.arc_hidden,
                "anchor_in_dim": self.anchor_in_dim,
                "anchor_obs_dim": self.anchor_obs_dim,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items() if k != "content_basis"},
            "content_basis": self.content_basis.detach().cpu(),
            "directions": dirs_blob,
            "dials_dict": self.dials.to_dict() if self.dials is not None else None,
        }

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self._serialize_payload(), p)
        return p

    @classmethod
    def load(cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> "SharedCore":
        p = Path(path)
        try:
            blob = torch.load(p, map_location="cpu", weights_only=True)
        except Exception:
            blob = torch.load(p, map_location="cpu", weights_only=False)

        def _np64(x: Any) -> np.ndarray:
            return x.detach().cpu().numpy().astype(np.float64) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)

        def _np32(x: Any) -> np.ndarray:
            return x.detach().cpu().numpy().astype(np.float32) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float32)

        if "v_phon" in blob and "kind" not in blob:
            raw_cfg = blob["cfg"]
            core = SharedCore(
                d_latent=int(raw_cfg["d_latent"]),
                k_ambient=int(raw_cfg["k_ambient"]),
                modality="speech",
                delivery_mode="curved",
                hidden=int(raw_cfg.get("hidden", 256)),
                flow_layers=int(raw_cfg.get("flow_layers", 4)),
                anchor_in_dim=int(raw_cfg.get("anchor_in_dim", 0)),
                anchor_obs_dim=int(raw_cfg.get("anchor_obs_dim", 0)),
            )
            core.load_state_dict(blob["state_dict"], strict=False)
            if blob["v_phon"].numel() > 0:
                core.content_basis = blob["v_phon"].float()
            core.directions = {
                k: ChartDirection(
                    name=v["name"],
                    label=v["label"],
                    category=v.get("category", "speech"),
                    delta_u=_np32(v["delta_z"]),
                    mu0_s=_np64(v["mu0_s"]),
                    mu1_s=_np64(v["mu1_s"]),
                    cov0_s=_np64(v["cov0_s"]) if v.get("cov0_s") is not None else None,
                    cov1_s=_np64(v["cov1_s"]) if v.get("cov1_s") is not None else None,
                    pairs=int(v.get("pairs", 1)),
                )
                for k, v in blob.get("directions", {}).items()
            }
            core.eval()
            return core.to(device)

        kind = blob.get("kind", "SharedCore")
        target_cls = FactorisedCore if kind == "FactorisedCore" else SharedCore
        core = target_cls(**blob["cfg"])
        core.load_state_dict(blob["state_dict"], strict=False)
        core.content_basis = blob["content_basis"].float()
        if blob.get("dials_dict") is not None:
            core.dials = BiorthogonalDialBank.from_dict(blob["dials_dict"])
        elif isinstance(blob.get("dials"), dict):
            core.dials = BiorthogonalDialBank.from_dict(blob["dials"])
        core.directions = {
            k: ChartDirection(
                name=v["name"],
                label=v["label"],
                category=v.get("category", "general"),
                delta_u=_np32(v["delta_u"]),
                mu0_s=_np64(v["mu0_s"]),
                mu1_s=_np64(v["mu1_s"]),
                cov0_s=_np64(v["cov0_s"]) if v.get("cov0_s") is not None else None,
                cov1_s=_np64(v["cov1_s"]) if v.get("cov1_s") is not None else None,
                readout_w=_np64(v["readout_w"]) if v.get("readout_w") is not None else None,
                pairs=int(v.get("pairs", 1)),
            )
            for k, v in blob.get("directions", {}).items()
        }
        core.eval()
        return core.to(device)


class FactorisedCore(SharedCore):
    """Content + Delivery Factorised Shared Core (`s = L psi(c) + G_theta(u)`)."""

    def __init__(
        self,
        content_dim: int,
        d_latent: int = 24,
        k_ambient: int = 64,
        *,
        modality: str = "generic",
        delivery_mode: str = "curved",
        hidden: int = 256,
        flow_layers: int = 4,
        flow_hidden: Optional[int] = None,
        arc_rank: int = 4,
        arc_hidden: Optional[int] = None,
        anchor_in_dim: int = 0,
        anchor_obs_dim: int = 0,
    ):
        super().__init__(
            d_latent=d_latent,
            k_ambient=k_ambient,
            modality=modality,
            delivery_mode=delivery_mode,
            hidden=hidden,
            flow_layers=flow_layers,
            flow_hidden=flow_hidden,
            arc_rank=arc_rank,
            arc_hidden=arc_hidden,
            anchor_in_dim=anchor_in_dim,
            anchor_obs_dim=anchor_obs_dim,
        )
        self.content_dim = int(content_dim)
        self.content_map = nn.Linear(self.content_dim, self.k_ambient)
        self.register_buffer("content_mu", torch.zeros(self.content_dim))
        self.register_buffer("content_sd", torch.ones(self.content_dim))

    def normalize_content(self, c_raw: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        cr = self._to_core_float(c_raw)
        return (cr - self.content_mu) / self.content_sd.clamp(min=1e-6)

    def content_state(self, c_feat: Union[np.ndarray, torch.Tensor], *, normalized: bool = True) -> torch.Tensor:
        cf = self._to_core_float(c_feat) if normalized else self.normalize_content(c_feat)
        return self.content_map(cf)

    def shared_state(self, c_feat: torch.Tensor, u: torch.Tensor, *, normalized: bool = True) -> torch.Tensor:
        return self.content_state(c_feat, normalized=normalized) + self.immerse(u)

    @torch.no_grad()
    def fit_content_basis_from_weight(self, rank: Optional[int] = None) -> torch.Tensor:
        W = self.content_map.weight.detach().double()
        u_svd, sv, _ = torch.linalg.svd(W, full_matrices=False)
        keep = sv > (1e-4 * float(sv[0]) if len(sv) and sv[0] > 0 else 1e-4)
        cols = u_svd[:, keep]
        if rank is not None:
            cols = cols[:, : int(rank)]
        self.content_basis = cols.T.float().contiguous().to(self.content_map.weight.device)
        return self.content_basis

    def _serialize_payload(self) -> dict:
        payload = super()._serialize_payload()
        payload["cfg"]["content_dim"] = self.content_dim
        return payload


# ---------------------------------------------------------------------------
# 4. ModelLayerViews & Pushforward / Pullback Geometry
# ---------------------------------------------------------------------------


@dataclass
class ViewLayerStats(LayerStats):
    """Pushed-forward per-layer direction & Bures-Wasserstein OT summary (100% `LayerStats`-compatible)."""

    ot: Optional[SubspaceOT] = None
    ot_null: Optional[SubspaceOT] = None
    mean0: Optional[np.ndarray] = None
    dyn_basis: Optional[np.ndarray] = None


CameraLayerStats = ViewLayerStats


def _pushforward_subspace_ot(
    M_l: np.ndarray,
    mu_l: np.ndarray,
    mu0_s: np.ndarray,
    mu1_s: np.ndarray,
    cov0_s: np.ndarray,
    cov1_s: np.ndarray,
    *,
    k: int = 16,
    reg: float = 1e-3,
    null_basis: Optional[np.ndarray] = None,
) -> SubspaceOT:
    M = np.asarray(M_l, dtype=np.float64)
    if null_basis is not None and len(null_basis):
        M = project_off(M.T, null_basis).T
    m_off = (
        project_off(np.asarray(mu_l, dtype=np.float64), null_basis)
        if (null_basis is not None and len(null_basis))
        else np.asarray(mu_l, dtype=np.float64)
    )
    m0 = m_off + M @ mu0_s
    m1 = m_off + M @ mu1_s
    diff = m1 - m0
    size = float(np.linalg.norm(diff))
    u0 = diff / max(size, 1e-12)

    S_pool = 0.5 * (cov0_s + cov1_s)
    w_p, V_p = np.linalg.eigh(0.5 * (S_pool + S_pool.T))
    w_p = np.maximum(w_p, 0.0)
    F_mat = M @ (V_p * np.sqrt(w_p)[None, :])
    F_perp = F_mat - np.outer(u0, u0 @ F_mat)
    u_svd, sv, _ = np.linalg.svd(F_perp, full_matrices=False)
    valid = int(np.sum(sv > 1e-8))
    k_eff = min(int(k), 1 + valid)
    U = np.vstack([u0[None, :], u_svd[:, : k_eff - 1].T]) if k_eff > 1 else u0[None, :]
    if null_basis is not None and len(null_basis):
        U = project_off(U, null_basis)
    q, _ = np.linalg.qr(U.T)
    U = q.T
    if float(U[0] @ u0) < 0.0:
        U[0] = -U[0]

    UM = U @ M
    mu0_z = U @ m0
    mu1_z = U @ m1
    S0_z = UM @ cov0_s @ UM.T
    S1_z = UM @ cov1_s @ UM.T

    def _bures(A_cov: np.ndarray, B_cov: np.ndarray) -> np.ndarray:
        dim = A_cov.shape[0]
        if dim == 0:
            return np.zeros((0, 0), dtype=np.float64)
        tr_scale = max(float(np.trace(A_cov) + np.trace(B_cov)) / (2.0 * dim), 1e-12)
        r_eff = reg * tr_scale
        if dim == 1:
            return np.array(
                [[np.sqrt((max(float(B_cov[0, 0]), 0.0) + r_eff) / (max(float(A_cov[0, 0]), 0.0) + r_eff))]],
                dtype=np.float64,
            )
        S0_r = 0.5 * (A_cov + A_cov.T) + r_eff * np.eye(dim)
        S1_r = 0.5 * (B_cov + B_cov.T) + r_eff * np.eye(dim)
        eps_s = max(1e-12 * tr_scale, 1e-30)
        S0_h = _sym_pow(S0_r, 0.5, eps=eps_s)
        S0_ih = _sym_pow(S0_r, -0.5, eps=eps_s)
        return S0_ih @ _sym_pow(S0_h @ S1_r @ S0_h, 0.5, eps=max(1e-12 * tr_scale * tr_scale, 1e-30)) @ S0_ih

    A_map = _bures(S0_z, S1_z)
    A_perp = _bures(S0_z[1:, 1:], S1_z[1:, 1:]) if k_eff > 1 else np.zeros((0, 0), dtype=np.float64)
    return SubspaceOT(U=U, mu0=mu0_z, mu1=mu1_z, A_map=A_map, size=size, A_perp=A_perp)


class _ViewEncoder(nn.Module):
    """Single-view PoE encoder `(h - mu) @ proj -> (nu, raw_tau) -> mu_z`."""

    def __init__(self, obs_dim: int, in_dim: int, d_latent: int = 24, hidden: int = 256):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.in_dim = int(in_dim)
        self.d_latent = int(d_latent)
        self.hidden = int(hidden)
        self.register_buffer("mu", torch.zeros(self.obs_dim))
        self.register_buffer("proj", torch.eye(self.obs_dim, self.in_dim))
        self.skip = nn.Linear(self.in_dim, 2 * self.d_latent)
        self.mlp = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, 2 * self.d_latent),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def encode_dist(self, rows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = (rows.float() - self.mu.to(rows.device)) @ self.proj.to(rows.device)
        raw = self.skip(x) + self.mlp(x)
        nu, raw_tau = raw.chunk(2, dim=-1)
        tau = F.softplus(raw_tau) + 1e-3
        prec = 1e-2 + tau
        var = 1.0 / prec
        return (tau * nu) * var, torch.sqrt(var)

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.encode_dist(rows)[0]


def _woodbury_wls_filter(
    A_l: np.ndarray,
    B_l: Optional[np.ndarray] = None,
    diag_var_l: Optional[np.ndarray] = None,
    reg: float = 1e-4,
) -> np.ndarray:
    A = np.asarray(A_l, dtype=np.float64)
    _, K = A.shape
    if diag_var_l is None:
        gram = A.T @ A
        lam = reg * max(float(np.trace(gram)) / max(K, 1), 1e-8)
        return np.linalg.solve(gram + lam * np.eye(K), A.T)

    inv_d = 1.0 / np.maximum(np.asarray(diag_var_l, dtype=np.float64).reshape(-1), 1e-6)
    Dinv_A = inv_d[:, None] * A
    if B_l is not None and B_l.size > 0:
        B = np.asarray(B_l, dtype=np.float64)
        q = B.shape[1]
        Bt_Dinv = B.T * inv_d[None, :]
        M_cap = np.eye(q, dtype=np.float64) + Bt_Dinv @ B
        corr = (inv_d[:, None] * B) @ np.linalg.solve(M_cap, Bt_Dinv @ A)
        Pinv_A = Dinv_A - corr
    else:
        Pinv_A = Dinv_A

    gram = A.T @ Pinv_A
    lam = reg * max(float(np.trace(gram)) / max(K, 1), 1e-8)
    return np.linalg.solve(gram + lam * np.eye(K), Pinv_A.T)


_CameraEncoder = _ViewEncoder


@dataclass
class ModelLayerViews:
    """Per-layer linear views `{mu_l, A_l}`, Woodbury private covariance `{B_l, diag_var_l}`, and PoE chart encoder."""

    model_tag: str
    modality: str
    chart_read_layer: int
    steer_layers: List[int]
    read_layer: int
    scale_layers: List[int]
    encoder: _ViewEncoder
    mu_layers: Dict[int, np.ndarray]
    A_layers: Dict[int, np.ndarray]
    dyn_basis: Dict[int, np.ndarray] = field(default_factory=dict)
    sink_basis: Dict[int, np.ndarray] = field(default_factory=dict)
    B_layers: Dict[int, np.ndarray] = field(default_factory=dict)
    diag_var_layers: Dict[int, np.ndarray] = field(default_factory=dict)
    end_layers: List[int] = field(default_factory=list)
    r2_by_layer: Dict[int, float] = field(default_factory=dict)
    style_r2_by_layer: Dict[int, float] = field(default_factory=dict)
    feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT
    norm_regime: NormRegime = NormRegime.RADIAL_AMPLITUDE
    strength_scale: float = 1.0
    tail_share: float = 1.0
    tail_tau: float = 14.0
    sink_mult: float = 2.5
    one_shot: bool = False
    read_reduce: str = "last"
    start_frac: float = 0.0
    ramp_frac: float = 0.0
    _wls_cache: Dict[int, Any] = field(default_factory=dict, repr=False)

    def to(self, device: Union[str, torch.device]) -> "ModelLayerViews":
        self.encoder = self.encoder.to(device)
        self.encoder.eval()
        return self

    @property
    def sheet_read_layer(self) -> int:
        return int(self.chart_read_layer)

    def _clip_sink_rows_torch(self, rows: torch.Tensor) -> torch.Tensor:
        if (
            self.norm_regime != NormRegime.SINK_AWARE_SPHERICAL
            or rows.shape[0] < 3
            or float(self.sink_mult) <= 0.0
        ):
            return rows
        rf = rows.float()
        norms = rf.norm(dim=-1)
        med = torch.median(norms).clamp(min=1e-8)
        cap = float(self.sink_mult) * med
        scale = (cap / norms.clamp(min=1e-8)).clamp(max=1.0)
        return (rf * scale[:, None]).to(rows.dtype)

    @torch.no_grad()
    def encode_chart(self, rows: torch.Tensor, *, clip_sinks: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = next(self.encoder.parameters()).device
        r_in = self._clip_sink_rows_torch(rows) if clip_sinks else rows
        mu_u, std_u = self.encoder.encode_dist(r_in.to(dev))
        return mu_u.to(rows.device), std_u.to(rows.device)

    def wls_filter(self, layer: int) -> np.ndarray:
        il = int(layer)
        A_l = self.A_layers[il]
        B_l = self.B_layers.get(il)
        d_l = self.diag_var_layers.get(il)
        key = (id(A_l), id(B_l), id(d_l))
        cached = self._wls_cache.get(il)
        if cached is None or cached[0] != key:
            self._wls_cache[il] = (key, _woodbury_wls_filter(A_l, B_l, d_l))
        return self._wls_cache[il][1]

    def scrub_layer_rows(
        self,
        layer: int,
        rows: Union[np.ndarray, torch.Tensor],
    ) -> Union[np.ndarray, torch.Tensor]:
        """Project `rows` `(..., D_l)` off the calibrated spatial/positional `sink_basis[layer]` if present."""
        il = int(layer)
        sb = self.sink_basis.get(il)
        if sb is None or len(sb) == 0:
            return rows
        if isinstance(rows, torch.Tensor):
            sb_t = torch.as_tensor(sb, dtype=torch.float32, device=rows.device)
            rf = rows.float()
            out = rf - (rf @ sb_t.T) @ sb_t
            return out.to(rows.dtype)
        arr = np.asarray(rows, dtype=np.float64)
        sb64 = np.asarray(sb, dtype=np.float64)
        return arr - (arr @ sb64.T) @ sb64

    def read_shared_wls(
        self,
        layer: int,
        rows: Union[np.ndarray, torch.Tensor],
        baseline_row: Optional[np.ndarray] = None,
        *,
        clip_sinks: bool = True,
        scrub_sinks: bool = True,
    ) -> np.ndarray:
        il = int(layer)
        x = rows.detach().float().cpu().numpy() if isinstance(rows, torch.Tensor) else np.asarray(rows, dtype=np.float64)
        x = np.atleast_2d(x).astype(np.float64)
        if (
            clip_sinks
            and self.norm_regime == NormRegime.SINK_AWARE_SPHERICAL
            and len(x) >= 3
            and float(self.sink_mult) > 0.0
        ):
            norms = np.linalg.norm(x, axis=1)
            med = max(float(np.median(norms)), 1e-8)
            cap = float(self.sink_mult) * med
            scale = np.minimum(1.0, cap / np.maximum(norms, 1e-8))
            x = x * scale[:, None]
        origin = self.mu_layers[il] if baseline_row is None else np.asarray(baseline_row, dtype=np.float64)
        xc = x - origin
        if scrub_sinks and il in self.sink_basis and len(self.sink_basis[il]):
            xc = project_off(xc, self.sink_basis[il])
        W = self.wls_filter(il)
        return xc @ W.T

    def core_to_layer_map(self, layer: int, *, use_nullspace: bool = True, scrub_sinks: bool = True) -> np.ndarray:
        il = int(layer)
        C = self.A_layers[il].T.astype(np.float64)
        if use_nullspace and il in self.dyn_basis and len(self.dyn_basis[il]):
            C = project_off(C, self.dyn_basis[il])
        if scrub_sinks and il in self.sink_basis and len(self.sink_basis[il]):
            C = project_off(C, self.sink_basis[il])
        return C

    def content_layer_subspaces(self, core: SharedCore) -> Dict[int, np.ndarray]:
        cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
        if cb.size == 0:
            return {}
        out: Dict[int, np.ndarray] = {}
        for l in self.steer_layers:
            il = int(l)
            if il in self.A_layers:
                pushed = (cb @ np.linalg.pinv(self.A_layers[il])).astype(np.float32)
                out[il] = subspace_basis(list(pushed))
        return out

    def layer_pullback_subspace(
        self,
        core: SharedCore,
        name: str,
        *,
        layers: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        if name not in core.directions:
            raise KeyError(f"unknown direction {name!r} in SharedCore")
        cd = core.directions[name]
        ds = cd.delta_s
        ds_norm = float(np.linalg.norm(ds))
        if ds_norm <= 1e-12:
            return np.zeros((0, core.k_ambient), dtype=np.float32)
        cols: List[np.ndarray] = [(ds / ds_norm).astype(np.float64)]
        check_ls = sorted(set(self.steer_layers if layers is None else layers) | {int(self.read_layer)})
        for l in check_ls:
            il = int(l)
            if il not in self.A_layers:
                continue
            C_l = self.core_to_layer_map(il, use_nullspace=True)
            wls_pb = C_l @ (self.wls_filter(il).T @ ds)
            wn = float(np.linalg.norm(wls_pb))
            if wn > 1e-12:
                cols.append(wls_pb / wn)
            w_vec = self.A_layers[il] @ ds
            dyn = self.dyn_basis.get(il)
            n_vec = project_off(w_vec, dyn) if (dyn is not None and len(dyn)) else w_vec
            n_sz = float(np.linalg.norm(n_vec))
            if n_sz > 1e-12:
                pb = C_l @ (n_vec / n_sz)
                pbn = float(np.linalg.norm(pb))
                if pbn > 1e-12:
                    cols.append(pb / pbn)
        Q, R = np.linalg.qr(np.column_stack(cols), mode="reduced")
        keep = np.abs(np.diag(R)) > 1e-4
        max_rank = max(2, int(core.d_latent) // 3)
        return Q[:, keep][:, :max_rank].T.astype(np.float32)

    def pushforward_stats(self, core: SharedCore, name: str, k_ot: int = 16) -> Dict[int, CameraLayerStats]:
        if name not in core.directions:
            raise KeyError(f"unknown direction {name!r} (available: {sorted(core.directions)})")
        cd: ChartDirection = core.directions[name]
        diff_s = cd.delta_s
        cov0 = cd.cov0_s if cd.cov0_s is not None else np.eye(core.k_ambient, dtype=np.float64) * 0.1
        cov1 = cd.cov1_s if cd.cov1_s is not None else cov0
        out: Dict[int, ViewLayerStats] = {}
        for l in self.scale_layers:
            il = int(l)
            if il not in self.A_layers:
                continue
            A_l = self.A_layers[il]
            mu_l = self.mu_layers[il]
            dyn = self.dyn_basis.get(il)
            m0 = mu_l + A_l @ cd.mu0_s
            w_vec = A_l @ diff_s
            w_sz = max(float(np.linalg.norm(w_vec)), 1e-8)
            w_dir = w_vec / w_sz
            n_vec = project_off(w_vec, dyn) if (dyn is not None and len(dyn)) else w_vec
            n_sz = max(float(np.linalg.norm(n_vec)), 1e-8)
            n_dir = n_vec / n_sz
            if cd.cov0_s is None and cd.cov1_s is None:
                ot = SubspaceOT(U=w_dir[None, :], mu0=np.array([float(m0 @ w_dir)]), mu1=np.array([float(m0 @ w_dir) + w_sz]), A_map=np.ones((1, 1)), size=w_sz, A_perp=np.empty((0, 0)))
                ot_n = SubspaceOT(U=n_dir[None, :], mu0=np.array([float(m0 @ n_dir)]), mu1=np.array([float(m0 @ n_dir) + n_sz]), A_map=np.ones((1, 1)), size=n_sz, A_perp=np.empty((0, 0)))
            else:
                ot = _pushforward_subspace_ot(A_l, mu_l, cd.mu0_s, cd.mu1_s, cov0, cov1, k=k_ot, null_basis=None)
                ot_n = _pushforward_subspace_ot(A_l, mu_l, cd.mu0_s, cd.mu1_s, cov0, cov1, k=k_ot, null_basis=dyn)
            out[il] = ViewLayerStats(
                whole_dir=w_dir,
                whole_size=w_sz,
                whole_base=float(m0 @ w_dir),
                null_dir=n_dir,
                null_size=n_sz,
                null_base=float(m0 @ n_dir),
                ot=ot,
                ot_null=ot_n,
                mean0=m0,
                dyn_basis=dyn,
            )
        return out

    def register_contrast(
        self,
        core: SharedCore,
        name: str,
        neu_rows: Union[np.ndarray, torch.Tensor],
        tgt_rows: Union[np.ndarray, torch.Tensor],
        *,
        layer: Optional[int] = None,
        chart_neu_rows: Optional[Union[np.ndarray, torch.Tensor]] = None,
        chart_tgt_rows: Optional[Union[np.ndarray, torch.Tensor]] = None,
        label: Optional[str] = None,
        category: str = "custom",
        steps: int = 80,
    ) -> ChartDirection:
        il = int(self.read_layer if layer is None else layer)
        if il not in self.A_layers:
            il = int(self.chart_read_layer if int(self.chart_read_layer) in self.A_layers else next(iter(self.A_layers)))
        s0 = self.read_shared_wls(il, neu_rows)
        s1 = self.read_shared_wls(il, tgt_rows)
        cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
        if cb.size > 0:
            s0 = s0 - (s0 @ cb.T) @ cb
            s1 = s1 - (s1 @ cb.T) @ cb
        mu0_s = s0.mean(axis=0)
        mu1_s = s1.mean(axis=0)
        ds_tgt = mu1_s - mu0_s
        cov0_s = np.cov(s0.T) if len(s0) > core.k_ambient else None
        cov1_s = np.cov(s1.T) if len(s1) > core.k_ambient else None

        has_crl_neu = chart_neu_rows is not None or il == int(self.chart_read_layer)
        has_crl_tgt = chart_tgt_rows is not None or il == int(self.chart_read_layer)
        if has_crl_neu:
            c_neu_t = torch.as_tensor(chart_neu_rows if chart_neu_rows is not None else neu_rows, dtype=torch.float32)
            u0_all = self.encode_chart(c_neu_t)[0].detach().cpu().numpy()
            u_anch = u0_all[: min(len(u0_all), 512)]
        elif core.dials is not None:
            u0_all = None
            u_anch = core.dials.global_mean[None, :].astype(np.float32)
        else:
            u0_all = None
            u_anch = np.zeros((1, core.d_latent), dtype=np.float32)

        du_fit, _ = core.fit_chart_pullback(u_anch, ds_tgt, steps=steps)
        w_cal = None
        if u0_all is not None and has_crl_tgt and len(u0_all) >= 2:
            c_tgt_t = torch.as_tensor(chart_tgt_rows if chart_tgt_rows is not None else tgt_rows, dtype=torch.float32)
            u1_all = self.encode_chart(c_tgt_t)[0].detach().cpu().numpy()
            if len(u1_all) >= 2:
                Xb = np.vstack([u0_all, u1_all]).astype(np.float64)
                Xb = Xb - Xb.mean(axis=0)
                yb = np.concatenate([np.zeros(len(u0_all)), np.ones(len(u1_all))])
                yb = yb - yb.mean()
                gram_b = (Xb.T @ Xb) / max(len(Xb), 1)
                lam_b = 1e-2 * max(float(np.trace(gram_b)) / max(Xb.shape[1], 1), 1e-6)
                w_raw = np.linalg.solve(gram_b + lam_b * np.eye(Xb.shape[1]), (Xb.T @ yb) / max(len(Xb), 1))
                gain = float(np.dot(w_raw, du_fit))
                if abs(gain) > 1e-6:
                    w_cal = w_raw / gain

        cd = ChartDirection(
            name=str(name),
            label=str(label or name),
            category=str(category),
            delta_u=du_fit,
            mu0_s=mu0_s,
            mu1_s=mu1_s,
            cov0_s=cov0_s,
            cov1_s=cov1_s,
            readout_w=w_cal,
            pairs=int(min(len(s0), len(s1))),
        )
        core.register_direction(cd)
        return cd

    def register_layer_contrast(
        self,
        core: SharedCore,
        name: str,
        layer_stats: Mapping[int, LayerStats],
        *,
        label: Optional[str] = None,
        category: str = "custom",
        guard: Optional[FlowManifoldGuard] = None,
        dial_delta_u: Optional[np.ndarray] = None,
        pairs: int = 8,
    ) -> ChartDirection:
        """Register a conditional multi-layer contrast `{l: LayerStats}` onto `core` and `self.A_layers` losslessly.

        Combines:
          1. **Zero-shot cross-model component (`du_shared`)**: pulls `{st_l.null_dir * st_l.null_size}` at the
             semantic peak layers back into `S` via `wls_filter(l)` and fits `du_shared` on `core` so partner
             models (`SD-1.5 <-> Sana <-> SDXL <-> Lumina`) inherit the shared palette/lighting/style projection.
          2. **Exact orthogonal teacher component (`du_novel`)**: allocates a direction in the unused ambient
             subspace `span(content_basis, dials, other_directions)^perp` and updates `self.A_layers[l]` via a
             rank-1 orthogonal outer product so `A_l @ ds_new == dh_cond[l]` across ALL stored layers `0..L-1`
             without altering `content_basis`, `dials`, or any previously registered direction (`< 1e-13`).
        """
        slug = re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")[:40]
        if not slug:
            raise ValueError("Direction `name` must contain at least one alphanumeric character.")

        K = int(core.k_ambient)
        D_u = int(core.d_latent)
        cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
        P_sty = (np.eye(K, dtype=np.float64) - cb.T @ cb) if cb.size > 0 else np.eye(K, dtype=np.float64)

        u0 = (
            core.dials.global_mean.astype(np.float32)
            if core.dials is not None
            else np.zeros(D_u, dtype=np.float32)
        )
        with torch.no_grad():
            s0_raw = core.immerse(torch.as_tensor(u0[None, :], dtype=torch.float32))[0].detach().cpu().numpy().astype(np.float64)
            J0 = core.jacobian(torch.as_tensor(u0[None, :], dtype=torch.float32))[0].detach().cpu().numpy().astype(np.float64)
        s0_sty = P_sty @ s0_raw

        # 1. Shared WLS pullback across semantic peak layers for zero-shot partner-model transfer
        avail_ls = sorted(int(l) for l in self.A_layers.keys() if int(l) in layer_stats)
        if not avail_ls:
            raise ValueError("`layer_stats` has no overlapping layers with `views.A_layers`.")
        sem_ls = [l for l in self.select_layers(core, goal="semantic", max_steer_layers=4)[0] if l in layer_stats] or avail_ls
        ds_wls_list = []
        for l in sem_ls:
            dh_l = np.asarray(layer_stats[l].null_dir, dtype=np.float64) * float(layer_stats[l].null_size)
            ds_wls_list.append(self.wls_filter(l) @ dh_l)
        ds_wls = P_sty @ np.mean(ds_wls_list, axis=0)
        du_shared, _ = core.fit_chart_pullback(u0[None, :], ds_wls, steps=60)
        sh_norm = float(np.linalg.norm(du_shared))
        if sh_norm > 0.90:
            du_shared = (du_shared * (0.90 / sh_norm)).astype(np.float32)

        # 2. Protected ambient subspace: `content_basis` + `dials` + all OTHER existing directions
        lock_rows: List[np.ndarray] = []
        if cb.size > 0:
            lock_rows.append(cb)
        if core.dials is not None and len(core.dials.names) > 0:
            with torch.no_grad():
                dial_ds = np.stack(
                    [
                        P_sty
                        @ (
                            core.immerse(torch.as_tensor((u0 + core.dials.direction(dn, unit="sd"))[None, :], dtype=torch.float32))[0]
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                            - s0_raw
                        )
                        for dn in core.dials.names
                    ],
                    axis=0,
                )
            lock_rows.append(dial_ds)
        for k_other, cd_other in core.directions.items():
            if k_other != slug:
                lock_rows.append((P_sty @ cd_other.delta_s)[None, :])

        B_used = orthonormal_basis(np.vstack(lock_rows)) if lock_rows else np.zeros((0, K), dtype=np.float64)
        P_unused = np.eye(K, dtype=np.float64) - (B_used.T @ B_used if B_used.size > 0 else 0.0)

        # Dial-orthogonal chart basis `Q_perp` (and orthogonal to existing `delta_u`s when degrees of freedom remain)
        if core.dials is not None and len(core.dials.names) > 0:
            Q_d, _ = np.linalg.qr(core.dials.readout_filters)
            P_u_perp = np.eye(D_u, dtype=np.float64) - Q_d @ Q_d.T
            u_svd, sv_u, _ = np.linalg.svd(P_u_perp)
            Q_perp = u_svd[:, sv_u > 1e-5]
        else:
            Q_d = np.zeros((D_u, 0), dtype=np.float64)
            Q_perp = np.eye(D_u, dtype=np.float64)

        other_u = [
            Q_perp.T @ np.asarray(cd_o.delta_u, dtype=np.float64)
            for k_o, cd_o in core.directions.items()
            if k_o != slug
        ]
        cand_basis = Q_perp
        if other_u and len(other_u) < Q_perp.shape[1]:
            B_ou = orthonormal_basis(np.stack(other_u, axis=0))
            P_ou = np.eye(Q_perp.shape[1], dtype=np.float64) - B_ou.T @ B_ou
            u_o, sv_o, _ = np.linalg.svd(P_ou)
            if np.any(sv_o > 1e-4):
                cand_basis = Q_perp @ u_o[:, sv_o > 1e-4]

        _, sv_lev, vt_lev = np.linalg.svd(P_unused @ J0 @ cand_basis, full_matrices=False)
        q_free = cand_basis @ vt_lev[0] if len(sv_lev) > 0 else Q_perp[:, 0]
        if float(np.dot(q_free, du_shared)) < 0.0:
            q_free = -q_free

        if dial_delta_u is not None and Q_d.size > 0:
            du_dial_part = Q_d @ (Q_d.T @ np.asarray(dial_delta_u, dtype=np.float64))
            dn_nrm = float(np.linalg.norm(du_dial_part))
            if dn_nrm > 0.65:
                du_dial_part = du_dial_part * (0.65 / dn_nrm)
        elif Q_d.size > 0:
            du_dial_part = Q_d @ (Q_d.T @ du_shared.astype(np.float64)) * 0.60
        else:
            du_dial_part = np.zeros(D_u, dtype=np.float64)

        du_shared_orth = du_shared.astype(np.float64) - (Q_d @ (Q_d.T @ du_shared.astype(np.float64)) if Q_d.size > 0 else 0.0)
        du_raw = (du_dial_part + 0.55 * du_shared_orth + 1.25 * q_free).astype(np.float32)

        if guard is not None:
            _, step_15 = guard.clamp_step(
                core.prior_flow,
                torch.as_tensor(u0[None, :], dtype=torch.float32),
                torch.as_tensor((1.5 * du_raw)[None, :], dtype=torch.float32),
            )
            du_final = (step_15[0].detach().cpu().numpy() / 1.5).astype(np.float32)
            if float(np.linalg.norm(du_final)) < 0.6:
                du_final = (du_raw * (0.85 / max(float(np.linalg.norm(du_raw)), 1e-8))).astype(np.float32)
        else:
            du_final = du_raw

        with torch.no_grad():
            s1_raw = core.immerse(torch.as_tensor((u0 + du_final)[None, :], dtype=torch.float32))[0].detach().cpu().numpy().astype(np.float64)
        ds_new = P_sty @ (s1_raw - s0_raw)
        ds_free = P_unused @ ds_new
        free_n2 = float(np.dot(ds_free, ds_free))

        if free_n2 > 1e-6:
            for il in avail_ls:
                dh_true = np.asarray(layer_stats[il].null_dir, dtype=np.float64) * float(layer_stats[il].null_size)
                A_old = self.A_layers[il]
                h_mean0 = A_old @ s0_sty + self.mu_layers[il]
                A_upd = A_old + np.outer(dh_true - A_old @ ds_new, ds_free / free_n2)
                self.A_layers[il] = A_upd
                self.mu_layers[il] = h_mean0 - A_upd @ s0_sty

        du_f64 = du_final.astype(np.float64)
        w_cal = du_f64 / max(float(np.dot(du_f64, du_f64)), 1e-12)
        cd = ChartDirection(
            name=slug,
            label=str(label or name),
            category=str(category),
            delta_u=du_final,
            mu0_s=s0_sty.copy(),
            mu1_s=(s0_sty + ds_new).copy(),
            cov0_s=np.eye(K, dtype=np.float64) * 0.08,
            cov1_s=np.eye(K, dtype=np.float64) * 0.08,
            readout_w=w_cal,
            pairs=int(pairs),
        )
        core.register_direction(cd)
        return cd

    def to_sheet(self, core: SharedCore, device: Union[str, torch.device] = "cpu") -> "ManifoldSheet":
        """Build a `ManifoldSheet` backed by this camera's PoE encoder + `core.immerse` + null-projected `{A_l}`."""
        dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
        enc = self.encoder.to(dev)
        enc.eval()
        core_dev = core.to(dev)
        core_dev.eval()
        c2l: Dict[int, torch.Tensor] = {}
        for l in self.steer_layers:
            il = int(l)
            if il not in self.A_layers:
                continue
            C = self.core_to_layer_map(il, use_nullspace=True)
            c2l[il] = torch.as_tensor(C, dtype=torch.float32, device=dev)
        return ManifoldSheet(
            read_layer=int(self.chart_read_layer),
            encode_fn=lambda rows: enc(rows.to(dev)),
            decode_fn=lambda u: core_dev.immerse(u.to(dev)),
            core_to_layer=c2l,
        )

    def direction_sheet_delta(
        self,
        core: SharedCore,
        name: str,
        baseline_x: torch.Tensor,
        target_norms: Optional[Mapping[int, float]] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> Tuple["ManifoldSheet", np.ndarray]:
        """Return `(recentered_sheet, calibrated_delta_u)` for canonical direction `name`."""
        cd = core.directions[name]
        sheet = self.to_sheet(core, device=device)
        z0 = sheet.coords(baseline_x.to(device))[0]
        sheet = sheet.recenter(z0)
        if target_norms is None:
            pf = self.pushforward_stats(core, name)
            target_norms = {l: pf[l].null_size for l in self.steer_layers if l in pf}
        dz = calibrate_sheet_delta(sheet, cd.delta_u, target_norms)
        return sheet, dz

    def phonetic_layer_subspaces(self, core: SharedCore) -> Dict[int, np.ndarray]:
        """Push `core.content_basis (r, K)` into each steered layer as an orthonormal `(r_l, d_l)` subspace."""
        vp = core.content_basis.detach().cpu().numpy().astype(np.float32)
        if vp.size == 0:
            return {}
        out: Dict[int, np.ndarray] = {}
        for l in self.steer_layers:
            il = int(l)
            if il in self.A_layers:
                pushed = vp @ self.A_layers[il].T.astype(np.float32)
                out[il] = subspace_basis(list(pushed))
        return out

    def phonetic_lead_stats(self, core: SharedCore) -> Dict[int, LayerStats]:
        """1-D `LayerStats` along leading content/phonetic component `content_basis[0]` for UI strips & metering."""
        vp = core.content_basis.detach().cpu().numpy().astype(np.float64)
        v0 = vp[0] if len(vp) else np.eye(1, core.k_ambient, dtype=np.float64)[0]
        out: Dict[int, LayerStats] = {}
        for l in self.scale_layers:
            il = int(l)
            if il in self.A_layers:
                vec = self.A_layers[il] @ v0
                sz = max(float(np.linalg.norm(vec)), 1e-6)
                out[il] = stats_from_direction(vec / sz, self.mu_layers[il], size=sz, dyn_basis=self.dyn_basis.get(il))
        return out

    def layer_geometry(self, core: SharedCore) -> Dict[str, Any]:
        """Return intrinsic per-layer coordinates `(style_r2, output_alignment, style_fisher_trace, content_fisher_share, ...)`."""
        return intrinsic_layer_geometry(
            core,
            self.A_layers,
            B_layers=self.B_layers,
            diag_var_layers=self.diag_var_layers,
            style_r2_by_layer=self.style_r2_by_layer,
            dyn_basis=self.dyn_basis,
        )

    def select_layers(
        self,
        core: SharedCore,
        *,
        goal: str = "auto",
        max_steer_layers: Optional[int] = None,
        update_in_place: bool = False,
    ) -> Tuple[List[int], int, Dict[str, Any]]:
        """Choose `(steer_layers, read_layer, diagnostics)` from intrinsic `(R^2_style, c_out, I_style)` coordinates."""
        eff_goal = ("look_keep_shapes" if self.modality == "image" else "semantic") if goal == "auto" else str(goal)
        sl, rl, diag = select_intrinsic_layers(
            core,
            self.A_layers,
            B_layers=self.B_layers,
            diag_var_layers=self.diag_var_layers,
            style_r2_by_layer=self.style_r2_by_layer,
            dyn_basis=self.dyn_basis,
            goal=eff_goal,
            one_shot=self.one_shot,
            max_steer_layers=max_steer_layers,
        )
        if update_in_place:
            self.steer_layers = list(sl)
            self.read_layer = int(rl)
            if int(self.chart_read_layer) not in self.A_layers:
                self.chart_read_layer = int(sl[0])
        return sl, rl, diag

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "kind": "ModelLayerViews",
                "model_tag": self.model_tag,
                "modality": self.modality,
                "chart_read_layer": int(self.chart_read_layer),
                "steer_layers": [int(l) for l in self.steer_layers],
                "read_layer": int(self.read_layer),
                "end_layers": [int(l) for l in self.end_layers],
                "scale_layers": [int(l) for l in self.scale_layers],
                "enc_cfg": {
                    "obs_dim": self.encoder.obs_dim,
                    "in_dim": self.encoder.in_dim,
                    "d_latent": self.encoder.d_latent,
                    "hidden": self.encoder.hidden,
                },
                "enc_state": {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()},
                "mu_layers": {int(l): torch.as_tensor(np.asarray(v, dtype=np.float64)) for l, v in self.mu_layers.items()},
                "A_layers": {int(l): torch.as_tensor(np.asarray(v, dtype=np.float64)) for l, v in self.A_layers.items()},
                "dyn_basis": {int(l): torch.as_tensor(np.asarray(v, dtype=np.float64)) for l, v in self.dyn_basis.items()},
                "sink_basis": {int(l): torch.as_tensor(np.asarray(v, dtype=np.float64)) for l, v in self.sink_basis.items()},
                "B_layers": {int(l): torch.as_tensor(np.asarray(v, dtype=np.float64)) for l, v in self.B_layers.items()},
                "diag_var_layers": {int(l): torch.as_tensor(np.asarray(v, dtype=np.float64)) for l, v in self.diag_var_layers.items()},
                "r2_by_layer": {int(l): float(v) for l, v in self.r2_by_layer.items()},
                "style_r2_by_layer": {int(l): float(v) for l, v in self.style_r2_by_layer.items()},
                "feedback_regime": self.feedback_regime.value,
                "norm_regime": self.norm_regime.value,
                "strength_scale": float(self.strength_scale),
                "tail_share": float(self.tail_share),
                "tail_tau": float(self.tail_tau),
                "sink_mult": float(self.sink_mult),
                "one_shot": bool(self.one_shot),
                "read_reduce": str(self.read_reduce),
                "start_frac": float(self.start_frac),
                "ramp_frac": float(self.ramp_frac),
            },
            p,
        )
        return p

    @classmethod
    def load(cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu", profile: Any = None) -> "ModelLayerViews":
        p = Path(path)
        try:
            blob = torch.load(p, map_location="cpu", weights_only=True)
        except Exception:
            blob = torch.load(p, map_location="cpu", weights_only=False)

        def _np64(x: Any) -> np.ndarray:
            return x.detach().cpu().numpy().astype(np.float64) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)

        enc = _ViewEncoder(**blob["enc_cfg"])
        enc.load_state_dict(blob["enc_state"])
        enc.eval()

        if blob.get("kind") not in ("ModelLayerViews", "ModelCamera") and "sheet_read_layer" in blob:
            fb = FeedbackRegime.TRAJECTORY_SHIFT
            nr = NormRegime.RADIAL_AMPLITUDE
            s_scale, t_share, t_tau, one_shot, reduce = 1.0, 1.0, 14.0, False, "last"
            if profile is not None:
                if getattr(profile, "open_loop", None) is not None and float(profile.open_loop) <= 0.0:
                    fb = FeedbackRegime.CLOSED_LOOP
                if bool(getattr(profile, "preserve_norm", False)):
                    nr = NormRegime.SPHERICAL
                s_scale = float(getattr(profile, "strength_scale", 1.0))
                t_share = float(getattr(profile, "tail_share", 1.0))
                t_tau = float(getattr(profile, "tail_tau", 14.0))
                one_shot = bool(getattr(profile, "one_shot", False))
                reduce = str(getattr(profile, "read_reduce", "last"))

            cam_a_keys = {int(l) for l in blob["A_layers"].keys()}
            raw_sl = [int(l) for l in (getattr(profile, "steer_layers", None) or blob["steer_layers"])]
            eff_sl = [l for l in raw_sl if l in cam_a_keys] or [int(l) for l in blob["steer_layers"] if int(l) in cam_a_keys]
            raw_rl = int(getattr(profile, "read_layer", blob["read_layer"]))
            eff_rl = raw_rl if raw_rl in cam_a_keys else int(blob["read_layer"])
            return cls(
                model_tag=blob["model_tag"],
                modality="speech",
                chart_read_layer=int(blob["sheet_read_layer"]),
                steer_layers=eff_sl,
                read_layer=eff_rl,
                scale_layers=[int(l) for l in blob["scale_layers"]],
                encoder=enc.to(device),
                mu_layers={int(l): _np64(v) for l, v in blob["mu_layers"].items()},
                A_layers={int(l): _np64(v) for l, v in blob["A_layers"].items()},
                dyn_basis={int(l): _np64(v) for l, v in blob.get("dyn_basis", {}).items()},
                end_layers=[int(l) for l in blob.get("end_layers", [])],
                r2_by_layer={int(l): float(v) for l, v in blob.get("r2_by_layer", {}).items()},
                style_r2_by_layer={int(l): float(v) for l, v in blob.get("delivery_r2_by_layer", {}).items()},
                feedback_regime=fb,
                norm_regime=nr,
                strength_scale=s_scale,
                tail_share=t_share,
                tail_tau=t_tau,
                one_shot=one_shot,
                read_reduce=reduce,
            )

        cam_a_keys = {int(l) for l in blob["A_layers"].keys()}
        eff_sl = [int(l) for l in blob["steer_layers"]]
        eff_rl = int(blob["read_layer"])
        fb_m = FeedbackRegime(blob.get("feedback_regime", FeedbackRegime.TRAJECTORY_SHIFT.value))
        nr_m = NormRegime(blob.get("norm_regime", NormRegime.RADIAL_AMPLITUDE.value))
        s_scale_m = float(blob.get("strength_scale", 1.0))
        sink_m = float(blob.get("sink_mult", 2.5))
        s_frac_m = float(blob.get("start_frac", 0.0))
        r_frac_m = float(blob.get("ramp_frac", 0.0))

        if profile is not None:
            prof_sl = getattr(profile, "steer_layers", None)
            if prof_sl:
                cand_sl = [int(l) for l in prof_sl if int(l) in cam_a_keys]
                if cand_sl:
                    eff_sl = cand_sl
            prof_rl = getattr(profile, "read_layer", None)
            if prof_rl is not None and int(prof_rl) in cam_a_keys:
                eff_rl = int(prof_rl)
            if getattr(profile, "open_loop", None) is not None and float(profile.open_loop) <= 0.0:
                fb_m = FeedbackRegime.CLOSED_LOOP
            if getattr(profile, "preserve_norm", None) is not None and bool(profile.preserve_norm):
                if nr_m == NormRegime.RADIAL_AMPLITUDE:
                    nr_m = NormRegime.SINK_AWARE_SPHERICAL if float(getattr(profile, "sink_mult", sink_m)) > 0 else NormRegime.SPHERICAL
            if getattr(profile, "strength_scale", None) is not None:
                s_scale_m = float(profile.strength_scale)
            if getattr(profile, "sink_mult", None) is not None:
                sink_m = float(profile.sink_mult)
            if getattr(profile, "start_frac", None) is not None:
                s_frac_m = float(profile.start_frac)
            if getattr(profile, "ramp_frac", None) is not None:
                r_frac_m = float(profile.ramp_frac)

        return cls(
            model_tag=blob["model_tag"],
            modality=blob.get("modality", "generic"),
            chart_read_layer=int(blob["chart_read_layer"]),
            steer_layers=eff_sl,
            read_layer=eff_rl,
            scale_layers=[int(l) for l in blob["scale_layers"]],
            encoder=enc.to(device),
            mu_layers={int(l): _np64(v) for l, v in blob["mu_layers"].items()},
            A_layers={int(l): _np64(v) for l, v in blob["A_layers"].items()},
            dyn_basis={int(l): _np64(v) for l, v in blob.get("dyn_basis", {}).items()},
            sink_basis={int(l): _np64(v) for l, v in blob.get("sink_basis", {}).items()},
            B_layers={int(l): _np64(v) for l, v in blob.get("B_layers", {}).items()},
            diag_var_layers={int(l): _np64(v) for l, v in blob.get("diag_var_layers", {}).items()},
            end_layers=[int(l) for l in blob.get("end_layers", [])],
            r2_by_layer={int(l): float(v) for l, v in blob.get("r2_by_layer", {}).items()},
            style_r2_by_layer={int(l): float(v) for l, v in blob.get("style_r2_by_layer", {}).items()},
            feedback_regime=fb_m,
            norm_regime=nr_m,
            strength_scale=s_scale_m,
            tail_share=float(blob.get("tail_share", 1.0)),
            tail_tau=float(blob.get("tail_tau", 14.0)),
            sink_mult=sink_m,
            one_shot=bool(blob.get("one_shot", False)),
            read_reduce=str(blob.get("read_reduce", "last")),
            start_frac=s_frac_m,
            ramp_frac=r_frac_m,
        )


ModelCamera = ModelLayerViews


def layer_fisher_information(
    A_l: np.ndarray,
    B_l: Optional[np.ndarray] = None,
    diag_var_l: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute the exact `K x K` Fisher Information matrix `I_l = A_l^T Sigma_l^-1 A_l` in shared manifold coordinates.

    Why this matters:
      - Raw hidden states `h_l in R^{d_l}` have arbitrary layer widths `d_l` and private noise scales
        `Sigma_l = B_l B_l^T + diag(sigma_l^2)`, so raw activation norms cannot be compared across models or stages.
      - Pulling precision back into the `SharedCore` ambient space yields `I_l in R^{K x K}`, which has NO model
        dimension `d_l` and NO layer-index dependency: for any unit shared direction `u in R^K`, `u^T I_l u` is the
        exact squared Mahalanobis signal-to-noise ratio of `u` at layer `l`, computed in `O(d_l * (K + r)^2)` via Woodbury.
    """
    A = np.asarray(A_l, dtype=np.float64)
    if diag_var_l is None:
        return 0.5 * (A.T @ A + (A.T @ A).T)
    d = np.maximum(np.asarray(diag_var_l, dtype=np.float64).reshape(-1), 1e-5)
    inv_d = 1.0 / d
    inv_A = inv_d[:, None] * A
    if B_l is not None:
        B = np.asarray(B_l, dtype=np.float64)
        if B.ndim == 2 and B.shape[1] > 0:
            ib = inv_d[:, None] * B
            M_w = np.linalg.inv(np.eye(B.shape[1], dtype=np.float64) + B.T @ ib)
            Sinv_A = inv_A - ib @ (M_w @ (B.T @ inv_A))
            I_mat = A.T @ Sinv_A
            return 0.5 * (I_mat + I_mat.T)
    I_mat = A.T @ inv_A
    return 0.5 * (I_mat + I_mat.T)


def intrinsic_layer_geometry(
    core: SharedCore,
    A_layers: Mapping[int, np.ndarray],
    *,
    B_layers: Optional[Mapping[int, np.ndarray]] = None,
    diag_var_layers: Optional[Mapping[int, np.ndarray]] = None,
    style_r2_by_layer: Optional[Mapping[int, float]] = None,
    dyn_basis: Optional[Mapping[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Compute dimensionless intrinsic coordinates for every layer `l`, replacing `%`-depth rules of thumb.

    Why `%`-depth rules fail across architectures:
      1. Fractional depth is non-uniform: `Sana-1.6B` hits its semantic shared-core peak at `L=7/20` (`35%`),
         `Sana-0.6B` at `L=13/28` (`46%`), `Lumina-Next` at `L=15/24` (`62%`), and `Qwen2.5-0.5B` at `L=17/24` (`71%`),
         yet ALL of them sit at the same intrinsic output-frame cosine `c_out ~ +0.30..0.38` (~70 deg from output).
      2. U-Net skip dilution: `SD-1.5` (`L=8`, `up_blocks[3]`) and `SDXL` (`L=6`, `up_blocks[2]`) concatenate raw
         high-res skip features from `down_blocks[0]`, collapsing `||A_style||_F` ~20x (`165.8 -> 9.3`) and doubling
         `content_fisher_share`. Blind `[L-2, L-1]` rules pick the skip-diluted block instead of `up_blocks[1..2]`.
      3. Causal LLM unembedding collapse: in `Qwen2.5` (`L=23`) and `MiniCPM5` (`L=41`), `style_r2` drops to `0.000`
         at the final next-token head as hidden states commit to discrete token logits.
    """
    ls = sorted(int(l) for l in A_layers.keys())
    if not ls:
        raise ValueError("`A_layers` must contain at least one layer.")

    K = int(core.k_ambient)
    cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
    P_cont = (cb.T @ cb) if cb.size > 0 else np.zeros((K, K), dtype=np.float64)
    P_styl = np.eye(K, dtype=np.float64) - P_cont

    I_matrices: Dict[int, np.ndarray] = {}
    style_fisher: Dict[int, float] = {}
    content_share: Dict[int, float] = {}
    style_gain: Dict[int, float] = {}
    null_ret: Dict[int, float] = {}
    eff_r2: Dict[int, float] = {}

    for l in ls:
        A_l = np.asarray(A_layers[l], dtype=np.float64)
        B_l = B_layers.get(l) if B_layers is not None else None
        d_l = diag_var_layers.get(l) if diag_var_layers is not None else None
        I_l = layer_fisher_information(A_l, B_l, d_l)
        I_matrices[l] = I_l
        tr_tot = max(float(np.trace(I_l)), 1e-12)
        tr_sty = max(0.0, float(np.trace(P_styl @ I_l)))
        tr_cnt = max(0.0, float(np.trace(P_cont @ I_l)))
        style_fisher[l] = tr_sty
        content_share[l] = tr_cnt / tr_tot

        A_sty = A_l @ P_styl
        gain_l = float(np.linalg.norm(A_sty))
        style_gain[l] = gain_l

        dyn_l = dyn_basis.get(l) if dyn_basis is not None else None
        if dyn_l is not None and len(dyn_l) > 0 and gain_l > 1e-12:
            A_null = project_off(A_sty.T, dyn_l).T
            null_ret[l] = float(np.linalg.norm(A_null) / gain_l)
        else:
            null_ret[l] = 1.0

        if style_r2_by_layer is not None and l in style_r2_by_layer:
            eff_r2[l] = max(0.0, float(style_r2_by_layer[l]))
        else:
            # Closed-form Wiener SNR proxy `tr(I_sty) / (tr(I_sty) + K)` when held-out `style_r2` was not passed
            eff_r2[l] = tr_sty / (tr_sty + float(max(K, 1)))

    dims = [np.asarray(A_layers[l]).shape[0] for l in ls]
    same_width = len(set(dims)) == 1
    out_cos: Dict[int, float] = {}
    adj_cos: Dict[int, float] = {}
    A_last_sty = np.asarray(A_layers[ls[-1]], dtype=np.float64) @ P_styl
    norm_last = max(float(np.linalg.norm(A_last_sty)), 1e-12)

    adj_vals: List[float] = []
    for idx, l in enumerate(ls):
        A_sty = np.asarray(A_layers[l], dtype=np.float64) @ P_styl
        nl = max(float(np.linalg.norm(A_sty)), 1e-12)
        if A_sty.shape == A_last_sty.shape:
            out_cos[l] = float(np.sum(A_sty * A_last_sty) / (nl * norm_last))
        else:
            out_cos[l] = 0.0
        if idx > 0:
            A_prev = np.asarray(A_layers[ls[idx - 1]], dtype=np.float64) @ P_styl
            if A_sty.shape == A_prev.shape:
                np_prev = max(float(np.linalg.norm(A_prev)), 1e-12)
                c_a = float(np.sum(A_sty * A_prev) / (nl * np_prev))
                adj_cos[l] = c_a
                adj_vals.append(c_a)

    # A stack is a true additive residual stream iff all blocks share one width AND adjacent blocks
    # maintain positive coordinate continuity (`median(cos(A_l, A_{l-1})) >= 0.50`). Multi-scale U-Nets
    # (`same_width=False`) and uncoupled stage stacks have `is_residual_stream=False`.
    is_residual_stream = bool(same_width and (len(adj_vals) == 0 or float(np.median(adj_vals)) >= 0.50))

    # Semantic peak: highest content-deconfounded shared-manifold decodability `R^2_style(l) * (1 - content_share(l))`
    sem_raw = {l: eff_r2[l] * (1.0 - content_share[l]) * (null_ret[l] ** 2) for l in ls}
    peak_l = max(ls, key=lambda l: (sem_raw[l], -l))

    return {
        "layers": ls,
        "same_width": same_width,
        "is_residual_stream": is_residual_stream,
        "semantic_peak_layer": int(peak_l),
        "style_r2": {l: round(eff_r2[l], 4) for l in ls},
        "style_fisher_trace": {l: round(style_fisher[l], 4) for l in ls},
        "content_fisher_share": {l: round(content_share[l], 4) for l in ls},
        "style_gain": {l: round(style_gain[l], 4) for l in ls},
        "output_alignment": {l: round(out_cos[l], 4) for l in ls},
        "adjacent_continuity": {l: round(adj_cos[l], 4) for l in adj_cos},
        "null_retention": {l: round(null_ret[l], 4) for l in ls},
        "_I_matrices": I_matrices,
    }


def select_intrinsic_layers(
    core: SharedCore,
    A_layers: Mapping[int, np.ndarray],
    *,
    B_layers: Optional[Mapping[int, np.ndarray]] = None,
    diag_var_layers: Optional[Mapping[int, np.ndarray]] = None,
    style_r2_by_layer: Optional[Mapping[int, float]] = None,
    dyn_basis: Optional[Mapping[int, np.ndarray]] = None,
    goal: str = "semantic",  # "semantic" | "look_keep_shapes" | "readout"
    one_shot: bool = False,
    read_layer: Optional[int] = None,
    max_steer_layers: Optional[int] = None,
) -> Tuple[List[int], int, Dict[str, Any]]:
    """Select `(steer_layers, read_layer, diagnostics)` purely from intrinsic `(R^2_style, c_out, I_style)` geometry.

    Two distinct steering regimes:
      - `'semantic'`: Steers at the **Shared-Core Peak** where `R^2_style(l) * (1 - content_share(l)) * null_ret(l)^2`
        is maximal (strictly upstream of `read_layer` on autoregressive stacks so `read_layer` can meter downstream
        state changes). Automatically adapts whether the peak sits at 35% (`Sana-1.6B` `[7,8]`) or 71% (`Qwen2.5` `[17,18]`).
      - `'look_keep_shapes'` / `'readout'`: Steers at the **Post-Peak Output Readout Stage** (`l >= semantic_peak_layer`):
          * On additive residual streams (`is_residual_stream=True`, e.g. DiTs `Sana`, `Lumina-Next`): maximizes
            `max(c_out(l), 0)^2 * max(R^2_style(l), 0.05) * sqrt(gain(l) / max_gain)`, selecting the blocks whose
            style basis has rotated into the output head's frame (`[26,27]` on `Sana-0.6B`, `[18,19]` on `Sana-1.6B`,
            `[22,23]` on `Lumina-Next`) while skipping collapsed LLM unembedding layers where `R^2_style -> 0`.
          * On multi-scale U-Nets / non-residual stacks (`is_residual_stream=False`, e.g. `SD-1.5`, `SDXL`, `IP2P`):
            maximizes `R^2_style(l) * (I_style(l) / max_I_style) * (1 - content_share(l))` (with mild depth tie-break
            when uncoupled blocks have identical Fisher SNR), automatically selecting `up_blocks[1..2]` (`[6,7]` on
            `SD-1.5`/`IP2P`, `[4,5]` on `SDXL`) and rejecting the skip-diluted final `up_block`!
    """
    geom = intrinsic_layer_geometry(
        core,
        A_layers,
        B_layers=B_layers,
        diag_var_layers=diag_var_layers,
        style_r2_by_layer=style_r2_by_layer,
        dyn_basis=dyn_basis,
    )
    geom.pop("_I_matrices", None)
    ls: List[int] = geom["layers"]
    if len(ls) == 1:
        return [ls[0]], int(ls[0] if read_layer is None else read_layer), geom

    r2_s = geom["style_r2"]
    I_sty = geom["style_fisher_trace"]
    c_shr = geom["content_fisher_share"]
    gain = geom["style_gain"]
    c_out = geom["output_alignment"]
    n_ret = geom["null_retention"]
    is_res = bool(geom["is_residual_stream"])
    peak_l = int(geom["semantic_peak_layer"])
    peak_idx = ls.index(peak_l)

    if goal in ("look_keep_shapes", "readout"):
        k_pick = min(len(ls), int(max_steer_layers or 2))
        start_idx = min(peak_idx, max(0, len(ls) - k_pick))
        post_ls = ls[start_idx:] or ls
        max_g = max((gain[l] for l in post_ls), default=1.0)
        max_I = max((I_sty[l] for l in post_ls), default=1.0)
        ro_scores: Dict[int, float] = {}
        for rank_i, l in enumerate(post_ls):
            if is_res:
                # Residual-stream readout cone: aligned with final head `c_out^2`, gated by `R^2_style` & gain
                r2_gate = r2_s[l] if r2_s[l] >= 0.02 else (0.05 * r2_s[l])
                ro_scores[l] = (max(c_out[l], 0.0) ** 2) * max(r2_gate, 1e-4) * math.sqrt(gain[l] / max(max_g, 1e-12))
            else:
                # Multi-scale U-Net / non-residual stack: decoder Fisher leverage * decodability * (1 - content_share),
                # with a tiny monotone depth factor (`1 + 0.02 * rank_i`) to break exact synthetic ties cleanly.
                ro_scores[l] = (
                    max(r2_s[l], 1e-4)
                    * (I_sty[l] / max(max_I, 1e-12))
                    * (1.0 - c_shr[l])
                    * (1.0 + 0.02 * float(rank_i))
                )
        sl = sorted(sorted(post_ls, key=lambda l: (ro_scores[l], l), reverse=True)[:k_pick])
        # Set `read_layer` to the deepest active readout block (avoiding skip-diluted U-Net tail if excluded!)
        rl = int(read_layer) if read_layer is not None else int(max(sl[-1], ls[-1] if is_res else sl[-1]))
        geom["mode"] = "intrinsic_readout"
        geom["layer_scores"] = {l: round(v, 5) for l, v in ro_scores.items()}
        return sl, rl, geom

    # `'semantic'` goal: Shared-Core Peak (strictly below `rl` when `not one_shot` so `rl` meters downstream effects)
    rl = int(ls[-1] if read_layer is None else read_layer)
    pool = [l for l in ls if (one_shot or l < rl)] or [rl]
    # Drop pure input-embedding layer `ls[0]` when deeper layers exist (`c_out` & `R^2` still unformed at token/patch embed)
    if len(pool) >= 4 and pool[0] == ls[0] and r2_s[ls[0]] < 0.85 * max(r2_s[l] for l in pool[1:]):
        pool = pool[1:]
    k_pick = min(len(pool), int(max_steer_layers or (2 if len(ls) <= 10 else 4)))
    sem_scores = {l: r2_s[l] * (1.0 - c_shr[l]) * (n_ret[l] ** 2) for l in pool}
    sl = sorted(sorted(pool, key=lambda l: sem_scores[l], reverse=True)[:k_pick])
    if len(sl) > 1:
        peak_val = max((sem_scores[l] for l in sl), default=0.0)
        trimmed = [l for l in sl if sem_scores[l] >= 0.70 * peak_val]
        if trimmed:
            sl = trimmed
    geom["mode"] = "intrinsic_semantic"
    geom["layer_scores"] = {l: round(v, 5) for l, v in sem_scores.items()}
    return sl, rl, geom


def align_layers_across_models(
    core: SharedCore,
    views_a: ModelLayerViews,
    views_b: ModelLayerViews,
) -> Dict[str, Any]:
    """Correlate & monotonically warp layers `(0..L_A-1) <-> (0..L_B-1)` between two models sharing `core`.

    How cross-model correlation works:
      1. Computes each layer's shared Fisher matrix `I_{m,l} = A_{m,l}^T Sigma_{m,l}^-1 A_{m,l} in R^{K x K}`.
      2. Evaluates per-layer SNR profiles `f_{m,l}` across `core.directions` (if registered) plus the style
         subspace diagonal `diag(P_style I_{m,l} P_style)`.
      3. Normalizes each layer's profile to unit L2 norm (removing overall layer gain) and mean-centers across
         layers within each model to isolate **layer-specific functional specialization**.
      4. Returns the `L_A x L_B` cosine matrix `similarity`, greedy `best_match_a_to_b` / `best_match_b_to_a`,
         and the optimal monotone Dynamic Time Warping (`DTW`) alignment path `monotone_path`.
    """
    geom_a = intrinsic_layer_geometry(
        core, views_a.A_layers, B_layers=views_a.B_layers, diag_var_layers=views_a.diag_var_layers,
        style_r2_by_layer=views_a.style_r2_by_layer, dyn_basis=views_a.dyn_basis,
    )
    geom_b = intrinsic_layer_geometry(
        core, views_b.A_layers, B_layers=views_b.B_layers, diag_var_layers=views_b.diag_var_layers,
        style_r2_by_layer=views_b.style_r2_by_layer, dyn_basis=views_b.dyn_basis,
    )
    ls_a: List[int] = geom_a["layers"]
    ls_b: List[int] = geom_b["layers"]
    I_a: Dict[int, np.ndarray] = geom_a["_I_matrices"]
    I_b: Dict[int, np.ndarray] = geom_b["_I_matrices"]

    K = int(core.k_ambient)
    cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
    P_styl = np.eye(K, dtype=np.float64) - ((cb.T @ cb) if cb.size > 0 else 0.0)

    d_names = sorted(k for k, cd in core.directions.items() if getattr(cd, "category", "") != "custom")
    if len(d_names) < 3:
        d_names = sorted(core.directions.keys())
    if len(d_names) >= 3:
        probes = np.stack(
            [core.directions[k].delta_s / max(float(np.linalg.norm(core.directions[k].delta_s)), 1e-12) for k in d_names],
            axis=1,
        )  # (K, M_dir)
    else:
        probes = P_styl

    def _spec_profiles(ls_m: List[int], I_map: Dict[int, np.ndarray]) -> np.ndarray:
        prof = np.stack([np.sum(probes * (I_map[l] @ probes), axis=0) for l in ls_m], axis=0)
        prof = prof / np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-12)
        if len(ls_m) >= 3:
            prof = prof - prof.mean(axis=0, keepdims=True)
            prof = prof / np.maximum(np.linalg.norm(prof, axis=1, keepdims=True), 1e-12)
        return prof

    pa = _spec_profiles(ls_a, I_a)
    pb = _spec_profiles(ls_b, I_b)
    sim = np.clip(pa @ pb.T, -1.0, 1.0)

    best_a2b = {ls_a[i]: (ls_b[int(np.argmax(sim[i]))], round(float(np.max(sim[i])), 4)) for i in range(len(ls_a))}
    best_b2a = {ls_b[j]: (ls_a[int(np.argmax(sim[:, j]))], round(float(np.max(sim[:, j])), 4)) for j in range(len(ls_b))}

    # Optimal monotone warping path via Dynamic Time Warping maximizing cumulative cosine similarity
    na, nb = len(ls_a), len(ls_b)
    dp = np.full((na, nb), -1e18, dtype=np.float64)
    bt = np.zeros((na, nb, 2), dtype=np.int64)
    dp[0, 0] = sim[0, 0]
    for i in range(na):
        for j in range(nb):
            if i == 0 and j == 0:
                continue
            cands = []
            if i > 0 and j > 0:
                cands.append((dp[i - 1, j - 1] + 2.0 * sim[i, j], i - 1, j - 1))
            if i > 0:
                cands.append((dp[i - 1, j] + sim[i, j], i - 1, j))
            if j > 0:
                cands.append((dp[i, j - 1] + sim[i, j], i, j - 1))
            best_val, pi, pj = max(cands, key=lambda x: x[0])
            dp[i, j] = best_val
            bt[i, j] = (pi, pj)

    path: List[Tuple[int, int, float]] = []
    ci, cj = na - 1, nb - 1
    while True:
        path.append((ls_a[ci], ls_b[cj], round(float(sim[ci, cj]), 4)))
        if ci == 0 and cj == 0:
            break
        ci, cj = int(bt[ci, cj, 0]), int(bt[ci, cj, 1])
    path.reverse()

    return {
        "layers_a": ls_a,
        "layers_b": ls_b,
        "similarity": sim,
        "best_match_a_to_b": best_a2b,
        "best_match_b_to_a": best_b2a,
        "monotone_path": path,
        "mean_path_cosine": round(float(np.mean([p[2] for p in path])), 4),
    }


def fit_model_layer_views(
    core: SharedCore,
    layer_trajs: Mapping[int, Sequence[np.ndarray]],
    u_trajs: Sequence[np.ndarray],
    s_trajs: Sequence[np.ndarray],
    group_ids: Sequence[int],
    *,
    model_tag: str,
    modality: str = "generic",
    one_shot: bool = False,
    read_reduce: str = "last",
    feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT,
    norm_regime: NormRegime = NormRegime.RADIAL_AMPLITUDE,
    sink_mult: float = 2.5,
    steer_layers: Optional[Sequence[int]] = None,
    read_layer: Optional[int] = None,
    end_layers: Optional[Sequence[int]] = None,
    max_steer_layers: Optional[int] = None,
    layer_goal: str = "auto",  # "auto" | "look_keep_shapes" | "semantic"
    start_frac: Optional[float] = None,
    ramp_frac: Optional[float] = None,
    priv_rank: int = 16,
    k_dyn: int = 16,
    enc_steps: int = 600,
    lr: float = 1e-3,
    device: Union[str, torch.device] = "cuda",
) -> ModelLayerViews:
    """Fit multi-layer `ModelLayerViews` (`{mu_l, A_l}`, Woodbury `{B_l, diag_var_l}`, `dyn_basis`, & PoE encoder).

    Fixes the legacy `one_shot` layer-selection bug:
      - Previously, `one_shot=True` with `steer_layers=None` set `sl = [l for l in layers if l < read_layer]`,
        which excluded the final appearance readout block `read_layer` AND included early shape-altering blocks!
      - Now, for `modality == 'image'` (or `layer_goal == 'look_keep_shapes'`), automatic layer selection
        retains the final `k` readout blocks (`layers[-k:]`, *including* the deepest block!) and pairs iterative
        diffusion views with `start_frac=0.55, ramp_frac=0.15` when explicitly requested (`layer_goal='look_keep_shapes'`).
    """
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    core_dev = core.to(dev)
    core_dev.eval()

    if not (len(u_trajs) == len(s_trajs) == len(group_ids)):
        raise ValueError(
            f"u_trajs ({len(u_trajs)}), s_trajs ({len(s_trajs)}), and group_ids ({len(group_ids)}) must have equal length."
        )
    layers = sorted(int(l) for l in layer_trajs.keys())
    if not layers:
        raise ValueError("`layer_trajs` must contain at least one layer.")
    U_all = np.concatenate([np.asarray(u, dtype=np.float32) for u in u_trajs], axis=0)
    S_all = np.concatenate([np.asarray(s, dtype=np.float32) for s in s_trajs], axis=0)
    if len(U_all) != len(S_all):
        raise ValueError(f"Concatenated u_trajs ({len(U_all)}) and s_trajs ({len(S_all)}) row counts differ.")
    row_grp = np.concatenate([np.full(len(u), int(gid), dtype=np.int64) for u, gid in zip(u_trajs, group_ids)])

    uniq_g = sorted(set(int(x) for x in group_ids))
    if len(uniq_g) >= 5:
        te_mask = (row_grp % 5) == 0
        tr_utts = [i for i, gid in enumerate(group_ids) if (int(gid) % 5) != 0]
    else:
        cut = max(1, int(0.8 * len(S_all)))
        te_mask = np.arange(len(S_all)) >= cut
        tr_utts = list(range(max(1, int(0.8 * len(group_ids)))))
    tr_mask = ~te_mask
    if not np.any(tr_mask) or not np.any(te_mask):
        tr_mask = np.ones(len(S_all), dtype=bool)
        te_mask = np.ones(len(S_all), dtype=bool)
        tr_utts = list(range(len(group_ids)))

    cb = core.content_basis.detach().cpu().numpy().astype(np.float64)
    S_style = (S_all.astype(np.float64) - (S_all.astype(np.float64) @ cb.T) @ cb) if cb.size > 0 else S_all.astype(np.float64)

    mu_layers: Dict[int, np.ndarray] = {}
    A_layers: Dict[int, np.ndarray] = {}
    B_layers: Dict[int, np.ndarray] = {}
    diag_var_layers: Dict[int, np.ndarray] = {}
    dyn_map: Dict[int, np.ndarray] = {}
    r2_total: Dict[int, float] = {}
    r2_style: Dict[int, float] = {}
    null_ret: Dict[int, float] = {}

    for l in layers:
        seq_l = [np.asarray(a, dtype=np.float32) for a in layer_trajs[l]]
        H_l = np.concatenate(seq_l, axis=0)
        if len(H_l) != len(S_all):
            raise ValueError(f"layer_trajs[{l}] total row count ({len(H_l)}) != len(S_all) ({len(S_all)}).")
        d_l = H_l.shape[1]

        S_tr_c = S_all[tr_mask].astype(np.float64)
        H_tr = H_l[tr_mask].astype(np.float64)
        s_mu = S_tr_c.mean(0)
        h_mu = H_tr.mean(0)
        Sc = S_tr_c - s_mu
        Hc = H_tr - h_mu
        gram_s = (Sc.T @ Sc) / max(len(Sc), 1)
        lam_s = 1e-2 * max(float(np.trace(gram_s)) / max(gram_s.shape[0], 1), 1e-8)
        W_s2h = np.linalg.solve(gram_s + lam_s * np.eye(gram_s.shape[0]), (Sc.T @ Hc) / max(len(Sc), 1))
        A_l = W_s2h.T
        mu_l = h_mu - A_l @ s_mu
        mu_layers[l] = mu_l
        A_layers[l] = A_l

        if not one_shot and k_dyn > 0:
            H_priv = H_l.astype(np.float64) - (mu_l + S_all.astype(np.float64) @ A_l.T)
            cuts_l = np.cumsum([len(a) for a in seq_l][:-1])
            all_priv = np.split(H_priv, cuts_l, axis=0)
            tr_set = set(tr_utts)
            same_grid = len(seq_l) == len(s_trajs)
            priv_seqs = ([a for i, a in enumerate(all_priv) if i in tr_set and len(a) > 2] if same_grid else []) or [
                a for a in all_priv if len(a) > 2
            ]
            A_st_l = (A_l - (A_l @ cb.T) @ cb) if cb.size > 0 else A_l
            prot_st = orthonormal_basis(A_st_l.T) if np.linalg.norm(A_st_l) > 1e-12 else None
            dyn_map[l] = dynamics_nullspace(priv_seqs, k=int(k_dyn), protect_basis=prot_st) if priv_seqs else np.zeros((0, d_l), dtype=np.float64)
        else:
            dyn_map[l] = np.zeros((0, d_l), dtype=np.float64)

        res_tr = H_tr - (mu_l + S_tr_c @ A_l.T)
        total_diag = np.maximum((res_tr ** 2).mean(axis=0), 1e-5)
        q_eff = min(int(priv_rank), max(d_l - 1, 0), max(len(res_tr) // 4, 0))
        if q_eff > 0:
            d_floor = np.maximum(0.15 * total_diag, 1e-5)
            cov_res = (res_tr.T @ res_tr) / max(len(res_tr), 1) - np.diag(d_floor)
            cov_res = 0.5 * (cov_res + cov_res.T)
            ev_p, V_p = np.linalg.eigh(cov_res)
            top_p = np.argsort(ev_p)[::-1][:q_eff]
            w_pos = np.maximum(ev_p[top_p], 0.0)
            B_l = V_p[:, top_p] * np.sqrt(w_pos)[None, :]
            diag_rem = np.maximum(total_diag - np.sum(B_l * B_l, axis=1), d_floor)
            B_layers[l] = B_l
            diag_var_layers[l] = diag_rem
        else:
            B_layers[l] = np.zeros((d_l, 0), dtype=np.float64)
            diag_var_layers[l] = total_diag

        k_red = min(256, d_l, max(32, len(Hc) // 6))
        if d_l > k_red:
            Ht = torch.as_tensor(Hc, dtype=torch.float32, device=dev).double()
            cov_h = (Ht.T @ Ht) / max(len(Ht), 1)
            cov_h = 0.5 * (cov_h + cov_h.T)
            ev_h, V_h = torch.linalg.eigh(cov_h)
            P_h = V_h[:, torch.argsort(ev_h, descending=True)[:k_red]].cpu().numpy()
            H_red_tr = Hc @ P_h
            H_red_te = (H_l[te_mask].astype(np.float64) - h_mu) @ P_h
        else:
            H_red_tr = H_l[tr_mask].astype(np.float64)
            H_red_te = H_l[te_mask].astype(np.float64)

        W_s, mx_s, my_s = ridge_regression(H_red_tr, S_all[tr_mask], reg_rel=2e-2)
        pred_s = my_s[None, :] + (H_red_te - mx_s[None, :]) @ W_s
        W_d, mx_d, my_d = ridge_regression(H_red_tr, S_style[tr_mask], reg_rel=2e-2)
        pred_d = my_d[None, :] + (H_red_te - mx_d[None, :]) @ W_d
        r2_total[l] = round(max(0.0, r2_score(pred_s, S_all[te_mask])), 4)
        r2_style[l] = round(max(0.0, r2_score(pred_d, S_style[tr_mask if len(S_style[te_mask]) == 0 else te_mask])), 4)

        if len(dyn_map[l]):
            A_null = project_off(A_l.T, dyn_map[l]).T
            null_ret[l] = float(np.linalg.norm(A_null) / max(np.linalg.norm(A_l), 1e-12))
        else:
            null_ret[l] = 1.0

    eff_goal = (
        ("look_keep_shapes" if modality == "image" else "semantic")
        if layer_goal == "auto"
        else str(layer_goal)
    )
    if steer_layers is not None:
        sl = sorted(int(l) for l in steer_layers)
        rl = int(layers[-1] if read_layer is None else read_layer)
    else:
        sl, rl, _ = select_intrinsic_layers(
            core,
            A_layers,
            B_layers=B_layers,
            diag_var_layers=diag_var_layers,
            style_r2_by_layer=r2_style,
            dyn_basis=dyn_map,
            goal=eff_goal,
            one_shot=one_shot,
            read_layer=read_layer,
            max_steer_layers=max_steer_layers,
        )

    eff_start_frac = (
        float(start_frac)
        if start_frac is not None
        else (0.55 if (eff_goal == "look_keep_shapes" and modality == "image") else 0.0)
    )
    eff_ramp_frac = (
        float(ramp_frac)
        if ramp_frac is not None
        else (0.15 if (eff_goal == "look_keep_shapes" and modality == "image") else 0.0)
    )

    if steer_layers is None and (one_shot or modality == "image"):
        sem_peak = int(
            intrinsic_layer_geometry(
                core,
                A_layers,
                B_layers=B_layers,
                diag_var_layers=diag_var_layers,
                style_r2_by_layer=r2_style,
                dyn_basis=dyn_map,
            )["semantic_peak_layer"]
        )
        chart_rl = int(min(int(sl[0]), sem_peak))
    else:
        chart_rl = int(sl[0])
    el = ([] if one_shot else [int(l) for l in layers[-min(3, len(layers)) :]]) if end_layers is None else [int(l) for l in end_layers]

    H_read = np.concatenate([np.asarray(a, dtype=np.float32) for a in layer_trajs[chart_rl]], axis=0)
    obs_dim = H_read.shape[1]
    in_dim = min(256, obs_dim)
    H_r_tr = H_read[tr_mask].astype(np.float64)
    mu_r = H_r_tr.mean(0)
    Hc_r = H_r_tr - mu_r
    if obs_dim > in_dim:
        Ht = torch.as_tensor(Hc_r, dtype=torch.float32, device=dev).double()
        cov_r = (Ht.T @ Ht) / max(len(Ht), 1)
        cov_r = 0.5 * (cov_r + cov_r.T)
        ev, Vr = torch.linalg.eigh(cov_r)
        idx_top = torch.argsort(ev, descending=True)[:in_dim]
        sd_top = torch.sqrt(ev[idx_top].clamp(min=1e-8))
        proj_np = (Vr[:, idx_top] / sd_top[None, :]).cpu().numpy()
    else:
        sd_r = np.maximum(Hc_r.std(0), 1e-6)
        proj_np = np.eye(obs_dim, dtype=np.float64) / sd_r[:, None]

    X_in_tr = ((H_read[tr_mask].astype(np.float64) - mu_r) @ proj_np).astype(np.float32)
    U_tr = U_all[tr_mask]
    U_te = U_all[te_mask]

    enc = _ViewEncoder(obs_dim=obs_dim, in_dim=in_dim, d_latent=core.d_latent, hidden=core.hidden).to(dev)
    enc.mu.copy_(torch.as_tensor(mu_r, dtype=torch.float32, device=dev))
    enc.proj.copy_(torch.as_tensor(proj_np, dtype=torch.float32, device=dev))

    X_aug = np.c_[X_in_tr.astype(np.float64), np.ones(len(X_in_tr))]
    reg_eye = np.eye(X_aug.shape[1]) * 1e-2
    reg_eye[-1, -1] = 0.0
    W_enc = np.linalg.solve(X_aug.T @ X_aug + reg_eye, X_aug.T @ U_tr.astype(np.float64))
    res_u = U_tr.astype(np.float64) - X_aug @ W_enc
    mse_u = np.maximum((res_u ** 2).mean(0), 0.05)
    tau_init = np.clip(1.0 / mse_u, 0.5, 10.0)
    raw_tau = np.where(tau_init > 20.0, tau_init, np.log(np.expm1(np.maximum(tau_init - 1e-3, 1e-3))))
    w_full = np.zeros((2 * core.d_latent, in_dim), dtype=np.float32)
    b_full = np.zeros(2 * core.d_latent, dtype=np.float32)
    w_full[: core.d_latent, :] = W_enc[:-1].T.astype(np.float32)
    b_full[: core.d_latent] = W_enc[-1].astype(np.float32)
    b_full[core.d_latent :] = raw_tau.astype(np.float32)
    with torch.no_grad():
        enc.skip.weight.copy_(torch.as_tensor(w_full, device=dev))
        enc.skip.bias.copy_(torch.as_tensor(b_full, device=dev))

    if enc_steps > 0 and len(X_in_tr) >= 16:
        with torch.enable_grad():
            H_tr_t = torch.as_tensor(H_read[tr_mask], dtype=torch.float32, device=dev)
            U_tr_t = torch.as_tensor(U_tr, dtype=torch.float32, device=dev)
            H_te_t = torch.as_tensor(H_read[te_mask], dtype=torch.float32, device=dev)
            U_te_t = torch.as_tensor(U_te, dtype=torch.float32, device=dev)
            with torch.no_grad():
                S_imm_tr_t = core_dev.immerse(U_tr_t).detach()
                S_imm_te_t = core_dev.immerse(U_te_t).detach()

            opt = torch.optim.AdamW([p for p in enc.parameters() if p.requires_grad], lr=float(lr), weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(enc_steps, 1), eta_min=lr * 0.1)
            bs = min(2048, len(H_tr_t))
            best_loss = float("inf")
            best_sd = None
            for step in range(enc_steps):
                enc.train()
                idx = torch.randint(0, len(H_tr_t), (bs,), device=dev)
                mu_u, std_u = enc.encode_dist(H_tr_t[idx])
                s_pred = core_dev.immerse(mu_u)
                nll_u = 0.5 * (((mu_u - U_tr_t[idx]) / std_u.clamp(min=1e-3)).pow(2) + 2.0 * torch.log(std_u.clamp(min=1e-3))).mean()
                loss = F.mse_loss(s_pred, S_imm_tr_t[idx]) + 0.5 * F.mse_loss(mu_u, U_tr_t[idx]) + 0.05 * nll_u
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
                opt.step()
                sched.step()
                if (step + 1) % 100 == 0 or step == enc_steps - 1:
                    enc.eval()
                    with torch.no_grad():
                        u_v = enc(H_te_t)
                        v_loss = float((F.mse_loss(core_dev.immerse(u_v), S_imm_te_t) + 0.5 * F.mse_loss(u_v, U_te_t)).item())
                    if v_loss < best_loss:
                        best_loss = v_loss
                        best_sd = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}
            if best_sd is not None:
                enc.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    enc.eval()

    return ModelLayerViews(
        model_tag=model_tag,
        modality=modality,
        chart_read_layer=chart_rl,
        steer_layers=sl,
        read_layer=rl,
        scale_layers=layers,
        encoder=enc,
        mu_layers=mu_layers,
        A_layers=A_layers,
        dyn_basis=dyn_map,
        B_layers=B_layers,
        diag_var_layers=diag_var_layers,
        end_layers=el,
        r2_by_layer=r2_total,
        style_r2_by_layer=r2_style,
        feedback_regime=feedback_regime,
        norm_regime=norm_regime,
        sink_mult=float(sink_mult),
        one_shot=bool(one_shot),
        read_reduce=str(read_reduce),
        start_frac=eff_start_frac,
        ramp_frac=eff_ramp_frac,
    )


fit_model_camera = fit_model_layer_views


class StreamingLayerViewFitter:
    """Exact sufficient-statistics streaming fitter for all-layers (`0..L-1`) `ModelLayerViews`.

    Eliminates multi-GB `.npy` activation dumps and RAM bottlenecks when calibrating all `0..L-1`
    blocks of large DiTs, U-Nets, TTS models, or causal LLMs:
      - Accumulates exact float64 sufficient statistics `(C_hh, C_hs, C_ss)` on train and held-out test
        splits plus lag-1 step-difference covariances `(C_dhh, C_dhs, C_dss)` in `O(L * d^2)` memory,
        independent of total token/patch count `N`.
      - Maintains a bounded float16 reservoir (`max_encoder_rows`) so `_ViewEncoder` can be trained on
        whichever `chart_read_layer` is automatically selected at `.finalize()`.
      - Yields `{mu_layers, A_layers, B_layers, diag_var_layers, dyn_basis, r2_by_layer, style_r2_by_layer}`
        mathematically identical to full-matrix `fit_model_layer_views`.
    """

    def __init__(
        self,
        core: SharedCore,
        *,
        model_tag: str,
        modality: str = "generic",
        one_shot: bool = False,
        read_reduce: str = "last",
        feedback_regime: FeedbackRegime = FeedbackRegime.TRAJECTORY_SHIFT,
        norm_regime: NormRegime = NormRegime.RADIAL_AMPLITUDE,
        sink_mult: float = 2.5,
        priv_rank: int = 16,
        k_dyn: int = 16,
        clip_sinks: Optional[bool] = None,
        max_encoder_rows: int = 8192,
        seed: int = 0,
        device: Union[str, torch.device] = "cuda",
    ):
        self.core = core
        self.model_tag = str(model_tag)
        self.modality = str(modality)
        self.one_shot = bool(one_shot)
        self.read_reduce = str(read_reduce)
        self.feedback_regime = feedback_regime
        self.norm_regime = norm_regime
        self.sink_mult = float(sink_mult)
        self.priv_rank = int(priv_rank)
        self.k_dyn = int(k_dyn)
        self.clip_sinks = (
            (norm_regime == NormRegime.SINK_AWARE_SPHERICAL and float(sink_mult) > 0.0)
            if clip_sinks is None
            else bool(clip_sinks)
        )
        self.max_tr_rows = max(256, int(max_encoder_rows))
        self.max_te_rows = max(128, int(max_encoder_rows) // 4)
        self.rng = np.random.default_rng(int(seed))
        self.dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")

        K = int(core.k_ambient)
        D_u = int(core.d_latent)
        self.K = K
        self.D_u = D_u

        # Global S sufficient statistics (float64 CPU)
        self.n_tr = 0
        self.sum_s_tr = np.zeros(K, dtype=np.float64)
        self.sum_ss_tr = np.zeros((K, K), dtype=np.float64)

        self.n_te = 0
        self.sum_s_te = np.zeros(K, dtype=np.float64)
        self.sum_ss_te = np.zeros((K, K), dtype=np.float64)

        self.n_dyn = 0
        self.sum_ds = np.zeros(K, dtype=np.float64)
        self.sum_dss = np.zeros((K, K), dtype=np.float64)

        # Per-layer sufficient statistics (accumulated on `self.dev` in float64 for fast BLAS GEMMs)
        self.d_by_layer: Dict[int, int] = {}
        self.sum_h_tr: Dict[int, torch.Tensor] = {}
        self.sum_hh_tr: Dict[int, torch.Tensor] = {}
        self.sum_hs_tr: Dict[int, torch.Tensor] = {}

        self.sum_h_te: Dict[int, torch.Tensor] = {}
        self.sum_hh_te: Dict[int, torch.Tensor] = {}
        self.sum_hs_te: Dict[int, torch.Tensor] = {}

        self.sum_dh: Dict[int, torch.Tensor] = {}
        self.sum_dhh: Dict[int, torch.Tensor] = {}
        self.sum_dhs: Dict[int, torch.Tensor] = {}

        # Reservoir buffers on CPU (float16 H, float32 U & S) for `_ViewEncoder` training
        self._res_u_tr = np.zeros((self.max_tr_rows, D_u), dtype=np.float32)
        self._res_s_tr = np.zeros((self.max_tr_rows, K), dtype=np.float32)
        self._res_h_tr: Dict[int, np.ndarray] = {}
        self._filled_tr = 0

        self._res_u_te = np.zeros((self.max_te_rows, D_u), dtype=np.float32)
        self._res_s_te = np.zeros((self.max_te_rows, K), dtype=np.float32)
        self._res_h_te: Dict[int, np.ndarray] = {}
        self._filled_te = 0

    def _ensure_layer(self, layer: int, d_l: int) -> None:
        il = int(layer)
        if il in self.d_by_layer:
            if self.d_by_layer[il] != int(d_l):
                raise ValueError(f"Layer {il} dim mismatch: expected {self.d_by_layer[il]}, got {d_l}.")
            return
        d = int(d_l)
        self.d_by_layer[il] = d
        self.sum_h_tr[il] = torch.zeros(d, dtype=torch.float64, device=self.dev)
        self.sum_hh_tr[il] = torch.zeros((d, d), dtype=torch.float64, device=self.dev)
        self.sum_hs_tr[il] = torch.zeros((d, self.K), dtype=torch.float64, device=self.dev)

        self.sum_h_te[il] = torch.zeros(d, dtype=torch.float64, device=self.dev)
        self.sum_hh_te[il] = torch.zeros((d, d), dtype=torch.float64, device=self.dev)
        self.sum_hs_te[il] = torch.zeros((d, self.K), dtype=torch.float64, device=self.dev)

        if not self.one_shot and self.k_dyn > 0:
            self.sum_dh[il] = torch.zeros(d, dtype=torch.float64, device=self.dev)
            self.sum_dhh[il] = torch.zeros((d, d), dtype=torch.float64, device=self.dev)
            self.sum_dhs[il] = torch.zeros((d, self.K), dtype=torch.float64, device=self.dev)

        self._res_h_tr[il] = np.zeros((self.max_tr_rows, d), dtype=np.float16)
        self._res_h_te[il] = np.zeros((self.max_te_rows, d), dtype=np.float16)

    def _maybe_clip_sinks(self, h_t: torch.Tensor) -> torch.Tensor:
        if not self.clip_sinks or h_t.shape[0] < 3:
            return h_t
        norms = h_t.norm(dim=-1)
        med = torch.median(norms).clamp(min=1e-8)
        cap = float(self.sink_mult) * med
        scale = (cap / norms.clamp(min=1e-8)).clamp(max=1.0)
        return h_t * scale[:, None]

    def _update_reservoir_split(
        self,
        is_te_split: bool,
        n_prev: int,
        u_np: np.ndarray,
        s_np: np.ndarray,
        h_cpu_f16: Mapping[int, np.ndarray],
    ) -> None:
        m_new = len(u_np)
        if m_new == 0:
            return
        cap = self.max_te_rows if is_te_split else self.max_tr_rows
        res_u = self._res_u_te if is_te_split else self._res_u_tr
        res_s = self._res_s_te if is_te_split else self._res_s_tr
        res_h = self._res_h_te if is_te_split else self._res_h_tr
        filled = self._filled_te if is_te_split else self._filled_tr

        # Direct fill while reservoir has room
        room = max(0, cap - filled)
        take_direct = min(room, m_new)
        if take_direct > 0:
            sl = slice(filled, filled + take_direct)
            res_u[sl] = u_np[:take_direct]
            res_s[sl] = s_np[:take_direct]
            for il, arr16 in h_cpu_f16.items():
                res_h[il][sl] = arr16[:take_direct]
            filled += take_direct

        # Vectorized Vitter reservoir replacement for remaining rows
        if m_new > take_direct:
            rem = m_new - take_direct
            stream_idx = np.arange(n_prev + take_direct + 1, n_prev + m_new + 1, dtype=np.int64)
            j_draw = (self.rng.random(rem) * stream_idx).astype(np.int64)
            keep_mask = j_draw < cap
            if np.any(keep_mask):
                src_pos = take_direct + np.nonzero(keep_mask)[0]
                dst_pos = j_draw[keep_mask]
                # Deduplicate `dst_pos` keeping last occurrence in stream order
                _, rev_uniq = np.unique(dst_pos[::-1], return_index=True)
                sel = len(dst_pos) - 1 - rev_uniq
                src_pos = src_pos[sel]
                dst_pos = dst_pos[sel]
                res_u[dst_pos] = u_np[src_pos]
                res_s[dst_pos] = s_np[src_pos]
                for il, arr16 in h_cpu_f16.items():
                    res_h[il][dst_pos] = arr16[src_pos]

        if is_te_split:
            self._filled_te = filled
        else:
            self._filled_tr = filled

    @torch.no_grad()
    def add_sequence(
        self,
        layer_rows: Mapping[int, Union[np.ndarray, torch.Tensor]],
        u_rows: Union[np.ndarray, torch.Tensor],
        s_rows: Union[np.ndarray, torch.Tensor],
        *,
        group_id: int = 0,
        is_test: Optional[bool] = None,
    ) -> None:
        """Stream one aligned sequence/image `(T, d_l)` across all layers `0..L-1`."""
        u_np = u_rows.detach().float().cpu().numpy() if isinstance(u_rows, torch.Tensor) else np.asarray(u_rows, dtype=np.float32)
        s_np = s_rows.detach().float().cpu().numpy() if isinstance(s_rows, torch.Tensor) else np.asarray(s_rows, dtype=np.float32)
        u_np = np.atleast_2d(u_np)
        s_np = np.atleast_2d(s_np)
        n_rows = len(s_np)
        if n_rows == 0:
            return
        if len(u_np) != n_rows:
            raise ValueError(f"u_rows ({len(u_np)}) != s_rows ({n_rows}).")

        te_flag = ((int(group_id) % 5) == 0) if is_test is None else bool(is_test)
        s64 = s_np.astype(np.float64)
        s_t = torch.as_tensor(s64, dtype=torch.float64, device=self.dev)

        n_prev = self.n_te if te_flag else self.n_tr
        if te_flag:
            self.n_te += n_rows
            self.sum_s_te += s64.sum(axis=0)
            self.sum_ss_te += s64.T @ s64
        else:
            self.n_tr += n_rows
            self.sum_s_tr += s64.sum(axis=0)
            self.sum_ss_tr += s64.T @ s64

        do_dyn = (not te_flag) and (not self.one_shot) and (self.k_dyn > 0) and (n_rows >= 3)
        if do_dyn:
            ds64 = s64[1:] - s64[:-1]
            self.n_dyn += len(ds64)
            self.sum_ds += ds64.sum(axis=0)
            self.sum_dss += ds64.T @ ds64
            ds_t = s_t[1:] - s_t[:-1]
        else:
            ds_t = None

        h_cpu_f16: Dict[int, np.ndarray] = {}
        for l_raw, arr in layer_rows.items():
            il = int(l_raw)
            ht = arr.to(device=self.dev, dtype=torch.float64) if isinstance(arr, torch.Tensor) else torch.as_tensor(arr, dtype=torch.float64, device=self.dev)
            if ht.ndim == 1:
                ht = ht[None, :]
            if ht.shape[0] != n_rows:
                raise ValueError(f"layer_rows[{il}] length ({ht.shape[0]}) != s_rows ({n_rows}).")
            self._ensure_layer(il, ht.shape[1])
            ht = self._maybe_clip_sinks(ht)

            if te_flag:
                self.sum_h_te[il] += ht.sum(dim=0)
                self.sum_hh_te[il] += ht.T @ ht
                self.sum_hs_te[il] += ht.T @ s_t
            else:
                self.sum_h_tr[il] += ht.sum(dim=0)
                self.sum_hh_tr[il] += ht.T @ ht
                self.sum_hs_tr[il] += ht.T @ s_t
                if do_dyn and ds_t is not None:
                    dh = ht[1:] - ht[:-1]
                    self.sum_dh[il] += dh.sum(dim=0)
                    self.sum_dhh[il] += dh.T @ dh
                    self.sum_dhs[il] += dh.T @ ds_t

            h_cpu_f16[il] = ht.clamp(min=-65500.0, max=65500.0).to(torch.float16).cpu().numpy()

        self._update_reservoir_split(te_flag, n_prev, u_np, s_np, h_cpu_f16)

    @torch.no_grad()
    def add_batch(
        self,
        layer_batch: Mapping[int, Union[np.ndarray, torch.Tensor]],
        u_batch: Union[np.ndarray, torch.Tensor],
        s_batch: Union[np.ndarray, torch.Tensor],
        *,
        group_ids: Optional[Sequence[int]] = None,
        is_test_mask: Optional[Sequence[bool]] = None,
    ) -> None:
        """Stream a batch `(B, P, d_l)` or `(N, d_l)` (for `one_shot=True` patch grids or pre-grouped batches)."""
        u_np = u_batch.detach().float().cpu().numpy() if isinstance(u_batch, torch.Tensor) else np.asarray(u_batch, dtype=np.float32)
        s_np = s_batch.detach().float().cpu().numpy() if isinstance(s_batch, torch.Tensor) else np.asarray(s_batch, dtype=np.float32)
        if u_np.ndim == 3:
            bsz, p_len, _ = u_np.shape
            for b_i in range(bsz):
                gid = int(group_ids[b_i]) if group_ids is not None else b_i
                te_f = bool(is_test_mask[b_i]) if is_test_mask is not None else ((gid % 5) == 0)
                sub_l = {int(l): v[b_i] for l, v in layer_batch.items()}
                self.add_sequence(sub_l, u_np[b_i], s_np[b_i], group_id=gid, is_test=te_f)
            return

        u2 = np.atleast_2d(u_np)
        s2 = np.atleast_2d(s_np)
        if is_test_mask is not None:
            te_arr = np.asarray(is_test_mask, dtype=bool).reshape(-1)
        elif group_ids is not None:
            te_arr = (np.asarray(group_ids, dtype=np.int64).reshape(-1) % 5) == 0
        else:
            te_arr = np.zeros(len(s2), dtype=bool)

        for te_val in (False, True):
            m = te_arr == te_val
            if np.any(m):
                sub_l = {int(l): (v[m] if isinstance(v, np.ndarray) else v[torch.as_tensor(m, device=v.device)]) for l, v in layer_batch.items()}
                self.add_sequence(sub_l, u2[m], s2[m], is_test=te_val)

    def finalize(
        self,
        *,
        steer_layers: Optional[Sequence[int]] = None,
        read_layer: Optional[int] = None,
        end_layers: Optional[Sequence[int]] = None,
        max_steer_layers: Optional[int] = None,
        layer_goal: str = "auto",
        start_frac: Optional[float] = None,
        ramp_frac: Optional[float] = None,
        enc_steps: int = 600,
        lr: float = 1e-3,
    ) -> ModelLayerViews:
        """Solve closed-form `{mu_l, A_l, B_l, diag_var_l, dyn_basis}` across ALL streamed layers and fit `_ViewEncoder`."""
        layers = sorted(self.d_by_layer.keys())
        if not layers or (self.n_tr == 0 and self.n_te == 0):
            raise ValueError("StreamingLayerViewFitter received zero rows.")

        # If all streamed items fell into test (`n_tr == 0`), promote test stats to train/eval
        if self.n_tr == 0:
            self.n_tr = self.n_te
            self.sum_s_tr = self.sum_s_te.copy()
            self.sum_ss_tr = self.sum_ss_te.copy()
            for il in layers:
                self.sum_h_tr[il] = self.sum_h_tr[il] + self.sum_h_te[il]
                self.sum_hh_tr[il] = self.sum_hh_tr[il] + self.sum_hh_te[il]
                self.sum_hs_tr[il] = self.sum_hs_tr[il] + self.sum_hs_te[il]
                self._res_h_tr[il][: self._filled_te] = self._res_h_te[il][: self._filled_te]
            self._res_u_tr[: self._filled_te] = self._res_u_te[: self._filled_te]
            self._res_s_tr[: self._filled_te] = self._res_s_te[: self._filled_te]
            self._filled_tr = self._filled_te

        use_te = self.n_te > 0
        n_eval = self.n_te if use_te else self.n_tr
        sum_s_ev = self.sum_s_te if use_te else self.sum_s_tr
        sum_ss_ev = self.sum_ss_te if use_te else self.sum_ss_tr

        core_dev = self.core.to(self.dev)
        core_dev.eval()
        cb = self.core.content_basis.detach().cpu().numpy().astype(np.float64)
        P_style = (np.eye(self.K, dtype=np.float64) - cb.T @ cb) if cb.size > 0 else np.eye(self.K, dtype=np.float64)

        s_mu = self.sum_s_tr / float(self.n_tr)
        C_ss = 0.5 * ((self.sum_ss_tr / float(self.n_tr) - np.outer(s_mu, s_mu)) + (self.sum_ss_tr / float(self.n_tr) - np.outer(s_mu, s_mu)).T)
        lam_s = 1e-2 * max(float(np.trace(C_ss)) / max(self.K, 1), 1e-8)
        C_ss_reg = C_ss + lam_s * np.eye(self.K, dtype=np.float64)

        if self.n_dyn > 0:
            ds_mu = self.sum_ds / float(self.n_dyn)
            C_dss = 0.5 * ((self.sum_dss / float(self.n_dyn) - np.outer(ds_mu, ds_mu)) + (self.sum_dss / float(self.n_dyn) - np.outer(ds_mu, ds_mu)).T)
        else:
            ds_mu = None
            C_dss = None

        # Eval target variance denominators for `r2_by_layer` and `style_r2_by_layer`
        s_mu_ev = sum_s_ev / float(n_eval)
        C_ss_ev = sum_ss_ev - float(n_eval) * np.outer(s_mu_ev, s_mu_ev)
        den_tot = max(float(np.trace(C_ss_ev)), 1e-12)
        den_sty = max(float(np.trace(P_style.T @ C_ss_ev @ P_style)), 1e-12)
        Q_ss_ev = sum_ss_ev - np.outer(sum_s_ev, s_mu) - np.outer(s_mu, sum_s_ev) + float(n_eval) * np.outer(s_mu, s_mu)

        mu_layers: Dict[int, np.ndarray] = {}
        A_layers: Dict[int, np.ndarray] = {}
        B_layers: Dict[int, np.ndarray] = {}
        diag_var_layers: Dict[int, np.ndarray] = {}
        dyn_map: Dict[int, np.ndarray] = {}
        r2_total: Dict[int, float] = {}
        r2_style: Dict[int, float] = {}
        null_ret: Dict[int, float] = {}

        def _eigh_desc(mat_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            sym = 0.5 * (mat_np + mat_np.T)
            if self.dev.type == "cuda" and sym.shape[0] >= 256:
                t_sym = torch.as_tensor(sym, dtype=torch.float64, device=self.dev)
                ev_t, V_t = torch.linalg.eigh(t_sym)
                ev = ev_t.cpu().numpy()[::-1].copy()
                V = V_t.cpu().numpy()[:, ::-1].copy()
                return ev, V
            ev, V = np.linalg.eigh(sym)
            order = np.argsort(ev)[::-1]
            return ev[order], V[:, order]

        for il in layers:
            d_l = self.d_by_layer[il]
            sum_h = self.sum_h_tr[il].cpu().numpy()
            sum_hh = self.sum_hh_tr[il].cpu().numpy()
            sum_hs = self.sum_hs_tr[il].cpu().numpy()

            h_mu = sum_h / float(self.n_tr)
            C_hh = 0.5 * ((sum_hh / float(self.n_tr) - np.outer(h_mu, h_mu)) + (sum_hh / float(self.n_tr) - np.outer(h_mu, h_mu)).T)
            C_hs = sum_hs / float(self.n_tr) - np.outer(h_mu, s_mu)

            W_s2h = np.linalg.solve(C_ss_reg, C_hs.T)
            A_l = W_s2h.T
            mu_l = h_mu - A_l @ s_mu
            mu_layers[il] = mu_l
            A_layers[il] = A_l

            # Dynamics nullspace on lag-1 private step differences `Delta H - Delta S @ A_l.T`
            if not self.one_shot and self.k_dyn > 0 and self.n_dyn >= 2 and C_dss is not None and ds_mu is not None:
                dh_mu = self.sum_dh[il].cpu().numpy() / float(self.n_dyn)
                C_dhh = self.sum_dhh[il].cpu().numpy() / float(self.n_dyn) - np.outer(dh_mu, dh_mu)
                C_dhs = self.sum_dhs[il].cpu().numpy() / float(self.n_dyn) - np.outer(dh_mu, ds_mu)
                G_priv = C_dhh - C_dhs @ A_l.T - A_l @ C_dhs.T + A_l @ C_dss @ A_l.T
                A_st_l = A_l @ P_style
                prot_st = orthonormal_basis(A_st_l.T) if np.linalg.norm(A_st_l) > 1e-12 else None
                if prot_st is not None and prot_st.size > 0:
                    G_sub = G_priv - prot_st.T @ (prot_st @ G_priv)
                    G_priv = G_sub - (G_sub @ prot_st.T) @ prot_st
                ev_d, V_d = _eigh_desc(G_priv)
                k_eff_d = min(int(self.k_dyn), max(d_l // 4, 1), max(self.n_dyn // 2, 1))
                ev_max = float(ev_d[0]) if len(ev_d) > 0 else 0.0
                if ev_max > 0.0:
                    keep_d = ev_d > (1e-12 * ev_max)
                    dyn_map[il] = np.ascontiguousarray(V_d[:, keep_d][:, :k_eff_d].T, dtype=np.float64)
                else:
                    dyn_map[il] = np.zeros((0, d_l), dtype=np.float64)
            else:
                dyn_map[il] = np.zeros((0, d_l), dtype=np.float64)

            # Exact Woodbury residual covariance `(res_tr.T @ res_tr) / n_tr`
            cov_res_raw = C_hh - C_hs @ A_l.T - A_l @ C_hs.T + A_l @ C_ss @ A_l.T
            cov_res_raw = 0.5 * (cov_res_raw + cov_res_raw.T)
            total_diag = np.maximum(np.diag(cov_res_raw), 1e-5)
            q_eff = min(int(self.priv_rank), max(d_l - 1, 0), max(self.n_tr // 4, 0))
            if q_eff > 0:
                d_floor = np.maximum(0.15 * total_diag, 1e-5)
                cov_res = cov_res_raw - np.diag(d_floor)
                ev_p, V_p = _eigh_desc(cov_res)
                w_pos = np.maximum(ev_p[:q_eff], 0.0)
                B_l = V_p[:, :q_eff] * np.sqrt(w_pos)[None, :]
                diag_rem = np.maximum(total_diag - np.sum(B_l * B_l, axis=1), d_floor)
                B_layers[il] = B_l
                diag_var_layers[il] = diag_rem
            else:
                B_layers[il] = np.zeros((d_l, 0), dtype=np.float64)
                diag_var_layers[il] = total_diag

            # Exact held-out PCA-ridge `r2_by_layer` and `style_r2_by_layer`
            k_red = min(256, d_l, max(32, self.n_tr // 6))
            if d_l > k_red:
                ev_h, V_h = _eigh_desc(C_hh)
                P_h = V_h[:, :k_red]
                C_zz = P_h.T @ C_hh @ P_h
                C_zs = P_h.T @ C_hs
            else:
                P_h = np.eye(d_l, dtype=np.float64)
                C_zz = C_hh
                C_zs = C_hs
            d_eff = P_h.shape[1]
            lam_r = 2e-2 * max(float(np.trace(C_zz)) / max(min(self.n_tr, d_eff), 1), 1e-8)
            W_s = np.linalg.solve(C_zz + lam_r * np.eye(d_eff, dtype=np.float64), C_zs)
            M_tot = P_h @ W_s
            M_sty = M_tot @ P_style

            sh_ev = (self.sum_h_te[il] if use_te else self.sum_h_tr[il]).cpu().numpy()
            shh_ev = (self.sum_hh_te[il] if use_te else self.sum_hh_tr[il]).cpu().numpy()
            shs_ev = (self.sum_hs_te[il] if use_te else self.sum_hs_tr[il]).cpu().numpy()

            Q_hs_ev = shs_ev - np.outer(sh_ev, s_mu) - np.outer(h_mu, sum_s_ev) + float(n_eval) * np.outer(h_mu, s_mu)
            Q_hh_ev = shh_ev - np.outer(sh_ev, h_mu) - np.outer(h_mu, sh_ev) + float(n_eval) * np.outer(h_mu, h_mu)

            rss_tot = float(np.trace(Q_ss_ev) - 2.0 * np.sum(M_tot * Q_hs_ev) + np.sum(M_tot * (Q_hh_ev @ M_tot)))
            Q_ss_sty = P_style.T @ Q_ss_ev @ P_style
            Q_hs_sty = Q_hs_ev @ P_style
            rss_sty = float(np.trace(Q_ss_sty) - 2.0 * np.sum(M_sty * Q_hs_sty) + np.sum(M_sty * (Q_hh_ev @ M_sty)))

            r2_total[il] = round(max(0.0, 1.0 - max(rss_tot, 0.0) / den_tot), 4)
            r2_style[il] = round(max(0.0, 1.0 - max(rss_sty, 0.0) / den_sty), 4)

            if len(dyn_map[il]):
                A_null = project_off(A_l.T, dyn_map[il]).T
                null_ret[il] = float(np.linalg.norm(A_null) / max(np.linalg.norm(A_l), 1e-12))
            else:
                null_ret[il] = 1.0

        eff_goal = (
            ("look_keep_shapes" if self.modality == "image" else "semantic")
            if layer_goal == "auto"
            else str(layer_goal)
        )
        if steer_layers is not None:
            sl = sorted(int(l) for l in steer_layers)
            rl = int(layers[-1] if read_layer is None else read_layer)
        else:
            sl, rl, _ = select_intrinsic_layers(
                self.core,
                A_layers,
                B_layers=B_layers,
                diag_var_layers=diag_var_layers,
                style_r2_by_layer=r2_style,
                dyn_basis=dyn_map,
                goal=eff_goal,
                one_shot=self.one_shot,
                read_layer=read_layer,
                max_steer_layers=max_steer_layers,
            )

        eff_start_frac = (
            float(start_frac)
            if start_frac is not None
            else (0.55 if (eff_goal == "look_keep_shapes" and self.modality == "image") else 0.0)
        )
        eff_ramp_frac = (
            float(ramp_frac)
            if ramp_frac is not None
            else (0.15 if (eff_goal == "look_keep_shapes" and self.modality == "image") else 0.0)
        )

        if steer_layers is None and (self.one_shot or self.modality == "image"):
            sem_peak = int(
                intrinsic_layer_geometry(
                    self.core,
                    A_layers,
                    B_layers=B_layers,
                    diag_var_layers=diag_var_layers,
                    style_r2_by_layer=r2_style,
                    dyn_basis=dyn_map,
                )["semantic_peak_layer"]
            )
            chart_rl = int(min(int(sl[0]), sem_peak))
        else:
            chart_rl = int(sl[0])
        el = (
            ([] if self.one_shot else [int(l) for l in layers[-min(3, len(layers)) :]])
            if end_layers is None
            else [int(l) for l in end_layers]
        )

        # Fit `_ViewEncoder` at `chart_rl` using exact `C_hh` whitening + reservoir rows
        obs_dim = self.d_by_layer[chart_rl]
        in_dim = min(256, obs_dim)
        sum_h_crl = self.sum_h_tr[chart_rl].cpu().numpy()
        sum_hh_crl = self.sum_hh_tr[chart_rl].cpu().numpy()
        mu_r = sum_h_crl / float(self.n_tr)
        C_hh_crl = 0.5 * ((sum_hh_crl / float(self.n_tr) - np.outer(mu_r, mu_r)) + (sum_hh_crl / float(self.n_tr) - np.outer(mu_r, mu_r)).T)
        if obs_dim > in_dim:
            ev, Vr = np.linalg.eigh(C_hh_crl)
            idx_top = np.argsort(ev)[::-1][:in_dim]
            sd_top = np.sqrt(np.maximum(ev[idx_top], 1e-8))
            proj_np = Vr[:, idx_top] / sd_top[None, :]
        else:
            sd_r = np.sqrt(np.maximum(np.diag(C_hh_crl), 1e-12))
            proj_np = np.eye(obs_dim, dtype=np.float64) / sd_r[:, None]

        enc = _ViewEncoder(obs_dim=obs_dim, in_dim=in_dim, d_latent=self.D_u, hidden=self.core.hidden).to(self.dev)
        enc.mu.copy_(torch.as_tensor(mu_r, dtype=torch.float32, device=self.dev))
        enc.proj.copy_(torch.as_tensor(proj_np, dtype=torch.float32, device=self.dev))

        H_res_tr = self._res_h_tr[chart_rl][: self._filled_tr].astype(np.float32)
        U_res_tr = self._res_u_tr[: self._filled_tr]
        if self._filled_te > 0:
            H_res_te = self._res_h_te[chart_rl][: self._filled_te].astype(np.float32)
            U_res_te = self._res_u_te[: self._filled_te]
        else:
            H_res_te = H_res_tr
            U_res_te = U_res_tr

        X_in_tr = ((H_res_tr.astype(np.float64) - mu_r) @ proj_np).astype(np.float32)
        X_aug = np.c_[X_in_tr.astype(np.float64), np.ones(len(X_in_tr))]
        reg_eye = np.eye(X_aug.shape[1]) * 1e-2
        reg_eye[-1, -1] = 0.0
        W_enc = np.linalg.solve(X_aug.T @ X_aug + reg_eye, X_aug.T @ U_res_tr.astype(np.float64))
        res_u = U_res_tr.astype(np.float64) - X_aug @ W_enc
        mse_u = np.maximum((res_u ** 2).mean(0), 0.05)
        tau_init = np.clip(1.0 / mse_u, 0.5, 10.0)
        raw_tau = np.where(tau_init > 20.0, tau_init, np.log(np.expm1(np.maximum(tau_init - 1e-3, 1e-3))))
        w_full = np.zeros((2 * self.D_u, in_dim), dtype=np.float32)
        b_full = np.zeros(2 * self.D_u, dtype=np.float32)
        w_full[: self.D_u, :] = W_enc[:-1].T.astype(np.float32)
        b_full[: self.D_u] = W_enc[-1].astype(np.float32)
        b_full[self.D_u :] = raw_tau.astype(np.float32)
        with torch.no_grad():
            enc.skip.weight.copy_(torch.as_tensor(w_full, device=self.dev))
            enc.skip.bias.copy_(torch.as_tensor(b_full, device=self.dev))
            nn.init.zeros_(enc.mlp[-1].weight)
            nn.init.zeros_(enc.mlp[-1].bias)

        if int(enc_steps) > 0 and len(H_res_tr) >= 8:
            H_tr_t = torch.as_tensor(H_res_tr, dtype=torch.float32, device=self.dev)
            U_tr_t = torch.as_tensor(U_res_tr, dtype=torch.float32, device=self.dev)
            H_te_t = torch.as_tensor(H_res_te, dtype=torch.float32, device=self.dev)
            U_te_t = torch.as_tensor(U_res_te, dtype=torch.float32, device=self.dev)
            with torch.no_grad():
                S_imm_tr_t = core_dev.immerse(U_tr_t).detach()
                S_imm_te_t = core_dev.immerse(U_te_t).detach()

            with torch.enable_grad():
                opt = torch.optim.AdamW(
                    [p for p in enc.parameters() if p.requires_grad],
                    lr=float(lr),
                    weight_decay=1e-4,
                )
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(enc_steps), 1), eta_min=float(lr) * 0.1)
                bs = min(1024, len(H_tr_t))
                best_loss = float("inf")
                best_sd = None
                for step in range(int(enc_steps)):
                    enc.train()
                    idx_b = torch.randint(0, len(H_tr_t), (bs,), device=self.dev)
                    mu_u, std_u = enc.encode_dist(H_tr_t[idx_b])
                    s_pred = core_dev.immerse(mu_u)
                    nll_u = 0.5 * (
                        ((mu_u - U_tr_t[idx_b]) / std_u.clamp(min=1e-3)).pow(2) + 2.0 * torch.log(std_u.clamp(min=1e-3))
                    ).mean()
                    loss = F.mse_loss(s_pred, S_imm_tr_t[idx_b]) + 0.5 * F.mse_loss(mu_u, U_tr_t[idx_b]) + 0.05 * nll_u
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(enc.parameters(), 5.0)
                    opt.step()
                    sched.step()
                    if (step + 1) % 100 == 0 or step == int(enc_steps) - 1:
                        enc.eval()
                        with torch.no_grad():
                            u_v = enc(H_te_t)
                            v_loss = float(
                                (F.mse_loss(core_dev.immerse(u_v), S_imm_te_t) + 0.5 * F.mse_loss(u_v, U_te_t)).item()
                            )
                        if v_loss < best_loss:
                            best_loss = v_loss
                            best_sd = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}
                if best_sd is not None:
                    enc.load_state_dict({k: v.to(self.dev) for k, v in best_sd.items()})
        enc.eval()

        return ModelLayerViews(
            model_tag=self.model_tag,
            modality=self.modality,
            chart_read_layer=chart_rl,
            steer_layers=sl,
            read_layer=rl,
            scale_layers=layers,
            encoder=enc,
            mu_layers=mu_layers,
            A_layers=A_layers,
            dyn_basis=dyn_map,
            B_layers=B_layers,
            diag_var_layers=diag_var_layers,
            end_layers=el,
            r2_by_layer=r2_total,
            style_r2_by_layer=r2_style,
            feedback_regime=self.feedback_regime,
            norm_regime=self.norm_regime,
            sink_mult=float(self.sink_mult),
            one_shot=bool(self.one_shot),
            read_reduce=str(self.read_reduce),
            start_frac=eff_start_frac,
            ramp_frac=eff_ramp_frac,
        )


# ---------------------------------------------------------------------------
# 5. ChartPlan, Metric Auto-Mixing, & compile_chart_plan
# ---------------------------------------------------------------------------


class EditWrapper:
    """Composable wrapper around a `(step, layer, rows)` hook with `.history`, `.summary()`, and `.active_layers`."""

    def __init__(self, fn: Callable[[int, int, torch.Tensor], torch.Tensor], inner: Any = None, **attrs: Any):
        self._fn = fn
        self._inner = inner
        for k, v in attrs.items():
            setattr(self, k, v)

    def __call__(self, step: int, layer: int, rows: torch.Tensor) -> torch.Tensor:
        return self._fn(step, layer, rows)

    def prescore(self, runner: Any, prompt_ids: Sequence[int]) -> None:
        if "prescore_fn" in self.__dict__ and self.__dict__["prescore_fn"] is not None:
            self.__dict__["prescore_fn"](runner, prompt_ids)
        if self._inner is not None and hasattr(self._inner, "prescore"):
            self._inner.prescore(runner, prompt_ids)
        elif hasattr(self._fn, "prescore"):
            self._fn.prescore(runner, prompt_ids)

    @property
    def last_gate(self) -> float:
        if "gate_getter" in self.__dict__ and self.__dict__["gate_getter"] is not None:
            return float(self.__dict__["gate_getter"]())
        if self._inner is not None and hasattr(self._inner, "last_gate"):
            return float(self._inner.last_gate)
        return float(getattr(self._fn, "last_gate", 1.0))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        inner = self.__dict__.get("_inner")
        if inner is not None:
            return getattr(inner, name)
        fn = self.__dict__.get("_fn")
        if fn is not None and hasattr(fn, name):
            return getattr(fn, name)
        raise AttributeError(name)


@dataclass
class ChartAxis:
    """Single chart-space steering axis (`direction` in `core.directions`/`core.dials` or raw `delta_u`)."""

    direction: Optional[str] = None
    delta_u: Optional[np.ndarray] = None
    layers: Optional[Sequence[int]] = None
    strength: float = 1.0
    schedule: Optional[Callable[[int], float]] = None
    priority: int = 0
    dial_mode: str = "biorthogonal"
    dial_unit: str = "sd"
    floor: Optional[bool] = None
    band: float = 0.0
    start: int = 0


@dataclass
class ChartPin:
    """Attribute or subspace to hold invariant in chart space (`R^d`), ambient space (`R^K`), and/or layer space."""

    name: Optional[str] = None
    free: bool = True
    band: float = 0.25
    readout_w: Optional[np.ndarray] = None
    ambient_subspace: Optional[np.ndarray] = None


@dataclass
class ChartPlan:
    """Declarative multi-axis chart steering plan for Speech, Text LLMs, and Vision/DiTs."""

    axes: Sequence[ChartAxis] = ()
    pins: Sequence[ChartPin] = ()
    protect_content: bool = True
    ortho_mode: str = "auto"         # "auto" | "none" | "sequential" | "symmetric"
    ortho_metric: str = "pullback"   # "pullback" (g(u0) = J_G^T J_G) | "euclidean" | "mahalanobis"
    baseline: Optional[Mapping[int, np.ndarray]] = None
    chart_baseline: Optional[np.ndarray] = None
    guard: Optional[FlowManifoldGuard] = None
    cluster_guard: Optional[Any] = None
    read: Sequence[str] = ()
    read_mode: str = "wls"           # "wls" | "chart"
    feedback_regime: Optional[FeedbackRegime] = None
    norm_regime: Optional[NormRegime] = None
    floor: bool = True
    band: float = 0.0
    pull: float = 1.0
    schedule: Optional[Callable[[int], float]] = None
    start: int = 0
    total_steps: Optional[int] = None
    apply_camera_scale: bool = True
    apply_camera_tail: bool = True
    spatial_mask: Optional[Any] = None
    direct_layer_deltas: Optional[Mapping[int, Any]] = None


def _calibrate_du_norm(
    core: SharedCore,
    u0: torch.Tensor,
    du_raw: np.ndarray,
    c2l_map: Mapping[int, torch.Tensor],
    target_norms: Mapping[int, float],
    iters: int = 5,
) -> np.ndarray:
    layers = [int(l) for l in target_norms if int(l) in c2l_map]
    du = np.asarray(du_raw, dtype=np.float32).reshape(-1)
    if not layers or float(np.linalg.norm(du)) < 1e-12:
        return du
    tgt_mean = float(np.mean([float(target_norms[l]) for l in layers]))
    if tgt_mean <= 1e-12:
        return du
    dev = u0.device
    u_base = u0.reshape(1, -1).float()
    s_base = core.immerse(u_base)
    du_t = torch.as_tensor(du, dtype=torch.float32, device=dev)
    scale = 1.0
    with torch.no_grad():
        for _ in range(max(int(iters), 1)):
            ds = core.immerse(u_base + (scale * du_t)[None, :]) - s_base
            cur = float(np.mean([float((ds @ c2l_map[l]).norm().item()) for l in layers]))
            if cur < 1e-10:
                break
            scale *= tgt_mean / cur
    return (du * float(scale)).astype(np.float32)


def _resolve_chart_ortho_metric(core: SharedCore, u0: torch.Tensor, ortho_metric: str) -> Optional[np.ndarray]:
    if ortho_metric == "euclidean":
        return None
    d = int(core.d_latent)
    if ortho_metric == "pullback":
        g_mat = core.pullback_metric(u0.reshape(1, -1))[0].detach().cpu().numpy().astype(np.float64)
        tr_g = max(float(np.trace(g_mat)) / max(d, 1), 1e-6)
        return 0.5 * (g_mat + g_mat.T) + (1e-6 * tr_g) * np.eye(d, dtype=np.float64)
    if ortho_metric == "mahalanobis":
        if core.dials is not None:
            cov = 0.5 * (core.dials.cov_u + core.dials.cov_u.T)
            tr_c = max(float(np.trace(cov)) / max(d, 1), 1e-6)
            return np.linalg.inv(cov + (1e-6 * tr_c) * np.eye(d, dtype=np.float64))
        with torch.enable_grad():
            ug = u0.detach().float().reshape(1, d).requires_grad_(True)
            zb, _ = core.prior_flow.forward_to_base(ug)
            rows_j = [
                torch.autograd.grad(zb[0, k], ug, retain_graph=(k + 1 < d))[0][0].detach().cpu().numpy().astype(np.float64)
                for k in range(d)
            ]
        J_f = np.stack(rows_j, axis=0)
        f_mat = J_f.T @ J_f
        tr_f = max(float(np.trace(f_mat)) / max(d, 1), 1e-6)
        return 0.5 * (f_mat + f_mat.T) + (1e-6 * tr_f) * np.eye(d, dtype=np.float64)
    raise ValueError(f"unknown chart ortho_metric {ortho_metric!r}")


def suggest_chart_ortho_mode(
    vecs: Sequence[np.ndarray],
    priorities: Sequence[int],
    *,
    has_pins: bool = False,
    metric_mat: Optional[np.ndarray] = None,
) -> Tuple[str, float]:
    """Select `'none'`, `'sequential'`, or `'symmetric'` from Riemannian chart cosines."""
    if len(vecs) <= 1:
        return "none", 0.0
    if metric_mat is not None:
        tr_m = max(float(np.trace(metric_mat)) / max(metric_mat.shape[0], 1), 1e-12)
        M_half = _sym_pow(metric_mat, 0.5, eps=max(1e-12 * tr_m, 1e-30))
        work = [M_half @ np.asarray(v, dtype=np.float64).reshape(-1) for v in vecs]
    else:
        work = [np.asarray(v, dtype=np.float64).reshape(-1) for v in vecs]

    max_cos = 0.0
    for i in range(len(work)):
        ni = float(np.linalg.norm(work[i]))
        if ni <= 1e-12:
            continue
        for j in range(i + 1, len(work)):
            nj = float(np.linalg.norm(work[j]))
            if nj <= 1e-12:
                continue
            max_cos = max(max_cos, abs(float(np.dot(work[i], work[j]) / (ni * nj))))

    if max_cos >= 0.70:
        return "none", max_cos
    if max_cos < 0.15 and not has_pins:
        return "none", max_cos
    if has_pins or len(set(int(p) for p in priorities)) > 1:
        return "sequential", max_cos
    return "symmetric", max_cos


def _orthogonalize_chart_vectors(
    vecs: List[np.ndarray],
    priorities: List[int],
    mode: str,
    metric_mat: Optional[np.ndarray] = None,
    has_pins: bool = False,
) -> List[np.ndarray]:
    if mode not in ("auto", "none", "sequential", "symmetric"):
        raise ValueError(f"unknown chart ortho_mode {mode!r}")
    if len(vecs) <= 1:
        return vecs
    eff_mode = (
        suggest_chart_ortho_mode(vecs, priorities, has_pins=has_pins, metric_mat=metric_mat)[0]
        if mode == "auto"
        else mode
    )
    if eff_mode == "none":
        return vecs

    if metric_mat is not None:
        tr_m = max(float(np.trace(metric_mat)) / max(metric_mat.shape[0], 1), 1e-12)
        eps_m = max(1e-12 * tr_m, 1e-30)
        M_half = _sym_pow(metric_mat, 0.5, eps=eps_m)
        M_ihalf = _sym_pow(metric_mat, -0.5, eps=eps_m)
        work_vecs = [M_half @ v.astype(np.float64) for v in vecs]
    else:
        M_ihalf = None
        work_vecs = [v.astype(np.float64) for v in vecs]

    if eff_mode == "symmetric":
        norms = [float(np.linalg.norm(v)) for v in work_vecs]
        units = np.stack([v / max(n, 1e-12) for v, n in zip(work_vecs, norms)], axis=0)
        W = _sym_pow(units @ units.T, -0.5)
        orth = W @ units
        out = []
        for row, n in zip(orth, norms):
            rn = float(np.linalg.norm(row))
            v_w = row / max(rn, 1e-12) * n
            out.append(((M_ihalf @ v_w) if M_ihalf is not None else v_w).astype(np.float32))
        return out

    order = sorted(range(len(work_vecs)), key=lambda i: -int(priorities[i]))
    out_map: Dict[int, np.ndarray] = {}
    basis: List[np.ndarray] = []
    for idx in order:
        w = work_vecs[idx].copy()
        for b in basis:
            w = w - float(np.dot(w, b)) * b
        wn = float(np.linalg.norm(w))
        if wn > 1e-8:
            v_out = (M_ihalf @ w) if M_ihalf is not None else w
            out_map[idx] = v_out.astype(np.float32)
            basis.append(w / wn)
        else:
            out_map[idx] = np.zeros_like(vecs[idx], dtype=np.float32)
    return [out_map[i] for i in range(len(vecs))]


def compile_chart_plan(
    core: SharedCore,
    camera: ModelLayerViews,
    plan: ChartPlan,
    *,
    device: Union[str, torch.device] = "cuda",
) -> EditWrapper:
    """Compile `(core, views, plan)` into a single-immersion `edit_fn(step, layer, rows)` hook."""
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    core_dev = core.to(dev)
    core_dev.eval()
    cam_dev = camera.to(dev)

    fb_regime = plan.feedback_regime if plan.feedback_regime is not None else cam_dev.feedback_regime
    norm_regime = plan.norm_regime if plan.norm_regime is not None else cam_dev.norm_regime
    crl = int(cam_dev.chart_read_layer)
    rl = int(cam_dev.read_layer)

    extra_layers = {int(l) for ax in plan.axes if ax.layers is not None for l in ax.layers}
    all_steer_layers = sorted(set(int(l) for l in cam_dev.steer_layers) | extra_layers)

    cb_full = core_dev.content_basis.detach().cpu().numpy().astype(np.float32)
    content_subs: Dict[int, np.ndarray] = {}
    if plan.protect_content and cb_full.size > 0:
        cb64 = cb_full.astype(np.float64)
        for il in all_steer_layers:
            if il in cam_dev.A_layers:
                pushed = (cb64 @ np.linalg.pinv(cam_dev.A_layers[il])).astype(np.float32)
                if float(np.linalg.norm(pushed)) > 1e-6:
                    content_subs[il] = subspace_basis(list(pushed))

    c2l: Dict[int, torch.Tensor] = {}
    for il in all_steer_layers:
        if il not in cam_dev.A_layers:
            continue
        C_np = cam_dev.core_to_layer_map(il, use_nullspace=True)
        if il in content_subs and len(content_subs[il]):
            C_np = project_off(C_np, content_subs[il])
        c2l[il] = torch.as_tensor(C_np, dtype=torch.float32, device=dev)

    all_scale_layers = sorted(set(int(l) for l in cam_dev.scale_layers) | set(c2l.keys()) | {crl, rl})
    with torch.no_grad():
        if plan.chart_baseline is not None:
            u0_t = torch.as_tensor(plan.chart_baseline, dtype=torch.float32, device=dev).reshape(-1)
        elif plan.baseline is not None and crl in plan.baseline:
            b_crl_t = torch.as_tensor(np.asarray(plan.baseline[crl], dtype=np.float32), dtype=torch.float32, device=dev)
            u0_t = cam_dev.encode_chart(b_crl_t.reshape(1, -1))[0][0]
        elif cam_dev.encoder.mu.numel() > 0:
            u0_t = cam_dev.encode_chart(cam_dev.encoder.mu[None, :].to(dev))[0][0]
        elif crl in cam_dev.mu_layers:
            u0_t = cam_dev.encode_chart(torch.as_tensor(cam_dev.mu_layers[crl][None, :], dtype=torch.float32, device=dev))[0][0]
        else:
            u0_t = torch.zeros(core_dev.d_latent, dtype=torch.float32, device=dev)

        s0_full_t = core_dev.immerse(u0_t[None, :])[0].float()
        s0_np = s0_full_t.detach().cpu().numpy().astype(np.float64)
        if cb_full.size > 0:
            cb64_b = cb_full.astype(np.float64)
            s0_np = s0_np - (s0_np @ cb64_b.T) @ cb64_b

    layer_bases_np: Dict[int, np.ndarray] = {}
    for il in all_scale_layers:
        if plan.baseline is not None and il in plan.baseline:
            layer_bases_np[il] = np.asarray(plan.baseline[il], dtype=np.float64)
        elif il in cam_dev.mu_layers and il in cam_dev.A_layers:
            layer_bases_np[il] = np.asarray(cam_dev.mu_layers[il], dtype=np.float64) + cam_dev.A_layers[il] @ s0_np
        elif il in cam_dev.mu_layers:
            layer_bases_np[il] = np.asarray(cam_dev.mu_layers[il], dtype=np.float64)

    layer_bases_t: Dict[int, torch.Tensor] = {
        l: torch.as_tensor(v, dtype=torch.float32, device=dev) for l, v in layer_bases_np.items()
    }

    s_mult = float(cam_dev.strength_scale) if plan.apply_camera_scale else 1.0
    resolved_vecs: List[np.ndarray] = []
    resolved_axes: List[ChartAxis] = []
    for ax in plan.axes:
        if ax.schedule is None and abs(float(ax.strength)) <= 1e-8:
            continue
        ax_ls = [int(l) for l in (ax.layers if ax.layers is not None else cam_dev.steer_layers)]
        if ax.delta_u is not None:
            du = np.asarray(ax.delta_u, dtype=np.float32).reshape(-1)
        elif ax.direction is not None and core_dev.dials is not None and ax.direction in core_dev.dials.names:
            du = core_dev.dials.direction(ax.direction, mode=ax.dial_mode, unit=ax.dial_unit)
        elif ax.direction is not None and ax.direction in core_dev.directions:
            pf = cam_dev.pushforward_stats(core_dev, ax.direction)
            t_norms = {l: pf[l].null_size for l in ax_ls if l in pf}
            du = _calibrate_du_norm(core_dev, u0_t, core_dev.directions[ax.direction].delta_u, c2l, t_norms)
        else:
            raise KeyError(f"cannot resolve ChartAxis direction={ax.direction!r}")
        resolved_vecs.append(du)
        resolved_axes.append(ax)

    metric_mat = (
        _resolve_chart_ortho_metric(core_dev, u0_t, plan.ortho_metric)
        if (plan.ortho_mode != "none" and len(resolved_vecs) > 1)
        else None
    )
    if len(resolved_vecs) > 1 and plan.ortho_mode != "none":
        auto_m, max_c = suggest_chart_ortho_mode(
            resolved_vecs,
            [a.priority for a in resolved_axes],
            has_pins=bool(plan.pins),
            metric_mat=metric_mat,
        )
        eff_ortho_mode = auto_m if plan.ortho_mode == "auto" else plan.ortho_mode
    else:
        _, max_c = suggest_chart_ortho_mode(
            resolved_vecs,
            [a.priority for a in resolved_axes],
            has_pins=bool(plan.pins),
            metric_mat=metric_mat,
        )
        eff_ortho_mode = "none"
    ortho_info = {"mode": eff_ortho_mode, "max_abs_cos": round(float(max_c), 4)}
    resolved_vecs = _orthogonalize_chart_vectors(
        resolved_vecs,
        [a.priority for a in resolved_axes],
        plan.ortho_mode,
        metric_mat=metric_mat,
        has_pins=bool(plan.pins),
    )

    chart_pin_filters: List[np.ndarray] = []
    dial_pin_names: List[str] = []
    amb_prot_rows: List[np.ndarray] = []
    corridors: List[tuple] = []

    if plan.protect_content and core_dev.content_basis.numel() > 0:
        amb_prot_rows.append(core_dev.content_basis.detach().cpu().numpy().astype(np.float32))

    dial_amb_filters: Dict[str, np.ndarray] = {}
    if core_dev.dials is not None and len(core_dev.dials.names) > 0:
        cb_np = (
            core_dev.content_basis.detach().cpu().numpy().astype(np.float64)
            if (plan.protect_content and core_dev.content_basis.numel() > 0)
            else np.zeros((0, core_dev.k_ambient), dtype=np.float64)
        )
        with torch.no_grad():
            u_b = u0_t.reshape(1, -1).float()
            s_b = core_dev.immerse(u_b)[0].detach().cpu().numpy().astype(np.float64)
            ds_cols: List[np.ndarray] = []
            for dname in core_dev.dials.names:
                du_d = torch.as_tensor(
                    core_dev.dials.direction(dname, mode="biorthogonal", unit="sd"), dtype=torch.float32, device=dev
                )
                ds_d = core_dev.immerse(u_b + du_d[None, :])[0].detach().cpu().numpy().astype(np.float64) - s_b
                if cb_np.size > 0:
                    ds_d = ds_d - (ds_d @ cb_np.T) @ cb_np
                ds_cols.append(ds_d)
        D_s = np.column_stack(ds_cols)
        m_d = D_s.shape[1]
        gram_ds = D_s.T @ D_s
        eta_ds = 1e-6 * max(float(np.trace(gram_ds)) / max(m_d, 1), 1e-8)
        V_amb = D_s @ np.linalg.solve(gram_ds + eta_ds * np.eye(m_d), np.eye(m_d))
        for j, dname in enumerate(core_dev.dials.names):
            dial_amb_filters[dname] = V_amb[:, j]

    for pin in plan.pins:
        if pin.readout_w is not None:
            chart_pin_filters.append(np.asarray(pin.readout_w, dtype=np.float64).reshape(-1))
        if pin.ambient_subspace is not None:
            amb_prot_rows.append(np.atleast_2d(np.asarray(pin.ambient_subspace, dtype=np.float32)))
        if pin.name is not None:
            if core_dev.dials is not None and pin.name in core_dev.dials.names:
                dial_pin_names.append(pin.name)
                v_amb = dial_amb_filters.get(pin.name)
                if v_amb is not None:
                    vn = float(np.linalg.norm(v_amb))
                    if vn > 1e-12:
                        amb_prot_rows.append((v_amb / vn).astype(np.float32)[None, :])
            if pin.name in core_dev.directions:
                cd_p = core_dev.directions[pin.name]
                if cd_p.readout_w is not None:
                    chart_pin_filters.append(np.asarray(cd_p.readout_w, dtype=np.float64).reshape(-1))
                pb_sub = cam_dev.layer_pullback_subspace(core_dev, pin.name, layers=all_steer_layers)
                if pb_sub.size > 0:
                    amb_prot_rows.append(pb_sub)
                if not pin.free:
                    pf_p = cam_dev.pushforward_stats(core_dev, pin.name)
                    for l in all_steer_layers:
                        if l in pf_p:
                            st_l = pf_p[l]
                            base_l = float(layer_bases_np[l] @ st_l.whole_dir) if l in layer_bases_np else st_l.whole_base
                            corridors.append(
                                (
                                    int(l),
                                    torch.as_tensor(st_l.whole_dir, dtype=torch.float32, device=dev),
                                    base_l,
                                    float(st_l.whole_size),
                                    float(pin.band),
                                )
                            )

    P_chart_t: Optional[torch.Tensor] = None
    if dial_pin_names and core_dev.dials is not None:
        eye_d = np.eye(core_dev.d_latent, dtype=np.float32)
        P_dial_np = np.stack(
            [core_dev.dials.decouple_against(eye_d[j], dial_pin_names) for j in range(core_dev.d_latent)], axis=0
        ).astype(np.float64)
        if chart_pin_filters:
            idxs_p = [core_dev.dials.index(nm) for nm in dial_pin_names]
            W_d = core_dev.dials.readout_filters[:, idxs_p]
            q_d, r_d = np.linalg.qr(W_d, mode="reduced")
            q_d = q_d[:, np.abs(np.diag(r_d)) > 1e-8]
            W_cf = np.column_stack(chart_pin_filters)
            W_cf_perp = W_cf - q_d @ (q_d.T @ W_cf) if q_d.size > 0 else W_cf
            q_m, r_m = np.linalg.qr(W_cf_perp, mode="reduced")
            q_m = q_m[:, np.abs(np.diag(r_m)) > 1e-8]
            P_comb = P_dial_np @ (np.eye(core_dev.d_latent) - q_m @ q_m.T) if q_m.size > 0 else P_dial_np
        else:
            P_comb = P_dial_np
        P_chart_t = torch.as_tensor(P_comb, dtype=torch.float32, device=dev)
    elif chart_pin_filters:
        W_cf = np.column_stack(chart_pin_filters)
        q_cf, r_cf = np.linalg.qr(W_cf, mode="reduced")
        q_cf = q_cf[:, np.abs(np.diag(r_cf)) > 1e-8]
        P_chart_t = torch.as_tensor(np.eye(core_dev.d_latent) - q_cf @ q_cf.T, dtype=torch.float32, device=dev)

    B_prot_t: Optional[torch.Tensor] = None
    if amb_prot_rows:
        mat = np.concatenate(amb_prot_rows, axis=0)
        _, sv, vt = np.linalg.svd(mat, full_matrices=False)
        keep = sv > (1e-5 * float(sv[0]) if len(sv) and sv[0] > 0 else 1e-5)
        if np.any(keep):
            B_prot_t = torch.as_tensor(vt[keep].astype(np.float32), device=dev)

    chart_groups: Dict[Tuple[int, ...], List[Tuple[ChartAxis, torch.Tensor]]] = {}
    for ax, v_np in zip(resolved_axes, resolved_vecs):
        ls_tup = tuple(sorted(int(l) for l in (ax.layers if ax.layers is not None else cam_dev.steer_layers) if int(l) in c2l))
        if ls_tup:
            chart_groups.setdefault(ls_tup, []).append((ax, torch.as_tensor(v_np, dtype=torch.float32, device=dev)))

    mu_t_map = {l: torch.as_tensor(v, dtype=torch.float32, device=dev) for l, v in cam_dev.mu_layers.items()}
    A_t_map = {l: torch.as_tensor(v, dtype=torch.float32, device=dev) for l, v in cam_dev.A_layers.items()}

    wls_meters: Dict[str, Tuple[np.ndarray, float]] = {}
    for m_name in plan.read:
        if m_name in core_dev.directions:
            ds_m = core_dev.directions[m_name].delta_s
            n2 = float(np.dot(ds_m, ds_m))
            if n2 > 1e-12:
                wls_meters[m_name] = (ds_m, n2)
        elif m_name in dial_amb_filters:
            wls_meters[m_name] = (dial_amb_filters[m_name], 1.0)

    direct_map_t: Dict[int, torch.Tensor] = {}
    if plan.direct_layer_deltas:
        for k_l, v_d in plan.direct_layer_deltas.items():
            il_d = int(k_l)
            arr_d = v_d.detach().float().cpu().numpy() if isinstance(v_d, torch.Tensor) else np.asarray(v_d, dtype=np.float64)
            arr_2d = np.atleast_2d(arr_d).astype(np.float64)
            if il_d in cam_dev.dyn_basis and len(cam_dev.dyn_basis[il_d]):
                arr_2d = project_off(arr_2d, cam_dev.dyn_basis[il_d])
            if il_d in cam_dev.sink_basis and len(cam_dev.sink_basis[il_d]):
                arr_2d = project_off(arr_2d, cam_dev.sink_basis[il_d])
            if il_d in content_subs and len(content_subs[il_d]):
                arr_2d = project_off(arr_2d, content_subs[il_d])
            direct_map_t[il_d] = torch.as_tensor(arr_2d, dtype=torch.float32, device=dev)

    static_mask_t: Optional[torch.Tensor] = None
    live_mask_fn: Optional[Callable[[int, int, torch.Tensor], Any]] = None
    if plan.spatial_mask is not None:
        if callable(plan.spatial_mask):
            live_mask_fn = plan.spatial_mask
        else:
            m_arr = (
                plan.spatial_mask.detach().float().cpu().numpy()
                if isinstance(plan.spatial_mask, torch.Tensor)
                else np.asarray(plan.spatial_mask, dtype=np.float32)
            )
            static_mask_t = torch.as_tensor(m_arr.reshape(-1, 1), dtype=torch.float32, device=dev).clamp(0.0, 1.0)

    steered_set = {il for ls_tup in chart_groups for il in ls_tup} | set(direct_map_t.keys())
    corridor_set = {int(c[0]) for c in corridors}
    guard_res_set = (
        {int(l) for l in plan.guard.off_manifold_max.keys()}
        if (plan.guard is not None and plan.guard.off_manifold_max)
        else set()
    )
    cguard_set = (
        {int(l) for l in getattr(plan.cluster_guard, "centers", {}).keys()}
        if plan.cluster_guard is not None
        else set()
    )
    read_set = ({crl} if plan.read_mode == "chart" else ({rl} if rl in cam_dev.A_layers else set())) if plan.read else set()
    mask_read_set = {crl} if (live_mask_fn is not None and bool(getattr(live_mask_fn, "needs_read_layer", False))) else set()
    active_layers = sorted(steered_set | corridor_set | guard_res_set | cguard_set | read_set | mask_read_set | ({crl} if chart_groups else set()))

    history: Dict[int, Dict[str, float]] = {}
    state: Dict[str, Any] = {
        "ds_groups": {},
        "step": None,
        "rows_n": 0,
        "encoded_step": None,
    }

    def _match_rows(ds: torch.Tensor, target_n: int) -> torch.Tensor:
        n_src = int(ds.shape[0])
        if n_src == target_n:
            return ds
        if n_src == 1:
            return ds.expand(target_n, -1)
        if target_n == 1:
            return ds.mean(dim=0, keepdim=True)
        if cam_dev.modality == "image":
            h_src = int(round(math.sqrt(n_src)))
            h_tgt = int(round(math.sqrt(target_n)))
            if h_src * h_src == n_src and h_tgt * h_tgt == target_n:
                grid = ds.T.reshape(1, ds.shape[1], h_src, h_src)
                up = F.interpolate(grid, size=(h_tgt, h_tgt), mode="bilinear", align_corners=False)
                return up.reshape(ds.shape[1], target_n).T.contiguous()
        seq = ds.T.unsqueeze(0)
        up1 = F.interpolate(seq, size=target_n, mode="linear", align_corners=False)
        return up1.squeeze(0).T.contiguous()

    plan_sched: Optional[Callable[[int], float]] = plan.schedule
    if plan_sched is None and plan.total_steps is not None and (cam_dev.start_frac > 0.0 or cam_dev.ramp_frac > 0.0):
        plan_sched = late_step_schedule(
            int(plan.total_steps),
            start_frac=float(cam_dev.start_frac),
            ramp_frac=float(cam_dev.ramp_frac),
        )

    def _axis_mult(ax: ChartAxis, step: int) -> float:
        eff_start = max(int(ax.start), int(plan.start))
        if int(step) < eff_start:
            return 0.0
        p_mult = float(plan_sched(step)) if plan_sched is not None else 1.0
        if abs(p_mult) <= 1e-9:
            return 0.0
        m = float(ax.strength) * p_mult * (float(ax.schedule(step)) if ax.schedule is not None else 1.0) * s_mult
        if plan.apply_camera_tail and not cam_dev.one_shot and float(cam_dev.tail_share) < 0.999:
            ts = float(cam_dev.tail_share)
            tau = max(float(cam_dev.tail_tau), 1.0)
            m *= ts + (1.0 - ts) * math.exp(-max(0, int(step) - eff_start) / tau)
        return m

    @torch.no_grad()
    def _record_read(step: int, il: int, rows: torch.Tensor) -> None:
        if not plan.read:
            return
        row_sel = rows[-1:] if cam_dev.read_reduce == "last" else rows.float().mean(dim=0, keepdim=True)
        if plan.read_mode == "chart" and il == crl:
            u_now = cam_dev.encode_chart(row_sel)[0][0].detach().cpu().numpy().astype(np.float64)
            u0_np = u0_t.detach().cpu().numpy().astype(np.float64)
            du_obs = u_now - u0_np
            dial_vals = core_dev.dials.read(u_now, baseline=u0_np) if core_dev.dials is not None else {}
            rec = history.setdefault(int(step), {})
            for nm in plan.read:
                if nm in dial_vals:
                    rec[nm] = float(dial_vals[nm])
                elif nm in core_dev.directions:
                    cd_m = core_dev.directions[nm]
                    if cd_m.readout_w is not None:
                        rec[nm] = float(np.dot(du_obs, cd_m.readout_w))
                    else:
                        du_ref = np.asarray(cd_m.delta_u, dtype=np.float64)
                        rec[nm] = float(np.dot(du_obs, du_ref) / max(float(np.dot(du_ref, du_ref)), 1e-12))
        elif plan.read_mode == "wls" and il == rl and wls_meters and il in cam_dev.A_layers:
            s_hat = cam_dev.read_shared_wls(il, row_sel, baseline_row=layer_bases_np.get(il))[0]
            rec = history.setdefault(int(step), {})
            for nm, (ds_m, n2) in wls_meters.items():
                rec[nm] = float(np.dot(s_hat, ds_m) / n2)

    @torch.no_grad()
    def _apply_corridors_and_guard(il: int, out: torch.Tensor) -> torch.Tensor:
        for c_l, d_t, b_l, sz_l, bnd in corridors:
            if c_l == il:
                out = clamp_corridor_torch(out, d_t, b_l, sz_l, lo=-bnd, hi=bnd)
        if plan.guard is not None and il in mu_t_map and il in A_t_map:
            out = plan.guard.clamp_layer_residual(il, out, mu_t_map[il], A_t_map[il])
        return out

    with torch.no_grad():
        J_u0 = core_dev.jacobian(u0_t[None, :])[0].float()
        J_u0_pinv = torch.linalg.pinv(J_u0)
        s0_chart_t = torch.as_tensor(s0_np, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _compute_step_ds(step: int, rows: torch.Tensor, *, source_layer: Optional[int]) -> None:
        ds_groups: Dict[Tuple[int, ...], Tuple[torch.Tensor, bool, float]] = {}
        if not chart_groups:
            state["ds_groups"] = ds_groups
            state["step"] = int(step)
            state["rows_n"] = int(rows.shape[0])
            return

        pool_mean = cam_dev.read_reduce == "mean" and int(rows.shape[0]) > 1
        row_in = rows.to(dev).float().mean(dim=0, keepdim=True) if pool_mean else rows.to(dev).float()

        if source_layer == crl:
            u_live, _ = cam_dev.encode_chart(row_in)
            u_live = u_live.float()
            encoded_live = True
        elif source_layer is not None and int(source_layer) in cam_dev.A_layers:
            s_hat_np = cam_dev.read_shared_wls(int(source_layer), row_in)
            if cb_full.size > 0:
                cb64_r = cb_full.astype(np.float64)
                s_hat_np = s_hat_np - (s_hat_np @ cb64_r.T) @ cb64_r
            s_hat_t = torch.as_tensor(s_hat_np, dtype=torch.float32, device=dev)
            u_live = u0_t[None, :] + (s_hat_t - s0_chart_t[None, :]) @ J_u0_pinv.T
            encoded_live = True
        else:
            u_live = u0_t[None, :].expand(row_in.shape[0], -1).float()
            encoded_live = False

        for ls_tup, entries in chart_groups.items():
            du_tot = torch.zeros(core_dev.d_latent, dtype=torch.float32, device=dev)
            grp_floor = False
            grp_band = float(plan.band)
            for ax, du_v in entries:
                m = _axis_mult(ax, int(step))
                if abs(m) > 1e-8:
                    du_tot = du_tot + m * du_v
                    grp_floor = grp_floor or (plan.floor if ax.floor is None else bool(ax.floor))
                    grp_band = max(grp_band, float(ax.band))

            if P_chart_t is not None:
                du_tot = du_tot @ P_chart_t

            du_norm = float(du_tot.norm().item())
            if du_norm <= 1e-8:
                continue

            u_hat = du_tot / du_norm
            if fb_regime == FeedbackRegime.CLOSED_LOOP:
                proj_diff = (u_live - u0_t[None, :]) @ u_hat
                u_base = u_live - proj_diff[:, None] * u_hat[None, :]
            else:
                u_base = u_live

            if plan.guard is not None:
                u_base, step_u = plan.guard.clamp_step(core_dev.prior_flow, u_base, du_tot[None, :])
                if P_chart_t is not None:
                    step_u = step_u @ P_chart_t
                fwd = (step_u @ u_hat) > 0.0
                step_u = torch.where(fwd[:, None], step_u, torch.zeros_like(step_u))
                u_target = u_base + step_u
            else:
                u_target = u_base + du_tot[None, :]

            ds = core_dev.immerse(u_target) - core_dev.immerse(u_base)
            if B_prot_t is not None:
                ds = ds - (ds @ B_prot_t.T) @ B_prot_t
            ds_groups[ls_tup] = (ds, grp_floor, grp_band)

        state["ds_groups"] = ds_groups
        state["step"] = int(step)
        state["rows_n"] = int(rows.shape[0])
        state["encoded_step"] = int(step) if (encoded_live or pool_mean) else None

    def reset_step_state(from_step: Optional[int] = None) -> None:
        state["ds_groups"] = {}
        state["step"] = None
        state["rows_n"] = 0
        state["encoded_step"] = None
        state["mask_step"] = None
        state["mask_vec"] = None
        if from_step is not None:
            cutoff = int(from_step)
            for k_s in [s for s in list(history.keys()) if int(s) >= cutoff]:
                del history[k_s]

    def _resolve_spatial_gate(istep: int, il: int, rows: torch.Tensor) -> Optional[torch.Tensor]:
        target_n = int(rows.shape[0])
        if static_mask_t is not None:
            return _match_rows(static_mask_t, target_n).to(rows.device)
        if live_mask_fn is not None:
            if state.get("mask_step") != istep or state.get("mask_vec") is None:
                raw_m = live_mask_fn(istep, il, rows)
                if raw_m is None:
                    return None
                m_t = raw_m.float() if isinstance(raw_m, torch.Tensor) else torch.as_tensor(np.asarray(raw_m, dtype=np.float32), device=dev)
                state["mask_vec"] = m_t.reshape(-1, 1).clamp(0.0, 1.0).to(dev)
                state["mask_step"] = istep
            return _match_rows(state["mask_vec"], target_n).to(rows.device)
        return None

    @torch.no_grad()
    def edit_fn(step: int, layer: int, rows: torch.Tensor) -> torch.Tensor:
        il = int(layer)
        istep = int(step)
        if il == crl and chart_groups:
            _compute_step_ds(istep, rows, source_layer=crl)
        if il == crl and live_mask_fn is not None and bool(getattr(live_mask_fn, "needs_read_layer", False)):
            _ = _resolve_spatial_gate(istep, il, rows)

        if il not in steered_set and il not in corridor_set and il not in guard_res_set:
            _record_read(istep, il, rows)
            return rows

        if chart_groups and (
            state["step"] != istep or (int(state["rows_n"]) != rows.shape[0] and state.get("encoded_step") != istep)
        ):
            if il != crl:
                _compute_step_ds(istep, rows, source_layer=il)

        out = rows
        gate_t = _resolve_spatial_gate(istep, il, rows) if (static_mask_t is not None or live_mask_fn is not None) else None
        ds_groups = state["ds_groups"]
        if state["step"] == istep and (int(state["rows_n"]) == rows.shape[0] or state.get("encoded_step") == istep) and il in c2l:
            for ls_tup, (ds, grp_floor, grp_band) in ds_groups.items():
                if il in ls_tup:
                    ds_use = _match_rows(ds, int(rows.shape[0]))
                    dh_grp = (ds_use.to(dev) @ c2l[il]).to(rows.device)
                    if gate_t is not None:
                        dh_grp = dh_grp * gate_t
                    out = apply_layer_displacement(
                        out,
                        dh_grp,
                        feedback_regime=fb_regime,
                        norm_regime=norm_regime,
                        layer_baseline=layer_bases_t.get(il),
                        floor=bool(grp_floor),
                        band=float(grp_band),
                        pull=float(plan.pull),
                        sink_mult=float(cam_dev.sink_mult),
                    )
        if il in direct_map_t and istep >= int(plan.start):
            p_mult = float(plan_sched(istep)) if plan_sched is not None else 1.0
            if abs(p_mult) > 1e-9:
                dh_dir = (_match_rows(direct_map_t[il], int(rows.shape[0])) * (p_mult * s_mult)).to(rows.device)
                if gate_t is not None:
                    dh_dir = dh_dir * gate_t
                out = apply_layer_displacement(
                    out,
                    dh_dir,
                    feedback_regime=fb_regime,
                    norm_regime=norm_regime,
                    layer_baseline=layer_bases_t.get(il),
                    floor=bool(plan.floor),
                    band=float(plan.band),
                    pull=float(plan.pull),
                    sink_mult=float(cam_dev.sink_mult),
                )
        out = _apply_corridors_and_guard(il, out)
        _record_read(istep, il, out)
        return out

    def summary() -> List[Dict[str, float]]:
        return [dict(history[s]) for s in sorted(history)]

    wrapped = EditWrapper(
        edit_fn,
        history=history,
        summary=summary,
        core=core_dev,
        camera=cam_dev,
        plan=plan,
        active_layers=active_layers,
        ortho_info=ortho_info,
        reset_step_state=reset_step_state,
    )
    if plan.cluster_guard is not None:
        cg = plan.cluster_guard.wrap(wrapped, device=str(dev))
        cg.history = history
        cg.summary = summary
        cg.active_layers = active_layers
        cg.ortho_info = ortho_info
        cg.reset_step_state = reset_step_state
        return cg
    return wrapped


# ---------------------------------------------------------------------------
# 6. ImagePerceiver & Sobel Geometry Correlation (`image_ref_perceiver.pt`)
# ---------------------------------------------------------------------------

CANONICAL_IMAGE_SIZE = 512
PATCH_GRID_SIDE = 16
NUM_PATCHES = PATCH_GRID_SIDE * PATCH_GRID_SIDE


def _coords_2d_single() -> np.ndarray:
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, PATCH_GRID_SIDE), np.linspace(-1.0, 1.0, PATCH_GRID_SIDE), indexing="ij")
    rr2 = yy ** 2 + xx ** 2 - np.mean(yy ** 2 + xx ** 2)
    return np.stack([yy, xx, rr2, yy * xx], axis=-1).reshape(NUM_PATCHES, 4).astype(np.float32)


_COORDS_2D_SINGLE = _coords_2d_single()


def center_crop_512(img: Any) -> Any:
    from PIL import Image

    if isinstance(img, (str, Path)):
        pil = Image.open(img).convert("RGB")
    elif isinstance(img, (bytes, bytearray)):
        pil = Image.open(io.BytesIO(img)).convert("RGB")
    elif isinstance(img, np.ndarray):
        arr = np.asarray(img)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.5 else 1.0), 0.0, 255.0).astype(np.uint8)
        pil = Image.fromarray(arr).convert("RGB")
    elif isinstance(img, Image.Image):
        pil = img.convert("RGB")
    else:
        raise TypeError(f"Unsupported image input type: {type(img).__name__}")
    w, h = pil.size
    if w == CANONICAL_IMAGE_SIZE and h == CANONICAL_IMAGE_SIZE:
        return pil
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return pil.crop((left, top, left + s, top + s)).resize(
        (CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE), Image.Resampling.BICUBIC
    )


def extract_patch_dsp(images: Sequence[Any]) -> Dict[str, np.ndarray]:
    pil_imgs = [center_crop_512(im) for im in images]
    n_img = len(pil_imgs)
    rgb_mean = np.zeros((n_img, NUM_PATCHES, 3), dtype=np.float32)
    luma_chroma = np.zeros((n_img, NUM_PATCHES, 6), dtype=np.float32)
    sobel_tex = np.zeros((n_img, NUM_PATCHES, 8), dtype=np.float32)
    rgb_512 = np.zeros((n_img, 3, CANONICAL_IMAGE_SIZE, CANONICAL_IMAGE_SIZE), dtype=np.float32)
    coords_2d = np.broadcast_to(_COORDS_2D_SINGLE[None, :, :], (n_img, NUM_PATCHES, 4)).copy()

    for i, im in enumerate(pil_imgs):
        arr = np.asarray(im, dtype=np.float32) / 255.0
        rgb_512[i] = arr.transpose(2, 0, 1)
        patches = arr.reshape(16, 32, 16, 32, 3).transpose(0, 2, 1, 3, 4).reshape(NUM_PATCHES, 1024, 3)
        rgb_mean[i] = patches.mean(axis=1)

        r, g, b = patches[..., 0], patches[..., 1], patches[..., 2]
        luma_px = 0.299 * r + 0.587 * g + 0.114 * b
        rg_px = r - g
        yb_px = 0.5 * (r + g) - b
        cmax = patches.max(axis=-1)
        cmin = patches.min(axis=-1)
        sat_px = (cmax - cmin) / np.maximum(cmax, 1e-4)

        luma_m = luma_px.mean(axis=1)
        luma_sd = luma_px.std(axis=1)
        luma_chroma[i] = np.stack(
            [luma_m, luma_sd, rg_px.mean(axis=1), yb_px.mean(axis=1), sat_px.mean(axis=1), np.log(luma_sd + 1e-3)],
            axis=-1,
        )

        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        gray_norm = (gray - gray.mean()) / max(float(gray.std()), 1e-4)
        gx = ndi.sobel(gray_norm, axis=1)
        gy = ndi.sobel(gray_norm, axis=0)
        gmag = np.hypot(gx, gy)
        ang = np.arctan2(gy, gx)
        c2 = np.cos(2.0 * ang) * gmag
        s2 = np.sin(2.0 * ang) * gmag
        lap = np.abs(ndi.laplace(gray_norm))
        gray_coarse = gray_norm.reshape(128, 4, 128, 4).mean(axis=(1, 3))
        gxc = np.repeat(np.repeat(ndi.sobel(gray_coarse, axis=1), 4, axis=0), 4, axis=1)
        gyc = np.repeat(np.repeat(ndi.sobel(gray_coarse, axis=0), 4, axis=0), 4, axis=1)

        stack8 = np.stack([gx, gy, gmag, np.log(gmag + 1e-2), c2, s2, lap, np.hypot(gxc, gyc)], axis=-1)
        sobel_tex[i] = stack8.reshape(16, 32, 16, 32, 8).transpose(0, 2, 1, 3, 4).mean(axis=(2, 3)).reshape(NUM_PATCHES, 8)

    dsp_21 = np.concatenate([rgb_mean, luma_chroma, sobel_tex, coords_2d], axis=-1)
    dsp_grid = dsp_21.reshape(n_img, 16, 16, 21).transpose(0, 3, 1, 2).copy()
    return {
        "rgb_512": rgb_512,
        "rgb_mean": rgb_mean,
        "luma_chroma": luma_chroma,
        "sobel_tex": sobel_tex,
        "coords_2d": coords_2d,
        "dsp_grid": dsp_grid,
    }


def sobel_edge_correlation(img_a: Any, img_b: Any) -> float:
    """Compute 256-patch contrast-normalised Sobel edge correlation `r` (`c perp G(u)` invariance metric)."""
    dsp = extract_patch_dsp([img_a, img_b])
    e0 = dsp["sobel_tex"][0, :, [2, 4, 5, 7]].reshape(-1).astype(np.float64)
    e1 = dsp["sobel_tex"][1, :, [2, 4, 5, 7]].reshape(-1).astype(np.float64)
    if float(e0.std()) < 1e-8 or float(e1.std()) < 1e-8:
        return 0.0
    return float(np.corrcoef(e0, e1)[0, 1])


@dataclass
class ImagePerceptionResult:
    c_norm: np.ndarray
    depth_normals: np.ndarray
    u_patch: np.ndarray
    u_std: np.ndarray
    u_mean: np.ndarray
    s_patch: Optional[np.ndarray]
    s_geom: Optional[np.ndarray]
    dials: Dict[str, float]
    directions: Dict[str, float]
    photometry: Dict[str, float]


class _GlobalContextResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(16, channels)
        self.ctx = nn.Linear(channels, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(16, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        g = self.ctx(x.mean(dim=(2, 3)))[:, :, None, None]
        h = self.gn2(self.conv2(F.silu(h + g)))
        return F.silu(x + h)


class ImagePerceiver(nn.Module):
    """ConvResNet + Sobel/photometric perceiver (`RGB 512x512 -> (c_norm, u_patch)`)."""

    def __init__(
        self,
        d_latent: int = 24,
        content_dim: int = 16,
        dsp_channels: int = 21,
        hidden: int = 192,
        c_mu: Optional[np.ndarray] = None,
        c_sd: Optional[np.ndarray] = None,
    ):
        super().__init__()
        self.d_latent = int(d_latent)
        self.content_dim = int(content_dim)
        self.dsp_channels = int(dsp_channels)
        self.hidden = int(hidden)

        self.register_buffer(
            "c_mu",
            torch.zeros(self.content_dim) if c_mu is None else torch.as_tensor(c_mu, dtype=torch.float32).reshape(self.content_dim),
        )
        self.register_buffer(
            "c_sd",
            torch.ones(self.content_dim) if c_sd is None else torch.as_tensor(c_sd, dtype=torch.float32).reshape(self.content_dim).clamp(min=1e-6),
        )
        self.register_buffer("dsp_mu", torch.zeros(self.dsp_channels))
        self.register_buffer("dsp_sd", torch.ones(self.dsp_channels))

        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, 128),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(128 + self.dsp_channels, self.hidden, kernel_size=1),
            nn.GroupNorm(16, self.hidden),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            _GlobalContextResBlock(self.hidden),
            _GlobalContextResBlock(self.hidden),
            _GlobalContextResBlock(self.hidden),
        )
        self.depth_head = nn.Conv2d(self.hidden, 4, kernel_size=1)
        self.u_head = nn.Conv2d(self.hidden, 2 * self.d_latent, kernel_size=1)
        nn.init.zeros_(self.u_head.bias[self.d_latent :])

    def forward_grids(self, rgb_512: torch.Tensor, dsp_grid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_rgb = rgb_512.float() * 2.0 - 1.0
        v_feat = self.rgb_stem(x_rgb)
        d_norm = (dsp_grid.float() - self.dsp_mu[None, :, None, None]) / self.dsp_sd[None, :, None, None].clamp(min=1e-6)
        h = self.blocks(self.fuse(torch.cat([v_feat, d_norm], dim=1)))
        depth_g = self.depth_head(h)
        mu_g, log_sd_g = self.u_head(h).chunk(2, dim=1)
        sd_g = F.softplus(log_sd_g) + 1e-2
        bsz = rgb_512.shape[0]
        return (
            depth_g.permute(0, 2, 3, 1).reshape(bsz, NUM_PATCHES, 4),
            mu_g.permute(0, 2, 3, 1).reshape(bsz, NUM_PATCHES, self.d_latent),
            sd_g.permute(0, 2, 3, 1).reshape(bsz, NUM_PATCHES, self.d_latent),
        )

    @torch.no_grad()
    def perceive_batch(self, images: Sequence[Any], core: Optional[SharedCore] = None) -> List[ImagePerceptionResult]:
        self.eval()
        dev = next(self.parameters()).device
        dsp = extract_patch_dsp(images)
        rgb_t = torch.as_tensor(dsp["rgb_512"], dtype=torch.float32, device=dev)
        dsp_t = torch.as_tensor(dsp["dsp_grid"], dtype=torch.float32, device=dev)
        depth_p, mu_u, std_u = self.forward_grids(rgb_t, dsp_t)
        depth_np = depth_p.detach().cpu().numpy().astype(np.float32)
        u_np = mu_u.detach().cpu().numpy().astype(np.float32)
        u_sd_np = std_u.detach().cpu().numpy().astype(np.float32)

        c_raw = np.concatenate([depth_np, dsp["sobel_tex"], dsp["coords_2d"]], axis=-1)
        c_norm = ((c_raw - self.c_mu.detach().cpu().numpy()) / self.c_sd.detach().cpu().numpy()).astype(np.float32)

        s_full_all: Optional[np.ndarray] = None
        s_geom_all: Optional[np.ndarray] = None
        core_dev: Optional[SharedCore] = None
        if core is not None:
            core_dev = core.to(dev)
            core_dev.eval()
            u_flat = torch.as_tensor(u_np.reshape(-1, self.d_latent), dtype=torch.float32, device=dev)
            if isinstance(core_dev, FactorisedCore):
                c_flat = torch.as_tensor(c_norm.reshape(-1, self.content_dim), dtype=torch.float32, device=dev)
                s_full_all = core_dev.shared_state(c_flat, u_flat, normalized=True).detach().cpu().numpy().reshape(len(images), NUM_PATCHES, core_dev.k_ambient)
                s_geom_all = core_dev.shared_state(c_flat, torch.zeros_like(u_flat), normalized=True).detach().cpu().numpy().reshape(len(images), NUM_PATCHES, core_dev.k_ambient)
            else:
                s_full_all = core_dev.immerse(u_flat).detach().cpu().numpy().reshape(len(images), NUM_PATCHES, core_dev.k_ambient)
                s_geom_all = np.zeros_like(s_full_all)

        u0_base = (
            core_dev.dials.global_mean.astype(np.float64)
            if (core_dev is not None and core_dev.dials is not None)
            else np.zeros(self.d_latent, dtype=np.float64)
        )
        out: List[ImagePerceptionResult] = []
        for i in range(len(images)):
            u_bar = u_np[i].mean(axis=0)
            dial_reads: Dict[str, float] = {}
            dir_reads: Dict[str, float] = {}
            if core_dev is not None:
                if core_dev.dials is not None:
                    dial_reads = {k: round(float(v), 4) for k, v in core_dev.dials.read(u_bar.astype(np.float64), baseline=u0_base).items()}
                du_obs = u_bar.astype(np.float64) - u0_base
                for dname, cd in core_dev.directions.items():
                    if cd.readout_w is not None:
                        val = float(np.dot(du_obs, cd.readout_w))
                    else:
                        du_ref = np.asarray(cd.delta_u, dtype=np.float64)
                        val = float(np.dot(du_obs, du_ref) / max(float(np.dot(du_ref, du_ref)), 1e-12))
                    dir_reads[dname] = round(val, 4)

            lc_i = dsp["luma_chroma"][i]
            photometry = {
                "luma": round(float(lc_i[:, 0].mean()), 4),
                "contrast": round(float(lc_i[:, 1].mean()), 4),
                "warmth": round(float(lc_i[:, 3].mean()), 4),
                "tint": round(float(lc_i[:, 2].mean()), 4),
                "saturation": round(float(lc_i[:, 4].mean()), 4),
                "edge_energy": round(float(dsp["sobel_tex"][i, :, 2].mean()), 4),
            }
            out.append(
                ImagePerceptionResult(
                    c_norm=c_norm[i],
                    depth_normals=depth_np[i],
                    u_patch=u_np[i],
                    u_std=u_sd_np[i],
                    u_mean=u_bar,
                    s_patch=None if s_full_all is None else s_full_all[i],
                    s_geom=None if s_geom_all is None else s_geom_all[i],
                    dials=dial_reads,
                    directions=dir_reads,
                    photometry=photometry,
                )
            )
        return out

    def perceive(self, image: Any, core: Optional[SharedCore] = None) -> ImagePerceptionResult:
        return self.perceive_batch([image], core=core)[0]

    @classmethod
    def load(cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> "ImagePerceiver":
        p = Path(path)
        try:
            blob = torch.load(p, map_location="cpu", weights_only=True)
        except Exception:
            blob = torch.load(p, map_location="cpu", weights_only=False)
        net = cls(**blob["cfg"])
        net.load_state_dict(blob["state_dict"])
        net.to(device).eval()
        return net


DEFAULT_IMAGE_SUBJECTS: Tuple[str, ...] = (
    "a red fox sitting in a forest clearing",
    "an old stone bridge over a river",
    "a wooden cabin beside a calm mountain lake with pine trees",
    "a street in a small European town",
    "a bowl of fruit on a wooden table",
    "a lighthouse on a rocky coast",
    "a sailing boat on the sea",
    "a steam train crossing a valley",
)

_NEUTRAL_TEACH_CACHE: Dict[Tuple[Any, ...], Dict[int, List[np.ndarray]]] = {}


@torch.no_grad()
def teach_image_direction(
    core: SharedCore,
    views: ModelLayerViews,
    adapter: Any,
    pipe: Any,
    name: str,
    target: str,
    *,
    neutral: str = "",
    label: Optional[str] = None,
    subjects: Optional[Sequence[str]] = None,
    steps: int = 12,
    patches_per_step: int = 32,
    guard: Optional[FlowManifoldGuard] = None,
    perceiver: Optional[ImagePerceiver] = None,
    device: Union[str, torch.device] = "cuda",
    seed_base: int = 100,
) -> ChartDirection:
    """Self-teach a new `ChartDirection` from a natural-language style `target` description in ~1-2s on GPU.

    Runs paired conditional CFG trajectories `(subject + neutral)` vs. `(subject + target)` from identical
    per-subject noise seeds across `subjects`, extracts exact multi-layer `LayerStats` across all layers in
    `views.A_layers`, and registers the new direction onto `(core, views)` via `views.register_layer_contrast`
    (preserving all existing directions, dials, and 3D/edge content subspaces).
    """
    from .calibrate import fit_states
    from .torch_hooks import find_transformer_layers

    tgt_clean = str(target).strip()
    neu_clean = str(neutral).strip()
    if not tgt_clean:
        raise ValueError("`target` style description must be non-empty.")

    subjs = tuple(str(s).strip() for s in (subjects or DEFAULT_IMAGE_SUBJECTS) if str(s).strip())
    if len(subjs) < 2:
        raise ValueError("Provide at least 2 subject prompts.")

    backbone = getattr(pipe, "unet", None) if hasattr(pipe, "unet") else getattr(pipe, "transformer", pipe)
    blocks = find_transformer_layers(backbone)
    ch_first = hasattr(pipe, "unet") and not hasattr(pipe, "transformer")
    is_lumina = type(pipe).__name__.startswith("Lumina")
    b_idx = int(getattr(adapter, "batch_idx", 0 if is_lumina else 1))
    guidance = 4.0 if is_lumina else (6.5 if ch_first else 4.5)
    exec_dev = getattr(pipe, "_execution_device", None) or getattr(pipe, "device", device)

    cap_layers = sorted(int(l) for l in views.A_layers.keys() if 0 <= int(l) < len(blocks))
    sel_cache: Dict[int, np.ndarray] = {}

    def _sel_idx(n_tok: int) -> np.ndarray:
        if n_tok not in sel_cache:
            rng = np.random.default_rng(int(n_tok))
            sel_cache[n_tok] = np.sort(rng.choice(n_tok, size=min(int(patches_per_step), n_tok), replace=False))
        return sel_cache[n_tok]

    def _capture_pass(suffix: str, want_pil: bool) -> Tuple[Dict[int, List[np.ndarray]], List[Any]]:
        per_subj: Dict[int, List[np.ndarray]] = {l: [] for l in cap_layers}
        pils: List[Any] = []
        bs = min(8 if not is_lumina else 4, len(subjs))
        extra_kw = {"clean_caption": False} if is_lumina else {}

        for s0 in range(0, len(subjs), bs):
            s1 = min(s0 + bs, len(subjs))
            B = s1 - s0
            prompts = [f"{subjs[i]}, {suffix}" if suffix else subjs[i] for i in range(s0, s1)]
            gens = [torch.Generator(device=exec_dev).manual_seed(int(seed_base) + i) for i in range(s0, s1)]
            step_buf: Dict[int, List[np.ndarray]] = {l: [] for l in cap_layers}

            def _make_hk(l_idx: int):
                def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                    h = out[0] if isinstance(out, tuple) else out
                    tot_b = h.shape[0]
                    hc = h[tot_b // 2 : tot_b // 2 + B] if b_idx == 1 else h[:B]
                    if hc.dim() == 4 and ch_first:
                        bsz, c_d, h_sp, w_sp = hc.shape
                        flat = hc.detach().float().permute(0, 2, 3, 1).reshape(bsz, h_sp * w_sp, c_d)
                    elif hc.dim() == 4:
                        bsz, h_sp, w_sp, c_d = hc.shape
                        flat = hc.detach().float().reshape(bsz, h_sp * w_sp, c_d)
                    else:
                        flat = hc.detach().float()
                        if is_lumina and flat.shape[1] > 1024:
                            flat = flat[:, -1024:, :]
                    idx_p = _sel_idx(int(flat.shape[1]))
                    step_buf[l_idx].append(flat[:, idx_p, :].cpu().numpy())

                return _hk

            handles = [blocks[l].register_forward_hook(_make_hk(l)) for l in cap_layers]
            try:
                res = pipe(
                    prompts,
                    num_inference_steps=int(steps),
                    guidance_scale=float(guidance),
                    height=512,
                    width=512,
                    generator=gens,
                    output_type="pil" if want_pil else "latent",
                    **extra_kw,
                )
            finally:
                for h in handles:
                    h.remove()

            if want_pil and hasattr(res, "images"):
                pils.extend(list(res.images))
            for l in cap_layers:
                arr_tp = np.stack(step_buf[l], axis=1)  # (B, T, P, D)
                for b_i in range(B):
                    per_subj[l].append(arr_tp[b_i].reshape(-1, arr_tp.shape[-1]))
        return per_subj, pils

    cache_key = (id(pipe), neu_clean, subjs, int(steps), int(patches_per_step), int(seed_base), perceiver is not None)
    if cache_key in _NEUTRAL_TEACH_CACHE:
        n0, pils0 = _NEUTRAL_TEACH_CACHE[cache_key]
    else:
        n0, pils0 = _capture_pass(neu_clean, want_pil=(perceiver is not None))
        if len(_NEUTRAL_TEACH_CACHE) >= 4:
            _NEUTRAL_TEACH_CACHE.clear()
        _NEUTRAL_TEACH_CACHE[cache_key] = (n0, pils0)

    n1, pils1 = _capture_pass(tgt_clean, want_pil=(perceiver is not None))
    if views.sink_basis:
        n0_use = {
            l: [views.scrub_layer_rows(l, a) for a in seq] if l in views.sink_basis else seq
            for l, seq in n0.items()
        }
        n1_use = {
            l: [views.scrub_layer_rows(l, a) for a in seq] if l in views.sink_basis else seq
            for l, seq in n1.items()
        }
    else:
        n0_use, n1_use = n0, n1
    l_stats = fit_states(n0_use, n1_use, layers=cap_layers, settle=0, k_ot=1)

    dial_du = None
    if perceiver is not None and pils0 and pils1:
        u0_p = np.mean([perceiver.perceive(im, core=core).u_mean for im in pils0], axis=0)
        u1_p = np.mean([perceiver.perceive(im, core=core).u_mean for im in pils1], axis=0)
        dial_du = (u1_p - u0_p).astype(np.float32)

    return views.register_layer_contrast(
        core,
        name=name,
        layer_stats=l_stats,
        label=label or f"{name}: {tgt_clean[:60]}",
        category="custom",
        guard=guard,
        dial_delta_u=dial_du,
        pairs=len(subjs),
    )
