"""Standalone stdlib + NumPy forward runtime (`ForwardRuntime`) for `.npz` bundles."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np


def _validate_nan_policy(nan_policy: str) -> str:
    if nan_policy not in ("raise", "marginalize"):
        raise ValueError(f"`nan_policy` must be 'raise' or 'marginalize', got {nan_policy!r}.")
    return nan_policy

def _pinv(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v) & (v > 0.0)
    return np.where(ok, 1.0 / np.where(ok, v, 1.0), 0.0)

def _sym_inv(m: np.ndarray) -> np.ndarray:
    c = np.linalg.inv(m)
    return 0.5 * (c + np.swapaxes(c, -2, -1))

def _quad(y: np.ndarray, mk: np.ndarray, s: np.ndarray, a: np.ndarray, pinv: np.ndarray) -> np.ndarray:
    r = np.where(mk, y - s @ a.T, 0.0)
    return np.sum((r * r) * pinv[None, :], axis=1)

def _prior_w(w_map: dict[int, np.ndarray], n: int) -> np.ndarray:
    w_st, out = np.column_stack(list(w_map.values())), np.ones(n, dtype=np.float64)
    ge2 = np.sum(np.isfinite(w_st), axis=1) >= 2
    if np.any(ge2):
        out[ge2] = np.clip(np.nanmedian(w_st[ge2], axis=1), 1e-6, 1.0)
    return out

def _check_df(df: object) -> float:
    if isinstance(df, bool) or not isinstance(df, (int, float, np.number)) or float(df) <= 0.0 or not math.isfinite(float(df)):
        raise ValueError(f"`student_t_df` must be finite and > 0, got {df!r}.")
    return float(df)

def _ood_combine(q_lat: np.ndarray, q_obs: np.ndarray, d_obs: np.ndarray, k: int, nu0: float = 4.0) -> np.ndarray:
    s_lat = np.sqrt(np.maximum(0.0, (nu0 + q_lat) / (nu0 + max(1.0, float(k)))))
    s_obs = np.where(d_obs > 0.0, np.sqrt(np.maximum(0.0, (nu0 + q_obs) / (nu0 + np.maximum(1.0, d_obs)))), 1.0)
    return np.maximum(s_lat, s_obs)

def _encode_view(raw: Any, name: str, unit_specs: list[dict[str, object]], *, allow_nan: bool = False, exposure: str = "none", ref_mean: float = 1.0) -> np.ndarray:
    if hasattr(raw, "data") and hasattr(raw, "units") and not isinstance(raw, np.ndarray):
        u_seq = (raw.units,) * len(unit_specs) if (isinstance(raw.units, str) or hasattr(raw.units, "unit")) else raw.units
        if not isinstance(u_seq, Sequence) or isinstance(u_seq, (str, bytes, bytearray)) or len(u_seq) != len(unit_specs):
            raise ValueError(f"Unit mismatch for observer {name!r} at inference.")
        for u, sp in zip(u_seq, unit_specs):
            if not (isinstance(u, str) or hasattr(u, "unit")):
                raise ValueError(f"Invalid unit entry on observer {name!r}: {u!r}.")
            is_per, is_log = hasattr(u, "period"), u.__class__.__name__ == "Log1p"
            lbl, exp_t = (str(u.unit) if hasattr(u, "unit") else str(u)).strip(), ("per" if is_per else ("log1p" if is_log else "lin"))
            if exp_t != sp["t"] or not lbl or lbl != str(sp["u"]).strip() or (is_per and not math.isclose(float(u.period), float(sp["p"]), rel_tol=1e-12, abs_tol=1e-12)):  # type: ignore[arg-type]
                raise ValueError(f"Unit mismatch for observer {name!r} at inference.")
        raw = raw.data
    raw = raw.toarray() if hasattr(raw, "toarray") else raw
    arr = np.asarray(raw.detach().cpu().numpy() if (hasattr(raw, "detach") and hasattr(raw, "cpu")) else raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != len(unit_specs):
        raise ValueError(f"Observer {name!r} expected 2D array with {len(unit_specs)} cols, got {arr.shape}.")
    if np.isinf(arr).any() or (not allow_nan and np.isnan(arr).any()):
        raise ValueError(f"Observer {name!r} contains {'+/-inf' if np.isinf(arr).any() else 'NaN values (pass nan_policy=marginalize)'}.")
    inv_e: Optional[np.ndarray] = None
    if exposure in ("row_sum", "cp10k"):
        rs = np.maximum(np.nansum(arr, axis=1), 0.0)
        inv_e = (10000.0 / np.maximum(rs, 1.0)) if exposure == "cp10k" else (1.0 / np.maximum(rs / (ref_mean if ref_mean > 0.0 else max(float(np.mean(rs)), 1e-8)), 1e-3))
    has_per, has_log = any(sp["t"] == "per" for sp in unit_specs), any(sp["t"] == "log1p" for sp in unit_specs)
    if not has_per and not has_log:
        return (arr * inv_e[:, None]) if inv_e is not None else arr
    if not has_per and all(sp["t"] == "log1p" for sp in unit_specs):
        if float(np.nanmin(arr)) < -1e-9:
            raise ValueError(f"`Log1p` observer {name!r} requires non-negative values (>= 0).")
        eff = (arr * inv_e[:, None]) if inv_e is not None else arr
        return np.where(np.isnan(eff), eff, np.log1p(np.maximum(0.0, eff)))
    cols = []
    with np.errstate(invalid="ignore"):
        for j, spec in enumerate(unit_specs):
            if spec["t"] == "per":
                ang = (2.0 * math.pi / float(spec["p"])) * arr[:, j]  # type: ignore[arg-type]
                cols.extend((np.cos(ang)[:, None], np.sin(ang)[:, None]))
            elif spec["t"] == "log1p":
                if float(np.nanmin(arr[:, j])) < -1e-9:
                    raise ValueError(f"`Log1p` channel {j} on {name!r} requires non-negative values (>= 0).")
                eff_c = (arr[:, j] * inv_e) if inv_e is not None else arr[:, j]
                cols.append(np.where(np.isnan(eff_c), eff_c, np.log1p(np.maximum(0.0, eff_c)))[:, None])
            else:
                cols.append(((arr[:, j] * inv_e) if inv_e is not None else arr[:, j])[:, None])
    return np.hstack(cols)


def _decode_view(mat: np.ndarray, unit_specs: list[dict[str, object]]) -> np.ndarray:
    has_per, has_log = any(sp["t"] == "per" for sp in unit_specs), any(sp["t"] == "log1p" for sp in unit_specs)
    if not has_per and not has_log:
        return mat
    if not has_per and all(sp["t"] == "log1p" for sp in unit_specs):
        return np.expm1(np.clip(mat, 0.0, 40.0))
    out, col = np.empty((mat.shape[0], len(unit_specs)), dtype=np.float64), 0
    for j, spec in enumerate(unit_specs):
        if spec["t"] == "per":
            out[:, j], col = np.arctan2(mat[:, col + 1], mat[:, col]) * (float(spec["p"]) / (2.0 * math.pi)), col + 2  # type: ignore[arg-type]
        elif spec["t"] == "log1p":
            out[:, j], col = np.expm1(np.clip(mat[:, col], 0.0, 40.0)), col + 1
        else:
            out[:, j], col = mat[:, col], col + 1
    return out


def _collapse_std(mean_int: np.ndarray, std_int: np.ndarray, unit_specs: list[dict[str, object]]) -> np.ndarray:
    has_per, has_log = any(sp["t"] == "per" for sp in unit_specs), any(sp["t"] == "log1p" for sp in unit_specs)
    if not has_per and not has_log:
        return std_int
    if not has_per and all(sp["t"] == "log1p" for sp in unit_specs):
        return (np.expm1(np.clip(mean_int, 0.0, 40.0)) + 1.0) * std_int
    out, col = np.empty((mean_int.shape[0], len(unit_specs)), dtype=np.float64), 0
    for j, spec in enumerate(unit_specs):
        if spec["t"] == "per":
            r = np.maximum(np.hypot(mean_int[:, col], mean_int[:, col + 1]), 1e-6)
            out[:, j], col = (float(spec["p"]) / (2.0 * math.pi)) * np.sqrt(0.5 * (std_int[:, col] ** 2 + std_int[:, col + 1] ** 2)) / r, col + 2  # type: ignore[arg-type]
        elif spec["t"] == "log1p":
            out[:, j], col = (np.expm1(np.clip(mean_int[:, col], 0.0, 40.0)) + 1.0) * std_int[:, col], col + 1
        else:
            out[:, j], col = std_int[:, col], col + 1
    return out


class _Groups:
    def __init__(self, groups: Sequence[object], n_rows: int) -> None:
        gs = groups.detach().cpu().numpy() if (hasattr(groups, "detach") and hasattr(groups, "cpu")) else groups  # type: ignore[assignment]
        if (isinstance(gs, np.ndarray) and gs.ndim != 1) or len(gs) != n_rows:
            raise ValueError(f"Invalid 1D `groups` for {n_rows} rows.")
        seen: dict[object, int] = {}
        self.codes = np.array([seen.setdefault(g.item() if (isinstance(g, np.generic) or (hasattr(g, "detach") and hasattr(g, "item"))) else g, len(seen)) for g in gs], dtype=np.int64)
        self.n_groups, self.n_rows = len(seen), n_rows
        self.counts = np.bincount(self.codes, minlength=self.n_groups).astype(np.float64)

    def sums(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_groups, x.shape[1]), dtype=np.float64)
        np.add.at(out, self.codes, x)
        return out

    def center(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gm = self.sums(x) / self.counts[:, None]
        return x - gm[self.codes], gm


def _solve_poe_chunks(prior_prec: np.ndarray, obs_y: dict[int, np.ndarray], masks: dict[int, np.ndarray], was: dict[int, np.ndarray], aa_f: dict[int, np.ndarray], n_rows: int, k: int, w_map: Optional[dict[int, np.ndarray]] = None, w_prior: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    chunk = max(256, min(n_rows, 2_097_152 // max(1, k * k)))
    mean_out, cov_n = np.empty((n_rows, k), dtype=np.float64), np.empty((n_rows, k, k), dtype=np.float64)
    for s0 in range(0, n_rows, chunk):
        e0, b_l = min(n_rows, s0 + chunk), min(n_rows, s0 + chunk) - s0
        p_b = np.broadcast_to(prior_prec[None], (b_l, k, k)).copy() if w_prior is None else w_prior[s0:e0, None, None] * prior_prec[None]
        rhs_b = np.zeros((b_l, k), dtype=np.float64)
        for i, y in obs_y.items():
            mf = masks[i][s0:e0].astype(np.float64)
            if w_map is not None:
                wb = np.where(np.isfinite(w_map[i][s0:e0]), w_map[i][s0:e0], 0.0)
                p_b += ((mf * wb[:, None]) @ aa_f[i]).reshape(b_l, k, k)
                rhs_b += wb[:, None] * (y[s0:e0] @ was[i])
            else:
                p_b += (mf @ aa_f[i]).reshape(b_l, k, k)
                rhs_b += y[s0:e0] @ was[i]
        cov_b = _sym_inv(p_b)
        cov_n[s0:e0], mean_out[s0:e0] = cov_b, np.einsum("bij,bj->bi", cov_b, rhs_b)
    return mean_out, cov_n


def _init_t_cands(prior_prec: np.ndarray, obs_y: dict[int, np.ndarray], masks: dict[int, np.ndarray], A: list[np.ndarray], pinv: dict[int, np.ndarray], was: dict[int, np.ndarray], aa_f: dict[int, np.ndarray], d_act: dict[int, np.ndarray], nu: float, any_nan: bool) -> np.ndarray:
    n_rows, k = next(iter(obs_y.values())).shape[0], prior_prec.shape[0]
    cands = [_solve_poe_chunks(prior_prec, obs_y, masks, was, aa_f, n_rows, k)[0]]
    if len(obs_y) >= 2:
        cands.extend(_solve_poe_chunks(prior_prec, {i: obs_y[i]}, {i: masks[i]}, was, aa_f, n_rows, k)[0] for i in obs_y)
    lps = [-0.5 * np.einsum("ni,ij,nj->n", c, prior_prec, c) - sum(np.where((d_act[i] > 0.0) if any_nan else True, 0.5 * (nu + d_act[i]) * np.log1p(_quad(obs_y[i], masks[i], c, A[i], pinv[i]) / nu), 0.0) for i in obs_y) for c in cands]
    return np.stack(cands, axis=0)[np.argmax(np.column_stack(lps), axis=1), np.arange(n_rows)]


def _update_t_weights(obs_y: dict[int, np.ndarray], masks: dict[int, np.ndarray], s_mean: np.ndarray, cov_n: np.ndarray, A: list[np.ndarray], pinv: dict[int, np.ndarray], aa_f: dict[int, np.ndarray], d_act: dict[int, np.ndarray], nu: float, any_nan: bool) -> dict[int, np.ndarray]:
    n_rows, k = s_mean.shape
    chunk = max(256, min(n_rows, 2_097_152 // max(1, k * k)))
    w_out = {i: np.empty(n_rows, dtype=np.float64) for i in obs_y}
    for s0 in range(0, n_rows, chunk):
        e0 = min(n_rows, s0 + chunk)
        cf = cov_n[s0:e0].reshape(e0 - s0, k * k)
        for i, y in obs_y.items():
            mk_b, d_b = masks[i][s0:e0], d_act[i][s0:e0]
            q, tr_c = _quad(y[s0:e0], mk_b, s_mean[s0:e0], A[i], pinv[i]), np.sum((cf @ aa_f[i].T) * mk_b.astype(np.float64), axis=1)
            w_out[i][s0:e0] = np.where((d_b > 0.0) if any_nan else True, (nu + d_b) / np.maximum(1e-12, nu + q + tr_c), np.nan)
    return w_out


def _infer_single(obs: dict[int, np.ndarray], A: list[np.ndarray], psi: list[np.ndarray], prior_cov: np.ndarray, df: Optional[float]) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, Optional[dict[int, np.ndarray]]]:
    n_rows, k = next(iter(obs.values())).shape[0], prior_cov.shape[0]
    prior_prec = np.linalg.inv(prior_cov)
    pinv = {i: _pinv(psi[i]) for i in obs}
    was = {i: A[i] * pinv[i][:, None] for i in obs}
    any_nan = any(not bool(np.isfinite(y).all()) for y in obs.values())
    if df is None and not any_nan:
        cov = np.linalg.inv(prior_prec + sum((A[i].T @ was[i] for i in obs), np.zeros((k, k))))
        mean = sum((obs[i] @ was[i] for i in obs), np.zeros((n_rows, k))) @ cov
        return mean, cov, None, np.broadcast_to(np.sqrt(np.maximum(1e-12, np.diag(cov)))[None, :], (n_rows, k)).copy(), None
    masks = {i: np.isfinite(y) for i, y in obs.items()}
    obs_z = {i: np.where(masks[i], y, 0.0) for i, y in obs.items()}
    aa_f = {i: (A[i][:, :, None] * was[i][:, None, :]).reshape(A[i].shape[0], k * k) for i in obs}
    if df is None:
        mean_out, cov_n = _solve_poe_chunks(prior_prec, obs_z, masks, was, aa_f, n_rows, k)
        return mean_out, np.mean(cov_n, axis=0), cov_n, np.sqrt(np.maximum(1e-12, np.diagonal(cov_n, axis1=1, axis2=2))), None
    nu = _check_df(df)
    d_act = {i: masks[i].astype(np.float64) @ (pinv[i] > 0.0).astype(np.float64) for i in obs}
    mean_out = _init_t_cands(prior_prec, obs_z, masks, A, pinv, was, aa_f, d_act, nu, any_nan)
    w_b = {i: np.where((d_act[i] > 0.0) if any_nan else True, (nu + d_act[i]) / np.maximum(1e-12, nu + _quad(obs_z[i], masks[i], mean_out, A[i], pinv[i])), np.nan) for i in obs}
    cov_n = np.zeros((n_rows, k, k))
    for _ in range(8):
        mean_out, cov_n = _solve_poe_chunks(prior_prec, obs_z, masks, was, aa_f, n_rows, k, w_b, _prior_w(w_b, n_rows))
        w_b = _update_t_weights(obs_z, masks, mean_out, cov_n, A, pinv, aa_f, d_act, nu, any_nan)
    return mean_out, np.mean(cov_n, axis=0), cov_n, np.sqrt(np.maximum(1e-12, np.diagonal(cov_n, axis1=1, axis2=2))), {i: np.where(np.isfinite(w), w, 1.0) for i, w in w_b.items()}


def _group_poe(g: _Groups, wg_all: np.ndarray, A: list[np.ndarray], psi_b: list[np.ndarray], psi_w: list[np.ndarray], u_dict: dict[int, np.ndarray], masks: dict[int, np.ndarray], w_map: Optional[dict[int, np.ndarray]], any_nan: bool) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    prec_bg, rhs_bg, vg_st = wg_all.copy(), np.zeros((g.n_groups, wg_all.shape[1])), {}
    for i, mk in masks.items():
        eff_w = mk.astype(np.float64) if w_map is None else (np.where(np.isfinite(w_map[i]), w_map[i], 0.0)[:, None] * mk.astype(np.float64))
        w_gs = g.sums(eff_w)
        has_c = (w_gs > (0.0 if w_map is None else 1e-12)) if any_nan else np.ones_like(w_gs, dtype=bool)
        denom = np.maximum(1.0 if w_map is None else 1e-12, w_gs)
        ubar = g.sums(eff_w * u_dict[i]) / denom
        vg_inv = np.where(has_c, _pinv(np.where(has_c, psi_b[i][None, :] + psi_w[i][None, :] / denom, np.inf)), 0.0)
        vg_st[i] = (ubar, vg_inv, has_c)
        prec_bg += (A[i].T[None, :, :] * vg_inv[:, None, :]) @ A[i][None, :, :]
        rhs_bg += (np.where(has_c, ubar, 0.0) * vg_inv) @ A[i]
    cs_g = np.linalg.inv(prec_bg)
    sb_hat = np.einsum("gij,gj->gi", cs_g, rhs_bg)
    b_hats = {i: np.where(hc & np.isfinite(psi_b[i])[None, :], np.where(np.isfinite(psi_b[i])[None, :], psi_b[i][None, :], 0.0) * vgi, 0.0) * (ub - sb_hat @ A[i].T) for i, (ub, vgi, hc) in vg_st.items()}
    return cs_g, sb_hat, b_hats


def _infer_two_level(obs: dict[int, np.ndarray], g: _Groups, A: list[np.ndarray], psi_w: list[np.ndarray], psi_b: list[np.ndarray], sigma_b: np.ndarray, df: Optional[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, Optional[dict[int, np.ndarray]]]:
    k, n_rows, eye_k, inv_ng = sigma_b.shape[0], g.n_rows, np.eye(sigma_b.shape[0]), 1.0 / g.counts
    wg_all = np.linalg.inv(sigma_b[None, :, :] + eye_k[None, :, :] * inv_ng[:, None, None])
    pinv_w = {i: _pinv(psi_w[i]) for i in obs}
    was_w = {i: A[i] * pinv_w[i][:, None] for i in obs}
    any_nan = any(not bool(np.isfinite(y).all()) for y in obs.values())
    masks = {i: np.isfinite(y) for i, y in obs.items()}
    obs_z = {i: np.where(masks[i], y, 0.0) for i, y in obs.items()}
    aa_fw = {i: (A[i][:, :, None] * was_w[i][:, None, :]).reshape(A[i].shape[0], k * k) for i in obs}
    frac_all, mult_mask = ((g.counts - 1.0) * inv_ng)[g.codes], (g.counts > 1.0)[g.codes][:, None]
    dys_0 = {i: np.where(mk, obs_z[i] - (g.sums(obs_z[i]) / np.maximum(1.0, g.sums(mk.astype(np.float64))))[g.codes], 0.0) for i, mk in masks.items()}
    if df is None:
        cs_g, sb_hat, _ = _group_poe(g, wg_all, A, psi_b, psi_w, obs_z, masks, None, any_nan)
        if not any_nan:
            cov_w = np.linalg.inv(eye_k + sum((A[i].T @ was_w[i] for i in obs), np.zeros((k, k))))
            mean = sb_hat[g.codes] + sum((dys_0[i] @ was_w[i] for i in obs), np.zeros((n_rows, k))) @ cov_w
            cov_pg = cs_g + ((g.counts - 1.0) * inv_ng)[:, None, None] * cov_w[None, :, :]
            return mean, np.sum(cov_pg * g.counts[:, None, None], axis=0) / float(n_rows), np.sqrt(np.maximum(1e-12, np.diagonal(cov_pg, axis1=1, axis2=2)))[g.codes], None
        ds_raw, cov_w_n = _solve_poe_chunks(eye_k, dys_0, masks, was_w, aa_fw, n_rows, k)
        mean, cov_tot = sb_hat[g.codes] + np.where(mult_mask, g.center(ds_raw)[0], 0.0), cs_g[g.codes] + frac_all[:, None, None] * cov_w_n
        return mean, cov_tot, np.sqrt(np.maximum(1e-12, np.diagonal(cov_tot, axis1=1, axis2=2))), None
    nu, d_act = _check_df(df), {i: masks[i].astype(np.float64) @ (pinv_w[i] > 0.0).astype(np.float64) for i in obs}
    ds_hat = _init_t_cands(eye_k, dys_0, masks, A, pinv_w, was_w, aa_fw, d_act, nu, False) if not any_nan else np.where(mult_mask, g.center(_solve_poe_chunks(eye_k, dys_0, masks, was_w, aa_fw, n_rows, k)[0])[0], 0.0)
    w_raw = {i: np.where((d_act[i] > 0.0) if any_nan else True, (nu + d_act[i]) / np.maximum(1e-12, nu + _quad(dys_0[i], masks[i], ds_hat, A[i], pinv_w[i])), np.nan) for i in obs}
    cs_g, sb_hat, cov_w_n = np.zeros((g.n_groups, k, k)), np.zeros((g.n_groups, k)), np.zeros((n_rows, k, k))
    for _ in range(8):
        cs_g, sb_hat, b_hats = _group_poe(g, wg_all, A, psi_b, psi_w, {i: np.where(masks[i], obs_z[i] - ds_hat @ A[i].T, 0.0) for i in obs}, masks, w_raw, any_nan)
        ds_raw, cov_w_n = _solve_poe_chunks(eye_k, {i: np.where(masks[i], obs_z[i] - b_hats[i][g.codes] - sb_hat[g.codes] @ A[i].T, 0.0) for i in obs}, masks, was_w, aa_fw, n_rows, k, w_raw, _prior_w(w_raw, n_rows))
        ds_hat = np.where(mult_mask, g.center(ds_raw)[0], 0.0)
        w_raw = _update_t_weights({i: obs_z[i] - b_hats[i][g.codes] for i in obs}, masks, sb_hat[g.codes] + ds_hat, cs_g[g.codes] + frac_all[:, None, None] * cov_w_n, A, pinv_w, aa_fw, d_act, nu, any_nan)
    mean, cov_tot = sb_hat[g.codes] + ds_hat, cs_g[g.codes] + frac_all[:, None, None] * cov_w_n
    return mean, cov_tot, np.sqrt(np.maximum(1e-12, np.diagonal(cov_tot, axis1=1, axis2=2))), {i: np.where(np.isfinite(w), w, 1.0) for i, w in w_raw.items()}


class ForwardRuntime:
    """Standalone forward-only inference runtime for `.save_npz()` Multi-Observer archives."""

    def __init__(self, meta: dict[str, object], npz: Mapping[str, np.ndarray]) -> None:
        self.model_type = str(meta["model_type"])
        if self.model_type in ("MultiObserverCalculus", "MultiWitnessCalculus"):
            cmeta, prefix = meta, ""
        elif self.model_type in ("SupervisedMultiObserver", "SupervisedMultiWitness", "ClassificationMultiObserver", "ClassificationMultiWitness"):
            cmeta, prefix = meta["calc"], "calc_"  # type: ignore[assignment]
        else:
            raise ValueError(f"Unsupported model_type {self.model_type!r}.")
        raw_names = cmeta.get("observer_names_") or cmeta.get("witness_names_")
        if not raw_names:
            raise ValueError("Archive metadata missing `observer_names_` / `witness_names_`.")
        self._observer_names: tuple[str, ...] = tuple(str(x) for x in raw_names)  # type: ignore[union-attr]
        self._name_to_idx = {n: i for i, n in enumerate(self._observer_names)}
        self.k_, raw_df = int(cmeta["k_"]), cmeta.get("student_t_df")  # type: ignore[arg-type]
        self.student_t_df: Optional[float] = _check_df(raw_df) if raw_df is not None else None
        self.nan_policy = _validate_nan_policy(str(cmeta.get("nan_policy", "raise")))
        self.units: dict[str, list[dict[str, object]]] = dict(cmeta["units_"])  # type: ignore[arg-type]
        ep_raw, er_raw = cmeta.get("exposure_policies_", {}), cmeta.get("exposure_refs_", {})
        self.exposure_policies = {n: str(ep_raw.get(n, "none")) for n in self._observer_names}  # type: ignore[union-attr]
        self.exposure_refs = {n: float(er_raw.get(n, 1.0)) for n in self._observer_names}  # type: ignore[union-attr]
        self.has_hier, n_obs = bool(cmeta.get("has_hier", False)), len(self._observer_names)
        self.means = [np.asarray(npz[f"{prefix}mean_{i}"], dtype=np.float64) for i in range(n_obs)]
        self.A = [np.asarray(npz[f"{prefix}A_{i}"], dtype=np.float64) for i in range(n_obs)]
        self.psi_W = [np.asarray(npz[f"{prefix}psi_W_{i}"], dtype=np.float64) for i in range(n_obs)]
        self.psi_B = [np.asarray(npz[f"{prefix}psi_B_{i}"], dtype=np.float64) for i in range(n_obs)] if self.has_hier else None
        self.Sigma_B = np.asarray(npz[f"{prefix}Sigma_B"], dtype=np.float64) if self.has_hier else None
        self.compressors: list[Optional[dict[str, np.ndarray]]] = [{"mu0": np.asarray(npz[f"{prefix}vc_mu0_{i}"], dtype=np.float64), "sc0": np.asarray(npz[f"{prefix}vc_sc0_{i}"], dtype=np.float64), "act0": np.asarray(npz[f"{prefix}vc_act0_{i}"]).astype(bool), "Vr": np.asarray(npz[f"{prefix}vc_Vr_{i}"], dtype=np.float64)} if flag else None for i, flag in enumerate(cmeta["compressed_flags"])]  # type: ignore[arg-type]
        self.y_units, self.readout_mu, self.readout_C, self.readout_psi = (list(meta["y_units"]), np.asarray(npz["readout_mu"], dtype=np.float64), np.asarray(npz["readout_C"], dtype=np.float64), np.asarray(npz["readout_psi"], dtype=np.float64)) if self.model_type in ("SupervisedMultiObserver", "SupervisedMultiWitness") else (None, None, None, None)  # type: ignore[arg-type]
        if self.model_type in ("ClassificationMultiObserver", "ClassificationMultiWitness"):
            ck, cr = meta["classes_kind"], meta["classes"]
            self.classes: Optional[np.ndarray] = np.asarray(cr, dtype=bool) if ck == "bool" else (np.asarray(cr, dtype=np.int64) if ck == "int" else (np.asarray(cr, dtype=np.float64) if ck == "float" else np.asarray([str(x) for x in cr])))  # type: ignore[union-attr]
            self.class_means, self.within_cov, self.log_priors = np.asarray(npz["class_means"], dtype=np.float64), np.asarray(npz["within_cov"], dtype=np.float64), np.asarray(npz["log_priors"], dtype=np.float64)
        else:
            self.classes = self.class_means = self.within_cov = self.log_priors = None

    @property
    def observer_names(self) -> tuple[str, ...]:
        return self._observer_names
    witness_names = observer_names

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ForwardRuntime":
        with np.load(str(path), allow_pickle=False) as npz:
            return cls(json.loads(bytes(npz["__meta_utf8__"]).decode("utf-8")), {k: npz[k] for k in npz.files if k != "__meta_utf8__"})

    def _encode_subset(self, subset_views: Mapping[str, Any], *, allow_nan: bool = False) -> tuple[dict[int, np.ndarray], tuple[str, ...], int]:
        if not subset_views:
            raise ValueError("`subset_views` must contain at least one observer.")
        obs, n_rows, names = {}, None, tuple(subset_views.keys())
        for name in names:
            if name not in self._name_to_idx:
                raise KeyError(f"Unknown observer {name!r}; expected subset of {self._observer_names}.")
            idx = self._name_to_idx[name]
            arr_int = _encode_view(subset_views[name], name, self.units[name], allow_nan=allow_nan, exposure=self.exposure_policies[name], ref_mean=self.exposure_refs[name])
            if n_rows is not None and arr_int.shape[0] != n_rows:
                raise ValueError(f"Observer {name!r} has {arr_int.shape[0]} rows, expected {n_rows}.")
            n_rows, vc = arr_int.shape[0], self.compressors[idx]
            if vc is not None:
                if bool(np.isfinite(arr_int).all()):
                    arr_int = (((arr_int - vc["mu0"][None, :]) / vc["sc0"][None, :]) * vc["act0"][None, :]) @ vc["Vr"]
                else:
                    vr, r, row_fin = vc["Vr"], vc["Vr"].shape[1], np.isfinite(arr_int)
                    obs_m = row_fin & vc["act0"][None, :]
                    x_zero = np.where(obs_m, (arr_int - vc["mu0"][None, :]) / vc["sc0"][None, :], 0.0)
                    out_c, full_r = np.full((arr_int.shape[0], r), np.nan, dtype=np.float64), row_fin.all(axis=1)
                    if np.any(full_r):
                        out_c[full_r] = x_zero[full_r] @ vr
                    part_r = (~full_r) & obs_m.any(axis=1)
                    if np.any(part_r):
                        vv_f, ip, eye_r = (vr[:, :, None] * vr[:, None, :]).reshape(vr.shape[0], r * r), np.where(part_r)[0], 1e-4 * np.eye(r)[None]
                        ch = max(256, min(len(ip), 2_097_152 // max(1, r * r)))
                        for s0 in range(0, len(ip), ch):
                            sl = ip[s0 : s0 + ch]
                            out_c[sl] = np.linalg.solve((obs_m[sl].astype(np.float64) @ vv_f).reshape(len(sl), r, r) + eye_r, (x_zero[sl] @ vr)[..., None])[..., 0]
                    arr_int = out_c
            obs[idx] = arr_int - self.means[idx][None, :]
        assert n_rows is not None
        return obs, names, n_rows

    def _ood_scale(self, obs: dict[int, np.ndarray], mean: np.ndarray, prior_cov: np.ndarray, psi_eff: list[np.ndarray], nu0: float = 4.0) -> np.ndarray:
        q_lat, q_obs, d_obs = np.einsum("ni,ij,nj->n", mean, np.linalg.inv(prior_cov), mean), np.zeros(len(mean)), np.zeros(len(mean))
        for i, y in obs.items():
            p, mk = _pinv(psi_eff[i]), np.isfinite(y)
            q_obs += _quad(y, mk, mean, self.A[i], p)
            d_obs += mk.astype(np.float64) @ (p > 0.0).astype(np.float64)
        return _ood_combine(q_lat, q_obs, d_obs, self.k_, nu0)

    def _ood_scale_two_level(self, obs: dict[int, np.ndarray], mean: np.ndarray, g: _Groups, nu0: float = 4.0) -> np.ndarray:
        assert self.psi_B is not None and self.Sigma_B is not None
        inv_ng, (ds, sb) = 1.0 / g.counts, g.center(mean)
        wg = np.linalg.inv(self.Sigma_B[None, :, :] + np.eye(self.k_)[None, :, :] * inv_ng[:, None, None])
        q_lat = (np.einsum("gij,gj,gi->g", wg, sb, sb) * inv_ng)[g.codes] + np.sum(ds * ds, axis=1)
        q_obs, qb_g, d_obs = np.zeros(g.n_rows), np.zeros(g.n_groups), np.zeros(g.n_rows)
        for i, xc in obs.items():
            pw_inv, mk = _pinv(self.psi_W[i]), np.isfinite(xc)
            n_gm = g.sums(mk.astype(np.float64))
            n_safe = np.maximum(1.0, n_gm)
            ybar = np.where(n_gm > 0.0, g.sums(np.where(mk, xc, 0.0)) / n_safe, 0.0)
            vg_inv = np.where(n_gm > 0.0, _pinv(self.psi_B[i][None, :] + self.psi_W[i][None, :] / n_safe), 0.0)
            qb_g += np.sum((np.where(n_gm > 0.0, ybar - sb @ self.A[i].T, 0.0) ** 2) * vg_inv, axis=1) * inv_ng
            q_obs += _quad(xc - ybar[g.codes], mk, ds, self.A[i], pw_inv)
            d_obs += mk.astype(np.float64) @ (pw_inv > 0.0).astype(np.float64)
        return _ood_combine(q_lat, q_obs + qb_g[g.codes], d_obs, self.k_, nu0)

    def infer(self, subset_views: Mapping[str, Any], *, groups: Optional[Sequence[object]] = None, ungrouped: bool = False, student_t_df: Optional[float] = None, ood_scale: bool = True, nan_policy: Optional[str] = None) -> dict[str, object]:
        eff_nan = _validate_nan_policy(nan_policy) if nan_policy is not None else self.nan_policy
        obs, names, n_rows = self._encode_subset(subset_views, allow_nan=(eff_nan == "marginalize"))
        if self.has_hier and groups is None and not ungrouped and n_rows > 1:
            raise ValueError("Hierarchical model requires `groups=...` or `ungrouped=True` for n_rows > 1.")
        df = student_t_df if student_t_df is not None else self.student_t_df
        if self.has_hier and groups is not None and self.psi_B is not None and self.Sigma_B is not None:
            g = _Groups(groups, n_rows)
            mean, cov_out, base_std, idx_w = _infer_two_level(obs, g, self.A, self.psi_W, self.psi_B, self.Sigma_B, df)
            ood = self._ood_scale_two_level(obs, mean, g) if ood_scale else np.ones(n_rows)
        else:
            eff_psi = [pb + pw for pb, pw in zip(self.psi_B, self.psi_W)] if self.psi_B is not None else self.psi_W
            prior_cov = (self.Sigma_B + np.eye(self.k_)) if self.Sigma_B is not None else np.eye(self.k_)
            mean, cov_avg, cov_n, base_std, idx_w = _infer_single(obs, self.A, eff_psi, prior_cov, df)
            cov_out, ood = (cov_n if cov_n is not None else cov_avg), (self._ood_scale(obs, mean, prior_cov, eff_psi) if ood_scale else np.ones(n_rows))
        std = base_std if df is not None else (base_std * ood[:, None])
        named_w = {self._observer_names[i]: w for i, w in idx_w.items()} if idx_w is not None else None
        return {"latent": mean, "cov": cov_out, "std": std, "ood_inflation": ood, "subset": names, "observer_weights": named_w, "witness_weights": named_w}

    def reconstruct(self, subset_views: Mapping[str, Any], target: str, *, groups: Optional[Sequence[object]] = None, ungrouped: bool = False, student_t_df: Optional[float] = None, nan_policy: Optional[str] = None) -> np.ndarray:
        if target not in self._name_to_idx:
            raise KeyError(f"Unknown target {target!r}; expected one of {self._observer_names}.")
        res, t_idx = self.infer(subset_views, groups=groups, ungrouped=ungrouped, student_t_df=student_t_df, nan_policy=nan_policy), self._name_to_idx[target]
        pred_int = res["latent"] @ self.A[t_idx].T + self.means[t_idx][None, :]  # type: ignore[operator]
        vc = self.compressors[t_idx]
        if vc is not None:
            pred_int = (pred_int @ vc["Vr"].T) * vc["sc0"][None, :] + vc["mu0"][None, :]
        return _decode_view(pred_int, self.units[target])

    def predict_proba(self, subset_views: Mapping[str, Any], *, groups: Optional[Sequence[object]] = None, ungrouped: bool = False, student_t_df: Optional[float] = None, nan_policy: Optional[str] = None) -> dict[str, object]:
        if self.classes is None or self.class_means is None or self.within_cov is None or self.log_priors is None:
            raise RuntimeError("This archive is not a ClassificationMultiObserver; use `.predict()` or `.infer()`.")
        res = self.infer(subset_views, groups=groups, ungrouped=ungrouped, student_t_df=student_t_df, nan_policy=nan_policy)
        s_hat, cov, ood = res["latent"], res["cov"], res["ood_inflation"]  # type: ignore[assignment]
        tau_sq = np.maximum(0.0, ood * ood)  # type: ignore[operator]
        if cov.ndim == 2:  # type: ignore[union-attr]
            w_vals, w_vecs = np.linalg.eigh(0.5 * (self.within_cov + self.within_cov.T))
            w_isqrt = w_vecs * (1.0 / np.sqrt(np.maximum(w_vals, 1e-12)))[None, :]
            lam, q_mat = np.linalg.eigh(0.5 * (w_isqrt.T @ (cov + cov.T) @ w_isqrt))  # type: ignore[operator]
            p_proj = w_isqrt @ q_mat
            s_tilde, mu_tilde = s_hat @ p_proj, self.class_means @ p_proj  # type: ignore[operator]
            w_nk = 1.0 / (1.0 + tau_sq[:, None] * np.maximum(0.0, lam)[None, :])
            logits = self.log_priors[None, :] + (s_tilde * w_nk) @ mu_tilde.T - 0.5 * w_nk @ (mu_tilde * mu_tilde).T
        else:
            df_eff = student_t_df if student_t_df is not None else self.student_t_df
            cov_scale, n_r, n_c = (np.ones_like(tau_sq) if df_eff is not None else tau_sq), len(s_hat), len(self.classes)  # type: ignore[arg-type]
            logits, ch = np.empty((n_r, n_c), dtype=np.float64), max(256, min(n_r, 2_097_152 // max(1, self.k_ * self.k_)))
            for s0 in range(0, n_r, ch):
                e0 = min(n_r, s0 + ch)
                ct = self.within_cov[None] + cov_scale[s0:e0, None, None] * cov[s0:e0]  # type: ignore[index]
                mu_b = np.broadcast_to(self.class_means.T[None, :, :], (e0 - s0, self.k_, n_c))
                v_c = np.linalg.solve(0.5 * (ct + np.swapaxes(ct, 1, 2)), mu_b)
                logits[s0:e0] = self.log_priors[None, :] + np.sum(s_hat[s0:e0, :, None] * v_c, axis=1) - 0.5 * np.sum(mu_b * v_c, axis=1)  # type: ignore[index]
        exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probs = exp_l / np.maximum(np.sum(exp_l, axis=1, keepdims=True), 1e-15)
        return {"probs": probs, "pred": self.classes[np.argmax(probs, axis=1)], "classes": self.classes.copy(), "entropy": -np.sum(probs * np.log(np.maximum(probs, 1e-15)), axis=1), "ood_inflation": ood, "latent": s_hat, "subset": res["subset"]}

    def predict(self, subset_views: Mapping[str, Any], *, groups: Optional[Sequence[object]] = None, ungrouped: bool = False, student_t_df: Optional[float] = None, nan_policy: Optional[str] = None) -> Union[dict[str, object], np.ndarray]:
        if self.model_type in ("ClassificationMultiObserver", "ClassificationMultiWitness"):
            return self.predict_proba(subset_views, groups=groups, ungrouped=ungrouped, student_t_df=student_t_df, nan_policy=nan_policy)["pred"]  # type: ignore[return-value]
        if self.readout_C is None or self.readout_mu is None or self.readout_psi is None or self.y_units is None:
            raise RuntimeError("This archive is unsupervised (`MultiObserverCalculus`); use `.infer()` or `.reconstruct()`.")
        res = self.infer(subset_views, groups=groups, ungrouped=ungrouped, student_t_df=student_t_df, nan_policy=nan_policy)
        latent, cov, ood = res["latent"], res["cov"], res["ood_inflation"]  # type: ignore[assignment]
        mean_int = latent @ self.readout_C.T + self.readout_mu[None, :]  # type: ignore[operator]
        df_eff = student_t_df if student_t_df is not None else self.student_t_df
        var_lat = np.einsum("ja,ab,jb->j", self.readout_C, cov, self.readout_C)[None, :] if cov.ndim == 2 else np.einsum("ja,nab,jb->nj", self.readout_C, cov, self.readout_C)  # type: ignore[union-attr]
        std_int = np.sqrt(np.maximum(1e-12, var_lat + np.maximum(1.0, ood * ood)[:, None] * self.readout_psi[None, :])) if (cov.ndim == 3 and df_eff is not None) else np.sqrt(np.maximum(1e-12, var_lat + self.readout_psi[None, :])) * ood[:, None]  # type: ignore[operator,union-attr]
        return {"mean": _decode_view(mean_int, self.y_units), "std": _collapse_std(mean_int, std_int, self.y_units), "ood_inflation": ood, "latent": latent, "subset": res["subset"]}
