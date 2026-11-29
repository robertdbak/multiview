"""Backend-agnostic S^1 `(cos, sin)` encoding/decoding, SI standardization, and view hygiene."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Mapping, Optional

import numpy as np

from .lazy import LazyMatrix2D, maybe_wrap_lazy_2d
from .types import (
    Linear,
    Log1p,
    NormalizedUnit,
    Observer,
    ObserverInput,
    Periodic,
    UnitSpec,
    normalize_unit_spec,
    validate_exposure_policy,
    validate_scale_policy,
)

if TYPE_CHECKING:
    from ..backend.base import ArrayBackend, GroupIndex


def encode_observer_matrix(
    B: "ArrayBackend",
    mat: Any,
    unit_tuple: tuple[NormalizedUnit, ...],
    *,
    inv_exposure: Optional[Any] = None,
) -> tuple[Any, tuple[tuple[int, int], ...]]:
    """Apply one-time `inv_exposure` / `Log1p` on ingest (`O(nnz)` sparse) and lift `Periodic` onto `(cos, sin)`."""
    has_per = any(isinstance(u, Periodic) for u in unit_tuple)
    has_log = any(isinstance(u, Log1p) for u in unit_tuple)
    if not has_per and not has_log:
        if inv_exposure is None:
            return mat, ()
        if isinstance(mat, LazyMatrix2D):
            return mat.transform_ingest(B, use_log1p=False, inv_exposure=inv_exposure), ()
        return mat * inv_exposure[:, None], ()
    if not has_per and all(isinstance(u, Log1p) for u in unit_tuple):
        if isinstance(mat, LazyMatrix2D):
            return mat.transform_ingest(B, use_log1p=True, inv_exposure=inv_exposure), ()
        if B.scalar(B.amin(B.where(B.isfinite(mat), mat, 0.0))) < -1e-9:
            raise ValueError("`Log1p` channels require non-negative values (>= 0).")
        eff = (mat * inv_exposure[:, None]) if inv_exposure is not None else mat
        return B.where(B.isnan(eff), eff, B.log1p(B.clip(eff, min_val=0.0))), ()
    if isinstance(mat, LazyMatrix2D):
        mat = mat.to_dense_backend(B)
    cols: list[Any] = []
    pairs: list[tuple[int, int]] = []
    c_idx = 0
    for j, u in enumerate(unit_tuple):
        col = mat[:, j]
        if isinstance(u, Periodic):
            ang = col * (2.0 * math.pi / u.period)
            cols.extend((B.cos(ang)[:, None], B.sin(ang)[:, None]))
            pairs.append((c_idx, c_idx + 1))
            c_idx += 2
        elif isinstance(u, Log1p):
            if B.scalar(B.amin(B.where(B.isfinite(col), col, 0.0))) < -1e-9:
                raise ValueError(f"`Log1p` channel {j} requires non-negative values (>= 0).")
            eff_c = (col * inv_exposure) if inv_exposure is not None else col
            cols.append(B.where(B.isnan(eff_c), eff_c, B.log1p(B.clip(eff_c, min_val=0.0)))[:, None])
            c_idx += 1
        else:
            cols.append(((col * inv_exposure) if inv_exposure is not None else col)[:, None])
            c_idx += 1
    return B.cat(cols, axis=1), tuple(pairs)


def decode_observer_matrix(
    B: "ArrayBackend",
    mat_int: Any,
    unit_tuple: tuple[NormalizedUnit, ...],
) -> Any:
    """Decode internal `(cos, sin)` and `Log1p` channels back into native physical units."""
    has_per = any(isinstance(u, Periodic) for u in unit_tuple)
    has_log = any(isinstance(u, Log1p) for u in unit_tuple)
    if not has_per and not has_log:
        return mat_int
    if not has_per and all(isinstance(u, Log1p) for u in unit_tuple):
        return B.expm1(B.clip(mat_int, min_val=0.0, max_val=40.0))
    cols: list[Any] = []
    c_idx = 0
    for u in unit_tuple:
        if isinstance(u, Periodic):
            ang = B.atan2(mat_int[:, c_idx + 1], mat_int[:, c_idx])
            cols.append((ang * (u.period / (2.0 * math.pi)))[:, None])
            c_idx += 2
        elif isinstance(u, Log1p):
            cols.append(B.expm1(B.clip(mat_int[:, c_idx : c_idx + 1], min_val=0.0, max_val=40.0)))
            c_idx += 1
        else:
            cols.append(mat_int[:, c_idx : c_idx + 1])
            c_idx += 1
    return B.cat(cols, axis=1)


def collapse_target_std(
    B: "ArrayBackend",
    mean_int: Any,
    std_int: Any,
    unit_tuple: tuple[NormalizedUnit, ...],
) -> Any:
    """Map internal `(linear + log1p + cos/sin)` predictive standard deviations to native units."""
    has_per = any(isinstance(u, Periodic) for u in unit_tuple)
    has_log = any(isinstance(u, Log1p) for u in unit_tuple)
    if not has_per and not has_log:
        return std_int
    if not has_per and all(isinstance(u, Log1p) for u in unit_tuple):
        return (B.expm1(B.clip(mean_int, min_val=0.0, max_val=40.0)) + 1.0) * std_int
    cols: list[Any] = []
    col = 0
    for u in unit_tuple:
        if isinstance(u, Periodic):
            r = B.clip(B.hypot(mean_int[:, col], mean_int[:, col + 1]), min_val=1e-6)
            var_cs = 0.5 * (std_int[:, col] ** 2 + std_int[:, col + 1] ** 2)
            cols.append(((u.period / (2.0 * math.pi)) * B.sqrt(var_cs) / r)[:, None])
            col += 2
        elif isinstance(u, Log1p):
            mu_c = B.expm1(B.clip(mean_int[:, col : col + 1], min_val=0.0, max_val=40.0))
            cols.append((mu_c + 1.0) * std_int[:, col : col + 1])
            col += 1
        else:
            cols.append(std_int[:, col : col + 1])
            col += 1
    return B.cat(cols, axis=1)


def compute_poisson_shot_scale_np(
    mu_np: np.ndarray,
    var_np: np.ndarray,
    ok_mask: np.ndarray,
) -> np.ndarray:
    """Negative-Binomial shot-noise channel scale `sqrt(mu_+ + phi * mu_+^2 + eps)` on active channels."""
    if not np.any(ok_mask):
        return np.ones_like(mu_np, dtype=np.float64)
    mu_pos = np.maximum(0.0, mu_np)
    hi = ok_mask & (mu_pos > 1e-2)
    if np.any(hi):
        phi_hat = float(np.median(np.maximum(0.0, var_np[hi] - mu_pos[hi]) / (mu_pos[hi] * mu_pos[hi])))
    else:
        phi_hat = 0.2
    phi_hat = float(np.clip(phi_hat, 0.0, 10.0))
    eps_v = max(1e-12, float(np.median(var_np[ok_mask])) * 0.05)
    sc = np.sqrt(mu_pos + phi_hat * (mu_pos * mu_pos) + eps_v)
    return np.where(ok_mask, np.maximum(sc, 1e-12), 1.0)


def resolve_observer_scale_policy(
    unit_tuple: Optional[tuple[NormalizedUnit, ...]],
    pairs: tuple[tuple[int, int], ...] = (),
    explicit_policy: Optional[str] = None,
) -> str:
    """Resolve effective `scale_policy` (`'per_channel'`, `'isotropic'`, or `'poisson_shot'`)."""
    if explicit_policy is not None:
        return validate_scale_policy(explicit_policy)
    if unit_tuple is None or bool(pairs) or not unit_tuple:
        return "per_channel"
    policies = {u.scale_policy if isinstance(u, (Linear, Log1p)) else "per_channel" for u in unit_tuple}
    return next(iter(policies)) if len(policies) == 1 else "per_channel"


def resolve_observer_exposure_policy(
    unit_tuple: Optional[tuple[NormalizedUnit, ...]],
    explicit_policy: Optional[str] = None,
) -> str:
    """Resolve effective `exposure` policy (`'none'` or `'row_sum'`)."""
    if explicit_policy is not None and str(explicit_policy).strip().lower() != "none":
        return validate_exposure_policy(explicit_policy)
    if unit_tuple:
        policies = {u.exposure if isinstance(u, (Linear, Log1p)) else "none" for u in unit_tuple}
        if len(policies) == 1 and next(iter(policies)) != "none":
            return next(iter(policies))
    return validate_exposure_policy(explicit_policy) if explicit_policy is not None else "none"


def is_homogeneous_linear_unit(
    unit_tuple: Optional[tuple[NormalizedUnit, ...]],
    pairs: tuple[tuple[int, int], ...] = (),
) -> bool:
    """Return True iff observer explicitly declares isotropic physical channel scaling."""
    return resolve_observer_scale_policy(unit_tuple, pairs) == "isotropic"


def _scale_from_policy_np(
    mu_l: np.ndarray,
    sd_l: np.ndarray,
    ok_l: np.ndarray,
    pol: str,
) -> np.ndarray:
    if not np.any(ok_l):
        return np.ones_like(sd_l, dtype=np.float64)
    if pol == "isotropic":
        rms_obs = max(float(np.sqrt(np.mean(sd_l[ok_l] ** 2))), 1e-12)
        return np.where(ok_l, rms_obs, 1.0)
    if pol == "poisson_shot":
        return compute_poisson_shot_scale_np(mu_l, sd_l * sd_l, ok_l)
    return np.where(ok_l, sd_l, 1.0)


def compute_internal_mean_and_scale(
    B: "ArrayBackend",
    mat_int: Any,
    pairs: tuple[tuple[int, int], ...],
    *,
    same_unit: bool = False,
    scale_policy: Optional[str] = None,
) -> tuple[Any, Any, Any]:
    """Compute SI-standardization `(mean, scale, active_mask)` respecting `SO(2)` `(cos, sin)` isotropy
    and configured `scale_policy` (`'per_channel'`, `'isotropic'`, or `'poisson_shot'`)."""
    pol = validate_scale_policy(scale_policy) if scale_policy is not None else ("isotropic" if same_unit else "per_channel")
    if isinstance(mat_int, LazyMatrix2D):
        mat_int = mat_int.to_dense_backend(B)
    d_int = int(mat_int.shape[1])
    pair_cols = {c for p in pairs for c in p}
    lin_indices = [j for j in range(d_int) if j not in pair_cols]

    mu_np = np.zeros(d_int, dtype=np.float64)
    sc_np = np.ones(d_int, dtype=np.float64)
    act_np = np.ones(d_int, dtype=bool)

    if B.all(B.isfinite(mat_int)):
        if lin_indices:
            lin_idx = B.as_int(lin_indices)
            sub = mat_int[:, lin_idx]
            mu_l = B.to_numpy(B.mean(sub, axis=0))
            sd_l = B.to_numpy(B.std(sub - B.asarray(mu_l)[None, :], axis=0, ddof=0))
            ok_l = sd_l > 1e-12
            mu_np[lin_indices] = mu_l
            sc_np[lin_indices] = _scale_from_policy_np(mu_l, sd_l, ok_l, pol if not pairs else "per_channel")
            act_np[lin_indices] = ok_l
        for c0, c1 in pairs:
            rms = B.scalar(B.sqrt(0.5 * B.mean(mat_int[:, c0] ** 2 + mat_int[:, c1] ** 2)))
            if rms > 1e-12:
                sc_np[c0] = sc_np[c1] = rms
            else:
                act_np[c0] = act_np[c1] = False
        return B.asarray(mu_np), B.asarray(sc_np), B.as_bool(act_np)

    mask = B.isfinite(mat_int)
    if lin_indices:
        lin_idx = B.as_int(lin_indices)
        sub, fin = mat_int[:, lin_idx], mask[:, lin_idx]
        cnt = B.sum(B.to_float(fin), axis=0)
        mu_l_b = B.where(cnt >= 1.0, B.sum(B.where(fin, sub, 0.0), axis=0) / B.clip(cnt, min_val=1.0), 0.0)
        dev_sq = B.where(fin, (sub - mu_l_b[None, :]) ** 2, 0.0)
        sd_l_b = B.where(cnt >= 2.0, B.sqrt(B.sum(dev_sq, axis=0) / B.clip(cnt, min_val=1.0)), 0.0)
        cnt_np, mu_l, sd_l = B.to_numpy(cnt), B.to_numpy(mu_l_b), B.to_numpy(sd_l_b)
        ok_l = (cnt_np >= 2.0) & (sd_l > 1e-12)
        mu_np[lin_indices], act_np[lin_indices] = mu_l, ok_l
        sc_np[lin_indices] = _scale_from_policy_np(mu_l, sd_l, ok_l, pol if not pairs else "per_channel")

    for c0, c1 in pairs:
        m_p = mask[:, c0] & mask[:, c1]
        n_p = B.scalar(B.sum(B.to_float(m_p)))
        rms = B.scalar(B.sqrt(0.5 * B.sum(B.where(m_p, mat_int[:, c0] ** 2 + mat_int[:, c1] ** 2, 0.0)) / n_p)) if n_p >= 2.0 else 0.0
        if rms > 1e-12:
            sc_np[c0] = sc_np[c1] = rms
        else:
            act_np[c0] = act_np[c1] = False
    return B.asarray(mu_np), B.asarray(sc_np), B.as_bool(act_np)


def isotropize_pairs(B: "ArrayBackend", vec: Any, pairs: tuple[tuple[int, int], ...]) -> Any:
    """Enforce equal variance across `(cos, sin)` pairs for exact `SO(2)` rotational equivariance."""
    if not pairs:
        return vec
    out = B.clone(vec)
    for c0, c1 in pairs:
        out[c0] = out[c1] = 0.5 * (out[c0] + out[c1])
    return out


def resolve_views_and_units(
    B: "ArrayBackend",
    views: Mapping[str, ObserverInput],
    units: Optional[Mapping[str, UnitSpec]],
    *,
    allow_nan: bool = False,
    allow_lazy: bool = False,
) -> tuple[tuple[str, ...], list[Any], dict[str, tuple[NormalizedUnit, ...]]]:
    """Validate observer matrices, row counts, finiteness, and physical units on backend `B`."""
    names = tuple(views.keys())
    if units is not None:
        unknown = set(units.keys()) - set(names)
        if unknown:
            raise ValueError(f"Unknown observer names in `units`: {sorted(unknown)}.")
    mats: list[Any] = []
    resolved_units: dict[str, tuple[NormalizedUnit, ...]] = {}
    n_rows: Optional[int] = None

    for name in names:
        raw = views[name]
        obs_units: Optional[tuple[NormalizedUnit, ...]] = None
        if isinstance(raw, Observer):
            mat = maybe_wrap_lazy_2d(B, raw.data, name, allow_nan=allow_nan, allow_lazy=allow_lazy)
            obs_units = raw.units
        else:
            mat = maybe_wrap_lazy_2d(B, raw, name, allow_nan=allow_nan, allow_lazy=allow_lazy)
        if allow_nan:
            if isinstance(mat, LazyMatrix2D):
                if mat.has_nan:
                    step = max(256, min(mat.shape[0], 8_388_608 // max(1, mat.shape[1])))
                    has_any_fin = any(
                        B.any(B.isfinite(mat.row_chunk(B, s0, min(mat.shape[0], s0 + step))))
                        for s0 in range(0, mat.shape[0], step)
                    )
                    if not has_any_fin:
                        raise ValueError(f"Observer {name!r} contains zero finite observations.")
            elif not B.any(B.isfinite(mat)):
                raise ValueError(f"Observer {name!r} contains zero finite observations.")

        rows_m = int(mat.shape[0])
        if n_rows is None:
            n_rows = rows_m
        elif rows_m != n_rows:
            raise ValueError(f"Observer {name!r} has {rows_m} rows, expected {n_rows}.")

        arg_u = units.get(name) if units is not None else None
        if obs_units is None and arg_u is None:
            raise ValueError(
                f"Missing unit specification for observer {name!r}: pass `units={{{name!r}: ...}}` "
                f"or wrap the array in `Observer(data, units=...)`."
            )
        if arg_u is not None:
            norm_arg_u = normalize_unit_spec(arg_u, int(mat.shape[1]), name)
            if obs_units is not None and obs_units != norm_arg_u:
                raise ValueError(
                    f"Conflicting unit specifications for observer {name!r}: "
                    f"Observer has {obs_units}, `units` has {norm_arg_u}."
                )
            resolved_units[name] = norm_arg_u
        else:
            assert obs_units is not None
            resolved_units[name] = obs_units
        mats.append(mat)
    return names, mats, resolved_units


def unwrap_subset_views(
    B: "ArrayBackend", subset_views: Mapping[str, ObserverInput],
    expected_units: Mapping[str, tuple[NormalizedUnit, ...]], *, allow_nan: bool = False, allow_lazy: bool = False,
) -> dict[str, Any]:
    """Validate an observed deployment subset `O` against fitted channel dimensions and units."""
    if not subset_views:
        raise ValueError("`subset_views` must contain at least one observer.")
    out: dict[str, Any] = {}
    n_rows: Optional[int] = None
    for name, raw in subset_views.items():
        if name not in expected_units:
            raise KeyError(f"Unknown observer {name!r}; fitted observers are {tuple(expected_units.keys())}.")
        exp_u = expected_units[name]
        if isinstance(raw, Observer):
            if raw.units != exp_u:
                raise ValueError(f"Unit mismatch for observer {name!r} at inference: expected {exp_u}, got {raw.units}.")
            mat = maybe_wrap_lazy_2d(B, raw.data, name, allow_nan=allow_nan, allow_lazy=allow_lazy)
        else:
            mat = maybe_wrap_lazy_2d(B, raw, name, allow_nan=allow_nan, allow_lazy=allow_lazy)
        if int(mat.shape[1]) != len(exp_u):
            raise ValueError(f"Observer {name!r} expected {len(exp_u)} columns ({exp_u}), got shape {tuple(mat.shape)}.")
        rows_m = int(mat.shape[0])
        if n_rows is None:
            n_rows = rows_m
        elif rows_m != n_rows:
            raise ValueError(f"Observer {name!r} has {rows_m} rows, expected {n_rows}.")
        out[name] = mat
    return out


def _check_segment_monotonic_lazy(
    B: "ArrayBackend", mat: LazyMatrix2D, non_per: list[int], seg_lists: list[np.ndarray],
) -> Optional[int]:
    """Vectorized bounded-memory monotonic scan across `seg_lists` for `LazyMatrix2D`."""
    n_np, all_cols, np_idx = len(non_per), len(non_per) == mat.shape[1], B.as_int(non_per)
    is_mono, has_var = B.as_bool(B.ones(n_np)), B.as_bool(B.zeros(n_np))
    for ix in seg_lists:
        n_seg, step = len(ix), max(512, min(len(ix), 16_777_216 // max(1, mat.shape[1])))
        c_min, c_max = B.full(n_np, float("inf")), B.full(n_np, float("-inf"))
        inc_g, dec_g, prev_last = B.as_bool(B.ones(n_np)), B.as_bool(B.ones(n_np)), None
        for s0 in range(0, n_seg, step):
            blk_raw = mat.gather_rows_dense(B, ix[s0 : min(n_seg, s0 + step)])
            blk = blk_raw if all_cols else blk_raw[:, np_idx]
            c_min, c_max = B.minimum(c_min, B.amin(blk, axis=0)), B.maximum(c_max, B.amax(blk, axis=0))
            if prev_last is not None:
                bdx = blk[0] - prev_last
                inc_g, dec_g = inc_g & (bdx >= 0.0), dec_g & (bdx <= 0.0)
            if int(blk.shape[0]) >= 2:
                dx = blk[1:] - blk[:-1]
                inc_g, dec_g = inc_g & B.all_axis(dx >= 0.0, axis=0), dec_g & B.all_axis(dx <= 0.0, axis=0)
            prev_last = blk[-1]
        var_g = (c_max - c_min) > 1e-12
        has_var, is_mono = has_var | var_g, is_mono & (~var_g | inc_g | dec_g)
        if not B.any(is_mono):
            return None
    bad = has_var & is_mono
    return non_per[int(B.to_numpy(B.nonzero_1d(bad))[0])] if B.any(bad) else None


def check_monotonic_columns(
    B: "ArrayBackend",
    mats: list[Any],
    names: tuple[str, ...],
    resolved_units: Mapping[str, tuple[NormalizedUnit, ...]],
    g_idx: Optional["GroupIndex"],
) -> None:
    """Reject monotonic counter or clock columns accidentally passed as state observers."""
    if not mats:
        return
    total_cols = sum(int(m.shape[1]) for m in mats)
    min_seg = 8 if total_cols <= 50 else 12
    n_rows = int(mats[0].shape[0])
    any_nan = any((m.has_nan if isinstance(m, LazyMatrix2D) else (not B.all(B.isfinite(m)))) for m in mats)
    seg_lists = g_idx.host_lists if g_idx is not None else [np.arange(n_rows, dtype=np.int64)]
    long_segs = [ix for ix in seg_lists if len(ix) >= min_seg]
    if not long_segs:
        return

    if not any_nan:
        seg_b_list: Optional[list[Any]] = None
        suffix = "" if g_idx is None else " within runs/groups"
        for name, mat in zip(names, mats):
            u_tup = resolved_units[name]
            non_per = [j for j, u in enumerate(u_tup) if not isinstance(u, Periodic)]
            if not non_per:
                continue
            if isinstance(mat, LazyMatrix2D):
                bad_col = _check_segment_monotonic_lazy(B, mat, non_per, long_segs)
            else:
                sub = mat if len(non_per) == int(mat.shape[1]) else mat[:, B.as_int(non_per)]
                if g_idx is None:
                    spans = B.amax(sub, axis=0) - B.amin(sub, axis=0)
                    dx = sub[1:] - sub[:-1]
                    bad = (spans > 1e-12) & (B.all_axis(dx >= 0.0, axis=0) | B.all_axis(dx <= 0.0, axis=0))
                else:
                    if seg_b_list is None:
                        seg_b_list = [B.as_int(ix) for ix in long_segs]
                    is_mono = B.as_bool(B.ones(len(non_per)))
                    has_var = B.as_bool(B.zeros(len(non_per)))
                    for ix_b in seg_b_list:
                        seg = sub[ix_b]
                        var_g = (B.amax(seg, axis=0) - B.amin(seg, axis=0)) > 1e-12
                        has_var = has_var | var_g
                        dx = seg[1:] - seg[:-1]
                        mono_g = B.all_axis(dx >= 0.0, axis=0) | B.all_axis(dx <= 0.0, axis=0)
                        is_mono = is_mono & (~var_g | mono_g)
                        if not B.any(is_mono):
                            break
                    bad = has_var & is_mono
                bad_col = non_per[int(B.to_numpy(B.nonzero_1d(bad))[0])] if B.any(bad) else None
            if bad_col is not None:
                raise ValueError(
                    f"Observer {name!r} col {bad_col} (unit {u_tup[bad_col]!r}) is monotonic{suffix}; "
                    f"timestamps and row counters are index coordinates rather than state observers "
                    f"(pass `allow_monotonic=True` if cumulative state is intentional)."
                )
        return

    for name, mat in zip(names, mats):
        u_tup = resolved_units[name]
        non_per = [j for j, u in enumerate(u_tup) if not isinstance(u, Periodic)]
        if not non_per:
            continue
        dense_m = mat.to_dense_backend(B) if isinstance(mat, LazyMatrix2D) else mat
        mat_cpu = B.to_numpy(dense_m[:, B.as_int(non_per)])
        for loc_i, j_col in enumerate(non_per):
            is_mono_c = True
            has_var_c = False
            for ix in long_segs:
                col = mat_cpu[ix, loc_i]
                if np.isnan(col).any():
                    col = col[np.isfinite(col)]
                if len(col) < min_seg or float(np.max(col) - np.min(col)) <= 1e-12:
                    continue
                has_var_c = True
                dx = np.diff(col)
                if not (np.all(dx >= 0.0) or np.all(dx <= 0.0)):
                    is_mono_c = False
                    break
            if has_var_c and is_mono_c:
                raise ValueError(
                    f"Observer {name!r} col {j_col} (unit {u_tup[j_col]!r}) is monotonic within runs/groups; "
                    f"timestamps and row counters are index coordinates rather than state observers "
                    f"(pass `allow_monotonic=True` if cumulative state is intentional)."
                )
