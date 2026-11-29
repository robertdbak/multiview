"""Physical/measurement unit types (`Linear`, `Log1p`, `Periodic`), `Observer` container, and unit validation.

All unit handling is 100% explicit and zero-heuristic (`numpy` + Python stdlib only), while
transparently supporting `torch.Tensor` payloads inside `Observer` when PyTorch is active.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np


def is_torch_tensor(x: object) -> bool:
    """Return True iff `x` is a `torch.Tensor`, without importing `torch`."""
    torch_mod = sys.modules.get("torch")
    return bool(torch_mod is not None and isinstance(x, torch_mod.Tensor))


def _is_duck_sparse_2d(x: object) -> bool:
    if isinstance(x, np.ndarray) or is_torch_tensor(x) or hasattr(x, "units"):
        return False
    shp = getattr(x, "shape", ())
    return bool(hasattr(x, "toarray") and isinstance(shp, tuple) and len(shp) == 2)


SCALE_POLICIES = ("per_channel", "isotropic", "poisson_shot")
EXPOSURE_POLICIES = ("none", "row_sum", "cp10k")


def validate_scale_policy(scale_policy: str) -> str:
    """Validate explicit channel scaling policy (`'per_channel'`, `'isotropic'`, or `'poisson_shot'`)."""
    s = str(scale_policy).strip().lower()
    if s not in SCALE_POLICIES:
        raise ValueError(f"`scale_policy` must be one of {SCALE_POLICIES}, got {scale_policy!r}.")
    return s


def validate_exposure_policy(exposure: str) -> str:
    """Validate explicit row-exposure policy (`'none'`, `'row_sum'`, or `'cp10k'`)."""
    s = str(exposure).strip().lower()
    if s not in EXPOSURE_POLICIES:
        raise ValueError(f"`exposure` must be one of {EXPOSURE_POLICIES}, got {exposure!r}.")
    return s


@dataclass(frozen=True)
class Linear:
    """Unbounded Euclidean `R^1` channel with mandatory unit label and optional `scale_policy` / `exposure`."""

    unit: str
    scale_policy: str = "per_channel"
    exposure: str = "none"

    def __init__(self, unit: str, *, scale_policy: str = "per_channel", exposure: str = "none") -> None:
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("Linear `unit` label must be a non-empty string.")
        object.__setattr__(self, "unit", unit.strip())
        object.__setattr__(self, "scale_policy", validate_scale_policy(scale_policy))
        object.__setattr__(self, "exposure", validate_exposure_policy(exposure))


@dataclass(frozen=True)
class Log1p:
    """Non-negative multiplicative / count channel `[0, inf)` mapped once on ingest via `log(1 + x)`."""

    unit: str
    scale_policy: str = "per_channel"
    exposure: str = "none"

    def __init__(self, unit: str = "counts", *, scale_policy: str = "per_channel", exposure: str = "none") -> None:
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("Log1p `unit` label must be a non-empty string.")
        object.__setattr__(self, "unit", unit.strip())
        object.__setattr__(self, "scale_policy", validate_scale_policy(scale_policy))
        object.__setattr__(self, "exposure", validate_exposure_policy(exposure))


@dataclass(frozen=True)
class Periodic:
    """Circular / periodic channel on `S^1 = R / (period * Z)`.

    `period` is strictly keyword-only to prevent positional accidents or string-sniffing
    heuristics. Standard angular presets `RAD`, `DEG`, and `TURN` are provided.
    """

    unit: str
    period: float

    def __init__(self, unit: str, *, period: float) -> None:
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("Periodic `unit` label must be a non-empty string.")
        p = float(period)
        if not math.isfinite(p) or p <= 0.0:
            raise ValueError(f"Periodic `period` must be finite and > 0, got {period!r}.")
        object.__setattr__(self, "unit", unit.strip())
        object.__setattr__(self, "period", p)


RAD = Periodic("rad", period=float(2.0 * math.pi))
DEG = Periodic("deg", period=360.0)
TURN = Periodic("turn", period=1.0)

UnitEntry = Union[str, Linear, Log1p, Periodic]
NormalizedUnit = Union[str, Linear, Log1p, Periodic]
UnitSpec = Union[UnitEntry, Sequence[UnitEntry]]


def normalize_unit_entry(item: object, name: str, idx: Optional[int] = None) -> NormalizedUnit:
    """Validate and canonicalize a single channel unit specification."""
    loc = f"observer {name!r}" if idx is None else f"observer {name!r} col {idx}"
    if isinstance(item, (Periodic, Log1p)):
        return item
    if isinstance(item, Linear):
        return item if (item.scale_policy != "per_channel" or item.exposure != "none") else item.unit
    if isinstance(item, str):
        s = item.strip()
        if not s:
            raise ValueError(f"Empty unit string for {loc}.")
        return s
    raise TypeError(
        f"Unit for {loc} must be str, Linear, Log1p, or Periodic, got {type(item).__name__}."
    )


def normalize_unit_spec(u: UnitSpec, n_cols: int, name: str) -> tuple[NormalizedUnit, ...]:
    """Expand a scalar or per-column `UnitSpec` to a validated `(n_cols,)` tuple."""
    if isinstance(u, (str, Linear, Log1p, Periodic)):
        entry = normalize_unit_entry(u, name)
        return (entry,) * n_cols
    if isinstance(u, Sequence) and not isinstance(u, (bytes, bytearray)):
        if len(u) != n_cols:
            raise ValueError(
                f"Observer {name!r} has {n_cols} columns, but got {len(u)} unit entries."
            )
        return tuple(normalize_unit_entry(item, name, idx) for idx, item in enumerate(u))
    raise TypeError(
        f"Invalid unit specification for observer {name!r}: expected str, Linear, Log1p, Periodic, "
        f"or Sequence, got {type(u).__name__}."
    )


def validate_nan_policy(nan_policy: str) -> str:
    """Validate `nan_policy` (`'raise'` strict finite contract vs `'marginalize'` Rubin MAR)."""
    if nan_policy not in ("raise", "marginalize"):
        raise ValueError(f"`nan_policy` must be 'raise' or 'marginalize', got {nan_policy!r}.")
    return nan_policy


def reject_nonfinite_numpy(arr: np.ndarray, name: str, *, allow_nan: bool = False) -> None:
    """Enforce the finite-observer contract on a NumPy array."""
    if np.isinf(arr).any():
        bad_cols = np.where(np.isinf(arr).any(axis=0))[0].tolist()
        raise ValueError(f"Observer {name!r} contains +/-inf values in column(s) {bad_cols}.")
    if not allow_nan and np.isnan(arr).any():
        bad_cols = np.where(np.isnan(arr).any(axis=0))[0].tolist()
        n_bad = int(np.isnan(arr).sum())
        raise ValueError(
            f"Observer {name!r} contains {n_bad} NaN value(s) in column(s) {bad_cols}; "
            f"all observers must be finite (or opt into `nan_policy='marginalize'`)."
        )


@dataclass(frozen=True)
class Observer:
    """2D observation matrix `(N, D)` paired with mandatory per-channel physical units.

    Accepts either a `numpy.ndarray` or a `torch.Tensor` (preserving GPU residency
    without host roundtrips when `data` is on CUDA).
    """

    data: Any
    units: tuple[NormalizedUnit, ...]

    def __init__(self, data: Any, units: UnitSpec, *, allow_nan: bool = False) -> None:
        if is_torch_tensor(data):
            t = data.detach()
            if t.ndim != 2 or int(t.shape[0]) < 1 or int(t.shape[1]) < 1:
                raise ValueError(
                    f"Observer data must be a non-empty 2D tensor/array (N, D), got shape {tuple(t.shape)}."
                )
            if t.is_floating_point() or t.is_complex():
                torch_mod = sys.modules["torch"]
                if bool(torch_mod.isinf(t).any()):
                    bad_cols = torch_mod.where(torch_mod.isinf(t).any(dim=0))[0].cpu().tolist()
                    raise ValueError(f"Observer 'Observer' contains +/-inf values in column(s) {bad_cols}.")
                if not allow_nan and bool(torch_mod.isnan(t).any()):
                    bad_cols = torch_mod.where(torch_mod.isnan(t).any(dim=0))[0].cpu().tolist()
                    n_bad = int(torch_mod.isnan(t).sum().item())
                    raise ValueError(
                        f"Observer 'Observer' contains {n_bad} NaN value(s) in column(s) {bad_cols}; "
                        f"all observers must be finite (or opt into `nan_policy='marginalize'`)."
                    )
            norm_units = normalize_unit_spec(units, int(t.shape[1]), "Observer")
            object.__setattr__(self, "data", t)
            object.__setattr__(self, "units", norm_units)
            return

        if _is_duck_sparse_2d(data):
            n_r, n_c = int(data.shape[0]), int(data.shape[1])
            if n_r < 1 or n_c < 1:
                raise ValueError(
                    f"Observer data must be a non-empty 2D matrix (N, D), got shape {(n_r, n_c)}."
                )
            if hasattr(data, "data"):
                nz = np.asarray(data.data)
                if nz.size > 0 and np.issubdtype(nz.dtype, np.number):
                    if np.isinf(nz).any() or (not allow_nan and np.isnan(nz).any()):
                        step = max(256, min(n_r, 16_777_216 // max(1, n_c)))
                        for s0 in range(0, n_r, step):
                            reject_nonfinite_numpy(
                                np.asarray(data[s0 : min(n_r, s0 + step)].toarray(), dtype=np.float64),
                                "Observer",
                                allow_nan=allow_nan,
                            )
            norm_units = normalize_unit_spec(units, n_c, "Observer")
            object.__setattr__(self, "data", data)
            object.__setattr__(self, "units", norm_units)
            return

        arr = np.asarray(data)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(
                f"Observer data must be a non-empty 2D array (N, D), got shape {arr.shape}."
            )
        if np.issubdtype(arr.dtype, np.number):
            reject_nonfinite_numpy(arr, "Observer", allow_nan=allow_nan)
        norm_units = normalize_unit_spec(units, arr.shape[1], "Observer")
        object.__setattr__(self, "data", arr)
        object.__setattr__(self, "units", norm_units)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.data.shape[0]), int(self.data.shape[1]))

    @property
    def unit_labels(self) -> tuple[str, ...]:
        return tuple(u.unit if isinstance(u, (Linear, Log1p, Periodic)) else u for u in self.units)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, key: Any) -> Any:
        sub = self.data[key]
        if _is_duck_sparse_2d(sub):
            if int(sub.shape[0]) < 1 or int(sub.shape[1]) < 1:
                return sub
            nz = np.asarray(sub.data) if hasattr(sub, "data") else np.empty(0)
            has_nan = bool(np.isnan(nz).any()) if (nz.size > 0 and np.issubdtype(nz.dtype, np.floating)) else False
            if isinstance(key, tuple) and len(key) == 2:
                col_units = np.asarray(self.units, dtype=object)[key[1]]
                return Observer(sub, tuple(np.atleast_1d(col_units).tolist()), allow_nan=has_nan)
            return Observer(sub, self.units, allow_nan=has_nan)
        if not (isinstance(sub, np.ndarray) or is_torch_tensor(sub)) or sub.ndim != 2:
            return sub
        if is_torch_tensor(sub):
            torch_mod = sys.modules["torch"]
            has_nan = bool(torch_mod.isnan(sub).any()) if sub.is_floating_point() else False
        else:
            has_nan = bool(np.isnan(sub).any()) if np.issubdtype(sub.dtype, np.number) else False
        if isinstance(key, tuple) and len(key) == 2:
            col_units = np.asarray(self.units, dtype=object)[key[1]]
            return Observer(sub, tuple(np.atleast_1d(col_units).tolist()), allow_nan=has_nan)
        return Observer(sub, self.units, allow_nan=has_nan)


ObserverInput = Union[np.ndarray, Observer, Any]


def serialize_unit_tuple(u_tup: tuple[NormalizedUnit, ...]) -> list[dict[str, object]]:
    """Serialize normalized channel units into JSON-compatible dicts."""
    out: list[dict[str, object]] = []
    for u in u_tup:
        if isinstance(u, Periodic):
            out.append({"t": "per", "u": u.unit, "p": float(u.period)})
        elif isinstance(u, Log1p):
            out.append({"t": "log1p", "u": u.unit, "sp": u.scale_policy, "ep": u.exposure})
        elif isinstance(u, Linear):
            out.append({"t": "lin", "u": u.unit, "sp": u.scale_policy, "ep": u.exposure})
        else:
            out.append({"t": "lin", "u": str(u)})
    return out


def deserialize_unit_tuple(items: Sequence[Mapping[str, object]]) -> tuple[NormalizedUnit, ...]:
    """Deserialize normalized channel units from JSON-compatible dicts."""
    out: list[NormalizedUnit] = []
    for it in items:
        if it["t"] == "per":
            out.append(Periodic(str(it["u"]), period=float(it["p"])))  # type: ignore[arg-type]
        elif it["t"] == "log1p":
            out.append(
                Log1p(str(it["u"]), scale_policy=str(it.get("sp", "per_channel")), exposure=str(it.get("ep", "none")))
            )
        elif str(it.get("sp", "per_channel")) != "per_channel" or str(it.get("ep", "none")) != "none":
            out.append(
                Linear(str(it["u"]), scale_policy=str(it.get("sp", "per_channel")), exposure=str(it.get("ep", "none")))
            )
        else:
            out.append(str(it["u"]))
    return tuple(out)
