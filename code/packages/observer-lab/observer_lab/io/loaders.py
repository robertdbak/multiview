"""Multi-format scientific data loaders (.csv, .tsv, .parquet, .xlsx, .npz, .npy, .pt, .h5, .h5ad)."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_MISSING_TOKENS = frozenset(
    {"", "na", "n/a", "nan", "<na>", "nat", "null", "none", "inf", "-inf", ".", "-", "--", "<lod", "nd", "n.d.", "missing"}
)


@dataclass
class LoadedTable:
    """Normalized in-memory representation of a single scientific data file."""

    source_name: str
    n_rows: int
    arrays: dict[str, np.ndarray]
    column_types: dict[str, str] = field(default_factory=dict)   # numeric | timestamp | categorical | id | matrix
    channel_names: dict[str, list[str]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _try_parse_iso_timestamp(val: str) -> float | None:
    s = val.strip()
    if len(s) < 8 or not any(ch in s for ch in ("-", "/", "T", ":")):
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    except ValueError:
        pass
    for fmt in ("%Y/%m/%d %H:%M:%S", "%Y/%m/%d", "%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            return float(dt.timestamp())
        except ValueError:
            continue
    return None


def _parse_column_strings(
    raw_vals: list[str],
    *,
    missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS,
    sentinel_numbers: tuple[float, ...] = (),
) -> tuple[np.ndarray, str]:
    """Parse a list of raw string cells into a typed 1D array (`numeric`, `timestamp`, `categorical`, `id`)."""
    n = len(raw_vals)
    non_missing = [v.strip() for v in raw_vals if v.strip().lower() not in missing_tokens]
    if not non_missing:
        return np.full(n, np.nan, dtype=np.float64), "numeric"

    # 1. Try numeric first (fast path)
    num_out = np.full(n, np.nan, dtype=np.float64)
    numeric_ok = True
    for i, raw in enumerate(raw_vals):
        s = raw.strip()
        if s.lower() in missing_tokens:
            continue
        try:
            v = float(s)
            if sentinel_numbers and any(abs(v - sn) <= 1e-12 for sn in sentinel_numbers):
                num_out[i] = np.nan
            else:
                num_out[i] = v
        except ValueError:
            numeric_ok = False
            break
    if numeric_ok:
        return num_out, "numeric"

    # 2. Try ISO / datetime timestamps
    ts_probe = _try_parse_iso_timestamp(non_missing[0])
    if ts_probe is not None:
        ts_out = np.full(n, np.nan, dtype=np.float64)
        ts_ok = True
        for i, raw in enumerate(raw_vals):
            s = raw.strip()
            if s.lower() in missing_tokens:
                continue
            parsed = _try_parse_iso_timestamp(s)
            if parsed is None:
                ts_ok = False
                break
            ts_out[i] = parsed
        if ts_ok:
            return ts_out, "timestamp"

    # 3. String / categorical or unique sample ID
    clean_str = np.array([v.strip() for v in raw_vals], dtype=object)
    uniq_count = len(set(non_missing))
    col_type = "id" if (n >= 8 and uniq_count >= int(0.95 * len(non_missing))) else "categorical"
    return clean_str, col_type


def _detect_delimiter(sample_lines: list[str], filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".tsv"):
        return "\t"
    joined = "\n".join(sample_lines[:20])
    counts = {d: joined.count(d) for d in (",", "\t", ";")}
    best = max(counts, key=lambda d: counts[d])
    return best if counts[best] > 0 else ","


def _load_delimited_bytes(
    filename: str,
    payload: bytes,
    *,
    delimiter: str | None = None,
    missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS,
    sentinel_numbers: tuple[float, ...] = (),
) -> LoadedTable:
    text = payload.decode("utf-8-sig", errors="replace")
    raw_lines = text.splitlines()
    # Skip leading instrument comment/metadata lines starting with '#' or blank lines
    meta_comments: list[str] = []
    data_lines: list[str] = []
    header_seen = False
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if not header_seen and stripped.startswith("#"):
            meta_comments.append(stripped.lstrip("#").strip())
            continue
        header_seen = True
        data_lines.append(line)

    if len(data_lines) < 2:
        raise ValueError(f"File {filename!r} must contain a header row and at least 1 data row.")

    delim = delimiter or _detect_delimiter(data_lines, filename)
    reader = csv.reader(io.StringIO("\n".join(data_lines)), delimiter=delim)
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if len(rows) < 2:
        raise ValueError(f"File {filename!r} had no parseable data rows.")

    headers: list[str] = []
    seen_h: dict[str, int] = {}
    for i, h in enumerate(rows[0]):
        base = h.strip() or f"col_{i}"
        if base in seen_h:
            seen_h[base] += 1
            headers.append(f"{base}_{seen_h[base]}")
        else:
            seen_h[base] = 0
            headers.append(base)

    data_rows = rows[1:]
    n_rows = len(data_rows)
    arrays: dict[str, np.ndarray] = {}
    col_types: dict[str, str] = {}
    for j, col_name in enumerate(headers):
        raw_vals = [r[j] if j < len(r) else "" for r in data_rows]
        arr, ctype = _parse_column_strings(
            raw_vals, missing_tokens=missing_tokens, sentinel_numbers=sentinel_numbers
        )
        arrays[col_name] = arr
        col_types[col_name] = ctype

    return LoadedTable(
        source_name=filename,
        n_rows=n_rows,
        arrays=arrays,
        column_types=col_types,
        metadata={"delimiter": delim, "comments": meta_comments[:10]},
    )


def _load_parquet_bytes(filename: str, payload: bytes) -> LoadedTable:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Reading .parquet files requires optional dependency `pyarrow`. "
            "Install with: pip install 'observer-lab[tabular]'"
        ) from exc

    table = pq.read_table(io.BytesIO(payload))
    n_rows = int(table.num_rows)
    arrays: dict[str, np.ndarray] = {}
    col_types: dict[str, str] = {}
    for col_name in table.column_names:
        col = table[col_name]
        raw = col.to_pylist()
        if any(isinstance(v, (list, tuple, np.ndarray)) for v in raw if v is not None):
            # Nested vector/embedding column in Parquet (common in HF/bio datasets)
            mat = np.asarray(raw, dtype=np.float64)
            if mat.ndim == 2:
                arrays[col_name] = mat
                col_types[col_name] = "matrix"
                continue
        if all(v is None or isinstance(v, (int, float, bool, np.number)) for v in raw):
            arr = np.array([np.nan if v is None else float(v) for v in raw], dtype=np.float64)
            arrays[col_name] = arr
            col_types[col_name] = "numeric"
        elif any(isinstance(v, datetime) for v in raw if v is not None):
            arr = np.array(
                [
                    np.nan
                    if v is None
                    else (
                        v.replace(tzinfo=timezone.utc).timestamp()
                        if v.tzinfo is None
                        else v.timestamp()
                    )
                    for v in raw
                ],
                dtype=np.float64,
            )
            arrays[col_name] = arr
            col_types[col_name] = "timestamp"
        else:
            str_vals = ["" if v is None else str(v) for v in raw]
            arr, ctype = _parse_column_strings(str_vals)
            arrays[col_name] = arr
            col_types[col_name] = ctype

    return LoadedTable(source_name=filename, n_rows=n_rows, arrays=arrays, column_types=col_types)


def _load_excel_bytes(filename: str, payload: bytes, *, sheet: str | int = 0) -> LoadedTable:
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError(
            "Reading .xlsx files requires optional dependency `openpyxl`. "
            "Install with: pip install 'observer-lab[tabular]'"
        ) from exc

    wb = openpyxl.load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    try:
        ws = wb.worksheets[sheet] if isinstance(sheet, int) else wb[sheet]
        raw_rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()

    rows = [list(r) for r in raw_rows if any(c is not None and str(c).strip() != "" for c in r)]
    if len(rows) < 2:
        raise ValueError(f"Excel sheet in {filename!r} must have header + at least 1 data row.")
    headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
    data_rows = rows[1:]
    n_rows = len(data_rows)
    arrays: dict[str, np.ndarray] = {}
    col_types: dict[str, str] = {}
    for j, col_name in enumerate(headers):
        col_vals = [r[j] if j < len(r) else None for r in data_rows]
        if any(isinstance(v, datetime) for v in col_vals if v is not None):
            arr = np.array(
                [
                    np.nan
                    if v is None
                    else (
                        v.replace(tzinfo=timezone.utc).timestamp()
                        if v.tzinfo is None
                        else v.timestamp()
                    )
                    for v in col_vals
                ],
                dtype=np.float64,
            )
            arrays[col_name] = arr
            col_types[col_name] = "timestamp"
        else:
            str_vals = ["" if v is None else str(v) for v in col_vals]
            arr, ctype = _parse_column_strings(str_vals)
            arrays[col_name] = arr
            col_types[col_name] = ctype

    return LoadedTable(
        source_name=filename,
        n_rows=n_rows,
        arrays=arrays,
        column_types=col_types,
        metadata={"sheet": sheet},
    )


def _load_npz_or_npy_bytes(filename: str, payload: bytes) -> LoadedTable:
    lower = filename.lower()
    if lower.endswith(".npy"):
        arr = np.load(io.BytesIO(payload), allow_pickle=False)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D array in {filename!r}, got shape {arr.shape}.")
        stem = Path(filename).stem
        out_arr = arr.astype(np.float64) if arr.dtype.kind in ("i", "u", "f", "b") else arr.astype(object)
        return LoadedTable(
            source_name=filename,
            n_rows=int(out_arr.shape[0]),
            arrays={stem: out_arr},
            column_types={stem: "matrix" if out_arr.shape[1] > 1 else "numeric"},
        )

    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        arrays: dict[str, np.ndarray] = {}
        col_types: dict[str, str] = {}
        row_counts: list[int] = []
        for key in archive.files:
            arr = np.asarray(archive[key])
            if arr.ndim not in (1, 2) or arr.shape[0] == 0:
                continue
            row_counts.append(int(arr.shape[0]))
            if arr.dtype.kind in ("i", "u", "f", "b"):
                out = arr.astype(np.float64) if arr.dtype.kind == "f" else arr
                ctype = "matrix" if (arr.ndim == 2 and arr.shape[1] > 1) else "numeric"
            else:
                out = arr.astype(str).astype(object)
                ctype = "categorical"
            arrays[key] = out
            col_types[key] = ctype

    if not arrays:
        raise ValueError(f"Archive {filename!r} contains no 1D/2D arrays.")
    # Keep arrays matching the dominant row count (skips 1D metadata vectors like var_names of length D != N)
    vals, counts = np.unique(row_counts, return_counts=True)
    dominant_n = int(vals[int(np.argmax(counts))])
    kept = {k: v for k, v in arrays.items() if v.shape[0] == dominant_n}
    kept_types = {k: col_types[k] for k in kept}
    return LoadedTable(
        source_name=filename,
        n_rows=dominant_n,
        arrays=kept,
        column_types=kept_types,
        metadata={"skipped_mismatched_keys": [k for k in arrays if k not in kept]},
    )


def _decode_h5_dataset(ds: Any) -> np.ndarray:
    arr = ds[()]
    if isinstance(arr, np.ndarray) and arr.dtype.kind in ("S", "O"):
        return np.array(
            [v.decode("utf-8", errors="replace") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in arr.ravel()],
            dtype=object,
        ).reshape(arr.shape)
    return np.asarray(arr)


_NORMALIZED_H5AD_VARIANT_RE = re.compile(
    r"(^normalized$|^log_cp|lognorm|log1p|^clr$|tfidf|^scaled$|^zscore|corrected_counts|"
    r"^x_pca$|^x_umap$|^x_tsne$|^x_svd$|^x_lsi$|^pca$|^umap$|^tsne$|_nosink$)",
    re.IGNORECASE,
)


def _read_h5_anndata_matrix(
    node: Any,
    *,
    max_dense_cols: int | None = None,
    keep_sparse: bool | str = "auto",
) -> Any | None:
    """Read dense dataset or AnnData CSR/CSC sparse group (keeping large matrices as CSR when `keep_sparse` allows)."""
    import h5py

    if isinstance(node, h5py.Dataset):
        arr = np.asarray(node[()])
        if arr.ndim == 1:
            return arr.astype(np.float64)
        if arr.ndim == 2:
            if max_dense_cols is not None and arr.shape[1] > max_dense_cols:
                return arr[:, :max_dense_cols].astype(np.float64)
            return arr.astype(np.float64)
        return None

    if isinstance(node, h5py.Group) and {"data", "indices", "indptr"}.issubset(set(node.keys())):
        enc = str(node.attrs.get("encoding-type", "csr_matrix"))
        shape = tuple(int(x) for x in node.attrs.get("shape", (0, 0)))
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            return None
        n_rows, n_cols = shape
        data = np.asarray(node["data"][()], dtype=np.float64)
        indices = np.asarray(node["indices"][()], dtype=np.int64)
        indptr = np.asarray(node["indptr"][()], dtype=np.int64)

        try:
            from scipy import sparse

            sp = (
                sparse.csc_matrix((data, indices, indptr), shape=shape)
                if "csc" in enc
                else sparse.csr_matrix((data, indices, indptr), shape=shape)
            )
            if max_dense_cols is not None and n_cols > max_dense_cols:
                sp = sp[:, :max_dense_cols]
                n_cols = int(sp.shape[1])
            want_sparse = (keep_sparse is True) or (
                keep_sparse == "auto" and ((n_cols >= 64 and n_rows * n_cols > 100_000) or n_rows * n_cols > 25_000_000)
            )
            if want_sparse:
                return sp.tocsr()
            return np.asarray(sp.toarray(), dtype=np.float64)
        except ImportError as exc:
            if max_dense_cols is not None and n_cols > max_dense_cols:
                raise ImportError(
                    "Sparse .h5ad column subsetting requires scipy. Install with: pip install 'observer-lab[bio]'"
                ) from exc
            dense = np.zeros((n_rows, n_cols), dtype=np.float64)
            if "csc" in enc:
                for c in range(n_cols):
                    s0, s1 = indptr[c], indptr[c + 1]
                    dense[indices[s0:s1], c] = data[s0:s1]
            else:
                for r in range(n_rows):
                    s0, s1 = indptr[r], indptr[r + 1]
                    dense[r, indices[s0:s1]] = data[s0:s1]
            return dense
    return None


def _load_hdf5_or_h5ad_handle(
    filename: str,
    hf_source: Any,
    *,
    max_dense_cols: int | None = None,
    keep_sparse: bool | str = "auto",
) -> LoadedTable:
    """Load OpenProblems.bio AnnData (.h5ad) or general HDF5 (.h5) from a file path or BytesIO without copying file bytes."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading .h5ad / .h5 files requires optional dependency `h5py`. "
            "Install with: pip install 'observer-lab[bio]'"
        ) from exc

    arrays: dict[str, Any] = {}
    col_types: dict[str, str] = {}
    channel_names: dict[str, list[str]] = {}
    dropped_variants: list[str] = []
    meta: dict[str, Any] = {"format": "anndata_h5ad" if filename.lower().endswith(".h5ad") else "hdf5"}

    with h5py.File(hf_source, "r") as hf:
        is_anndata = any(k in hf for k in ("obs", "obsm", "X", "layers"))
        if is_anndata:
            n_rows: int | None = None
            var_names: list[str] | None = None
            if "var" in hf and isinstance(hf["var"], h5py.Group):
                for idx_key in ("_index", "gene_ids", "feature_name", "name"):
                    if idx_key in hf["var"] and isinstance(hf["var"][idx_key], h5py.Dataset):
                        var_names = [str(x) for x in _decode_h5_dataset(hf["var"][idx_key]).ravel()]
                        break

            has_raw_counts_layer = "layers" in hf and isinstance(hf["layers"], h5py.Group) and "counts" in hf["layers"]

            # 1. Primary expression / modality matrix X (dropped if layers/counts exists and X is a normalized variant)
            if "X" in hf:
                x_mat = _read_h5_anndata_matrix(hf["X"], max_dense_cols=max_dense_cols, keep_sparse=keep_sparse)
                if x_mat is not None and x_mat.ndim == 2:
                    n_rows = int(x_mat.shape[0])
                    x_vals = x_mat.data if hasattr(x_mat, "tocsr") else x_mat
                    fin_x = x_vals[np.isfinite(x_vals)]
                    x_has_frac = fin_x.size > 0 and bool(np.any(np.abs(fin_x - np.round(fin_x)) > 1e-6))
                    if has_raw_counts_layer and x_has_frac:
                        dropped_variants.append("X")
                    else:
                        arrays["X"] = x_mat
                        col_types["X"] = "matrix"
                        if var_names and len(var_names) == x_mat.shape[1]:
                            channel_names["X"] = var_names

            # 2. obsm/* — drop PCA/UMAP/tSNE/SVD/nosink pre-reduced or normalized variants
            if "obsm" in hf and isinstance(hf["obsm"], h5py.Group):
                for key in hf["obsm"].keys():
                    if _NORMALIZED_H5AD_VARIANT_RE.search(str(key)):
                        dropped_variants.append(f"obsm/{key}")
                        continue
                    mat = _read_h5_anndata_matrix(hf["obsm"][key], max_dense_cols=max_dense_cols, keep_sparse=keep_sparse)
                    if mat is not None and mat.ndim in (1, 2):
                        if n_rows is None:
                            n_rows = int(mat.shape[0])
                        if mat.shape[0] == n_rows:
                            arrays[f"obsm/{key}"] = mat
                            col_types[f"obsm/{key}"] = "matrix" if (mat.ndim == 2 and mat.shape[1] > 1) else "numeric"

            # 3. layers/* — keep raw counts / unnormalized layers; drop normalized/lognorm/clr/tfidf variants
            if "layers" in hf and isinstance(hf["layers"], h5py.Group):
                for key in hf["layers"].keys():
                    if _NORMALIZED_H5AD_VARIANT_RE.search(str(key)):
                        dropped_variants.append(f"layers/{key}")
                        continue
                    mat = _read_h5_anndata_matrix(hf["layers"][key], max_dense_cols=max_dense_cols, keep_sparse=keep_sparse)
                    if mat is not None and mat.ndim == 2:
                        if n_rows is None:
                            n_rows = int(mat.shape[0])
                        if mat.shape[0] == n_rows:
                            arrays[f"layers/{key}"] = mat
                            col_types[f"layers/{key}"] = "matrix"
                            if var_names and len(var_names) == mat.shape[1]:
                                channel_names[f"layers/{key}"] = var_names

            # 4. obs/* metadata (batch, donor_id, cell_type, sm_name, condition, _index)
            if "obs" in hf and isinstance(hf["obs"], h5py.Group):
                obs_grp = hf["obs"]
                for key in obs_grp.keys():
                    if key == "__categories":
                        continue
                    node = obs_grp[key]
                    col_arr: np.ndarray | None = None
                    if isinstance(node, h5py.Group) and "codes" in node and "categories" in node:
                        codes = np.asarray(node["codes"][()], dtype=np.int64)
                        cats = _decode_h5_dataset(node["categories"])
                        col_arr = np.array(
                            [str(cats[c]) if 0 <= c < len(cats) else "" for c in codes], dtype=object
                        )
                    elif isinstance(node, h5py.Dataset):
                        raw = _decode_h5_dataset(node)
                        if raw.ndim == 1:
                            if (
                                raw.dtype.kind in ("i", "u")
                                and "__categories" in obs_grp
                                and key in obs_grp["__categories"]
                            ):
                                cats = _decode_h5_dataset(obs_grp["__categories"][key])
                                col_arr = np.array(
                                    [str(cats[c]) if 0 <= c < len(cats) else "" for c in raw], dtype=object
                                )
                            else:
                                col_arr = raw
                    if col_arr is not None:
                        if n_rows is None:
                            n_rows = int(col_arr.shape[0])
                        if col_arr.shape[0] == n_rows:
                            out_name = "obs_id" if key == "_index" else f"obs/{key}"
                            if col_arr.dtype.kind in ("i", "u", "f", "b"):
                                arrays[out_name] = col_arr.astype(np.float64) if col_arr.dtype.kind == "f" else col_arr
                                col_types[out_name] = "numeric"
                            else:
                                arrays[out_name] = col_arr.astype(object)
                                col_types[out_name] = "id" if key == "_index" else "categorical"

            if dropped_variants:
                meta["dropped_normalized_variants"] = dropped_variants
            if not arrays or n_rows is None:
                raise ValueError(f"AnnData file {filename!r} contained no readable X/obsm/layers/obs arrays.")
            return LoadedTable(
                source_name=filename,
                n_rows=n_rows,
                arrays=arrays,
                column_types=col_types,
                channel_names=channel_names,
                metadata=meta,
            )

        # Generic HDF5 file: collect top-level and 1-level-nested datasets with matching row count
        found: dict[str, np.ndarray] = {}

        def _visit(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset) and obj.ndim in (1, 2) and obj.shape[0] > 0:
                arr = _decode_h5_dataset(obj)
                found[name] = arr

        hf.visititems(_visit)
        if not found:
            raise ValueError(f"HDF5 file {filename!r} contains no 1D/2D datasets.")
        counts_r = [int(v.shape[0]) for v in found.values()]
        vals, cnts = np.unique(counts_r, return_counts=True)
        dom_n = int(vals[int(np.argmax(cnts))])
        for k, arr in found.items():
            if arr.shape[0] != dom_n:
                continue
            if arr.dtype.kind in ("i", "u", "f", "b"):
                arrays[k] = arr.astype(np.float64) if arr.dtype.kind == "f" else arr
                col_types[k] = "matrix" if (arr.ndim == 2 and arr.shape[1] > 1) else "numeric"
            else:
                arrays[k] = arr.astype(object)
                col_types[k] = "categorical"
        return LoadedTable(source_name=filename, n_rows=dom_n, arrays=arrays, column_types=col_types, metadata=meta)


def _load_torch_bytes(filename: str, payload: bytes) -> LoadedTable:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "Reading .pt/.pth embedding files requires optional dependency `torch`. "
            "Install with: pip install 'observer-lab[embeddings]'"
        ) from exc

    obj = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    arrays: dict[str, np.ndarray] = {}
    col_types: dict[str, str] = {}
    if isinstance(obj, torch.Tensor):
        arr = obj.detach().cpu().numpy()
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"Expected 1D/2D tensor in {filename!r}, got shape {arr.shape}.")
        stem = Path(filename).stem
        arrays[stem] = arr.astype(np.float64)
        col_types[stem] = "matrix" if arr.shape[1] > 1 else "numeric"
        return LoadedTable(source_name=filename, n_rows=int(arr.shape[0]), arrays=arrays, column_types=col_types)

    if isinstance(obj, dict):
        counts_r: list[int] = []
        raw_map: dict[str, np.ndarray] = {}
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                arr = v.detach().cpu().numpy()
            elif isinstance(v, np.ndarray):
                arr = v
            else:
                continue
            if arr.ndim in (1, 2) and arr.shape[0] > 0:
                raw_map[str(k)] = arr
                counts_r.append(int(arr.shape[0]))
        if not raw_map:
            raise ValueError(f"Torch file {filename!r} contains no 1D/2D tensors.")
        vals, cnts = np.unique(counts_r, return_counts=True)
        dom_n = int(vals[int(np.argmax(cnts))])
        for k, arr in raw_map.items():
            if arr.shape[0] != dom_n:
                continue
            arrays[k] = arr.astype(np.float64) if arr.dtype.kind in ("i", "u", "f", "b") else arr.astype(object)
            col_types[k] = "matrix" if (arr.ndim == 2 and arr.shape[1] > 1) else "numeric"
        return LoadedTable(source_name=filename, n_rows=dom_n, arrays=arrays, column_types=col_types)

    raise ValueError(f"Unsupported .pt payload type {type(obj).__name__} in {filename!r}.")


def load_bytes(
    filename: str,
    payload: bytes,
    *,
    delimiter: str | None = None,
    sheet: str | int = 0,
    missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS,
    sentinel_numbers: tuple[float, ...] = (),
    max_dense_cols: int | None = None,
    keep_sparse: bool | str = "auto",
) -> LoadedTable:
    """Parse any supported scientific dataset file from raw bytes into a ``LoadedTable``."""
    lower = filename.lower()
    if lower.endswith((".csv", ".tsv", ".txt")):
        return _load_delimited_bytes(
            filename,
            payload,
            delimiter=delimiter,
            missing_tokens=missing_tokens,
            sentinel_numbers=sentinel_numbers,
        )
    if lower.endswith(".parquet") or lower.endswith(".pq"):
        return _load_parquet_bytes(filename, payload)
    if lower.endswith((".xlsx", ".xlsm")):
        return _load_excel_bytes(filename, payload, sheet=sheet)
    if lower.endswith((".npz", ".npy")):
        return _load_npz_or_npy_bytes(filename, payload)
    if lower.endswith((".h5ad", ".h5", ".hdf5")):
        return _load_hdf5_or_h5ad_handle(
            filename, io.BytesIO(payload), max_dense_cols=max_dense_cols, keep_sparse=keep_sparse
        )
    if lower.endswith((".pt", ".pth")):
        return _load_torch_bytes(filename, payload)
    raise ValueError(
        f"Unsupported file format for {filename!r}. "
        "Supported: .csv, .tsv, .parquet, .xlsx, .npz, .npy, .h5ad, .h5, .pt"
    )


def load_file(path: str | Path, **kwargs: Any) -> LoadedTable:
    """Load any supported scientific dataset file from disk (opening HDF5/AnnData directly without copying bytes)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Dataset file not found: {p}")
    lower = p.name.lower()
    if lower.endswith((".h5ad", ".h5", ".hdf5")):
        return _load_hdf5_or_h5ad_handle(
            p.name,
            p,
            max_dense_cols=kwargs.get("max_dense_cols"),
            keep_sparse=kwargs.get("keep_sparse", "auto"),
        )
    return load_bytes(p.name, p.read_bytes(), **kwargs)


def load_in_memory_table(obj: Any, *, name: str = "in_memory_study", keep_sparse: bool | str = "auto") -> LoadedTable:
    """Convert an in-memory `pandas.DataFrame`, `polars.DataFrame`, or `anndata.AnnData` into a `LoadedTable`."""
    # 1. anndata.AnnData (duck-typed without importing anndata)
    if hasattr(obj, "obs") and hasattr(obj, "var") and hasattr(obj, "obsm") and hasattr(obj, "layers"):
        n_rows = int(obj.shape[0])
        arrays: dict[str, Any] = {}
        col_types: dict[str, str] = {}
        ch_names: dict[str, list[str]] = {}
        var_names = [str(v) for v in getattr(obj, "var_names", [])]
        has_counts = "counts" in obj.layers

        def _coerce_mat(m: Any) -> Any:
            if hasattr(m, "tocsr"):
                want_sp = (keep_sparse is True) or (
                    keep_sparse == "auto" and ((m.shape[1] >= 64 and m.shape[0] * m.shape[1] > 100_000) or m.shape[0] * m.shape[1] > 25_000_000)
                )
                if want_sp:
                    sp = m.tocsr()
                    if sp.dtype != np.float64:
                        sp = sp.astype(np.float64)
                    return sp
                return np.asarray(m.toarray(), dtype=np.float64)
            return np.asarray(m, dtype=np.float64)

        if getattr(obj, "X", None) is not None:
            xm = _coerce_mat(obj.X)
            xv = xm.data if hasattr(xm, "tocsr") else xm
            fin = xv[np.isfinite(xv)]
            has_frac = fin.size > 0 and bool(np.any(np.abs(fin - np.round(fin)) > 1e-6))
            if not (has_counts and has_frac):
                arrays["X"] = xm
                col_types["X"] = "matrix"
                if len(var_names) == xm.shape[1]:
                    ch_names["X"] = var_names

        for k in obj.obsm.keys():
            if _NORMALIZED_H5AD_VARIANT_RE.search(str(k)):
                continue
            om = _coerce_mat(obj.obsm[k])
            if om.ndim in (1, 2) and om.shape[0] == n_rows:
                arrays[f"obsm/{k}"] = om
                col_types[f"obsm/{k}"] = "matrix" if (om.ndim == 2 and om.shape[1] > 1) else "numeric"

        for k in obj.layers.keys():
            if _NORMALIZED_H5AD_VARIANT_RE.search(str(k)):
                continue
            lm = _coerce_mat(obj.layers[k])
            if lm.ndim == 2 and lm.shape[0] == n_rows:
                arrays[f"layers/{k}"] = lm
                col_types[f"layers/{k}"] = "matrix"
                if len(var_names) == lm.shape[1]:
                    ch_names[f"layers/{k}"] = var_names

        obs_idx = getattr(obj, "obs_names", None)
        if obs_idx is not None and len(obs_idx) == n_rows:
            arrays["obs_id"] = np.array([str(x) for x in obs_idx], dtype=object)
            col_types["obs_id"] = "id"

        obs_df = obj.obs
        for col in getattr(obs_df, "columns", []):
            vals = obs_df[col].to_numpy() if hasattr(obs_df[col], "to_numpy") else np.asarray(obs_df[col])
            out_nm = f"obs/{col}"
            if vals.dtype.kind in ("i", "u", "f", "b"):
                arrays[out_nm] = vals.astype(np.float64) if vals.dtype.kind == "f" else vals
                col_types[out_nm] = "numeric"
            else:
                arrays[out_nm] = np.array(["" if v is None else str(v) for v in vals], dtype=object)
                col_types[out_nm] = "categorical"

        return LoadedTable(
            source_name=name,
            n_rows=n_rows,
            arrays=arrays,
            column_types=col_types,
            channel_names=ch_names,
            metadata={"format": "anndata_in_memory"},
        )

    # 2. pandas.DataFrame or polars.DataFrame
    cols_iter = list(getattr(obj, "columns", []))
    if cols_iter and (hasattr(obj, "dtypes") or hasattr(obj, "schema")):
        arrays = {}
        col_types = {}
        n_rows = int(len(obj))
        def _is_missing_cell(v: Any) -> bool:
            if v is None:
                return True
            if isinstance(v, (float, np.floating)):
                return bool(np.isnan(v))
            tname = type(v).__name__
            if tname in ("NAType", "NaTType"):
                return True
            return False

        for col in cols_iter:
            s = obj[col]
            raw_list = s.to_list() if hasattr(s, "to_list") else list(s)
            if all(
                _is_missing_cell(v) or isinstance(v, (int, float, bool, np.number, np.bool_))
                for v in raw_list
            ):
                arrays[str(col)] = np.array(
                    [np.nan if _is_missing_cell(v) else float(v) for v in raw_list],
                    dtype=np.float64,
                )
                col_types[str(col)] = "numeric"
            else:
                str_vals = [
                    "" if _is_missing_cell(v) else str(v)
                    for v in raw_list
                ]
                arr, ctype = _parse_column_strings(str_vals)
                arrays[str(col)] = arr
                col_types[str(col)] = ctype
        return LoadedTable(
            source_name=name,
            n_rows=n_rows,
            arrays=arrays,
            column_types=col_types,
            metadata={"format": "dataframe_in_memory"},
        )

    raise TypeError(
        f"Unsupported in-memory table type {type(obj).__name__!r}; expected pandas/polars DataFrame or anndata.AnnData."
    )


def probe_format_readers() -> dict[str, bool]:
    """Check which optional scientific file format readers are available in the current environment."""
    out: dict[str, bool] = {"csv_tsv": True, "npz_npy": True}
    for key, modname in (
        ("parquet", "pyarrow"),
        ("excel", "openpyxl"),
        ("hdf5_h5ad", "h5py"),
        ("scipy_sparse", "scipy"),
        ("torch_pt", "torch"),
    ):
        try:
            __import__(modname)
            out[key] = True
        except ImportError:
            out[key] = False
    return out
