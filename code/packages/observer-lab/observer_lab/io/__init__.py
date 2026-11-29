"""Multi-format data loaders, alignment engines, and dataset profilers."""

from .align import (
    AlignmentReport,
    align_tables_by_id,
    align_tables_by_row,
    align_tables_by_timestamp,
    load_files,
)
from .loaders import (
    DEFAULT_MISSING_TOKENS,
    LoadedTable,
    load_bytes,
    load_file,
    load_in_memory_table,
    probe_format_readers,
)
from .profile import (
    build_deck_from_table,
    encode_column_to_matrix,
    profile_table,
    resolve_column_patterns,
)

__all__ = [
    "AlignmentReport",
    "DEFAULT_MISSING_TOKENS",
    "LoadedTable",
    "align_tables_by_id",
    "align_tables_by_row",
    "align_tables_by_timestamp",
    "build_deck_from_table",
    "encode_column_to_matrix",
    "load_bytes",
    "load_file",
    "load_files",
    "load_in_memory_table",
    "probe_format_readers",
    "profile_table",
    "resolve_column_patterns",
]
