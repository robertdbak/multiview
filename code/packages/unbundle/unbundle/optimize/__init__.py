"""Optional Model & KV-Cache Optimization Submodule (`unbundle.optimize`).

Contains optional weight-space subspace surgery (`decompose_mixed_subspace`, `PackedMixedMatrix`,
`pack_signed_int`, `unpack_signed_int`) for shrinking LLM trunks ~4.8x while preserving protected
epistemic & shared-manifold subspaces (`(W - W_hat) U_keep = 0`). Core provenance (`unbundle.store`),
epistemic routing (`unbundle.gates`), and execution engines (`unbundle.engines`) work identically on
uncompressed FP16/BF16 models without importing or running this submodule.
"""

from .compression import (
    PackedMixedMatrix,
    decompose_mixed_subspace,
    pack_signed_int,
    unpack_signed_int,
)

__all__ = [
    "PackedMixedMatrix",
    "decompose_mixed_subspace",
    "pack_signed_int",
    "unpack_signed_int",
]
