"""Distributed / vocabulary-sharded sparsemax.

Thin alias module re-exporting the implementation from
:mod:`entmax.sharded` for callers that prefer the ``entmax.distributed``
import path.
"""

from .sharded import (
    ShardedSparsemax,
    SparsemaxSharded,
    DistributedSparsemax,
    sharded_sparsemax,
    sharded_sparsemax_parts,
    sparsemax_sharded,
    distributed_sparsemax,
)

__all__ = [
    "ShardedSparsemax",
    "SparsemaxSharded",
    "DistributedSparsemax",
    "sharded_sparsemax",
    "sharded_sparsemax_parts",
    "sparsemax_sharded",
    "distributed_sparsemax",
]
