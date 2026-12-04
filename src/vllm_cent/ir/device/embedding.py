"""Place embedding-table row selection in the PIM storage domain.

This is a reference row-selection operation, not a claim that AiM has a
native embedding instruction. The executable target must implement the
indexed reads or reject this operation.
"""

from dataclasses import dataclass

from ..semantic.embedding import EmbeddingOp
from .domain import _PIMOp

__all__ = ["PIMEmbeddingOp"]


@dataclass(frozen=True, eq=False, slots=True)
class PIMEmbeddingOp(_PIMOp, EmbeddingOp):
    """Read table rows in PIM using integer IDs transferred to that domain."""

    NAME = "pim.embedding"
