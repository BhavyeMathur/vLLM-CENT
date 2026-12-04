"""Describe selecting embedding-table rows with integer token IDs."""

from dataclasses import dataclass

from ..base import Operation
from ..types import DType, Replicate, TensorType

__all__ = ["EmbeddingOp"]


@dataclass(frozen=True, eq=False, slots=True)
class EmbeddingOp(Operation):
    """Replace each token ID with the corresponding row of a weight table.

    Attributes:
        operands: Integer token IDs followed by a floating-point table with
            shape ``(vocabulary_size, hidden_size)``. Both tensors must be
            replicated. Runtime execution must reject IDs outside the table.
        name_hint: Optional readable name for the resulting hidden states.
    """

    NAME = "aloi.embedding"
    NUM_OPERANDS = 2

    def infer_result_types(self) -> tuple[TensorType, ...]:
        """Append the table's row width to the token-ID shape.

        Returns:
            One activation type, with the table's element type.

        Raises:
            ValueError: If IDs are not integers, the table is not a matrix
                of floating-point values, or either operand is sharded.
        """
        indices, table = (value.type for value in self.operands)
        if indices.dtype not in (DType.INT32, DType.INT64):
            raise ValueError("embedding token IDs must use int32 or int64")
        if len(table.shape) != 2 or table.dtype not in (
            DType.FP32,
            DType.FP16,
            DType.BF16,
        ):
            raise ValueError("embedding table must be a floating-point matrix")
        if not all(isinstance(t.placement, Replicate) for t in (indices, table)):
            raise ValueError("embedding currently requires replicated operands")
        axes = (*indices.axes, table.axes[-1]) if indices.axes and table.axes else ()
        return (
            TensorType(
                shape=(*indices.shape, table.shape[-1]), dtype=table.dtype, axes=axes
            ),
        )
