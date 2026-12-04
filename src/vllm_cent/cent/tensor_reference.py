"""Describe tensor reference services with explicit buffers and dimensions.

These commands execute in the functional simulator. They have no physical
CENT encoding; staging tensors into their buffers remains the compiler's job.
All tensor elements are flattened with the last dimension varying fastest.
"""

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from typing import ClassVar

from .hardware import CentHardwareSpec
from .instructions.address import CentSharedBufferAddress
from .instructions.base import ReferenceOpcode
from .reference import ReferenceInstruction

__all__ = [
    "BinaryFunction",
    "ReductionFunction",
    "ReferenceBinary",
    "ReferenceCacheWrite",
    "ReferenceEmbedding",
    "ReferenceExp",
    "ReferenceGqaQK",
    "ReferenceGqaSV",
    "ReferenceRmsNorm",
    "ReferenceRowBroadcast",
    "ReferenceRowReduction",
    "TensorReferenceInstruction",
]


class BinaryFunction(Enum):
    """Select addition, subtraction, multiplication, or division of paired values."""

    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"


class ReductionFunction(Enum):
    """Select the SUM of a row or its MAX value."""

    SUM = "sum"
    MAX = "max"


class TensorReferenceInstruction(ReferenceInstruction):
    """Mark tensor services handled by the separate tensor reference executor.

    Attributes:
        destination: Shared Buffer start receiving the service's complete output.
    """

    destination: CentSharedBufferAddress


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceEmbedding(TensorReferenceInstruction):
    """Look up one weight-table row for every token ID.

    Attributes:
        indices: Buffer of integer token IDs stored as numerical scalars.
        weights: Buffer of ``[vocabulary_size, width]`` table values.
        destination: Buffer receiving ``[index_count, width]`` embeddings.
        index_count: Number of token IDs to read.
        vocabulary_size: Number of available table rows.
        width: Number of values in each embedding row.
    """

    indices: CentSharedBufferAddress
    weights: CentSharedBufferAddress
    destination: CentSharedBufferAddress
    index_count: int
    vocabulary_size: int
    width: int
    OPCODE: ClassVar[ReferenceOpcode] = ReferenceOpcode.EMBEDDING


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceCacheWrite(TensorReferenceInstruction):
    """Copy a cache and replace positions with this step's keys or values.

    The original cache is read completely before any write. Repeated positions
    within one batch use the final token's values, in token order.

    Attributes:
        cache: Original ``[batch, context, heads, head_dim]`` cache buffer.
        new: ``[batch, tokens, heads, head_dim]`` replacement values.
        positions: ``[batch, tokens]`` integer positions within each cache.
        destination: Buffer receiving the complete updated cache.
        batch_count: Independent sequences.
        context_count: Positions allocated in each cache.
        token_count: New tokens per sequence.
        head_count: Key/value heads per token.
        head_dim: Values in each head.
    """

    cache: CentSharedBufferAddress
    new: CentSharedBufferAddress
    positions: CentSharedBufferAddress
    destination: CentSharedBufferAddress
    batch_count: int
    context_count: int
    token_count: int
    head_count: int
    head_dim: int
    OPCODE: ClassVar[ReferenceOpcode] = ReferenceOpcode.CACHE_WRITE


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceGqaQK(TensorReferenceInstruction):
    """Compute scaled query/key dot products in token-first tensor order.

    Query head ``h`` reads KV head ``h // (query_heads // kv_heads)``.
    This service applies no mask; an additive mask is a separate operation.

    Attributes:
        query: Buffer with shape ``[batch, query, query_heads, head_dim]``.
        key: Buffer with shape ``[batch, context, kv_heads, head_dim]``.
        destination: Scores with shape ``[batch, query, query_heads, context]``.
        batch_count: Independent sequences.
        query_count: Query tokens per sequence.
        context_count: Cached key positions per sequence.
        query_heads: Query heads per token.
        kv_heads: Key heads shared by consecutive groups of query heads.
        head_dim: Values summed in each dot product.
        scale: Factor multiplied into each completed dot product.
    """

    query: CentSharedBufferAddress
    key: CentSharedBufferAddress
    destination: CentSharedBufferAddress
    batch_count: int
    query_count: int
    context_count: int
    query_heads: int
    kv_heads: int
    head_dim: int
    scale: float
    OPCODE: ClassVar[ReferenceOpcode] = ReferenceOpcode.GQA_QK


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceGqaSV(TensorReferenceInstruction):
    """Sum cached values weighted by each query head's probabilities.

    Attributes:
        probabilities: Buffer shaped ``[batch, query, query_heads, context]``.
        value: Buffer shaped ``[batch, context, kv_heads, head_dim]``.
        destination: Output shaped ``[batch, query, query_heads, head_dim]``.
        batch_count: Independent sequences.
        query_count: Query tokens per sequence.
        context_count: Cached value positions per sequence.
        query_heads: Query heads per token.
        kv_heads: Value heads shared by consecutive groups of query heads.
        head_dim: Values returned per head.
    """

    probabilities: CentSharedBufferAddress
    value: CentSharedBufferAddress
    destination: CentSharedBufferAddress
    batch_count: int
    query_count: int
    context_count: int
    query_heads: int
    kv_heads: int
    head_dim: int
    OPCODE: ClassVar[ReferenceOpcode] = ReferenceOpcode.GQA_SV


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceRowReduction(TensorReferenceInstruction):
    """Combine each consecutive input row into one output value.

    Attributes:
        source: Buffer containing ``row_count`` consecutive rows.
        destination: Buffer receiving one value per row.
        row_count: Number of independent rows.
        row_width: Logical values in each row, excluding padding.
        function: Whether to sum each row or select its maximum.
    """

    source: CentSharedBufferAddress
    destination: CentSharedBufferAddress
    row_count: int
    row_width: int
    function: ReductionFunction
    OPCODE: ClassVar[ReferenceOpcode] = ReferenceOpcode.ROW_REDUCTION


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceRowBroadcast(TensorReferenceInstruction):
    """Repeat each source scalar into one consecutive output row.

    Attributes:
        source: Buffer containing ``value_count`` scalar values.
        destination: Buffer receiving ``value_count * row_width`` scalars.
        value_count: Number of input values, hence output rows.
        row_width: Number of copies of each input value.
    """

    source: CentSharedBufferAddress
    destination: CentSharedBufferAddress
    value_count: int
    row_width: int
    OPCODE: ClassVar[ReferenceOpcode] = ReferenceOpcode.ROW_BROADCAST


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceBinary(TensorReferenceInstruction):
    """Apply one binary arithmetic operation to equally sized vectors.

    Attributes:
        left: Buffer of first operands.
        right: Buffer of second operands.
        destination: Buffer receiving one result per operand pair.
        value_count: Logical values read from each input and written.
        function: Arithmetic to apply, with operand order preserved.
    """

    left: CentSharedBufferAddress
    right: CentSharedBufferAddress
    destination: CentSharedBufferAddress
    value_count: int
    function: BinaryFunction
    OPCODE: ClassVar[ReferenceOpcode] = ReferenceOpcode.BINARY


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceExp(TensorReferenceInstruction):
    """Exponentiate every scalar in a logical vector.

    Attributes:
        source: Buffer of exponent arguments.
        destination: Buffer receiving exponentials.
        value_count: Logical number of values, excluding padding.
    """

    source: CentSharedBufferAddress
    destination: CentSharedBufferAddress
    value_count: int
    OPCODE: ClassVar[ReferenceOpcode] = ReferenceOpcode.TENSOR_EXP


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceRmsNorm(TensorReferenceInstruction):
    """Normalize each row by its root mean square, with optional learned weights.

    Attributes:
        source: Buffer of consecutive input rows.
        scale: Optional ``row_width`` learned weights shared by every row.
        destination: Buffer receiving normalized rows in input order.
        row_count: Independent rows to normalize.
        row_width: Values in each row; padding never contributes to the mean.
        epsilon: Positive constant added to the mean square before taking its root.
    """

    source: CentSharedBufferAddress
    scale: CentSharedBufferAddress | None
    destination: CentSharedBufferAddress
    row_count: int
    row_width: int
    epsilon: float
    OPCODE: ClassVar[ReferenceOpcode] = ReferenceOpcode.TENSOR_RMS_NORM


def _validate_tensor_reference(
    instruction: TensorReferenceInstruction, hardware: CentHardwareSpec
) -> None:
    """Check dimensions and every buffer before a reference command executes.

    Args:
        instruction: Typed tensor service whose operands need validation.
        hardware: Shared Buffer capacity and the scalar count per slot.

    Raises:
        ValueError: If dimensions, head grouping, parameters, or buffer spans fail.
        TypeError: If the instruction has no registered tensor implementation.
    """

    def span(address: CentSharedBufferAddress, count: int) -> None:
        """Reject empty buffers or a padded span beyond Shared Buffer capacity."""
        if (
            count < 1
            or address.slot < 0
            or (
                address.slot
                + (count + hardware.burst_length - 1) // hardware.burst_length
                > hardware.shared_buffer_slots
            )
        ):
            raise ValueError("tensor reference buffer exceeds Shared Buffer capacity")

    def positive(*dimensions: int) -> None:
        """Require every logical dimension to contain at least one element."""
        if any(value < 1 for value in dimensions):
            raise ValueError("tensor reference dimensions must be positive")

    i = instruction
    if isinstance(i, ReferenceEmbedding):
        positive(i.index_count, i.vocabulary_size, i.width)
        span(i.indices, i.index_count)
        span(i.weights, i.vocabulary_size * i.width)
        span(i.destination, i.index_count * i.width)
    elif isinstance(i, ReferenceCacheWrite):
        positive(
            i.batch_count, i.context_count, i.token_count, i.head_count, i.head_dim
        )
        count = i.batch_count * i.context_count * i.head_count * i.head_dim
        span(i.cache, count)
        span(i.destination, count)
        span(i.new, i.batch_count * i.token_count * i.head_count * i.head_dim)
        span(i.positions, i.batch_count * i.token_count)
    elif isinstance(i, (ReferenceGqaQK, ReferenceGqaSV)):
        positive(
            i.batch_count,
            i.query_count,
            i.context_count,
            i.query_heads,
            i.kv_heads,
            i.head_dim,
        )
        if i.query_heads % i.kv_heads:
            raise ValueError("query heads must form whole groups over KV heads")
        vectors = i.batch_count * i.query_count * i.query_heads * i.head_dim
        scores = i.batch_count * i.query_count * i.query_heads * i.context_count
        cache = i.batch_count * i.context_count * i.kv_heads * i.head_dim
        if isinstance(i, ReferenceGqaQK):
            if not isfinite(i.scale) or i.scale <= 0:
                raise ValueError("QK scale must be finite and positive")
            span(i.query, vectors)
            span(i.key, cache)
            span(i.destination, scores)
        else:
            span(i.probabilities, scores)
            span(i.value, cache)
            span(i.destination, vectors)
    elif isinstance(i, (ReferenceRowReduction, ReferenceRmsNorm)):
        positive(i.row_count, i.row_width)
        span(i.source, i.row_count * i.row_width)
        span(
            i.destination,
            i.row_count
            if isinstance(i, ReferenceRowReduction)
            else i.row_count * i.row_width,
        )
        if isinstance(i, ReferenceRmsNorm):
            if not isfinite(i.epsilon) or i.epsilon <= 0:
                raise ValueError("RMSNorm epsilon must be finite and positive")
            if i.scale is not None:
                span(i.scale, i.row_width)
        elif i.function not in (ReductionFunction.SUM, ReductionFunction.MAX):
            raise ValueError("unsupported row reduction")
    elif isinstance(i, ReferenceRowBroadcast):
        positive(i.value_count, i.row_width)
        span(i.source, i.value_count)
        span(i.destination, i.value_count * i.row_width)
    elif isinstance(i, ReferenceBinary):
        span(i.left, i.value_count)
        span(i.right, i.value_count)
        span(i.destination, i.value_count)
        if i.function not in tuple(BinaryFunction):
            raise ValueError("unsupported binary arithmetic")
    elif isinstance(i, ReferenceExp):
        span(i.source, i.value_count)
        span(i.destination, i.value_count)
    else:
        raise TypeError("unsupported tensor reference instruction")
