"""Execute tensor reference commands against explicit Shared Buffer storage.

Every command snapshots its inputs and returns proposed writes. The existing
executor commits those writes only after the complete command succeeds. This
module uses scalar Python arithmetic, never a PyTorch or NumPy fallback.
"""

from math import exp, isfinite, isnan, sqrt
from typing import TYPE_CHECKING

from ..cent.tensor_reference import (
    BinaryFunction,
    ReductionFunction,
    ReferenceBinary,
    ReferenceCacheWrite,
    ReferenceEmbedding,
    ReferenceExp,
    ReferenceGqaQK,
    ReferenceGqaSV,
    ReferenceRmsNorm,
    ReferenceRowBroadcast,
    ReferenceRowReduction,
    TensorReferenceInstruction,
)
from .effects import _InstructionEffects
from .kernels import _KernelArithmeticError

if TYPE_CHECKING:
    from .reference import _ReferenceContext

__all__: list[str] = []


def _indices(values: tuple[float, ...], limit: int) -> tuple[int, ...]:
    """Validate scalar indices before using any of them to select a row.

    Args:
        values: Stored numerical indices; fractional and nonfinite values fail.
        limit: Exclusive upper bound for every index.

    Returns:
        Integer indices in the same order.

    Raises:
        ValueError: If any index falls outside ``[0, limit)`` or is not integral.
    """
    if any(
        not isfinite(value) or value != int(value) or not 0 <= value < limit
        for value in values
    ):
        raise ValueError(f"indices must be integers in [0, {limit})")
    return tuple(int(value) for value in values)


def _embedding(i: ReferenceEmbedding, context: _ReferenceContext) -> tuple[float, ...]:
    """Gather table rows after checking every token ID.

    Args:
        i: Buffers and embedding table dimensions.
        context: Snapshot reader; copied values are not converted again.

    Returns:
        Embedding rows flattened in token order.
    """
    indices = _indices(context.read(i.indices, i.index_count), i.vocabulary_size)
    weights = context.read(i.weights, i.vocabulary_size * i.width)
    return tuple(
        value
        for index in indices
        for value in weights[index * i.width : (index + 1) * i.width]
    )


def _cache_write(
    i: ReferenceCacheWrite, context: _ReferenceContext
) -> tuple[float, ...]:
    """Replace selected token blocks in a snapshot of the whole original cache.

    Args:
        i: Cache, replacement tensor, positions, and their dimensions.
        context: Snapshot reader used before constructing the destination write.

    Returns:
        Updated cache, with untouched positions preserved exactly.
    """
    token_width = i.head_count * i.head_dim
    cache = list(context.read(i.cache, i.batch_count * i.context_count * token_width))
    new = context.read(i.new, i.batch_count * i.token_count * token_width)
    positions = _indices(
        context.read(i.positions, i.batch_count * i.token_count), i.context_count
    )
    # A token is one contiguous block of all its KV heads. The batch offset
    # must be included separately in the new tensor and the longer cache.
    for batch in range(i.batch_count):
        for token in range(i.token_count):
            index = batch * i.token_count + token
            source = index * token_width
            destination = (batch * i.context_count + positions[index]) * token_width
            cache[destination : destination + token_width] = new[
                source : source + token_width
            ]
    return tuple(cache)


def _qk(i: ReferenceGqaQK, context: _ReferenceContext) -> tuple[float, ...]:
    """Compute scaled grouped dot products while preserving token-first order.

    Args:
        i: Query and key buffers, head grouping, and scale.
        context: Snapshot reader and arithmetic policy.

    Returns:
        Scores ordered by batch, query token, query head, then cached position.
    """
    query = context.read(
        i.query, i.batch_count * i.query_count * i.query_heads * i.head_dim
    )
    key = context.read(i.key, i.batch_count * i.context_count * i.kv_heads * i.head_dim)
    numeric = context.state.numeric
    scale = numeric.store(i.scale)
    group = i.query_heads // i.kv_heads
    # Consecutive groups of query heads share one KV head. Cache tokens
    # precede heads in memory, so the head is not a contiguous whole matrix.
    results: list[float] = []
    for batch in range(i.batch_count):
        for token in range(i.query_count):
            for head in range(i.query_heads):
                query_start = (
                    (batch * i.query_count + token) * i.query_heads + head
                ) * i.head_dim
                for position in range(i.context_count):
                    key_start = (
                        (batch * i.context_count + position) * i.kv_heads
                        + head // group
                    ) * i.head_dim
                    total = numeric.store(0.0)
                    for component in range(i.head_dim):
                        total = numeric.add(
                            total,
                            numeric.multiply(
                                query[query_start + component],
                                key[key_start + component],
                            ),
                        )
                    results.append(numeric.multiply(total, scale))
    return tuple(results)


def _sv(i: ReferenceGqaSV, context: _ReferenceContext) -> tuple[float, ...]:
    """Compute each output component by summing over cached positions.

    Args:
        i: Probability and value buffers and their head grouping.
        context: Snapshot reader and arithmetic policy.

    Returns:
        Vectors ordered by batch, query token, query head, then head component.
    """
    probabilities = context.read(
        i.probabilities, i.batch_count * i.query_count * i.query_heads * i.context_count
    )
    values = context.read(
        i.value, i.batch_count * i.context_count * i.kv_heads * i.head_dim
    )
    numeric = context.state.numeric
    group = i.query_heads // i.kv_heads
    results: list[float] = []
    for batch in range(i.batch_count):
        for token in range(i.query_count):
            for head in range(i.query_heads):
                score_start = (
                    (batch * i.query_count + token) * i.query_heads + head
                ) * i.context_count
                for component in range(i.head_dim):
                    total = numeric.store(0.0)
                    for position in range(i.context_count):
                        value_index = (
                            (batch * i.context_count + position) * i.kv_heads
                            + head // group
                        ) * i.head_dim + component
                        total = numeric.add(
                            total,
                            numeric.multiply(
                                probabilities[score_start + position],
                                values[value_index],
                            ),
                        )
                    results.append(total)
    return tuple(results)


def _reduce(i: ReferenceRowReduction, context: _ReferenceContext) -> tuple[float, ...]:
    """Reduce each logical row without including tensor padding.

    Args:
        i: Row dimensions and reduction choice.
        context: Snapshot reader and arithmetic policy.

    Returns:
        One stored scalar per input row.
    """
    source = context.read(i.source, i.row_count * i.row_width)
    numeric = context.state.numeric
    results: list[float] = []
    for start in range(0, len(source), i.row_width):
        row = source[start : start + i.row_width]
        if i.function is ReductionFunction.MAX:
            # Python max can hide a NaN that is not first. Tensor maxima
            # propagate it regardless of its position in the row.
            results.append(next((value for value in row if isnan(value)), max(row)))
        else:
            total = numeric.store(0.0)
            for value in row:
                total = numeric.add(total, value)
            results.append(total)
    return tuple(results)


def _binary(i: ReferenceBinary, context: _ReferenceContext) -> tuple[float, ...]:
    """Read both vectors before computing paired arithmetic.

    Args:
        i: Input/output buffers, element count, and arithmetic choice.
        context: Snapshot reader and arithmetic policy.

    Returns:
        Stored results, one per input pair.
    """
    left = context.read(i.left, i.value_count)
    right = context.read(i.right, i.value_count)
    numeric = context.state.numeric
    values: list[float] = []
    for a, b in zip(left, right, strict=True):
        if i.function is BinaryFunction.ADD:
            value = numeric.add(a, b)
        elif i.function is BinaryFunction.MULTIPLY:
            value = numeric.multiply(a, b)
        elif i.function is BinaryFunction.SUBTRACT:
            value = numeric.store(a - b)
        else:
            value = numeric.store(a / b)
        values.append(value)
    return tuple(values)


def _rms_norm(i: ReferenceRmsNorm, context: _ReferenceContext) -> tuple[float, ...]:
    """Normalize independent rows and optionally apply their learned scale.

    Args:
        i: Input and optional weight buffers, dimensions, and epsilon.
        context: Snapshot reader and arithmetic policy.

    Returns:
        Stored normalized values in original row order.
    """
    source = context.read(i.source, i.row_count * i.row_width)
    weights = context.read(i.scale, i.row_width) if i.scale is not None else None
    numeric = context.state.numeric
    results: list[float] = []
    for start in range(0, len(source), i.row_width):
        row = source[start : start + i.row_width]
        total = numeric.store(0.0)
        for value in row:
            total = numeric.add(total, numeric.multiply(value, value))
        factor = numeric.store(1.0 / sqrt(total / i.row_width + i.epsilon))
        for component, value in enumerate(row):
            result = numeric.multiply(value, factor)
            if weights is not None:
                result = numeric.multiply(result, weights[component])
            results.append(result)
    return tuple(results)


def _prepare_tensor_reference(
    instruction: TensorReferenceInstruction, context: _ReferenceContext
) -> _InstructionEffects:
    """Prepare one complete tensor write, or fail without mutating any memory.

    Args:
        instruction: Validated command with explicit Shared Buffer addresses.
        context: Input snapshot helper and simulator numeric policy.

    Returns:
        All recorded reads and one padded destination write.

    Raises:
        _KernelArithmeticError: If indexing or arithmetic fails for any element.
        TypeError: If the instruction has no tensor service implementation.
    """
    i = instruction
    try:
        if isinstance(i, ReferenceEmbedding):
            values = _embedding(i, context)
        elif isinstance(i, ReferenceCacheWrite):
            values = _cache_write(i, context)
        elif isinstance(i, ReferenceGqaQK):
            values = _qk(i, context)
        elif isinstance(i, ReferenceGqaSV):
            values = _sv(i, context)
        elif isinstance(i, ReferenceRowReduction):
            values = _reduce(i, context)
        elif isinstance(i, ReferenceRowBroadcast):
            values = tuple(
                value
                for value in context.read(i.source, i.value_count)
                for _ in range(i.row_width)
            )
        elif isinstance(i, ReferenceBinary):
            values = _binary(i, context)
        elif isinstance(i, ReferenceExp):
            values = tuple(
                context.state.numeric.store(exp(value))
                for value in context.read(i.source, i.value_count)
            )
        elif isinstance(i, ReferenceRmsNorm):
            values = _rms_norm(i, context)
        else:
            raise TypeError("unsupported tensor reference instruction")
        return context.finish(i.destination, values)
    except (ValueError, ArithmeticError) as error:
        raise _KernelArithmeticError(str(error), location=i.destination) from error
