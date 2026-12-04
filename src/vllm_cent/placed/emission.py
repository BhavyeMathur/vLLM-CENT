"""Turn an explicit placement plan into existing CENT and reference commands.

DRAM reads and writes implement the Device IR's domain crossings. Matrix
products reuse the existing tiled MAC emitter. Other operations use named
software reference services; they have no invented physical encoding.
"""

from math import prod

from ..cent import CentProgram, ReadSingleBank, WriteSingleBank
from ..cent.instructions import CentInstruction
from ..cent.reference import (
    ReferenceActivation,
    ReferenceCopy,
    ReferenceRotaryEmbedding,
    ReferenceSoftmax,
)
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
)
from ..ir import Operation, Value, value_names
from ..ir.device import (
    DeviceBroadcastOp,
    DeviceCopyOp,
    DeviceTransferOp,
    ViewOp,
    PIMEmbeddingOp,
    PIMCacheWriteOp,
    PIMGemvOp,
    PIMQKOp,
    PIMSVOp,
    PNMActivationOp,
    PNMAddOp,
    PNMDivOp,
    PNMExpOp,
    PNMMaxOp,
    PNMMulOp,
    PNMRMSNormOp,
    PNMRopeOp,
    PNMSoftmaxOp,
    PNMSubOp,
    PNMSumOp,
)
from ..pipeline.reference_codegen import LinearCommand, _LinearBuffers, _emit_linear
from ..runtime import (
    CentDramRegion,
    CentExecutable,
    CentExecutionManifest,
    CentInputBinding,
    CentOutputBinding,
)
from .planning import (
    GemvPlacement,
    PlacementPlan,
    PlanningRequest,
    TensorPlacement,
    verify_plan,
)

__all__ = ["emit_placed"]


def _load(placement: TensorPlacement, burst: int) -> tuple[CentInstruction, ...]:
    """Read ``placement`` into staging if it is DRAM; ``burst`` is lanes per slot."""
    if isinstance(placement.region, CentDramRegion):
        return (
            ReadSingleBank(
                address=placement.region.address,
                operation_size=placement.region.scalar_count // burst,
                destination=placement.staging.address,
            ),
        )
    return ()


def _store(placement: TensorPlacement, burst: int) -> tuple[CentInstruction, ...]:
    """Commit ``placement`` staging to DRAM; ``burst`` is lanes per slot."""
    if isinstance(placement.region, CentDramRegion):
        return (
            WriteSingleBank(
                address=placement.region.address,
                operation_size=placement.region.scalar_count // burst,
                source=placement.staging.address,
            ),
        )
    return ()


def _gemv(
    op: PIMGemvOp,
    request: PlanningRequest,
    plan: PlacementPlan,
    resources: GemvPlacement,
    placements: dict[Value, TensorPlacement],
) -> tuple[CentInstruction, ...]:
    """Emit MAC tiles for ``op`` using exactly the supplied resources and buffers.

    Args:
        op: Matrix product, with input then output-major weights.
        request: Target geometry and source graph.
        plan: Reserved scratch workspace.
        resources: Channel, banks, tile width, and accumulator chosen by the planner.
        placements: Locations for the graph's values.

    Returns:
        Existing tiled GEMV instructions including zero-filled tails and readback.

    Raises:
        NotImplementedError: If the operation includes a bias.
    """
    if len(op.operands) != 2:
        raise NotImplementedError("placed GEMV currently requires bias-free linear")
    x, w = op.operands
    output = op.results[0]
    command = LinearCommand(
        source="input",
        weights="weights",
        destination="output",
        input_width=x.type.shape[-1],
        output_width=w.type.shape[0],
        batch_count=prod(x.type.shape[:-1]),
        accumulation_register=resources.accumulator,
        tile_width=resources.tile_width,
        channel=resources.channel,
        bank_count=resources.bank_count,
        operation=op.name_hint or op.NAME,
    )
    return _emit_linear(
        command,
        request.hardware,
        _LinearBuffers(
            source=placements[x].staging.address,
            weights=placements[w].staging.address,
            destination=placements[output].staging.address,
            workspace=plan.workspace.address,
        ),
    )


def _tensor_command(
    op: Operation, placements: dict[Value, TensorPlacement]
) -> CentInstruction:
    """Select a software reference instruction for a non-GEMV device operation.

    Args:
        op: Checked Device IR calculation or transfer.
        placements: Explicit addresses for every operand and result.

    Returns:
        One address-based instruction; data movement to staging is emitted separately.

    Raises:
        NotImplementedError: If there is no complete implementation for ``op``.
    """
    inputs = tuple(placements[v].staging.address for v in op.operands)
    result = op.results[0]
    destination = placements[result].staging.address
    count = result.type.numel
    x = op.operands[0].type
    if isinstance(op, (DeviceTransferOp, DeviceCopyOp, ViewOp)):
        return ReferenceCopy(
            source=inputs[0],
            destination=destination,
            source_offset=0,
            value_count=count,
            destination_count=count,
        )
    if isinstance(op, PIMEmbeddingOp):
        table = op.operands[1].type
        return ReferenceEmbedding(
            indices=inputs[0],
            weights=inputs[1],
            destination=destination,
            index_count=x.numel,
            vocabulary_size=table.shape[0],
            width=table.shape[1],
        )
    if isinstance(op, PIMCacheWriteOp):
        b, c, h, d = x.shape
        return ReferenceCacheWrite(
            cache=inputs[0],
            new=inputs[1],
            positions=inputs[2],
            destination=destination,
            batch_count=b,
            context_count=c,
            token_count=op.operands[1].type.shape[1],
            head_count=h,
            head_dim=d,
        )
    if isinstance(op, PIMQKOp):
        b, t, h, d = x.shape
        _, c, kv, _ = op.operands[1].type.shape
        return ReferenceGqaQK(
            query=inputs[0],
            key=inputs[1],
            destination=destination,
            batch_count=b,
            query_count=t,
            context_count=c,
            query_heads=h,
            kv_heads=kv,
            head_dim=d,
            scale=op.scale,
        )
    if isinstance(op, PIMSVOp):
        b, t, h, c = x.shape
        _, _, kv, d = op.operands[1].type.shape
        return ReferenceGqaSV(
            probabilities=inputs[0],
            value=inputs[1],
            destination=destination,
            batch_count=b,
            query_count=t,
            context_count=c,
            query_heads=h,
            kv_heads=kv,
            head_dim=d,
        )
    if isinstance(op, PNMRopeOp):
        return ReferenceRotaryEmbedding(
            source=inputs[0],
            positions=inputs[1],
            table=inputs[2],
            destination=destination,
            token_count=prod(x.shape[:-2]),
            head_count=x.shape[-2],
            head_dim=x.shape[-1],
            rotary_dim=op.operands[2].type.shape[1],
            position_count=op.operands[2].type.shape[0],
            is_neox_style=op.is_neox_style,
        )
    if isinstance(op, PNMRMSNormOp):
        return ReferenceRmsNorm(
            source=inputs[0],
            scale=inputs[1] if len(inputs) == 2 else None,
            destination=destination,
            row_count=prod(x.shape[:-1]),
            row_width=x.shape[-1],
            epsilon=op.eps if op.eps is not None else 2.0**-23,
        )
    if isinstance(op, PNMActivationOp):
        return ReferenceActivation(
            source=inputs[0],
            destination=destination,
            value_count=count,
            function=op.function,
        )
    if isinstance(op, PNMSoftmaxOp):
        return ReferenceSoftmax(
            source=inputs[0],
            destination=destination,
            row_count=prod(x.shape[:-1]),
            row_width=x.shape[-1],
        )
    if isinstance(op, (PNMMaxOp, PNMSumOp)):
        return ReferenceRowReduction(
            source=inputs[0],
            destination=destination,
            row_count=count,
            row_width=x.shape[-1],
            function=ReductionFunction.MAX
            if isinstance(op, PNMMaxOp)
            else ReductionFunction.SUM,
        )
    if isinstance(op, DeviceBroadcastOp):
        return ReferenceRowBroadcast(
            source=inputs[0],
            destination=destination,
            value_count=x.numel,
            row_width=op.size,
        )
    if isinstance(op, PNMExpOp):
        return ReferenceExp(
            source=inputs[0], destination=destination, value_count=count
        )
    for cls, function in (
        (PNMAddOp, BinaryFunction.ADD),
        (PNMSubOp, BinaryFunction.SUBTRACT),
        (PNMMulOp, BinaryFunction.MULTIPLY),
        (PNMDivOp, BinaryFunction.DIVIDE),
    ):
        if isinstance(op, cls):
            return ReferenceBinary(
                left=inputs[0],
                right=inputs[1],
                destination=destination,
                value_count=count,
                function=function,
            )
    raise NotImplementedError(f"no placed reference implementation for {op.NAME}")


def emit_placed(request: PlanningRequest, plan: PlacementPlan) -> CentExecutable:
    """Verify a plan, emit its operations, and bind inputs and outputs to storage.

    Args:
        request: Device graph and target description.
        plan: Planner-selected allocations and resources, retained unchanged.

    Returns:
        Executable accepted by the existing functional simulator.

    Raises:
        ValueError: If placements or resulting instructions violate hardware limits.
        NotImplementedError: If any requested operation lacks a complete implementation.
    """
    verify_plan(request, plan)
    placements = {p.value: p for p in plan.tensors}
    resources = {g.operation: g for g in plan.gemvs}
    instructions: list[CentInstruction] = []
    burst = request.hardware.burst_length
    for index in plan.schedule:
        op = request.function.operations[index]
        for value in op.operands:
            instructions.extend(_load(placements[value], burst))
        if isinstance(op, PIMGemvOp):
            instructions.extend(_gemv(op, request, plan, resources[index], placements))
        else:
            instructions.append(_tensor_command(op, placements))
        for value in op.results:
            instructions.extend(_store(placements[value], burst))
    names = value_names(request.function)
    manifest = CentExecutionManifest(
        inputs=tuple(
            CentInputBinding(name=names[v], region=placements[v].region)
            for v in request.function.operands
        ),
        outputs=tuple(
            CentOutputBinding(name=names[v], region=placements[v].region)
            for v in request.function.results
        ),
    )
    return CentExecutable(
        program=CentProgram(
            hardware=request.hardware, instructions=tuple(instructions)
        ),
        manifest=manifest,
    )
