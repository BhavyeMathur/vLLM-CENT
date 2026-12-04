"""Assign Device IR values to real memory before emitting reference commands.

This first planner uses separate contiguous allocations, with no reuse or
search. PIM tensors occupy DRAM; PNM tensors occupy Shared Buffer. Each DRAM
value also has an explicit Shared Buffer staging area for the reference
routines. DRAM row zero is reserved for the existing GEMV emitter's tiles.
"""

from dataclasses import dataclass
from itertools import pairwise
from typing import Protocol

from ..activations import ActivationKind
from ..cent import (
    CentHardwareSpec,
    CentMemoryAddress,
    CentSharedBufferAddress,
    ceil_div,
)
from ..device import CentArchitecture, DeviceSpec
from ..ir import DType, ExecutionDomain, Function, Replicate, Value
from ..ir.device import DeviceOp, PIMGemvOp
from ..runtime import CentDramRegion, CentSharedBufferRegion
from .profile import REFERENCE_TARGET_ID

__all__ = [
    "GemvPlacement",
    "PlacementPlan",
    "Planner",
    "PlanningRequest",
    "TensorPlacement",
    "baseline_plan",
    "verify_plan",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanningRequest:
    """Supply a single-rank graph and the target's capabilities and geometry.

    Attributes:
        function: Device IR function; every tensor must have a domain.
        device: CENT reference target with FP32 scalar storage.
    """

    function: Function
    device: DeviceSpec

    @property
    def hardware(self) -> CentHardwareSpec:
        """Convert byte sizes to the reference executor's FP32 scalar units.

        Integer indices also occupy reference scalar cells; this does not
        define a packed physical ABI for int64 tensors.

        Raises:
            NotImplementedError: If the architecture is not CENT or the target
                does not explicitly select software reference execution.
        """
        if self.device.target.target_id != REFERENCE_TARGET_ID:
            raise NotImplementedError(
                "select cent_reference explicitly for software reference execution"
            )
        architecture = self.device.architecture
        if not isinstance(architecture, CentArchitecture):
            raise NotImplementedError("placed reference execution requires CENT")
        return architecture.to_cent_hardware(
            DType.FP32, self.device.capabilities.function_id(ActivationKind.SIGMOID)
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorPlacement:
    """Locate one immutable tensor and its reference working copy.

    Attributes:
        value: Original Device IR value, preserving its shape and dtype.
        region: Authoritative DRAM or Shared Buffer location including padding.
        staging: Shared Buffer region used by software reference services. For
            PNM values this is exactly ``region``; DRAM values are explicitly
            read here before use and written back after production.
    """

    value: Value
    region: CentDramRegion | CentSharedBufferRegion
    staging: CentSharedBufferRegion


@dataclass(frozen=True, slots=True, kw_only=True)
class GemvPlacement:
    """Choose GEMV resources without hiding policy in instruction emission.

    Attributes:
        operation: Index of the GEMV in the Device IR operation tuple.
        channel: Channel used for temporary matrix tiles and Global Buffer input.
        bank_count: Banks used together to compute output rows. The current
            channel-wide MAC recipe requires every bank in the channel.
        accumulator: Register index holding running dot products in each bank.
        tile_width: Input values per tile, a whole number of bursts.
    """

    operation: int
    channel: int
    bank_count: int
    accumulator: int
    tile_width: int


@dataclass(frozen=True, slots=True, kw_only=True)
class PlacementPlan:
    """Record all storage and execution choices for the current reference recipe.

    Attributes:
        tensors: One allocation per input or result; currently no live aliases.
        schedule: Operation indices in execution order.
        gemvs: Explicit resource choices for every GEMV.
        workspace: Shared temporary tile buffers, reused by sequential GEMVs.

    The current recipe reserves DRAM row zero in every bank. Layout search,
    overlapping lifetimes, and tensors spanning multiple DRAM rows are future
    extensions; unsupported plans fail rather than silently changing layout.
    """

    tensors: tuple[TensorPlacement, ...]
    schedule: tuple[int, ...]
    gemvs: tuple[GemvPlacement, ...]
    workspace: CentSharedBufferRegion


class Planner(Protocol):
    """Allow a caller or optimizer to provide the same checked plan format."""

    def __call__(self, request: PlanningRequest) -> PlacementPlan:
        """Choose addresses and resources for ``request``; return a candidate plan."""
        ...


def _values(function: Function) -> tuple[Value, ...]:
    """Return ``function`` inputs followed by results in producer order."""
    return (*function.operands, *(v for op in function.operations for v in op.results))


def baseline_plan(request: PlanningRequest) -> PlacementPlan:
    """Give each tensor separate storage and keep the graph's operation order.

    Args:
        request: Device function and available geometry.

    Returns:
        Checked plan with burst-aligned storage, explicit staging, and GEMV tiles.

    Raises:
        ValueError: If the graph or allocations violate the target's limits.
        NotImplementedError: If a value needs unsupported precision or sharding.
    """
    hardware = request.hardware
    slot = 0
    dram_index = 0
    tensors: list[TensorPlacement] = []
    for value in _values(request.function):
        count = (
            ceil_div(value.type.numel, hardware.burst_length) * hardware.burst_length
        )
        staging = CentSharedBufferRegion(
            address=CentSharedBufferAddress(slot=slot), scalar_count=count
        )
        slot += count // hardware.burst_length
        region: CentDramRegion | CentSharedBufferRegion = staging
        if value.type.domain is ExecutionDomain.PIM:
            # Each bank receives rows 1, 2, ...; row zero is never persistent.
            bank = dram_index % hardware.num_banks
            row = 1 + dram_index // hardware.num_banks
            region = CentDramRegion(
                address=CentMemoryAddress(channel=0, bank=bank, row=row, column=0),
                scalar_count=count,
            )
            dram_index += 1
        tensors.append(TensorPlacement(value=value, region=region, staging=staging))
    tile_width = min(hardware.dram_columns, hardware.global_buffer_columns)
    gemvs = tuple(
        GemvPlacement(
            operation=i,
            channel=0,
            bank_count=hardware.num_banks,
            accumulator=0,
            tile_width=tile_width,
        )
        for i, op in enumerate(request.function.operations)
        if isinstance(op, PIMGemvOp)
    )
    workspace_count = (
        2 * tile_width
        + ceil_div(hardware.num_banks, hardware.burst_length) * hardware.burst_length
    )
    plan = PlacementPlan(
        tensors=tuple(tensors),
        schedule=tuple(range(len(request.function.operations))),
        gemvs=gemvs,
        workspace=CentSharedBufferRegion(
            address=CentSharedBufferAddress(slot=slot), scalar_count=workspace_count
        ),
    )
    verify_plan(request, plan)
    return plan


def verify_plan(request: PlanningRequest, plan: PlacementPlan) -> None:
    """Reject missing resources, illegal domains, overlaps, and out-of-bounds plans.

    Args:
        request: Graph and target which the candidate must implement.
        plan: Candidate from any planner, including a manual caller.

    Raises:
        ValueError: If coverage, dependencies, addresses, or capacities are invalid.
        NotImplementedError: If precision, rank placement, or an operation is unsupported.
    """
    hardware = request.hardware
    request.function.verify()
    values = _values(request.function)
    if len(plan.tensors) != len(values) or {p.value for p in plan.tensors} != set(
        values
    ):
        raise ValueError("plan must place every input and result exactly once")
    if sorted(plan.schedule) != list(range(len(request.function.operations))):
        raise ValueError("schedule must contain each operation exactly once")
    ready = set(request.function.operands)
    for index in plan.schedule:
        op = request.function.operations[index]
        if not isinstance(op, DeviceOp):
            raise ValueError("planning requires Device IR operations")
        if len(op.results) != 1:
            raise NotImplementedError(
                "placed reference recipes require one result per operation"
            )
        if not set(op.operands) <= ready:
            raise ValueError("schedule reads a value before its producer")
        reason = request.device.capabilities.why_unsupported(op)
        if reason is not None:
            raise NotImplementedError(reason)
        ready.update(op.results)
    if not set(request.function.results) <= ready:
        raise ValueError("function returns an undefined value")
    sb_ranges: list[tuple[int, int]] = []
    dram_ranges: list[tuple[tuple[int, int, int], int, int]] = []
    for placement in plan.tensors:
        value = placement.value
        if value.type.dtype not in (
            DType.FP32,
            DType.INT32,
            DType.INT64,
        ) or not isinstance(value.type.placement, Replicate):
            raise NotImplementedError(
                "reference execution supports whole FP32 tensors and integer indices on one device"
            )
        count = (
            ceil_div(value.type.numel, hardware.burst_length) * hardware.burst_length
        )
        if (
            placement.region.scalar_count != count
            or placement.staging.scalar_count != count
        ):
            raise ValueError(
                "allocation must contain the tensor plus final burst padding"
            )
        region = placement.region
        if value.type.domain is ExecutionDomain.PIM:
            if not isinstance(region, CentDramRegion):
                raise ValueError("PIM value requires DRAM storage")
            a = region.address
            if not (
                0 <= a.channel < hardware.num_channels
                and 0 <= a.bank < hardware.num_banks
                and 1 <= a.row < hardware.dram_rows
            ):
                raise ValueError(
                    "DRAM allocation out of bounds or overlaps reserved scratch row zero"
                )
            if (
                a.column % hardware.burst_length
                or a.column < 0
                or a.column + count > hardware.dram_columns
            ):
                raise ValueError(
                    "DRAM tensor must fit one row at a burst-aligned column"
                )
            key = (a.channel, a.bank, a.row)
            for old_key, lo, hi in dram_ranges:
                if key == old_key and a.column < hi and lo < a.column + count:
                    raise ValueError("DRAM allocations overlap")
            dram_ranges.append((key, a.column, a.column + count))
        elif value.type.domain is ExecutionDomain.PNM:
            if region != placement.staging:
                raise ValueError(
                    "PNM value must use its declared Shared Buffer storage"
                )
        else:
            raise ValueError("tensor lacks an execution domain")
        sb_ranges.append(
            (
                placement.staging.address.slot * hardware.burst_length,
                placement.staging.address.slot * hardware.burst_length + count,
            )
        )
    if plan.workspace.scalar_count % hardware.burst_length:
        raise ValueError("workspace must reserve complete Shared Buffer slots")
    sb_ranges.append(
        (
            plan.workspace.address.slot * hardware.burst_length,
            plan.workspace.address.slot * hardware.burst_length
            + plan.workspace.scalar_count,
        )
    )
    ordered = sorted(sb_ranges)
    if any(
        lo < 0 or hi > hardware.shared_buffer_slots * hardware.burst_length
        for lo, hi in ordered
    ):
        raise ValueError("Shared Buffer allocation exceeds capacity")
    if any(right[0] < left[1] for left, right in pairwise(ordered)):
        raise ValueError("Shared Buffer allocations overlap")
    expected = {
        i
        for i, op in enumerate(request.function.operations)
        if isinstance(op, PIMGemvOp)
    }
    if (
        len(plan.gemvs) != len(expected)
        or {g.operation for g in plan.gemvs} != expected
    ):
        raise ValueError("each GEMV needs exactly one resource assignment")
    for g in plan.gemvs:
        if not (
            0 <= g.channel < hardware.num_channels
            and g.bank_count == hardware.num_banks
            and 0 <= g.accumulator < hardware.accumulator_slots_per_bank
        ):
            raise ValueError(
                "GEMV requires a valid channel/register and every bank in that channel"
            )
        if (
            not (
                0
                < g.tile_width
                <= min(hardware.dram_columns, hardware.global_buffer_columns)
            )
            or g.tile_width % hardware.burst_length
        ):
            raise ValueError(
                "GEMV tile must fit a row and Global Buffer in whole bursts"
            )
        needed = (
            2 * g.tile_width
            + ceil_div(g.bank_count, hardware.burst_length) * hardware.burst_length
        )
        if plan.workspace.scalar_count < needed:
            raise ValueError("GEMV workspace is too small")
