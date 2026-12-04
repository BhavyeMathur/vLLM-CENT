"""Reject manual placement plans that cannot safely execute the declared graph."""

import unittest
from dataclasses import replace

from vllm_cent.cent import CentSharedBufferAddress
from vllm_cent.ir import DType, Function, LinearOp, TensorRole, TensorType, Value
from vllm_cent.legalize import LowerToDevice
from vllm_cent.placed import (
    PlacementPlan,
    PlanningRequest,
    baseline_plan,
    reference_device,
    verify_plan,
)
from vllm_cent.runtime import CentDramRegion


def projection_request() -> PlanningRequest:
    """Build a small linear graph with transfers around its PIM computation."""
    x = Value(name="x", type=TensorType(shape=(3,), dtype=DType.FP32))
    weights = Value(
        name="weights",
        type=TensorType(shape=(2, 3), dtype=DType.FP32, role=TensorRole.WEIGHT),
    )
    operation = LinearOp(operands=(x, weights), name_hint="projection")
    semantic = Function(
        name="projection",
        operands=(x, weights),
        operations=(operation,),
        results=operation.results,
    )
    device = reference_device()
    return PlanningRequest(
        function=LowerToDevice(device).run_on_function(semantic),
        device=device,
    )


class PlacedValidationTests(unittest.TestCase):
    """Manual planners must obey the same constraints as the baseline planner."""

    def setUp(self) -> None:
        """Create a valid plan to change one decision at a time."""
        self.request = projection_request()
        self.plan = baseline_plan(self.request)

    def reject(self, candidate: PlacementPlan, message: str) -> None:
        """Check that a candidate fails for the intended constraint."""
        with self.assertRaisesRegex(ValueError, message):
            verify_plan(self.request, candidate)

    def test_partial_bank_gemv_is_rejected(self) -> None:
        """MAC and accumulator readback operate on every bank of their channel."""
        resources = replace(self.plan.gemvs[0], bank_count=1)
        self.reject(replace(self.plan, gemvs=(resources,)), "every bank")

    def test_duplicate_or_missing_value_allocations_are_rejected(self) -> None:
        """A repeated value cannot hide an omitted allocation through set checks."""
        tensors = (self.plan.tensors[0], self.plan.tensors[0], *self.plan.tensors[2:])
        self.reject(replace(self.plan, tensors=tensors), "every input and result")

    def test_duplicate_source_definition_is_rejected(self) -> None:
        """A malformed graph cannot redefine the same result in two operations."""
        graph = self.request.function
        malformed = replace(graph, operations=(*graph.operations, graph.operations[-1]))
        with self.assertRaisesRegex(ValueError, "duplicate SSA"):
            verify_plan(replace(self.request, function=malformed), self.plan)

    def test_duplicate_source_argument_is_rejected(self) -> None:
        """Repeated argument objects must fail before constructing memory bindings."""
        graph = self.request.function
        malformed = replace(graph, operands=(*graph.operands, graph.operands[0]))
        with self.assertRaisesRegex(ValueError, "lists argument"):
            verify_plan(replace(self.request, function=malformed), self.plan)

    def test_dependency_and_schedule_coverage_are_checked(self) -> None:
        """A producer must execute before its readers, exactly once."""
        self.reject(
            replace(self.plan, schedule=self.plan.schedule[::-1]), "before its producer"
        )
        self.reject(
            replace(self.plan, schedule=(0,) * len(self.plan.schedule)),
            "each operation",
        )

    def test_authoritative_dram_regions_cannot_overlap(self) -> None:
        """Separate staging buffers do not make overlapping live DRAM safe."""
        indices = [
            i
            for i, p in enumerate(self.plan.tensors)
            if isinstance(p.region, CentDramRegion)
        ]
        first, second = indices[:2]
        tensors = list(self.plan.tensors)
        first_region = tensors[first].region
        second_region = tensors[second].region
        self.assertIsInstance(first_region, CentDramRegion)
        self.assertIsInstance(second_region, CentDramRegion)
        tensors[second] = replace(
            tensors[second], region=replace(second_region, address=first_region.address)
        )
        self.reject(
            replace(self.plan, tensors=tuple(tensors)), "DRAM allocations overlap"
        )

    def test_dram_column_alignment_and_row_capacity_are_checked(self) -> None:
        """Transfers require whole bursts within one physical DRAM row."""
        index = next(
            i
            for i, p in enumerate(self.plan.tensors)
            if isinstance(p.region, CentDramRegion)
        )
        original = self.plan.tensors[index]
        for column in (1, self.request.hardware.dram_columns):
            tensors = list(self.plan.tensors)
            tensors[index] = replace(
                original,
                region=replace(
                    original.region,
                    address=replace(original.region.address, column=column),
                ),
            )
            self.reject(replace(self.plan, tensors=tuple(tensors)), "fit one row")

    def test_workspace_size_alignment_and_capacity_are_checked(self) -> None:
        """GEMV may only write into complete reserved scratch slots."""
        workspace = self.plan.workspace
        self.reject(
            replace(self.plan, workspace=replace(workspace, scalar_count=1)),
            "complete Shared Buffer slots",
        )
        self.reject(
            replace(
                self.plan,
                workspace=replace(
                    workspace, scalar_count=self.request.hardware.burst_length
                ),
            ),
            "workspace is too small",
        )
        self.reject(
            replace(
                self.plan,
                workspace=replace(
                    workspace,
                    address=CentSharedBufferAddress(
                        slot=self.request.hardware.shared_buffer_slots
                    ),
                ),
            ),
            "exceeds capacity",
        )

    def test_gemv_tiles_fit_both_memories(self) -> None:
        """A tile can fit DRAM but still exceed the smaller Global Buffer."""
        resources = replace(
            self.plan.gemvs[0], tile_width=self.request.hardware.dram_columns
        )
        self.reject(replace(self.plan, gemvs=(resources,)), "Global Buffer")
