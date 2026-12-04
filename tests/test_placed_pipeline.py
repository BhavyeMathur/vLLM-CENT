"""Check explicit placement and Device IR execution independently of Llama."""

import unittest
from dataclasses import replace

from vllm_cent.ir import DType, Function, LinearOp, TensorRole, TensorType, Value
from vllm_cent.legalize import LowerToDevice
from vllm_cent.placed import (
    PlanningRequest,
    baseline_plan,
    compile_device,
    reference_device,
    verify_plan,
)
from vllm_cent.runtime import CentNamedScalars


class PlacedPipelineTests(unittest.TestCase):
    """Exercise a real PIM transfer/GEMV path and reject corrupt placements."""

    def graph(self) -> Function:
        """Return a two-output projection whose weights start in DRAM."""
        x = Value(name="x", type=TensorType(shape=(3,), dtype=DType.FP32))
        w = Value(
            name="w",
            type=TensorType(shape=(2, 3), dtype=DType.FP32, role=TensorRole.WEIGHT),
        )
        op = LinearOp(operands=(x, w), name_hint="y")
        return Function(
            name="projection", operands=(x, w), operations=(op,), results=op.results
        )

    def test_projection_and_rebinding(self) -> None:
        """Three input lanes require padding; rebinding must use fresh values."""
        spec = reference_device()
        device = LowerToDevice(spec).run_on_function(self.graph())
        artifact = compile_device(device, spec)
        for values, expected in (
            ((1.0, 2.0, 3.0), (14.0, 32.0)),
            ((2.0, 0.0, 1.0), (5.0, 14.0)),
        ):
            result = artifact.execute(
                (
                    CentNamedScalars(name="x", values=values),
                    CentNamedScalars(name="w", values=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
                )
            )
            self.assertEqual(result[0].values, expected)
        self.assertTrue(
            any(
                type(i).__name__ == "MacAllBanks"
                for i in artifact.executable.program.instructions
            )
        )

    def test_overlapping_buffers_rejected(self) -> None:
        """A manual plan cannot overwrite a different tensor's staging buffer."""
        spec = reference_device()
        device = LowerToDevice(spec).run_on_function(self.graph())
        request = PlanningRequest(function=device, device=spec)
        plan = baseline_plan(request)
        bad = replace(
            plan,
            tensors=(
                plan.tensors[0],
                replace(plan.tensors[1], staging=plan.tensors[0].staging),
                *plan.tensors[2:],
            ),
        )
        with self.assertRaises(ValueError):
            verify_plan(request, bad)

    def test_reserved_scratch_rejected(self) -> None:
        """Live PIM values cannot occupy GEMV's explicitly reserved row zero."""
        spec = reference_device()
        request = PlanningRequest(
            function=LowerToDevice(spec).run_on_function(self.graph()), device=spec
        )
        plan = baseline_plan(request)
        from vllm_cent.runtime import CentDramRegion

        index = next(
            i
            for i, p in enumerate(plan.tensors)
            if isinstance(p.region, CentDramRegion)
        )
        p = plan.tensors[index]
        bad_region = replace(p.region, address=replace(p.region.address, row=0))
        tensors = list(plan.tensors)
        tensors[index] = replace(p, region=bad_region)
        with self.assertRaises(ValueError):
            verify_plan(request, replace(plan, tensors=tuple(tensors)))

    def test_reference_execution_requires_explicit_target(self) -> None:
        """A physical target identifier cannot silently opt into software math."""
        spec = reference_device()
        device = LowerToDevice(spec).run_on_function(self.graph())
        physical = replace(spec, target=replace(spec.target, target_id="cent_aim"))
        with self.assertRaisesRegex(NotImplementedError, "cent_reference"):
            compile_device(device, physical)

    def test_artifact_rejects_substituted_executable(self) -> None:
        """A public artifact cannot pair its plan with an unrelated program."""
        spec = reference_device()
        artifact = compile_device(
            LowerToDevice(spec).run_on_function(self.graph()), spec
        )
        empty = replace(artifact.executable.program, instructions=())
        with self.assertRaisesRegex(ValueError, "does not match"):
            replace(artifact, executable=replace(artifact.executable, program=empty))

    def test_binding_rejects_missing_and_mis_sized_inputs(self) -> None:
        """Logical bindings must match names and element counts before loading."""
        spec = reference_device()
        artifact = compile_device(
            LowerToDevice(spec).run_on_function(self.graph()), spec
        )
        with self.assertRaisesRegex(ValueError, "names"):
            artifact.bind(())
        with self.assertRaisesRegex(ValueError, "element count"):
            artifact.bind(
                (
                    CentNamedScalars(name="x", values=(1.0,)),
                    CentNamedScalars(name="w", values=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0)),
                )
            )
