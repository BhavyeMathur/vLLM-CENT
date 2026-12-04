"""Bind numerical tensors to an explicitly placed Device IR executable."""

from dataclasses import dataclass
from math import isfinite

from ..device import DeviceSpec
from ..ir import DType, Function, value_names
from ..runtime import CentExecutable, CentNamedScalars
from ..simulator import CentExecutionRequest, execute_functionally
from .emission import emit_placed
from .planning import PlacementPlan, Planner, PlanningRequest, baseline_plan

__all__ = ["PlacedArtifact", "compile_device"]


@dataclass(frozen=True, slots=True, kw_only=True)
class PlacedArtifact:
    """Keep the graph, checked placements, and executable together for inspection.

    Attributes:
        request: Source Device IR and target capabilities/geometry.
        plan: Actual physical allocations and compute choices used for emission.
        executable: CENT program with explicit software reference services.
    """

    request: PlanningRequest
    plan: PlacementPlan
    executable: CentExecutable

    def __post_init__(self) -> None:
        """Require the executable to implement this exact graph and placement plan.

        Raises:
            ValueError: If a manually constructed artifact substitutes a different
                executable or an invalid plan.
        """
        if self.executable != emit_placed(self.request, self.plan):
            raise ValueError("executable does not match the placement plan")

    def bind(self, inputs: tuple[CentNamedScalars, ...]) -> CentExecutionRequest:
        """Check named flat inputs and pad each assigned region with zeros.

        Args:
            inputs: Logical elements in row-major order, without physical padding.

        Returns:
            Simulator request using the already compiled program.

        Raises:
            ValueError: If names, sizes, or integer-index values are invalid.
        """
        names = value_names(self.request.function)
        supplied = {item.name: item.values for item in inputs}
        expected = {names[v] for v in self.request.function.operands}
        if len(supplied) != len(inputs) or set(supplied) != expected:
            raise ValueError("input names must match graph arguments exactly")
        packed: list[CentNamedScalars] = []
        for value, binding in zip(
            self.request.function.operands, self.executable.manifest.inputs, strict=True
        ):
            data = supplied[names[value]]
            if len(data) != value.type.numel:
                raise ValueError(f"wrong element count for {names[value]}")
            if value.type.dtype in (DType.INT32, DType.INT64) and any(
                not isfinite(x) or int(x) != x or abs(x) > 2**53 for x in data
            ):
                raise ValueError(
                    "indices must be exactly representable integer scalars"
                )
            packed.append(
                CentNamedScalars(
                    name=binding.name,
                    values=data + (0.0,) * (binding.region.scalar_count - len(data)),
                )
            )
        return CentExecutionRequest(executable=self.executable, inputs=tuple(packed))

    def execute(
        self, inputs: tuple[CentNamedScalars, ...]
    ) -> tuple[CentNamedScalars, ...]:
        """Run fresh ``inputs`` through the simulator and return unpadded outputs.

        Args:
            inputs: Named logical tensors, as accepted by ``bind``.

        Returns:
            Logically sized results in function return order, including cache outputs.

        Raises:
            ValueError: If input bindings are invalid.
            CentSimulationError: If a command faults or reads uninitialized storage.
        """
        result = execute_functionally(self.bind(inputs))
        return tuple(
            CentNamedScalars(name=item.name, values=item.values[: value.type.numel])
            for item, value in zip(
                result.outputs, self.request.function.results, strict=True
            )
        )


def compile_device(
    function: Function, device: DeviceSpec, *, planner: Planner = baseline_plan
) -> PlacedArtifact:
    """Compile new Device IR through a replaceable, verified placement provider.

    Args:
        function: Single-rank Device IR with static FP32 tensors and integer indices.
        device: Explicit CENT reference profile, including software capabilities.
        planner: Provider selecting storage and GEMV resources; never bypasses checks.

    Returns:
        Reusable artifact executed by the existing functional CENT simulator.

    Raises:
        ValueError: If the graph, plan, or emitted commands violate constraints.
        NotImplementedError: If the target, precision, or operation is unsupported.
    """
    request = PlanningRequest(function=function, device=device)
    plan = planner(request)
    return PlacedArtifact(
        request=request, plan=plan, executable=emit_placed(request, plan)
    )
