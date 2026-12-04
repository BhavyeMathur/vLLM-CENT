"""Compile Device IR using explicit physical placements and reference execution."""

from .artifact import PlacedArtifact, compile_device
from .planning import (
    GemvPlacement,
    PlacementPlan,
    Planner,
    PlanningRequest,
    TensorPlacement,
    baseline_plan,
    verify_plan,
)
from .profile import reference_device

__all__ = [
    "GemvPlacement",
    "PlacedArtifact",
    "PlacementPlan",
    "Planner",
    "PlanningRequest",
    "TensorPlacement",
    "baseline_plan",
    "compile_device",
    "reference_device",
    "verify_plan",
]
