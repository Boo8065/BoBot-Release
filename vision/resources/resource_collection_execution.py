"""Controlled one-per-resource Home Village collection executor.

This module is intentionally separate from the attack workflow. It performs
one detection pass upstream, then taps exactly one preselected target for each
resource. It never captures screenshots, re-detects, or verifies after taps.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from core.device.device_safety import require_device_interaction_enabled
from core.runtime.lifecycle import WorkflowCancelled
from core.runtime.human_timing import human_pause, timing_range_from_env
from vision.resources.resource_detection import ResourceDetectionResult, ResourceTarget

RESOURCE_ORDER = ("gold", "elixir", "dark_elixir")
SCREEN_WIDTH = 1600
SCREEN_HEIGHT = 900


class TapCallback(Protocol):
    def __call__(self, x: int, y: int) -> object: ...


@dataclass(frozen=True)
class CollectionPlan:
    accepted: bool
    targets: tuple[ResourceTarget, ...]
    errors: tuple[str, ...]


@dataclass(frozen=True)
class CollectionExecutionResult:
    accepted: bool
    completed: bool
    executed_taps: int
    tapped_resources: tuple[str, ...]
    error: str = ""


def build_one_per_resource_plan(
    detection: ResourceDetectionResult,
) -> CollectionPlan:
    """Choose the highest-scoring current-frame marker for each resource."""
    chosen: list[ResourceTarget] = []
    errors: list[str] = []

    for resource in RESOURCE_ORDER:
        candidates = [
            target for target in detection.targets
            if target.resource == resource
        ]
        if candidates:
            chosen.append(max(candidates, key=lambda target: target.score))

    # No detected resources is a rejected no-op plan.
    if not chosen:
        missing = tuple(
            f"No {resource} collection icon detected"
            for resource in RESOURCE_ORDER
        )
        return CollectionPlan(False, (), missing)

    occupied: set[tuple[int, int]] = set()
    for target in chosen:
        x, y = target.tap_point
        if not (0 <= x < SCREEN_WIDTH and 0 <= y < SCREEN_HEIGHT):
            errors.append(
                f"{target.resource} tap point outside 1600x900 screen: {(x, y)}"
            )
        if (x, y) in occupied:
            errors.append(f"Duplicate tap point detected: {(x, y)}")
        occupied.add((x, y))

    if errors:
        return CollectionPlan(False, (), tuple(errors))

    # Fixed order: gold, elixir, dark elixir.
    return CollectionPlan(True, tuple(chosen), ())


def execute_one_per_resource(
    plan: CollectionPlan,
    *,
    tap: TapCallback,
    log: Callable[[str], None] = print,
    pause_fn: Callable[..., float] = human_pause,
    timing_range_fn: Callable[..., tuple[float, float]] = timing_range_from_env,
    cancel_check: Callable[[], bool] | None = None,
) -> CollectionExecutionResult:
    """Execute one tap for each available resource, with no retry.

    The caller must supply a plan built from the current screenshot and obtain
    any required human approval before calling this function.
    """
    if not plan.accepted:
        return CollectionExecutionResult(
            False, False, 0, (), "; ".join(plan.errors)
        )

    resources = tuple(target.resource for target in plan.targets)
    expected_order = tuple(
        resource for resource in RESOURCE_ORDER if resource in resources
    )

    if (
        not plan.targets
        or len(plan.targets) > len(RESOURCE_ORDER)
        or len(set(resources)) != len(resources)
        or resources != expected_order
    ):
        return CollectionExecutionResult(
            False, False, 0, (),
            "Plan must contain one or more unique resources in fixed order"
        )

    # Validate the entire plan before the first device action.
    occupied: set[tuple[int, int]] = set()
    for target in plan.targets:
        x, y = target.tap_point

        if not (0 <= x < SCREEN_WIDTH and 0 <= y < SCREEN_HEIGHT):
            return CollectionExecutionResult(
                False, False, 0, (),
                f"Invalid {target.resource} tap point: {(x, y)}"
            )

        if (x, y) in occupied:
            return CollectionExecutionResult(
                False, False, 0, (),
                f"Duplicate tap point detected: {(x, y)}"
            )

        occupied.add((x, y))

    executed: list[str] = []

    def check_cancelled():
        if cancel_check is not None and cancel_check():
            raise WorkflowCancelled(
                "Home Village resource collection cancelled"
            )

    try:
        check_cancelled()
        require_device_interaction_enabled("Home Village resource collection")
        first_min, first_max = timing_range_fn(
            "BOBOT_COLLECTION_INITIAL_PAUSE", 1.5, 3.0
        )
        pause_fn(
            "before first resource collection tap",
            min_seconds=first_min,
            max_seconds=first_max,
            log=log,
            cancel_check=cancel_check,
        )
        check_cancelled()

        for index, target in enumerate(plan.targets):
            check_cancelled()
            # Re-check the master opt-in immediately before every tap.
            require_device_interaction_enabled(
                f"Home Village {target.resource} collection tap"
            )
            x, y = target.tap_point
            log(
                f"[COLLECTION] Tapping {target.resource} icon "
                f"at ({x}, {y}) score={target.score:.3f}"
            )
            tap(x, y)  # Any exception stops the batch; never retry.
            executed.append(target.resource)
            check_cancelled()

            if index < len(plan.targets) - 1:
                low, high = timing_range_fn(
                    "BOBOT_COLLECTION_BETWEEN_TAPS", 2.0, 4.0
                )
                pause_fn(
                    f"between resource taps ({target.resource})",
                    min_seconds=low,
                    max_seconds=high,
                    log=log,
                    cancel_check=cancel_check,
                )
                check_cancelled()

    except WorkflowCancelled:
        raise
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        log(f"[COLLECTION] STOPPED after {len(executed)} tap(s): {message}")
        return CollectionExecutionResult(
            True, False, len(executed), tuple(executed), message
        )

    log(
        f"[COLLECTION] Completed {len(executed)} resource tap(s): "
        + ", ".join(executed)
    )
    return CollectionExecutionResult(
        True, True, len(executed), tuple(executed), ""
    )
