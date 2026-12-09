"""Offline virtual execution simulator.

Consumes an accepted EventSchedule and records simulated tap outcomes.
This module performs no device I/O, emulator interaction, real-time waiting,
ADB operations, or game deployment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from attack.hv_attack.execution.event_scheduler import (
    EventSchedule,
    ScheduledTap,
)
from attack.hv_attack.execution.execution_state import (
    ExecutionPhase,
    ExecutionState,
)


@dataclass(frozen=True)
class SimulatedTapResult:
    """Recorded outcome for one virtual tap."""

    event_sequence: int
    event_type: str
    item: str
    slot_id: str
    tap_index: int
    coordinates: tuple[int, int]
    scheduled_at_seconds: float
    success: bool
    message: str


@dataclass(frozen=True)
class SimulationResult:
    """Immutable result of one offline simulation run."""

    accepted: bool
    completed: bool
    records: tuple[SimulatedTapResult, ...]
    errors: tuple[str, ...]
    random_seed: int | None


def _rejected(
    message: str,
    random_seed: int | None = None,
) -> SimulationResult:
    return SimulationResult(
        accepted=False,
        completed=False,
        records=(),
        errors=(message,),
        random_seed=random_seed,
    )


def _validate_schedule(schedule: EventSchedule) -> tuple[str, ...]:
    """Validate the schedule before changing execution state."""

    errors: list[str] = []

    if not isinstance(schedule, EventSchedule):
        return ("schedule must be an EventSchedule",)

    if not schedule.accepted:
        errors.append("schedule was not accepted")

    if schedule.errors:
        errors.append("schedule contains errors")

    if not isinstance(schedule.taps, tuple):
        errors.append("schedule taps must be a tuple")
        return tuple(errors)

    previous_key: tuple[float, int, int] | None = None

    for index, tap in enumerate(schedule.taps):
        if not isinstance(tap, ScheduledTap):
            errors.append(f"tap at index {index} is not a ScheduledTap")
            continue

        if (
            not isinstance(tap.event_sequence, int)
            or isinstance(tap.event_sequence, bool)
            or tap.event_sequence < 1
        ):
            errors.append(f"tap at index {index} has an invalid event sequence")

        if (
            not isinstance(tap.tap_index, int)
            or isinstance(tap.tap_index, bool)
            or tap.tap_index < 0
        ):
            errors.append(f"tap at index {index} has an invalid tap index")

        if not isinstance(tap.event_type, str) or not tap.event_type.strip():
            errors.append(f"tap at index {index} has an invalid event type")

        if not isinstance(tap.item, str) or not tap.item.strip():
            errors.append(f"tap at index {index} has an invalid item")

        if not isinstance(tap.slot_id, str):
            errors.append(f"tap at index {index} has an invalid slot ID")
        elif not tap.slot_id.strip() and tap.event_type not in (
            "hero_ability",
            "battle_monitor",
        ):
            errors.append(f"tap at index {index} has an invalid slot ID")
        elif tap.slot_id and not tap.slot_id.strip():
            errors.append(f"tap at index {index} has an invalid slot ID")

        if (
            not isinstance(tap.coordinates, tuple)
            or len(tap.coordinates) != 2
            or any(
                not isinstance(value, int) or isinstance(value, bool)
                for value in tap.coordinates
            )
        ):
            errors.append(f"tap at index {index} has invalid coordinates")

        if (
            not isinstance(tap.at_seconds, (int, float))
            or isinstance(tap.at_seconds, bool)
            or not math.isfinite(tap.at_seconds)
            or tap.at_seconds < 0
        ):
            errors.append(f"tap at index {index} has an invalid timestamp")
            continue

        key = (
            float(tap.at_seconds),
            tap.event_sequence,
            tap.tap_index,
        )

        if previous_key is not None and key < previous_key:
            errors.append("schedule taps are not in chronological order")

        previous_key = key

        if not isinstance(tap.note, str):
            errors.append(f"tap at index {index} has an invalid note")

    return tuple(errors)


def simulate_schedule(
    schedule: EventSchedule,
    state: ExecutionState,
    *,
    fail_at: tuple[int, int] | None = None,
    failure_reason: str = "simulated action failure",
) -> SimulationResult:
    """Run an offline simulation over a scheduled virtual timeline.

    The execution state must be READY.

    Args:
        schedule: An accepted schedule produced by schedule_events().
        state: The execution lifecycle state.
        fail_at: Optional (event_sequence, tap_index) used to simulate
            a failed action in tests. No real action is performed.
        failure_reason: Explanation recorded when failure is injected.

    On success, state advances to VERIFYING.
    On simulated failure or rejected schedule, state advances to ABORTED.
    Invalid invocation conditions do not mutate state.
    """

    if not isinstance(state, ExecutionState):
        return _rejected("state must be an ExecutionState")

    if state.phase is not ExecutionPhase.READY:
        return _rejected(
            f"simulation requires READY state; current state is {state.phase.value}"
        )

    if not isinstance(schedule, EventSchedule):
        return _rejected("schedule must be an EventSchedule")

    if fail_at is not None:
        if (
            not isinstance(fail_at, tuple)
            or len(fail_at) != 2
            or any(
                not isinstance(value, int) or isinstance(value, bool)
                for value in fail_at
            )
            or fail_at[0] < 1
            or fail_at[1] < 0
        ):
            return _rejected(
                "fail_at must be None or a (positive sequence, "
                "nonnegative tap index) tuple"
            )

        if not isinstance(failure_reason, str) or not failure_reason.strip():
            return _rejected("failure_reason must be a non-empty string")

    schedule_errors = _validate_schedule(schedule)

    if schedule_errors:
        state.abort(reason="simulation rejected an invalid schedule")
        return SimulationResult(
            accepted=False,
            completed=False,
            records=(),
            errors=schedule_errors,
            random_seed=getattr(schedule, "random_seed", None),
        )

    state.transition(
        ExecutionPhase.RUNNING_SIMULATION,
        reason="offline virtual simulation started",
    )

    records: list[SimulatedTapResult] = []

    for tap in schedule.taps:
        is_injected_failure = fail_at == (
            tap.event_sequence,
            tap.tap_index,
        )

        if is_injected_failure:
            records.append(
                SimulatedTapResult(
                    event_sequence=tap.event_sequence,
                    event_type=tap.event_type,
                    item=tap.item,
                    slot_id=tap.slot_id,
                    tap_index=tap.tap_index,
                    coordinates=tap.coordinates,
                    scheduled_at_seconds=float(tap.at_seconds),
                    success=False,
                    message=failure_reason.strip(),
                )
            )

            state.abort(reason=failure_reason.strip())

            return SimulationResult(
                accepted=True,
                completed=False,
                records=tuple(records),
                errors=(failure_reason.strip(),),
                random_seed=schedule.random_seed,
            )

        records.append(
            SimulatedTapResult(
                event_sequence=tap.event_sequence,
                event_type=tap.event_type,
                item=tap.item,
                slot_id=tap.slot_id,
                tap_index=tap.tap_index,
                coordinates=tap.coordinates,
                scheduled_at_seconds=float(tap.at_seconds),
                success=True,
                message="simulated only; no action sent",
            )
        )

    state.transition(
        ExecutionPhase.VERIFYING,
        reason="offline simulation finished; awaiting verification",
    )

    return SimulationResult(
        accepted=True,
        completed=True,
        records=tuple(records),
        errors=(),
        random_seed=schedule.random_seed,
    )