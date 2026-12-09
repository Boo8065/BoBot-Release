"""Offline verification of virtual execution simulation results.

Checks internal consistency between an EventSchedule and its simulated
tap records. This does not verify the live game or battlefield.
"""

from __future__ import annotations

from dataclasses import dataclass

from attack.hv_attack.execution.event_scheduler import (
    EventSchedule,
    ScheduledTap,
)
from attack.hv_attack.execution.execution_simulator import (
    SimulatedTapResult,
    SimulationResult,
)
from attack.hv_attack.execution.execution_state import (
    ExecutionPhase,
    ExecutionState,
)


@dataclass(frozen=True)
class VerificationResult:
    """Immutable result of offline simulation verification."""

    accepted: bool
    passed: bool
    checked_count: int
    errors: tuple[str, ...]


def _rejected(message: str) -> VerificationResult:
    return VerificationResult(
        accepted=False,
        passed=False,
        checked_count=0,
        errors=(message,),
    )


def verify_simulation(
    schedule: EventSchedule,
    simulation: SimulationResult,
    state: ExecutionState,
) -> VerificationResult:
    """Verify every simulated tap against its scheduled counterpart.

    Invalid argument types are rejected without changing lifecycle state.
    Verification failures on a valid invocation abort the lifecycle.
    Only a completely verified simulation advances to COMPLETED.
    """

    if not isinstance(schedule, EventSchedule):
        return _rejected("schedule must be an EventSchedule")

    if not isinstance(simulation, SimulationResult):
        return _rejected("simulation must be a SimulationResult")

    if not isinstance(state, ExecutionState):
        return _rejected("state must be an ExecutionState")

    if state.phase is not ExecutionPhase.VERIFYING:
        if not state.is_terminal:
            state.abort(reason="simulation verification requires VERIFYING state")
        return _rejected(
            "verification requires VERIFYING state; current state is "
            f"{state.phase.value}"
        )

    errors: list[str] = []

    if schedule.accepted is not True:
        errors.append("schedule was not accepted")

    if schedule.errors:
        errors.append("schedule contains errors")

    if simulation.accepted is not True:
        errors.append("simulation was not accepted")

    if simulation.completed is not True:
        errors.append("simulation did not complete")

    if simulation.errors:
        errors.append("simulation contains errors")

    if not isinstance(schedule.taps, tuple):
        errors.append("schedule taps must be a tuple")
        expected_taps = ()
    else:
        expected_taps = schedule.taps

    if not isinstance(simulation.records, tuple):
        errors.append("simulation records must be a tuple")
        actual_records = ()
    else:
        actual_records = simulation.records

    if simulation.random_seed != schedule.random_seed:
        errors.append("simulation random seed does not match schedule")

    expected_keys: set[tuple[int, int]] = set()
    actual_keys: set[tuple[int, int]] = set()

    expected_valid = True
    actual_valid = True

    for index, tap in enumerate(expected_taps):
        if not isinstance(tap, ScheduledTap):
            errors.append(f"scheduled tap at index {index} has an invalid type")
            expected_valid = False
            continue

        key = (tap.event_sequence, tap.tap_index)
        if key in expected_keys:
            errors.append(f"duplicate scheduled tap identity: {key}")
        expected_keys.add(key)

    for index, record in enumerate(actual_records):
        if not isinstance(record, SimulatedTapResult):
            errors.append(f"simulation record at index {index} has an invalid type")
            actual_valid = False
            continue

        key = (record.event_sequence, record.tap_index)
        if key in actual_keys:
            errors.append(f"duplicate simulation record identity: {key}")
        actual_keys.add(key)

    if len(expected_taps) != len(actual_records):
        errors.append(
            f"tap count mismatch: scheduled {len(expected_taps)}, "
            f"recorded {len(actual_records)}"
        )

    checked_count = 0

    if expected_valid and actual_valid:
        for index, (tap, record) in enumerate(
            zip(expected_taps, actual_records, strict=False)
        ):
            checked_count += 1

            fields = (
                ("event_sequence", tap.event_sequence, record.event_sequence),
                ("event_type", tap.event_type, record.event_type),
                ("item", tap.item, record.item),
                ("slot_id", tap.slot_id, record.slot_id),
                ("tap_index", tap.tap_index, record.tap_index),
                ("coordinates", tap.coordinates, record.coordinates),
                ("timestamp", float(tap.at_seconds), record.scheduled_at_seconds),
            )

            for field_name, expected, actual in fields:
                if expected != actual:
                    errors.append(
                        f"record {index} {field_name} mismatch: "
                        f"expected {expected!r}, got {actual!r}"
                    )

            if record.success is not True:
                errors.append(f"record {index} reports an unsuccessful tap")

    if errors:
        state.abort(reason="offline simulation verification failed")
        return VerificationResult(
            accepted=True,
            passed=False,
            checked_count=checked_count,
            errors=tuple(errors),
        )

    state.transition(
        ExecutionPhase.COMPLETED,
        reason="offline simulation verification passed",
    )

    return VerificationResult(
        accepted=True,
        passed=True,
        checked_count=checked_count,
        errors=(),
    )