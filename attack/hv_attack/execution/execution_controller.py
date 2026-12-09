"""Offline execution controller.

Coordinates event scheduling, card-selection planning, virtual simulation,
and simulation verification. It performs no device I/O or live game interaction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from attack.hv_attack.execution.card_selection import (
    CardSelectionPlan,
    build_card_selection_plan,
)
from attack.hv_attack.execution.event_scheduler import (
    EventSchedule,
    schedule_events,
)
from attack.hv_attack.execution.execution_simulator import (
    SimulationResult,
    simulate_schedule,
)
from attack.hv_attack.execution.execution_state import (
    ExecutionPhase,
    ExecutionState,
)
from attack.hv_attack.execution.execution_verifier import (
    VerificationResult,
    verify_simulation,
)


@dataclass(frozen=True)
class ExecutionControllerResult:
    """Complete result of one offline execution pipeline."""

    accepted: bool
    completed: bool
    schedule: EventSchedule | None
    simulation: SimulationResult | None
    verification: VerificationResult | None
    state: ExecutionState
    errors: tuple[str, ...]
    card_selection: CardSelectionPlan | None = None


def _abort_if_active(state: ExecutionState, reason: str) -> None:
    if not state.is_terminal:
        state.abort(reason=reason)


def run_execution(
    events: Sequence[Any],
    *,
    random_seed: int | None = None,
    card_coordinates: Mapping[str, tuple[int, int]] | None = None,
) -> ExecutionControllerResult:
    """Run the complete offline execution pipeline.

    Card selection is planned after scheduling and before simulation.
    It never modifies deployment events or timestamps.
    Any rejected stage or unexpected exception fails closed.
    """

    state = ExecutionState()
    state.transition(
        ExecutionPhase.VALIDATING,
        reason="offline execution validation started",
    )

    try:
        schedule = schedule_events(events, random_seed=random_seed)
    except Exception:
        state.abort(reason="event scheduling raised an unexpected error")
        return ExecutionControllerResult(
            False, False, None, None, None, state,
            ("event scheduling raised an unexpected error",),
        )

    if not schedule.accepted:
        _abort_if_active(state, "event scheduling rejected the input")
        return ExecutionControllerResult(
            False, False, schedule, None, None, state,
            schedule.errors or ("event scheduling was rejected",),
        )

    card_selection = None

    if card_coordinates is not None:
        try:
            card_selection = build_card_selection_plan(
                schedule,
                card_coordinates,
            )
        except Exception:
            _abort_if_active(
                state,
                "card-selection planning raised an unexpected error",
            )
            return ExecutionControllerResult(
                False, False, schedule, None, None, state,
                ("card-selection planning raised an unexpected error",),
            )

        selection_errors = list(card_selection.errors)

        for unavailable in card_selection.unavailable:
            selection_errors.append(
                f"card selection unavailable for slot "
                f"'{unavailable.slot_id}' "
                f"(event {unavailable.target_event_sequence}): "
                f"{unavailable.reason}"
            )

        if not card_selection.accepted or selection_errors:
            _abort_if_active(
                state,
                "card-selection planning rejected the execution",
            )
            return ExecutionControllerResult(
                accepted=False,
                completed=False,
                schedule=schedule,
                simulation=None,
                verification=None,
                state=state,
                errors=tuple(selection_errors) or (
                    "card-selection planning was rejected",
                ),
                card_selection=card_selection,
            )

    state.transition(
        ExecutionPhase.READY,
        reason=(
            "event schedule and card-selection plan accepted"
            if card_selection is not None
            else "event schedule accepted"
        ),
    )

    try:
        simulation = simulate_schedule(schedule, state)
    except Exception:
        _abort_if_active(state, "offline simulation raised an unexpected error")
        return ExecutionControllerResult(
            False, False, schedule, None, None, state,
            ("offline simulation raised an unexpected error",),
            card_selection,
        )

    if not simulation.accepted or not simulation.completed:
        _abort_if_active(state, "offline simulation did not complete")
        return ExecutionControllerResult(
            False, False, schedule, simulation, None, state,
            simulation.errors or ("offline simulation did not complete",),
            card_selection,
        )

    try:
        verification = verify_simulation(schedule, simulation, state)
    except Exception:
        _abort_if_active(state, "offline verification raised an unexpected error")
        return ExecutionControllerResult(
            False, False, schedule, simulation, None, state,
            ("offline verification raised an unexpected error",),
            card_selection,
        )

    if not verification.accepted or not verification.passed:
        _abort_if_active(state, "offline simulation verification failed")
        return ExecutionControllerResult(
            False, False, schedule, simulation, verification, state,
            verification.errors or ("offline verification failed",),
            card_selection,
        )

    return ExecutionControllerResult(
        accepted=True,
        completed=state.phase is ExecutionPhase.COMPLETED,
        schedule=schedule,
        simulation=simulation,
        verification=verification,
        state=state,
        errors=(),
        card_selection=card_selection,
    )
