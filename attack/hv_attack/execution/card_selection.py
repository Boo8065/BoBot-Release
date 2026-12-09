"""Offline Army Bar card-selection planner.

Plans selections for troop and spell deployment events around an existing
EventSchedule. Hero and Siege Machine selection remain the responsibility
of the existing execution system.

Does not restore obsolete cards, modify scheduled timestamps, or perform
device I/O.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from attack.hv_attack.execution.event_scheduler import (
    EventSchedule,
    ScheduledEvent,
    ScheduledTap,
)

SELECTION_EVENTS = {
    "troop_deploy",
    "spell_deploy",
    "clan_castle_spell_deploy",
    "remaining_deploy",
    "cc_troops_deploy",
}

INVALIDATING_EVENTS = {
    "hero_deploy",
    "siege_deploy",
    "hero_ability",
}

HR_HERO_ITEMS = {
    "queen",
    "archer_queen",
    "barbarian_queen",
    "king",
    "barbarian_king",
    "duke",
}


def _is_hr_hero(item: str) -> bool:
    normalized = item.strip().lower().replace(" ", "_").replace("-", "_")
    return normalized in HR_HERO_ITEMS

DEFAULT_SETTLE_MAX_SECONDS = 0.50
DEFAULT_TAP_GUARD_SECONDS = 0.10


@dataclass(frozen=True)
class CardSelectionTap:
    """One planned Army Bar selection tap."""

    slot_id: str
    coordinates: tuple[int, int]
    at_seconds: float
    phase: str
    purpose: str
    target_event_sequence: int | None


@dataclass(frozen=True)
class UnavailableSelection:
    """A required selection that cannot safely fit the timeline."""

    slot_id: str
    target_event_sequence: int
    reason: str


@dataclass(frozen=True)
class CardSelectionPlan:
    accepted: bool
    pre_attack_selection: CardSelectionTap | None
    selections: tuple[CardSelectionTap, ...]
    unavailable: tuple[UnavailableSelection, ...]
    errors: tuple[str, ...]


def _rejected(*errors: str) -> CardSelectionPlan:
    return CardSelectionPlan(
        accepted=False,
        pre_attack_selection=None,
        selections=(),
        unavailable=(),
        errors=tuple(errors),
    )


def _valid_point(point: object) -> bool:
    return (
        isinstance(point, tuple)
        and len(point) == 2
        and all(type(value) is int for value in point)
    )


def _finite_nonnegative(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def _validate_inputs(
    schedule: EventSchedule,
    card_coordinates: Mapping[str, tuple[int, int]],
    settle_max_seconds: float,
    tap_guard_seconds: float,
) -> tuple[str, ...]:
    errors = []

    if not isinstance(schedule, EventSchedule):
        return ("schedule must be an EventSchedule",)

    if not schedule.accepted or schedule.errors:
        errors.append("event schedule must be accepted and error-free")

    if not isinstance(schedule.events, tuple):
        errors.append("event schedule events must be a tuple")

    if not isinstance(schedule.taps, tuple):
        errors.append("event schedule taps must be a tuple")

    if not isinstance(card_coordinates, Mapping):
        errors.append("card_coordinates must be a mapping")
    else:
        for slot_id, point in card_coordinates.items():
            if not isinstance(slot_id, str) or not slot_id.strip():
                errors.append("card coordinate map contains an invalid slot ID")
            if not _valid_point(point):
                errors.append(f"invalid card center for slot {slot_id!r}")

    for name, value in (
        ("settle_max_seconds", settle_max_seconds),
        ("tap_guard_seconds", tap_guard_seconds),
    ):
        if not _finite_nonnegative(value):
            errors.append(
                f"{name} must be a finite non-negative number"
            )

    if isinstance(schedule, EventSchedule) and isinstance(
        schedule.events, tuple
    ):
        for index, event in enumerate(schedule.events):
            if not isinstance(event, ScheduledEvent):
                errors.append(f"scheduled event {index} is invalid")
                continue

            if not _finite_nonnegative(event.start_at_seconds):
                errors.append(
                    f"scheduled event {index} has an invalid start time"
                )

            if not _finite_nonnegative(event.completed_at_seconds):
                errors.append(
                    f"scheduled event {index} has an invalid completion time"
                )
            elif (
                _finite_nonnegative(event.start_at_seconds)
                and event.completed_at_seconds < event.start_at_seconds
            ):
                errors.append(
                    f"scheduled event {index} completes before it starts"
                )

            if not isinstance(event.taps, tuple):
                errors.append(
                    f"scheduled event {index} taps must be a tuple"
                )

    if isinstance(schedule, EventSchedule) and isinstance(
        schedule.taps, tuple
    ):
        for index, tap in enumerate(schedule.taps):
            if not isinstance(tap, ScheduledTap):
                errors.append(f"schedule tap {index} is invalid")
            elif not _finite_nonnegative(tap.at_seconds):
                errors.append(
                    f"schedule tap {index} has an invalid timestamp"
                )

    return tuple(errors)


def _event_interval(event: ScheduledEvent) -> tuple[float, float]:
    """Return the conservative scheduled event interval."""
    return (
        float(event.start_at_seconds),
        float(event.completed_at_seconds),
    )


def _overlaps(
    first: tuple[float, float],
    second: tuple[float, float],
) -> bool:
    return first[0] <= second[1] and second[0] <= first[1]


def _find_selection_time(
    target: ScheduledEvent,
    all_events: tuple[ScheduledEvent, ...],
    *,
    settle_max_seconds: float,
    tap_guard_seconds: float,
    previous_selection_end: float | None,
) -> tuple[float | None, str | None]:
    """Find the latest safe selection time before a target event."""

    target_start = float(target.start_at_seconds)

    blockers = tuple(
        event
        for event in all_events
        if event.event_sequence != target.event_sequence
        and event.taps
        and event.start_at_seconds <= target_start
        and not (
            event.slot_id == target.slot_id
            and event.start_at_seconds == target_start
        )
    )

    # An event that is still active when the target begins leaves no
    # safe selection window immediately before the target.
    if any(
        event.completed_at_seconds > target_start
        for event in blockers
    ):
        return (
            None,
            "another scheduled event overlaps the target deployment",
        )

    last_blocker_end = max(
        (
            float(event.completed_at_seconds)
            for event in blockers
        ),
        default=None,
    )

    if last_blocker_end is None:
        # This is the first scheduled action requiring a selectable card.
        return 0.0, None

    earliest = last_blocker_end + tap_guard_seconds

    if previous_selection_end is not None:
        earliest = max(
            earliest,
            previous_selection_end + tap_guard_seconds,
        )

    latest = target_start - settle_max_seconds

    if latest < earliest:
        return (
            None,
            "no safe idle window before scheduled deployment",
        )

    return latest, None


def build_card_selection_plan(
    schedule: EventSchedule,
    card_coordinates: Mapping[str, tuple[int, int]],
    *,
    settle_max_seconds: float = DEFAULT_SETTLE_MAX_SECONDS,
    tap_guard_seconds: float = DEFAULT_TAP_GUARD_SECONDS,
) -> CardSelectionPlan:
    """Plan next-required-card selections without changing the timeline.

    Hero and Siege Machine card selection is handled by the existing
    execution system. Their scheduled events invalidate the current
    selection assumption.

    Troop and spell cards are selected once per deployment event.
    A Hero ability never causes automatic restoration of the previous card.
    """

    errors = _validate_inputs(
        schedule,
        card_coordinates,
        settle_max_seconds,
        tap_guard_seconds,
    )

    if errors:
        return _rejected(*errors)

    events = tuple(sorted(
        (
            event for event in schedule.events
            if event.taps
        ),
        key=lambda event: (
            event.start_at_seconds,
            event.event_sequence,
        ),
    ))

    targets = tuple(
        event for event in events
        if event.event_type in SELECTION_EVENTS
    )

    if not targets:
        return CardSelectionPlan(
            True, None, (), (), ()
        )

    invalidators = tuple(
        event for event in events
        if event.event_type in INVALIDATING_EVENTS
    )

    has_initial_hr_phase = any(
        event.event_type == "hero_deploy"
        and _is_hr_hero(event.item)
        for event in events
    )

    first_hr_troop_selection_pending = has_initial_hr_phase

    selections = []
    unavailable = []
    pre_attack_selection = None

    selected_slot = None
    last_selection_end = None
    last_selection_at = -math.inf

    for target in targets:
        target_start, target_end = _event_interval(target)

        # A Hero or Siege event occurring after our last selection
        # invalidates the selected-card assumption.
        invalidated_since_selection = any(
            event.start_at_seconds >= last_selection_at
            and event.start_at_seconds <= target_start
            for event in invalidators
        )

        if invalidated_since_selection:
            selected_slot = None

        # A Hero/Siege card action inside a deployment batch could change
        # the selected card before that batch has finished.
        invalidator_overlaps_target = any(
            _overlaps(
                _event_interval(event),
                (target_start, target_end),
            )
            for event in invalidators
        )

        if invalidator_overlaps_target:
            unavailable.append(UnavailableSelection(
                slot_id=target.slot_id,
                target_event_sequence=target.event_sequence,
                reason=(
                    "Hero or Siege card action overlaps the deployment batch"
                ),
            ))
            selected_slot = None
            continue

        # Same card remains selected and no intervening Hero/Siege action
        # changed it. No unnecessary Army Bar tap is needed.
        if selected_slot == target.slot_id:
            continue

        if target.slot_id not in card_coordinates:
            unavailable.append(UnavailableSelection(
                slot_id=target.slot_id,
                target_event_sequence=target.event_sequence,
                reason="missing Army Bar card center",
            ))
            selected_slot = None
            continue

        selection_time, reason = _find_selection_time(
            target,
            events,
            settle_max_seconds=settle_max_seconds,
            tap_guard_seconds=tap_guard_seconds,
            previous_selection_end=last_selection_end,
        )

        selection_phase = None

        if first_hr_troop_selection_pending:
            # Prefer a safe selection window after the HR actions.
            # If no window remains, defer selection to the first
            # troop deployment point; the executor adds settling time.
            if (
                selection_time is None
                and reason == "no safe idle window before scheduled deployment"
            ):
                selection_time = target_start
                reason = None
                selection_phase = "deferred"

            first_hr_troop_selection_pending = False

        if selection_time is None:
            unavailable.append(UnavailableSelection(
                slot_id=target.slot_id,
                target_event_sequence=target.event_sequence,
                reason=reason or "selection window unavailable",
            ))
            selected_slot = None
            continue

        selection = CardSelectionTap(
            slot_id=target.slot_id,
            coordinates=card_coordinates[target.slot_id],
            at_seconds=selection_time,
            phase=(
                selection_phase
                if selection_phase is not None
                else (
                    "pre_attack"
                    if not any(
                        event.start_at_seconds <= target_start
                        for event in events
                        if event.event_sequence != target.event_sequence
                        and event.taps
                        and not (
                            event.slot_id == target.slot_id
                            and event.start_at_seconds == target_start
                        )
                    )
                    and not selections
                    else "timeline"
                )
            ),
            purpose="select next required deployment card",
            target_event_sequence=target.event_sequence,
        )

        if selection.phase == "pre_attack":
            pre_attack_selection = selection
        else:
            selections.append(selection)

        selected_slot = target.slot_id
        last_selection_at = selection_time
        last_selection_end = selection_time + settle_max_seconds

    return CardSelectionPlan(
        accepted=True,
        pre_attack_selection=pre_attack_selection,
        selections=tuple(sorted(
            selections,
            key=lambda item: (
                item.at_seconds,
                item.target_event_sequence
                if item.target_event_sequence is not None
                else -1,
            ),
        )),
        unavailable=tuple(unavailable),
        errors=(),
    )



