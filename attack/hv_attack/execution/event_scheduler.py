"""Deterministic offline scheduler for strategy execution events.

This module creates a virtual timeline only. It performs no device I/O,
does not sleep, and does not interact with an emulator.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScheduledTap:
    """One individual tap expanded from an execution event."""

    event_sequence: int
    event_type: str
    item: str
    slot_id: str
    tap_index: int
    coordinates: tuple[int, int]
    at_seconds: float
    note: str


@dataclass(frozen=True)
class ScheduledEvent:
    """Scheduled representation of one source execution event."""

    event_sequence: int
    event_type: str
    item: str
    slot_id: str
    start_at_seconds: float
    completed_at_seconds: float
    taps: tuple[ScheduledTap, ...]


@dataclass(frozen=True)
class EventSchedule:
    """Result of scheduling a collection of execution events."""

    accepted: bool
    events: tuple[ScheduledEvent, ...]
    taps: tuple[ScheduledTap, ...]
    errors: tuple[str, ...]
    random_seed: int | None


def _is_nonnegative_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _validate_event(event: Any) -> list[str]:
    errors: list[str] = []

    sequence = getattr(event, "sequence", None)
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 1:
        errors.append("event sequence must be a positive integer")

    for field_name in ("event_type", "item"):
        value = getattr(event, field_name, None)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{field_name} must be a non-empty string")

    slot_id = getattr(event, "slot_id", None)
    if not isinstance(slot_id, str):
        errors.append("slot_id must be a string")
    elif not slot_id.strip() and getattr(event, "event_type", None) not in (
        "hero_ability",
        "battle_monitor",
    ):
        errors.append("slot_id must be a non-empty string")
    elif slot_id and not slot_id.strip():
        errors.append("slot_id cannot contain only whitespace")

    count = getattr(event, "count", None)
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        errors.append("count must be a nonnegative integer")

    coordinates = getattr(event, "coordinates", None)
    if not isinstance(coordinates, (tuple, list)):
        errors.append("coordinates must be a tuple or list")
        coordinates = ()

    for index, coordinate in enumerate(coordinates):
        if not isinstance(coordinate, (tuple, list)) or len(coordinate) != 2:
            errors.append(f"coordinate {index} must contain exactly two values")
            continue

        x, y = coordinate
        if (
            not isinstance(x, int)
            or isinstance(x, bool)
            or not isinstance(y, int)
            or isinstance(y, bool)
        ):
            errors.append(f"coordinate {index} must contain integer x and y values")

    if isinstance(count, int) and not isinstance(count, bool):
        if count != len(coordinates):
            errors.append(
                f"count ({count}) does not match coordinate count ({len(coordinates)})"
            )

    offset = getattr(event, "offset_seconds", None)
    if offset is not None and not _is_nonnegative_number(offset):
        errors.append("offset_seconds must be None or a finite nonnegative number")

    delay_fields = (
        "initial_delay_min_seconds",
        "initial_delay_max_seconds",
        "inter_tap_delay_min_seconds",
        "inter_tap_delay_max_seconds",
    )

    for field_name in delay_fields:
        value = getattr(event, field_name, None)
        if not _is_nonnegative_number(value):
            errors.append(f"{field_name} must be a finite nonnegative number")

    initial_min = getattr(event, "initial_delay_min_seconds", None)
    initial_max = getattr(event, "initial_delay_max_seconds", None)
    if (
        _is_nonnegative_number(initial_min)
        and _is_nonnegative_number(initial_max)
        and initial_min > initial_max
    ):
        errors.append("initial delay minimum cannot exceed its maximum")

    inter_min = getattr(event, "inter_tap_delay_min_seconds", None)
    inter_max = getattr(event, "inter_tap_delay_max_seconds", None)
    if (
        _is_nonnegative_number(inter_min)
        and _is_nonnegative_number(inter_max)
        and inter_min > inter_max
    ):
        errors.append("inter-tap delay minimum cannot exceed its maximum")

    trigger_event = getattr(event, "trigger_event", None)
    trigger_item = getattr(event, "trigger_item", None)
    trigger_phase = getattr(event, "trigger_phase", None)

    if (trigger_event is None) != (trigger_item is None):
        errors.append(
            "trigger_event and trigger_item must either both be set "
            "or both be None"
        )

    if trigger_event is not None and (
        not isinstance(trigger_event, str)
        or not trigger_event.strip()
    ):
        errors.append("trigger_event must be a non-empty string")

    if trigger_item is not None and (
        not isinstance(trigger_item, str)
        or not trigger_item.strip()
    ):
        errors.append("trigger_item must be a non-empty string")

    if trigger_phase not in (None, "after_drop", "after_start"):
        errors.append(
            "trigger_phase must be None, 'after_drop', or 'after_start'"
        )

    if trigger_event is None and trigger_phase is not None:
        errors.append("trigger_phase cannot be set when there is no trigger")

    wait_for_sequences = getattr(event, "wait_for_sequences", ())
    if not isinstance(wait_for_sequences, (tuple, list)):
        errors.append("wait_for_sequences must be a tuple or list")
    else:
        if len(wait_for_sequences) != len(set(
            value for value in wait_for_sequences
            if isinstance(value, int) and not isinstance(value, bool)
        )):
            errors.append("wait_for_sequences cannot contain duplicate values")

        for dependency in wait_for_sequences:
            if (
                not isinstance(dependency, int)
                or isinstance(dependency, bool)
                or dependency < 1
            ):
                errors.append(
                    "wait_for_sequences must contain positive integer sequences"
                )

        if wait_for_sequences and trigger_event is not None:
            errors.append(
                "wait_for_sequences cannot be combined with a single trigger"
            )

    return errors


def _sample_delay(
    rng: random.Random,
    minimum: float,
    maximum: float,
) -> float:
    """Sample one delay using the supplied deterministic random generator."""
    if minimum == maximum:
        return float(minimum)
    return rng.uniform(minimum, maximum)


def schedule_events(
    events: Sequence[Any],
    *,
    random_seed: int | None = None,
) -> EventSchedule:
    """Build an offline virtual timeline from strategy execution events.

    Timing rules:
    - Events without triggers are anchored to attack start (time zero).
    - Triggered events are anchored to the matching event.
    - None and 'after_drop' trigger phases use trigger completion.
    - 'after_start' uses the trigger's scheduled base start.
    - offset_seconds is added to the selected anchor.
    - Initial delay is applied before the first tap.
    - Inter-tap delay is applied between consecutive taps.
    - Events are calculated independently; tuple order does not serialize them.

    Trigger matching uses trigger_event and trigger_item. Missing or ambiguous
    matches are rejected. A trigger must have a lower sequence number than
    the event depending on it.
    """

    def rejected(message: str) -> EventSchedule:
        return EventSchedule(
            accepted=False,
            events=(),
            taps=(),
            errors=(message,),
            random_seed=random_seed,
        )

    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        return rejected("events must be a sequence of execution events")

    if not events:
        return rejected("events cannot be empty")

    if random_seed is not None and (
        not isinstance(random_seed, int) or isinstance(random_seed, bool)
    ):
        return rejected("random_seed must be an integer or None")

    validation_errors: list[str] = []
    sequences: set[int] = set()

    for index, event in enumerate(events):
        event_errors = _validate_event(event)
        validation_errors.extend(
            f"event at input index {index}: {error}" for error in event_errors
        )

        sequence = getattr(event, "sequence", None)
        if isinstance(sequence, int) and not isinstance(sequence, bool):
            if sequence in sequences:
                validation_errors.append(f"duplicate event sequence: {sequence}")
            sequences.add(sequence)

    if validation_errors:
        return EventSchedule(
            accepted=False,
            events=(),
            taps=(),
            errors=tuple(validation_errors),
            random_seed=random_seed,
        )

    ordered_events = sorted(events, key=lambda event: event.sequence)
    rng = random.Random(random_seed)

    scheduled_by_sequence: dict[int, ScheduledEvent] = {}
    scheduled_events: list[ScheduledEvent] = []

    # Hero and Siege deployments form their own ordered deployment stream.
    # Other event types remain independently scheduled.
    last_hero_siege_completion: float | None = None

    for event in ordered_events:
        anchor_seconds = 0.0
        trigger_event = event.trigger_event
        trigger_item = event.trigger_item

        if trigger_event is not None:
            matches = [
                candidate
                for candidate in ordered_events
                if candidate.event_type == trigger_event
                and candidate.item == trigger_item
            ]

            if not matches:
                return rejected(
                    f"event {event.sequence} has no matching trigger "
                    f"({trigger_event}, {trigger_item})"
                )

            if len(matches) > 1:
                return rejected(
                    f"event {event.sequence} has an ambiguous trigger "
                    f"({trigger_event}, {trigger_item})"
                )

            trigger = matches[0]

            if trigger.sequence >= event.sequence:
                return rejected(
                    f"event {event.sequence} trigger must have a lower sequence "
                    f"number; matched event {trigger.sequence}"
                )

            scheduled_trigger = scheduled_by_sequence.get(trigger.sequence)
            if scheduled_trigger is None:
                return rejected(
                    f"event {event.sequence} trigger event "
                    f"{trigger.sequence} was not scheduled"
                )

            if event.trigger_phase == "after_start":
                anchor_seconds = scheduled_trigger.start_at_seconds
            else:
                # None and "after_drop" both mean after trigger completion.
                anchor_seconds = scheduled_trigger.completed_at_seconds

        # A completion barrier waits for every referenced event and anchors
        # the dependent event to the latest of their completion times.
        wait_for_sequences = getattr(event, "wait_for_sequences", ())
        if wait_for_sequences:
            dependency_completions = []

            for dependency_sequence in wait_for_sequences:
                dependency = next(
                    (
                        candidate for candidate in ordered_events
                        if candidate.sequence == dependency_sequence
                    ),
                    None,
                )

                if dependency is None:
                    return rejected(
                        f"event {event.sequence} has no completion dependency "
                        f"with sequence {dependency_sequence}"
                    )

                if dependency.sequence >= event.sequence:
                    return rejected(
                        f"event {event.sequence} completion dependency must "
                        f"have a lower sequence number; matched event "
                        f"{dependency.sequence}"
                    )

                scheduled_dependency = scheduled_by_sequence.get(
                    dependency_sequence
                )
                if scheduled_dependency is None:
                    return rejected(
                        f"event {event.sequence} completion dependency "
                        f"{dependency_sequence} was not scheduled"
                    )

                dependency_completions.append(
                    scheduled_dependency.completed_at_seconds
                )

            anchor_seconds = max(
                anchor_seconds,
                max(dependency_completions),
            )

        offset_seconds = (
            0.0 if event.offset_seconds is None else float(event.offset_seconds)
        )
        start_at_seconds = anchor_seconds + offset_seconds

        tap_times: list[float] = []
        if event.coordinates:
            first_delay = _sample_delay(
                rng,
                float(event.initial_delay_min_seconds),
                float(event.initial_delay_max_seconds),
            )
            current_time = start_at_seconds + first_delay

            is_hero_siege = event.event_type in (
                "hero_deploy",
                "siege_deploy",
            )

            if is_hero_siege and last_hero_siege_completion is not None:
                hero_siege_gap = _sample_delay(rng, 0.50, 0.80)
                current_time = max(
                    current_time,
                    last_hero_siege_completion + hero_siege_gap,
                )

            tap_times.append(current_time)

            for _ in event.coordinates[1:]:
                inter_delay = _sample_delay(
                    rng,
                    float(event.inter_tap_delay_min_seconds),
                    float(event.inter_tap_delay_max_seconds),
                )
                current_time += inter_delay
                tap_times.append(current_time)

        scheduled_taps = tuple(
            ScheduledTap(
                event_sequence=event.sequence,
                event_type=event.event_type,
                item=event.item,
                slot_id=event.slot_id,
                tap_index=index,
                coordinates=(int(coordinate[0]), int(coordinate[1])),
                at_seconds=tap_times[index],
                note=event.note,
            )
            for index, coordinate in enumerate(event.coordinates)
        )

        completed_at_seconds = (
            tap_times[-1] if tap_times else start_at_seconds
        )

        scheduled_event = ScheduledEvent(
            event_sequence=event.sequence,
            event_type=event.event_type,
            item=event.item,
            slot_id=event.slot_id,
            start_at_seconds=start_at_seconds,
            completed_at_seconds=completed_at_seconds,
            taps=scheduled_taps,
        )

        scheduled_by_sequence[event.sequence] = scheduled_event
        scheduled_events.append(scheduled_event)

        if event.event_type in ("hero_deploy", "siege_deploy") and tap_times:
            last_hero_siege_completion = completed_at_seconds

    flattened_taps = tuple(
        sorted(
            (
                tap
                for scheduled_event in scheduled_events
                for tap in scheduled_event.taps
            ),
            key=lambda tap: (
                tap.at_seconds,
                tap.event_sequence,
                tap.tap_index,
            ),
        )
    )

    return EventSchedule(
        accepted=True,
        events=tuple(scheduled_events),
        taps=flattened_taps,
        errors=(),
        random_seed=random_seed,
    )
