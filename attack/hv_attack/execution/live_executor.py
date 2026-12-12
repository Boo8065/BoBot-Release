"""Supervised live ADB executor for a validated attack schedule.

This module is separate from the offline scheduler and card planner.
It does not perform scouting, screenshots, game-state verification, or recovery.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from core.runtime.lifecycle import WorkflowCancelled

from attack.hv_attack.execution.card_selection import (
    CardSelectionPlan,
    CardSelectionTap,
)
from attack.hv_attack.execution.event_scheduler import (
    EventSchedule,
    ScheduledEvent,
    ScheduledTap,
)

DEFAULT_CARD_SETTLE_SECONDS = 0.40
HERO_SIEGE_SELECTION_MARGIN_SECONDS = 0.05
# An event popup needs some battle damage first, so early taps are not checked.
POPUP_EARLIEST_SECONDS = 10.0
POPUP_CHECK_INTERVAL_SECONDS = 1.0
# An opening popup blocks taps before it can be recognized. Taps sent this long
# before a clear check may still have been lost to it.
POPUP_OPENING_SECONDS = 1.0
POPUP_RETRY_TAP_SECONDS = 0.10
# Only these cards show a count that proves whether a tap was registered.
COUNTED_EVENTS = {
    "troop_deploy",
    "spell_deploy",
    "clan_castle_spell_deploy",
    "remaining_deploy",
}
HERO_SIEGE_EVENTS = {"hero_deploy", "siege_deploy"}

ATTACK_START_EVENTS = {
    "hero_deploy",
    "troop_deploy",
    "siege_deploy",
    "spell_deploy",
    "clan_castle_spell_deploy",
    "remaining_deploy",
    "cc_troops_deploy",
}


@dataclass(frozen=True)
class LiveExecutionResult:
    """Dispatch outcome; not proof that the game registered each tap."""

    accepted: bool
    completed: bool
    stopped: bool
    executed_taps: int
    error: str | None = None
    indeterminate: bool = False
    attack_started_at: float | None = None
    cancelled: bool = False


@dataclass(frozen=True)
class _Action:
    at_seconds: float
    priority: int
    event_sequence: int
    kind: str
    coordinates: tuple[int, int]
    event_type: str
    item: str
    slot_id: str
    tap_index: int
    note: str
    selection_phase: str = "timeline"


def _valid_point(point, width, height):
    return (
        isinstance(point, tuple)
        and len(point) == 2
        and all(type(value) is int for value in point)
        and 0 <= point[0] < width
        and 0 <= point[1] < height
    )


def _finite_nonnegative(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def _rejected(message):
    return LiveExecutionResult(
        accepted=False,
        completed=False,
        stopped=True,
        executed_taps=0,
        error=message,
    )


def _validate(
    schedule,
    selection_plan,
    card_coordinates,
    adb_tap,
    settle_seconds,
    screen_width,
    screen_height,
):
    if not isinstance(schedule, EventSchedule):
        return "schedule must be an EventSchedule"
    if not schedule.accepted or schedule.errors:
        return "event schedule must be accepted and error-free"

    if not isinstance(selection_plan, CardSelectionPlan):
        return "selection_plan must be a CardSelectionPlan"
    if not selection_plan.accepted or selection_plan.errors:
        return "card selection plan must be accepted and error-free"
    if selection_plan.unavailable:
        first = selection_plan.unavailable[0]
        return (
            f"card selection unavailable for slot {first.slot_id!r}, "
            f"event {first.target_event_sequence}: {first.reason}"
        )

    if not isinstance(card_coordinates, Mapping):
        return "card_coordinates must be a mapping"
    if not callable(adb_tap):
        return "adb_tap must be callable"
    if (
        not _finite_nonnegative(settle_seconds)
        or not 0.30 <= settle_seconds <= 0.50
    ):
        return "settle_seconds must be between 0.30 and 0.50 seconds"
    if type(screen_width) is not int or screen_width <= 0:
        return "screen_width must be a positive integer"
    if type(screen_height) is not int or screen_height <= 0:
        return "screen_height must be a positive integer"

    for slot_id, point in card_coordinates.items():
        if not isinstance(slot_id, str) or not slot_id.strip():
            return "card_coordinates contains an invalid slot ID"
        if not _valid_point(point, screen_width, screen_height):
            return f"invalid Army Bar card center for slot {slot_id!r}"

    if not isinstance(schedule.events, (tuple, list)):
        return "schedule.events must be a tuple or list"
    if not isinstance(schedule.taps, (tuple, list)):
        return "schedule.taps must be a tuple or list"

    events_by_sequence = {}
    expected_taps = []

    for event in schedule.events:
        if not isinstance(event, ScheduledEvent):
            return "schedule contains an invalid scheduled event"

        sequence = event.event_sequence
        if (
            not isinstance(sequence, int)
            or isinstance(sequence, bool)
            or sequence < 1
        ):
            return "schedule contains an invalid event sequence"

        if sequence in events_by_sequence:
            return f"duplicate scheduled event sequence {sequence}"

        if (
            not isinstance(event.event_type, str)
            or not event.event_type.strip()
            or not isinstance(event.item, str)
            or not event.item.strip()
            or not isinstance(event.slot_id, str)
        ):
            return f"event {sequence} contains invalid identity fields"

        if (
            not _finite_nonnegative(event.start_at_seconds)
            or not _finite_nonnegative(event.completed_at_seconds)
            or event.completed_at_seconds < event.start_at_seconds
        ):
            return f"event {sequence} contains invalid timing"

        if not isinstance(event.taps, (tuple, list)):
            return f"event {sequence} taps must be a tuple or list"

        events_by_sequence[sequence] = event
        tap_indexes = set()

        if event.event_type in HERO_SIEGE_EVENTS:
            if event.slot_id not in card_coordinates:
                return (
                    f"missing Army Bar card center for "
                    f"{event.event_type} slot {event.slot_id!r}"
                )

        for tap in event.taps:
            if not isinstance(tap, ScheduledTap):
                return f"event {sequence} contains an invalid scheduled tap"

            if tap.event_sequence != sequence:
                return f"event {sequence} contains a tap with a mismatched sequence"

            if (
                tap.event_type != event.event_type
                or tap.item != event.item
                or tap.slot_id != event.slot_id
            ):
                return f"event {sequence} contains a tap with mismatched identity"

            if (
                not isinstance(tap.tap_index, int)
                or isinstance(tap.tap_index, bool)
                or tap.tap_index < 0
                or tap.tap_index in tap_indexes
            ):
                return f"event {sequence} contains an invalid or duplicate tap index"

            tap_indexes.add(tap.tap_index)

            if not _finite_nonnegative(tap.at_seconds):
                return f"event {sequence} contains an invalid tap timestamp"

            if not (
                event.start_at_seconds
                <= tap.at_seconds
                <= event.completed_at_seconds
            ):
                return f"event {sequence} contains a tap outside its event interval"

            if not _valid_point(tap.coordinates, screen_width, screen_height):
                return f"invalid deployment coordinate for event {sequence}"

            expected_taps.append(tap)

    expected_taps.sort(
        key=lambda tap: (
            tap.at_seconds,
            tap.event_sequence,
            tap.tap_index,
        )
    )

    if tuple(schedule.taps) != tuple(expected_taps):
        return "schedule.taps does not match the scheduled event taps"

    selections = (
        (() if selection_plan.pre_attack_selection is None
         else (selection_plan.pre_attack_selection,))
        + tuple(selection_plan.selections)
    )

    for selection in selections:
        if not isinstance(selection, CardSelectionTap):
            return "card selection plan contains an invalid selection"

        if not _finite_nonnegative(selection.at_seconds):
            return "card selection plan contains an invalid timestamp"

        if not _valid_point(selection.coordinates, screen_width, screen_height):
            return f"invalid card-selection coordinate for slot {selection.slot_id!r}"

        if selection.slot_id not in card_coordinates:
            return f"card selection references unknown slot {selection.slot_id!r}"

        if selection.coordinates != card_coordinates[selection.slot_id]:
            return (
                f"card selection coordinate does not match current Army Bar "
                f"center for slot {selection.slot_id!r}"
            )

        target_sequence = selection.target_event_sequence
        if (
            not isinstance(target_sequence, int)
            or isinstance(target_sequence, bool)
            or target_sequence not in events_by_sequence
        ):
            return (
                f"card selection references invalid or unknown event "
                f"{target_sequence!r}"
            )

        target = events_by_sequence[target_sequence]
        if target.slot_id != selection.slot_id:
            return (
                f"card selection slot {selection.slot_id!r} does not match "
                f"target event {target_sequence}"
            )

        if not target.taps:
            return (
                f"card selection target event {target_sequence} "
                "has no deployment taps"
            )

        first_deployment_at = min(
            tap.at_seconds for tap in target.taps
        )
        if selection.at_seconds > first_deployment_at:
            return (
                f"card selection for slot {selection.slot_id!r} occurs "
                f"after the first deployment tap of target event "
                f"{target_sequence}"
            )

    return None


def run_live_execution(
    schedule: EventSchedule,
    selection_plan: CardSelectionPlan,
    card_coordinates: Mapping[str, tuple[int, int]],
    adb_tap: Callable[[int, int], Any],
    *,
    settle_seconds: float = DEFAULT_CARD_SETTLE_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] | None = None,
    screen_width: int = 1600,
    screen_height: int = 900,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    handle_popup: Callable[[], bool] | None = None,
) -> LiveExecutionResult:
    """Execute a validated schedule using injected ADB, clock, and sleep.

    A successful callback means only that the ADB tap command returned
    successfully. It does not verify that the game registered the tap.

    ``handle_popup`` clears an event popup and returns whether one was open. If
    it has ``read_cards(counted, heroes)``, taps lost to the opening popup are
    sent once more: troops and spells only when the card still shows them, an
    ability only when the card reads "ready", so the hero is deployed and the
    ability is unused.
    """
    error = _validate(
        schedule,
        selection_plan,
        card_coordinates,
        adb_tap,
        settle_seconds,
        screen_width,
        screen_height,
    )
    if error:
        return _rejected(error)

    emit = log or (lambda _message: None)
    executed = 0
    attack_start_time = None
    first_deployment_at_seconds = None

    def cancellation_requested():
        return cancel_check is not None and cancel_check()

    def cancelled_result():
        reason = "Live deployment cancelled by shutdown request."
        emit(
            f"[LIVE] CANCELLED taps_sent={executed}; "
            f"attack_indeterminate={attack_start_time is not None}"
        )
        return LiveExecutionResult(
            accepted=True,
            completed=False,
            stopped=True,
            executed_taps=executed,
            error=reason,
            indeterminate=attack_start_time is not None,
            attack_started_at=attack_start_time,
            cancelled=True,
        )

    def wait_with_cancellation(duration):
        duration = float(duration)

        if cancel_check is None:
            sleep(duration)
            return False

        deadline = clock() + duration

        while True:
            if cancellation_requested():
                return True

            remaining = deadline - clock()
            if remaining <= 0:
                return cancellation_requested()

            sleep(min(0.05, remaining))

    if cancellation_requested():
        return cancelled_result()

    def send_tap(point, label):
        nonlocal executed
        x, y = point
        emit(f"[LIVE] SEND {label} coordinates=({x},{y})")

        # Persist the conservative pre-dispatch checkpoint before ADB.
        # If persistence fails, the tap must not be sent.
        if progress_callback is not None:
            progress_callback("dispatching", executed)

        # Recheck shutdown after the checkpoint callback, before the ADB tap.
        if cancellation_requested():
            return cancelled_result()

        try:
            adb_tap(x, y)
        except Exception as exc:
            is_timeout = (
                isinstance(exc, TimeoutError)
                or "timeout" in type(exc).__name__.lower()
            )
            status = "INDETERMINATE TIMEOUT" if is_timeout else "FAILED"
            message = f"{label}: ADB tap {status}: {exc}"
            emit(f"[LIVE] STOP {message}")
            return message

        executed += 1

        # A failed post-dispatch checkpoint stops execution. The caller
        # must not retry this ADB action.
        if progress_callback is not None:
            progress_callback("dispatched", executed)

        emit(
            f"[LIVE] SENT {label}; ADB accepted command, "
            "game registration unverified"
        )
        return None

    # Complete the first required card selection before starting the clock.
    preselection = selection_plan.pre_attack_selection
    if preselection is not None:
        if cancellation_requested():
            return cancelled_result()

        label = f"pre-attack card selection slot={preselection.slot_id}"
        failure = send_tap(preselection.coordinates, label)
        if isinstance(failure, LiveExecutionResult):
            return failure
        if failure:
            return LiveExecutionResult(
                True, False, True, executed, failure,
                "timeout" in failure.lower(),
            )

        if cancellation_requested():
            return cancelled_result()

        if wait_with_cancellation(settle_seconds):
            return cancelled_result()

        emit(
            f"[LIVE] CARD SETTLED slot={preselection.slot_id} "
            f"wait={settle_seconds:.3f}s"
        )

    actions = []
    events_by_sequence = {
        event.event_sequence: event for event in schedule.events
    }

    # Existing planner handles troop and spell card selections.
    for selection in selection_plan.selections:
        target = events_by_sequence[selection.target_event_sequence]
        actions.append(_Action(
            at_seconds=float(selection.at_seconds),
            priority=0,
            event_sequence=target.event_sequence,
            kind="card_selection",
            coordinates=selection.coordinates,
            event_type=target.event_type,
            item=target.item,
            slot_id=selection.slot_id,
            tap_index=0,
            note=selection.purpose,
            selection_phase=selection.phase,
        ))

    # Hero and Siege selection are handled here, outside the existing planner.
    for event in schedule.events:
        if event.event_type not in HERO_SIEGE_EVENTS or not event.taps:
            continue

        first_tap = min(
            event.taps,
            key=lambda tap: (tap.at_seconds, tap.tap_index),
        )

        # Hero/Siege cards were previously selected at the exact same
        # timestamp as their deployment. That guaranteed a full settling
        # delay on the critical path. Move the selection into the latest
        # safe idle window before deployment when one exists.
        target_at = float(first_tap.at_seconds)
        selection_at = target_at - (
            settle_seconds + HERO_SIEGE_SELECTION_MARGIN_SECONDS
        )
        phase = "timeline"

        if selection_at < 0:
            selection_at = target_at
            phase = "deferred"
        else:
            blockers = tuple(
                other
                for other in schedule.events
                if other.event_sequence != event.event_sequence
                and other.taps
                and other.start_at_seconds < target_at
                and other.completed_at_seconds >= selection_at
            )
            if blockers:
                selection_at = max(
                    float(other.completed_at_seconds)
                    + HERO_SIEGE_SELECTION_MARGIN_SECONDS
                    for other in blockers
                )
                if (
                    selection_at + settle_seconds
                    + HERO_SIEGE_SELECTION_MARGIN_SECONDS > target_at
                ):
                    selection_at = target_at
                    phase = "deferred"

        actions.append(_Action(
            at_seconds=selection_at,
            priority=0,
            event_sequence=event.event_sequence,
            kind="card_selection",
            coordinates=card_coordinates[event.slot_id],
            event_type=event.event_type,
            item=event.item,
            slot_id=event.slot_id,
            tap_index=0,
            note=f"select {event.event_type} card before deployment",
            selection_phase=phase,
        ))

    for tap in schedule.taps:
        actions.append(_Action(
            at_seconds=float(tap.at_seconds),
            priority=1,
            event_sequence=tap.event_sequence,
            kind="deployment_tap",
            coordinates=tap.coordinates,
            event_type=tap.event_type,
            item=tap.item,
            slot_id=tap.slot_id,
            tap_index=tap.tap_index,
            note=tap.note,
        ))

    actions.sort(key=lambda action: (
        action.at_seconds,
        action.priority,
        action.event_sequence,
        action.tap_index,
    ))

    # Preparation timing is separate from the actual attack timeline.
    preparation_start = clock()
    timeline_shift = 0.0
    last_popup_check = None
    popup_check_cost = 0.0
    previous_action = None
    # Deployment taps a popup may have swallowed, as (sent_at, action).
    unconfirmed = []

    def resend_lost_taps(next_index):
        """Resend taps a popup swallowed. Return a result only to stop."""
        groups = {}
        for _, sent in unconfirmed:
            groups.setdefault(sent.slot_id, []).append(sent)
        unconfirmed.clear()
        pending = actions[next_index:]
        counted, heroes = [], []
        for slot_id, sent_actions in groups.items():
            kinds = {sent.event_type for sent in sent_actions}
            if slot_id not in card_coordinates:
                continue
            if kinds <= COUNTED_EVENTS:
                counted.append(card_coordinates[slot_id][0])
            elif kinds == {"hero_ability"}:
                heroes.append(card_coordinates[slot_id][0])
        read_cards = getattr(handle_popup, "read_cards", None)
        # One reading for all cards: deployment waits while this runs.
        readings = (
            read_cards(counted, heroes)
            if read_cards is not None and (counted or heroes)
            else {}
        )
        selected = None

        def send(point, retry_label):
            failure = send_tap(point, retry_label)
            if isinstance(failure, LiveExecutionResult) or not failure:
                return failure
            return LiveExecutionResult(
                True, False, True, executed, failure,
                "timeout" in failure.lower(),
            )

        def resend_lost_ability(name, card, sent_actions):
            if any(sent.event_type != "hero_ability" for sent in sent_actions):
                state = "deployment unverified"
            else:
                state = (readings.get(card[0]) if card else None) or "unclear"
            if state != "ready":
                emit(f"[LIVE] POPUP RETRY hero {name} skipped ({state})")
                return None
            emit(f"[LIVE] POPUP RETRY hero {name} resending ability")
            sent = sent_actions[-1]
            stop = send(
                sent.coordinates,
                f"popup_retry_ability seq={sent.event_sequence} {name}",
            )
            if not stop:
                unconfirmed.append((clock(), sent))
            return stop

        for slot_id, sent_actions in groups.items():
            if cancellation_requested():
                return cancelled_result()
            name = f"item={sent_actions[0].item} slot={slot_id}"
            card = card_coordinates.get(slot_id)
            if any(sent.event_type == "hero_ability" for sent in sent_actions):
                stop = resend_lost_ability(name, card, sent_actions)
                if stop:
                    return stop
                continue
            count = (
                readings.get(card[0]) if card and card[0] in counted else None
            )
            if count is None:
                emit(f"[LIVE] POPUP RETRY skipped (unverified) {name}")
                continue
            still_planned = sum(
                later.slot_id == slot_id and later.kind == "deployment_tap"
                for later in pending
            )
            lost = min(count - still_planned, len(sent_actions))
            if lost <= 0:
                emit(f"[LIVE] POPUP RETRY not needed {name} count={count}")
                continue
            emit(f"[LIVE] POPUP RETRY {name} count={count} resending={lost}")
            stop = send(card, f"popup_retry_selection {name}")
            if stop:
                return stop
            selected = slot_id
            if wait_with_cancellation(settle_seconds):
                return cancelled_result()
            for position, sent in enumerate(sent_actions[-lost:]):
                if position and wait_with_cancellation(POPUP_RETRY_TAP_SECONDS):
                    return cancelled_result()
                stop = send(
                    sent.coordinates,
                    f"popup_retry_tap seq={sent.event_sequence} "
                    f"{name} tap={sent.tap_index}",
                )
                if stop:
                    return stop
                unconfirmed.append((clock(), sent))

        # A later group may rely on the card selected before this retry.
        if selected is not None:
            following = next(
                (
                    later for later in pending
                    if later.kind == "card_selection"
                    or later.event_type != "hero_ability"
                ),
                None,
            )
            if (
                following is not None
                and following.kind != "card_selection"
                and following.slot_id != selected
            ):
                stop = send(
                    card_coordinates[following.slot_id],
                    f"popup_retry_reselection slot={following.slot_id}",
                )
                if stop:
                    return stop
                if wait_with_cancellation(settle_seconds):
                    return cancelled_result()
        return None

    for action_index, action in enumerate(actions):
        if cancellation_requested():
            return cancelled_result()

        # An event popup would swallow these taps, so look for one before each
        # group. Never look between selecting a card and deploying it.
        starts_group = previous_action is not None and (
            action.event_sequence != previous_action.event_sequence
            and previous_action.kind != "card_selection"
        )
        previous_action = action

        if attack_start_time is None:
            # Before the first deployment, actions use preparation timing.
            deadline = (
                preparation_start
                + action.at_seconds
                + timeline_shift
            )
        else:
            # After the first deployment, all actions use the attack clock.
            relative_seconds = (
                action.at_seconds - first_deployment_at_seconds
            )
            deadline = (
                attack_start_time
                + relative_seconds
                + timeline_shift
            )

        if (
            handle_popup is not None
            and starts_group
            and attack_start_time is not None
            and max(deadline, clock()) - attack_start_time
            >= POPUP_EARLIEST_SECONDS
            and (
                last_popup_check is None
                or max(deadline, clock()) - last_popup_check
                >= POPUP_CHECK_INTERVAL_SECONDS
            )
        ):
            # Start early enough that a check without a popup costs no time.
            idle = deadline - popup_check_cost - clock()
            if idle > 0 and wait_with_cancellation(idle):
                return cancelled_result()
            check_started = clock()
            popup_was_open = handle_popup()
            if popup_was_open:
                stop = resend_lost_taps(action_index)
                if stop:
                    return stop
            else:
                unconfirmed[:] = [
                    entry for entry in unconfirmed
                    if entry[0] >= check_started - POPUP_OPENING_SECONDS
                ]
            last_popup_check = clock()
            spent = last_popup_check - check_started
            if popup_was_open:
                timeline_shift += spent
                deadline += spent
                emit(
                    f"[LIVE] POPUP HOLD duration={spent:.3f}s "
                    f"timeline_shift={timeline_shift:.3f}s"
                )
            else:
                popup_check_cost = spent
                overrun = max(0.0, last_popup_check - deadline)
                timeline_shift += overrun
                deadline += overrun

        remaining = deadline - clock()
        if remaining > 0 and wait_with_cancellation(remaining):
            return cancelled_result()

        if cancellation_requested():
            return cancelled_result()

        label = (
            f"{action.kind} seq={action.event_sequence} "
            f"type={action.event_type} item={action.item} "
            f"slot={action.slot_id} tap={action.tap_index} "
            f"scheduled={action.at_seconds:.3f}s"
        )

        failure = send_tap(action.coordinates, label)
        if isinstance(failure, LiveExecutionResult):
            return failure
        if failure:
            return LiveExecutionResult(
                True, False, True, executed, failure,
                "timeout" in failure.lower(),
            )

        command_finished_at = clock()
        if handle_popup is not None and action.kind == "deployment_tap":
            unconfirmed.append((command_finished_at, action))

        is_first_deployment = (
            attack_start_time is None
            and action.kind == "deployment_tap"
            and action.event_type in ATTACK_START_EVENTS
        )

        if is_first_deployment:
            # Anchor the attack clock to the first successful deployment
            # command return. Actual in-game registration is unverified.
            first_deployment_at_seconds = action.at_seconds
            attack_start_time = command_finished_at

            # Preparation delays must not carry into the attack timeline.
            timeline_shift = 0.0

            emit(
                "[LIVE] FIRST DEPLOYMENT SENT; "
                f"type={action.event_type} item={action.item}"
            )
            emit(
                "[LIVE] ATTACK TIMELINE STARTED; "
                "game timer registration unverified"
            )
        elif action.kind != "card_selection":
            # Compensate only when this ADB command actually makes the
            # next scheduled action late. Command duration alone must not
            # shift the remaining timeline when the next deadline is
            # still reachable.
            if action_index + 1 < len(actions):
                next_action = actions[action_index + 1]

                if attack_start_time is None:
                    next_deadline = (
                        preparation_start
                        + next_action.at_seconds
                        + timeline_shift
                    )
                else:
                    next_deadline = (
                        attack_start_time
                        + (
                            next_action.at_seconds
                            - first_deployment_at_seconds
                        )
                        + timeline_shift
                    )

                command_overrun = max(
                    0.0,
                    command_finished_at - next_deadline,
                )

                if command_overrun:
                    timeline_shift += command_overrun
                    emit(
                        f"[LIVE] EXECUTION OVERRUN "
                        f"duration={command_overrun:.3f}s "
                        f"timeline_shift={timeline_shift:.3f}s"
                    )

        # Record the completed ADB call and timeline anchor before
        # honoring a shutdown request that arrived during that call.
        if cancellation_requested():
            return cancelled_result()

        if action.kind == "card_selection":
            if wait_with_cancellation(settle_seconds):
                return cancelled_result()

            if action.selection_phase == "deferred":
                # A deferred selection starts at the deployment event's
                # scheduled start. Its command and settling time therefore
                # remain additive to that event's own initial delay.
                if attack_start_time is not None:
                    timeline_shift += max(0.0, clock() - deadline)
            elif action_index + 1 < len(actions):
                # A planned selection normally has an idle window before
                # deployment. Only move the remaining timeline if the ADB
                # selection + settling actually overruns the next action's
                # deadline; do not charge the full settle duration when it
                # was already accommodated by that window.
                next_action = actions[action_index + 1]
                if attack_start_time is None:
                    next_deadline = (
                        preparation_start
                        + next_action.at_seconds
                        + timeline_shift
                    )
                else:
                    next_deadline = (
                        attack_start_time
                        + (
                            next_action.at_seconds
                            - first_deployment_at_seconds
                        )
                        + timeline_shift
                    )
                settle_overrun = max(0.0, clock() - next_deadline)
                if settle_overrun:
                    timeline_shift += settle_overrun
                    emit(
                        "[LIVE] CARD SETTLE OVERRUN "
                        f"duration={settle_overrun:.3f}s "
                        f"timeline_shift={timeline_shift:.3f}s"
                    )
            emit(
                f"[LIVE] CARD SETTLED slot={action.slot_id} "
                f"wait={settle_seconds:.3f}s "
                f"phase={action.selection_phase} "
                f"timeline_shift={timeline_shift:.3f}s"
            )

    # The last taps have no later group to check for them.
    if (
        unconfirmed
        and attack_start_time is not None
        and clock() - attack_start_time >= POPUP_EARLIEST_SECONDS
    ):
        if wait_with_cancellation(POPUP_OPENING_SECONDS):
            return cancelled_result()
        if handle_popup():
            stop = resend_lost_taps(len(actions))
            if stop:
                return stop

    emit(
        f"[LIVE] DISPATCH COMPLETE taps_sent={executed}; "
        "in-game action registration remains unverified"
    )
    return LiveExecutionResult(
        True,
        True,
        False,
        executed,
        attack_started_at=attack_start_time,
    )


def run_live_deployment(
    enabled: bool,
    schedule: EventSchedule,
    selection_plan: CardSelectionPlan,
    card_coordinates: Mapping[str, tuple[int, int]],
    adb_tap: Callable[[int, int], Any],
    *,
    log: Callable[[str], None] | None = None,
    executor: Callable[..., LiveExecutionResult] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    handle_popup: Callable[[], bool] | None = None,
) -> LiveExecutionResult | None:
    """Apply the explicit live-mode gate and execute only a complete plan.

    Disabled mode never invokes the executor or ADB callback.
    """
    if type(enabled) is not bool:
        raise TypeError("enabled must be a bool")

    emit = log or (lambda _message: None)

    if not enabled:
        emit(
            "[EDRAG EXECUTION] SIMULATION ONLY. "
            "No troop, Hero, Siege, or ability taps sent."
        )
        return None

    if not schedule.accepted:
        raise RuntimeError("Live deployment refused: event schedule rejected.")

    if not selection_plan.accepted:
        raise RuntimeError("Live deployment refused: card selection plan rejected.")

    if selection_plan.unavailable:
        raise RuntimeError(
            "Live deployment refused: one or more required "
            "card selections are unavailable."
        )

    emit(
        "[LIVE DEPLOYMENT] EXPLICIT LIVE MODE ENABLED. "
        "Supervised observation required."
    )

    selected_executor = executor or run_live_execution
    executor_kwargs = {"log": log}
    if cancel_check is not None:
        executor_kwargs["cancel_check"] = cancel_check
    if handle_popup is not None:
        executor_kwargs["handle_popup"] = handle_popup
    if progress_callback is not None:
        # Persist operation start before invoking the executor.
        progress_callback("deployment_started", 0)
        executor_kwargs["progress_callback"] = progress_callback

    result = selected_executor(
        schedule,
        selection_plan,
        card_coordinates,
        adb_tap,
        **executor_kwargs,
    )

    if getattr(result, "cancelled", False) is True:
        raise WorkflowCancelled(
            result.error or "Live deployment cancelled by shutdown request.",
            executed_taps=getattr(result, "executed_taps", None),
            indeterminate=getattr(result, "indeterminate", None),
            attack_started_at=getattr(result, "attack_started_at", None),
        )

    if (
        not result.accepted
        or not result.completed
        or result.stopped
    ):
        raise RuntimeError(
            "Live attack execution did not complete: "
            + (result.error or "unknown execution error")
        )

    if progress_callback is not None:
        progress_callback("completed", result.executed_taps)

    return result

