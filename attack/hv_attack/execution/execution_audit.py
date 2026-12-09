from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from attack.hv_attack.execution.execution_controller import (
    ExecutionControllerResult,
)
from attack.hv_attack.execution.execution_state import StateTransition


@dataclass(frozen=True)
class AuditTap:
    event_sequence: int
    event_type: str
    item: str
    slot_id: str
    tap_index: int
    coordinates: tuple[int, int]
    scheduled_at_seconds: float
    simulated_success: bool | None
    simulation_message: str | None


@dataclass(frozen=True)
class AuditEvent:
    event_sequence: int
    event_type: str
    item: str
    slot_id: str
    start_at_seconds: float
    completed_at_seconds: float
    trigger_event: str | None
    trigger_item: str | None
    trigger_phase: str | None
    taps: tuple[AuditTap, ...]


@dataclass(frozen=True)
class ExecutionAuditReport:
    strategy_name: str
    accepted: bool
    completed: bool
    final_phase: str
    random_seed: int | None
    scheduled_event_count: int
    scheduled_tap_count: int
    simulated_tap_count: int
    verification_passed: bool | None
    checked_tap_count: int
    events: tuple[AuditEvent, ...]
    lifecycle: tuple[StateTransition, ...]
    errors: tuple[str, ...]
    audit_errors: tuple[str, ...]


def build_execution_audit(
    result: ExecutionControllerResult,
    *,
    strategy_name: str,
    source_events: Sequence[Any] | None = None,
) -> ExecutionAuditReport:
    """Build an immutable audit from an offline execution result.

    source_events preserves trigger metadata that is not copied into the
    scheduled event representation.

    This function performs no device I/O and does not mutate execution state.
    """

    if not isinstance(result, ExecutionControllerResult):
        raise TypeError("result must be an ExecutionControllerResult")

    if not isinstance(strategy_name, str) or not strategy_name.strip():
        raise ValueError("strategy_name must be a non-empty string")

    if source_events is not None and (
        not isinstance(source_events, Sequence)
        or isinstance(source_events, (str, bytes))
    ):
        raise TypeError("source_events must be a sequence or None")

    audit_errors: list[str] = []
    source_by_sequence: dict[int, Any] = {}

    if source_events is not None:
        for index, event in enumerate(source_events):
            sequence = getattr(event, "sequence", None)

            if (
                not isinstance(sequence, int)
                or isinstance(sequence, bool)
                or sequence < 1
            ):
                audit_errors.append(
                    f"source event at index {index} has an invalid sequence"
                )
                continue

            if sequence in source_by_sequence:
                audit_errors.append(
                    f"duplicate source event sequence: {sequence}"
                )
                continue

            source_by_sequence[sequence] = event

    schedule = result.schedule
    simulation = result.simulation
    verification = result.verification

    scheduled_events = (
        schedule.events
        if schedule is not None and isinstance(schedule.events, tuple)
        else ()
    )
    scheduled_taps = (
        schedule.taps
        if schedule is not None and isinstance(schedule.taps, tuple)
        else ()
    )
    simulation_records = (
        simulation.records
        if simulation is not None and isinstance(simulation.records, tuple)
        else ()
    )

    records_by_key: dict[tuple[int, int], Any] = {}

    for index, record in enumerate(simulation_records):
        key = (
            getattr(record, "event_sequence", None),
            getattr(record, "tap_index", None),
        )

        if key in records_by_key:
            audit_errors.append(
                f"duplicate simulation record identity at index {index}: {key}"
            )
            continue

        records_by_key[key] = record

    scheduled_keys: set[tuple[int, int]] = set()
    audit_events: list[AuditEvent] = []

    for scheduled_event in scheduled_events:
        sequence = scheduled_event.event_sequence
        source_event = source_by_sequence.get(sequence)

        if source_events is not None and source_event is None:
            audit_errors.append(
                f"scheduled event {sequence} has no matching source event"
            )

        event_taps: list[AuditTap] = []

        for tap in scheduled_event.taps:
            key = (tap.event_sequence, tap.tap_index)
            scheduled_keys.add(key)
            record = records_by_key.get(key)

            event_taps.append(
                AuditTap(
                    event_sequence=tap.event_sequence,
                    event_type=tap.event_type,
                    item=tap.item,
                    slot_id=tap.slot_id,
                    tap_index=tap.tap_index,
                    coordinates=tap.coordinates,
                    scheduled_at_seconds=float(tap.at_seconds),
                    simulated_success=(
                        record.success if record is not None else None
                    ),
                    simulation_message=(
                        record.message if record is not None else None
                    ),
                )
            )

        audit_events.append(
            AuditEvent(
                event_sequence=sequence,
                event_type=scheduled_event.event_type,
                item=scheduled_event.item,
                slot_id=scheduled_event.slot_id,
                start_at_seconds=float(scheduled_event.start_at_seconds),
                completed_at_seconds=float(
                    scheduled_event.completed_at_seconds
                ),
                trigger_event=(
                    getattr(source_event, "trigger_event", None)
                    if source_event is not None else None
                ),
                trigger_item=(
                    getattr(source_event, "trigger_item", None)
                    if source_event is not None else None
                ),
                trigger_phase=(
                    getattr(source_event, "trigger_phase", None)
                    if source_event is not None else None
                ),
                taps=tuple(event_taps),
            )
        )

    for key in records_by_key:
        if key not in scheduled_keys:
            audit_errors.append(
                f"simulation record has no matching scheduled tap: {key}"
            )

    state = result.state
    lifecycle = (
        state.history
        if state is not None and isinstance(state.history, tuple)
        else ()
    )
    final_phase = (
        state.phase.value
        if state is not None and hasattr(state.phase, "value")
        else "unknown"
    )

    return ExecutionAuditReport(
        strategy_name=strategy_name.strip(),
        accepted=result.accepted is True,
        completed=result.completed is True,
        final_phase=final_phase,
        random_seed=(
            schedule.random_seed if schedule is not None else None
        ),
        scheduled_event_count=len(scheduled_events),
        scheduled_tap_count=len(scheduled_taps),
        simulated_tap_count=len(simulation_records),
        verification_passed=(
            verification.passed if verification is not None else None
        ),
        checked_tap_count=(
            verification.checked_count if verification is not None else 0
        ),
        events=tuple(audit_events),
        lifecycle=tuple(lifecycle),
        errors=tuple(result.errors),
        audit_errors=tuple(audit_errors),
    )


def format_execution_audit(report: ExecutionAuditReport) -> str:
    """Render an audit report as readable plain text."""

    if not isinstance(report, ExecutionAuditReport):
        raise TypeError("report must be an ExecutionAuditReport")

    lines = [
        "OFFLINE EXECUTION AUDIT",
        "=" * 72,
        f"Strategy: {report.strategy_name}",
        f"Accepted: {report.accepted}",
        f"Completed: {report.completed}",
        f"Final phase: {report.final_phase}",
        f"Random seed: {report.random_seed}",
        "",
        "SUMMARY",
        "-" * 72,
        f"Scheduled events: {report.scheduled_event_count}",
        f"Scheduled taps: {report.scheduled_tap_count}",
        f"Simulated taps: {report.simulated_tap_count}",
        f"Verification passed: {report.verification_passed}",
        f"Verified taps: {report.checked_tap_count}",
        "",
        "EVENT TIMELINE",
        "-" * 72,
    ]

    for event in report.events:
        lines.append(
            f"#{event.event_sequence} {event.event_type}: {event.item}"
        )
        lines.append(
            f"  Slot: {event.slot_id!r} | "
            f"Start: {event.start_at_seconds:.3f}s | "
            f"Complete: {event.completed_at_seconds:.3f}s"
        )

        if event.trigger_event is not None:
            lines.append(
                f"  Trigger: {event.trigger_event} / "
                f"{event.trigger_item} "
                f"(phase={event.trigger_phase or 'after_drop'})"
            )

        for tap in event.taps:
            status = (
                "SIMULATED SUCCESS"
                if tap.simulated_success is True
                else "SIMULATED FAILURE"
                if tap.simulated_success is False
                else "NOT SIMULATED"
            )
            lines.append(
                f"  Tap {tap.tap_index}: {tap.coordinates} "
                f"at {tap.scheduled_at_seconds:.3f}s - {status}"
            )

            if tap.simulation_message:
                lines.append(f"    {tap.simulation_message}")

    lines.extend(["", "LIFECYCLE", "-" * 72])

    for transition in report.lifecycle:
        lines.append(
            f"{transition.sequence}. "
            f"{transition.from_phase.value} -> "
            f"{transition.to_phase.value}: {transition.reason}"
        )

    lines.extend(["", "EXECUTION ERRORS", "-" * 72])

    if report.errors:
        lines.extend(f"- {error}" for error in report.errors)
    else:
        lines.append("None")

    lines.extend(["", "AUDIT INTEGRITY ERRORS", "-" * 72])

    if report.audit_errors:
        lines.extend(f"- {error}" for error in report.audit_errors)
    else:
        lines.append("None")

    lines.extend([
        "",
        "NOTE: This report records offline scheduling, simulation, and "
        "internal verification only. It does not establish that actions "
        "occurred in the live game or that the battlefield outcome succeeded.",
    ])

    return "\n".join(lines)



def audit_report_to_dict(report: ExecutionAuditReport) -> dict[str, Any]:
    """Convert an audit report into JSON-compatible primitive values."""

    if not isinstance(report, ExecutionAuditReport):
        raise TypeError("report must be an ExecutionAuditReport")

    payload = {
        "schema_version": 1,
        "report": asdict(report),
    }

    # Normalize enums, tuples, and nested dataclasses into JSON primitives.
    return json.loads(json.dumps(payload, ensure_ascii=False))


def write_execution_audit(
    report: ExecutionAuditReport,
    destination: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Persist an audit as UTF-8 JSON.

    Parent directories are created when needed. Existing files are protected
    unless overwrite=True is explicitly supplied.
    """

    if not isinstance(destination, (str, Path)):
        raise TypeError("destination must be a string or Path")

    if isinstance(destination, str) and not destination.strip():
        raise ValueError("destination must be a non-empty path")

    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")

    payload = audit_report_to_dict(report)
    output_path = Path(destination)

    if output_path.suffix.lower() != ".json":
        raise ValueError("audit destination must use a .json extension")

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"audit file already exists: {output_path}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    mode = "w" if overwrite else "x"
    with output_path.open(mode, encoding="utf-8") as handle:
        json.dump(
            payload,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write(chr(10))

    return output_path
