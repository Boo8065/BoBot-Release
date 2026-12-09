from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from attack.hv_attack.execution.execution_audit import (
    ExecutionAuditReport,
    build_execution_audit,
)
from attack.hv_attack.execution.execution_controller import (
    ExecutionControllerResult,
)


@dataclass(frozen=True)
class StrategyExecutionReport:
    """Readable strategy report backed by an immutable execution audit."""

    audit_report: ExecutionAuditReport
    text: str


def _display_name(value: str) -> str:
    return value.replace("_", " ").strip().title()


def _event_label(event_type: str, item: str) -> str:
    return f"{_display_name(event_type)}: {_display_name(item)}"


def format_strategy_execution_report(
    report: ExecutionAuditReport,
) -> str:
    """Format an execution audit as a readable strategy timeline."""

    if not isinstance(report, ExecutionAuditReport):
        raise TypeError("report must be an ExecutionAuditReport")

    status = (
        "COMPLETED"
        if report.completed and report.accepted
        else "REJECTED"
        if not report.accepted
        else "INCOMPLETE"
    )

    lines = [
        "BOBOT STRATEGY EXECUTION REPORT",
        "=" * 76,
        f"Strategy: {report.strategy_name}",
        f"Status: {status}",
        f"Final phase: {report.final_phase}",
        f"Random seed: {report.random_seed}",
        "",
        "EXECUTION SUMMARY",
        "-" * 76,
        f"Accepted: {report.accepted}",
        f"Completed: {report.completed}",
        f"Scheduled events: {report.scheduled_event_count}",
        f"Scheduled taps: {report.scheduled_tap_count}",
        f"Simulated taps: {report.simulated_tap_count}",
        f"Verification passed: {report.verification_passed}",
        f"Verified taps: {report.checked_tap_count}",
        "",
        "DEPLOYMENT TIMELINE",
        "-" * 76,
    ]

    ordered_events = sorted(
        report.events,
        key=lambda event: (
            event.start_at_seconds,
            event.event_sequence,
        ),
    )

    if not ordered_events:
        lines.append("No scheduled events.")
    else:
        for event in ordered_events:
            lines.append(
                f"[{event.start_at_seconds:8.3f}s] "
                f"#{event.event_sequence} "
                f"{_event_label(event.event_type, event.item)}"
            )

            lines.append(
                f"    Slot: {event.slot_id or 'N/A'} | "
                f"Completion: {event.completed_at_seconds:.3f}s"
            )

            if event.trigger_event is not None:
                trigger = (
                    f"{_display_name(event.trigger_event)} / "
                    f"{_display_name(event.trigger_item or '')}"
                )
                phase = event.trigger_phase or "after_drop"
                lines.append(
                    f"    Dependency: {trigger} "
                    f"(phase: {phase})"
                )

            if not event.taps:
                lines.append("    No tap coordinates.")
                continue

            for tap in sorted(
                event.taps,
                key=lambda value: (
                    value.scheduled_at_seconds,
                    value.tap_index,
                ),
            ):
                if tap.simulated_success is True:
                    tap_status = "SIMULATED SUCCESS"
                elif tap.simulated_success is False:
                    tap_status = "SIMULATED FAILURE"
                else:
                    tap_status = "NOT SIMULATED"

                lines.append(
                    f"    Tap {tap.tap_index}: "
                    f"{tap.coordinates} at "
                    f"{tap.scheduled_at_seconds:.3f}s "
                    f"| {tap_status}"
                )

                if tap.simulation_message:
                    lines.append(
                        f"        {tap.simulation_message}"
                    )

    lines.extend([
        "",
        "LIFECYCLE HISTORY",
        "-" * 76,
    ])

    if report.lifecycle:
        for transition in report.lifecycle:
            lines.append(
                f"{transition.sequence}. "
                f"{transition.from_phase.value} -> "
                f"{transition.to_phase.value}: "
                f"{transition.reason}"
            )
    else:
        lines.append("No lifecycle transitions recorded.")

    lines.extend([
        "",
        "EXECUTION ERRORS",
        "-" * 76,
    ])

    lines.extend(
        f"- {error}" for error in report.errors
    ) if report.errors else lines.append("None")

    lines.extend([
        "",
        "AUDIT INTEGRITY",
        "-" * 76,
    ])

    lines.extend(
        f"- {error}" for error in report.audit_errors
    ) if report.audit_errors else lines.append("No integrity errors.")

    lines.extend([
        "",
        "IMPORTANT LIMITATION",
        "-" * 76,
        "This report describes offline scheduling, simulation, and internal",
        "verification only. Simulated success does not establish that a tap",
        "was sent to the live game or that an attack succeeded.",
    ])

    return "\n".join(lines)


def build_strategy_execution_report(
    result: ExecutionControllerResult,
    *,
    strategy_name: str,
    source_events: Sequence[Any] | None = None,
) -> StrategyExecutionReport:
    """Build a readable report from an offline controller result."""

    audit = build_execution_audit(
        result,
        strategy_name=strategy_name,
        source_events=source_events,
    )

    return StrategyExecutionReport(
        audit_report=audit,
        text=format_strategy_execution_report(audit),
    )


def write_strategy_execution_report(
    report: StrategyExecutionReport,
    destination: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a readable UTF-8 text report without accidental overwrites."""

    if not isinstance(report, StrategyExecutionReport):
        raise TypeError("report must be a StrategyExecutionReport")

    if not isinstance(destination, (str, Path)):
        raise TypeError("destination must be a string or Path")

    if isinstance(destination, str) and not destination.strip():
        raise ValueError("destination must be a non-empty path")

    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be a boolean")

    output_path = Path(destination)

    if output_path.suffix.lower() != ".txt":
        raise ValueError("report destination must use a .txt extension")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    mode = "w" if overwrite else "x"

    with output_path.open(mode, encoding="utf-8") as handle:
        handle.write(report.text)
        handle.write(chr(10))

    return output_path
