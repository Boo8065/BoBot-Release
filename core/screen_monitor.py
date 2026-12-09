"""Passive monitoring of screen uncertainty and workflow transitions."""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


class ObservationStatus(str, Enum):
    RECOGNIZED = "recognized"
    UNKNOWN = "unknown"
    CAPTURE_FAILED = "capture_failed"


@dataclass(frozen=True)
class MonitorResult:
    status: ObservationStatus
    workflow: str
    operation: str
    expected_screen: str | None
    observed_screen: str | None
    reason: str
    uncertainty_elapsed_seconds: float | None
    transition_elapsed_seconds: float | None
    block_gameplay: bool
    recovery_required: bool
    stalled_transition: bool


@dataclass(frozen=True)
class _Transition:
    workflow: str
    operation: str
    expected_screen: str
    started_at: float
    timeout_seconds: float


class ScreenMonitor:
    """Track uncertain observations and explicitly declared transitions.

    This class does not capture screenshots, classify images, dispatch device
    actions, dismiss popups, or restart the game. Callers supply observations
    from existing screen detectors and handle the returned safety decisions.
    """

    def __init__(
        self,
        *,
        uncertainty_threshold_seconds: float = 60.0,
        monotonic_fn: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] | None = None,
    ) -> None:
        if uncertainty_threshold_seconds <= 0:
            raise ValueError("uncertainty threshold must be positive")
        if not callable(monotonic_fn):
            raise TypeError("monotonic_fn must be callable")
        if log is not None and not callable(log):
            raise TypeError("log must be callable")

        self._threshold = float(uncertainty_threshold_seconds)
        self._clock = monotonic_fn
        self._log = log
        self._uncertainty_started_at: float | None = None
        self._uncertainty_owner: tuple[str, str] | None = None
        self._uncertainty_threshold_reported = False
        self._transition: _Transition | None = None
        self._recovery_latched = False

    @property
    def recovery_latched(self) -> bool:
        """Whether an explicit recovery completion is required."""
        return self._recovery_latched

    @property
    def uncertainty_active(self) -> bool:
        return self._uncertainty_started_at is not None

    def request_recovery(
        self,
        *,
        workflow: str,
        operation: str,
        reason: str,
    ) -> None:
        """Latch immediate recovery after a terminal verification failure."""
        self._require_text(workflow, "workflow")
        self._require_text(operation, "operation")
        self._require_text(reason, "reason")

        self._recovery_latched = True
        self._emit(
            "Immediate recovery requested: "
            f"workflow={workflow}, operation={operation}, reason={reason}"
        )

    def begin_transition(
        self,
        *,
        workflow: str,
        operation: str,
        expected_screen: str,
        timeout_seconds: float,
    ) -> None:
        """Start tracking one explicitly declared screen transition."""
        self._require_text(workflow, "workflow")
        self._require_text(operation, "operation")
        self._require_text(expected_screen, "expected_screen")

        if timeout_seconds <= 0:
            raise ValueError("transition timeout must be positive")
        if self._transition is not None:
            raise RuntimeError("A screen transition is already active")

        self._transition = _Transition(
            workflow=workflow,
            operation=operation,
            expected_screen=expected_screen,
            started_at=self._clock(),
            timeout_seconds=float(timeout_seconds),
        )
        self._emit(
            f"Transition started: workflow={workflow}, operation={operation}, "
            f"expected={expected_screen}, timeout={timeout_seconds:.1f}s"
        )

    def cancel_transition(self) -> None:
        """Explicitly abandon transition tracking without declaring success."""
        self._transition = None

    def observe(
        self,
        status: ObservationStatus | str,
        *,
        workflow: str,
        operation: str,
        observed_screen: str | None = None,
        reason: str = "",
        uncertainty_elapsed_before_seconds: float = 0.0,
    ) -> MonitorResult:
        """Record one fresh observation from an existing detector.

        ``uncertainty_elapsed_before_seconds`` allows a caller that only
        receives a terminal verification result to account for the bounded
        verification interval that elapsed before the first monitor callback.
        It is applied only when a new UNKNOWN period begins.
        """
        self._require_text(workflow, "workflow")
        self._require_text(operation, "operation")

        try:
            status = ObservationStatus(status)
        except ValueError as exc:
            raise ValueError(f"Unsupported observation status: {status}") from exc

        if status is ObservationStatus.RECOGNIZED:
            self._require_text(observed_screen, "observed_screen")

        if (
            not isinstance(uncertainty_elapsed_before_seconds, (int, float))
            or isinstance(uncertainty_elapsed_before_seconds, bool)
            or not math.isfinite(uncertainty_elapsed_before_seconds)
            or uncertainty_elapsed_before_seconds < 0
        ):
            raise ValueError(
                "uncertainty_elapsed_before_seconds must be a finite "
                "non-negative number"
            )

        now = self._clock()
        uncertainty_elapsed: float | None = None
        transition_elapsed: float | None = None
        expected_screen: str | None = None
        stalled = False
        # Keep gameplay blocked while any declared transition is active.
        # Only its owning workflow/operation may complete or expire it.
        transition_pending = self._transition is not None

        observation_owner = (workflow, operation)

        if status is ObservationStatus.UNKNOWN:
            if self._uncertainty_started_at is None:
                self._uncertainty_started_at = (
                    now - float(uncertainty_elapsed_before_seconds)
                )
                self._uncertainty_owner = observation_owner
                self._uncertainty_threshold_reported = False
                self._emit(
                    f"Unknown screen: workflow={workflow}, "
                    f"operation={operation}, "
                    f"reason={reason or 'No reason supplied'}, "
                    "uncertainty=0.0s"
                )
        elif (
            status is ObservationStatus.RECOGNIZED
            and self._uncertainty_owner == observation_owner
        ):
            # Only the workflow/operation that reported uncertainty
            # may resolve that uncertainty with positive recognition.
            self._uncertainty_started_at = None
            self._uncertainty_owner = None
            self._uncertainty_threshold_reported = False

        if self._uncertainty_started_at is not None:
            uncertainty_elapsed = max(
                0.0, now - self._uncertainty_started_at
            )
            if uncertainty_elapsed >= self._threshold:
                self._recovery_latched = True
                if not self._uncertainty_threshold_reported:
                    owner_workflow, owner_operation = (
                        self._uncertainty_owner
                    )
                    self._emit(
                        "Screen uncertainty reached recovery threshold: "
                        f"workflow={owner_workflow}, "
                        f"operation={owner_operation}, "
                        f"elapsed={uncertainty_elapsed:.1f}s; "
                        "recovery required"
                    )
                    self._uncertainty_threshold_reported = True

        transition = self._transition
        if (
            transition is not None
            and transition.workflow == workflow
            and transition.operation == operation
        ):
            expected_screen = transition.expected_screen
            transition_elapsed = max(0.0, now - transition.started_at)
            transition_timed_out = (
                transition_elapsed >= transition.timeout_seconds
            )
            expected_screen_observed = (
                status is ObservationStatus.RECOGNIZED
                and observed_screen == transition.expected_screen
            )

            if expected_screen_observed and not transition_timed_out:
                self._transition = None
                transition_pending = False
                self._emit(
                    f"Transition recognized: workflow={transition.workflow}, "
                    f"operation={transition.operation}, "
                    f"screen={transition.expected_screen}"
                )
            elif transition_timed_out:
                # A transition deadline is independent of screenshot
                # recognition. Capture failure and unknown observations
                # remain separately reported by their own status events.
                transition_pending = True
                stalled = True
                self._recovery_latched = True
                observed_label = (
                    observed_screen
                    if status is ObservationStatus.RECOGNIZED
                    else "unavailable"
                )
                self._emit(
                    f"Stalled transition: workflow={transition.workflow}, "
                    f"operation={transition.operation}, "
                    f"expected={transition.expected_screen}, "
                    f"observed={observed_label}, "
                    f"elapsed={transition_elapsed:.1f}s"
                )
                # Remove the expired transition so the same stall is not
                # reported repeatedly on subsequent observations.
                self._transition = None
            else:
                # The expected screen has not appeared yet. Keep gameplay
                # blocked until it appears or the transition deadline expires.
                transition_pending = True

        if status is ObservationStatus.CAPTURE_FAILED:
            self._emit(
                f"Screenshot capture failed: workflow={workflow}, "
                f"operation={operation}, reason={reason or 'No reason supplied'}"
            )

        block_gameplay = (
            status is not ObservationStatus.RECOGNIZED
            or self._uncertainty_started_at is not None
            or transition_pending
            or self._recovery_latched
        )

        return MonitorResult(
            status=status,
            workflow=workflow,
            operation=operation,
            expected_screen=expected_screen,
            observed_screen=observed_screen,
            reason=reason,
            uncertainty_elapsed_seconds=uncertainty_elapsed,
            transition_elapsed_seconds=transition_elapsed,
            block_gameplay=block_gameplay,
            recovery_required=self._recovery_latched,
            stalled_transition=stalled,
        )

    def acknowledge_recovery(self) -> None:
        """Clear monitoring state after the caller verifies recovery is safe.

        The caller must only invoke this after completing the required
        recovery and independent Home Village verification.
        """
        self._uncertainty_started_at = None
        self._uncertainty_owner = None
        self._uncertainty_threshold_reported = False
        self._transition = None
        self._recovery_latched = False
        self._emit("Recovery acknowledged; monitor state reset")

    @staticmethod
    def _require_text(value: str | None, name: str) -> None:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")

    def _emit(self, message: str) -> None:
        if self._log is not None:
            self._log(f"[SCREEN MONITOR] {message}")
