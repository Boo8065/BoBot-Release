"""Bounded, fail-closed verification of Builder Base battle phases."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from vision.builder_base.builder_base_phase_detection import (
    BuilderBasePhase,
    BuilderBasePhaseDetection,
    detect_builder_base_phase,
)


MAX_STEP_TIMEOUT_SECONDS = 10.0
CANCELLATION_POLL_SECONDS = 0.05


@dataclass(frozen=True)
class BuilderBasePhaseVerification:
    phase: BuilderBasePhase
    attempts: int
    last_detected_phase: BuilderBasePhase
    reason: str
    elapsed_seconds: float
    last_detection: BuilderBasePhaseDetection | None = None


def verify_builder_base_phase(
    capture_frame_fn: Callable[[float], object],
    *,
    project_dir: str | Path,
    timeout_seconds: float = MAX_STEP_TIMEOUT_SECONDS,
    poll_interval_seconds: float = 1.0,
    settle_seconds: float = 0.5,
    on_log: Callable[[str], None] = print,
    cancel_check: Callable[[], bool] | None = None,
    detector: Callable = detect_builder_base_phase,
) -> BuilderBasePhaseVerification:
    """Require two consecutive fresh screenshots to confirm one phase.

    capture_frame_fn receives the remaining capture timeout and must return a
    newly captured frame. In production, adapt ScreenshotManager.capture()
    through this callback.

    The verifier performs no device actions. Capture safety remains the
    responsibility of the supplied screenshot manager/capture function.

    Cancellation is checked at intervals no longer than 50 ms during waits.
    Logging failures are ignored so they cannot interrupt verification.
    """

    if not callable(capture_frame_fn):
        raise TypeError("capture_frame_fn must be callable")

    if timeout_seconds <= 0 or timeout_seconds > MAX_STEP_TIMEOUT_SECONDS:
        raise ValueError("timeout_seconds must be > 0 and <= 10 seconds")

    if poll_interval_seconds <= 0 or settle_seconds < 0:
        raise ValueError("poll interval must be positive and settle non-negative")

    if cancel_check is not None and not callable(cancel_check):
        raise TypeError("cancel_check must be callable")

    started = time.monotonic()
    reserve_seconds = min(0.25, timeout_seconds * 0.1)
    deadline = started + timeout_seconds - reserve_seconds

    attempts = 0
    consecutive_phase = BuilderBasePhase.UNKNOWN
    consecutive_count = 0
    last_phase = BuilderBasePhase.UNKNOWN
    last_detection = None

    def emit(message: str) -> None:
        """Logging must never interrupt safety verification."""
        try:
            on_log(message)
        except Exception:
            pass

    def cancellation_reason() -> str | None:
        if cancel_check is None:
            return None

        try:
            if cancel_check():
                return "Verification cancelled."
        except Exception as exc:
            return (
                "Cancellation check failed; aborting safely: "
                f"{type(exc).__name__}: {exc}"
            )

        return None

    def finish(
        phase: BuilderBasePhase,
        reason: str,
    ) -> BuilderBasePhaseVerification:
        elapsed = time.monotonic() - started

        emit(
            f"[BB PHASE VERIFY] phase={phase.value} attempts={attempts} "
            f"elapsed={elapsed:.3f}s reason={reason}"
        )

        return BuilderBasePhaseVerification(
            phase=phase,
            attempts=attempts,
            last_detected_phase=last_phase,
            reason=reason,
            elapsed_seconds=elapsed,
            last_detection=last_detection,
        )

    def interruptible_wait(
        duration: float,
    ) -> str | None:
        """Wait in short intervals while checking cancellation."""
        wait_deadline = min(
            time.monotonic() + duration,
            deadline,
        )

        while True:
            reason = cancellation_reason()
            if reason is not None:
                return reason

            remaining = wait_deadline - time.monotonic()
            if remaining <= 0:
                return None

            time.sleep(
                min(CANCELLATION_POLL_SECONDS, remaining)
            )

    reason = cancellation_reason()
    if reason is not None:
        return finish(BuilderBasePhase.UNKNOWN, reason)

    settle = min(
        settle_seconds,
        max(0.0, deadline - time.monotonic()),
    )

    if settle > 0:
        reason = interruptible_wait(settle)
        if reason is not None:
            return finish(BuilderBasePhase.UNKNOWN, reason)

    while time.monotonic() < deadline:
        reason = cancellation_reason()
        if reason is not None:
            return finish(BuilderBasePhase.UNKNOWN, reason)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break

        attempts += 1

        try:
            frame = capture_frame_fn(remaining)

            if frame is None:
                raise RuntimeError(
                    "Screenshot capture returned no frame"
                )

        except Exception as exc:
            reason = (
                f"Screenshot capture failed: "
                f"{type(exc).__name__}: {exc}"
            )
            emit(f"[BB PHASE VERIFY] {reason}")
            return finish(BuilderBasePhase.UNKNOWN, reason)

        reason = cancellation_reason()
        if reason is not None:
            return finish(
                BuilderBasePhase.UNKNOWN,
                "Verification cancelled after screenshot capture."
                if reason == "Verification cancelled."
                else reason,
            )

        if time.monotonic() >= deadline:
            return finish(
                BuilderBasePhase.UNKNOWN,
                "Verification deadline reached during screenshot capture.",
            )

        try:
            detection = detector(frame, project_dir=project_dir)

            detected_phase = detection.phase

            if not isinstance(detected_phase, BuilderBasePhase):
                raise TypeError(
                    "Phase detector returned an invalid phase value"
                )

            detection_reason = getattr(
                detection,
                "reason",
                "No detection reason supplied",
            )

            last_detection = detection

        except Exception as exc:
            reason = (
                f"Phase detector failed: "
                f"{type(exc).__name__}: {exc}"
            )
            emit(f"[BB PHASE VERIFY] {reason}")
            return finish(BuilderBasePhase.UNKNOWN, reason)

        last_phase = detected_phase

        emit(
            f"[BB PHASE VERIFY] attempt={attempts} "
            f"detected={detected_phase.value} "
            f"reason={detection_reason}"
        )

        if detected_phase == BuilderBasePhase.UNKNOWN:
            consecutive_phase = BuilderBasePhase.UNKNOWN
            consecutive_count = 0

        elif detected_phase == consecutive_phase:
            consecutive_count += 1

        else:
            consecutive_phase = detected_phase
            consecutive_count = 1

        if consecutive_count >= 2:
            return finish(
                detected_phase,
                "Same phase confirmed on two consecutive fresh screenshots.",
            )

        remaining = deadline - time.monotonic()

        if remaining > 0:
            reason = interruptible_wait(
                min(poll_interval_seconds, remaining)
            )

            if reason is not None:
                return finish(BuilderBasePhase.UNKNOWN, reason)

    reason = cancellation_reason()

    if reason is None:
        reason = (
            "Verification deadline reached without two consecutive "
            "matching fresh screenshots."
        )

    return finish(BuilderBasePhase.UNKNOWN, reason)
