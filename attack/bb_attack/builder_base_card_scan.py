"""Stable, read-only Builder Base card scanning."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from vision.builder_base.builder_base_army_bar_reader import (
    ArmyBarCardState,
    BuilderBaseArmyBarRead,
    read_builder_base_army_bar,
)
from vision.builder_base.builder_base_card_detection import (
    BuilderBaseCardsDetection,
    detect_builder_base_cards,
)
from vision.builder_base.builder_base_phase_detection import BuilderBasePhase


DEFAULT_SCAN_FRAMES = 3
DEFAULT_SCAN_INTERVAL_SECONDS = 0.12
DEFAULT_CAPTURE_TIMEOUT_SECONDS = 5.0


@dataclass(frozen=True)
class BuilderBaseStableCardScan:
    phase: BuilderBasePhase
    valid: bool
    hero_available: bool | None
    troop_availability: tuple[bool, ...]
    frames_captured: int
    reason: str
    troop_states: tuple[str, ...] = ()


def _cancelled(
    cancel_check: Callable[[], bool] | None,
) -> bool:
    if cancel_check is None:
        return False

    try:
        return bool(cancel_check())
    except Exception:
        # A broken cancellation check must fail closed.
        return True


def _unknown(
    phase: BuilderBasePhase,
    frames_captured: int,
    reason: str,
) -> BuilderBaseStableCardScan:
    return BuilderBaseStableCardScan(
        phase=phase,
        valid=False,
        hero_available=None,
        troop_availability=(),
        frames_captured=frames_captured,
        reason=reason,
    )


def _wait_interruptibly(
    seconds: float,
    *,
    cancel_check: Callable[[], bool] | None,
    sleep: Callable[[float], None],
) -> bool:
    deadline = time.monotonic() + max(0.0, seconds)

    while time.monotonic() < deadline:
        if _cancelled(cancel_check):
            return False

        remaining = deadline - time.monotonic()
        sleep(min(0.05, remaining))

    return not _cancelled(cancel_check)


def scan_builder_base_cards_stable(
    *,
    phase: BuilderBasePhase,
    capture_frame_fn: Callable[[float], object],
    detector: Callable[
        [object, BuilderBasePhase],
        BuilderBaseCardsDetection,
    ] = detect_builder_base_cards,
    cancel_check: Callable[[], bool] | None = None,
    scan_frames: int = DEFAULT_SCAN_FRAMES,
    scan_interval_seconds: float = DEFAULT_SCAN_INTERVAL_SECONDS,
    capture_timeout_seconds: float = DEFAULT_CAPTURE_TIMEOUT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> BuilderBaseStableCardScan:
    """Capture fresh frames and majority-vote card availability.

    No device interaction is performed. The phase must already have been
    verified by the Builder Base phase-verification workflow.
    """
    if not isinstance(phase, BuilderBasePhase):
        return _unknown(
            BuilderBasePhase.UNKNOWN,
            0,
            "A verified BuilderBasePhase enum is required.",
        )

    if phase == BuilderBasePhase.UNKNOWN:
        return _unknown(
            phase,
            0,
            "Cannot scan cards without a verified battle phase.",
        )

    if not callable(capture_frame_fn) or not callable(detector):
        return _unknown(
            phase,
            0,
            "Capture and detector callbacks must be callable.",
        )

    if scan_frames != DEFAULT_SCAN_FRAMES:
        return _unknown(
            phase,
            0,
            "Exactly three fresh frames are required.",
        )

    if (
        scan_interval_seconds < 0
        or capture_timeout_seconds <= 0
    ):
        return _unknown(
            phase,
            0,
            "Scan interval must be non-negative and capture timeout positive.",
        )

    if _cancelled(cancel_check):
        return _unknown(phase, 0, "Card scan cancelled before capture.")

    detections: list[BuilderBaseArmyBarRead] = []
    expected_troops = 6 if phase == BuilderBasePhase.PHASE1 else 8

    for index in range(DEFAULT_SCAN_FRAMES):
        if _cancelled(cancel_check):
            return _unknown(
                phase,
                len(detections),
                "Card scan cancelled before screenshot capture.",
            )

        try:
            frame = capture_frame_fn(capture_timeout_seconds)
        except Exception as exc:
            return _unknown(
                phase,
                len(detections),
                f"Screenshot capture failed: {type(exc).__name__}: {exc}",
            )

        if frame is None:
            return _unknown(
                phase,
                len(detections),
                "Screenshot capture returned no frame.",
            )

        try:
            detection = read_builder_base_army_bar(
                frame,
                phase,
                detector=detector,
            )
        except Exception as exc:
            return _unknown(
                phase,
                len(detections) + 1,
                f"Card detector failed: {type(exc).__name__}: {exc}",
            )

        if not isinstance(detection, BuilderBaseArmyBarRead):
            return _unknown(
                phase,
                len(detections) + 1,
                "Card detector returned an invalid result type.",
            )

        if not detection.valid or detection.phase != phase:
            return _unknown(
                phase,
                len(detections) + 1,
                f"Card detection was invalid: {detection.reason}",
            )

        if (
            detection.hero_available is None
            or len(detection.troop_slots) != expected_troops
            or any(card.available is None for card in detection.troop_slots)
        ):
            return _unknown(
                phase,
                len(detections) + 1,
                "Card detection did not provide every expected slot.",
            )

        detections.append(detection)

        if index < DEFAULT_SCAN_FRAMES - 1:
            if not _wait_interruptibly(
                scan_interval_seconds,
                cancel_check=cancel_check,
                sleep=sleep,
            ):
                return _unknown(
                    phase,
                    len(detections),
                    "Card scan cancelled between screenshots.",
                )

    hero_votes = sum(
        bool(detection.hero_available)
        for detection in detections
    )

    troop_votes = tuple(
        sum(
            bool(detection.troop_slots[index].available)
            for detection in detections
        )
        for index in range(expected_troops)
    )

    hero_available = hero_votes >= 2
    troop_availability = tuple(votes >= 2 for votes in troop_votes)
    troop_states = tuple(
        ArmyBarCardState.ACTIVE.value
        if available
        else (
            ArmyBarCardState.DEPLETED.value
            if phase == BuilderBasePhase.PHASE2
            else ArmyBarCardState.UNAVAILABLE.value
        )
        for available in troop_availability
    )

    return BuilderBaseStableCardScan(
        phase=phase,
        valid=True,
        hero_available=hero_available,
        troop_availability=troop_availability,
        frames_captured=len(detections),
        reason=(
            "Three fresh screenshots scanned; "
            "availability decided by two-of-three majority."
        ),
        troop_states=troop_states,
    )
