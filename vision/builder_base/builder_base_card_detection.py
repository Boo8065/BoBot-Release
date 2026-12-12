"""Read-only Builder Base hero and troop-card availability detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.builder_base.builder_base_phase_detection import BuilderBasePhase
from vision.common.image_input import load_image


SCREEN_WIDTH = 1600
SCREEN_HEIGHT = 900

CARD_Y = 805
CARD_HALF_WIDTH = 42
CARD_TOP_OFFSET = 2
CARD_BOTTOM_OFFSET = 68

HERO_SLOT = (160, CARD_Y)

PHASE1_TROOP_SLOTS = (
    (305, CARD_Y),
    (430, CARD_Y),
    (555, CARD_Y),
    (680, CARD_Y),
    (805, CARD_Y),
    (930, CARD_Y),
)

PHASE2_TROOP_SLOTS = PHASE1_TROOP_SLOTS + (
    (1055, CARD_Y),
    (1180, CARD_Y),
)

COLORED_FRACTION_THRESHOLD = 0.18
MEAN_SATURATION_THRESHOLD = 16.0
MID_SATURATION_THRESHOLD = 28.0
MEANINGFUL_VALUE_THRESHOLD = 40
COLORED_PIXEL_SATURATION_THRESHOLD = 40


@dataclass(frozen=True)
class BuilderBaseCardDetection:
    slot: tuple[int, int]
    available: bool | None
    colored_fraction: float | None
    mean_saturation: float | None
    mid_mean_saturation: float | None
    reason: str


@dataclass(frozen=True)
class BuilderBaseCardsDetection:
    phase: BuilderBasePhase
    valid: bool
    hero: BuilderBaseCardDetection | None
    troops: tuple[BuilderBaseCardDetection, ...]
    reason: str


def _unknown(
    phase: BuilderBasePhase,
    reason: str,
) -> BuilderBaseCardsDetection:
    return BuilderBaseCardsDetection(
        phase=phase,
        valid=False,
        hero=None,
        troops=(),
        reason=reason,
    )


def _detect_card(
    frame: np.ndarray,
    slot: tuple[int, int],
) -> BuilderBaseCardDetection:
    x, y = slot
    height, width = frame.shape[:2]

    x1 = max(0, x - CARD_HALF_WIDTH)
    x2 = min(width, x + CARD_HALF_WIDTH)
    y1 = max(0, y + CARD_TOP_OFFSET)
    y2 = min(height, y + CARD_BOTTOM_OFFSET)

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        return BuilderBaseCardDetection(
            slot=slot,
            available=None,
            colored_fraction=None,
            mean_saturation=None,
            mid_mean_saturation=None,
            reason="Card crop is empty or too small.",
        )

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    value = hsv[:, :, 2].astype(np.float32)

    meaningful = value > MEANINGFUL_VALUE_THRESHOLD

    if meaningful.any():
        colored_fraction = float(
            (
                meaningful
                & (saturation >= COLORED_PIXEL_SATURATION_THRESHOLD)
            ).mean()
        )
        mean_saturation = float(saturation[meaningful].mean())
    else:
        colored_fraction = 0.0
        mean_saturation = 0.0

    middle = crop[
        crop.shape[0] // 5 : crop.shape[0] * 4 // 5
    ]

    if middle.size == 0:
        return BuilderBaseCardDetection(
            slot=slot,
            available=None,
            colored_fraction=colored_fraction,
            mean_saturation=mean_saturation,
            mid_mean_saturation=None,
            reason="Middle card region is empty.",
        )

    middle_hsv = cv2.cvtColor(middle, cv2.COLOR_BGR2HSV)
    mid_mean_saturation = float(
        middle_hsv[:, :, 1].astype(np.float32).mean()
    )

    available = (
        (
            colored_fraction >= COLORED_FRACTION_THRESHOLD
            and mean_saturation >= MEAN_SATURATION_THRESHOLD
        )
        or mid_mean_saturation >= MID_SATURATION_THRESHOLD
    )

    return BuilderBaseCardDetection(
        slot=slot,
        available=available,
        colored_fraction=colored_fraction,
        mean_saturation=mean_saturation,
        mid_mean_saturation=mid_mean_saturation,
        reason=(
            "Card appears available."
            if available
            else "Card appears unavailable."
        ),
    )


def detect_builder_base_cards(
    screenshot: object,
    phase: BuilderBasePhase,
) -> BuilderBaseCardsDetection:
    """Detect hero and troop-card availability in one screenshot.

    This function performs image analysis only. It does not determine the
    battle phase, capture screenshots, or interact with a device.
    The caller must supply an already verified phase.
    """
    if not isinstance(phase, BuilderBasePhase):
        return _unknown(
            BuilderBasePhase.UNKNOWN,
            "A verified BuilderBasePhase enum is required.",
        )

    if phase == BuilderBasePhase.UNKNOWN:
        return _unknown(
            phase,
            "Cannot scan cards without a verified battle phase.",
        )

    try:
        frame = load_image(screenshot, cv2.IMREAD_COLOR)

        if frame is None or frame.size == 0:
            return _unknown(phase, "Screenshot could not be loaded.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            return _unknown(
                phase,
                "Screenshot has an unsupported image format.",
            )

        height, width = frame.shape[:2]
        if (width, height) != (SCREEN_WIDTH, SCREEN_HEIGHT):
            return _unknown(
                phase,
                f"Unexpected screenshot dimensions: {width}x{height}; "
                "expected 1600x900.",
            )

        troop_slots = (
            PHASE1_TROOP_SLOTS
            if phase == BuilderBasePhase.PHASE1
            else PHASE2_TROOP_SLOTS
        )

        hero = _detect_card(frame, HERO_SLOT)
        troops = tuple(
            _detect_card(frame, slot)
            for slot in troop_slots
        )

        if hero.available is None or any(
            troop.available is None for troop in troops
        ):
            return BuilderBaseCardsDetection(
                phase=phase,
                valid=False,
                hero=hero,
                troops=troops,
                reason="One or more card regions could not be evaluated.",
            )

        return BuilderBaseCardsDetection(
            phase=phase,
            valid=True,
            hero=hero,
            troops=troops,
            reason=(
                f"Scanned hero and {len(troops)} troop slots "
                f"for {phase.value}."
            ),
        )

    except Exception as exc:
        return _unknown(
            phase,
            f"Card detection error: {type(exc).__name__}: {exc}",
        )
