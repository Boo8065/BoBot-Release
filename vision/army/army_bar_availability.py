"""Offline Army Bar availability classification.

Classifies quantity badges without modifying troop identity recognition.
No ADB, emulator, screenshot capture, or deployment integration.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from vision.army.army_quantity_digit_ocr import read_army_quantity_badge
from vision.common.digit_ocr import _match, _segment

ACTIVE = "ACTIVE"
DEPLOYED = "DEPLOYED"
EMPTY = "EMPTY"
UNKNOWN = "UNKNOWN"

GREY_MAX_SATURATION = 30.0
GREY_MIN_BRIGHTNESS = 35.0
GREY_MAX_BRIGHTNESS = 100.0

GREY_ZERO_THRESHOLD = 120
GREY_ZERO_MIN_SCORE = 0.70


@dataclass(frozen=True)
class AvailabilityResult:
    state: str
    count: int | None
    confidence: float
    verified: bool
    reason: str


def _reject(reason):
    return AvailabilityResult(
        UNKNOWN, None, 0.0, False, reason
    )


def _read_grey_zero(badge):
    """Verify a grey badge containing the x-prefix and digit zero."""

    glyphs = _segment(
        badge[:30, :],
        thr=GREY_ZERO_THRESHOLD,
    )

    if len(glyphs) != 2:
        return False, 0.0, f"unexpected_grey_badge_glyph_count:{len(glyphs)}"

    digit, score = _match(glyphs[1])

    try:
        digit = int(digit)
        score = float(score)
    except (TypeError, ValueError):
        return False, 0.0, "invalid_grey_zero_match"

    if digit != 0:
        return False, score, "grey_badge_digit_not_zero"

    if not np.isfinite(score) or score < GREY_ZERO_MIN_SCORE:
        return False, score, "grey_zero_confidence_below_threshold"

    return True, score, "grey_zero_verified"


def classify_army_bar_availability(
    badge_image,
    *,
    slot_is_empty=False,
):
    """Classify a verified quantity badge or an explicitly empty slot.

    slot_is_empty must come from independent slot-level evidence.
    A missing or unreadable badge is never automatically EMPTY.
    """

    if not isinstance(slot_is_empty, bool):
        return _reject("invalid_slot_empty_flag")

    if slot_is_empty:
        return AvailabilityResult(
            EMPTY, None, 1.0, True,
            "empty_slot_confirmed_by_caller",
        )

    if (
        not isinstance(badge_image, np.ndarray)
        or badge_image.dtype != np.uint8
        or badge_image.shape != (42, 58, 3)
    ):
        return _reject("invalid_quantity_badge")

    hsv = cv2.cvtColor(badge_image, cv2.COLOR_BGR2HSV)

    saturation = float(hsv[:, :, 1].mean())
    brightness = float(hsv[:, :, 2].mean())

    if not np.isfinite(saturation) or not np.isfinite(brightness):
        return _reject("invalid_badge_measurements")

    # A pale, low-saturation active badge can still contain a positive count.
    # Read that count before deciding whether a neutral badge is a greyed-out
    # zero; color alone is not sufficient evidence of depletion.
    ocr = read_army_quantity_badge(badge_image)
    if ocr.accepted and isinstance(ocr.count, int) and ocr.count > 0:
        confidence = (
            min(ocr.digit_scores)
            if ocr.digit_scores
            else 0.0
        )
        return AvailabilityResult(
            ACTIVE,
            ocr.count,
            float(confidence),
            True,
            f"positive_quantity_verified:{ocr.reason}",
        )

    # A grey badge must also contain a confidently recognized zero.
    if saturation <= GREY_MAX_SATURATION:
        if not (
            GREY_MIN_BRIGHTNESS
            <= brightness
            <= GREY_MAX_BRIGHTNESS
        ):
            return _reject("grey_badge_brightness_outside_range")

        verified, score, reason = _read_grey_zero(badge_image)

        if not verified:
            return _reject(reason)

        return AvailabilityResult(
            DEPLOYED, 0, score, True,
            "grey_quantity_badge_and_zero_verified",
        )

    return _reject(f"active_quantity_not_verified:{ocr.reason}")
