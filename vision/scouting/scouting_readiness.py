"""Countdown reader used to delay loot OCR until opponent clouds clear."""
from __future__ import annotations

import cv2

from vision.common.digit_ocr import read_int
from vision.common.image_input import load_image

SCREEN_SIZE = (1600, 900)
# The large seconds value in the centered "Battle starts in" banner.
COUNTDOWN_DIGITS_REGION = (750, 43, 822, 90)
MAX_BATTLE_COUNTDOWN_SECONDS = 60
SCOUTING_OCR_COUNTDOWN_SECONDS = 27


def read_battle_countdown_seconds(screenshot: object) -> int | None:
    """Read the centered countdown, returning None when its digits are unclear."""
    image = load_image(screenshot, cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (SCREEN_SIZE[1], SCREEN_SIZE[0]):
        return None

    left, top, right, bottom = COUNTDOWN_DIGITS_REGION
    value = read_int(
        image[top:bottom, left:right],
        thr=180,
        min_score=0.62,
        min_component_height=12,
        recover_wide_glyphs=True,
    )
    if value is None or not 0 <= value <= MAX_BATTLE_COUNTDOWN_SECONDS:
        return None
    return value
