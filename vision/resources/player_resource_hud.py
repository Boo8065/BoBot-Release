"""Read-only Home Village player resource HUD reader."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from vision.common.image_input import load_image

from vision.common.digit_ocr import read_int
from vision.resources.resource_bar_detection import (
    RESOURCE_BAR_REGIONS,
    SCREEN_SIZE,
    ResourceBarResult,
    measure_resource_bar,
)

PLAYER_RESOURCE_NUMBER_REGIONS = {
    "gold": (1260, 29, 1530, 69),
    "elixir": (1260, 91, 1530, 132),
    "dark_elixir": (1320, 152, 1530, 193),
}
PLAYER_RESOURCE_OCR_THRESHOLDS = {
    "gold": 200,
    "elixir": 220,
    "dark_elixir": 245,
}
RESOURCE_ORDER = ("gold", "elixir", "dark_elixir")


@dataclass(frozen=True)
class PlayerResourceReading:
    resource: str
    amount: int | None
    number_region: tuple[int, int, int, int]
    number_threshold: int
    bar: ResourceBarResult


@dataclass(frozen=True)
class PlayerResourceHUD:
    screenshot_path: str
    resources: dict[str, PlayerResourceReading]


def read_player_resource_hud(screenshot_path: object) -> PlayerResourceHUD:
    """Read amounts and bar fullness from one 1600x900 screenshot.

    Uses read_int's existing default min_score=0.70. Unreadable amounts
    remain None. This function does not capture screenshots or use ADB.
    """
    image = load_image(screenshot_path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(
            f"Player resource HUD screenshot is unreadable: {screenshot_path}"
        )

    height, width = image.shape[:2]
    if (width, height) != SCREEN_SIZE:
        raise ValueError(
            f"Unexpected screenshot size {width}x{height}; "
            f"expected {SCREEN_SIZE[0]}x{SCREEN_SIZE[1]}"
        )

    readings = {}
    for resource in RESOURCE_ORDER:
        left, top, right, bottom = PLAYER_RESOURCE_NUMBER_REGIONS[resource]
        amount = read_int(
            image[top:bottom, left:right],
            thr=PLAYER_RESOURCE_OCR_THRESHOLDS[resource],
        )
        readings[resource] = PlayerResourceReading(
            resource=resource,
            amount=amount,
            number_region=PLAYER_RESOURCE_NUMBER_REGIONS[resource],
            number_threshold=PLAYER_RESOURCE_OCR_THRESHOLDS[resource],
            bar=measure_resource_bar(image, resource),
        )

    if set(RESOURCE_BAR_REGIONS) != set(RESOURCE_ORDER):
        raise RuntimeError("Player HUD resource definitions are inconsistent")
    return PlayerResourceHUD(str(screenshot_path) if isinstance(screenshot_path, (str, Path)) else '', readings)
