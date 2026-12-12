"""Read enemy-village loot using fixed regions and automatic 2x detection.

Coordinates and digit assets are from FunReason Build 0179 and assume a
1600x900 screenshot. Unknown values remain None; they are never converted to 0.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.common.digit_ocr import read_int
from vision.common.image_input import load_image

logger = logging.getLogger(__name__)

SCREEN_SIZE = (1600, 900)
LOOT_REGIONS = {
    "gold": (55, 117, 251, 143),
    "elixir": (60, 167, 261, 208),
    "dark_elixir": (73, 214, 183, 248),
}

# Automatic 2x classification thresholds, measured as a percentage of pixels
# matching the bright-yellow RGB signature in each original loot region.
_TWO_X_YELLOW_THRESHOLDS = {
    "gold": 8.0,
    "elixir": 6.0,
    "dark_elixir": 8.0,
}
_TWO_X_MIN_REGIONS = 2

# Build 22 validated 2x OCR regions. Elixir is 16 px narrower on the right.
_TWO_X_LOOT_REGIONS = {
    "gold": (55, 117, 251, 143),
    "elixir": (60, 167, 245, 208),
    "dark_elixir": (73, 214, 183, 248),
}


def _read_gold(roi: np.ndarray) -> int | None:
    """Read normal-mode Gold using the existing cream-color preprocessing."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    selected = (
        (hsv[:, :, 0] >= 15)
        & (hsv[:, :, 0] <= 40)
        & (hsv[:, :, 1] >= 20)
        & (hsv[:, :, 1] <= 80)
        & (hsv[:, :, 2] >= 220)
    )

    mask = selected.astype(np.uint8) * 255
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    return read_int(
        mask_bgr,
        thr=0,
        min_score=0.70,
        recover_wide_glyphs=True,
    )


def _yellow_percentage(roi: np.ndarray) -> float:
    """Measure the bright-yellow signature used by the validated detector."""
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.int16)
    r, g, b = cv2.split(rgb)

    selected = (
        (r >= 225)
        & (g >= 225)
        & (b >= 55)
        & (b <= 150)
        & (np.abs(r - g) <= 35)
    )
    return 100.0 * float(selected.mean())


def _classify_2x(image: np.ndarray) -> bool | None:
    """Return True for 2x, False for normal, or None when classification is uncertain.

    The measured datasets had 3/3 regions above threshold for 2x and 0/3
    for normal. A one-region result is deliberately treated as uncertain.
    """
    if image.ndim != 3 or image.shape[:2] != (SCREEN_SIZE[1], SCREEN_SIZE[0]):
        raise ValueError("2x classification requires a 1600x900 color image")

    regions_over_threshold = 0
    for resource, (x1, y1, x2, y2) in LOOT_REGIONS.items():
        roi = image[y1:y2, x1:x2]
        if roi.size == 0:
            raise ValueError(f"Empty loot region for 2x classification: {resource}")
        if _yellow_percentage(roi) >= _TWO_X_YELLOW_THRESHOLDS[resource]:
            regions_over_threshold += 1

    if regions_over_threshold >= _TWO_X_MIN_REGIONS:
        return True
    if regions_over_threshold == 0:
        return False
    return None


def _read_normal_loot(image: np.ndarray) -> dict[str, int | None]:
    """Existing normal-loot OCR path; keep its preprocessing unchanged."""
    values: dict[str, int | None] = {}
    thresholds = {"gold": 150, "elixir": 220, "dark_elixir": 170}

    for resource, (x1, y1, x2, y2) in LOOT_REGIONS.items():
        roi = image[y1:y2, x1:x2]

        if resource == "gold":
            value = _read_gold(roi)
        else:
            value = read_int(
                roi,
                thr=thresholds[resource],
                min_margin=0.010 if resource == "elixir" else None,
                min_component_height=8 if resource == "elixir" else None,
                recover_wide_glyphs=True,
            )

        values[resource] = value

    return values


def _gold_2x_mask(roi: np.ndarray) -> np.ndarray:
    """Build 21 adaptive RGB Q85 mask and remove connected components <3 px."""
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.int16)
    r, g, b = cv2.split(rgb)
    r_cut = np.percentile(r, 85)
    g_cut = np.percentile(g, 85)
    b_cut = np.percentile(b, 35)

    keep = (
        (r >= r_cut)
        & (g >= g_cut)
        & (b >= b_cut)
        & ((r - b) >= 15)
        & ((g - b) >= 5)
    )
    base = keep.astype(np.uint8) * 255

    count, labels, stats, _ = cv2.connectedComponentsWithStats(base, 8)
    cleaned = np.zeros_like(base)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= 3:
            cleaned[labels == label] = 255
    return cleaned


def _bright_yellow_2x_mask(roi: np.ndarray) -> np.ndarray:
    """Build 16 bright RGB/yellow mask shared by 2x elixir and dark elixir."""
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.int16)
    r, g, b = cv2.split(rgb)
    selected = (
        (r >= 225)
        & (g >= 225)
        & (b >= 55)
        & (b <= 150)
        & (np.abs(r - g) <= 35)
    )
    return selected.astype(np.uint8) * 255


def _recognize_2x_mask(mask: np.ndarray) -> int | None:
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    return read_int(
        mask_bgr,
        thr=0,
        min_score=0.70,
        recover_wide_glyphs=True,
    )


def _read_2x_loot(image: np.ndarray) -> dict[str, int | None]:
    """Read 2x loot using the Build 22 preprocessing validated on 14 images."""
    values: dict[str, int | None] = {}

    for resource, (x1, y1, x2, y2) in _TWO_X_LOOT_REGIONS.items():
        roi = image[y1:y2, x1:x2]
        if resource == "gold":
            mask = _gold_2x_mask(roi)
        else:
            mask = _bright_yellow_2x_mask(roi)
        values[resource] = _recognize_2x_mask(mask)

    return values


@dataclass(frozen=True)
class EnemyLoot:
    gold: int | None
    elixir: int | None
    dark_elixir: int | None
    screenshot_path: str

    @property
    def readable(self) -> bool:
        return all(
            value is not None
            for value in (self.gold, self.elixir, self.dark_elixir)
        )

    def meets(self, *, gold_min: int, elixir_min: int, dark_elixir_min: int) -> bool:
        if not self.readable:
            return False
        return (
            self.gold >= gold_min
            and self.elixir >= elixir_min
            and self.dark_elixir >= dark_elixir_min
        )


def read_enemy_loot(screenshot_source: str | Path | np.ndarray) -> EnemyLoot:
    """Automatically classify and read normal or 2x enemy-village loot."""
    is_frame = isinstance(screenshot_source, np.ndarray)

    if is_frame:
        image = load_image(screenshot_source, cv2.IMREAD_COLOR)
        screenshot_path = ""
    else:
        screenshot_path = str(Path(screenshot_source))
        image = load_image(screenshot_source, cv2.IMREAD_COLOR)

        if image is None:
            raise RuntimeError(
                f"Enemy-loot screenshot is missing or unreadable: {screenshot_path}"
            )

    if image is None:
        raise RuntimeError("Enemy-loot screenshot frame is unreadable")

    height, width = image.shape[:2]
    if (width, height) != SCREEN_SIZE:
        raise ValueError(
            f"Unexpected screenshot size {width}x{height}; expected 1600x900"
        )

    classification = _classify_2x(image)
    if classification is True:
        logger.info("[LOOT MODE] 2x loot (Battle Bake Active)")
    elif classification is False:
        logger.info("[LOOT MODE] Normal loot detected.")

    if classification is None:
        # Return unreadable values so scouting safely skips this village.
        values = {"gold": None, "elixir": None, "dark_elixir": None}
    elif classification:
        values = _read_2x_loot(image)
    else:
        values = _read_normal_loot(image)

    return EnemyLoot(
        gold=values["gold"],
        elixir=values["elixir"],
        dark_elixir=values["dark_elixir"],
        screenshot_path=screenshot_path,
    )
