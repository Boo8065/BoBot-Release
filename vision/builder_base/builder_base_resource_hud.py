"""Read-only Builder Base Gold and Elixir HUD reader."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.common.digit_ocr import read_int
from vision.common.image_input import load_image

SCREEN_SIZE = (1600, 900)
RESOURCE_ORDER = ("gold", "elixir")
FULL_THRESHOLD = 0.98
UNKNOWN_THRESHOLD = 0.95
NEAR_FULL_MIN_CONFIDENCE = 0.90

# Coordinates calibrated from Builder Base home screenshots at 1600x900.
# Number regions exclude the resource icon at the right end of each row.
RESOURCE_NUMBER_REGIONS = {
    "gold": (1260, 29, 1534, 68),
    "elixir": (1260, 91, 1534, 131),
}

# Complete bar interiors, including the gray/unfilled portion but excluding
# the border and coin/elixir icon. The colored fill reaches the right edge.
RESOURCE_BAR_REGIONS = {
    "gold": (1248, 29, 1535, 68),
    "elixir": (1248, 91, 1535, 131),
}

RESOURCE_HSV_RANGES = {
    "gold": ((15, 80, 100), (45, 255, 255)),
    "elixir": ((130, 70, 90), (179, 255, 255)),
}


@dataclass(frozen=True)
class BuilderBaseResourceBar:
    resource: str
    fill_ratio: float | None
    status: str
    confidence: float
    fill_start_x: int | None
    region: tuple[int, int, int, int]
    reason: str


@dataclass(frozen=True)
class BuilderBaseResourceReading:
    resource: str
    amount: int | None
    number_region: tuple[int, int, int, int]
    bar: BuilderBaseResourceBar


@dataclass(frozen=True)
class BuilderBaseResourceHUD:
    screenshot_path: str
    resources: dict[str, BuilderBaseResourceReading]

    @property
    def all_readable(self) -> bool:
        return all(
            item.amount is not None and item.bar.fill_ratio is not None
            for item in self.resources.values()
        )


def _longest_true_run(values: np.ndarray) -> tuple[int, int] | None:
    indices = np.flatnonzero(values)
    if not indices.size:
        return None
    groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    best = max(groups, key=len)
    return int(best[0]), int(best[-1]) + 1


def _unfilled_elixir_track_confidence(image: np.ndarray) -> float:
    """Recognize the unfilled track when a tiny fill is hidden by the icon."""
    gray = cv2.cvtColor(image[88:133, 1258:1355], cv2.COLOR_BGR2GRAY).astype(np.int16)
    # The unfilled track has a continuous light upper band bounded by a
    # dark upper border and a darker lower half. Sample left of the numbers.
    highlight = np.median(gray[96 - 88:111 - 88], axis=0)
    lower = np.median(gray[114 - 88:128 - 88], axis=0)
    border = np.min(gray[89 - 88:93 - 88], axis=0)
    track = float(((highlight - lower >= 35) & (highlight - border >= 55)).mean())
    if track < 0.85:
        return 0.0

    icon = cv2.cvtColor(image[96:126, 1546:1570], cv2.COLOR_BGR2HSV)
    lower_hsv, upper_hsv = RESOURCE_HSV_RANGES["elixir"]
    icon_coverage = float((cv2.inRange(icon, lower_hsv, upper_hsv) > 0).mean())
    return min(track, icon_coverage) if icon_coverage >= 0.75 else 0.0


def measure_builder_base_resource_bar(
    image_bgr: np.ndarray,
    resource: str,
    *,
    full_threshold: float = FULL_THRESHOLD,
    unknown_threshold: float = UNKNOWN_THRESHOLD,
) -> BuilderBaseResourceBar:
    """Estimate the fill of one Builder Base resource bar from a frame."""
    if resource not in RESOURCE_BAR_REGIONS:
        raise ValueError(f"Unsupported Builder Base resource: {resource}")
    if not 0 < unknown_threshold <= full_threshold <= 1:
        raise ValueError("Thresholds must satisfy 0 < unknown <= full <= 1")

    region = RESOURCE_BAR_REGIONS[resource]
    x1, y1, x2, y2 = region
    roi = image_bgr[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[1] < 2 or roi.shape[0] < 2:
        return BuilderBaseResourceBar(
            resource, None, "UNKNOWN", 0.0, None, region,
            "HUD region is empty",
        )

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower, upper = RESOURCE_HSV_RANGES[resource]
    mask = cv2.inRange(
        hsv,
        np.asarray(lower, dtype=np.uint8),
        np.asarray(upper, dtype=np.uint8),
    )
    column_coverage = (mask > 0).mean(axis=0)
    smoothed = np.convolve(
        column_coverage, np.ones(5, dtype=np.float32) / 5.0, mode="same"
    )
    colored_columns = smoothed >= 0.28
    run = _longest_true_run(colored_columns)

    if run is None:
        # The smoothing/coverage gate intentionally ignores sparse color noise,
        # but it can also erase a genuine 1-2 px fill at very low storage. The
        # Builder Base bar fills into its right edge, so accept a strongly
        # colored edge column as a low-confidence NOT_FULL measurement.
        edge_columns = np.flatnonzero(column_coverage[-3:] >= 0.85)
        if edge_columns.size:
            end = int(column_coverage.size - 3 + edge_columns[-1] + 1)
            start = end - 1
            while (
                start > 0
                and column_coverage[start - 1] >= 0.85
            ):
                start -= 1
            edge_gap = (column_coverage.size - end) / column_coverage.size
            if edge_gap <= 0.04:
                thin_ratio = (end - start) / column_coverage.size
                thin_confidence = float(column_coverage[start:end].mean())
                thin_confidence *= 1.0 - edge_gap
                if end - start == 1:
                    thin_confidence *= 0.5
                return BuilderBaseResourceBar(
                    resource,
                    round(thin_ratio, 4),
                    "NOT_FULL",
                    round(thin_confidence, 4),
                    x1 + start,
                    region,
                    "Thin resource-colored fill detected at the right edge",
                )

        if resource == "elixir" and image_bgr.shape[:2] == (900, 1600):
            track_confidence = _unfilled_elixir_track_confidence(image_bgr)
            if track_confidence > 0:
                return BuilderBaseResourceBar(
                    resource, 0.0, "NOT_FULL", round(track_confidence, 4), None, region,
                    "Unfilled elixir track and fixed HUD icon verified; any fill is below visible resolution",
                )

        return BuilderBaseResourceBar(
            resource, 0.0, "NOT_FULL", 0.0, None, region,
            "No continuous resource-colored fill was detected",
        )

    start, end = run
    right_edge_gap = (column_coverage.size - end) / column_coverage.size
    if right_edge_gap > 0.04:
        return BuilderBaseResourceBar(
            resource, None, "UNKNOWN", 0.0, x1 + start, region,
            "Colored segment does not reach the expected right-side boundary",
        )

    ratio = max(0.0, min(1.0, (end - start) / column_coverage.size))
    continuity = float(colored_columns[start:end].mean())
    confidence = round(continuity * (1.0 - right_edge_gap), 4)

    if ratio >= full_threshold:
        status, reason = "FULL", "Fill reaches the provisional full threshold"
    elif ratio >= unknown_threshold and confidence < NEAR_FULL_MIN_CONFIDENCE:
        status, reason = (
            "UNKNOWN",
            "Near-full result has insufficient confidence for a fullness decision",
        )
    elif ratio >= unknown_threshold:
        status, reason = (
            "NOT_FULL",
            "Near-full fill is confidently below the full threshold",
        )
    else:
        status, reason = "NOT_FULL", "Measured fill is below the provisional full threshold"

    return BuilderBaseResourceBar(
        resource,
        round(ratio, 4),
        status,
        confidence,
        x1 + start,
        region,
        reason,
    )


def read_builder_base_resource_hud(screenshot: object) -> BuilderBaseResourceHUD:
    """Read Gold and Elixir amounts and bar fill from one 1600x900 image.

    The reader accepts a path, in-memory frame, or encoded image bytes. It does
    not capture screenshots, interact with ADB, or issue taps. Unreadable OCR
    values remain ``None``; bar readings are reported independently.
    """
    image = load_image(screenshot, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(
            f"Builder Base resource HUD screenshot is unreadable: {screenshot}"
        )

    height, width = image.shape[:2]
    if (width, height) != SCREEN_SIZE:
        raise ValueError(
            f"Unexpected screenshot size {width}x{height}; "
            f"expected {SCREEN_SIZE[0]}x{SCREEN_SIZE[1]}"
        )

    readings = {}
    for resource in RESOURCE_ORDER:
        left, top, right, bottom = RESOURCE_NUMBER_REGIONS[resource]
        amount = read_int(
            image[top:bottom, left:right],
            thr=200,
            recover_wide_glyphs=True,
        )
        readings[resource] = BuilderBaseResourceReading(
            resource=resource,
            amount=amount,
            number_region=RESOURCE_NUMBER_REGIONS[resource],
            bar=measure_builder_base_resource_bar(image, resource),
        )

    return BuilderBaseResourceHUD(
        screenshot_path=(
            str(screenshot) if isinstance(screenshot, (str, Path)) else ""
        ),
        resources=readings,
    )
