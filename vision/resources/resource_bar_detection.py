"""Read-only measurement of the three upper-right Home Village HUD bars.

Coordinates are calibrated to the supplied 1600x900 screenshots. The measured
ratio is the colored portion divided by the complete usable bar interior,
including its currently unfilled left side. This is a visual estimate only;
FULL_THRESHOLD must be validated against confirmed in-game full-bar examples.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.common.image_input import load_image

SCREEN_SIZE = (1600, 900)
FULL_THRESHOLD = 0.98
# Readings below 96% are treated as not full. In the 96%-98% band, Gold
# and Elixir need a visible gap to distinguish partial fill from the border.
UNKNOWN_THRESHOLD = 0.96

# Complete usable bar interiors (left, top, right, bottom), excluding borders
# and the resource orb. The left edge includes the gray/unfilled portion.
RESOURCE_BAR_REGIONS = {
    "gold": (1248, 29, 1535, 68),
    "elixir": (1248, 91, 1535, 131),
    "dark_elixir": (1322, 153, 1535, 192),
}

RESOURCE_HSV_RANGES = {
    "gold": ((15, 80, 100), (45, 255, 255)),
    "elixir": ((135, 70, 90), (179, 255, 255)),
    "dark_elixir": ((110, 45, 25), (160, 255, 190)),
}

# The translucent Gold and Elixir tracks have a bright upper band. Coordinates
# are relative to the bar crop and exclude the rounded corner and amount text.
EMPTY_TRACK_BAND_BOTTOM = {"gold": 21, "elixir": 20}


@dataclass(frozen=True)
class ResourceBarResult:
    resource: str
    fill_ratio: float | None
    status: str
    confidence: float
    fill_start_x: int | None
    region: tuple[int, int, int, int]
    reason: str


@dataclass(frozen=True)
class ResourceBarDetection:
    bars: dict[str, ResourceBarResult]
    screenshot_path: str

    @property
    def all_readable(self) -> bool:
        return all(item.fill_ratio is not None for item in self.bars.values())


def _true_runs(values: np.ndarray) -> list[tuple[int, int]]:
    indices = np.flatnonzero(values)
    if not indices.size:
        return []
    groups = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    return [
        (int(group[0]), int(group[-1]) + 1)
        for group in groups
        if group.size
    ]


def _has_visible_empty_track(
    image_bgr: np.ndarray, resource: str, region: tuple[int, int, int, int]
) -> bool:
    band_bottom = EMPTY_TRACK_BAND_BOTTOM.get(resource)
    if band_bottom is None:
        return False

    left, top, right, bottom = region
    if image_bgr.shape[0] < bottom or image_bgr.shape[1] < right + 32:
        return False

    track = cv2.cvtColor(
        image_bgr[top:bottom, left + 10:left + 145], cv2.COLOR_BGR2GRAY
    ).astype(np.int16)
    band_starts = track[4] - track[3] >= 25
    band_ends = track[band_bottom - 1] - track[band_bottom] >= 25
    if (band_starts & band_ends).mean() < 0.90:
        return False

    # Use the icon beside the bar to corroborate the track on the same frame.
    icon = cv2.cvtColor(
        image_bgr[top + 10:top + 30, right + 12:right + 32], cv2.COLOR_BGR2HSV
    )
    lower, upper = RESOURCE_HSV_RANGES[resource]
    return (cv2.inRange(icon, lower, upper) > 0).mean() >= 0.80


def _has_visible_fill_gap(hsv: np.ndarray, mask: np.ndarray, start: int) -> bool:
    # Inspect the middle of the track, away from its upper and lower borders.
    # The smoothed fill boundary can start two pixels before the raw color edge.
    if start < 3 or start + 5 > mask.shape[1]:
        return False
    gap_color = mask[10:31, start - 3:start] > 0
    fill_color = mask[10:31, start + 2:start + 5] > 0
    gap_value = hsv[10:31, start - 3:start, 2]
    return (
        gap_color.mean() <= 0.45
        and fill_color.mean() >= 0.85
        and (gap_value >= 45).mean() >= 0.85
    )


def measure_resource_bar(
    image_bgr: np.ndarray,
    resource: str,
    *,
    full_threshold: float = FULL_THRESHOLD,
    unknown_threshold: float = UNKNOWN_THRESHOLD,
) -> ResourceBarResult:
    if resource not in RESOURCE_BAR_REGIONS:
        raise ValueError(f"Unsupported resource: {resource}")
    if not 0 < unknown_threshold <= full_threshold <= 1:
        raise ValueError("Thresholds must satisfy 0 < unknown <= full <= 1")

    region = RESOURCE_BAR_REGIONS[resource]
    x1, y1, x2, y2 = region
    roi = image_bgr[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[1] < 2 or roi.shape[0] < 2:
        return ResourceBarResult(
            resource, None, "UNKNOWN", 0.0, None, region, "HUD region is empty"
        )

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower, upper = RESOURCE_HSV_RANGES[resource]
    mask = cv2.inRange(
        hsv, np.asarray(lower, dtype=np.uint8), np.asarray(upper, dtype=np.uint8)
    )
    column_coverage = (mask > 0).mean(axis=0)
    smoothed = np.convolve(
        column_coverage, np.ones(5, dtype=np.float32) / 5.0, mode="same"
    )
    colored_columns = smoothed >= 0.28
    runs = _true_runs(colored_columns)

    if not runs:
        if _has_visible_empty_track(image_bgr, resource, region):
            return ResourceBarResult(
                resource, 0.0, "NOT_FULL", 1.0, None, region,
                "Visible track and resource icon verified; fill is too small to measure",
            )
        return ResourceBarResult(
            resource, 0.0, "NOT_FULL", 0.0, None, region,
            "No continuous resource-colored fill was detected",
        )

    # The HUD bar fills from the right. UI text, highlights, or gradients can
    # create a longer color-matched run elsewhere in the bar region, so choose
    # among right-edge-anchored runs instead of requiring the globally longest
    # run to reach the edge. This prevents a stray left-side match from masking
    # a clearly partial bar at the right edge.
    edge_tolerance = int(np.ceil(column_coverage.size * 0.04))
    edge_runs = [
        run for run in runs
        if column_coverage.size - run[1] <= edge_tolerance
    ]
    if not edge_runs:
        return ResourceBarResult(
            resource, None, "UNKNOWN", 0.0, None, region,
            "Colored segment does not reach the expected right-side boundary",
        )

    start, end = max(edge_runs, key=lambda run: (run[1] - run[0], run[1]))
    right_edge_gap = (column_coverage.size - end) / column_coverage.size

    ratio = max(0.0, min(1.0, (end - start) / column_coverage.size))
    continuity = float(colored_columns[start:end].mean())
    confidence = round(continuity * (1.0 - right_edge_gap), 4)

    if ratio >= full_threshold:
        status, reason = "FULL", "Fill reaches the provisional full threshold"
    elif ratio < unknown_threshold:
        status, reason = "NOT_FULL", "Measured fill is below the provisional full threshold"
    elif (
        resource in EMPTY_TRACK_BAND_BOTTOM
        and end == column_coverage.size
        and _has_visible_fill_gap(hsv, mask, start)
    ):
        status, reason = "NOT_FULL", "Visible gap confirms the near-full bar is not full"
    else:
        status, reason = "UNKNOWN", "Near-full result requires confirmation"

    return ResourceBarResult(
        resource, round(ratio, 4), status, confidence,
        x1 + start, region, reason,
    )


def detect_resource_bars(screenshot_path: object) -> ResourceBarDetection:
    image = load_image(screenshot_path, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(
            f"Resource HUD screenshot is missing or unreadable: {screenshot_path}"
        )
    height, width = image.shape[:2]
    if (width, height) != SCREEN_SIZE:
        raise ValueError(f"Unexpected screenshot size {width}x{height}; expected 1600x900")
    bars = {
        name: measure_resource_bar(image, name)
        for name in RESOURCE_BAR_REGIONS
    }
    return ResourceBarDetection(bars, str(screenshot_path) if isinstance(screenshot_path, (str, Path)) else '')
