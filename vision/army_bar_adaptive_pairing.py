"""Experimental army-bar boundary-pair scoring.

This module evaluates pairs of independently detected vertical-edge
candidates. It does not impose a fixed card width or slot count.

Diagnostic only: it does not authorize card acceptance, troop recognition,
quantity reading, or deployment.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BoundaryPairScore:
    left_x: int
    right_x: int
    width: int
    left_support: float
    right_support: float
    top_support: float
    bottom_support: float
    score: float


@dataclass(frozen=True)
class PairingResult:
    accepted: bool
    pairs: tuple[BoundaryPairScore, ...]
    reason: str


def _vertical_support(edges, x, y_start, y_end, radius=2):
    x1 = max(0, x - radius)
    x2 = min(edges.shape[1], x + radius + 1)
    if x2 <= x1:
        return 0.0

    region = edges[y_start:y_end, x1:x2]
    if region.size == 0:
        return 0.0

    return float(np.mean(np.any(region > 0, axis=1)))


def _horizontal_support(gray, x1, x2, y_start, y_end):
    """Measure horizontal-oriented Sobel evidence across the full span."""
    region = gray[y_start:y_end, x1:x2]
    if region.size == 0:
        return 0.0

    grad_x = cv2.Sobel(
        region, cv2.CV_32F, 1, 0, ksize=3
    )
    grad_y = cv2.Sobel(
        region, cv2.CV_32F, 0, 1, ksize=3
    )

    abs_x = np.abs(grad_x)
    abs_y = np.abs(grad_y)

    # Keep pixels whose gradient is predominantly horizontal-edge evidence.
    horizontal_edges = (
        (abs_y >= abs_x * 1.25) &
        (abs_y >= 35.0)
    )

    supported = np.any(horizontal_edges, axis=0)
    if supported.size == 0:
        return 0.0

    coverage = float(np.mean(supported))

    longest = 0
    current = 0
    for value in supported:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    continuity = float(longest / supported.size)

    return 0.65 * coverage + 0.35 * continuity


def evaluate_boundary_pairs(
    screenshot,
    candidate_xs,
    *,
    y_bounds=(745, 892),
    side_radius=2,
    corner_band=22,
):
    """Score every candidate pair using its four frame sides.

    Candidate positions must come from an independent edge scan.
    No fixed card width, spacing, or card count is assumed.

    Returns ranked diagnostic hypotheses, not confirmed card rectangles.
    """
    def reject(reason):
        return PairingResult(False, (), reason)

    if not isinstance(screenshot, np.ndarray) or screenshot.size == 0:
        return reject("invalid or empty screenshot")

    if screenshot.ndim != 3 or screenshot.shape[2] != 3:
        return reject("expected a BGR color screenshot")

    height, width = screenshot.shape[:2]
    y1, y2 = y_bounds

    if not (0 <= y1 < y2 <= height):
        return reject("invalid vertical bounds")

    if not isinstance(candidate_xs, (list, tuple, np.ndarray)):
        return reject("candidate_xs must be a sequence")

    try:
        xs = sorted(set(int(x) for x in candidate_xs))
    except (TypeError, ValueError):
        return reject("candidate positions must be integers")

    if len(xs) < 2:
        return reject("at least two candidate boundaries are required")

    if any(x < 0 or x >= width for x in xs):
        return reject("candidate position outside screenshot")

    gray = cv2.cvtColor(screenshot, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 110)

    roi_height = y2 - y1
    band = min(corner_band, max(1, roi_height // 3))
    middle_start = y1 + band
    middle_end = y2 - band

    results = []

    for i, left in enumerate(xs[:-1]):
        for right in xs[i + 1:]:
            if right <= left + 2:
                continue

            left_score = _vertical_support(
                edges, left, middle_start, middle_end, side_radius
            )
            right_score = _vertical_support(
                edges, right, middle_start, middle_end, side_radius
            )

            top_score = _horizontal_support(
                edges, left, right + 1, y1, y1 + band
            )
            bottom_score = _horizontal_support(
                edges, left, right + 1, y2 - band, y2
            )

            # Geometric mean penalizes a weak side or missing frame edge.
            values = np.array(
                [left_score, right_score, top_score, bottom_score],
                dtype=np.float64,
            )
            score = float(np.prod(np.maximum(values, 1e-6)) ** 0.25)

            results.append(
                BoundaryPairScore(
                    left_x=left,
                    right_x=right,
                    width=right - left,
                    left_support=left_score,
                    right_support=right_score,
                    top_support=top_score,
                    bottom_support=bottom_score,
                    score=score,
                )
            )

    results.sort(key=lambda item: item.score, reverse=True)

    if not results:
        return reject("no candidate pairs could be evaluated")

    return PairingResult(
        True,
        tuple(results),
        f"scored {len(results)} candidate boundary pairs",
    )


