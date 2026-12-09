"""
BoBot Vision V2 - Siege Popup Recognition

Purpose:
    Offline detection of the Clash of Clans Change Troops popup.

Input:
    OpenCV BGR screenshot (numpy.ndarray).

Output:
    Structured popup detection result.

This module does not interact with ADB or the game.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

LOWER_CYAN = np.array([75, 100, 100], dtype=np.uint8)
UPPER_CYAN = np.array([105, 255, 255], dtype=np.uint8)

MIN_CARD_WIDTH = 85
MAX_CARD_WIDTH = 140

MIN_CARD_HEIGHT = 110
MAX_CARD_HEIGHT = 170

MIN_CARD_AREA = 5000

MIN_ASPECT_RATIO = 0.60
MAX_ASPECT_RATIO = 0.90

ROW_ALIGNMENT_TOLERANCE = 22
MAX_HORIZONTAL_GAP = 70
MIN_CARDS_PER_GROUP = 2

POPUP_MARGIN_LEFT = 22
POPUP_MARGIN_RIGHT = 22
POPUP_MARGIN_TOP = 58
POPUP_MARGIN_BOTTOM = 22


# ============================================================
# CARD CANDIDATE DETECTION
# ============================================================

def detect_card_candidates(
    image: np.ndarray,
) -> list[dict[str, int]]:
    """
    Detect cyan card candidates using HSV segmentation.
    """

    if image is None:
        raise ValueError("Image cannot be None")

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a numpy.ndarray")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must be a three-channel BGR image")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(
        hsv,
        LOWER_CYAN,
        UPPER_CYAN,
    )

    kernel = np.ones((3, 3), dtype=np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
    )

    _, _, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        8,
    )

    candidates: list[dict[str, int]] = []

    for x, y, w, h, area in stats[1:]:

        ratio = w / h if h else 0.0

        if not (
            MIN_CARD_WIDTH <= w <= MAX_CARD_WIDTH
            and MIN_CARD_HEIGHT <= h <= MAX_CARD_HEIGHT
            and area >= MIN_CARD_AREA
            and MIN_ASPECT_RATIO <= ratio <= MAX_ASPECT_RATIO
        ):
            continue

        candidates.append({
            "x": int(x),
            "y": int(y),
            "w": int(w),
            "h": int(h),
            "area": int(area),
            "center_y": int(y + h / 2),
        })

    return candidates


# ============================================================
# HORIZONTAL CARD GROUPING
# ============================================================

def group_popup_cards(
    candidates: list[dict[str, int]],
) -> list[dict[str, int]]:
    """
    Group horizontally aligned cyan cards.

    Returns the strongest candidate popup row.
    """

    if not candidates:
        return []

    rows: list[list[dict[str, int]]] = []

    for card in sorted(
        candidates,
        key=lambda item: item["center_y"],
    ):

        matching_row = None

        for row in rows:

            average_y = np.mean([
                item["center_y"]
                for item in row
            ])

            if abs(card["center_y"] - average_y) <= ROW_ALIGNMENT_TOLERANCE:
                matching_row = row
                break

        if matching_row is None:
            rows.append([card])
        else:
            matching_row.append(card)

    groups: list[list[dict[str, int]]] = []

    for row in rows:

        row.sort(key=lambda item: item["x"])

        current_group: list[dict[str, int]] = []

        for card in row:

            if current_group:

                gap = card["x"] - (
                    current_group[-1]["x"]
                    + current_group[-1]["w"]
                )

                if not (0 <= gap <= MAX_HORIZONTAL_GAP):

                    if len(current_group) >= MIN_CARDS_PER_GROUP:
                        groups.append(current_group)

                    current_group = []

            current_group.append(card)

        if len(current_group) >= MIN_CARDS_PER_GROUP:
            groups.append(current_group)

    if not groups:
        return []

    def group_score(group):
        spacing = [
            group[i + 1]["x"] - group[i]["x"]
            for i in range(len(group) - 1)
        ]

        irregularity = float(np.std(spacing))

        return (
            len(group),
            -irregularity,
        )

    groups.sort(
        key=group_score,
        reverse=True,
    )

    return groups[0]


# ============================================================
# POPUP BOUNDARY ESTIMATION
# ============================================================

def estimate_popup_bounds(
    cards: list[dict[str, int]],
    image_shape: tuple[int, ...],
) -> tuple[int, int, int, int] | None:
    """
    Estimate popup bounds from the detected card envelope.

    Coordinates use:
        (x1, y1, x2, y2)

    x2 and y2 are exclusive boundaries.
    """

    if not cards:
        return None

    height, width = image_shape[:2]

    left = min(card["x"] for card in cards)
    top = min(card["y"] for card in cards)

    right = max(
        card["x"] + card["w"]
        for card in cards
    )

    bottom = max(
        card["y"] + card["h"]
        for card in cards
    )

    x1 = max(0, left - POPUP_MARGIN_LEFT)
    y1 = max(0, top - POPUP_MARGIN_TOP)

    x2 = min(width, right + POPUP_MARGIN_RIGHT)
    y2 = min(height, bottom + POPUP_MARGIN_BOTTOM)

    return (
        int(x1),
        int(y1),
        int(x2),
        int(y2),
    )


# ============================================================
# MAIN PUBLIC RECOGNITION FUNCTION
# ============================================================

def detect_siege_popup(
    image: np.ndarray,
) -> dict[str, Any]:
    """
    Detect the Change Troops popup and return structured data.

    panel_verified and title_detected remain False because
    independent panel and title recognition are not implemented.
    """

    candidates = detect_card_candidates(image)

    cards = group_popup_cards(candidates)

    popup_bounds = estimate_popup_bounds(
        cards,
        image.shape,
    )

    detected = (
        len(cards) >= MIN_CARDS_PER_GROUP
        and popup_bounds is not None
    )

    card_results = []

    for index, card in enumerate(cards, start=1):

        x1 = card["x"]
        y1 = card["y"]

        x2 = x1 + card["w"]
        y2 = y1 + card["h"]

        card_results.append({
            "index": index,
            "bounds": (
                x1,
                y1,
                x2,
                y2,
            ),
            "width": card["w"],
            "height": card["h"],
            "area": card["area"],
        })

    return {
        "popup_detected": detected,
        "popup_bounds": popup_bounds,
        "card_count": len(card_results),
        "cards": card_results,
        "candidate_count": len(candidates),
        "bounds_method": (
            "card_envelope_estimate"
            if detected
            else None
        ),
        "panel_verified": False,
        "title_detected": False,
    }


# ============================================================
# ANNOTATION HELPER
# ============================================================

def annotate_siege_popup(
    image: np.ndarray,
    result: dict[str, Any],
) -> np.ndarray:
    """
    Return an annotated copy of the screenshot.

    Blue: estimated popup boundary
    Green: detected popup cards
    """

    annotated = image.copy()

    if not result["popup_detected"]:
        return annotated

    x1, y1, x2, y2 = result["popup_bounds"]

    cv2.rectangle(
        annotated,
        (x1, y1),
        (x2, y2),
        (255, 0, 0),
        3,
    )

    for card in result["cards"]:

        cx1, cy1, cx2, cy2 = card["bounds"]

        cv2.rectangle(
            annotated,
            (cx1, cy1),
            (cx2, cy2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            str(card["index"]),
            (cx1, max(15, cy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    return annotated


__all__ = [
    "detect_card_candidates",
    "group_popup_cards",
    "estimate_popup_bounds",
    "detect_siege_popup",
    "annotate_siege_popup",
]
