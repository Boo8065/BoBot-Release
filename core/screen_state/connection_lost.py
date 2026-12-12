"""Fail-closed recognition for the Clash of Clans Connection Lost dialog."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from vision.common.image_input import load_image


@dataclass(frozen=True)
class ConnectionLostDetection:
    """Read-only evidence for the Connection Lost dialog."""

    found: bool
    header_score: float
    button_score: float
    reason: str
    error: bool = False


HEADER_ROI = (280, 290, 920, 455)
BUTTON_ROI = (280, 470, 850, 650)
DEFAULT_HEADER_THRESHOLD = 0.88
DEFAULT_BUTTON_THRESHOLD = 0.88


def _best_match(image, template, region):
    left, top, right, bottom = region
    search = image[top:bottom, left:right]
    height, width = template.shape[:2]
    if height > search.shape[0] or width > search.shape[1]:
        return 0.0
    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    return float(cv2.minMaxLoc(result)[1])


def detect_connection_lost(
    screenshot: Any,
    *,
    project_dir: str | Path,
    header_template_path: str | Path | None = None,
    button_template_path: str | Path | None = None,
    header_threshold: float = DEFAULT_HEADER_THRESHOLD,
    button_threshold: float = DEFAULT_BUTTON_THRESHOLD,
) -> ConnectionLostDetection:
    """Require both the dialog heading and Try Again control to match.

    This detector never interacts with the device. A missing frame/template
    is reported as an error and is not treated as a positive dialog match.
    """
    for name, value in (
        ("header_threshold", header_threshold),
        ("button_threshold", button_threshold),
    ):
        if not 0.0 < value <= 1.0:
            raise ValueError(f"{name} must be greater than 0 and at most 1")

    root = Path(project_dir)
    header_path = Path(header_template_path) if header_template_path else (
        root / "assets" / "recovery" / "connection_lost_header.png"
    )
    button_path = Path(button_template_path) if button_template_path else (
        root / "assets" / "recovery" / "connection_lost_try_again.png"
    )

    def failed(reason: str) -> ConnectionLostDetection:
        return ConnectionLostDetection(False, 0.0, 0.0, reason, error=True)

    image = load_image(screenshot, cv2.IMREAD_COLOR)
    if image is None:
        return failed("Screenshot could not be loaded.")
    height, width = image.shape[:2]
    if (width, height) != (1600, 900):
        return failed(
            f"Unexpected screenshot size {width}x{height}; expected 1600x900."
        )

    header = cv2.imread(str(header_path), cv2.IMREAD_COLOR)
    button = cv2.imread(str(button_path), cv2.IMREAD_COLOR)
    if header is None:
        return failed(f"Connection Lost heading template unavailable: {header_path}")
    if button is None:
        return failed(f"Try Again template unavailable: {button_path}")

    header_score = _best_match(image, header, HEADER_ROI)
    button_score = _best_match(image, button, BUTTON_ROI)
    found = (
        header_score >= header_threshold
        and button_score >= button_threshold
    )
    reason = (
        "Connection Lost heading and Try Again control matched."
        if found
        else "Connection Lost dialog was not positively identified."
    )
    return ConnectionLostDetection(
        found=found,
        header_score=header_score,
        button_score=button_score,
        reason=reason,
    )
