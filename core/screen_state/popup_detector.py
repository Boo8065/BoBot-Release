"""Recognize Home Village popups from screenshot evidence."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from pathlib import Path
from typing import Any

import cv2

from vision.image_input import load_image


@dataclass(frozen=True)
class PopupDetectionResult:
    """Evidence from a read-only popup recognition attempt."""

    found: bool
    popup_name: str
    header_found: bool
    button_found: bool
    header_score: float
    button_score: float
    header_location: tuple[int, int] | None
    button_center: tuple[int, int] | None
    reason: str
    error: bool = False


# Search only the expected regions of the confirmed popup.
HEADER_ROI = (400, 0, 1200, 250)
BUTTON_ROI = (450, 550, 1150, 880)

DEFAULT_HEADER_THRESHOLD = 0.90
DEFAULT_BUTTON_THRESHOLD = 0.90

POPUP_NAME = "WELCOME_BACK_CHIEF"
RAID_RESULTS_POPUP = "RAID_WEEKEND_RESULTS"
RED_X_DIALOG = "RED_X_DIALOG"
RAID_RESULTS_HEADER_ROI = (500, 12, 1100, 95)
RAID_RESULTS_CLOSE_ROI = (1315, 9, 1408, 95)
RED_X_ROI = (900, 0, 1600, 220)
RAID_RESULTS_HEADER_TEMPLATE = Path("pop_up_templates/raid_weekend_results.png")
RAID_RESULTS_CLOSE_TEMPLATE = Path("pop_up_buttons/raid_weekend_close.png")
OTHER_RED_X_TEMPLATE = Path("attack_button/ranked_results_close.png")


def _has_dialog_frame(image, center):
    x, y = center
    right = min(image.shape[1], x + 110)
    bottom = min(image.shape[0], y + 370)
    edges = cv2.Canny(cv2.cvtColor(image[:bottom, :right], cv2.COLOR_BGR2GRAY), 35, 100)
    lines = cv2.HoughLinesP(edges, 1, pi / 180, 85, minLineLength=210, maxLineGap=20)
    if lines is None:
        return False
    top_edges = []
    right_edges = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if abs(y1 - y2) <= 3 and y - 110 <= y1 <= y - 18 and abs(x1 - x2) >= 400:
            top_edges.append((max(x1, x2), y1))
        if abs(x1 - x2) <= 3 and x + 17 <= x1 < right and abs(y1 - y2) >= 220:
            right_edges.append((x1, min(y1, y2)))
    return any(
        0 <= edge_x - top_right <= 65 and abs(edge_top - top_y) <= 48
        for top_right, top_y in top_edges for edge_x, edge_top in right_edges
    )


def detect_red_x_popup(screenshot, *, project_dir):
    """Find Raid Results or a framed dialog over the Home Village HUD."""
    from vision.townhall_detection import detect_townhall_profile

    image = load_image(screenshot, cv2.IMREAD_COLOR)
    empty = PopupDetectionResult(False, RED_X_DIALOG, False, False, 0.0, 0.0, None, None,
                                 "No verified red-X dialog.")
    if image is None or image.shape[:2] != (900, 1600):
        return empty
    root = Path(project_dir) / "assets"
    header = cv2.imread(str(root / RAID_RESULTS_HEADER_TEMPLATE))
    close = cv2.imread(str(root / RAID_RESULTS_CLOSE_TEMPLATE))
    if header is None or close is None:
        return empty
    header_score, header_location = _match_in_region(image, header, RAID_RESULTS_HEADER_ROI)
    known = header_score >= DEFAULT_HEADER_THRESHOLD
    score, location = _match_in_region(image, close, RAID_RESULTS_CLOSE_ROI if known else RED_X_ROI)
    if not known and score < DEFAULT_BUTTON_THRESHOLD:
        other = cv2.imread(str(root / OTHER_RED_X_TEMPLATE))
        if other is not None:
            close = other
            score, location = _match_in_region(image, close, RED_X_ROI)
    popup = RAID_RESULTS_POPUP if known else RED_X_DIALOG
    if location is None or score < DEFAULT_BUTTON_THRESHOLD:
        if known:
            return PopupDetectionResult(False, popup, True, False, header_score, score, header_location, None,
                                        "Raid Weekend Results matched without a verified red X.", error=True)
        return empty
    center = location[0] + close.shape[1] // 2, location[1] + close.shape[0] // 2
    if not known and (
        not _has_dialog_frame(image, center)
        or detect_townhall_profile(image).state != "TOWN_HALL_PROFILE_CANDIDATE"
    ):
        return empty
    return PopupDetectionResult(True, popup, known, True, header_score, score,
                                header_location if known else None, center,
                                f"{popup} confirmed with its red X.")


def _validate_threshold(value: float, name: str) -> None:
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be greater than 0 and at most 1")


def _match_in_region(
    image,
    template,
    region: tuple[int, int, int, int],
) -> tuple[float, tuple[int, int] | None]:
    """Return the best normalized match and its full-image location."""

    left, top, right, bottom = region
    search_area = image[top:bottom, left:right]

    template_height, template_width = template.shape[:2]
    area_height, area_width = search_area.shape[:2]

    if template_width > area_width or template_height > area_height:
        return 0.0, None

    result = cv2.matchTemplate(
        search_area,
        template,
        cv2.TM_CCOEFF_NORMED,
    )
    _, score, _, location = cv2.minMaxLoc(result)

    return (
        float(score),
        (left + location[0], top + location[1]),
    )


def detect_welcome_back_popup(
    screenshot: Any,
    *,
    project_dir: str | Path,
    header_template_path: str | Path | None = None,
    button_template_path: str | Path | None = None,
    header_threshold: float = DEFAULT_HEADER_THRESHOLD,
    button_threshold: float = DEFAULT_BUTTON_THRESHOLD,
) -> PopupDetectionResult:
    """Recognize Welcome Back Chief using both header and Okay templates.

    Accepts a NumPy frame, encoded image bytes, or screenshot path.
    This function performs no device interaction and never taps.
    """

    _validate_threshold(header_threshold, "header_threshold")
    _validate_threshold(button_threshold, "button_threshold")

    root = Path(project_dir)

    header_path = (
        Path(header_template_path)
        if header_template_path is not None
        else root / "assets" / "pop_up_templates" / "welcome_back_header.png"
    )
    button_path = (
        Path(button_template_path)
        if button_template_path is not None
        else root / "assets" / "pop_up_buttons" / "welcome_back_button1.png"
    )

    def failed(reason: str) -> PopupDetectionResult:
        return PopupDetectionResult(
            found=False,
            popup_name=POPUP_NAME,
            header_found=False,
            button_found=False,
            header_score=0.0,
            button_score=0.0,
            header_location=None,
            button_center=None,
            reason=reason,
            error=True,
        )

    image = load_image(screenshot, cv2.IMREAD_COLOR)
    if image is None:
        return failed("Screenshot could not be loaded.")

    height, width = image.shape[:2]
    if (width, height) != (1600, 900):
        return failed(
            f"Unexpected screenshot size {width}x{height}; expected 1600x900."
        )

    header_template = cv2.imread(str(header_path), cv2.IMREAD_COLOR)
    if header_template is None:
        return failed(f"Header template could not be loaded: {header_path}")

    button_template = cv2.imread(str(button_path), cv2.IMREAD_COLOR)
    if button_template is None:
        return failed(f"Button template could not be loaded: {button_path}")

    header_score, header_location = _match_in_region(
        image,
        header_template,
        HEADER_ROI,
    )
    button_score, button_location = _match_in_region(
        image,
        button_template,
        BUTTON_ROI,
    )

    header_found = (
        header_location is not None
        and header_score >= header_threshold
    )
    button_found = (
        button_location is not None
        and button_score >= button_threshold
    )

    button_center = None
    if button_found:
        button_height, button_width = button_template.shape[:2]
        button_center = (
            button_location[0] + button_width // 2,
            button_location[1] + button_height // 2,
        )

    error = False

    if header_found and button_found:
        reason = (
            "Welcome Back Chief header and Okay button both matched."
        )
        found = True
    elif header_found:
        reason = (
            "Uncertain screen: header matched, but the Okay button "
            "was not positively identified."
        )
        found = False
        error = True
    elif button_found:
        reason = (
            "Uncertain screen: Okay button matched, but the "
            "Welcome Back Chief header was not positively identified."
        )
        found = False
        error = True
    else:
        reason = "Welcome Back Chief popup was not positively identified."
        found = False

    return PopupDetectionResult(
        found=found,
        popup_name=POPUP_NAME,
        header_found=header_found,
        button_found=button_found,
        header_score=header_score,
        button_score=button_score,
        header_location=header_location if header_found else None,
        button_center=button_center,
        reason=reason,
        error=error,
    )
