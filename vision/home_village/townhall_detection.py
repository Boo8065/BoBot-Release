from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2

from vision.common.image_input import load_image

# The uploaded TH17 reference was extracted from a 1600x900 screenshot at
# this exact top-left coordinate. Do not scan the whole ROI or resize: that
# broad search produced false matches on unrelated artwork.
# Backward-compatible bounding ROI for the legacy Build 0006 tests/tools.
# Build 0007 does not scan this entire rectangle; it uses EXPECTED_TOP_LEFT.
PROFILE_ROI = (20, 35, 150, 165)
EXPECTED_TOP_LEFT = (30, 80)
LOCATION_TOLERANCE = 3
EXPECTED_SIZE = (111, 73)  # width, height
MIN_PROFILE_SCORE = 0.985


@dataclass(frozen=True)
class TownHallDetection:
    state: str
    level: int | None
    template: str | None
    score: float
    location: tuple[int, int] | None
    reason: str


def detect_townhall_profile(
    screenshot_path: object,
    template_dir: str | Path | None = None,
    threshold: float = MIN_PROFILE_SCORE,
) -> TownHallDetection:
    """Check a fixed TH profile-icon location; this is not HV proof.

    Only exact-size template matching near the known reference coordinate is
    allowed. A match identifies the profile icon, not the current game screen.
    The caller must cross-check independent screen-state evidence.
    """
    if template_dir is None:
        template_dir = Path(__file__).resolve().parents[2] / "assets" / "townhall"
    template_dir = Path(template_dir)

    screen = load_image(screenshot_path, cv2.IMREAD_COLOR)
    if screen is None:
        raise RuntimeError(f"Unable to read screenshot: {screenshot_path}")
    height, width = screen.shape[:2]
    if (width, height) != (1600, 900):
        return TownHallDetection(
            "UNKNOWN",
            None,
            None,
            0.0,
            None,
            f"Unexpected screenshot size {width}x{height}; expected 1600x900",
        )

    templates = sorted(template_dir.glob("Town_Hall*_Profile.png"))
    if not templates:
        raise FileNotFoundError(
            f"No Town_Hall*_Profile.png templates in {template_dir}"
        )

    ex, ey = EXPECTED_TOP_LEFT
    best_score, best_name, best_level, best_loc = -1.0, None, None, None
    for template_path in templates:
        raw = cv2.imread(str(template_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        if raw.ndim != 3 or raw.shape[2] != 4:
            continue
        th, tw = raw.shape[:2]
        if (tw, th) != EXPECTED_SIZE:
            continue
        template_gray = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
        alpha_mask = cv2.threshold(raw[:, :, 3], 8, 255, cv2.THRESH_BINARY)[1]
        match = re.search(r"Town_Hall(\d+)_Profile", template_path.stem)
        level = int(match.group(1)) if match else None

        # Search only a tiny tolerance around the known icon location.
        x0, y0 = max(0, ex - LOCATION_TOLERANCE), max(0, ey - LOCATION_TOLERANCE)
        x1 = min(width, ex + LOCATION_TOLERANCE + tw)
        y1 = min(height, ey + LOCATION_TOLERANCE + th)
        search = cv2.cvtColor(screen[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if search.shape[0] < th or search.shape[1] < tw:
            continue
        scores = cv2.matchTemplate(
            search,
            template_gray,
            cv2.TM_CCORR_NORMED,
            mask=alpha_mask,
        )
        _, score, _, loc = cv2.minMaxLoc(scores)
        location = (x0 + loc[0], y0 + loc[1])
        if score > best_score:
            best_score, best_name, best_level, best_loc = (
                float(score),
                template_path.name,
                level,
                location,
            )

    if best_name is None or best_loc is None:
        return TownHallDetection(
            "UNKNOWN",
            None,
            None,
            0.0,
            None,
            "No valid transparent profile template could be matched",
        )
    within_tolerance = (abs(best_loc[0] - ex) <= LOCATION_TOLERANCE and
                        abs(best_loc[1] - ey) <= LOCATION_TOLERANCE)
    if best_score >= threshold and within_tolerance:
        return TownHallDetection(
            "TOWN_HALL_PROFILE_CANDIDATE",
            best_level,
            best_name,
            best_score,
            best_loc,
            "Fixed-position profile icon matched; this alone does not "
            "prove Home Village",
        )
    return TownHallDetection(
        "UNKNOWN",
        best_level,
        best_name,
        best_score,
        best_loc,
        f"Profile match failed fixed-position/score gate (threshold {threshold:.3f})",
    )

