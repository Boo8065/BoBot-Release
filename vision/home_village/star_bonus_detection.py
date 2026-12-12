from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.common.image_input import load_image
from vision.home_village.attack_flow_detection import detect_button_template


@dataclass(frozen=True)
class StarBonusScreenResult:
    state: str
    template_name: str | None
    score: float
    center: tuple[int, int] | None
    reason: str
    filled_count: int | None = None
    star_states: tuple[str, ...] = ()


TEMPLATE_NAMES = {
    "FIRST_CHEST": "first_chest.png",
    "SECOND_CHEST": "second_chest.png",
    "REWARD_SCREEN": "reward_screen.png",
    "CLAIM_BUTTON": "star_bonus_claim_button.png",
    "CONTINUE_BUTTON": "star_bonus_continue_button.png",
    "FULL": "star_bonus_full.png",
    "EMPTY": "star_bonus_empty.png",
}

SCREEN_PRIORITY = (
    "FIRST_CHEST",
    "SECOND_CHEST",
    "REWARD_SCREEN",
    "CONTINUE_BUTTON",
)

# Original 1600x900 screenshot coordinates.
STAR_CENTERS_X = (39, 74, 110, 146, 182)
STAR_CENTER_Y = 698
STAR_HALF_SIZE = 9

# Minimum bright-pixel counts calibrated against the original
# EMPTY and FULL Star Bonus reference screenshots.
STAR_BRIGHT_THRESHOLDS = (104, 128, 96, 66, 50)

# Readings within this distance of the threshold are ambiguous.
STAR_UNCERTAINTY_MARGINS = (15, 15, 14, 10, 6)

BRIGHT_PIXEL_THRESHOLD = 180
EXPECTED_SCREEN_SIZE = (1600, 900)


def _classify_star_progress(
    screenshot_path: object,
) -> tuple[str, tuple[str, ...], float]:
    """Classify the five individual Star Bonus indicators."""

    image = load_image(screenshot_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        return "UNKNOWN", (), 0.0

    height, width = image.shape

    if (width, height) != EXPECTED_SCREEN_SIZE:
        return "UNKNOWN", (), 0.0

    states = []
    confidence_values = []

    for index, center_x in enumerate(STAR_CENTERS_X):
        x1 = center_x - STAR_HALF_SIZE
        x2 = center_x + STAR_HALF_SIZE
        y1 = STAR_CENTER_Y - STAR_HALF_SIZE
        y2 = STAR_CENTER_Y + STAR_HALF_SIZE

        region = image[y1:y2, x1:x2]

        if region.size == 0:
            return "UNKNOWN", tuple(states), 0.0

        bright_pixels = int(
            cv2.countNonZero(
                cv2.compare(
                    region,
                    BRIGHT_PIXEL_THRESHOLD,
                    cv2.CMP_GE,
                )
            )
        )

        threshold = STAR_BRIGHT_THRESHOLDS[index]
        margin = STAR_UNCERTAINTY_MARGINS[index]
        difference = bright_pixels - threshold

        if difference >= margin:
            states.append("FILLED")
        elif difference <= -margin:
            states.append("UNFILLED")
        else:
            states.append("UNCERTAIN")

        confidence_values.append(
            min(1.0, abs(difference) / max(margin, 1))
        )

    if "UNCERTAIN" in states:
        return "UNKNOWN", tuple(states), 0.0

    if states.count("FILLED") == 5:
        state = "FULL"
    else:
        state = "NOT_FULL"

    return state, tuple(states), min(confidence_values)


def detect_star_bonus_screen(
    screenshot_path: object,
    project_dir: str | Path,
    *,
    home_village_verified: bool = False,
    threshold: float = 0.80,
) -> StarBonusScreenResult:
    """Classify Star Bonus screens and five-star progress.

    Chest and reward screens retain priority. Progress is evaluated
    only after independent Home Village verification.
    """

    project_dir = Path(project_dir)
    if isinstance(screenshot_path, (str, Path)):
        screenshot_file = Path(screenshot_path)
        if not screenshot_file.is_file():
            raise FileNotFoundError(
                f"Star Bonus screenshot missing: {screenshot_file}"
            )
    elif not isinstance(screenshot_path, np.ndarray) or screenshot_path.size == 0:
        raise ValueError("Star Bonus screenshot frame is empty or invalid")
    asset_dir = project_dir / "assets" / "star_bonus"

    matches = {}

    for state in SCREEN_PRIORITY:
        template_path = asset_dir / TEMPLATE_NAMES[state]

        if not template_path.is_file():
            raise FileNotFoundError(
                f"Star Bonus template missing: {template_path}"
            )

        matches[state] = detect_button_template(
            screenshot_path,
            template_path,
            threshold,
        )

    # Chest and reward screens always take precedence.
    for state in SCREEN_PRIORITY:
        match = matches[state]

        if match.found:
            return StarBonusScreenResult(
                state=state,
                template_name=TEMPLATE_NAMES[state],
                score=match.score,
                center=match.center,
                reason=match.reason,
            )

    # Never interpret an unverified screen as permission to attack.
    if not home_village_verified:
        return StarBonusScreenResult(
            state="UNKNOWN",
            template_name=None,
            score=0.0,
            center=None,
            reason=(
                "No chest or reward screen was identified, "
                "and Home Village was not independently verified."
            ),
        )

    progress_state, star_states, confidence = (
        _classify_star_progress(screenshot_path)
    )

    if progress_state == "UNKNOWN":
        return StarBonusScreenResult(
            state="UNKNOWN",
            template_name=None,
            score=0.0,
            center=None,
            reason=(
                "One or more Star Bonus indicators could not "
                "be classified reliably: " + ", ".join(star_states)
            ),
            star_states=star_states,
        )

    filled_count = star_states.count("FILLED")

    return StarBonusScreenResult(
        state=progress_state,
        template_name="five_star_progress",
        score=confidence,
        center=(110, STAR_CENTER_Y),
        reason=(
            f"Home Village verified; {filled_count}/5 stars filled. "
            f"Individual states: {', '.join(star_states)}."
        ),
        filled_count=filled_count,
        star_states=star_states,
    )
