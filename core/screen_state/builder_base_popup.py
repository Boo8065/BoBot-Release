"""Builder Base Star Bonus popup detection and controlled dismissal."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2

from core.device.device_safety import require_device_interaction_enabled
from core.runtime.lifecycle import WorkflowCancelled
from vision.common.image_input import load_image


POPUP_NAME = "BUILDER_BASE_STAR_BONUS"

TITLE_TEMPLATE = (
    Path("assets")
    / "builder_base"
    / "Attack"
    / "star_bonus_bb.png"
)

TITLE_ROI = (500, 110, 1100, 260)
DEFAULT_THRESHOLD = 0.90

OKAY_COORDINATE = (800, 702)
EXPECTED_SCREEN_SIZE = (1600, 900)


@dataclass(frozen=True)
class BuilderBasePopupDetection:
    found: bool
    popup_name: str
    score: float
    location: tuple[int, int] | None
    reason: str
    error: bool = False


@dataclass(frozen=True)
class BuilderBasePopupDismissal:
    recognized: bool
    tap_dispatched: bool
    dismissed: bool
    detection: BuilderBasePopupDetection | None
    verification: BuilderBasePopupDetection | None
    reason: str
    error: bool = False
    verification_frame: Any = None


def detect_builder_base_star_bonus(
    screenshot: Any,
    *,
    project_dir: str | Path,
    template_path: str | Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> BuilderBasePopupDetection:
    """Detect the Builder Base Star Bonus title without device interaction."""

    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be greater than 0 and at most 1")

    def failed(reason: str) -> BuilderBasePopupDetection:
        return BuilderBasePopupDetection(
            found=False,
            popup_name=POPUP_NAME,
            score=0.0,
            location=None,
            reason=reason,
            error=True,
        )

    image = load_image(screenshot, cv2.IMREAD_COLOR)

    if image is None:
        return failed("Screenshot could not be loaded.")

    height, width = image.shape[:2]

    if (width, height) != EXPECTED_SCREEN_SIZE:
        return failed(
            f"Unexpected screenshot size {width}x{height}; "
            "expected 1600x900."
        )

    root = Path(project_dir)
    path = (
        Path(template_path)
        if template_path is not None
        else root / TITLE_TEMPLATE
    )

    template = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if template is None:
        return failed(f"Star Bonus template could not be loaded: {path}")

    left, top, right, bottom = TITLE_ROI
    search_area = image[top:bottom, left:right]

    template_height, template_width = template.shape[:2]

    if (
        template_width > search_area.shape[1]
        or template_height > search_area.shape[0]
    ):
        return failed("Star Bonus template is larger than the search region.")

    result = cv2.matchTemplate(
        search_area,
        template,
        cv2.TM_CCOEFF_NORMED,
    )

    _, score, _, location = cv2.minMaxLoc(result)

    score = float(score)
    full_location = (
        left + location[0],
        top + location[1],
    )

    found = score >= threshold

    return BuilderBasePopupDetection(
        found=found,
        popup_name=POPUP_NAME,
        score=score,
        location=full_location if found else None,
        reason=(
            f"Builder Base Star Bonus detected (score={score:.4f})."
            if found
            else f"Builder Base Star Bonus not detected (score={score:.4f})."
        ),
    )


def _check_cancelled(
    cancel_check: Callable[[], bool] | None,
) -> None:
    if cancel_check is not None and cancel_check():
        raise WorkflowCancelled(
            "Builder Base Star Bonus dismissal cancelled."
        )


def dismiss_builder_base_star_bonus(
    screenshot: Any,
    *,
    project_dir: str | Path,
    capture_screenshot_frame: Callable[[str], Any],
    tap: Callable[[int, int], Any],
    cancel_check: Callable[[], bool] | None = None,
    log: Callable[[str], None] | None = None,
    detector: Callable[..., BuilderBasePopupDetection] | None = None,
) -> BuilderBasePopupDismissal:
    """Dismiss one detected Star Bonus popup and verify using a fresh frame.

    The Okay button uses the confirmed fixed coordinate (800, 702).
    This function never retries the tap or dismisses an unknown screen.
    """

    if not callable(capture_screenshot_frame):
        raise TypeError("capture_screenshot_frame must be callable")

    if not callable(tap):
        raise TypeError("tap must be callable")

    write_log = log or (lambda _message: None)
    detect = detector or detect_builder_base_star_bonus

    _check_cancelled(cancel_check)

    detection = detect(screenshot, project_dir=project_dir)

    if detection.error:
        reason = (
            "Builder Base popup detection failed; "
            f"screen state is uncertain. {detection.reason}"
        )
        write_log(f"[BB][POPUP] {reason}")

        return BuilderBasePopupDismissal(
            recognized=False,
            tap_dispatched=False,
            dismissed=False,
            detection=detection,
            verification=None,
            reason=reason,
            error=True,
        )

    if not detection.found:
        write_log("[BB][POPUP] Star Bonus not detected; no tap dispatched.")

        return BuilderBasePopupDismissal(
            recognized=False,
            tap_dispatched=False,
            dismissed=False,
            detection=detection,
            verification=None,
            reason=detection.reason,
        )

    _check_cancelled(cancel_check)

    require_device_interaction_enabled(
        "Builder Base Star Bonus popup dismissal"
    )

    x, y = OKAY_COORDINATE

    write_log(
        f"[BB][POPUP] Star Bonus confirmed; tapping Okay at ({x}, {y})."
    )

    # Exactly one tap. Interaction errors propagate to the caller.
    tap(x, y)

    _check_cancelled(cancel_check)

    fresh_frame = capture_screenshot_frame(
        "builder_base_star_bonus_verify"
    )

    _check_cancelled(cancel_check)

    verification = detect(
        fresh_frame,
        project_dir=project_dir,
    )

    if verification.error:
        reason = (
            "Star Bonus dismissal could not be verified: "
            f"{verification.reason}"
        )
        write_log(f"[BB][POPUP] {reason}")

        return BuilderBasePopupDismissal(
            recognized=True,
            tap_dispatched=True,
            dismissed=False,
            detection=detection,
            verification=verification,
            reason=reason,
        )

    if verification.found:
        reason = (
            "Okay tap was dispatched, but the Star Bonus popup "
            "remains visible in the fresh verification frame."
        )
        write_log(f"[BB][POPUP] {reason}")

        return BuilderBasePopupDismissal(
            recognized=True,
            tap_dispatched=True,
            dismissed=False,
            detection=detection,
            verification=verification,
            reason=reason,
        )

    reason = (
        "Builder Base Star Bonus popup is no longer detected "
        "in the fresh verification frame."
    )
    write_log(f"[BB][POPUP] {reason}")

    return BuilderBasePopupDismissal(
        recognized=True,
        tap_dispatched=True,
        dismissed=True,
        detection=detection,
        verification=verification,
        reason=reason,
        verification_frame=fresh_frame,
    )
