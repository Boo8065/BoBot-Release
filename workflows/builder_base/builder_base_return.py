from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2

from vision.common.image_input import load_image
from core.screen_state.builder_base_popup import (
    detect_builder_base_star_bonus,
    dismiss_builder_base_star_bonus,
)
from workflows.builder_base.builder_base_navigation import (
    _cancelled,
    _safe_log,
    _verify_two_frames,
)


BUILDER_RESULT_THRESHOLD = 0.90
DEFAULT_RETURN_HOME_COORDINATE = (800, 760)


@dataclass(frozen=True)
class BuilderBaseResultDetection:
    state: str
    score: float
    location: tuple[int, int] | None
    reason: str


@dataclass(frozen=True)
class BuilderBaseReturnResult:
    completed: bool
    status: str
    stage: str
    return_tapped: bool
    attempts: int
    reason: str


def detect_builder_base_result(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    threshold: float = BUILDER_RESULT_THRESHOLD,
) -> BuilderBaseResultDetection:
    """Detect the Builder Base battle-result screen using BoBot's template."""
    try:
        if project_dir is None:
            project_dir = Path(__file__).resolve().parents[2]
        else:
            project_dir = Path(project_dir)

        screen = load_image(screenshot, cv2.IMREAD_GRAYSCALE)
        if screen is None:
            return BuilderBaseResultDetection(
                "UNKNOWN", 0.0, None, "Screenshot could not be loaded"
            )

        height, width = screen.shape[:2]
        if (width, height) != (1600, 900):
            return BuilderBaseResultDetection(
                "UNKNOWN", 0.0, None,
                f"Unexpected screenshot size {width}x{height}; expected 1600x900",
            )

        template_path = (
            project_dir / "assets" / "builder_base" / "Attack"
            / "builder_result.png"
        )
        template = load_image(template_path, cv2.IMREAD_GRAYSCALE)
        if template is None:
            return BuilderBaseResultDetection(
                "UNKNOWN", 0.0, None,
                f"Missing or unreadable template: {template_path}",
            )

        th, tw = template.shape[:2]
        if th > height or tw > width:
            return BuilderBaseResultDetection(
                "UNKNOWN", 0.0, None, "Result template is larger than screenshot"
            )

        match = cv2.matchTemplate(
            screen, template, cv2.TM_CCOEFF_NORMED
        )
        _, score, _, location = cv2.minMaxLoc(match)
        score = float(score)

        if score >= threshold:
            return BuilderBaseResultDetection(
                "BUILDER_BATTLE_RESULT",
                score,
                (int(location[0]), int(location[1])),
                f"Builder Base result template matched ({score:.4f})",
            )

        return BuilderBaseResultDetection(
            "UNKNOWN",
            score,
            (int(location[0]), int(location[1])),
            f"Result score {score:.4f} below threshold {threshold:.2f}",
        )

    except Exception as exc:
        return BuilderBaseResultDetection(
            "UNKNOWN", 0.0, None, f"Detection error: {exc}"
        )


def return_to_builder_home(
    *,
    capture_frame_fn: Callable[[float], object],
    tap: Callable[[int, int], object],
    detect_result: Callable[[object], object] = detect_builder_base_result,
    detect_builder_base_home: Callable[[object], object],
    cancel_check: Callable[[], bool] | None = None,
    return_coordinate: tuple[int, int] = DEFAULT_RETURN_HOME_COORDINATE,
    stage_timeout_seconds: float = 20.0,
    poll_interval_seconds: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
    logger: object = None,
) -> BuilderBaseReturnResult:
    """
    Return from a verified Builder Base battle result.

    The Return Home control is tapped at most once. An uncertain tap is
    never retried. Destination confirmation requires two fresh frames.
    """
    attempts = 0
    return_tapped = False

    def result(completed, status, stage, reason):
        return BuilderBaseReturnResult(
            completed=completed,
            status=status,
            stage=stage,
            return_tapped=return_tapped,
            attempts=attempts,
            reason=reason,
        )

    if (
        not isinstance(return_coordinate, tuple)
        or len(return_coordinate) != 2
        or any(type(value) is not int for value in return_coordinate)
        or not (0 <= return_coordinate[0] < 1600)
        or not (0 <= return_coordinate[1] < 900)
    ):
        return result(False, "failed", "validation", "Invalid return coordinate")

    if stage_timeout_seconds <= 0 or poll_interval_seconds <= 0:
        return result(False, "failed", "validation", "Timeout values must be positive")

    if _cancelled(cancel_check):
        return result(False, "cancelled", "startup", "Cancellation requested")

    _safe_log(logger, "[BB RETURN] Verifying battle-result screen")

    state, count, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=detect_result,
        expected_state="BUILDER_BATTLE_RESULT",
        timeout_seconds=stage_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    attempts += count

    if state == "cancelled":
        return result(False, "cancelled", "verify_result", reason)
    if state != "verified":
        return result(False, "unknown", "verify_result", reason)

    if _cancelled(cancel_check):
        return result(False, "cancelled", "before_return_tap", "Cancellation requested")

    try:
        tap_result = tap(*return_coordinate)
        if tap_result is False or tap_result is None:
            return result(
                False, "failed", "return_tap",
                "Return Home tap command did not confirm success",
            )
        return_tapped = True
    except Exception as exc:
        return_tapped = True
        return result(
            False, "indeterminate", "return_tap",
            f"Return Home tap outcome is uncertain; no retry: {exc}",
        )

    _safe_log(
        logger,
        f"[BB RETURN] Return Home tapped once at {return_coordinate}; verifying destination",
    )

    popup_dismissal_attempted = False

    def detect_home_after_return(frame):
        """Dismiss the BB Star Bonus once, then classify the destination."""
        nonlocal popup_dismissal_attempted

        popup = detect_builder_base_star_bonus(
            frame,
            project_dir=Path(__file__).resolve().parents[2],
        )
        if popup.error:
            return BuilderBaseResultDetection(
                "UNKNOWN", popup.score, popup.location,
                "Builder Base Star Bonus check failed: " + popup.reason,
            )

        if popup.found:
            if popup_dismissal_attempted:
                return BuilderBaseResultDetection(
                    "UNKNOWN", popup.score, popup.location,
                    "Builder Base Star Bonus remains after its single "
                    "dismissal attempt; tap will not be retried.",
                )

            _safe_log(
                logger,
                "[BB RETURN] Star Bonus popup detected after Return Home; "
                "dismissing before Builder Base home verification",
            )
            # Set this before dispatch: if the tap response is uncertain,
            # later polling must never issue another Okay tap.
            popup_dismissal_attempted = True
            dismissal = dismiss_builder_base_star_bonus(
                frame,
                project_dir=Path(__file__).resolve().parents[2],
                capture_screenshot_frame=lambda _label: capture_frame_fn(
                    stage_timeout_seconds
                ),
                tap=tap,
                cancel_check=cancel_check,
                log=lambda message: _safe_log(logger, message),
            )
            if not dismissal.dismissed:
                return BuilderBaseResultDetection(
                    "UNKNOWN", popup.score, popup.location,
                    "Builder Base Star Bonus was detected but not verified "
                    "dismissed: " + dismissal.reason,
                )

            _safe_log(
                logger,
                "[BB RETURN] Star Bonus dismissed; verifying Builder Base home",
            )
            frame = dismissal.verification_frame

        return detect_builder_base_home(frame)

    state, count, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=detect_home_after_return,
        expected_state="BUILDER_BASE_HOME",
        timeout_seconds=stage_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    attempts += count

    if state == "cancelled":
        return result(False, "indeterminate", "verify_builder_home", reason)
    if state != "verified":
        return result(
            False, "indeterminate", "verify_builder_home",
            f"Return Home was tapped but Builder Base home was not confirmed: {reason}",
        )

    _safe_log(logger, "[BB RETURN] Builder Base home verified")
    return result(
        True,
        "completed",
        "builder_base_home_verified",
        "Builder Base home confirmed by two consecutive fresh screenshots",
    )
