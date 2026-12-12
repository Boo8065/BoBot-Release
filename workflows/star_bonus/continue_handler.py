from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.runtime.timing import WaitPolicy, wait_until
from vision.home_village.star_bonus_detection import detect_star_bonus_screen

HOME_VILLAGE_VERIFIED = "HOME_VILLAGE_CANDIDATE"
CONTINUE_STATE = "CONTINUE_BUTTON"

EXPECTED_CONTINUE_RESULTS = {
    "FIRST_CHEST",
    "SECOND_CHEST",
    "REWARD_SCREEN",
}

UI_TRANSITION_TIMEOUT_SECONDS = 10.0
UI_TRANSITION_POLL_INTERVAL_SECONDS = 0.5


def _validate_screenshot(source, description: str):
    if isinstance(source, np.ndarray):
        if source.size == 0:
            raise RuntimeError(f"{description}: screenshot frame is empty.")
        if source.dtype != np.uint8:
            raise RuntimeError(f"{description}: screenshot frame must use uint8.")
        if source.ndim not in (2, 3):
            raise RuntimeError(f"{description}: invalid screenshot dimensions.")
        if source.ndim == 3 and source.shape[2] not in (3, 4):
            raise RuntimeError(f"{description}: invalid screenshot channels.")
        return source

    path = Path(source)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(
            f"{description}: screenshot missing or empty: {path}"
        )
    return path


@dataclass(frozen=True)
class ContinueHandlerResult:
    success: bool
    resulting_state: str
    screenshot_path: str | None
    reason: str
    screenshot_frame: np.ndarray | None = None


def handle_star_bonus_continue(
    *,
    project_dir: str | Path,
    screenshot_path: str | Path | np.ndarray,
    tap: Callable[[int, int], Any],
    capture_screenshot: Callable[[str], str | Path] | None = None,
    verify_home_village: Callable[[], Any],
    sleep: Callable[[float], None],
    capture_screenshot_frame: Callable[[str], np.ndarray] | None = None,
    log: Callable[[str], None] | None = None,
    threshold: float = 0.80,
    cancel_check: Callable[[], bool] | None = None,
) -> ContinueHandlerResult:
    """Verify and tap Continue after a Star Bonus chest."""

    emit = log or (lambda _message: None)
    project_dir = Path(project_dir)

    initial_screenshot = _validate_screenshot(
        screenshot_path,
        "Continue handling refused",
    )

    initial = detect_star_bonus_screen(
        initial_screenshot,
        project_dir,
        home_village_verified=False,
        threshold=threshold,
    )

    if initial.state != CONTINUE_STATE:
        raise RuntimeError(
            "Continue handling refused: Continue button was not positively "
            f"identified; detected {initial.state}: {initial.reason}"
        )

    if initial.center is None:
        raise RuntimeError(
            "Continue button was detected without a usable tap coordinate."
        )

    x, y = initial.center
    emit(f"[STAR BONUS] Continue button positively identified at ({x}, {y}).")

    tap(x, y)
    emit("[STAR BONUS] Continue tap dispatched.")

    capture_label = "star_bonus_after_continue"

    if capture_screenshot_frame is None and capture_screenshot is None:
        raise RuntimeError(
            "Continue was tapped, but no screenshot capture callback is configured."
        )

    last_capture = {"screenshot": None}

    def detect_next_transition(remaining_seconds):
        if capture_screenshot_frame is not None:
            captured = capture_screenshot_frame(
                capture_label,
                timeout_seconds=remaining_seconds,
            )
        else:
            captured = capture_screenshot(capture_label)

        captured = _validate_screenshot(
            captured,
            "Continue transition polling produced an invalid screenshot",
        )

        last_capture["screenshot"] = captured

        detection = detect_star_bonus_screen(
            captured,
            project_dir,
            home_village_verified=False,
            threshold=threshold,
        )

        if detection.state in EXPECTED_CONTINUE_RESULTS:
            return detection

        return None

    emit(
        "[STAR BONUS] Waiting for the next screen after Continue "
        f"(timeout={UI_TRANSITION_TIMEOUT_SECONDS:.1f}s, "
        f"poll={UI_TRANSITION_POLL_INTERVAL_SECONDS:.1f}s)."
    )

    transition = wait_until(
        WaitPolicy(
            name="Star Bonus Continue transition",
            timeout_seconds=UI_TRANSITION_TIMEOUT_SECONDS,
            poll_interval_seconds=UI_TRANSITION_POLL_INTERVAL_SECONDS,
            settle_seconds=0,
        ),
        detect_next_transition,
        cancel_check=cancel_check,
    )

    result_screenshot = last_capture["screenshot"]

    if result_screenshot is None:
        raise RuntimeError(
            "Continue was tapped, but no resulting screenshot was captured."
        )

    if capture_screenshot_frame is not None:
        result_frame = result_screenshot
        result_path = None
    else:
        result_frame = None
        result_path = str(result_screenshot)

    if transition.success:
        resulting_state = transition.value.state

        emit(
            "[STAR BONUS] Continue transition verified: "
            f"{resulting_state} after {transition.elapsed_seconds:.2f} seconds."
        )

        return ContinueHandlerResult(
            success=True,
            resulting_state=resulting_state,
            screenshot_path=result_path,
            screenshot_frame=result_frame,
            reason=(
                "Continue was positively identified and tapped; "
                f"resulting screen is {resulting_state}."
            ),
        )

    emit(
        "[STAR BONUS] No expected Star Bonus overlay detected within "
        f"{UI_TRANSITION_TIMEOUT_SECONDS:.1f} seconds. "
        "Checking Home Village independently."
    )

    verification = verify_home_village()
    verification_state = getattr(verification, "state", "UNKNOWN")
    verification_reason = getattr(
        verification,
        "reason",
        "No Home Village verification reason supplied.",
    )

    if verification_state != HOME_VILLAGE_VERIFIED:
        raise RuntimeError(
            "Continue was tapped, but the resulting screen was not recognized "
            "and Home Village could not be verified: "
            + str(verification_reason)
        )

    emit("[STAR BONUS] Continue transition completed; Home Village verified.")

    return ContinueHandlerResult(
        success=True,
        resulting_state=HOME_VILLAGE_VERIFIED,
        screenshot_path=result_path,
        screenshot_frame=result_frame,
        reason="Continue was tapped and Home Village independently verified.",
    )
