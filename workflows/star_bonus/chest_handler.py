from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.runtime.timing import WaitPolicy, wait_until
from vision.home_village.star_bonus_detection import detect_star_bonus_screen
from workflows.star_bonus.continue_handler import (
    handle_star_bonus_continue,
)

CHEST_TAP_COUNT = 4
CHEST_TAP_INTERVAL_SECONDS = 0.5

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
        raise RuntimeError(f"{description}: screenshot missing or empty: {path}")
    return path


@dataclass(frozen=True)
class ChestHandlerResult:
    success: bool
    chest_type: str
    taps_completed: int
    resulting_state: str
    screenshot_path: str | None
    reason: str
    screenshot_frame: np.ndarray | None = None


def handle_star_bonus_chest(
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
) -> ChestHandlerResult:
    """Open a Star Bonus chest and verify it through the Continue screen."""

    emit = log or (lambda _message: None)
    project_dir = Path(project_dir)

    initial_screenshot = _validate_screenshot(
        screenshot_path,
        "Chest handling refused",
    )

    initial = detect_star_bonus_screen(
        initial_screenshot,
        project_dir,
        home_village_verified=False,
        threshold=threshold,
    )

    if initial.state not in ("FIRST_CHEST", "SECOND_CHEST"):
        raise RuntimeError(
            "Chest handling refused: expected a positively identified chest; "
            f"detected {initial.state}: {initial.reason}"
        )

    if initial.center is None:
        raise RuntimeError(
            f"{initial.state} detected without a usable tap coordinate."
        )

    chest_type = initial.state
    x, y = initial.center

    emit(f"[STAR BONUS] {chest_type} positively identified at ({x}, {y}).")

    taps_completed = 0

    for tap_number in range(1, CHEST_TAP_COUNT + 1):
        tap(x, y)
        taps_completed += 1

        emit(
            f"[STAR BONUS] {chest_type} tap "
            f"{tap_number}/{CHEST_TAP_COUNT} dispatched."
        )

        if tap_number < CHEST_TAP_COUNT:
            sleep(CHEST_TAP_INTERVAL_SECONDS)

    capture_label = f"star_bonus_{chest_type.lower()}_result"

    if capture_screenshot_frame is None and capture_screenshot is None:
        raise RuntimeError(
            "Chest taps were dispatched, but no screenshot capture callback "
            "is configured."
        )

    last_capture = {"screenshot": None}

    def detect_continue_transition(remaining_seconds):
        if capture_screenshot_frame is not None:
            captured = capture_screenshot_frame(
                capture_label,
                timeout_seconds=remaining_seconds,
            )
        else:
            captured = capture_screenshot(capture_label)

        captured = _validate_screenshot(
            captured,
            "Chest transition polling produced an invalid screenshot",
        )

        last_capture["screenshot"] = captured

        detection = detect_star_bonus_screen(
            captured,
            project_dir,
            home_village_verified=False,
            threshold=threshold,
        )

        if detection.state == "CONTINUE_BUTTON":
            return detection

        return None

    emit(
        "[STAR BONUS] Waiting for Continue after chest taps "
        f"(timeout={UI_TRANSITION_TIMEOUT_SECONDS:.1f}s, "
        f"poll={UI_TRANSITION_POLL_INTERVAL_SECONDS:.1f}s)."
    )

    transition = wait_until(
        WaitPolicy(
            name=f"{chest_type} Continue detection",
            timeout_seconds=UI_TRANSITION_TIMEOUT_SECONDS,
            poll_interval_seconds=UI_TRANSITION_POLL_INTERVAL_SECONDS,
            settle_seconds=0,
        ),
        detect_continue_transition,
        cancel_check=cancel_check,
    )

    if not transition.success:
        raise RuntimeError(
            f"{chest_type} was tapped four times, but Continue was not "
            f"detected within {UI_TRANSITION_TIMEOUT_SECONDS:.1f} seconds. "
            f"{transition.reason}"
        )

    chest_result_screenshot = last_capture["screenshot"]

    if chest_result_screenshot is None:
        raise RuntimeError(
            "Continue was detected, but its corresponding screenshot "
            "was not retained."
        )

    emit(
        f"[STAR BONUS] Continue detected after "
        f"{transition.elapsed_seconds:.2f} seconds."
    )

    # Continue is the positive confirmation that the chest opened.
    continue_kwargs = {
        "project_dir": project_dir,
        "screenshot_path": chest_result_screenshot,
        "tap": tap,
        "capture_screenshot": capture_screenshot,
        "verify_home_village": verify_home_village,
        "sleep": sleep,
        "log": emit,
        "threshold": threshold,
        "cancel_check": cancel_check,
    }

    if capture_screenshot_frame is not None:
        continue_kwargs["capture_screenshot_frame"] = capture_screenshot_frame

    continue_result = handle_star_bonus_continue(**continue_kwargs)

    if not continue_result.success:
        raise RuntimeError(
            "Chest opening could not be confirmed through Continue: "
            + continue_result.reason
        )

    resulting_frame = getattr(continue_result, "screenshot_frame", None)
    resulting_path = continue_result.screenshot_path

    if resulting_frame is not None:
        _validate_screenshot(
            resulting_frame,
            "Continue handler returned an invalid resulting RAM frame",
        )
        result_path = None
    elif resulting_path:
        resulting_screenshot = _validate_screenshot(
            resulting_path,
            "Continue handler returned an invalid resulting screenshot",
        )
        result_path = str(resulting_screenshot)
    else:
        raise RuntimeError(
            "Continue handler returned no screenshot of the resulting screen."
        )

    emit(
        f"[STAR BONUS] {chest_type} opened and Continue verified. "
        f"Resulting state: {continue_result.resulting_state}."
    )

    return ChestHandlerResult(
        success=True,
        chest_type=chest_type,
        taps_completed=taps_completed,
        resulting_state=continue_result.resulting_state,
        screenshot_path=result_path,
        screenshot_frame=resulting_frame,
        reason=(
            f"{chest_type} opened with four taps; Continue was positively "
            f"detected and tapped. Resulting state: "
            f"{continue_result.resulting_state}."
        ),
    )
