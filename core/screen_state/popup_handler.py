"""Controlled dismissal of the confirmed Welcome Back Chief popup."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from core.device.device_safety import require_device_interaction_enabled
from core.runtime.lifecycle import WorkflowCancelled
from core.screen_state.popup_detector import (
    POPUP_NAME,
    PopupDetectionResult,
    detect_red_x_popup,
    detect_welcome_back_popup,
)


@dataclass(frozen=True)
class PopupDismissalResult:
    """Outcome of one controlled popup dismissal attempt."""

    recognized: bool
    tap_dispatched: bool
    dismissed: bool
    detection: PopupDetectionResult | None
    verification: PopupDetectionResult | None
    reason: str
    error: bool = False
    verification_frame: Any = None
def _check_cancelled(
    cancel_check: Callable[[], bool] | None,
) -> None:
    if cancel_check is not None and cancel_check():
        raise WorkflowCancelled(
            "Popup dismissal cancelled; no further action dispatched."
        )


def dismiss_welcome_back_popup(
    screenshot: Any,
    *,
    project_dir: str | Path,
    capture_screenshot_frame: Callable[[str], Any],
    tap: Callable[[int, int], Any],
    cancel_check: Callable[[], bool] | None = None,
    log: Callable[[str], None] | None = None,
    detector: Callable[..., PopupDetectionResult] | None = None,
) -> PopupDismissalResult:
    """Dismiss one positively identified popup and verify using a fresh frame.

    The caller supplies the current screenshot, capture function and tap
    function. This handler never retries a tap and never dismisses unknown
    screens.
    """

    if not callable(capture_screenshot_frame):
        raise TypeError("capture_screenshot_frame must be callable")
    if not callable(tap):
        raise TypeError("tap must be callable")

    write_log = log or (lambda _message: None)
    detect = detector or detect_welcome_back_popup

    _check_cancelled(cancel_check)

    detection = detect(screenshot, project_dir=project_dir)

    if detection.error:
        reason = (
            "Popup detection failed; screen state is uncertain. "
            f"{detection.reason}"
        )
        write_log(f"[POPUP] {reason}")
        return PopupDismissalResult(
            recognized=False,
            tap_dispatched=False,
            dismissed=False,
            detection=detection,
            verification=None,
            reason=reason,
            error=True,
        )

    if not detection.found or detection.button_center is None:
        write_log(
            f"[POPUP] {detection.reason} No tap dispatched."
        )
        return PopupDismissalResult(
            recognized=False,
            tap_dispatched=False,
            dismissed=False,
            detection=detection,
            verification=None,
            reason=detection.reason,
        )

    _check_cancelled(cancel_check)

    # Recheck the global opt-in immediately before the device operation.
    require_device_interaction_enabled("Home Village popup dismissal")

    x, y = detection.button_center
    welcome_back = detection.popup_name == POPUP_NAME
    control = "Okay" if welcome_back else "the red X"
    name = detection.popup_name.replace("_", " ").title()
    write_log(
        f"[POPUP] {name} confirmed; tapping {control} "
        f"at ({x}, {y})."
    )

    # Exactly one tap. Errors propagate to the caller.
    tap(x, y)

    _check_cancelled(cancel_check)

    # Never use the pre-tap frame to verify a screen transition.
    capture_label = "welcome_back_popup_verify" if welcome_back else "red_x_popup_verify"
    for _ in range(1 if welcome_back else 3):
        _check_cancelled(cancel_check)
        fresh_frame = capture_screenshot_frame(capture_label)
        _check_cancelled(cancel_check)
        verification = detect(fresh_frame, project_dir=project_dir)
        if not verification.found and not verification.error:
            break

    if verification.error:
        reason = (
            "Popup dismissal could not be verified: "
            f"{verification.reason}"
        )
        write_log(f"[POPUP] {reason}")
        return PopupDismissalResult(
            recognized=True,
            tap_dispatched=True,
            dismissed=False,
            detection=detection,
            verification=verification,
            reason=reason,
        )

    if verification.found:
        reason = (
            "The tap was dispatched, but the popup remains visible "
            "in the fresh verification frame."
        )
        write_log(f"[POPUP] {reason}")
        return PopupDismissalResult(
            recognized=True,
            tap_dispatched=True,
            dismissed=False,
            detection=detection,
            verification=verification,
            reason=reason,
        )

    reason = (
        f"{name} is no longer detected "
        "in the fresh verification frame."
    )
    write_log(f"[POPUP] {reason}")

    return PopupDismissalResult(
        recognized=True,
        tap_dispatched=True,
        dismissed=True,
        detection=detection,
        verification=verification,
        reason=reason,
        verification_frame=fresh_frame,
    )


def dismiss_home_village_popup(screenshot, *, project_dir, **kwargs):
    """Handle known popups before attempting the framed red-X check."""
    welcome = detect_welcome_back_popup(screenshot, project_dir=project_dir)
    detector = detect_welcome_back_popup if welcome.found or welcome.error else detect_red_x_popup
    return dismiss_welcome_back_popup(screenshot, project_dir=project_dir, detector=detector, **kwargs)
