"""Clock Tower and Free Boost actions before Builder Base return panning."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from math import hypot
from typing import Callable, Protocol

from core.runtime.human_timing import human_pause, timing_range_from_env
from core.runtime.lifecycle import WorkflowCancelled
from vision.builder_base.builder_base_clock_tower_detection import (
    BuilderBaseTemplateDetection,
    detect_builder_base_clock_tower,
    detect_builder_base_boost_confirmation,
    detect_builder_base_free_boost,
)

DISMISS_OUTSIDE_POPUP_POINT = (800, 20)
TOWER_POSITION_TOLERANCE_PX = 35


class TapCallback(Protocol):
    def __call__(self, x: int, y: int) -> object: ...


@dataclass(frozen=True)
class BuilderBaseClockTowerActionResult:
    status: str
    tower_tapped: bool
    free_boost_found: bool
    free_boost_tapped: bool
    popup_dismissed: bool
    tower: BuilderBaseTemplateDetection | None
    boost: BuilderBaseTemplateDetection | None
    reason: str


def activate_builder_base_clock_tower_before_return_pan(
    *,
    capture_frame_fn: Callable[[float], object],
    tap: TapCallback,
    project_dir,
    cancel_check: Callable[[], bool] | None = None,
    logger=None,
    tower_detector: Callable = detect_builder_base_clock_tower,
    boost_detector: Callable = detect_builder_base_free_boost,
    confirmation_detector: Callable = detect_builder_base_boost_confirmation,
    home_detector: Callable,
    sleep: Callable[[float], None] = time.sleep,
) -> BuilderBaseClockTowerActionResult:
    """Tap a verified Clock Tower and use Free Boost when its button is found.

    Missing or unstable tower detection is a safe skip. If the tower was
    tapped but Free Boost is not recognized, tap a map-background dismissal
    point before allowing the caller to continue with the return pan.
    """
    log = logger or logging.getLogger(__name__)
    tower = None
    boost = None
    tower_tapped = False
    boost_tapped = False
    popup_dismissed = False
    dismissal_attempted = False
    confirmation_tap_attempted = False

    def emit(message: str) -> None:
        try:
            log.info("[BB CLOCK TOWER] %s", message)
        except Exception:
            try:
                log(message)
            except Exception:
                pass

    def check_cancelled() -> None:
        if cancel_check is not None and cancel_check():
            raise WorkflowCancelled("Clock Tower activation cancelled")

    def pause(label: str, low_default: float, high_default: float) -> None:
        low, high = timing_range_from_env(
            "BOBOT_BB_CLOCK_TOWER_DELAY", low_default, high_default
        )
        human_pause(
            label,
            min_seconds=low,
            max_seconds=high,
            log=emit,
            sleep=sleep,
            cancel_check=check_cancelled,
        )

    try:
        check_cancelled()
        first_frame = capture_frame_fn(5.0)
        home = home_detector(first_frame, project_dir=project_dir)
        if getattr(home, "state", None) != "BUILDER_BASE_HOME":
            reason = (
                "Builder Base home was not reconfirmed after zoom; "
                "Clock Tower tap skipped."
            )
            emit(reason)
            return BuilderBaseClockTowerActionResult(
                "SKIPPED", False, False, False, False, None, None, reason
            )

        tower = tower_detector(first_frame, project_dir=project_dir)
        if getattr(tower, "state", None) != "CLOCK_TOWER_FOUND":
            reason = getattr(tower, "reason", "Clock Tower not found.")
            emit(f"{reason}; proceeding to return pan without a Clock Tower tap.")
            return BuilderBaseClockTowerActionResult(
                "NOT_FOUND", False, False, False, False, tower, None, reason
            )

        check_cancelled()
        second_frame = capture_frame_fn(5.0)
        second_tower = tower_detector(second_frame, project_dir=project_dir)
        first_location = getattr(tower, "location", None)
        second_location = getattr(second_tower, "location", None)
        if (
            getattr(second_tower, "state", None) != "CLOCK_TOWER_FOUND"
            or first_location is None
            or second_location is None
            or hypot(
                first_location[0] - second_location[0],
                first_location[1] - second_location[1],
            ) > TOWER_POSITION_TOLERANCE_PX
        ):
            reason = "Clock Tower was not confirmed in two stable fresh frames."
            emit(f"{reason} Proceeding to return pan without tapping.")
            return BuilderBaseClockTowerActionResult(
                "NOT_CONFIRMED", False, False, False, False,
                second_tower, None, reason,
            )

        tower = second_tower
        tower_x, tower_y = tower.location
        check_cancelled()
        emit(
            f"Tapping verified Clock Tower at ({tower_x}, {tower_y}); "
            f"template={tower.template} score={tower.score:.3f}"
        )
        tap(tower_x, tower_y)
        tower_tapped = True
        pause("after Builder Base Clock Tower tap", 1.0, 1.5)

        check_cancelled()
        popup_frame = capture_frame_fn(5.0)
        boost = boost_detector(popup_frame, project_dir=project_dir)
        if getattr(boost, "state", None) == "FREE_BOOST_FOUND":
            boost_x, boost_y = boost.location
            check_cancelled()
            emit(
                f"Free Boost found at ({boost_x}, {boost_y}); "
                f"score={boost.score:.3f}. Tapping once."
            )
            tap(boost_x, boost_y)
            boost_tapped = True
            pause("after Builder Base Free Boost tap", 0.5, 1.0)

            check_cancelled()
            confirmation_frame = capture_frame_fn(5.0)
            confirmation = confirmation_detector(
                confirmation_frame, project_dir=project_dir
            )
            if (
                getattr(confirmation, "state", None)
                == "BOOST_CONFIRMATION_FOUND"
                and getattr(confirmation, "location", None) is not None
            ):
                confirmation_x, confirmation_y = confirmation.location
                check_cancelled()
                emit(
                    "Green Boost confirmation found at "
                    f"({confirmation_x}, {confirmation_y}); "
                    f"score={confirmation.score:.3f}. Tapping once."
                )
                confirmation_tap_attempted = True
                tap(confirmation_x, confirmation_y)
                pause("after Builder Base Boost confirmation", 0.5, 1.0)
                return BuilderBaseClockTowerActionResult(
                    "BOOST_CONFIRMED", True, True, True, False,
                    tower, boost,
                    "Free Boost and its green confirmation were tapped once.",
                )

            reason = getattr(
                confirmation,
                "reason",
                "Green Boost confirmation was not detected.",
            )
            emit(
                f"{reason}; dismissing the confirmation popup once and "
                "continuing without another Boost tap."
            )
            check_cancelled()
            dismissal_attempted = True
            tap(*DISMISS_OUTSIDE_POPUP_POINT)
            popup_dismissed = True
            return BuilderBaseClockTowerActionResult(
                "CONFIRMATION_NOT_FOUND", True, True, True, True,
                tower, boost, reason,
            )

        reason = getattr(boost, "reason", "Free Boost button not found.")
        emit(
            f"{reason}; dismissing the Clock Tower popup with one tap at "
            f"{DISMISS_OUTSIDE_POPUP_POINT} before panning."
        )
        check_cancelled()
        dismissal_attempted = True
        tap(*DISMISS_OUTSIDE_POPUP_POINT)
        popup_dismissed = True
        return BuilderBaseClockTowerActionResult(
            "POPUP_DISMISSED", True, False, False, True,
            tower, boost, reason,
        )

    except WorkflowCancelled:
        raise
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if (
            tower_tapped
            and not confirmation_tap_attempted
            and not dismissal_attempted
        ):
            try:
                check_cancelled()
                dismissal_attempted = True
                tap(*DISMISS_OUTSIDE_POPUP_POINT)
                popup_dismissed = True
                emit(
                    "Used one outside-popup dismissal tap after the "
                    "Free Boost check failed."
                )
            except WorkflowCancelled:
                raise
            except Exception as dismiss_exc:
                reason += (
                    "; outside-popup dismissal failed: "
                    f"{type(dismiss_exc).__name__}: {dismiss_exc}"
                )
        emit(f"Activation step failed: {reason}; return pan may continue.")
        return BuilderBaseClockTowerActionResult(
            "FAILED_CONTINUE", tower_tapped,
            getattr(boost, "state", None) == "FREE_BOOST_FOUND",
            boost_tapped, popup_dismissed, tower, boost, reason,
        )
