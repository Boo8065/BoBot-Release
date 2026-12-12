"""Post-deployment battle monitoring and Return Home handling."""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.runtime.lifecycle import WorkflowCancelled

FIRST_CHECK_SECONDS = 60.0
EARLY_POLL_INTERVAL_SECONDS = 5.0
REGULAR_POLL_START_SECONDS = 90.0
SPEED_UP_AT_SECONDS = 120.0
SPEED_UP_POLL_INTERVAL_SECONDS = 5.0
POLL_INTERVAL_SECONDS = 1.0
SPEED_UP_COORDINATES = (1535, 513)
SPEED_UP_MAX_OFFSET = 80
POPUP_CHECK_INTERVAL_SECONDS = 1.0
# Longest time an event popup may add to the battle limit.
MAX_POPUP_CREDIT_SECONDS = 60.0
POST_RETURN_INITIAL_WAIT_SECONDS = 1.0
POST_RETURN_READINESS_SECONDS = 10.0

STAR_BONUS_POST_RETURN_STATES = frozenset({
    "FIRST_CHEST",
    "SECOND_CHEST",
    "REWARD_SCREEN",
    "FULL",
    "NOT_FULL",
    "HOME_VILLAGE_CANDIDATE",
})


@dataclass(frozen=True)
class BattleMonitorResult:
    success: bool
    polls: int
    speed_up_tapped: bool
    return_home_center: tuple[int, int] | None
    verification_state: str
    post_return_screenshot: str | None = None
    post_return_reason: str = ""
    post_return_frame: np.ndarray | None = None


def run_battle_monitor(
    *,
    project_dir: str | Path,
    attack_started_at: float,
    capture_screenshot: Callable[[str], str | Path],
    tap: Callable[[int, int], Any],
    verify_home_village: Callable[[], Any],
    log: Callable[[str], None] | None = None,
    threshold: float = 0.80,
    first_check_seconds: float = FIRST_CHECK_SECONDS,
    speed_up_at_seconds: float = SPEED_UP_AT_SECONDS,
    poll_interval_seconds: float = POLL_INTERVAL_SECONDS,
    max_battle_seconds: float = 180.0,
    speed_up_coordinates: tuple[int, int] = SPEED_UP_COORDINATES,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    detector: Callable[..., Any] | None = None,
    resolve_post_return_screen: Callable[[object], Any] | None = None,
    post_return_ready: Callable[[object], bool] | None = None,
    shutdown_requested: Callable[[], bool] | None = None,
    on_shutdown_deferred: Callable[[], None] | None = None,
    stop_immediately: bool = False,
    handle_popup: Callable[[object], bool] | None = None,
) -> BattleMonitorResult:
    """Monitor Return Home and safely resolve the resulting screen.

    Without a resolver, the existing Home Village verification behavior
    remains unchanged.

    When a resolver is supplied, it must positively identify the screen
    after Return Home. Unknown or unrecognized states fail closed.

    ``handle_popup`` checks a frame for an event popup, handles it, and returns
    whether one was open. That time is added to the battle limit.
    """
    from vision.home_village.attack_flow_detection import detect_button_template

    emit = log or (lambda _message: None)
    shutdown_seen = False

    if shutdown_requested is not None and not callable(shutdown_requested):
        raise TypeError("shutdown_requested must be callable or None")

    if on_shutdown_deferred is not None and not callable(on_shutdown_deferred):
        raise TypeError("on_shutdown_deferred must be callable or None")

    def observe_shutdown():
        nonlocal shutdown_seen

        if (
            not shutdown_seen
            and shutdown_requested is not None
            and shutdown_requested()
        ):
            if stop_immediately:
                raise WorkflowCancelled("Dashboard Stop requested during battle monitoring.")
            shutdown_seen = True
            emit(
                "[BATTLE MONITOR] Shutdown requested during active battle. "
                "Deferring shutdown until Return Home and post-return "
                "verification are complete."
            )
            if on_shutdown_deferred is not None:
                on_shutdown_deferred()

    def monitored_wait(seconds):
        deadline = clock() + seconds

        while clock() < deadline:
            observe_shutdown()
            remaining = deadline - clock()
            sleep(min(0.5, remaining))

        observe_shutdown()

    project_dir = Path(project_dir)

    template = project_dir / "assets" / "attack_button" / "return_home.png"
    speed_up_template = template.with_name("speed_up.png")

    if not template.is_file():
        raise FileNotFoundError(f"Return Home template missing: {template}")

    if (
        not isinstance(attack_started_at, (int, float))
        or not math.isfinite(attack_started_at)
    ):
        raise ValueError("attack_started_at must be a finite monotonic timestamp")

    for value, name in (
        (threshold, "threshold"),
        (first_check_seconds, "first_check_seconds"),
        (speed_up_at_seconds, "speed_up_at_seconds"),
        (poll_interval_seconds, "poll_interval_seconds"),
        (max_battle_seconds, "max_battle_seconds"),
    ):
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive finite number")

    if speed_up_at_seconds < first_check_seconds:
        raise ValueError("speed_up_at_seconds cannot precede the first check")

    if max_battle_seconds < speed_up_at_seconds:
        raise ValueError(
            "max_battle_seconds cannot precede the speed-up check"
        )

    if max_battle_seconds < first_check_seconds:
        raise ValueError(
            "max_battle_seconds cannot precede the first check"
        )

    if (
        not isinstance(speed_up_coordinates, tuple)
        or len(speed_up_coordinates) != 2
        or any(type(value) is not int for value in speed_up_coordinates)
    ):
        raise ValueError("speed_up_coordinates must be a pair of integers")

    detect = detector or detect_button_template
    next_check = float(first_check_seconds)
    speed_up_tapped = False
    next_speed_up_check = float(speed_up_at_seconds)
    polls = 0
    popup_credit = 0.0
    last_popup_check = clock()

    def popup_was_open(frame):
        nonlocal popup_credit, last_popup_check
        started = clock()
        was_open = handle_popup(frame)
        last_popup_check = clock()
        if was_open:
            popup_credit = min(
                MAX_POPUP_CREDIT_SECONDS, popup_credit + last_popup_check - started
            )
        return was_open

    emit(
        "[BATTLE MONITOR] Started; first Return Home check at "
        f"{first_check_seconds:.0f}s. Early polls every "
        f"{EARLY_POLL_INTERVAL_SECONDS:g}s before {REGULAR_POLL_START_SECONDS:g}s, "
        f"then every {poll_interval_seconds:g}s. "
        f"Maximum battle monitoring time: {max_battle_seconds:.0f}s."
    )

    while True:
        while True:
            deadline = attack_started_at + min(
                next_check, max_battle_seconds + popup_credit
            )
            remaining = deadline - clock()
            if remaining <= 0:
                break
            observe_shutdown()
            if (
                handle_popup is not None
                and clock() - last_popup_check >= POPUP_CHECK_INTERVAL_SECONDS
            ):
                popup_was_open(capture_screenshot("battle_monitor_popup"))
                continue
            sleep(min(0.5, remaining))

        observe_shutdown()

        # Polling frames remain in RAM; they are reused by both detectors.
        screenshot = capture_screenshot("battle_monitor_return_home")
        if screenshot is None:
            raise RuntimeError("Battle monitor screenshot capture returned no frame.")
        if handle_popup is not None and popup_was_open(screenshot):
            # The popup covered the screen, so look again before deciding.
            observe_shutdown()
            screenshot = capture_screenshot("battle_monitor_return_home")
            if screenshot is None:
                raise RuntimeError(
                    "Battle monitor screenshot capture returned no frame."
                )
        polls += 1

        elapsed = clock() - attack_started_at


        match = detect(screenshot, template, threshold)
        observe_shutdown()
        emit(
            f"[BATTLE MONITOR] Return Home check #{polls} "
            f"elapsed={elapsed:.1f}s found={match.found} "
            f"score={match.score:.3f} ({match.reason})"
        )

        if match.found:
            if match.center is None:
                raise RuntimeError(
                    "Return Home was detected without a usable tap coordinate."
                )

            emit(
                f"[BATTLE MONITOR] Return Home positively detected at "
                f"{match.center}; tapping once."
            )
            tap(*match.center)

            readiness_deadline = clock() + POST_RETURN_READINESS_SECONDS
            monitored_wait(POST_RETURN_INITIAL_WAIT_SECONDS)
            post_return_capture = None
            if post_return_ready is not None:
                while True:
                    post_return_capture = capture_screenshot(
                        "battle_monitor_post_return"
                    )
                    observe_shutdown()
                    if post_return_capture is not None and post_return_ready(
                        post_return_capture
                    ):
                        emit("[BATTLE MONITOR] Destination candidate found after Return Home.")
                        break
                    remaining = readiness_deadline - clock()
                    if remaining <= 0:
                        emit(
                            "[BATTLE MONITOR] Destination readiness window expired. "
                            "Running normal post-return verification."
                        )
                        break
                    monitored_wait(min(1.0, remaining))

            if resolve_post_return_screen is None:
                verification = verify_home_village()
                state = getattr(verification, "state", "UNKNOWN")
                reason = getattr(
                    verification,
                    "reason",
                    "No verification reason supplied.",
                )

                if state != "HOME_VILLAGE_CANDIDATE":
                    raise RuntimeError(
                        "Return Home was tapped, but Home Village "
                        "verification failed: " + str(reason)
                    )

                emit("[BATTLE MONITOR] Home Village positively verified.")

                return BattleMonitorResult(
                    success=True,
                    polls=polls,
                    speed_up_tapped=speed_up_tapped,
                    return_home_center=match.center,
                    verification_state=state,
                    post_return_screenshot=None,
                    post_return_reason=str(reason),
                )

            if post_return_capture is None:
                post_return_capture = capture_screenshot("battle_monitor_post_return")
                observe_shutdown()
            if post_return_capture is None:
                raise RuntimeError(
                    "Return Home was tapped, but post-return screenshot capture failed."
                )

            if isinstance(post_return_capture, np.ndarray):
                if (
                    post_return_capture.size == 0
                    or post_return_capture.dtype != np.uint8
                    or post_return_capture.ndim not in (2, 3)
                    or (
                        post_return_capture.ndim == 3
                        and post_return_capture.shape[2] not in (3, 4)
                    )
                ):
                    raise RuntimeError("Post-return screenshot frame is invalid.")
                post_return_screenshot = None
                post_return_frame = post_return_capture
            else:
                post_return_screenshot = Path(post_return_capture)
                post_return_frame = None
                if (
                    not post_return_screenshot.is_file()
                    or post_return_screenshot.stat().st_size == 0
                ):
                    raise RuntimeError(
                        "Post-return screenshot is missing or empty."
                    )

            resolution = resolve_post_return_screen(post_return_capture)
            resolved_frame = getattr(resolution, "frame", None)
            if isinstance(resolved_frame, np.ndarray):
                post_return_frame = resolved_frame
                post_return_screenshot = None
            elif isinstance(resolved_frame, (str, Path)):
                post_return_screenshot = Path(resolved_frame)
                post_return_frame = None
            state = getattr(resolution, "state", "UNKNOWN")
            reason = getattr(
                resolution,
                "reason",
                "No post-return screen resolution reason supplied.",
            )

            if state not in STAR_BONUS_POST_RETURN_STATES:
                raise RuntimeError(
                    "Post-return screen could not be positively identified. "
                    f"State={state}; reason={reason}; "
                    f"screenshot={post_return_screenshot or "<in-memory frame>"}"
                )

            emit(
                "[BATTLE MONITOR] Post-return screen positively identified: "
                f"{state}. {reason}"
            )

            return BattleMonitorResult(
                success=True,
                polls=polls,
                speed_up_tapped=speed_up_tapped,
                return_home_center=match.center,
                verification_state=state,
                post_return_screenshot=(
                    str(post_return_screenshot)
                    if post_return_screenshot is not None else None
                ),
                post_return_reason=str(reason),
                post_return_frame=post_return_frame,
            )

        if elapsed >= max_battle_seconds + popup_credit:
            raise TimeoutError(
                "Battle monitor timed out after "
                f"{max_battle_seconds + popup_credit:.0f} seconds: "
                "Return Home was not detected. Farming must stop safely."
            )

        if next_speed_up_check is not None and elapsed >= next_speed_up_check:
            next_speed_up_check += SPEED_UP_POLL_INTERVAL_SECONDS
            if speed_up_template.is_file():
                try:
                    speed_up_match = detect(screenshot, speed_up_template, threshold)
                except RuntimeError as exc:
                    emit(f"[BATTLE MONITOR] Speed-up check failed at {elapsed:.1f}s: {exc}")
                else:
                    center = speed_up_match.center
                    if speed_up_match.found and center is not None and all(
                        abs(actual - expected) <= SPEED_UP_MAX_OFFSET
                        for actual, expected in zip(center, speed_up_coordinates)
                    ):
                        observe_shutdown()
                        tap(*center)
                        speed_up_tapped = True
                        next_speed_up_check = None
                        emit(
                            f"[BATTLE MONITOR] Verified speed-up at {elapsed:.1f}s. "
                            f"Tapped once at {center} (score={speed_up_match.score:.3f})."
                        )
                    else:
                        emit(
                            f"[BATTLE MONITOR] Speed-up not verified at {elapsed:.1f}s "
                            f"(score={speed_up_match.score:.3f}, center={center})."
                        )
            else:
                next_speed_up_check = None
                emit(f"[BATTLE MONITOR] Speed-up template missing at {elapsed:.1f}s.")

        if next_check < REGULAR_POLL_START_SECONDS:
            next_check = min(
                next_check + EARLY_POLL_INTERVAL_SECONDS, REGULAR_POLL_START_SECONDS
            )
        else:
            next_check += poll_interval_seconds
        if next_speed_up_check is not None:
            next_check = min(next_check, next_speed_up_check)

