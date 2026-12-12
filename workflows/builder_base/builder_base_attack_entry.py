from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from core.device.device_safety import require_device_interaction_enabled
from core.screen_state.builder_base_popup import detect_builder_base_star_bonus
from vision.builder_base.builder_base_phase_detection import (
    BuilderBasePhase,
    detect_builder_base_phase,
)
from workflows.builder_base.builder_base_navigation import (
    _cancelled,
    _safe_log,
    _verify_two_frames,
    detect_builder_base_home,
)
from vision.builder_base.builder_base_attack_detection import (
    detect_builder_base_attack_icon,
    detect_builder_find_now,
    detect_builder_base_active_battle,
)


DEFAULT_STAGE_TIMEOUT_SECONDS = 25.0
DEFAULT_POLL_INTERVAL_SECONDS = 0.75


@dataclass(frozen=True)
class BuilderBaseAttackEntryResult:
    battle_entered: bool
    status: str
    stage: str
    attack_tapped: bool
    find_now_tapped: bool
    attempts: int
    reason: str


def _state(result: object) -> str:
    return getattr(result, "state", "UNKNOWN")


def _reason(result: object) -> str:
    return getattr(result, "reason", "Screen not recognized")


def _popup_guard(frame: object, project_dir: Path) -> tuple[bool, str]:
    """Return blocked=True for a detected popup or an uncertain detection."""
    try:
        popup = detect_builder_base_star_bonus(
            frame, project_dir=project_dir
        )
    except Exception as exc:
        return True, f"Star Bonus detection raised an exception: {exc}"

    if popup.error:
        return True, f"Star Bonus detection error: {popup.reason}"

    if popup.found:
        return True, f"Star Bonus popup is visible: {popup.reason}"

    return False, ""


def _wait_for_find_now(
    *,
    capture_frame_fn: Callable[[float], object],
    project_dir: Path,
    home_detector: Callable[[object], object],
    find_detector: Callable[[object], object],
    timeout_seconds: float,
    poll_interval_seconds: float,
    cancel_check: Callable[[], bool] | None,
    sleep: Callable[[float], None],
) -> tuple[str, int, object | None, str]:
    deadline = time.monotonic() + timeout_seconds
    attempts = 0
    consecutive = 0
    home_consecutive = 0
    find_seen = False
    last_detection = None
    last_reason = "Find Now screen not detected"

    while time.monotonic() < deadline:
        if _cancelled(cancel_check):
            return "cancelled", attempts, None, "Cancellation requested"

        remaining = deadline - time.monotonic()

        try:
            frame = capture_frame_fn(max(0.1, min(5.0, remaining)))
            attempts += 1

            if frame is None:
                consecutive = 0
                home_consecutive = 0
                last_detection = None
                last_reason = "Screenshot capture returned no frame"
            else:
                blocked, guard_reason = _popup_guard(frame, project_dir)
                if blocked:
                    return "blocked", attempts, None, guard_reason

                home = home_detector(frame)
                detection = find_detector(frame)

                # The Find Now dialog overlays Builder Base home, so the
                # Attack icon may remain detectable behind the dialog.
                if detection.state == "BUILDER_FIND_NOW":
                    find_seen = True
                    home_consecutive = 0
                    consecutive += 1
                    last_detection = detection
                    last_reason = detection.reason

                    if consecutive >= 2:
                        return (
                            "verified",
                            attempts,
                            last_detection,
                            last_reason,
                        )
                elif _state(home) == "BUILDER_BASE_HOME":
                    consecutive = 0
                    # A missing match location means the detector could not
                    # evaluate Find Now, so absence has not been established.
                    if getattr(detection, "location", None) is not None:
                        home_consecutive += 1
                    else:
                        home_consecutive = 0
                    last_detection = None
                    last_reason = (
                        "Builder Base home remains visible; "
                        "Find Now transition has not occurred"
                    )
                else:
                    consecutive = 0
                    home_consecutive = 0
                    last_detection = None
                    last_reason = detection.reason

        except Exception as exc:
            consecutive = 0
            home_consecutive = 0
            last_detection = None
            last_reason = f"Capture or detection error: {exc}"

        remaining = deadline - time.monotonic()
        if remaining > 0:
            if not _wait_interval(
                min(poll_interval_seconds, remaining),
                cancel_check=cancel_check,
                sleep=sleep,
            ):
                return "cancelled", attempts, None, "Cancellation requested"

    if not find_seen and home_consecutive >= 2:
        return "verified_home", attempts, None, last_reason
    return "timeout", attempts, None, last_reason


def _wait_interval(
    seconds: float,
    *,
    cancel_check: Callable[[], bool] | None,
    sleep: Callable[[float], None],
) -> bool:
    deadline = time.monotonic() + max(0.0, seconds)

    while time.monotonic() < deadline:
        if _cancelled(cancel_check):
            return False
        sleep(min(0.05, max(0.0, deadline - time.monotonic())))

    return not _cancelled(cancel_check)


def enter_builder_base_battle(
    *,
    capture_frame_fn: Callable[[float], object],
    tap: Callable[[int, int], object],
    project_dir: str | Path | None = None,
    detect_home: Callable[[object], object] | None = None,
    detect_attack: Callable[[object], object] | None = None,
    detect_find_now: Callable[[object], object] | None = None,
    detect_active_battle: Callable[[object], object] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    stage_timeout_seconds: float = DEFAULT_STAGE_TIMEOUT_SECONDS,
    active_battle_timeout_seconds: float | None = None,
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    logger: object = None,
) -> BuilderBaseAttackEntryResult:
    """
    Enter one Builder Base battle.

    Device operations are injected. This module never calls ADB directly.
    Attack may be retried once when Builder Base home remains verified
    and Find Now never appeared. Uncertain taps and Find Now are never
    retried. Entry is verified by two consecutive fresh End Battle
    detections or two positive Phase 1 preparation detections.
    """
    root = (
        Path(project_dir)
        if project_dir is not None
        else Path(__file__).resolve().parents[2]
    )

    home_detector = detect_home or (
        lambda frame: detect_builder_base_home(frame, project_dir=root)
    )
    attack_detector = detect_attack or (
        lambda frame: detect_builder_base_attack_icon(frame, project_dir=root)
    )
    find_detector = detect_find_now or (
        lambda frame: detect_builder_find_now(frame, project_dir=root)
    )
    if detect_active_battle is None:
        def active_detector(frame: object):
            active = detect_builder_base_active_battle(
                frame, project_dir=root
            )
            if _state(active) == "BUILDER_BATTLE_ACTIVE":
                return active

            phase = detect_builder_base_phase(frame, project_dir=root)
            if phase.phase == BuilderBasePhase.PHASE1:
                return type(
                    "PreparationBattleDetection",
                    (),
                    {
                        "state": "BUILDER_BATTLE_ACTIVE",
                        "reason": phase.reason,
                    },
                )()
            return active
    else:
        active_detector = detect_active_battle

    attempts = 0
    attack_tapped = False
    find_tapped = False

    def result(
        battle_entered: bool,
        status: str,
        stage: str,
        reason: str,
    ) -> BuilderBaseAttackEntryResult:
        return BuilderBaseAttackEntryResult(
            battle_entered=battle_entered,
            status=status,
            stage=stage,
            attack_tapped=attack_tapped,
            find_now_tapped=find_tapped,
            attempts=attempts,
            reason=reason,
        )

    active_timeout = (
        stage_timeout_seconds
        if active_battle_timeout_seconds is None
        else active_battle_timeout_seconds
    )
    if stage_timeout_seconds <= 0 or active_timeout <= 0 or poll_interval_seconds <= 0:
        return result(
            False, "failed", "validation",
            "Timeout values must be positive",
        )

    if _cancelled(cancel_check):
        return result(
            False, "cancelled", "startup",
            "Cancellation requested",
        )

    _safe_log(logger, "[BB ATTACK ENTRY] Verifying Builder Base home")

    def safe_home_detector(frame: object):
        blocked, reason = _popup_guard(frame, root)
        if blocked:
            return type(
                "GuardedDetection",
                (),
                {"state": "UNKNOWN", "reason": reason},
            )()
        return home_detector(frame)

    state, count, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=safe_home_detector,
        expected_state="BUILDER_BASE_HOME",
        timeout_seconds=stage_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    attempts += count

    if state == "cancelled":
        return result(False, "cancelled", "verify_builder_home", reason)

    if state != "verified":
        return result(False, "unknown", "verify_builder_home", reason)

    def tap_attack_on_verified_home() -> BuilderBaseAttackEntryResult | None:
        nonlocal attempts, attack_tapped
        if _cancelled(cancel_check):
            return result(False, "cancelled", "before_attack_tap", "Cancellation requested")

        # Obtain a new frame for the Attack tap; do not reuse a verification frame.
        try:
            frame = capture_frame_fn(5.0)
            attempts += 1
        except Exception as exc:
            return result(False, "failed", "capture_attack_screen", str(exc))

        if frame is None:
            return result(
                False, "unknown", "capture_attack_screen",
                "No fresh screenshot available before Attack tap",
            )

        blocked, guard_reason = _popup_guard(frame, root)
        if blocked:
            return result(False, "blocked", "attack_screen_guard", guard_reason)

        find_screen = find_detector(frame)
        if attack_tapped and _state(find_screen) == "BUILDER_FIND_NOW":
            # The original tap opened Find Now while we were rechecking.
            return None

        home = home_detector(frame)
        if _state(home) != "BUILDER_BASE_HOME":
            return result(
                False, "unknown", "attack_screen_guard",
                f"Builder Base home not reconfirmed: {_reason(home)}",
            )

        if _state(find_screen) == "BUILDER_FIND_NOW":
            return result(
                False, "blocked", "attack_screen_guard",
                "Find Now screen is already visible; refusing to tap Attack",
            )

        if attack_tapped and getattr(find_screen, "location", None) is None:
            return result(False, "indeterminate", "attack_screen_guard", _reason(find_screen))

        attack = attack_detector(frame)
        if _state(attack) != "BUILDER_BASE_ATTACK_READY":
            return result(
                False, "unknown", "detect_attack_icon",
                _reason(attack),
            )

        coordinate = getattr(attack, "tap_coordinate", None)
        if (
            not isinstance(coordinate, tuple)
            or len(coordinate) != 2
            or any(type(value) is not int for value in coordinate)
            or not (0 <= coordinate[0] < 1600)
            or not (0 <= coordinate[1] < 900)
        ):
            return result(
                False, "failed", "validate_attack_coordinate",
                "Attack detector returned an invalid tap coordinate",
            )

        if _cancelled(cancel_check):
            return result(False, "cancelled", "before_attack_tap", "Cancellation requested")

        try:
            require_device_interaction_enabled("Builder Base Attack entry")
        except Exception as exc:
            return result(False, "failed", "device_safety", str(exc))

        action = "Retrying Attack once" if attack_tapped else "Tapping Attack"
        _safe_log(logger, f"[BB ATTACK ENTRY] {action} at {coordinate}")

        # Record the attempt before invoking the device function. Once invoked,
        # a negative or missing response cannot prove that the tap did not occur.
        attack_tapped = True
        try:
            tap_result = tap(*coordinate)
            if tap_result is False or tap_result is None:
                return result(
                    False, "indeterminate", "attack_tap",
                    "Attack tap outcome is uncertain; no retry",
                )
        except Exception as exc:
            return result(
                False, "indeterminate", "attack_tap",
                f"Attack tap outcome is uncertain; no retry: {exc}",
            )
        return None

    for attempt in range(2):
        tap_failure = tap_attack_on_verified_home()
        if tap_failure is not None:
            return tap_failure

        # Wait for two fresh Find Now frames before tapping it.
        state, count, find_detection, reason = _wait_for_find_now(
            capture_frame_fn=capture_frame_fn,
            project_dir=root,
            home_detector=home_detector,
            find_detector=find_detector,
            timeout_seconds=stage_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            cancel_check=cancel_check,
            sleep=sleep,
        )
        attempts += count
        if state != "verified_home" or attempt == 1:
            break
        _safe_log(
            logger,
            "[BB ATTACK ENTRY] Builder Base home still verified after waiting for "
            "Find Now. Rechecking before one Attack retry.",
        )

    if state == "cancelled":
        return result(
            False, "indeterminate", "verify_find_now",
            "Cancelled after Attack tap; screen state requires inspection",
        )

    if state == "blocked":
        return result(
            False, "indeterminate", "verify_find_now", reason
        )

    if state != "verified" or find_detection is None:
        return result(
            False, "indeterminate", "verify_find_now",
            f"Attack was tapped but Find Now was not verified: {reason}",
        )

    coordinate = getattr(find_detection, "tap_coordinate", None)
    if (
        not isinstance(coordinate, tuple)
        or len(coordinate) != 2
        or any(type(value) is not int for value in coordinate)
        or not (0 <= coordinate[0] < 1600)
        or not (0 <= coordinate[1] < 900)
    ):
        return result(
            False, "indeterminate", "validate_find_now_coordinate",
            "Find Now was detected but its tap coordinate is invalid",
        )

    if _cancelled(cancel_check):
        return result(
            False, "indeterminate", "before_find_now_tap",
            "Cancelled after Attack tap; Find Now was not tapped",
        )

    try:
        require_device_interaction_enabled("Builder Base Find Now")
    except Exception as exc:
        return result(
            False, "indeterminate", "find_now_device_safety", str(exc)
        )

    _safe_log(
        logger,
        f"[BB ATTACK ENTRY] Tapping Find Now once at {coordinate}",
    )

    # Record the attempt before invoking the device function.
    find_tapped = True
    try:
        tap_result = tap(*coordinate)
        if tap_result is False or tap_result is None:
            return result(
                False, "indeterminate", "find_now_tap",
                "Find Now tap outcome is uncertain; no retry",
            )
    except Exception as exc:
        return result(
            False, "indeterminate", "find_now_tap",
            f"Find Now tap outcome is uncertain; no retry: {exc}",
        )

    _safe_log(
        logger,
        "[BB ATTACK ENTRY] Find Now tapped once; verifying active battle",
    )

    state, count, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=active_detector,
        expected_state="BUILDER_BATTLE_ACTIVE",
        timeout_seconds=active_timeout,
        poll_interval_seconds=poll_interval_seconds,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    attempts += count

    if state == "cancelled":
        return result(
            False, "indeterminate", "verify_active_battle",
            "Cancelled after Find Now tap; battle entry is unverified",
        )

    if state != "verified":
        return result(
            False, "indeterminate", "verify_active_battle",
            f"Find Now was tapped but active battle was not verified: {reason}",
        )

    _safe_log(
        logger,
        "[BB ATTACK ENTRY] Active Builder Base battle verified",
    )
    return result(
        True,
        "completed",
        "builder_battle_active",
        "End Battle button detected in two consecutive fresh screenshots",
    )
