from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from vision.common.image_input import load_image
from core.gestures.builder_base_return_gesture import run_builder_base_return_gestures
from workflows.builder_base.builder_base_clock_tower import (
    activate_builder_base_clock_tower_before_return_pan,
)
from core.runtime.lifecycle import WorkflowCancelled
from vision.common.detection import detect_attack_button
from vision.home_village.townhall_detection import detect_townhall_profile
from vision.builder_base.builder_base_boat_detection import (
    BOAT_TEMPLATE_RELATIVE_PATH,
    verify_builder_base_boat,
)
from vision.builder_base.builder_base_resource_hud import (
    measure_builder_base_resource_bar,
)


BUILDER_BASE_HOME_ROI = (0, 680, 220, 900)
LOOT_CART_TEMPLATES = ("loot_cart.png", "loot_cart2.png")
LOOT_CART_ROI = (180, 70, 1420, 800)
LOOT_CART_COLLECT_ROI = (750, 500, 1450, 880)
LOOT_CART_EXIT_ROI = (1050, 30, 1500, 240)
NAVIGATION_TEMPLATE_SCALES = (0.60, 0.80, 1.0, 1.15)
BUILDER_BASE_HOME_THRESHOLD = 0.85


@dataclass(frozen=True)
class BuilderBaseHomeDetection:
    state: str
    score: float
    reason: str


@dataclass(frozen=True)
class HomeVillageDetection:
    state: str
    reason: str


@dataclass(frozen=True)
class BuilderBaseNavigationResult:
    completed: bool
    status: str
    stage: str
    boat_tapped: bool
    attempts: int
    reason: str


def detect_builder_base_home(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    threshold: float = BUILDER_BASE_HOME_THRESHOLD,
) -> BuilderBaseHomeDetection:
    """Offline Builder Base home detector. Never performs device actions."""
    try:
        if project_dir is None:
            project_dir = Path(__file__).resolve().parents[2]
        else:
            project_dir = Path(project_dir)

        screen = load_image(screenshot, cv2.IMREAD_COLOR)
        if screen is None:
            return BuilderBaseHomeDetection(
                "UNKNOWN", 0.0, "Screenshot could not be loaded"
            )

        height, width = screen.shape[:2]
        if (width, height) != (1600, 900):
            return BuilderBaseHomeDetection(
                "UNKNOWN", 0.0,
                f"Unexpected screenshot size {width}x{height}; expected 1600x900",
            )

        template_path = (
            project_dir / "assets" / "builder_base" / "Attack"
            / "builder_attack_icon.png"
        )
        template = load_image(template_path, cv2.IMREAD_GRAYSCALE)
        if template is None:
            return BuilderBaseHomeDetection(
                "UNKNOWN", 0.0, f"Missing or unreadable template: {template_path}"
            )

        x1, y1, x2, y2 = BUILDER_BASE_HOME_ROI
        roi = screen[y1:y2, x1:x2]
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        th, tw = template.shape[:2]
        if th > gray_roi.shape[0] or tw > gray_roi.shape[1]:
            return BuilderBaseHomeDetection(
                "UNKNOWN", 0.0, "Template is larger than the detection ROI"
            )

        match = cv2.matchTemplate(
            gray_roi, template, cv2.TM_CCOEFF_NORMED
        )
        score = float(cv2.minMaxLoc(match)[1])

        if score >= threshold:
            return BuilderBaseHomeDetection(
                "BUILDER_BASE_HOME",
                score,
                f"Builder Base Attack icon matched ({score:.4f})",
            )

        return BuilderBaseHomeDetection(
            "UNKNOWN",
            score,
            f"Builder Base icon score {score:.4f} below threshold {threshold:.2f}",
        )

    except Exception as exc:
        return BuilderBaseHomeDetection(
            "UNKNOWN", 0.0, f"Detection error: {exc}"
        )


def detect_home_village_combined(
    screenshot: object,
    *,
    attack_detector: Callable[[object], object] = detect_attack_button,
    townhall_detector: Callable[[object], object] = detect_townhall_profile,
) -> HomeVillageDetection:
    """Confirm Home Village using two independent signals on one frame."""
    try:
        attack = attack_detector(screenshot)
        townhall = townhall_detector(screenshot)

        attack_ok = (
            getattr(attack, "state", None) == "HOME_VILLAGE_CANDIDATE"
        )
        townhall_ok = (
            getattr(townhall, "state", None)
            == "TOWN_HALL_PROFILE_CANDIDATE"
        )

        if attack_ok and townhall_ok:
            return HomeVillageDetection(
                "HOME_VILLAGE_CANDIDATE",
                "Attack button and Town Hall profile both matched",
            )

        return HomeVillageDetection(
            "UNKNOWN",
            "Home Village cross-check failed: "
            f"attack={getattr(attack, 'state', 'UNKNOWN')}, "
            f"townhall={getattr(townhall, 'state', 'UNKNOWN')}",
        )
    except Exception as exc:
        return HomeVillageDetection(
            "UNKNOWN",
            f"Home Village detector error: {exc}",
        )


def _is_builder_home(result: object) -> bool:
    if result is True:
        return True
    return getattr(result, "state", None) == "BUILDER_BASE_HOME"


def _safe_log(logger: object, message: str) -> None:
    try:
        if logger is None:
            return
        if callable(logger):
            logger(message)
        else:
            logger.info("%s", message)
    except Exception:
        pass


def _cancelled(cancel_check: Callable[[], bool] | None) -> bool:
    if cancel_check is None:
        return False
    try:
        return bool(cancel_check())
    except Exception:
        # Cancellation state cannot be trusted; fail closed.
        return True


def _wait(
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


@dataclass(frozen=True)
class BuilderBaseNavigationAssetDetection:
    state: str
    score: float
    location: tuple[int, int] | None
    reason: str


def _detect_navigation_asset(
    screenshot: object,
    *,
    asset_name: str,
    expected_state: str,
    project_dir: str | Path | None,
    roi: tuple[int, int, int, int],
    threshold: float = 0.80,
) -> BuilderBaseNavigationAssetDetection:
    """Match a transparent Builder Base navigation asset in a bounded ROI."""
    root = Path(project_dir) if project_dir is not None else Path(__file__).resolve().parents[2]
    frame = load_image(screenshot, cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (900, 1600):
        return BuilderBaseNavigationAssetDetection(
            "UNKNOWN", 0.0, None, "Screenshot missing or not 1600x900"
        )

    asset_path = root / "assets" / "builder_base" / "Navigation" / asset_name
    template = load_image(asset_path, cv2.IMREAD_UNCHANGED)
    if template is None or template.ndim != 3 or template.shape[2] != 4:
        return BuilderBaseNavigationAssetDetection(
            "UNKNOWN", 0.0, None, f"Missing or invalid alpha template: {asset_path}"
        )

    x1, y1, x2, y2 = roi
    search = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    alpha = template[:, :, 3]
    points = cv2.findNonZero((alpha > 8).astype(np.uint8))
    if points is None:
        return BuilderBaseNavigationAssetDetection(
            "UNKNOWN", 0.0, None, f"Template has no visible pixels: {asset_name}"
        )
    points = points.reshape(-1, 2)
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0) + 1
    color = template[top:bottom, left:right, :3]
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    mask = (alpha[top:bottom, left:right] > 8).astype(np.uint8) * 255

    best_score = -1.0
    best_location = None
    for scale in NAVIGATION_TEMPLATE_SCALES:
        width = max(8, round(gray.shape[1] * scale))
        height = max(8, round(gray.shape[0] * scale))
        if width > search.shape[1] or height > search.shape[0]:
            continue
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(gray, (width, height), interpolation=interp)
        resized_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        response = cv2.matchTemplate(
            search, resized, cv2.TM_CCOEFF_NORMED, mask=resized_mask
        )
        # OpenCV can emit infinities for masked constant-color regions.
        response = np.nan_to_num(response, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, score, _, location = cv2.minMaxLoc(response)
        if float(score) > best_score:
            best_score = float(score)
            best_location = (x1 + location[0] + width // 2, y1 + location[1] + height // 2)

    if best_location is None or best_score < threshold:
        return BuilderBaseNavigationAssetDetection(
            "NOT_FOUND", max(0.0, best_score), best_location,
            f"{asset_name} below threshold {threshold:.2f} "
            f"(score={best_score:.4f}, location={best_location})",
        )
    return BuilderBaseNavigationAssetDetection(
        expected_state, best_score, best_location,
        f"{asset_name} matched at {best_location} (score={best_score:.4f})",
    )


def _collect_builder_base_loot_cart_after_pan(
    *,
    capture_frame_fn: Callable[[float], object],
    tap: Callable[[int, int], object],
    project_dir: str | Path | None,
    cancel_check: Callable[[], bool] | None,
    sleep: Callable[[float], None],
    logger: object,
) -> tuple[str, int, str]:
    """Collect the visible Builder Base Loot Cart before tapping the boat."""
    loot_cart_threshold = 0.70
    cart_assets = LOOT_CART_TEMPLATES
    best_scores = dict.fromkeys(cart_assets)

    def detector(
        asset: str,
        state: str,
        roi: tuple[int, int, int, int],
        threshold: float = 0.80,
    ):
        return lambda frame: _detect_navigation_asset(
            frame, asset_name=asset, expected_state=state,
            project_dir=project_dir, roi=roi, threshold=threshold,
        )

    def verify(
        asset: str,
        state: str,
        roi: tuple[int, int, int, int],
        timeout: float,
        threshold: float = 0.80,
    ):
        return _verify_two_frames(
            capture_frame_fn=capture_frame_fn,
            detector=detector(asset, state, roi, threshold),
            expected_state=state,
            timeout_seconds=timeout,
            poll_interval_seconds=0.5,
            cancel_check=cancel_check,
            sleep=sleep,
        )

    def detect_loot_cart(frame):
        detections = []
        for asset in cart_assets:
            detection = _detect_navigation_asset(
                frame,
                asset_name=asset,
                expected_state="LOOT_CART_FOUND",
                project_dir=project_dir,
                roi=LOOT_CART_ROI,
                threshold=loot_cart_threshold,
            )
            detections.append(detection)
            previous_score = best_scores[asset]
            if detection.state != "UNKNOWN" and (
                previous_score is None or detection.score > previous_score
            ):
                best_scores[asset] = detection.score
        matches = [
            detection
            for detection in detections
            if detection.state == "LOOT_CART_FOUND"
        ]
        if matches:
            return max(matches, key=lambda detection: detection.score)

        reasons = "; ".join(detection.reason for detection in detections)
        if any(detection.state == "UNKNOWN" for detection in detections):
            return BuilderBaseNavigationAssetDetection(
                "UNKNOWN", 0.0, None,
                f"Loot Cart template detection was inconclusive: {reasons}",
            )
        return BuilderBaseNavigationAssetDetection(
            "NOT_FOUND",
            max((detection.score for detection in detections), default=0.0),
            None,
            f"Neither Loot Cart template matched: {reasons}",
        )

    state, attempts, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=detect_loot_cart,
        expected_state="LOOT_CART_FOUND",
        timeout_seconds=10.0,
        poll_interval_seconds=0.5,
        cancel_check=cancel_check,
        sleep=sleep,
        minimum_capture_seconds=1.5,
    )
    score_summary = ", ".join(
        f"{asset}={score:.4f}" if score is not None else f"{asset}=unavailable"
        for asset, score in best_scores.items()
    )
    _safe_log(
        logger,
        f"[BB LOOT CART] Best scores across {attempts} verification frames "
        f"(threshold {loot_cart_threshold:.2f}): {score_summary}",
    )
    if state == "cancelled":
        return "cancelled", attempts, reason
    if state != "verified":
        _safe_log(logger, f"[BB LOOT CART] Cart not verified after pan; skipping collection: {reason}")
        return "skipped", attempts, reason

    if _cancelled(cancel_check):
        return "cancelled", attempts, "Cancellation requested before Loot Cart tap"
    cart = detect_loot_cart(capture_frame_fn(5.0))
    attempts += 1
    if cart.state != "LOOT_CART_FOUND" or cart.location is None:
        reason = f"Loot Cart did not match on the tap frame: {cart.reason}"
        _safe_log(logger, f"[BB LOOT CART] Skipping collection: {reason}")
        return "skipped", attempts, reason
    if _cancelled(cancel_check):
        return "cancelled", attempts, "Cancellation requested before Loot Cart tap"
    _safe_log(
        logger,
        f"[BB LOOT CART] Tapping verified cart at {cart.location}: {cart.reason}",
    )
    tap_result = tap(*cart.location)
    if tap_result is False or tap_result is None:
        return "failed", attempts, "Loot Cart tap was not confirmed"

    state, used, reason = verify(
        "loot_cart_collet.png", "LOOT_CART_COLLECT_FOUND", LOOT_CART_COLLECT_ROI, 10.0
    )
    attempts += used
    if state != "verified":
        return ("cancelled" if state == "cancelled" else "failed"), attempts, f"Loot Cart screen/Collect button not verified: {reason}"
    collect = detector("loot_cart_collet.png", "LOOT_CART_COLLECT_FOUND", LOOT_CART_COLLECT_ROI)(capture_frame_fn(5.0))
    attempts += 1
    if collect.location is None or _cancelled(cancel_check):
        return "cancelled" if _cancelled(cancel_check) else "failed", attempts, "Collect tap unavailable or cancelled"
    _safe_log(logger, f"[BB LOOT CART] Tapping Collect at {collect.location}")
    tap_result = tap(*collect.location)
    if tap_result is False or tap_result is None:
        return "failed", attempts, "Loot Cart Collect tap was not confirmed"

    state, used, reason = verify(
        "exit_loot_cart.png", "LOOT_CART_EXIT_FOUND", LOOT_CART_EXIT_ROI, 10.0
    )
    attempts += used
    if state != "verified":
        return ("cancelled" if state == "cancelled" else "failed"), attempts, f"Loot Cart exit button not verified: {reason}"
    exit_button = detector("exit_loot_cart.png", "LOOT_CART_EXIT_FOUND", LOOT_CART_EXIT_ROI)(capture_frame_fn(5.0))
    attempts += 1
    if exit_button.location is None or _cancelled(cancel_check):
        return "cancelled" if _cancelled(cancel_check) else "failed", attempts, "Exit tap unavailable or cancelled"
    _safe_log(logger, f"[BB LOOT CART] Closing collected Loot Cart at {exit_button.location}")
    tap_result = tap(*exit_button.location)
    if tap_result is False or tap_result is None:
        return "failed", attempts, "Loot Cart exit tap was not confirmed"

    state, used, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=lambda frame: detect_builder_base_home(frame, project_dir=project_dir),
        expected_state="BUILDER_BASE_HOME",
        timeout_seconds=10.0,
        poll_interval_seconds=0.5,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    attempts += used
    if state != "verified":
        return ("cancelled" if state == "cancelled" else "failed"), attempts, f"Builder Base home not confirmed after Loot Cart close: {reason}"
    _safe_log(logger, "[BB LOOT CART] Collection complete; Builder Base home verified")
    return "collected", attempts, "Loot Cart collected and closed"


def _verify_two_frames(
    *,
    capture_frame_fn: Callable[[float], object],
    detector: Callable[[object], object],
    expected_state: str,
    timeout_seconds: float,
    poll_interval_seconds: float,
    cancel_check: Callable[[], bool] | None,
    sleep: Callable[[float], None],
    minimum_capture_seconds: float = 0.0,
) -> tuple[str, int, str]:
    """Require two consecutive fresh positive frames within a bounded window."""
    deadline = time.monotonic() + timeout_seconds
    consecutive = 0
    attempts = 0
    last_reason = "No screenshot captured"

    while time.monotonic() < deadline:
        if _cancelled(cancel_check):
            return "cancelled", attempts, "Cancellation requested"

        remaining = deadline - time.monotonic()
        if remaining < minimum_capture_seconds:
            break
        try:
            frame = capture_frame_fn(max(0.1, min(5.0, remaining)))
            attempts += 1
            if frame is None:
                consecutive = 0
                last_reason = "Screenshot capture returned no frame"
            else:
                detected = detector(frame)
                positive = detected is True or (
                    getattr(detected, "state", None) == expected_state
                )

                if positive:
                    consecutive += 1
                    last_reason = "Positive detection"
                    if consecutive >= 2:
                        return "verified", attempts, last_reason
                else:
                    consecutive = 0
                    last_reason = getattr(
                        detected, "reason", "Expected screen not detected"
                    )
        except Exception as exc:
            consecutive = 0
            last_reason = f"Capture or detection error: {exc}"

        remaining = deadline - time.monotonic()
        if remaining > 0 and not _wait(
            min(poll_interval_seconds, remaining),
            cancel_check=cancel_check,
            sleep=sleep,
        ):
            return "cancelled", attempts, "Cancellation requested"

    return "timeout", attempts, last_reason


def navigate_to_builder_base(
    *,
    capture_frame_fn: Callable[[float], object],
    tap: Callable[[int, int], object],
    zoom_out: Callable[[], object],
    swipe_up: Callable[[], object],
    detect_home_village: Callable[[object], object] | None = None,
    detect_builder_base_home: Callable[[object], object] = detect_builder_base_home,
    cancel_check: Callable[[], bool] | None = None,
    project_dir: str | Path | None = None,
    verify_boat_fn: Callable[..., object] = verify_builder_base_boat,
    stage_timeout_seconds: float = 20.0,
    poll_interval_seconds: float = 1.0,
    settle_seconds: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
    logger: object = None,
) -> BuilderBaseNavigationResult:
    """
    Navigate from a verified Home Village to Builder Base.

    All device operations are injected by the caller. This module itself
    never invokes ADB, taps, captures screenshots, or performs recovery.
    The boat is tapped at most once.
    """
    total_attempts = 0
    boat_tapped = False

    def result(
        completed: bool,
        status: str,
        stage: str,
        reason: str,
    ) -> BuilderBaseNavigationResult:
        return BuilderBaseNavigationResult(
            completed=completed,
            status=status,
            stage=stage,
            boat_tapped=boat_tapped,
            attempts=total_attempts,
            reason=reason,
        )

    if stage_timeout_seconds <= 0 or poll_interval_seconds <= 0:
        return result(False, "failed", "validation", "Timeout values must be positive")

    if not callable(verify_boat_fn):
        return result(
            False, "failed", "validation",
            "Boat verification function is not callable",
        )

    if not callable(swipe_up):
        return result(
            False, "failed", "validation",
            "Builder Base boat reveal swipe callback is not callable",
        )

    home_detector = detect_home_village or detect_home_village_combined

    if _cancelled(cancel_check):
        return result(False, "cancelled", "startup", "Cancellation requested")

    _safe_log(
        logger,
        "[BB NAV] Verifying Home Village using Attack button + Town Hall profile",
    )

    # Initial Home Village verification: two consecutive fresh frames.
    state, attempts, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=home_detector,
        expected_state="HOME_VILLAGE_CANDIDATE",
        timeout_seconds=stage_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    total_attempts += attempts

    if state == "cancelled":
        return result(False, "cancelled", "verify_home_village", reason)
    if state != "verified":
        return result(False, "unknown", "verify_home_village", reason)

    if _cancelled(cancel_check):
        return result(False, "cancelled", "before_zoom", "Cancellation requested")

    # Use the existing shared zoom helper. Never substitute another zoom implementation.
    try:
        zoom_result = zoom_out()
        if zoom_result is False or zoom_result is None:
            return result(
                False, "failed", "zoom_out",
                "Shared zoom helper did not confirm command success",
            )
    except Exception as exc:
        return result(False, "failed", "zoom_out", f"Zoom helper failed: {exc}")

    if not _wait(
        settle_seconds, cancel_check=cancel_check, sleep=sleep
    ):
        return result(False, "cancelled", "after_zoom", "Cancelled after zoom")

    # Reconfirm Home Village after zoom before tapping the boat.
    state, attempts, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=home_detector,
        expected_state="HOME_VILLAGE_CANDIDATE",
        timeout_seconds=stage_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    total_attempts += attempts

    if state == "cancelled":
        return result(False, "cancelled", "verify_home_after_zoom", reason)
    if state != "verified":
        return result(False, "unknown", "verify_home_after_zoom", reason)

    if _cancelled(cancel_check):
        return result(False, "cancelled", "before_boat_detection", "Cancellation requested")

    # Reveal the boat with one upward swipe before looking for it.
    _safe_log(logger, "[BB NAV] Swiping up once to reveal the Builder Base boat")
    try:
        swipe_result = swipe_up()
        if swipe_result is False or swipe_result is None:
            return result(
                False, "failed", "swipe_up",
                "Builder Base boat reveal swipe was not confirmed",
            )
    except Exception as exc:
        return result(
            False, "failed", "swipe_up",
            f"Builder Base boat reveal swipe failed: {exc}",
        )

    if not _wait(settle_seconds, cancel_check=cancel_check, sleep=sleep):
        return result(False, "cancelled", "after_swipe_up", "Cancelled after boat reveal swipe")

    # Find and verify the boat from fresh screenshots.
    _safe_log(logger, "[BB NAV] Searching for a stable Builder Base boat position")

    try:
        production_template_path = (
            Path(project_dir) / BOAT_TEMPLATE_RELATIVE_PATH
            if project_dir is not None
            else None
        )

        boat_verification = verify_boat_fn(
            capture_frame_fn,
            project_dir=project_dir,
            template_path=production_template_path,
            timeout_seconds=stage_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            cancel_check=cancel_check,
            sleep=sleep,
            logger=logger,
        )
    except Exception as exc:
        return result(
            False, "unknown", "verify_boat",
            f"Boat verification failed safely: {exc}",
        )

    total_attempts += int(getattr(boat_verification, "attempts", 0) or 0)

    boat_state = getattr(boat_verification, "state", None)
    boat_coordinate = getattr(boat_verification, "location", None)
    _safe_log(
        logger,
        "[BB NAV] Boat verification "
        f"state={boat_state} attempts={getattr(boat_verification, 'attempts', 0)} "
        f"reason={getattr(boat_verification, 'reason', 'No diagnostic available')}",
    )

    if boat_state == "CANCELLED":
        return result(
            False, "cancelled", "verify_boat",
            getattr(boat_verification, "reason", "Cancellation requested"),
        )

    if (
        boat_state != "BOAT_VERIFIED"
        or not isinstance(boat_coordinate, tuple)
        or len(boat_coordinate) != 2
        or any(type(value) is not int for value in boat_coordinate)
        or not (0 <= boat_coordinate[0] < 1600)
        or not (0 <= boat_coordinate[1] < 900)
    ):
        return result(
            False, "unknown", "verify_boat",
            "Boat was not positively verified at a valid screen coordinate: "
            f"{getattr(boat_verification, 'reason', 'No diagnostic available')}",
        )

    if _cancelled(cancel_check):
        return result(False, "cancelled", "before_boat_tap", "Cancellation requested")

    # Exactly one tap at the verified boat position.
    try:
        tap_result = tap(*boat_coordinate)
        if tap_result is False or tap_result is None:
            return result(
                False, "failed", "boat_tap",
                "Boat tap command did not confirm success",
            )
        boat_tapped = True
    except Exception as exc:
        # The command may have reached the device even if its response failed.
        boat_tapped = True
        return result(
            False, "indeterminate", "boat_tap",
            f"Boat tap outcome is uncertain; no retry: {exc}",
        )

    _safe_log(
        logger,
        f"[BB NAV] Boat tapped once at {boat_coordinate}; verifying Builder Base",
    )

    state, attempts, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=detect_builder_base_home,
        expected_state="BUILDER_BASE_HOME",
        timeout_seconds=stage_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    total_attempts += attempts

    if state == "cancelled":
        return result(False, "indeterminate", "verify_builder_base_home", reason)
    if state != "verified":
        return result(
            False, "indeterminate", "verify_builder_base_home",
            f"Boat was tapped but Builder Base home was not confirmed: {reason}",
        )

    _safe_log(logger, "[BB NAV] Builder Base home verified")
    return result(
        True, "completed", "builder_base_home_verified",
        "Builder Base home confirmed by two consecutive fresh screenshots",
    )


def navigate_to_home_village(
    *,
    capture_frame_fn: Callable[[float], object],
    tap: Callable[[int, int], object],
    zoom_out: Callable[[], object],
    adb_command: Callable[..., object],
    detect_builder_base_home: Callable[[object], object] = detect_builder_base_home,
    detect_home_village: Callable[[object], object] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    project_dir: str | Path | None = None,
    verify_boat_fn: Callable[..., object] = verify_builder_base_boat,
    stage_timeout_seconds: float = 20.0,
    boat_verification_timeout_seconds: float = 30.0,
    poll_interval_seconds: float = 1.0,
    settle_seconds: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
    logger: object = None,
    collect_extras: bool = True,
    memu_return_boat_fallback: bool = False,
) -> BuilderBaseNavigationResult:
    """Return from Builder Base to Home Village using the verified boat."""

    total_attempts = 0
    boat_tapped = False

    def result(completed, status, stage, reason):
        return BuilderBaseNavigationResult(
            completed=completed,
            status=status,
            stage=stage,
            boat_tapped=boat_tapped,
            attempts=total_attempts,
            reason=reason,
        )

    if (
        stage_timeout_seconds <= 0
        or boat_verification_timeout_seconds <= 0
        or poll_interval_seconds <= 0
    ):
        return result(
            False, "failed", "validation",
            "Timeout values must be positive",
        )

    if not callable(verify_boat_fn):
        return result(
            False, "failed", "validation",
            "Boat verification function is not callable",
        )

    home_detector = detect_home_village or detect_home_village_combined

    if _cancelled(cancel_check):
        return result(False, "cancelled", "startup", "Cancellation requested")

    _safe_log(logger, "[BB RETURN NAV] Verifying Builder Base home")

    builder_home_frame = None

    def detect_and_keep_builder_home_frame(frame):
        nonlocal builder_home_frame
        builder_home_frame = frame
        return detect_builder_base_home(frame)

    state, attempts, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=detect_and_keep_builder_home_frame,
        expected_state="BUILDER_BASE_HOME",
        timeout_seconds=stage_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    total_attempts += attempts

    if state == "cancelled":
        return result(False, "cancelled", "verify_builder_base_home", reason)
    if state != "verified":
        return result(False, "unknown", "verify_builder_base_home", reason)

    if _cancelled(cancel_check):
        return result(False, "cancelled", "before_gestures", "Cancellation requested")

    # Reuse the second verified home frame. Camera movement and Clock Tower
    # activation do not deposit Elixir, so this reading applies after the pan.
    elixir_full = False
    if collect_extras:
        try:
            image = load_image(builder_home_frame, cv2.IMREAD_COLOR)
            if image is not None and image.shape[:2] == (900, 1600):
                elixir = measure_builder_base_resource_bar(image, "elixir")
                elixir_full = elixir.status == "FULL" and elixir.confidence > 0
        except (cv2.error, ValueError) as exc:
            _safe_log(logger, f"[BB LOOT CART] Elixir fullness could not be read: {exc}")

    try:
        run_builder_base_return_gestures(
            zoom_out_gesture=zoom_out,
            adb_command=adb_command,
            before_pan=lambda: activate_builder_base_clock_tower_before_return_pan(
                capture_frame_fn=capture_frame_fn,
                tap=tap,
                project_dir=project_dir,
                cancel_check=cancel_check,
                logger=logger,
                home_detector=detect_builder_base_home,
                sleep=sleep,
            ) if collect_extras else None,
            sleep=sleep,
            log=lambda message: _safe_log(logger, message),
            cancel_check=cancel_check,
            settle_seconds=settle_seconds,
        )
    except WorkflowCancelled as exc:
        return result(False, "cancelled", "return_gestures", str(exc))
    except Exception as exc:
        return result(False, "failed", "return_gestures", str(exc))

    # The Loot Cart and boat are revealed together by the downward pan. Collect
    # the cart first so its panel cannot cover or intercept the boat tap.
    if collect_extras and elixir_full:
        _safe_log(logger, "[BB LOOT CART] Elixir storage is full; skipping Loot Cart detection.")
    elif collect_extras:
        try:
            cart_status, cart_attempts, cart_reason = _collect_builder_base_loot_cart_after_pan(
                capture_frame_fn=capture_frame_fn,
                tap=tap,
                project_dir=project_dir,
                cancel_check=cancel_check,
                sleep=sleep,
                logger=logger,
            )
            total_attempts += cart_attempts
        except WorkflowCancelled as exc:
            return result(False, "cancelled", "loot_cart", str(exc))
        except Exception as exc:
            return result(False, "failed", "loot_cart", f"Loot Cart handling failed safely: {exc}")

        if cart_status in {"cancelled", "failed"}:
            return result(False, cart_status, "loot_cart", cart_reason)

    if _cancelled(cancel_check):
        return result(False, "cancelled", "after_gestures", "Cancellation requested")

    _safe_log(
        logger,
        "[BB RETURN NAV] Verifying boat after camera gestures "
        f"(up to {boat_verification_timeout_seconds:.0f}s)",
    )

    try:
        production_template_path = (
            Path(project_dir) / BOAT_TEMPLATE_RELATIVE_PATH
            if project_dir is not None
            else None
        )

        boat_verification = verify_boat_fn(
            capture_frame_fn,
            project_dir=project_dir,
            template_path=production_template_path,
            timeout_seconds=boat_verification_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            cancel_check=cancel_check,
            sleep=sleep,
            logger=logger,
            memu_return_fallback=memu_return_boat_fallback,
        )
    except Exception as exc:
        return result(
            False, "unknown", "verify_boat",
            f"Boat verification failed safely: {exc}",
        )

    total_attempts += int(getattr(boat_verification, "attempts", 0) or 0)

    boat_state = getattr(boat_verification, "state", None)
    boat_coordinate = getattr(boat_verification, "location", None)

    if boat_state == "CANCELLED":
        return result(
            False, "cancelled", "verify_boat",
            getattr(boat_verification, "reason", "Cancellation requested"),
        )

    if (
        boat_state != "BOAT_VERIFIED"
        or not isinstance(boat_coordinate, tuple)
        or len(boat_coordinate) != 2
        or any(type(value) is not int for value in boat_coordinate)
        or not (0 <= boat_coordinate[0] < 1600)
        or not (0 <= boat_coordinate[1] < 900)
    ):
        return result(
            False, "unknown", "verify_boat",
            "Boat was not positively verified at a valid screen coordinate: "
            f"{getattr(boat_verification, 'reason', 'No diagnostic available')}",
        )

    if _cancelled(cancel_check):
        return result(False, "cancelled", "before_boat_tap", "Cancellation requested")

    try:
        tap_result = tap(*boat_coordinate)
        if tap_result is False or tap_result is None:
            return result(
                False, "failed", "boat_tap",
                "Boat tap command did not confirm success",
            )
        boat_tapped = True
    except Exception as exc:
        boat_tapped = True
        return result(
            False, "indeterminate", "boat_tap",
            f"Boat tap outcome is uncertain; no retry: {exc}",
        )

    _safe_log(
        logger,
        f"[BB RETURN NAV] Boat tapped once at {boat_coordinate}; "
        "verifying Home Village",
    )

    state, attempts, reason = _verify_two_frames(
        capture_frame_fn=capture_frame_fn,
        detector=home_detector,
        expected_state="HOME_VILLAGE_CANDIDATE",
        timeout_seconds=stage_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        cancel_check=cancel_check,
        sleep=sleep,
    )
    total_attempts += attempts

    if state == "cancelled":
        return result(False, "indeterminate", "verify_home_village", reason)

    if state != "verified":
        return result(
            False, "indeterminate", "verify_home_village",
            f"Boat was tapped but Home Village was not confirmed: {reason}",
        )

    _safe_log(logger, "[BB RETURN NAV] Home Village verified")

    return result(
        True,
        "completed",
        "home_village_verified",
        "Home Village confirmed by two consecutive fresh screenshots",
    )





