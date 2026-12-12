from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2

from vision.common.image_input import load_image


BOAT_TEMPLATE_RELATIVE_PATH = (
    Path("assets")
    / "builder_base"
    / "Navigation"
    / "boat_template_clean.png"
)
ALTERNATE_BOAT_TEMPLATE = BOAT_TEMPLATE_RELATIVE_PATH.with_name("boat_template_shared.png")
# Backward-compatible name for tooling that used the MEmu-specific constant.
MEMU_RETURN_BOAT_TEMPLATE = ALTERNATE_BOAT_TEMPLATE

BOAT_SEARCH_ROI = (1100, 80, 1500, 550)
BOAT_MATCH_THRESHOLD = 0.65
BOAT_REVEALED_SEARCH_ROI = (220, 520, 620, 860)
BOAT_REVEALED_MATCH_THRESHOLD = 0.50
BOAT_MATCH_SCALES = (0.80, 0.90, 1.00, 1.10, 1.20)
BOAT_MAX_CENTER_DISTANCE = 25.0


@dataclass(frozen=True)
class BuilderBaseBoatDetection:
    state: str
    score: float
    location: tuple[int, int] | None
    reason: str


@dataclass(frozen=True)
class BuilderBaseBoatVerification:
    state: str
    location: tuple[int, int] | None
    attempts: int
    reason: str


def detect_builder_base_boat(
    screenshot: object,
    *,
    project_dir: str | Path | None = None,
    template_path: str | Path | None = None,
    roi: tuple[int, int, int, int] = BOAT_SEARCH_ROI,
    threshold: float = BOAT_MATCH_THRESHOLD,
    scales: tuple[float, ...] = BOAT_MATCH_SCALES,
    search_revealed: bool = True,
) -> BuilderBaseBoatDetection:
    """Detect the Builder Base boat in one screenshot; never performs device actions."""
    try:
        if project_dir is None:
            project_dir = Path(__file__).resolve().parents[2]
        else:
            project_dir = Path(project_dir)

        if template_path is None:
            template_path = project_dir / BOAT_TEMPLATE_RELATIVE_PATH
        else:
            template_path = Path(template_path)

        if (
            not isinstance(roi, tuple)
            or len(roi) != 4
            or any(type(value) is not int for value in roi)
        ):
            return BuilderBaseBoatDetection(
                "UNKNOWN", 0.0, None, "Invalid search ROI"
            )

        x1, y1, x2, y2 = roi
        if not (0 <= x1 < x2 <= 1600 and 0 <= y1 < y2 <= 900):
            return BuilderBaseBoatDetection(
                "UNKNOWN", 0.0, None, "Search ROI is outside the 1600x900 screen"
            )

        if not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
            return BuilderBaseBoatDetection(
                "UNKNOWN", 0.0, None, "Invalid match threshold"
            )

        if not scales or any(
            not isinstance(scale, (int, float)) or scale <= 0
            for scale in scales
        ):
            return BuilderBaseBoatDetection(
                "UNKNOWN", 0.0, None, "Invalid template scales"
            )

        screen = load_image(screenshot, cv2.IMREAD_GRAYSCALE)
        if screen is None:
            return BuilderBaseBoatDetection(
                "UNKNOWN", 0.0, None, "Screenshot could not be loaded"
            )

        height, width = screen.shape[:2]
        if (width, height) != (1600, 900):
            return BuilderBaseBoatDetection(
                "UNKNOWN",
                0.0,
                None,
                f"Unexpected screenshot size {width}x{height}; expected 1600x900",
            )

        template = load_image(template_path, cv2.IMREAD_GRAYSCALE)
        if template is None:
            return BuilderBaseBoatDetection(
                "UNKNOWN",
                0.0,
                None,
                f"Missing or unreadable boat template: {template_path}",
            )

        roi_image = screen[y1:y2, x1:x2]
        template_height, template_width = template.shape[:2]

        if template_height == 0 or template_width == 0:
            return BuilderBaseBoatDetection(
                "UNKNOWN", 0.0, None, "Boat template is empty"
            )

        best_score = -1.0
        best_location = None

        for scale in scales:
            scaled_width = max(1, round(template_width * scale))
            scaled_height = max(1, round(template_height * scale))

            if (
                scaled_width > roi_image.shape[1]
                or scaled_height > roi_image.shape[0]
            ):
                continue

            interpolation = (
                cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
            )
            scaled_template = cv2.resize(
                template,
                (scaled_width, scaled_height),
                interpolation=interpolation,
            )

            if scaled_template.std() < 1e-6:
                continue

            match = cv2.matchTemplate(
                roi_image,
                scaled_template,
                cv2.TM_CCOEFF_NORMED,
            )
            _, score, _, location = cv2.minMaxLoc(match)
            score = float(score)

            if score > best_score:
                best_score = score
                best_location = (
                    int(location[0]),
                    int(location[1]),
                    scaled_width,
                    scaled_height,
                )

        if best_location is None:
            return BuilderBaseBoatDetection(
                "UNKNOWN", 0.0, None, "No valid template match could be computed"
            )

        match_x, match_y, match_width, match_height = best_location
        center = (
            x1 + match_x + match_width // 2,
            y1 + match_y + match_height // 2,
        )

        if best_score >= threshold:
            detection = BuilderBaseBoatDetection(
                "BOAT_CANDIDATE",
                best_score,
                center,
                f"Boat template matched ({best_score:.4f})",
            )
        else:
            detection = BuilderBaseBoatDetection(
                "UNKNOWN",
                best_score,
                center,
                f"Boat score {best_score:.4f} below threshold {threshold:.2f}",
            )

        # After the Home Village pan, this account's boat is in the lower-left.
        # Keep the established upper-right search for existing captures, then
        # try the calibrated lower-left region only for the production default.
        if search_revealed and roi == BOAT_SEARCH_ROI and threshold == BOAT_MATCH_THRESHOLD:
            revealed_detection = detect_builder_base_boat(
                screenshot,
                project_dir=project_dir,
                template_path=template_path,
                roi=BOAT_REVEALED_SEARCH_ROI,
                threshold=BOAT_REVEALED_MATCH_THRESHOLD,
                scales=scales,
            )
            if (
                revealed_detection.state == "BOAT_CANDIDATE"
                and (
                    detection.state != "BOAT_CANDIDATE"
                    or revealed_detection.score > detection.score
                )
            ):
                return revealed_detection

        return detection

    except Exception as exc:
        return BuilderBaseBoatDetection(
            "UNKNOWN", 0.0, None, f"Boat detection error: {exc}"
        )


def verify_builder_base_boat(
    capture_frame_fn: Callable[[float], object],
    *,
    project_dir: str | Path | None = None,
    template_path: str | Path | None = None,
    timeout_seconds: float = 10.0,
    poll_interval_seconds: float = 0.5,
    max_center_distance: float = BOAT_MAX_CENTER_DISTANCE,
    cancel_check: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    logger: object = None,
    memu_return_fallback: bool = False,
) -> BuilderBaseBoatVerification:
    """Require two consecutive fresh boat detections at a stable position.

    The shared boat template is tried as a general fallback whenever the
    primary template does not match, regardless of emulator vendor.
    """
    attempts = 0
    capture_attempts = 0
    consecutive = 0
    anchor = None
    anchor_uses_fallback = False
    last_reason = "No screenshot captured"

    if timeout_seconds <= 0 or poll_interval_seconds <= 0:
        return BuilderBaseBoatVerification(
            "UNKNOWN", None, attempts, "Timeout values must be positive"
        )

    if max_center_distance < 0:
        return BuilderBaseBoatVerification(
            "UNKNOWN", None, attempts, "Maximum center distance cannot be negative"
        )

    def cancelled() -> bool:
        if cancel_check is None:
            return False
        try:
            return bool(cancel_check())
        except Exception:
            return True

    def log(message: str) -> None:
        try:
            if callable(logger):
                logger(message)
            elif logger is not None:
                logger.info("%s", message)
        except Exception:
            pass

    deadline = time.monotonic() + timeout_seconds

    while time.monotonic() < deadline:
        if cancelled():
            return BuilderBaseBoatVerification(
                "CANCELLED", None, attempts, "Cancellation requested"
            )

        remaining = deadline - time.monotonic()
        capture_attempts += 1
        capture_timeout = max(0.1, min(5.0, remaining))

        try:
            frame = capture_frame_fn(capture_timeout)
            attempts += 1

            detection = detect_builder_base_boat(
                frame,
                project_dir=project_dir,
                template_path=template_path,
            )
            used_fallback = False
            if detection.state != "BOAT_CANDIDATE":
                root = Path(project_dir) if project_dir is not None else Path(__file__).resolve().parents[2]
                fallback = detect_builder_base_boat(
                    frame,
                    template_path=root / ALTERNATE_BOAT_TEMPLATE,
                )
                log(
                    f"[BB BOAT] Alternate-template fallback: state={fallback.state} "
                    f"score={fallback.score:.4f} location={fallback.location} ({fallback.reason})"
                )
                if fallback.state == "BOAT_CANDIDATE":
                    detection = fallback
                    used_fallback = True
            log(
                f"[BB BOAT] attempt={capture_attempts} state={detection.state} "
                f"score={detection.score:.4f} location={detection.location} "
                f"reason={detection.reason}"
            )

            if (
                detection.state == "BOAT_CANDIDATE"
                and detection.location is not None
            ):
                current = detection.location

                if anchor is None or anchor_uses_fallback != used_fallback:
                    anchor = current
                    anchor_uses_fallback = used_fallback
                    consecutive = 1
                else:
                    distance = (
                        (current[0] - anchor[0]) ** 2
                        + (current[1] - anchor[1]) ** 2
                    ) ** 0.5

                    if distance <= max_center_distance:
                        consecutive += 1
                    else:
                        anchor = current
                        consecutive = 1

                last_reason = (
                    f"Boat candidate {detection.score:.4f} "
                    f"at {current}; confirmations={consecutive}"
                )

                if consecutive >= 2:
                    log(f"[BB BOAT] Position verified at {current}")
                    return BuilderBaseBoatVerification(
                        "BOAT_VERIFIED",
                        current,
                        attempts,
                        "Boat detected in two consecutive fresh frames "
                        "within the allowed position tolerance",
                    )
            else:
                consecutive = 0
                anchor = None
                last_reason = detection.reason

        except Exception as exc:
            consecutive = 0
            anchor = None
            last_reason = f"Capture or detection error: {exc}"
            log(
                f"[BB BOAT] attempt={capture_attempts} capture failed "
                f"(timeout={capture_timeout:.2f}s): {type(exc).__name__}: {exc}"
            )

        remaining = deadline - time.monotonic()
        if remaining > 0:
            if cancelled():
                return BuilderBaseBoatVerification(
                    "CANCELLED", None, attempts, "Cancellation requested"
                )
            sleep(min(poll_interval_seconds, remaining))

    log(
        f"[BB BOAT] Verification expired after {timeout_seconds:.1f}s; "
        f"capture_attempts={capture_attempts} successful_captures={attempts}; "
        f"last_reason={last_reason}"
    )
    return BuilderBaseBoatVerification("UNKNOWN", None, attempts, last_reason)
