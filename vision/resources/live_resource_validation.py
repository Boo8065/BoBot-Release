from __future__ import annotations

import queue
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2

from vision.common.image_input import load_image
from vision.home_village.home_village_verification import _capture
from vision.resources.resource_bar_detection import (
    ResourceBarDetection,
    detect_resource_bars,
)
from vision.resources.resource_detection import (
    RESOURCE_LIMITS,
    detect_hv_resource_markers,
    select_collection_candidates,
)

MAX_STEP_TIMEOUT_SECONDS = 10.0


def _run_hud_diagnostic(
    detector_fn: Callable,
    screenshot_path: str | Path,
    timeout_seconds: float,
) -> tuple[ResourceBarDetection | None, str | None]:
    """Run optional HUD measurement without blocking past its time budget."""
    if timeout_seconds <= 0:
        return None, "Skipped: no time remaining for HUD diagnostic"

    results = queue.Queue(maxsize=1)

    def worker():
        try:
            results.put((detector_fn(screenshot_path), None))
        except Exception as exc:
            results.put((None, f"{type(exc).__name__}: {exc}"))

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout_seconds)

    if thread.is_alive():
        return None, "HUD diagnostic timed out; collection validation preserved"

    try:
        return results.get_nowait()
    except queue.Empty:
        return None, "HUD diagnostic ended without a result"


@dataclass(frozen=True)
class LiveResourceValidationResult:
    success: bool
    screenshot_path: str
    preview_path: str
    detected_counts: dict[str, int]
    selected_counts: dict[str, int]
    targets: tuple
    elapsed_seconds: float
    reason: str
    hud_detection: ResourceBarDetection | None = None
    hud_detection_error: str | None = None
    screenshot_frame: object | None = None
    preview_frame: object | None = None


def validate_live_resources(
    adb_path: str,
    device_id: str,
    output_dir: str | Path,
    *,
    home_village_verified: bool,
    timeout_seconds: float = MAX_STEP_TIMEOUT_SECONDS,
    capture_fn: Callable = _capture,
    capture_frame_fn: Callable[[float], object] | None = None,
    detector_fn: Callable = detect_hv_resource_markers,
    hud_detector_fn: Callable = detect_resource_bars,
) -> LiveResourceValidationResult:
    """Capture and preview live HV resource icons. This function never taps."""
    if timeout_seconds <= 0 or timeout_seconds > MAX_STEP_TIMEOUT_SECONDS:
        raise ValueError("timeout_seconds must be > 0 and <= 10 seconds")

    started = time.monotonic()
    out_dir = Path(output_dir)
    empty_counts = {resource: 0 for resource in RESOURCE_LIMITS}

    def failure(reason: str, screenshot: str = "", preview: str = "",
                counts: dict | None = None, selected: dict | None = None,
                targets: tuple = ()) -> LiveResourceValidationResult:
        return LiveResourceValidationResult(
            False, screenshot, preview,
            counts if counts is not None else dict(empty_counts),
            selected if selected is not None else dict(empty_counts),
            targets, time.monotonic() - started, reason,
        )

    if not home_village_verified:
        return failure("Home Village is not verified; live resource validation refused")

    deadline = started + timeout_seconds
    hud_detection = None
    hud_detection_error = None
    screenshot_frame = None
    preview_frame = None
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        screenshot_path = out_dir / f"hv_resources_{stamp}.png"
        preview_path = out_dir / f"hv_resources_preview_{stamp}.png"

        remaining = deadline - time.monotonic()
        if remaining <= 0.1:
            return failure("Insufficient time remaining to capture screenshot")

        if capture_frame_fn is not None:
            screenshot_frame = capture_frame_fn(remaining)
            if screenshot_frame is None:
                return failure("In-memory screenshot capture returned no frame")
            image = load_image(screenshot_frame, cv2.IMREAD_COLOR)
            detector_source = screenshot_frame
            result_screenshot_path = ""
        else:
            capture_fn(adb_path, device_id, screenshot_path, remaining)
            image = load_image(screenshot_path, cv2.IMREAD_COLOR)
            detector_source = screenshot_path
            result_screenshot_path = str(screenshot_path)

        if time.monotonic() >= deadline:
            return failure("Timeout after screenshot capture", result_screenshot_path)

        if image is None:
            return failure("Captured screenshot is missing or unreadable",
                           result_screenshot_path)

        detection = detector_fn(detector_source)

        if time.monotonic() >= deadline:
            return failure("Validation exceeded the 10-second deadline",
                           result_screenshot_path)

        selected = select_collection_candidates(detection)
        selected_counts = {
            resource: sum(target.resource == resource for target in selected)
            for resource in RESOURCE_LIMITS
        }

        colors = {
            "gold": (0, 215, 255),
            "elixir": (255, 0, 255),
            "dark_elixir": (255, 100, 0),
        }

        preview_frame = image.copy()
        for target in detection.targets:
            color = colors[target.resource]
            x1, y1 = target.x, target.y
            x2, y2 = x1 + target.width, y1 + target.height
            cv2.rectangle(preview_frame, (x1, y1), (x2, y2), color, 2)
            label = f"{target.resource} {target.score:.2f} tap={target.tap_point}"
            cv2.putText(
                preview_frame, label, (x1, max(18, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )

        if time.monotonic() >= deadline:
            return failure("Validation exceeded the 10-second deadline",
                           result_screenshot_path)

        result_preview_path = ""
        if capture_frame_fn is None:
            if not cv2.imwrite(str(preview_path), preview_frame):
                return failure("Failed to save annotated preview",
                               result_screenshot_path)
            result_preview_path = str(preview_path)

        if time.monotonic() > deadline:
            return failure("Validation exceeded the 10-second deadline",
                           result_screenshot_path, result_preview_path)

        # Best-effort diagnostic: it cannot change collection selection or
        # convert a successful collection validation into a failure.
        remaining = max(0.0, deadline - time.monotonic())
        hud_detection, hud_detection_error = _run_hud_diagnostic(
            hud_detector_fn, detector_source, remaining
        )

        counts = {
            resource: int(detection.counts.get(resource, 0))
            for resource in RESOURCE_LIMITS
        }
        return LiveResourceValidationResult(
            True, result_screenshot_path, result_preview_path,
            counts, selected_counts, tuple(selected),
            time.monotonic() - started,
            (
                "Fresh screenshot captured; resource markers measured; "
                "HUD diagnostic completed; read-only"
                if hud_detection is not None
                else "Fresh screenshot captured; resource markers measured; "
                     "HUD diagnostic unavailable; read-only"
            ),
            hud_detection,
            hud_detection_error,
            screenshot_frame,
            preview_frame,
        )

    except (subprocess.TimeoutExpired, OSError, RuntimeError, ValueError) as exc:
        return failure(f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        return failure(f"Unexpected validation error: {type(exc).__name__}: {exc}")
