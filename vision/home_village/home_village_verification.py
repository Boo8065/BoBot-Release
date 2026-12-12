from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from core.device.device_safety import require_device_interaction_enabled
from vision.common.detection import detect_attack_button
from vision.home_village.townhall_detection import detect_townhall_profile

MAX_STEP_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class VerificationResult:
    state: str
    attempts: int
    screenshot_path: str
    attack_state: str
    attack_score: float
    townhall_state: str
    townhall_level: int | None
    townhall_score: float
    reason: str
    elapsed_seconds: float
    screenshot_frame: object | None = None


def _capture(
    adb_path: str,
    device_id: str,
    destination: Path,
    timeout_seconds: float,
) -> None:
    require_device_interaction_enabled("ADB screenshot capture")
    if timeout_seconds <= 0:
        raise subprocess.TimeoutExpired([adb_path, "screencap"], timeout_seconds)
    result = subprocess.run(
        [adb_path, "-s", device_id, "exec-out", "screencap", "-p"],
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        timeout=timeout_seconds, check=False,
    )
    if result.returncode != 0 or not result.stdout.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError(
            f"ADB screenshot failed (exit={result.returncode}): "
            f"{result.stderr.decode(errors='replace')}"
        )
    destination.write_bytes(result.stdout)


def verify_home_village(
    adb_path: str,
    device_id: str,
    screenshot_dir: str | Path,
    timeout_seconds: float = MAX_STEP_TIMEOUT_SECONDS,
    poll_interval_seconds: float = 1.0,
    settle_seconds: float = 0.5,
    on_log: Callable[[str], None] = print,
    *,
    capture_fn: Callable[..., None] = _capture,
    capture_frame_fn: Callable[[float], object] | None = None,
    attack_detector: Callable = detect_attack_button,
    townhall_detector: Callable = detect_townhall_profile,
) -> VerificationResult:
    """Verify HV with AND logic and a single <=10-second step deadline.

    Success requires both independent visual indicators on two consecutive
    fresh screenshots. Timeout, capture error, or conflicting evidence returns
    UNKNOWN. Diagnostics reuse the last screenshot; no extra post-deadline ADB
    capture is attempted, because that would violate the deadline.
    """
    if timeout_seconds <= 0 or timeout_seconds > MAX_STEP_TIMEOUT_SECONDS:
        raise ValueError("timeout_seconds must be > 0 and <= 10 seconds")
    if poll_interval_seconds <= 0 or settle_seconds < 0:
        raise ValueError("poll interval must be positive and settle non-negative")

    out_dir = Path(screenshot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # Reserve time for result construction and final logging.
    deadline = started + timeout_seconds - min(0.25, timeout_seconds * 0.1)
    attempts = 0
    consecutive_both = 0
    last_path = ""
    last_frame = None
    last_attack_state, last_attack_score = "UNKNOWN", 0.0
    last_th_state, last_th_level, last_th_score = "UNKNOWN", None, 0.0
    last_reason = "No screenshot captured before deadline"

    def result(state: str, reason: str) -> VerificationResult:
        elapsed = time.monotonic() - started
        on_log(
            f"[HV VERIFY] state={state} attempts={attempts} "
            f"elapsed={elapsed:.3f}s reason={reason}"
        )
        return VerificationResult(
            state,
            attempts,
            last_path,
            last_attack_state,
            last_attack_score,
            last_th_state,
            last_th_level,
            last_th_score,
            reason,
            elapsed,
            last_frame,
        )

    settle = min(settle_seconds, max(0.0, deadline - time.monotonic()))
    if settle:
        time.sleep(settle)

    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        # Do not start an ADB capture unless there is enough time for it
        # to complete and leave room for final result construction.
        if remaining <= 0.75:
            last_reason = (
                "Overall verification deadline reached; insufficient time for "
                "another screenshot capture"
            )
            break
        attempts += 1
        remaining_capture = max(0.001, deadline - time.monotonic())
        try:
            if capture_frame_fn is not None:
                last_frame = capture_frame_fn(remaining_capture)
                last_path = ""
                detector_source = last_frame
                if last_frame is None:
                    raise RuntimeError("In-memory screenshot capture returned no frame")
            else:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                last_path = str(out_dir / f"hv_verify_{stamp}.png")
                last_frame = None
                capture_fn(
                    adb_path,
                    device_id,
                    Path(last_path),
                    remaining_capture,
                )
                detector_source = last_path
        except (subprocess.TimeoutExpired, OSError, RuntimeError, ValueError) as exc:
            last_reason = f"Screenshot capture failed or exceeded deadline: {exc}"
            on_log(f"[HV VERIFY] {last_reason}")
            return result("UNKNOWN", last_reason)

        if time.monotonic() >= deadline:
            last_reason = "Deadline reached during screenshot capture"
            return result("UNKNOWN", last_reason)
        try:
            attack = attack_detector(detector_source)
            townhall = townhall_detector(detector_source)
        except Exception as exc:
            last_reason = f"Detector error: {type(exc).__name__}: {exc}"
            return result("UNKNOWN", last_reason)

        last_attack_state, last_attack_score = attack.state, float(attack.score)
        last_th_state, last_th_level, last_th_score = (
            townhall.state,
            townhall.level,
            float(townhall.score),
        )
        attack_ok = attack.state == "HOME_VILLAGE_CANDIDATE"
        townhall_ok = townhall.state == "TOWN_HALL_PROFILE_CANDIDATE"
        both_ok = attack_ok and townhall_ok
        on_log(
            f"[HV VERIFY] attempt={attempts} attack={attack.state} "
            f"({attack.score:.3f}) "
            f"townhall={townhall.state} level={townhall.level} "
            f"({townhall.score:.3f})"
        )
        if both_ok:
            consecutive_both += 1
        else:
            consecutive_both = 0
        if consecutive_both >= 2:
            return result(
                "HOME_VILLAGE_CANDIDATE",
                "Both independent indicators matched on two consecutive "
                "fresh screenshots",
            )
        if time.monotonic() >= deadline:
            break
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(poll_interval_seconds, remaining))

    if not last_reason.startswith("Overall verification deadline reached"):
        last_reason = (
            "Overall verification deadline reached without two consecutive "
            "matches from both indicators; stop workflow and use bounded recovery"
        )
    return result("UNKNOWN", last_reason)
