"""Binary ADB screenshot capture and optional diagnostic persistence."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from core.device.device_safety import require_device_interaction_enabled

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def capture_screenshot_frame(
    adb_path: str,
    device_id: str,
    timeout_seconds: float = 10.0,
) -> np.ndarray:
    """Capture an Android screenshot directly into RAM as a BGR frame."""
    require_device_interaction_enabled("ADB screenshot capture")
    if timeout_seconds <= 0:
        raise subprocess.TimeoutExpired([adb_path, "screencap"], timeout_seconds)

    result = subprocess.run(
        [str(adb_path), "-s", str(device_id), "exec-out", "screencap", "-p"],
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
    )
    if result.returncode != 0 or not result.stdout.startswith(PNG_SIGNATURE):
        detail = result.stderr.decode(errors="replace").strip()
        raise RuntimeError(
            f"ADB screenshot failed (exit={result.returncode}): {detail}"
        )

    encoded = np.frombuffer(result.stdout, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise RuntimeError("ADB returned PNG data that OpenCV could not decode")
    return frame


def save_screenshot_diagnostic(
    frame: np.ndarray,
    destination: str | Path,
) -> Path:
    """Persist a frame only when a diagnostic artifact is explicitly needed."""
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("A non-empty OpenCV frame is required")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Could not save screenshot diagnostic: {path}")
    return path
