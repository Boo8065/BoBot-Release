"""Read in-game labels with the built-in Windows OCR engine."""

import base64
import json
import math
import subprocess
from pathlib import Path

import cv2


def read_lines(frame, *, timeout_seconds=15.0):
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise TimeoutError("The Windows OCR deadline expired before OCR started.")
    encoded, png = cv2.imencode(".png", frame)
    if not encoded:
        raise RuntimeError("Could not encode the account screenshot for OCR.")
    script = Path(__file__).with_name("read_windows_ocr.ps1").read_text(encoding="utf-8")
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            input=base64.b64encode(png).decode("ascii"),
            capture_output=True, encoding="utf-8", timeout=timeout_seconds, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Windows OCR exceeded the remaining account verification time.") from exc
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError("Windows OCR could not read account names. Check installed Windows OCR languages.") from exc
