"""Read in-game labels with the built-in Windows OCR engine."""

import base64
import json
import subprocess
from pathlib import Path

import cv2


def read_lines(frame):
    encoded, png = cv2.imencode(".png", frame)
    if not encoded:
        raise RuntimeError("Could not encode the account screenshot for OCR.")
    script = Path(__file__).with_name("read_windows_ocr.ps1").read_text(encoding="utf-8")
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            input=base64.b64encode(png).decode("ascii"),
            capture_output=True, encoding="utf-8", timeout=15, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise RuntimeError("Windows OCR could not read account names. Check installed Windows OCR languages.") from exc
