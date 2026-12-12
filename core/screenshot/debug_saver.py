"""Explicit persistence of screenshot frames for diagnostics."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from core.screenshot.screenshot_capture import save_screenshot_diagnostic


class ScreenshotDebugSaver:
    """Save screenshot frames only when diagnostic persistence is requested."""

    def __init__(self, logger: Any = None) -> None:
        self._logger = logger

    def save(
        self,
        frame: np.ndarray,
        destination: str | Path,
        *,
        reason: str,
    ) -> Path:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A diagnostic reason is required")

        path = save_screenshot_diagnostic(frame, destination)

        if self._logger is not None:
            self._logger.info(
                "[SCREENSHOT DIAGNOSTIC] Saved: %s | Reason: %s",
                path,
                reason.strip(),
            )

        return path
