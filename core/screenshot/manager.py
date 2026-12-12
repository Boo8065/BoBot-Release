"""Centralized in-memory screenshot lifecycle management."""
from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np

from core.device.device_safety import require_device_interaction_enabled


class ScreenshotManager:
    """Coordinate fresh RAM captures and ownership of the current frame."""

    def __init__(
        self,
        capture_fn: Callable,
        *,
        debug_saver=None,
    ) -> None:
        if not callable(capture_fn):
            raise TypeError("capture_fn must be callable")

        self._capture_fn = capture_fn
        self._debug_saver = debug_saver
        self._current_frame: np.ndarray | None = None
        self._frame_id = 0
        self._captured_at: datetime | None = None

    @staticmethod
    def _validate_frame(frame: object) -> np.ndarray:
        if not isinstance(frame, np.ndarray):
            raise TypeError("Screenshot capture must return a NumPy array")

        if frame.size == 0:
            raise ValueError("Screenshot frame must not be empty")

        if frame.dtype != np.uint8:
            raise ValueError("Screenshot frame must use uint8 pixels")

        if frame.ndim not in (2, 3):
            raise ValueError("Screenshot frame must be a 2D or 3D image")

        if frame.ndim == 3 and frame.shape[2] not in (3, 4):
            raise ValueError("Screenshot frame must have 3 or 4 channels")

        return frame

    def capture(
        self,
        label: str = "screen",
        timeout_seconds: float = 10.0,
    ) -> np.ndarray:
        """Capture a fresh frame; never fall back to an older frame."""
        require_device_interaction_enabled("Screenshot manager capture")

        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

        # Invalidate the previous frame before attempting a new capture.
        # Existing consumers retain their own references to the old frame.
        self.invalidate()

        # Capture into a local variable first. Failed captures leave no
        # current frame available.
        frame = self._validate_frame(
            self._capture_fn(
                label,
                timeout_seconds=timeout_seconds,
            )
        )

        self._frame_id += 1
        self._current_frame = frame
        self._captured_at = datetime.now(UTC)
        return frame

    def get_current(self) -> np.ndarray:
        """Return the current valid frame without performing another capture."""
        if self._current_frame is None:
            raise RuntimeError("No current screenshot frame is available")
        return self._current_frame

    @property
    def frame_id(self) -> int | None:
        """Return the current frame ID, or None when no frame is available."""
        return self._frame_id if self._current_frame is not None else None

    @property
    def captured_at(self) -> datetime | None:
        """Return the current frame's UTC capture timestamp."""
        return self._captured_at

    def invalidate(self) -> None:
        """Make the current frame unavailable after a screen transition."""
        self._current_frame = None
        self._captured_at = None

    def release(self) -> None:
        """Release the manager's reference without affecting other consumers."""
        self.invalidate()

    def save_diagnostic(self, destination, reason: str):
        """Explicitly save the current frame as diagnostic evidence."""
        if self._debug_saver is None:
            raise RuntimeError("No screenshot diagnostic saver is configured")

        if not reason or not reason.strip():
            raise ValueError("A diagnostic reason is required")

        return self._debug_saver.save(
            self.get_current(),
            destination,
            reason=reason,
        )
