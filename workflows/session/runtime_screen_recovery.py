"""Runtime screen uncertainty handling shared by production callbacks."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable

from core.runtime.lifecycle import ScreenRecoveryRequired, WorkflowCancelled


class RuntimeScreenRecovery:
    """Coordinate gameplay blocking, verification retries, and recovery evidence."""

    def __init__(
        self,
        *,
        screen_monitor,
        verify_home_village: Callable[..., object],
        adb_path: str | Path,
        device: str,
        screenshots_dir: str | Path,
        screenshot_debug_saver,
        shutdown_event,
        home_village_state: str,
        logger: object = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.screen_monitor = screen_monitor
        self.verify_home_village = verify_home_village
        self.adb_path = str(adb_path)
        self.device = device
        self.screenshots_dir = Path(screenshots_dir)
        self.screenshot_debug_saver = screenshot_debug_saver
        self.shutdown_event = shutdown_event
        self.home_village_state = home_village_state
        self.logger = logger if logger is not None else logging
        self.sleep = sleep
        self.latest_result = None

    def observe(
        self,
        status,
        *,
        workflow,
        operation,
        observed_screen=None,
        reason="",
        uncertainty_elapsed_before_seconds=0.0,
    ):
        observation_kwargs = {
            "workflow": workflow,
            "operation": operation,
            "observed_screen": observed_screen,
            "reason": reason,
        }
        if uncertainty_elapsed_before_seconds > 0:
            observation_kwargs["uncertainty_elapsed_before_seconds"] = (
                uncertainty_elapsed_before_seconds
            )

        result = self.screen_monitor.observe(status, **observation_kwargs)
        self.latest_result = result
        return result

    def require_gameplay_allowed(self, operation):
        result = self.latest_result

        if result is None:
            raise RuntimeError(
                f"Gameplay blocked before {operation}: "
                "no screen-monitor observation is available."
            )

        if result.recovery_required or self.screen_monitor.recovery_latched:
            status = getattr(result.status, "value", str(result.status))
            raise ScreenRecoveryRequired(
                f"Screen-monitor recovery required before {operation}: "
                f"status={status}, "
                f"workflow={result.workflow}, "
                f"monitor_operation={result.operation}, "
                f"reason={result.reason}."
            )

        if result.block_gameplay:
            status = getattr(result.status, "value", str(result.status))
            raise RuntimeError(
                f"Gameplay blocked before {operation}: "
                f"status={status}, "
                f"workflow={result.workflow}, "
                f"monitor_operation={result.operation}, "
                f"reason={result.reason}, "
                f"recovery_required={result.recovery_required}."
            )

        return result

    def request_home_village_recovery(
        self,
        result,
        *,
        workflow,
        operation,
        capture_frame_fn,
    ):
        """Retry fresh verification through the 60-second recovery window."""
        current_result = result
        reason = str(
            getattr(current_result, "reason", "")
            or "Home Village verification returned UNKNOWN"
        )
        monitor_result = self.observe(
            "unknown",
            workflow=workflow,
            operation=operation,
            reason=reason,
            uncertainty_elapsed_before_seconds=max(
                0.0,
                float(getattr(current_result, "elapsed_seconds", 0.0) or 0.0),
            ),
        )

        while not monitor_result.recovery_required:
            if self.shutdown_event.is_set():
                raise WorkflowCancelled(
                    "Console Ctrl+C during runtime Home Village verification"
                )

            elapsed = monitor_result.uncertainty_elapsed_seconds or 0.0
            remaining = max(0.0, 60.0 - elapsed)
            if remaining <= 1.0:
                if remaining > 0.0:
                    self.sleep(remaining)
                monitor_result = self.observe(
                    "unknown",
                    workflow=workflow,
                    operation=operation,
                    reason=reason,
                )
                break

            retry_timeout = min(10.0, remaining)
            current_result = self.verify_home_village(
                self.adb_path,
                self.device,
                self.screenshots_dir,
                timeout_seconds=retry_timeout,
                poll_interval_seconds=1,
                settle_seconds=min(0.5, retry_timeout),
                on_log=lambda message: self.logger.info("%s", message),
                capture_frame_fn=capture_frame_fn,
            )

            if current_result.state == self.home_village_state:
                self.observe(
                    "recognized",
                    workflow=workflow,
                    operation=operation,
                    observed_screen=self.home_village_state,
                    reason=(
                        "Home Village positively verified during the "
                        "continuous uncertainty window."
                    ),
                )
                self.logger.info(
                    "[SCREEN MONITOR] Home Village recognition recovered "
                    "before the 60-second threshold; no restart required."
                )
                return current_result

            reason = str(
                getattr(current_result, "reason", "")
                or "Home Village verification remains UNKNOWN"
            )
            monitor_result = self.observe(
                "unknown",
                workflow=workflow,
                operation=operation,
                reason=reason,
            )
            if not monitor_result.recovery_required:
                # A failed capture may return immediately; avoid a tight loop.
                self.sleep(min(
                    1.0,
                    max(
                        0.0,
                        60.0 - (
                            monitor_result.uncertainty_elapsed_seconds or 0.0
                        ),
                    ),
                ))

        if current_result is not None:
            frame = getattr(current_result, "screenshot_frame", None)
            if frame is not None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                destination = (
                    self.screenshots_dir
                    / "debug"
                    / f"runtime_unknown_{timestamp}_{uuid.uuid4().hex}.png"
                )
                try:
                    self.screenshot_debug_saver.save(
                        frame,
                        destination,
                        reason=(
                            "Runtime Home Village uncertainty reached "
                            f"60 seconds: workflow={workflow}, "
                            f"operation={operation}, reason={reason}"
                        ),
                    )
                except Exception:
                    self.logger.exception(
                        "[SCREENSHOT DIAGNOSTIC] Could not save the "
                        "60-second runtime UNKNOWN frame; recovery "
                        "will still proceed."
                    )
            else:
                self.logger.error(
                    "[SCREENSHOT DIAGNOSTIC] No retained frame was "
                    "available at the 60-second recovery threshold: "
                    "workflow=%s operation=%s",
                    workflow,
                    operation,
                )

        if not self.screen_monitor.recovery_latched:
            raise RuntimeError(
                "Runtime Home Village verification ended without "
                "reaching the screen-monitor recovery threshold."
            )

        raise ScreenRecoveryRequired(
            "Home Village remained unrecognized for at least 60 seconds: "
            f"workflow={workflow}, operation={operation}, reason={reason}"
        )
