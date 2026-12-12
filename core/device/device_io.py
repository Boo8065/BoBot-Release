"""Guarded low-level ADB command execution used by the application runtime."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from core.device.device_safety import require_device_interaction_enabled


def run_adb_command(
    adb_path: str | Path,
    device_id: str,
    *args: str,
    timeout: float = 10,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
) -> subprocess.CompletedProcess:
    """Run one bounded ADB command behind the master interaction gate.

    Android ``pidof`` returns status 1 when a package is not running. Preserve
    that one response for startup/shutdown inspection; every other nonzero
    status remains an error.
    """
    require_device_interaction_enabled("ADB command")
    bounded_timeout = min(float(timeout), 10.0)
    if bounded_timeout <= 0:
        raise ValueError("ADB timeout must be positive and <= 10 seconds")

    execute = runner or subprocess.run
    result = execute(
        [str(adb_path), "-s", device_id, *args],
        stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        text=True,
        timeout=bounded_timeout,
    )
    if result.returncode != 0:
        if (
            result.returncode == 1
            and len(args) >= 3
            and args[0] == "shell"
            and args[1] == "pidof"
        ):
            return result
        raise RuntimeError(
            result.stderr.strip() or result.stdout.strip()
            or "ADB command failed"
        )
    return result
