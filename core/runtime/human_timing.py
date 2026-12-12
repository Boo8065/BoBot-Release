"""Bounded, configurable pauses for BoBot's interaction timing layer."""
from __future__ import annotations

import os
import random
import time
from collections.abc import Callable


def timing_range_from_env(
    prefix: str,
    default_min: float,
    default_max: float,
) -> tuple[float, float]:
    """Read a validated min/max range from PREFIX_MIN_SECONDS / PREFIX_MAX_SECONDS."""
    try:
        low = float(os.environ.get(f"{prefix}_MIN_SECONDS", str(default_min)))
        high = float(os.environ.get(f"{prefix}_MAX_SECONDS", str(default_max)))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid timing range for {prefix}: values must be numbers"
        ) from exc
    if low < 0 or high < 0 or low > high or high > 30:
        raise ValueError(
            f"Invalid timing range for {prefix}: "
            "require 0 <= min <= max <= 30 seconds"
        )
    return low, high


def human_pause(
    label: str,
    *,
    min_seconds: float,
    max_seconds: float,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    uniform: Callable[[float, float], float] = random.uniform,
    cancel_check: Callable[[], bool] | None = None,
) -> float:
    """Wait a bounded randomized duration with optional cooperative cancellation.

    Returns the selected duration during normal completion. When cancelled,
    returns the duration actually slept.
    """
    if min_seconds < 0 or max_seconds < min_seconds or max_seconds > 30:
        raise ValueError("Require 0 <= min_seconds <= max_seconds <= 30")

    duration = uniform(min_seconds, max_seconds)
    log(
        f"[HUMAN TIMING] {label}: waiting {duration:.2f}s "
        f"(range {min_seconds:.2f}-{max_seconds:.2f}s)"
    )

    if duration <= 0:
        return duration

    if cancel_check is None:
        sleep(duration)
        return duration

    elapsed = 0.0
    interval = 0.05

    while elapsed < duration:
        if cancel_check():
            log(
                f"[HUMAN TIMING] {label}: cancelled "
                f"after {elapsed:.2f}s"
            )
            return elapsed

        step = min(interval, duration - elapsed)
        started = time.monotonic()
        sleep(step)
        actual = time.monotonic() - started
        elapsed += max(actual, step)

    if cancel_check():
        log(
            f"[HUMAN TIMING] {label}: cancelled "
            f"after {elapsed:.2f}s"
        )
        return elapsed

    return duration
