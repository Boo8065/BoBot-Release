"""Fail-closed Home Village home -> attack-selection navigation.

Pure orchestration only: all capture, detection, and tap operations are injected.
This module does not import ADB, touch an emulator, or start a battle.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScreenEvidence:
    state: str
    captured_at: float
    verified: bool
    attack_button_center: tuple[int, int] | None = None


@dataclass(frozen=True)
class NavigationResult:
    success: bool
    stage: str
    reason: str


def _fresh(evidence: Any, now: float, max_age_seconds: float) -> bool:
    if not isinstance(evidence, ScreenEvidence) or not evidence.verified:
        return False
    ts = evidence.captured_at
    if not isinstance(ts, (int, float)) or not math.isfinite(ts):
        return False
    age = now - ts
    return 0 <= age <= max_age_seconds


def navigate_home_to_attack_screen(
    *,
    capture_screen: Callable[[], ScreenEvidence],
    tap: Callable[[int, int], Any],
    detect_attack_screen: Callable[[ScreenEvidence], bool],
    clock: Callable[[], float] = time.time,
    screen_width: int = 1600,
    screen_height: int = 900,
    max_evidence_age_seconds: float = 2.0,
) -> NavigationResult:
    """Navigate to the attack-selection screen, never start an attack.

    `capture_screen` must return positive, visually verified evidence and include
    the Attack button center only when its detection is confident. `tap` must
    report command success as a truthy return. The destination must be verified
    from a second fresh screenshot via `detect_attack_screen`.
    """
    if screen_width <= 0 or screen_height <= 0:
        return NavigationResult(False, "preflight", "invalid screen dimensions")
    if not math.isfinite(max_evidence_age_seconds) or max_evidence_age_seconds < 0:
        return NavigationResult(False, "preflight", "invalid freshness limit")

    try:
        before = capture_screen()
    except Exception as exc:
        return NavigationResult(
            False, "capture_home",
            f"screenshot failed: {type(exc).__name__}",
        )

    if not _fresh(before, clock(), max_evidence_age_seconds):
        return NavigationResult(
            False, "verify_home",
            "home evidence missing, unverified, stale, or future-dated",
        )
    if before.state != "home_village":
        return NavigationResult(
            False, "verify_home",
            "current screen is not verified Home Village home",
        )

    point = before.attack_button_center
    if not isinstance(point, tuple) or len(point) != 2:
        return NavigationResult(
            False, "find_attack_button",
            "Attack button was not confidently detected",
        )
    x, y = point
    if (
        type(x) is not int
        or type(y) is not int
        or not (0 <= x < screen_width and 0 <= y < screen_height)
    ):
        return NavigationResult(
            False, "validate_attack_button",
            "Attack button coordinate is invalid or out of bounds",
        )

    try:
        tap_result = tap(x, y)
    except Exception as exc:
        return NavigationResult(
            False, "tap_attack_button",
            f"tap failed: {type(exc).__name__}",
        )
    if not tap_result:
        return NavigationResult(
            False, "tap_attack_button",
            "tap command did not report success",
        )

    try:
        after = capture_screen()
    except Exception as exc:
        return NavigationResult(
            False, "verify_attack_screen",
            f"post-tap screenshot failed: {type(exc).__name__}",
        )

    if not _fresh(after, clock(), max_evidence_age_seconds):
        return NavigationResult(
            False, "verify_attack_screen",
            "post-tap evidence missing, unverified, stale, or future-dated",
        )
    if after.state != "attack_selection":
        return NavigationResult(
            False, "verify_attack_screen",
            "attack-selection screen was not verified",
        )
    try:
        destination_verified = bool(detect_attack_screen(after))
    except Exception:
        destination_verified = False
    if not destination_verified:
        return NavigationResult(
            False, "verify_attack_screen",
            "destination visual check failed",
        )

    return NavigationResult(
        True, "complete",
        "Home Village attack-selection screen verified; no attack started",
    )
