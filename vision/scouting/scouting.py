"""Bounded enemy-village scouting and loot selection for BoBot.

Reuses the current Build 0011 scouting evidence pair (End Battle + Next on the
same fresh 1600x900 screenshot), and FunReason Build 0179's digit OCR regions.
This module may tap Next only after the scout screen and all loot values are
positively detected. It does not start an attack or deploy troops.
"""
from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from core.state.state_models import DEFAULT_MAX_SCOUT_VILLAGES
from vision.common.image_input import is_image_frame, load_image
from vision.home_village.attack_flow_detection import detect_button_template
from vision.scouting.enemy_loot_ocr import EnemyLoot, read_enemy_loot
from vision.scouting.scouting_readiness import (
    SCOUTING_OCR_COUNTDOWN_SECONDS,
    read_battle_countdown_seconds,
)


@dataclass(frozen=True)
class ScoutingResult:
    success: bool
    target_found: bool
    villages_checked: int
    loot: EnemyLoot | None
    reason: str
    screenshot_path: str = ""
    cancelled: bool = False
    next_tap_dispatched: bool = False
    screenshot_frame: np.ndarray | None = None
    limit_reached: bool = False


def run_scouting_loop(
    *,
    project_dir: str | Path,
    capture_screenshot: Callable[[str], str | Path],
    capture_screenshot_frame: Callable[[str], np.ndarray] | None = None,
    tap: Callable[[int, int], Any],
    log: Callable[[str], None] = print,
    gold_min: int = 650_000,
    elixir_min: int = 650_000,
    dark_elixir_min: int = 0,
    max_villages: int = DEFAULT_MAX_SCOUT_VILLAGES,
    transition_timeout_seconds: float = 60.0,
    poll_interval_seconds: float = 0.5,
    threshold: float = 0.80,
    sleep: Callable[[float], None] = time.sleep,
    initial_screenshot: str | Path | np.ndarray | None = None,
    button_detector: Callable[..., Any] = detect_button_template,
    loot_reader: Callable[[Any], EnemyLoot] = read_enemy_loot,
    cancel_check: Callable[[], bool] | None = None,
    save_diagnostic: Callable[[np.ndarray, str], str | Path] | None = None,
) -> ScoutingResult:
    """Check villages using consecutive stable screenshots; stop on ambiguity."""
    villages_checked = 0
    current_loot = None
    current_screenshot = ""
    current_frame = None
    next_tap_dispatched = False

    def is_cancelled() -> bool:
        return cancel_check is not None and cancel_check()

    def cancellation_result() -> ScoutingResult:
        return ScoutingResult(
            False,
            False,
            villages_checked,
            current_loot,
            "scouting cancelled",
            current_screenshot,
            cancelled=True,
            next_tap_dispatched=next_tap_dispatched,
            screenshot_frame=current_frame,
        )

    def save_failure_frame(frame: Any, reason: str) -> str:
        """Persist only the exact RAM frame associated with a terminal failure."""
        if save_diagnostic is None or not is_image_frame(frame):
            return ""
        try:
            saved_path = save_diagnostic(frame, reason)
        except Exception as exc:
            log(
                "[SCOUT DIAGNOSTIC] Save failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return ""
        if saved_path:
            path_text = str(saved_path)
            log(f"[SCOUT DIAGNOSTIC] Saved: {path_text} | Reason: {reason}")
            return path_text
        return ""

    def failure_screenshot_reference(
        frame_or_path: Any, reason: str
    ) -> tuple[str, Any]:
        if is_image_frame(frame_or_path):
            return save_failure_frame(frame_or_path, reason), frame_or_path
        if frame_or_path is None:
            return "", None
        return str(frame_or_path), None

    def sleep_with_cancellation(duration: float) -> bool:
        if cancel_check is None:
            sleep(duration)
            return False

        remaining = max(0.0, float(duration))
        while remaining > 0:
            if is_cancelled():
                return True

            interval = min(0.05, remaining)
            sleep(interval)
            remaining -= interval

            if is_cancelled():
                return True

        return is_cancelled()

    if is_cancelled():
        return cancellation_result()

    project_dir = Path(project_dir)
    asset_dir = project_dir / "assets" / "attack_button"
    end_template = asset_dir / "end_battle.png"
    next_template = asset_dir / "next_button.png"

    for path in (end_template, next_template):
        if not path.is_file():
            raise FileNotFoundError(f"Required scouting template missing: {path}")

    if not 1 <= max_villages <= DEFAULT_MAX_SCOUT_VILLAGES:
        raise ValueError(
            f"max_villages must be between 1 and {DEFAULT_MAX_SCOUT_VILLAGES}"
        )
    if not 0 < transition_timeout_seconds <= 60:
        raise ValueError("transition_timeout_seconds must be > 0 and <= 60 seconds")
    if poll_interval_seconds <= 0:
        raise ValueError("poll_interval_seconds must be positive")

    for value in (gold_min, elixir_min, dark_elixir_min):
        if type(value) is not int or value < 0:
            raise ValueError("loot thresholds must be non-negative integers")

    # The initial village receives the same bounded observation window.
    deadline = time.monotonic() + transition_timeout_seconds

    pending_initial_screenshot = initial_screenshot
    wait_before_next_capture = pending_initial_screenshot is None

    for village_index in range(1, max_villages + 1):
        # Do not carry observation metadata into the next village.
        current_loot = None
        current_screenshot = ""
        current_frame = None

        if is_cancelled():
            return cancellation_result()

        stable_count = 0
        previous_loot_values = None
        last_reason = "scouting screen or loot values not confirmed"
        screenshot = None
        ocr_unreadable_reason = None

        while True:
            if is_cancelled():
                return cancellation_result()

            try:
                if wait_before_next_capture:
                    log(
                        "[SCOUT] Waiting 3 seconds before polling the new "
                        "opponent screen."
                    )
                    if sleep_with_cancellation(3.0):
                        return cancellation_result()
                    wait_before_next_capture = False

                preverified_initial = pending_initial_screenshot is not None
                if pending_initial_screenshot is not None:
                    screenshot = pending_initial_screenshot
                    pending_initial_screenshot = None
                    log(
                        "[SCOUT] Reusing the verified Attack to Search "
                        "screenshot for the first loot reading."
                    )
                elif capture_screenshot_frame is not None:
                    screenshot = capture_screenshot_frame(
                        f"scout_village_{village_index}"
                    )
                else:
                    screenshot = Path(
                        capture_screenshot(f"scout_village_{village_index}")
                    )

                if is_image_frame(screenshot):
                    image = load_image(screenshot)
                    if (
                        image is None
                        or image.ndim != 3
                        or image.shape[0] != 900
                        or image.shape[1] != 1600
                        or image.shape[2] != 3
                    ):
                        raise RuntimeError(
                            "fresh scouting frame must be a valid 1600x900 BGR image"
                        )
                    current_frame = screenshot
                    current_screenshot = ""
                else:
                    screenshot = Path(screenshot)
                    if (
                        not screenshot.is_file()
                        or screenshot.stat().st_size == 0
                    ):
                        raise RuntimeError(
                            "fresh scouting screenshot was not saved"
                        )
                    current_screenshot = str(screenshot)
                    current_frame = None

                if is_cancelled():
                    return cancellation_result()

                end_match = button_detector(
                    screenshot, end_template, threshold
                )

                if is_cancelled():
                    return cancellation_result()

                next_match = button_detector(
                    screenshot, next_template, threshold
                )

            except Exception as exc:
                reason = (
                    f"scouting capture/detection failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                screenshot_path, failure_frame = failure_screenshot_reference(
                    screenshot, reason
                )
                return ScoutingResult(
                    False, False, village_index - 1, None,
                    reason,
                    screenshot_path,
                    screenshot_frame=failure_frame,
                )

            if is_cancelled():
                return cancellation_result()

            loot = None

            buttons_ready = (
                end_match.found
                and next_match.found
                and next_match.center is not None
            )
            countdown_ready = False
            countdown_seconds = None
            if buttons_ready:
                if preverified_initial:
                    # Attack-flow verification already applied the countdown gate.
                    countdown_ready = True
                else:
                    countdown_seconds = read_battle_countdown_seconds(screenshot)
                    countdown_ready = (
                        countdown_seconds is not None
                        and countdown_seconds <= SCOUTING_OCR_COUNTDOWN_SECONDS
                    )
                    if not countdown_ready:
                        stable_count = 0
                        previous_loot_values = None
                        if countdown_seconds is None:
                            last_reason = "battle countdown could not be read"
                            log(
                                "[SCOUT] Scouting buttons found, but the "
                                "countdown is unclear; waiting without loot OCR."
                            )
                        else:
                            last_reason = (
                                f"battle countdown is {countdown_seconds}s; "
                                f"waiting until {SCOUTING_OCR_COUNTDOWN_SECONDS}s or less"
                            )
                            log(f"[SCOUT] {last_reason}; no loot OCR yet.")

            if buttons_ready and countdown_ready:
                try:
                    loot = loot_reader(screenshot)
                    loot_is_readable = loot.readable
                    current_loot = loot

                except Exception as exc:
                    loot = None
                    ocr_unreadable_reason = (
                        f"{type(exc).__name__}: {exc}"
                    )
                    log(
                        f"[SCOUT] village={village_index} "
                        f"OCR_UNREADABLE: {ocr_unreadable_reason}; "
                        "skipping village."
                    )
                    save_failure_frame(
                        screenshot,
                        f"OCR exception: {ocr_unreadable_reason}",
                    )
                    break

                if not loot_is_readable:
                    ocr_unreadable_reason = (
                        "one or more loot values could not be read confidently"
                    )
                    log(
                        f"[SCOUT] village={village_index} "
                        "OCR_UNREADABLE: incomplete loot values; "
                        "skipping village."
                    )
                    save_failure_frame(
                        screenshot,
                        f"OCR unreadable: {ocr_unreadable_reason}",
                    )
                    break

                current_values = (
                    loot.gold,
                    loot.elixir,
                    loot.dark_elixir,
                )

                if current_values == previous_loot_values:
                    stable_count += 1
                else:
                    previous_loot_values = current_values
                    stable_count = 1

                last_reason = (
                    f"waiting for stable loot confirmation "
                    f"({stable_count}/2)"
                )
                log(
                    f"[SCOUT] village={village_index} "
                    f"gold={loot.gold} elixir={loot.elixir} "
                    f"dark_elixir={loot.dark_elixir} "
                    f"stable={stable_count}/2"
                )

                if stable_count >= 2:
                    villages_checked = village_index

                if is_cancelled():
                    return cancellation_result()

            else:
                stable_count = 0
                previous_loot_values = None
                if not buttons_ready:
                    last_reason = (
                        "scouting screen evidence missing: both End Battle and Next "
                        "must match on the same fresh screenshot"
                    )

            remaining = deadline - time.monotonic()

            if remaining <= 0:
                reason = (
                    "timed out waiting for readable scouting evidence: "
                    f"{last_reason}"
                )
                screenshot_path, failure_frame = failure_screenshot_reference(
                    screenshot, reason
                )
                return ScoutingResult(
                    False, False, village_index - 1, None,
                    reason,
                    screenshot_path,
                    screenshot_frame=failure_frame,
                )

            if stable_count >= 2:
                log("[SCOUT] Scouting screen and loot values confirmed stable.")

                if loot.meets(
                    gold_min=gold_min,
                    elixir_min=elixir_min,
                    dark_elixir_min=dark_elixir_min,
                ):
                    log("[SCOUT] Target meets all configured loot thresholds.")

                    if is_cancelled():
                        return cancellation_result()

                    target_path = None

                    if is_image_frame(screenshot):
                        log(
                            "[SCOUT] Accepted target retained in RAM; "
                            "no routine screenshot file written."
                        )
                    else:
                        target_dir = project_dir / "screenshots"
                        target_dir.mkdir(parents=True, exist_ok=True)

                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        target_path = target_dir / (
                            f"target_village_{village_index:02d}_{timestamp}.png"
                        )
                        shutil.copy2(screenshot, target_path)

                        if (
                            not target_path.is_file()
                            or target_path.stat().st_size == 0
                        ):
                            return ScoutingResult(
                                False, False, village_index, loot,
                                "target screenshot copy could not be verified",
                                str(screenshot),
                            )

                        log(
                            "[SCOUT] Target screenshot saved (legacy path mode): "
                            f"{target_path}"
                        )

                    log(
                        f"[SCOUT] TARGET village={village_index} "
                        f"gold={loot.gold} elixir={loot.elixir} "
                        f"dark_elixir={loot.dark_elixir}"
                    )

                    return ScoutingResult(
                        True, True, village_index, loot,
                        "target meets loot criteria; attack dispatch not invoked",
                        str(target_path) if target_path is not None else "",
                        screenshot_frame=(
                            screenshot if is_image_frame(screenshot) else None
                        ),
                    )

                last_reason = "loot is below one or more configured thresholds"
                break

            if sleep_with_cancellation(
                min(poll_interval_seconds, remaining)
            ):
                return cancellation_result()

        # The village review is complete, including unreadable OCR
        # cases that proceed to Next. Count it before the tap boundary.
        villages_checked = village_index

        if village_index >= max_villages:
            log(
                f"[SCOUT] Reached maximum of {max_villages} villages; "
                "stopping without attack."
            )
            return ScoutingResult(
                True, False, village_index, loot,
                "maximum village count reached without qualifying loot",
                str(screenshot) if not is_image_frame(screenshot) else "",
                screenshot_frame=screenshot if is_image_frame(screenshot) else None,
                limit_reached=True,
            )

        # Next is tapped only after stable screen and loot confirmation.
        if is_cancelled():
            return cancellation_result()

        next_tap_dispatched = True
        try:
            tap_result = tap(*next_match.center)
        except Exception as exc:
            reason = f"Next tap failed: {type(exc).__name__}: {exc}"
            screenshot_path, failure_frame = failure_screenshot_reference(
                screenshot, reason
            )
            return ScoutingResult(
                False, False, village_index, loot,
                reason,
                screenshot_path,
                next_tap_dispatched=True,
                screenshot_frame=failure_frame,
            )

        if is_cancelled():
            return cancellation_result()

        if not tap_result:
            reason = "Next tap did not report success; stopped without retrying"
            screenshot_path, failure_frame = failure_screenshot_reference(
                screenshot, reason
            )
            return ScoutingResult(
                False, False, village_index, loot,
                reason,
                screenshot_path,
                next_tap_dispatched=True,
                screenshot_frame=failure_frame,
            )

        if ocr_unreadable_reason is not None:
            log(
                f"[SCOUT] OCR_UNREADABLE; tapped Next at "
                f"{next_match.center}."
            )
        else:
            log(
                f"[SCOUT] Loot below threshold; tapped Next at "
                f"{next_match.center}."
            )
        log("[SCOUT] Next tapped; polling for the next village...")
        # Start the bounded transition timeout immediately. Poll after a short
        # cloud-loading grace period, then gate loot OCR on the countdown.
        deadline = time.monotonic() + transition_timeout_seconds
        wait_before_next_capture = True

    return ScoutingResult(
        False, False, 0, None, "unexpected scouting loop exit"
    )
