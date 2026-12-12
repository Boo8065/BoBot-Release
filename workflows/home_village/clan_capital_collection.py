"""Collect available Forge resources once per completed account cycle."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2

from core.runtime.lifecycle import ScreenRecoveryRequired, WorkflowCancelled
from core.ocr.windows_ocr import read_lines
from vision.home_village.attack_flow_detection import detect_button_template
from vision.resources.clan_capital_detection import (
    CLAN_CAPITAL_ICON_THRESHOLD,
    detect_clan_capital_icon,
)
from workflows.builder_base.builder_base_navigation import detect_home_village_combined


FORGE_CLOSE_ROI = (1360, 65, 1535, 185)
FORGE_COLLECT_BUTTON_ROIS = (
    (176, 480, 405, 583),
    (497, 480, 724, 583),
    (817, 480, 1044, 583),
    (1137, 480, 1364, 583),
)
FORGE_MAX_COLLECT_TAPS = len(FORGE_COLLECT_BUTTON_ROIS)


@dataclass(frozen=True)
class ClanCapitalCollectionResult:
    status: str
    collect_buttons_found: int
    collect_taps_confirmed: int
    collect_taps_unconfirmed: int
    reason: str


def _check_cancelled(cancel_check: Callable[[], bool]) -> None:
    if cancel_check():
        raise WorkflowCancelled("Clan Capital collection cancelled.")


def _log(logger, message: str) -> None:
    (logger or logging).info("[CLAN CAPITAL] %s", message)


def _normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def _forge_is_open(frame, *, project_dir: Path) -> tuple[bool, str]:
    close_template = project_dir / "assets" / "clan_capital" / "forge_close.png"
    close = detect_button_template(
        frame, close_template, 0.82, roi=FORGE_CLOSE_ROI,
    )
    if not close.found:
        return False, f"Forge close control not verified: {close.reason}"
    try:
        lines = read_lines(frame)
    except RuntimeError as exc:
        return False, f"Forge title OCR failed: {exc}"
    title_found = any(
        _normalized(line.get("text", "")).replace("0", "o") == "forge"
        for line in lines
    )
    if not title_found:
        return False, "Forge title not recognized by OCR"
    return True, f"Forge title and close control verified ({close.score:.3f})"


def _button_says_collect(frame, roi: tuple[int, int, int, int]) -> bool:
    left, top, right, bottom = roi
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return False
    enlarged = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    text = " ".join(line.get("text", "") for line in read_lines(enlarged))
    return "collect" in _normalized(text)


def collect_clan_capital_gold(
    *,
    project_dir: str | Path,
    capture_frame_fn: Callable[..., object],
    tap: Callable[[int, int], object],
    swipe_up: Callable[[], object],
    zoom_out: Callable[[], object],
    cancel_check: Callable[[], bool],
    sleep: Callable[[float], None] = time.sleep,
    logger: object = None,
    home_detector: Callable[[object], object] = detect_home_village_combined,
) -> ClanCapitalCollectionResult:
    """Open Clan Capital after the village cycle and collect visible Forge claims.

    Only a full Forge-card button whose cropped OCR contains ``Collect`` is
    tapped. Craft, pass, and boost controls are never action targets.
    """
    root = Path(project_dir)
    if not callable(capture_frame_fn) or not callable(tap):
        raise TypeError("Clan Capital capture and tap callbacks must be callable")
    if not callable(swipe_up) or not callable(zoom_out):
        raise TypeError("Clan Capital swipe and zoom callbacks must be callable")

    def capture(label: str):
        _check_cancelled(cancel_check)
        return capture_frame_fn(label, timeout_seconds=5.0)

    def wait_for(detector, label: str, *, timeout: float, required: int = 2):
        deadline = time.monotonic() + timeout
        consecutive = 0
        last_frame = None
        last_value = None
        attempts = 0
        while time.monotonic() < deadline:
            _check_cancelled(cancel_check)
            last_frame = capture(label)
            attempts += 1
            last_value = detector(last_frame)
            if last_value:
                consecutive += 1
                if consecutive >= required:
                    return True, last_frame, last_value, attempts
            else:
                consecutive = 0
            if time.monotonic() < deadline:
                sleep(min(0.5, max(0.0, deadline - time.monotonic())))
        return False, last_frame, last_value, attempts

    def home_verified(frame) -> bool:
        return getattr(home_detector(frame), "state", None) == "HOME_VILLAGE_CANDIDATE"

    def return_home_and_zoom() -> None:
        verified, _, _, attempts = wait_for(
            home_verified, "clan_capital_home_return", timeout=12.0,
        )
        if not verified:
            raise ScreenRecoveryRequired(
                "Clan Capital closed, but Home Village was not verified "
                f"before zoom-out ({attempts} screenshots)."
            )
        _check_cancelled(cancel_check)
        zoom_result = zoom_out()
        if zoom_result is False or zoom_result is None:
            raise ScreenRecoveryRequired("Clan Capital return zoom-out was not confirmed.")
        sleep(0.4)
        verified, _, _, attempts = wait_for(
            home_verified, "clan_capital_home_verified", timeout=12.0,
        )
        if not verified:
            raise ScreenRecoveryRequired(
                "Home Village was not verified after the Clan Capital return zoom "
                f"({attempts} screenshots)."
            )

    # Make sure the map pan and capital tap start from Home Village.
    verified, _, _, attempts = wait_for(
        home_verified, "clan_capital_precheck_home", timeout=8.0,
    )
    if not verified:
        raise ScreenRecoveryRequired(
            f"Home Village was not verified before Clan Capital navigation ({attempts} screenshots)."
        )

    _check_cancelled(cancel_check)
    zoom_result = zoom_out()
    if zoom_result is False or zoom_result is None:
        raise ScreenRecoveryRequired("Clan Capital search zoom-out was not confirmed.")
    sleep(0.4)

    swipe_result = swipe_up()
    if swipe_result is False or swipe_result is None:
        raise ScreenRecoveryRequired("Clan Capital search swipe-up was not confirmed.")
    sleep(0.5)

    def icon_detector(frame):
        return detect_clan_capital_icon(
            frame, project_dir=root, threshold=CLAN_CAPITAL_ICON_THRESHOLD,
        )

    deadline = time.monotonic() + 5.0
    icon_attempts = 0
    stable_icon_matches = 0
    previous_icon = None
    icon_frame = None
    icon_detection = None
    while time.monotonic() < deadline:
        _check_cancelled(cancel_check)
        icon_frame = capture("clan_capital_icon_scan")
        icon_attempts += 1
        current_icon = icon_detector(icon_frame)
        if current_icon.found and current_icon.location is not None:
            if (
                previous_icon is not None
                and abs(current_icon.location[0] - previous_icon[0]) <= 35
                and abs(current_icon.location[1] - previous_icon[1]) <= 35
            ):
                stable_icon_matches += 1
            else:
                stable_icon_matches = 1
            previous_icon = current_icon.location
            icon_detection = current_icon
            if stable_icon_matches >= 2:
                break
        else:
            stable_icon_matches = 0
            previous_icon = None
            icon_detection = current_icon
        if time.monotonic() < deadline:
            sleep(min(0.5, max(0.0, deadline - time.monotonic())))
    icon_verified = stable_icon_matches >= 2
    if not icon_verified:
        _log(
            logger,
            "Capital icon was not found after the upward swipe; "
            f"skipping Forge collection ({icon_attempts} frames, "
            f"best score={getattr(icon_detection, 'score', 0.0):.3f}).",
        )
        return_home_and_zoom()
        return ClanCapitalCollectionResult(
            "icon_not_found", 0, 0, 0,
            "Clan Capital icon was not positively detected.",
        )

    # Re-detect on the tap frame so the tap uses a current, fresh coordinate.
    _check_cancelled(cancel_check)
    icon_frame = capture("clan_capital_icon_tap_frame")
    icon = icon_detector(icon_frame)
    if not icon.found or icon.location is None:
        _log(logger, "Capital icon disappeared before tap; skipping collection.")
        return_home_and_zoom()
        return ClanCapitalCollectionResult(
            "icon_not_found", 0, 0, 0,
            "Clan Capital icon was not present on the fresh tap frame.",
        )
    _log(logger, f"Tapping verified Capital icon at {icon.location} ({icon.score:.3f}).")
    if tap(*icon.location) is False:
        raise ScreenRecoveryRequired("Clan Capital icon tap was not confirmed.")

    def forge_detector(frame):
        return _forge_is_open(frame, project_dir=root)[0]

    forge_open, forge_frame, forge_state, forge_attempts = wait_for(
        forge_detector, "clan_capital_forge_open", timeout=12.0,
    )
    if not forge_open:
        raise ScreenRecoveryRequired(
            "Capital icon was tapped, but the Forge popup was not verified "
            f"({forge_attempts} screenshots; last result={forge_state!r})."
        )
    _log(logger, "Forge popup verified.")

    collect_slots = []
    for slot_index, roi in enumerate(FORGE_COLLECT_BUTTON_ROIS):
        _check_cancelled(cancel_check)
        try:
            if _button_says_collect(forge_frame, roi):
                collect_slots.append(slot_index)
        except RuntimeError as exc:
            _log(logger, f"Could not read Forge card {slot_index + 1}; leaving it untouched: {exc}")
    _log(
        logger,
        f"Found {len(collect_slots)} visible Forge Collect button(s); "
        f"maximum actions this visit={FORGE_MAX_COLLECT_TAPS}.",
    )

    confirmed = 0
    unconfirmed = 0
    for slot_index in collect_slots:
        _check_cancelled(cancel_check)
        frame = capture(f"clan_capital_collect_slot_{slot_index + 1}")
        still_open, _ = _forge_is_open(frame, project_dir=root)
        if not still_open:
            raise ScreenRecoveryRequired(
                "Forge popup disappeared before all identified Collect buttons were checked."
            )
        roi = FORGE_COLLECT_BUTTON_ROIS[slot_index]
        try:
            if not _button_says_collect(frame, roi):
                continue
        except RuntimeError as exc:
            _log(logger, f"Forge card {slot_index + 1} OCR failed; leaving it untouched: {exc}")
            continue

        left, top, right, bottom = roi
        point = ((left + right) // 2, (top + bottom) // 2)
        _log(logger, f"Card {slot_index + 1} says Collect; tapping at {point}.")
        if tap(*point) is False:
            unconfirmed += 1
            _log(logger, f"Collect tap for card {slot_index + 1} was not confirmed by ADB.")
            continue

        # Never repeat a possibly successful claim. Confirm that this card's
        # button changed on a fresh screen before recording a successful claim.
        changed = False
        for _ in range(5):
            _check_cancelled(cancel_check)
            sleep(0.4)
            after = capture(f"clan_capital_collect_verify_{slot_index + 1}")
            after_open, _ = _forge_is_open(after, project_dir=root)
            if not after_open:
                raise ScreenRecoveryRequired(
                    "Forge popup changed unexpectedly after a Collect tap."
                )
            try:
                if not _button_says_collect(after, roi):
                    changed = True
                    break
            except RuntimeError:
                continue
        if changed:
            confirmed += 1
            forge_frame = after
            _log(logger, f"Collect action confirmed for Forge card {slot_index + 1}.")
        else:
            unconfirmed += 1
            forge_frame = after
            _log(
                logger,
                f"Card {slot_index + 1} still reads Collect after one tap; "
                "it will not be tapped again this visit.",
            )

    _check_cancelled(cancel_check)
    forge_frame = capture("clan_capital_forge_close")
    forge_open, forge_reason = _forge_is_open(forge_frame, project_dir=root)
    close_template = root / "assets" / "clan_capital" / "forge_close.png"
    close = detect_button_template(
        forge_frame, close_template, 0.82, roi=FORGE_CLOSE_ROI,
    )
    if not forge_open or not close.found or close.center is None:
        raise ScreenRecoveryRequired(
            "Forge popup or its red X could not be verified before closing: "
            f"{forge_reason}; {close.reason}"
        )
    _log(logger, f"Tapping Forge close X at {close.center}.")
    if tap(*close.center) is False:
        raise ScreenRecoveryRequired("Forge close X tap was not confirmed.")

    return_home_and_zoom()
    status = "collected" if confirmed else "nothing_collected"
    reason = (
        f"Forge Collect buttons found={len(collect_slots)}, "
        f"confirmed={confirmed}, unconfirmed={unconfirmed}."
    )
    _log(logger, f"{reason} Home Village verified after closing Forge.")
    return ClanCapitalCollectionResult(
        status, len(collect_slots), confirmed, unconfirmed, reason,
    )
