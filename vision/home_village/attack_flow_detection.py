"""Home Village matchmaking and battlefield verification before deployment."""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from core.runtime.lifecycle import DonationScreenRecoveryRequired, WorkflowCancelled
from vision.common.detection import ATTACK_BUTTON_ROI, detect_attack_button
from vision.common.image_input import load_image
from vision.home_village.townhall_detection import detect_townhall_profile
from vision.scouting.scouting_readiness import (
    SCOUTING_OCR_COUNTDOWN_SECONDS,
    read_battle_countdown_seconds,
)

NORMAL_FIND_MATCH_ROI = (48, 600, 449, 737)
RANKED_FIND_MATCH_ROI = (510, 610, 882, 727)
RANKED_TEMPLATE_DIR = "ranked"
RANKED_FIND_MATCH_TEMPLATE = "ranked_find_a_match.png"
RANKED_COMPLETED_TEMPLATE = "ranked_attacks_completed.png"
RANKED_TOURNAMENT_ENDED_TEMPLATE = "ranked_tournament_ended.png"
RANKED_TOURNAMENT_PREPARING_TEMPLATE = "ranked_tournament_preparing.png"
RANKED_RESULTS_TAB_TEMPLATE = "ranked_results_league_overview.png"
RANKED_RESULTS_TAB_ROI = (245, 66, 524, 120)
RANKED_RESULTS_CLOSE_TEMPLATE = "ranked_results_close.png"
RANKED_RESULTS_CLOSE_ROI = (1505, 51, 1587, 132)
RANKED_UNAVAILABLE_TEMPLATES = (
    RANKED_COMPLETED_TEMPLATE,
    RANKED_TOURNAMENT_ENDED_TEMPLATE,
    RANKED_TOURNAMENT_PREPARING_TEMPLATE,
)
RANKED_CONFIRM_TITLE_TEMPLATE = "ranked_confirm_attack_title.png"
RANKED_CONFIRM_BUTTON_TEMPLATE = "ranked_confirm_attack_button.png"
RANKED_CONFIRM_TITLE_ROI = (570, 145, 1030, 380)
RANKED_CONFIRM_BUTTON_ROI = (795, 390, 1125, 755)
RANKED_SURRENDER_TEMPLATE = "ranked_surrender.png"
RANKED_SURRENDER_ROI = (8, 622, 226, 723)
BATTLEFIELD_TIMEOUT_SECONDS = 60.0
REQUEST_TROOPS_TEMPLATE_DIR = "request_troops"
CHAT_BUTTON_ROI = (10, 370, 170, 530)
REQUEST_TROOPS_ROI = (490, 800, 605, 895)
REQUEST_SEND_ROI = (800, 530, 1160, 710)
CHAT_BACK_ROI = (600, 320, 710, 500)
DONATE_BUTTON_ROI = (380, 100, 585, 810)
DONATION_HEADER_ROI = (620, 0, 1100, 185)
DONATION_HEADER_REFERENCE_CENTER = (835, 56)
DONATION_CARD_COLUMNS = 7
DONATION_CARD_START_X = 647
DONATION_CARD_START_YS = (155, 301, 504)
DONATION_CARD_X_SPACING = 114
MAX_DONATION_TAPS_PER_REQUEST = 18
MAX_DONATION_REQUESTS_PER_VISIT = 20
# Troop card row swipe (right to left) when no colored card is visible, in
# screen coordinates at the reference header position. Live-validated on
# 2026-12-12 with scripts/run_donation_only_test.py: 4 moving swipes, then a
# 5th that confirmed the row end.
DONATION_SWIPE_START_X = 1380
DONATION_SWIPE_END_X = 780
DONATION_SWIPE_REFERENCE_Y = 293     # Gap between troop rows 1 and 2.
DONATION_SWIPE_SETTLE_SECONDS = 1.0
MAX_DONATION_SWIPES_PER_REQUEST = 6
DONATION_TROOP_AREA_REFERENCE = (640, 155, 1460, 435)
DONATION_ROW_MOVED_MIN_DIFF = 4.0
# Pause after a donation dialog closes so the chat feed finishes updating
# before the next Donate scan.
DONATION_CHAT_SETTLE_SECONDS = 1.5
# Longest wait after a card tap before checking the cards again.
DONATION_CARD_TAP_WAIT_SECONDS = 0.25


@dataclass(frozen=True)
class ButtonMatch:
    found: bool
    template_path: str
    score: float
    center: tuple[int, int] | None
    reason: str


class AttackFlowCancelled(WorkflowCancelled):
    """Raised when shutdown interrupts the attack navigation flow."""


def _raise_if_cancelled(cancel_check: Callable[[], bool] | None) -> None:
    if cancel_check is not None and cancel_check():
        raise AttackFlowCancelled(
            "Attack flow cancelled; no further action dispatched."
        )


def _sleep_with_cancellation(
    duration: float,
    cancel_check: Callable[[], bool] | None,
) -> None:
    if cancel_check is None:
        time.sleep(duration)
        return

    remaining = max(0.0, duration)
    if remaining == 0:
        _raise_if_cancelled(cancel_check)
        return

    while remaining > 0:
        _raise_if_cancelled(cancel_check)
        interval = min(0.05, remaining)
        time.sleep(interval)
        remaining -= interval

    _raise_if_cancelled(cancel_check)


def detect_button_template(
    screenshot_path: object,
    template_path: str | Path,
    threshold: float = 0.80,
    *,
    roi: tuple[int, int, int, int] | None = None,
) -> ButtonMatch:
    """Find a button in a 1600x900 screenshot and return screen coordinates."""
    template_path = Path(template_path)
    screen = load_image(screenshot_path, cv2.IMREAD_COLOR)
    if screen is None:
        raise RuntimeError(f"Unable to read screenshot: {screenshot_path}")
    template = cv2.imread(str(template_path), cv2.IMREAD_COLOR)
    if template is None:
        raise RuntimeError(f"Unable to read button template: {template_path}")

    height, width = screen.shape[:2]
    if (width, height) != (1600, 900):
        return ButtonMatch(
            False,
            str(template_path),
            0.0,
            None,
            f"Unexpected screenshot size {width}x{height}; expected 1600x900",
        )
    left, top, right, bottom = roi or (0, 0, width, height)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"Button search region is outside the screenshot: {roi}")
    screen = screen[top:bottom, left:right]
    th, tw = template.shape[:2]
    if tw > right - left or th > bottom - top:
        return ButtonMatch(False, str(template_path), 0.0, None,
                           f"Template size {tw}x{th} exceeds search region")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be > 0 and <= 1")

    result = cv2.matchTemplate(screen, template, cv2.TM_CCOEFF_NORMED)
    _, max_score, _, max_location = cv2.minMaxLoc(result)
    score = float(max_score)
    if score < threshold:
        return ButtonMatch(False, str(template_path), score, None,
                           f"Best match {score:.3f} below threshold {threshold:.3f}")
    x, y = left + max_location[0], top + max_location[1]
    center = (x + tw // 2, y + th // 2)
    return ButtonMatch(True, str(template_path), score, center,
                       f"Template matched at ({x},{y}) with score {score:.3f}")


def _ranked_template(attack_button_dir: Path, name: str) -> Path:
    """Locate a ranked template in the folder beside ``attack_button``."""
    return attack_button_dir.parent / RANKED_TEMPLATE_DIR / name


def detect_matchmaking_choice(
    screenshot: object,
    find_template: Path,
    threshold: float,
    *,
    ranked_enabled: bool,
) -> ButtonMatch:
    """Prefer an available ranked button on the verified two-panel menu."""
    if ranked_enabled:
        ranked = detect_button_template(
            screenshot, _ranked_template(find_template.parent, RANKED_FIND_MATCH_TEMPLATE),
            threshold, roi=RANKED_FIND_MATCH_ROI,
        )
        unavailable_matches = tuple(
            detect_button_template(
                screenshot, _ranked_template(find_template.parent, name), threshold,
                roi=RANKED_FIND_MATCH_ROI,
            )
            for name in RANKED_UNAVAILABLE_TEMPLATES
        )
        unavailable = any(match.found for match in unavailable_matches)
        if ranked.found and not unavailable:
            return ranked
        if not unavailable or ranked.found:
            scores = ", ".join(
                f"{Path(match.template_path).stem}={match.score:.3f}" for match in unavailable_matches
            )
            return ButtonMatch(
                False, str(find_template), max(ranked.score, *(match.score for match in unavailable_matches)),
                None, f"Ranked availability is unclear (available={ranked.score:.3f}, {scores})",
            )
    return detect_button_template(
        screenshot, find_template, threshold, roi=NORMAL_FIND_MATCH_ROI,
    )


def detect_ranked_battlefield(
    screenshot: object, project_dir: str | Path, threshold: float = 0.80,
) -> ButtonMatch:
    """Identify the ranked battlefield from its Surrender button."""
    return detect_button_template(
        screenshot,
        Path(project_dir) / "assets" / RANKED_TEMPLATE_DIR / RANKED_SURRENDER_TEMPLATE,
        threshold, roi=RANKED_SURRENDER_ROI,
    )


def _wait_for_button(
    *,
    capture_screenshot: Callable[[str], str | Path],
    capture_screenshot_frame: Callable[[str], Any] | None = None,
    template_path: Path,
    label: str,
    threshold: float,
    timeout_seconds: float,
    poll_interval_seconds: float,
    log: Callable[[str], None],
    cancel_check: Callable[[], bool] | None = None,
    match_button: Callable[[object], ButtonMatch] | None = None,
) -> tuple[ButtonMatch | None, Any | None]:
    deadline = time.monotonic() + timeout_seconds
    last_match: ButtonMatch | None = None
    last_screen: Any | None = None
    while True:
        _raise_if_cancelled(cancel_check)
        if capture_screenshot_frame is not None:
            last_screen = capture_screenshot_frame(label)
        else:
            last_screen = Path(capture_screenshot(label))
        last_match = (
            match_button(last_screen) if match_button is not None
            else detect_button_template(last_screen, template_path, threshold)
        )
        log(f"[ATTACK FLOW] {Path(last_match.template_path).name}: found={last_match.found} "
            f"score={last_match.score:.3f} ({last_match.reason})")
        if last_match.found and last_match.center is not None:
            return last_match, last_screen
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, last_screen
        _sleep_with_cancellation(
            min(poll_interval_seconds, remaining), cancel_check
        )


def _active_donation_cards(
    screenshot: object, header_center: tuple[int, int],
) -> list[tuple[int, int]]:
    """Return visible, colored donation cards in the game resource dialog.

    Clash of Clans renders cards that can be donated in color and unavailable
    cards in grayscale. Only the fully visible card grid is considered; the
    partially clipped card at the right edge is deliberately ignored.
    """
    frame = load_image(screenshot, cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (900, 1600):
        return []
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    offset_x = header_center[0] - DONATION_HEADER_REFERENCE_CENTER[0]
    offset_y = header_center[1] - DONATION_HEADER_REFERENCE_CENTER[1]
    active: list[tuple[int, int]] = []
    for reference_y in DONATION_CARD_START_YS:
        row_y = reference_y + offset_y
        for column in range(DONATION_CARD_COLUMNS):
            left = DONATION_CARD_START_X + column * DONATION_CARD_X_SPACING + offset_x
            # Sample the card artwork, avoiding the outer frame and count/level
            # labels. Saturation distinguishes available color cards from the
            # gray cards shown in the supplied donation screenshot.
            sample = hsv[row_y + 25:row_y + 105, left + 16:left + 92, 1]
            if sample.size == 0:
                continue
            colored_ratio = float((sample > 55).mean())
            if colored_ratio >= 0.18 and float(sample.mean()) >= 30.0:
                active.append((left + 53, row_y + 68))
    return active


def _donation_offset(header_center: tuple[int, int]) -> tuple[int, int]:
    return (
        header_center[0] - DONATION_HEADER_REFERENCE_CENTER[0],
        header_center[1] - DONATION_HEADER_REFERENCE_CENTER[1],
    )


def _donation_swipe_points(
    header_center: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Right-to-left swipe across the troop rows, shifted with the header."""
    offset_x, offset_y = _donation_offset(header_center)
    y = DONATION_SWIPE_REFERENCE_Y + offset_y
    return (
        DONATION_SWIPE_START_X + offset_x, y,
        DONATION_SWIPE_END_X + offset_x, y,
    )


def _donation_troop_row_change(
    before: object, after: object, header_center: tuple[int, int],
) -> float:
    """Mean gray-level change in the troop rows between two frames."""
    first = load_image(before, cv2.IMREAD_GRAYSCALE)
    second = load_image(after, cv2.IMREAD_GRAYSCALE)
    if first is None or second is None or first.shape != second.shape:
        return 0.0
    offset_x, offset_y = _donation_offset(header_center)
    left, top, right, bottom = DONATION_TROOP_AREA_REFERENCE
    height, width = first.shape[:2]
    left, right = max(0, left + offset_x), min(width, right + offset_x)
    top, bottom = max(0, top + offset_y), min(height, bottom + offset_y)
    if left >= right or top >= bottom:
        return 0.0
    return float(cv2.absdiff(
        first[top:bottom, left:right], second[top:bottom, left:right],
    ).mean())


class DonationDialogOpenError(RuntimeError):
    """The donation dialog could not be verified after tapping Donate."""


def _run_troop_donation_requests(
    *,
    project_dir: Path,
    capture_screenshot: Callable[[str], str | Path],
    capture_screenshot_frame: Callable[[str], Any] | None,
    tap: Callable[[int, int], Any],
    log: Callable[[str], None],
    threshold: float,
    timeout_seconds: float,
    poll_interval_seconds: float,
    cancel_check: Callable[[], bool] | None,
    swipe: Callable[[int, int, int, int], Any] | None = None,
    card_tap: Callable[[int, int], Any] | None = None,
    swipe_settle_seconds: float = DONATION_SWIPE_SETTLE_SECONDS,
    chat_settle_seconds: float = DONATION_CHAT_SETTLE_SECONDS,
) -> None:
    """Donate to visible active clan requests while the chat panel is open.

    When the dialog is open and no colored card is visible, swipe the troop
    row left (if ``swipe`` is given). Once swiping starts, keep swiping until
    the row stops moving, so cards are never picked mid-scroll. Never swipe
    back. Then tap colored cards until the game closes the dialog.
    Card taps use ``card_tap`` (a shorter human pause) when given.
    """
    tap_card = card_tap or tap
    template_dir = project_dir / "assets" / REQUEST_TROOPS_TEMPLATE_DIR
    donate_template = template_dir / "donate_button.png"
    header_template = template_dir / "donation_resource_header.png"
    for path in (donate_template, header_template):
        if not path.is_file():
            raise FileNotFoundError(
                "Required troop-donation template missing: " + str(path)
            )

    def capture(label: str) -> Any:
        _raise_if_cancelled(cancel_check)
        if capture_screenshot_frame is not None:
            return capture_screenshot_frame(label)
        return Path(capture_screenshot(label))

    def match_donation_header(frame: Any) -> ButtonMatch:
        return detect_button_template(
            frame, header_template, threshold, roi=DONATION_HEADER_ROI,
        )

    for requests_opened in range(MAX_DONATION_REQUESTS_PER_VISIT + 1):
        frame = capture("troop_donation_chat_scan")
        if match_donation_header(frame).found:
            raise RuntimeError(
                "Stopped safely: the Donation Resource screen is still open."
            )
        donate = detect_button_template(
            frame, donate_template, threshold, roi=DONATE_BUTTON_ROI,
        )
        log(
            f"[TROOP DONATION] Chat Donate button {requests_opened + 1}: "
            f"found={donate.found} score={donate.score:.3f}."
        )
        if not donate.found or donate.center is None:
            log("[TROOP DONATION] No more active Donate buttons are visible.")
            return
        if requests_opened == MAX_DONATION_REQUESTS_PER_VISIT:
            raise RuntimeError(
                "Stopped safely: donation request visit limit reached; "
                "an active Donate button remains in clan chat."
            )

        _raise_if_cancelled(cancel_check)
        tap(*donate.center)
        log(f"[TROOP DONATION] Tapped Donate at {donate.center}; checking for the dialog.")
        dialog, _ = _wait_for_button(
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            template_path=header_template,
            label="troop_donation_dialog_open",
            threshold=threshold,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            log=log,
            cancel_check=cancel_check,
            match_button=match_donation_header,
        )
        if dialog is None:
            raise DonationDialogOpenError(
                "Stopped safely: the Donation Resource screen was not "
                f"detected after tapping Donate at {donate.center}."
            )

        taps = 0
        swipes = 0
        row_at_end = swipe is None
        while True:
            frame = capture("troop_donation_dialog_scan")
            header = match_donation_header(frame)
            if header.center is None:
                log(
                    "[TROOP DONATION] Donation dialog closed after the "
                    f"donation sequence ({taps} card taps, {swipes} swipes)."
                )
                break
            if taps == MAX_DONATION_TAPS_PER_REQUEST:
                raise DonationScreenRecoveryRequired(
                    "Stopped safely: donation tap limit reached before the "
                    "game closed the Donation Resource screen."
                )

            cards = _active_donation_cards(frame, header.center)
            mid_scroll = swipes > 0 and not row_at_end
            if cards and not mid_scroll:
                _raise_if_cancelled(cancel_check)
                card = cards[0]
                tap_card(*card)
                taps += 1
                log(
                    f"[TROOP DONATION] Tapped available donation card "
                    f"{card} ({taps}/{MAX_DONATION_TAPS_PER_REQUEST})."
                )
                _sleep_with_cancellation(
                    min(poll_interval_seconds, DONATION_CARD_TAP_WAIT_SECONDS),
                    cancel_check,
                )
                continue

            if not row_at_end and swipes < MAX_DONATION_SWIPES_PER_REQUEST:
                points = _donation_swipe_points(header.center)
                _raise_if_cancelled(cancel_check)
                swipe(*points)
                swipes += 1
                log(
                    f"[TROOP DONATION] Swiped troop cards left "
                    f"{swipes}/{MAX_DONATION_SWIPES_PER_REQUEST} "
                    f"({points[0]},{points[1]}) -> ({points[2]},{points[3]}); "
                    f"colored cards seen={len(cards)}."
                )
                _sleep_with_cancellation(swipe_settle_seconds, cancel_check)
                after = capture("troop_donation_after_swipe")
                change = _donation_troop_row_change(frame, after, header.center)
                log(f"[TROOP DONATION] Troop row change after swipe: {change:.2f}.")
                if change < DONATION_ROW_MOVED_MIN_DIFF:
                    row_at_end = True
                    log("[TROOP DONATION] Troop row did not move; reached its end.")
                continue
            if mid_scroll:
                row_at_end = True
                log("[TROOP DONATION] Swipe limit reached; treating the row as at its end.")
                continue

            log(
                "[TROOP DONATION] No colored donation cards remain; "
                "waiting for the game to close the dialog."
            )
            deadline = time.monotonic() + timeout_seconds
            while time.monotonic() < deadline:
                _sleep_with_cancellation(
                    min(poll_interval_seconds, max(0.0, deadline - time.monotonic())),
                    cancel_check,
                )
                frame = capture("troop_donation_wait_for_close")
                if not match_donation_header(frame).found:
                    break
            else:
                raise DonationScreenRecoveryRequired(
                    "Stopped safely: no donation cards were available, "
                    "but the donation dialog did not close."
                )
            break

        _sleep_with_cancellation(chat_settle_seconds, cancel_check)


def _run_troop_request_preflight(
    *,
    project_dir: Path,
    capture_screenshot: Callable[[str], str | Path],
    capture_screenshot_frame: Callable[[str], Any] | None,
    tap: Callable[[int, int], Any],
    log: Callable[[str], None],
    threshold: float,
    timeout_seconds: float,
    poll_interval_seconds: float,
    cancel_check: Callable[[], bool] | None,
    troop_requests_enabled: bool = True,
    troop_donation_enabled: bool = False,
    swipe: Callable[[int, int, int, int], Any] | None = None,
    card_tap: Callable[[int, int], Any] | None = None,
) -> Any:
    """Run enabled clan modules in one chat visit, donating before requesting."""
    template_dir = project_dir / "assets" / REQUEST_TROOPS_TEMPLATE_DIR
    required_names = ["chat_button.png", "chat_back.png"]
    if troop_requests_enabled:
        required_names.extend((
            "request_available.png", "request_sent.png",
            "request_unavailable.png", "request_send.png",
        ))
    if troop_donation_enabled:
        required_names.extend((
            "donate_button.png", "donation_resource_header.png",
        ))
    required = {name: template_dir / name for name in required_names}
    missing = [path for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required troop-request template missing: " + str(missing[0])
        )

    chat, _ = _wait_for_button(
        capture_screenshot=capture_screenshot,
        capture_screenshot_frame=capture_screenshot_frame,
        template_path=required["chat_button.png"],
        label="troop_request_pre_chat",
        threshold=threshold,
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        log=log,
        cancel_check=cancel_check,
        match_button=lambda frame: detect_button_template(
            frame, required["chat_button.png"], threshold, roi=CHAT_BUTTON_ROI,
        ),
    )
    if chat is None or chat.center is None:
        raise RuntimeError(
            "Stopped safely: Home Village Chat button was not detected; "
            "troop request and attack were not continued."
        )
    _raise_if_cancelled(cancel_check)
    tap(*chat.center)
    log(f"[TROOP REQUEST] Opened clan chat at {chat.center}.")

    chat_panel, _ = _wait_for_button(
        capture_screenshot=capture_screenshot,
        capture_screenshot_frame=capture_screenshot_frame,
        template_path=required["chat_back.png"],
        label="troop_request_chat_open",
        threshold=threshold,
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        log=log,
        cancel_check=cancel_check,
        match_button=lambda frame: detect_button_template(
            frame, required["chat_back.png"], threshold, roi=CHAT_BACK_ROI,
        ),
    )
    if chat_panel is None:
        raise RuntimeError(
            "Stopped safely: clan chat did not open after tapping its button."
        )

    if troop_donation_enabled:
        _run_troop_donation_requests(
            project_dir=project_dir,
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            tap=tap,
            log=log,
            threshold=threshold,
            timeout_seconds=timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            cancel_check=cancel_check,
            swipe=swipe,
            card_tap=card_tap,
        )

    if troop_requests_enabled:
        state = None
        deadline = time.monotonic() + timeout_seconds
        while state is None:
            _raise_if_cancelled(cancel_check)
            if capture_screenshot_frame is not None:
                state_screen = capture_screenshot_frame("troop_request_chat_status")
            else:
                state_screen = Path(capture_screenshot("troop_request_chat_status"))
            matches = {
                key: detect_button_template(
                    state_screen, required[key], threshold, roi=REQUEST_TROOPS_ROI,
                )
                for key in (
                    "request_available.png", "request_sent.png",
                    "request_unavailable.png",
                )
            }
            best_key, best = max(matches.items(), key=lambda item: item[1].score)
            log(
                f"[TROOP REQUEST] Request control state candidate={best_key} "
                f"score={best.score:.3f}."
            )
            if best.found and best.center is not None:
                state = best_key
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            _sleep_with_cancellation(min(poll_interval_seconds, remaining), cancel_check)
        if state is None:
            raise RuntimeError(
                "Stopped safely: troop request button state is unclear; "
                "no attack was continued."
            )

        if state == "request_available.png":
            available = matches[state]
            _raise_if_cancelled(cancel_check)
            tap(*available.center)
            log(f"[TROOP REQUEST] Opened clan request dialog at {available.center}.")
            send, _ = _wait_for_button(
                capture_screenshot=capture_screenshot,
                capture_screenshot_frame=capture_screenshot_frame,
                template_path=required["request_send.png"],
                label="troop_request_pre_send",
                threshold=threshold,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
                log=log,
                cancel_check=cancel_check,
                match_button=lambda frame: detect_button_template(
                    frame, required["request_send.png"], threshold, roi=REQUEST_SEND_ROI,
                ),
            )
            if send is None or send.center is None:
                raise RuntimeError(
                    "Stopped safely: Send was not positively detected; "
                    "attack was not continued."
                )
            _raise_if_cancelled(cancel_check)
            tap(*send.center)
            log(f"[TROOP REQUEST] Sent reinforcements request at {send.center}.")
            sent, _ = _wait_for_button(
                capture_screenshot=capture_screenshot,
                capture_screenshot_frame=capture_screenshot_frame,
                template_path=required["request_sent.png"],
                label="troop_request_post_send",
                threshold=threshold,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
                log=log,
                cancel_check=cancel_check,
                match_button=lambda frame: detect_button_template(
                    frame, required["request_sent.png"], threshold,
                    roi=REQUEST_TROOPS_ROI,
                ),
            )
            if sent is None:
                raise RuntimeError(
                    "Stopped safely: the sent request state was not confirmed; "
                    "attack was not continued."
                )
        else:
            log(
                "[TROOP REQUEST] Request is already sent or unavailable; "
                "skipping Send."
            )

    close, _ = _wait_for_button(
        capture_screenshot=capture_screenshot,
        capture_screenshot_frame=capture_screenshot_frame,
        template_path=required["chat_back.png"],
        label="troop_request_pre_chat_back",
        threshold=threshold,
        timeout_seconds=timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        log=log,
        cancel_check=cancel_check,
        match_button=lambda frame: detect_button_template(
            frame, required["chat_back.png"], threshold, roi=CHAT_BACK_ROI,
        ),
    )
    if close is None or close.center is None:
        raise RuntimeError("Stopped safely: clan chat back button was not detected.")
    _raise_if_cancelled(cancel_check)
    tap(*close.center)
    log(f"[TROOP REQUEST] Closed clan chat at {close.center}.")

    # Wait for the Home Village Battle button after closing the chat panel.
    attack_template_dir = project_dir / "assets" / "attack_button"
    deadline = time.monotonic() + timeout_seconds
    while True:
        _raise_if_cancelled(cancel_check)
        if capture_screenshot_frame is not None:
            home_screen = capture_screenshot_frame(
                "troop_request_return_to_home_village"
            )
        else:
            home_screen = Path(
                capture_screenshot("troop_request_return_to_home_village")
            )
        home = detect_attack_button(
            home_screen, template_dir=attack_template_dir, threshold=threshold
        )
        log(
            f"[TROOP REQUEST] Waiting for Home Village: state={home.state} "
            f"score={home.score:.3f} ({home.reason})"
        )
        if home.state == "HOME_VILLAGE_CANDIDATE" and home.score >= threshold:
            return home_screen
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                "Stopped safely: Home Village did not appear after closing "
                "clan chat; attack was not continued."
            )
        _sleep_with_cancellation(
            min(poll_interval_seconds, remaining), cancel_check
        )


def _detect_ranked_results_close(frame, asset_dir, threshold):
    header = detect_button_template(
        frame, _ranked_template(asset_dir, RANKED_RESULTS_TAB_TEMPLATE), threshold,
        roi=RANKED_RESULTS_TAB_ROI,
    )
    if header.found:
        return detect_button_template(
            frame, _ranked_template(asset_dir, RANKED_RESULTS_CLOSE_TEMPLATE), threshold,
            roi=RANKED_RESULTS_CLOSE_ROI,
        )
    return None


def run_attack_button_sequence(
    *,
    project_dir: str | Path,
    capture_screenshot: Callable[[str], str | Path],
    capture_screenshot_frame: Callable[[str], Any] | None = None,
    tap: Callable[[int, int], Any],
    log: Callable[[str], None] = print,
    threshold: float = 0.80,
    transition_timeout_seconds: float = 12.0,
    poll_interval_seconds: float = 0.5,
    cancel_check: Callable[[], bool] | None = None,
    ranked_enabled: bool = False,
    troop_requests_enabled: bool = False,
    troop_donation_enabled: bool = False,
    save_diagnostic: Callable[[Any, str], str | Path] | None = None,
    swipe: Callable[[int, int, int, int], Any] | None = None,
    card_tap: Callable[[int, int], Any] | None = None,
) -> dict[str, Any]:
    """Tap Home Village Attack, then Find a Match, then Attack to Search.

    Each tap is preceded by positive visual detection on a newly captured
    screenshot. The Home Village Attack detector uses its existing fixed ROI;
    its ROI center is the tap point. If any step fails, later taps are skipped.
    """
    _raise_if_cancelled(cancel_check)

    project_dir = Path(project_dir)
    asset_dir = project_dir / "assets" / "attack_button"
    find_template = asset_dir / "find_a_match.png"
    search_template = asset_dir / "attack_to_search.png"
    required_templates = [
        find_template, search_template, asset_dir / "end_battle.png",
        _ranked_template(asset_dir, RANKED_RESULTS_TAB_TEMPLATE),
        _ranked_template(asset_dir, RANKED_RESULTS_CLOSE_TEMPLATE),
    ]
    if ranked_enabled:
        required_templates.extend(
            _ranked_template(asset_dir, name) for name in (
                RANKED_FIND_MATCH_TEMPLATE, *RANKED_UNAVAILABLE_TEMPLATES,
                RANKED_CONFIRM_TITLE_TEMPLATE, RANKED_CONFIRM_BUTTON_TEMPLATE,
                RANKED_SURRENDER_TEMPLATE,
            )
        )
    for path in required_templates:
        if not path.is_file():
            raise FileNotFoundError(f"Required attack-flow template missing: {path}")
    if transition_timeout_seconds <= 0 or poll_interval_seconds <= 0:
        raise ValueError("transition timeout and poll interval must be positive")

    # Step 1: capture Home Village and verify the existing Attack button.
    _raise_if_cancelled(cancel_check)
    if capture_screenshot_frame is not None:
        home_screen = capture_screenshot_frame("home_village_pre_attack_tap")
    else:
        home_screen = Path(capture_screenshot("home_village_pre_attack_tap"))
    home = detect_attack_button(
        home_screen, template_dir=asset_dir, threshold=threshold
    )
    log(
        f"[ATTACK FLOW] Home Village Attack: state={home.state} "
        f"score={home.score:.3f} ({home.reason})"
    )
    if home.state != "HOME_VILLAGE_CANDIDATE" or home.score < threshold:
        raise RuntimeError(
            "Stopped safely: Home Village Attack button was not positively "
            "detected; no tap issued."
        )
    left, top, right, bottom = ATTACK_BUTTON_ROI
    attack_center = ((left + right) // 2, (top + bottom) // 2)
    if troop_requests_enabled or troop_donation_enabled:
        home_screen = _run_troop_request_preflight(
            project_dir=project_dir,
            capture_screenshot=capture_screenshot,
            capture_screenshot_frame=capture_screenshot_frame,
            tap=tap,
            log=log,
            threshold=threshold,
            timeout_seconds=transition_timeout_seconds,
            poll_interval_seconds=poll_interval_seconds,
            cancel_check=cancel_check,
            troop_requests_enabled=troop_requests_enabled,
            troop_donation_enabled=troop_donation_enabled,
            swipe=swipe,
            card_tap=card_tap,
        )
        home = detect_attack_button(
            home_screen, template_dir=asset_dir, threshold=threshold
        )
        log(
            f"[ATTACK FLOW] Home Village after clan chat preflight: state={home.state} "
            f"score={home.score:.3f} ({home.reason})"
        )
        if home.state != "HOME_VILLAGE_CANDIDATE" or home.score < threshold:
            raise RuntimeError(
                "Stopped safely: Home Village was not positively detected "
                "after troop request; attack was not continued."
            )
    wait_options = dict(
        capture_screenshot=capture_screenshot,
        capture_screenshot_frame=capture_screenshot_frame,
        threshold=threshold,
        timeout_seconds=transition_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        log=log,
        cancel_check=cancel_check,
    )

    def detect_menu(frame):
        return _detect_ranked_results_close(frame, asset_dir, threshold) or detect_matchmaking_choice(
            frame, find_template, threshold, ranked_enabled=ranked_enabled,
        )

    def open_matchmaking():
        _raise_if_cancelled(cancel_check)
        tap(*attack_center)
        log(f"[ATTACK FLOW] Tapped Home Village Attack once at {attack_center}.")
        match, _ = _wait_for_button(
            **wait_options, template_path=find_template, label="attack_menu_pre_find_match",
            match_button=detect_menu,
        )
        if match is None:
            raise RuntimeError(
                "Stopped safely: Find a Match was not positively detected "
                "after tapping Attack; no further tap issued."
            )
        return match

    find_match = open_matchmaking()
    if Path(find_match.template_path).name == RANKED_RESULTS_CLOSE_TEMPLATE:
        _raise_if_cancelled(cancel_check)
        tap(*find_match.center)
        log("[RANKED] Dismissed League Overview results. Verifying Home Village before retrying Attack.")
        consecutive = 0

        def confirm_home(frame):
            nonlocal consecutive
            attack = detect_attack_button(frame, template_dir=asset_dir, threshold=threshold)
            townhall = detect_townhall_profile(frame)
            home = (
                attack.state == "HOME_VILLAGE_CANDIDATE" and attack.score >= threshold
                and townhall.state == "TOWN_HALL_PROFILE_CANDIDATE"
            )
            consecutive = consecutive + 1 if home else 0
            verified = consecutive >= 2
            return ButtonMatch(verified, "home_village", attack.score, attack_center if verified else None,
                               f"Home Village indicators matched on {consecutive}/2 consecutive frames.")

        home, _ = _wait_for_button(
            **wait_options, template_path=find_template, label="home_after_ranked_results",
            match_button=confirm_home,
        )
        if home is None:
            raise RuntimeError("Stopped safely: Home Village was not verified after closing ranked results.")
        find_match = open_matchmaking()
        if Path(find_match.template_path).name == RANKED_RESULTS_CLOSE_TEMPLATE:
            raise RuntimeError("Stopped safely: ranked results reappeared after retrying Attack.")

    ranked_match = Path(find_match.template_path).name == RANKED_FIND_MATCH_TEMPLATE
    matchmaking_mode = "ranked" if ranked_match else "farming"
    _raise_if_cancelled(cancel_check)
    tap(*find_match.center)
    log(
        f"[ATTACK FLOW] Tapped Find a Match once at {find_match.center} "
        f"(mode={matchmaking_mode})."
    )

    # Step 3: only tap Attack to Search after it appears on a fresh screenshot.
    search_match, _ = _wait_for_button(
        capture_screenshot=capture_screenshot,
        capture_screenshot_frame=capture_screenshot_frame,
        template_path=search_template,
        label="attack_search_pre_tap",
        threshold=threshold,
        timeout_seconds=transition_timeout_seconds,
        poll_interval_seconds=poll_interval_seconds,
        log=log,
        cancel_check=cancel_check,
    )
    if search_match is None or search_match.center is None:
        raise RuntimeError(
            "Stopped safely: Attack to Search was not detected after "
            "Find a Match; search tap not issued."
        )
    _raise_if_cancelled(cancel_check)
    tap(*search_match.center)
    log(f"[ATTACK FLOW] Tapped Attack to Search once at {search_match.center}.")

    # Matchmaking gets its own deadline, separate from button detection.
    battlefield_deadline = time.monotonic() + BATTLEFIELD_TIMEOUT_SECONDS
    after_screen = None
    if not ranked_match:
        log(
            "[SCOUT] Waiting 3 seconds after Attack to Search before polling; "
            "loot OCR is gated until the countdown is 27 seconds or less."
        )
        _sleep_with_cancellation(3.0, cancel_check)
    if ranked_match:
        if capture_screenshot_frame is not None:
            after_screen = capture_screenshot_frame("after_search_tap")
        else:
            after_screen = Path(capture_screenshot("after_search_tap"))
        log("[ATTACK FLOW] Post-search screenshot captured.")

    end_battle_template = asset_dir / "end_battle.png"
    next_template = asset_dir / "next_button.png"
    if not ranked_match and not next_template.is_file():
        raise FileNotFoundError(f"Required enemy-base template missing: {next_template}")

    next_match = None
    end_battle_match = None
    surrender_match = None
    ranked_confirmation_tapped = False
    verification_screen = after_screen
    countdown_seconds = None
    while time.monotonic() < battlefield_deadline:
        _raise_if_cancelled(cancel_check)
        if verification_screen is None:
            label = "after_search_tap" if after_screen is None else "enemy_base_verify"
            if capture_screenshot_frame is not None:
                verification_screen = capture_screenshot_frame(label)
            else:
                verification_screen = Path(capture_screenshot(label))
            if after_screen is None:
                after_screen = verification_screen
                log("[ATTACK FLOW] Post-search screenshot captured after initial wait.")
        # The first check uses the just-captured post-search screenshot.
        if ranked_match:
            surrender_match = detect_ranked_battlefield(
                verification_screen, project_dir, threshold,
            )
            log(
                f"[ENEMY VERIFY] Ranked Surrender found={surrender_match.found} "
                f"score={surrender_match.score:.3f}"
            )
            if surrender_match.found:
                break
            if not ranked_confirmation_tapped:
                confirm_title = detect_button_template(
                    verification_screen,
                    _ranked_template(asset_dir, RANKED_CONFIRM_TITLE_TEMPLATE),
                    threshold, roi=RANKED_CONFIRM_TITLE_ROI,
                )
                if confirm_title.found:
                    confirm_attack = detect_button_template(
                        verification_screen,
                        _ranked_template(asset_dir, RANKED_CONFIRM_BUTTON_TEMPLATE),
                        threshold, roi=RANKED_CONFIRM_BUTTON_ROI,
                    )
                    if confirm_attack.found and confirm_attack.center is not None:
                        _raise_if_cancelled(cancel_check)
                        tap(*confirm_attack.center)
                        ranked_confirmation_tapped = True
                        log(
                            "[RANKED] Tapped verified Confirm Attack button once "
                            f"at {confirm_attack.center}."
                        )
        else:
            end_battle_match = detect_button_template(
                verification_screen, end_battle_template, threshold,
            )
            next_match = detect_button_template(verification_screen, next_template, threshold)
            log(
                f"[ENEMY VERIFY] End Battle found={end_battle_match.found} "
                f"score={end_battle_match.score:.3f}; Next found={next_match.found} "
                f"score={next_match.score:.3f}"
            )
            if end_battle_match.found and next_match.found:
                countdown_seconds = read_battle_countdown_seconds(
                    verification_screen
                )
                if (
                    countdown_seconds is not None
                    and countdown_seconds <= SCOUTING_OCR_COUNTDOWN_SECONDS
                ):
                    log(
                        "[ENEMY VERIFY] PASS: both scouting buttons found and "
                        f"countdown is {countdown_seconds}s "
                        f"(<= {SCOUTING_OCR_COUNTDOWN_SECONDS}s)."
                    )
                    break
                if countdown_seconds is None:
                    log(
                        "[ENEMY VERIFY] Scouting buttons found, but countdown "
                        "could not be read; waiting without loot OCR."
                    )
                else:
                    log(
                        "[ENEMY VERIFY] Scouting buttons found; countdown is "
                        f"{countdown_seconds}s "
                        f"(> {SCOUTING_OCR_COUNTDOWN_SECONDS}s), "
                        "waiting without loot OCR."
                    )
        remaining = battlefield_deadline - time.monotonic()
        if remaining <= 0:
            continue
        _sleep_with_cancellation(min(poll_interval_seconds, remaining), cancel_check)
        if time.monotonic() >= battlefield_deadline:
            continue
        if capture_screenshot_frame is not None:
            verification_screen = capture_screenshot_frame("enemy_base_verify")
        else:
            verification_screen = Path(capture_screenshot("enemy_base_verify"))
    else:
        timeout_reason = (
            f"Scouting screen and countdown <= "
            f"{SCOUTING_OCR_COUNTDOWN_SECONDS}s were not verified within "
            f"{BATTLEFIELD_TIMEOUT_SECONDS:g} seconds after Attack to Search."
        )
        if save_diagnostic is not None and verification_screen is not None:
            try:
                diagnostic_frame = load_image(verification_screen)
                if diagnostic_frame is not None:
                    diagnostic_path = save_diagnostic(
                        diagnostic_frame, timeout_reason
                    )
                    if diagnostic_path:
                        log(f"[SCOUT DIAGNOSTIC] Saved: {diagnostic_path}")
            except Exception as exc:
                log(
                    "[SCOUT DIAGNOSTIC] Could not save countdown timeout frame: "
                    f"{type(exc).__name__}: {exc}"
                )
        raise RuntimeError(
            timeout_reason
        )

    log(f"[ATTACK FLOW] Battlefield verified (mode={matchmaking_mode}).")
    return {
        "success": True,
        "home_attack_score": home.score,
        "home_attack_center": attack_center,
        "find_a_match_score": find_match.score,
        "find_a_match_center": find_match.center,
        "attack_to_search_score": search_match.score,
        "attack_to_search_center": search_match.center,
        "post_tap_screenshot": (
            str(after_screen) if isinstance(after_screen, (str, Path)) else ""
        ),
        "verification_screenshot": (
            str(verification_screen)
            if isinstance(verification_screen, (str, Path)) else ""
        ),
        "post_tap_frame": after_screen,
        "verification_frame": verification_screen,
        "end_battle_score": end_battle_match.score if end_battle_match else 0.0,
        "surrender_score": surrender_match.score if surrender_match else 0.0,
        "next_button_score": next_match.score if next_match else 0.0,
        "battlefield_verified": True,
        "matchmaking_mode": matchmaking_mode,
        "ranked_confirmation_tapped": ranked_confirmation_tapped,
    }
