"""Choose a card in the "Pick a Reward!" popup during Home Village attacks."""

from __future__ import annotations

import time
from functools import partial

from vision.army.army_bar_card_count import read_card_count
from vision.army.army_bar_hero_ability import read_hero_ability
from vision.events.pick_a_reward import EVENT_CURRENCY, detect_pick_a_reward

# Cards slide in, and a tap takes a moment to close the popup.
SETTLE_SECONDS = 1.0
MAX_TAPS = 4
RESOURCE_ORDER = ("Dark Elixir", "Elixir", "Gold")
# The battle popup has its own countdown. Stop waiting for it after this long.
MAX_OPEN_SECONDS = 15.0
CARD_READS = 4
CARD_READ_INTERVAL_SECONDS = 0.3


def choose_card(popup):
    """Return the card to tap, or None. Troop, unknown and Full cards never qualify.

    Order: thumbs-up, event materials, Dark Elixir, Elixir, Gold.
    """
    cards = [card for card in popup.cards if card.kind is not None and not card.full]
    return min(
        cards,
        key=lambda card: (
            not card.thumbs_up,
            card.kind != EVENT_CURRENCY,
            card.kind != EVENT_CURRENCY and RESOURCE_ORDER.index(card.name),
            card.slot,
        ),
        default=None,
    )


def handle_if_present(
    frame,
    *,
    enabled,
    capture,
    tap,
    project_dir,
    log,
    cancel_check=None,
    save_unrecognized=None,
    sleep=time.sleep,
    clock=time.monotonic,
):
    """Handle the popup and return once it closes. Return whether it was open.

    Without a card it can recognize, nothing is tapped and the popup is left to
    its own countdown.
    """
    if not enabled:
        return False
    if frame is None:
        frame = capture()
    popup = detect_pick_a_reward(frame, project_dir=project_dir)
    if popup is None:
        return False

    log(f"[PICK A REWARD] Popup open ({popup.stage}).")
    deadline = clock() + MAX_OPEN_SECONDS
    taps = 0
    reported = False
    while True:
        sleep(SETTLE_SECONDS)
        if cancel_check is not None and cancel_check():
            return True
        # Always decide from a fresh screen, never from an earlier one.
        frame = capture()
        popup = detect_pick_a_reward(frame, project_dir=project_dir)
        if popup is None:
            log(f"[PICK A REWARD] Popup closed after {taps} tap(s).")
            return True
        if clock() >= deadline:
            log(f"[PICK A REWARD] Popup still open after {taps} tap(s); moving on.")
            return True
        card = choose_card(popup)
        if card is None:
            if not reported:
                reported = True
                log(
                    "[PICK A REWARD] No card is safe to pick; not tapping. "
                    f"{_describe(popup)}"
                )
                if save_unrecognized is not None:
                    save_unrecognized(frame)
        elif taps < MAX_TAPS:
            if cancel_check is not None and cancel_check():
                return True
            taps += 1
            log(
                f"[PICK A REWARD] Picking card {card.slot + 1} ({card.name}), "
                f"tap {taps} at {card.center}. {_describe(popup)}"
            )
            tap(*card.center)


def _describe(popup):
    return "Cards: " + "; ".join(_describe_card(card) for card in popup.cards)


def _describe_card(card):
    """Name a card for the log. Troops and dimmed Full cards have no known label."""
    if card.kind is not None:
        text = card.name + (" [Full]" if card.full else "")
    else:
        text = "Full" if card.full else "other (troop?)"
    return text + (" [thumbs-up]" if card.thumbs_up else "")


def read_stable_cards(readers, *, capture, project_dir, sleep=time.sleep):
    """Return each reader's value once two screens in a row agree on it.

    Every ``reader(frame)`` in the ``{key: reader}`` mapping reads the same
    screens, so checking more cards takes no more captures. A key whose value
    stays unclear maps to None.
    """
    settled = dict.fromkeys(readers)
    previous = dict(settled)
    for attempt in range(CARD_READS if readers else 0):
        if attempt:
            sleep(CARD_READ_INTERVAL_SECONDS)
        frame = capture()
        if detect_pick_a_reward(frame, project_dir=project_dir) is not None:
            break
        for key, reader in readers.items():
            if settled[key] is None:
                value = reader(frame)
                if value is not None and value == previous[key]:
                    settled[key] = value
                previous[key] = value
        if None not in settled.values():
            break
    return settled


def build_popup_handler(
    *, enabled, capture, tap, project_dir, logger, screenshots_dir, **options
):
    """Return ``handler(frame=None) -> bool`` for an attack, or None when off.

    A failed check is logged and skipped: the event must not end an attack.
    ``handler.read_cards(counted, heroes)`` takes the x positions of troop or
    spell cards and of hero cards, and returns ``{card_x: count or ability}``. It
    lets the deployment confirm whether taps sent while the popup was opening
    reached the game.
    """
    if not enabled:
        return None

    def save_unrecognized(frame):
        import cv2

        path = screenshots_dir / f"pick_a_reward_{time.strftime('%Y%m%d_%H%M%S')}.png"
        if cv2.imwrite(str(path), frame):
            logger.info("[PICK A REWARD] Saved the popup to %s.", path)

    def handle(frame=None):
        try:
            return handle_if_present(
                frame, enabled=True, capture=capture, tap=tap,
                project_dir=project_dir,
                log=lambda message: logger.info("%s", message),
                save_unrecognized=save_unrecognized, **options,
            )
        except Exception as exc:
            logger.warning("[PICK A REWARD] Check skipped: %s", exc)
            return False

    def read_cards(counted, heroes):
        readers = {x: partial(read_card_count, card_x=x) for x in counted}
        readers |= {x: partial(read_hero_ability, card_x=x) for x in heroes}
        try:
            return read_stable_cards(
                readers, capture=capture, project_dir=project_dir
            )
        except Exception as exc:
            logger.warning("[PICK A REWARD] Army Bar check skipped: %s", exc)
            return {}

    handle.read_cards = read_cards
    return handle
