"""Shared, strategy-independent Clan Castle Siege interaction workflow."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vision.clan_castle.clan_castle_change_button_execution import (
    detect_and_tap_clan_castle_change_button,
)
from vision.common.image_input import is_image_frame, load_image


@dataclass(frozen=True)
class ClanCastleInteractionResult:
    """Outcome of a Clan Castle interaction and its inventory verification."""

    performed: bool
    inventory: Any
    selected_identity: str | None
    selection_result: Any | None
    arrow_result: Any | None
    reason: str
    inventory_source: Any = None


def _validate_bounds(
    bounds: Any,
    *,
    image_width: int,
    image_height: int,
    description: str,
) -> tuple[int, int, int, int]:
    if (
        not isinstance(bounds, (tuple, list))
        or len(bounds) != 4
        or any(type(value) is not int for value in bounds)
    ):
        raise RuntimeError(f"{description} has invalid bounds.")

    left, top, right, bottom = bounds

    if (
        left < 0
        or top < 0
        or right <= left
        or bottom <= top
        or right > image_width
        or bottom > image_height
    ):
        raise RuntimeError(f"{description} bounds are outside the screenshot.")

    return left, top, right, bottom


def run_clan_castle_interaction(
    inventory: Any,
    *,
    original_screenshot: Any,
    templates: Any,
    select_siege_option: Callable[[Any], Any],
    capture_screenshot: Callable[[str], str | Path],
    capture_screenshot_frame: Callable[[str], Any] | None = None,
    tap_callback: Callable[[int, int], None],
    pause_callback: Callable[[str, float, float], None],
    timing_range: tuple[float, float],
    inventory_reader: Callable[..., Any],
    image_loader: Callable[[Any], Any] | None = None,
) -> ClanCastleInteractionResult:
    """Replace a recognized Clan Castle slot and verify the fresh inventory.

    Strategy-specific selection is injected through select_siege_option.
    This function does not contain attack-specific Siege Machine priorities.
    """

    if not inventory.accepted:
        raise RuntimeError(
            "Clan Castle interaction requires an accepted inventory: "
            + inventory.reason
        )

    replaceable_slots = [
        slot
        for slot in inventory.slots
        if (
            slot.troop_type == "cc_troops"
            and slot.replaceable_with_siege is True
        )
    ]

    if len(replaceable_slots) > 1:
        raise RuntimeError(
            "Multiple Clan Castle cards are marked as replaceable "
            "with a Siege Machine."
        )

    if not replaceable_slots:
        return ClanCastleInteractionResult(
            performed=False,
            inventory=inventory,
            selected_identity=None,
            selection_result=None,
            arrow_result=None,
            reason="no_replaceable_clan_castle_slot",
        )

    cc_slot = replaceable_slots[0]
    cc_bounds = _validate_bounds(
        cc_slot.card_bounds,
        image_width=inventory.image_width,
        image_height=inventory.image_height,
        description="Replaceable Clan Castle card",
    )

    if image_loader is None:
        image_loader = load_image

    def load_source(source: Any):
        if is_image_frame(source):
            return image_loader(source)
        return image_loader(str(source))

    army_bar_image = load_source(original_screenshot)

    if army_bar_image is None or army_bar_image.size == 0:
        raise RuntimeError(
            "Original Army Bar screenshot could not be loaded "
            "for Clan Castle arrow detection."
        )

    screen_height, screen_width = army_bar_image.shape[:2]

    if (
        screen_width != inventory.image_width
        or screen_height != inventory.image_height
    ):
        raise RuntimeError(
            "Army Bar screenshot dimensions do not match "
            "the recognized inventory dimensions."
        )

    delay_min, delay_max = timing_range

    def tap_clan_castle_arrow(x: int, y: int) -> None:
        pause_callback(
            "before opening Clan Castle Siege selection",
            delay_min,
            delay_max,
        )
        tap_callback(x, y)

    arrow_result = detect_and_tap_clan_castle_change_button(
        army_bar_image,
        card_bounds=cc_bounds,
        tap_callback=tap_clan_castle_arrow,
    )

    pause_callback(
        "waiting for Siege Machine popup",
        delay_min,
        delay_max,
    )

    if capture_screenshot_frame is not None:
        popup_screenshot = capture_screenshot_frame(
            "siege_selection_popup"
        )
    else:
        popup_screenshot = Path(
            capture_screenshot("siege_selection_popup")
        )

    popup_image = load_source(popup_screenshot)

    if popup_image is None or popup_image.size == 0:
        raise RuntimeError(
            "Siege selection popup screenshot could not be read."
        )

    selection_result = select_siege_option(popup_image)

    if (
        not selection_result.popup_detected
        or not selection_result.classification_complete
        or selection_result.selected_option is None
    ):
        raise RuntimeError(
            "Siege popup recognition or classification failed safely: "
            + str(selection_result.reason)
        )

    selected_siege = selection_result.selected_option
    selected_identity = selected_siege.identity

    if not isinstance(selected_identity, str) or not selected_identity.strip():
        raise RuntimeError(
            "Selected Siege Machine has an invalid identity."
        )

    popup_height, popup_width = popup_image.shape[:2]
    siege_bounds = _validate_bounds(
        selected_siege.bounds,
        image_width=popup_width,
        image_height=popup_height,
        description="Selected Siege Machine",
    )

    siege_left, siege_top, siege_right, siege_bottom = siege_bounds
    siege_x = (siege_left + siege_right) // 2
    siege_y = (siege_top + siege_bottom) // 2

    pause_callback(
        "before selecting Siege Machine",
        delay_min,
        delay_max,
    )
    tap_callback(siege_x, siege_y)

    pause_callback(
        "waiting for Siege Machine selection to update Army Bar",
        delay_min,
        delay_max,
    )

    if capture_screenshot_frame is not None:
        selected_inventory_screenshot = capture_screenshot_frame(
            "army_bar_after_siege_selection"
        )
    else:
        selected_inventory_screenshot = Path(
            capture_screenshot("army_bar_after_siege_selection")
        )

    updated_inventory = inventory_reader(
        selected_inventory_screenshot,
        templates=templates,
        battlefield_verified=True,
        screenshot_fresh=True,
    )

    if not updated_inventory.accepted:
        raise RuntimeError(
            "Army Bar reread after Siege selection failed safely: "
            + updated_inventory.reason
        )

    recognized_siege_slots = [
        slot
        for slot in updated_inventory.slots
        if (
            slot.troop_type == selected_identity
            and slot.verified is True
        )
    ]

    remaining_cc_slots = [
        slot
        for slot in updated_inventory.slots
        if slot.troop_type == "cc_troops"
    ]

    if len(recognized_siege_slots) != 1:
        raise RuntimeError(
            "Post-selection Army Bar did not positively recognize "
            f"exactly one {selected_identity} card."
        )

    if remaining_cc_slots:
        raise RuntimeError(
            "Clan Castle card remains after Siege selection; "
            "refusing to build an ambiguous attack plan."
        )

    return ClanCastleInteractionResult(
        performed=True,
        inventory=updated_inventory,
        selected_identity=selected_identity,
        selection_result=selection_result,
        arrow_result=arrow_result,
        reason="siege_selection_verified",
        inventory_source=selected_inventory_screenshot,
    )
