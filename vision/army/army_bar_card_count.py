"""Read how many units one Army Bar card still has during a battle."""

from vision.army.army_bar_availability import classify_army_bar_availability
from vision.army.army_bar_dynamic_crop import extract_dynamic_card_crops
from vision.army.army_bar_quantity_region import extract_quantity_region
from vision.army.army_bar_slot_discovery import discover_army_bar_slots


def read_card_count(screenshot, card_x):
    """Return the count on the card at ``card_x``, or None when it is unclear.

    Use this for troop and spell cards only. Hero and siege cards have no count,
    and their artwork can be misread as one.
    """
    discovery = discover_army_bar_slots(screenshot)
    if not discovery.accepted:
        return None
    extraction = extract_dynamic_card_crops(screenshot, discovery)
    if not extraction.accepted:
        return None
    for card in extraction.crops:
        if not card.accepted or card.image is None:
            continue
        left, _, right, _ = card.card_bounds
        if left <= card_x < right:
            result = classify_army_bar_availability(
                extract_quantity_region(card.image).badge_image
            )
            return result.count if result.verified else None
    return None
