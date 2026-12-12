"""Tell whether a deployed hero's ability is still unused, from its Army Bar card.

A hero card gains a health bar once the hero is deployed. Its portrait keeps its
color until the ability is used, then turns grey.
"""

import cv2
import numpy as np

from vision.army.army_bar_slot_discovery import discover_army_bar_slots

READY = "ready"
USED = "used"
NO_HEALTH_BAR = "no health bar"
UNCLEAR = "unclear"

# The bar is a solid green strip inside a dark frame. Bright grass above a card can
# match the color, but not the frame.
_BAR_TOP, _BAR_BOTTOM = 710, 738
_BAR_LOW, _BAR_HIGH = (40, 215, 70), (62, 255, 255)
_BAR_MIN_FILL = 0.25
_BAR_ROWS = range(7, 15)
_FRAME_MAX_BRIGHTNESS = 60
_FRAME_MIN_DARK = 0.8
# Clear of the ability icon, the hero level, and the equipment badge.
_PORTRAIT_TOP, _PORTRAIT_BOTTOM = 790, 850
_COLOR_SATURATION = 70.0
_GREY_SATURATION = 10.0


def read_hero_ability(screenshot, card_x):
    """Return READY, USED, NO_HEALTH_BAR or UNCLEAR for the card at ``card_x``."""
    discovery = discover_army_bar_slots(screenshot)
    if not discovery.accepted:
        return UNCLEAR
    bounds = next(
        (
            slot.card_bounds for slot in discovery.slots
            if slot.card_bounds[0] <= card_x < slot.card_bounds[2]
        ),
        None,
    )
    if bounds is None:
        return UNCLEAR
    left, _, right, _ = bounds
    hsv = cv2.cvtColor(screenshot, cv2.COLOR_BGR2HSV)
    if not _has_health_bar(hsv[_BAR_TOP:_BAR_BOTTOM, left + 12:right - 10]):
        return NO_HEALTH_BAR
    portrait = hsv[_PORTRAIT_TOP:_PORTRAIT_BOTTOM, left + 45:right - 15, 1]
    saturation = float(portrait.mean())
    if saturation >= _COLOR_SATURATION:
        return READY
    return USED if saturation <= _GREY_SATURATION else UNCLEAR


def _has_health_bar(area):
    """A low, red bar does not count, so a dying hero is left alone."""
    green = cv2.inRange(area, _BAR_LOW, _BAR_HIGH) > 0
    filled = green.mean(axis=1) >= _BAR_MIN_FILL
    edges = np.flatnonzero(np.diff(np.r_[False, filled, False].astype(np.int8)))
    if len(edges) != 2 or edges[1] - edges[0] not in _BAR_ROWS:
        return False
    top, bottom = edges
    if top < 2 or bottom + 2 > len(area):
        return False
    columns = green[top:bottom].mean(axis=0) >= 0.8
    if columns.mean() < _BAR_MIN_FILL:
        return False
    return all(
        (area[row, columns, 2] <= _FRAME_MAX_BRIGHTNESS).mean() >= _FRAME_MIN_DARK
        for row in (top - 2, bottom + 1)
    )
