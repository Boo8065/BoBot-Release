"""Recognize the Craft Event anvil in Home Village and the crafting window."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from vision.common.digit_ocr import read_int

TEMPLATE_DIR = Path("assets") / "crafting"
FRAME_SHAPE = (900, 1600)

# What shows above the anvil.
CRAFT_LABEL = "craft_label"
COLLECT = "collect"
OTHER = "other"
CUT_OFF = "cut_off"

# Camera drift moves the anvil by up to about 30 px. After a downward swipe it can
# be much lower.
ANVIL_ROI = (430, 0, 680, 450)
SCALES = (0.94, 0.97, 1.0, 1.03, 1.06)
# Real anvils and labels score 0.81 or more; other screens stay below 0.50.
ANVIL_THRESHOLD = 0.65
# The label text sits this far above the top-left corner of the anvil template.
LABEL_OFFSET = (0, -37)
LABEL_SEARCH = 8
LABEL_THRESHOLD = 0.65
# Free materials show in a gold speech bubble. The material inside changes, so only
# the bubble's frame is used. Sizes are in pixels at the normal Home Village zoom.
BUBBLE_HEIGHT = 43
BUBBLE_SEARCH = (-20, -62, 64, 4)
BUBBLE_GOLD = ((20, 190, 120), (28, 255, 230))
BUBBLE_WIDTHS = range(31, 43)
BUBBLE_HEIGHTS = range(35, 48)
BUBBLE_MIN_SIDE = 0.6

WINDOW_THRESHOLD = 0.90
WINDOW_PARTS = {
    "orders_tab": (520, 75, 668, 133),
    "event_title": (113, 152, 358, 214),
    "close": (1480, 45, 1575, 140),
}
# A dialog on top dims the window, and matching alone ignores brightness.
CLOSE_MAX_DIFFERENCE = 25

# What an order shows.
DONE = "done"
READY = "ready"
LOCKED = "locked"
CANNOT_AFFORD = "cannot afford"
UNCLEAR = "unclear"

DONE_THRESHOLD = 0.85
CRAFT_THRESHOLD = 0.90
# Text centers must be this close to the known button position.
CRAFT_MAX_OFFSET = 10
# The text sits elsewhere on the locked gold button.
LOCKED_THRESHOLD = 0.75


@dataclass(frozen=True)
class _Slot:
    """Centers of the green check, the "Craft" text, the points and the two costs."""

    check: tuple[int, int]
    craft: tuple[int, int]
    points: tuple[int, int]
    costs: tuple[tuple[int, int], tuple[int, int]]


# Four normal orders, then the gold one.
SLOTS = (
    _Slot((897, 259), (718, 404), (873, 425), ((703, 341), (824, 341))),
    _Slot((1235, 264), (1070, 402), (1220, 422), ((1055, 339), (1177, 339))),
    _Slot((897, 508), (717, 653), (873, 674), ((703, 590), (824, 590))),
    _Slot((1235, 509), (1070, 647), (1220, 667), ((1055, 585), (1177, 585))),
    _Slot((1502, 270), (1418, 636), (1435, 584), ((1415, 381), (1415, 497))),
)


@dataclass(frozen=True)
class Anvil:
    """``bubble`` is where to collect free materials, or None."""

    center: tuple[int, int]
    above: str
    bubble: tuple[int, int] | None = None


@dataclass(frozen=True)
class Order:
    """One order. Only a READY order has a ``button``. ``points`` may be unread."""

    state: str
    points: int | None = None
    button: tuple[int, int] | None = None


@dataclass(frozen=True)
class CraftWindow:
    close: tuple[int, int]
    orders: tuple[Order, ...]


@lru_cache(maxsize=16)
def _template(project_dir, name):
    path = Path(project_dir) / TEMPLATE_DIR / f"{name}.png"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Crafting template missing: {path}")
    return image


def _match(frame, roi, template):
    """Return (score, left, top) of the best match, in frame coordinates."""
    left, top, right, bottom = roi
    region = frame[top:bottom, left:right]
    if region.shape[0] < template.shape[0] or region.shape[1] < template.shape[1]:
        return -1.0, left, top
    result = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(result)
    return float(score), left + x, top + y


def _best_scale(frame, roi, template):
    """Return (score, left, top, scale) of the best match over the zoom range."""
    return max(
        (*_match(frame, roi, cv2.resize(template, None, fx=scale, fy=scale)), scale)
        for scale in SCALES
    )


def _green(image):
    """Keep only the check's green, so the paper color behind it does not matter."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (35, 150, 90), (60, 255, 255))


def _is_frame(frame):
    return isinstance(frame, np.ndarray) and frame.shape == (*FRAME_SHAPE, 3)


def find_anvil(frame, *, project_dir):
    """Return the anvil and what shows above it, or None when it is not visible."""
    if not _is_frame(frame):
        return None
    template = _template(project_dir, "anvil")
    score, left, top, scale = _best_scale(frame, ANVIL_ROI, template)
    if score < ANVIL_THRESHOLD:
        return None
    height, width = template.shape[:2]
    center = (round(left + width * scale / 2), round(top + height * scale / 2))
    bubble = _find_bubble(frame, left, top)
    if bubble is not None:
        return Anvil(center, COLLECT, bubble)
    return Anvil(center, _read_above(frame, left, top, project_dir))


def _find_bubble(frame, left, top):
    """Return the center of the gold bubble just above the anvil, or None."""
    x1, y1 = max(0, left + BUBBLE_SEARCH[0]), max(0, top + BUBBLE_SEARCH[1])
    region = frame[y1:top + BUBBLE_SEARCH[3], x1:left + BUBBLE_SEARCH[2]]
    gold = cv2.inRange(cv2.cvtColor(region, cv2.COLOR_BGR2HSV), *BUBBLE_GOLD)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(gold)
    for number, (x, y, width, height, _) in enumerate(stats):
        if number == 0 or width not in BUBBLE_WIDTHS or height not in BUBBLE_HEIGHTS:
            continue
        # The frame is a square; the rest of the height is the pointer below it.
        box = labels[y:y + width, x:x + width] == number
        sides = (box[:5], box[-5:], box[:, :6].T, box[:, -6:].T)
        if all(side.any(axis=0).mean() >= BUBBLE_MIN_SIDE for side in sides):
            return int(x1 + x + width // 2), int(y1 + y + width // 2)
    return None


def _read_above(frame, left, top, project_dir):
    label = _template(project_dir, "craft_label")
    height, width = label.shape[:2]
    x, y = left + LABEL_OFFSET[0], top + LABEL_OFFSET[1]
    if y < 0 or top < BUBBLE_HEIGHT - LABEL_SEARCH:
        return CUT_OFF
    roi = (
        max(0, x - LABEL_SEARCH), max(0, y - LABEL_SEARCH),
        x + width + LABEL_SEARCH, y + height + LABEL_SEARCH,
    )
    score = _best_scale(frame, roi, label)[0]
    return CRAFT_LABEL if score >= LABEL_THRESHOLD else OTHER


def detect_craft_window(frame, *, project_dir):
    """Return the open crafting window, or None unless every part matches."""
    if not _is_frame(frame):
        return None
    close = None
    for name, roi in WINDOW_PARTS.items():
        template = _template(project_dir, name)
        score, left, top = _match(frame, roi, template)
        if score < WINDOW_THRESHOLD:
            return None
        if name == "close":
            height, width = template.shape[:2]
            found = frame[top:top + height, left:left + width]
            if cv2.absdiff(found, template).mean() > CLOSE_MAX_DIFFERENCE:
                return None
            close = (left + template.shape[1] // 2, top + template.shape[0] // 2)
    return CraftWindow(
        close, tuple(_read_order(frame, slot, project_dir) for slot in SLOTS)
    )


def is_craft_button(point):
    """True when ``point`` lies on one of the five known "Craft" positions."""
    return any(_is_near(point, slot.craft) for slot in SLOTS)


def _is_near(point, expected):
    return all(
        abs(a - b) <= CRAFT_MAX_OFFSET for a, b in zip(point, expected, strict=True)
    )


def _around(frame, center, half_width, half_height):
    x, y = center
    return frame[y - half_height:y + half_height, x - half_width:x + half_width]


def _color_share(image, low, high):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, low, high).mean() / 255


def _read_order(frame, slot, project_dir):
    check = _green(_template(project_dir, "order_done"))
    corner = _green(_around(frame, slot.check, 40, 35))
    if cv2.matchTemplate(corner, check, cv2.TM_CCOEFF_NORMED).max() >= DONE_THRESHOLD:
        return Order(DONE)

    x, y = slot.craft
    craft = _template(project_dir, "craft_button")
    score, left, top = _match(frame, (x - 70, y - 30, x + 75, y + 30), craft)
    button = (left + craft.shape[1] // 2, top + craft.shape[0] // 2)
    around = _around(frame, button, 60, 20)
    green = _color_share(around, (35, 100, 120), (60, 255, 255))
    gold = _color_share(around, (15, 100, 180), (32, 255, 255))
    points = read_int(_around(frame, slot.points, 42, 14))
    if score >= LOCKED_THRESHOLD and gold > 0.5 and green < 0.1:
        return Order(LOCKED, points)

    costs = [_around(frame, center, 32, 12) for center in slot.costs]
    if any(_red_share(cost) > 0.05 for cost in costs):
        return Order(CANNOT_AFFORD, points)
    costs_are_white = all(
        _color_share(cost, (0, 0, 225), (180, 40, 255)) > 0.15 for cost in costs
    )
    if (
        score >= CRAFT_THRESHOLD and green > 0.6 and costs_are_white
        and _is_near(button, slot.craft)
    ):
        return Order(READY, points, button)
    return Order(UNCLEAR, points)


def _red_share(image):
    return _color_share(image, (0, 90, 200), (8, 255, 255)) + _color_share(
        image, (170, 90, 200), (180, 255, 255)
    )
