"""Recognize the "Pick a Reward!" popup and the cards it offers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from vision.common.image_input import load_image

EVENT_CURRENCY = "event_currency"
RESOURCE = "resource"

TEMPLATE_DIR = Path("assets") / "pick_a_reward"
# The card text is cream or light gray over a dimmed battlefield.
TEXT_BRIGHTNESS = 150
TEXT_THRESHOLD = 0.75
# "Gold" is short, and "Golem" scores 0.83 against it.
GOLD_THRESHOLD = 0.90
FULL_THRESHOLD = 0.70
THUMBS_UP_THRESHOLD = 0.75
# Cards are slightly larger in the final popup. Full cards shrink to about 0.77,
# so their labels are out of range and cannot be read as a selectable card.
CARD_SCALES = tuple(step / 100 for step in range(92, 110, 2))
FULL_SCALES = (0.95, 1.0, 1.05, 1.1, 1.2, 1.3)
# Left, middle, and right card columns in a 1600x900 frame.
CARD_COLUMNS = ((345, 625), (660, 945), (985, 1285))


@dataclass(frozen=True)
class _Layout:
    name: str
    banner: str
    banner_roi: tuple[int, int, int, int]
    red_roi: tuple[int, int, int, int]
    tap_y: int


_LAYOUTS = (
    _Layout(
        "battle", "banner_battle", (660, 125, 950, 182), (560, 130, 1040, 176), 470
    ),
    _Layout(
        "final", "banner_final", (665, 222, 940, 280), (580, 234, 1030, 268), 505
    ),
)


@dataclass(frozen=True)
class RewardCard:
    """One card. ``kind`` is None for troops and anything not recognized."""

    slot: int
    kind: str | None
    name: str
    full: bool
    thumbs_up: bool
    center: tuple[int, int]


@dataclass(frozen=True)
class RewardPopup:
    stage: str
    cards: tuple[RewardCard, ...]


@lru_cache(maxsize=32)
def _template(project_dir, name):
    path = Path(project_dir) / TEMPLATE_DIR / f"{name}.png"
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Pick a Reward template missing: {path}")
    return image


def _text_mask(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.where(gray >= TEXT_BRIGHTNESS, 255, 0).astype(np.uint8)


def _best_match(region, template, scales, *, text):
    """Return (score, left, top, width, height) of the best match in ``region``."""
    best = (-1.0, 0, 0, 0, 0)
    search = _text_mask(region) if text else region
    for scale in scales:
        sized = template
        if scale != 1.0:
            sized = cv2.resize(
                template, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
            )
        height, width = sized.shape[:2]
        if height > region.shape[0] or width > region.shape[1]:
            continue
        result = cv2.matchTemplate(
            search, _text_mask(sized) if text else sized, cv2.TM_CCOEFF_NORMED
        )
        _, score, _, (left, top) = cv2.minMaxLoc(result)
        if score > best[0]:
            best = (float(score), left, top, width, height)
    return best


def _is_whole_label(region, match):
    """Reject a label that is part of a longer one, such as "Elixir Golem"."""
    _, left, top, width, height = match
    mask = _text_mask(region[top:top + height])
    before = mask[:, max(0, left - 45):max(0, left - 3)]
    after = mask[:, left + width + 3:left + width + 45]
    return not any(side.size and np.mean(side > 0) > 0.06 for side in (before, after))


def _find_layout(frame, project_dir):
    for layout in _LAYOUTS:
        left, top, right, bottom = layout.red_roi
        hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        red = ((hue < 7) | (hue > 173)) & (saturation > 150) & (value > 90)
        if red.mean() < 0.5:
            continue
        left, top, right, bottom = layout.banner_roi
        match = _best_match(
            frame[top:bottom, left:right], _template(project_dir, layout.banner),
            (1.0,), text=True,
        )
        if match[0] >= TEXT_THRESHOLD:
            return layout
    return None


def _read_card(frame, slot, layout, project_dir):
    left, right = CARD_COLUMNS[slot]
    # Stay inside the card frame, whose bright edge would read as text.
    label = frame[525:655, left + 35:right - 30]
    kind, name = None, "unrecognized"
    for template, card_kind, card_name, threshold in (
        ("event_currency", EVENT_CURRENCY, "Event Currency", TEXT_THRESHOLD),
        ("dark_elixir", RESOURCE, "Dark Elixir", TEXT_THRESHOLD),
        ("elixir", RESOURCE, "Elixir", TEXT_THRESHOLD),
        ("gold", RESOURCE, "Gold", GOLD_THRESHOLD),
    ):
        match = _best_match(
            label, _template(project_dir, template), CARD_SCALES, text=True
        )
        if match[0] >= threshold and _is_whole_label(label, match):
            kind, name = card_kind, card_name
            break
    full = _best_match(
        frame[280:420, left:left + 180], _template(project_dir, "full"),
        FULL_SCALES, text=True,
    )
    thumbs_up = _best_match(
        frame[275:400, right - 150:right], _template(project_dir, "thumbs_up"),
        CARD_SCALES, text=False,
    )
    return RewardCard(
        slot=slot, kind=kind, name=name, full=full[0] >= FULL_THRESHOLD,
        thumbs_up=thumbs_up[0] >= THUMBS_UP_THRESHOLD,
        center=((left + right) // 2, layout.tap_y),
    )


def detect_pick_a_reward(screenshot, *, project_dir):
    """Return the open popup and its cards, or None when it is not on screen."""
    frame = load_image(screenshot, cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (900, 1600):
        return None
    project_dir = str(project_dir)
    layout = _find_layout(frame, project_dir)
    if layout is None:
        return None
    return RewardPopup(
        layout.name,
        tuple(_read_card(frame, slot, layout, project_dir) for slot in range(3)),
    )
