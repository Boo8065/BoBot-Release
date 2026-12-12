"""Read the running upgrade at the top of the Research and Pets panels.

The panel always opens in the same place, so the bar is read at fixed coordinates.
Anything unclear is reported as unknown instead of guessed.
"""

from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from core.ocr.windows_ocr import read_lines
from vision.common.digit_ocr import read_int

FRAME_SHAPE = (900, 1600, 3)
TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "assets" / "village_status"

TIME_UNKNOWN = "time unknown"

# Free and total slots, shown on each tab at the bottom of the panel.
COUNTERS = {
    "workers": (1207, 1218, 1226, 1239),
    "research": (1316, 1328, 1337, 1347),
    "pet": (1532, 1544, 1552, 1563),
}

# The bar has a black line above and below it. The rows of the list do not.
BAR_LINES = (70, 71, 110, 111)
BAR_COLUMNS = slice(1200, 1580)
BAR_MIDDLE = 90
LINE_MAX = 30
NAME_AREA = (slice(74, 106), slice(1186, 1400))
TIMER_AREA = (slice(76, 104), slice(1440, 1566))

TIMER_THRESHOLDS = (195, 205, 215)
GLYPH_MIN_HEIGHT = 9
GLYPH_MIN_PIXELS = 12
# A wider gap separates the time from the helper portrait on its left.
GLYPH_MAX_GAP = 9
# The time always ends this close to the stopwatch; otherwise part of it is hidden.
TIMER_MAX_END_GAP = 8
# Below this margin a 9 can be taken for a 5.
DIGIT_MIN_MARGIN = 0.05
# The panel's own 9 settles it when the digit reader is unsure. Real ones score 0.88
# or more; other unsure digits stay below 0.65.
NINE_FILES = ("digit_9_1", "digit_9_2")
NINE_MIN_SCORE = 0.85
# Real letters score 0.77 or more; digits stay below 0.65.
UNIT_MIN_SCORE = 0.72
UNIT_MIN_MARGIN = 0.10
# The same letter is drawn in slightly different sizes depending on its position.
UNIT_FILES = {"d": ("d_1", "d_2", "d_3"), "h": ("h_1", "h_2"), "m": ("m_1",)}
# There is no sample of seconds yet, so a time with seconds is not read.
TIMER_PATTERN = re.compile(r"(?=.)(?:(\d{1,3})d)?(?:(\d{1,2})h)?(?:(\d{1,2})m)?")

NAME_THRESHOLDS = (125, 160, 180, 200, 220, 240)
# Readings that must agree before a name outside the lists is accepted.
UNLISTED_NAME_VOTES = 4

PET_NAMES = (
    "Angry Jelly", "Diggy", "Electro Owl", "Frosty", "L.A.S.S.I.",
    "Greedy Raven", "Mighty Yak", "Phoenix", "Poison Lizard", "Sneezy",
    "Spirit Fox", "Unicorn",
)
# The lists only correct OCR text. A new name is still accepted when it reads clearly.
RESEARCH_NAMES = (
    "Angry Spell", "Apprentice Warden", "Archer", "Baby Dragon",
    "Balloon", "Bat Spell", "Barbarian", "Battle Blimp", "Battle Drill", "Bowler",
    "Clone Spell", "Druid", "Dragon", "Dragon Rider", "Earthquake Spell",
    "Electro Dragon", "Electro Titan", "Flame Flinger", "Freeze Spell", "Furnace",
    "Giant", "Goblin", "Golem", "Haste Spell", "Headhunter", "Healer",
    "Healing Spell", "Hog Rider", "Ice Block Spell", "Ice Golem",
    "Invisibility Spell", "Jump Spell", "Lava Hound", "Lightning Spell",
    "Log Launcher", "Meteor Golem", "Miner", "Minion", "Overgrowth Spell",
    "P.E.K.K.A.", "Poison Spell", "Rage Spell", "Recall Spell", "Revive Spell",
    "Root Rider", "Ruin Witch", "Siege Barracks", "Skeleton Spell", "Sky Wagon",
    "Stone Slammer", "Thrower", "Totem Spell", "Troop Launcher", "Valkyrie",
    "Wall Breaker", "Wall Wrecker", "Witch", "Wizard", "Yeti",
)
KNOWN_NAMES = {"research": RESEARCH_NAMES, "pet": PET_NAMES}


def _is_frame(frame):
    return isinstance(frame, np.ndarray) and frame.shape == FRAME_SHAPE


def read_counter(frame, tab):
    """Return (free, total) from the tab at the bottom, or None."""
    if not _is_frame(frame):
        return None
    left, split_left, split_right, right = COUNTERS[tab]
    free = read_int(frame[853:873, left:split_left], thr=220)
    total = read_int(frame[853:873, split_right:right], thr=220)
    if free is None or total is None or not 0 <= free <= total <= 9 or total == 0:
        return None
    return free, total


def has_upgrade_bar(frame):
    """True when the bar of a running upgrade is at its fixed place."""
    if not _is_frame(frame):
        return False
    brightness = frame[:, BAR_COLUMNS].max(axis=2)
    return (
        all(np.median(brightness[y]) <= LINE_MAX for y in BAR_LINES)
        and np.median(brightness[BAR_MIDDLE]) > LINE_MAX
    )


def read_upgrade(frame, tab):
    """Return the running upgrade, "None" when the slot is free, or None if unclear."""
    counter = read_counter(frame, tab)
    if counter == (1, 1):
        return "None"
    if counter != (0, 1):
        return None
    name = read_name(frame, tab)
    if name is None:
        return None
    return f"{name} ({read_time(frame) or TIME_UNKNOWN})"


def read_time(frame):
    """Return a time such as "3d 10h", or None unless two thresholds agree."""
    if not has_upgrade_bar(frame):
        return None
    area = frame[TIMER_AREA]
    readings = Counter(
        value for value in (_read_time_at(area, thr) for thr in TIMER_THRESHOLDS)
        if value is not None
    )
    if len(readings) != 1:
        return None
    value, votes = readings.popitem()
    return value if votes >= 2 else None


def _read_time_at(area, threshold):
    text = ""
    for glyph in _time_glyphs(area, threshold):
        unit = _read_unit(glyph)
        if unit is not None:
            text += unit
            continue
        digit = _read_digit(glyph)
        if digit is None:
            return None
        text += str(digit)
    match = TIMER_PATTERN.fullmatch(text)
    if match is None:
        return None
    _, hours, minutes = match.groups()
    if int(hours or 0) > 23 or int(minutes or 0) > 59:
        return None
    return re.sub(r"(?<=[dh])(?=\d)", " ", text)


def _time_glyphs(area, threshold):
    """Return a mask for each of the time's characters, from left to right."""
    white = (area.min(axis=2) > threshold).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    boxes = sorted(
        (int(x), int(y), int(width), int(height), number)
        for number, (x, y, width, height, pixels) in enumerate(stats)
        if number and height >= GLYPH_MIN_HEIGHT and pixels >= GLYPH_MIN_PIXELS
    )
    if not boxes:
        return []
    x, _, width, _, _ = boxes[-1]
    if area.shape[1] - (x + width) > TIMER_MAX_END_GAP:
        return []
    glyphs, next_left = [], None
    for x, y, width, height, number in reversed(boxes):
        if next_left is not None and next_left - (x + width) > GLYPH_MAX_GAP:
            break
        # Other characters may reach into the box, so keep only this one.
        glyph = labels[y:y + height, x:x + width] == number
        glyphs.insert(0, np.pad(glyph, 2))
        next_left = x
    return glyphs


def _shape(white):
    """Return the character scaled to a fixed size, keeping its proportions."""
    ys, xs = np.nonzero(white)
    glyph = white[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    width = min(24, max(1, round(glyph.shape[1] * 24 / glyph.shape[0])))
    canvas = np.zeros((24, 24), np.float32)
    left = (24 - width) // 2
    canvas[:, left:left + width] = cv2.resize(glyph, (width, 24)) > 0.5
    return canvas


@lru_cache(maxsize=16)
def _template(name):
    path = TEMPLATE_DIR / f"{name}.png"
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Upgrade time template missing: {path}")
    return _shape(image > 127)


def _score(glyph, names):
    """Return how much of the character's shape overlaps the closest template."""
    shape = _shape(glyph)
    return max(
        float((shape * template).sum() / np.maximum(shape, template).sum())
        for template in map(_template, names)
    )


def _read_digit(glyph):
    digit = read_int(
        cv2.merge([glyph.astype(np.uint8) * 255] * 3), min_margin=DIGIT_MIN_MARGIN
    )
    if digit is None and _score(glyph, NINE_FILES) >= NINE_MIN_SCORE:
        return 9
    return digit


def _read_unit(glyph):
    scores = {
        unit: _score(glyph, [f"unit_{name}" for name in names])
        for unit, names in UNIT_FILES.items()
    }
    runner_up, best = sorted(scores, key=scores.get)[-2:]
    if (
        scores[best] >= UNIT_MIN_SCORE
        and scores[best] - scores[runner_up] >= UNIT_MIN_MARGIN
    ):
        return best
    return None


def read_name(frame, tab):
    """Return the name on the bar, or None when the readings do not agree."""
    if not has_upgrade_bar(frame):
        return None
    candidates = _name_candidates(frame[NAME_AREA])
    known = _known_name(candidates, KNOWN_NAMES[tab])
    if known is not None:
        return known
    votes = Counter(candidate.title() for candidate in candidates)
    if votes:
        name, count = votes.most_common(1)[0]
        if count >= UNLISTED_NAME_VOTES:
            return name
    return None


def _label(crop, threshold):
    letters = np.where(crop.min(axis=2) > threshold, 0, 255).astype(np.uint8)
    canvas = cv2.copyMakeBorder(letters, 4, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
    lines = read_lines(
        cv2.resize(canvas, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    )
    return lines[0]["text"].strip() if len(lines) == 1 else ""


def _name_candidates(crop):
    candidates = []
    for threshold in NAME_THRESHOLDS:
        text = _label(crop, threshold)
        if re.fullmatch(r"[\w .'-]+", text) and any(char.isalpha() for char in text):
            candidates.append(text)
    return candidates


def _normalized(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _known_name(candidates, names, *, minimum_score=0.78, minimum_margin=0.05):
    """Correct noisy OCR only when several readings support a known name."""
    if len(candidates) < 2:
        return None
    ranked = []
    for name in names:
        scores = sorted(
            (
                SequenceMatcher(None, _normalized(candidate), _normalized(name)).ratio()
                for candidate in candidates
            ),
            reverse=True,
        )[:3]
        ranked.append((sum(scores) / len(scores), name))
    ranked.sort(reverse=True)
    (best, name), (runner_up, _) = ranked[:2]
    if best >= minimum_score and best - runner_up >= minimum_margin:
        return name
    return None
