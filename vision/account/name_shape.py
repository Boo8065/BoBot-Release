"""Trim the Home Village name label and compare learned name shapes.

The village name is drawn in white letters with a dark outline. Snow and
other light scenery can show through next to the label, so the letters are
picked out as connected white parts of letter size that form one line
starting at the left edge of the crop. Snow specks and far-away white
patches are left out.

A *name shape* is the binary mask of those letters, cropped tight. It holds
no text and no font: BoBot learns one per account from the game itself
after OCR has verified the account, and compares later screens with it.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

# Brightness cutoffs (minimum of B, G, R) for white letter pixels.
SHAPE_CUTOFF = 205
OCR_CUTOFFS = (205, 220)

# Letter parts, in pixels of the 39-pixel-tall name crop.
_LETTER_MIN_HEIGHT = 10
_LETTER_MAX_HEIGHT = 26
_LETTER_MAX_TOP = 16
_LETTER_MAX_WIDTH = 32
_LETTER_MIN_AREA = 30
_FIRST_LETTER_MAX_X = 20
# Letter gaps are 1-3 px and word gaps 10-11 px; snow is usually 50+ px away.
_MAX_LETTER_GAP = 18
# Dots of i and j sit above a letter stem.
_DOT_MIN_AREA = 6

# Shape matching (see tests/test_account_name_frames.py for the evidence).
SHAPE_MIN_SCORE = 0.85
SHAPE_MIN_MARGIN = 0.08
# "Thick" mismatched pixels allowed after alignment: pixels that differ in a
# patch at least 2x2 pixels big. Edge pixels that flicker with the scenery
# behind the name (up to 22 of them on the saved frames) do not count. The
# same name left 0 on the saved frames; a one-letter change in drawn test
# names left 14 or more, and different saved names 284 or more.
SHAPE_MAX_MISMATCH = 6
_THICK = np.ones((2, 2), dtype=np.uint8)
_SHIFT = 2
# PNG text key holding the village name a shape was learned for.
_NAME_KEY = "bobot_village_name"


@dataclass(frozen=True)
class ShapeMatch:
    account: str | None
    best_score: float
    next_score: float
    best_account: str | None
    best_mismatch: int | None


def name_letter_mask(crop, cutoff=SHAPE_CUTOFF):
    """Return the tight 0/255 mask of the name letters, or None."""
    if crop is None or getattr(crop, "ndim", 0) != 3 or crop.size == 0:
        return None
    white = (crop.min(axis=2) > cutoff).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    left_of = stats[:, cv2.CC_STAT_LEFT]
    top_of = stats[:, cv2.CC_STAT_TOP]
    width_of = stats[:, cv2.CC_STAT_WIDTH]
    height_of = stats[:, cv2.CC_STAT_HEIGHT]
    area_of = stats[:, cv2.CC_STAT_AREA]
    letters = sorted(
        (
            index for index in range(1, count)
            if _LETTER_MIN_HEIGHT <= height_of[index] <= _LETTER_MAX_HEIGHT
            and top_of[index] <= _LETTER_MAX_TOP
            and width_of[index] <= _LETTER_MAX_WIDTH
            and area_of[index] >= _LETTER_MIN_AREA
        ),
        key=lambda index: left_of[index],
    )
    if not letters or left_of[letters[0]] > _FIRST_LETTER_MAX_X:
        return None
    kept = [letters[0]]
    right = left_of[letters[0]] + width_of[letters[0]]
    for index in letters[1:]:
        if left_of[index] - right > _MAX_LETTER_GAP:
            break
        kept.append(index)
        right = max(right, left_of[index] + width_of[index])
    start = left_of[kept[0]]
    letter_bottom = max(top_of[index] + height_of[index] for index in kept)
    for index in range(1, count):
        if index in kept or area_of[index] < _DOT_MIN_AREA:
            continue
        center = left_of[index] + width_of[index] / 2
        bottom = top_of[index] + height_of[index]
        if (
            start <= center <= right
            and top_of[index] <= _LETTER_MAX_TOP
            and bottom <= letter_bottom
        ):
            kept.append(index)
    mask = np.isin(labels, kept)
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    trimmed = mask[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    return np.where(trimmed, 255, 0).astype(np.uint8)


def extract_name_shape(crop):
    """Return the learned-shape mask for a Home Village name crop, or None."""
    return name_letter_mask(crop, SHAPE_CUTOFF)


def trimmed_ocr_image(crop, cutoff):
    """Black name letters on white, enlarged for OCR, or None without letters."""
    mask = name_letter_mask(crop, cutoff)
    if mask is None:
        return None
    image = np.where(mask > 0, 0, 255).astype(np.uint8)
    image = cv2.copyMakeBorder(image, 6, 6, 8, 8, cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)


def compare_name_shapes(first, second):
    """Return ``(score, mismatched_pixels)`` for two name shapes.

    The score runs from 0 (unrelated) to 1 (identical): the best intersection
    over union of the letter pixels over shifts of up to two pixels, so a
    one-pixel crop difference does not matter. ``mismatched_pixels`` counts
    the pixels that still differ at that shift in patches at least 2x2
    pixels big, so thin edge differences are ignored. A long name with one
    different letter can still score high, but it leaves a thick patch of
    mismatched pixels, while the same name leaves none.
    """
    if first is None or second is None or first.size == 0 or second.size == 0:
        return 0.0, None
    a = first > 0
    b = second > 0
    height = max(a.shape[0], b.shape[0]) + 2 * _SHIFT
    width = max(a.shape[1], b.shape[1]) + 2 * _SHIFT
    base = np.zeros((height, width), dtype=bool)
    base[_SHIFT:_SHIFT + a.shape[0], _SHIFT:_SHIFT + a.shape[1]] = a
    best_score, best_mismatch = 0.0, None
    for dy in range(2 * _SHIFT + 1):
        for dx in range(2 * _SHIFT + 1):
            moved = np.zeros_like(base)
            moved[dy:dy + b.shape[0], dx:dx + b.shape[1]] = b
            union = np.count_nonzero(base | moved)
            if not union:
                continue
            score = np.count_nonzero(base & moved) / union
            if score > best_score:
                best_score = score
                differ = (base ^ moved).astype(np.uint8)
                best_mismatch = int(np.count_nonzero(cv2.erode(differ, _THICK)))
    return float(best_score), best_mismatch


def shape_similarity(first, second):
    """Score two name shapes from 0 (unrelated) to 1 (identical)."""
    return compare_name_shapes(first, second)[0]


def shapes_agree(first, second):
    """True when two shapes pass both the score and the mismatch limits."""
    score, mismatch = compare_name_shapes(first, second)
    return score >= SHAPE_MIN_SCORE and mismatch is not None \
        and mismatch <= SHAPE_MAX_MISMATCH


def match_name_shape(shape, references, *, min_score=SHAPE_MIN_SCORE,
                     min_margin=SHAPE_MIN_MARGIN, max_mismatch=SHAPE_MAX_MISMATCH):
    """Pick the one reference that clearly matches ``shape``.

    ``references`` maps account ids to saved shapes. The best score must
    reach ``min_score``, beat the next account by ``min_margin``, and leave
    at most ``max_mismatch`` differing pixels.
    """
    results = sorted(
        ((*compare_name_shapes(shape, reference), account)
         for account, reference in references.items() if reference is not None),
        key=lambda item: item[0],
        reverse=True,
    )
    if not results:
        return ShapeMatch(None, 0.0, 0.0, None, None)
    best_score, best_mismatch, best_account = results[0]
    next_score = results[1][0] if len(results) > 1 else 0.0
    accepted = (
        best_score >= min_score
        and best_score - next_score >= min_margin
        and best_mismatch is not None
        and best_mismatch <= max_mismatch
    )
    return ShapeMatch(
        best_account if accepted else None, best_score, next_score, best_account,
        best_mismatch,
    )


def load_name_shape(path, village_name):
    """Read a saved shape learned for ``village_name``.

    Returns None when the file is missing, unreadable, or was learned for a
    different village name (for example after the profile slots changed).
    """
    path = Path(path)
    if not path.is_file():
        return None
    try:
        with Image.open(path) as image:
            image.load()
            saved_name = image.text.get(_NAME_KEY, "")
            pixels = np.array(image.convert("L"))
    except (OSError, ValueError):
        return None
    if not _same_name(saved_name, village_name) or pixels.size == 0:
        return None
    return np.where(pixels > 127, 255, 0).astype(np.uint8)


def save_name_shape(path, shape, village_name):
    """Write a shape PNG for ``village_name`` atomically."""
    path = Path(path)
    info = PngInfo()
    info.add_text(_NAME_KEY, " ".join(str(village_name).split()))
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(handle, "wb") as stream:
            Image.fromarray(np.ascontiguousarray(shape, dtype=np.uint8), mode="L").save(
                stream, format="PNG", pnginfo=info
            )
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _same_name(saved, expected):
    if not saved or not expected:
        return False
    def fold(value):
        return " ".join(str(value).casefold().split())

    return fold(saved) == fold(expected)
