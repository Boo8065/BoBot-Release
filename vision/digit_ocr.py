"""FunReason-compatible fixed-font digit matcher, adapted to BoBot asset paths.

This module reads numbers from a supplied image crop only. It does not capture
screenshots, interact with ADB, or issue taps.
"""
from __future__ import annotations

import glob
from pathlib import Path

import cv2
import numpy as np

_CH, _CW = 22, 20
DIGIT_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "assets" / "loot_digits"
_SAMPLES = None
_SLASH = None


def _canvas(mask):
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    glyph = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    width = min(_CW, max(1, round(glyph.shape[1] * _CH / glyph.shape[0])))
    glyph = cv2.resize(glyph, (width, _CH), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((_CH, _CW), np.float32)
    x0 = (_CW - width) // 2
    out[:, x0:x0 + width] = (glyph > 0)
    return out


def _load_samples():
    global _SAMPLES
    if _SAMPLES is None:
        if not DIGIT_TEMPLATE_DIR.is_dir():
            raise FileNotFoundError(
                f"Digit template directory missing: {DIGIT_TEMPLATE_DIR}"
            )
        _SAMPLES = []
        for path in glob.glob(str(DIGIT_TEMPLATE_DIR / "*.png")):
            try:
                number = int(Path(path).name.split("_")[0].split(".")[0])
            except ValueError:
                continue
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            canvas = _canvas(image) if image is not None else None
            if canvas is not None:
                _SAMPLES.append((number, canvas))
        if not _SAMPLES:
            raise RuntimeError(f"No usable digit samples found in {DIGIT_TEMPLATE_DIR}")
    return _SAMPLES


def _segment(roi_bgr, thr=200, min_component_height=None):
    if roi_bgr is None or roi_bgr.size == 0 or roi_bgr.ndim != 3:
        return []
    white = (roi_bgr.min(axis=2) > thr).astype("uint8") * 255

    if min_component_height is not None:
        if min_component_height < 1:
            raise ValueError("min_component_height must be at least 1")
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (white > 0).astype("uint8"), connectivity=8
        )
        cleaned = np.zeros_like(white)
        for component_id in range(1, count):
            _, _, _, height, _ = stats[component_id]
            if height >= min_component_height:
                cleaned[labels == component_id] = 255
        white = cleaned
    columns = (white > 0).sum(axis=0) > 0
    segments, start = [], None
    for index, present in enumerate(columns):
        if present and start is None:
            start = index
        if not present and start is not None:
            segments.append((start, index))
            start = None
    if start is not None:
        segments.append((start, len(columns)))
    boxes = []
    for left, right in segments:
        if right - left < 3:
            continue
        glyph = white[:, left:right]
        ys = np.where(glyph.max(axis=1) > 0)[0]
        if not len(ys):
            continue
        height = ys.max() - ys.min() + 1
        if height >= 8:
            boxes.append((glyph[ys.min():ys.max() + 1], height))
    if not boxes:
        return []
    median_height = sorted(height for _, height in boxes)[len(boxes) // 2]
    return [glyph for glyph, height in boxes
            if 0.6 * median_height <= height <= 1.4 * median_height]


def _match(glyph):
    canvas = _canvas(glyph)
    if canvas is None:
        return None, -1.0
    best_number, best_score = None, -1.0
    for number, sample in _load_samples():
        score = 1.0 - float(np.abs(canvas - sample).mean())
        if score > best_score:
            best_number, best_score = number, score
    return best_number, best_score

def _match_with_margin(glyph):
    """Return best digit, best score, and margin over the next distinct digit."""
    canvas = _canvas(glyph)
    if canvas is None:
        return None, -1.0, 0.0

    best_by_digit = {}
    for number, sample in _load_samples():
        score = 1.0 - float(np.abs(canvas - sample).mean())
        if score > best_by_digit.get(number, -1.0):
            best_by_digit[number] = score

    if not best_by_digit:
        return None, -1.0, 0.0

    ranked = sorted(
        best_by_digit.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    best_digit, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else -1.0

    return best_digit, best_score, best_score - second_score


def _slash():
    global _SLASH
    if _SLASH is None:
        path = DIGIT_TEMPLATE_DIR / "slash.png"
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        _SLASH = _canvas(image) if image is not None else None
    return _SLASH



def _trim_vertical(glyph):
    """Remove empty top and bottom rows from a glyph fragment."""
    ys = np.where((glyph > 0).any(axis=1))[0]
    if len(ys) == 0:
        return glyph
    return glyph[ys.min():ys.max() + 1, :]


def _best_confident_split(glyph, min_score, min_margin):
    """Find the strongest confident two-digit split of a wide glyph."""
    candidates = []

    for split in range(4, glyph.shape[1] - 3):
        left = _trim_vertical(glyph[:, :split])
        right = _trim_vertical(glyph[:, split:])

        left_digit, left_score, left_margin = _match_with_margin(left)
        right_digit, right_score, right_margin = _match_with_margin(right)

        if left_digit is None or right_digit is None:
            continue

        if left_score < min_score or right_score < min_score:
            continue

        if min_margin is not None:
            if left_margin < min_margin or right_margin < min_margin:
                continue

        candidates.append({
            "digits": (left_digit, right_digit),
            "minimum_score": min(left_score, right_score),
            "combined_score": left_score + right_score,
            "minimum_margin": min(left_margin, right_margin),
        })

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            item["minimum_score"],
            item["combined_score"],
            item["minimum_margin"],
        ),
        reverse=True,
    )

    return candidates[0]["digits"]

def read_int(
    roi_bgr,
    thr=200,
    min_score=0.70,
    min_margin=None,
    min_component_height=None,
    recover_wide_glyphs=False,
):
    """Return an integer or None when the ROI is blank or ambiguous."""
    digits = []
    if min_component_height is None:
        glyphs = _segment(roi_bgr, thr)
    else:
        glyphs = _segment(
            roi_bgr,
            thr,
            min_component_height=min_component_height,
        )

    median_height = None
    if recover_wide_glyphs and glyphs:
        heights = sorted(glyph.shape[0] for glyph in glyphs)
        median_height = heights[len(heights) // 2]

    for glyph in glyphs:
        if (
            recover_wide_glyphs
            and glyph.shape[1] > 1.40 * median_height
        ):
            split_digits = _best_confident_split(
                glyph,
                min_score=min_score,
                min_margin=min_margin,
            )
            if split_digits is not None:
                digits.extend(str(digit) for digit in split_digits)
                continue

        if min_margin is None:
            digit, score = _match(glyph)
        else:
            digit, score, margin = _match_with_margin(glyph)
            if margin < min_margin:
                return None
        if digit is None or score < min_score:
            return None
        digits.append(str(digit))
    if not digits:
        return None
    return int("".join(digits))

