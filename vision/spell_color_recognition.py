"""Offline color-histogram recognition for Rage and Freeze spells.

This module does not capture screenshots, call ADB, tap, or deploy.
The input must be a crop of the spell icon, not the full card.
"""
from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

RAGE = "rage_spell"
FREEZE = "freeze_spell"
UNKNOWN = "UNKNOWN"

DEFAULT_MIN_SCORE = 0.60
DEFAULT_MIN_MARGIN = 0.20


@dataclass(frozen=True)
class SpellColorResult:
    spell_type: str
    score: float
    margin: float
    verified: bool
    reason: str


def _read_image(image):
    if isinstance(image, (str, bytes)):
        image = cv2.imread(str(image), cv2.IMREAD_COLOR)
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim != 3 or image.shape[2] != 3:
        return None
    return image


def _histogram(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1], None, [36, 32], [0, 180, 0, 256]
    )
    return hist.astype(np.float32)


def classify_spell_icon(
    icon_image,
    templates: Mapping[str, object],
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> SpellColorResult:
    """Classify a spell icon; reject low-scoring or ambiguous matches."""
    def reject(reason, score=0.0, margin=0.0):
        return SpellColorResult(UNKNOWN, float(score), float(margin), False, reason)

    if not 0.0 <= min_score <= 1.0 or not 0.0 <= min_margin <= 2.0:
        return reject("invalid acceptance settings")

    candidate = _read_image(icon_image)
    if candidate is None:
        return reject("invalid or empty spell crop")

    if not isinstance(templates, Mapping):
        return reject("templates must be a mapping")

    scores = []
    for label in (RAGE, FREEZE):
        template = _read_image(templates.get(label))
        if template is None:
            return reject(f"missing or invalid template: {label}")

        score = float(cv2.compareHist(
            _histogram(candidate),
            _histogram(template),
            cv2.HISTCMP_CORREL,
        ))
        if not np.isfinite(score):
            return reject("non-finite histogram score")

        scores.append((label, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    best_label, best_score = scores[0]
    margin = best_score - scores[1][1]

    if best_score < min_score:
        return reject("best color similarity below threshold", best_score, margin)
    if margin < min_margin:
        return reject("color match is ambiguous", best_score, margin)

    return SpellColorResult(
        best_label, best_score, margin, True,
        "spell color histogram matched; offline result only",
    )
