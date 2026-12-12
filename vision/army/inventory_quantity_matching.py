"""Experimental offline quantity-badge template matcher.

This is a prototype, not a general-purpose OCR engine.
No emulator, ADB, tap, or deployment actions are performed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from vision.army.inventory_quantity import parse_quantity_text


@dataclass(frozen=True)
class QuantityMatch:
    count: int | None
    confidence: float
    reason: str


def _normalize(image: object) -> np.ndarray | None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None
    if image.ndim not in (2, 3):
        return None

    if image.ndim == 3:
        if image.shape[2] == 1:
            image = image[:, :, 0]
        elif image.shape[2] >= 3:
            image = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
        else:
            return None

    if image.dtype != np.uint8:
        try:
            image = np.clip(image, 0, 255).astype(np.uint8)
        except (TypeError, ValueError):
            return None

    return cv2.resize(
        image, (58, 42), interpolation=cv2.INTER_AREA
    )


def match_quantity_badge(
    badge_image: object,
    templates: Mapping[str, Sequence[np.ndarray]],
    *,
    threshold: float = 0.92,
    min_margin: float = 0.03,
    max_count: int = 99,
) -> QuantityMatch:
    """Match a badge against caller-supplied labeled reference images.

    Each mapping key is a label such as 'x8'; each value is a sequence
    of reference badge images. Returns None for invalid, weak, or ambiguous
    matches. Confidence is a normalized pixel-similarity score, not a
    calibrated probability.
    """
    if not 0.0 < threshold <= 1.0:
        return QuantityMatch(None, 0.0, "invalid_threshold")
    if not 0.0 <= min_margin <= 1.0:
        return QuantityMatch(None, 0.0, "invalid_margin")

    candidate = _normalize(badge_image)
    if candidate is None:
        return QuantityMatch(None, 0.0, "invalid_badge")

    scores_by_count: dict[int, float] = {}

    for label, images in templates.items():
        count = parse_quantity_text(label, max_count=max_count)
        if count is None:
            continue

        best_for_count = -1.0
        for image in images:
            reference = _normalize(image)
            if reference is None:
                continue

            difference = np.abs(
                candidate.astype(np.float32)
                - reference.astype(np.float32)
            )
            score = 1.0 - float(np.mean(difference)) / 255.0
            best_for_count = max(best_for_count, score)

        if best_for_count >= 0.0:
            scores_by_count[count] = max(
                scores_by_count.get(count, -1.0), best_for_count
            )

    if not scores_by_count:
        return QuantityMatch(None, 0.0, "no_usable_templates")

    ranked = sorted(
        scores_by_count.items(), key=lambda item: item[1], reverse=True
    )
    best_count, best_score = ranked[0]

    if best_score < threshold:
        return QuantityMatch(None, best_score, "below_threshold")

    if len(ranked) > 1:
        margin = best_score - ranked[1][1]
        if margin < min_margin:
            return QuantityMatch(None, best_score, "ambiguous_match")

    return QuantityMatch(best_count, best_score, "matched")
