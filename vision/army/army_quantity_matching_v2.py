"""Experimental alignment-tolerant army quantity matcher.

Offline image matching only. No ADB, game input, or deployment actions.
The existing inventory_quantity_matching module is not modified.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from vision.army.inventory_quantity import parse_quantity_text


@dataclass(frozen=True)
class QuantityMatchV2:
    count: int | None
    confidence: float
    reason: str


def _gray(image: object) -> np.ndarray | None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None

    if image.ndim == 2:
        result = image
    elif image.ndim == 3 and image.shape[2] >= 3:
        result = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        return None

    if result.dtype != np.uint8:
        result = np.clip(result, 0, 255).astype(np.uint8)

    return result


def _label_mask(gray: np.ndarray) -> np.ndarray:
    """Keep bright label pixels and discard most dark badge background."""
    # Otsu threshold adapts to the brightness of each badge.
    _, mask = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return mask


def _similarity(candidate: np.ndarray, reference: np.ndarray) -> float:
    """Compare label masks using a small translation search."""
    candidate_mask = _label_mask(candidate)
    reference_mask = _label_mask(reference)

    best = 0.0
    height, width = candidate_mask.shape

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(
                candidate_mask,
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            # Dice similarity is less dominated by the dark background.
            a = shifted > 0
            b = reference_mask > 0
            denominator = int(a.sum() + b.sum())
            score = (
                2.0 * int(np.logical_and(a, b).sum()) / denominator
                if denominator else 0.0
            )
            best = max(best, score)

    return best


def match_quantity_badge_v2(
    badge_image: object,
    templates: Mapping[str, Sequence[np.ndarray]],
    *,
    threshold: float = 0.92,
    min_margin: float = 0.03,
    max_count: int = 99,
) -> QuantityMatchV2:
    """Match a badge against labeled reference images; reject weak matches."""
    if not 0.0 < threshold <= 1.0:
        return QuantityMatchV2(None, 0.0, "invalid_threshold")
    if not 0.0 <= min_margin <= 1.0:
        return QuantityMatchV2(None, 0.0, "invalid_margin")

    candidate_gray = _gray(badge_image)
    if candidate_gray is None:
        return QuantityMatchV2(None, 0.0, "invalid_badge")

    candidate = cv2.resize(candidate_gray, (58, 42),
                           interpolation=cv2.INTER_AREA)
    scores: dict[int, float] = {}

    for label, images in templates.items():
        count = parse_quantity_text(label, max_count=max_count)
        if count is None:
            continue

        best = -1.0
        for image in images:
            reference_gray = _gray(image)
            if reference_gray is None:
                continue
            reference = cv2.resize(
                reference_gray, (58, 42), interpolation=cv2.INTER_AREA
            )
            best = max(best, _similarity(candidate, reference))

        if best >= 0:
            scores[count] = max(scores.get(count, -1.0), best)

    if not scores:
        return QuantityMatchV2(None, 0.0, "no_usable_templates")

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    count, confidence = ranked[0]

    if confidence < threshold:
        return QuantityMatchV2(None, confidence, "below_threshold")

    if len(ranked) > 1 and confidence - ranked[1][1] < min_margin:
        return QuantityMatchV2(None, confidence, "ambiguous_match")

    return QuantityMatchV2(count, confidence, "matched")
