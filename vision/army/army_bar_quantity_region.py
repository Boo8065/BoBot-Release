"""Card-relative upper-right quantity-region extraction.

This module is offline-only. It does not identify card types or authorize
deployment. Callers must independently verify that the card identity is a
troop or spell before using its returned quantity.
"""

from dataclasses import dataclass

import numpy as np

from vision.army.army_quantity_digit_ocr import read_army_quantity_badge


@dataclass(frozen=True)
class QuantityRegionResult:
    accepted: bool
    bounds: tuple[int, int, int, int] | None
    badge_image: np.ndarray | None
    count: int | None
    reason: str


def extract_quantity_region(
    card_image,
    *,
    badge_width: int = 58,
    badge_height: int = 42,
) -> QuantityRegionResult:
    """Extract the upper-right quantity badge without performing OCR.

    Bounds are relative to the supplied card image:
        (x1, y1, x2, y2)
    """

    if (
        not isinstance(card_image, np.ndarray)
        or card_image.ndim != 3
        or card_image.shape[2] != 3
        or card_image.dtype != np.uint8
    ):
        return QuantityRegionResult(
            False, None, None, None, "invalid_card_image"
        )

    if (
        not isinstance(badge_width, int)
        or isinstance(badge_width, bool)
        or not isinstance(badge_height, int)
        or isinstance(badge_height, bool)
        or badge_width <= 0
        or badge_height <= 0
    ):
        return QuantityRegionResult(
            False, None, None, None, "invalid_region_dimensions"
        )

    height, width = card_image.shape[:2]

    if width < badge_width or height < badge_height:
        return QuantityRegionResult(
            False, None, None, None, "card_too_small"
        )

    x1 = width - badge_width
    y1 = 0
    x2 = width
    y2 = badge_height

    candidate = card_image[y1:y2, x1:x2].copy()

    if candidate.shape[:2] != (badge_height, badge_width):
        return QuantityRegionResult(
            False, None, None, None, "invalid_candidate_crop"
        )

    return QuantityRegionResult(
        True,
        (x1, y1, x2, y2),
        candidate,
        None,
        "extracted",
    )


def detect_quantity_region(
    card_image,
    *,
    badge_width: int = 58,
    badge_height: int = 42,
) -> QuantityRegionResult:
    """Extract and OCR-validate the upper-right quantity region of a card.

    Bounds are relative to the supplied card image:
        (x1, y1, x2, y2)

    OCR acceptance indicates a readable quantity candidate only. It does
    not establish whether the card is a troop or spell.
    """

    extracted = extract_quantity_region(
        card_image,
        badge_width=badge_width,
        badge_height=badge_height,
    )

    if not extracted.accepted or extracted.badge_image is None:
        return extracted

    ocr = read_army_quantity_badge(extracted.badge_image)

    if not ocr.accepted or not isinstance(ocr.count, int):
        return QuantityRegionResult(
            False,
            extracted.bounds,
            extracted.badge_image,
            None,
            f"quantity_not_verified:{ocr.reason}",
        )

    if not 1 <= ocr.count <= 99:
        return QuantityRegionResult(
            False,
            extracted.bounds,
            extracted.badge_image,
            None,
            "quantity_outside_allowed_range",
        )

    return QuantityRegionResult(
        True,
        extracted.bounds,
        extracted.badge_image,
        ocr.count,
        "recognized",
    )

