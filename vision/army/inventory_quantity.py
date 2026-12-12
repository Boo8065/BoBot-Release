"""Offline inventory quantity badge extraction and parsing.

This module does not perform OCR and has no emulator or deployment actions.
Uncertain or invalid values are represented by None, never by zero.
"""

from __future__ import annotations

import re

import numpy as np


def extract_quantity_badge(
    card_image: np.ndarray,
    *,
    has_quantity_badge: bool,
    badge_width: int = 58,
    badge_height: int = 42,
) -> np.ndarray | None:
    """Return a copy of the upper-right badge region, or None if unavailable."""
    if not has_quantity_badge:
        return None

    if not isinstance(card_image, np.ndarray) or card_image.size == 0:
        return None

    if card_image.ndim not in (2, 3):
        return None

    height, width = card_image.shape[:2]
    if badge_width <= 0 or badge_height <= 0:
        return None
    if width < badge_width or height < badge_height:
        return None

    badge = card_image[:badge_height, width - badge_width:width]
    if badge.size == 0:
        return None

    return badge.copy()


def parse_quantity_text(
    text: object,
    *,
    max_count: int = 99,
) -> int | None:
    """Parse an already-recognized label such as 'x8' or 'X16'.

    This function validates text; it does not recognize pixels.
    """
    if not isinstance(text, str) or max_count < 1:
        return None

    normalized = text.strip().replace(" ", "")
    normalized = re.sub(r"^[xX]", "", normalized)

    if not normalized or not normalized.isascii() or not normalized.isdigit():
        return None

    # Reject implausibly long values before integer conversion.
    if len(normalized) > len(str(max_count)):
        return None

    value = int(normalized)
    if value < 1 or value > max_count:
        return None

    return value
