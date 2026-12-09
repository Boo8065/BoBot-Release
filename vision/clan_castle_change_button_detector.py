from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


DEFAULT_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[1]
    / "assets"
    / "ui_controls"
    / "clan_castle_change_button.png"
)

DEFAULT_SCALES = tuple(round(value, 2) for value in np.arange(0.70, 1.51, 0.05))


@dataclass(frozen=True)
class ClanCastleChangeButtonResult:
    detected: bool
    bounds: tuple[int, int, int, int] | None
    center: tuple[int, int] | None
    confidence: float
    scale: float | None
    reason: str


def detect_clan_castle_change_button(
    image: np.ndarray,
    *,
    card_bounds: tuple[int, int, int, int] | None = None,
    template: np.ndarray | None = None,
    template_path: str | Path | None = None,
    threshold: float = 0.80,
    scales: Sequence[float] = DEFAULT_SCALES,
) -> ClanCastleChangeButtonResult:
    """Detect the Change Troops arrows, optionally restricted to a card.

    Returned bounds and center always use full screenshot coordinates.
    This function performs no device interaction.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError("image must be a non-empty BGR image")

    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be greater than 0 and at most 1")

    screen_height, screen_width = image.shape[:2]

    if card_bounds is None:
        x_offset, y_offset = 0, 0
        search_image = image
    else:
        if (
            not isinstance(card_bounds, (tuple, list))
            or len(card_bounds) != 4
            or any(
                isinstance(value, bool) or not isinstance(value, (int, np.integer))
                for value in card_bounds
            )
        ):
            raise ValueError("card_bounds must contain four integer coordinates")

        x1, y1, x2, y2 = map(int, card_bounds)

        if (
            x1 < 0
            or y1 < 0
            or x2 > screen_width
            or y2 > screen_height
            or x2 <= x1
            or y2 <= y1
        ):
            raise ValueError("card_bounds must be a valid region inside the image")

        x_offset, y_offset = x1, y1
        search_image = image[y1:y2, x1:x2]

    if template is None:
        path = Path(template_path) if template_path else DEFAULT_TEMPLATE_PATH
        template = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if template is None:
            raise FileNotFoundError(f"Could not load button template: {path}")

    if (
        not isinstance(template, np.ndarray)
        or template.size == 0
        or template.ndim != 3
        or template.shape[2] != 3
    ):
        raise ValueError("template must be a non-empty BGR image")

    if not scales:
        raise ValueError("scales must contain at least one value")

    search_gray = cv2.cvtColor(search_image, cv2.COLOR_BGR2GRAY)
    template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

    best_score = -1.0
    best_bounds = None
    best_scale = None

    base_height, base_width = template_gray.shape[:2]
    search_height, search_width = search_gray.shape[:2]

    for scale in scales:
        if not isinstance(scale, (int, float)) or scale <= 0:
            raise ValueError("every scale must be a positive number")

        width = max(1, round(base_width * scale))
        height = max(1, round(base_height * scale))

        if width > search_width or height > search_height:
            continue

        resized = cv2.resize(
            template_gray,
            (width, height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )

        response = cv2.matchTemplate(
            search_gray,
            resized,
            cv2.TM_CCOEFF_NORMED,
        )

        _, score, _, location = cv2.minMaxLoc(response)

        if score > best_score:
            x, y = location
            best_score = float(score)
            best_bounds = (
                x + x_offset,
                y + y_offset,
                x + x_offset + width,
                y + y_offset + height,
            )
            best_scale = float(scale)

    if best_bounds is None or best_score < threshold:
        return ClanCastleChangeButtonResult(
            detected=False,
            bounds=None,
            center=None,
            confidence=max(0.0, best_score),
            scale=best_scale,
            reason="below_confidence_threshold",
        )

    x1, y1, x2, y2 = best_bounds
    center = ((x1 + x2) // 2, (y1 + y2) // 2)

    return ClanCastleChangeButtonResult(
        detected=True,
        bounds=best_bounds,
        center=center,
        confidence=best_score,
        scale=best_scale,
        reason="button_detected",
    )
