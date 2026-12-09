"""Dynamic army-bar card extraction for BoBot Build 0012.

Uses discovered card boundaries only.
Does not identify units, locate quantity badges, or authorize deployment.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class DynamicCardCrop:
    slot_id: str
    card_bounds: tuple[int, int, int, int]
    image: np.ndarray | None
    accepted: bool
    reason: str


@dataclass(frozen=True)
class DynamicCropResult:
    accepted: bool
    crops: tuple[DynamicCardCrop, ...]
    reason: str


def extract_dynamic_card_crops(
    screenshot,
    discovery,
) -> DynamicCropResult:
    """Extract visible card images using discovered absolute boundaries."""

    if not isinstance(screenshot, np.ndarray) or screenshot.size == 0:
        return DynamicCropResult(False, (), "invalid or empty screenshot")

    if screenshot.ndim != 3 or screenshot.shape[2] != 3:
        return DynamicCropResult(False, (), "expected BGR color screenshot")

    if not getattr(discovery, "accepted", False):
        return DynamicCropResult(False, (), "slot discovery was not accepted")

    height, width = screenshot.shape[:2]

    if (
        getattr(discovery, "image_width", None) != width
        or getattr(discovery, "image_height", None) != height
    ):
        return DynamicCropResult(
            False, (), "screenshot and discovery dimensions do not match"
        )

    slots = tuple(discovery.slots)
    if not slots:
        return DynamicCropResult(False, (), "no discovered slots")

    crops = []
    previous_right = -1
    previous_center = -1

    for slot in slots:
        bounds = getattr(slot, "card_bounds", None)
        slot_id = getattr(slot, "slot_id", "")

        if not isinstance(slot_id, str) or not slot_id.strip():
            return DynamicCropResult(False, (), "invalid slot ID")

        if (
            not isinstance(bounds, tuple)
            or len(bounds) != 4
            or any(not isinstance(value, int) for value in bounds)
        ):
            return DynamicCropResult(
                False, (), f"{slot_id}: invalid card bounds"
            )

        x1, y1, x2, y2 = bounds

        if not (
            0 <= x1 < x2 <= width
            and 0 <= y1 < y2 <= height
        ):
            return DynamicCropResult(
                False, (), f"{slot_id}: card bounds outside screenshot"
            )

        center = (x1 + x2) // 2

        if x1 < previous_right or center <= previous_center:
            return DynamicCropResult(
                False, (), "slot boundaries are overlapping or unordered"
            )

        crop = screenshot[y1:y2, x1:x2].copy()

        if crop.size == 0:
            return DynamicCropResult(
                False, (), f"{slot_id}: empty card crop"
            )

        crops.append(
            DynamicCardCrop(
                slot_id=slot_id,
                card_bounds=bounds,
                image=crop,
                accepted=True,
                reason="card extracted; internal regions not yet classified",
            )
        )

        previous_right = x2
        previous_center = center

    return DynamicCropResult(
        True,
        tuple(crops),
        f"extracted {len(crops)} visible card crops",
    )


def save_dynamic_card_crops(result, output_dir):
    """Save extracted card crops for offline visual inspection."""

    if not result.accepted:
        raise ValueError(result.reason)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = []

    for crop in result.crops:
        if not crop.accepted or crop.image is None:
            raise ValueError(f"{crop.slot_id}: invalid crop")

        path = output_dir / f"{crop.slot_id}.png"

        if not cv2.imwrite(str(path), crop.image):
            raise OSError(f"Could not save {path}")

        saved.append(path)

    return tuple(saved)
