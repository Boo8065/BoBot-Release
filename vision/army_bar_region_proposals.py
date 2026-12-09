"""Relative candidate regions inside dynamically discovered army-bar cards.

This module proposes image windows only. It does not identify units,
read quantities, or authorize gameplay actions.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RegionProposal:
    name: str
    bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class CardRegionProposals:
    slot_id: str
    card_bounds: tuple[int, int, int, int]
    regions: tuple[RegionProposal, ...]


@dataclass(frozen=True)
class RegionProposalResult:
    accepted: bool
    cards: tuple[CardRegionProposals, ...]
    reason: str


# Normalized coordinates: left, top, right, bottom.
# These are overlapping candidate windows, not semantic detections.
REGION_RANGES = {
    "marker":     (0.00, 0.00, 0.36, 0.68),
    "multiplier": (0.55, 0.00, 1.00, 0.58),
    "artwork":    (0.05, 0.35, 0.95, 0.95),
    "quantity":   (0.02, 0.65, 0.45, 1.00),
    "controls":   (0.55, 0.62, 1.00, 1.00),
}


def propose_card_regions(crop_result):
    """Create candidate regions relative to each extracted card's bounds."""

    if not getattr(crop_result, "accepted", False):
        return RegionProposalResult(
            False, (), "dynamic card extraction was not accepted"
        )

    crops = tuple(getattr(crop_result, "crops", ()))
    if not crops:
        return RegionProposalResult(False, (), "no extracted card crops")

    proposals = []

    for card in crops:
        if not getattr(card, "accepted", False):
            return RegionProposalResult(
                False, (), f"{getattr(card, 'slot_id', '?')}: card not accepted"
            )

        image = getattr(card, "image", None)
        bounds = getattr(card, "card_bounds", None)
        slot_id = getattr(card, "slot_id", "")

        if not isinstance(image, np.ndarray) or image.size == 0:
            return RegionProposalResult(
                False, (), f"{slot_id}: invalid card image"
            )

        if (
            not isinstance(bounds, tuple)
            or len(bounds) != 4
            or any(type(value) is not int for value in bounds)
        ):
            return RegionProposalResult(
                False, (), f"{slot_id}: invalid card bounds"
            )

        x1, y1, x2, y2 = bounds
        width = x2 - x1
        height = y2 - y1

        if width != image.shape[1] or height != image.shape[0]:
            return RegionProposalResult(
                False, (), f"{slot_id}: image and card bounds disagree"
            )

        regions = []
        for name, (left, top, right, bottom) in REGION_RANGES.items():
            rx1 = x1 + round(left * width)
            ry1 = y1 + round(top * height)
            rx2 = x1 + round(right * width)
            ry2 = y1 + round(bottom * height)

            if not (x1 <= rx1 < rx2 <= x2 and y1 <= ry1 < ry2 <= y2):
                return RegionProposalResult(
                    False, (), f"{slot_id}: invalid {name} proposal"
                )

            regions.append(
                RegionProposal(name, (rx1, ry1, rx2, ry2))
            )

        proposals.append(
            CardRegionProposals(
                slot_id=slot_id,
                card_bounds=bounds,
                regions=tuple(regions),
            )
        )

    return RegionProposalResult(
        True,
        tuple(proposals),
        f"proposed {len(REGION_RANGES)} candidate regions for "
        f"{len(proposals)} cards",
    )
