"""Dynamic offline army-bar inventory reader for BoBot Build 0012.

Discovers cards, extracts full-card crops, locates and verifies identities,
then reads quantities only for verified troops and spells.

No ADB, emulator interaction, or deployment occurs here.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.army.army_bar_availability import (
    ACTIVE,
    DEPLOYED,
    classify_army_bar_availability,
)
from vision.army.army_bar_availability import (
    UNKNOWN as AVAILABILITY_UNKNOWN,
)
from vision.army.army_bar_donated_detector import (
    UNKNOWN as DONATED_UNKNOWN,
)
from vision.army.army_bar_donated_detector import (
    detect_donated_marker,
)
from vision.army.army_bar_dynamic_crop import extract_dynamic_card_crops
from vision.army.army_bar_full_card_recognition import recognize_full_card
from vision.army.army_bar_quantity_region import extract_quantity_region
from vision.army.army_bar_slot_discovery import discover_army_bar_slots
from vision.army.inventory_recognition import UNKNOWN, load_inventory_templates


@dataclass(frozen=True)
class InventorySlotResult:
    slot_id: str
    troop_type: str
    count: int | None
    confidence: float
    verified: bool
    quantity_verified: bool
    reason: str
    quantity_reason: str
    card_bounds: tuple[int, int, int, int] | None = None
    icon_bounds: tuple[int, int, int, int] | None = None
    availability_state: str | None = None
    anonymous_remaining: bool = False
    donated_state: str | None = None
    donated_reason: str | None = None
    replaceable_with_siege: bool | None = None


@dataclass(frozen=True)
class InventoryReadResult:
    image_width: int
    image_height: int
    slots: tuple[InventorySlotResult, ...]
    accepted: bool
    reason: str


UNIT_TYPES = {
    "balloons",
    "dragons",
    "electro_dragons",
    "dragon_rider",
}

SPELL_TYPES = {
    "rage_spell",
    "freeze_spell",
    "totem_spell",
}

QUANTITY_TYPES = UNIT_TYPES | SPELL_TYPES


def _reject(
    slot_id,
    reason,
    card_bounds=None,
    donated_state=None,
    donated_reason=None,
):
    return InventorySlotResult(
        slot_id=slot_id,
        troop_type=UNKNOWN,
        count=None,
        confidence=0.0,
        verified=False,
        quantity_verified=False,
        reason=reason,
        quantity_reason="quantity blocked: identity is unverified",
        card_bounds=card_bounds,
        icon_bounds=None,
        availability_state=AVAILABILITY_UNKNOWN,
        anonymous_remaining=False,
        donated_state=donated_state,
        donated_reason=donated_reason,
    )



def _cc_gold_mask(image):
    """Extract the gold outer shield trim; ignore internal shield artwork."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower = np.array([17, 110, 120], dtype=np.uint8)
    upper = np.array([35, 255, 255], dtype=np.uint8)

    return cv2.inRange(hsv, lower, upper)


def _cc_shield_reference():
    """Load the approved outer shield silhouette from the no-S template."""
    root = Path(__file__).resolve().parents[2]
    path = root / "assets" / "attack_button" / "cc_troops_no_s.png"

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None

    reference_region = image[25:105, 15:95]
    mask = _cc_gold_mask(reference_region)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel, iterations=2
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    return max(contours, key=cv2.contourArea)


def _match_cc_troops_card(card_image):
    """Recognize CC by its outer gold shield, then inspect its Siege marker."""
    if (
        not isinstance(card_image, np.ndarray)
        or card_image.size == 0
        or card_image.ndim != 3
        or card_image.shape[2] != 3
    ):
        return None

    reference_contour = _cc_shield_reference()
    if reference_contour is None:
        return None

    height, width = card_image.shape[:2]

    # The shield is in the central upper portion of the card.
    region = card_image[
        int(height * 0.10):int(height * 0.80),
        int(width * 0.10):int(width * 0.90),
    ]

    mask = _cc_gold_mask(region)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel, iterations=2
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:
        area = float(cv2.contourArea(contour))
        x, y, contour_width, contour_height = cv2.boundingRect(contour)

        # Calibrated against the two CC templates and the saved target crop.
        if not (120.0 <= area <= 300.0):
            continue
        if not (50 <= contour_width <= 68):
            continue
        if not (35 <= contour_height <= 52):
            continue

        aspect = contour_width / contour_height
        if not (1.10 <= aspect <= 1.60):
            continue

        distance = float(cv2.matchShapes(
            reference_contour,
            contour,
            cv2.CONTOURS_MATCH_I1,
            0.0,
        ))

        distance_i3 = float(cv2.matchShapes(
            reference_contour,
            contour,
            cv2.CONTOURS_MATCH_I3,
            0.0,
        ))

        if distance <= 10.0 or distance_i3 <= 2.35:
            candidates.append((distance, area))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    best_distance, _ = candidates[0]

    # Inspect only the bottom-right indicator after CC identity is established.
    indicator_region = card_image[
        int(height * 0.64):int(height * 0.99),
        int(width * 0.34):int(width * 0.99),
    ]

    if indicator_region.size == 0:
        return None

    hsv = cv2.cvtColor(indicator_region, cv2.COLOR_BGR2HSV)

    lower_green = np.array([30, 90, 90], dtype=np.uint8)
    upper_green = np.array([78, 255, 255], dtype=np.uint8)

    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    green_pixels = cv2.countNonZero(green_mask)

    replaceable = green_pixels >= 250

    # Preserve the existing matcher confidence interface.
    confidence = 1.0 - (best_distance / 100.0)

    return replaceable, confidence


def read_army_bar(
    screenshot,
    *,
    templates: Mapping[str, object] | None = None,
    expected_size: tuple[int, int] = (1600, 900),
    battlefield_verified: bool = False,
    screenshot_fresh: bool = False,
) -> InventoryReadResult:
    """Discover and recognize all visible army-bar cards dynamically."""

    if isinstance(screenshot, (str, Path)):
        image = cv2.imread(str(screenshot), cv2.IMREAD_COLOR)
    else:
        image = screenshot

    if not isinstance(image, np.ndarray) or image.size == 0:
        return InventoryReadResult(0, 0, (), False, "invalid screenshot")

    if image.ndim != 3 or image.shape[2] != 3:
        height, width = image.shape[:2]
        return InventoryReadResult(
            width, height, (), False, "expected a BGR color screenshot"
        )

    height, width = image.shape[:2]

    if (width, height) != expected_size:
        return InventoryReadResult(
            width,
            height,
            (),
            False,
            f"unexpected screenshot dimensions: {width}x{height}",
        )

    if not battlefield_verified:
        return InventoryReadResult(
            width, height, (), False, "battlefield is not verified"
        )

    if not screenshot_fresh:
        return InventoryReadResult(
            width, height, (), False, "screenshot is not fresh"
        )

    if templates is None:
        templates = load_inventory_templates()

    if not isinstance(templates, Mapping) or not templates:
        return InventoryReadResult(
            width, height, (), False, "no inventory templates available"
        )

    discovery = discover_army_bar_slots(
        image,
        expected_size=expected_size,
    )

    if not discovery.accepted:
        return InventoryReadResult(
            width, height, (), False, discovery.reason
        )

    extraction = extract_dynamic_card_crops(image, discovery)

    if not extraction.accepted:
        return InventoryReadResult(
            width, height, (), False, extraction.reason
        )

    results = []

    for card in extraction.crops:
        if not card.accepted or card.image is None:
            results.append(
                _reject(card.slot_id, card.reason, card.card_bounds)
            )
            continue

        # Examine the shield independently of card identity.
        marker_result = None
        try:
            marker_result = detect_donated_marker(card.image)
        except (FileNotFoundError, ValueError, cv2.error) as exc:
            marker_error = f"donated detection unavailable: {exc}"
        else:
            marker_error = marker_result.reason

        cc_match = _match_cc_troops_card(card.image)
        if cc_match is not None:
            replaceable, confidence = cc_match
            results.append(InventorySlotResult(
                slot_id=card.slot_id,
                troop_type="cc_troops",
                count=None,
                confidence=confidence,
                verified=True,
                quantity_verified=False,
                reason="Clan Castle troop card matched",
                quantity_reason="quantity not applicable: one card activation",
                card_bounds=card.card_bounds,
                icon_bounds=None,
                availability_state=ACTIVE,
                replaceable_with_siege=replaceable,
            ))
            continue

        recognition = recognize_full_card(
            card.slot_id,
            card.image,
            templates,
            battlefield_verified=battlefield_verified,
            screenshot_fresh=screenshot_fresh,
            threshold=0.90,
            min_margin=0.10,
            icon_category="auto",
        )

        if not recognition.verified:
            # A positive shield match is meaningful even when greyed-out
            # artwork prevents spell identity verification. Absence of a
            # shield does not prove that an unidentified card is regular.
            unknown_donated_state = (
                "donated"
                if marker_result is not None
                and marker_result.state == "donated"
                else DONATED_UNKNOWN
            )

            # Identity remains anonymous. Only a separately verified active
            # or deployed quantity badge may establish its availability.
            quantity = extract_quantity_region(card.image)
            availability = classify_army_bar_availability(
                quantity.badge_image
            )

            # Preserve every unidentified visible card. Planning decides
            # whether it is a verified remaining troop or a safe-stop error;
            # silently dropping it can leave active troops undeployed.
            is_active_remaining = (
                availability.verified and availability.state == ACTIVE
            )
            results.append(
                InventorySlotResult(
                    slot_id=card.slot_id,
                    troop_type=UNKNOWN,
                    count=(availability.count if availability.verified else None),
                    confidence=float(recognition.confidence),
                    verified=False,
                    quantity_verified=availability.verified,
                    reason=recognition.reason,
                    quantity_reason=availability.reason,
                    card_bounds=card.card_bounds,
                    icon_bounds=None,
                    availability_state=availability.state,
                    anonymous_remaining=is_active_remaining,
                    donated_state=unknown_donated_state,
                    donated_reason=marker_error,
                )
            )
            continue

        # Only positively identified spells can be called regular.
        donated_state = None
        donated_reason = None

        if recognition.troop_type in SPELL_TYPES:
            donated_state = (
                marker_result.state
                if marker_result is not None
                else DONATED_UNKNOWN
            )
            donated_reason = marker_error

        count = None
        quantity_verified = False
        quantity_reason = (
            "quantity not applicable to this identity"
        )

        availability_state = None

        quantity_not_applicable = (
            recognition.troop_type in {
                "barbarian_king",
                "archer_queen",
                "grand_warden",
                "royal_champion",
                "prince",
                "duke",
                "siege_machine",
                "stone_slammer",
                "stone_slammer_empty",
                "stone_slammer_full",
                "sky_wagon",
                "sky_wagon_empty",
                "sky_wagon_full",
                "cc_troops",
            }
        )
        if not quantity_not_applicable:
            quantity = extract_quantity_region(card.image)
            availability = classify_army_bar_availability(
                quantity.badge_image
            )

            if availability.verified and availability.state in (
                ACTIVE,
                DEPLOYED,
            ):
                count = availability.count
                quantity_verified = True
                quantity_reason = availability.reason
                availability_state = availability.state
            else:
                quantity_reason = availability.reason
                availability_state = AVAILABILITY_UNKNOWN

        results.append(
            InventorySlotResult(
                slot_id=card.slot_id,
                troop_type=recognition.troop_type,
                count=count,
                confidence=float(recognition.confidence),
                verified=True,
                quantity_verified=quantity_verified,
                reason=recognition.reason,
                quantity_reason=quantity_reason,
                card_bounds=card.card_bounds,
                icon_bounds=recognition.icon_bounds,
                availability_state=availability_state,
                anonymous_remaining=False,
                donated_state=donated_state,
                donated_reason=donated_reason,
            )
        )

    return InventoryReadResult(
        width,
        height,
        tuple(results),
        True,
        "dynamic offline analysis completed; not deployment authorization",
    )

