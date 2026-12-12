"""Read-only Siege Machine option selection for the E-Drag Attack.

V4 detects the popup. V5 classifies its cards. This module selects a
preferred available option but does not tap, deploy, or modify inventory.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from vision.army.siege_popup_recognition import detect_siege_popup
from vision.army.siege_popup_card_classifier import (
    classify_siege_popup,
)


SIEGE_PRIORITY = ("sky_wagon", "stone_slammer")


@dataclass(frozen=True)
class SiegeMachineOption:
    """One positively recognized Siege Machine popup card."""

    popup_index: int
    identity: str
    confidence: float
    score_margin: float
    bounds: tuple[int, int, int, int]


@dataclass(frozen=True)
class SiegePopupSelectionResult:
    """Read-only popup classification and preferred E-Drag option."""

    popup_detected: bool
    classification_complete: bool
    options: tuple[SiegeMachineOption, ...]
    selected_option: SiegeMachineOption | None
    card_count: int
    ignored_count: int
    unknown_count: int
    reason: str


def select_edrag_siege_option(
    image: np.ndarray,
    *,
    references: dict[str, list[tuple[np.ndarray, np.ndarray]]] | None = None,
) -> SiegePopupSelectionResult:
    """Recognize popup options and recommend one using E-Drag priority.

    Priority:
      1. Sky Wagon: choose the first recognized Sky Wagon.
      2. Stone Slammer: choose the first recognized Stone Slammer.
      3. Otherwise: no selection.

    Multiple cards of the same identity are valid options. The first
    recognized card in popup order is selected deterministically.

    This function does not interact with the game or authorize deployment.
    """

    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty screenshot array")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR screenshot")

    popup_result = detect_siege_popup(image)

    if not popup_result.get("popup_detected", False):
        return SiegePopupSelectionResult(
            popup_detected=False,
            classification_complete=False,
            options=(),
            selected_option=None,
            card_count=0,
            ignored_count=0,
            unknown_count=0,
            reason="popup_not_detected",
        )

    classification = classify_siege_popup(
        image,
        popup_result,
        references=references,
    )

    if not classification.get("classification_complete", False):
        return SiegePopupSelectionResult(
            popup_detected=True,
            classification_complete=False,
            options=(),
            selected_option=None,
            card_count=int(classification.get("card_count", 0)),
            ignored_count=int(classification.get("ignored_count", 0)),
            unknown_count=int(classification.get("unknown_count", 0)),
            reason=classification.get(
                "reason", "classification_incomplete"
            ),
        )

    cards = classification.get("cards")
    if not isinstance(cards, list):
        return SiegePopupSelectionResult(
            popup_detected=True,
            classification_complete=False,
            options=(),
            selected_option=None,
            card_count=int(classification.get("card_count", 0)),
            ignored_count=int(classification.get("ignored_count", 0)),
            unknown_count=int(classification.get("unknown_count", 0)),
            reason="invalid_classification_cards",
        )

    options = []

    for position, card in enumerate(cards):
        if not isinstance(card, dict):
            continue

        if card.get("status") != "recognized":
            continue

        identity = card.get("identity")
        if identity not in SIEGE_PRIORITY:
            continue

        bounds = card.get("bounds")
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 4:
            continue

        try:
            normalized_bounds = tuple(int(value) for value in bounds)
            confidence = float(card["confidence"])
            score_margin = float(card["score_margin"])
        except (KeyError, TypeError, ValueError):
            continue

        if len(normalized_bounds) != 4:
            continue

        options.append(
            SiegeMachineOption(
                popup_index=(
                    card["index"]
                    if isinstance(card.get("index"), int)
                    and not isinstance(card.get("index"), bool)
                    else position
                ),
                identity=identity,
                confidence=confidence,
                score_margin=score_margin,
                bounds=normalized_bounds,
            )
        )

    selected = None
    for preferred_identity in SIEGE_PRIORITY:
        selected = next(
            (
                option
                for option in options
                if option.identity == preferred_identity
            ),
            None,
        )
        if selected is not None:
            break

    if selected is None:
        reason = "no_supported_siege_machine"
    elif selected.identity == "sky_wagon":
        reason = "sky_wagon_priority"
    else:
        reason = "stone_slammer_fallback"

    return SiegePopupSelectionResult(
        popup_detected=True,
        classification_complete=True,
        options=tuple(options),
        selected_option=selected,
        card_count=int(classification.get("card_count", len(cards))),
        ignored_count=int(classification.get("ignored_count", 0)),
        unknown_count=int(classification.get("unknown_count", 0)),
        reason=reason,
    )
