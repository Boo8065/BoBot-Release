from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = PROJECT_ROOT / "assets" / "attack_units_cropped"

MIN_CONFIDENCE = 0.75
MIN_SCORE_MARGIN = 0.15

SIEGE_REFERENCES = {
    "stone_slammer": (
        "siege_stone_slammer_empty.png",
        "siege_stone_slammer_full.png",
    ),
    "sky_wagon": (
        "sky_wagon_empty.png",
        "sky_wagon_empty_live.png",
        "sky_wagon_full.png",
    ),
}

SCALE_RANGE = np.linspace(0.55, 1.45, 19)


def _load_reference(filename: str) -> tuple[np.ndarray, np.ndarray]:
    path = REFERENCE_DIR / filename
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None or image.size == 0:
        raise FileNotFoundError(f"Could not load siege reference: {path}")

    if image.ndim == 3 and image.shape[2] == 4:
        mask = np.where(image[:, :, 3] > 0, 255, 0).astype(np.uint8)
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, dtype=np.uint8)
    else:
        raise ValueError(f"Unsupported reference image format: {path}")

    if not np.any(mask):
        raise ValueError(f"Reference has an empty mask: {path}")

    return gray, mask


def load_siege_references() -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    references = {}

    for identity, filenames in SIEGE_REFERENCES.items():
        references[identity] = [
            _load_reference(filename) for filename in filenames
        ]

    return references


def _compare_reference(
    card: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
) -> float:
    best_score = -1.0
    card_height, card_width = card.shape[:2]

    for scale in SCALE_RANGE:
        width = int(round(reference.shape[1] * scale))
        height = int(round(reference.shape[0] * scale))

        if width < 12 or height < 12:
            continue

        if width > card_width or height > card_height:
            continue

        resized_reference = cv2.resize(
            reference,
            (width, height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
        )
        resized_mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

        if not np.any(resized_mask):
            continue

        result = cv2.matchTemplate(
            card,
            resized_reference,
            cv2.TM_CCOEFF_NORMED,
            mask=resized_mask,
        )

        finite_scores = result[np.isfinite(result)]

        if finite_scores.size:
            score = float(np.max(finite_scores))
            best_score = max(best_score, score)

    return best_score


def classify_siege_card(
    card_image: np.ndarray,
    *,
    references: dict[str, list[tuple[np.ndarray, np.ndarray]]] | None = None,
    min_confidence: float = MIN_CONFIDENCE,
    min_score_margin: float = MIN_SCORE_MARGIN,
) -> dict[str, Any]:
    if not isinstance(card_image, np.ndarray) or card_image.size == 0:
        raise ValueError("card_image must be a non-empty image array")

    if card_image.ndim != 3 or card_image.shape[2] != 3:
        raise ValueError("card_image must be a BGR image")

    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be between 0 and 1")

    if not 0.0 <= min_score_margin <= 1.0:
        raise ValueError("min_score_margin must be between 0 and 1")

    if references is None:
        references = load_siege_references()

    expected_identities = {"stone_slammer", "sky_wagon"}

    if set(references) != expected_identities:
        raise ValueError(
            f"References must contain exactly: {sorted(expected_identities)}"
        )

    gray_card = cv2.cvtColor(card_image, cv2.COLOR_BGR2GRAY)

    scores = {}

    for identity, identity_references in references.items():
        identity_scores = [
            _compare_reference(gray_card, reference, mask)
            for reference, mask in identity_references
        ]
        scores[identity] = max(identity_scores, default=-1.0)

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)

    best_identity, best_score = ranked[0]
    second_score = ranked[1][1]
    margin = best_score - second_score

    result = {
        "identity": None,
        "status": "unknown",
        "confidence": float(best_score),
        "score_margin": float(margin),
        "scores": scores,
        "reason": "unclassified",
    }

    if best_score < min_confidence:
        result["status"] = "ignored"
        result["reason"] = "below_confidence_threshold"
        return result

    if margin < min_score_margin:
        result["status"] = "unknown"
        result["reason"] = "ambiguous_identity"
        return result

    result["identity"] = best_identity
    result["status"] = "recognized"
    result["reason"] = "reference_match"

    return result


def classify_siege_popup(
    image: np.ndarray,
    popup_result: dict[str, Any],
    *,
    references: dict[str, list[tuple[np.ndarray, np.ndarray]]] | None = None,
) -> dict[str, Any]:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty screenshot array")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR screenshot")

    if not isinstance(popup_result, dict):
        raise TypeError("popup_result must be a dictionary")

    if not popup_result.get("popup_detected", False):
        return {
            "classification_complete": False,
            "card_count": 0,
            "recognized_count": 0,
            "ignored_count": 0,
            "unknown_count": 0,
            "cards": [],
            "reason": "popup_not_detected",
        }

    detected_cards = popup_result.get("cards")

    if not isinstance(detected_cards, list):
        raise ValueError("popup_result must contain a cards list")

    screenshot_height, screenshot_width = image.shape[:2]
    results = []

    for card in detected_cards:
        bounds = card.get("bounds") if isinstance(card, dict) else None

        if not isinstance(bounds, (tuple, list)) or len(bounds) != 4:
            raise ValueError("Each detected card must contain four bounds")

        x1, y1, x2, y2 = map(int, bounds)

        if not (
            0 <= x1 < x2 <= screenshot_width
            and 0 <= y1 < y2 <= screenshot_height
        ):
            raise ValueError(f"Card bounds are outside screenshot: {bounds}")

        crop = image[y1:y2, x1:x2]

        classification = classify_siege_card(
            crop,
            references=references,
        )

        results.append({
            "index": card.get("index"),
            "bounds": (x1, y1, x2, y2),
            **classification,
        })

    recognized_count = sum(
        item["status"] == "recognized" for item in results
    )
    ignored_count = sum(
        item["status"] == "ignored" for item in results
    )
    unknown_count = sum(
        item["status"] == "unknown" for item in results
    )

    return {
        "classification_complete": True,
        "card_count": len(results),
        "recognized_count": recognized_count,
        "ignored_count": ignored_count,
        "unknown_count": unknown_count,
        "cards": results,
        "reason": "classification_completed",
    }


__all__ = [
    "MIN_CONFIDENCE",
    "MIN_SCORE_MARGIN",
    "SIEGE_REFERENCES",
    "load_siege_references",
    "classify_siege_card",
    "classify_siege_popup",
]