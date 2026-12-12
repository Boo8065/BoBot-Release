"""Dynamic full-card icon location and identity verification."""

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from vision.army.inventory_recognition import (
    UNKNOWN,
    _inventory_identity,
    _read_image,
    classify_icon,
)

Bounds = tuple[int, int, int, int]


@dataclass(frozen=True)
class FullCardRecognitionResult:
    slot_id: str
    troop_type: str
    confidence: float
    verified: bool
    reason: str
    icon_bounds: Bounds | None
    matched_template: str | None
    template_match_score: float
    template_match_margin: float
    icon_image: np.ndarray | None = None
    category: str = "unknown"
    category_verified: bool = False
    category_reason: str = ""
    candidate_categories: tuple[str, ...] = ()


def _reject(slot_id, reason, score=0.0, margin=0.0,
            bounds=None, template_name=None, icon_image=None,
            category="unknown", category_verified=False,
            category_reason="", candidate_categories=()):
    return FullCardRecognitionResult(
        slot_id=slot_id,
        troop_type=UNKNOWN,
        confidence=float(score),
        verified=False,
        reason=reason,
        icon_bounds=bounds,
        matched_template=template_name,
        template_match_score=float(score),
        template_match_margin=float(margin),
        icon_image=icon_image,
        category=category,
        category_verified=bool(category_verified),
        category_reason=category_reason,
        candidate_categories=tuple(candidate_categories),
    )



def _template_category(identity):
    """Return the known category for a canonical inventory identity."""
    categories = {
        "balloons": "troop",
        "dragons": "troop",
        "electro_dragons": "troop",
        "dragon_rider": "troop",
        "rage_spell": "spell",
        "freeze_spell": "spell",
        "totem_spell": "spell",
        "archer_queen": "hero",
        "barbarian_king": "hero",
        "duke": "hero",
        "prince": "hero",
        "grand_warden": "hero",
        "royal_champion": "hero",
        "stone_slammer": "siege",
        "sky_wagon": "siege",
    }
    return categories.get(identity, "unknown")


def _category_diagnostics(ranked, best_score, threshold, min_margin):
    """Verify category only when all competitive candidates agree."""
    candidates = [
        identity
        for score, identity, _ in ranked
        if score >= best_score - min_margin
    ]
    categories = {_template_category(identity) for identity in candidates}

    if best_score < threshold:
        return "unknown", False, "best template score is below threshold"

    if not categories or "unknown" in categories:
        return "unknown", False, "candidate category is unknown"

    if len(categories) != 1:
        return "unknown", False, "competitive candidates span multiple categories"

    return (
        next(iter(categories)),
        True,
        "all competitive candidates agree on category",
    )

def locate_icon_template(
    card_image,
    templates: Mapping[str, object],
    *,
    threshold=0.90,
    min_margin=0.10,
):
    """Find a native-size icon template using canonical identity margins."""

    card = _read_image(card_image)

    if card is None or card.ndim != 3 or card.shape[2] != 3:
        return {"accepted": False, "reason": "invalid full-card BGR image"}

    if not isinstance(templates, Mapping) or not templates:
        return {"accepted": False, "reason": "no reference templates supplied"}

    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        return {"accepted": False, "reason": "invalid template threshold"}

    if not isinstance(min_margin, (int, float)) or not 0 <= min_margin <= 2:
        return {"accepted": False, "reason": "invalid ambiguity margin"}

    card_h, card_w = card.shape[:2]
    best_by_identity = {}

    for name, raw_template in templates.items():
        if not isinstance(name, str) or not name.strip() or name == UNKNOWN:
            continue

        template = _read_image(raw_template)
        if template is None:
            continue

        if template.ndim == 2:
            template = cv2.cvtColor(template, cv2.COLOR_GRAY2BGR)
        elif template.ndim == 3 and template.shape[2] == 4:
            template = cv2.cvtColor(template, cv2.COLOR_BGRA2BGR)
        elif template.ndim != 3 or template.shape[2] != 3:
            continue

        th, tw = template.shape[:2]
        if th > card_h or tw > card_w:
            continue

        response = cv2.matchTemplate(
            card, template, cv2.TM_CCOEFF_NORMED
        )
        if response.size == 0:
            continue

        _, raw_score, _, location = cv2.minMaxLoc(response)
        score = float(raw_score)
        if not np.isfinite(score):
            continue

        x, y = location
        identity = _inventory_identity(name)
        candidate = (score, name, x, y, tw, th)

        previous = best_by_identity.get(identity)
        if previous is None or score > previous[0]:
            best_by_identity[identity] = candidate

    if not best_by_identity:
        return {"accepted": False, "reason": "no compatible valid templates"}

    ranked = sorted(
        ((item[0], identity, item)
         for identity, item in best_by_identity.items()),
        key=lambda entry: entry[0],
        reverse=True,
    )

    best_score, best_identity, best = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else -1.0
    margin = best_score - second_score
    matched_variant = best[1]
    category, category_verified, category_reason = _category_diagnostics(
        ranked, best_score, threshold, min_margin
    )
    category_fields = {
        "category": category,
        "category_verified": category_verified,
        "category_reason": category_reason,
        "candidate_categories": tuple(sorted({
            _template_category(identity)
            for score, identity, _ in ranked
            if score >= best_score - min_margin
        })),
    }

    if best_score < threshold:
        return {
            "accepted": False,
            "reason": "best full-card template score is below threshold",
            "score": best_score,
            "margin": margin,
            "template_name": best_identity,
            "matched_variant": matched_variant,
            **category_fields,
        }

    if len(ranked) > 1 and margin < min_margin:
        return {
            "accepted": False,
            "reason": "full-card template match is ambiguous",
            "score": best_score,
            "margin": margin,
            "template_name": best_identity,
            "matched_variant": matched_variant,
            **category_fields,
        }

    _, _, x, y, tw, th = best
    crop = card[y:y + th, x:x + tw].copy()

    return {
        "accepted": True,
        "reason": "native-size template located in full card",
        "template_name": best_identity,
        "matched_variant": matched_variant,
        "score": best_score,
        "margin": margin,
        "bounds": (x, y, x + tw, y + th),
        "icon_image": crop,
        **category_fields,
    }


def recognize_full_card(
    slot_id,
    card_image,
    templates,
    *,
    battlefield_verified,
    screenshot_fresh,
    threshold=0.90,
    min_margin=0.10,
    icon_category="auto",
):
    """Locate and verify one card. Returned bounds are card-relative."""

    if not isinstance(slot_id, str) or not slot_id.strip():
        return _reject(str(slot_id), "missing slot id")

    if not battlefield_verified:
        return _reject(slot_id, "battlefield is not verified")

    if not screenshot_fresh:
        return _reject(slot_id, "screenshot is not fresh")

    # Spell candidates receive a slightly more tolerant locator threshold.
    # Their identity is still independently verified by classify_icon()
    # using the dedicated Rage/Freeze spell classifier.
    spell_locator_threshold = min(threshold, 0.85)

    locator_threshold = (
        spell_locator_threshold
        if icon_category in ("auto", "spell")
        else threshold
    )

    located = locate_icon_template(
        card_image,
        templates,
        threshold=locator_threshold,
        min_margin=min_margin,
    )

    # Siege-machine artwork can score lower in the full-card search because
    # the quantity badge and card background vary more than the cropped icon.
    # Retry only a below-threshold result when every competitive full-card
    # candidate is a siege machine. The cropped-icon classifier must still
    # independently agree on the exact identity below.
    siege_locator_fallback = False
    siege_identities = {"stone_slammer", "sky_wagon"}
    siege_locator_threshold = min(threshold, 0.75)
    if (
        not located.get("accepted")
        and located.get("reason") == "best full-card template score is below threshold"
        and located.get("template_name") in siege_identities
        and located.get("candidate_categories") == ("siege",)
        and located.get("score", 0.0) >= siege_locator_threshold
    ):
        located = locate_icon_template(
            card_image,
            templates,
            threshold=siege_locator_threshold,
            min_margin=min_margin,
        )
        siege_locator_fallback = bool(located.get("accepted"))

    if not located.get("accepted"):
        return _reject(
            slot_id,
            located.get("reason", "template location rejected"),
            score=located.get("score", 0.0),
            margin=located.get("margin", 0.0),
            template_name=located.get("matched_variant", located.get("template_name")),
            category=located.get("category", "unknown"),
            category_verified=located.get("category_verified", False),
            category_reason=located.get("category_reason", ""),
            candidate_categories=located.get("candidate_categories", ()),
        )

    expected = located["template_name"]
    matched_variant = located.get("matched_variant", expected)
    siege_identity_fallback = (
        expected in siege_identities
        and siege_locator_fallback
    )
    recognition_threshold = (
        min(threshold, 0.89)
        if siege_identity_fallback
        else threshold
    )

    recognition = classify_icon(
        slot_id,
        located["icon_image"],
        templates,
        battlefield_verified=battlefield_verified,
        screenshot_fresh=screenshot_fresh,
        threshold=recognition_threshold,
        min_margin=min_margin,
        icon_category=icon_category,
    )

    # The relaxed locator threshold is limited to spell candidates and the
    # independently verified siege fallback above.
    spell_identities = {"rage_spell", "freeze_spell", "totem_spell"}

    if (
        expected not in spell_identities
        and not siege_locator_fallback
        and located["score"] < locator_threshold
    ):
        return _reject(
            slot_id,
            "best full-card template score is below threshold",
            located["score"],
            located["margin"],
            located["bounds"],
            expected,
            located["icon_image"],
            category=located.get("category", "unknown"),
            category_verified=located.get("category_verified", False),
            category_reason=located.get("category_reason", ""),
            candidate_categories=located.get("candidate_categories", ()),
        )

    if not recognition.verified:
        return _reject(
            slot_id,
            f"located {expected}, but identity verification failed: "
            f"{recognition.reason}",
            located["score"],
            located["margin"],
            located["bounds"],
            expected,
            located["icon_image"],
            category=located.get("category", "unknown"),
            category_verified=located.get("category_verified", False),
            category_reason=located.get("category_reason", ""),
            candidate_categories=located.get("candidate_categories", ()),
        )

    if recognition.troop_type != expected:
        return _reject(
            slot_id,
            "identity conflict: template locator and classifier disagree",
            located["score"],
            located["margin"],
            located["bounds"],
            expected,
            located["icon_image"],
            category=located.get("category", "unknown"),
            category_verified=located.get("category_verified", False),
            category_reason=located.get("category_reason", ""),
            candidate_categories=located.get("candidate_categories", ()),
        )

    return FullCardRecognitionResult(
        slot_id=slot_id,
        troop_type=recognition.troop_type,
        confidence=float(min(located["score"], recognition.confidence)),
        verified=True,
        reason=(
            f"{recognition.reason}; {located['reason']}"
            + (
                "; siege-specific fallback used with independent identity agreement"
                if siege_identity_fallback else ""
            )
        ),
        icon_bounds=located["bounds"],
        matched_template=matched_variant,
        template_match_score=float(located["score"]),
        template_match_margin=float(located["margin"]),
        icon_image=located["icon_image"],
        category=located.get("category", "unknown"),
        category_verified=located.get("category_verified", False),
        category_reason=located.get("category_reason", ""),
        candidate_categories=located.get("candidate_categories", ()),
    )



