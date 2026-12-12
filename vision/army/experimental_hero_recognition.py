"""Experimental per-hero score floors; not used by production automatically."""
from collections.abc import Mapping

import cv2
import numpy as np

from vision.army.inventory_recognition import (
    UNKNOWN,
    SlotRecognition,
    _comparison_gray,
    _read_image,
)

# Provisional research values only. Calibrate using independent positive and
# negative examples before any production adoption.
DEFAULT_HERO_FLOORS = {
    "barbarian_king": 0.80,
    "archer_queen": 0.80,
    "grand_warden": 0.80,
    "royal_champion": 0.80,
    "prince": 0.80,
    "duke": 0.80,
}

DEFAULT_MIN_MARGIN = 0.10


def classify_hero_icon_experimental(
    slot_id: str,
    icon_image,
    templates: Mapping[str, object],
    *,
    battlefield_verified: bool,
    screenshot_fresh: bool,
    hero_floors: Mapping[str, float] = DEFAULT_HERO_FLOORS,
    min_margin: float = DEFAULT_MIN_MARGIN,
) -> SlotRecognition:
    """Experimental hero classifier using per-hero floors and a score margin.

    All supplied templates compete, including troops, spells and siege
    machines. The winning template must be a configured hero and meet its
    floor plus the required lead over the runner-up.

    This function is not wired into production attack or deployment flow.
    """
    def reject(reason, score=0.0):
        return SlotRecognition(
            slot_id=slot_id,
            troop_type=UNKNOWN,
            count=None,
            confidence=float(score),
            verified=False,
            reason=reason,
        )

    if not isinstance(slot_id, str) or not slot_id.strip():
        return reject("missing slot id")
    if not battlefield_verified:
        return reject("battlefield is not verified")
    if not screenshot_fresh:
        return reject("screenshot is not fresh")
    if not isinstance(min_margin, (int, float)) or not 0.0 <= min_margin <= 1.0:
        return reject("invalid ambiguity margin")
    if not hero_floors:
        return reject("no hero score floors supplied")

    for name, floor in hero_floors.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or name == UNKNOWN
            or not isinstance(floor, (int, float))
            or not 0.0 <= floor <= 1.0
        ):
            return reject("invalid hero score floor")

    candidate = _read_image(icon_image)
    if candidate is None:
        return reject("icon image is missing or invalid")
    if not templates:
        return reject("no reference templates supplied")

    candidate_gray = _comparison_gray(candidate)
    if candidate_gray is None:
        return reject("icon image is missing or invalid")

    scores = []
    for name, raw_template in templates.items():
        if not isinstance(name, str) or not name.strip() or name == UNKNOWN:
            continue
        template = _read_image(raw_template)
        if template is None:
            continue
        template_gray = _comparison_gray(template)
        if template_gray is None:
            continue

        score = float(cv2.matchTemplate(
            candidate_gray, template_gray, cv2.TM_CCOEFF_NORMED
        )[0, 0])
        if np.isfinite(score):
            scores.append((name, score))

    if not scores:
        return reject("no compatible valid templates")

    scores.sort(key=lambda item: item[1], reverse=True)
    best_name, best_score = scores[0]
    runner_up_score = scores[1][1] if len(scores) > 1 else -1.0

    if best_name not in hero_floors:
        return reject("best template is not a configured hero", best_score)

    floor = float(hero_floors[best_name])
    if best_score < floor:
        return reject("hero score is below its configured floor", best_score)

    margin = best_score - runner_up_score
    if margin < min_margin:
        return reject("hero match is ambiguous; margin below minimum", best_score)

    return SlotRecognition(
        slot_id=slot_id,
        troop_type=best_name,
        count=None,
        confidence=best_score,
        verified=True,
        reason="experimental hero floor and margin passed; count remains unknown",
    )

def rank_template_matches(image, templates: Mapping[str, object]):
    """Return template scores ranked highest-first for offline diagnostics.

    This helper does not accept or reject a hero. Use the tight-crop result
    for the experimental decision; full-card rankings are secondary evidence.
    """
    candidate = _read_image(image)
    if candidate is None or not templates:
        return []

    candidate_gray = _comparison_gray(candidate)
    if candidate_gray is None:
        return []

    scores = []
    for name, raw_template in templates.items():
        if not isinstance(name, str) or not name.strip() or name == UNKNOWN:
            continue
        template = _read_image(raw_template)
        if template is None:
            continue
        template_gray = _comparison_gray(template)
        if template_gray is None:
            continue

        score = float(cv2.matchTemplate(
            candidate_gray, template_gray, cv2.TM_CCOEFF_NORMED
        )[0, 0])
        if np.isfinite(score):
            scores.append((name, score))

    return sorted(scores, key=lambda item: item[1], reverse=True)
