"""Offline-only inventory icon recognition.

This module never captures screenshots, calls ADB, taps, or deploys troops.
Counts remain UNKNOWN until a separately tested count recognizer is added.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vision.army.spell_color_recognition import (
    FREEZE,
    RAGE,
    classify_spell_icon,
)

UNKNOWN = "UNKNOWN"


def _inventory_identity(template_name: str) -> str:
    """Return the canonical identity shared by visual template variants."""
    if template_name in (
        "sky_wagon",
        "sky_wagon_empty",
        "sky_wagon_full",
        "sky_wagon_empty_live",
        "sky_wagon_selected",
    ):
        return "sky_wagon"

    if template_name in (
        "stone_slammer_empty",
        "stone_slammer_full",
        "stone_slammer_selected",
    ):
        return "stone_slammer"

    if template_name in ("dragon_rider", "dragon_rider_variant2"):
        return "dragon_rider"

    return template_name


@dataclass(frozen=True)
class SlotRecognition:
    slot_id: str
    troop_type: str
    count: int | None
    confidence: float
    verified: bool
    reason: str


def _read_image(image):
    """Accept an image array or image path; return None for invalid input."""
    if isinstance(image, (str, Path)):
        image = cv2.imread(str(image), cv2.IMREAD_COLOR)

    if not isinstance(image, np.ndarray) or image.size == 0:
        return None

    if image.ndim not in (2, 3):
        return None

    if image.ndim == 3 and image.shape[2] not in (3, 4):
        return None

    return image


def load_inventory_templates(template_dir=None):
    """Load the approved offline inventory references.

    Returns color images keyed by project troop/hero/spell identifiers.
    This function reads files only; it never captures screens or interacts
    with the game.
    """
    if template_dir is None:
        template_dir = (
            Path(__file__).resolve().parents[2]
            / "assets" / "attack_units_cropped"
        )

    template_dir = Path(template_dir)
    filenames = {
        "rage_spell": "rage_spell.png",
        "freeze_spell": "freeze_spell.png",
        "totem_spell": "totem_spell.png",
        "stone_slammer_empty": "siege_stone_slammer_empty.png",
        "stone_slammer_full": "siege_stone_slammer_full.png",
        "stone_slammer_selected": "siege_stone_slammer_selected.png",
        "sky_wagon_empty": "sky_wagon_empty.png",
        "sky_wagon_full": "sky_wagon_full.png",
        "sky_wagon_empty_live": "sky_wagon_empty_live.png",
        "sky_wagon_selected": "sky_wagon_selected.png",
        "balloons": "balloons.png",
        "dragon_rider": "dragon_rider.png",
        "dragon_rider_variant2": "dragon_rider_variant2.png",
        "dragons": "dragon.png",
        "electro_dragons": "electro_dragon.png",
        "barbarian_king": "barbarian_king.png",
        "archer_queen": "archer_queen.png",
        "prince": "prince.png",
        "grand_warden": "grand_warden.png",
        "royal_champion": "royal_champion.png",
        "duke": "duke.png",
    }

    if not template_dir.is_dir():
        raise FileNotFoundError(
            f"Inventory template directory not found: {template_dir}"
        )

    templates = {}
    for label, filename in filenames.items():
        path = template_dir / filename
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(
                f"Missing or unreadable inventory template: {path}"
            )
        # The source Sky Wagon references contain top rows that are not
        # present in the live card crop. Trim in memory; preserve source files.
        if label == "sky_wagon_empty":
            image = image[2:, :].copy()
        elif label == "sky_wagon_full":
            image = image[4:, :].copy()

        templates[label] = image

    return templates

def _comparison_gray(image, size=64):
    """Convert to grayscale and fit into a square without distorting aspect ratio."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = gray.shape[:2]
    if height < 1 or width < 1:
        return None

    scale = min(size / width, size / height)
    new_width = max(1, min(size, round(width * scale)))
    new_height = max(1, min(size, round(height * scale)))
    resized = cv2.resize(gray, (new_width, new_height), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((size, size), dtype=np.uint8)
    x = (size - new_width) // 2
    y = (size - new_height) // 2
    canvas[y:y + new_height, x:x + new_width] = resized
    return canvas


def classify_icon(
    slot_id: str,
    icon_image,
    templates: Mapping[str, object],
    *,
    battlefield_verified: bool,
    screenshot_fresh: bool,
    threshold: float = 0.90,
    min_margin: float = 0.10,
    icon_category: str = "auto",
) -> SlotRecognition:
    """Classify a pre-cropped icon using same-size reference templates.

    `icon_image` and each template must be cropped to the icon area, not the
    whole card. Templates must be supplied explicitly by the caller.

    The score is normalized template similarity, not a calibrated probability.
    The troop count is always None in this initial version.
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

    if icon_category not in ("auto", "spell", "unit", "hero", "siege"):
        return reject("invalid icon category")

    if not battlefield_verified:
        return reject("battlefield is not verified")

    if not screenshot_fresh:
        return reject("screenshot is not fresh")

    if not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
        return reject("invalid threshold")

    if not isinstance(min_margin, (int, float)) or not 0.0 <= min_margin <= 1.0:
        return reject("invalid ambiguity margin")

    candidate = _read_image(icon_image)
    if candidate is None:
        return reject("icon image is missing or invalid")

    if not templates:
        return reject("no reference templates supplied")

    # Totem Spell has its own icon template. Check it before the dedicated
    # Rage/Freeze color classifier so it cannot be mislabeled by color alone.
    if icon_category in ("spell", "auto") and "totem_spell" in templates:
        candidate_gray = _comparison_gray(candidate)
        totem_template = _read_image(templates["totem_spell"])
        totem_gray = (
            _comparison_gray(totem_template)
            if totem_template is not None else None
        )
        if candidate_gray is not None and totem_gray is not None:
            totem_score = float(cv2.matchTemplate(
                candidate_gray, totem_gray, cv2.TM_CCOEFF_NORMED
            )[0, 0])
            if np.isfinite(totem_score) and totem_score >= threshold:
                return SlotRecognition(
                    slot_id=slot_id,
                    troop_type="totem_spell",
                    count=None,
                    confidence=totem_score,
                    verified=True,
                    reason=(
                        "Totem Spell template matched; "
                        "count recognition not implemented"
                    ),
                )

    # Spell-color recognition remains dedicated to Rage and Freeze.
    if icon_category == "spell":
        if RAGE not in templates or FREEZE not in templates:
            return reject("spell recognition requires Rage and Freeze templates")

        spell_candidate = candidate
        if spell_candidate.ndim == 2:
            spell_candidate = cv2.cvtColor(
                spell_candidate, cv2.COLOR_GRAY2BGR
            )
        elif spell_candidate.ndim == 3 and spell_candidate.shape[2] == 4:
            spell_candidate = cv2.cvtColor(
                spell_candidate, cv2.COLOR_BGRA2BGR
            )

        spell_result = classify_spell_icon(
            spell_candidate,
            {RAGE: templates[RAGE], FREEZE: templates[FREEZE]},
        )
        return SlotRecognition(
            slot_id=slot_id,
            troop_type=spell_result.spell_type,
            count=None,
            confidence=spell_result.score,
            verified=spell_result.verified,
            reason=spell_result.reason,
        )

    # In auto mode, independently check for a spell before relying on
    # grayscale matching. Slot position and configured category do not decide
    # whether the icon is a Rage or Freeze spell.
    if icon_category == "auto" and RAGE in templates and FREEZE in templates:
        spell_candidate = candidate
        if spell_candidate.ndim == 2:
            spell_candidate = cv2.cvtColor(
                spell_candidate, cv2.COLOR_GRAY2BGR
            )
        elif spell_candidate.ndim == 3 and spell_candidate.shape[2] == 4:
            spell_candidate = cv2.cvtColor(
                spell_candidate, cv2.COLOR_BGRA2BGR
            )

        spell_result = classify_spell_icon(
            spell_candidate,
            {RAGE: templates[RAGE], FREEZE: templates[FREEZE]},
        )
        if spell_result.verified:
            return SlotRecognition(
                slot_id=slot_id,
                troop_type=spell_result.spell_type,
                count=None,
                confidence=spell_result.score,
                verified=True,
                reason=spell_result.reason,
            )

    # Keep the best visual match for each canonical identity. Sky Wagon's
    # Empty and Full appearances must not compete against one another.
    identity_scores = {}
    candidate_gray = _comparison_gray(candidate)
    if candidate_gray is None:
        return reject("icon image is missing or invalid")

    for name, raw_template in templates.items():
        if not isinstance(name, str) or not name.strip() or name == UNKNOWN:
            continue

        # Auto-mode spell candidates must pass color verification above.
        if icon_category == "auto" and name in (RAGE, FREEZE):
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

        if not np.isfinite(score):
            continue

        identity = _inventory_identity(name)
        current = identity_scores.get(identity)
        if current is None or score > current[0]:
            identity_scores[identity] = (score, name)

    if not identity_scores:
        return reject("no compatible valid templates")

    ranked = sorted(
        ((score, identity, variant)
         for identity, (score, variant) in identity_scores.items()),
        reverse=True,
    )
    best_score, best_identity, best_variant = ranked[0]
    second_score = ranked[1][0] if len(ranked) > 1 else -1.0

    if best_score < threshold:
        return reject("best template score is below threshold", best_score)

    if len(ranked) > 1 and best_score - second_score < min_margin:
        return reject("template match is ambiguous", best_score)

    return SlotRecognition(
        slot_id=slot_id,
        troop_type=best_identity,
        count=None,
        confidence=best_score,
        verified=True,
        reason=(
            f"icon template matched ({best_variant}); "
            "count recognition not implemented"
        ),
    )
