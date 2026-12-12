"""Offline adapter from icon recognition to deployment inventory records.

This module does not capture screenshots, infer counts, call ADB, tap,
or execute deployment. A separately verified integer count is required.
"""
from attack.hv_attack.deployment_plan import DetectedSlot
from vision.army.inventory_recognition import UNKNOWN, SlotRecognition

TYPE_MAP = {
    "rage_spell": "rage",
    "freeze_spell": "freeze",
    "stone_slammer": "siege_machine",
    "stone_slammer_empty": "siege_machine",
    "stone_slammer_full": "siege_machine",
    "sky_wagon": "siege_machine",
    "sky_wagon_empty": "siege_machine",
    "sky_wagon_full": "siege_machine",
    "electro_dragons": "electro_dragons",
    "dragons": "dragons",
    "balloons": "balloons",
    "barbarian_king": "barbarian_king",
    "archer_queen": "archer_queen",
    "grand_warden": "grand_warden",
    "royal_champion": "royal_champion",
    "prince": "prince",
    "duke": "duke",
    "cc_troops": "cc_troops",
}

DONATED_STATES = {"regular", "donated", "unknown"}
SPELL_TYPES = {"rage", "freeze"}


def to_detected_slot(
    recognition: SlotRecognition,
    *,
    count: int | None,
    donated_state: str | None = None,
) -> DetectedSlot | None:
    """Convert a verified icon and separately supplied count.

    Spell source is passed through separately from identity and quantity.
    Missing source information remains None; it is never guessed.
    """
    if not isinstance(recognition, SlotRecognition):
        return None

    if not recognition.verified or recognition.troop_type == UNKNOWN:
        return None

    mapped_type = TYPE_MAP.get(recognition.troop_type)
    if mapped_type is None:
        return None

    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return None

    if donated_state is not None:
        if donated_state not in DONATED_STATES:
            return None
        if mapped_type not in SPELL_TYPES:
            return None

    return DetectedSlot(
        slot_id=recognition.slot_id,
        troop_type=mapped_type,
        count=count,
        verified=True,
        available=count > 0,
        donated_state=donated_state,
    )
