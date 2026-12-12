"""Offline adapter from dynamic army-bar inventory to the deployment planner.

No layout or screenshot coordinates are required. The reader supplies
discovered slot IDs and verified inventory records.
"""

from attack.hv_attack.attack_config import AttackProfile
from attack.hv_attack.deployment_plan import (
    DeploymentPlan,
    DetectedSlot,
    RemainingSlot,
    CcTroopsSlot,
    build_attack_plan,
)
from vision.army.army_bar_inventory_reader import (
    InventoryReadResult,
    InventorySlotResult,
)
from vision.army.inventory_adapter import to_detected_slot
from vision.army.inventory_recognition import UNKNOWN, SlotRecognition

HERO_TYPES = {
    "barbarian_king",
    "archer_queen",
    "grand_warden",
    "royal_champion",
    "prince",
    "duke",
}

SIEGE_TYPES = {
    "stone_slammer",
    "stone_slammer_empty",
    "stone_slammer_full",
    "sky_wagon",
    "sky_wagon_empty",
    "sky_wagon_full",
}


TROOP_TYPES = {
    "electro_dragons",
    "dragons",
    "balloons",
    "dragon_rider",
}

SPELL_TYPES = {
    "rage_spell",
    "freeze_spell",
    "totem_spell",
}



def _rejected(*errors: str) -> DeploymentPlan:
    return DeploymentPlan(False, (), tuple(errors))


def _slot_count(
    item: InventorySlotResult,
) -> tuple[int | None, str | None]:
    """Return a trustworthy count or a rejection reason."""

    if item.troop_type in HERO_TYPES | SIEGE_TYPES:
        if item.count is not None and item.count != 1:
            return None, f"slot {item.slot_id!r} has an invalid hero/siege count"
        return 1, None

    if not item.quantity_verified or item.count is None:
        return None, f"slot {item.slot_id!r} has no verified quantity"

    if isinstance(item.count, bool) or not isinstance(item.count, int):
        return None, f"slot {item.slot_id!r} has an invalid quantity"

    if not 1 <= item.count <= 99:
        return None, f"slot {item.slot_id!r} has a quantity outside 1..99"

    return item.count, None


def build_plan_from_inventory(
    inventory: InventoryReadResult,
    profile: AttackProfile,
    *,
    battlefield_verified: bool,
    screenshot_fresh: bool,
) -> DeploymentPlan:
    """Validate dynamic reader output and build an offline attack plan."""

    if not isinstance(inventory, InventoryReadResult):
        return _rejected("invalid inventory result")

    if not inventory.accepted:
        return _rejected("inventory reader did not accept the screenshot")

    if not isinstance(profile, AttackProfile):
        return _rejected("invalid attack profile")

    if not isinstance(inventory.slots, tuple) or not inventory.slots:
        return _rejected("inventory must contain a non-empty slot tuple")

    result_ids = []
    for item in inventory.slots:
        if not isinstance(item, InventorySlotResult):
            return _rejected("inventory contains an invalid result record")
        if not isinstance(item.slot_id, str) or not item.slot_id.strip():
            return _rejected("inventory contains a missing slot id")
        result_ids.append(item.slot_id)

    if len(set(result_ids)) != len(result_ids):
        return _rejected("inventory contains duplicate slot ids")

    siege_count = sum(
        1 for item in inventory.slots
        if item.troop_type in SIEGE_TYPES
    )
    if siege_count > 1:
        return _rejected("inventory contains more than one siege machine")
    if siege_count and any(
        item.troop_type == "cc_troops" for item in inventory.slots
    ):
        return _rejected(
            "inventory contains both a Siege Machine and Clan Castle troops"
        )

    detected: list[DetectedSlot] = []
    remaining: list[RemainingSlot] = []
    cc_troops_slot: CcTroopsSlot | None = None
    errors: list[str] = []

    composition_types = {
        profile.primary_troop,
        "balloons",
    }
    if profile.rage_count > 0:
        composition_types.add("rage_spell")
    if profile.freeze_count > 0:
        composition_types.add("freeze_spell")

    for item in inventory.slots:
        troop_type = item.troop_type

        # Verified depleted troop/spell cards are not deployable.
        if (
            troop_type in TROOP_TYPES | SPELL_TYPES or troop_type == UNKNOWN
        ) and (
            item.availability_state == "DEPLOYED"
            and item.quantity_verified
            and item.count == 0
        ):
            continue

        # Clan Castle troops are a distinct, positively recognized card.
        # One activation deploys the Clan Castle troop payload as a unit.
        if troop_type == "cc_troops":
            # This is a single card activation, not a troop quantity.
            # A missing quantity badge is expected and must not block it.
            if not item.verified or item.count is not None or item.quantity_verified:
                errors.append(
                    f"Clan Castle troop slot {item.slot_id!r} has invalid card metadata"
                )
            elif cc_troops_slot is not None:
                errors.append("inventory contains more than one Clan Castle troop card")
            else:
                cc_troops_slot = CcTroopsSlot(
                    slot_id=item.slot_id,
                    verified=True,
                    available=item.availability_state == "ACTIVE",
                    replaceable_with_siege=item.replaceable_with_siege,
                )
            continue

        # Explicitly anonymous active cards retain quantity and slot order,
        # but never acquire a guessed troop or spell identity.
        if item.anonymous_remaining:
            if (
                troop_type != UNKNOWN
                or item.availability_state != "ACTIVE"
                or not item.quantity_verified
                or isinstance(item.count, bool)
                or not isinstance(item.count, int)
                or not 1 <= item.count <= 99
            ):
                errors.append(
                    f"slot {item.slot_id!r} has invalid anonymous remaining metadata"
                )
                continue

            remaining.append(RemainingSlot(item.slot_id, item.count))
            continue

        if not item.verified or troop_type == UNKNOWN:
            errors.append(f"slot {item.slot_id!r} has an unverified identity")
            continue

        # Recognized troops or spells outside the selected composition are
        # cleanup inventory. Classification here is based on the configured
        # composition, not on whether the type has a deployment profile.
        if troop_type in TROOP_TYPES | SPELL_TYPES:
            count, count_error = _slot_count(item)
            if count_error:
                errors.append(count_error)
                continue

            if troop_type not in composition_types:
                remaining.append(RemainingSlot(item.slot_id, count))
                continue

        else:
            count, count_error = _slot_count(item)
            if count_error:
                errors.append(count_error)
                continue

            if troop_type not in HERO_TYPES | SIEGE_TYPES | {"cc_troops"}:
                remaining.append(
                    RemainingSlot(
                        item.slot_id,
                        count,
                        troop_type=troop_type,
                    )
                )
                continue

        recognition = SlotRecognition(
            slot_id=item.slot_id,
            troop_type=troop_type,
            count=None,
            confidence=item.confidence,
            verified=item.verified,
            reason=item.reason,
        )

        converted = to_detected_slot(
            recognition,
            count=count,
            donated_state=(
                item.donated_state
                if troop_type in {"rage_spell", "freeze_spell"}
                else None
            ),
        )
        if converted is None:
            errors.append(
                f"slot {item.slot_id!r} could not be converted to planner inventory"
            )
            continue

        detected.append(converted)

    if errors:
        return _rejected(*errors)

    return build_attack_plan(
        profile,
        detected,
        battlefield_verified=battlefield_verified,
        screenshot_fresh=screenshot_fresh,
        remaining_slots=remaining,
        cc_troops_slot=cc_troops_slot,
    )




