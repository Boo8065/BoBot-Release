"""Offline-only Home Village deployment planner.

This module plans actions from positively detected inventory.
It does not capture screenshots, call ADB, or perform taps.
"""

import logging
from dataclasses import dataclass

from attack.hv_attack.attack_config import ATTACK_PROFILES, AttackProfile
from attack.hv_attack.hero_registry import (
    HERO_TYPES,
    MAX_DEPLOYABLE_HEROES,
)

MAX_COUNTS = {
    "electro_dragons": 8,
    "dragons": 14,
    "balloons": 22,
    "rage": 5,
    "freeze": 1,
}

SUPPORTED_TYPES = frozenset({
    "electro_dragons",
    "dragons",
    "balloons",
    "siege_machine",
    "rage",
    "freeze",
}) | frozenset(HERO_TYPES)

ATTACK_ORDER = (
    "electro_dragons",
    "dragons",
    "balloons",
    "siege_machine",
    "heroes",
    "rage",
    "freeze",
    "remaining_troops",
    "cc_troops",
    "battle_monitor",
)


@dataclass(frozen=True)
class DetectedSlot:
    """One inventory slot, classified by an upstream vision component."""

    slot_id: str
    troop_type: str | None
    count: int
    verified: bool
    available: bool = True
    donated_state: str | None = None


@dataclass(frozen=True)
class RemainingSlot:
    """Cleanup deployment slot; identity is preserved when positively known."""

    slot_id: str
    count: int
    verified: bool = True
    available: bool = True
    troop_type: str = "remaining_troops"


@dataclass(frozen=True)
class CcTroopsSlot:
    """One Clan Castle card activation; payload quantity is not applicable."""

    slot_id: str
    verified: bool = True
    available: bool = True
    replaceable_with_siege: bool | None = None


@dataclass(frozen=True)
class PlannedAction:
    """A proposed action only; this object never executes it."""

    step: str
    slot_id: str
    troop_type: str
    count: int


@dataclass(frozen=True)
class DeploymentPlan:
    """Validated offline plan, or a rejected plan with reasons."""

    accepted: bool
    actions: tuple[PlannedAction, ...]
    errors: tuple[str, ...]


def build_electro_dragon_plan(
    slots: tuple[DetectedSlot, ...] | list[DetectedSlot],
    *,
    battlefield_verified: bool,
    screenshot_fresh: bool,
) -> DeploymentPlan:
    """Build a fail-closed plan from already-classified slots.

    No coordinates are included. No live actions are performed.
    Unknown, ambiguous, or unverified slots cause rejection rather than
    being guessed or treated as available.
    """
    errors: list[str] = []

    if not screenshot_fresh:
        errors.append("screenshot is not fresh")
    if not battlefield_verified:
        errors.append("battlefield is not verified")

    seen_ids: set[str] = set()
    accepted_slots: list[DetectedSlot] = []

    for slot in slots:
        if not isinstance(slot, DetectedSlot):
            errors.append("inventory contains an invalid slot record")
            continue

        if not slot.slot_id or slot.slot_id in seen_ids:
            errors.append(f"missing or duplicate slot id: {slot.slot_id!r}")
            continue
        seen_ids.add(slot.slot_id)

        if not slot.verified:
            errors.append(f"slot {slot.slot_id!r} is not verified")
            continue

        if isinstance(slot.count, bool) or not isinstance(slot.count, int):
            errors.append(f"slot {slot.slot_id!r} has a non-integer count")
            continue

        if slot.count < 0:
            errors.append(f"slot {slot.slot_id!r} has a negative count")
            continue

        if slot.available and (
            not isinstance(slot.troop_type, str)
            or slot.troop_type not in SUPPORTED_TYPES
        ):
            errors.append(
                f"slot {slot.slot_id!r} has unsupported identity: "
                f"{slot.troop_type!r}"
            )
            continue

        if slot.available and not slot.troop_type:
            errors.append(f"available slot {slot.slot_id!r} has unknown identity")
            continue

        if slot.available and slot.count == 0:
            # A verified empty slot is not an error and produces no action.
            continue

        if slot.available and slot.troop_type:
            accepted_slots.append(slot)

    if errors:
        return DeploymentPlan(False, (), tuple(errors))

    # The planner needs an actual detected Electro Dragon slot to proceed.
    if not any(s.troop_type == "electro_dragons" for s in accepted_slots):
        return DeploymentPlan(
            False, (), ("no verified Electro Dragon slot detected",)
        )

    actions: list[PlannedAction] = []

    def add(slot: DetectedSlot, step: str, count: int | None = None) -> None:
        actual = slot.count if count is None else min(slot.count, count)
        if actual > 0:
            actions.append(
                PlannedAction(step, slot.slot_id, slot.troop_type or "", actual)
            )

    by_type: dict[str, list[DetectedSlot]] = {}
    for slot in accepted_slots:
        by_type.setdefault(slot.troop_type or "", []).append(slot)

    for troop_type in ("electro_dragons", "balloons", "siege_machine"):
        for slot in by_type.get(troop_type, []):
            limit = 1 if troop_type == "siege_machine" else MAX_COUNTS.get(troop_type)
            add(slot, troop_type, limit)

    # Only detected heroes are included. The account need not have all six.
    heroes = [
        s for s in accepted_slots
        if s.troop_type in HERO_TYPES
    ]
    if len(heroes) > MAX_DEPLOYABLE_HEROES:
        return DeploymentPlan(
            False, (), ("more than four hero slots were detected",)
        )

    for slot in heroes:
        add(slot, "heroes", 1)

    # Preserve detected spell counts within the requested limits.
    for spell_type in ("rage", "freeze"):
        for slot in by_type.get(spell_type, []):
            add(slot, spell_type, MAX_COUNTS[spell_type])

    # Unknown extra troops are not swept automatically. A separate,
    # identity-aware remaining-troops pass must be designed and tested first.
    # Monitoring is a future execution-stage responsibility.
    # Speed-up is intentionally excluded from this offline deployment plan.
    actions.append(PlannedAction("battle_monitor", "", "battle_state", 0))

    return DeploymentPlan(True, tuple(actions), ())


def build_attack_plan(
    profile: AttackProfile,
    slots: tuple[DetectedSlot, ...] | list[DetectedSlot],
    *,
    battlefield_verified: bool,
    screenshot_fresh: bool,
    remaining_slots: tuple[RemainingSlot, ...] | list[RemainingSlot] = (),
    cc_troops_slot: CcTroopsSlot | None = None,
) -> DeploymentPlan:
    """Build an offline plan from actually detected inventory.

    Profile quantities are maximum deployment limits, not required quantities.
    Missing individual troop or spell types are allowed. At least one regular
    troop of the selected profile's primary type or balloons must be present.
    Duplicate slots share one combined maximum per troop or spell type.
    """
    if not isinstance(profile, AttackProfile):
        return DeploymentPlan(False, (), ("invalid attack profile",))
    if ATTACK_PROFILES.get(profile.key) != profile:
        return DeploymentPlan(False, (), ("unknown or altered attack profile",))

    errors: list[str] = []
    if not screenshot_fresh:
        errors.append("screenshot is not fresh")
    if not battlefield_verified:
        errors.append("battlefield is not verified")

    seen_ids: set[str] = set()
    accepted_slots: list[DetectedSlot] = []

    for item in slots:
        if not isinstance(item, DetectedSlot):
            errors.append("inventory contains an invalid slot record")
            continue

        if not isinstance(item.slot_id, str) or not item.slot_id.strip():
            errors.append("inventory contains a missing slot id")
            continue
        if item.slot_id in seen_ids:
            errors.append(f"duplicate slot id: {item.slot_id!r}")
            continue
        seen_ids.add(item.slot_id)

        if not item.verified:
            errors.append(f"slot {item.slot_id!r} is not verified")
            continue

        if isinstance(item.count, bool) or not isinstance(item.count, int):
            errors.append(f"slot {item.slot_id!r} has a non-integer count")
            continue
        if item.count < 0:
            errors.append(f"slot {item.slot_id!r} has a negative count")
            continue

        if item.available and (
            not isinstance(item.troop_type, str)
            or item.troop_type not in SUPPORTED_TYPES
        ):
            errors.append(
                f"slot {item.slot_id!r} has unsupported identity: "
                f"{item.troop_type!r}"
            )
            continue

        if item.available and item.count == 0:
            continue

        if item.available and item.troop_type in {"rage", "freeze"}:
            if item.donated_state not in {"regular", "donated"}:
                errors.append(
                    f"spell slot {item.slot_id!r} has an unknown donated source"
                )
                continue

        if item.available and item.troop_type:
            accepted_slots.append(item)

    primary = profile.primary_troop
    regular_troop_types = {primary, "balloons"}

    regular_troop_count = sum(
        item.count
        for item in accepted_slots
        if item.troop_type in regular_troop_types
    )
    if regular_troop_count == 0:
        return DeploymentPlan(False, (), ("no regular troops detected",))

    if errors:
        return DeploymentPlan(False, (), tuple(errors))

    heroes = [
        item for item in accepted_slots
        if item.troop_type in HERO_TYPES
    ]
    if len(heroes) > profile.max_selected_heroes:
        return DeploymentPlan(
            False, (), ("more than four hero slots were detected",)
        )

    unsupported_heroes = [
        item.troop_type for item in heroes
        if item.troop_type not in profile.supported_heroes
    ]
    if unsupported_heroes:
        return DeploymentPlan(
            False, (),
            (f"unsupported hero selection: {unsupported_heroes}",),
        )

    by_type: dict[str, list[DetectedSlot]] = {}
    donated_by_type: dict[str, list[DetectedSlot]] = {}

    for item in accepted_slots:
        troop_type = item.troop_type or ""

        if troop_type in {"rage", "freeze"}:
            if item.donated_state == "donated":
                donated_by_type.setdefault(troop_type, []).append(item)
            else:
                by_type.setdefault(troop_type, []).append(item)
        else:
            by_type.setdefault(troop_type, []).append(item)

    actions: list[PlannedAction] = []
    composition_overflow: list[RemainingSlot] = []

    def add_with_combined_limit(
        troop_type: str,
        step: str,
        maximum: int,
    ) -> None:
        remaining = maximum
        for item in by_type.get(troop_type, []):
            if remaining <= 0:
                break
            count = min(item.count, remaining)
            if count > 0:
                actions.append(
                    PlannedAction(step, item.slot_id, troop_type, count)
                )
                remaining -= count
            overflow = item.count - count
            if overflow > 0 and troop_type in {primary, "balloons"}:
                composition_overflow.append(
                    RemainingSlot(
                        item.slot_id,
                        overflow,
                    )
                )

    # Regular troops: actual quantities, capped across duplicate slots.
    add_with_combined_limit(
        primary, primary, profile.primary_troop_count
    )
    add_with_combined_limit(
        "balloons", "balloons", profile.balloons_count
    )

    # One siege machine maximum across the complete inventory.
    add_with_combined_limit("siege_machine", "siege_machine", 1)

    # Only detected heroes are included.
    for item in heroes:
        actions.append(
            PlannedAction("heroes", item.slot_id, item.troop_type or "", 1)
        )

    # Regular spells retain their own profile limits.
    add_with_combined_limit("rage", "rage", profile.rage_count)
    add_with_combined_limit("freeze", "freeze", profile.freeze_count)

    # Donated Clan Castle spells are validated and planned separately.
    donated_counts = {
        spell_type: sum(item.count for item in donated_by_type.get(spell_type, []))
        for spell_type in ("rage", "freeze")
    }
    donated_counts = {
        spell_type: count
        for spell_type, count in donated_counts.items()
        if count > 0
    }

    if donated_counts:
        observed_combination = tuple(sorted(donated_counts.items()))
        allowed_combinations = {
            tuple(sorted(option))
            for option in profile.clan_castle_spell_options
        }

        if donated_counts.keys() == {"freeze"}:
            logging.getLogger(__name__).info(
                "[ATTACK PLAN] Leaving donated Freeze spells unused (%d). "
                "No donated Rage was available; continuing with the regular army.",
                donated_counts["freeze"],
            )
        elif observed_combination not in allowed_combinations:
            errors.append(
                "donated Clan Castle spells do not match a configured "
                "combination"
            )
        else:
            for spell_type in ("rage", "freeze"):
                for item in donated_by_type.get(spell_type, []):
                    actions.append(
                        PlannedAction(
                            "clan_castle_spell",
                            item.slot_id,
                            spell_type,
                            item.count,
                        )
                    )

    # Anonymous active troop/spell cards are cleaned up after the selected
    # composition. Their identity is deliberately not inferred.
    for item in remaining_slots:
        if not isinstance(item, RemainingSlot):
            errors.append("remaining inventory contains an invalid slot record")
            continue
        if not isinstance(item.slot_id, str) or not item.slot_id.strip():
            errors.append("remaining inventory contains a missing slot id")
            continue
        if item.slot_id in seen_ids:
            errors.append(f"duplicate slot id: {item.slot_id!r}")
            continue
        seen_ids.add(item.slot_id)
        if not item.verified or not item.available:
            errors.append(
                f"remaining slot {item.slot_id!r} is not verified "
                "and available"
            )
            continue
        if (
            isinstance(item.count, bool)
            or not isinstance(item.count, int)
            or not 1 <= item.count <= 99
        ):
            errors.append(f"remaining slot {item.slot_id!r} has an invalid quantity")
            continue
        actions.append(
            PlannedAction(
                "remaining_troops",
                item.slot_id,
                "remaining_troops",
                item.count,
            )
        )

    for item in composition_overflow:
        actions.append(
            PlannedAction(
                "remaining_troops",
                item.slot_id,
                "remaining_troops",
                item.count,
            )
        )

    if errors:
        return DeploymentPlan(False, (), tuple(errors))

    # Clan Castle card is a distinct one-activation action, never a RemainingSlot.
    # It is deliberately appended after all remaining-troop cleanup actions.
    if cc_troops_slot is not None:
        if not isinstance(cc_troops_slot, CcTroopsSlot):
            errors.append("Clan Castle inventory contains an invalid slot record")
        elif not isinstance(cc_troops_slot.slot_id, str) or not cc_troops_slot.slot_id.strip():
            errors.append("Clan Castle inventory contains a missing slot id")
        elif cc_troops_slot.slot_id in seen_ids:
            errors.append(f"duplicate slot id: {cc_troops_slot.slot_id!r}")
        elif not cc_troops_slot.verified or not cc_troops_slot.available:
            errors.append(f"Clan Castle slot {cc_troops_slot.slot_id!r} is not verified and available")
        else:
            actions.append(PlannedAction(
                "cc_troops_deploy", cc_troops_slot.slot_id, "cc_troops", 1
            ))

    if errors:
        return DeploymentPlan(False, (), tuple(errors))

    actions.append(PlannedAction("battle_monitor", "", "battle_state", 0))

    return DeploymentPlan(True, tuple(actions), ())



