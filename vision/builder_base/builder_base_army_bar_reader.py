"""Offline reader for the fixed Builder Base army bar."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from vision.builder_base.builder_base_card_detection import (
    PHASE1_TROOP_SLOTS,
    PHASE2_TROOP_SLOTS,
    BuilderBaseCardsDetection,
    detect_builder_base_cards,
)
from vision.builder_base.builder_base_phase_detection import BuilderBasePhase


class ArmyBarCardState(str, Enum):
    ACTIVE = "active"
    UNAVAILABLE = "unavailable"
    DEPLETED = "depleted"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class BuilderBaseArmyBarSlot:
    slot_id: str
    center: tuple[int, int]
    state: ArmyBarCardState
    available: bool | None
    remaining_count: int | None
    reason: str


@dataclass(frozen=True)
class BuilderBaseArmyBarRead:
    phase: BuilderBasePhase
    valid: bool
    hero_available: bool | None
    troop_slots: tuple[BuilderBaseArmyBarSlot, ...]
    reason: str


def read_builder_base_army_bar(
    screenshot: object,
    phase: BuilderBasePhase,
    *,
    detector: Callable = detect_builder_base_cards,
) -> BuilderBaseArmyBarRead:
    """Read fixed Builder Base slots and label grey Phase 2 cards depleted.

    Builder Base's visible slot number and troop level are not troop counts.
    This reader reports availability only and leaves remaining_count unknown.
    """
    if phase not in (BuilderBasePhase.PHASE1, BuilderBasePhase.PHASE2):
        return BuilderBaseArmyBarRead(
            phase=BuilderBasePhase.UNKNOWN,
            valid=False,
            hero_available=None,
            troop_slots=(),
            reason="A verified Builder Base phase is required.",
        )
    if not callable(detector):
        return BuilderBaseArmyBarRead(
            phase=phase,
            valid=False,
            hero_available=None,
            troop_slots=(),
            reason="Card detector is not callable.",
        )

    try:
        detection = detector(screenshot, phase)
    except Exception as exc:
        return BuilderBaseArmyBarRead(
            phase=phase,
            valid=False,
            hero_available=None,
            troop_slots=(),
            reason=f"Card detector failed: {type(exc).__name__}: {exc}",
        )

    if not isinstance(detection, BuilderBaseCardsDetection):
        return BuilderBaseArmyBarRead(
            phase=phase,
            valid=False,
            hero_available=None,
            troop_slots=(),
            reason="Card detector returned an unexpected result type.",
        )
    if detection.phase != phase or detection.valid is not True:
        return BuilderBaseArmyBarRead(
            phase=phase,
            valid=False,
            hero_available=None,
            troop_slots=(),
            reason=f"Card detection was invalid: {detection.reason}",
        )

    expected_centers = (
        PHASE1_TROOP_SLOTS
        if phase == BuilderBasePhase.PHASE1
        else PHASE2_TROOP_SLOTS
    )
    if (
        detection.hero is None
        or type(detection.hero.available) is not bool
        or len(detection.troops) != len(expected_centers)
    ):
        return BuilderBaseArmyBarRead(
            phase=phase,
            valid=False,
            hero_available=None,
            troop_slots=(),
            reason="Card detection did not provide every expected slot.",
        )

    slots = []
    for index, (card, center) in enumerate(
        zip(detection.troops, expected_centers),
        start=1,
    ):
        if card.slot != center or type(card.available) is not bool:
            return BuilderBaseArmyBarRead(
                phase=phase,
                valid=False,
                hero_available=None,
                troop_slots=(),
                reason=f"Troop slot {index} was not read consistently.",
            )

        if card.available:
            state = ArmyBarCardState.ACTIVE
        elif phase == BuilderBasePhase.PHASE2:
            state = ArmyBarCardState.DEPLETED
        else:
            state = ArmyBarCardState.UNAVAILABLE

        slots.append(
            BuilderBaseArmyBarSlot(
                slot_id=f"troop_{index}",
                center=center,
                state=state,
                available=card.available,
                remaining_count=None,
                reason=card.reason,
            )
        )

    return BuilderBaseArmyBarRead(
        phase=phase,
        valid=True,
        hero_available=detection.hero.available,
        troop_slots=tuple(slots),
        reason=detection.reason,
    )
