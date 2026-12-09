
"""Offline Top Right Dragon execution planner.

Reuses Top-Left event behavior and applies Top-Right coordinate transformations.
No ADB or device integration.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from attack.hv_attack.deployment_plan import DeploymentPlan
from attack.hv_attack.strategies.dragon.dragon_top_left import (
    HERO_RED_GROUP,
    DragonTopLeftExecution,
    ExecutionEvent,
    build_dragon_top_left_execution,
)

SCREEN_WIDTH = 1600
RIGHT_GROUP_SHIFT = (10, -10)
REMAINING_CORRIDOR_SHIFT = (10, 10)


@dataclass(frozen=True)
class DragonTopRightExecution:
    accepted: bool
    events: tuple[ExecutionEvent, ...]
    errors: tuple[str, ...]
    random_seed: int | None


def _mirror(point):
    return SCREEN_WIDTH - point[0], point[1]


def _transform(point, shift):
    mirrored = _mirror(point)
    return mirrored[0] + shift[0], mirrored[1] + shift[1]


def _transform_event(event):
    if not event.coordinates:
        return event

    if event.event_type == "hero_deploy":
        shift = None if event.item in HERO_RED_GROUP else RIGHT_GROUP_SHIFT
    elif event.event_type == "siege_deploy":
        shift = RIGHT_GROUP_SHIFT
    elif event.event_type == "troop_deploy":
        shift = RIGHT_GROUP_SHIFT if event.item in {
            "dragons", "balloons"
        } else None
    elif event.event_type in {
        "spell_deploy", "clan_castle_spell_deploy"
    }:
        shift = (0, 0)
    elif event.event_type in {
        "remaining_deploy",
        "cc_troops_deploy",
    }:
        shift = REMAINING_CORRIDOR_SHIFT
    else:
        shift = None

    if shift is None:
        return event

    coordinates = tuple(
        _transform(point, shift) for point in event.coordinates
    )
    return replace(event, coordinates=coordinates)


def build_dragon_top_right_execution(
    plan: DeploymentPlan,
    *,
    random_seed: int | None = None,
    card_coordinates: dict[str, tuple[int, int]] | None = None,
) -> DragonTopRightExecution:
    """Build Top-Right schedule with identical Top-Left behavior."""
    left_result: DragonTopLeftExecution = build_dragon_top_left_execution(
        plan,
        random_seed=random_seed,
        card_coordinates=card_coordinates,
    )

    if not left_result.accepted:
        return DragonTopRightExecution(
            False, (), left_result.errors, random_seed
        )

    events = tuple(_transform_event(event) for event in left_result.events)
    return DragonTopRightExecution(True, events, (), random_seed)

