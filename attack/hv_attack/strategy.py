"""Pure, non-executing Home Village attack strategy definitions.

This module describes the sequence only. It does not tap the emulator.
Live execution must not be wired in until screen-state checks and coordinate
validation are implemented and tested.
"""
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class AttackStep:
    key: str
    description: str

ELECTRO_DRAGON_SEQUENCE = (
    AttackStep("electro_dragons", "Deploy Electro Dragons"),
    AttackStep("balloons", "Deploy Balloons"),
    AttackStep("siege_machine", "Deploy Siege Machine if available"),
    AttackStep("heroes", "Deploy available Heroes"),
    AttackStep("rage", "Deploy regular Rage spells"),
    AttackStep("freeze", "Deploy regular Freeze spells"),
    AttackStep("clan_castle_spell", "Handle donated Clan Castle spells separately"),
    AttackStep("remaining_troops", "Re-scan and deploy eligible remaining troops"),
    AttackStep("battle_monitor", "Monitor battle state and hero abilities"),
    AttackStep("speed_up", "Attempt speed-up only when battle UI is verified"),
)


# Declarative strategy metadata only; this does not enable execution.
DRAGON_SEQUENCE = (
    AttackStep("dragons", "Deploy Dragons"),
    AttackStep("balloons", "Deploy Balloons"),
    AttackStep("siege_machine", "Deploy Siege Machine if available"),
    AttackStep("heroes", "Deploy available Heroes"),
    AttackStep("rage", "Deploy regular Rage spells"),
    AttackStep("freeze", "Deploy regular Freeze spells"),
    AttackStep("clan_castle_spell", "Handle donated Clan Castle spells separately"),
    AttackStep("remaining_troops", "Re-scan and deploy eligible remaining troops"),
    AttackStep("battle_monitor", "Monitor battle state and hero abilities"),
    AttackStep("speed_up", "Attempt speed-up only when battle UI is verified"),
)

ATTACK_STRATEGIES = {
    "e_drag": ELECTRO_DRAGON_SEQUENCE,
    "dragon": DRAGON_SEQUENCE,
}


def get_attack_strategy(profile_key: str) -> tuple[AttackStep, ...] | None:
    """Return registered strategy metadata, or None for an unknown key."""
    return ATTACK_STRATEGIES.get(profile_key)

def validate_points(points: Iterable[tuple[int, int]], width: int = 1600,
                    height: int = 900) -> list[str]:
    """Report invalid screen coordinates; never clamp or silently repair them."""
    errors = []
    if width <= 0 or height <= 0:
        return [f"invalid screen dimensions: {width}x{height}"]
    for index, point in enumerate(points):
        if not isinstance(point, (tuple, list)) or len(point) != 2:
            errors.append(f"point[{index}] is not an (x, y) pair: {point!r}")
            continue
        x, y = point
        if not isinstance(x, int) or not isinstance(y, int):
            errors.append(f"point[{index}] must contain integer coordinates: {point!r}")
        elif not (0 <= x < width and 0 <= y < height):
            errors.append(
                f"point[{index}] out of bounds for {width}x{height}: "
                f"({x}, {y})"
            )
    return errors

