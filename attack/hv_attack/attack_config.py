"""Offline-only Home Village attack configuration profiles."""

from dataclasses import dataclass

from attack.hv_attack.hero_registry import HERO_TYPES, MAX_DEPLOYABLE_HEROES


@dataclass(frozen=True)
class AttackProfile:
    key: str
    display_name: str
    primary_troop: str
    primary_troop_count: int
    balloons_count: int
    rage_count: int
    freeze_count: int
    clan_castle_spell_options: tuple[tuple[tuple[str, int], ...], ...]
    siege_machine_selection: str = "any_available"
    supported_heroes: tuple[str, ...] = HERO_TYPES
    max_selected_heroes: int = MAX_DEPLOYABLE_HEROES


CLAN_CASTLE_SPELL_OPTIONS = (
    (("rage", 1), ("freeze", 1)),
)

E_DRAG_ATTACK = AttackProfile(
    key="e_drag",
    display_name="E-Drag Attack",
    primary_troop="electro_dragons",
    primary_troop_count=8,
    balloons_count=22,
    rage_count=5,
    freeze_count=1,
    clan_castle_spell_options=(
        (("rage", 1),),
        (("rage", 1), ("freeze", 1)),
        (("rage", 1), ("freeze", 2)),
    ),
)

DRAGON_ATTACK = AttackProfile(
    key="dragon",
    display_name="Dragon Attack",
    primary_troop="dragons",
    primary_troop_count=14,
    balloons_count=14,
    rage_count=5,
    freeze_count=1,
    clan_castle_spell_options=(
        (("rage", 1),),
        (("rage", 1), ("freeze", 1)),
        (("rage", 1), ("freeze", 2)),
    ),
)

ATTACK_PROFILES = {
    E_DRAG_ATTACK.key: E_DRAG_ATTACK,
    DRAGON_ATTACK.key: DRAGON_ATTACK,
}


def validate_hero_selection(
    profile: AttackProfile,
    selected_heroes: tuple[str, ...] | list[str],
) -> tuple[str, ...]:
    """Return validation errors for a requested hero selection."""
    errors = []

    if profile.key not in ATTACK_PROFILES:
        errors.append("unknown attack profile")

    if len(selected_heroes) > profile.max_selected_heroes:
        errors.append(
            f"no more than {profile.max_selected_heroes} heroes may be selected"
        )

    if len(set(selected_heroes)) != len(selected_heroes):
        errors.append("duplicate hero selection")

    supported = set(profile.supported_heroes) & set(HERO_TYPES)
    for hero in selected_heroes:
        if hero not in supported:
            errors.append(f"unsupported hero: {hero!r}")

    return tuple(errors)

