"""Canonical Home Village hero identities.

This registry stores identity and display name only.
It does not store hero levels, detect screenshots, or execute actions.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class HeroDefinition:
    key: str
    display_name: str


HERO_REGISTRY = (
    HeroDefinition("barbarian_king", "Barbarian King"),
    HeroDefinition("archer_queen", "Archer Queen"),
    HeroDefinition("prince", "Minion Prince"),
    HeroDefinition("grand_warden", "Grand Warden"),
    HeroDefinition("royal_champion", "Royal Champion"),
    HeroDefinition("duke", "Dragon Duke"),
)

HERO_TYPES = tuple(hero.key for hero in HERO_REGISTRY)
HERO_DISPLAY_NAMES = {
    hero.key: hero.display_name for hero in HERO_REGISTRY
}
MAX_DEPLOYABLE_HEROES = 4
