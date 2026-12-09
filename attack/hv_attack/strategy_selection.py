"""Attack-session strategy selection.

Selects one profile-specific deployment strategy per accepted target.
This module does not perform game interaction or deployment.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

EDRAG_STRATEGIES = (
    "edrag_top_left",
    "edrag_top_right",
)

DRAGON_STRATEGIES = (
    "dragon_top_left",
    "dragon_top_right",
)


@dataclass(frozen=True)
class AttackSession:
    profile_key: str
    selected_strategy: str | None


def create_attack_session(
    profile_key: str,
    *,
    target_found: bool,
    chooser: Callable[[tuple[str, ...]], str] | None = None,
) -> AttackSession:
    """Create one session after scouting accepts a target."""
    if not target_found:
        raise ValueError("cannot create an attack session without an accepted target")

    if profile_key == "e_drag":
        choose = chooser or random.choice
        selected = choose(EDRAG_STRATEGIES)
        if selected not in EDRAG_STRATEGIES:
            raise ValueError(
                "chooser returned an unsupported E-Drag strategy: "
                f"{selected!r}"
            )
        return AttackSession(profile_key, selected)

    if profile_key == "dragon":
        choose = chooser or random.choice
        selected = choose(DRAGON_STRATEGIES)
        if selected not in DRAGON_STRATEGIES:
            raise ValueError(
                "chooser returned an unsupported Dragon strategy: "
                f"{selected!r}"
            )
        return AttackSession(profile_key, selected)

    raise ValueError(f"unsupported attack profile: {profile_key!r}")
