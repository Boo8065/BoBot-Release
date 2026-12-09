"""Offline Top Left Dragon execution planner.

Builds a coordinate/timing schedule from a validated inventory plan.
It deliberately has no ADB, emulator, screenshot, or input-device integration.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from attack.hv_attack.deployment_plan import DeploymentPlan

SCREEN_WIDTH = 1600
SCREEN_HEIGHT = 900

# Reference centers for the two hero deployment areas.
RED_HERO_POINT = (799, 80)
YELLOW_HERO_POINT = (415, 362)

# Eight tightly grouped HR positions in a horizontal line at the top.
RED_HERO_CANDIDATES = (
    (835, 86),
    (828, 79),
    (819, 75),
    (809, 75),
    (800, 79),
    (793, 86),
)

# Eight tightly grouped HY/Siege positions along the left yellow diagonal.
YELLOW_HERO_CANDIDATES = (
    (394, 378), (400, 374),
    (406, 369), (412, 365),
    (418, 359), (424, 355),
    (430, 350), (436, 346),
)

BLUE_RAGE_POINTS = ((660, 365), (562, 449), (437, 542))
PINK_RAGE_POINTS = ((755, 436), (553, 621))
GREEN_SIXTH_RAGE_POINT = (663, 541)
WHITE_FREEZE_POINT = (718, 512)

# Approved candidate positions inside the green ellipse for CC Freeze.
CC_FREEZE_CANDIDATES = (
    (827, 651),
    (866, 623),
    (905, 595),
    (944, 567),
    (982, 539),
    (1008, 570),
)

# Dragon first line. Balloon line is shifted perpendicular to this line.
DRAGON_CANDIDATES = (
    (292,459),(310,445),(329,431),(344,419),
    (362,405),(381,391),(399,377),(417,363),
    (433,351),(451,337),(469,323),(485,311),
    (503,297),(518,285),(534,273),(543,266),
)

BALLOON_LINE_OFFSET_PX = 5

def _offset_balloon_lines():
    start = DRAGON_CANDIDATES[0]
    end = DRAGON_CANDIDATES[-1]
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)

    # Perpendicular unit vector toward the upper-left side.
    ox = dy / length
    oy = -dx / length

    line_one = tuple(
        (round(x + ox * BALLOON_LINE_OFFSET_PX),
         round(y + oy * BALLOON_LINE_OFFSET_PX))
        for x, y in DRAGON_CANDIDATES
    )

    line_two = tuple(
        (round(x + ox * BALLOON_LINE_OFFSET_PX * 2),
         round(y + oy * BALLOON_LINE_OFFSET_PX * 2))
        for x, y in DRAGON_CANDIDATES
    )

    return line_one + line_two


BALLOON_CANDIDATES = _offset_balloon_lines()

HERO_RED_GROUP = ("duke", "barbarian_king", "archer_queen")
HERO_YELLOW_GROUP = ("royal_champion", "prince", "grand_warden")


@dataclass(frozen=True)
class ExecutionEvent:
    sequence: int
    event_type: str
    item: str
    slot_id: str
    count: int
    coordinates: tuple[tuple[int, int], ...]
    offset_seconds: float | None
    note: str
    trigger_event: str | None = None
    trigger_item: str | None = None
    trigger_phase: str | None = None
    initial_delay_min_seconds: float = 0.0
    initial_delay_max_seconds: float = 0.0
    inter_tap_delay_min_seconds: float = 0.0
    inter_tap_delay_max_seconds: float = 0.0
    wait_for_sequences: tuple[int, ...] = ()


@dataclass(frozen=True)
class DragonTopLeftExecution:
    accepted: bool
    events: tuple[ExecutionEvent, ...]
    errors: tuple[str, ...]
    random_seed: int | None


# Remaining troops: four parallel lines of 30 points each.
# Preserve the approved diagonal corridor and its original endpoint span.
REMAINING_LINE_COUNT = 4
REMAINING_POINTS_PER_LINE = 30
REMAINING_LINE_OFFSETS_PX = (0, 2, 4, 6)

def _build_remaining_deployment_points():
    start = (1077, 264)
    end = (1364, 478)

    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = math.hypot(dx, dy)

    # Perpendicular direction matching the original M line arrangement.
    ox = dy / length
    oy = -dx / length

    lines = []
    for offset in REMAINING_LINE_OFFSETS_PX:
        line = tuple(
            (
                round(start[0] + dx * i / (REMAINING_POINTS_PER_LINE - 1)
                      + ox * offset),
                round(start[1] + dy * i / (REMAINING_POINTS_PER_LINE - 1)
                      + oy * offset),
            )
            for i in range(REMAINING_POINTS_PER_LINE)
        )
        lines.append(line)

    return tuple(point for line in lines for point in line)


REMAINING_DEPLOYMENT_POINTS = _build_remaining_deployment_points()


def _distance(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _counts(plan: DeploymentPlan):
    totals: dict[str, int] = {}
    slots: dict[str, str] = {}
    heroes: list[str] = []

    for action in plan.actions:
        if action.step in {"battle_monitor", "clan_castle_spell"}:
            continue
        if action.step == "heroes":
            if action.troop_type not in heroes:
                heroes.append(action.troop_type)
            slots[action.troop_type] = action.slot_id
            continue
        totals[action.troop_type] = totals.get(action.troop_type, 0) + action.count
        slots.setdefault(action.troop_type, action.slot_id)

    return totals, slots, heroes


def _sample_unique(pool, count: int, rng: random.Random):
    """Choose unique candidate coordinates without enforcing physical spacing."""
    if count < 0 or count > len(pool):
        raise ValueError(
            f"requested {count} positions from pool of {len(pool)}"
        )
    if count == 0:
        return ()
    return tuple(rng.sample(list(pool), count))


def build_dragon_top_left_execution(
    plan: DeploymentPlan,
    *,
    random_seed: int | None = None,
    card_coordinates: dict[str, tuple[int, int]] | None = None,
) -> DragonTopLeftExecution:
    """Create a deterministic-if-seeded Top Left schedule; never dispatches it."""
    if not isinstance(plan, DeploymentPlan) or not plan.accepted:
        return DragonTopLeftExecution(
            False, (), ("attack plan is not accepted",), random_seed
        )

    totals, slots, heroes = _counts(plan)
    donated_spell_actions = [
        action for action in plan.actions
        if action.step == "clan_castle_spell"
    ]

    # Dragon accepts exactly one donated Rage and optionally
    # one or two donated Freezes. Both Freeze deployments retain
    # the same Clan Castle slot ID.
    if donated_spell_actions:
        donated_by_type = {
            action.troop_type: action
            for action in donated_spell_actions
        }
        rage_action = donated_by_type.get("rage")
        freeze_action = donated_by_type.get("freeze")

        if (
            len(donated_by_type) != len(donated_spell_actions)
            or set(donated_by_type) - {"rage", "freeze"}
            or rage_action is None
            or type(rage_action.count) is not int
            or rage_action.count != 1
            or (
                freeze_action is not None
                and (
                    type(freeze_action.count) is not int
                    or freeze_action.count not in (1, 2)
                )
            )
        ):
            errors = [
                "Clan Castle spells must be exactly 1 Rage "
                "and optionally 1 or 2 Freeze"
            ]
            return DragonTopLeftExecution(
                False, (), tuple(errors), random_seed
            )

    remaining_actions = [
        action for action in plan.actions
        if action.step == "remaining_troops"
    ]
    cc_troops_actions = [
        action for action in plan.actions
        if action.step == "cc_troops_deploy"
    ]
    errors = []

    remaining_ids = []
    remaining_total = 0
    for action in remaining_actions:
        if not isinstance(action.slot_id, str) or not action.slot_id.strip():
            errors.append("remaining troop slot has an invalid slot ID")
            continue
        remaining_ids.append(action.slot_id)

        if action.troop_type != "remaining_troops":
            errors.append(
                f"remaining slot '{action.slot_id}' has an invalid item type"
            )

        if type(action.count) is not int or not 1 <= action.count <= 99:
            errors.append(
                f"remaining slot '{action.slot_id}' has an invalid quantity"
            )
        else:
            remaining_total += action.count

    if len(remaining_ids) != len(set(remaining_ids)):
        errors.append("duplicate remaining troop slot ID")

    cc_ids = []
    for action in cc_troops_actions:
        if not isinstance(action.slot_id, str) or not action.slot_id.strip():
            errors.append("cc_troops slot has an invalid slot ID")
            continue
        cc_ids.append(action.slot_id)
        if action.troop_type != "cc_troops" or type(action.count) is not int or action.count != 1:
            errors.append(
                f"cc_troops slot '{action.slot_id}' must be one single-activation action"
            )
    if len(cc_ids) > 1:
        errors.append("more than one cc_troops card was detected")
    if len(cc_ids) != len(set(cc_ids)):
        errors.append("duplicate cc_troops slot ID")
    if set(cc_ids) & set(remaining_ids):
        errors.append("cc_troops slot cannot also be a remaining troop slot")

    if remaining_total > len(REMAINING_DEPLOYMENT_POINTS):
        errors.append(
            f"remaining deployments exceed the "
            f"{len(REMAINING_DEPLOYMENT_POINTS)} available coordinates"
        )

    if totals.get("dragons", 0) <= 0:
        errors.append("no Dragons in accepted inventory")
    if any(value < 0 for value in totals.values()):
        errors.append("negative troop or spell quantity in plan")
    if totals.get("siege_machine", 0) > 1:
        errors.append("more than one Siege Machine in plan")
    if len(heroes) > 4:
        errors.append("more than four available heroes")
    if any(hero not in HERO_RED_GROUP + HERO_YELLOW_GROUP for hero in heroes):
        errors.append("unrecognized hero in deployment plan")

    if errors:
        return DragonTopLeftExecution(False, (), tuple(errors), random_seed)

    if card_coordinates is not None:
        if not isinstance(card_coordinates, dict):
            errors.append("card_coordinates must be a slot-to-coordinate dictionary")
        else:
            for hero in heroes:
                hero_slot = slots.get(hero)
                if not hero_slot or hero_slot not in card_coordinates:
                    errors.append(
                        f"missing Army Bar card center for hero '{hero}' "
                        f"(slot '{hero_slot}')"
                    )
                    continue

                point = card_coordinates[hero_slot]
                if (
                    not isinstance(point, tuple)
                    or len(point) != 2
                    or any(type(value) is not int for value in point)
                ):
                    errors.append(
                        f"invalid Army Bar card center for hero '{hero}'"
                    )

    if errors:
        return DragonTopLeftExecution(False, (), tuple(errors), random_seed)

    rng = random.Random(random_seed)

    try:
        # Assign distinct hero and Siege positions first.
        # Troop coordinates are sampled independently: troop overlap is allowed.
        red_heroes = [h for h in HERO_RED_GROUP if h in heroes]
        yellow_heroes = [h for h in HERO_YELLOW_GROUP if h in heroes]

        rdragon_points = _sample_unique(
            RED_HERO_CANDIDATES, len(red_heroes), rng
        )
        yellow_count = len(yellow_heroes) + totals.get("siege_machine", 0)
        yellow_points = _sample_unique(
            YELLOW_HERO_CANDIDATES, yellow_count, rng
        )

        hero_positions = {}
        for hero, point in zip(red_heroes, rdragon_points, strict=True):
            hero_positions[hero] = point
        for hero, point in zip(yellow_heroes, yellow_points, strict=False):
            hero_positions[hero] = point

        siege_position = None
        if totals.get("siege_machine", 0):
            siege_position = yellow_points[-1]

        # Troops use their own deployment lines. No troop-to-troop,
        # troop-to-hero, or troop-to-siege collision rejection is required.
        dragon_count = totals.get("dragons", 0)
        dragon_points = _sample_unique(
            DRAGON_CANDIDATES, dragon_count, rng
        )

        balloon_count = totals.get("balloons", 0)
        balloon_points = _sample_unique(
            BALLOON_CANDIDATES, balloon_count, rng
        )

    except ValueError as exc:
        return DragonTopLeftExecution(
            False, (), (f"candidate selection failed: {exc}",),
            random_seed,
        )

    events: list[ExecutionEvent] = []
    seq = 0

    def add(
        kind, item, count=1, coords=(), offset=None, note="", slot="",
        trigger_event=None, trigger_item=None,
        trigger_phase=None,
        initial_delay_min=0.0, initial_delay_max=0.0,
        inter_tap_delay_min=0.0, inter_tap_delay_max=0.0,
        wait_for_sequences=(),
    ):
        nonlocal seq
        seq += 1
        events.append(ExecutionEvent(
            seq, kind, item, slot, count, tuple(coords), offset, note,
            trigger_event, trigger_item, trigger_phase,
            initial_delay_min, initial_delay_max,
            inter_tap_delay_min, inter_tap_delay_max,
            tuple(wait_for_sequences),
        ))

    def ability_coordinates(hero, fallback):
        if card_coordinates is None:
            return (fallback,)
        return (card_coordinates[slots[hero]],)

    # Deploy all red-area heroes in the approved order.
    # Queen's ability follows deployment by 50ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã¢â‚¬Å“80 ms.
    # King's ability is recorded after
    # the red deployment sequence but remains timed from King's deployment.
    # Timed abilities are independent and must not block other deployments.
    for hero in red_heroes:
        point = hero_positions[hero]
        add(
            "hero_deploy", hero, 1, (point,),
            note="unique randomized position in red hero area",
            slot=slots.get(hero, ""),
        )

        if hero == "archer_queen":
            add(
                "hero_ability", hero, 1, ability_coordinates(hero, point), 0.0,
                "retap Archer Queen Army Bar card 50ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã¢â‚¬Å“80 ms"
                " after deployment",
                slot=slots.get(hero, ""),
                trigger_event="hero_deploy",
                trigger_item=hero,
                initial_delay_min=0.05,
                initial_delay_max=0.08,
            )

    if "barbarian_king" in red_heroes:
        add(
            "hero_ability", "barbarian_king", 1,
            ability_coordinates(
                "barbarian_king", hero_positions["barbarian_king"]
            ), 8.0,
            "retap Barbarian King Army Bar card 8 seconds after deployment",
            slot=slots.get("barbarian_king", ""),
            trigger_event="hero_deploy",
            trigger_item="barbarian_king",
        )

    # Dragon release timing is combination-specific:
    # - Any red group containing the King: 2 seconds after King's ability.
    # - Duke + Queen without King: 8 seconds after Duke deployment.
    # - Duke only: 8 seconds after Duke deployment.
    # - Queen only: 5 seconds after Queen's ability.
    # Ability timers remain anchored to their respective hero deployments.
    if "barbarian_king" in red_heroes:
        dragon_offset = 2.0
        dragon_trigger_event = "hero_ability"
        dragon_trigger_item = "barbarian_king"
        dragon_note = "deploy 2 seconds after Barbarian King's ability"
    elif "duke" in red_heroes:
        dragon_offset = 8.0
        dragon_trigger_event = "hero_deploy"
        dragon_trigger_item = "duke"
        dragon_note = "deploy 8 seconds after Duke deployment"
    elif "archer_queen" in red_heroes:
        dragon_offset = 5.0
        dragon_trigger_event = "hero_ability"
        dragon_trigger_item = "archer_queen"
        dragon_note = "deploy 5 seconds after Archer Queen's ability"
    else:
        dragon_offset = 0.0
        dragon_trigger_event = None
        dragon_trigger_item = None
        dragon_note = "deploy immediately; no red-area heroes available"

    add(
        "troop_deploy", "dragons", dragon_count, dragon_points,
        offset=dragon_offset,
        note=dragon_note,
        slot=slots.get("dragons", ""),
        trigger_event=dragon_trigger_event,
        trigger_item=dragon_trigger_item,
        initial_delay_min=0.25,
        initial_delay_max=0.50,
        inter_tap_delay_min=0.10,
        inter_tap_delay_max=0.16,
    )
    dragon_sequence = seq

    # Balloons deploy immediately after the Dragons finish.
    # Yellow heroes and the Siege Machine wait until the Balloon sequence ends.
    balloon_sequence = None
    if balloon_count:
        add(
            "troop_deploy", "balloons", balloon_count, balloon_points,
            offset=0.75,
            note=(
                f"second parallel line, offset {BALLOON_LINE_OFFSET_PX}px; "
                "deploy immediately after Dragons"
            ),
            slot=slots.get("balloons", ""),
            wait_for_sequences=(dragon_sequence,),
            initial_delay_min=0.25,
            initial_delay_max=0.50,
            inter_tap_delay_min=0.06,
            inter_tap_delay_max=0.10,
        )
        balloon_sequence = seq

    post_troop_sequence = (
        balloon_sequence if balloon_sequence is not None else dragon_sequence
    )

    # Yellow heroes are also recorded individually, with ability timers
    # explicitly tied to their own deployment events.
    for hero in yellow_heroes:
        point = hero_positions[hero]
        add(
            "hero_deploy", hero, 1, (point,),
            note="unique randomized position in yellow hero area",
            slot=slots.get(hero, ""),
            wait_for_sequences=(post_troop_sequence,),
            offset=0.50,
        )

        if hero == "prince":
            add(
                "hero_ability", hero, 1, ability_coordinates(hero, point), 8.0,
                "retap Minion Prince Army Bar card 8 seconds after deployment",
                slot=slots.get(hero, ""),
                trigger_event="hero_deploy",
                trigger_item=hero,
            )
        elif hero == "grand_warden":
            add(
                "hero_ability", hero, 1, ability_coordinates(hero, point), 12.0,
                "retap Grand Warden Army Bar card 12 seconds after deployment",
                slot=slots.get(hero, ""),
                trigger_event="hero_deploy",
                trigger_item=hero,
            )

    if siege_position is not None:
        add(
            "siege_deploy", "siege_machine", 1, (siege_position,),
            note="unique randomized position in yellow hero area",
            slot=slots.get("siege_machine", ""),
            wait_for_sequences=(post_troop_sequence,),
            offset=0.50,
        )

    # Rage sequence: three blue positions, two pink positions, then the
    # donated Clan Castle Rage at the sixth green marker when available.
    # Regular Rage remains limited to the five profile positions.
    rage_wait_sequences = tuple(
        event.sequence
        for event in events
        if event.event_type in {
            "troop_deploy",
            "hero_deploy",
            "siege_deploy",
        }
    )

    rage_sequence = None

    rage_count = totals.get("rage", 0)
    if rage_count:
        rage_points = (
            BLUE_RAGE_POINTS[:min(rage_count, 3)]
            + PINK_RAGE_POINTS[:max(0, min(rage_count - 3, 2))]
        )
        add(
            "spell_deploy", "rage", rage_count, rage_points,
            offset=1.0,
            note=(
                "Regular Rage taps: blue, then pink; "
                "1-second pause after preceding deployments"
            ),
            slot=slots.get("rage", ""),
            wait_for_sequences=rage_wait_sequences,
            initial_delay_min=0.0,
            initial_delay_max=0.0,
            inter_tap_delay_min=0.50,
            inter_tap_delay_max=0.90,
        )
        rage_sequence = seq

    # First Freeze uses the white marker and follows the regular Rage sequence
    # when available. Donated Freeze retains its separate regular-Freeze timing.
    freeze_wait_sequences = (
        (rage_sequence,) if rage_sequence is not None
        else rage_wait_sequences
    )

    freeze_count = totals.get("freeze", 0)
    freeze_sequence = None

    if freeze_count:
        add(
            "spell_deploy", "freeze", freeze_count,
            (WHITE_FREEZE_POINT,) * freeze_count,
            offset=2.0 if freeze_wait_sequences else 0.0,
            note=(
                "First Freeze at the white marker; "
                "2-second pause after regular Rage sequence"
            ),
            slot=slots.get("freeze", ""),
            wait_for_sequences=freeze_wait_sequences,
            initial_delay_min=0.0,
            initial_delay_max=0.0,
            inter_tap_delay_min=0.50,
            inter_tap_delay_max=0.90,
        )
        freeze_sequence = seq

    # Donated Rage is the sixth Rage deployment. Its timing is independent
    # of regular Freeze: preserve the previous full-loadout timing by placing
    # it 10 seconds after the regular Rage sequence completes. The former
    # schedule was 2 seconds (regular Freeze offset) + 8 seconds (CC Rage
    # offset), so this keeps the same absolute timing when regular Freeze is
    # present while also supporting attacks without a regular Freeze.
    # A second donated Freeze, when present, follows the first immediately.
    for action in donated_spell_actions:
        if action.troop_type == "rage":
            # Prefer the regular Rage completion as the timing reference.
            # If no regular Rage is present, use the troop/hero/Siege
            # deployment-completion barrier. Both paths add the same 10s
            # tactical interval and neither depends on regular Freeze.
            rage_timing = (
                {
                    "trigger_event": "spell_deploy",
                    "trigger_item": "rage",
                    "trigger_phase": "after_drop",
                    "wait_for_sequences": (),
                }
                if rage_sequence is not None
                else {
                    "trigger_event": None,
                    "trigger_item": None,
                    "trigger_phase": None,
                    "wait_for_sequences": rage_wait_sequences,
                }
            )

            add(
                "clan_castle_spell_deploy",
                "rage",
                action.count,
                (GREEN_SIXTH_RAGE_POINT,),
                offset=10.0,
                note=(
                    "Donated sixth Rage at the green marker, 10 seconds "
                    "after regular Rage completion or, when absent, after "
                    "the troop/hero/Siege deployment barrier; independent "
                    "of regular Freeze"
                ),
                slot=action.slot_id,
                **rage_timing,
                initial_delay_min=0.0,
                initial_delay_max=0.0,
                inter_tap_delay_min=0.50,
                inter_tap_delay_max=0.90,
            )

    for action in donated_spell_actions:
        if action.troop_type == "freeze":
            if freeze_sequence is None:
                raise ValueError(
                    "Donated Freeze requires a scheduled regular Freeze anchor"
                )

            cc_freeze_point = rng.choice(CC_FREEZE_CANDIDATES)
            add(
                "clan_castle_spell_deploy",
                "freeze",
                1,
                (cc_freeze_point,),
                offset=10.0,
                note=(
                    "First donated Freeze inside green ellipse, "
                    "10 seconds after regular Freeze"
                ),
                slot=action.slot_id,
                trigger_event="spell_deploy",
                trigger_item="freeze",
                trigger_phase="after_drop",
                initial_delay_min=0.0,
                initial_delay_max=0.0,
                inter_tap_delay_min=0.0,
                inter_tap_delay_max=0.0,
            )
            first_cc_freeze_sequence = seq

            if action.count == 2:
                second_cc_freeze_candidates = (
                    (850, 625),
                    (875, 615),
                    (900, 635),
                    (880, 660),
                    (855, 650),
                )
                second_cc_freeze_point = rng.choice(
                    second_cc_freeze_candidates
                )
                add(
                    "clan_castle_spell_deploy",
                    "freeze",
                    1,
                    (second_cc_freeze_point,),
                    offset=0.0,
                    note=(
                        "Second donated Freeze at a random point "
                        "around the red-marked area, immediately "
                        "after the first donated Freeze"
                    ),
                    slot=action.slot_id,
                    wait_for_sequences=(first_cc_freeze_sequence,),
                    initial_delay_min=0.300,
                    initial_delay_max=0.400,
                    inter_tap_delay_min=0.0,
                    inter_tap_delay_max=0.0,
                )

    # Remaining troops wait until every regular army deployment event
    # has completed, then begin 15 seconds later. This includes troops,
    # regular spells, and donated Clan Castle spells.
    regular_army_sequences = tuple(
        event.sequence
        for event in events
        if event.event_type in {
            "troop_deploy",
            "spell_deploy",
            "clan_castle_spell_deploy",
        }
    )

    # Remaining slots are deliberately anonymous. Their verified quantities
    # and original Army Bar slot IDs are preserved without guessing troop/spell
    # identity. Allocate points across the entire approved corridor.
    if remaining_total:
        # Greedy farthest-point sampling spreads deployments across the
        # entire approved corridor, independent of candidate-list ordering.
        pool = list(REMAINING_DEPLOYMENT_POINTS)
        center = (
            sum(point[0] for point in pool) / len(pool),
            sum(point[1] for point in pool) / len(pool),
        )

        first = min(pool, key=lambda point: _distance(point, center))
        selected = [first]
        pool.remove(first)

        while len(selected) < remaining_total:
            next_point = max(
                pool,
                key=lambda candidate: min(
                    _distance(candidate, chosen)
                    for chosen in selected
                ),
            )
            selected.append(next_point)
            pool.remove(next_point)

        selected_points = tuple(selected)
        cursor = 0
        for action in remaining_actions:
            slot_points = selected_points[
                cursor:cursor + action.count
            ]
            cursor += action.count

            add(
                "remaining_deploy",
                "remaining_slot",
                action.count,
                slot_points,
                offset=15.0 if regular_army_sequences else 0.0,
                note=(
                    "deploy 15 seconds after all regular army deployments "
                    "complete; shared cleanup corridor"
                    if regular_army_sequences
                    else (
                        "no regular army events; deploy immediately "
                        "in shared cleanup corridor"
                    )
                ),
                slot=action.slot_id,
                wait_for_sequences=regular_army_sequences,
                inter_tap_delay_min=0.18,
                inter_tap_delay_max=0.28,
            )

    # Clan Castle troops are a single-activation card, not a quantity-based
    # RemainingSlot. Deploy exactly once after all remaining-troop events.
    # Reuse the approved remaining corridor and allow coordinate reuse.
    remaining_event_sequences = tuple(
        event.sequence for event in events
        if event.event_type == "remaining_deploy"
    )
    cc_wait_sequences = remaining_event_sequences or regular_army_sequences
    for action in cc_troops_actions:
        cc_point = rng.choice(REMAINING_DEPLOYMENT_POINTS)
        add(
            "cc_troops_deploy",
            "cc_troops",
            1,
            (cc_point,),
            offset=rng.uniform(0.8, 1.0),
            note=(
                "single Clan Castle card activation after remaining troops; "
                "one battlefield tap in shared cleanup corridor"
            ),
            slot=action.slot_id,
            wait_for_sequences=cc_wait_sequences,
            initial_delay_min=0.0,
            initial_delay_max=0.0,
            inter_tap_delay_min=0.0,
            inter_tap_delay_max=0.0,
        )

    add(
        "battle_monitor", "battle_state", 0,
        note="wait for verified attack completion",
    )

    return DragonTopLeftExecution(True, tuple(events), (), random_seed)













